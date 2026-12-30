from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING

from agents.base import BaseAgent
from brokers.base import PaperBrokerAdapter, compute_adverse_slippage_ticks
from config.settings import Settings
from core.calendar import trading_date_ny
from core.models import (
    Bar,
    BrokerOrderStatus,
    ExecutionReport,
    OrderIntent,
    PortfolioSnapshot,
    PositionState,
    RiskDecision,
    format_utc_iso,
)
from strategies.mean_reversion import adjust_bars_total_return

if TYPE_CHECKING:
    from core.storage import SQLiteStorage


def build_cash_yield_series(cash_bars: Sequence[Bar]) -> dict[str, float]:
    adj = adjust_bars_total_return(cash_bars)
    series: dict[str, float] = {}
    for prev_bar, curr_bar in zip(adj, adj[1:]):
        if prev_bar.close > 0.0:
            ret = (curr_bar.close / prev_bar.close) - 1.0
            if math.isfinite(ret):
                series[format_utc_iso(curr_bar.ts_utc)] = ret
                series[trading_date_ny(curr_bar.ts_utc).isoformat()] = ret
    return series


class SimulationBroker:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.initial_capital: float = float(self._settings.INITIAL_CAPITAL_USD)
        self.cash: float = self.initial_capital
        self.peak_equity: float = self.initial_capital
        self.total_commissions: float = 0.0
        self.total_slippage: float = 0.0
        self.total_cash_yield_usd: float = 0.0
        self._seen_first_bar: bool = False
        self._last_cash_yield_date: date | None = None
        self.positions: dict[str, PositionState] = {}
        self.last_prices: dict[str, float] = {}
        self.pending_orders: dict[str, OrderIntent] = {}
        self.execution_reports: list[ExecutionReport] = []
        self.equity_curve: list[PortfolioSnapshot] = []

    def accrue_cash_yield(
        self,
        ts_utc: datetime,
        cash_yield_series: Mapping[str, float] | None,
    ) -> float:
        curr_date = trading_date_ny(ts_utc)
        if not self._seen_first_bar:
            self._last_cash_yield_date = curr_date
            return 0.0
        if cash_yield_series is None or self.cash <= 0.0:
            self._last_cash_yield_date = curr_date
            return 0.0
        if self._last_cash_yield_date is not None and curr_date <= self._last_cash_yield_date:
            return 0.0

        self._last_cash_yield_date = curr_date
        ret = cash_yield_series.get(format_utc_iso(ts_utc))
        if ret is None:
            ret = cash_yield_series.get(curr_date.isoformat(), 0.0)
        if not math.isfinite(ret) or abs(ret) <= 1e-15:
            return 0.0

        accrued = self.cash * float(ret)
        self.cash += accrued
        self.total_cash_yield_usd += accrued
        return accrued

    def current_position_quantities(self) -> dict[str, int]:
        return {
            sym: pos.quantity
            for sym, pos in self.positions.items()
            if pos.quantity != 0
        }

    def current_equity(self) -> float:
        market_value = 0.0
        for sym, pos in self.positions.items():
            if pos.quantity != 0:
                px = self.last_prices.get(sym, pos.last_price)
                market_value += float(pos.quantity) * px
        return self.cash + market_value

    def queue_decisions(self, decisions: Sequence[RiskDecision]) -> int:
        queued = 0
        for dec in decisions:
            if dec.approved and dec.adjusted_quantity > 0.0 and dec.order_intent is not None:
                self.pending_orders[dec.order_intent.symbol] = dec.order_intent
                queued += 1
        return queued

    def fill_pending_at_open(
        self,
        bars_at_ts: Mapping[str, Bar],
    ) -> list[ExecutionReport]:
        fills: list[ExecutionReport] = []
        slip_per_share = self._settings.SLIPPAGE_TICKS * self._settings.TICK_SIZE_USD

        for sym in sorted(list(self.pending_orders.keys())):
            bar = bars_at_ts.get(sym)
            if bar is None:
                continue

            intent = self.pending_orders[sym]
            if bar.ts_utc <= intent.ts_utc:
                continue

            self.pending_orders.pop(sym)
            qty = int(round(intent.quantity))
            if qty <= 0:
                continue

            if intent.side == "BUY":
                fill_price = bar.open + slip_per_share
                signed_dq = qty
            else:
                fill_price = bar.open - slip_per_share
                signed_dq = -qty

            slippage_usd = float(qty) * slip_per_share
            commission_usd = self._settings.calculate_commission(float(qty))

            prev = self.positions.get(sym, PositionState(symbol=sym))
            prev_q = prev.quantity
            prev_avg = prev.avg_entry_price
            new_q = prev_q + signed_dq
            trade_realized_pnl = 0.0

            if prev_q == 0 or (prev_q * signed_dq) > 0:
                total_abs = abs(prev_q) + abs(signed_dq)
                new_avg = (
                    (abs(prev_q) * prev_avg + abs(signed_dq) * fill_price) / float(total_abs)
                )
                entry_ts = prev.entry_ts_utc if prev_q != 0 else bar.ts_utc
                bars_held = prev.bars_held if prev_q != 0 else 0
            elif abs(signed_dq) < abs(prev_q):
                closed_qty = abs(signed_dq)
                if prev_q > 0:
                    trade_realized_pnl = float(closed_qty) * (fill_price - prev_avg)
                else:
                    trade_realized_pnl = float(closed_qty) * (prev_avg - fill_price)
                new_avg = prev_avg
                entry_ts = prev.entry_ts_utc
                bars_held = prev.bars_held
            elif abs(signed_dq) == abs(prev_q):
                closed_qty = abs(prev_q)
                if prev_q > 0:
                    trade_realized_pnl = float(closed_qty) * (fill_price - prev_avg)
                else:
                    trade_realized_pnl = float(closed_qty) * (prev_avg - fill_price)
                new_avg = 0.0
                entry_ts = None
                bars_held = 0
            else:
                closed_qty = abs(prev_q)
                if prev_q > 0:
                    trade_realized_pnl = float(closed_qty) * (fill_price - prev_avg)
                else:
                    trade_realized_pnl = float(closed_qty) * (prev_avg - fill_price)
                new_avg = fill_price
                entry_ts = bar.ts_utc
                bars_held = 0

            self.cash -= float(signed_dq) * fill_price + commission_usd
            self.total_commissions += commission_usd
            self.total_slippage += slippage_usd
            self.last_prices[sym] = bar.open

            unrealized = (
                float(new_q) * (bar.open - new_avg) if new_q != 0 else 0.0
            )
            self.positions[sym] = PositionState(
                symbol=sym,
                quantity=new_q,
                avg_entry_price=new_avg,
                last_price=bar.open,
                realized_pnl=prev.realized_pnl + trade_realized_pnl,
                unrealized_pnl=unrealized,
                entry_ts_utc=entry_ts,
                bars_held=bars_held,
            )

            report = ExecutionReport(
                execution_id=f"exec-{sym}-{uuid.uuid4().hex[:10]}",
                intent_id=intent.intent_id,
                symbol=sym,
                side=intent.side,
                filled_quantity=float(qty),
                fill_price=fill_price,
                commission_usd=commission_usd,
                slippage_usd=slippage_usd,
                status="FILLED",
                ts_utc=bar.ts_utc,
                strategy_name=intent.strategy_id,
                signal_ts_utc=intent.ts_utc,
                realized_pnl=trade_realized_pnl,
                reason=intent.reason,
            )
            self.execution_reports.append(report)
            fills.append(report)

        return fills

    def mark_to_market(
        self,
        ts_utc: datetime,
        bars_at_ts: Mapping[str, Bar],
        *,
        vol_45d_annual: float | None = None,
        var_45d_1m: float | None = None,
        vol_scalar: float = 1.0,
        record_snapshot: bool = True,
    ) -> PortfolioSnapshot:
        for sym, bar in bars_at_ts.items():
            self.last_prices[sym] = bar.close

        market_value = 0.0
        gross_notional = 0.0
        active_positions: dict[str, int] = {}

        for sym, pos in list(self.positions.items()):
            px = self.last_prices.get(sym, pos.last_price)
            if pos.quantity != 0:
                mv = float(pos.quantity) * px
                market_value += mv
                gross_notional += abs(mv)
                active_positions[sym] = pos.quantity
                unrealized = float(pos.quantity) * (px - pos.avg_entry_price)
                self.positions[sym] = pos.model_copy(
                    update={
                        "last_price": px,
                        "unrealized_pnl": unrealized,
                        "bars_held": pos.bars_held + (1 if sym in bars_at_ts else 0),
                    }
                )
            elif sym in bars_at_ts:
                self.positions[sym] = pos.model_copy(update={"last_price": px, "unrealized_pnl": 0.0})

        equity = self.cash + market_value
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = (equity / self.peak_equity) - 1.0 if self.peak_equity > 0.0 else 0.0
        gross_exposure = gross_notional / equity if equity > 0.0 else 0.0
        net_exposure = market_value / equity if equity > 0.0 else 0.0

        snapshot = PortfolioSnapshot(
            ts_utc=ts_utc,
            equity=equity,
            cash=self.cash,
            gross_exposure=gross_exposure,
            net_exposure=net_exposure,
            vol_45d_annual=vol_45d_annual,
            var_45d_1m=var_45d_1m,
            vol_scalar=vol_scalar,
            drawdown=drawdown,
            positions=active_positions,
        )
        if record_snapshot:
            self.equity_curve.append(snapshot)
        self._seen_first_bar = True
        return snapshot

    def cancel_unfilled_orders(self, final_ts_utc: datetime) -> list[ExecutionReport]:
        cancelled: list[ExecutionReport] = []
        for sym in sorted(list(self.pending_orders.keys())):
            intent = self.pending_orders.pop(sym)
            report = ExecutionReport(
                execution_id=f"cancel-{sym}-{uuid.uuid4().hex[:10]}",
                intent_id=intent.intent_id,
                symbol=sym,
                side=intent.side,
                filled_quantity=0.0,
                fill_price=0.0,
                commission_usd=0.0,
                slippage_usd=0.0,
                status="CANCELLED",
                ts_utc=final_ts_utc,
                strategy_name=intent.strategy_id,
                signal_ts_utc=intent.ts_utc,
                realized_pnl=0.0,
                reason="no_next_bar",
            )
            self.execution_reports.append(report)
            cancelled.append(report)
        return cancelled


class ExecutorAgent(BaseAgent):
    def __init__(
        self,
        settings: Settings | None = None,
        broker: SimulationBroker | None = None,
        paper_broker: PaperBrokerAdapter | None = None,
    ) -> None:
        super().__init__(name="executor")
        self._settings = settings or Settings()
        self.broker = broker or SimulationBroker(self._settings)
        self.paper_broker = paper_broker

    async def execute(
        self,
        decisions: Sequence[RiskDecision],
        next_bars_by_symbol: Mapping[str, Bar],
        *,
        cancel_unfilled_at_end: bool = False,
        final_ts_utc: datetime | None = None,
    ) -> list[ExecutionReport]:
        self.broker.queue_decisions(decisions)
        reports = self.broker.fill_pending_at_open(next_bars_by_symbol)
        if cancel_unfilled_at_end and final_ts_utc is not None:
            reports.extend(self.broker.cancel_unfilled_orders(final_ts_utc))
        return reports

    async def execute_live_paper(
        self,
        intent: OrderIntent,
        decision: RiskDecision,
        *,
        paper_broker: PaperBrokerAdapter | None = None,
        expected_price: float | None = None,
        storage: SQLiteStorage | None = None,
        session_id: str | None = None,
    ) -> BrokerOrderStatus:
        active_broker = paper_broker or self.paper_broker
        if active_broker is None:
            raise NotImplementedError(
                "PaperBrokerAdapter no configurado en ExecutorAgent (Paso 4)"
            )

        ref_price = float(expected_price) if expected_price is not None else 0.0
        if not decision.approved or decision.adjusted_quantity <= 0.0:
            rejected = BrokerOrderStatus(
                order_id=intent.intent_id,
                broker_order_id="rejected-risk",
                symbol=intent.symbol,
                side=intent.side,
                qty=0.0,
                expected_price=ref_price,
                fill_price=0.0,
                slippage_ticks=0.0,
                commission_usd=0.0,
                status="REJECTED",
                ts_utc=datetime.now(timezone.utc),
                reason=decision.reason or "risk_rejected",
            )
            if storage is not None and session_id is not None:
                await storage.record_paper_order(session_id, rejected)
            return rejected

        adjusted_intent = intent.model_copy(
            update={"quantity": float(decision.adjusted_quantity)}
        )
        raw_status = await active_broker.submit_order(adjusted_intent, expected_price=ref_price)
        if raw_status.status == "FILLED" and ref_price > 0.0:
            adverse_ticks = compute_adverse_slippage_ticks(
                raw_status.side,
                ref_price,
                raw_status.fill_price,
                self._settings.TICK_SIZE_USD,
            )
            final_status = raw_status.model_copy(
                update={"expected_price": ref_price, "slippage_ticks": adverse_ticks}
            )
        else:
            final_status = raw_status

        if storage is not None and session_id is not None:
            await storage.record_paper_order(session_id, final_status)
        return final_status
