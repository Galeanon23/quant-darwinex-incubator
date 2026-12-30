from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Literal

from brokers.base import PaperBrokerAdapter, compute_adverse_slippage_ticks
from core.models import (
    Bar,
    BrokerAccountState,
    BrokerOrderStatus,
    BrokerPosition,
    OrderIntent,
)


class MockPaperBroker(PaperBrokerAdapter):
    mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"] = "mock_paper"

    def __init__(
        self,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
        *,
        initial_equity: float = 10_000.0,
        tick_size: float = 0.01,
        default_slippage_ticks: float = 1.5,
        commission_per_share: float = 0.005,
        min_commission_usd: float = 1.0,
        start_step_index: int = 0,
    ) -> None:
        self._bars_by_symbol: dict[str, list[Bar]] = {
            sym: sorted(bars, key=lambda b: b.ts_utc)
            for sym, bars in bars_by_symbol.items()
        }
        self._bar_by_ts: dict[datetime, dict[str, Bar]] = defaultdict(dict)
        for sym, seq in self._bars_by_symbol.items():
            for bar in seq:
                self._bar_by_ts[bar.ts_utc][sym] = bar

        self._timeline: list[datetime] = sorted(self._bar_by_ts.keys())
        self._step_index: int = min(max(0, start_step_index), max(0, len(self._timeline) - 1))
        self._connected: bool = False
        self._disconnected_fault: bool = False
        self._injected_slippage_ticks: float | None = None
        self._injected_stale_minutes: int | None = None

        self._initial_equity = float(initial_equity)
        self._cash = float(initial_equity)
        self._realized_pnl = 0.0
        self._tick_size = float(tick_size)
        self._default_slippage_ticks = float(default_slippage_ticks)
        self._commission_per_share = float(commission_per_share)
        self._min_commission_usd = float(min_commission_usd)

        self._positions: dict[str, BrokerPosition] = {}
        self._last_prices: dict[str, float] = {}
        self._open_orders: list[OrderIntent] = []
        self._refresh_prices_at_current_step()

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def timeline_length(self) -> int:
        return len(self._timeline)

    @property
    def current_ts(self) -> datetime:
        if not self._timeline:
            return datetime.now(timezone.utc)
        return self._timeline[self._step_index]

    def has_next_step(self) -> bool:
        return self._step_index + 1 < len(self._timeline)

    def advance_step(self) -> bool:
        if not self.has_next_step():
            return False
        self._step_index += 1
        self._refresh_prices_at_current_step()
        return True

    def _refresh_prices_at_current_step(self) -> None:
        if not self._timeline:
            return
        ts = self._timeline[self._step_index]
        for sym, bar in self._bar_by_ts.get(ts, {}).items():
            self._last_prices[sym] = bar.close
        for sym, seq in self._bars_by_symbol.items():
            if sym not in self._last_prices:
                prior = [b for b in seq if b.ts_utc <= ts]
                if prior:
                    self._last_prices[sym] = prior[-1].close
        self._reprice_positions()

    def _reprice_positions(self) -> None:
        updated: dict[str, BrokerPosition] = {}
        for sym, pos in self._positions.items():
            if abs(pos.qty) <= 1e-12:
                continue
            px = self._last_prices.get(sym, pos.market_price)
            unrealized = pos.qty * (px - pos.avg_cost)
            updated[sym] = pos.model_copy(
                update={"market_price": px, "unrealized_pnl": unrealized}
            )
        self._positions = updated

    def restore_state(
        self,
        *,
        equity: float,
        positions: Mapping[str, BrokerPosition],
        step_index: int | None = None,
    ) -> None:
        if step_index is not None and self._timeline:
            self._step_index = min(max(0, step_index), len(self._timeline) - 1)
            self._refresh_prices_at_current_step()
        self._positions = {
            sym: pos for sym, pos in positions.items() if abs(pos.qty) > 1e-12
        }
        self._reprice_positions()
        market_val = sum(
            pos.qty * self._last_prices.get(sym, pos.market_price)
            for sym, pos in self._positions.items()
        )
        self._cash = float(equity) - market_val

    def inject_slippage_ticks(self, ticks: float | None) -> None:
        self._injected_slippage_ticks = ticks

    def inject_stale_feed_minutes(self, minutes: int | None) -> None:
        self._injected_stale_minutes = minutes

    def inject_external_position_drift(
        self,
        symbol: str,
        qty: float,
        avg_cost: float | None = None,
    ) -> None:
        px = self._last_prices.get(symbol, avg_cost or 100.0)
        if abs(qty) <= 1e-12:
            self._positions.pop(symbol, None)
            return
        cost = avg_cost if avg_cost is not None else px
        self._positions[symbol] = BrokerPosition(
            symbol=symbol,
            qty=float(qty),
            avg_cost=float(cost),
            market_price=float(px),
            unrealized_pnl=float(qty) * (float(px) - float(cost)),
        )

    def inject_disconnect(self, disconnected: bool = True) -> None:
        self._disconnected_fault = disconnected

    def inject_cash_shock(self, delta_usd: float) -> None:
        self._cash += float(delta_usd)

    def get_history_up_to_current(
        self,
        symbols: list[str],
    ) -> dict[str, list[Bar]]:
        cur = self.current_ts
        return {
            sym: [b for b in self._bars_by_symbol.get(sym, []) if b.ts_utc <= cur]
            for sym in symbols
        }

    async def connect(self) -> None:
        if self._disconnected_fault:
            self._connected = False
            return
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def health_check(self) -> bool:
        return bool(self._connected and not self._disconnected_fault)

    async def get_account_state(self) -> BrokerAccountState:
        self._reprice_positions()
        market_val = sum(pos.qty * pos.market_price for pos in self._positions.values())
        unrealized = sum(pos.unrealized_pnl for pos in self._positions.values())
        equity = self._cash + market_val
        return BrokerAccountState(
            ts_utc=self.current_ts,
            equity=equity,
            cash=self._cash,
            buying_power=max(0.0, equity * 1.5),
            realized_pnl=self._realized_pnl,
            unrealized_pnl=unrealized,
            currency="USD",
        )

    async def get_positions(self) -> dict[str, BrokerPosition]:
        self._reprice_positions()
        return dict(self._positions)

    async def get_latest_bars(
        self,
        symbols: list[str],
        timeframe: str,
    ) -> dict[str, Bar]:
        if not self._timeline:
            return {}
        cur = self.current_ts
        bars_here = self._bar_by_ts.get(cur, {})
        out: dict[str, Bar] = {}
        stale_delta = (
            timedelta(minutes=self._injected_stale_minutes)
            if self._injected_stale_minutes is not None
            else timedelta(0)
        )
        for sym in symbols:
            bar = bars_here.get(sym)
            if bar is None:
                prior = [b for b in self._bars_by_symbol.get(sym, []) if b.ts_utc <= cur]
                if not prior:
                    continue
                bar = prior[-1]
            if stale_delta > timedelta(0):
                bar = bar.model_copy(update={"ts_utc": bar.ts_utc - stale_delta})
            out[sym] = bar
        return out

    async def submit_order(
        self,
        intent: OrderIntent,
        expected_price: float,
    ) -> BrokerOrderStatus:
        if not await self.health_check():
            return BrokerOrderStatus(
                order_id=intent.intent_id,
                broker_order_id=f"mock-rej-{uuid.uuid4().hex[:8]}",
                symbol=intent.symbol,
                side=intent.side,
                qty=0.0,
                expected_price=expected_price,
                fill_price=0.0,
                slippage_ticks=0.0,
                commission_usd=0.0,
                status="REJECTED",
                ts_utc=self.current_ts,
                reason="broker_disconnected",
            )

        qty = float(intent.quantity)
        slip_ticks_used = (
            self._injected_slippage_ticks
            if self._injected_slippage_ticks is not None
            else self._default_slippage_ticks
        )
        slip_usd_per_share = slip_ticks_used * self._tick_size
        if intent.side == "BUY":
            fill_price = expected_price + slip_usd_per_share
            signed_dq = qty
        else:
            fill_price = max(0.01, expected_price - slip_usd_per_share)
            signed_dq = -qty

        commission = max(self._min_commission_usd, abs(qty) * self._commission_per_share)
        prev = self._positions.get(intent.symbol)
        prev_q = prev.qty if prev is not None else 0.0
        prev_avg = prev.avg_cost if prev is not None else 0.0
        new_q = prev_q + signed_dq

        if prev_q == 0.0 or (prev_q * signed_dq) > 0.0:
            new_avg = (
                (abs(prev_q) * prev_avg + abs(signed_dq) * fill_price) / abs(new_q)
            )
        elif abs(signed_dq) < abs(prev_q):
            closed = abs(signed_dq)
            self._realized_pnl += (
                closed * (fill_price - prev_avg)
                if prev_q > 0
                else closed * (prev_avg - fill_price)
            )
            new_avg = prev_avg
        elif abs(signed_dq) == abs(prev_q):
            closed = abs(prev_q)
            self._realized_pnl += (
                closed * (fill_price - prev_avg)
                if prev_q > 0
                else closed * (prev_avg - fill_price)
            )
            new_avg = 0.0
        else:
            closed = abs(prev_q)
            self._realized_pnl += (
                closed * (fill_price - prev_avg)
                if prev_q > 0
                else closed * (prev_avg - fill_price)
            )
            new_avg = fill_price

        self._cash -= signed_dq * fill_price + commission
        mark_px = self._last_prices.get(intent.symbol, expected_price)
        if abs(new_q) <= 1e-12:
            self._positions.pop(intent.symbol, None)
        else:
            self._positions[intent.symbol] = BrokerPosition(
                symbol=intent.symbol,
                qty=new_q,
                avg_cost=new_avg,
                market_price=mark_px,
                unrealized_pnl=new_q * (mark_px - new_avg),
            )

        realized_slip_ticks = compute_adverse_slippage_ticks(
            intent.side, expected_price, fill_price, self._tick_size
        )
        return BrokerOrderStatus(
            order_id=intent.intent_id,
            broker_order_id=f"mock-{uuid.uuid4().hex[:10]}",
            symbol=intent.symbol,
            side=intent.side,
            qty=qty,
            expected_price=expected_price,
            fill_price=fill_price,
            slippage_ticks=realized_slip_ticks,
            commission_usd=commission,
            status="FILLED",
            ts_utc=self.current_ts,
            reason=intent.reason,
        )

    async def cancel_all_orders(self) -> int:
        count = len(self._open_orders)
        self._open_orders.clear()
        return count

    async def flatten_all_positions(self) -> list[BrokerOrderStatus]:
        if not await self.health_check():
            return []
        results: list[BrokerOrderStatus] = []
        saved_slip = self._injected_slippage_ticks
        self._injected_slippage_ticks = self._default_slippage_ticks
        try:
            for sym in sorted(list(self._positions.keys())):
                pos = self._positions.get(sym)
                if pos is None or abs(pos.qty) <= 1e-12:
                    continue
                side: Literal["BUY", "SELL"] = "SELL" if pos.qty > 0 else "BUY"
                px = self._last_prices.get(sym, pos.market_price)
                intent = OrderIntent(
                    intent_id=f"flatten-{sym}-{uuid.uuid4().hex[:8]}",
                    strategy_id="kill_switch",
                    symbol=sym,
                    ts_utc=self.current_ts,
                    side=side,
                    quantity=abs(pos.qty),
                    order_type="MARKET",
                    reason="kill_switch_flatten",
                )
                results.append(await self.submit_order(intent, expected_price=px))
        finally:
            self._injected_slippage_ticks = saved_slip
        return results
