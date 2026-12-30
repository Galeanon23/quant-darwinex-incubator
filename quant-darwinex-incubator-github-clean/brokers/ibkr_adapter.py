from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Literal

from ib_async import IB, LimitOrder, MarketOrder, Stock

from brokers.base import PaperBrokerAdapter, compute_adverse_slippage_ticks
from core.calendar import NY_TZ, is_us_rth
from core.models import Bar, BrokerAccountState, BrokerOrderStatus, BrokerPosition, OrderIntent

FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset({7496, 4001})
ALLOWED_PAPER_PORTS: frozenset[int] = frozenset({7497, 4002})


def validate_ibkr_paper_port(port: int) -> None:
    if port in FORBIDDEN_LIVE_PORTS:
        raise ValueError(
            f"Puerto IBKR Live ({port}) estrictamente prohibido. "
            "Use únicamente puertos Paper: 7497 (TWS Paper) o 4002 (IB Gateway Paper)."
        )
    if port not in ALLOWED_PAPER_PORTS:
        raise ValueError(
            f"Puerto IBKR {port} no permitido para Paper Trading. "
            "Solo se aceptan 7497 (TWS Paper) o 4002 (IB Gateway Paper)."
        )


class IBKRPaperAdapter(PaperBrokerAdapter):
    mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"] = "ibkr_paper"

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 7497,
        client_id: int = 17,
        tick_size: float = 0.01,
        connect_timeout: float = 10.0,
        ib_client: IB | None = None,
    ) -> None:
        validate_ibkr_paper_port(port)
        self._host = host
        self._port = port
        self._client_id = client_id
        self._tick_size = tick_size
        self._connect_timeout = connect_timeout
        self._ib: IB = ib_client if ib_client is not None else IB()

    @property
    def port(self) -> int:
        return self._port

    async def connect(self) -> None:
        validate_ibkr_paper_port(self._port)
        if not self._ib.isConnected():
            await self._ib.connectAsync(
                self._host,
                self._port,
                clientId=self._client_id,
                timeout=self._connect_timeout,
            )

    async def disconnect(self) -> None:
        if self._ib.isConnected():
            self._ib.disconnect()

    async def health_check(self) -> bool:
        return bool(self._ib.isConnected())

    async def get_account_state(self) -> BrokerAccountState:
        summary = await self._ib.accountSummaryAsync()
        values: dict[str, float] = {}
        for item in summary:
            if item.currency in {"USD", "BASE", ""}:
                try:
                    values[item.tag] = float(item.value)
                except (TypeError, ValueError):
                    continue
        equity = values.get("NetLiquidation", 0.0)
        cash = values.get("TotalCashValue", equity)
        buying_power = values.get("BuyingPower", cash)
        realized = values.get("RealizedPnL", 0.0)
        unrealized = values.get("UnrealizedPnL", 0.0)
        return BrokerAccountState(
            ts_utc=datetime.now(timezone.utc),
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            realized_pnl=realized,
            unrealized_pnl=unrealized,
            currency="USD",
        )

    async def get_positions(self) -> dict[str, BrokerPosition]:
        positions: dict[str, BrokerPosition] = {}
        for item in self._ib.portfolio():
            qty = float(item.position)
            if abs(qty) <= 1e-12:
                continue
            sym = str(item.contract.symbol)
            positions[sym] = BrokerPosition(
                symbol=sym,
                qty=qty,
                avg_cost=float(item.averageCost),
                market_price=float(item.marketPrice),
                unrealized_pnl=float(item.unrealizedPNL),
            )
        return positions

    async def get_latest_bars(
        self,
        symbols: list[str],
        timeframe: str,
    ) -> dict[str, Bar]:
        bar_size = "1 day" if timeframe == "1D" else "1 hour"
        duration = "5 D" if timeframe == "1D" else "2 D"
        latest: dict[str, Bar] = {}

        for sym in symbols:
            contract = Stock(sym, "SMART", "USD")
            await self._ib.qualifyContractsAsync(contract)
            hist = await self._ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
                formatDate=2,
            )
            if not hist:
                continue
            raw = hist[-1]
            raw_dt = raw.date
            if isinstance(raw_dt, datetime):
                ts_utc = (
                    raw_dt.astimezone(timezone.utc)
                    if raw_dt.tzinfo is not None
                    else raw_dt.replace(tzinfo=NY_TZ).astimezone(timezone.utc)
                )
            else:
                ts_utc = datetime(raw_dt.year, raw_dt.month, raw_dt.day, 0, 0, tzinfo=timezone.utc)
            latest[sym] = Bar(
                symbol=sym,
                timeframe=timeframe,
                ts_utc=ts_utc,
                open=float(raw.open),
                high=float(raw.high),
                low=float(raw.low),
                close=float(raw.close),
                volume=float(raw.volume),
                adj_close=float(raw.close),
                is_us_rth=is_us_rth(ts_utc, timeframe),
                provider="ibkr_paper",
            )
        return latest

    async def submit_order(
        self,
        intent: OrderIntent,
        expected_price: float,
    ) -> BrokerOrderStatus:
        validate_ibkr_paper_port(self._port)
        contract = Stock(intent.symbol, "SMART", "USD")
        await self._ib.qualifyContractsAsync(contract)

        action = "BUY" if intent.side == "BUY" else "SELL"
        if intent.order_type == "LIMIT" and intent.limit_price is not None:
            order = LimitOrder(action, intent.quantity, intent.limit_price)
        else:
            order = MarketOrder(action, intent.quantity)

        trade = self._ib.placeOrder(contract, order)
        for _ in range(20):
            if trade.isDone():
                break
            await asyncio.sleep(0.1)

        raw_status = str(trade.orderStatus.status or "Submitted")
        avg_fill = float(trade.orderStatus.avgFillPrice or expected_price)
        filled_qty = float(trade.orderStatus.filled or intent.quantity)
        commission = sum(
            float(f.commissionReport.commission)
            for f in trade.fills
            if f.commissionReport is not None
        )

        status_map: dict[str, Literal["FILLED", "SUBMITTED", "PARTIAL", "CANCELLED", "REJECTED"]] = {
            "Filled": "FILLED",
            "Cancelled": "CANCELLED",
            "ApiCancelled": "CANCELLED",
            "Inactive": "REJECTED",
        }
        mapped = status_map.get(raw_status, "SUBMITTED")
        slip_ticks = (
            compute_adverse_slippage_ticks(intent.side, expected_price, avg_fill, self._tick_size)
            if mapped == "FILLED"
            else 0.0
        )

        return BrokerOrderStatus(
            order_id=intent.intent_id,
            broker_order_id=str(trade.order.orderId),
            symbol=intent.symbol,
            side=intent.side,
            qty=filled_qty,
            expected_price=expected_price,
            fill_price=avg_fill,
            slippage_ticks=slip_ticks,
            commission_usd=commission,
            status=mapped,
            ts_utc=datetime.now(timezone.utc),
            reason=intent.reason,
        )

    async def cancel_all_orders(self) -> int:
        open_trades = list(self._ib.openTrades())
        self._ib.reqGlobalCancel()
        return len(open_trades)

    async def flatten_all_positions(self) -> list[BrokerOrderStatus]:
        positions = await self.get_positions()
        results: list[BrokerOrderStatus] = []
        now_ts = datetime.now(timezone.utc)
        for sym, pos in sorted(positions.items()):
            if abs(pos.qty) <= 1e-12:
                continue
            side: Literal["BUY", "SELL"] = "SELL" if pos.qty > 0 else "BUY"
            intent = OrderIntent(
                intent_id=f"flatten-{sym}-{uuid.uuid4().hex[:8]}",
                strategy_id="kill_switch",
                symbol=sym,
                ts_utc=now_ts,
                side=side,
                quantity=abs(pos.qty),
                order_type="MARKET",
                reason="kill_switch_flatten",
            )
            res = await self.submit_order(intent, expected_price=pos.market_price or pos.avg_cost)
            results.append(res)
        return results
