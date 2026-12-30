from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import zmq

from brokers.base import PaperBrokerAdapter, compute_adverse_slippage_ticks
from core.calendar import is_us_rth
from core.models import (
    Bar,
    BrokerAccountState,
    BrokerOrderStatus,
    BrokerPosition,
    OrderIntent,
    parse_utc_iso,
)


class MT5ZeroMQAdapter(PaperBrokerAdapter):
    """Asynchronous ZeroMQ REQ/REP adapter for a MetaTrader 5 EA bridge.

    Uses non-blocking asyncio.to_thread calls over a pyzmq REQ socket with strict
    SNDTIMEO/RCVTIMEO timeouts for full Windows ProactorEventLoop compatibility.

    Expected JSON contract handled by the MT5 EA REP socket:
    - {"action": "PING"} -> {"ok": true, "ts_utc": "..."}
    - {"action": "ACCOUNT"} -> {"ok": true, "equity": float, "cash": float, "buying_power": float, "realized_pnl": float, "unrealized_pnl": float, "currency": "USD"}
    - {"action": "POSITIONS"} -> {"ok": true, "positions": [{"symbol": str, "qty": float, "avg_cost": float, "market_price": float, "unrealized_pnl": float}]}
    - {"action": "BARS", "symbols": [...], "timeframe": "1D"|"1h"} -> {"ok": true, "bars": [{"symbol": str, "timeframe": str, "ts_utc": str, "open": float, "high": float, "low": float, "close": float, "volume": float}]}
    - {"action": "ORDER", "order_id": str, "symbol": str, "side": "BUY"|"SELL", "qty": float, "order_type": str, "expected_price": float, "reason": str} -> {"ok": true, "broker_order_id": str, "fill_price": float, "commission_usd": float, "status": "FILLED"|"SUBMITTED"|"REJECTED", "ts_utc": str}
    - {"action": "CANCEL_ALL"} -> {"ok": true, "cancelled": int}
    - {"action": "FLATTEN"} -> {"ok": true, "orders": [...]}
    """

    mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"] = "mt5_zmq"

    def __init__(
        self,
        *,
        req_addr: str = "tcp://127.0.0.1:5555",
        sub_addr: str = "tcp://127.0.0.1:5556",
        timeout_ms: int = 5000,
        tick_size: float = 0.01,
    ) -> None:
        self._req_addr = req_addr
        self._sub_addr = sub_addr
        self._timeout_ms = timeout_ms
        self._tick_size = tick_size
        self._ctx: zmq.Context[Any] | None = None
        self._req_socket: zmq.Socket[Any] | None = None
        self._connected: bool = False
        self._lock = asyncio.Lock()

    def _create_req_socket(self) -> zmq.Socket[Any]:
        if self._ctx is None:
            self._ctx = zmq.Context()
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        sock.connect(self._req_addr)
        return sock

    def _reset_socket_sync(self) -> None:
        if self._req_socket is not None:
            self._req_socket.close(linger=0)
            self._req_socket = None
        if self._connected:
            self._req_socket = self._create_req_socket()

    def _connect_sync(self) -> None:
        if self._connected and self._req_socket is not None:
            return
        self._req_socket = self._create_req_socket()
        self._connected = True

    def _disconnect_sync(self) -> None:
        self._connected = False
        if self._req_socket is not None:
            self._req_socket.close(linger=0)
            self._req_socket = None
        if self._ctx is not None:
            self._ctx.destroy(linger=0)
            self._ctx = None

    def _rpc_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._connected or self._req_socket is None:
            self._connect_sync()
        assert self._req_socket is not None
        try:
            self._req_socket.send_string(json.dumps(payload, ensure_ascii=False))
            raw_reply = self._req_socket.recv_string()
        except zmq.Again as exc:
            self._reset_socket_sync()
            raise TimeoutError(
                f"MT5 ZeroMQ timeout ({self._timeout_ms}ms) esperando respuesta de {self._req_addr} "
                f"para acción '{payload.get('action')}'."
            ) from exc
        data: dict[str, Any] = json.loads(raw_reply)
        if not data.get("ok", False):
            raise RuntimeError(str(data.get("error", "MT5 ZeroMQ bridge returned error.")))
        return data

    async def connect(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._connect_sync)

    async def disconnect(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._disconnect_sync)

    async def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            return await asyncio.to_thread(self._rpc_sync, payload)

    async def health_check(self) -> bool:
        try:
            reply = await self._rpc({"action": "PING"})
            return bool(reply.get("ok", False))
        except (TimeoutError, RuntimeError, OSError, zmq.ZMQError):
            return False

    async def get_account_state(self) -> BrokerAccountState:
        data = await self._rpc({"action": "ACCOUNT"})
        ts = parse_utc_iso(str(data["ts_utc"])) if data.get("ts_utc") else datetime.now(timezone.utc)
        equity = float(data["equity"])
        cash = float(data.get("cash", equity))
        return BrokerAccountState(
            ts_utc=ts,
            equity=equity,
            cash=cash,
            buying_power=float(data.get("buying_power", cash)),
            realized_pnl=float(data.get("realized_pnl", 0.0)),
            unrealized_pnl=float(data.get("unrealized_pnl", 0.0)),
            currency=str(data.get("currency", "USD")),
        )

    async def get_positions(self) -> dict[str, BrokerPosition]:
        data = await self._rpc({"action": "POSITIONS"})
        out: dict[str, BrokerPosition] = {}
        for item in data.get("positions", []):
            qty = float(item["qty"])
            if abs(qty) <= 1e-12:
                continue
            sym = str(item["symbol"])
            out[sym] = BrokerPosition(
                symbol=sym,
                qty=qty,
                avg_cost=float(item["avg_cost"]),
                market_price=float(item["market_price"]),
                unrealized_pnl=float(item.get("unrealized_pnl", 0.0)),
            )
        return out

    async def get_latest_bars(
        self,
        symbols: list[str],
        timeframe: str,
    ) -> dict[str, Bar]:
        data = await self._rpc(
            {"action": "BARS", "symbols": symbols, "timeframe": timeframe}
        )
        bars: dict[str, Bar] = {}
        for item in data.get("bars", []):
            ts_utc = parse_utc_iso(str(item["ts_utc"]))
            tf = str(item.get("timeframe", timeframe))
            close_val = float(item["close"])
            sym = str(item["symbol"])
            bars[sym] = Bar(
                symbol=sym,
                timeframe=tf,
                ts_utc=ts_utc,
                open=float(item["open"]),
                high=float(item["high"]),
                low=float(item["low"]),
                close=close_val,
                volume=float(item["volume"]),
                adj_close=float(item.get("adj_close", close_val)),
                is_us_rth=is_us_rth(ts_utc, tf),
                provider="mt5_zmq",
            )
        return bars

    async def submit_order(
        self,
        intent: OrderIntent,
        expected_price: float,
    ) -> BrokerOrderStatus:
        data = await self._rpc(
            {
                "action": "ORDER",
                "order_id": intent.intent_id,
                "symbol": intent.symbol,
                "side": intent.side,
                "qty": intent.quantity,
                "order_type": intent.order_type,
                "limit_price": intent.limit_price,
                "expected_price": expected_price,
                "reason": intent.reason,
            }
        )
        fill_price = float(data.get("fill_price", expected_price))
        status_val = str(data.get("status", "FILLED"))
        ts = parse_utc_iso(str(data["ts_utc"])) if data.get("ts_utc") else datetime.now(timezone.utc)
        slip_ticks = (
            compute_adverse_slippage_ticks(intent.side, expected_price, fill_price, self._tick_size)
            if status_val == "FILLED"
            else 0.0
        )
        return BrokerOrderStatus(
            order_id=intent.intent_id,
            broker_order_id=str(data.get("broker_order_id", f"mt5-{uuid.uuid4().hex[:8]}")),
            symbol=intent.symbol,
            side=intent.side,
            qty=float(data.get("filled_qty", intent.quantity)),
            expected_price=expected_price,
            fill_price=fill_price,
            slippage_ticks=slip_ticks,
            commission_usd=float(data.get("commission_usd", 0.0)),
            status=status_val,
            ts_utc=ts,
            reason=intent.reason,
        )

    async def cancel_all_orders(self) -> int:
        data = await self._rpc({"action": "CANCEL_ALL"})
        return int(data.get("cancelled", 0))

    async def flatten_all_positions(self) -> list[BrokerOrderStatus]:
        data = await self._rpc({"action": "FLATTEN"})
        statuses: list[BrokerOrderStatus] = []
        for item in data.get("orders", []):
            side: Literal["BUY", "SELL"] = "BUY" if item["side"] == "BUY" else "SELL"
            exp_px = float(item.get("expected_price", item["fill_price"]))
            fill_px = float(item["fill_price"])
            ts = parse_utc_iso(str(item["ts_utc"])) if item.get("ts_utc") else datetime.now(timezone.utc)
            statuses.append(
                BrokerOrderStatus(
                    order_id=str(item.get("order_id", f"mt5-flat-{uuid.uuid4().hex[:8]}")),
                    broker_order_id=str(item.get("broker_order_id", "mt5-flat")),
                    symbol=str(item["symbol"]),
                    side=side,
                    qty=float(item["qty"]),
                    expected_price=exp_px,
                    fill_price=fill_px,
                    slippage_ticks=compute_adverse_slippage_ticks(
                        side, exp_px, fill_px, self._tick_size
                    ),
                    commission_usd=float(item.get("commission_usd", 0.0)),
                    status="FILLED",
                    ts_utc=ts,
                    reason="kill_switch_flatten",
                )
            )
        return statuses
