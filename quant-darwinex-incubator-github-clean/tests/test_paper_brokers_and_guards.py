from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
import zmq

from brokers.ibkr_adapter import IBKRPaperAdapter
from brokers.mock_broker import MockPaperBroker
from brokers.mt5_zmq_adapter import MT5ZeroMQAdapter
from config.settings import Settings
from core.models import OrderIntent, format_utc_iso
from core.storage import SQLiteStorage
from runtime.orchestrator import PaperTradingOrchestrator


def test_ibkr_adapter_rejects_live_ports_and_accepts_paper_ports() -> None:
    with pytest.raises(ValueError, match="prohibido"):
        IBKRPaperAdapter(port=7496)

    with pytest.raises(ValueError, match="prohibido"):
        IBKRPaperAdapter(port=4001)

    with pytest.raises(ValueError, match="no permitido"):
        IBKRPaperAdapter(port=9999)

    tws_paper = IBKRPaperAdapter(port=7497)
    gw_paper = IBKRPaperAdapter(port=4002)
    assert tws_paper.port == 7497
    assert gw_paper.port == 4002


async def test_mt5_zmq_adapter_json_protocol_and_timeout() -> None:
    ctx = zmq.Context()
    rep = ctx.socket(zmq.REP)
    rep.setsockopt(zmq.LINGER, 0)
    rep.setsockopt(zmq.RCVTIMEO, 2000)
    bound_port = rep.bind_to_random_port("tcp://127.0.0.1")
    addr = f"tcp://127.0.0.1:{bound_port}"

    now_iso = format_utc_iso(datetime(2025, 2, 10, 15, 30, tzinfo=timezone.utc))

    def mock_ea_server() -> None:
        for _ in range(6):
            try:
                raw = rep.recv_string()
            except zmq.Again:
                break
            req = json.loads(raw)
            action = req["action"]
            if action == "PING":
                reply = {"ok": True, "ts_utc": now_iso}
            elif action == "ACCOUNT":
                reply = {
                    "ok": True,
                    "ts_utc": now_iso,
                    "equity": 10250.0,
                    "cash": 8250.0,
                    "buying_power": 15000.0,
                    "realized_pnl": 150.0,
                    "unrealized_pnl": 100.0,
                    "currency": "USD",
                }
            elif action == "POSITIONS":
                reply = {
                    "ok": True,
                    "positions": [
                        {
                            "symbol": "SPY",
                            "qty": 4.0,
                            "avg_cost": 500.0,
                            "market_price": 525.0,
                            "unrealized_pnl": 100.0,
                        }
                    ],
                }
            elif action == "BARS":
                reply = {
                    "ok": True,
                    "bars": [
                        {
                            "symbol": "SPY",
                            "timeframe": "1h",
                            "ts_utc": now_iso,
                            "open": 524.0,
                            "high": 526.0,
                            "low": 523.5,
                            "close": 525.0,
                            "volume": 50000.0,
                        }
                    ],
                }
            elif action == "ORDER":
                reply = {
                    "ok": True,
                    "broker_order_id": "mt5-9001",
                    "fill_price": float(req["expected_price"]) + 0.02,
                    "filled_qty": float(req["qty"]),
                    "commission_usd": 1.0,
                    "status": "FILLED",
                    "ts_utc": now_iso,
                }
            elif action == "CANCEL_ALL":
                reply = {"ok": True, "cancelled": 2}
            else:
                reply = {"ok": False, "error": "unknown"}
            rep.send_string(json.dumps(reply))

    server_thread = threading.Thread(target=mock_ea_server, daemon=True)
    server_thread.start()
    adapter = MT5ZeroMQAdapter(req_addr=addr, timeout_ms=1000, tick_size=0.01)
    try:
        await adapter.connect()
        assert await adapter.health_check() is True

        acct = await adapter.get_account_state()
        assert acct.equity == 10250.0

        pos = await adapter.get_positions()
        assert "SPY" in pos and pos["SPY"].qty == 4.0

        bars = await adapter.get_latest_bars(["SPY"], "1h")
        assert bars["SPY"].close == 525.0

        intent = OrderIntent(
            intent_id="ord-mt5-1",
            strategy_id="test",
            symbol="SPY",
            ts_utc=datetime(2025, 2, 10, 15, 30, tzinfo=timezone.utc),
            side="BUY",
            quantity=2.0,
        )
        fill = await adapter.submit_order(intent, expected_price=525.0)
        assert fill.status == "FILLED"
        assert fill.slippage_ticks == pytest.approx(2.0, abs=1e-6)

        cancelled = await adapter.cancel_all_orders()
        assert cancelled == 2
        server_thread.join(timeout=2.0)
    finally:
        await adapter.disconnect()
        rep.close(linger=0)
        ctx.destroy(linger=0)

    dead_adapter = MT5ZeroMQAdapter(req_addr="tcp://127.0.0.1:59997", timeout_ms=150)
    try:
        await dead_adapter.connect()
        assert await dead_adapter.health_check() is False
        with pytest.raises(TimeoutError):
            await dead_adapter.get_account_state()
    finally:
        await dead_adapter.disconnect()


async def test_orchestrator_blocks_ibkr_and_mt5_on_nogo_verdict(tmp_path: Path) -> None:
    db_file = tmp_path / "gate_lock.db"
    settings = Settings(DB_PATH=str(db_file), REQUIRE_GO_VERDICT=True)
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    ibkr_orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=IBKRPaperAdapter(port=7497),
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    with pytest.raises(PermissionError, match="ibkr_paper"):
        await ibkr_orch.run_cycles(max_cycles=1)

    mt5_orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=MT5ZeroMQAdapter(timeout_ms=200),
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    with pytest.raises(PermissionError, match="mt5_zmq"):
        await mt5_orch.run_cycles(max_cycles=1)

    mock_orch_no_flag = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=MockPaperBroker({}),
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=False,
        console_logs=False,
    )
    with pytest.raises(PermissionError, match="allow-nogo-smoke-test"):
        await mock_orch_no_flag.run_cycles(max_cycles=1)
