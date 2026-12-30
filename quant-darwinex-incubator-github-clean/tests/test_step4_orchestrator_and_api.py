from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from brokers.mock_broker import MockPaperBroker
from config.settings import Settings
from core.models import Bar
from core.storage import SQLiteStorage
from runtime.orchestrator import PaperTradingOrchestrator


def _make_series(symbol: str, n_days: int = 165) -> list[Bar]:
    bars: list[Bar] = []
    cur = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < n_days:
        if cur.weekday() < 5:
            if created < 140:
                step = 0.006 if created % 2 == 0 else -0.0059
            elif created in {141, 142}:
                step = -0.011
            elif created in {145, 146}:
                step = 0.012
            else:
                step = 0.003 if created % 2 == 0 else -0.002
            price = max(10.0, price * (1.0 + step))
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=cur,
                    open=price,
                    high=price * 1.003,
                    low=price * 0.997,
                    close=price,
                    volume=100_000.0,
                    adj_close=price,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            created += 1
        cur += timedelta(days=1)
    return bars


async def test_step4_orchestrator_resume_and_paper_api_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "step4_e2e.db"
    settings = Settings(DB_PATH=str(db_file), UNIVERSE=["SPY", "TLT"])
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars_map = {
        "SPY": _make_series("SPY", n_days=165),
        "TLT": _make_series("TLT", n_days=165),
    }

    broker_run1 = MockPaperBroker(
        bars_map,
        initial_equity=10_000.0,
        start_step_index=140,
    )
    orch1 = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker_run1,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    s1 = await orch1.run_cycles(max_cycles=6, session_id="e2e-paper-001")
    assert s1.status == "COMPLETED"
    assert s1.cycles_completed == 6
    assert s1.is_smoke_test is True

    persisted_pos = await storage.get_paper_positions("e2e-paper-001")
    broker_run2 = MockPaperBroker(
        bars_map,
        initial_equity=10_000.0,
        start_step_index=146,
    )
    broker_run2.restore_state(
        equity=s1.current_equity,
        positions=persisted_pos,
        step_index=146,
    )
    orch2 = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker_run2,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    s2 = await orch2.run_cycles(max_cycles=4, session_id="e2e-paper-001")
    assert s2.status == "COMPLETED"
    assert s2.cycles_completed == 10

    snaps = await storage.get_paper_equity_snapshots("e2e-paper-001")
    assert len(snaps) == 10

    app = create_app(settings)
    with TestClient(app) as client:
        status_resp = client.get("/api/v1/paper/status?strategy=mean_reversion_1d")
        assert status_resp.status_code == 200
        st_json = status_resp.json()
        assert st_json["latest_session"]["session_id"] == "e2e-paper-001"
        assert st_json["latest_session"]["cycles_completed"] == 10
        assert st_json["gatekeeper_lock"]["live_paper_allowed"] is False
        assert st_json["incubation_readiness"]["ready_for_darwinex_live"] is False

        ks_resp = client.get("/api/v1/paper/kill-switches")
        assert ks_resp.status_code == 200
        assert ks_resp.json()["count"] == 0

        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "/api/v1/paper/status" in root_resp.text
        assert "/api/v1/paper/kill-switches" in root_resp.text
