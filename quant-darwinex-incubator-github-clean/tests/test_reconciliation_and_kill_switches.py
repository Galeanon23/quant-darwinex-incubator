from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from brokers.mock_broker import MockPaperBroker
from config.settings import Settings
from core.models import Bar, BrokerPosition, PaperSessionSummary
from core.storage import SQLiteStorage
from runtime.orchestrator import PaperTradingOrchestrator
from runtime.reconciler import StateReconciler


def _make_mr_trigger_bars(symbol: str = "SPY", n_days: int = 160) -> list[Bar]:
    bars: list[Bar] = []
    cur = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0

    while created < n_days:
        if cur.weekday() < 5:
            if created < 140:
                step = 0.006 if created % 2 == 0 else -0.0059
            elif created in {140, 141}:
                step = -0.012
            elif created == 142:
                step = -0.003
            else:
                step = 0.002 if created % 2 == 0 else -0.001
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


async def test_reconciliation_detects_drift_and_syncs_to_broker(tmp_path: Path) -> None:
    db_file = tmp_path / "recon.db"
    settings = Settings(DB_PATH=str(db_file), UNIVERSE=["SPY"])
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars = _make_mr_trigger_bars("SPY", n_days=30)
    broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=10)
    await broker.connect()

    now_ts = broker.current_ts
    session = PaperSessionSummary(
        session_id="recon-sess-1",
        started_at_utc=now_ts,
        updated_at_utc=now_ts,
        strategy_name="mean_reversion_1d",
        broker_mode="mock_paper",
        status="RUNNING",
        gate_verdict="NO-GO",
        is_smoke_test=True,
        initial_equity=10_000.0,
        current_equity=10_000.0,
        peak_equity=10_000.0,
        current_drawdown=0.0,
        cusum_s_neg=0.0,
        cycles_completed=1,
    )
    await storage.upsert_paper_session(session)
    await storage.replace_paper_positions(
        "recon-sess-1",
        {"SPY": BrokerPosition(symbol="SPY", qty=10.0, avg_cost=100.0, market_price=100.0)},
        now_ts,
    )

    broker.inject_external_position_drift("SPY", qty=16.0, avg_cost=100.0)
    reconciler = StateReconciler(settings)
    report = await reconciler.reconcile(
        session_id="recon-sess-1",
        broker=broker,
        storage=storage,
        ts_utc=now_ts,
    )
    assert report.has_drift is True
    assert report.synced_to_broker is True
    assert "SPY" in report.qty_drifts
    assert report.qty_drifts["SPY"]["local"] == 10.0
    assert report.qty_drifts["SPY"]["broker"] == 16.0

    synced_positions = await storage.get_paper_positions("recon-sess-1")
    assert synced_positions["SPY"].qty == 16.0


async def test_kill_switch_max_drawdown_flattens_and_blocks(tmp_path: Path) -> None:
    db_file = tmp_path / "ks_dd.db"
    settings = Settings(DB_PATH=str(db_file), UNIVERSE=["SPY"], PAPER_MAX_DRAWDOWN=0.15)
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars = _make_mr_trigger_bars("SPY", n_days=160)
    broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=140)
    orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    first = await orch.run_cycles(max_cycles=1, session_id="ks-dd-1")
    assert first.status == "COMPLETED"

    broker.advance_step()
    broker.inject_external_position_drift("SPY", qty=10.0, avg_cost=98.0)
    broker.inject_cash_shock(-2_500.0)

    summary = await orch.run_cycles(max_cycles=3, session_id="ks-dd-1")
    assert summary.status == "HALTED"
    assert "MAX_DRAWDOWN" in summary.halt_reason

    events = await storage.get_kill_switch_events(session_id="ks-dd-1")
    assert len(events) == 1
    assert events[0]["rule_name"] == "MAX_DRAWDOWN"
    assert await storage.get_paper_positions("ks-dd-1") == {}

    resumed = await orch.run_cycles(max_cycles=2, session_id="ks-dd-1")
    assert resumed.status == "HALTED"
    assert resumed.cycles_completed == summary.cycles_completed


async def test_kill_switch_anomalous_slippage(tmp_path: Path) -> None:
    db_file = tmp_path / "ks_slip.db"
    settings = Settings(DB_PATH=str(db_file), UNIVERSE=["SPY"], PAPER_MAX_SLIPPAGE_TICKS=4.5)
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars = _make_mr_trigger_bars("SPY", n_days=160)
    broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=140)
    broker.inject_slippage_ticks(6.5)

    orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    summary = await orch.run_cycles(max_cycles=5, session_id="ks-slip-1")
    assert summary.status == "HALTED"
    assert "ANOMALOUS_SLIPPAGE" in summary.halt_reason

    events = await storage.get_kill_switch_events(session_id="ks-slip-1")
    assert len(events) == 1
    assert events[0]["rule_name"] == "ANOMALOUS_SLIPPAGE"
    assert events[0]["observed_value"] > 4.5
    assert await storage.get_paper_positions("ks-slip-1") == {}


async def test_kill_switch_cusum_decay(tmp_path: Path) -> None:
    db_file = tmp_path / "ks_cusum.db"
    settings = Settings(
        DB_PATH=str(db_file),
        UNIVERSE=["SPY"],
        CUSUM_FREQUENCY="daily",
        PAPER_CUSUM_K=0.50,
        PAPER_CUSUM_H=5.0,
        PAPER_MAX_DRAWDOWN=0.50,
    )
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars: list[Bar] = []
    cur = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < 155:
        if cur.weekday() < 5:
            if created < 140:
                step = 0.006 if created % 2 == 0 else -0.0059
            elif created in {140, 141}:
                step = -0.012
            else:
                step = -0.020
            price = max(10.0, price * (1.0 + step))
            bars.append(
                Bar(
                    symbol="SPY",
                    timeframe="1D",
                    ts_utc=cur,
                    open=price,
                    high=price * 1.002,
                    low=price * 0.998,
                    close=price,
                    volume=100_000.0,
                    adj_close=price,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            created += 1
        cur += timedelta(days=1)

    broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=140)
    orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
        cusum_ref_mean=0.001,
        cusum_ref_std=0.0025,
    )
    summary = await orch.run_cycles(max_cycles=10, session_id="ks-cusum-1")
    assert summary.status == "HALTED"
    assert "CUSUM_DECAY" in summary.halt_reason

    events = await storage.get_kill_switch_events(session_id="ks-cusum-1")
    assert len(events) == 1
    assert events[0]["rule_name"] == "CUSUM_DECAY"
    assert events[0]["observed_value"] >= 5.0


async def test_kill_switch_stale_feed_and_disconnect(tmp_path: Path) -> None:
    db_file = tmp_path / "ks_feed.db"
    settings = Settings(
        DB_PATH=str(db_file),
        UNIVERSE=["SPY"],
        PAPER_MAX_FEED_STALE_MINUTES=90,
    )
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars = _make_mr_trigger_bars("SPY", n_days=150)

    stale_broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=140)
    stale_broker.inject_stale_feed_minutes(120)
    orch_stale = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=stale_broker,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    res_stale = await orch_stale.run_cycles(max_cycles=2, session_id="ks-stale-1")
    assert res_stale.status == "HALTED"
    assert "FEED_STALE_OR_DISCONNECTED" in res_stale.halt_reason

    disc_broker = MockPaperBroker({"SPY": bars}, initial_equity=10_000.0, start_step_index=140)
    disc_broker.inject_disconnect(True)
    orch_disc = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=disc_broker,
        strategy_name="mean_reversion_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    res_disc = await orch_disc.run_cycles(max_cycles=2, session_id="ks-disc-1")
    assert res_disc.status == "HALTED"
    assert "FEED_STALE_OR_DISCONNECTED" in res_disc.halt_reason
