from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from core.models import AgentEvent, Bar
from core.storage import SQLiteStorage


def _make_bar(
    symbol: str = "SPY",
    timeframe: str = "1h",
    ts_utc: datetime | None = None,
    close: float = 502.5,
    volume: float = 100_000.0,
    is_us_rth: bool = True,
) -> Bar:
    return Bar(
        symbol=symbol,
        timeframe=timeframe,
        ts_utc=ts_utc or datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc),
        open=500.0,
        high=max(505.0, close),
        low=min(499.0, close),
        close=close,
        volume=volume,
        adj_close=close,
        is_us_rth=is_us_rth,
        provider="mock",
    )


async def test_wal_mode_enabled(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "wal_check.db")
    await storage.initialize()
    mode = await storage.get_journal_mode()
    assert mode == "wal"


async def test_idempotent_upsert_and_coverage(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "idempotent.db")
    await storage.initialize()

    t1 = datetime(2025, 1, 15, 13, 30, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc)
    t3 = datetime(2025, 1, 15, 15, 30, tzinfo=timezone.utc)

    initial_bars = [
        _make_bar(ts_utc=t1, close=500.0, is_us_rth=False),
        _make_bar(ts_utc=t2, close=501.0, is_us_rth=True),
        _make_bar(ts_utc=t3, close=502.0, is_us_rth=True),
    ]

    inserted = await storage.upsert_bars(initial_bars)
    assert inserted == 3

    duplicate_run = await storage.upsert_bars(initial_bars)
    assert duplicate_run == 3

    stored = await storage.get_bars("SPY", "1h")
    assert len(stored) == 3

    updated_bar = _make_bar(ts_utc=t2, close=509.75, volume=250_000.0, is_us_rth=True)
    await storage.upsert_bars([updated_bar])

    stored_after_update = await storage.get_bars("SPY", "1h")
    assert len(stored_after_update) == 3
    by_ts = {b.ts_utc: b for b in stored_after_update}
    assert by_ts[t2].close == 509.75
    assert by_ts[t2].volume == 250_000.0

    rth_only = await storage.get_bars("SPY", "1h", rth_only=True)
    assert len(rth_only) == 2

    coverage = await storage.get_coverage_summary()
    assert len(coverage) == 1
    row = coverage[0]
    assert row["symbol"] == "SPY"
    assert row["timeframe"] == "1h"
    assert row["total_bars"] == 3
    assert row["rth_bars"] == 2
    assert row["min_ts_utc"] == "2025-01-15T13:30:00Z"
    assert row["max_ts_utc"] == "2025-01-15T15:30:00Z"


async def test_log_event_and_ingestion_run(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "events.db")
    await storage.initialize()

    ts = datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc)
    await storage.upsert_bars([_make_bar(ts_utc=ts)])
    await storage.record_ingestion_run(
        run_id="run-001",
        started_at_utc=ts,
        finished_at_utc=ts,
        provider="mock",
        symbol="SPY",
        timeframe="1h",
        bars_fetched=2,
        bars_upserted=1,
        bars_rejected=1,
        min_ts_utc=ts,
        max_ts_utc=ts,
        status="SUCCESS",
        notes="test note",
    )
    event_id = await storage.log_event(
        AgentEvent(
            ts_utc=ts,
            agent="scout",
            level="INFO",
            event_type="TEST_EVENT",
            payload={"ok": True},
        )
    )
    assert event_id >= 1

    coverage = await storage.get_coverage_summary()
    assert coverage[0]["bars_rejected"] == 1
    assert coverage[0]["notes"] == "test note"
