from __future__ import annotations

from datetime import datetime, timezone

from agents.filter import FilterAgent
from core.models import Bar


def _bar(
    ts: datetime,
    *,
    timeframe: str = "1D",
    open_p: float = 100.0,
    high_p: float = 105.0,
    low_p: float = 98.0,
    close_p: float = 102.0,
    volume: float = 1_000.0,
    adj_close: float | None = 102.0,
    is_us_rth: bool = True,
) -> Bar:
    return Bar(
        symbol="SPY",
        timeframe=timeframe,
        ts_utc=ts,
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        volume=volume,
        adj_close=adj_close,
        is_us_rth=is_us_rth,
        provider="mock",
    )


def test_rejects_corrupt_ohlcv_nan_negative_and_inconsistent() -> None:
    agent = FilterAgent()
    bars = [
        _bar(datetime(2025, 1, 13, tzinfo=timezone.utc)),
        _bar(datetime(2025, 1, 14, tzinfo=timezone.utc), open_p=float("nan")),
        _bar(datetime(2025, 1, 15, tzinfo=timezone.utc), volume=float("inf")),
        _bar(datetime(2025, 1, 16, tzinfo=timezone.utc), close_p=-10.0),
        _bar(datetime(2025, 1, 17, tzinfo=timezone.utc), open_p=100.0, high_p=99.0, low_p=95.0, close_p=98.0),
        _bar(datetime(2025, 1, 20, tzinfo=timezone.utc), open_p=100.0, high_p=105.0, low_p=101.0, close_p=103.0),
        _bar(datetime(2025, 1, 21, tzinfo=timezone.utc), volume=-1.0),
    ]

    valid, report = agent.audit(bars, symbol="SPY", timeframe="1D", provider="mock")
    assert len(valid) == 1
    assert report.bars_received == 7
    assert report.bars_valid == 1
    assert report.rejected_corrupt == 6
    assert report.bars_rejected == 6


def test_deduplicates_and_sorts_chronologically() -> None:
    agent = FilterAgent()
    t1 = datetime(2025, 1, 13, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 14, tzinfo=timezone.utc)
    t3 = datetime(2025, 1, 15, tzinfo=timezone.utc)

    bars = [
        _bar(t3, close_p=103.0, adj_close=103.0),
        _bar(t1, close_p=101.0, adj_close=101.0),
        _bar(t2, close_p=102.0, adj_close=102.0),
        _bar(t2, close_p=104.5, adj_close=104.5),
    ]

    valid, report = agent.audit(bars)
    assert [b.ts_utc for b in valid] == [t1, t2, t3]
    assert valid[1].close == 104.5
    assert report.duplicates_removed == 1
    assert report.bars_rejected == 1
    assert report.gaps_detected == 0


def test_detects_daily_and_intraday_rth_gaps() -> None:
    agent = FilterAgent()

    daily_bars = [
        _bar(datetime(2025, 1, 6, tzinfo=timezone.utc), timeframe="1D"),
        _bar(datetime(2025, 1, 7, tzinfo=timezone.utc), timeframe="1D"),
        _bar(datetime(2025, 1, 16, tzinfo=timezone.utc), timeframe="1D"),
    ]
    _, daily_report = agent.audit(daily_bars)
    assert daily_report.gaps_detected == 1
    assert len(daily_report.warnings) == 1

    hourly_bars = [
        _bar(datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc), timeframe="1h"),
        _bar(datetime(2025, 1, 15, 15, 30, tzinfo=timezone.utc), timeframe="1h"),
        _bar(datetime(2025, 1, 15, 18, 30, tzinfo=timezone.utc), timeframe="1h"),
        _bar(datetime(2025, 1, 16, 14, 30, tzinfo=timezone.utc), timeframe="1h"),
    ]
    _, hourly_report = agent.audit(hourly_bars)
    assert hourly_report.gaps_detected == 1
    assert "Hueco intradía RTH 1h" in hourly_report.warnings[0]
