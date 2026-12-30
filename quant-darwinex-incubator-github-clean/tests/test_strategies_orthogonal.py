from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from agents.analyst import AnalystAgent
from config.settings import Settings
from core.calendar import is_us_rth
from core.models import Bar
from scripts.run_step2_sim import run_simulation_loop
from strategies.intraday_breakout import (
    STRATEGY_ID as INTRADAY_BREAKOUT_ID,
    generate_intraday_breakout_signals,
)
from strategies.mean_reversion import generate_mean_reversion_signals


def _hourly_bar(
    ts: datetime,
    *,
    symbol: str = "SPY",
    o: float = 100.0,
    h: float = 101.0,
    l: float = 99.0,
    c: float = 100.5,
) -> Bar:
    return Bar(
        symbol=symbol,
        timeframe="1h",
        ts_utc=ts,
        open=o,
        high=h,
        low=l,
        close=c,
        volume=10_000.0,
        adj_close=c,
        is_us_rth=is_us_rth(ts, "1h"),
        provider="synthetic",
    )


def _daily_bar(
    ts: datetime,
    *,
    symbol: str = "TLT",
    o: float,
    h: float,
    l: float,
    c: float,
    adj_c: float | None = None,
) -> Bar:
    return Bar(
        symbol=symbol,
        timeframe="1D",
        ts_utc=ts,
        open=o,
        high=h,
        low=l,
        close=c,
        volume=100_000.0,
        adj_close=adj_c if adj_c is not None else c,
        is_us_rth=True,
        provider="synthetic",
    )


async def test_intraday_breakout_rth_only_eod_flat_and_gap_tolerance() -> None:
    bars: list[Bar] = []
    day = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    days_added = 0

    while days_added < 6:
        if day.weekday() < 5:
            bars.append(_hourly_bar(day + timedelta(hours=13, minutes=30), o=200.0, h=250.0, l=199.0, c=240.0))
            for hour_idx in range(7):
                if days_added == 4 and hour_idx in {2, 3}:
                    continue
                ts = day + timedelta(hours=14 + hour_idx, minutes=30)
                if days_added == 4 and hour_idx == 1:
                    bars.append(_hourly_bar(ts, o=101.0, h=110.0, l=100.5, c=109.0))
                elif days_added == 4 and hour_idx >= 4:
                    bars.append(_hourly_bar(ts, o=109.0, h=110.5, l=108.5, c=109.8))
                else:
                    bars.append(_hourly_bar(ts, o=100.0, h=101.0, l=99.0, c=100.2))
            bars.append(_hourly_bar(day + timedelta(hours=21, minutes=0), o=200.0, h=260.0, l=199.0, c=255.0))
            days_added += 1
        day += timedelta(days=1)

    signals = generate_intraday_breakout_signals(
        bars,
        lookback_bars=10,
        atr_window=5,
        stop_atr_mult=2.0,
    )

    input_rth_timestamps = {b.ts_utc for b in bars if b.is_us_rth}
    signal_timestamps = {s.ts_utc for s in signals}

    assert signal_timestamps == input_rth_timestamps
    assert all(is_us_rth(s.ts_utc, "1h") for s in signals)

    long_entries = [s for s in signals if s.reason == "breakout_long"]
    eod_flats = [s for s in signals if s.reason == "eod_flat"]
    assert len(long_entries) >= 1
    assert len(eod_flats) >= 1

    settings = Settings(
        UNIVERSE=["SPY"],
        BREAKOUT_LOOKBACK_BARS=10,
        BREAKOUT_ATR_WINDOW=5,
        INITIAL_CAPITAL_USD=10_000.0,
    )
    analyst = AnalystAgent(settings)
    rth_only_bars = [b for b in bars if b.is_us_rth]
    portfolio_signals = await analyst.evaluate(
        INTRADAY_BREAKOUT_ID, {"SPY": rth_only_bars}
    )
    sim = await run_simulation_loop(
        strategy_name=INTRADAY_BREAKOUT_ID,
        timeframe="1h",
        execution_bars_by_symbol={"SPY": rth_only_bars},
        signals=portfolio_signals,
        settings=settings,
    )

    assert sim.summary.total_trades >= 2
    for pt in sim.curve:
        if pt.ts_utc.hour == 20 and pt.ts_utc.minute == 30:
            assert pt.gross_exposure == 0.0
            assert pt.positions == {}


def test_mean_reversion_dividend_adjustment_prevents_false_signal() -> None:
    bars_adjusted: list[Bar] = []
    bars_unadjusted: list[Bar] = []
    cur_day = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    adj_price = 100.0
    created = 0

    while created < 155:
        if cur_day.weekday() < 5:
            if created == 145:
                step = 0.002
            else:
                step = 0.006 if created % 2 == 0 else -0.0059
            adj_price = adj_price * (1.0 + step)

            raw_close = adj_price / 0.92 if created < 145 else adj_price
            bars_adjusted.append(
                _daily_bar(
                    cur_day,
                    symbol="TLT",
                    o=raw_close,
                    h=raw_close * 1.003,
                    l=raw_close * 0.997,
                    c=raw_close,
                    adj_c=adj_price,
                )
            )
            bars_unadjusted.append(
                _daily_bar(
                    cur_day,
                    symbol="TLT",
                    o=raw_close,
                    h=raw_close * 1.003,
                    l=raw_close * 0.997,
                    c=raw_close,
                    adj_c=raw_close,
                )
            )
            created += 1
        cur_day += timedelta(days=1)

    signals_adj = generate_mean_reversion_signals(bars_adjusted)
    signals_raw = generate_mean_reversion_signals(bars_unadjusted)

    assert signals_adj[145].direction == "FLAT"
    assert signals_adj[145].reason != "mr_long_entry"
    assert signals_raw[145].metadata["rsi"] < 15.0


def test_mean_reversion_vol_regime_filter_and_max_hold_exit() -> None:
    bars_high_vol: list[Bar] = []
    cur_day = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < 155:
        if cur_day.weekday() < 5:
            if created < 130:
                step = 0.005 if created % 2 == 0 else -0.0049
            elif created < 150:
                step = 0.04 if created % 2 == 0 else -0.039
            else:
                step = -0.045
            price = price * (1.0 + step)
            bars_high_vol.append(
                _daily_bar(
                    cur_day,
                    symbol="SPY",
                    o=price,
                    h=price * 1.005,
                    l=price * 0.995,
                    c=price,
                    adj_c=price,
                )
            )
            created += 1
        cur_day += timedelta(days=1)

    high_vol_signals = generate_mean_reversion_signals(bars_high_vol)
    tail = high_vol_signals[150:]
    assert any(s.reason == "vol_regime_filtered" for s in tail)
    assert all(s.direction == "FLAT" for s in tail)

    bars_normal: list[Bar] = []
    cur_day = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < 155:
        if cur_day.weekday() < 5:
            if created < 140:
                step = 0.006 if created % 2 == 0 else -0.0059
            elif created in {140, 141}:
                step = -0.008
            else:
                step = -0.002
            price = price * (1.0 + step)
            bars_normal.append(
                _daily_bar(
                    cur_day,
                    symbol="SPY",
                    o=price,
                    h=price * 1.003,
                    l=price * 0.997,
                    c=price,
                    adj_c=price,
                )
            )
            created += 1
        cur_day += timedelta(days=1)

    normal_signals = generate_mean_reversion_signals(bars_normal, max_hold_days=5)
    entry_indices = [i for i, s in enumerate(normal_signals) if s.reason == "mr_long_entry"]
    assert len(entry_indices) >= 1
    first_entry = entry_indices[0]
    exit_sig = normal_signals[first_entry + 5]
    assert exit_sig.direction == "FLAT"
    assert exit_sig.reason == "mr_max_hold_exit"
