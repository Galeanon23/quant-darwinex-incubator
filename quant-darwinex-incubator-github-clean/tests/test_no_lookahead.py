from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from agents.analyst import COMBINED_ORTHOGONAL_ID, AnalystAgent
from config.settings import Settings
from core.calendar import is_us_rth
from core.models import Bar
from core.risk_engine import DarwinexRiskEngine
from strategies.intraday_breakout import generate_intraday_breakout_portfolio
from strategies.mean_reversion import generate_mean_reversion_portfolio


def _make_synthetic_1h_bars(symbol: str, n_days: int, seed: int) -> list[Bar]:
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    price = 100.0 + seed * 10.0
    cur_day = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    days_created = 0

    while days_created < n_days:
        if cur_day.weekday() < 5:
            for hour_offset in range(7):
                ts = cur_day + timedelta(hours=14 + hour_offset, minutes=30)
                ret = float(rng.normal(0.0002, 0.006))
                open_p = price
                close_p = max(5.0, open_p * (1.0 + ret))
                high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.002))))
                low_p = min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.002))))
                bars.append(
                    Bar(
                        symbol=symbol,
                        timeframe="1h",
                        ts_utc=ts,
                        open=open_p,
                        high=high_p,
                        low=low_p,
                        close=close_p,
                        volume=50_000.0,
                        adj_close=close_p,
                        is_us_rth=is_us_rth(ts, "1h"),
                        provider="synthetic",
                    )
                )
                price = close_p
            days_created += 1
        cur_day += timedelta(days=1)

    return bars


def _make_synthetic_1d_bars(symbol: str, n_days: int, seed: int) -> list[Bar]:
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    price = 100.0 + seed * 15.0
    cur_day = datetime(2024, 6, 3, 0, 0, tzinfo=timezone.utc)
    days_created = 0

    while days_created < n_days:
        if cur_day.weekday() < 5:
            ret = float(rng.normal(0.0003, 0.011))
            open_p = price
            close_p = max(5.0, open_p * (1.0 + ret))
            high_p = max(open_p, close_p) * 1.005
            low_p = min(open_p, close_p) * 0.995
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=cur_day,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=200_000.0,
                    adj_close=close_p,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            price = close_p
            days_created += 1
        cur_day += timedelta(days=1)

    return bars


def _mutate_bars_after(bars: list[Bar], t_cut: datetime) -> list[Bar]:
    mutated: list[Bar] = []
    for idx, bar in enumerate(bars):
        if bar.ts_utc > t_cut:
            mult = 1.5 if idx % 2 == 0 else 0.5
            mutated.append(
                bar.model_copy(
                    update={
                        "open": bar.open * mult,
                        "high": bar.high * mult,
                        "low": bar.low * mult,
                        "close": bar.close * mult,
                        "adj_close": (bar.adj_close * mult) if bar.adj_close is not None else None,
                    }
                )
            )
        else:
            mutated.append(bar)
    return mutated


def test_intraday_breakout_strict_causal_invariance() -> None:
    orig = {
        "SPY": _make_synthetic_1h_bars("SPY", n_days=25, seed=1),
        "GLD": _make_synthetic_1h_bars("GLD", n_days=25, seed=2),
    }
    t_cut = orig["SPY"][90].ts_utc
    mutated = {sym: _mutate_bars_after(seq, t_cut) for sym, seq in orig.items()}

    sig_orig = [
        s for s in generate_intraday_breakout_portfolio(orig) if s.ts_utc <= t_cut
    ]
    sig_mut = [
        s for s in generate_intraday_breakout_portfolio(mutated) if s.ts_utc <= t_cut
    ]

    assert len(sig_orig) > 0
    assert sig_orig == sig_mut


def test_mean_reversion_strict_causal_invariance() -> None:
    orig = {
        "SPY": _make_synthetic_1d_bars("SPY", n_days=220, seed=11),
        "TLT": _make_synthetic_1d_bars("TLT", n_days=220, seed=12),
    }
    t_cut = orig["SPY"][175].ts_utc
    mutated = {sym: _mutate_bars_after(seq, t_cut) for sym, seq in orig.items()}

    sig_orig = [
        s for s in generate_mean_reversion_portfolio(orig) if s.ts_utc <= t_cut
    ]
    sig_mut = [
        s for s in generate_mean_reversion_portfolio(mutated) if s.ts_utc <= t_cut
    ]

    assert len(sig_orig) > 0
    assert sig_orig == sig_mut


async def test_combined_orthogonal_strict_causal_invariance() -> None:
    daily_orig = {
        "SPY": _make_synthetic_1d_bars("SPY", n_days=210, seed=21),
        "QQQ": _make_synthetic_1d_bars("QQQ", n_days=210, seed=22),
    }
    intraday_orig = {
        "SPY": _make_synthetic_1h_bars("SPY", n_days=20, seed=31),
        "QQQ": _make_synthetic_1h_bars("QQQ", n_days=20, seed=32),
    }

    t_cut = intraday_orig["SPY"][72].ts_utc
    cut_day_midnight = datetime(
        t_cut.year, t_cut.month, t_cut.day, 0, 0, tzinfo=timezone.utc
    )

    intraday_mut = {
        sym: _mutate_bars_after(seq, t_cut) for sym, seq in intraday_orig.items()
    }
    daily_mut = {
        sym: _mutate_bars_after(seq, cut_day_midnight - timedelta(days=1))
        for sym, seq in daily_orig.items()
    }

    analyst = AnalystAgent(Settings())
    comb_orig = [
        s
        for s in await analyst.evaluate(
            COMBINED_ORTHOGONAL_ID,
            intraday_orig,
            daily_bars_by_symbol=daily_orig,
        )
        if s.ts_utc <= t_cut
    ]
    comb_mut = [
        s
        for s in await analyst.evaluate(
            COMBINED_ORTHOGONAL_ID,
            intraday_mut,
            daily_bars_by_symbol=daily_mut,
        )
        if s.ts_utc <= t_cut
    ]

    assert len(comb_orig) > 0
    assert comb_orig == comb_mut


def test_darwinex_risk_engine_strict_causal_invariance() -> None:
    rng = np.random.default_rng(77)
    base_returns = [float(x) for x in rng.normal(0.0003, 0.01, size=120)]
    t_cut = 75

    mutated_returns = list(base_returns)
    for idx in range(t_cut + 1, len(mutated_returns)):
        mutated_returns[idx] = 0.50 if idx % 2 == 0 else -0.50

    engine = DarwinexRiskEngine()
    series_orig = engine.compute_causal_series(base_returns)
    series_mut = engine.compute_causal_series(mutated_returns)

    assert series_orig[: t_cut + 1] == series_mut[: t_cut + 1]
    assert series_orig[-1].vol_scalar != series_mut[-1].vol_scalar
