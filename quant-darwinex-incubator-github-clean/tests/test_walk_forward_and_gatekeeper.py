from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np

from config.settings import Settings
from core.models import Bar, PortfolioSnapshot, format_utc_iso
from validation.gatekeeper import Gatekeeper
from validation.metrics import (
    annualized_return,
    annualized_vol,
    max_drawdown,
    return_over_maxdd,
    sharpe_ratio,
    total_return,
)
from validation.walk_forward import (
    WalkForwardFoldResult,
    WalkForwardResult,
    build_walk_forward_splits,
    run_walk_forward,
)


def _make_white_noise_1d_bars(symbol: str, n_days: int, seed: int) -> list[Bar]:
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    cur = datetime(2022, 1, 3, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    count = 0

    while count < n_days:
        if cur.weekday() < 5:
            r = float(rng.normal(0.0, 0.009))
            o = price
            c = max(5.0, o * (1.0 + r))
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=cur,
                    open=o,
                    high=max(o, c) * 1.003,
                    low=min(o, c) * 0.997,
                    close=c,
                    volume=100_000.0,
                    adj_close=c,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            price = c
            count += 1
        cur += timedelta(days=1)

    return bars


def test_walk_forward_splits_enforce_chronology_and_embargo() -> None:
    all_days: list[date] = []
    cur = date(2022, 1, 3)
    while len(all_days) < 600:
        if cur.weekday() < 5:
            all_days.append(cur)
        cur += timedelta(days=1)

    splits, _, _, _, _ = build_walk_forward_splits(
        all_days,
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        warmup_days=126,
    )
    assert len(splits) >= 2

    idx_by_date = {d: i for i, d in enumerate(all_days)}
    for split in splits:
        assert split.train_start < split.train_end < split.test_start < split.test_end
        gap_trading_days = idx_by_date[split.test_start] - idx_by_date[split.train_end] - 1
        assert gap_trading_days >= 5

    for prev_s, next_s in zip(splits, splits[1:]):
        assert prev_s.test_end < next_s.test_start


async def test_gatekeeper_rejects_white_noise_as_no_go() -> None:
    settings = Settings(
        UNIVERSE=["SPY", "TLT"],
        WF_TRAIN_DAYS=180,
        WF_TEST_DAYS=45,
        WF_STEP_DAYS=45,
        WF_EMBARGO_DAYS=5,
        MC_NUM_SIMULATIONS=400,
    )
    bars_by_symbol = {
        "SPY": _make_white_noise_1d_bars("SPY", n_days=460, seed=301),
        "TLT": _make_white_noise_1d_bars("TLT", n_days=460, seed=302),
    }

    wf = await run_walk_forward("mean_reversion_1d", bars_by_symbol, settings)
    assert len(wf.folds) >= 2
    for f in wf.folds:
        assert f.train_end < f.test_start
        assert f.embargo_days >= settings.WF_EMBARGO_DAYS

    report = Gatekeeper(settings).evaluate_walk_forward(wf)
    assert report.verdict == "NO-GO"
    assert len(report.failed_gates) >= 1


def test_gatekeeper_issues_go_when_all_gates_pass() -> None:
    rng = np.random.default_rng(999)
    n_days = 320
    rets = [float(x) for x in rng.normal(0.0014, 0.0055, size=n_days)]
    base = datetime(2025, 1, 2, 0, 0, tzinfo=timezone.utc)
    ts_list = [format_utc_iso(base + timedelta(days=i)) for i in range(n_days)]

    eq = 10_000.0
    peak = eq
    curve = []
    for i, r in enumerate(rets):
        eq *= 1.0 + r
        peak = max(peak, eq)
        curve.append(
            PortfolioSnapshot(
                ts_utc=base + timedelta(days=i),
                equity=eq,
                cash=eq * 0.5,
                gross_exposure=0.5,
                net_exposure=0.5,
                vol_45d_annual=0.11,
                var_45d_1m=0.055,
                vol_scalar=1.0,
                drawdown=(eq / peak) - 1.0,
                positions={},
            )
        )

    oos_cagr = annualized_return(rets)
    wf = WalkForwardResult(
        strategy_name="synthetic_strong",
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        folds=(
            WalkForwardFoldResult(
                fold_index=0,
                train_start="2024-01-02",
                train_end="2024-12-20",
                test_start="2025-01-02",
                test_end="2025-11-17",
                embargo_days=5,
                selected_params={"default": True},
                is_cagr=oos_cagr * 1.1,
                is_sharpe=2.5,
                is_trades=50,
                oos_cagr=oos_cagr,
                oos_sharpe=sharpe_ratio(rets),
                oos_maxdd=max_drawdown(rets),
                oos_trades=45,
            ),
        ),
        n_trials_evaluated=4,
        trial_sr_std=None,
        is_cagr_mean=oos_cagr * 1.1,
        oos_total_return=total_return(rets),
        oos_cagr=oos_cagr,
        oos_annual_vol=annualized_vol(rets),
        oos_sharpe=sharpe_ratio(rets),
        oos_max_drawdown=max_drawdown(rets),
        oos_return_over_maxdd=return_over_maxdd(rets),
        wfe=oos_cagr / (oos_cagr * 1.1),
        oos_timestamps=tuple(ts_list),
        oos_daily_returns=tuple(rets),
        oos_curve=tuple(curve),
        oos_monthly_var_series=tuple(0.055 for _ in range(n_days)),
        is_baseline_mean=0.0012,
        is_baseline_std=0.0055,
        notes=(),
    )

    report = Gatekeeper(Settings(MC_NUM_SIMULATIONS=500)).evaluate_walk_forward(wf)
    assert report.verdict == "GO"
    assert report.failed_gates == ()
