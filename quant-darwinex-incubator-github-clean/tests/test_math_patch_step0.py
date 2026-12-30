from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from brokers.mock_broker import MockPaperBroker
from config.settings import Settings
from core.models import Bar, PortfolioSnapshot, format_utc_iso
from core.risk_engine import DarwinexRiskEngine
from core.storage import SQLiteStorage
from runtime.kill_switch import KillSwitchGuard
from runtime.orchestrator import PaperTradingOrchestrator
from validation.cusum import compute_monthly_cusum_monitor
from validation.darwinia import simulate_darwinia_silver
from validation.dsr import (
    compute_deflated_sharpe_ratio,
    compute_probabilistic_sharpe_ratio,
)
from validation.gatekeeper import Gatekeeper
from validation.metrics import (
    annualized_return,
    annualized_vol,
    calmar_ratio,
    lag1_autocorrelation,
    max_drawdown,
    positive_calendar_years_ratio,
    recovery_factor,
    sharpe_ratio,
    total_return,
)
from validation.plateau import run_parametric_plateau_check
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult


def _make_monthly_daily_grid(monthly_returns: list[float], start_year: int = 2023) -> tuple[list[float], list[str]]:
    daily_rets: list[float] = []
    timestamps: list[str] = []
    year = start_year
    month = 1
    for m_ret in monthly_returns:
        days_in_m = 20
        d_ret = (1.0 + m_ret) ** (1.0 / days_in_m) - 1.0
        for d in range(1, days_in_m + 1):
            ts = datetime(year, month, min(d, 28), 0, 0, tzinfo=timezone.utc)
            daily_rets.append(float(d_ret))
            timestamps.append(format_utc_iso(ts))
        month += 1
        if month > 12:
            month = 1
            year += 1
    return daily_rets, timestamps


def test_excess_sharpe_over_bil_is_strictly_zero_for_cash_parked_strategy() -> None:
    rng = np.random.default_rng(101)
    bil_daily = [0.00018 + float(rng.normal(0.0, 0.00004)) for _ in range(504)]
    strategy_100pct_bil = list(bil_daily)

    raw_sharpe_illusory = sharpe_ratio(strategy_100pct_bil)
    assert raw_sharpe_illusory > 5.0

    excess_sharpe = sharpe_ratio(strategy_100pct_bil, risk_free_returns=bil_daily)
    assert excess_sharpe == 0.0

    dsr_cash = compute_deflated_sharpe_ratio(
        strategy_100pct_bil,
        n_trials=1,
        risk_free_returns=bil_daily,
    )
    assert dsr_cash.excess_return_used is True
    assert dsr_cash.sr_obs == 0.0
    assert dsr_cash.psr == 0.0
    assert dsr_cash.dsr == 0.0


def test_dsr_ar1_penalizes_positive_autocorrelation_and_psr_separates_edge_from_noise() -> None:
    rng = np.random.default_rng(202)
    n = 500
    eps = rng.normal(0.0, 0.005, size=n)
    ar1_series = np.zeros(n, dtype=np.float64)
    rho_true = 0.45
    drift = 0.0014
    for i in range(n):
        prev = ar1_series[i - 1] if i > 0 else drift
        ar1_series[i] = drift + rho_true * (prev - drift) + eps[i]

    rho_est = lag1_autocorrelation(ar1_series)
    assert rho_est > 0.30

    dsr_with_ar1 = compute_deflated_sharpe_ratio(
        ar1_series, n_trials=3, use_ar1_correction=True
    )
    dsr_no_ar1 = compute_deflated_sharpe_ratio(
        ar1_series, n_trials=3, use_ar1_correction=False
    )
    assert dsr_with_ar1.sr_obs > dsr_with_ar1.sr_star
    assert dsr_with_ar1.rho_ar1 == pytest.approx(rho_est, rel=1e-9)
    assert dsr_with_ar1.dsr < dsr_no_ar1.dsr
    assert dsr_with_ar1.psr < dsr_no_ar1.psr

    strong_edge = [float(x) for x in rng.normal(0.0012, 0.006, size=400)]
    psr_edge = compute_probabilistic_sharpe_ratio(strong_edge)
    assert psr_edge > 0.95

    white_noise = [float(x) for x in rng.normal(0.0, 0.008, size=400)]
    psr_noise = compute_probabilistic_sharpe_ratio(white_noise)
    assert psr_noise < 0.95


def test_monthly_winsorized_cusum_ignores_isolated_10sigma_outlier_and_catches_sustained_decay() -> None:
    ref_mu = 0.01
    ref_sd = 0.02

    outlier_months = [0.012, 0.008, 0.011, 0.010, -0.19, 0.012, 0.009]
    rets_out, ts_out = _make_monthly_daily_grid(outlier_months)
    res_out = compute_monthly_cusum_monitor(
        rets_out,
        ts_out,
        ref_mean_monthly=ref_mu,
        ref_std_monthly=ref_sd,
        k_red=0.25,
        h_red=3.5,
        k_yellow=0.15,
        h_yellow=2.5,
        winsor_sigma=3.0,
    )
    outlier_pt = res_out.points[4]
    assert outlier_pt.z_score == pytest.approx(-3.0, abs=1e-9)
    assert outlier_pt.s_neg == pytest.approx(2.75, abs=1e-9)
    assert outlier_pt.s_yellow == pytest.approx(2.85, abs=1e-9)
    assert outlier_pt.triggered is False
    assert outlier_pt.yellow_triggered is True
    assert res_out.red_triggers == 0
    assert res_out.yellow_triggers >= 1
    assert res_out.passed is True

    decay_months = [0.012, 0.008, -0.025, -0.025, -0.025, -0.025]
    rets_dec, ts_dec = _make_monthly_daily_grid(decay_months)
    res_dec = compute_monthly_cusum_monitor(
        rets_dec,
        ts_dec,
        ref_mean_monthly=ref_mu,
        ref_std_monthly=ref_sd,
        k_red=0.25,
        h_red=3.5,
        k_yellow=0.15,
        h_yellow=2.5,
        winsor_sigma=3.0,
    )
    assert res_dec.red_triggers >= 1
    assert res_dec.max_s_neg >= 3.5
    assert res_dec.active_status == "RED_HALT"
    assert res_dec.passed is False

    guard = KillSwitchGuard(Settings())
    status_y, _, s_yel, scale_y, _ = guard.evaluate_monthly_cusum(
        daily_returns=rets_out[: 5 * 20],
        timestamps=ts_out[: 5 * 20],
        ref_mean_monthly=ref_mu,
        ref_std_monthly=ref_sd,
    )
    assert status_y == "YELLOW_REDUCE_50"
    assert s_yel >= 2.5
    assert scale_y == 0.50

    status_r, s_red, _, scale_r, _ = guard.evaluate_monthly_cusum(
        daily_returns=rets_dec,
        timestamps=ts_dec,
        ref_mean_monthly=ref_mu,
        ref_std_monthly=ref_sd,
    )
    assert status_r == "RED_HALT"
    assert s_red >= 3.5
    assert scale_r == 0.0


def test_active_days_only_vol_targeting_prevents_leverage_explosion_on_sparse_strategy() -> None:
    rng = np.random.default_rng(303)
    target_active_vol = 0.16
    daily_active_sigma = target_active_vol / math.sqrt(252.0)

    n_days = 300
    daily_returns: list[float] = []
    gross_exposures: list[float] = []
    for i in range(n_days):
        if i % 5 == 0:
            daily_returns.append(float(rng.normal(0.0, daily_active_sigma)))
            gross_exposures.append(0.80)
        else:
            daily_returns.append(0.0)
            gross_exposures.append(0.0)

    engine_active = DarwinexRiskEngine(
        target_annual_vol=0.115,
        target_monthly_var_95=0.055,
        vol_window_days=45,
        max_gross_leverage=1.80,
        active_days_only=True,
    )
    engine_all_days = DarwinexRiskEngine(
        target_annual_vol=0.115,
        target_monthly_var_95=0.055,
        vol_window_days=45,
        max_gross_leverage=1.80,
        active_days_only=False,
    )

    m_active = engine_active.compute(daily_returns, gross_exposures=gross_exposures)
    m_all = engine_all_days.compute(daily_returns, gross_exposures=gross_exposures)

    assert m_active.active_observations == 45
    assert m_active.vol_45d_annual is not None
    assert 0.12 <= m_active.vol_45d_annual <= 0.21
    assert m_active.vol_scalar <= 1.0

    assert m_all.vol_45d_annual is not None
    assert m_all.vol_45d_annual < m_active.vol_45d_annual * 0.75
    assert m_all.vol_scalar > 1.25

    sparse_warmup = engine_active.compute(
        daily_returns[:50],
        gross_exposures=gross_exposures[:50],
        underlying_vol_annual=0.16,
    )
    assert sparse_warmup.is_warmup is True
    assert sparse_warmup.active_observations == 10
    assert sparse_warmup.vol_scalar <= 1.0


def test_parametric_plateau_check_passes_flat_ridge_and_fails_sharp_peak() -> None:
    flat = run_parametric_plateau_check(
        base_sharpe=1.00,
        neighbor_sharpes={"p_-20": 0.92, "p_+20": 0.88, "w_-20": 0.82, "w_+20": 0.95},
        max_drop_ratio=0.25,
    )
    assert flat.passed is True
    assert flat.worst_neighbor_sharpe == pytest.approx(0.82)
    assert flat.max_relative_drop == pytest.approx(0.18)

    overfit_peak = run_parametric_plateau_check(
        base_sharpe=1.20,
        neighbor_sharpes={"p_-20": 0.45, "p_+20": 0.90, "w_-20": 0.30, "w_+20": 1.05},
        max_drop_ratio=0.25,
    )
    assert overfit_peak.passed is False
    assert overfit_peak.max_relative_drop == pytest.approx(0.75)

    negative_neighbor = run_parametric_plateau_check(
        base_sharpe=0.80,
        neighbor_sharpes={"p_-20": -0.10, "p_+20": 0.75},
        max_drop_ratio=0.25,
    )
    assert negative_neighbor.passed is False


def test_darwinia_6m_weights_seniority_bonuses_and_gatekeeper_asset_class_profiles() -> None:
    m6_rets = [0.015, 0.015, 0.015, 0.015, 0.015, 0.018]
    d6, ts6 = _make_monthly_daily_grid(m6_rets, start_year=2025)
    res6 = simulate_darwinia_silver(d6, ts6, min_rating=75.0)
    assert res6.months_count == 6
    assert res6.seniority_bonus == 1.0
    expected_6 = min(
        100.0,
        0.67 * res6.score_5m_67pct
        + 0.22 * res6.score_1m_22pct
        + 0.11 * res6.score_dd6m_11pct
        + 1.0,
    )
    assert res6.latest_rating == pytest.approx(expected_6, abs=1e-6)
    assert res6.rating == pytest.approx(expected_6, abs=1e-6)

    d14, ts14 = _make_monthly_daily_grid([0.015] * 14, start_year=2024)
    res14 = simulate_darwinia_silver(d14, ts14, min_rating=75.0)
    assert res14.seniority_bonus == 2.0

    d24_raw, ts24 = _make_monthly_daily_grid([0.018] * 24, start_year=2023)
    d24 = [
        r + (0.004 if i % 2 == 0 else -0.004)
        for i, r in enumerate(d24_raw)
    ]
    res24 = simulate_darwinia_silver(d24, ts24, min_rating=75.0)
    assert res24.seniority_bonus == 3.0
    assert res24.rating >= 75.0
    assert res24.gold_recovery_factor > 2.5
    assert res24.gold_eligible is True

    rng = np.random.default_rng(808)
    n_days = 756
    base_pat = np.array([0.0046, -0.0018, 0.0042, -0.0020, 0.0038, -0.0024] * 126, dtype=np.float64)
    raw = base_pat + rng.normal(0.0, 0.0010, size=n_days)
    raw = (raw - float(np.mean(raw))) / float(np.std(raw, ddof=1))
    d_vol = 0.09 / math.sqrt(252.0)
    d_mean = (1.10 / math.sqrt(252.0)) * d_vol
    rets = [float(d_mean + x * d_vol) for x in raw]
    base_dt = datetime(2023, 1, 2, 0, 0, tzinfo=timezone.utc)
    ts_list = [format_utc_iso(base_dt + timedelta(days=i)) for i in range(n_days)]
    eq = 10_000.0
    peak = eq
    curve = []
    for i, r in enumerate(rets):
        eq *= 1.0 + r
        peak = max(peak, eq)
        curve.append(
            PortfolioSnapshot(
                ts_utc=base_dt + timedelta(days=i),
                equity=eq,
                cash=eq * 0.3,
                gross_exposure=0.7,
                net_exposure=0.7,
                vol_45d_annual=0.09,
                var_45d_1m=0.05,
                vol_scalar=1.0,
                drawdown=(eq / peak) - 1.0,
                positions={},
            )
        )

    cagr_val = annualized_return(rets)
    wf = WalkForwardResult(
        strategy_name="profile_consistency_test",
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        folds=(
            WalkForwardFoldResult(
                fold_index=0,
                train_start="2022-01-03",
                train_end="2022-12-30",
                test_start="2023-01-02",
                test_end="2025-12-20",
                embargo_days=5,
                selected_params={"k": 4},
                is_cagr=cagr_val * 1.2,
                is_sharpe=1.2,
                is_trades=40,
                oos_cagr=cagr_val,
                oos_sharpe=sharpe_ratio(rets),
                oos_maxdd=max_drawdown(rets),
                oos_trades=36,
            ),
        ),
        n_grid_candidates=2,
        n_trials_evaluated=2,
        trial_sr_std=None,
        is_cagr_mean=cagr_val * 1.2,
        oos_total_return=total_return(rets),
        oos_cagr=cagr_val,
        oos_annual_vol=annualized_vol(rets),
        oos_sharpe=sharpe_ratio(rets),
        oos_max_drawdown=max_drawdown(rets),
        oos_return_over_maxdd=recovery_factor(rets),
        oos_calmar=calmar_ratio(rets),
        oos_recovery_factor=recovery_factor(rets),
        positive_oos_years_ratio=positive_calendar_years_ratio(rets, ts_list),
        wfe=cagr_val / (cagr_val * 1.2),
        oos_timestamps=tuple(ts_list),
        oos_daily_returns=tuple(rets),
        oos_curve=tuple(curve),
        oos_monthly_var_series=tuple(0.05 for _ in range(n_days)),
        is_baseline_mean=d_mean,
        is_baseline_std=d_vol,
    )

    gk = Gatekeeper(Settings(MC_NUM_SIMULATIONS=400))
    pl_ok = run_parametric_plateau_check(wf.oos_sharpe, [wf.oos_sharpe * 0.90, wf.oos_sharpe * 0.85])

    rep_etf = gk.evaluate_walk_forward(wf, asset_class="etf_daily", plateau_result=pl_ok)
    rep_fx = gk.evaluate_walk_forward(wf, asset_class="fx_g10", profitable_assets_ratio=0.75)
    rep_port = gk.evaluate_walk_forward(wf, asset_class="portfolio_combined")

    assert rep_etf.calibrated_audit.profile == "etf_daily"
    assert rep_etf.verdict_calibrated == "GO"
    assert rep_fx.calibrated_audit.profile == "fx_g10"
    assert rep_fx.verdict_calibrated == "GO"
    assert rep_port.calibrated_audit.profile == "portfolio_combined"
    assert rep_port.verdict_calibrated == "NO-GO"
    assert "sharpe_oos" in rep_port.calibrated_audit.failed_gates


async def test_orchestrator_monthly_cusum_yellow_reduces_risk_without_halt(tmp_path: Path) -> None:
    db_file = tmp_path / "monthly_cusum_orch.db"
    settings = Settings(
        DB_PATH=str(db_file),
        UNIVERSE=["SPY"],
        CUSUM_FREQUENCY="monthly",
        PAPER_MAX_DRAWDOWN=0.50,
    )
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bars: list[Bar] = []
    cur = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < 150:
        if cur.weekday() < 5:
            step = 0.005 if created % 2 == 0 else -0.0048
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
        cusum_ref_mean=0.05,
        cusum_ref_std=0.01,
    )
    summary = await orch.run_cycles(max_cycles=3, session_id="monthly-yellow-1")
    assert summary.status == "COMPLETED"
    ks_events = await storage.get_kill_switch_events(session_id="monthly-yellow-1")
    assert any(e["severity"] == "WARNING" and e["action_taken"] == "REDUCE_RISK_50PCT" for e in ks_events)
