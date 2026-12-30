from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import numpy as np

from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.fx_backtester import FXBacktestResult, FXPortfolioBacktester
from core.models import (
    CFTCTFFRecord,
    FXBidAskBar,
    FXEquityIndexBar,
    FXMacroVolPoint,
    FXShortRatePoint,
)
from core.storage import SQLiteStorage
from strategies.fx_carry_momentum import (
    STRATEGY_ID as S3_ID,
    generate_fx_carry_momentum_weights,
)
from strategies.fx_cftc_tff import (
    STRATEGY_ID as S1_ID,
    generate_fx_cftc_tff_weights,
)
from strategies.fx_eom_london_fix import (
    STRATEGY_ID as S2_ID,
    generate_fx_eom_london_fix_signals,
)
from validation.cusum import MIN_MONTHLY_SIGMA_FLOOR, _compound_monthly_series
from validation.gatekeeper import Gatekeeper, ValidationReport
from validation.metrics import (
    annualized_return,
    max_drawdown,
    sharpe_ratio,
)
from validation.plateau import PlateauResult, run_parametric_plateau_check
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult

COMBO_S1_S3_ID = "fx_combo_s1_s3"
COMBO_S1_S2_S3_ID = "fx_combo_s1_s2_s3"
LIVE1K_BEST_ID = "fx_live1k_best"
FX_TRACK_NAME = "fx_g10"


@dataclass(frozen=True)
class FXCandidateAudit:
    strategy_name: str
    backtest: FXBacktestResult
    report: ValidationReport
    plateau: PlateauResult


def _build_fixed_canonical_wf_result(
    bt: FXBacktestResult,
    *,
    settings: Settings,
    cumulative_trials: int,
    canonical_params: dict[str, Any],
) -> WalkForwardResult:
    """Builds WalkForwardResult over the full fixed-canonical 8y FX curve without IS fitting."""
    n = len(bt.daily_returns)
    train_d = settings.WF_TRAIN_DAYS
    test_d = settings.WF_TEST_DAYS
    step_d = settings.WF_STEP_DAYS
    embargo_d = settings.WF_EMBARGO_DAYS

    folds: list[WalkForwardFoldResult] = []
    fold_idx = 0
    while True:
        tr_s = fold_idx * step_d
        tr_e = tr_s + train_d
        te_s = tr_e + embargo_d
        te_e = te_s + test_d
        if te_e > n:
            break
        is_r = bt.daily_returns[tr_s:tr_e]
        is_rf = bt.sofr_daily_returns[tr_s:tr_e]
        oos_r = bt.daily_returns[te_s:te_e]
        oos_rf = bt.sofr_daily_returns[te_s:te_e]

        te_start_iso = bt.timestamps[te_s][:10]
        te_end_iso = bt.timestamps[te_e - 1][:10]
        oos_trades = sum(
            1
            for tr in bt.trades
            if te_start_iso <= tr.ts_utc.strftime("%Y-%m-%d") <= te_end_iso
        )
        folds.append(
            WalkForwardFoldResult(
                fold_index=fold_idx,
                train_start=bt.timestamps[tr_s][:10],
                train_end=bt.timestamps[tr_e - 1][:10],
                test_start=te_start_iso,
                test_end=te_end_iso,
                embargo_days=embargo_d,
                selected_params=canonical_params,
                is_cagr=annualized_return(is_r),
                is_sharpe=sharpe_ratio(is_r, risk_free_returns=is_rf),
                is_trades=0,
                oos_cagr=annualized_return(oos_r),
                oos_sharpe=sharpe_ratio(oos_r, risk_free_returns=oos_rf),
                oos_maxdd=max_drawdown(oos_r),
                oos_trades=oos_trades,
            )
        )
        fold_idx += 1

    is_cagr_mean = float(np.mean([f.is_cagr for f in folds])) if folds else bt.cagr
    oos_cagr_folds = float(np.mean([f.oos_cagr for f in folds])) if folds else bt.cagr
    wfe_val = (oos_cagr_folds / is_cagr_mean) if is_cagr_mean > 0.0 else 0.0

    # Fold 0 monthly excess baseline for causal CUSUM reference
    is_m_mean: float | None = None
    is_m_std: float | None = None
    if n >= train_d:
        m_is = _compound_monthly_series(
            bt.daily_returns[:train_d],
            bt.timestamps[:train_d],
            bt.sofr_daily_returns[:train_d],
        )
        if len(m_is) >= 6:
            vals = np.asarray([r for _, r in m_is], dtype=np.float64)
            sd = float(np.std(vals, ddof=1))
            if sd >= MIN_MONTHLY_SIGMA_FLOOR:
                is_m_mean = max(float(np.mean(vals)), 0.0)
                is_m_std = sd

    return WalkForwardResult(
        strategy_name=bt.strategy_name,
        train_days=train_d,
        test_days=test_d,
        step_days=step_d,
        embargo_days=embargo_d,
        folds=tuple(folds),
        n_grid_candidates=1,
        n_trials_evaluated=max(1, int(cumulative_trials)),
        trial_sr_std=None,
        is_cagr_mean=is_cagr_mean,
        oos_total_return=bt.total_return,
        oos_cagr=bt.cagr,
        oos_annual_vol=bt.annual_vol,
        oos_sharpe=bt.sharpe_excess_sofr,
        oos_max_drawdown=bt.max_drawdown,
        oos_return_over_maxdd=bt.recovery_factor,
        oos_calmar=bt.calmar,
        oos_recovery_factor=bt.recovery_factor,
        positive_oos_years_ratio=bt.positive_years_ratio,
        wfe=wfe_val,
        oos_timestamps=bt.timestamps,
        oos_daily_returns=bt.daily_returns,
        oos_risk_free_returns=bt.sofr_daily_returns,
        excess_return_used=True,
        oos_curve=bt.curve,
        oos_monthly_var_series=bt.monthly_var_series,
        is_monthly_baseline_mean=is_m_mean,
        is_monthly_baseline_std=is_m_std,
        notes=(
            f"Configuración canónica fija (sin grid-search IS); pista track='{FX_TRACK_NAME}' "
            f"(N={cumulative_trials} ensayos acumulados).",
        ),
    )


def _compute_3x3_correlation(
    bt_s1: FXBacktestResult,
    bt_s2: FXBacktestResult,
    bt_s3: FXBacktestResult,
) -> dict[str, Any]:
    maps = [
        {ts[:10]: r for ts, r in zip(bt.timestamps, bt.daily_returns)}
        for bt in (bt_s1, bt_s2, bt_s3)
    ]
    common = sorted(set(maps[0].keys()) & set(maps[1].keys()) & set(maps[2].keys()))
    names = [S1_ID, S2_ID, S3_ID]
    mat = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    if len(common) >= 3:
        vecs = [np.array([m[d] for d in common], dtype=np.float64) for m in maps]
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                if float(np.std(vecs[i], ddof=1)) > 1e-12 and float(np.std(vecs[j], ddof=1)) > 1e-12:
                    c = float(np.corrcoef(vecs[i], vecs[j])[0, 1])
                    mat[i][j] = c if math.isfinite(c) else 0.0
    return {"names": names, "overlapping_days": len(common), "matrix": mat}


async def run_fx_step2_research(
    settings: Settings,
    *,
    console_logs: bool = True,
) -> dict[str, Any]:
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)

    bars_1d: dict[str, list[FXBidAskBar]] = {}
    bars_1h: dict[str, list[FXBidAskBar]] = {}
    for sym in settings.FX_ALL_PAIRS:
        bars_1d[sym] = await storage.load_fx_bars(sym, "1D")
        bars_1h[sym] = await storage.load_fx_bars(sym, "1h")
        if not bars_1d[sym]:
            raise RuntimeError(
                f"Faltan barras FX 1D para {sym} en SQLite WAL. Ejecute python -m scripts.ingest_fx_step1."
            )

    cftc_records: list[CFTCTFFRecord] = await storage.load_cftc_tff()
    rates_all: list[FXShortRatePoint] = await storage.load_fx_short_rates()
    rates_by_ccy: dict[str, list[FXShortRatePoint]] = {}
    for pt in rates_all:
        rates_by_ccy.setdefault(pt.currency, []).append(pt)

    vol_all: list[FXMacroVolPoint] = await storage.load_fx_macro_vol()
    vol_by_series: dict[str, list[FXMacroVolPoint]] = {}
    for pt in vol_all:
        vol_by_series.setdefault(pt.series_id, []).append(pt)

    eq_all: list[FXEquityIndexBar] = await storage.load_fx_equity_indices()
    indices_by_ccy: dict[str, list[FXEquityIndexBar]] = {}
    for b in eq_all:
        indices_by_ccy.setdefault(b.currency, []).append(b)

    primary_1d = {p: bars_1d[p] for p in settings.FX_PRIMARY_PAIRS}
    primary_1h = {p: bars_1h[p] for p in settings.FX_PRIMARY_PAIRS}

    await logger_agent.log(
        agent="fx_research",
        event_type="FX_STEP2_RESEARCH_STARTED",
        payload={
            "pairs": settings.FX_ALL_PAIRS,
            "continuous_equity": settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            "live_equity": settings.FX_SIM_LIVE_EQUITY_USD,
            "track": FX_TRACK_NAME,
        },
    )

    # Generate canonical sleeve signals (100% causal, zero look-ahead)
    s1_weights = generate_fx_cftc_tff_weights(primary_1d, cftc_records, settings=settings)
    s2_signals_16 = generate_fx_eom_london_fix_signals(
        primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, entry_hour_london=16
    )
    s2_signals_17 = generate_fx_eom_london_fix_signals(
        primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, entry_hour_london=17
    )
    s3_weights, s3_gates = generate_fx_carry_momentum_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        include_crosses=True,
    )

    backtester = FXPortfolioBacktester(settings)
    stress_backtester = FXPortfolioBacktester(settings, stress_markup_annual=0.0125)

    bt_s1 = backtester.run(
        strategy_name=S1_ID,
        bars_1d_by_symbol=primary_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S1_ID: s1_weights},
        bars_1h_by_symbol=primary_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )
    bt_s2_16 = backtester.run(
        strategy_name=S2_ID,
        bars_1d_by_symbol=primary_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=primary_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
        apply_vol_targeting=False,
    )
    bt_s2_17 = backtester.run(
        strategy_name=f"{S2_ID}_lon17",
        bars_1d_by_symbol=primary_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={},
        intraday_signals=s2_signals_17,
        bars_1h_by_symbol=primary_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
        apply_vol_targeting=False,
    )
    bt_s3 = backtester.run(
        strategy_name=S3_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S3_ID: s3_weights},
        bars_1h_by_symbol=bars_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    bt_combo_13 = backtester.run(
        strategy_name=COMBO_S1_S3_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S1_ID: s1_weights, S3_ID: s3_weights},
        sleeve_allocations={S1_ID: 0.50, S3_ID: 0.50},
        bars_1h_by_symbol=bars_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )
    bt_combo_123 = backtester.run(
        strategy_name=COMBO_S1_S2_S3_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S1_ID: s1_weights, S3_ID: s3_weights},
        sleeve_allocations={S1_ID: 0.40, S3_ID: 0.40},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=0.20,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    best_is_123 = bt_combo_123.sharpe_excess_sofr >= bt_combo_13.sharpe_excess_sofr
    best_combo_label = COMBO_S1_S2_S3_ID if best_is_123 else COMBO_S1_S3_ID

    bt_live1k = backtester.run(
        strategy_name=LIVE1K_BEST_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S1_ID: s1_weights, S3_ID: s3_weights},
        sleeve_allocations=(
            {S1_ID: 0.40, S3_ID: 0.40} if best_is_123 else {S1_ID: 0.50, S3_ID: 0.50}
        ),
        intraday_signals=s2_signals_16 if best_is_123 else (),
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=0.20 if best_is_123 else 0.0,
        initial_equity=settings.FX_SIM_LIVE_EQUITY_USD,
        micro_lot_cap=True,
    )

    bt_stress_125 = stress_backtester.run(
        strategy_name=f"{best_combo_label}_stress125",
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={S1_ID: s1_weights, S3_ID: s3_weights},
        sleeve_allocations=(
            {S1_ID: 0.40, S3_ID: 0.40} if best_is_123 else {S1_ID: 0.50, S3_ID: 0.50}
        ),
        intraday_signals=s2_signals_16 if best_is_123 else (),
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=0.20 if best_is_123 else 0.0,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    # ±20% structural parametric plateau evaluations (deterministic, zero selection)
    s1_nb_z_lo = generate_fx_cftc_tff_weights(
        primary_1d, cftc_records, settings=settings, zscore_threshold=0.60
    )
    s1_nb_z_hi = generate_fx_cftc_tff_weights(
        primary_1d, cftc_records, settings=settings, zscore_threshold=0.90
    )
    s1_nb_w_lo = generate_fx_cftc_tff_weights(
        primary_1d, cftc_records, settings=settings, smooth_weeks=3, innovation_weeks=3
    )
    s1_nb_w_hi = generate_fx_cftc_tff_weights(
        primary_1d, cftc_records, settings=settings, smooth_weeks=5, innovation_weeks=5
    )

    pl_s1 = run_parametric_plateau_check(
        bt_s1.sharpe_excess_sofr,
        {
            "z_-20pct": backtester.run(
                strategy_name=f"{S1_ID}_zlo",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S1_ID: s1_nb_z_lo},
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "z_+20pct": backtester.run(
                strategy_name=f"{S1_ID}_zhi",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S1_ID: s1_nb_z_hi},
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "wk_-20pct": backtester.run(
                strategy_name=f"{S1_ID}_wlo",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S1_ID: s1_nb_w_lo},
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "wk_+20pct": backtester.run(
                strategy_name=f"{S1_ID}_whi",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S1_ID: s1_nb_w_hi},
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
        },
        neighbor_params={
            "z_-20pct": {"z_thresh": 0.60},
            "z_+20pct": {"z_thresh": 0.90},
            "wk_-20pct": {"smooth_weeks": 3, "innov_weeks": 3},
            "wk_+20pct": {"smooth_weeks": 5, "innov_weeks": 5},
        },
    )

    pl_s2 = run_parametric_plateau_check(
        bt_s2_16.sharpe_excess_sofr,
        {
            "eq_-20pct": backtester.run(
                strategy_name=f"{S2_ID}_eqlo",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={},
                intraday_signals=generate_fx_eom_london_fix_signals(
                    primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, min_eq_diff=0.016
                ),
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
                apply_vol_targeting=False,
            ).sharpe_excess_sofr,
            "eq_+20pct": backtester.run(
                strategy_name=f"{S2_ID}_eqhi",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={},
                intraday_signals=generate_fx_eom_london_fix_signals(
                    primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, min_eq_diff=0.024
                ),
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
                apply_vol_targeting=False,
            ).sharpe_excess_sofr,
            "atr_-20pct": backtester.run(
                strategy_name=f"{S2_ID}_atrlo",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={},
                intraday_signals=generate_fx_eom_london_fix_signals(
                    primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, prefix_atr_mult=0.40
                ),
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
                apply_vol_targeting=False,
            ).sharpe_excess_sofr,
            "atr_+20pct": backtester.run(
                strategy_name=f"{S2_ID}_atrhi",
                bars_1d_by_symbol=primary_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={},
                intraday_signals=generate_fx_eom_london_fix_signals(
                    primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, prefix_atr_mult=0.60
                ),
                bars_1h_by_symbol=primary_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
                apply_vol_targeting=False,
            ).sharpe_excess_sofr,
        },
        neighbor_params={
            "eq_-20pct": {"min_eq_diff": 0.016},
            "eq_+20pct": {"min_eq_diff": 0.024},
            "atr_-20pct": {"prefix_atr_mult": 0.40},
            "atr_+20pct": {"prefix_atr_mult": 0.60},
        },
    )

    s3_nb_win_lo, _ = generate_fx_carry_momentum_weights(
        bars_1d, rates_by_ccy, vol_by_series, usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings, rate_change_window=50, mom_window=50,
    )
    s3_nb_win_hi, _ = generate_fx_carry_momentum_weights(
        bars_1d, rates_by_ccy, vol_by_series, usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings, rate_change_window=76, mom_window=76,
    )
    s3_nb_veto_lo, _ = generate_fx_carry_momentum_weights(
        bars_1d, rates_by_ccy, vol_by_series, usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings, min_rate_diff=0.0128,
    )
    s3_nb_veto_hi, _ = generate_fx_carry_momentum_weights(
        bars_1d, rates_by_ccy, vol_by_series, usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings, min_rate_diff=0.0192,
    )

    pl_s3 = run_parametric_plateau_check(
        bt_s3.sharpe_excess_sofr,
        {
            "win_-20pct": backtester.run(
                strategy_name=f"{S3_ID}_wlo",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S3_ID: s3_nb_win_lo},
                bars_1h_by_symbol=bars_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "win_+20pct": backtester.run(
                strategy_name=f"{S3_ID}_whi",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S3_ID: s3_nb_win_hi},
                bars_1h_by_symbol=bars_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "veto_-20pct": backtester.run(
                strategy_name=f"{S3_ID}_vlo",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S3_ID: s3_nb_veto_lo},
                bars_1h_by_symbol=bars_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
            "veto_+20pct": backtester.run(
                strategy_name=f"{S3_ID}_vhi",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={S3_ID: s3_nb_veto_hi},
                bars_1h_by_symbol=bars_1h,
                initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
            ).sharpe_excess_sofr,
        },
        neighbor_params={
            "win_-20pct": {"mom_window": 50, "rate_change_window": 50},
            "win_+20pct": {"mom_window": 76, "rate_change_window": 76},
            "veto_-20pct": {"min_rate_diff": 0.0128},
            "veto_+20pct": {"min_rate_diff": 0.0192},
        },
    )

    def _combo_plateau(
        base_bt: FXBacktestResult,
        allocs: dict[str, float],
        use_s2: bool,
        live_cap: bool,
    ) -> PlateauResult:
        eq = settings.FX_SIM_LIVE_EQUITY_USD if live_cap else settings.FX_SIM_CONTINUOUS_EQUITY_USD
        nb_map = {
            "s1_z_-20pct": ({S1_ID: s1_nb_z_lo, S3_ID: s3_weights}, {"s1_z_thresh": 0.60}),
            "s1_z_+20pct": ({S1_ID: s1_nb_z_hi, S3_ID: s3_weights}, {"s1_z_thresh": 0.90}),
            "s3_win_-20pct": ({S1_ID: s1_weights, S3_ID: s3_nb_win_lo}, {"s3_win": 50}),
            "s3_win_+20pct": ({S1_ID: s1_weights, S3_ID: s3_nb_win_hi}, {"s3_win": 76}),
        }
        sharpes: dict[str, float] = {}
        params: dict[str, dict[str, Any]] = {}
        for lbl, (sw_map, p_dict) in nb_map.items():
            nb_bt = backtester.run(
                strategy_name=f"{base_bt.strategy_name}_{lbl}",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date=sw_map,
                sleeve_allocations=allocs,
                intraday_signals=s2_signals_16 if use_s2 else (),
                bars_1h_by_symbol=bars_1h,
                intraday_allocation=0.20 if use_s2 else 0.0,
                initial_equity=eq,
                micro_lot_cap=live_cap,
            )
            sharpes[lbl] = nb_bt.sharpe_excess_sofr
            params[lbl] = p_dict
        return run_parametric_plateau_check(
            base_bt.sharpe_excess_sofr, sharpes, neighbor_params=params
        )

    pl_c13 = _combo_plateau(bt_combo_13, {S1_ID: 0.50, S3_ID: 0.50}, False, False)
    pl_c123 = _combo_plateau(bt_combo_123, {S1_ID: 0.40, S3_ID: 0.40}, True, False)
    pl_live1k = _combo_plateau(
        bt_live1k,
        {S1_ID: 0.40, S3_ID: 0.40} if best_is_123 else {S1_ID: 0.50, S3_ID: 0.50},
        best_is_123,
        True,
    )

    gatekeeper = Gatekeeper(settings)
    candidates: list[tuple[FXBacktestResult, PlateauResult, dict[str, Any]]] = [
        (bt_s1, pl_s1, {"sleeve": "s1_cftc_tff", "z_thresh": settings.FX_TFF_ZSCORE_THRESHOLD}),
        (bt_s2_16, pl_s2, {"sleeve": "s2_eom_fix", "entry_hour_london": 16, "wmr_bps": settings.FX_EOM_WMR_EXTRA_SLIPPAGE_BPS}),
        (bt_s3, pl_s3, {"sleeve": "s3_carry_mom", "veto_bps": 160, "include_crosses": True}),
        (bt_combo_13, pl_c13, {"sleeves": ["s1", "s3"], "weights": [0.50, 0.50], "equity": 10000}),
        (bt_combo_123, pl_c123, {"sleeves": ["s1", "s2", "s3"], "weights": [0.40, 0.20, 0.40], "equity": 10000}),
        (
            bt_live1k,
            pl_live1k,
            {
                "base_combo": best_combo_label,
                "equity": 1000,
                "micro_lot_cap": True,
                "circuit_breaker_usd": settings.FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD,
            },
        ),
    ]

    # Isolated FX G10 research trial counter (zero contamination from etf_legacy=20)
    fx_trials_existing = await storage.get_research_trials(track=FX_TRACK_NAME)
    cand_names = {bt.strategy_name for bt, _, _ in candidates}
    prior_fx_trials = sum(
        int(row["n_grid_candidates"])
        for row in fx_trials_existing
        if str(row["strategy_name"]) not in cand_names
    )

    audits: list[FXCandidateAudit] = []
    cum_fx_trials = prior_fx_trials

    for bt, pl_res, c_params in candidates:
        cum_fx_trials += 1
        wf = _build_fixed_canonical_wf_result(
            bt,
            settings=settings,
            cumulative_trials=cum_fx_trials,
            canonical_params=c_params,
        )
        rep = gatekeeper.evaluate_walk_forward(
            wf,
            val_id=f"val-{bt.strategy_name}",
            asset_class="fx_g10",
            plateau_result=pl_res,
            profitable_assets_ratio=bt.profitable_pairs_ratio,
        )
        await storage.save_validation_report(rep)
        await storage.record_research_trial(
            trial_id=f"trial-{bt.strategy_name}",
            created_at_utc=datetime.now(timezone.utc),
            strategy_name=bt.strategy_name,
            commission_model="darwinex_fx_0.50bps",
            deadband_enabled=True,
            n_grid_candidates=1,
            cumulative_trials=cum_fx_trials,
            verdict=rep.verdict_calibrated,
            notes=(
                f"val_id={rep.val_id}; track={FX_TRACK_NAME}; "
                f"sr_exc_sofr={bt.sharpe_excess_sofr:.3f}; calmar={bt.calmar:.3f}; "
                f"rec_fac={bt.recovery_factor:.2f}; pairs_pos={bt.profitable_pairs_ratio:.2f}; "
                f"verdict_fx_g10={rep.verdict_calibrated}"
            ),
            track=FX_TRACK_NAME,
        )
        await logger_agent.log(
            agent="gatekeeper",
            event_type="FX_STEP2_VALIDATION_VERDICT",
            level="INFO" if rep.verdict_calibrated == "GO" else "WARNING",
            payload={
                "val_id": rep.val_id,
                "strategy_name": bt.strategy_name,
                "track": FX_TRACK_NAME,
                "cumulative_fx_trials": cum_fx_trials,
                "sharpe_excess_sofr": round(bt.sharpe_excess_sofr, 4),
                "calmar": round(bt.calmar, 4),
                "recovery_factor": round(bt.recovery_factor, 4),
                "psr": round(rep.dsr.psr, 4),
                "dsr_ar1": round(rep.dsr.dsr, 4),
                "profitable_pairs_ratio": round(bt.profitable_pairs_ratio, 4),
                "plateau_passed": pl_res.passed,
                "darwinia_6m": round(rep.darwinia.rating, 2),
                "cusum_status": rep.cusum.active_status,
                "verdict_fx_g10": rep.verdict_calibrated,
                "failed_fx_g10": list(rep.calibrated_audit.failed_gates),
            },
        )
        audits.append(
            FXCandidateAudit(
                strategy_name=bt.strategy_name,
                backtest=bt,
                report=rep,
                plateau=pl_res,
            )
        )

    corr_3x3 = _compute_3x3_correlation(bt_s1, bt_s2_16, bt_s3)
    gate_counts = {
        "GREEN": sum(1 for g in s3_gates.values() if g.state == "GREEN"),
        "AMBER": sum(1 for g in s3_gates.values() if g.state == "AMBER"),
        "RED": sum(1 for g in s3_gates.values() if g.state == "RED"),
    }

    await logger_agent.log(
        agent="fx_research",
        event_type="FX_STEP2_RESEARCH_COMPLETED",
        payload={
            "track": FX_TRACK_NAME,
            "cumulative_fx_trials": cum_fx_trials,
            "best_combo": best_combo_label,
            "s3_gate_state_days": gate_counts,
        },
    )

    return {
        "audits": audits,
        "corr_3x3": corr_3x3,
        "bt_s2_17": bt_s2_17,
        "bt_stress_125": bt_stress_125,
        "best_combo_label": best_combo_label,
        "gate_counts": gate_counts,
        "cumulative_fx_trials": cum_fx_trials,
    }


def format_fx_step2_report(result: dict[str, Any]) -> str:
    audits: Sequence[FXCandidateAudit] = result["audits"]
    corr = result["corr_3x3"]
    bt_s2_17: FXBacktestResult = result["bt_s2_17"]
    bt_stress: FXBacktestResult = result["bt_stress_125"]
    gate_counts: dict[str, int] = result["gate_counts"]

    lines: list[str] = []
    lines.append(
        f"1. MATRIZ DE CORRELACION DIARIA ENTRE LOS 3 SLEEVES (n={corr['overlapping_days']} dias):"
    )
    names = corr["names"]
    mat = corr["matrix"]
    lines.append(f"{'':20s}  {names[0]:>16s}  {names[1]:>16s}  {names[2]:>16s}")
    for i in range(3):
        lines.append(
            f"{names[i]:20s}  {mat[i][0]:+16.4f}  {mat[i][1]:+16.4f}  {mat[i][2]:+16.4f}"
        )
    lines.append(
        f"Compuerta Macro 3-Estados Sleeve 3 (dias): GREEN={gate_counts['GREEN']}, "
        f"AMBER={gate_counts['AMBER']}, RED={gate_counts['RED']}"
    )
    lines.append("")

    lines.append("2. TABLA FORENSE DE COSTOS, SWAPS Y ATRIBUCION (2019-01 .. 2026-12, DARWINEX FX):")
    c_hdr = (
        "STRATEGY",
        "EQ0($)",
        "PRICE($)",
        "SWAP($)",
        "COMM($)",
        "SPRD($)",
        "NET($)",
        "RET%",
        "CAGR%",
        "VOL%",
        "TRADES",
        "TURN/Y",
        "PAIRS+",
        "YRS+",
        "MINEQ($)",
    )
    all_bts = [a.backtest for a in audits] + [bt_s2_17, bt_stress]
    c_rows = [
        (
            b.strategy_name,
            f"{b.initial_equity:,.0f}",
            f"{b.gross_price_pnl_usd:+,.2f}",
            f"{b.net_swap_pnl_usd:+,.2f}",
            f"{b.total_commission_usd:,.2f}",
            f"{b.estimated_spread_cost_usd:,.2f}",
            f"{b.net_pnl_usd:+,.2f}",
            f"{b.total_return * 100.0:+.2f}%",
            f"{b.cagr * 100.0:+.2f}%",
            f"{b.annual_vol * 100.0:.2f}%",
            str(b.total_trades),
            f"{b.annualized_turnover:.1f}x",
            f"{b.profitable_pairs_ratio * 100.0:.0f}%",
            f"{b.positive_years_ratio * 100.0:.0f}%",
            f"{b.min_equity_usd:,.2f}",
        )
        for b in all_bts
    ]
    cw = [max(len(c_hdr[i]), *(len(r[i]) for r in c_rows)) for i in range(len(c_hdr))]
    lines.append(
        "  ".join(
            c_hdr[i].ljust(cw[i]) if i == 0 else c_hdr[i].rjust(cw[i])
            for i in range(len(c_hdr))
        )
    )
    for r in c_rows:
        lines.append(
            "  ".join(
                r[i].ljust(cw[i]) if i == 0 else r[i].rjust(cw[i])
                for i in range(len(c_hdr))
            )
        )

    lines.append("")
    lines.append(
        f"3. AUDITORIA CALIBRADA fx_g10 (EXCESO SOBRE SOFR · PISTA track='{FX_TRACK_NAME}', "
        f"N={result['cumulative_fx_trials']}/15):"
    )
    g_hdr = (
        "STRATEGY",
        "VERD_FX",
        "SR_SOFR",
        "CALMAR",
        "REC_F",
        "WFE",
        "PSR",
        "DSR(N)",
        "PAIRS+",
        "MESETA",
        "DARW6M",
        "CUSUM",
    )
    g_rows: list[tuple[str, ...]] = []
    for a in audits:
        bt = a.backtest
        rep = a.report
        pl = a.plateau
        g_rows.append(
            (
                a.strategy_name,
                rep.verdict_calibrated,
                f"{bt.sharpe_excess_sofr:+.2f}",
                f"{bt.calmar:.2f}",
                f"{bt.recovery_factor:.2f}",
                f"{rep.walk_forward.wfe:.2f}",
                f"{rep.dsr.psr:.3f}",
                f"{rep.dsr.dsr:.3f}({rep.dsr.n_trials})",
                f"{bt.profitable_pairs_ratio * 100.0:.0f}%",
                f"{'P' if pl.passed else 'F'}({pl.max_relative_drop * 100.0:.0f}%)",
                f"{rep.darwinia.rating:.1f}",
                f"{rep.cusum.max_s_neg:.2f}({rep.cusum.active_status[:3]})",
            )
        )
    gw = [max(len(g_hdr[i]), *(len(r[i]) for r in g_rows)) for i in range(len(g_hdr))]
    lines.append(
        "  ".join(
            g_hdr[i].ljust(gw[i]) if i < 2 else g_hdr[i].rjust(gw[i])
            for i in range(len(g_hdr))
        )
    )
    for r in g_rows:
        lines.append(
            "  ".join(
                r[i].ljust(gw[i]) if i < 2 else r[i].rjust(gw[i])
                for i in range(len(g_hdr))
            )
        )

    lines.append("")
    lines.append("4. DETALLE DE FALLOS Y SENSIBILIDADES:")
    for a in audits:
        bt = a.backtest
        rep = a.report
        pl = a.plateau
        nb = ", ".join(f"{n.label}={n.sharpe:+.2f}" for n in pl.neighbors)
        lines.append(
            f"[{a.strategy_name}] VERDICT={rep.verdict_calibrated} | "
            f"failed={', '.join(rep.calibrated_audit.failed_gates) or 'NINGUNA'} | "
            f"stops={bt.stop_loss_hits} | CB_925_hits={bt.circuit_breaker_hits} | "
            f"breached_900={bt.breached_900_floor}"
        )
        lines.append(f"  - Meseta ±20% (base={pl.base_sharpe:+.2f}): {nb}")
        lines.append(f"  - PnL neto por par ($): {bt.pair_net_pnl_usd}")
    lines.append(
        f"[Sensibilidad S2 Lon17] SR_SOFR={bt_s2_17.sharpe_excess_sofr:+.2f}, "
        f"Net={bt_s2_17.net_pnl_usd:+,.2f}, Trades={bt_s2_17.total_trades}"
    )
    lines.append(
        f"[Estres Swap 125pb sobre {result['best_combo_label']}] "
        f"SR_SOFR={bt_stress.sharpe_excess_sofr:+.2f}, Swap={bt_stress.net_swap_pnl_usd:+,.2f}, "
        f"Net={bt_stress.net_pnl_usd:+,.2f}, MaxDD={bt_stress.max_drawdown * 100.0:.2f}%"
    )
    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    res = await run_fx_step2_research(settings, console_logs=False)
    print("\nREPORTE FORENSE PASO FX-2 (FX G10 — SQLITE WAL):")
    print(format_fx_step2_report(res))


if __name__ == "__main__":
    asyncio.run(_main())
