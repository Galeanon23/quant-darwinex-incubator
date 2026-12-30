from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.fx_backtester import FXBacktestResult, FXPortfolioBacktester
from core.models import (
    FXBidAskBar,
    FXEquityIndexBar,
    FXMacroVolPoint,
    FXShortRatePoint,
)
from core.storage import SQLiteStorage
from strategies.fx_eom_london_fix import (
    STRATEGY_ID as S2_ID,
    generate_fx_eom_london_fix_signals,
)
from strategies.fx_tsmom_weekly import (
    STRATEGY_ID as TSMOM_WEEKLY_ID,
    generate_fx_tsmom_weekly_weights,
)
from validation.cusum import MIN_MONTHLY_SIGMA_FLOOR, _compound_monthly_series
from validation.gatekeeper import Gatekeeper, ValidationReport
from validation.metrics import annualized_return, max_drawdown, sharpe_ratio
from validation.plateau import PlateauResult, run_parametric_plateau_check
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult

FX_TRACK_NAME = "fx_g10"
COMBO_S2_TSMOM_WEEKLY_ID = "fx_combo_s2_tsmom_weekly"
LIVE1K_S2_TSMOM_WEEKLY_ID = "fx_live1k_s2_tsmom_weekly"
FX26_TRIAL_NAMES = frozenset(
    {TSMOM_WEEKLY_ID, COMBO_S2_TSMOM_WEEKLY_ID, LIVE1K_S2_TSMOM_WEEKLY_ID}
)


@dataclass(frozen=True)
class FX26AuditRow:
    strategy_name: str
    backtest: FXBacktestResult
    report: ValidationReport
    plateau: PlateauResult


def _daily_return_correlation(bt_a: FXBacktestResult, bt_b: FXBacktestResult) -> float | None:
    map_a = {ts[:10]: r for ts, r in zip(bt_a.timestamps, bt_a.daily_returns)}
    map_b = {ts[:10]: r for ts, r in zip(bt_b.timestamps, bt_b.daily_returns)}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common) < 20:
        return None
    xa = np.asarray([map_a[d] for d in common], dtype=np.float64)
    xb = np.asarray([map_b[d] for d in common], dtype=np.float64)
    if float(np.std(xa, ddof=1)) <= 1e-12 or float(np.std(xb, ddof=1)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(xa, xb)[0, 1])


def _build_unfunded_fx_wf_result(
    bt: FXBacktestResult,
    *,
    settings: Settings,
    cumulative_trials: int,
    canonical_params: dict[str, Any],
) -> WalkForwardResult:
    """Builds WalkForwardResult for unfunded FX CFDs (r_f = 0.0; rate diff already in swap)."""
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
        oos_r = bt.daily_returns[te_s:te_e]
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
                is_sharpe=sharpe_ratio(is_r, risk_free_returns=None),
                is_trades=0,
                oos_cagr=annualized_return(oos_r),
                oos_sharpe=sharpe_ratio(oos_r, risk_free_returns=None),
                oos_maxdd=max_drawdown(oos_r),
                oos_trades=oos_trades,
            )
        )
        fold_idx += 1

    is_cagr_mean = float(np.mean([f.is_cagr for f in folds])) if folds else bt.cagr
    oos_cagr_folds = float(np.mean([f.oos_cagr for f in folds])) if folds else bt.cagr
    wfe_val = (oos_cagr_folds / is_cagr_mean) if is_cagr_mean > 0.0 else 0.0

    is_m_mean: float | None = None
    is_m_std: float | None = None
    if n >= train_d:
        m_is = _compound_monthly_series(
            bt.daily_returns[:train_d],
            bt.timestamps[:train_d],
            risk_free_returns=None,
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
        oos_sharpe=bt.sharpe_total,
        oos_max_drawdown=bt.max_drawdown,
        oos_return_over_maxdd=bt.recovery_factor,
        oos_calmar=bt.calmar,
        oos_recovery_factor=bt.recovery_factor,
        positive_oos_years_ratio=bt.positive_years_ratio,
        wfe=wfe_val,
        oos_timestamps=bt.timestamps,
        oos_daily_returns=bt.daily_returns,
        oos_risk_free_returns=(),
        excess_return_used=False,
        oos_curve=bt.curve,
        oos_monthly_var_series=bt.monthly_var_series,
        is_monthly_baseline_mean=is_m_mean,
        is_monthly_baseline_std=is_m_std,
        notes=(
            f"FX-2.6 CFD no fondeado (r_f=0.0, diferencial de tasas ya incluido en swaps); "
            f"TSMOM multi-horizonte semanal (20/60/120d) + compuerta choque extremo; "
            f"pista track='{FX_TRACK_NAME}' (N={cumulative_trials}/15).",
        ),
    )


async def run_fx_step2_6_research(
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
                f"Faltan barras FX 1D para {sym}. Ejecute python -m scripts.ingest_fx_step1."
            )

    rates_by_ccy: dict[str, list[FXShortRatePoint]] = {}
    for pt in await storage.load_fx_short_rates():
        rates_by_ccy.setdefault(pt.currency, []).append(pt)

    vol_by_series: dict[str, list[FXMacroVolPoint]] = {}
    for pt in await storage.load_fx_macro_vol():
        vol_by_series.setdefault(pt.series_id, []).append(pt)

    indices_by_ccy: dict[str, list[FXEquityIndexBar]] = {}
    for b in await storage.load_fx_equity_indices():
        indices_by_ccy.setdefault(b.currency, []).append(b)

    primary_1d = {p: bars_1d[p] for p in settings.FX_PRIMARY_PAIRS}
    primary_1h = {p: bars_1h[p] for p in settings.FX_PRIMARY_PAIRS}

    await logger_agent.log(
        agent="fx_research",
        event_type="FX_STEP2_6_RESEARCH_STARTED",
        payload={
            "track": FX_TRACK_NAME,
            "horizons": [20, 60, 120],
            "signal_deadband": 0.25,
            "extreme_swap_threshold": -0.025,
            "strong_trend_conviction": 0.75,
            "crash_gate_vix": 1.05,
            "risk_free_rate_cfd": 0.0,
        },
    )

    # Canonical signals (zero parameter optimization)
    s2_signals_16 = generate_fx_eom_london_fix_signals(
        primary_1h, indices_by_ccy, rates_by_ccy, settings=settings, entry_hour_london=16
    )
    tsmom_weights, crash_gates = generate_fx_tsmom_weekly_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        horizons=(20, 60, 120),
        signal_deadband=0.25,
    )

    backtester = FXPortfolioBacktester(settings)
    stress_backtester = FXPortfolioBacktester(settings, stress_markup_annual=0.0125)

    # Reference Sleeve 2 run for correlation computation (does not consume a new trial)
    bt_s2_ref = backtester.run(
        strategy_name=f"{S2_ID}_rf0_ref",
        bars_1d_by_symbol=primary_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=primary_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
        apply_vol_targeting=False,
    )

    # Candidate 1 (Trial #10): Isolated multi-horizon weekly TSMOM, $10k continuous
    bt_tsmom = backtester.run(
        strategy_name=TSMOM_WEEKLY_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={TSMOM_WEEKLY_ID: tsmom_weights},
        bars_1h_by_symbol=bars_1h,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    # Candidate 2 (Trial #11): Orthogonal Sleeve 2 (1h EOM) + Weekly TSMOM (1D), $10k continuous
    bt_combo = backtester.run(
        strategy_name=COMBO_S2_TSMOM_WEEKLY_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={TSMOM_WEEKLY_ID: tsmom_weights},
        sleeve_allocations={TSMOM_WEEKLY_ID: 1.0},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=1.0,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    # Candidate 3 (Trial #12): Exact same S2 + Weekly TSMOM under real $1,000 micro-lot physics
    bt_live1k = backtester.run(
        strategy_name=LIVE1K_S2_TSMOM_WEEKLY_ID,
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={TSMOM_WEEKLY_ID: tsmom_weights},
        sleeve_allocations={TSMOM_WEEKLY_ID: 1.0},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=1.0,
        initial_equity=settings.FX_SIM_LIVE_EQUITY_USD,
        micro_lot_cap=True,
    )

    # Non-selection stress test: 125 bps/yr uniform LP swap markup on combo
    bt_stress_125 = stress_backtester.run(
        strategy_name=f"{COMBO_S2_TSMOM_WEEKLY_ID}_stress125",
        bars_1d_by_symbol=bars_1d,
        rates_by_ccy=rates_by_ccy,
        sleeve_weights_by_date={TSMOM_WEEKLY_ID: tsmom_weights},
        sleeve_allocations={TSMOM_WEEKLY_ID: 1.0},
        intraday_signals=s2_signals_16,
        bars_1h_by_symbol=bars_1h,
        intraday_allocation=1.0,
        initial_equity=settings.FX_SIM_CONTINUOUS_EQUITY_USD,
        micro_lot_cap=False,
    )

    corr_s2_tsmom = _daily_return_correlation(bt_s2_ref, bt_tsmom)

    # Precompute +/-20% parametric plateau variants (no selection optimization)
    tsmom_h_lo, _ = generate_fx_tsmom_weekly_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        horizons=(16, 48, 96),
        signal_deadband=0.25,
    )
    tsmom_h_hi, _ = generate_fx_tsmom_weekly_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        horizons=(24, 72, 144),
        signal_deadband=0.25,
    )
    tsmom_db_lo, _ = generate_fx_tsmom_weekly_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        horizons=(20, 60, 120),
        signal_deadband=0.20,
    )
    tsmom_db_hi, _ = generate_fx_tsmom_weekly_weights(
        bars_1d,
        rates_by_ccy,
        vol_by_series,
        usdjpy_bars_1h=bars_1h.get("USDJPY", ()),
        settings=settings,
        horizons=(20, 60, 120),
        signal_deadband=0.30,
    )

    plateau_variants = (
        ("horizons_-20pct", tsmom_h_lo, {"horizons": [16, 48, 96]}),
        ("horizons_+20pct", tsmom_h_hi, {"horizons": [24, 72, 144]}),
        ("deadband_-20pct", tsmom_db_lo, {"signal_deadband": 0.20}),
        ("deadband_+20pct", tsmom_db_hi, {"signal_deadband": 0.30}),
    )

    def _run_plateau(
        base_bt: FXBacktestResult,
        *,
        include_s2: bool,
        live_cap: bool,
    ) -> PlateauResult:
        eq = settings.FX_SIM_LIVE_EQUITY_USD if live_cap else settings.FX_SIM_CONTINUOUS_EQUITY_USD
        nb_sharpes: dict[str, float] = {}
        nb_params: dict[str, dict[str, Any]] = {}
        for lbl, w_nb, p_dict in plateau_variants:
            nb_bt = backtester.run(
                strategy_name=f"{base_bt.strategy_name}_{lbl}",
                bars_1d_by_symbol=bars_1d,
                rates_by_ccy=rates_by_ccy,
                sleeve_weights_by_date={TSMOM_WEEKLY_ID: w_nb},
                sleeve_allocations={TSMOM_WEEKLY_ID: 1.0},
                intraday_signals=s2_signals_16 if include_s2 else (),
                bars_1h_by_symbol=bars_1h,
                intraday_allocation=1.0 if include_s2 else 0.0,
                initial_equity=eq,
                micro_lot_cap=live_cap,
            )
            nb_sharpes[lbl] = nb_bt.sharpe_total
            nb_params[lbl] = p_dict
        return run_parametric_plateau_check(
            base_bt.sharpe_total, nb_sharpes, neighbor_params=nb_params
        )

    pl_tsmom = _run_plateau(bt_tsmom, include_s2=False, live_cap=False)
    pl_combo = _run_plateau(bt_combo, include_s2=True, live_cap=False)
    pl_live1k = _run_plateau(bt_live1k, include_s2=True, live_cap=True)

    # Strictly accumulate over prior track='fx_g10' trials (9 -> 12/15), idempotent on re-runs
    fx_trials_existing = await storage.get_research_trials(track=FX_TRACK_NAME)
    prior_fx_trials = sum(
        int(row["n_grid_candidates"])
        for row in fx_trials_existing
        if str(row["strategy_name"]) not in FX26_TRIAL_NAMES
    )

    gatekeeper = Gatekeeper(settings)
    plan: list[tuple[FXBacktestResult, PlateauResult, dict[str, Any]]] = [
        (
            bt_tsmom,
            pl_tsmom,
            {
                "sleeve": TSMOM_WEEKLY_ID,
                "horizons": [20, 60, 120],
                "signal_deadband": 0.25,
                "extreme_swap_threshold": -0.025,
                "crash_gate_vix": 1.05,
                "rf_cfd": 0.0,
            },
        ),
        (
            bt_combo,
            pl_combo,
            {
                "sleeves": [S2_ID, TSMOM_WEEKLY_ID],
                "horizons": [20, 60, 120],
                "signal_deadband": 0.25,
                "crash_gate_vix": 1.05,
                "rf_cfd": 0.0,
                "equity": 10000,
            },
        ),
        (
            bt_live1k,
            pl_live1k,
            {
                "sleeves": [S2_ID, TSMOM_WEEKLY_ID],
                "horizons": [20, 60, 120],
                "signal_deadband": 0.25,
                "micro_lot_cap": True,
                "circuit_breaker_usd": settings.FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD,
                "rf_cfd": 0.0,
                "equity": 1000,
            },
        ),
    ]

    audits: list[FX26AuditRow] = []
    cum_fx_trials = prior_fx_trials

    for bt, pl_res, c_params in plan:
        cum_fx_trials += 1
        wf = _build_unfunded_fx_wf_result(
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
                f"val_id={rep.val_id}; track={FX_TRACK_NAME}; rf=0.0(CFD); "
                f"sharpe={bt.sharpe_total:.3f}; calmar={bt.calmar:.3f}; "
                f"rec_fac={bt.recovery_factor:.2f}; pairs_pos={bt.profitable_pairs_ratio:.2f}; "
                f"plateau={pl_res.passed}; verdict_fx_g10={rep.verdict_calibrated}"
            ),
            track=FX_TRACK_NAME,
        )
        await logger_agent.log(
            agent="gatekeeper",
            event_type="FX_STEP2_6_VALIDATION_VERDICT",
            level="INFO" if rep.verdict_calibrated == "GO" else "WARNING",
            payload={
                "val_id": rep.val_id,
                "strategy_name": bt.strategy_name,
                "track": FX_TRACK_NAME,
                "cumulative_fx_trials": cum_fx_trials,
                "sharpe_fx_net": round(bt.sharpe_total, 4),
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
            FX26AuditRow(
                strategy_name=bt.strategy_name,
                backtest=bt,
                report=rep,
                plateau=pl_res,
            )
        )

    gate_counts = {
        "NORMAL": sum(1 for g in crash_gates.values() if g.state == "NORMAL"),
        "STRESS": sum(1 for g in crash_gates.values() if g.state == "STRESS"),
    }
    return {
        "audits": audits,
        "bt_s2_ref": bt_s2_ref,
        "bt_stress_125": bt_stress_125,
        "corr_s2_tsmom": corr_s2_tsmom,
        "prior_fx_trials": prior_fx_trials,
        "cumulative_fx_trials": cum_fx_trials,
        "gate_counts": gate_counts,
    }


def format_fx_step2_6_report(result: dict[str, Any]) -> str:
    audits: Sequence[FX26AuditRow] = result["audits"]
    bt_stress: FXBacktestResult = result["bt_stress_125"]
    corr_val: float | None = result["corr_s2_tsmom"]
    gc: dict[str, int] = result["gate_counts"]
    tot_days = max(1, gc["NORMAL"] + gc["STRESS"])
    stress_pct = (gc["STRESS"] / tot_days) * 100.0

    lines: list[str] = []
    corr_txt = f"{corr_val:+.4f}" if corr_val is not None else "N/A"
    lines.append(
        "1. TABLA FORENSE DE COSTOS, SWAPS Y ATRIBUCION FX-2.6 "
        "(2019-01..2026-12 · r_f=0.0 CFD · TSMOM 20/60/120d SEMANAL):"
    )
    lines.append(
        f"   Compuerta Choque Extremo (dias): NORMAL={gc['NORMAL']}, STRESS={gc['STRESS']} ({stress_pct:.1f}%) "
        f"| Correlacion diaria S2 vs TSMOM: {corr_txt}"
    )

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
        "SR_FX",
        "TRADES",
        "TURN/Y",
        "PAIRS+",
        "YRS+",
        "MINEQ($)",
    )
    all_bts = [a.backtest for a in audits] + [bt_stress]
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
            f"{b.sharpe_total:+.2f}",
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
        f"2. AUDITORIA CALIBRADA fx_g10 (r_f=0.0 CFD · PISTA track='{FX_TRACK_NAME}', "
        f"ENSAYOS {result['prior_fx_trials']} -> {result['cumulative_fx_trials']}/15):"
    )
    g_hdr = (
        "STRATEGY",
        "VERD_FX",
        "SR_FX",
        "CALMAR",
        "REC_F",
        "WFE",
        "PSR",
        "DSR(N)",
        "PAIRS+",
        "MESETA",
        "MC_P05/DD95",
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
                f"{bt.sharpe_total:+.2f}",
                f"{bt.calmar:.2f}",
                f"{bt.recovery_factor:.2f}",
                f"{rep.walk_forward.wfe:.2f}",
                f"{rep.dsr.psr:.3f}",
                f"{rep.dsr.dsr:.3f}({rep.dsr.n_trials})",
                f"{bt.profitable_pairs_ratio * 100.0:.0f}%",
                f"{'P' if pl.passed else 'F'}({pl.max_relative_drop * 100.0:.0f}%)",
                f"{rep.monte_carlo.total_return.p05 * 100.0:+.1f}%/{rep.monte_carlo.max_drawdown.p95 * 100.0:.1f}%",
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
    lines.append("3. DETALLE DE COMPUERTAS, MESETA ±20% Y SENSIBILIDADES:")
    for a in audits:
        bt = a.backtest
        rep = a.report
        pl = a.plateau
        nb = ", ".join(f"{n.label}={n.sharpe:+.2f}" for n in pl.neighbors)
        lines.append(
            f"[{a.strategy_name}] VERDICT={rep.verdict_calibrated} | "
            f"failed={', '.join(rep.calibrated_audit.failed_gates) or 'NINGUNA'} | "
            f"stops={bt.stop_loss_hits} | CB_925={bt.circuit_breaker_hits} | "
            f"breached_900={bt.breached_900_floor} | GOLD={'YES' if rep.darwinia.gold_eligible else 'NO'}"
        )
        lines.append(f"  - Meseta ±20% (base={pl.base_sharpe:+.2f}): {nb}")
        lines.append(f"  - PnL neto por par ($): {bt.pair_net_pnl_usd}")
    lines.append(
        f"[Estres Swap 125pb sobre {COMBO_S2_TSMOM_WEEKLY_ID}] "
        f"SR_FX={bt_stress.sharpe_total:+.2f}, Swap={bt_stress.net_swap_pnl_usd:+,.2f}, "
        f"Net={bt_stress.net_pnl_usd:+,.2f}, MaxDD={bt_stress.max_drawdown * 100.0:.2f}%"
    )
    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    res = await run_fx_step2_6_research(settings, console_logs=False)
    print("\nREPORTE FORENSE ITERACION FX-2.6 (SQLITE WAL):")
    print(format_fx_step2_6_report(res))


if __name__ == "__main__":
    asyncio.run(_main())
