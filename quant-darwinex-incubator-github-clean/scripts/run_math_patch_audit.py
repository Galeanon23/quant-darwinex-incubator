from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agents.analyst import (
    V3_MACRO_ORTHOGONAL_1D_ID,
    AnalystAgent,
    StrategyMode,
)
from agents.executor import build_cash_yield_series
from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.calendar import trading_date_ny
from core.models import Bar
from core.storage import SQLiteStorage
from scripts.run_step2_sim import run_simulation_loop
from strategies.equity_long_mr import STRATEGY_ID as EQUITY_LONG_MR_1D_ID
from strategies.mean_reversion import adjust_bars_total_return
from strategies.weekly_macro_momentum import STRATEGY_ID as WEEKLY_MACRO_MOMENTUM_1D_ID
from validation.gatekeeper import Gatekeeper, ValidationReport
from validation.metrics import sharpe_ratio
from validation.plateau import (
    PlateauResult,
    build_v3_plateau_variants,
    run_parametric_plateau_check,
)
from validation.walk_forward import run_walk_forward

STEP0_AUDIT_STRATEGIES: tuple[StrategyMode, ...] = (
    WEEKLY_MACRO_MOMENTUM_1D_ID,
    EQUITY_LONG_MR_1D_ID,
    V3_MACRO_ORTHOGONAL_1D_ID,
)


@dataclass(frozen=True)
class AuditComparisonRow:
    strategy_name: str
    before: ValidationReport
    after: ValidationReport
    plateau: PlateauResult


async def _evaluate_plateau_oos_excess_sharpe(
    strategy_name: StrategyMode,
    bars_raw: Mapping[str, Sequence[Bar]],
    base_settings: Settings,
    *,
    base_oos_sharpe: float,
    cash_yield_series: Mapping[str, float],
    risk_free_series: Mapping[str, float],
) -> PlateauResult:
    variants = build_v3_plateau_variants(strategy_name, base_settings)
    neighbor_sharpes: dict[str, float] = {}
    neighbor_params: dict[str, dict[str, Any]] = {}

    bars_adj = {sym: adjust_bars_total_return(seq) for sym, seq in bars_raw.items()}

    for label, setting_overrides, eval_kwargs in variants:
        cand_settings = base_settings.model_copy(update=setting_overrides)
        analyst = AnalystAgent(cand_settings)
        if eval_kwargs:
            sigs = await analyst.evaluate(strategy_name, bars_raw, **eval_kwargs)
            sim = await run_simulation_loop(
                strategy_name=strategy_name,
                timeframe="1D",
                execution_bars_by_symbol=bars_adj,
                signals=sigs,
                settings=cand_settings,
                apply_deadband=True,
                cash_yield_series=cash_yield_series,
            )
            warmup = max(
                cand_settings.V3_MR_EQUITY_TREND_SMA,
                max(cand_settings.V3_MOMENTUM_WINDOWS),
            ) + cand_settings.WF_TRAIN_DAYS
            curve = sim.curve[warmup:] if len(sim.curve) > warmup else sim.curve
            rets: list[float] = []
            rfs: list[float] = []
            for prev_pt, curr_pt in zip(curve, curve[1:]):
                if prev_pt.equity > 0.0:
                    rets.append((curr_pt.equity / prev_pt.equity) - 1.0)
                    d_iso = trading_date_ny(curr_pt.ts_utc).isoformat()
                    rfs.append(float(risk_free_series.get(d_iso, 0.0)))
            nb_sr = sharpe_ratio(rets, risk_free_returns=rfs)
        else:
            wf_nb = await run_walk_forward(
                strategy_name,
                bars_raw,
                cand_settings,
                apply_deadband=True,
                fixed_canonical_only=True,
                cash_yield_series=cash_yield_series,
                risk_free_series=risk_free_series,
            )
            nb_sr = wf_nb.oos_sharpe

        neighbor_sharpes[label] = nb_sr
        neighbor_params[label] = {**setting_overrides, **eval_kwargs}

    return run_parametric_plateau_check(
        base_oos_sharpe,
        neighbor_sharpes,
        max_drop_ratio=base_settings.ETF_DAILY_MAX_PLATEAU_SHARPE_DROP,
        neighbor_params=neighbor_params,
    )


async def run_math_patch_audit(
    base_settings: Settings,
    *,
    console_logs: bool = True,
) -> list[AuditComparisonRow]:
    storage = SQLiteStorage(base_settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)

    macro_symbols = list(base_settings.V3_MACRO_UNIVERSE)
    equity_symbols = list(base_settings.V3_EQUITY_SYMBOLS)
    cash_symbol = base_settings.CASH_PARKING_SYMBOL

    bars_macro_raw: dict[str, list[Bar]] = {}
    for sym in macro_symbols:
        raw = await storage.load_bars(sym, "1D", rth_only=False)
        if not raw:
            raise RuntimeError(
                f"Faltan barras 1D para {sym} en SQLite WAL. Ejecute python -m scripts.ingest_v3_universe."
            )
        bars_macro_raw[sym] = raw

    bars_equity_raw = {sym: bars_macro_raw[sym] for sym in equity_symbols}
    cash_bars = await storage.load_bars(cash_symbol, "1D", rth_only=False)
    if not cash_bars:
        raise RuntimeError(
            f"Faltan barras 1D para {cash_symbol} en SQLite WAL. Ejecute python -m scripts.ingest_v3_universe."
        )
    bil_series = build_cash_yield_series(cash_bars)

    before_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_tiered",
            "MAX_GROSS_LEVERAGE": base_settings.V2_MAX_GROSS_LEVERAGE,
            "VOL_TARGET_ACTIVE_DAYS_ONLY": False,
            "CUSUM_FREQUENCY": "daily",
        }
    )
    after_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_tiered",
            "MAX_GROSS_LEVERAGE": base_settings.V2_MAX_GROSS_LEVERAGE,
            "VOL_TARGET_ACTIVE_DAYS_ONLY": True,
            "CUSUM_FREQUENCY": "monthly",
        }
    )

    existing_trials = await storage.get_research_trials()
    v3_names = set(STEP0_AUDIT_STRATEGIES) | {"v3_macro_orthogonal_1d_no_cash_yield"}
    prior_cumulative = sum(
        int(row["n_grid_candidates"])
        for row in existing_trials
        if str(row["strategy_name"]) not in v3_names
    )

    await logger_agent.log(
        agent="gatekeeper",
        event_type="MATH_PATCH_STEP0_AUDIT_STARTED",
        payload={
            "strategies": list(STEP0_AUDIT_STRATEGIES),
            "risk_free_symbol": cash_symbol,
            "vol_target_active_days_only": True,
            "cusum_frequency": "monthly",
            "prior_trials": prior_cumulative,
        },
    )

    plan: list[tuple[StrategyMode, dict[str, list[Bar]]]] = [
        (WEEKLY_MACRO_MOMENTUM_1D_ID, bars_macro_raw),
        (EQUITY_LONG_MR_1D_ID, bars_equity_raw),
        (V3_MACRO_ORTHOGONAL_1D_ID, bars_macro_raw),
    ]

    before_gk = Gatekeeper(before_settings)
    after_gk = Gatekeeper(after_settings)

    rows: list[AuditComparisonRow] = []
    running_trials = prior_cumulative

    for strategy_name, raw_input in plan:
        before_wf = await run_walk_forward(
            strategy_name,
            raw_input,
            before_settings,
            apply_deadband=True,
            prior_trials=running_trials,
            cash_yield_series=bil_series,
            risk_free_series=None,
        )
        before_rep = before_gk.evaluate_walk_forward(
            before_wf,
            val_id=f"pre-step0-{strategy_name}",
            asset_class="etf_daily",
        )

        after_wf = await run_walk_forward(
            strategy_name,
            raw_input,
            after_settings,
            apply_deadband=True,
            prior_trials=running_trials,
            cash_yield_series=bil_series,
            risk_free_series=bil_series,
        )
        plateau_res = await _evaluate_plateau_oos_excess_sharpe(
            strategy_name,
            raw_input,
            after_settings,
            base_oos_sharpe=after_wf.oos_sharpe,
            cash_yield_series=bil_series,
            risk_free_series=bil_series,
        )
        after_rep = after_gk.evaluate_walk_forward(
            after_wf,
            val_id=f"val-{strategy_name}",
            asset_class="etf_daily",
            plateau_result=plateau_res,
        )

        running_trials += after_wf.n_grid_candidates
        await storage.save_validation_report(after_rep)

        await logger_agent.log(
            agent="gatekeeper",
            event_type="MATH_PATCH_STEP0_VERDICT",
            level="INFO" if after_rep.verdict_calibrated == "GO" else "WARNING",
            payload={
                "val_id": after_rep.val_id,
                "strategy_name": strategy_name,
                "before_sharpe_total": round(before_wf.oos_sharpe, 4),
                "after_sharpe_excess_bil": round(after_wf.oos_sharpe, 4),
                "after_calmar": round(after_rep.oos_calmar, 4),
                "after_recovery_factor": round(after_rep.oos_recovery_factor, 4),
                "after_psr": round(after_rep.dsr.psr, 4),
                "after_dsr_ar1": round(after_rep.dsr.dsr, 4),
                "after_rho_ar1": round(after_rep.dsr.rho_ar1, 4),
                "after_darwinia_6m": round(after_rep.darwinia.rating, 2),
                "after_cusum_status": after_rep.cusum.active_status,
                "after_cusum_red_triggers": after_rep.cusum.red_triggers,
                "plateau_passed": plateau_res.passed,
                "plateau_max_drop": round(plateau_res.max_relative_drop, 4),
                "verdict_etf_daily": after_rep.verdict_calibrated,
                "verdict_strict": after_rep.verdict_strict,
                "failed_etf_daily": list(after_rep.calibrated_audit.failed_gates),
            },
        )
        rows.append(
            AuditComparisonRow(
                strategy_name=strategy_name,
                before=before_rep,
                after=after_rep,
                plateau=plateau_res,
            )
        )

    await logger_agent.log(
        agent="gatekeeper",
        event_type="MATH_PATCH_STEP0_AUDIT_COMPLETED",
        payload={"strategies_audited": len(rows)},
    )
    return rows


def format_math_patch_report(rows: Sequence[AuditComparisonRow]) -> str:
    lines: list[str] = []
    lines.append(
        "1. TABLA COMPARATIVA ANTES (v3 sin r_f, vol todos los dias, CUSUM diario) "
        "vs DESPUES (Paso 0: Exceso vs BIL, vol dias activos, CUSUM mensual ±3σ, DSR AR1, DarwinIA 6m):"
    )
    headers = (
        "STRATEGY",
        "SR_ANTES",
        "SR_EXC_BIL",
        "CALMAR",
        "REC_FAC",
        "PSR",
        "DSR_AR1(N)",
        "RHO1",
        "DARW_6M",
        "CUSUM_A->D",
        "MESETA_±20%",
        "VERD_ETF_DAILY",
    )
    tbl_rows: list[tuple[str, ...]] = []
    for row in rows:
        b = row.before
        a = row.after
        pl = row.plateau
        cusum_str = (
            f"{b.cusum.max_s_neg:.1f}({b.cusum.trigger_count}d)->"
            f"{a.cusum.max_s_neg:.2f}({a.cusum.red_triggers}r/{a.cusum.yellow_triggers}y)"
        )
        pl_str = f"{'PASS' if pl.passed else 'FAIL'}({pl.max_relative_drop * 100.0:.0f}%)"
        tbl_rows.append(
            (
                row.strategy_name,
                f"{b.walk_forward.oos_sharpe:+.2f}",
                f"{a.walk_forward.oos_sharpe:+.2f}",
                f"{a.oos_calmar:.2f}",
                f"{a.oos_recovery_factor:.2f}",
                f"{a.dsr.psr:.3f}",
                f"{a.dsr.dsr:.3f}({a.dsr.n_trials})",
                f"{a.dsr.rho_ar1:+.2f}",
                f"{a.darwinia.rating:.1f}",
                cusum_str,
                pl_str,
                a.verdict_calibrated,
            )
        )

    widths = [
        max(len(headers[c]), *(len(r[c]) for r in tbl_rows))
        for c in range(len(headers))
    ]
    lines.append(
        "  ".join(
            headers[i].ljust(widths[i]) if i in {0, 11} else headers[i].rjust(widths[i])
            for i in range(len(headers))
        )
    )
    for r in tbl_rows:
        lines.append(
            "  ".join(
                r[i].ljust(widths[i]) if i in {0, 11} else r[i].rjust(widths[i])
                for i in range(len(headers))
            )
        )

    lines.append("")
    lines.append("2. DETALLE POR ESTRATEGIA (PASO 0):")
    for row in rows:
        b = row.before
        a = row.after
        pl = row.plateau
        nb_desc = ", ".join(f"{n.label}={n.sharpe:+.2f}" for n in pl.neighbors)
        lines.append(
            f"[{row.strategy_name}] val_id={a.val_id} | ETF_DAILY={a.verdict_calibrated} | "
            f"STRICT={a.verdict_strict} | OOS_CAGR: {b.walk_forward.oos_cagr * 100.0:+.2f}% -> "
            f"{a.walk_forward.oos_cagr * 100.0:+.2f}% | OOS_Vol: {b.walk_forward.oos_annual_vol * 100.0:.2f}% -> "
            f"{a.walk_forward.oos_annual_vol * 100.0:.2f}% | OOS_MaxDD: {b.walk_forward.oos_max_drawdown * 100.0:.2f}% -> "
            f"{a.walk_forward.oos_max_drawdown * 100.0:.2f}% | Años>0: {a.positive_oos_years_ratio * 100.0:.1f}%"
        )
        lines.append(f"  - Meseta ±20% (base={pl.base_sharpe:+.2f}): {nb_desc}")
        lines.append(
            f"  - DarwinIA 6m: media={a.darwinia.rating:.1f}, mediana={a.darwinia.median_rolling_rating:.1f}, "
            f"latest={a.darwinia.latest_rating:.1f}, meses>=75={a.darwinia.pct_months_silver_eligible * 100.0:.1f}%, "
            f"GOLD={'YES' if a.darwinia.gold_eligible else 'NO'}"
        )
        lines.append(
            f"  - Compuertas fallidas (etf_daily): {', '.join(a.calibrated_audit.failed_gates) or 'NINGUNA'}"
        )

    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    rows = await run_math_patch_audit(settings, console_logs=True)
    print("\nAUDITORIA FORENSE PARCHE MATEMATICO (PASO 0 PRE-FX):")
    print(format_math_patch_report(rows))


if __name__ == "__main__":
    asyncio.run(_main())
