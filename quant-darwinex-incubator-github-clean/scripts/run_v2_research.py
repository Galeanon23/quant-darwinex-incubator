from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agents.analyst import (
    V2_ORTHOGONAL_1D_ID,
    AnalystAgent,
    StrategyMode,
)
from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.models import Bar
from core.risk_engine import compute_daily_correlation
from core.storage import SQLiteStorage
from scripts.run_step2_sim import SimulationResult, run_simulation_loop
from strategies.mean_reversion import (
    STRATEGY_ID as MEAN_REVERSION_ID,
    STRATEGY_V2_ID as MEAN_REVERSION_V2_ID,
    adjust_bars_total_return,
)
from strategies.trend_breakout_1d import STRATEGY_ID as TREND_BREAKOUT_1D_ID
from validation.gatekeeper import Gatekeeper, ValidationReport


@dataclass(frozen=True)
class ForensicCostRow:
    label: str
    commission_model: str
    deadband: bool
    trades: int
    gross_pnl: float
    commissions: float
    slippage: float
    net_pnl: float
    net_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    max_drawdown: float


def _to_forensic_row(
    label: str,
    sim: SimulationResult,
    *,
    commission_model: str,
    deadband: bool,
) -> ForensicCostRow:
    s = sim.summary
    net_pnl = s.final_equity - s.initial_capital
    gross_pnl = net_pnl + s.total_commissions + s.total_slippage
    return ForensicCostRow(
        label=label,
        commission_model=commission_model,
        deadband=deadband,
        trades=s.total_trades,
        gross_pnl=gross_pnl,
        commissions=s.total_commissions,
        slippage=s.total_slippage,
        net_pnl=net_pnl,
        net_return=s.total_return,
        cagr=s.cagr,
        annual_vol=s.annual_vol,
        sharpe=s.sharpe_simple,
        max_drawdown=s.max_drawdown,
    )


async def _simulate_full_6y(
    strategy_name: StrategyMode,
    bars_1d_raw: dict[str, list[Bar]],
    bars_1d_adj: dict[str, list[Bar]],
    settings: Settings,
    *,
    apply_deadband: bool,
    rebalance_threshold: float = 0.25,
) -> SimulationResult:
    analyst = AnalystAgent(settings)
    signals = await analyst.evaluate(strategy_name, bars_1d_raw)
    return await run_simulation_loop(
        strategy_name=strategy_name,
        timeframe="1D",
        execution_bars_by_symbol=bars_1d_adj,
        signals=signals,
        settings=settings,
        apply_deadband=apply_deadband,
        rebalance_threshold=rebalance_threshold,
        params={
            "commission_model": settings.COMMISSION_MODEL,
            "apply_deadband": apply_deadband,
            "max_gross_leverage": settings.MAX_GROSS_LEVERAGE,
        },
    )


async def run_v2_research(
    base_settings: Settings,
    *,
    console_logs: bool = True,
) -> dict[str, Any]:
    storage = SQLiteStorage(base_settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)

    bars_1d_raw: dict[str, list[Bar]] = {}
    bars_1d_adj: dict[str, list[Bar]] = {}
    for sym in base_settings.UNIVERSE:
        raw = await storage.load_bars(sym, "1D", rth_only=False)
        bars_1d_raw[sym] = raw
        bars_1d_adj[sym] = adjust_bars_total_return(raw)

    v1_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_fixed",
            "MAX_GROSS_LEVERAGE": base_settings.MAX_GROSS_LEVERAGE,
        }
    )
    v2_tiered_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_tiered",
            "MAX_GROSS_LEVERAGE": base_settings.V2_MAX_GROSS_LEVERAGE,
        }
    )
    v2_fixed_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_fixed",
            "MAX_GROSS_LEVERAGE": base_settings.V2_MAX_GROSS_LEVERAGE,
        }
    )

    await logger_agent.log(
        agent="research_v2",
        event_type="V2_RESEARCH_STARTED",
        payload={
            "universe": base_settings.UNIVERSE,
            "v2_max_gross_leverage": v2_tiered_settings.MAX_GROSS_LEVERAGE,
            "rebalance_deadband_weight": v2_tiered_settings.REBALANCE_DEADBAND_WEIGHT,
            "min_order_notional_usd": v2_tiered_settings.MIN_ORDER_NOTIONAL_USD,
        },
    )

    sim_v1_baseline = await _simulate_full_6y(
        MEAN_REVERSION_ID, bars_1d_raw, bars_1d_adj, v1_settings, apply_deadband=False
    )
    sim_trend_no_db = await _simulate_full_6y(
        TREND_BREAKOUT_1D_ID,
        bars_1d_raw,
        bars_1d_adj,
        v2_tiered_settings,
        apply_deadband=False,
        rebalance_threshold=0.0,
    )
    sim_trend = await _simulate_full_6y(
        TREND_BREAKOUT_1D_ID, bars_1d_raw, bars_1d_adj, v2_tiered_settings, apply_deadband=True
    )
    sim_mr_v2_no_db = await _simulate_full_6y(
        MEAN_REVERSION_V2_ID,
        bars_1d_raw,
        bars_1d_adj,
        v2_tiered_settings,
        apply_deadband=False,
        rebalance_threshold=0.0,
    )
    sim_mr_v2 = await _simulate_full_6y(
        MEAN_REVERSION_V2_ID, bars_1d_raw, bars_1d_adj, v2_tiered_settings, apply_deadband=True
    )
    sim_orth_no_db = await _simulate_full_6y(
        V2_ORTHOGONAL_1D_ID,
        bars_1d_raw,
        bars_1d_adj,
        v2_tiered_settings,
        apply_deadband=False,
        rebalance_threshold=0.0,
    )
    sim_orth_tiered = await _simulate_full_6y(
        V2_ORTHOGONAL_1D_ID, bars_1d_raw, bars_1d_adj, v2_tiered_settings, apply_deadband=True
    )
    sim_orth_fixed = await _simulate_full_6y(
        V2_ORTHOGONAL_1D_ID, bars_1d_raw, bars_1d_adj, v2_fixed_settings, apply_deadband=True
    )

    sleeve_corr = compute_daily_correlation(sim_trend.curve, sim_mr_v2.curve)

    forensic_rows = [
        _to_forensic_row("v1_mean_reversion_1d (base)", sim_v1_baseline, commission_model="ibkr_fixed", deadband=False),
        _to_forensic_row("trend_breakout_1d", sim_trend, commission_model="ibkr_tiered", deadband=True),
        _to_forensic_row("mean_reversion_1d_v2", sim_mr_v2, commission_model="ibkr_tiered", deadband=True),
        _to_forensic_row("v2_orthogonal_1d (no_db)", sim_orth_no_db, commission_model="ibkr_tiered", deadband=False),
        _to_forensic_row("v2_orthogonal_1d (tiered)", sim_orth_tiered, commission_model="ibkr_tiered", deadband=True),
        _to_forensic_row("v2_orthogonal_1d (fixed)", sim_orth_fixed, commission_model="ibkr_fixed", deadband=True),
    ]

    deadband_comparison = {
        "trend_breakout_1d": {
            "without_deadband": sim_trend_no_db.summary.total_trades,
            "with_deadband": sim_trend.summary.total_trades,
        },
        "mean_reversion_1d_v2": {
            "without_deadband": sim_mr_v2_no_db.summary.total_trades,
            "with_deadband": sim_mr_v2.summary.total_trades,
        },
        "v2_orthogonal_1d": {
            "without_deadband": sim_orth_no_db.summary.total_trades,
            "with_deadband": sim_orth_tiered.summary.total_trades,
        },
    }

    gk_tiered = Gatekeeper(v2_tiered_settings)
    gk_fixed = Gatekeeper(v2_fixed_settings)

    cumulative_trials = 0
    persisted_reports: list[ValidationReport] = []

    for strat_name in (TREND_BREAKOUT_1D_ID, MEAN_REVERSION_V2_ID, V2_ORTHOGONAL_1D_ID):
        rep = await gk_tiered.validate_strategy(
            strat_name,
            bars_1d_raw,
            apply_deadband=True,
            prior_trials=cumulative_trials,
        )
        cumulative_trials += rep.walk_forward.n_grid_candidates
        await storage.save_validation_report(rep)
        await storage.record_research_trial(
            trial_id=f"trial-{strat_name}-{uuid.uuid4().hex[:8]}",
            created_at_utc=datetime.now(timezone.utc),
            strategy_name=strat_name,
            commission_model="ibkr_tiered",
            deadband_enabled=True,
            n_grid_candidates=rep.walk_forward.n_grid_candidates,
            cumulative_trials=cumulative_trials,
            verdict=rep.verdict,
            notes=(
                f"val_id={rep.val_id}; folds={len(rep.walk_forward.folds)}; "
                f"sharpe_oos={rep.walk_forward.oos_sharpe:.3f}; dsr={rep.dsr.dsr:.4f}"
            ),
        )
        persisted_reports.append(rep)

    stress_report = await gk_fixed.validate_strategy(
        V2_ORTHOGONAL_1D_ID,
        bars_1d_raw,
        val_id=f"val-v2_orthogonal_1d_fixed-{uuid.uuid4().hex[:8]}",
        apply_deadband=True,
        prior_trials=cumulative_trials,
    )
    cumulative_trials += stress_report.walk_forward.n_grid_candidates
    await storage.record_research_trial(
        trial_id=f"trial-v2_orth_fixed-{uuid.uuid4().hex[:8]}",
        created_at_utc=datetime.now(timezone.utc),
        strategy_name="v2_orthogonal_1d_fixed_stress",
        commission_model="ibkr_fixed",
        deadband_enabled=True,
        n_grid_candidates=stress_report.walk_forward.n_grid_candidates,
        cumulative_trials=cumulative_trials,
        verdict=stress_report.verdict,
        notes=(
            f"stress_val_id={stress_report.val_id}; folds={len(stress_report.walk_forward.folds)}; "
            f"sharpe_oos={stress_report.walk_forward.oos_sharpe:.3f}; dsr={stress_report.dsr.dsr:.4f}"
        ),
    )

    for rep in [*persisted_reports, stress_report]:
        level = "INFO" if rep.verdict == "GO" else "WARNING"
        await logger_agent.log(
            agent="gatekeeper",
            event_type="V2_VALIDATION_VERDICT_ISSUED",
            level=level,
            payload={
                "val_id": rep.val_id,
                "strategy_name": rep.strategy_name,
                "verdict": rep.verdict,
                "wfe": round(rep.walk_forward.wfe, 4),
                "sharpe_oos": round(rep.walk_forward.oos_sharpe, 4),
                "return_over_maxdd": round(rep.walk_forward.oos_return_over_maxdd, 4),
                "dsr": round(rep.dsr.dsr, 4),
                "n_grid_candidates": rep.walk_forward.n_grid_candidates,
                "n_trials": rep.dsr.n_trials,
                "folds": len(rep.walk_forward.folds),
                "darwinia_rating": round(rep.darwinia.rating, 2),
                "cusum_max_s_neg": round(rep.cusum.max_s_neg, 2),
                "cusum_triggers": rep.cusum.trigger_count,
                "failed_gates": list(rep.failed_gates),
            },
        )

    await logger_agent.log(
        agent="research_v2",
        event_type="V2_RESEARCH_COMPLETED",
        payload={
            "sleeve_daily_correlation": round(float(sleeve_corr["correlation"]), 6),
            "overlapping_days": int(sleeve_corr["overlapping_days"]),
            "cumulative_trials": cumulative_trials,
        },
    )

    return {
        "forensic_rows": forensic_rows,
        "deadband_comparison": deadband_comparison,
        "sleeve_correlation": sleeve_corr,
        "reports": persisted_reports,
        "stress_report": stress_report,
        "cumulative_trials": cumulative_trials,
    }


def format_v2_forensic_report(result: dict[str, Any]) -> str:
    forensic_rows: Sequence[ForensicCostRow] = result["forensic_rows"]
    db_comp: dict[str, dict[str, int]] = result["deadband_comparison"]
    corr_info: dict[str, Any] = result["sleeve_correlation"]
    reports: Sequence[ValidationReport] = result["reports"]
    stress_rep: ValidationReport = result["stress_report"]

    lines: list[str] = []
    lines.append("1. DESGLOSE FORENSE DE COSTOS 6 ANOS (2020-12 .. 2026-12, CAPITAL=$10,000):")
    f_headers = (
        "SERIES",
        "TARIFA",
        "DEADBAND",
        "TRADES",
        "GROSS($)",
        "COMM($)",
        "SLIP($)",
        "NET($)",
        "RET%",
        "CAGR%",
        "VOL%",
        "SHARPE",
        "MAXDD%",
    )
    f_rows = [
        (
            r.label,
            r.commission_model,
            "ON" if r.deadband else "OFF",
            str(r.trades),
            f"{r.gross_pnl:+,.2f}",
            f"{r.commissions:,.2f}",
            f"{r.slippage:,.2f}",
            f"{r.net_pnl:+,.2f}",
            f"{r.net_return * 100.0:+.2f}%",
            f"{r.cagr * 100.0:+.2f}%",
            f"{r.annual_vol * 100.0:.2f}%",
            f"{r.sharpe:+.2f}",
            f"{r.max_drawdown * 100.0:.2f}%",
        )
        for r in forensic_rows
    ]
    fw = [
        max(len(f_headers[c]), *(len(row[c]) for row in f_rows))
        for c in range(len(f_headers))
    ]
    lines.append(
        "  ".join(
            f_headers[i].ljust(fw[i]) if i < 3 else f_headers[i].rjust(fw[i])
            for i in range(len(f_headers))
        )
    )
    for row in f_rows:
        lines.append(
            "  ".join(
                row[i].ljust(fw[i]) if i < 3 else row[i].rjust(fw[i])
                for i in range(len(f_headers))
            )
        )

    lines.append("")
    lines.append("2. REDUCCION DE ORDENES POR BANDA MUERTA (3% EQUITY / $250 MIN NOTIONAL):")
    for name, counts in db_comp.items():
        before = counts["without_deadband"]
        after = counts["with_deadband"]
        delta = after - before
        delta_pct = (delta / before * 100.0) if before > 0 else 0.0
        lines.append(f"  - {name}: {before} -> {after} ordenes ({delta:+d}, {delta_pct:+.1f}%)")

    lines.append("")
    corr_val = float(corr_info["correlation"])
    overlap = int(corr_info["overlapping_days"])
    lines.append(
        f"3. CORRELACION DIARIA 6 ANOS (trend_breakout_1d vs mean_reversion_1d_v2, n={overlap} dias): {corr_val:+.4f}"
    )

    lines.append("")
    lines.append("4. COMPUERTAS GATEKEEPER PASO 3 Y VEREDICTO GO / NO-GO (17 FOLDS WALK-FORWARD):")
    g_headers = (
        "STRATEGY",
        "VERDICT",
        "FOLDS",
        "WFE",
        "SHARPE_OOS",
        "RET/DD",
        "DSR(N)",
        "MC_P05/P95DD",
        "DARWINIA",
        "CUSUM(TRIG)",
    )
    all_audits = [
        *((r.strategy_name, r) for r in reports),
        ("v2_orthogonal_1d[fixed]", stress_rep),
    ]
    g_rows: list[tuple[str, ...]] = []
    for label, rep in all_audits:
        wf = rep.walk_forward
        gm = {g.name: ("PASS" if g.passed else "FAIL") for g in rep.gates}
        g_rows.append(
            (
                label,
                rep.verdict,
                str(len(wf.folds)),
                f"{wf.wfe:.2f}[{gm['wfe']}]",
                f"{wf.oos_sharpe:+.2f}[{gm['sharpe_oos']}]",
                f"{wf.oos_return_over_maxdd:.2f}[{gm['return_over_maxdd']}]",
                f"{rep.dsr.dsr:.3f}({rep.dsr.n_trials})[{gm['dsr']}]",
                f"{rep.monte_carlo.total_return.p05 * 100.0:+.1f}%/{rep.monte_carlo.max_drawdown.p95 * 100.0:.1f}%[{gm['monte_carlo']}]",
                f"{rep.darwinia.rating:.1f}[{gm['darwinia_silver']}]",
                f"{rep.cusum.max_s_neg:.2f}({rep.cusum.trigger_count})[{gm['cusum']}]",
            )
        )
    gw = [
        max(len(g_headers[c]), *(len(row[c]) for row in g_rows))
        for c in range(len(g_headers))
    ]
    lines.append(
        "  ".join(
            g_headers[i].ljust(gw[i]) if i < 2 else g_headers[i].rjust(gw[i])
            for i in range(len(g_headers))
        )
    )
    for row in g_rows:
        lines.append(
            "  ".join(
                row[i].ljust(gw[i]) if i < 2 else row[i].rjust(gw[i])
                for i in range(len(g_headers))
            )
        )

    for label, rep in all_audits:
        lines.append("")
        lines.append(
            f"[{label}] val_id={rep.val_id} | veredicto={rep.verdict} | "
            f"OOS_Ret={rep.walk_forward.oos_total_return * 100.0:+.2f}% | "
            f"OOS_CAGR={rep.walk_forward.oos_cagr * 100.0:+.2f}% | "
            f"OOS_MaxDD={rep.walk_forward.oos_max_drawdown * 100.0:.2f}%"
        )
        for diag in rep.diagnostics:
            lines.append(f"  - {diag}")

    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    result = await run_v2_research(settings, console_logs=True)
    print("\nREPORTE FORENSE INVESTIGACION V2 (SQLITE WAL):")
    print(format_v2_forensic_report(result))


if __name__ == "__main__":
    asyncio.run(_main())
