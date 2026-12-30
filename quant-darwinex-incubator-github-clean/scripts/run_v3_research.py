from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agents.analyst import (
    V3_MACRO_ORTHOGONAL_1D_ID,
    AnalystAgent,
    StrategyMode,
)
from agents.executor import build_cash_yield_series
from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.models import Bar
from core.risk_engine import compute_daily_correlation
from core.storage import SQLiteStorage
from scripts.run_step2_sim import SimulationResult, run_simulation_loop
from strategies.equity_long_mr import STRATEGY_ID as EQUITY_LONG_MR_1D_ID
from strategies.mean_reversion import adjust_bars_total_return
from strategies.weekly_macro_momentum import STRATEGY_ID as WEEKLY_MACRO_MOMENTUM_1D_ID
from validation.gatekeeper import Gatekeeper, ValidationReport

ABLATION_NO_CASH_YIELD_ID = "v3_macro_orthogonal_1d_no_cash_yield"
V3_TRIAL_NAMES = frozenset(
    {
        WEEKLY_MACRO_MOMENTUM_1D_ID,
        EQUITY_LONG_MR_1D_ID,
        V3_MACRO_ORTHOGONAL_1D_ID,
        ABLATION_NO_CASH_YIELD_ID,
    }
)


@dataclass(frozen=True)
class V3AttributionRow:
    label: str
    cash_parking: str
    trades: int
    signal_gross_pnl: float
    cash_yield_pnl: float
    commissions: float
    slippage: float
    net_pnl: float
    net_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    max_drawdown: float


def _to_attribution_row(
    label: str,
    sim: SimulationResult,
    *,
    cash_parking: str,
) -> V3AttributionRow:
    s = sim.summary
    net_pnl = s.final_equity - s.initial_capital
    cash_yield = sim.total_cash_yield_usd
    signal_gross = net_pnl - cash_yield + s.total_commissions + s.total_slippage
    return V3AttributionRow(
        label=label,
        cash_parking=cash_parking,
        trades=s.total_trades,
        signal_gross_pnl=signal_gross,
        cash_yield_pnl=cash_yield,
        commissions=s.total_commissions,
        slippage=s.total_slippage,
        net_pnl=net_pnl,
        net_return=s.total_return,
        cagr=s.cagr,
        annual_vol=s.annual_vol,
        sharpe=s.sharpe_simple,
        max_drawdown=s.max_drawdown,
    )


async def _simulate_v3_6y(
    strategy_name: StrategyMode,
    bars_raw: Mapping[str, Sequence[Bar]],
    bars_adj: Mapping[str, Sequence[Bar]],
    settings: Settings,
    *,
    cash_yield_series: Mapping[str, float] | None,
) -> SimulationResult:
    analyst = AnalystAgent(settings)
    signals = await analyst.evaluate(strategy_name, bars_raw)
    return await run_simulation_loop(
        strategy_name=strategy_name,
        timeframe="1D",
        execution_bars_by_symbol=bars_adj,
        signals=signals,
        settings=settings,
        apply_deadband=True,
        cash_yield_series=cash_yield_series,
        params={
            "commission_model": settings.COMMISSION_MODEL,
            "apply_deadband": True,
            "cash_parking": settings.CASH_PARKING_SYMBOL if cash_yield_series else "NONE",
        },
    )


async def run_v3_research(
    base_settings: Settings,
    *,
    console_logs: bool = True,
) -> dict[str, Any]:
    storage = SQLiteStorage(base_settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)

    macro_symbols = list(base_settings.V3_MACRO_UNIVERSE)
    equity_symbols = list(base_settings.V3_EQUITY_SYMBOLS)
    cash_symbol = base_settings.CASH_PARKING_SYMBOL

    bars_macro_raw: dict[str, list[Bar]] = {}
    bars_macro_adj: dict[str, list[Bar]] = {}
    for sym in macro_symbols:
        raw = await storage.load_bars(sym, "1D", rth_only=False)
        if not raw:
            raise RuntimeError(
                f"Faltan barras 1D para {sym} en SQLite WAL. Ejecute python -m scripts.ingest_v3_universe."
            )
        bars_macro_raw[sym] = raw
        bars_macro_adj[sym] = adjust_bars_total_return(raw)

    bars_equity_raw = {sym: bars_macro_raw[sym] for sym in equity_symbols}
    bars_equity_adj = {sym: bars_macro_adj[sym] for sym in equity_symbols}

    cash_bars = await storage.load_bars(cash_symbol, "1D", rth_only=False)
    if not cash_bars:
        raise RuntimeError(
            f"Faltan barras 1D para {cash_symbol} en SQLite WAL. Ejecute python -m scripts.ingest_v3_universe."
        )
    cash_yield_series = build_cash_yield_series(cash_bars)

    v3_settings = base_settings.model_copy(
        update={
            "COMMISSION_MODEL": "ibkr_tiered",
            "MAX_GROSS_LEVERAGE": base_settings.V2_MAX_GROSS_LEVERAGE,
        }
    )

    await logger_agent.log(
        agent="research_v3",
        event_type="V3_RESEARCH_STARTED",
        payload={
            "macro_universe": macro_symbols,
            "equity_symbols": equity_symbols,
            "cash_parking_symbol": cash_symbol,
            "core_tactical_weights": [v3_settings.V3_CORE_WEIGHT, v3_settings.V3_TACTICAL_WEIGHT],
        },
    )

    sim_weekly = await _simulate_v3_6y(
        WEEKLY_MACRO_MOMENTUM_1D_ID,
        bars_macro_raw,
        bars_macro_adj,
        v3_settings,
        cash_yield_series=cash_yield_series,
    )
    sim_weekly_no_bil = await _simulate_v3_6y(
        WEEKLY_MACRO_MOMENTUM_1D_ID,
        bars_macro_raw,
        bars_macro_adj,
        v3_settings,
        cash_yield_series=None,
    )
    sim_eq_mr = await _simulate_v3_6y(
        EQUITY_LONG_MR_1D_ID,
        bars_equity_raw,
        bars_equity_adj,
        v3_settings,
        cash_yield_series=cash_yield_series,
    )
    sim_eq_mr_no_bil = await _simulate_v3_6y(
        EQUITY_LONG_MR_1D_ID,
        bars_equity_raw,
        bars_equity_adj,
        v3_settings,
        cash_yield_series=None,
    )
    sim_comb_bil = await _simulate_v3_6y(
        V3_MACRO_ORTHOGONAL_1D_ID,
        bars_macro_raw,
        bars_macro_adj,
        v3_settings,
        cash_yield_series=cash_yield_series,
    )
    sim_comb_no_bil = await _simulate_v3_6y(
        V3_MACRO_ORTHOGONAL_1D_ID,
        bars_macro_raw,
        bars_macro_adj,
        v3_settings,
        cash_yield_series=None,
    )

    corr_pure_alpha = compute_daily_correlation(sim_weekly_no_bil.curve, sim_eq_mr_no_bil.curve)
    corr_with_bil = compute_daily_correlation(sim_weekly.curve, sim_eq_mr.curve)

    attribution_rows = [
        _to_attribution_row(WEEKLY_MACRO_MOMENTUM_1D_ID, sim_weekly, cash_parking=cash_symbol),
        _to_attribution_row(EQUITY_LONG_MR_1D_ID, sim_eq_mr, cash_parking=cash_symbol),
        _to_attribution_row(V3_MACRO_ORTHOGONAL_1D_ID, sim_comb_bil, cash_parking=cash_symbol),
        _to_attribution_row(ABLATION_NO_CASH_YIELD_ID, sim_comb_no_bil, cash_parking="NONE"),
    ]

    existing_trials = await storage.get_research_trials()
    prior_cumulative = sum(
        int(row["n_grid_candidates"])
        for row in existing_trials
        if str(row["strategy_name"]) not in V3_TRIAL_NAMES
    )
    cumulative_trials = prior_cumulative

    gatekeeper = Gatekeeper(v3_settings)
    audit_plan: list[tuple[str, StrategyMode, dict[str, list[Bar]], dict[str, float] | None]] = [
        (WEEKLY_MACRO_MOMENTUM_1D_ID, WEEKLY_MACRO_MOMENTUM_1D_ID, bars_macro_raw, cash_yield_series),
        (EQUITY_LONG_MR_1D_ID, EQUITY_LONG_MR_1D_ID, bars_equity_raw, cash_yield_series),
        (V3_MACRO_ORTHOGONAL_1D_ID, V3_MACRO_ORTHOGONAL_1D_ID, bars_macro_raw, cash_yield_series),
        (ABLATION_NO_CASH_YIELD_ID, V3_MACRO_ORTHOGONAL_1D_ID, bars_macro_raw, None),
    ]

    reports: list[ValidationReport] = []
    for persist_name, eval_mode, raw_input, cy_map in audit_plan:
        raw_rep = await gatekeeper.validate_strategy(
            eval_mode,
            raw_input,
            val_id=f"val-{persist_name}",
            apply_deadband=True,
            prior_trials=cumulative_trials,
            cash_yield_series=cy_map,
        )
        if persist_name != eval_mode:
            wf_renamed = raw_rep.walk_forward.model_copy(update={"strategy_name": persist_name})
            rep = raw_rep.model_copy(
                update={"strategy_name": persist_name, "walk_forward": wf_renamed}
            )
        else:
            rep = raw_rep

        cumulative_trials += rep.walk_forward.n_grid_candidates
        await storage.save_validation_report(rep)
        await storage.record_research_trial(
            trial_id=f"trial-{persist_name}",
            created_at_utc=datetime.now(timezone.utc),
            strategy_name=persist_name,
            commission_model="ibkr_tiered",
            deadband_enabled=True,
            n_grid_candidates=rep.walk_forward.n_grid_candidates,
            cumulative_trials=cumulative_trials,
            verdict=rep.verdict_strict,
            notes=(
                f"val_id={rep.val_id}; cash_parking={cash_symbol if cy_map else 'NONE'}; "
                f"verdict_realistic={rep.verdict_realistic}; verdict_strict={rep.verdict_strict}; "
                f"sharpe_oos={rep.walk_forward.oos_sharpe:.3f}; dsr={rep.dsr.dsr:.4f}"
            ),
        )
        reports.append(rep)

        level = "INFO" if rep.verdict_realistic == "GO" else "WARNING"
        await logger_agent.log(
            agent="gatekeeper",
            event_type="V3_VALIDATION_VERDICT_ISSUED",
            level=level,
            payload={
                "val_id": rep.val_id,
                "strategy_name": rep.strategy_name,
                "verdict_realistic": rep.verdict_realistic,
                "verdict_strict": rep.verdict_strict,
                "wfe": round(rep.walk_forward.wfe, 4),
                "sharpe_oos": round(rep.walk_forward.oos_sharpe, 4),
                "return_over_maxdd": round(rep.walk_forward.oos_return_over_maxdd, 4),
                "dsr": round(rep.dsr.dsr, 4),
                "n_grid_candidates": rep.walk_forward.n_grid_candidates,
                "cumulative_n_trials": rep.dsr.n_trials,
                "darwinia_rating": round(rep.darwinia.rating, 2),
                "cusum_max_s_neg": round(rep.cusum.max_s_neg, 2),
                "cusum_triggers": rep.cusum.trigger_count,
                "failed_realistic": list(rep.realistic_etf_audit.failed_gates),
                "failed_strict": list(rep.failed_gates),
            },
        )

    await logger_agent.log(
        agent="research_v3",
        event_type="V3_RESEARCH_COMPLETED",
        payload={
            "corr_pure_alpha": round(float(corr_pure_alpha["correlation"]), 6),
            "corr_with_bil": round(float(corr_with_bil["correlation"]), 6),
            "prior_trials": prior_cumulative,
            "cumulative_trials": cumulative_trials,
        },
    )

    return {
        "attribution_rows": attribution_rows,
        "corr_pure_alpha": corr_pure_alpha,
        "corr_with_bil": corr_with_bil,
        "reports": reports,
        "prior_trials": prior_cumulative,
        "cumulative_trials": cumulative_trials,
    }


def format_v3_forensic_report(result: dict[str, Any]) -> str:
    rows: Sequence[V3AttributionRow] = result["attribution_rows"]
    corr_alpha: dict[str, Any] = result["corr_pure_alpha"]
    corr_bil: dict[str, Any] = result["corr_with_bil"]
    reports: Sequence[ValidationReport] = result["reports"]

    lines: list[str] = []
    lines.append(
        "1. TABLA FORENSE DE COSTOS Y ATRIBUCION 6 ANOS (2020-12 .. 2026-12, CAPITAL=$10,000, IBKR_TIERED + DEADBAND):"
    )
    a_headers = (
        "STRATEGY",
        "CASH",
        "TRADES",
        "SIG_ALPHA($)",
        "BIL_YIELD($)",
        "COMM($)",
        "SLIP($)",
        "NET($)",
        "RET%",
        "CAGR%",
        "VOL%",
        "SHARPE",
        "MAXDD%",
    )
    a_rows = [
        (
            r.label,
            r.cash_parking,
            str(r.trades),
            f"{r.signal_gross_pnl:+,.2f}",
            f"{r.cash_yield_pnl:+,.2f}",
            f"{r.commissions:,.2f}",
            f"{r.slippage:,.2f}",
            f"{r.net_pnl:+,.2f}",
            f"{r.net_return * 100.0:+.2f}%",
            f"{r.cagr * 100.0:+.2f}%",
            f"{r.annual_vol * 100.0:.2f}%",
            f"{r.sharpe:+.2f}",
            f"{r.max_drawdown * 100.0:.2f}%",
        )
        for r in rows
    ]
    aw = [
        max(len(a_headers[c]), *(len(row[c]) for row in a_rows))
        for c in range(len(a_headers))
    ]
    lines.append(
        "  ".join(
            a_headers[i].ljust(aw[i]) if i < 2 else a_headers[i].rjust(aw[i])
            for i in range(len(a_headers))
        )
    )
    for row in a_rows:
        lines.append(
            "  ".join(
                row[i].ljust(aw[i]) if i < 2 else row[i].rjust(aw[i])
                for i in range(len(a_headers))
            )
        )

    lines.append("")
    lines.append("2. ORTOGONALIDAD DIARIA ENTRE SLEEVES (weekly_macro_momentum_1d vs equity_long_mr_1d):")
    lines.append(
        f"  - Correlacion diaria alpha puro (sin BIL, n={corr_alpha['overlapping_days']}d): "
        f"{float(corr_alpha['correlation']):+.4f}"
    )
    lines.append(
        f"  - Correlacion diaria total (con BIL en efectivo ocioso, n={corr_bil['overlapping_days']}d): "
        f"{float(corr_bil['correlation']):+.4f}"
    )

    lines.append("")
    lines.append(
        f"3. AUDITORIA WALK-FORWARD OOS CON DOBLE VEREDICTO "
        f"(ENSAYOS ACUMULADOS DSR: {result['prior_trials']} -> {result['cumulative_trials']}):"
    )
    g_headers = (
        "STRATEGY",
        "REALISTIC(1.0)",
        "STRICT(1.5)",
        "FOLDS",
        "WFE",
        "SHARPE_OOS",
        "RET/DD",
        "DSR(N)",
        "MC_P05/P95DD",
        "DARWINIA",
        "CUSUM(TRIG)",
    )
    g_rows: list[tuple[str, ...]] = []
    for rep in reports:
        wf = rep.walk_forward
        sm = {g.name: ("P" if g.passed else "F") for g in rep.gates}
        rm = {g.name: ("P" if g.passed else "F") for g in rep.realistic_etf_audit.gates}
        g_rows.append(
            (
                rep.strategy_name,
                rep.verdict_realistic,
                rep.verdict_strict,
                str(len(wf.folds)),
                f"{wf.wfe:.2f}[R:{rm['wfe']}/S:{sm['wfe']}]",
                f"{wf.oos_sharpe:+.2f}[R:{rm['sharpe_oos']}/S:{sm['sharpe_oos']}]",
                f"{wf.oos_return_over_maxdd:.2f}[R:{rm['return_over_maxdd']}/S:{sm['return_over_maxdd']}]",
                f"{rep.dsr.dsr:.3f}({rep.dsr.n_trials})[R:{rm['dsr']}/S:{sm['dsr']}]",
                f"{rep.monte_carlo.total_return.p05 * 100.0:+.1f}%/{rep.monte_carlo.max_drawdown.p95 * 100.0:.1f}%[{rm['monte_carlo']}]",
                f"{rep.darwinia.rating:.1f}[R:{rm['darwinia_silver']}/S:{sm['darwinia_silver']}]",
                f"{rep.cusum.max_s_neg:.2f}({rep.cusum.trigger_count})[{rm['cusum']}]",
            )
        )
    gw = [
        max(len(g_headers[c]), *(len(row[c]) for row in g_rows))
        for c in range(len(g_headers))
    ]
    lines.append(
        "  ".join(
            g_headers[i].ljust(gw[i]) if i < 3 else g_headers[i].rjust(gw[i])
            for i in range(len(g_headers))
        )
    )
    for row in g_rows:
        lines.append(
            "  ".join(
                row[i].ljust(gw[i]) if i < 3 else row[i].rjust(gw[i])
                for i in range(len(g_headers))
            )
        )

    for rep in reports:
        wf = rep.walk_forward
        lines.append("")
        lines.append(
            f"[{rep.strategy_name}] val_id={rep.val_id} | REALISTIC={rep.verdict_realistic} | "
            f"STRICT={rep.verdict_strict} | OOS_Ret={wf.oos_total_return * 100.0:+.2f}% | "
            f"OOS_CAGR={wf.oos_cagr * 100.0:+.2f}% | OOS_Vol={wf.oos_annual_vol * 100.0:.2f}% | "
            f"OOS_MaxDD={wf.oos_max_drawdown * 100.0:.2f}%"
        )
        for diag in rep.diagnostics:
            lines.append(f"  - {diag}")

    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    res = await run_v3_research(settings, console_logs=True)
    print("\nREPORTE FORENSE INVESTIGACION V3 (SQLITE WAL):")
    print(format_v3_forensic_report(res))


if __name__ == "__main__":
    asyncio.run(_main())
