from __future__ import annotations

import asyncio
from collections.abc import Sequence

from agents.analyst import COMBINED_ORTHOGONAL_ID
from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.models import Bar
from core.storage import SQLiteStorage
from strategies.intraday_breakout import STRATEGY_ID as INTRADAY_BREAKOUT_ID
from strategies.mean_reversion import STRATEGY_ID as MEAN_REVERSION_ID
from validation.gatekeeper import Gatekeeper, ValidationReport


async def run_step3_validations(
    settings: Settings,
    *,
    console_logs: bool = True,
) -> list[ValidationReport]:
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)
    gatekeeper = Gatekeeper(settings)

    bars_1d: dict[str, list[Bar]] = {}
    bars_1h: dict[str, list[Bar]] = {}
    for sym in settings.UNIVERSE:
        bars_1d[sym] = await storage.load_bars(sym, "1D", rth_only=False)
        bars_1h[sym] = await storage.load_bars(sym, "1h", rth_only=True)

    await logger_agent.log(
        agent="gatekeeper",
        event_type="STEP3_VALIDATION_STARTED",
        payload={
            "universe": settings.UNIVERSE,
            "wf_train_days": settings.WF_TRAIN_DAYS,
            "wf_test_days": settings.WF_TEST_DAYS,
            "wf_embargo_days": settings.WF_EMBARGO_DAYS,
            "mc_sims": settings.MC_NUM_SIMULATIONS,
        },
    )

    reports: list[ValidationReport] = []

    rep_mr = await gatekeeper.validate_strategy(MEAN_REVERSION_ID, bars_1d)
    await storage.save_validation_report(rep_mr)
    reports.append(rep_mr)

    rep_bo = await gatekeeper.validate_strategy(INTRADAY_BREAKOUT_ID, bars_1h)
    await storage.save_validation_report(rep_bo)
    reports.append(rep_bo)

    rep_comb = await gatekeeper.validate_strategy(
        COMBINED_ORTHOGONAL_ID,
        bars_1h,
        daily_bars_by_symbol=bars_1d,
    )
    await storage.save_validation_report(rep_comb)
    reports.append(rep_comb)

    for rep in reports:
        level = "INFO" if rep.verdict == "GO" else "WARNING"
        await logger_agent.log(
            agent="gatekeeper",
            event_type="VALIDATION_VERDICT_ISSUED",
            level=level,
            payload={
                "val_id": rep.val_id,
                "strategy_name": rep.strategy_name,
                "verdict": rep.verdict,
                "wfe": round(rep.walk_forward.wfe, 4),
                "sharpe_oos": round(rep.walk_forward.oos_sharpe, 4),
                "return_over_maxdd": round(rep.walk_forward.oos_return_over_maxdd, 4),
                "dsr": round(rep.dsr.dsr, 4),
                "n_trials": rep.dsr.n_trials,
                "darwinia_rating": round(rep.darwinia.rating, 2),
                "cusum_max_s_neg": round(rep.cusum.max_s_neg, 2),
                "cusum_triggers": rep.cusum.trigger_count,
                "failed_gates": list(rep.failed_gates),
            },
        )

    await logger_agent.log(
        agent="gatekeeper",
        event_type="STEP3_VALIDATION_COMPLETED",
        payload={"strategies_audited": len(reports)},
    )
    return reports


def format_validation_table(reports: Sequence[ValidationReport]) -> str:
    headers = (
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
    rows: list[tuple[str, ...]] = []
    for rep in reports:
        wf = rep.walk_forward
        g_map = {g.name: ("PASS" if g.passed else "FAIL") for g in rep.gates}
        rows.append(
            (
                rep.strategy_name,
                rep.verdict,
                str(len(wf.folds)),
                f"{wf.wfe:.2f}[{g_map['wfe']}]",
                f"{wf.oos_sharpe:+.2f}[{g_map['sharpe_oos']}]",
                f"{wf.oos_return_over_maxdd:.2f}[{g_map['return_over_maxdd']}]",
                f"{rep.dsr.dsr:.3f}({rep.dsr.n_trials})[{g_map['dsr']}]",
                f"{rep.monte_carlo.total_return.p05 * 100.0:+.1f}%/{rep.monte_carlo.max_drawdown.p95 * 100.0:.1f}%[{g_map['monte_carlo']}]",
                f"{rep.darwinia.rating:.1f}[{g_map['darwinia_silver']}]",
                f"{rep.cusum.max_s_neg:.2f}({rep.cusum.trigger_count})[{g_map['cusum']}]",
            )
        )

    widths = [
        max(len(headers[c]), *(len(row[c]) for row in rows)) if rows else len(headers[c])
        for c in range(len(headers))
    ]

    def _fmt(items: tuple[str, ...]) -> str:
        return "  ".join(
            items[i].ljust(widths[i]) if i < 2 else items[i].rjust(widths[i])
            for i in range(len(headers))
        )

    lines = [_fmt(headers), *(_fmt(r) for r in rows)]
    for rep in reports:
        lines.append("")
        lines.append(f"[{rep.strategy_name}] val_id={rep.val_id} | veredicto={rep.verdict}")
        for diag in rep.diagnostics:
            lines.append(f"  - {diag}")
    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    reports = await run_step3_validations(settings, console_logs=True)
    print("\nAUDITORIA ESTADISTICA PASO 3 (GO / NO-GO):")
    print(format_validation_table(reports))


if __name__ == "__main__":
    asyncio.run(_main())
