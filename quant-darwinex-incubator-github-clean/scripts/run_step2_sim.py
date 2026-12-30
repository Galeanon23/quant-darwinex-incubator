from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from agents.analyst import (
    COMBINED_ORTHOGONAL_ID,
    AnalystAgent,
    StrategyMode,
)
from agents.executor import ExecutorAgent, SimulationBroker
from agents.logger import LoggerAgent
from agents.risk import RiskAgent
from config.settings import Settings, get_settings
from core.calendar import trading_date_ny
from core.models import Bar, ExecutionReport, PortfolioSnapshot, Signal, SimulationSummary
from core.risk_engine import compute_daily_correlation, compute_simulation_summary
from core.storage import SQLiteStorage
from strategies.intraday_breakout import STRATEGY_ID as INTRADAY_BREAKOUT_ID
from strategies.mean_reversion import (
    STRATEGY_ID as MEAN_REVERSION_ID,
    adjust_bars_total_return,
)


@dataclass(frozen=True)
class SimulationResult:
    summary: SimulationSummary
    trades: list[ExecutionReport]
    curve: list[PortfolioSnapshot]
    total_cash_yield_usd: float = 0.0


async def run_simulation_loop(
    *,
    strategy_name: StrategyMode,
    timeframe: str,
    execution_bars_by_symbol: Mapping[str, Sequence[Bar]],
    signals: Sequence[Signal],
    settings: Settings,
    collapse_curve_daily: bool = False,
    params: dict[str, Any] | None = None,
    sim_id: str | None = None,
    initial_daily_returns: Sequence[float] = (),
    initial_daily_gross_exposures: Sequence[float] | None = None,
    apply_deadband: bool = False,
    rebalance_threshold: float = 0.25,
    cash_yield_series: Mapping[str, float] | None = None,
) -> SimulationResult:
    broker = SimulationBroker(settings)
    risk_agent = RiskAgent(
        settings,
        rebalance_threshold=rebalance_threshold,
        apply_deadband=apply_deadband,
    )
    executor = ExecutorAgent(settings, broker=broker)

    bars_by_ts: dict[datetime, dict[str, Bar]] = defaultdict(dict)
    for sym, bars in execution_bars_by_symbol.items():
        for bar in bars:
            bars_by_ts[bar.ts_utc][sym] = bar

    signals_by_ts: dict[datetime, list[Signal]] = defaultdict(list)
    for sig in signals:
        signals_by_ts[sig.ts_utc].append(sig)

    ordered_timestamps = sorted(bars_by_ts.keys())
    daily_returns_history: list[float] = [float(r) for r in initial_daily_returns]
    if initial_daily_gross_exposures is not None:
        daily_gross_exposures: list[float] = [float(g) for g in initial_daily_gross_exposures]
    else:
        daily_gross_exposures = [1.0 for _ in daily_returns_history]

    completed_day_equities: list[float] = []
    last_trading_date: date | None = None
    latest_day_equity: float | None = None
    prev_day_eod_gross: float = 0.0
    curr_day_max_gross: float = 0.0
    curr_day_eod_gross: float = 0.0

    for ts in ordered_timestamps:
        curr_date = trading_date_ny(ts)
        if last_trading_date is not None and curr_date > last_trading_date:
            if latest_day_equity is not None:
                completed_day_equities.append(latest_day_equity)
                if len(completed_day_equities) >= 2 and completed_day_equities[-2] > 0.0:
                    day_ret = (completed_day_equities[-1] / completed_day_equities[-2]) - 1.0
                    daily_returns_history.append(day_ret)
                    daily_gross_exposures.append(max(prev_day_eod_gross, curr_day_max_gross))
            prev_day_eod_gross = curr_day_eod_gross
            curr_day_max_gross = 0.0
            curr_day_eod_gross = 0.0

        bars_at_ts = bars_by_ts[ts]
        await executor.execute([], bars_at_ts)
        if cash_yield_series is not None:
            broker.accrue_cash_yield(ts, cash_yield_series)

        metrics = risk_agent.risk_engine.compute(
            daily_returns_history,
            gross_exposures=daily_gross_exposures,
        )
        snap = broker.mark_to_market(
            ts,
            bars_at_ts,
            vol_45d_annual=metrics.vol_45d_annual,
            var_45d_1m=metrics.var_45d_1m,
            vol_scalar=metrics.vol_scalar,
            record_snapshot=True,
        )
        last_trading_date = curr_date
        latest_day_equity = snap.equity
        curr_day_eod_gross = snap.gross_exposure
        if snap.gross_exposure > curr_day_max_gross:
            curr_day_max_gross = snap.gross_exposure

        ts_signals = signals_by_ts.get(ts)
        if ts_signals:
            decisions = await risk_agent.check_risk(
                ts_signals,
                equity=snap.equity,
                current_positions=broker.current_position_quantities(),
                reference_prices=broker.last_prices,
                daily_returns_history=daily_returns_history,
                daily_gross_exposures=daily_gross_exposures,
                ts_utc=ts,
            )
            broker.queue_decisions(decisions)

    if ordered_timestamps:
        broker.cancel_unfilled_orders(ordered_timestamps[-1])

    final_curve = broker.equity_curve
    if collapse_curve_daily and final_curve:
        eod_by_date: dict[date, PortfolioSnapshot] = {}
        for pt in final_curve:
            eod_by_date[trading_date_ny(pt.ts_utc)] = pt
        peak = settings.INITIAL_CAPITAL_USD
        collapsed: list[PortfolioSnapshot] = []
        for d in sorted(eod_by_date.keys()):
            pt = eod_by_date[d]
            if pt.equity > peak:
                peak = pt.equity
            dd = (pt.equity / peak) - 1.0 if peak > 0.0 else 0.0
            collapsed.append(pt.model_copy(update={"drawdown": dd}))
        final_curve = collapsed

    resolved_sim_id = sim_id or f"{strategy_name}-{uuid.uuid4().hex[:10]}"
    summary = compute_simulation_summary(
        sim_id=resolved_sim_id,
        strategy_name=strategy_name,
        timeframe=timeframe,
        initial_capital=settings.INITIAL_CAPITAL_USD,
        curve=final_curve,
        trades=broker.execution_reports,
        params=params or {},
    )
    return SimulationResult(
        summary=summary,
        trades=broker.execution_reports,
        curve=final_curve,
        total_cash_yield_usd=broker.total_cash_yield_usd,
    )


async def run_step2_simulations(
    settings: Settings,
    *,
    console_logs: bool = True,
) -> tuple[list[SimulationResult], dict[str, Any]]:
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)
    analyst = AnalystAgent(settings)

    bars_1h: dict[str, list[Bar]] = {}
    bars_1d_raw: dict[str, list[Bar]] = {}
    bars_1d_adj: dict[str, list[Bar]] = {}

    for sym in settings.UNIVERSE:
        bars_1h[sym] = await storage.load_bars(sym, "1h", rth_only=True)
        raw_1d = await storage.load_bars(sym, "1D", rth_only=False)
        bars_1d_raw[sym] = raw_1d
        bars_1d_adj[sym] = adjust_bars_total_return(raw_1d)

    common_params: dict[str, Any] = {
        "universe": settings.UNIVERSE,
        "initial_capital_usd": settings.INITIAL_CAPITAL_USD,
        "target_annual_vol": settings.TARGET_ANNUAL_VOL,
        "target_monthly_var_95": settings.TARGET_MONTHLY_VAR_95,
        "darwinex_vol_window_days": settings.DARWINEX_VOL_WINDOW_DAYS,
        "max_gross_leverage": settings.MAX_GROSS_LEVERAGE,
        "max_asset_weight": settings.MAX_ASSET_WEIGHT,
        "slippage_ticks": settings.SLIPPAGE_TICKS,
        "tick_size_usd": settings.TICK_SIZE_USD,
        "commission_per_share": settings.COMMISSION_PER_SHARE,
        "min_commission_usd": settings.MIN_COMMISSION_USD,
    }

    await logger_agent.log(
        agent=analyst.name,
        event_type="STEP2_SIMULATION_STARTED",
        payload={"universe": settings.UNIVERSE, "initial_capital": settings.INITIAL_CAPITAL_USD},
    )

    signals_1h = await analyst.evaluate(INTRADAY_BREAKOUT_ID, bars_1h)
    res_1h = await run_simulation_loop(
        strategy_name=INTRADAY_BREAKOUT_ID,
        timeframe="1h",
        execution_bars_by_symbol=bars_1h,
        signals=signals_1h,
        settings=settings,
        params={
            **common_params,
            "lookback_bars": settings.BREAKOUT_LOOKBACK_BARS,
            "atr_window": settings.BREAKOUT_ATR_WINDOW,
            "stop_atr_mult": settings.BREAKOUT_STOP_ATR_MULT,
        },
    )
    await storage.save_simulation(res_1h.summary, res_1h.trades, res_1h.curve)

    signals_1d = await analyst.evaluate(MEAN_REVERSION_ID, bars_1d_raw)
    res_1d = await run_simulation_loop(
        strategy_name=MEAN_REVERSION_ID,
        timeframe="1D",
        execution_bars_by_symbol=bars_1d_adj,
        signals=signals_1d,
        settings=settings,
        params={
            **common_params,
            "rsi_window": settings.MR_RSI_WINDOW,
            "entry_rsi_long": settings.MR_ENTRY_RSI_LONG,
            "entry_rsi_short": settings.MR_ENTRY_RSI_SHORT,
            "exit_sma_window": settings.MR_EXIT_SMA_WINDOW,
            "max_hold_days": settings.MR_MAX_HOLD_DAYS,
            "vol_fast_days": settings.MR_VOL_FAST_DAYS,
            "vol_slow_days": settings.MR_VOL_SLOW_DAYS,
            "regime_ratio_min": settings.MR_REGIME_RATIO_MIN,
            "regime_ratio_max": settings.MR_REGIME_RATIO_MAX,
        },
    )
    await storage.save_simulation(res_1d.summary, res_1d.trades, res_1d.curve)

    signals_comb = await analyst.evaluate(
        COMBINED_ORTHOGONAL_ID,
        bars_1h,
        daily_bars_by_symbol=bars_1d_raw,
        sleeve_weights=(0.5, 0.5),
    )
    res_comb = await run_simulation_loop(
        strategy_name=COMBINED_ORTHOGONAL_ID,
        timeframe="1D",
        execution_bars_by_symbol=bars_1h,
        signals=signals_comb,
        settings=settings,
        collapse_curve_daily=True,
        params={
            **common_params,
            "sleeve_weights": [0.5, 0.5],
        },
    )
    await storage.save_simulation(res_comb.summary, res_comb.trades, res_comb.curve)

    correlation_info = compute_daily_correlation(res_1h.curve, res_1d.curve)

    for res in (res_1h, res_1d, res_comb):
        await logger_agent.log(
            agent="executor",
            event_type="SIMULATION_PERSISTED",
            payload={
                "sim_id": res.summary.sim_id,
                "strategy_name": res.summary.strategy_name,
                "timeframe": res.summary.timeframe,
                "total_trades": res.summary.total_trades,
                "total_return": round(res.summary.total_return, 6),
                "annual_vol": round(res.summary.annual_vol, 6),
                "max_drawdown": round(res.summary.max_drawdown, 6),
            },
        )

    await logger_agent.log(
        agent=analyst.name,
        event_type="STEP2_SIMULATION_COMPLETED",
        payload={
            "daily_correlation_1h_vs_1d": round(correlation_info["correlation"], 6),
            "overlapping_days": correlation_info["overlapping_days"],
        },
    )

    return [res_1h, res_1d, res_comb], correlation_info


def format_simulation_report(
    results: Sequence[SimulationResult],
    correlation_info: Mapping[str, Any],
) -> str:
    headers = (
        "STRATEGY",
        "PERIOD",
        "TRADES",
        "RETURN",
        "CAGR",
        "ANN_VOL",
        "VAR95_1M",
        "SHARPE",
        "MAX_DD",
        "COMM($)",
        "SLIP($)",
    )
    rows: list[tuple[str, ...]] = []
    for res in results:
        s = res.summary
        start_s = s.start_ts_utc.strftime("%Y-%m-%d") if s.start_ts_utc else "-"
        end_s = s.end_ts_utc.strftime("%Y-%m-%d") if s.end_ts_utc else "-"
        rows.append(
            (
                s.strategy_name,
                f"{start_s}..{end_s}",
                str(s.total_trades),
                f"{s.total_return * 100.0:+.2f}%",
                f"{s.cagr * 100.0:+.2f}%",
                f"{s.annual_vol * 100.0:.2f}%",
                f"{s.realized_var_95_1m * 100.0:.2f}%",
                f"{s.sharpe_simple:.2f}",
                f"{s.max_drawdown * 100.0:.2f}%",
                f"{s.total_commissions:.2f}",
                f"{s.total_slippage:.2f}",
            )
        )

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows)) if rows else len(headers[col])
        for col in range(len(headers))
    ]

    def _fmt(items: tuple[str, ...]) -> str:
        return "  ".join(
            items[i].ljust(widths[i]) if i < 2 else items[i].rjust(widths[i])
            for i in range(len(headers))
        )

    corr = float(correlation_info["correlation"])
    overlap = int(correlation_info["overlapping_days"])
    lines = [
        _fmt(headers),
        *(_fmt(row) for row in rows),
        "",
        f"CORRELACION DIARIA (intraday_breakout_1h vs mean_reversion_1d, n={overlap} dias): {corr:+.4f}",
        "MATRIZ DE CORRELACION DIARIA:",
        f"                      intraday_breakout_1h  mean_reversion_1d",
        f"intraday_breakout_1h                 1.0000            {corr:+.4f}",
        f"mean_reversion_1d                   {corr:+.4f}             1.0000",
    ]
    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    results, corr_info = await run_step2_simulations(settings, console_logs=True)
    print("\nRESUMEN SIMULACIONES PASO 2 (SQLITE WAL):")
    print(format_simulation_report(results, corr_info))


if __name__ == "__main__":
    asyncio.run(_main())
