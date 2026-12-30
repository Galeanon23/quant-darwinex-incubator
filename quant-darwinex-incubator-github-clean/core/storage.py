from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite

from core.models import (
    AgentEvent,
    Bar,
    BrokerOrderStatus,
    BrokerPosition,
    CFTCTFFRecord,
    ExecutionReport,
    FXBidAskBar,
    FXEquityIndexBar,
    FXMacroVolPoint,
    FXShortRatePoint,
    KillSwitchEvent,
    PaperSessionSummary,
    PortfolioSnapshot,
    SimulationSummary,
    format_utc_iso,
    parse_utc_iso,
)

if TYPE_CHECKING:
    from validation.gatekeeper import ValidationReport


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ohlcv_bars (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    adj_close REAL,
    is_us_rth INTEGER NOT NULL,
    provider TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (symbol, timeframe, ts_utc)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_tf_rth_ts
ON ohlcv_bars (symbol, timeframe, is_us_rth, ts_utc);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id TEXT PRIMARY KEY,
    started_at_utc TEXT NOT NULL,
    finished_at_utc TEXT NOT NULL,
    provider TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bars_fetched INTEGER NOT NULL,
    bars_upserted INTEGER NOT NULL,
    bars_rejected INTEGER NOT NULL,
    min_ts_utc TEXT,
    max_ts_utc TEXT,
    status TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    agent TEXT NOT NULL,
    level TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    sim_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    initial_capital REAL NOT NULL,
    final_equity REAL NOT NULL,
    total_return REAL NOT NULL,
    cagr REAL NOT NULL,
    annual_vol REAL NOT NULL,
    realized_var_95_1m REAL NOT NULL,
    sharpe_simple REAL NOT NULL,
    max_drawdown REAL NOT NULL,
    total_trades INTEGER NOT NULL,
    total_commissions REAL NOT NULL,
    total_slippage REAL NOT NULL,
    params_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulated_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sim_id TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    signal_ts_utc TEXT NOT NULL,
    fill_ts_utc TEXT NOT NULL,
    fill_price REAL NOT NULL,
    commission_usd REAL NOT NULL,
    slippage_usd REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    reason TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sim_trades_sim_id
ON simulated_trades (sim_id);

CREATE TABLE IF NOT EXISTS equity_curve (
    sim_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    equity REAL NOT NULL,
    cash REAL NOT NULL,
    gross_exposure REAL NOT NULL,
    net_exposure REAL NOT NULL,
    vol_45d_annual REAL,
    var_45d_1m REAL,
    vol_scalar REAL NOT NULL,
    drawdown REAL NOT NULL,
    PRIMARY KEY (sim_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS validation_runs (
    val_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    verdict TEXT NOT NULL,
    wfe REAL NOT NULL,
    sharpe_oos REAL NOT NULL,
    return_over_maxdd REAL NOT NULL,
    dsr REAL NOT NULL,
    n_trials INTEGER NOT NULL,
    mc_p05_return REAL NOT NULL,
    mc_p95_maxdd REAL NOT NULL,
    darwinia_rating REAL NOT NULL,
    cusum_max_s_neg REAL NOT NULL,
    cusum_triggers INTEGER NOT NULL,
    gates_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS walk_forward_folds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    val_id TEXT NOT NULL,
    fold_index INTEGER NOT NULL,
    train_start TEXT NOT NULL,
    train_end TEXT NOT NULL,
    test_start TEXT NOT NULL,
    test_end TEXT NOT NULL,
    selected_params_json TEXT NOT NULL,
    is_cagr REAL NOT NULL,
    is_sharpe REAL NOT NULL,
    oos_cagr REAL NOT NULL,
    oos_sharpe REAL NOT NULL,
    oos_maxdd REAL NOT NULL,
    oos_trades INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wf_folds_val_id
ON walk_forward_folds (val_id, fold_index);

CREATE TABLE IF NOT EXISTS cusum_series (
    val_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    z_score REAL NOT NULL,
    s_neg REAL NOT NULL,
    s_pos REAL NOT NULL,
    triggered INTEGER NOT NULL,
    PRIMARY KEY (val_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS paper_sessions (
    session_id TEXT PRIMARY KEY,
    started_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    broker_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    gate_verdict TEXT NOT NULL,
    is_smoke_test INTEGER NOT NULL,
    initial_equity REAL NOT NULL,
    current_equity REAL NOT NULL,
    peak_equity REAL NOT NULL,
    current_drawdown REAL NOT NULL,
    cusum_s_neg REAL NOT NULL,
    cycles_completed INTEGER NOT NULL,
    halt_reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_positions (
    session_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty REAL NOT NULL,
    avg_cost REAL NOT NULL,
    market_price REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (session_id, symbol)
);

CREATE TABLE IF NOT EXISTS paper_orders (
    order_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    expected_price REAL NOT NULL,
    fill_price REAL NOT NULL,
    slippage_ticks REAL NOT NULL,
    commission_usd REAL NOT NULL,
    status TEXT NOT NULL,
    broker_order_id TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_orders_session
ON paper_orders (session_id, ts_utc);

CREATE TABLE IF NOT EXISTS paper_equity_snapshots (
    session_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    equity REAL NOT NULL,
    cash REAL NOT NULL,
    gross_exposure REAL NOT NULL,
    drawdown REAL NOT NULL,
    daily_return REAL NOT NULL,
    cusum_s_neg REAL NOT NULL,
    PRIMARY KEY (session_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS kill_switch_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    observed_value REAL NOT NULL,
    threshold_value REAL NOT NULL,
    action_taken TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kill_switch_session
ON kill_switch_events (session_id, ts_utc);

CREATE TABLE IF NOT EXISTS research_trials (
    trial_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    commission_model TEXT NOT NULL,
    deadband_enabled INTEGER NOT NULL,
    n_grid_candidates INTEGER NOT NULL,
    cumulative_trials INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    notes TEXT NOT NULL,
    track TEXT NOT NULL DEFAULT 'etf_legacy'
);

CREATE TABLE IF NOT EXISTS fx_bars_bid_ask (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    bid_open REAL NOT NULL,
    bid_high REAL NOT NULL,
    bid_low REAL NOT NULL,
    bid_close REAL NOT NULL,
    ask_open REAL NOT NULL,
    ask_high REAL NOT NULL,
    ask_low REAL NOT NULL,
    ask_close REAL NOT NULL,
    mid_open REAL NOT NULL,
    mid_high REAL NOT NULL,
    mid_low REAL NOT NULL,
    mid_close REAL NOT NULL,
    spread_pips REAL NOT NULL,
    volume REAL NOT NULL,
    provider TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (symbol, timeframe, ts_utc)
);

CREATE INDEX IF NOT EXISTS idx_fx_bars_symbol_tf_ts
ON fx_bars_bid_ask (symbol, timeframe, ts_utc);

CREATE TABLE IF NOT EXISTS cftc_tff_raw (
    cftc_contract_market_code TEXT NOT NULL,
    symbol TEXT NOT NULL,
    report_date TEXT NOT NULL,
    market_name TEXT NOT NULL,
    open_interest_all INTEGER NOT NULL,
    dealer_positions_long_all INTEGER NOT NULL,
    dealer_positions_short_all INTEGER NOT NULL,
    scheduled_release_utc TEXT NOT NULL,
    available_ts_utc TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (cftc_contract_market_code, report_date)
);

CREATE TABLE IF NOT EXISTS fx_short_rates (
    currency TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    rate_decimal REAL NOT NULL,
    rate_name TEXT NOT NULL,
    source TEXT NOT NULL,
    available_date TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (currency, obs_date)
);

CREATE TABLE IF NOT EXISTS fx_macro_vol (
    series_id TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    value REAL NOT NULL,
    source TEXT NOT NULL,
    available_date TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (series_id, obs_date)
);

CREATE TABLE IF NOT EXISTS fx_equity_indices (
    currency TEXT NOT NULL,
    index_symbol TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    adj_close REAL NOT NULL,
    provider TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    PRIMARY KEY (currency, obs_date)
);
"""


class SQLiteStorage:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[aiosqlite.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn

    async def initialize(self) -> None:
        async with self._connection() as conn:
            await conn.executescript(SCHEMA_SQL)
            cursor = await conn.execute("PRAGMA table_info(research_trials);")
            cols = {str(r["name"]) for r in await cursor.fetchall()}
            if "track" not in cols:
                await conn.execute(
                    "ALTER TABLE research_trials ADD COLUMN track TEXT DEFAULT 'etf_legacy';"
                )
            await conn.commit()

    async def get_journal_mode(self) -> str:
        async with self._connection() as conn:
            cursor = await conn.execute("PRAGMA journal_mode;")
            row = await cursor.fetchone()
            return str(row[0]).lower() if row else "unknown"

    async def upsert_bars(self, bars: Sequence[Bar]) -> int:
        if not bars:
            return 0

        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                bar.symbol,
                bar.timeframe,
                format_utc_iso(bar.ts_utc),
                bar.open,
                bar.high,
                bar.low,
                bar.close,
                bar.volume,
                bar.adj_close if bar.adj_close is not None else bar.close,
                1 if bar.is_us_rth else 0,
                bar.provider,
                now_iso,
            )
            for bar in bars
        ]

        query = """
        INSERT INTO ohlcv_bars (
            symbol, timeframe, ts_utc, open, high, low, close, volume,
            adj_close, is_us_rth, provider, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, timeframe, ts_utc) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            volume = excluded.volume,
            adj_close = excluded.adj_close,
            is_us_rth = excluded.is_us_rth,
            provider = excluded.provider,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def record_ingestion_run(
        self,
        *,
        run_id: str,
        started_at_utc: datetime,
        finished_at_utc: datetime,
        provider: str,
        symbol: str,
        timeframe: str,
        bars_fetched: int,
        bars_upserted: int,
        bars_rejected: int,
        min_ts_utc: datetime | None,
        max_ts_utc: datetime | None,
        status: str,
        notes: str = "",
    ) -> None:
        query = """
        INSERT INTO ingestion_runs (
            run_id, started_at_utc, finished_at_utc, provider, symbol, timeframe,
            bars_fetched, bars_upserted, bars_rejected, min_ts_utc, max_ts_utc,
            status, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            started_at_utc = excluded.started_at_utc,
            finished_at_utc = excluded.finished_at_utc,
            provider = excluded.provider,
            symbol = excluded.symbol,
            timeframe = excluded.timeframe,
            bars_fetched = excluded.bars_fetched,
            bars_upserted = excluded.bars_upserted,
            bars_rejected = excluded.bars_rejected,
            min_ts_utc = excluded.min_ts_utc,
            max_ts_utc = excluded.max_ts_utc,
            status = excluded.status,
            notes = excluded.notes;
        """
        async with self._connection() as conn:
            await conn.execute(
                query,
                (
                    run_id,
                    format_utc_iso(started_at_utc),
                    format_utc_iso(finished_at_utc),
                    provider,
                    symbol,
                    timeframe,
                    bars_fetched,
                    bars_upserted,
                    bars_rejected,
                    format_utc_iso(min_ts_utc) if min_ts_utc else None,
                    format_utc_iso(max_ts_utc) if max_ts_utc else None,
                    status,
                    notes,
                ),
            )
            await conn.commit()

    async def log_event(self, event: AgentEvent) -> int:
        query = """
        INSERT INTO agent_events (ts_utc, agent, level, event_type, payload_json)
        VALUES (?, ?, ?, ?, ?);
        """
        payload_str = json.dumps(event.payload, ensure_ascii=False, default=str)
        async with self._connection() as conn:
            cursor = await conn.execute(
                query,
                (
                    format_utc_iso(event.ts_utc),
                    event.agent,
                    event.level,
                    event.event_type,
                    payload_str,
                ),
            )
            await conn.commit()
            return int(cursor.lastrowid or 0)

    async def load_bars(
        self,
        symbol: str,
        timeframe: str,
        rth_only: bool = False,
    ) -> list[Bar]:
        sql = """
        SELECT symbol, timeframe, ts_utc, open, high, low, close, volume,
               adj_close, is_us_rth, provider
        FROM ohlcv_bars
        WHERE symbol = ? AND timeframe = ?
        """
        params: list[Any] = [symbol, timeframe]
        if rth_only:
            sql += " AND is_us_rth = 1"
        sql += " ORDER BY ts_utc ASC;"

        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()

        return [
            Bar(
                symbol=row["symbol"],
                timeframe=row["timeframe"],
                ts_utc=parse_utc_iso(row["ts_utc"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                adj_close=float(row["adj_close"]) if row["adj_close"] is not None else None,
                is_us_rth=bool(row["is_us_rth"]),
                provider=row["provider"],
            )
            for row in rows
        ]

    async def get_bars(
        self,
        symbol: str,
        timeframe: str,
        *,
        rth_only: bool = False,
    ) -> list[Bar]:
        return await self.load_bars(symbol, timeframe, rth_only=rth_only)

    async def save_simulation(
        self,
        summary: SimulationSummary,
        trades: Sequence[ExecutionReport],
        curve: Sequence[PortfolioSnapshot],
    ) -> None:
        run_query = """
        INSERT INTO simulation_runs (
            sim_id, created_at_utc, strategy_name, timeframe, initial_capital,
            final_equity, total_return, cagr, annual_vol, realized_var_95_1m,
            sharpe_simple, max_drawdown, total_trades, total_commissions,
            total_slippage, params_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sim_id) DO UPDATE SET
            created_at_utc = excluded.created_at_utc,
            strategy_name = excluded.strategy_name,
            timeframe = excluded.timeframe,
            initial_capital = excluded.initial_capital,
            final_equity = excluded.final_equity,
            total_return = excluded.total_return,
            cagr = excluded.cagr,
            annual_vol = excluded.annual_vol,
            realized_var_95_1m = excluded.realized_var_95_1m,
            sharpe_simple = excluded.sharpe_simple,
            max_drawdown = excluded.max_drawdown,
            total_trades = excluded.total_trades,
            total_commissions = excluded.total_commissions,
            total_slippage = excluded.total_slippage,
            params_json = excluded.params_json;
        """
        trade_query = """
        INSERT INTO simulated_trades (
            sim_id, strategy_name, symbol, side, qty, signal_ts_utc,
            fill_ts_utc, fill_price, commission_usd, slippage_usd,
            realized_pnl, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        curve_query = """
        INSERT INTO equity_curve (
            sim_id, ts_utc, equity, cash, gross_exposure, net_exposure,
            vol_45d_annual, var_45d_1m, vol_scalar, drawdown
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sim_id, ts_utc) DO UPDATE SET
            equity = excluded.equity,
            cash = excluded.cash,
            gross_exposure = excluded.gross_exposure,
            net_exposure = excluded.net_exposure,
            vol_45d_annual = excluded.vol_45d_annual,
            var_45d_1m = excluded.var_45d_1m,
            vol_scalar = excluded.vol_scalar,
            drawdown = excluded.drawdown;
        """

        filled_trades = [t for t in trades if t.status == "FILLED"]
        trade_rows = [
            (
                summary.sim_id,
                t.strategy_name or summary.strategy_name,
                t.symbol,
                t.side,
                t.filled_quantity,
                format_utc_iso(t.signal_ts_utc or t.ts_utc),
                format_utc_iso(t.ts_utc),
                t.fill_price,
                t.commission_usd,
                t.slippage_usd,
                t.realized_pnl,
                t.reason,
            )
            for t in filled_trades
        ]
        curve_rows = [
            (
                summary.sim_id,
                format_utc_iso(pt.ts_utc),
                pt.equity,
                pt.cash,
                pt.gross_exposure,
                pt.net_exposure,
                pt.vol_45d_annual,
                pt.var_45d_1m,
                pt.vol_scalar,
                pt.drawdown,
            )
            for pt in curve
        ]

        async with self._connection() as conn:
            await conn.execute(
                run_query,
                (
                    summary.sim_id,
                    format_utc_iso(summary.created_at_utc),
                    summary.strategy_name,
                    summary.timeframe,
                    summary.initial_capital,
                    summary.final_equity,
                    summary.total_return,
                    summary.cagr,
                    summary.annual_vol,
                    summary.realized_var_95_1m,
                    summary.sharpe_simple,
                    summary.max_drawdown,
                    summary.total_trades,
                    summary.total_commissions,
                    summary.total_slippage,
                    json.dumps(summary.params, ensure_ascii=False, default=str),
                ),
            )
            await conn.execute("DELETE FROM simulated_trades WHERE sim_id = ?;", (summary.sim_id,))
            if trade_rows:
                await conn.executemany(trade_query, trade_rows)
            if curve_rows:
                await conn.executemany(curve_query, curve_rows)
            await conn.commit()

    async def get_simulation_runs(self) -> list[dict[str, Any]]:
        query = """
        SELECT sim_id, created_at_utc, strategy_name, timeframe, initial_capital,
               final_equity, total_return, cagr, annual_vol, realized_var_95_1m,
               sharpe_simple, max_drawdown, total_trades, total_commissions,
               total_slippage, params_json
        FROM simulation_runs
        ORDER BY created_at_utc ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query)
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_simulated_trades(self, sim_id: str) -> list[dict[str, Any]]:
        query = """
        SELECT id, sim_id, strategy_name, symbol, side, qty, signal_ts_utc,
               fill_ts_utc, fill_price, commission_usd, slippage_usd,
               realized_pnl, reason
        FROM simulated_trades
        WHERE sim_id = ?
        ORDER BY fill_ts_utc ASC, id ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query, (sim_id,))
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_equity_curve(self, sim_id: str) -> list[dict[str, Any]]:
        query = """
        SELECT sim_id, ts_utc, equity, cash, gross_exposure, net_exposure,
               vol_45d_annual, var_45d_1m, vol_scalar, drawdown
        FROM equity_curve
        WHERE sim_id = ?
        ORDER BY ts_utc ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query, (sim_id,))
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def save_validation_report(self, report: ValidationReport) -> None:
        wf = report.walk_forward
        gates_payload = [g.model_dump(mode="json") for g in report.gates]
        cusum_points_meta = {
            pt.ts_utc: {
                "s_yellow": pt.s_yellow,
                "yellow_triggered": pt.yellow_triggered,
                "period_return": pt.period_return,
            }
            for pt in report.cusum.points
        }
        report_payload = {
            "val_id": report.val_id,
            "created_at_utc": format_utc_iso(report.created_at_utc),
            "strategy_name": report.strategy_name,
            "asset_class": report.asset_class,
            "verdict": report.verdict,
            "verdict_strict": report.verdict_strict,
            "verdict_realistic": report.verdict_realistic,
            "verdict_calibrated": report.verdict_calibrated,
            "failed_gates": list(report.failed_gates),
            "realistic_etf_audit": report.realistic_etf_audit.model_dump(mode="json"),
            "calibrated_audit": report.calibrated_audit.model_dump(mode="json"),
            "plateau": report.plateau.model_dump(mode="json") if report.plateau is not None else None,
            "diagnostics": list(report.diagnostics),
            "oos_sortino": report.oos_sortino,
            "oos_calmar": report.oos_calmar,
            "oos_recovery_factor": report.oos_recovery_factor,
            "positive_oos_years_ratio": report.positive_oos_years_ratio,
            "excess_return_used": report.excess_return_used,
            "walk_forward_summary": {
                "train_days": wf.train_days,
                "test_days": wf.test_days,
                "step_days": wf.step_days,
                "embargo_days": wf.embargo_days,
                "n_folds": len(wf.folds),
                "folds_count": len(wf.folds),
                "n_grid_candidates": wf.n_grid_candidates,
                "n_trials_evaluated": wf.n_trials_evaluated,
                "is_cagr_mean": wf.is_cagr_mean,
                "oos_total_return": wf.oos_total_return,
                "oos_cagr": wf.oos_cagr,
                "oos_annual_vol": wf.oos_annual_vol,
                "oos_sharpe": wf.oos_sharpe,
                "oos_max_drawdown": wf.oos_max_drawdown,
                "oos_return_over_maxdd": wf.oos_return_over_maxdd,
                "oos_calmar": wf.oos_calmar,
                "oos_recovery_factor": wf.oos_recovery_factor,
                "positive_oos_years_ratio": wf.positive_oos_years_ratio,
                "excess_return_used": wf.excess_return_used,
                "wfe": wf.wfe,
                "notes": list(wf.notes),
            },
            "dsr": report.dsr.model_dump(mode="json"),
            "monte_carlo": report.monte_carlo.model_dump(mode="json"),
            "darwinia": report.darwinia.model_dump(mode="json"),
            "cusum_summary": {
                "frequency": report.cusum.frequency,
                "winsor_sigma": report.cusum.winsor_sigma,
                "k": report.cusum.k,
                "h": report.cusum.h,
                "k_yellow": report.cusum.k_yellow,
                "h_yellow": report.cusum.h_yellow,
                "ref_window": report.cusum.ref_window,
                "max_s_neg": report.cusum.max_s_neg,
                "last_s_neg": report.cusum.last_s_neg,
                "max_s_yellow": report.cusum.max_s_yellow,
                "last_s_yellow": report.cusum.last_s_yellow,
                "trigger_count": report.cusum.trigger_count,
                "red_triggers": report.cusum.red_triggers,
                "yellow_triggers": report.cusum.yellow_triggers,
                "active_status": report.cusum.active_status,
                "ever_triggered": report.cusum.ever_triggered,
                "active_alarm": report.cusum.active_alarm,
                "passed": report.cusum.passed,
            },
            "cusum_points_meta": cusum_points_meta,
        }

        val_query = """
        INSERT INTO validation_runs (
            val_id, created_at_utc, strategy_name, verdict, wfe, sharpe_oos,
            return_over_maxdd, dsr, n_trials, mc_p05_return, mc_p95_maxdd,
            darwinia_rating, cusum_max_s_neg, cusum_triggers, gates_json, report_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(val_id) DO UPDATE SET
            created_at_utc = excluded.created_at_utc,
            strategy_name = excluded.strategy_name,
            verdict = excluded.verdict,
            wfe = excluded.wfe,
            sharpe_oos = excluded.sharpe_oos,
            return_over_maxdd = excluded.return_over_maxdd,
            dsr = excluded.dsr,
            n_trials = excluded.n_trials,
            mc_p05_return = excluded.mc_p05_return,
            mc_p95_maxdd = excluded.mc_p95_maxdd,
            darwinia_rating = excluded.darwinia_rating,
            cusum_max_s_neg = excluded.cusum_max_s_neg,
            cusum_triggers = excluded.cusum_triggers,
            gates_json = excluded.gates_json,
            report_json = excluded.report_json;
        """
        fold_query = """
        INSERT INTO walk_forward_folds (
            val_id, fold_index, train_start, train_end, test_start, test_end,
            selected_params_json, is_cagr, is_sharpe, oos_cagr, oos_sharpe,
            oos_maxdd, oos_trades
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        cusum_query = """
        INSERT INTO cusum_series (
            val_id, ts_utc, z_score, s_neg, s_pos, triggered
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(val_id, ts_utc) DO UPDATE SET
            z_score = excluded.z_score,
            s_neg = excluded.s_neg,
            s_pos = excluded.s_pos,
            triggered = excluded.triggered;
        """
        curve_query = """
        INSERT INTO equity_curve (
            sim_id, ts_utc, equity, cash, gross_exposure, net_exposure,
            vol_45d_annual, var_45d_1m, vol_scalar, drawdown
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sim_id, ts_utc) DO UPDATE SET
            equity = excluded.equity,
            cash = excluded.cash,
            gross_exposure = excluded.gross_exposure,
            net_exposure = excluded.net_exposure,
            vol_45d_annual = excluded.vol_45d_annual,
            var_45d_1m = excluded.var_45d_1m,
            vol_scalar = excluded.vol_scalar,
            drawdown = excluded.drawdown;
        """

        fold_rows = [
            (
                report.val_id,
                f.fold_index,
                f.train_start,
                f.train_end,
                f.test_start,
                f.test_end,
                json.dumps(f.selected_params, ensure_ascii=False, default=str),
                f.is_cagr,
                f.is_sharpe,
                f.oos_cagr,
                f.oos_sharpe,
                f.oos_maxdd,
                f.oos_trades,
            )
            for f in wf.folds
        ]
        cusum_rows = [
            (
                report.val_id,
                pt.ts_utc,
                pt.z_score,
                pt.s_neg,
                pt.s_pos,
                1 if pt.triggered else 0,
            )
            for pt in report.cusum.points
        ]
        curve_rows = [
            (
                report.val_id,
                format_utc_iso(pt.ts_utc),
                pt.equity,
                pt.cash,
                pt.gross_exposure,
                pt.net_exposure,
                pt.vol_45d_annual,
                pt.var_45d_1m,
                pt.vol_scalar,
                pt.drawdown,
            )
            for pt in wf.oos_curve
        ]

        async with self._connection() as conn:
            await conn.execute(
                val_query,
                (
                    report.val_id,
                    format_utc_iso(report.created_at_utc),
                    report.strategy_name,
                    report.verdict,
                    wf.wfe,
                    wf.oos_sharpe,
                    wf.oos_return_over_maxdd,
                    report.dsr.dsr,
                    report.dsr.n_trials,
                    report.monte_carlo.total_return.p05,
                    report.monte_carlo.max_drawdown.p95,
                    report.darwinia.rating,
                    report.cusum.max_s_neg,
                    report.cusum.trigger_count,
                    json.dumps(gates_payload, ensure_ascii=False, default=str),
                    json.dumps(report_payload, ensure_ascii=False, default=str),
                ),
            )
            await conn.execute("DELETE FROM walk_forward_folds WHERE val_id = ?;", (report.val_id,))
            if fold_rows:
                await conn.executemany(fold_query, fold_rows)
            await conn.execute("DELETE FROM cusum_series WHERE val_id = ?;", (report.val_id,))
            if cusum_rows:
                await conn.executemany(cusum_query, cusum_rows)
            if curve_rows:
                await conn.executemany(curve_query, curve_rows)
            await conn.commit()

    async def get_latest_validations(self) -> list[dict[str, Any]]:
        query = """
        SELECT v.*
        FROM validation_runs v
        INNER JOIN (
            SELECT strategy_name, MAX(rowid) AS max_rowid
            FROM validation_runs
            GROUP BY strategy_name
        ) latest
            ON v.strategy_name = latest.strategy_name
           AND v.rowid = latest.max_rowid
        ORDER BY v.strategy_name ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query)
            rows = await cursor.fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            strict_gates = json.loads(item.pop("gates_json"))
            report_data = json.loads(item.pop("report_json"))
            strict_failed = report_data.get("failed_gates", [])
            verdict_strict = report_data.get("verdict_strict", item["verdict"])
            realistic_block = report_data.get(
                "realistic_etf_audit",
                {
                    "verdict": item["verdict"],
                    "gates": strict_gates,
                    "failed_gates": strict_failed,
                },
            )
            item["gates"] = strict_gates
            item["asset_class"] = report_data.get("asset_class", "etf_daily")
            item["verdict_strict"] = verdict_strict
            item["verdict_realistic"] = report_data.get(
                "verdict_realistic", realistic_block.get("verdict", item["verdict"])
            )
            calibrated_block = report_data.get(
                "calibrated_audit",
                {
                    "profile": item["asset_class"],
                    "verdict": item["verdict_realistic"],
                    "gates": realistic_block.get("gates", strict_gates),
                    "failed_gates": realistic_block.get("failed_gates", strict_failed),
                },
            )
            item["verdict_calibrated"] = report_data.get(
                "verdict_calibrated", calibrated_block.get("verdict", item["verdict"])
            )
            item["realistic_etf_audit"] = realistic_block
            item["calibrated_audit"] = calibrated_block
            item["plateau"] = report_data.get("plateau")
            item["oos_calmar"] = report_data.get("oos_calmar", 0.0)
            item["oos_recovery_factor"] = report_data.get(
                "oos_recovery_factor", item.get("return_over_maxdd", 0.0)
            )
            item["positive_oos_years_ratio"] = report_data.get("positive_oos_years_ratio", 0.0)
            item["excess_return_used"] = bool(report_data.get("excess_return_used", False))
            dsr_d = report_data.get("dsr", {})
            item["psr"] = float(dsr_d.get("psr", 0.0))
            item["rho_ar1"] = float(dsr_d.get("rho_ar1", 0.0))
            cu_d = report_data.get("cusum_summary", {})
            item["cusum_active_status"] = cu_d.get("active_status", "OK")
            item["failed_gates"] = strict_failed
            item["diagnostics"] = report_data.get("diagnostics", [])
            results.append(item)
        return results

    async def get_validation_detail(self, val_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT * FROM validation_runs WHERE val_id = ?;",
                (val_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None

            fold_cursor = await conn.execute(
                """
                SELECT fold_index, train_start, train_end, test_start, test_end,
                       selected_params_json, is_cagr, is_sharpe, oos_cagr,
                       oos_sharpe, oos_maxdd, oos_trades
                FROM walk_forward_folds
                WHERE val_id = ?
                ORDER BY fold_index ASC;
                """,
                (val_id,),
            )
            fold_rows = await fold_cursor.fetchall()

        item = dict(row)
        gates = json.loads(item.pop("gates_json"))
        report_data = json.loads(item.pop("report_json"))
        folds = []
        for f_row in fold_rows:
            f_dict = dict(f_row)
            f_dict["selected_params"] = json.loads(f_dict.pop("selected_params_json"))
            folds.append(f_dict)

        strict_failed = report_data.get("failed_gates", [])
        verdict_strict = report_data.get("verdict_strict", item["verdict"])
        realistic_block = report_data.get(
            "realistic_etf_audit",
            {
                "verdict": item["verdict"],
                "gates": gates,
                "failed_gates": strict_failed,
            },
        )

        asset_class = report_data.get("asset_class", "etf_daily")
        calibrated_block = report_data.get(
            "calibrated_audit",
            {
                "profile": asset_class,
                "verdict": report_data.get(
                    "verdict_realistic", realistic_block.get("verdict", item["verdict"])
                ),
                "gates": realistic_block.get("gates", gates),
                "failed_gates": realistic_block.get("failed_gates", strict_failed),
            },
        )

        return {
            **item,
            "asset_class": asset_class,
            "verdict_strict": verdict_strict,
            "verdict_realistic": report_data.get(
                "verdict_realistic", realistic_block.get("verdict", item["verdict"])
            ),
            "verdict_calibrated": report_data.get(
                "verdict_calibrated", calibrated_block.get("verdict", item["verdict"])
            ),
            "gates": gates,
            "failed_gates": strict_failed,
            "realistic_etf_audit": realistic_block,
            "calibrated_audit": calibrated_block,
            "plateau": report_data.get("plateau"),
            "diagnostics": report_data.get("diagnostics", []),
            "oos_sortino": report_data.get("oos_sortino", 0.0),
            "oos_calmar": report_data.get("oos_calmar", 0.0),
            "oos_recovery_factor": report_data.get(
                "oos_recovery_factor", item.get("return_over_maxdd", 0.0)
            ),
            "positive_oos_years_ratio": report_data.get("positive_oos_years_ratio", 0.0),
            "excess_return_used": bool(report_data.get("excess_return_used", False)),
            "walk_forward": {
                **report_data.get("walk_forward_summary", {}),
                "folds": folds,
            },
            "dsr_detail": report_data.get("dsr", {}),
            "monte_carlo": report_data.get("monte_carlo", {}),
            "darwinia": report_data.get("darwinia", {}),
            "cusum": report_data.get("cusum_summary", {}),
        }

    async def get_validation_series(self, val_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT val_id, strategy_name, verdict, report_json FROM validation_runs WHERE val_id = ?;",
                (val_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None

            curve_cursor = await conn.execute(
                """
                SELECT ts_utc, equity, cash, gross_exposure, net_exposure,
                       vol_45d_annual, var_45d_1m, vol_scalar, drawdown
                FROM equity_curve
                WHERE sim_id = ?
                ORDER BY ts_utc ASC;
                """,
                (val_id,),
            )
            curve_rows = await curve_cursor.fetchall()

            cusum_cursor = await conn.execute(
                """
                SELECT ts_utc, z_score, s_neg, s_pos, triggered
                FROM cusum_series
                WHERE val_id = ?
                ORDER BY ts_utc ASC;
                """,
                (val_id,),
            )
            cusum_rows = await cusum_cursor.fetchall()

        report_data = json.loads(row["report_json"])
        cusum_meta = report_data.get("cusum_summary", {})
        points_meta = report_data.get("cusum_points_meta", {})
        return {
            "val_id": row["val_id"],
            "strategy_name": row["strategy_name"],
            "verdict": row["verdict"],
            "cusum_frequency": cusum_meta.get("frequency", "monthly"),
            "cusum_k": cusum_meta.get("k", 0.25),
            "cusum_threshold_h": cusum_meta.get("h", 3.5),
            "cusum_yellow_k": cusum_meta.get("k_yellow", 0.15),
            "cusum_yellow_h": cusum_meta.get("h_yellow", 2.5),
            "cusum_winsor_sigma": cusum_meta.get("winsor_sigma", 3.0),
            "cusum_active_status": cusum_meta.get("active_status", "OK"),
            "oos_curve": [dict(r) for r in curve_rows],
            "cusum": [
                {
                    "ts_utc": r["ts_utc"],
                    "z_score": float(r["z_score"]),
                    "s_neg": float(r["s_neg"]),
                    "s_pos": float(r["s_pos"]),
                    "triggered": bool(r["triggered"]),
                    "s_yellow": float(points_meta.get(r["ts_utc"], {}).get("s_yellow", r["s_neg"])),
                    "yellow_triggered": bool(
                        points_meta.get(r["ts_utc"], {}).get("yellow_triggered", False)
                    ),
                }
                for r in cusum_rows
            ],
        }

    async def get_latest_validation_verdict(self, strategy_name: str) -> str | None:
        query = """
        SELECT verdict
        FROM validation_runs
        WHERE strategy_name = ?
        ORDER BY rowid DESC
        LIMIT 1;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query, (strategy_name,))
            row = await cursor.fetchone()
        return str(row["verdict"]) if row is not None else None

    async def upsert_paper_session(self, summary: PaperSessionSummary) -> None:
        query = """
        INSERT INTO paper_sessions (
            session_id, started_at_utc, updated_at_utc, strategy_name, broker_mode,
            status, gate_verdict, is_smoke_test, initial_equity, current_equity,
            peak_equity, current_drawdown, cusum_s_neg, cycles_completed, halt_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            updated_at_utc = excluded.updated_at_utc,
            status = excluded.status,
            gate_verdict = excluded.gate_verdict,
            is_smoke_test = excluded.is_smoke_test,
            current_equity = excluded.current_equity,
            peak_equity = excluded.peak_equity,
            current_drawdown = excluded.current_drawdown,
            cusum_s_neg = excluded.cusum_s_neg,
            cycles_completed = excluded.cycles_completed,
            halt_reason = excluded.halt_reason;
        """
        async with self._connection() as conn:
            await conn.execute(
                query,
                (
                    summary.session_id,
                    format_utc_iso(summary.started_at_utc),
                    format_utc_iso(summary.updated_at_utc),
                    summary.strategy_name,
                    summary.broker_mode,
                    summary.status,
                    summary.gate_verdict,
                    1 if summary.is_smoke_test else 0,
                    summary.initial_equity,
                    summary.current_equity,
                    summary.peak_equity,
                    summary.current_drawdown,
                    summary.cusum_s_neg,
                    summary.cycles_completed,
                    summary.halt_reason,
                ),
            )
            await conn.commit()

    @staticmethod
    def _row_to_paper_session(row: aiosqlite.Row) -> PaperSessionSummary:
        return PaperSessionSummary(
            session_id=row["session_id"],
            started_at_utc=parse_utc_iso(row["started_at_utc"]),
            updated_at_utc=parse_utc_iso(row["updated_at_utc"]),
            strategy_name=row["strategy_name"],
            broker_mode=row["broker_mode"],
            status=row["status"],
            gate_verdict=row["gate_verdict"],
            is_smoke_test=bool(row["is_smoke_test"]),
            initial_equity=float(row["initial_equity"]),
            current_equity=float(row["current_equity"]),
            peak_equity=float(row["peak_equity"]),
            current_drawdown=float(row["current_drawdown"]),
            cusum_s_neg=float(row["cusum_s_neg"]),
            cycles_completed=int(row["cycles_completed"]),
            halt_reason=str(row["halt_reason"] or ""),
        )

    async def get_paper_session(self, session_id: str) -> PaperSessionSummary | None:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT * FROM paper_sessions WHERE session_id = ?;",
                (session_id,),
            )
            row = await cursor.fetchone()
        return self._row_to_paper_session(row) if row is not None else None

    async def get_latest_paper_session(
        self,
        strategy_name: str | None = None,
    ) -> PaperSessionSummary | None:
        if strategy_name:
            sql = """
            SELECT * FROM paper_sessions
            WHERE strategy_name = ?
            ORDER BY updated_at_utc DESC, rowid DESC
            LIMIT 1;
            """
            params: tuple[Any, ...] = (strategy_name,)
        else:
            sql = """
            SELECT * FROM paper_sessions
            ORDER BY updated_at_utc DESC, rowid DESC
            LIMIT 1;
            """
            params = ()
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            row = await cursor.fetchone()
        return self._row_to_paper_session(row) if row is not None else None

    async def replace_paper_positions(
        self,
        session_id: str,
        positions: Mapping[str, BrokerPosition],
        updated_at_utc: datetime,
    ) -> None:
        ts_iso = format_utc_iso(updated_at_utc)
        rows = [
            (
                session_id,
                pos.symbol,
                pos.qty,
                pos.avg_cost,
                pos.market_price,
                pos.unrealized_pnl,
                ts_iso,
            )
            for pos in positions.values()
            if abs(pos.qty) > 1e-12
        ]
        insert_sql = """
        INSERT INTO paper_positions (
            session_id, symbol, qty, avg_cost, market_price, unrealized_pnl, updated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """
        async with self._connection() as conn:
            await conn.execute("DELETE FROM paper_positions WHERE session_id = ?;", (session_id,))
            if rows:
                await conn.executemany(insert_sql, rows)
            await conn.commit()

    async def get_paper_positions(self, session_id: str) -> dict[str, BrokerPosition]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT symbol, qty, avg_cost, market_price, unrealized_pnl
                FROM paper_positions
                WHERE session_id = ?
                ORDER BY symbol ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
        return {
            row["symbol"]: BrokerPosition(
                symbol=row["symbol"],
                qty=float(row["qty"]),
                avg_cost=float(row["avg_cost"]),
                market_price=float(row["market_price"]),
                unrealized_pnl=float(row["unrealized_pnl"]),
            )
            for row in rows
        }

    async def record_paper_order(
        self,
        session_id: str,
        order: BrokerOrderStatus,
    ) -> None:
        query = """
        INSERT INTO paper_orders (
            order_id, session_id, ts_utc, symbol, side, qty, expected_price,
            fill_price, slippage_ticks, commission_usd, status, broker_order_id, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(order_id) DO UPDATE SET
            fill_price = excluded.fill_price,
            slippage_ticks = excluded.slippage_ticks,
            commission_usd = excluded.commission_usd,
            status = excluded.status,
            broker_order_id = excluded.broker_order_id,
            reason = excluded.reason;
        """
        async with self._connection() as conn:
            await conn.execute(
                query,
                (
                    order.order_id,
                    session_id,
                    format_utc_iso(order.ts_utc),
                    order.symbol,
                    order.side,
                    order.qty,
                    order.expected_price,
                    order.fill_price,
                    order.slippage_ticks,
                    order.commission_usd,
                    order.status,
                    order.broker_order_id,
                    order.reason,
                ),
            )
            await conn.commit()

    async def get_paper_orders(self, session_id: str) -> list[dict[str, Any]]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT order_id, session_id, ts_utc, symbol, side, qty, expected_price,
                       fill_price, slippage_ticks, commission_usd, status, broker_order_id, reason
                FROM paper_orders
                WHERE session_id = ?
                ORDER BY ts_utc ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def record_paper_equity_snapshot(
        self,
        *,
        session_id: str,
        ts_utc: datetime,
        equity: float,
        cash: float,
        gross_exposure: float,
        drawdown: float,
        daily_return: float,
        cusum_s_neg: float,
    ) -> None:
        query = """
        INSERT INTO paper_equity_snapshots (
            session_id, ts_utc, equity, cash, gross_exposure, drawdown,
            daily_return, cusum_s_neg
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id, ts_utc) DO UPDATE SET
            equity = excluded.equity,
            cash = excluded.cash,
            gross_exposure = excluded.gross_exposure,
            drawdown = excluded.drawdown,
            daily_return = excluded.daily_return,
            cusum_s_neg = excluded.cusum_s_neg;
        """
        async with self._connection() as conn:
            await conn.execute(
                query,
                (
                    session_id,
                    format_utc_iso(ts_utc),
                    equity,
                    cash,
                    gross_exposure,
                    drawdown,
                    daily_return,
                    cusum_s_neg,
                ),
            )
            await conn.commit()

    async def get_paper_equity_snapshots(self, session_id: str) -> list[dict[str, Any]]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT session_id, ts_utc, equity, cash, gross_exposure, drawdown,
                       daily_return, cusum_s_neg
                FROM paper_equity_snapshots
                WHERE session_id = ?
                ORDER BY ts_utc ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def record_kill_switch_event(self, event: KillSwitchEvent) -> int:
        query = """
        INSERT INTO kill_switch_events (
            session_id, ts_utc, rule_name, severity, observed_value,
            threshold_value, action_taken, details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """
        async with self._connection() as conn:
            cursor = await conn.execute(
                query,
                (
                    event.session_id,
                    format_utc_iso(event.ts_utc),
                    event.rule_name,
                    event.severity,
                    event.observed_value,
                    event.threshold_value,
                    event.action_taken,
                    json.dumps(event.details, ensure_ascii=False, default=str),
                ),
            )
            await conn.commit()
            return int(cursor.lastrowid or 0)

    async def get_kill_switch_events(
        self,
        session_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if session_id:
            sql = """
            SELECT id, session_id, ts_utc, rule_name, severity, observed_value,
                   threshold_value, action_taken, details_json
            FROM kill_switch_events
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?;
            """
            params: tuple[Any, ...] = (session_id, limit)
        else:
            sql = """
            SELECT id, session_id, ts_utc, rule_name, severity, observed_value,
                   threshold_value, action_taken, details_json
            FROM kill_switch_events
            ORDER BY id DESC
            LIMIT ?;
            """
            params = (limit,)
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()

        events: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json"))
            events.append(item)
        return events

    async def get_cumulative_research_trials(
        self,
        *,
        track: str | None = None,
    ) -> int:
        async with self._connection() as conn:
            if track is not None:
                cursor = await conn.execute(
                    "SELECT COALESCE(SUM(n_grid_candidates), 0) AS total "
                    "FROM research_trials WHERE track = ?;",
                    (track,),
                )
            else:
                cursor = await conn.execute(
                    "SELECT COALESCE(SUM(n_grid_candidates), 0) AS total FROM research_trials;"
                )
            row = await cursor.fetchone()
        return int(row["total"]) if row is not None else 0

    async def record_research_trial(
        self,
        *,
        trial_id: str,
        created_at_utc: datetime,
        strategy_name: str,
        commission_model: str,
        deadband_enabled: bool,
        n_grid_candidates: int,
        cumulative_trials: int,
        verdict: str,
        notes: str = "",
        track: str = "etf_legacy",
    ) -> None:
        query = """
        INSERT INTO research_trials (
            trial_id, created_at_utc, strategy_name, commission_model,
            deadband_enabled, n_grid_candidates, cumulative_trials, verdict, notes, track
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trial_id) DO UPDATE SET
            created_at_utc = excluded.created_at_utc,
            strategy_name = excluded.strategy_name,
            commission_model = excluded.commission_model,
            deadband_enabled = excluded.deadband_enabled,
            n_grid_candidates = excluded.n_grid_candidates,
            cumulative_trials = excluded.cumulative_trials,
            verdict = excluded.verdict,
            notes = excluded.notes,
            track = excluded.track;
        """
        async with self._connection() as conn:
            await conn.execute(
                query,
                (
                    trial_id,
                    format_utc_iso(created_at_utc),
                    strategy_name,
                    commission_model,
                    1 if deadband_enabled else 0,
                    int(n_grid_candidates),
                    int(cumulative_trials),
                    verdict,
                    notes,
                    track,
                ),
            )
            await conn.commit()

    async def get_research_trials(
        self,
        *,
        track: str | None = None,
    ) -> list[dict[str, Any]]:
        async with self._connection() as conn:
            if track is not None:
                cursor = await conn.execute(
                    """
                    SELECT trial_id, created_at_utc, strategy_name, commission_model,
                           deadband_enabled, n_grid_candidates, cumulative_trials,
                           verdict, notes, COALESCE(track, 'etf_legacy') AS track
                    FROM research_trials
                    WHERE COALESCE(track, 'etf_legacy') = ?
                    ORDER BY created_at_utc ASC, rowid ASC;
                    """,
                    (track,),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT trial_id, created_at_utc, strategy_name, commission_model,
                           deadband_enabled, n_grid_candidates, cumulative_trials,
                           verdict, notes, COALESCE(track, 'etf_legacy') AS track
                    FROM research_trials
                    ORDER BY created_at_utc ASC, rowid ASC;
                    """
                )
            rows = await cursor.fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["deadband_enabled"] = bool(item["deadband_enabled"])
            out.append(item)
        return out

    async def upsert_fx_bars(self, bars: Sequence[FXBidAskBar]) -> int:
        if not bars:
            return 0
        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                b.symbol,
                b.timeframe,
                format_utc_iso(b.ts_utc),
                b.bid_open,
                b.bid_high,
                b.bid_low,
                b.bid_close,
                b.ask_open,
                b.ask_high,
                b.ask_low,
                b.ask_close,
                b.mid_open,
                b.mid_high,
                b.mid_low,
                b.mid_close,
                b.spread_pips,
                b.volume,
                b.provider,
                now_iso,
            )
            for b in bars
        ]
        query = """
        INSERT INTO fx_bars_bid_ask (
            symbol, timeframe, ts_utc, bid_open, bid_high, bid_low, bid_close,
            ask_open, ask_high, ask_low, ask_close, mid_open, mid_high, mid_low,
            mid_close, spread_pips, volume, provider, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, timeframe, ts_utc) DO UPDATE SET
            bid_open = excluded.bid_open,
            bid_high = excluded.bid_high,
            bid_low = excluded.bid_low,
            bid_close = excluded.bid_close,
            ask_open = excluded.ask_open,
            ask_high = excluded.ask_high,
            ask_low = excluded.ask_low,
            ask_close = excluded.ask_close,
            mid_open = excluded.mid_open,
            mid_high = excluded.mid_high,
            mid_low = excluded.mid_low,
            mid_close = excluded.mid_close,
            spread_pips = excluded.spread_pips,
            volume = excluded.volume,
            provider = excluded.provider,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def load_fx_bars(
        self,
        symbol: str,
        timeframe: str,
    ) -> list[FXBidAskBar]:
        query = """
        SELECT symbol, timeframe, ts_utc, bid_open, bid_high, bid_low, bid_close,
               ask_open, ask_high, ask_low, ask_close, mid_open, mid_high, mid_low,
               mid_close, spread_pips, volume, provider
        FROM fx_bars_bid_ask
        WHERE symbol = ? AND timeframe = ?
        ORDER BY ts_utc ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query, (symbol.upper(), timeframe))
            rows = await cursor.fetchall()
        return [
            FXBidAskBar(
                symbol=row["symbol"],
                timeframe=row["timeframe"],
                ts_utc=parse_utc_iso(row["ts_utc"]),
                bid_open=float(row["bid_open"]),
                bid_high=float(row["bid_high"]),
                bid_low=float(row["bid_low"]),
                bid_close=float(row["bid_close"]),
                ask_open=float(row["ask_open"]),
                ask_high=float(row["ask_high"]),
                ask_low=float(row["ask_low"]),
                ask_close=float(row["ask_close"]),
                mid_open=float(row["mid_open"]),
                mid_high=float(row["mid_high"]),
                mid_low=float(row["mid_low"]),
                mid_close=float(row["mid_close"]),
                spread_pips=float(row["spread_pips"]),
                volume=float(row["volume"]),
                provider=row["provider"],
            )
            for row in rows
        ]

    async def upsert_cftc_tff(self, records: Sequence[CFTCTFFRecord]) -> int:
        if not records:
            return 0
        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                r.cftc_contract_market_code,
                r.symbol,
                r.report_date,
                r.market_name,
                int(r.open_interest_all),
                int(r.dealer_positions_long_all),
                int(r.dealer_positions_short_all),
                format_utc_iso(r.scheduled_release_utc),
                format_utc_iso(r.available_ts_utc),
                now_iso,
            )
            for r in records
        ]
        query = """
        INSERT INTO cftc_tff_raw (
            cftc_contract_market_code, symbol, report_date, market_name,
            open_interest_all, dealer_positions_long_all, dealer_positions_short_all,
            scheduled_release_utc, available_ts_utc, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cftc_contract_market_code, report_date) DO UPDATE SET
            symbol = excluded.symbol,
            market_name = excluded.market_name,
            open_interest_all = excluded.open_interest_all,
            dealer_positions_long_all = excluded.dealer_positions_long_all,
            dealer_positions_short_all = excluded.dealer_positions_short_all,
            scheduled_release_utc = excluded.scheduled_release_utc,
            available_ts_utc = excluded.available_ts_utc,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def load_cftc_tff(
        self,
        *,
        symbol: str | None = None,
        cftc_code: str | None = None,
    ) -> list[CFTCTFFRecord]:
        sql = """
        SELECT cftc_contract_market_code, symbol, report_date, market_name,
               open_interest_all, dealer_positions_long_all, dealer_positions_short_all,
               scheduled_release_utc, available_ts_utc
        FROM cftc_tff_raw
        WHERE 1=1
        """
        params: list[Any] = []
        if symbol is not None:
            sql += " AND symbol = ?"
            params.append(symbol.upper())
        if cftc_code is not None:
            sql += " AND cftc_contract_market_code = ?"
            params.append(str(cftc_code).zfill(6))
        sql += " ORDER BY report_date ASC;"
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
        return [
            CFTCTFFRecord(
                cftc_contract_market_code=str(row["cftc_contract_market_code"]),
                symbol=row["symbol"],
                report_date=row["report_date"],
                market_name=row["market_name"],
                open_interest_all=int(row["open_interest_all"]),
                dealer_positions_long_all=int(row["dealer_positions_long_all"]),
                dealer_positions_short_all=int(row["dealer_positions_short_all"]),
                scheduled_release_utc=parse_utc_iso(row["scheduled_release_utc"]),
                available_ts_utc=parse_utc_iso(row["available_ts_utc"]),
            )
            for row in rows
        ]

    async def upsert_fx_short_rates(self, points: Sequence[FXShortRatePoint]) -> int:
        if not points:
            return 0
        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                p.currency.upper(),
                p.obs_date,
                float(p.rate_decimal),
                p.rate_name,
                p.source,
                p.available_date,
                now_iso,
            )
            for p in points
        ]
        query = """
        INSERT INTO fx_short_rates (
            currency, obs_date, rate_decimal, rate_name, source,
            available_date, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(currency, obs_date) DO UPDATE SET
            rate_decimal = excluded.rate_decimal,
            rate_name = excluded.rate_name,
            source = excluded.source,
            available_date = excluded.available_date,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def load_fx_short_rates(
        self,
        currency: str | None = None,
    ) -> list[FXShortRatePoint]:
        if currency is not None:
            sql = """
            SELECT currency, obs_date, rate_decimal, rate_name, source, available_date
            FROM fx_short_rates
            WHERE currency = ?
            ORDER BY obs_date ASC;
            """
            params: tuple[Any, ...] = (currency.upper(),)
        else:
            sql = """
            SELECT currency, obs_date, rate_decimal, rate_name, source, available_date
            FROM fx_short_rates
            ORDER BY currency ASC, obs_date ASC;
            """
            params = ()
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
        return [
            FXShortRatePoint(
                currency=row["currency"],
                obs_date=row["obs_date"],
                rate_decimal=float(row["rate_decimal"]),
                rate_name=row["rate_name"],
                source=row["source"],
                available_date=row["available_date"],
            )
            for row in rows
        ]

    async def upsert_fx_macro_vol(self, points: Sequence[FXMacroVolPoint]) -> int:
        if not points:
            return 0
        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                p.series_id.upper(),
                p.obs_date,
                float(p.value),
                p.source,
                p.available_date,
                now_iso,
            )
            for p in points
        ]
        query = """
        INSERT INTO fx_macro_vol (
            series_id, obs_date, value, source, available_date, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(series_id, obs_date) DO UPDATE SET
            value = excluded.value,
            source = excluded.source,
            available_date = excluded.available_date,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def load_fx_macro_vol(
        self,
        series_id: str | None = None,
    ) -> list[FXMacroVolPoint]:
        if series_id is not None:
            sql = """
            SELECT series_id, obs_date, value, source, available_date
            FROM fx_macro_vol
            WHERE series_id = ?
            ORDER BY obs_date ASC;
            """
            params: tuple[Any, ...] = (series_id.upper(),)
        else:
            sql = """
            SELECT series_id, obs_date, value, source, available_date
            FROM fx_macro_vol
            ORDER BY series_id ASC, obs_date ASC;
            """
            params = ()
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
        return [
            FXMacroVolPoint(
                series_id=row["series_id"],
                obs_date=row["obs_date"],
                value=float(row["value"]),
                source=row["source"],
                available_date=row["available_date"],
            )
            for row in rows
        ]

    async def upsert_fx_equity_indices(self, bars: Sequence[FXEquityIndexBar]) -> int:
        if not bars:
            return 0
        now_iso = format_utc_iso(datetime.now(timezone.utc))
        rows = [
            (
                b.currency.upper(),
                b.index_symbol,
                b.obs_date,
                float(b.open),
                float(b.high),
                float(b.low),
                float(b.close),
                float(b.adj_close),
                b.provider,
                now_iso,
            )
            for b in bars
        ]
        query = """
        INSERT INTO fx_equity_indices (
            currency, index_symbol, obs_date, open, high, low, close,
            adj_close, provider, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(currency, obs_date) DO UPDATE SET
            index_symbol = excluded.index_symbol,
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            adj_close = excluded.adj_close,
            provider = excluded.provider,
            ingested_at_utc = excluded.ingested_at_utc;
        """
        async with self._connection() as conn:
            await conn.executemany(query, rows)
            await conn.commit()
        return len(rows)

    async def load_fx_equity_indices(
        self,
        currency: str | None = None,
    ) -> list[FXEquityIndexBar]:
        if currency is not None:
            sql = """
            SELECT currency, index_symbol, obs_date, open, high, low, close,
                   adj_close, provider
            FROM fx_equity_indices
            WHERE currency = ?
            ORDER BY obs_date ASC;
            """
            params: tuple[Any, ...] = (currency.upper(),)
        else:
            sql = """
            SELECT currency, index_symbol, obs_date, open, high, low, close,
                   adj_close, provider
            FROM fx_equity_indices
            ORDER BY currency ASC, obs_date ASC;
            """
            params = ()
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
        return [
            FXEquityIndexBar(
                currency=row["currency"],
                index_symbol=row["index_symbol"],
                obs_date=row["obs_date"],
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                adj_close=float(row["adj_close"]),
                provider=row["provider"],
            )
            for row in rows
        ]

    async def get_fx_coverage_summary(self) -> dict[str, Any]:
        async with self._connection() as conn:
            cur_bars = await conn.execute(
                """
                SELECT symbol, timeframe, MAX(provider) AS provider,
                       COUNT(*) AS rows, MIN(ts_utc) AS min_ts, MAX(ts_utc) AS max_ts,
                       AVG(spread_pips) AS avg_spread_pips
                FROM fx_bars_bid_ask
                GROUP BY symbol, timeframe
                ORDER BY symbol ASC, timeframe ASC;
                """
            )
            fx_bars = [
                {
                    "symbol": r["symbol"],
                    "timeframe": r["timeframe"],
                    "provider": r["provider"],
                    "rows": int(r["rows"]),
                    "min_ts": r["min_ts"],
                    "max_ts": r["max_ts"],
                    "avg_spread_pips": round(float(r["avg_spread_pips"]), 4)
                    if r["avg_spread_pips"] is not None
                    else None,
                }
                for r in await cur_bars.fetchall()
            ]

            cur_cftc = await conn.execute(
                """
                SELECT cftc_contract_market_code, symbol, COUNT(*) AS rows,
                       MIN(report_date) AS min_date, MAX(report_date) AS max_date,
                       MIN(available_ts_utc) AS min_avail, MAX(available_ts_utc) AS max_avail
                FROM cftc_tff_raw
                GROUP BY cftc_contract_market_code, symbol
                ORDER BY symbol ASC;
                """
            )
            cftc_rows = [
                {
                    "cftc_code": str(r["cftc_contract_market_code"]),
                    "symbol": r["symbol"],
                    "rows": int(r["rows"]),
                    "min_date": r["min_date"],
                    "max_date": r["max_date"],
                    "min_available_ts_utc": r["min_avail"],
                    "max_available_ts_utc": r["max_avail"],
                }
                for r in await cur_cftc.fetchall()
            ]

            cur_rates = await conn.execute(
                """
                SELECT currency, MAX(rate_name) AS rate_name, MAX(source) AS source,
                       COUNT(*) AS rows, MIN(obs_date) AS min_date, MAX(obs_date) AS max_date
                FROM fx_short_rates
                GROUP BY currency
                ORDER BY currency ASC;
                """
            )
            rate_rows = [
                {
                    "currency": r["currency"],
                    "rate_name": r["rate_name"],
                    "source": r["source"],
                    "rows": int(r["rows"]),
                    "min_date": r["min_date"],
                    "max_date": r["max_date"],
                }
                for r in await cur_rates.fetchall()
            ]

            cur_vol = await conn.execute(
                """
                SELECT series_id, MAX(source) AS source, COUNT(*) AS rows,
                       MIN(obs_date) AS min_date, MAX(obs_date) AS max_date
                FROM fx_macro_vol
                GROUP BY series_id
                ORDER BY series_id ASC;
                """
            )
            vol_rows = [
                {
                    "series_id": r["series_id"],
                    "source": r["source"],
                    "rows": int(r["rows"]),
                    "min_date": r["min_date"],
                    "max_date": r["max_date"],
                }
                for r in await cur_vol.fetchall()
            ]

            cur_eq = await conn.execute(
                """
                SELECT currency, MAX(index_symbol) AS index_symbol, MAX(provider) AS provider,
                       COUNT(*) AS rows, MIN(obs_date) AS min_date, MAX(obs_date) AS max_date
                FROM fx_equity_indices
                GROUP BY currency
                ORDER BY currency ASC;
                """
            )
            eq_rows = [
                {
                    "currency": r["currency"],
                    "index_symbol": r["index_symbol"],
                    "provider": r["provider"],
                    "rows": int(r["rows"]),
                    "min_date": r["min_date"],
                    "max_date": r["max_date"],
                }
                for r in await cur_eq.fetchall()
            ]

            cur_tracks = await conn.execute(
                """
                SELECT COALESCE(track, 'etf_legacy') AS track,
                       COUNT(*) AS entries,
                       COALESCE(SUM(n_grid_candidates), 0) AS total_trials
                FROM research_trials
                GROUP BY COALESCE(track, 'etf_legacy')
                ORDER BY track ASC;
                """
            )
            track_rows = {
                str(r["track"]): {
                    "entries": int(r["entries"]),
                    "total_trials": int(r["total_trials"]),
                }
                for r in await cur_tracks.fetchall()
            }

        return {
            "fx_bars_bid_ask": fx_bars,
            "cftc_tff_raw": cftc_rows,
            "fx_short_rates": rate_rows,
            "fx_macro_vol": vol_rows,
            "fx_equity_indices": eq_rows,
            "research_trials_by_track": track_rows,
        }

    async def get_coverage_summary(self) -> list[dict[str, Any]]:
        query = """
        SELECT
            b.symbol AS symbol,
            b.timeframe AS timeframe,
            MAX(b.provider) AS provider,
            COUNT(*) AS total_bars,
            SUM(CASE WHEN b.is_us_rth = 1 THEN 1 ELSE 0 END) AS rth_bars,
            MIN(b.ts_utc) AS min_ts_utc,
            MAX(b.ts_utc) AS max_ts_utc,
            COALESCE(
                (
                    SELECT r.bars_rejected
                    FROM ingestion_runs r
                    WHERE r.symbol = b.symbol AND r.timeframe = b.timeframe
                    ORDER BY r.finished_at_utc DESC
                    LIMIT 1
                ),
                0
            ) AS bars_rejected,
            COALESCE(
                (
                    SELECT r.notes
                    FROM ingestion_runs r
                    WHERE r.symbol = b.symbol AND r.timeframe = b.timeframe
                    ORDER BY r.finished_at_utc DESC
                    LIMIT 1
                ),
                ''
            ) AS notes
        FROM ohlcv_bars b
        GROUP BY b.symbol, b.timeframe
        ORDER BY b.symbol ASC, b.timeframe ASC;
        """
        async with self._connection() as conn:
            cursor = await conn.execute(query)
            rows = await cursor.fetchall()

        return [
            {
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "provider": row["provider"],
                "total_bars": int(row["total_bars"]),
                "rth_bars": int(row["rth_bars"] or 0),
                "min_ts_utc": row["min_ts_utc"],
                "max_ts_utc": row["max_ts_utc"],
                "bars_rejected": int(row["bars_rejected"] or 0),
                "notes": row["notes"] or "",
            }
            for row in rows
        ]
