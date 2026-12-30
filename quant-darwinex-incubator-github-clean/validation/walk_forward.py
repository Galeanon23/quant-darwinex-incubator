from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from agents.analyst import (
    COMBINED_ORTHOGONAL_ID,
    V2_ORTHOGONAL_1D_ID,
    V3_MACRO_ORTHOGONAL_1D_ID,
    AnalystAgent,
    StrategyMode,
)
from config.settings import Settings
from core.calendar import trading_date_ny
from core.models import Bar, PortfolioSnapshot, Signal, format_utc_iso
from scripts.run_step2_sim import run_simulation_loop
from strategies.equity_long_mr import STRATEGY_ID as EQUITY_LONG_MR_1D_ID
from strategies.intraday_breakout import STRATEGY_ID as INTRADAY_BREAKOUT_ID
from strategies.mean_reversion import (
    STRATEGY_ID as MEAN_REVERSION_ID,
    STRATEGY_V2_ID as MEAN_REVERSION_V2_ID,
    adjust_bars_total_return,
)
from strategies.trend_breakout_1d import STRATEGY_ID as TREND_BREAKOUT_1D_ID
from strategies.weekly_macro_momentum import STRATEGY_ID as WEEKLY_MACRO_MOMENTUM_1D_ID
from validation.cusum import MIN_MONTHLY_SIGMA_FLOOR, _compound_monthly_series
from validation.metrics import (
    annualized_return,
    annualized_vol,
    calmar_ratio,
    max_drawdown,
    positive_calendar_years_ratio,
    recovery_factor,
    return_over_maxdd,
    sharpe_ratio,
    total_return,
)


class WalkForwardSplit(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    embargo_days: int


class WalkForwardFoldResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    embargo_days: int
    selected_params: dict[str, Any]
    is_cagr: float
    is_sharpe: float
    is_trades: int
    oos_cagr: float
    oos_sharpe: float
    oos_maxdd: float
    oos_trades: int


class WalkForwardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy_name: str
    train_days: int
    test_days: int
    step_days: int
    embargo_days: int
    folds: tuple[WalkForwardFoldResult, ...]
    n_grid_candidates: int = 1
    n_trials_evaluated: int
    trial_sr_std: float | None
    is_cagr_mean: float
    oos_total_return: float
    oos_cagr: float
    oos_annual_vol: float
    oos_sharpe: float
    oos_max_drawdown: float
    oos_return_over_maxdd: float
    oos_calmar: float = 0.0
    oos_recovery_factor: float = 0.0
    positive_oos_years_ratio: float = 0.0
    wfe: float
    oos_timestamps: tuple[str, ...]
    oos_daily_returns: tuple[float, ...]
    oos_risk_free_returns: tuple[float, ...] = ()
    excess_return_used: bool = False
    oos_curve: tuple[PortfolioSnapshot, ...]
    oos_monthly_var_series: tuple[float, ...]
    is_baseline_mean: float | None = None
    is_baseline_std: float | None = None
    is_monthly_baseline_mean: float | None = None
    is_monthly_baseline_std: float | None = None
    notes: tuple[str, ...] = ()


def build_walk_forward_splits(
    trading_dates: Sequence[date],
    *,
    train_days: int = 252,
    test_days: int = 63,
    step_days: int = 63,
    embargo_days: int = 5,
    warmup_days: int = 0,
) -> tuple[list[WalkForwardSplit], int, int, int, list[str]]:
    unique_dates = sorted(set(trading_dates))
    total_days = len(unique_dates)
    usable = total_days - warmup_days
    notes: list[str] = []

    if total_days < 756:
        notes.append(
            f"Muestra histórica acotada ({total_days} días hábiles, ~{total_days / 252.0:.1f} años); "
            "resultados OOS sujetos a mayor incertidumbre muestral."
        )

    eff_train = train_days
    eff_test = test_days
    eff_step = step_days
    eff_embargo = max(1, embargo_days)

    min_needed_for_two = eff_train + eff_embargo + eff_test + eff_step
    if usable < min_needed_for_two:
        if usable >= (180 + eff_embargo + 45 + 45):
            eff_train, eff_test, eff_step = 180, 45, 45
        else:
            rem = max(0, usable - eff_embargo)
            eff_test = max(15, rem // 5)
            eff_step = eff_test
            eff_train = max(30, rem - 2 * eff_test)
        notes.append(
            f"Ventanas Walk-Forward ajustadas explícitamente por muestra corta ({usable} días útiles): "
            f"train={eff_train}d, embargo={eff_embargo}d, test={eff_test}d, step={eff_step}d."
        )

    splits: list[WalkForwardSplit] = []
    fold_idx = 0
    while True:
        train_start_i = warmup_days + fold_idx * eff_step
        train_end_i = train_start_i + eff_train - 1
        test_start_i = train_end_i + eff_embargo + 1
        test_end_i = test_start_i + eff_test - 1
        if test_end_i >= total_days:
            break
        splits.append(
            WalkForwardSplit(
                fold_index=fold_idx,
                train_start=unique_dates[train_start_i],
                train_end=unique_dates[train_end_i],
                test_start=unique_dates[test_start_i],
                test_end=unique_dates[test_end_i],
                embargo_days=eff_embargo,
            )
        )
        fold_idx += 1

    return splits, eff_train, eff_test, eff_step, notes


def get_parameter_grid(
    strategy_name: StrategyMode,
    settings: Settings,
    *,
    fixed_canonical_only: bool = False,
) -> list[dict[str, Any]]:
    if strategy_name == INTRADAY_BREAKOUT_ID:
        grid = [
            {
                "BREAKOUT_LOOKBACK_BARS": settings.BREAKOUT_LOOKBACK_BARS,
                "BREAKOUT_STOP_ATR_MULT": settings.BREAKOUT_STOP_ATR_MULT,
            },
            {"BREAKOUT_LOOKBACK_BARS": 15, "BREAKOUT_STOP_ATR_MULT": 1.5},
            {"BREAKOUT_LOOKBACK_BARS": 20, "BREAKOUT_STOP_ATR_MULT": 2.5},
            {"BREAKOUT_LOOKBACK_BARS": 30, "BREAKOUT_STOP_ATR_MULT": 2.0},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == MEAN_REVERSION_ID:
        grid = [
            {
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_ENTRY_RSI_SHORT": settings.MR_ENTRY_RSI_SHORT,
                "MR_MAX_HOLD_DAYS": settings.MR_MAX_HOLD_DAYS,
            },
            {"MR_ENTRY_RSI_LONG": 10.0, "MR_ENTRY_RSI_SHORT": 90.0, "MR_MAX_HOLD_DAYS": 3},
            {"MR_ENTRY_RSI_LONG": 10.0, "MR_ENTRY_RSI_SHORT": 90.0, "MR_MAX_HOLD_DAYS": 5},
            {"MR_ENTRY_RSI_LONG": 15.0, "MR_ENTRY_RSI_SHORT": 85.0, "MR_MAX_HOLD_DAYS": 3},
            {"MR_ENTRY_RSI_LONG": 20.0, "MR_ENTRY_RSI_SHORT": 80.0, "MR_MAX_HOLD_DAYS": 5},
            {"MR_ENTRY_RSI_LONG": 15.0, "MR_ENTRY_RSI_SHORT": 85.0, "MR_MAX_HOLD_DAYS": 7},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == MEAN_REVERSION_V2_ID:
        grid = [
            {
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_ENTRY_RSI_SHORT": settings.MR_ENTRY_RSI_SHORT,
                "MR_MAX_HOLD_DAYS": settings.MR_MAX_HOLD_DAYS,
            },
            {"MR_ENTRY_RSI_LONG": 10.0, "MR_ENTRY_RSI_SHORT": 90.0, "MR_MAX_HOLD_DAYS": 5},
            {"MR_ENTRY_RSI_LONG": 15.0, "MR_ENTRY_RSI_SHORT": 85.0, "MR_MAX_HOLD_DAYS": 3},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == TREND_BREAKOUT_1D_ID:
        grid = [
            {"trend_donchian_entry": 40, "trend_donchian_exit": 20},
            {"trend_donchian_entry": 20, "trend_donchian_exit": 10},
            {"trend_donchian_entry": 60, "trend_donchian_exit": 30},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == V2_ORTHOGONAL_1D_ID:
        grid = [
            {"sleeve_weights": [0.5, 0.5], "trend_donchian_entry": 40, "trend_donchian_exit": 20},
            {"sleeve_weights": [0.6, 0.4], "trend_donchian_entry": 40, "trend_donchian_exit": 20},
            {"sleeve_weights": [0.4, 0.6], "trend_donchian_entry": 40, "trend_donchian_exit": 20},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == WEEKLY_MACRO_MOMENTUM_1D_ID:
        grid = [
            {"v3_top_k_assets": settings.V3_TOP_K_ASSETS},
            {"v3_top_k_assets": 3},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == EQUITY_LONG_MR_1D_ID:
        grid = [
            {
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_MAX_HOLD_DAYS": settings.MR_MAX_HOLD_DAYS,
            },
            {
                "MR_ENTRY_RSI_LONG": 10.0,
                "MR_MAX_HOLD_DAYS": settings.MR_MAX_HOLD_DAYS,
            },
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == V3_MACRO_ORTHOGONAL_1D_ID:
        grid = [
            {"v3_weights": [settings.V3_CORE_WEIGHT, settings.V3_TACTICAL_WEIGHT]},
            {"v3_weights": [0.80, 0.20]},
        ]
        return grid[:1] if fixed_canonical_only else grid

    if strategy_name == COMBINED_ORTHOGONAL_ID:
        grid = [
            {
                "sleeve_weights": [0.5, 0.5],
                "BREAKOUT_LOOKBACK_BARS": settings.BREAKOUT_LOOKBACK_BARS,
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_ENTRY_RSI_SHORT": settings.MR_ENTRY_RSI_SHORT,
            },
            {
                "sleeve_weights": [0.5, 0.5],
                "BREAKOUT_LOOKBACK_BARS": 30,
                "MR_ENTRY_RSI_LONG": 10.0,
                "MR_ENTRY_RSI_SHORT": 90.0,
            },
            {
                "sleeve_weights": [0.35, 0.65],
                "BREAKOUT_LOOKBACK_BARS": settings.BREAKOUT_LOOKBACK_BARS,
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_ENTRY_RSI_SHORT": settings.MR_ENTRY_RSI_SHORT,
            },
            {
                "sleeve_weights": [0.65, 0.35],
                "BREAKOUT_LOOKBACK_BARS": settings.BREAKOUT_LOOKBACK_BARS,
                "MR_ENTRY_RSI_LONG": settings.MR_ENTRY_RSI_LONG,
                "MR_ENTRY_RSI_SHORT": settings.MR_ENTRY_RSI_SHORT,
            },
        ]
        return grid[:1] if fixed_canonical_only else grid

    raise ValueError(f"Unsupported strategy for Walk-Forward: {strategy_name}")


def _slice_bars_by_date(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    start_d: date,
    end_d: date,
) -> dict[str, list[Bar]]:
    return {
        sym: [
            b
            for b in bars
            if start_d <= trading_date_ny(b.ts_utc) <= end_d
        ]
        for sym, bars in bars_by_symbol.items()
    }


def _slice_signals_by_date(
    signals: Sequence[Signal],
    start_d: date,
    end_d: date,
) -> list[Signal]:
    return [
        s for s in signals if start_d <= trading_date_ny(s.ts_utc) <= end_d
    ]


def _extract_fold_daily_points(
    curve: Sequence[PortfolioSnapshot],
    initial_capital: float,
) -> tuple[list[date], list[float], list[PortfolioSnapshot], list[float]]:
    eod_snap: dict[date, PortfolioSnapshot] = {}
    day_max_gross: dict[date, float] = {}
    for pt in sorted(curve, key=lambda item: item.ts_utc):
        d = trading_date_ny(pt.ts_utc)
        eod_snap[d] = pt
        day_max_gross[d] = max(day_max_gross.get(d, 0.0), float(pt.gross_exposure))
    ordered_dates = sorted(eod_snap.keys())
    snaps = [eod_snap[d] for d in ordered_dates]
    rets: list[float] = []
    gross_list: list[float] = []
    prev_eq = initial_capital
    prev_gross = 0.0
    for d, snap in zip(ordered_dates, snaps):
        rets.append((snap.equity / prev_eq) - 1.0 if prev_eq > 0.0 else 0.0)
        gross_list.append(max(prev_gross, day_max_gross[d]))
        prev_eq = snap.equity
        prev_gross = float(snap.gross_exposure)
    return ordered_dates, rets, snaps, gross_list


def _lookup_rf_for_dates(
    dates: Sequence[date],
    risk_free_series: Mapping[str, float] | None,
) -> list[float] | None:
    if risk_free_series is None:
        return None
    return [float(risk_free_series.get(d.isoformat(), 0.0)) for d in dates]


async def run_walk_forward(
    strategy_name: StrategyMode,
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    settings: Settings,
    *,
    daily_bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
    min_is_trades: int = 8,
    apply_deadband: bool = False,
    fixed_canonical_only: bool = False,
    prior_trials: int = 0,
    cash_yield_series: Mapping[str, float] | None = None,
    risk_free_series: Mapping[str, float] | None = None,
) -> WalkForwardResult:
    if strategy_name in {
        MEAN_REVERSION_ID,
        MEAN_REVERSION_V2_ID,
        TREND_BREAKOUT_1D_ID,
        V2_ORTHOGONAL_1D_ID,
    }:
        exec_bars = {
            sym: adjust_bars_total_return(bars)
            for sym, bars in bars_by_symbol.items()
        }
        eval_timeframe = "1D"
        warmup_days = settings.MR_VOL_SLOW_DAYS
    elif strategy_name == WEEKLY_MACRO_MOMENTUM_1D_ID:
        exec_bars = {
            sym: adjust_bars_total_return(bars)
            for sym, bars in bars_by_symbol.items()
        }
        eval_timeframe = "1D"
        warmup_days = max(settings.V3_MOMENTUM_WINDOWS)
    elif strategy_name in {EQUITY_LONG_MR_1D_ID, V3_MACRO_ORTHOGONAL_1D_ID}:
        exec_bars = {
            sym: adjust_bars_total_return(bars)
            for sym, bars in bars_by_symbol.items()
        }
        eval_timeframe = "1D"
        warmup_days = max(settings.V3_MR_EQUITY_TREND_SMA, max(settings.V3_MOMENTUM_WINDOWS))
    elif strategy_name == INTRADAY_BREAKOUT_ID:
        exec_bars = {
            sym: [b for b in sorted(bars, key=lambda x: x.ts_utc) if b.is_us_rth]
            for sym, bars in bars_by_symbol.items()
        }
        eval_timeframe = "1h"
        warmup_days = 4
    elif strategy_name == COMBINED_ORTHOGONAL_ID:
        if daily_bars_by_symbol is None:
            raise ValueError("combined_orthogonal Walk-Forward requires daily_bars_by_symbol.")
        exec_bars = {
            sym: [b for b in sorted(bars, key=lambda x: x.ts_utc) if b.is_us_rth]
            for sym, bars in bars_by_symbol.items()
        }
        eval_timeframe = "1D"
        warmup_days = 4
    else:
        raise ValueError(f"Unsupported strategy: {strategy_name}")

    all_dates = sorted(
        {
            trading_date_ny(b.ts_utc)
            for bars in exec_bars.values()
            for b in bars
        }
    )

    splits, eff_train, eff_test, eff_step, notes = build_walk_forward_splits(
        all_dates,
        train_days=settings.WF_TRAIN_DAYS,
        test_days=settings.WF_TEST_DAYS,
        step_days=settings.WF_STEP_DAYS,
        embargo_days=settings.WF_EMBARGO_DAYS,
        warmup_days=warmup_days,
    )

    grid = get_parameter_grid(
        strategy_name,
        settings,
        fixed_canonical_only=fixed_canonical_only,
    )
    n_grid_candidates = len(grid)
    non_setting_keys = {
        "sleeve_weights",
        "trend_donchian_entry",
        "trend_donchian_exit",
        "v3_top_k_assets",
        "v3_weights",
    }
    precomputed_signals: list[list[Signal]] = []

    for candidate in grid:
        setting_overrides = {
            k: v for k, v in candidate.items() if k not in non_setting_keys
        }
        cand_settings = settings.model_copy(update=setting_overrides)
        analyst = AnalystAgent(cand_settings)
        donch_entry = int(candidate.get("trend_donchian_entry", 40))
        donch_exit = int(candidate.get("trend_donchian_exit", 20))
        v3_top_k = (
            int(candidate["v3_top_k_assets"])
            if "v3_top_k_assets" in candidate
            else None
        )
        v3_w_raw = candidate.get("v3_weights")
        v3_w = (
            (float(v3_w_raw[0]), float(v3_w_raw[1]))
            if v3_w_raw is not None
            else None
        )

        if strategy_name == COMBINED_ORTHOGONAL_ID:
            sw_raw = candidate.get("sleeve_weights", [0.5, 0.5])
            sigs = await analyst.evaluate(
                COMBINED_ORTHOGONAL_ID,
                exec_bars,
                daily_bars_by_symbol=daily_bars_by_symbol,
                sleeve_weights=(float(sw_raw[0]), float(sw_raw[1])),
            )
        elif strategy_name == V2_ORTHOGONAL_1D_ID:
            sw_raw = candidate.get("sleeve_weights", [0.5, 0.5])
            sigs = await analyst.evaluate(
                V2_ORTHOGONAL_1D_ID,
                bars_by_symbol,
                sleeve_weights=(float(sw_raw[0]), float(sw_raw[1])),
                trend_donchian_entry=donch_entry,
                trend_donchian_exit=donch_exit,
            )
        elif strategy_name == TREND_BREAKOUT_1D_ID:
            sigs = await analyst.evaluate(
                TREND_BREAKOUT_1D_ID,
                bars_by_symbol,
                trend_donchian_entry=donch_entry,
                trend_donchian_exit=donch_exit,
            )
        elif strategy_name in {
            WEEKLY_MACRO_MOMENTUM_1D_ID,
            EQUITY_LONG_MR_1D_ID,
            V3_MACRO_ORTHOGONAL_1D_ID,
        }:
            sigs = await analyst.evaluate(
                strategy_name,
                bars_by_symbol,
                v3_top_k_assets=v3_top_k,
                v3_weights=v3_w,
            )
        elif strategy_name in {MEAN_REVERSION_ID, MEAN_REVERSION_V2_ID}:
            sigs = await analyst.evaluate(strategy_name, bars_by_symbol)
        else:
            sigs = await analyst.evaluate(INTRADAY_BREAKOUT_ID, exec_bars)
        precomputed_signals.append(sigs)

    fold_results: list[WalkForwardFoldResult] = []
    candidate_bar_sharpes: list[float] = []
    stitched_timestamps: list[str] = []
    stitched_returns: list[float] = []
    stitched_rf_returns: list[float] = []
    stitched_curve: list[PortfolioSnapshot] = []
    stitched_vars: list[float] = []

    stitched_equity = settings.INITIAL_CAPITAL_USD
    stitched_peak = stitched_equity
    is_baseline_mean: float | None = None
    is_baseline_std: float | None = None
    is_monthly_baseline_mean: float | None = None
    is_monthly_baseline_std: float | None = None

    for split in splits:
        train_bars = _slice_bars_by_date(exec_bars, split.train_start, split.train_end)
        best_idx = 0
        best_sharpe = -1e9
        best_is_cagr = 0.0
        best_is_trades = 0
        best_is_dates: list[date] = []
        best_is_rets: list[float] = []
        best_is_gross: list[float] = []
        default_stats: tuple[float, float, int, list[date], list[float], list[float]] | None = None

        for cand_idx, cand_params in enumerate(grid):
            setting_overrides = {
                k: v for k, v in cand_params.items() if k not in non_setting_keys
            }
            cand_settings = settings.model_copy(update=setting_overrides)
            train_sigs = _slice_signals_by_date(
                precomputed_signals[cand_idx], split.train_start, split.train_end
            )
            train_sim = await run_simulation_loop(
                strategy_name=strategy_name,
                timeframe=eval_timeframe,
                execution_bars_by_symbol=train_bars,
                signals=train_sigs,
                settings=cand_settings,
                collapse_curve_daily=(strategy_name == COMBINED_ORTHOGONAL_ID),
                apply_deadband=apply_deadband,
                cash_yield_series=cash_yield_series,
            )
            is_dates, is_rets, _, is_gross = _extract_fold_daily_points(
                train_sim.curve, cand_settings.INITIAL_CAPITAL_USD
            )
            is_rf = _lookup_rf_for_dates(is_dates, risk_free_series)
            is_sr = sharpe_ratio(is_rets, risk_free_returns=is_rf)
            is_cagr = annualized_return(is_rets)
            is_tr = train_sim.summary.total_trades
            candidate_bar_sharpes.append(is_sr / math.sqrt(252.0))

            if cand_idx == 0:
                default_stats = (is_cagr, is_sr, is_tr, is_dates, is_rets, is_gross)

            if is_tr >= min_is_trades and is_sr > best_sharpe:
                best_idx = cand_idx
                best_sharpe = is_sr
                best_is_cagr = is_cagr
                best_is_trades = is_tr
                best_is_dates = is_dates
                best_is_rets = is_rets
                best_is_gross = is_gross

        if best_sharpe <= -1e8 and default_stats is not None:
            best_idx = 0
            (
                best_is_cagr,
                best_sharpe,
                best_is_trades,
                best_is_dates,
                best_is_rets,
                best_is_gross,
            ) = default_stats

        if split.fold_index == 0 and len(best_is_rets) >= 15:
            best_is_rf = _lookup_rf_for_dates(best_is_dates, risk_free_series)
            eff_is_rets = (
                [r - rf for r, rf in zip(best_is_rets, best_is_rf)]
                if best_is_rf is not None
                else best_is_rets
            )
            arr_is = np.asarray(eff_is_rets, dtype=np.float64)
            raw_is_std = float(np.std(arr_is, ddof=1))
            min_daily_floor = settings.VOL_FLOOR_ANNUAL / math.sqrt(252.0)
            if raw_is_std >= min_daily_floor:
                is_baseline_mean = max(float(np.mean(arr_is)), 0.0)
                is_baseline_std = raw_is_std

            is_ts_iso = [
                format_utc_iso(datetime(d.year, d.month, d.day, 0, 0, tzinfo=timezone.utc))
                for d in best_is_dates
            ]
            monthly_is = _compound_monthly_series(best_is_rets, is_ts_iso, best_is_rf)
            if len(monthly_is) >= 6:
                m_vals = np.asarray([m_r for _, m_r in monthly_is], dtype=np.float64)
                raw_m_std = float(np.std(m_vals, ddof=1))
                if raw_m_std >= MIN_MONTHLY_SIGMA_FLOOR:
                    is_monthly_baseline_mean = max(float(np.mean(m_vals)), 0.0)
                    is_monthly_baseline_std = raw_m_std

        selected_params = grid[best_idx]
        sel_overrides = {
            k: v for k, v in selected_params.items() if k not in non_setting_keys
        }
        sel_settings = settings.model_copy(update=sel_overrides)
        test_bars = _slice_bars_by_date(exec_bars, split.test_start, split.test_end)
        test_sigs = _slice_signals_by_date(
            precomputed_signals[best_idx], split.test_start, split.test_end
        )
        oos_sim = await run_simulation_loop(
            strategy_name=strategy_name,
            timeframe=eval_timeframe,
            execution_bars_by_symbol=test_bars,
            signals=test_sigs,
            settings=sel_settings,
            collapse_curve_daily=(strategy_name == COMBINED_ORTHOGONAL_ID),
            initial_daily_returns=best_is_rets,
            initial_daily_gross_exposures=best_is_gross,
            apply_deadband=apply_deadband,
            cash_yield_series=cash_yield_series,
        )
        oos_dates, oos_rets, oos_snaps, _ = _extract_fold_daily_points(
            oos_sim.curve, sel_settings.INITIAL_CAPITAL_USD
        )
        oos_rf = _lookup_rf_for_dates(oos_dates, risk_free_series)

        for idx_oos, (d_val, day_ret, snap) in enumerate(zip(oos_dates, oos_rets, oos_snaps)):
            stitched_equity = max(0.0, stitched_equity * (1.0 + day_ret))
            if stitched_equity > stitched_peak:
                stitched_peak = stitched_equity
            dd = (stitched_equity / stitched_peak) - 1.0 if stitched_peak > 0.0 else 0.0
            ts_iso = format_utc_iso(
                datetime(d_val.year, d_val.month, d_val.day, 0, 0, tzinfo=timezone.utc)
            )
            stitched_timestamps.append(ts_iso)
            stitched_returns.append(day_ret)
            if oos_rf is not None:
                stitched_rf_returns.append(oos_rf[idx_oos])
            stitched_curve.append(
                PortfolioSnapshot(
                    ts_utc=datetime(d_val.year, d_val.month, d_val.day, 0, 0, tzinfo=timezone.utc),
                    equity=stitched_equity,
                    cash=stitched_equity * (snap.cash / snap.equity) if snap.equity > 0.0 else stitched_equity,
                    gross_exposure=snap.gross_exposure,
                    net_exposure=snap.net_exposure,
                    vol_45d_annual=snap.vol_45d_annual,
                    var_45d_1m=snap.var_45d_1m,
                    vol_scalar=snap.vol_scalar,
                    drawdown=dd,
                    positions=snap.positions,
                )
            )
            if snap.var_45d_1m is not None and math.isfinite(snap.var_45d_1m):
                stitched_vars.append(snap.var_45d_1m)

        fold_results.append(
            WalkForwardFoldResult(
                fold_index=split.fold_index,
                train_start=split.train_start.isoformat(),
                train_end=split.train_end.isoformat(),
                test_start=split.test_start.isoformat(),
                test_end=split.test_end.isoformat(),
                embargo_days=split.embargo_days,
                selected_params=selected_params,
                is_cagr=best_is_cagr,
                is_sharpe=best_sharpe,
                is_trades=best_is_trades,
                oos_cagr=annualized_return(oos_rets),
                oos_sharpe=sharpe_ratio(oos_rets, risk_free_returns=oos_rf),
                oos_maxdd=max_drawdown(oos_rets),
                oos_trades=oos_sim.summary.total_trades,
            )
        )

    is_cagr_mean = (
        float(np.mean([f.is_cagr for f in fold_results])) if fold_results else 0.0
    )
    rf_for_metrics = stitched_rf_returns if risk_free_series is not None else None
    oos_tot = total_return(stitched_returns)
    oos_cagr_val = annualized_return(stitched_returns)
    oos_vol_val = annualized_vol(stitched_returns)
    oos_sr_val = sharpe_ratio(stitched_returns, risk_free_returns=rf_for_metrics)
    oos_mdd_val = max_drawdown(stitched_returns)
    oos_rom_val = return_over_maxdd(stitched_returns)
    oos_calmar_val = calmar_ratio(stitched_returns)
    oos_rec_val = recovery_factor(stitched_returns)
    pos_yrs_ratio = positive_calendar_years_ratio(stitched_returns, stitched_timestamps)
    wfe_val = (oos_cagr_val / is_cagr_mean) if is_cagr_mean > 0.0 else 0.0

    trial_sr_std: float | None = None
    if len(candidate_bar_sharpes) >= 2:
        std_val = float(np.std(np.asarray(candidate_bar_sharpes, dtype=np.float64), ddof=1))
        if math.isfinite(std_val) and std_val > 0.0:
            trial_sr_std = std_val

    honest_trials = max(1, n_grid_candidates + max(0, int(prior_trials)))

    return WalkForwardResult(
        strategy_name=strategy_name,
        train_days=eff_train,
        test_days=eff_test,
        step_days=eff_step,
        embargo_days=settings.WF_EMBARGO_DAYS,
        folds=tuple(fold_results),
        n_grid_candidates=n_grid_candidates,
        n_trials_evaluated=honest_trials,
        trial_sr_std=trial_sr_std,
        is_cagr_mean=is_cagr_mean,
        oos_total_return=oos_tot,
        oos_cagr=oos_cagr_val,
        oos_annual_vol=oos_vol_val,
        oos_sharpe=oos_sr_val,
        oos_max_drawdown=oos_mdd_val,
        oos_return_over_maxdd=oos_rom_val,
        oos_calmar=oos_calmar_val,
        oos_recovery_factor=oos_rec_val,
        positive_oos_years_ratio=pos_yrs_ratio,
        wfe=wfe_val,
        oos_timestamps=tuple(stitched_timestamps),
        oos_daily_returns=tuple(stitched_returns),
        oos_risk_free_returns=tuple(stitched_rf_returns),
        excess_return_used=risk_free_series is not None,
        oos_curve=tuple(stitched_curve),
        oos_monthly_var_series=tuple(stitched_vars),
        is_baseline_mean=is_baseline_mean,
        is_baseline_std=is_baseline_std,
        is_monthly_baseline_mean=is_monthly_baseline_mean,
        is_monthly_baseline_std=is_monthly_baseline_std,
        notes=tuple(notes),
    )
