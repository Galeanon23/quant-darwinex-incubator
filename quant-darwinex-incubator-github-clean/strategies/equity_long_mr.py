from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

import numpy as np

from core.models import Bar, Signal
from strategies.mean_reversion import adjust_bars_total_return

STRATEGY_ID = "equity_long_mr_1d"


def _direction_literal(is_long: bool) -> Literal["LONG", "FLAT"]:
    return "LONG" if is_long else "FLAT"


def generate_equity_long_mr_signals(
    bars: Sequence[Bar],
    *,
    rsi_window: int = 2,
    entry_rsi_long: float = 15.0,
    exit_sma_window: int = 5,
    trend_sma_window: int = 200,
    max_hold_days: int = 5,
    vol_fast_days: int = 20,
    vol_slow_days: int = 126,
    regime_ratio_min: float = 0.65,
    regime_ratio_max: float = 1.35,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
) -> list[Signal]:
    adj_bars = adjust_bars_total_return(bars)
    if not adj_bars:
        return []

    n = len(adj_bars)
    closes = np.array([b.close for b in adj_bars], dtype=np.float64)

    returns = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        returns[1:] = (closes[1:] / closes[:-1]) - 1.0

    rsi_values: list[float | None] = [None] * n
    gains = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)
    if n > 1:
        deltas = np.diff(closes)
        gains[1:] = np.maximum(deltas, 0.0)
        losses[1:] = np.maximum(-deltas, 0.0)

    avg_gain: float | None = None
    avg_loss: float | None = None
    for i in range(1, n):
        if i == rsi_window:
            avg_gain = float(np.mean(gains[1 : rsi_window + 1]))
            avg_loss = float(np.mean(losses[1 : rsi_window + 1]))
        elif i > rsi_window and avg_gain is not None and avg_loss is not None:
            avg_gain = ((rsi_window - 1) * avg_gain + float(gains[i])) / float(rsi_window)
            avg_loss = ((rsi_window - 1) * avg_loss + float(losses[i])) / float(rsi_window)

        if avg_gain is not None and avg_loss is not None:
            if avg_loss == 0.0 and avg_gain == 0.0:
                rsi_values[i] = 50.0
            elif avg_loss == 0.0:
                rsi_values[i] = 100.0
            elif avg_gain == 0.0:
                rsi_values[i] = 0.0
            else:
                rs = avg_gain / avg_loss
                rsi_values[i] = 100.0 - (100.0 / (1.0 + rs))

    sma_exit_vals: list[float | None] = [None] * n
    for i in range(exit_sma_window - 1, n):
        sma_exit_vals[i] = float(np.mean(closes[i - exit_sma_window + 1 : i + 1]))

    sma_trend_vals: list[float | None] = [None] * n
    for i in range(trend_sma_window - 1, n):
        sma_trend_vals[i] = float(np.mean(closes[i - trend_sma_window + 1 : i + 1]))

    sqrt_252 = math.sqrt(252.0)
    vol_fast_vals: list[float | None] = [None] * n
    vol_ratio_vals: list[float | None] = [None] * n
    for i in range(n):
        if i >= vol_fast_days:
            vol_fast_vals[i] = float(np.std(returns[i - vol_fast_days + 1 : i + 1], ddof=1)) * sqrt_252
        if i >= vol_slow_days:
            v_slow = float(np.std(returns[i - vol_slow_days + 1 : i + 1], ddof=1)) * sqrt_252
            v_fast = vol_fast_vals[i]
            if v_fast is not None and v_slow > 0.0:
                vol_ratio_vals[i] = v_fast / v_slow

    is_long = False
    hold_days = 0
    vol_budget = target_annual_vol * 0.50
    signals: list[Signal] = []

    for i, bar in enumerate(adj_bars):
        close_val = float(closes[i])
        rsi = rsi_values[i]
        sma_exit = sma_exit_vals[i]
        sma_trend = sma_trend_vals[i]
        v_fast = vol_fast_vals[i]
        v_ratio = vol_ratio_vals[i]

        regime_ok = (
            v_ratio is not None
            and regime_ratio_min <= v_ratio <= regime_ratio_max
        )
        trend_ok = sma_trend is not None and close_val > sma_trend
        inv_vol = (
            1.0 / max(v_fast, vol_floor_annual)
            if v_fast is not None and math.isfinite(v_fast)
            else None
        )

        if is_long:
            hold_days += 1
            if sma_exit is not None and close_val >= sma_exit:
                is_long = False
                hold_days = 0
                reason = "eq_mr_sma_exit"
            elif hold_days >= max_hold_days:
                is_long = False
                hold_days = 0
                reason = "eq_mr_max_hold_exit"
            else:
                reason = "eq_mr_hold_long"
        else:
            if rsi is None or sma_exit is None or sma_trend is None or v_ratio is None:
                reason = "warmup"
            elif not regime_ok:
                reason = "vol_regime_filtered"
            elif not trend_ok:
                reason = "below_sma200_filtered"
            elif rsi <= entry_rsi_long:
                is_long = True
                hold_days = 0
                reason = "eq_mr_long_entry"
            else:
                reason = "no_signal"

        if is_long and inv_vol is not None:
            weight = max(0.0, min(max_asset_weight, vol_budget * inv_vol))
        else:
            weight = 0.0

        signals.append(
            Signal(
                strategy_id=STRATEGY_ID,
                symbol=bar.symbol,
                timeframe=bar.timeframe,
                ts_utc=bar.ts_utc,
                direction=_direction_literal(is_long),
                strength=weight,
                target_weight=weight,
                reason=reason,
                metadata={
                    "adj_close": close_val,
                    "rsi": rsi,
                    "sma_exit": sma_exit,
                    "sma_trend": sma_trend,
                    "vol_fast": v_fast,
                    "vol_ratio": v_ratio,
                    "regime_ok": regime_ok,
                    "trend_ok": trend_ok,
                    "hold_days": hold_days,
                },
            )
        )

    return signals


def generate_equity_long_mr_portfolio(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    equity_symbols: Sequence[str] | None = None,
    rsi_window: int = 2,
    entry_rsi_long: float = 15.0,
    exit_sma_window: int = 5,
    trend_sma_window: int = 200,
    max_hold_days: int = 5,
    vol_fast_days: int = 20,
    vol_slow_days: int = 126,
    regime_ratio_min: float = 0.65,
    regime_ratio_max: float = 1.35,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
) -> list[Signal]:
    if not bars_by_symbol:
        return []

    allowed = set(equity_symbols) if equity_symbols is not None else None
    has_overlap = (
        any(sym in allowed for sym in bars_by_symbol)
        if allowed is not None
        else True
    )
    active_filter = allowed if (allowed is not None and has_overlap) else None

    by_ts: dict[datetime, list[Signal]] = defaultdict(list)
    for sym in sorted(bars_by_symbol.keys()):
        if active_filter is not None and sym not in active_filter:
            for bar in sorted(bars_by_symbol[sym], key=lambda b: b.ts_utc):
                by_ts[bar.ts_utc].append(
                    Signal(
                        strategy_id=STRATEGY_ID,
                        symbol=sym,
                        timeframe=bar.timeframe,
                        ts_utc=bar.ts_utc,
                        direction="FLAT",
                        strength=0.0,
                        target_weight=0.0,
                        reason="non_equity_excluded",
                        metadata={},
                    )
                )
            continue

        sym_signals = generate_equity_long_mr_signals(
            bars_by_symbol[sym],
            rsi_window=rsi_window,
            entry_rsi_long=entry_rsi_long,
            exit_sma_window=exit_sma_window,
            trend_sma_window=trend_sma_window,
            max_hold_days=max_hold_days,
            vol_fast_days=vol_fast_days,
            vol_slow_days=vol_slow_days,
            regime_ratio_min=regime_ratio_min,
            regime_ratio_max=regime_ratio_max,
            vol_floor_annual=vol_floor_annual,
            target_annual_vol=target_annual_vol,
            max_asset_weight=max_asset_weight,
        )
        for sig in sym_signals:
            by_ts[sig.ts_utc].append(sig)

    ordered: list[Signal] = []
    for ts in sorted(by_ts.keys()):
        ordered.extend(sorted(by_ts[ts], key=lambda s: s.symbol))
    return ordered
