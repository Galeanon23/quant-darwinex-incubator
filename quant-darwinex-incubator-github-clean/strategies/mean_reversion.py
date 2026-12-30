from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

import numpy as np

from core.models import Bar, Signal

STRATEGY_ID = "mean_reversion_1d"
STRATEGY_V2_ID = "mean_reversion_1d_v2"


def adjust_bar_total_return(bar: Bar) -> Bar:
    if bar.adj_close is not None and bar.adj_close > 0.0 and bar.close > 0.0:
        factor = bar.adj_close / bar.close
    else:
        factor = 1.0

    if factor == 1.0:
        return bar

    adj_close_val = bar.close * factor
    return bar.model_copy(
        update={
            "open": bar.open * factor,
            "high": bar.high * factor,
            "low": bar.low * factor,
            "close": adj_close_val,
            "adj_close": adj_close_val,
        }
    )


def adjust_bars_total_return(bars: Sequence[Bar]) -> list[Bar]:
    ordered = sorted(bars, key=lambda item: item.ts_utc)
    return [adjust_bar_total_return(bar) for bar in ordered]


def _direction_literal(state: int) -> Literal["LONG", "SHORT", "FLAT"]:
    if state > 0:
        return "LONG"
    if state < 0:
        return "SHORT"
    return "FLAT"


def generate_mean_reversion_signals(
    bars: Sequence[Bar],
    *,
    rsi_window: int = 2,
    entry_rsi_long: float = 15.0,
    entry_rsi_short: float = 85.0,
    exit_sma_window: int = 5,
    max_hold_days: int = 5,
    vol_fast_days: int = 20,
    vol_slow_days: int = 126,
    regime_ratio_min: float = 0.65,
    regime_ratio_max: float = 1.35,
    vol_floor_annual: float = 0.04,
    long_short: bool = True,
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

    sma_values: list[float | None] = [None] * n
    for i in range(exit_sma_window - 1, n):
        sma_values[i] = float(np.mean(closes[i - exit_sma_window + 1 : i + 1]))

    sqrt_252 = math.sqrt(252.0)
    vol_fast_values: list[float | None] = [None] * n
    vol_slow_values: list[float | None] = [None] * n
    vol_ratio_values: list[float | None] = [None] * n

    for i in range(n):
        if i >= vol_fast_days:
            window_fast = returns[i - vol_fast_days + 1 : i + 1]
            vol_fast_values[i] = float(np.std(window_fast, ddof=1)) * sqrt_252
        if i >= vol_slow_days:
            window_slow = returns[i - vol_slow_days + 1 : i + 1]
            v_slow = float(np.std(window_slow, ddof=1)) * sqrt_252
            vol_slow_values[i] = v_slow
            v_fast = vol_fast_values[i]
            if v_fast is not None and v_slow > 0.0:
                vol_ratio_values[i] = v_fast / v_slow

    signals: list[Signal] = []
    state_dir = 0
    hold_days = 0

    for i, bar in enumerate(adj_bars):
        rsi = rsi_values[i]
        sma = sma_values[i]
        v_fast = vol_fast_values[i]
        v_slow = vol_slow_values[i]
        v_ratio = vol_ratio_values[i]
        close_val = float(closes[i])

        regime_ok = (
            v_ratio is not None
            and regime_ratio_min <= v_ratio <= regime_ratio_max
        )
        inv_vol = (
            1.0 / max(v_fast, vol_floor_annual)
            if v_fast is not None and math.isfinite(v_fast)
            else None
        )
        reason = "no_signal"

        if state_dir != 0:
            hold_days += 1
            if state_dir == 1:
                if sma is not None and close_val >= sma:
                    state_dir = 0
                    hold_days = 0
                    reason = "mr_sma_exit_long"
                elif hold_days >= max_hold_days:
                    state_dir = 0
                    hold_days = 0
                    reason = "mr_max_hold_exit"
                else:
                    reason = "mr_hold_long"
            else:
                if sma is not None and close_val <= sma:
                    state_dir = 0
                    hold_days = 0
                    reason = "mr_sma_exit_short"
                elif hold_days >= max_hold_days:
                    state_dir = 0
                    hold_days = 0
                    reason = "mr_max_hold_exit"
                else:
                    reason = "mr_hold_short"
        else:
            if rsi is None or sma is None or v_ratio is None:
                reason = "warmup"
            elif not regime_ok:
                reason = "vol_regime_filtered"
            elif rsi <= entry_rsi_long:
                state_dir = 1
                hold_days = 0
                reason = "mr_long_entry"
            elif long_short and rsi >= entry_rsi_short:
                state_dir = -1
                hold_days = 0
                reason = "mr_short_entry"
            else:
                reason = "no_signal"

        standalone_weight = (
            min(1.0, 0.115 * inv_vol)
            if inv_vol is not None and state_dir != 0
            else 0.0
        )
        signed_weight = float(state_dir) * standalone_weight

        signals.append(
            Signal(
                strategy_id=STRATEGY_ID,
                symbol=bar.symbol,
                timeframe=bar.timeframe,
                ts_utc=bar.ts_utc,
                direction=_direction_literal(state_dir),
                strength=abs(signed_weight),
                target_weight=signed_weight,
                reason=reason,
                metadata={
                    "adj_close": close_val,
                    "rsi": rsi,
                    "sma": sma,
                    "vol_fast": v_fast,
                    "vol_slow": v_slow,
                    "vol_ratio": v_ratio,
                    "regime_ok": regime_ok,
                    "hold_days": hold_days,
                    "inv_vol": inv_vol,
                },
            )
        )

    return signals


def generate_mean_reversion_portfolio(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    rsi_window: int = 2,
    entry_rsi_long: float = 15.0,
    entry_rsi_short: float = 85.0,
    exit_sma_window: int = 5,
    max_hold_days: int = 5,
    vol_fast_days: int = 20,
    vol_slow_days: int = 126,
    regime_ratio_min: float = 0.65,
    regime_ratio_max: float = 1.35,
    vol_floor_annual: float = 0.04,
    long_short: bool = True,
    vol_scaled: bool = False,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
    strategy_id: str | None = None,
) -> list[Signal]:
    resolved_id = strategy_id or (STRATEGY_V2_ID if vol_scaled else STRATEGY_ID)
    by_ts: dict[datetime, list[Signal]] = defaultdict(list)
    for symbol in sorted(bars_by_symbol.keys()):
        sym_signals = generate_mean_reversion_signals(
            bars_by_symbol[symbol],
            rsi_window=rsi_window,
            entry_rsi_long=entry_rsi_long,
            entry_rsi_short=entry_rsi_short,
            exit_sma_window=exit_sma_window,
            max_hold_days=max_hold_days,
            vol_fast_days=vol_fast_days,
            vol_slow_days=vol_slow_days,
            regime_ratio_min=regime_ratio_min,
            regime_ratio_max=regime_ratio_max,
            vol_floor_annual=vol_floor_annual,
            long_short=long_short,
        )
        for sig in sym_signals:
            by_ts[sig.ts_utc].append(sig)

    latest_inv_vol: dict[str, float] = {}
    portfolio_signals: list[Signal] = []
    vol_budget_per_entry = target_annual_vol * 0.50

    for ts in sorted(by_ts.keys()):
        ts_signals = by_ts[ts]
        for sig in ts_signals:
            inv_vol = sig.metadata.get("inv_vol")
            if isinstance(inv_vol, (int, float)) and math.isfinite(inv_vol) and inv_vol > 0.0:
                latest_inv_vol[sig.symbol] = float(inv_vol)

        total_inv_vol = sum(latest_inv_vol.values())

        for sig in ts_signals:
            if sig.direction == "FLAT" or sig.symbol not in latest_inv_vol:
                portfolio_signals.append(
                    sig.model_copy(
                        update={
                            "strategy_id": resolved_id,
                            "target_weight": 0.0,
                            "strength": 0.0,
                        }
                    )
                )
                continue

            if vol_scaled:
                inv_v = latest_inv_vol[sig.symbol]
                w_mag = min(max_asset_weight, vol_budget_per_entry * inv_v)
                signed_weight = w_mag if sig.direction == "LONG" else -w_mag
                updated_meta = dict(sig.metadata)
                updated_meta["vol_scaled_weight"] = w_mag
                portfolio_signals.append(
                    sig.model_copy(
                        update={
                            "strategy_id": resolved_id,
                            "target_weight": signed_weight,
                            "strength": w_mag,
                            "metadata": updated_meta,
                        }
                    )
                )
            else:
                if total_inv_vol <= 0.0:
                    portfolio_signals.append(
                        sig.model_copy(
                            update={
                                "strategy_id": resolved_id,
                                "target_weight": 0.0,
                                "strength": 0.0,
                            }
                        )
                    )
                    continue
                rp_weight = latest_inv_vol[sig.symbol] / total_inv_vol
                signed_weight = rp_weight if sig.direction == "LONG" else -rp_weight
                updated_meta = dict(sig.metadata)
                updated_meta["risk_parity_weight"] = rp_weight
                portfolio_signals.append(
                    sig.model_copy(
                        update={
                            "strategy_id": resolved_id,
                            "target_weight": signed_weight,
                            "strength": rp_weight,
                            "metadata": updated_meta,
                        }
                    )
                )

    return portfolio_signals
