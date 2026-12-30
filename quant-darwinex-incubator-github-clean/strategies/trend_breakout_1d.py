from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

import numpy as np

from core.models import Bar, Signal
from strategies.mean_reversion import adjust_bars_total_return

STRATEGY_ID = "trend_breakout_1d"


def _sign(val: float) -> float:
    if val > 0.0:
        return 1.0
    if val < 0.0:
        return -1.0
    return 0.0


def _quantize_conviction(blend: float) -> float:
    if blend >= 0.75:
        return 1.0
    if blend >= 0.30:
        return 0.5
    if blend <= -0.75:
        return -1.0
    if blend <= -0.30:
        return -0.5
    return 0.0


def _direction_literal(level: float) -> Literal["LONG", "SHORT", "FLAT"]:
    if level > 0.0:
        return "LONG"
    if level < 0.0:
        return "SHORT"
    return "FLAT"


def generate_trend_breakout_signals(
    bars: Sequence[Bar],
    *,
    mom_fast: int = 20,
    mom_med: int = 60,
    mom_slow: int = 120,
    donchian_entry: int = 40,
    donchian_exit: int = 20,
    vol_window: int = 20,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
    universe_size: int = 6,
) -> list[Signal]:
    adj_bars = adjust_bars_total_return(bars)
    if not adj_bars:
        return []

    n = len(adj_bars)
    closes = np.array([b.close for b in adj_bars], dtype=np.float64)
    highs = np.array([b.high for b in adj_bars], dtype=np.float64)
    lows = np.array([b.low for b in adj_bars], dtype=np.float64)

    returns = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        returns[1:] = (closes[1:] / closes[:-1]) - 1.0

    sqrt_252 = math.sqrt(252.0)
    warmup = max(mom_slow, donchian_entry, vol_window)
    vol_budget_per_asset = target_annual_vol / math.sqrt(float(max(universe_size, 1)))

    donchian_dir = 0
    signals: list[Signal] = []

    for i, bar in enumerate(adj_bars):
        close_val = float(closes[i])
        if i >= donchian_entry:
            entry_high = float(np.max(highs[i - donchian_entry : i]))
            entry_low = float(np.min(lows[i - donchian_entry : i]))
            exit_high = float(np.max(highs[i - donchian_exit : i]))
            exit_low = float(np.min(lows[i - donchian_exit : i]))
            if close_val > entry_high:
                donchian_dir = 1
            elif close_val < entry_low:
                donchian_dir = -1
            elif donchian_dir == 1 and close_val < exit_low:
                donchian_dir = 0
            elif donchian_dir == -1 and close_val > exit_high:
                donchian_dir = 0

        if i < warmup:
            signals.append(
                Signal(
                    strategy_id=STRATEGY_ID,
                    symbol=bar.symbol,
                    timeframe=bar.timeframe,
                    ts_utc=bar.ts_utc,
                    direction="FLAT",
                    strength=0.0,
                    target_weight=0.0,
                    reason="warmup",
                    metadata={"donchian_dir": donchian_dir},
                )
            )
            continue

        ret_fast = (close_val / float(closes[i - mom_fast])) - 1.0
        ret_med = (close_val / float(closes[i - mom_med])) - 1.0
        ret_slow = (close_val / float(closes[i - mom_slow])) - 1.0

        tsmom_avg = (_sign(ret_fast) + _sign(ret_med) + _sign(ret_slow)) / 3.0
        blend = 0.5 * tsmom_avg + 0.5 * float(donchian_dir)
        conviction = _quantize_conviction(blend)

        vol_slice = returns[i - vol_window + 1 : i + 1]
        raw_vol = float(np.std(vol_slice, ddof=1)) * sqrt_252
        ann_vol = max(raw_vol, vol_floor_annual) if math.isfinite(raw_vol) else vol_floor_annual

        if conviction == 0.0:
            signed_weight = 0.0
            reason = "trend_flat"
        else:
            raw_w = conviction * (vol_budget_per_asset / ann_vol)
            signed_weight = max(-max_asset_weight, min(max_asset_weight, raw_w))
            reason = (
                "trend_strong_long"
                if conviction == 1.0
                else "trend_mod_long"
                if conviction == 0.5
                else "trend_strong_short"
                if conviction == -1.0
                else "trend_mod_short"
            )

        signals.append(
            Signal(
                strategy_id=STRATEGY_ID,
                symbol=bar.symbol,
                timeframe=bar.timeframe,
                ts_utc=bar.ts_utc,
                direction=_direction_literal(conviction),
                strength=abs(signed_weight),
                target_weight=signed_weight,
                reason=reason,
                metadata={
                    "ret_20d": ret_fast,
                    "ret_60d": ret_med,
                    "ret_120d": ret_slow,
                    "tsmom_avg": tsmom_avg,
                    "donchian_dir": donchian_dir,
                    "conviction": conviction,
                    "vol_20d": ann_vol,
                },
            )
        )

    return signals


def generate_trend_breakout_portfolio(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    mom_fast: int = 20,
    mom_med: int = 60,
    mom_slow: int = 120,
    donchian_entry: int = 40,
    donchian_exit: int = 20,
    vol_window: int = 20,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
) -> list[Signal]:
    universe_size = max(1, len(bars_by_symbol))
    by_ts: dict[datetime, list[Signal]] = defaultdict(list)

    for sym in sorted(bars_by_symbol.keys()):
        sym_signals = generate_trend_breakout_signals(
            bars_by_symbol[sym],
            mom_fast=mom_fast,
            mom_med=mom_med,
            mom_slow=mom_slow,
            donchian_entry=donchian_entry,
            donchian_exit=donchian_exit,
            vol_window=vol_window,
            vol_floor_annual=vol_floor_annual,
            target_annual_vol=target_annual_vol,
            max_asset_weight=max_asset_weight,
            universe_size=universe_size,
        )
        for sig in sym_signals:
            by_ts[sig.ts_utc].append(sig)

    ordered: list[Signal] = []
    for ts in sorted(by_ts.keys()):
        ordered.extend(sorted(by_ts[ts], key=lambda s: s.symbol))
    return ordered
