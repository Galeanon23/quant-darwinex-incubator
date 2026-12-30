from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

import numpy as np

from core.calendar import is_us_weekly_close, trading_date_ny
from core.models import Bar, Signal
from strategies.mean_reversion import adjust_bars_total_return

STRATEGY_ID = "weekly_macro_momentum_1d"


def _direction_literal(weight: float) -> Literal["LONG", "SHORT", "FLAT"]:
    return "LONG" if weight > 1e-12 else "FLAT"


def _precompute_causal_scores(
    bars: Sequence[Bar],
    *,
    momentum_windows: Sequence[int],
    vol_window: int,
    vol_floor_annual: float,
) -> tuple[list[Bar], dict[datetime, tuple[float | None, float | None, dict[str, float]]]]:
    adj_bars = adjust_bars_total_return(bars)
    if not adj_bars:
        return [], {}

    n = len(adj_bars)
    closes = np.array([b.close for b in adj_bars], dtype=np.float64)
    returns = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        returns[1:] = (closes[1:] / closes[:-1]) - 1.0

    max_mom = max(momentum_windows)
    warmup = max(max_mom, vol_window)
    sqrt_252 = math.sqrt(252.0)

    out: dict[datetime, tuple[float | None, float | None, dict[str, float]]] = {}
    for i, bar in enumerate(adj_bars):
        if i < warmup:
            out[bar.ts_utc] = (None, None, {})
            continue

        c_now = float(closes[i])
        horizon_rets: dict[str, float] = {}
        acc = 0.0
        for w in momentum_windows:
            rw = (c_now / float(closes[i - w])) - 1.0
            horizon_rets[f"ret_{w}d"] = rw
            acc += rw
        mean_ret = acc / float(len(momentum_windows))

        vol_slice = returns[i - vol_window + 1 : i + 1]
        raw_vol = float(np.std(vol_slice, ddof=1)) * sqrt_252
        ann_vol = max(raw_vol, vol_floor_annual) if math.isfinite(raw_vol) else vol_floor_annual
        score = mean_ret / ann_vol
        out[bar.ts_utc] = (score, ann_vol, horizon_rets)

    return adj_bars, out


def generate_weekly_macro_momentum_portfolio(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    momentum_windows: Sequence[int] = (21, 63, 126),
    vol_window: int = 20,
    top_k_assets: int = 4,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
) -> list[Signal]:
    if not bars_by_symbol:
        return []

    symbols = sorted(bars_by_symbol.keys())
    adj_by_sym: dict[str, list[Bar]] = {}
    metrics_by_sym: dict[str, dict[datetime, tuple[float | None, float | None, dict[str, float]]]] = {}
    bars_at_ts: dict[datetime, dict[str, Bar]] = {}

    for sym in symbols:
        adj_seq, sym_metrics = _precompute_causal_scores(
            bars_by_symbol[sym],
            momentum_windows=momentum_windows,
            vol_window=vol_window,
            vol_floor_annual=vol_floor_annual,
        )
        adj_by_sym[sym] = adj_seq
        metrics_by_sym[sym] = sym_metrics
        for bar in adj_seq:
            bars_at_ts.setdefault(bar.ts_utc, {})[sym] = bar

    latest_score: dict[str, float | None] = {sym: None for sym in symbols}
    latest_vol: dict[str, float | None] = {sym: None for sym in symbols}
    latest_horizons: dict[str, dict[str, float]] = {sym: {} for sym in symbols}
    current_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    has_any_warmed = False

    eff_top_k = max(1, min(int(top_k_assets), len(symbols)))
    signals: list[Signal] = []

    for ts in sorted(bars_at_ts.keys()):
        present_bars = bars_at_ts[ts]
        for sym, bar in present_bars.items():
            sc, vl, hz = metrics_by_sym[sym][bar.ts_utc]
            latest_score[sym] = sc
            latest_vol[sym] = vl
            latest_horizons[sym] = hz
            if sc is not None and vl is not None:
                has_any_warmed = True

        ny_date = trading_date_ny(ts)
        rebalance_day = is_us_weekly_close(ny_date)

        if rebalance_day and has_any_warmed:
            positive_candidates: list[tuple[float, str]] = []
            for sym in symbols:
                sc_val = latest_score[sym]
                vl_val = latest_vol[sym]
                if (
                    sc_val is not None
                    and vl_val is not None
                    and math.isfinite(sc_val)
                    and sc_val > 0.0
                ):
                    positive_candidates.append((sc_val, sym))

            positive_candidates.sort(key=lambda item: (-item[0], item[1]))
            selected = [sym for _, sym in positive_candidates[:eff_top_k]]
            m = len(selected)

            new_weights = {sym: 0.0 for sym in symbols}
            if m > 0:
                inv_vols = {
                    sym: 1.0 / max(float(latest_vol[sym] or vol_floor_annual), vol_floor_annual)
                    for sym in selected
                }
                sum_inv = sum(inv_vols.values())
                if sum_inv > 0.0:
                    unit_vol = (1.0 / sum_inv) * math.sqrt(
                        float(m) * (1.0 + 0.25 * float(m - 1))
                    )
                    slot_cap = float(m) / float(eff_top_k)
                    vol_scale = min(1.0, target_annual_vol / max(unit_vol, vol_floor_annual))
                    sleeve_gross = slot_cap * vol_scale
                    for sym in selected:
                        raw_w = sleeve_gross * (inv_vols[sym] / sum_inv)
                        new_weights[sym] = max(0.0, min(max_asset_weight, raw_w))

            current_weights = new_weights

        for sym in sorted(present_bars.keys()):
            bar = present_bars[sym]
            sc_val = latest_score[sym]
            vl_val = latest_vol[sym]
            w = current_weights[sym]

            if sc_val is None or vl_val is None:
                reason = "warmup"
            elif rebalance_day:
                reason = "weekly_rebalance_long" if w > 1e-12 else "weekly_rebalance_cash"
            else:
                reason = "weekly_hold_long" if w > 1e-12 else "weekly_hold_cash"

            signals.append(
                Signal(
                    strategy_id=STRATEGY_ID,
                    symbol=sym,
                    timeframe=bar.timeframe,
                    ts_utc=ts,
                    direction=_direction_literal(w),
                    strength=w,
                    target_weight=w,
                    reason=reason,
                    metadata={
                        "score": sc_val,
                        "vol_20d": vl_val,
                        "is_weekly_close": rebalance_day,
                        **latest_horizons[sym],
                    },
                )
            )

    return signals


def generate_weekly_macro_momentum_signals(
    bars: Sequence[Bar],
    *,
    momentum_windows: Sequence[int] = (21, 63, 126),
    vol_window: int = 20,
    vol_floor_annual: float = 0.04,
    target_annual_vol: float = 0.115,
    max_asset_weight: float = 0.35,
) -> list[Signal]:
    if not bars:
        return []
    sym = bars[0].symbol
    return generate_weekly_macro_momentum_portfolio(
        {sym: bars},
        momentum_windows=momentum_windows,
        vol_window=vol_window,
        top_k_assets=1,
        vol_floor_annual=vol_floor_annual,
        target_annual_vol=target_annual_vol,
        max_asset_weight=max_asset_weight,
    )
