from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, time, timedelta
from typing import Literal

from core.calendar import to_ny_time
from core.models import Bar, Signal

STRATEGY_ID = "intraday_breakout_1h"
_MIN_ATR_PCT = 1e-4


def _direction_literal(state: int) -> Literal["LONG", "SHORT", "FLAT"]:
    if state > 0:
        return "LONG"
    if state < 0:
        return "SHORT"
    return "FLAT"


def generate_intraday_breakout_signals(
    bars: Sequence[Bar],
    *,
    lookback_bars: int = 20,
    atr_window: int = 14,
    stop_atr_mult: float = 2.0,
    entry_cutoff_hour_ny: int = 15,
    target_annual_vol: float = 0.115,
) -> list[Signal]:
    rth_bars = sorted(
        (bar for bar in bars if bar.is_us_rth),
        key=lambda item: item.ts_utc,
    )
    if not rth_bars:
        return []

    n = len(rth_bars)
    highs = [b.high for b in rth_bars]
    lows = [b.low for b in rth_bars]
    closes = [b.close for b in rth_bars]

    tr_values: list[float] = [0.0] * n
    atr_values: list[float | None] = [None] * n

    for i in range(n):
        if i == 0:
            tr_values[i] = highs[i] - lows[i]
        else:
            prev_close = closes[i - 1]
            tr_values[i] = max(
                highs[i] - lows[i],
                abs(highs[i] - prev_close),
                abs(lows[i] - prev_close),
            )

        if i == atr_window - 1:
            atr_values[i] = sum(tr_values[:atr_window]) / float(atr_window)
        elif i >= atr_window:
            prev_atr = atr_values[i - 1]
            assert prev_atr is not None
            atr_values[i] = ((atr_window - 1) * prev_atr + tr_values[i]) / float(atr_window)

    signals: list[Signal] = []
    state_dir = 0
    extreme_price: float | None = None
    trailing_stop: float | None = None
    cutoff_clock = time(entry_cutoff_hour_ny, 0)
    bar_vol_target = target_annual_vol / math.sqrt(252.0 * 7.0)

    for i, bar in enumerate(rth_bars):
        atr_val = atr_values[i]
        ny_dt = to_ny_time(bar.ts_utc)
        bar_end_ny = ny_dt + timedelta(hours=1)
        is_eod_window = (bar_end_ny.date() > ny_dt.date()) or (bar_end_ny.time() >= cutoff_clock)

        if i < lookback_bars or atr_val is None or atr_val <= 0.0:
            state_dir = 0
            extreme_price = None
            trailing_stop = None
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
                    metadata={
                        "atr": atr_val,
                        "is_eod_window": is_eod_window,
                    },
                )
            )
            continue

        donchian_high = max(highs[i - lookback_bars : i])
        donchian_low = min(lows[i - lookback_bars : i])
        close_val = closes[i]
        high_val = highs[i]
        low_val = lows[i]

        atr_pct = max(atr_val / close_val, _MIN_ATR_PCT)
        inv_vol = 1.0 / atr_pct
        reason = "no_signal"

        if is_eod_window:
            if state_dir != 0:
                state_dir = 0
                extreme_price = None
                trailing_stop = None
                reason = "eod_flat"
            else:
                reason = "eod_no_new_entry"
        elif state_dir == 1:
            assert extreme_price is not None and trailing_stop is not None
            extreme_price = max(extreme_price, high_val)
            trailing_stop = max(trailing_stop, extreme_price - stop_atr_mult * atr_val)
            if close_val < donchian_low:
                state_dir = -1
                extreme_price = close_val
                trailing_stop = close_val + stop_atr_mult * atr_val
                reason = "breakout_short_reversal"
            elif close_val <= trailing_stop:
                state_dir = 0
                extreme_price = None
                trailing_stop = None
                reason = "atr_trailing_stop"
            else:
                reason = "hold_long"
        elif state_dir == -1:
            assert extreme_price is not None and trailing_stop is not None
            extreme_price = min(extreme_price, low_val)
            trailing_stop = min(trailing_stop, extreme_price + stop_atr_mult * atr_val)
            if close_val > donchian_high:
                state_dir = 1
                extreme_price = close_val
                trailing_stop = close_val - stop_atr_mult * atr_val
                reason = "breakout_long_reversal"
            elif close_val >= trailing_stop:
                state_dir = 0
                extreme_price = None
                trailing_stop = None
                reason = "atr_trailing_stop"
            else:
                reason = "hold_short"
        else:
            if close_val > donchian_high:
                state_dir = 1
                extreme_price = close_val
                trailing_stop = close_val - stop_atr_mult * atr_val
                reason = "breakout_long"
            elif close_val < donchian_low:
                state_dir = -1
                extreme_price = close_val
                trailing_stop = close_val + stop_atr_mult * atr_val
                reason = "breakout_short"
            else:
                reason = "no_signal"

        standalone_weight = min(1.0, bar_vol_target * inv_vol)
        signed_weight = float(state_dir) * standalone_weight if state_dir != 0 else 0.0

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
                    "atr": atr_val,
                    "atr_pct": atr_pct,
                    "inv_vol": inv_vol,
                    "donchian_high": donchian_high,
                    "donchian_low": donchian_low,
                    "trailing_stop": trailing_stop,
                    "is_eod_window": is_eod_window,
                },
            )
        )

    return signals


def generate_intraday_breakout_portfolio(
    bars_by_symbol: Mapping[str, Sequence[Bar]],
    *,
    lookback_bars: int = 20,
    atr_window: int = 14,
    stop_atr_mult: float = 2.0,
    entry_cutoff_hour_ny: int = 15,
    target_annual_vol: float = 0.115,
) -> list[Signal]:
    by_ts: dict[datetime, list[Signal]] = defaultdict(list)
    for symbol in sorted(bars_by_symbol.keys()):
        sym_signals = generate_intraday_breakout_signals(
            bars_by_symbol[symbol],
            lookback_bars=lookback_bars,
            atr_window=atr_window,
            stop_atr_mult=stop_atr_mult,
            entry_cutoff_hour_ny=entry_cutoff_hour_ny,
            target_annual_vol=target_annual_vol,
        )
        for sig in sym_signals:
            by_ts[sig.ts_utc].append(sig)

    latest_inv_vol: dict[str, float] = {}
    portfolio_signals: list[Signal] = []

    for ts in sorted(by_ts.keys()):
        ts_signals = by_ts[ts]
        for sig in ts_signals:
            inv_vol = sig.metadata.get("inv_vol")
            if isinstance(inv_vol, (int, float)) and math.isfinite(inv_vol) and inv_vol > 0.0:
                latest_inv_vol[sig.symbol] = float(inv_vol)

        total_inv_vol = sum(latest_inv_vol.values())

        for sig in ts_signals:
            if sig.direction == "FLAT" or total_inv_vol <= 0.0 or sig.symbol not in latest_inv_vol:
                portfolio_signals.append(sig.model_copy(update={"target_weight": 0.0, "strength": 0.0}))
                continue

            rp_weight = latest_inv_vol[sig.symbol] / total_inv_vol
            signed_weight = rp_weight if sig.direction == "LONG" else -rp_weight
            updated_meta = dict(sig.metadata)
            updated_meta["risk_parity_weight"] = rp_weight
            portfolio_signals.append(
                sig.model_copy(
                    update={
                        "target_weight": signed_weight,
                        "strength": rp_weight,
                        "metadata": updated_meta,
                    }
                )
            )

    return portfolio_signals
