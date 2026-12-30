from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from core.calendar import is_us_weekly_close
from core.models import FXBidAskBar, FXMacroVolPoint, FXShortRatePoint
from core.mt5_clock import fx_trading_day_ny17
from strategies.fx_carry_momentum import (
    _build_bounded_series_lookup,
    _compute_usdjpy_24h_range_by_date,
)

STRATEGY_ID = "fx_s3_tsmom_weekly"

CrashGateState = Literal["NORMAL", "STRESS"]


class CrashGateDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    obs_date: date
    state: CrashGateState
    budget_scalar: float
    vix_ratio: float | None = None
    usdjpy_24h_range_atr: float | None = None
    calm_streak_days: int = 0
    reason: str = ""


class FXCrashOnlyRiskGate:
    """Crash-only macro gate: 1.0 in normal/mildly tense markets, 0.5 only on extreme shocks."""

    def __init__(
        self,
        *,
        vix_stress_threshold: float = 1.05,
        vix_reset_threshold: float = 0.98,
        usdjpy_24h_atr_mult: float = 3.5,
        hysteresis_days: int = 3,
    ) -> None:
        self.vix_stress_threshold = float(vix_stress_threshold)
        self.vix_reset_threshold = float(vix_reset_threshold)
        self.usdjpy_24h_atr_mult = float(usdjpy_24h_atr_mult)
        self.hysteresis_days = max(1, int(hysteresis_days))
        self.state: CrashGateState = "NORMAL"
        self.calm_streak: int = 0

    def evaluate(
        self,
        obs_date: date,
        *,
        vix_ratio: float | None,
        usdjpy_24h_range_atr: float | None = None,
    ) -> CrashGateDecision:
        vix_crash = (
            vix_ratio is not None
            and math.isfinite(vix_ratio)
            and vix_ratio > self.vix_stress_threshold
        )
        jpy_crash = (
            usdjpy_24h_range_atr is not None
            and math.isfinite(usdjpy_24h_range_atr)
            and usdjpy_24h_range_atr > self.usdjpy_24h_atr_mult
        )

        if vix_crash or jpy_crash:
            self.state = "STRESS"
            self.calm_streak = 0
            reasons: list[str] = []
            if vix_crash:
                reasons.append(f"vix_ratio={vix_ratio:.3f}>{self.vix_stress_threshold:.2f}")
            if jpy_crash:
                reasons.append(
                    f"usdjpy_24h={usdjpy_24h_range_atr:.2f}xATR>{self.usdjpy_24h_atr_mult:.1f}"
                )
            return CrashGateDecision(
                obs_date=obs_date,
                state="STRESS",
                budget_scalar=0.5,
                vix_ratio=vix_ratio,
                usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                calm_streak_days=0,
                reason="; ".join(reasons),
            )

        if self.state == "STRESS":
            vix_calm = (
                vix_ratio is None
                or (math.isfinite(vix_ratio) and vix_ratio < self.vix_reset_threshold)
            )
            if vix_calm:
                self.calm_streak += 1
                if self.calm_streak >= self.hysteresis_days:
                    self.state = "NORMAL"
                    return CrashGateDecision(
                        obs_date=obs_date,
                        state="NORMAL",
                        budget_scalar=1.0,
                        vix_ratio=vix_ratio,
                        usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                        calm_streak_days=self.calm_streak,
                        reason="hysteresis_reset_normal",
                    )
            else:
                self.calm_streak = 0

            return CrashGateDecision(
                obs_date=obs_date,
                state="STRESS",
                budget_scalar=0.5,
                vix_ratio=vix_ratio,
                usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                calm_streak_days=self.calm_streak,
                reason=f"hysteresis_wait({self.calm_streak}/{self.hysteresis_days})",
            )

        self.calm_streak += 1
        return CrashGateDecision(
            obs_date=obs_date,
            state="NORMAL",
            budget_scalar=1.0,
            vix_ratio=vix_ratio,
            usdjpy_24h_range_atr=usdjpy_24h_range_atr,
            calm_streak_days=self.calm_streak,
            reason="normal",
        )


def generate_fx_tsmom_weekly_weights(
    bars_1d_by_symbol: Mapping[str, Sequence[FXBidAskBar]],
    rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
    macro_vol_by_series: Mapping[str, Sequence[FXMacroVolPoint]],
    *,
    usdjpy_bars_1h: Sequence[FXBidAskBar] = (),
    settings: Settings | None = None,
    pairs: Sequence[str] | None = None,
    horizons: Sequence[int] = (20, 60, 120),
    vol_window_signal: int = 60,
    vol_window_sizing: int = 20,
    signal_clip: float = 2.0,
    signal_deadband: float = 0.25,
    extreme_swap_threshold: float = -0.025,
    strong_trend_conviction: float = 0.75,
    target_vol: float | None = None,
    max_pair_weight: float | None = None,
    max_gross_weight: float | None = None,
    vix_stress_threshold: float = 1.05,
    vix_reset_threshold: float = 0.98,
    usdjpy_24h_atr_mult: float | None = None,
    hysteresis_days: int | None = None,
) -> tuple[dict[date, dict[str, float]], dict[date, CrashGateDecision]]:
    """Multi-horizon weekly FX TSMOM (20/60/120d) with soft swap filter & crash-only gate."""
    cfg = settings or Settings()
    requested_pairs = list(pairs) if pairs is not None else list(cfg.FX_ALL_PAIRS)
    all_pairs = sorted(p for p in requested_pairs if p in bars_1d_by_symbol)
    if not all_pairs:
        return {}, {}

    eff_horizons = tuple(int(h) for h in horizons)
    if not eff_horizons or min(eff_horizons) <= 0:
        raise ValueError("horizons must contain positive integers.")
    max_horizon = max(eff_horizons)

    eff_target_vol = float(
        target_vol if target_vol is not None else cfg.FX_TARGET_UNDERLYING_VOL
    )
    eff_max_pair = float(
        max_pair_weight if max_pair_weight is not None else cfg.FX_MAX_PAIR_WEIGHT
    )
    eff_max_gross = float(
        max_gross_weight if max_gross_weight is not None else cfg.FX_MAX_GROSS_LEVERAGE
    )
    eff_jpy_mult = float(
        usdjpy_24h_atr_mult
        if usdjpy_24h_atr_mult is not None
        else cfg.FX_GATE_USDJPY_24H_ATR_MULT
    )
    eff_hyst = int(
        hysteresis_days if hysteresis_days is not None else cfg.FX_GATE_HYSTERESIS_DAYS
    )

    all_dates_set: set[date] = set()
    bar_by_pair_date: dict[str, dict[date, FXBidAskBar]] = {}
    for sym in all_pairs:
        dmap: dict[date, FXBidAskBar] = {}
        for b in sorted(bars_1d_by_symbol[sym], key=lambda x: x.ts_utc):
            d = fx_trading_day_ny17(b.ts_utc - timedelta(seconds=1))
            if d.weekday() < 5:
                dmap[d] = b
                all_dates_set.add(d)
        bar_by_pair_date[sym] = dmap

    ordered_dates = sorted(all_dates_set)
    if not ordered_dates:
        return {}, {}

    # Strictly causal rate lookups (bounded ffill up to 7 bdays for bank holidays)
    currencies = sorted({c for p in all_pairs for c in (p[:3], p[3:])})
    rate_lookup: dict[str, dict[date, float]] = {}
    for ccy in currencies:
        pts = [(pt.available_date, pt.rate_decimal) for pt in rates_by_ccy.get(ccy, ())]
        rate_lookup[ccy] = _build_bounded_series_lookup(pts, ordered_dates, max_ffill_bdays=7)

    # Strictly causal VIXCLS / VXVCLS aligned by available_date <= d (max 3 bday ffill)
    vix_pts = [(pt.available_date, pt.value) for pt in macro_vol_by_series.get("VIXCLS", ())]
    vxv_pts = [(pt.available_date, pt.value) for pt in macro_vol_by_series.get("VXVCLS", ())]
    vix_map = _build_bounded_series_lookup(vix_pts, ordered_dates, max_ffill_bdays=3)
    vxv_map = _build_bounded_series_lookup(vxv_pts, ordered_dates, max_ffill_bdays=3)

    usdjpy_24h_ranges = _compute_usdjpy_24h_range_by_date(usdjpy_bars_1h, ordered_dates)

    gate = FXCrashOnlyRiskGate(
        vix_stress_threshold=vix_stress_threshold,
        vix_reset_threshold=vix_reset_threshold,
        usdjpy_24h_atr_mult=eff_jpy_mult,
        hysteresis_days=eff_hyst,
    )

    sqrt_252 = math.sqrt(252.0)
    pair_close_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    pair_tr_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    pair_ret_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    last_bar_by_pair: dict[str, FXBidAskBar] = {}

    weights_by_date: dict[date, dict[str, float]] = {}
    gate_decisions: dict[date, CrashGateDecision] = {}
    base_weekly_weights: dict[str, float] = {p: 0.0 for p in all_pairs}
    prev_weights: dict[str, float] = {p: 0.0 for p in all_pairs}

    for d in ordered_dates:
        pair_v20: dict[str, float] = {}
        for p in all_pairs:
            bar = bar_by_pair_date[p].get(d)
            if bar is not None:
                prev_b = last_bar_by_pair.get(p)
                prev_c = prev_b.mid_close if prev_b is not None else bar.mid_open
                tr = max(
                    bar.mid_high - bar.mid_low,
                    abs(bar.mid_high - prev_c),
                    abs(bar.mid_low - prev_c),
                )
                lr = math.log(bar.mid_close / prev_c) if prev_c > 0.0 else 0.0
                pair_close_hist[p].append(bar.mid_close)
                pair_tr_hist[p].append(tr)
                pair_ret_hist[p].append(lr)
                last_bar_by_pair[p] = bar
            elif p in last_bar_by_pair:
                pair_close_hist[p].append(last_bar_by_pair[p].mid_close)
                pair_tr_hist[p].append(0.0)
                pair_ret_hist[p].append(0.0)

            rets = pair_ret_hist[p]
            if len(rets) >= vol_window_sizing:
                v20 = float(np.std(rets[-vol_window_sizing:], ddof=1)) * sqrt_252
                v20 = max(v20, cfg.VOL_FLOOR_ANNUAL) if math.isfinite(v20) else cfg.VOL_FLOOR_ANNUAL
            else:
                v20 = cfg.VOL_FLOOR_ANNUAL
            pair_v20[p] = v20

        vix_val = vix_map.get(d)
        vxv_val = vxv_map.get(d)
        vix_ratio = (
            (vix_val / vxv_val)
            if (vix_val is not None and vxv_val is not None and vxv_val > 0.0)
            else None
        )

        jpy_ratio: float | None = None
        if "USDJPY" in pair_tr_hist and len(pair_tr_hist["USDJPY"]) >= 20 and d in usdjpy_24h_ranges:
            jpy_atr20 = float(np.mean(pair_tr_hist["USDJPY"][-20:]))
            if jpy_atr20 > 0.0:
                jpy_ratio = usdjpy_24h_ranges[d] / jpy_atr20

        g_dec = gate.evaluate(d, vix_ratio=vix_ratio, usdjpy_24h_range_atr=jpy_ratio)
        gate_decisions[d] = g_dec

        is_rebalance_day = is_us_weekly_close(d)
        if is_rebalance_day:
            signals: dict[str, float] = {}
            for p in all_pairs:
                closes = pair_close_hist[p]
                rets = pair_ret_hist[p]
                if len(closes) <= max_horizon or len(rets) < vol_window_signal:
                    signals[p] = 0.0
                    continue

                sig60_ann = float(np.std(rets[-vol_window_signal:], ddof=1)) * sqrt_252
                if not math.isfinite(sig60_ann):
                    sig60_ann = cfg.VOL_FLOOR_ANNUAL
                sig60_ann = max(sig60_ann, cfg.VOL_FLOOR_ANNUAL)

                horizon_scores: list[float] = []
                valid_h = True
                for h in eff_horizons:
                    p_now = closes[-1]
                    p_prev = closes[-1 - h]
                    if p_now <= 0.0 or p_prev <= 0.0:
                        valid_h = False
                        break
                    log_ret = math.log(p_now / p_prev)
                    sigma_h = sig60_ann * math.sqrt(float(h) / 252.0)
                    z_h = log_ret / max(sigma_h, 1e-9)
                    horizon_scores.append(max(-signal_clip, min(signal_clip, z_h)))

                if not valid_h or not horizon_scores:
                    signals[p] = 0.0
                    continue

                comp = sum(horizon_scores) / float(len(horizon_scores))

                # Signal deadband: ignore lateral noise
                if abs(comp) < signal_deadband:
                    signals[p] = 0.0
                    continue

                # Soft extreme-swap filter: veto weak trend fighting >250 bps/yr negative carry
                direction = 1 if comp > 0.0 else -1
                rb = rate_lookup.get(p[:3], {}).get(d, 0.0)
                rq = rate_lookup.get(p[3:], {}).get(d, 0.0)
                carry_dir = direction * (rb - rq)
                if carry_dir < extreme_swap_threshold and abs(comp) < strong_trend_conviction:
                    signals[p] = 0.0
                    continue

                signals[p] = comp

            new_w: dict[str, float] = {p: 0.0 for p in all_pairs}
            active_pairs = [p for p, sc in signals.items() if abs(sc) > 0.0]
            if active_pairs:
                n_act = float(len(active_pairs))
                raw_w: dict[str, float] = {}
                for p in active_pairs:
                    conv = max(-1.0, min(1.0, signals[p]))
                    w_val = conv * (eff_target_vol / math.sqrt(n_act)) / pair_v20[p]
                    raw_w[p] = max(-eff_max_pair, min(eff_max_pair, w_val))

                gross = sum(abs(v) for v in raw_w.values())
                if gross > eff_max_gross and gross > 0.0:
                    sc_gross = eff_max_gross / gross
                    for p in active_pairs:
                        raw_w[p] *= sc_gross
                for p, w_val in raw_w.items():
                    new_w[p] = w_val

            base_weekly_weights = dict(new_w)

        if g_dec.state == "NORMAL":
            if is_rebalance_day:
                final_w = dict(base_weekly_weights)
            else:
                final_w = dict(prev_weights)
        else:
            # STRESS (budget_scalar = 0.5): scale once against unscaled weekly base, no 0.5^k decay
            if is_rebalance_day:
                final_w = {
                    p: base_weekly_weights[p] * g_dec.budget_scalar for p in all_pairs
                }
            else:
                final_w = {}
                for p in all_pairs:
                    w_prev = prev_weights[p]
                    cap_val = abs(base_weekly_weights[p] * g_dec.budget_scalar)
                    if abs(w_prev) <= 1e-12 or cap_val <= 1e-12:
                        final_w[p] = 0.0
                    else:
                        final_w[p] = math.copysign(min(abs(w_prev), cap_val), w_prev)

        prev_weights = dict(final_w)
        weights_by_date[d] = final_w

    return weights_by_date, gate_decisions
