from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import CFTCMarketSpec, FX_CFTC_MARKET_MAP_DEFAULT, Settings
from core.calendar import is_us_weekly_close
from core.models import FXBidAskBar, FXMacroVolPoint, FXShortRatePoint
from core.mt5_clock import fx_session_close_utc, fx_trading_day_ny17

STRATEGY_ID = "fx_s3_carry_mom"
GateState = Literal["GREEN", "AMBER", "RED"]


class GateDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    obs_date: date
    state: GateState
    budget_scalar: float
    allow_new_carry: bool
    liquidate_jpy_chf_crosses: bool
    liquidate_all_carry: bool
    vix_ratio: float | None = None
    fx_vol_20d: float | None = None
    fx_vol_q85: float | None = None
    fx_vol_q75: float | None = None
    usdjpy_24h_range_atr: float | None = None
    calm_streak_days: int = 0
    reason: str = ""


class FXMacroRiskGate:
    """3-state macro risk gate (GREEN / AMBER / RED) with 3-day hysteresis reset."""

    def __init__(
        self,
        *,
        vix_amber: float = 0.98,
        vix_red: float = 1.00,
        vix_reset: float = 0.95,
        usdjpy_range_atr_red: float = 3.5,
        hysteresis_days: int = 3,
    ) -> None:
        self.vix_amber = float(vix_amber)
        self.vix_red = float(vix_red)
        self.vix_reset = float(vix_reset)
        self.usdjpy_range_atr_red = float(usdjpy_range_atr_red)
        self.hysteresis_days = max(1, int(hysteresis_days))
        self.state: GateState = "GREEN"
        self.calm_streak: int = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> FXMacroRiskGate:
        return cls(
            vix_amber=settings.FX_GATE_VIX_AMBER,
            vix_red=settings.FX_GATE_VIX_RED,
            vix_reset=settings.FX_GATE_VIX_RESET,
            usdjpy_range_atr_red=settings.FX_GATE_USDJPY_24H_ATR_MULT,
            hysteresis_days=settings.FX_GATE_HYSTERESIS_DAYS,
        )

    def step(
        self,
        obs_date: date,
        *,
        vix_ratio: float | None,
        fx_vol_20d: float | None,
        fx_vol_q85: float | None,
        fx_vol_q75: float | None,
        any_pair_vol_above_q85: bool = False,
        usdjpy_24h_range_atr: float | None = None,
    ) -> GateDecision:
        red_vix = vix_ratio is not None and math.isfinite(vix_ratio) and vix_ratio > self.vix_red
        red_jpy = (
            usdjpy_24h_range_atr is not None
            and math.isfinite(usdjpy_24h_range_atr)
            and usdjpy_24h_range_atr > self.usdjpy_range_atr_red
        )

        if red_vix or red_jpy:
            self.state = "RED"
            self.calm_streak = 0
            reasons = []
            if red_vix:
                reasons.append(f"R_vix={vix_ratio:.3f}>{self.vix_red:.2f}")
            if red_jpy:
                reasons.append(f"USDJPY_24h={usdjpy_24h_range_atr:.2f}ATR>{self.usdjpy_range_atr_red:.1f}")
            return GateDecision(
                obs_date=obs_date,
                state="RED",
                budget_scalar=0.0,
                allow_new_carry=False,
                liquidate_jpy_chf_crosses=True,
                liquidate_all_carry=True,
                vix_ratio=vix_ratio,
                fx_vol_20d=fx_vol_20d,
                fx_vol_q85=fx_vol_q85,
                fx_vol_q75=fx_vol_q75,
                usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                calm_streak_days=0,
                reason="; ".join(reasons),
            )

        amber_vix = (
            vix_ratio is not None
            and math.isfinite(vix_ratio)
            and self.vix_amber < vix_ratio <= self.vix_red
        )
        amber_fx_vol = (
            fx_vol_20d is not None
            and fx_vol_q85 is not None
            and fx_vol_20d > fx_vol_q85
        )
        amber_trigger = amber_vix or amber_fx_vol or any_pair_vol_above_q85

        if amber_trigger:
            self.state = "AMBER"
            self.calm_streak = 0
            reasons = []
            if amber_vix:
                reasons.append(f"R_vix={vix_ratio:.3f} in ({self.vix_amber:.2f},{self.vix_red:.2f}]")
            if amber_fx_vol:
                reasons.append(f"fx_vol={fx_vol_20d:.3f}>Q85({fx_vol_q85:.3f})")
            if any_pair_vol_above_q85:
                reasons.append("pair_vol>Q85")
            return GateDecision(
                obs_date=obs_date,
                state="AMBER",
                budget_scalar=0.5,
                allow_new_carry=False,
                liquidate_jpy_chf_crosses=True,
                liquidate_all_carry=False,
                vix_ratio=vix_ratio,
                fx_vol_20d=fx_vol_20d,
                fx_vol_q85=fx_vol_q85,
                fx_vol_q75=fx_vol_q75,
                usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                calm_streak_days=0,
                reason="; ".join(reasons),
            )

        if self.state != "GREEN":
            vix_calm = (
                vix_ratio is None
                or (math.isfinite(vix_ratio) and vix_ratio < self.vix_reset)
            )
            vol_calm = (
                fx_vol_20d is None
                or fx_vol_q75 is None
                or fx_vol_20d < fx_vol_q75
            )
            if vix_calm and vol_calm:
                self.calm_streak += 1
                if self.calm_streak >= self.hysteresis_days:
                    self.state = "GREEN"
                    return GateDecision(
                        obs_date=obs_date,
                        state="GREEN",
                        budget_scalar=1.0,
                        allow_new_carry=True,
                        liquidate_jpy_chf_crosses=False,
                        liquidate_all_carry=False,
                        vix_ratio=vix_ratio,
                        fx_vol_20d=fx_vol_20d,
                        fx_vol_q85=fx_vol_q85,
                        fx_vol_q75=fx_vol_q75,
                        usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                        calm_streak_days=self.calm_streak,
                        reason="hysteresis_reset_green",
                    )
            else:
                self.calm_streak = 0

            self.state = "AMBER"
            return GateDecision(
                obs_date=obs_date,
                state="AMBER",
                budget_scalar=0.5,
                allow_new_carry=False,
                liquidate_jpy_chf_crosses=True,
                liquidate_all_carry=False,
                vix_ratio=vix_ratio,
                fx_vol_20d=fx_vol_20d,
                fx_vol_q85=fx_vol_q85,
                fx_vol_q75=fx_vol_q75,
                usdjpy_24h_range_atr=usdjpy_24h_range_atr,
                calm_streak_days=self.calm_streak,
                reason=f"hysteresis_wait({self.calm_streak}/{self.hysteresis_days})",
            )

        self.calm_streak += 1
        return GateDecision(
            obs_date=obs_date,
            state="GREEN",
            budget_scalar=1.0,
            allow_new_carry=True,
            liquidate_jpy_chf_crosses=False,
            liquidate_all_carry=False,
            vix_ratio=vix_ratio,
            fx_vol_20d=fx_vol_20d,
            fx_vol_q85=fx_vol_q85,
            fx_vol_q75=fx_vol_q75,
            usdjpy_24h_range_atr=usdjpy_24h_range_atr,
            calm_streak_days=self.calm_streak,
            reason="green_normal",
        )


def _business_days_between(d_old: date, d_new: date) -> int:
    if d_new <= d_old:
        return 0
    days = 0
    cur = d_old
    while cur < d_new:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            days += 1
    return days


def _build_bounded_series_lookup(
    points: Sequence[tuple[str, float]],
    dates: Sequence[date],
    *,
    max_ffill_bdays: int,
) -> dict[date, float]:
    """Strictly causal alignment: available_date <= d with bounded forward-fill."""
    ordered_pts = sorted(points, key=lambda item: item[0])
    out: dict[date, float] = {}
    cursor = 0
    last_date: date | None = None
    last_val: float | None = None

    for d in dates:
        d_iso = d.isoformat()
        while cursor < len(ordered_pts) and ordered_pts[cursor][0] <= d_iso:
            last_date = date.fromisoformat(ordered_pts[cursor][0])
            last_val = float(ordered_pts[cursor][1])
            cursor += 1
        if last_date is not None and last_val is not None:
            if _business_days_between(last_date, d) <= max_ffill_bdays:
                out[d] = last_val
    return out


def _compute_usdjpy_24h_range_by_date(
    usdjpy_1h: Sequence[FXBidAskBar],
    dates: Sequence[date],
) -> dict[date, float]:
    if not usdjpy_1h:
        return {}
    ordered = sorted(usdjpy_1h, key=lambda b: b.ts_utc)
    out: dict[date, float] = {}
    right = 0
    left = 0
    for d in dates:
        close_utc = fx_session_close_utc(d)
        start_utc = close_utc - timedelta(hours=24)
        while right < len(ordered) and ordered[right].ts_utc < close_utc:
            right += 1
        while left < right and ordered[left].ts_utc < start_utc:
            left += 1
        if right > left:
            window = ordered[left:right]
            hi = max(b.mid_high for b in window)
            lo = min(b.mid_low for b in window)
            out[d] = max(0.0, hi - lo)
    return out


def _is_funding_carry_position(symbol: str, weight: float, r_base: float, r_quote: float) -> bool:
    if abs(weight) <= 1e-12:
        return False
    base, quote = symbol[:3], symbol[3:]
    # Carry long high-yield / short JPY or CHF funding
    if quote in ("JPY", "CHF") and weight > 0.0 and r_base > r_quote:
        return True
    if base in ("JPY", "CHF") and weight < 0.0 and r_quote > r_base:
        return True
    return False


def generate_fx_carry_momentum_weights(
    bars_1d_by_symbol: Mapping[str, Sequence[FXBidAskBar]],
    rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
    macro_vol_by_series: Mapping[str, Sequence[FXMacroVolPoint]],
    *,
    usdjpy_bars_1h: Sequence[FXBidAskBar] = (),
    settings: Settings | None = None,
    market_map: Mapping[str, CFTCMarketSpec] | None = None,
    include_crosses: bool = True,
    rate_change_window: int = 63,
    mom_window: int = 63,
    vol_window_fast: int = 20,
    vol_window_slow: int = 60,
    min_rate_diff: float | None = None,
    target_vol: float | None = None,
    max_pair_weight: float = 0.35,
    max_gross_weight: float = 1.0,
    weekly_rebalance: bool = False,
    w_carry: float = 0.40,
    w_dcarry: float = 0.30,
    w_mom: float = 0.30,
) -> tuple[dict[date, dict[str, float]], dict[date, GateDecision]]:
    """Sleeve 3: Carry + 3M rate change + spot momentum with 160 bps veto & 3-state macro gate."""
    cfg = settings or Settings()
    m_map = dict(market_map or cfg.FX_CFTC_MARKET_MAP or FX_CFTC_MARKET_MAP_DEFAULT)
    primary_pairs = sorted(p for p in m_map.keys() if p in bars_1d_by_symbol)
    cross_pairs = (
        [p for p in cfg.FX_CROSS_PAIRS if p in bars_1d_by_symbol]
        if include_crosses
        else []
    )
    all_pairs = sorted(set(primary_pairs) | set(cross_pairs))
    if not primary_pairs:
        return {}, {}

    eff_min_rate_diff = float(
        min_rate_diff if min_rate_diff is not None else cfg.FX_CARRY_MIN_RATE_DIFF
    )
    eff_target_vol = float(target_vol if target_vol is not None else cfg.FX_TARGET_UNDERLYING_VOL)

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

    # Causal rate lookups (bounded ffill up to 7 bdays for bank holidays like Golden Week)
    currencies = sorted({"USD", *(m_map[p].currency for p in primary_pairs)})
    rate_lookup: dict[str, dict[date, float]] = {}
    for ccy in currencies:
        pts = [(pt.available_date, pt.rate_decimal) for pt in rates_by_ccy.get(ccy, ())]
        rate_lookup[ccy] = _build_bounded_series_lookup(pts, ordered_dates, max_ffill_bdays=7)

    # Causal VIXCLS / VXVCLS aligned strictly by available_date <= t (max 3 bday ffill)
    vix_pts = [(pt.available_date, pt.value) for pt in macro_vol_by_series.get("VIXCLS", ())]
    vxv_pts = [(pt.available_date, pt.value) for pt in macro_vol_by_series.get("VXVCLS", ())]
    vix_map = _build_bounded_series_lookup(vix_pts, ordered_dates, max_ffill_bdays=3)
    vxv_map = _build_bounded_series_lookup(vxv_pts, ordered_dates, max_ffill_bdays=3)

    # Precompute daily mid_close series (XXX/USD for primary pairs, pair mid_close for all)
    pair_close_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    pair_tr_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    pair_ret_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    pair_vol20_hist: dict[str, list[float]] = {p: [] for p in all_pairs}
    ccy_spot_hist: dict[str, list[float]] = {m_map[p].currency: [] for p in primary_pairs}
    ccy_carry_hist: dict[str, list[float]] = {m_map[p].currency: [] for p in primary_pairs}
    fx_vol20_hist: list[float] = []

    usdjpy_24h_ranges = _compute_usdjpy_24h_range_by_date(usdjpy_bars_1h, ordered_dates)

    gate = FXMacroRiskGate.from_settings(cfg)
    sqrt_252 = math.sqrt(252.0)

    weights_by_date: dict[date, dict[str, float]] = {}
    gate_decisions: dict[date, GateDecision] = {}
    prev_weights: dict[str, float] = {p: 0.0 for p in all_pairs}
    base_weekly_weights: dict[str, float] = {p: 0.0 for p in all_pairs}
    last_bar_by_pair: dict[str, FXBidAskBar] = {}
    has_initialized_weekly = False

    for d in ordered_dates:
        # Update per-pair causal histories (bounded 3-bday ffill on missing single-pair holiday)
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
            if len(rets) >= vol_window_fast:
                v20 = float(np.std(rets[-vol_window_fast:], ddof=1)) * sqrt_252
                v20 = max(v20, cfg.VOL_FLOOR_ANNUAL) if math.isfinite(v20) else cfg.VOL_FLOOR_ANNUAL
            else:
                v20 = cfg.VOL_FLOOR_ANNUAL
            pair_vol20_hist[p].append(v20)

        # Update foreign currency spot (XXX/USD) & carry differential histories
        r_usd = rate_lookup["USD"].get(d)
        for p in primary_pairs:
            spec = m_map[p]
            ccy = spec.currency
            if pair_close_hist[p]:
                px = pair_close_hist[p][-1]
                s_xxx_usd = px if spec.phi == 1 else (1.0 / px)
                ccy_spot_hist[ccy].append(s_xxx_usd)
            r_ccy = rate_lookup[ccy].get(d)
            if r_ccy is not None and r_usd is not None:
                ccy_carry_hist[ccy].append(r_ccy - r_usd)
            elif ccy_carry_hist[ccy]:
                ccy_carry_hist[ccy].append(ccy_carry_hist[ccy][-1])

        # Compute FX aggregate 20d vol & causal 756d (min 252d) percentiles BEFORE appending today
        prim_vols_today = [
            pair_vol20_hist[p][-1]
            for p in primary_pairs
            if len(pair_ret_hist[p]) >= vol_window_fast
        ]
        fx_vol_today = float(np.mean(prim_vols_today)) if prim_vols_today else None

        fx_vol_q85: float | None = None
        fx_vol_q75: float | None = None
        if len(fx_vol20_hist) >= 252:
            ref_hist = np.asarray(fx_vol20_hist[-756:], dtype=np.float64)
            fx_vol_q85 = float(np.quantile(ref_hist, cfg.FX_GATE_VOL_PCTL_AMBER))
            fx_vol_q75 = float(np.quantile(ref_hist, cfg.FX_GATE_VOL_PCTL_RESET))

        any_pair_above_q85 = False
        pair_high_vol: dict[str, bool] = {}
        for p in all_pairs:
            p_hist = pair_vol20_hist[p][:-1]
            if len(p_hist) >= 252:
                q85_p = float(np.quantile(np.asarray(p_hist[-756:], dtype=np.float64), cfg.FX_GATE_VOL_PCTL_AMBER))
                is_hi = pair_vol20_hist[p][-1] > q85_p
                pair_high_vol[p] = is_hi
                if p in primary_pairs and is_hi:
                    any_pair_above_q85 = True
            else:
                pair_high_vol[p] = False

        if fx_vol_today is not None:
            fx_vol20_hist.append(fx_vol_today)

        vix_val = vix_map.get(d)
        vxv_val = vxv_map.get(d)
        vix_ratio = (vix_val / vxv_val) if (vix_val is not None and vxv_val is not None and vxv_val > 0.0) else None

        usdjpy_ratio: float | None = None
        if "USDJPY" in pair_tr_hist and len(pair_tr_hist["USDJPY"]) >= 20 and d in usdjpy_24h_ranges:
            atr_jpy = float(np.mean(pair_tr_hist["USDJPY"][-20:]))
            if atr_jpy > 0.0:
                usdjpy_ratio = usdjpy_24h_ranges[d] / atr_jpy

        g_dec = gate.step(
            d,
            vix_ratio=vix_ratio,
            fx_vol_20d=fx_vol_today,
            fx_vol_q85=fx_vol_q85,
            fx_vol_q75=fx_vol_q75,
            any_pair_vol_above_q85=any_pair_above_q85,
            usdjpy_24h_range_atr=usdjpy_ratio,
        )
        gate_decisions[d] = g_dec

        # Compute cross-sectional Z_k = 0.40*z(C_k) + 0.30*z(dC_k_3m) + 0.30*z(M_k)
        c_map: dict[str, float] = {}
        dc_map: dict[str, float] = {}
        m_ccy_map: dict[str, float] = {}
        for p in primary_pairs:
            ccy = m_map[p].currency
            c_hist = ccy_carry_hist[ccy]
            s_hist = ccy_spot_hist[ccy]
            r_hist = pair_ret_hist[p]
            if (
                len(c_hist) > rate_change_window
                and len(s_hist) > mom_window
                and len(r_hist) >= vol_window_slow
            ):
                c_now = c_hist[-1]
                dc_3m = c_now - c_hist[-1 - rate_change_window]
                sig_60 = max(
                    float(np.std(r_hist[-vol_window_slow:], ddof=1)) * sqrt_252,
                    cfg.VOL_FLOOR_ANNUAL,
                )
                mom_val = math.log(s_hist[-1] / s_hist[-1 - mom_window]) / sig_60
                c_map[ccy] = c_now
                dc_map[ccy] = dc_3m
                m_ccy_map[ccy] = mom_val

        new_w = {p: 0.0 for p in all_pairs}
        if len(c_map) >= 4:
            def _zscore_dict(d_vals: dict[str, float]) -> dict[str, float]:
                arr = np.array(list(d_vals.values()), dtype=np.float64)
                mu = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1))
                if sd <= 1e-12:
                    return {k: 0.0 for k in d_vals}
                return {k: max(-3.0, min(3.0, (v - mu) / sd)) for k, v in d_vals.items()}

            zc = _zscore_dict(c_map)
            zdc = _zscore_dict(dc_map)
            zm = _zscore_dict(m_ccy_map)
            z_ccy = {
                ccy: (w_carry * zc[ccy] + w_dcarry * zdc[ccy] + w_mom * zm[ccy])
                for ccy in c_map
            }

            raw_scores: dict[str, float] = {}
            for p in primary_pairs:
                spec = m_map[p]
                if spec.currency in z_ccy:
                    raw_scores[p] = float(spec.phi) * z_ccy[spec.currency]
            for cp in cross_pairs:
                b_ccy, q_ccy = cp[:3], cp[3:]
                if b_ccy in z_ccy and q_ccy in z_ccy:
                    raw_scores[cp] = 0.5 * (z_ccy[b_ccy] - z_ccy[q_ccy])

            # Apply 160 bps financing veto on carry-dominated pairs (|M_pair| < 0.50)
            for p, sc in list(raw_scores.items()):
                b_ccy, q_ccy = p[:3], p[3:]
                rb = rate_lookup.get(b_ccy, {}).get(d, 0.0)
                rq = rate_lookup.get(q_ccy, {}).get(d, 0.0)
                rate_diff = abs(rb - rq)

                p_close = pair_close_hist[p]
                p_rets = pair_ret_hist[p]
                if len(p_close) > mom_window and len(p_rets) >= vol_window_slow:
                    sig60 = max(
                        float(np.std(p_rets[-vol_window_slow:], ddof=1)) * sqrt_252,
                        cfg.VOL_FLOOR_ANNUAL,
                    )
                    m_pair = math.log(p_close[-1] / p_close[-1 - mom_window]) / sig60
                else:
                    m_pair = 0.0

                if abs(m_pair) < 0.50 and rate_diff < eff_min_rate_diff:
                    raw_scores[p] = 0.0

            active_pairs = [p for p, sc in raw_scores.items() if abs(sc) > 0.25]
            if active_pairs:
                n_act = float(len(active_pairs))
                raw_w: dict[str, float] = {}
                for p in active_pairs:
                    v20 = max(pair_vol20_hist[p][-1], cfg.VOL_FLOOR_ANNUAL)
                    conv = max(-1.0, min(1.0, raw_scores[p] / 1.5))
                    raw_w[p] = conv * (eff_target_vol / math.sqrt(n_act)) / v20

                gross = sum(abs(v) for v in raw_w.values())
                cap_scale = min(1.0, max_gross_weight / gross) if gross > max_gross_weight else 1.0
                for p, w_val in raw_w.items():
                    new_w[p] = max(-max_pair_weight, min(max_pair_weight, w_val * cap_scale))

        # Apply weekly rebalance cadence when enabled: update unscaled base weights on
        # weekly close, and hold weights constant Mon-Thu unless AMBER/RED protection triggers.
        is_rebalance_day = (not weekly_rebalance) or is_us_weekly_close(d) or (not has_initialized_weekly)
        if is_rebalance_day:
            base_weekly_weights = dict(new_w)
            if any(abs(v) > 1e-12 for v in new_w.values()):
                has_initialized_weekly = True

        if g_dec.state == "GREEN":
            if weekly_rebalance and not is_rebalance_day:
                final_w = dict(prev_weights)
            else:
                final_w = dict(base_weekly_weights)
        elif g_dec.state == "RED":
            final_w = {p: 0.0 for p in all_pairs}
        else:
            # AMBER: apply budget_scalar once against unscaled weekly base weights (no 0.5^k daily decay)
            final_w = {}
            for p in all_pairs:
                w_base = base_weekly_weights[p]
                w_prev = prev_weights[p]
                rb = rate_lookup.get(p[:3], {}).get(d, 0.0)
                rq = rate_lookup.get(p[3:], {}).get(d, 0.0)
                is_jpy_chf_carry = _is_funding_carry_position(p, w_base, rb, rq) or _is_funding_carry_position(
                    p, w_prev, rb, rq
                )
                if p in cross_pairs and is_jpy_chf_carry:
                    final_w[p] = 0.0
                elif pair_high_vol.get(p, False) and is_jpy_chf_carry:
                    final_w[p] = 0.0
                else:
                    scaled = w_base * g_dec.budget_scalar
                    if abs(w_prev) <= 1e-12:
                        final_w[p] = 0.0
                    elif (scaled * w_prev) <= 0.0:
                        final_w[p] = 0.0
                    else:
                        cap_abs = min(abs(scaled), abs(w_prev))
                        final_w[p] = math.copysign(cap_abs, w_prev)

        prev_weights = dict(final_w)
        weights_by_date[d] = final_w

    return weights_by_date, gate_decisions
