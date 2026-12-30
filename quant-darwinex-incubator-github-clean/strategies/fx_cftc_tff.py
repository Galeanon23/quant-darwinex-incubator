from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone

import numpy as np

from config.settings import CFTCMarketSpec, FX_CFTC_MARKET_MAP_DEFAULT, Settings
from core.models import CFTCTFFRecord, FXBidAskBar
from core.mt5_clock import fx_session_close_utc, fx_trading_day_ny17
from providers.cftc_tff import resample_cftc_weekly_fri

STRATEGY_ID = "fx_s1_cftc_tff"


def _compute_daily_vol_20d_by_date(
    bars_1d: Sequence[FXBidAskBar],
    *,
    vol_window: int = 20,
    vol_floor: float = 0.04,
) -> dict[date, float]:
    ordered = sorted(bars_1d, key=lambda b: b.ts_utc)
    if len(ordered) < 2:
        return {}
    dates = [fx_trading_day_ny17(b.ts_utc - timedelta(seconds=1)) for b in ordered]
    closes = np.array([b.mid_close for b in ordered], dtype=np.float64)
    log_rets = np.zeros(len(ordered), dtype=np.float64)
    log_rets[1:] = np.log(closes[1:] / closes[:-1])

    sqrt_252 = math.sqrt(252.0)
    out: dict[date, float] = {}
    for i in range(len(ordered)):
        if i < vol_window:
            continue
        sd = float(np.std(log_rets[i - vol_window + 1 : i + 1], ddof=1)) * sqrt_252
        out[dates[i]] = max(sd, vol_floor) if math.isfinite(sd) else vol_floor
    return out


def generate_fx_cftc_tff_weights(
    bars_1d_by_symbol: Mapping[str, Sequence[FXBidAskBar]],
    cftc_records: Sequence[CFTCTFFRecord],
    *,
    settings: Settings | None = None,
    market_map: Mapping[str, CFTCMarketSpec] | None = None,
    zscore_threshold: float | None = None,
    smooth_weeks: int = 4,
    innovation_weeks: int = 4,
    min_oi_weeks: int = 26,
    vol_window: int = 20,
    target_vol: float | None = None,
    max_pair_weight: float = 0.35,
) -> dict[date, dict[str, float]]:
    """Sleeve 1: Weekly CFTC TFF dealer inventory innovations projected onto G10 FX pairs.

    Strictly causal: on each session date t, uses only CFTC records whose
    available_ts_utc < fx_session_close_utc(t), collapses them to uniform weekly
    Fridays (W-FRI) via resample_cftc_weekly_fri before computing 52w OI mean,
    4-week smoothed net inventory, 4-week innovation, MT5 phi orientation,
    cross-sectional z-score with hysteresis, and inverse-vol 20d scaling.
    """
    cfg = settings or Settings()
    m_map = dict(market_map or cfg.FX_CFTC_MARKET_MAP or FX_CFTC_MARKET_MAP_DEFAULT)
    pairs = sorted(p for p in m_map.keys() if p in bars_1d_by_symbol)
    if not pairs or not cftc_records:
        return {}

    z_thresh = (
        float(zscore_threshold)
        if zscore_threshold is not None
        else float(cfg.FX_TFF_ZSCORE_THRESHOLD)
    )
    eff_target_vol = float(target_vol if target_vol is not None else cfg.FX_TARGET_UNDERLYING_VOL)

    all_dates: set[date] = set()
    vol_by_pair: dict[str, dict[date, float]] = {}
    for sym in pairs:
        vol_by_pair[sym] = _compute_daily_vol_20d_by_date(
            bars_1d_by_symbol[sym],
            vol_window=vol_window,
            vol_floor=cfg.VOL_FLOOR_ANNUAL,
        )
        for b in bars_1d_by_symbol[sym]:
            d = fx_trading_day_ny17(b.ts_utc - timedelta(seconds=1))
            if d.weekday() < 5:
                all_dates.add(d)

    ordered_dates = sorted(all_dates)
    if not ordered_dates:
        return {}

    recs_by_pair: dict[str, list[CFTCTFFRecord]] = {p: [] for p in pairs}
    code_to_pair = {m_map[p].code: p for p in pairs}
    for rec in cftc_records:
        sym = code_to_pair.get(rec.cftc_contract_market_code)
        if sym is not None:
            recs_by_pair[sym].append(rec)
    for p in pairs:
        recs_by_pair[p].sort(key=lambda r: (r.available_ts_utc, r.report_date))

    # Precompute weekly W-FRI table per pair once, then filter strictly by cutoff
    # (note: resample_cftc_weekly_fri is itself strictly causal per Friday row because
    # each Friday row only reads records with available_ts_utc < friday 22:00 UTC).
    weekly_by_pair: dict[str, list[dict[str, object]]] = {}
    for p in pairs:
        rows = resample_cftc_weekly_fri(recs_by_pair[p])
        f_stars: list[float] = []
        f_bars: list[float] = []
        enriched: list[dict[str, object]] = []
        for idx, row in enumerate(rows):
            oi_mean = float(row["oi_52w_mean"])
            dealer_net = float(row["dealer_net"])
            f_star = (100.0 * dealer_net / oi_mean) if oi_mean > 0.0 else 0.0
            f_stars.append(f_star)

            if idx + 1 >= smooth_weeks:
                f_bar = float(np.mean(f_stars[idx - smooth_weeks + 1 : idx + 1]))
            else:
                f_bar = float(np.mean(f_stars))
            f_bars.append(f_bar)

            ready = (idx + 1) >= max(min_oi_weeks, smooth_weeks + innovation_weeks)
            delta_f_bar = (
                f_bars[idx] - f_bars[idx - innovation_weeks]
                if ready and idx >= innovation_weeks
                else None
            )
            enriched.append(
                {
                    "friday_date": str(row["friday_date"]),
                    "available_ts_utc": row["available_ts_utc"],
                    "cutoff_utc": row["cutoff_utc"],
                    "delta_f_bar": delta_f_bar,
                }
            )
        weekly_by_pair[p] = enriched

    last_release_signature: tuple[str, ...] | None = None
    active_z: dict[str, float] = {p: 0.0 for p in pairs}
    current_weights: dict[str, float] = {p: 0.0 for p in pairs}
    last_known_vol: dict[str, float] = {p: 0.08 for p in pairs}
    weights_by_date: dict[date, dict[str, float]] = {}

    # Maintain incremental cursors so complexity is O(D + W)
    rec_cursor: dict[str, int] = {p: 0 for p in pairs}
    wk_cursor: dict[str, int] = {p: 0 for p in pairs}
    latest_wk_row: dict[str, dict[str, object] | None] = {p: None for p in pairs}
    latest_avail_ts: dict[str, datetime] = {
        p: datetime(1970, 1, 1, tzinfo=timezone.utc) for p in pairs
    }

    for d in ordered_dates:
        for p in pairs:
            if d in vol_by_pair[p]:
                last_known_vol[p] = vol_by_pair[p][d]

        session_close_utc = fx_session_close_utc(d)

        # Advance strictly causal record cursor (available_ts_utc < session_close_utc)
        for p in pairs:
            p_recs = recs_by_pair[p]
            while (
                rec_cursor[p] < len(p_recs)
                and p_recs[rec_cursor[p]].available_ts_utc < session_close_utc
            ):
                latest_avail_ts[p] = p_recs[rec_cursor[p]].available_ts_utc
                rec_cursor[p] += 1

            p_wks = weekly_by_pair[p]
            while wk_cursor[p] < len(p_wks):
                wk_row = p_wks[wk_cursor[p]]
                wk_avail = wk_row["available_ts_utc"]
                assert isinstance(wk_avail, datetime)
                if wk_avail < session_close_utc:
                    latest_wk_row[p] = wk_row
                    wk_cursor[p] += 1
                    continue
                break

        release_sig = tuple(
            f"{p}:{latest_avail_ts[p].isoformat()}" for p in pairs
        )
        if release_sig != last_release_signature:
            raw_signals: dict[str, float] = {}
            for p in pairs:
                row = latest_wk_row[p]
                if row is not None and row["delta_f_bar"] is not None:
                    phi = float(m_map[p].phi)
                    raw_signals[p] = phi * float(row["delta_f_bar"])

            if len(raw_signals) >= 4:
                vals = np.array([raw_signals[p] for p in pairs if p in raw_signals], dtype=np.float64)
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1))

                if std_v > 1e-12:
                    for p in pairs:
                        if p not in raw_signals:
                            active_z[p] = 0.0
                            continue
                        z_p = max(-3.0, min(3.0, (raw_signals[p] - mean_v) / std_v))
                        prev_z = active_z[p]
                        if abs(prev_z) <= 1e-12:
                            if abs(z_p) >= z_thresh:
                                active_z[p] = z_p
                        else:
                            sign_flipped = (z_p * prev_z) < 0.0
                            if sign_flipped:
                                active_z[p] = z_p if abs(z_p) >= z_thresh else 0.0
                            elif abs(z_p) >= z_thresh:
                                active_z[p] = z_p

                    active_pairs = [p for p in pairs if abs(active_z[p]) > 1e-12]
                    new_w = {p: 0.0 for p in pairs}
                    if active_pairs:
                        n_act = float(len(active_pairs))
                        inv_vols = {
                            p: 1.0 / max(last_known_vol[p], cfg.VOL_FLOOR_ANNUAL)
                            for p in active_pairs
                        }
                        # Scale conviction smoothly in [-1, +1] and allocate inverse-vol budget
                        raw_w: dict[str, float] = {}
                        for p in active_pairs:
                            conv = max(-1.0, min(1.0, active_z[p] / 1.5))
                            raw_w[p] = conv * (eff_target_vol / math.sqrt(n_act)) * inv_vols[p]
                        gross = sum(abs(v) for v in raw_w.values())
                        cap_scale = min(1.0, 1.0 / gross) if gross > 1.0 else 1.0
                        for p, w_val in raw_w.items():
                            new_w[p] = max(-max_pair_weight, min(max_pair_weight, w_val * cap_scale))
                    current_weights = new_w
            last_release_signature = release_sig

        weights_by_date[d] = dict(current_weights)

    return weights_by_date
