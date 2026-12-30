from __future__ import annotations

import calendar
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import CFTCMarketSpec, FX_CFTC_MARKET_MAP_DEFAULT, Settings
from core.fx_cost_model import DarwinexFXCostModel
from core.models import FXBidAskBar, FXEquityIndexBar, FXShortRatePoint, ensure_utc
from core.mt5_clock import LONDON_TZ, NY_TZ, london_fix_to_utc

STRATEGY_ID = "fx_s2_eom_fix"


class FXIntradayTradeSignal(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy_id: str = STRATEGY_ID
    symbol: str
    month_end_date: date
    entry_ts_utc: datetime
    exit_ts_utc: datetime
    direction: int
    target_weight: float
    extra_slippage_bps: float = 0.0
    triple_swap_shielded: bool = False
    delta_r_eq_loc: float = 0.0
    r_pre_fix: float = 0.0
    atr_1h_20: float = 0.0
    reason: str = ""


def _month_end_business_date(year: int, month: int) -> date:
    """Deterministic calendar month-end weekday (skipping Dec 25/26 and Jan 1)."""
    last_dom = calendar.monthrange(year, month)[1]
    d = date(year, month, last_dom)
    while d.weekday() >= 5 or (d.month == 12 and d.day in (25, 26)):
        d -= timedelta(days=1)
    return d


def _next_business_date(d: date) -> date:
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5 or (nxt.month == 1 and nxt.day == 1) or (nxt.month == 12 and nxt.day == 25):
        nxt += timedelta(days=1)
    return nxt


def _compute_log_eom_eq_diff(
    indices_by_ccy: Mapping[str, Sequence[FXEquityIndexBar]],
    month_end_date: date,
) -> dict[str, float]:
    """Causal log-return differential ln(P_i[T-1]/P_i[T_prev]) - ln(P_US[T-1]/P_US[T_prev])."""
    cutoff_iso = month_end_date.isoformat()
    month_start_iso = date(month_end_date.year, month_end_date.month, 1).isoformat()

    log_rets: dict[str, float] = {}
    for ccy, bars in indices_by_ccy.items():
        eligible = sorted(
            (b for b in bars if b.obs_date < cutoff_iso),
            key=lambda b: b.obs_date,
        )
        if len(eligible) < 2:
            continue
        t_minus_1 = eligible[-1]
        prior_month = [b for b in eligible if b.obs_date < month_start_iso]
        ref = prior_month[-1] if prior_month else eligible[0]
        if ref.obs_date == t_minus_1.obs_date or ref.adj_close <= 0.0 or t_minus_1.adj_close <= 0.0:
            continue
        log_rets[ccy.upper()] = math.log(t_minus_1.adj_close / ref.adj_close)

    if "USD" not in log_rets:
        return {}
    r_us = log_rets["USD"]
    return {
        ccy: float(r_ccy - r_us)
        for ccy, r_ccy in log_rets.items()
        if ccy != "USD"
    }


def _lookup_rate_causal(
    rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
    ccy: str,
    as_of: date,
) -> float:
    pts = rates_by_ccy.get(ccy.upper(), ())
    iso = as_of.isoformat()
    best: float = 0.0
    for pt in pts:
        if pt.available_date <= iso:
            best = pt.rate_decimal
        else:
            break
    return best


def _compute_atr_1h_at(
    ordered_bars: Sequence[FXBidAskBar],
    bar_idx: int,
    window: int = 20,
) -> float | None:
    if bar_idx < window:
        return None
    trs: list[float] = []
    for i in range(bar_idx - window + 1, bar_idx + 1):
        curr = ordered_bars[i]
        prev_c = ordered_bars[i - 1].mid_close if i > 0 else curr.mid_open
        tr = max(
            curr.mid_high - curr.mid_low,
            abs(curr.mid_high - prev_c),
            abs(curr.mid_low - prev_c),
        )
        trs.append(tr)
    return float(np.mean(trs)) if trs else None


def generate_fx_eom_london_fix_signals(
    bars_1h_by_symbol: Mapping[str, Sequence[FXBidAskBar]],
    indices_by_ccy: Mapping[str, Sequence[FXEquityIndexBar]],
    rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
    *,
    settings: Settings | None = None,
    market_map: Mapping[str, CFTCMarketSpec] | None = None,
    min_eq_diff: float | None = None,
    prefix_atr_mult: float | None = None,
    entry_hour_london: int = 16,
    wmr_extra_slippage_bps: float | None = None,
    usdjpy_zscore_threshold: float = 2.0,
    base_weight: float = 0.25,
) -> list[FXIntradayTradeSignal]:
    """Sleeve 2: End-of-Month post-16:00 London Fix reversal strategy (1h Bid/Ask).

    Follows the 5 microstructure rules:
    1) Local-currency T-1 equity differential |Delta_r_EQ_loc| >= 2.0% (USDJPY additionally
       requires causal |z_Nikkei_SPX| > 2.0).
    2) Pre-fix 15:00-16:00 Europe/London 1h bar confirms sign(-phi * Delta_r_EQ_loc) and
       magnitude |r_pre| >= 0.50 * ATR_1h_20.
    3) Reversal entry (-sign(r_pre)) at 16:00 Europe/London open (+1.0 bps WMR slippage,
       or configurable entry_hour_london=17 for sensitivity audit).
    4) Canonical exit at 12:00 Europe/London open on next business day T+1.
    5) Triple-swap shield: if T is the pair's triple-swap day and swap < 0 under
       DarwinexFXCostModel, force exit at 16:00 America/New_York open on day T.
    """
    cfg = settings or Settings()
    m_map = dict(market_map or cfg.FX_CFTC_MARKET_MAP or FX_CFTC_MARKET_MAP_DEFAULT)
    cost_model = DarwinexFXCostModel(
        commission_bps_rt=cfg.FX_DARWINEX_COMMISSION_BPS_RT,
        darwinex_min_cent=cfg.FX_DARWINEX_MIN_CENT,
    )

    eq_thresh = float(min_eq_diff if min_eq_diff is not None else cfg.FX_EOM_MIN_EQ_DIFF)
    atr_mult = float(
        prefix_atr_mult if prefix_atr_mult is not None else cfg.FX_EOM_PREFIX_ATR_MULT
    )
    extra_bps = (
        float(
            wmr_extra_slippage_bps
            if wmr_extra_slippage_bps is not None
            else cfg.FX_EOM_WMR_EXTRA_SLIPPAGE_BPS
        )
        if entry_hour_london == 16
        else 0.0
    )

    pairs = sorted(p for p in m_map.keys() if p in bars_1h_by_symbol)
    if not pairs or not indices_by_ccy:
        return []

    ordered_by_pair: dict[str, list[FXBidAskBar]] = {}
    ts_idx_by_pair: dict[str, dict[datetime, int]] = {}
    months_present: set[tuple[int, int]] = set()

    for sym in pairs:
        seq = sorted(bars_1h_by_symbol[sym], key=lambda b: b.ts_utc)
        ordered_by_pair[sym] = seq
        ts_idx_by_pair[sym] = {b.ts_utc: i for i, b in enumerate(seq)}
        for b in seq:
            months_present.add((b.ts_utc.year, b.ts_utc.month))

    # Build causal prior history of Nikkei-SPX monthly differentials starting from equity data
    eq_months: set[tuple[int, int]] = set()
    for bars in indices_by_ccy.values():
        for b in bars:
            eq_months.add((int(b.obs_date[:4]), int(b.obs_date[5:7])))

    all_months = sorted(eq_months | months_present)
    jpy_diff_history: list[float] = []
    signals: list[FXIntradayTradeSignal] = []

    for yr, mo in all_months:
        t_eom = _month_end_business_date(yr, mo)
        diffs = _compute_log_eom_eq_diff(indices_by_ccy, t_eom)

        jpy_z: float | None = None
        if "JPY" in diffs:
            if len(jpy_diff_history) >= 6:
                hist_arr = np.asarray(jpy_diff_history[-24:], dtype=np.float64)
                sd = float(np.std(hist_arr, ddof=1))
                if sd > 1e-12:
                    jpy_z = (diffs["JPY"] - float(np.mean(hist_arr))) / sd
            jpy_diff_history.append(diffs["JPY"])

        if (yr, mo) not in months_present or not diffs:
            continue

        fix_utc = london_fix_to_utc(t_eom)
        prefix_bar_ts = fix_utc - timedelta(hours=1)
        entry_ts = fix_utc + timedelta(hours=(entry_hour_london - 16))
        t_next = _next_business_date(t_eom)
        canonical_exit_ts = datetime(
            t_next.year, t_next.month, t_next.day, 12, 0, 0, tzinfo=LONDON_TZ
        ).astimezone(timezone.utc)
        ny16_exit_ts = datetime(
            t_eom.year, t_eom.month, t_eom.day, 16, 0, 0, tzinfo=NY_TZ
        ).astimezone(timezone.utc)

        for sym in pairs:
            spec = m_map[sym]
            ccy = spec.currency
            if ccy not in diffs:
                continue

            delta_eq = diffs[ccy]
            if abs(delta_eq) < eq_thresh:
                continue

            if sym == "USDJPY":
                if jpy_z is None or abs(jpy_z) <= usdjpy_zscore_threshold:
                    continue

            idx_map = ts_idx_by_pair[sym]
            seq = ordered_by_pair[sym]
            pre_idx = idx_map.get(prefix_bar_ts)
            if pre_idx is None:
                continue

            atr_20 = _compute_atr_1h_at(seq, pre_idx, window=20)
            if atr_20 is None or atr_20 <= 0.0:
                continue

            pre_bar = seq[pre_idx]
            r_pre = pre_bar.mid_close - pre_bar.mid_open
            expected_pre_sign = -float(spec.phi) * delta_eq
            if (r_pre * expected_pre_sign) <= 0.0:
                continue
            if abs(r_pre) < (atr_mult * atr_20):
                continue

            if entry_ts not in idx_map:
                continue

            direction = -1 if r_pre > 0.0 else 1
            base_ccy, quote_ccy = sym[:3], sym[3:]
            r_base = _lookup_rate_causal(rates_by_ccy, base_ccy, t_eom)
            r_quote = _lookup_rate_causal(rates_by_ccy, quote_ccy, t_eom)

            is_triple_day = cost_model.swap_multiplier(sym, t_eom) == 3
            shielded = False
            exit_ts = canonical_exit_ts
            if is_triple_day:
                daily_swap = cost_model.compute_daily_swap_usd(
                    sym,
                    direction,
                    1.0,
                    pre_bar.mid_close,
                    r_base,
                    r_quote,
                    t_eom,
                    darwinex_min_cent=False,
                )
                if daily_swap < 0.0 and ny16_exit_ts > entry_ts:
                    exit_ts = ny16_exit_ts
                    shielded = True

            # Ensure exit bar exists on or shortly after exit_ts
            if exit_ts not in idx_map:
                later = [
                    b.ts_utc for b in seq[idx_map[entry_ts] + 1 :] if b.ts_utc >= exit_ts
                ]
                if not later:
                    continue
                exit_ts = later[0]

            signals.append(
                FXIntradayTradeSignal(
                    strategy_id=STRATEGY_ID,
                    symbol=sym,
                    month_end_date=t_eom,
                    entry_ts_utc=ensure_utc(entry_ts),
                    exit_ts_utc=ensure_utc(exit_ts),
                    direction=direction,
                    target_weight=float(direction) * base_weight,
                    extra_slippage_bps=extra_bps,
                    triple_swap_shielded=shielded,
                    delta_r_eq_loc=delta_eq,
                    r_pre_fix=r_pre,
                    atr_1h_20=atr_20,
                    reason=(
                        "eom_postfix_shielded_ny16"
                        if shielded
                        else f"eom_postfix_lon{entry_hour_london}"
                    ),
                )
            )

    signals.sort(key=lambda s: (s.entry_ts_utc, s.symbol))
    return signals
