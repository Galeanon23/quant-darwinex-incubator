from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

MIN_DAILY_SIGMA_FLOOR = 0.04 / math.sqrt(252.0)
MIN_MONTHLY_SIGMA_FLOOR = 0.04 / math.sqrt(12.0)

CUSUMStatus = Literal["OK", "YELLOW_REDUCE_50", "RED_HALT"]


class CUSUMPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts_utc: str
    z_score: float
    s_neg: float
    s_pos: float
    triggered: bool
    s_yellow: float = 0.0
    yellow_triggered: bool = False
    period_return: float = 0.0


class CUSUMResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    k: float
    h: float
    ref_window: int
    points: tuple[CUSUMPoint, ...]
    max_s_neg: float
    last_s_neg: float
    trigger_count: int
    ever_triggered: bool
    active_alarm: bool
    passed: bool
    frequency: Literal["monthly", "daily"] = "monthly"
    winsor_sigma: float = 3.0
    k_yellow: float = 0.15
    h_yellow: float = 2.5
    max_s_yellow: float = 0.0
    last_s_yellow: float = 0.0
    red_triggers: int = 0
    yellow_triggers: int = 0
    active_status: CUSUMStatus = "OK"


def _compound_monthly_series(
    daily_returns: Sequence[float],
    timestamps: Sequence[str],
    risk_free_returns: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    grouped_r: OrderedDict[str, list[float]] = OrderedDict()
    grouped_rf: dict[str, list[float]] = {}
    last_ts_by_month: dict[str, str] = {}

    for idx, (ret, ts) in enumerate(zip(daily_returns, timestamps)):
        val = float(ret)
        if not math.isfinite(val):
            continue
        ym = str(ts)[:7]
        grouped_r.setdefault(ym, []).append(val)
        last_ts_by_month[ym] = str(ts)
        if risk_free_returns is not None:
            rf_val = float(risk_free_returns[idx])
            grouped_rf.setdefault(ym, []).append(rf_val if math.isfinite(rf_val) else 0.0)

    monthly: list[tuple[str, float]] = []
    for ym, rets in grouped_r.items():
        m_ret = float(np.prod(1.0 + np.asarray(rets, dtype=np.float64)) - 1.0)
        if risk_free_returns is not None and ym in grouped_rf:
            rf_m = float(np.prod(1.0 + np.asarray(grouped_rf[ym], dtype=np.float64)) - 1.0)
            m_ret -= rf_m
        monthly.append((last_ts_by_month[ym], m_ret))
    return monthly


def compute_monthly_cusum_monitor(
    daily_returns: Sequence[float],
    timestamps: Sequence[str],
    risk_free_returns: Sequence[float] | None = None,
    ref_mean_monthly: float | None = None,
    ref_std_monthly: float | None = None,
    k_red: float = 0.25,
    h_red: float = 3.5,
    k_yellow: float = 0.15,
    h_yellow: float = 2.5,
    winsor_sigma: float = 3.0,
    *,
    ref_window_months: int = 12,
    min_causal_months: int = 3,
) -> CUSUMResult:
    if len(daily_returns) != len(timestamps):
        raise ValueError("daily_returns and timestamps must have equal length.")
    if risk_free_returns is not None and len(risk_free_returns) != len(daily_returns):
        raise ValueError("risk_free_returns must have same length as daily_returns.")

    monthly = _compound_monthly_series(daily_returns, timestamps, risk_free_returns)
    if not monthly:
        return CUSUMResult(
            k=k_red,
            h=h_red,
            ref_window=ref_window_months,
            points=(),
            max_s_neg=0.0,
            last_s_neg=0.0,
            trigger_count=0,
            ever_triggered=False,
            active_alarm=False,
            passed=True,
            frequency="monthly",
            winsor_sigma=winsor_sigma,
            k_yellow=k_yellow,
            h_yellow=h_yellow,
            max_s_yellow=0.0,
            last_s_yellow=0.0,
            red_triggers=0,
            yellow_triggers=0,
            active_status="OK",
        )

    use_fixed_ref = (
        ref_mean_monthly is not None
        and ref_std_monthly is not None
        and math.isfinite(ref_mean_monthly)
        and math.isfinite(ref_std_monthly)
        and ref_std_monthly > 1e-8
    )

    m_vals = [val for _, val in monthly]
    points: list[CUSUMPoint] = []
    s_red = 0.0
    s_yellow = 0.0
    s_pos = 0.0
    max_s_red = 0.0
    max_s_yellow = 0.0
    red_triggers = 0
    yellow_triggers = 0

    for idx, (ts_iso, m_ret) in enumerate(monthly):
        if use_fixed_ref:
            assert ref_mean_monthly is not None and ref_std_monthly is not None
            mu_ref = float(ref_mean_monthly)
            sigma_ref = max(float(ref_std_monthly), MIN_MONTHLY_SIGMA_FLOOR)
            raw_z = (m_ret - mu_ref) / sigma_ref
        elif idx < min_causal_months:
            raw_z = 0.0
        else:
            prev_slice = np.asarray(
                m_vals[max(0, idx - ref_window_months) : idx],
                dtype=np.float64,
            )
            if prev_slice.size < 2:
                raw_z = 0.0
            else:
                mu_ref = float(np.mean(prev_slice))
                sigma_ref = max(float(np.std(prev_slice, ddof=1)), MIN_MONTHLY_SIGMA_FLOOR)
                raw_z = (m_ret - mu_ref) / sigma_ref

        z_m = max(-winsor_sigma, min(winsor_sigma, float(raw_z)))
        s_red = max(0.0, s_red - z_m - k_red)
        s_yellow = max(0.0, s_yellow - z_m - k_yellow)
        s_pos = max(0.0, s_pos + z_m - k_red)

        red_trig = bool(s_red >= h_red)
        yellow_trig = bool(s_yellow >= h_yellow)

        if s_red > max_s_red:
            max_s_red = s_red
        if s_yellow > max_s_yellow:
            max_s_yellow = s_yellow
        if red_trig:
            red_triggers += 1
        if yellow_trig:
            yellow_triggers += 1

        points.append(
            CUSUMPoint(
                ts_utc=ts_iso,
                z_score=z_m,
                s_neg=s_red,
                s_pos=s_pos,
                triggered=red_trig,
                s_yellow=s_yellow,
                yellow_triggered=yellow_trig,
                period_return=m_ret,
            )
        )

    last_red = points[-1].s_neg if points else 0.0
    last_yellow = points[-1].s_yellow if points else 0.0
    if last_red >= h_red:
        status: CUSUMStatus = "RED_HALT"
    elif last_yellow >= h_yellow:
        status = "YELLOW_REDUCE_50"
    else:
        status = "OK"

    return CUSUMResult(
        k=k_red,
        h=h_red,
        ref_window=ref_window_months,
        points=tuple(points),
        max_s_neg=float(max_s_red),
        last_s_neg=float(last_red),
        trigger_count=red_triggers,
        ever_triggered=bool(red_triggers > 0),
        active_alarm=bool(last_red >= h_red),
        passed=bool(red_triggers == 0),
        frequency="monthly",
        winsor_sigma=winsor_sigma,
        k_yellow=k_yellow,
        h_yellow=h_yellow,
        max_s_yellow=float(max_s_yellow),
        last_s_yellow=float(last_yellow),
        red_triggers=red_triggers,
        yellow_triggers=yellow_triggers,
        active_status=status,
    )


def _compute_daily_cusum_monitor(
    daily_returns: Sequence[float],
    timestamps: Sequence[str],
    k: float = 0.50,
    h: float = 5.0,
    ref_window: int = 63,
    *,
    ref_mean: float | None = None,
    ref_std: float | None = None,
    winsor_sigma: float | None = None,
) -> CUSUMResult:
    if len(daily_returns) != len(timestamps):
        raise ValueError("daily_returns and timestamps must have equal length.")

    n = len(daily_returns)
    if n == 0:
        return CUSUMResult(
            k=k,
            h=h,
            ref_window=ref_window,
            points=(),
            max_s_neg=0.0,
            last_s_neg=0.0,
            trigger_count=0,
            ever_triggered=False,
            active_alarm=False,
            passed=True,
            frequency="daily",
        )

    use_fixed_ref = (
        ref_mean is not None
        and ref_std is not None
        and math.isfinite(ref_mean)
        and math.isfinite(ref_std)
        and ref_std > 1e-8
    )
    min_causal_obs = min(20, max(5, ref_window))

    points: list[CUSUMPoint] = []
    s_neg = 0.0
    s_pos = 0.0
    max_s_neg = 0.0
    trigger_count = 0

    for idx in range(n):
        ret = float(daily_returns[idx])
        ts = str(timestamps[idx])
        if not math.isfinite(ret):
            points.append(
                CUSUMPoint(
                    ts_utc=ts,
                    z_score=0.0,
                    s_neg=s_neg,
                    s_pos=s_pos,
                    triggered=bool(s_neg >= h),
                    period_return=0.0,
                )
            )
            continue

        if use_fixed_ref:
            assert ref_mean is not None and ref_std is not None
            mu_ref = float(ref_mean)
            sigma_ref = max(float(ref_std), MIN_DAILY_SIGMA_FLOOR)
            z_score = (ret - mu_ref) / sigma_ref
        elif idx < min_causal_obs:
            z_score = 0.0
        else:
            prev_slice = np.asarray(
                daily_returns[max(0, idx - ref_window) : idx],
                dtype=np.float64,
            )
            prev_slice = prev_slice[np.isfinite(prev_slice)]
            if prev_slice.size < 2:
                z_score = 0.0
            else:
                mu_ref = float(np.mean(prev_slice))
                raw_sigma = float(np.std(prev_slice, ddof=1))
                sigma_ref = max(raw_sigma, MIN_DAILY_SIGMA_FLOOR)
                z_score = (ret - mu_ref) / sigma_ref

        if winsor_sigma is not None:
            z_score = max(-winsor_sigma, min(winsor_sigma, z_score))

        s_neg = max(0.0, s_neg - z_score - k)
        s_pos = max(0.0, s_pos + z_score - k)
        triggered = bool(s_neg >= h)
        if s_neg > max_s_neg:
            max_s_neg = s_neg
        if triggered:
            trigger_count += 1

        points.append(
            CUSUMPoint(
                ts_utc=ts,
                z_score=float(z_score),
                s_neg=float(s_neg),
                s_pos=float(s_pos),
                triggered=triggered,
                s_yellow=float(s_neg),
                yellow_triggered=triggered,
                period_return=ret,
            )
        )

    last_s_neg = points[-1].s_neg if points else 0.0
    active_alarm = bool(points[-1].triggered) if points else False
    status: CUSUMStatus = "RED_HALT" if active_alarm else "OK"

    return CUSUMResult(
        k=k,
        h=h,
        ref_window=ref_window,
        points=tuple(points),
        max_s_neg=float(max_s_neg),
        last_s_neg=float(last_s_neg),
        trigger_count=trigger_count,
        ever_triggered=bool(trigger_count > 0),
        active_alarm=active_alarm,
        passed=bool(trigger_count == 0),
        frequency="daily",
        winsor_sigma=winsor_sigma if winsor_sigma is not None else 0.0,
        max_s_yellow=float(max_s_neg),
        last_s_yellow=float(last_s_neg),
        red_triggers=trigger_count,
        yellow_triggers=trigger_count,
        active_status=status,
    )


def compute_cusum_monitor(
    daily_returns: Sequence[float],
    timestamps: Sequence[str],
    k: float = 0.25,
    h: float = 3.5,
    ref_window: int = 12,
    *,
    ref_mean: float | None = None,
    ref_std: float | None = None,
    frequency: Literal["monthly", "daily"] = "monthly",
    risk_free_returns: Sequence[float] | None = None,
    k_yellow: float = 0.15,
    h_yellow: float = 2.5,
    winsor_sigma: float = 3.0,
) -> CUSUMResult:
    if frequency == "daily":
        return _compute_daily_cusum_monitor(
            daily_returns,
            timestamps,
            k=k,
            h=h,
            ref_window=ref_window,
            ref_mean=ref_mean,
            ref_std=ref_std,
            winsor_sigma=None,
        )
    return compute_monthly_cusum_monitor(
        daily_returns,
        timestamps,
        risk_free_returns=risk_free_returns,
        ref_mean_monthly=ref_mean,
        ref_std_monthly=ref_std,
        k_red=k,
        h_red=h,
        k_yellow=k_yellow,
        h_yellow=h_yellow,
        winsor_sigma=winsor_sigma,
        ref_window_months=ref_window,
    )
