from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from validation.metrics import (
    max_drawdown,
    recovery_factor,
    sharpe_ratio,
    total_return,
)


class DarwinIASilverResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    rating: float
    latest_rating: float = 0.0
    mean_rolling_rating: float = 0.0
    median_rolling_rating: float = 0.0
    pct_months_silver_eligible: float = 0.0
    score_5m_67pct: float = 0.0
    score_1m_22pct: float = 0.0
    score_dd6m_11pct: float = 0.0
    seniority_bonus: float = 0.0
    months_count: int = 0
    gold_eligible: bool = False
    gold_min_return_required: float = 0.20
    gold_recovery_factor: float = 0.0
    estimated_tier: Literal["SILVER_ELIGIBLE", "BELOW_SILVER"]
    return_risk_score: float
    consistency_score: float
    drawdown_control_score: float
    var_stability_score: float
    experience_score: float
    total_return: float
    min_rating: float
    passed: bool


def _clip_score(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


def _seniority_bonus(months_count: int) -> float:
    if months_count > 18:
        return 3.0
    if months_count >= 12:
        return 2.0
    if months_count >= 6:
        return 1.0
    return 0.0


def _gold_required_return(months_count: int) -> float:
    years_bucket = min(5, max(1, int(math.ceil(float(max(months_count, 1)) / 12.0))))
    schedule = {1: 0.20, 2: 0.25, 3: 0.30, 4: 0.35, 5: 0.40}
    return schedule[years_bucket]


def _group_calendar_months(
    daily_returns: Sequence[float],
    timestamps: Sequence[str] | None,
) -> list[tuple[str, np.ndarray, float]]:
    if timestamps is not None and len(timestamps) == len(daily_returns):
        grouped: OrderedDict[str, list[float]] = OrderedDict()
        for ret, ts in zip(daily_returns, timestamps):
            val = float(ret)
            if math.isfinite(val):
                ym = str(ts)[:7]
                grouped.setdefault(ym, []).append(val)
        out: list[tuple[str, np.ndarray, float]] = []
        for ym, vals in grouped.items():
            arr = np.asarray(vals, dtype=np.float64)
            m_ret = float(np.prod(1.0 + arr) - 1.0)
            out.append((ym, arr, m_ret))
        return out

    arr_all = np.asarray(daily_returns, dtype=np.float64)
    arr_all = arr_all[np.isfinite(arr_all)]
    out_chunks: list[tuple[str, np.ndarray, float]] = []
    chunk_idx = 0
    for start in range(0, arr_all.size, 21):
        chunk = arr_all[start : start + 21]
        if chunk.size == 0:
            continue
        if chunk.size < 10 and out_chunks:
            prev_key, prev_arr, _ = out_chunks[-1]
            merged = np.concatenate((prev_arr, chunk))
            out_chunks[-1] = (prev_key, merged, float(np.prod(1.0 + merged) - 1.0))
            continue
        chunk_idx += 1
        out_chunks.append((f"M{chunk_idx:03d}", chunk, float(np.prod(1.0 + chunk) - 1.0)))
    return out_chunks


def _score_6m_window(
    window_months: Sequence[tuple[str, np.ndarray, float]],
    total_months_elapsed: int,
) -> tuple[float, float, float, float, float]:
    r_1m = float(window_months[-1][2])
    if len(window_months) > 1:
        prior_rets = np.asarray([m[2] for m in window_months[:-1]], dtype=np.float64)
        r_5m = float(np.prod(1.0 + prior_rets) - 1.0)
    else:
        r_5m = r_1m

    window_daily = np.concatenate([m[1] for m in window_months])
    mdd_6m = max_drawdown(window_daily)

    score_5m = _clip_score(50.0 + (r_5m / 0.10) * 50.0)
    score_1m = _clip_score(50.0 + (r_1m / 0.025) * 50.0)
    score_dd = _clip_score((1.0 - (mdd_6m / 0.20)) * 100.0)
    bonus = _seniority_bonus(total_months_elapsed)

    raw_rating = 0.67 * score_5m + 0.22 * score_1m + 0.11 * score_dd + bonus
    return _clip_score(raw_rating), score_5m, score_1m, score_dd, bonus


def simulate_darwinia_silver(
    daily_returns: Sequence[float],
    timestamps: Sequence[str] | Sequence[float] | None = None,
    monthly_var_series: Sequence[float] | None = None,
    target_var_1m: float = 0.055,
    *,
    min_rating: float = 75.0,
) -> DarwinIASilverResult:
    """Transparent 6-month rolling model of DarwinIA SILVER and GOLD eligibility.

    Evaluates calendar-month windows using the official DarwinIA SILVER weighting:
    - 67% score on prior 5-month compounded return (r_5m).
    - 22% score on current calendar month return (r_1m).
    - 11% score on 6-month maximum drawdown control (maxdd_6m).
    - Seniority bonus: +1 (6-11m), +2 (12-18m), +3 (>18m), capped at [0, 100].
    Also computes auxiliary DarwinIA GOLD criteria (months > 8, Recovery Factor > 2.5,
    and cumulative return >= 20%/25%/30%/35%/40% across years 1..5).
    """
    resolved_ts: Sequence[str] | None = None
    resolved_vars: Sequence[float] = ()

    if timestamps is not None:
        if len(timestamps) > 0 and isinstance(timestamps[0], str):
            resolved_ts = timestamps  # type: ignore[assignment]
            resolved_vars = monthly_var_series or ()
        elif len(timestamps) > 0 and not isinstance(timestamps[0], str):
            resolved_ts = None
            resolved_vars = timestamps  # type: ignore[assignment]
        else:
            resolved_vars = monthly_var_series or ()
    else:
        resolved_vars = monthly_var_series or ()

    arr = np.asarray(daily_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_days = int(arr.size)

    if n_days < 2:
        return DarwinIASilverResult(
            rating=0.0,
            latest_rating=0.0,
            mean_rolling_rating=0.0,
            median_rolling_rating=0.0,
            pct_months_silver_eligible=0.0,
            score_5m_67pct=0.0,
            score_1m_22pct=0.0,
            score_dd6m_11pct=0.0,
            seniority_bonus=0.0,
            months_count=0,
            gold_eligible=False,
            gold_min_return_required=0.20,
            gold_recovery_factor=0.0,
            estimated_tier="BELOW_SILVER",
            return_risk_score=0.0,
            consistency_score=0.0,
            drawdown_control_score=0.0,
            var_stability_score=0.0,
            experience_score=0.0,
            total_return=0.0,
            min_rating=min_rating,
            passed=False,
        )

    tot_ret = total_return(arr)
    rec_factor = recovery_factor(arr)
    months = _group_calendar_months(daily_returns, resolved_ts)
    months_count = len(months)

    rolling_ratings: list[float] = []
    latest_components = (0.0, 0.0, 0.0, 0.0, 0.0)

    if months_count == 0:
        latest_components = (0.0, 0.0, 0.0, 0.0, 0.0)
    elif months_count < 6:
        latest_components = _score_6m_window(months, months_count)
        rolling_ratings.append(latest_components[0])
    else:
        for end_idx in range(5, months_count):
            win = months[end_idx - 5 : end_idx + 1]
            comps = _score_6m_window(win, end_idx + 1)
            rolling_ratings.append(comps[0])
            latest_components = comps

    latest_rating, score_5m, score_1m, score_dd6m, bonus = latest_components
    if rolling_ratings:
        r_arr = np.asarray(rolling_ratings, dtype=np.float64)
        mean_rating = float(np.mean(r_arr))
        median_rating = float(np.median(r_arr))
        pct_eligible = float(np.mean(r_arr >= min_rating))
    else:
        mean_rating = 0.0
        median_rating = 0.0
        pct_eligible = 0.0

    rating = mean_rating if len(rolling_ratings) > 1 else latest_rating
    passed = bool((rating >= min_rating) and (tot_ret > 0.0))
    tier: Literal["SILVER_ELIGIBLE", "BELOW_SILVER"] = (
        "SILVER_ELIGIBLE" if passed else "BELOW_SILVER"
    )

    gold_req = _gold_required_return(months_count)
    gold_eligible = bool(
        (months_count > 8) and (rec_factor > 2.5) and (tot_ret >= gold_req)
    )

    valid_vars = [
        float(v)
        for v in resolved_vars
        if v is not None and math.isfinite(float(v)) and float(v) > 0.0
    ]
    if valid_vars and target_var_1m > 0.0:
        rel_errs = [abs(v - target_var_1m) / target_var_1m for v in valid_vars]
        var_stability_score = _clip_score((1.0 - float(np.mean(rel_errs))) * 100.0)
    else:
        var_stability_score = 50.0

    m_rets = np.asarray([m[2] for m in months], dtype=np.float64)
    consistency_score = _clip_score(float(np.mean(m_rets > 0.0)) * 100.0) if m_rets.size > 0 else 0.0
    experience_score = _clip_score((float(months_count) / 18.0) * 100.0)
    sr_val = sharpe_ratio(arr)
    return_risk_score = _clip_score(0.75 * score_5m + 0.25 * _clip_score((sr_val / 2.0) * 100.0))

    return DarwinIASilverResult(
        rating=float(rating),
        latest_rating=float(latest_rating),
        mean_rolling_rating=float(mean_rating),
        median_rolling_rating=float(median_rating),
        pct_months_silver_eligible=float(pct_eligible),
        score_5m_67pct=float(score_5m),
        score_1m_22pct=float(score_1m),
        score_dd6m_11pct=float(score_dd6m),
        seniority_bonus=float(bonus),
        months_count=months_count,
        gold_eligible=gold_eligible,
        gold_min_return_required=float(gold_req),
        gold_recovery_factor=float(rec_factor),
        estimated_tier=tier,
        return_risk_score=float(return_risk_score),
        consistency_score=float(consistency_score),
        drawdown_control_score=float(score_dd6m),
        var_stability_score=float(var_stability_score),
        experience_score=float(experience_score),
        total_return=tot_ret,
        min_rating=min_rating,
        passed=passed,
    )
