from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew


def _clean_array(daily_returns: Sequence[float]) -> np.ndarray:
    arr = np.asarray(daily_returns, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    return arr[np.isfinite(arr)]


def compute_excess_returns(
    daily_returns: Sequence[float],
    risk_free_returns: Sequence[float] | None = None,
) -> np.ndarray:
    if risk_free_returns is None:
        return _clean_array(daily_returns)
    if len(daily_returns) != len(risk_free_returns):
        raise ValueError("daily_returns and risk_free_returns must have equal length.")
    r_arr = np.asarray(daily_returns, dtype=np.float64)
    rf_arr = np.asarray(risk_free_returns, dtype=np.float64)
    mask = np.isfinite(r_arr) & np.isfinite(rf_arr)
    if not np.any(mask):
        return np.empty(0, dtype=np.float64)
    return r_arr[mask] - rf_arr[mask]


def total_return(daily_returns: Sequence[float]) -> float:
    arr = _clean_array(daily_returns)
    if arr.size == 0:
        return 0.0
    growth = float(np.prod(1.0 + arr))
    return growth - 1.0


def annualized_return(
    daily_returns: Sequence[float],
    periods_per_year: int = 252,
) -> float:
    arr = _clean_array(daily_returns)
    if arr.size == 0:
        return 0.0
    growth = float(np.prod(1.0 + arr))
    if growth <= 0.0:
        return -1.0
    years = float(arr.size) / float(periods_per_year)
    if years <= 0.0:
        return 0.0
    return float(growth ** (1.0 / years) - 1.0)


def annualized_vol(
    daily_returns: Sequence[float],
    periods_per_year: int = 252,
) -> float:
    arr = _clean_array(daily_returns)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * math.sqrt(float(periods_per_year)))


def sharpe_ratio(
    daily_returns: Sequence[float],
    risk_free_returns: Sequence[float] | None = None,
    periods_per_year: int = 252,
) -> float:
    excess = compute_excess_returns(daily_returns, risk_free_returns)
    if excess.size < 2:
        return 0.0
    std = float(np.std(excess, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float((float(np.mean(excess)) / std) * math.sqrt(float(periods_per_year)))


def sortino_ratio(
    daily_returns: Sequence[float],
    risk_free_returns: Sequence[float] | None = None,
    periods_per_year: int = 252,
) -> float:
    excess = compute_excess_returns(daily_returns, risk_free_returns)
    if excess.size < 2:
        return 0.0
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)))
    mean_ret = float(np.mean(excess))
    if downside_dev <= 1e-12:
        return 10.0 if mean_ret > 0.0 else 0.0
    return float((mean_ret / downside_dev) * math.sqrt(float(periods_per_year)))


def max_drawdown(daily_returns: Sequence[float]) -> float:
    arr = _clean_array(daily_returns)
    if arr.size == 0:
        return 0.0
    wealth = np.concatenate((np.array([1.0], dtype=np.float64), np.cumprod(1.0 + arr)))
    wealth = np.maximum(wealth, 0.0)
    peaks = np.maximum.accumulate(wealth)
    drawdowns = np.where(peaks > 0.0, (peaks - wealth) / peaks, 0.0)
    return float(np.clip(np.max(drawdowns), 0.0, 1.0))


def recovery_factor(daily_returns: Sequence[float]) -> float:
    tot = total_return(daily_returns)
    mdd = max_drawdown(daily_returns)
    if tot <= 0.0 or mdd <= 1e-12:
        return 0.0
    return float(tot / mdd)


def return_over_maxdd(daily_returns: Sequence[float]) -> float:
    return recovery_factor(daily_returns)


def calmar_ratio(
    daily_returns: Sequence[float],
    periods_per_year: int = 252,
) -> float:
    cagr = annualized_return(daily_returns, periods_per_year=periods_per_year)
    mdd = max_drawdown(daily_returns)
    if cagr <= 0.0 or mdd <= 1e-12:
        return 0.0
    return float(cagr / mdd)


def positive_calendar_years_ratio(
    daily_returns: Sequence[float],
    timestamps: Sequence[str],
) -> float:
    if len(daily_returns) != len(timestamps) or not daily_returns:
        return 0.0
    by_year: dict[str, list[float]] = defaultdict(list)
    for ret, ts in zip(daily_returns, timestamps):
        val = float(ret)
        if math.isfinite(val):
            by_year[str(ts)[:4]].append(val)
    if not by_year:
        return 0.0
    positive_years = 0
    for year_rets in by_year.values():
        yr_total = float(np.prod(1.0 + np.asarray(year_rets, dtype=np.float64)) - 1.0)
        if yr_total > 0.0:
            positive_years += 1
    return float(positive_years) / float(len(by_year))


def lag1_autocorrelation(daily_returns: Sequence[float]) -> float:
    arr = _clean_array(daily_returns)
    if arr.size < 3:
        return 0.0
    x = arr[:-1]
    y = arr[1:]
    if float(np.std(x, ddof=1)) <= 1e-12 or float(np.std(y, ddof=1)) <= 1e-12:
        return 0.0
    rho = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(rho):
        return 0.0
    return float(max(-0.90, min(0.90, rho)))


def skewness(daily_returns: Sequence[float]) -> float:
    arr = _clean_array(daily_returns)
    if arr.size < 3 or float(np.std(arr, ddof=1)) <= 1e-12:
        return 0.0
    val = float(scipy_skew(arr, bias=False))
    return val if math.isfinite(val) else 0.0


def excess_kurtosis(daily_returns: Sequence[float]) -> float:
    arr = _clean_array(daily_returns)
    if arr.size < 4 or float(np.std(arr, ddof=1)) <= 1e-12:
        return 0.0
    val = float(scipy_kurtosis(arr, fisher=True, bias=False))
    return val if math.isfinite(val) else 0.0
