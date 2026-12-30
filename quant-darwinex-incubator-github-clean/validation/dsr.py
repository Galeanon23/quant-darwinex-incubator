from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import norm

from validation.metrics import (
    compute_excess_returns,
    excess_kurtosis,
    lag1_autocorrelation,
    skewness,
)

EULER_MASCHERONI = 0.5772156649


class DSRResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    psr: float = 0.0
    dsr: float
    z_stat_psr: float = 0.0
    z_stat: float
    sr_obs: float
    sr_obs_annualized: float
    sr_star: float
    sr_star_annualized: float
    rho_ar1: float = 0.0
    n_trials: int
    observations: int
    gamma_3: float
    gamma_4: float
    min_dsr: float
    excess_return_used: bool = False
    passed: bool


def compute_deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int,
    sr_benchmark: float = 0.0,
    *,
    min_dsr: float = 0.95,
    trial_sr_std: float | None = None,
    risk_free_returns: Sequence[float] | None = None,
    use_ar1_correction: bool = True,
) -> DSRResult:
    excess_used = risk_free_returns is not None
    arr = compute_excess_returns(returns, risk_free_returns)
    t_obs = int(arr.size)
    trials = max(1, int(n_trials))
    sqrt_252 = math.sqrt(252.0)

    if t_obs < 3:
        return DSRResult(
            psr=0.0,
            dsr=0.0,
            z_stat_psr=0.0,
            z_stat=0.0,
            sr_obs=0.0,
            sr_obs_annualized=0.0,
            sr_star=sr_benchmark,
            sr_star_annualized=sr_benchmark * sqrt_252,
            rho_ar1=0.0,
            n_trials=trials,
            observations=t_obs,
            gamma_3=0.0,
            gamma_4=3.0,
            min_dsr=min_dsr,
            excess_return_used=excess_used,
            passed=False,
        )

    std_bar = float(np.std(arr, ddof=1))
    if std_bar <= 1e-12:
        return DSRResult(
            psr=0.0,
            dsr=0.0,
            z_stat_psr=0.0,
            z_stat=0.0,
            sr_obs=0.0,
            sr_obs_annualized=0.0,
            sr_star=sr_benchmark,
            sr_star_annualized=sr_benchmark * sqrt_252,
            rho_ar1=0.0,
            n_trials=trials,
            observations=t_obs,
            gamma_3=0.0,
            gamma_4=3.0,
            min_dsr=min_dsr,
            excess_return_used=excess_used,
            passed=False,
        )

    sr_obs = float(np.mean(arr)) / std_bar
    gamma_3 = skewness(arr)
    gamma_4 = excess_kurtosis(arr) + 3.0
    rho_ar1 = lag1_autocorrelation(arr) if use_ar1_correction else 0.0

    if trials <= 1:
        sr_star = float(sr_benchmark)
    else:
        null_sigma = 1.0 / math.sqrt(float(t_obs - 1))
        sigma_sr = (
            max(float(trial_sr_std), null_sigma)
            if trial_sr_std is not None and math.isfinite(trial_sr_std) and trial_sr_std > 0.0
            else null_sigma
        )
        p1 = 1.0 - (1.0 / float(trials))
        p2 = 1.0 - (1.0 / (float(trials) * math.e))
        expected_max_z = (
            (1.0 - EULER_MASCHERONI) * float(norm.ppf(p1))
            + EULER_MASCHERONI * float(norm.ppf(p2))
        )
        sr_star = float(sr_benchmark) + sigma_sr * expected_max_z

    ar1_mult = (1.0 + rho_ar1) / (1.0 - rho_ar1)
    var_factor = (
        ar1_mult
        - gamma_3 * sr_obs
        + ((gamma_4 - 1.0) / 4.0) * (sr_obs * sr_obs)
    )
    denom = math.sqrt(max(var_factor, 1e-9) / float(t_obs - 1))

    z_stat_psr = (sr_obs - float(sr_benchmark)) / denom
    psr_val = float(norm.cdf(z_stat_psr))

    z_stat = (sr_obs - sr_star) / denom
    dsr_val = float(norm.cdf(z_stat))

    return DSRResult(
        psr=psr_val,
        dsr=dsr_val,
        z_stat_psr=float(z_stat_psr),
        z_stat=float(z_stat),
        sr_obs=sr_obs,
        sr_obs_annualized=sr_obs * sqrt_252,
        sr_star=sr_star,
        sr_star_annualized=sr_star * sqrt_252,
        rho_ar1=rho_ar1,
        n_trials=trials,
        observations=t_obs,
        gamma_3=gamma_3,
        gamma_4=gamma_4,
        min_dsr=min_dsr,
        excess_return_used=excess_used,
        passed=bool(dsr_val > min_dsr),
    )


def compute_probabilistic_sharpe_ratio(
    returns: Sequence[float],
    sr_benchmark: float = 0.0,
    *,
    risk_free_returns: Sequence[float] | None = None,
    use_ar1_correction: bool = True,
) -> float:
    res = compute_deflated_sharpe_ratio(
        returns,
        n_trials=1,
        sr_benchmark=sr_benchmark,
        risk_free_returns=risk_free_returns,
        use_ar1_correction=use_ar1_correction,
    )
    return res.psr
