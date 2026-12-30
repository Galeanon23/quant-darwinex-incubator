from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class PercentileTriple(BaseModel):
    model_config = ConfigDict(frozen=True)

    p05: float
    p50: float
    p95: float


class MonteCarloResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    block_size: int
    n_sims: int
    seed: int
    observations: int
    total_return: PercentileTriple
    cagr: PercentileTriple
    sharpe: PercentileTriple
    max_drawdown: PercentileTriple
    p05_sharpe: float = 0.0
    prob_positive_return: float
    prob_dd_exceeds_20pct: float = 0.0
    prob_dd_exceeds_25pct: float
    max_p95_drawdown_limit: float
    excess_return_used: bool = False
    passed_p05_return: bool
    passed_p95_drawdown: bool
    passed: bool


def _triple(values: np.ndarray) -> PercentileTriple:
    q05, q50, q95 = np.percentile(values, [5.0, 50.0, 95.0])
    return PercentileTriple(p05=float(q05), p50=float(q50), p95=float(q95))


def run_block_bootstrap(
    daily_returns: Sequence[float],
    block_size: int = 5,
    n_sims: int = 2000,
    seed: int = 42,
    *,
    max_p95_drawdown: float = 0.25,
    risk_free_returns: Sequence[float] | None = None,
) -> MonteCarloResult:
    if risk_free_returns is not None and len(risk_free_returns) != len(daily_returns):
        raise ValueError("risk_free_returns must have same length as daily_returns.")

    raw_r = np.asarray(daily_returns, dtype=np.float64)
    if risk_free_returns is not None:
        raw_rf = np.asarray(risk_free_returns, dtype=np.float64)
        mask = np.isfinite(raw_r) & np.isfinite(raw_rf)
        arr = raw_r[mask]
        rf_arr: np.ndarray | None = raw_rf[mask]
        excess_used = True
    else:
        arr = raw_r[np.isfinite(raw_r)]
        rf_arr = None
        excess_used = False

    t_obs = int(arr.size)

    if t_obs < 2 or n_sims < 1:
        zero = PercentileTriple(p05=0.0, p50=0.0, p95=0.0)
        return MonteCarloResult(
            block_size=block_size,
            n_sims=n_sims,
            seed=seed,
            observations=t_obs,
            total_return=zero,
            cagr=zero,
            sharpe=zero,
            max_drawdown=zero,
            p05_sharpe=0.0,
            prob_positive_return=0.0,
            prob_dd_exceeds_20pct=0.0,
            prob_dd_exceeds_25pct=0.0,
            max_p95_drawdown_limit=max_p95_drawdown,
            excess_return_used=excess_used,
            passed_p05_return=False,
            passed_p95_drawdown=False,
            passed=False,
        )

    eff_block = min(max(1, int(block_size)), t_obs)
    max_start = t_obs - eff_block
    n_blocks = int(math.ceil(float(t_obs) / float(eff_block)))

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=(n_sims, n_blocks))
    offsets = np.arange(eff_block, dtype=np.int64)[None, None, :]
    indices = (starts[:, :, None] + offsets).reshape(n_sims, n_blocks * eff_block)[:, :t_obs]
    sim_rets = arr[indices]

    wealth = np.cumprod(1.0 + sim_rets, axis=1)
    wealth = np.maximum(wealth, 0.0)
    final_wealth = wealth[:, -1]
    sim_total_ret = final_wealth - 1.0

    years = float(t_obs) / 252.0
    sim_cagr = np.where(final_wealth > 0.0, np.power(final_wealth, 1.0 / years) - 1.0, -1.0)

    if rf_arr is not None:
        sim_excess = sim_rets - rf_arr[indices]
    else:
        sim_excess = sim_rets

    sim_mean = np.mean(sim_excess, axis=1)
    sim_std = np.std(sim_excess, axis=1, ddof=1)
    sim_sharpe = np.where(sim_std > 1e-12, (sim_mean / sim_std) * math.sqrt(252.0), 0.0)

    wealth_full = np.concatenate((np.ones((n_sims, 1), dtype=np.float64), wealth), axis=1)
    peaks = np.maximum.accumulate(wealth_full, axis=1)
    drawdowns = np.where(peaks > 0.0, (peaks - wealth_full) / peaks, 0.0)
    sim_max_dd = np.clip(np.max(drawdowns, axis=1), 0.0, 1.0)

    tr_pct = _triple(sim_total_ret)
    cagr_pct = _triple(sim_cagr)
    sr_pct = _triple(sim_sharpe)
    dd_pct = _triple(sim_max_dd)

    prob_pos = float(np.mean(sim_total_ret > 0.0))
    prob_dd_20 = float(np.mean(sim_max_dd > 0.20))
    prob_dd_25 = float(np.mean(sim_max_dd > 0.25))

    passed_ret = bool(tr_pct.p05 > 0.0)
    passed_dd = bool(dd_pct.p95 <= max_p95_drawdown)

    return MonteCarloResult(
        block_size=eff_block,
        n_sims=n_sims,
        seed=seed,
        observations=t_obs,
        total_return=tr_pct,
        cagr=cagr_pct,
        sharpe=sr_pct,
        max_drawdown=dd_pct,
        p05_sharpe=sr_pct.p05,
        prob_positive_return=prob_pos,
        prob_dd_exceeds_20pct=prob_dd_20,
        prob_dd_exceeds_25pct=prob_dd_25,
        max_p95_drawdown_limit=max_p95_drawdown,
        excess_return_used=excess_used,
        passed_p05_return=passed_ret,
        passed_p95_drawdown=passed_dd,
        passed=bool(passed_ret and passed_dd),
    )
