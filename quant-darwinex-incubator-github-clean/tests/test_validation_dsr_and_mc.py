from __future__ import annotations

import math

import numpy as np

from validation.dsr import compute_deflated_sharpe_ratio
from validation.monte_carlo import run_block_bootstrap


def test_dsr_penalizes_multiple_testing_and_distinguishes_noise_from_edge() -> None:
    rng = np.random.default_rng(101)
    edge_returns = [float(x) for x in rng.normal(0.0012, 0.0075, size=504)]

    dsr_single = compute_deflated_sharpe_ratio(edge_returns, n_trials=1)
    dsr_many = compute_deflated_sharpe_ratio(edge_returns, n_trials=50)

    assert 0.0 <= dsr_many.dsr < dsr_single.dsr <= 1.0
    assert dsr_many.sr_star > dsr_single.sr_star
    assert dsr_single.passed is True
    assert dsr_single.dsr > 0.95

    raw_noise = rng.normal(0.0, 0.01, size=504)
    raw_noise = raw_noise - float(np.mean(raw_noise))
    noise_dsr = compute_deflated_sharpe_ratio([float(x) for x in raw_noise], n_trials=1)
    assert noise_dsr.dsr <= 0.95
    assert noise_dsr.passed is False


def test_block_bootstrap_determinism_and_percentile_ordering() -> None:
    rng = np.random.default_rng(202)
    returns = [float(x) for x in rng.normal(0.0008, 0.006, size=300)]

    mc_a = run_block_bootstrap(returns, block_size=5, n_sims=500, seed=42)
    mc_b = run_block_bootstrap(returns, block_size=5, n_sims=500, seed=42)

    assert mc_a == mc_b
    assert mc_a.block_size == 5
    assert mc_a.n_sims == 500
    assert mc_a.total_return.p05 <= mc_a.total_return.p50 <= mc_a.total_return.p95
    assert mc_a.cagr.p05 <= mc_a.cagr.p50 <= mc_a.cagr.p95
    assert mc_a.sharpe.p05 <= mc_a.sharpe.p50 <= mc_a.sharpe.p95
    assert 0.0 <= mc_a.max_drawdown.p05 <= mc_a.max_drawdown.p50 <= mc_a.max_drawdown.p95 <= 1.0
    assert 0.0 <= mc_a.prob_positive_return <= 1.0
    assert 0.0 <= mc_a.prob_dd_exceeds_25pct <= 1.0
    assert math.isfinite(mc_a.total_return.p50)
