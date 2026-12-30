from __future__ import annotations

from validation.cusum import (
    CUSUMPoint,
    CUSUMResult,
    CUSUMStatus,
    compute_cusum_monitor,
    compute_monthly_cusum_monitor,
)
from validation.darwinia import DarwinIASilverResult, simulate_darwinia_silver
from validation.dsr import (
    DSRResult,
    compute_deflated_sharpe_ratio,
    compute_probabilistic_sharpe_ratio,
)
from validation.gatekeeper import (
    CalibratedAudit,
    GateEvaluation,
    Gatekeeper,
    RealisticETFAudit,
    ValidationReport,
)
from validation.metrics import (
    annualized_return,
    annualized_vol,
    calmar_ratio,
    compute_excess_returns,
    excess_kurtosis,
    lag1_autocorrelation,
    max_drawdown,
    positive_calendar_years_ratio,
    recovery_factor,
    return_over_maxdd,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    total_return,
)
from validation.monte_carlo import MonteCarloResult, PercentileTriple, run_block_bootstrap
from validation.plateau import (
    PlateauNeighbor,
    PlateauResult,
    build_v3_plateau_variants,
    run_parametric_plateau_check,
)
from validation.walk_forward import (
    WalkForwardFoldResult,
    WalkForwardResult,
    WalkForwardSplit,
    build_walk_forward_splits,
    run_walk_forward,
)

__all__ = [
    "CUSUMPoint",
    "CUSUMResult",
    "CUSUMStatus",
    "CalibratedAudit",
    "DSRResult",
    "DarwinIASilverResult",
    "GateEvaluation",
    "Gatekeeper",
    "MonteCarloResult",
    "PercentileTriple",
    "PlateauNeighbor",
    "PlateauResult",
    "RealisticETFAudit",
    "ValidationReport",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "WalkForwardSplit",
    "annualized_return",
    "annualized_vol",
    "build_v3_plateau_variants",
    "build_walk_forward_splits",
    "calmar_ratio",
    "compute_cusum_monitor",
    "compute_deflated_sharpe_ratio",
    "compute_excess_returns",
    "compute_monthly_cusum_monitor",
    "compute_probabilistic_sharpe_ratio",
    "excess_kurtosis",
    "lag1_autocorrelation",
    "max_drawdown",
    "positive_calendar_years_ratio",
    "recovery_factor",
    "return_over_maxdd",
    "run_block_bootstrap",
    "run_parametric_plateau_check",
    "run_walk_forward",
    "sharpe_ratio",
    "simulate_darwinia_silver",
    "skewness",
    "sortino_ratio",
    "total_return",
]
