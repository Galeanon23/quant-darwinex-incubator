from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import Settings


class PlateauNeighbor(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    params: dict[str, Any] = {}
    sharpe: float
    relative_drop: float


class PlateauResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_sharpe: float
    worst_neighbor_sharpe: float
    mean_neighbor_sharpe: float
    max_relative_drop: float
    max_drop_ratio: float
    neighbors: tuple[PlateauNeighbor, ...]
    passed: bool


def run_parametric_plateau_check(
    base_sharpe: float,
    neighbor_sharpes: Sequence[float] | Mapping[str, float],
    max_drop_ratio: float = 0.25,
    *,
    neighbor_params: Mapping[str, dict[str, Any]] | None = None,
) -> PlateauResult:
    """Evaluates ±20% structural parameter robustness without parameter optimization."""
    if isinstance(neighbor_sharpes, Mapping):
        labeled = [(str(k), float(v)) for k, v in neighbor_sharpes.items() if math.isfinite(float(v))]
    else:
        labeled = [
            (f"neighbor_{idx + 1}", float(v))
            for idx, v in enumerate(neighbor_sharpes)
            if math.isfinite(float(v))
        ]

    if not labeled or not math.isfinite(base_sharpe):
        return PlateauResult(
            base_sharpe=float(base_sharpe) if math.isfinite(base_sharpe) else 0.0,
            worst_neighbor_sharpe=0.0,
            mean_neighbor_sharpe=0.0,
            max_relative_drop=1.0,
            max_drop_ratio=max_drop_ratio,
            neighbors=(),
            passed=False,
        )

    denom = max(float(base_sharpe), 1e-9)
    neighbors: list[PlateauNeighbor] = []
    vals: list[float] = []
    for label, sr in labeled:
        rel_drop = (float(base_sharpe) - sr) / denom if base_sharpe > 0.0 else 1.0
        vals.append(sr)
        neighbors.append(
            PlateauNeighbor(
                label=label,
                params=dict((neighbor_params or {}).get(label, {})),
                sharpe=sr,
                relative_drop=float(rel_drop),
            )
        )

    worst = float(min(vals))
    mean_sr = float(np.mean(np.asarray(vals, dtype=np.float64)))
    max_rel_drop = (float(base_sharpe) - worst) / denom if base_sharpe > 0.0 else 1.0
    passed = bool(
        (base_sharpe > 0.0)
        and (worst > 0.0)
        and (max_rel_drop < max_drop_ratio)
    )

    return PlateauResult(
        base_sharpe=float(base_sharpe),
        worst_neighbor_sharpe=worst,
        mean_neighbor_sharpe=mean_sr,
        max_relative_drop=float(max_rel_drop),
        max_drop_ratio=float(max_drop_ratio),
        neighbors=tuple(neighbors),
        passed=passed,
    )


def build_v3_plateau_variants(
    strategy_name: str,
    settings: Settings,
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Deterministic ±20% structural parameter neighbors for v3 ETF strategies.

    Returns tuples of (label, settings_overrides, eval_kwargs).
    """
    base_mom = list(settings.V3_MOMENTUM_WINDOWS)
    mom_minus = [max(5, int(round(w * 0.80))) for w in base_mom]
    mom_plus = [int(round(w * 1.20)) for w in base_mom]

    if strategy_name == "weekly_macro_momentum_1d":
        return [
            ("mom_-20pct", {"V3_MOMENTUM_WINDOWS": mom_minus}, {}),
            ("mom_+20pct", {"V3_MOMENTUM_WINDOWS": mom_plus}, {}),
            ("vol_-20pct", {}, {"v3_vol_window": 16}),
            ("vol_+20pct", {}, {"v3_vol_window": 24}),
        ]

    if strategy_name == "equity_long_mr_1d":
        rsi_base = float(settings.MR_ENTRY_RSI_LONG)
        sma_base = int(settings.V3_MR_EQUITY_TREND_SMA)
        return [
            ("rsi_-20pct", {"MR_ENTRY_RSI_LONG": round(rsi_base * 0.80, 2)}, {}),
            ("rsi_+20pct", {"MR_ENTRY_RSI_LONG": round(rsi_base * 1.20, 2)}, {}),
            ("sma_-20pct", {"V3_MR_EQUITY_TREND_SMA": max(20, int(round(sma_base * 0.80)))}, {}),
            ("sma_+20pct", {"V3_MR_EQUITY_TREND_SMA": int(round(sma_base * 1.20))}, {}),
        ]

    if strategy_name == "v3_macro_orthogonal_1d":
        w_core = float(settings.V3_CORE_WEIGHT)
        w_core_lo = max(0.10, min(0.90, round(w_core * 0.80, 2)))
        w_core_hi = max(0.10, min(0.90, round(w_core * 1.20, 2)))
        return [
            ("mom_-20pct", {"V3_MOMENTUM_WINDOWS": mom_minus}, {}),
            ("mom_+20pct", {"V3_MOMENTUM_WINDOWS": mom_plus}, {}),
            (
                "core_w_-20pct",
                {"V3_CORE_WEIGHT": w_core_lo, "V3_TACTICAL_WEIGHT": round(1.0 - w_core_lo, 2)},
                {},
            ),
            (
                "core_w_+20pct",
                {"V3_CORE_WEIGHT": w_core_hi, "V3_TACTICAL_WEIGHT": round(1.0 - w_core_hi, 2)},
                {},
            ),
        ]

    return []
