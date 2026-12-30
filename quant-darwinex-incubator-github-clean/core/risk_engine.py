from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from core.calendar import trading_date_ny
from core.models import ExecutionReport, PortfolioSnapshot, SimulationSummary


class RiskMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    vol_45d_annual: float | None = None
    var_45d_1m: float | None = None
    vol_scalar: float = 1.0
    observations: int = 0
    active_observations: int = 0
    is_warmup: bool = True


class DarwinexRiskEngine:
    def __init__(
        self,
        *,
        target_annual_vol: float = 0.115,
        target_monthly_var_95: float = 0.055,
        vol_window_days: int = 45,
        min_warmup_days: int = 15,
        vol_floor_annual: float = 0.04,
        max_gross_leverage: float = 1.50,
        pre_warmup_scalar: float = 0.50,
        active_days_only: bool = True,
        active_exposure_epsilon: float = 1e-4,
    ) -> None:
        self.target_annual_vol = target_annual_vol
        self.target_monthly_var_95 = target_monthly_var_95
        self.vol_window_days = vol_window_days
        self.min_warmup_days = min_warmup_days
        self.vol_floor_annual = vol_floor_annual
        self.max_gross_leverage = max_gross_leverage
        self.pre_warmup_scalar = min(max(pre_warmup_scalar, 0.0), 1.0)
        self.active_days_only = active_days_only
        self.active_exposure_epsilon = active_exposure_epsilon

    @classmethod
    def from_settings(cls, settings: Settings) -> DarwinexRiskEngine:
        return cls(
            target_annual_vol=settings.TARGET_ANNUAL_VOL,
            target_monthly_var_95=settings.TARGET_MONTHLY_VAR_95,
            vol_window_days=settings.DARWINEX_VOL_WINDOW_DAYS,
            vol_floor_annual=settings.VOL_FLOOR_ANNUAL,
            max_gross_leverage=settings.MAX_GROSS_LEVERAGE,
            active_days_only=settings.VOL_TARGET_ACTIVE_DAYS_ONLY,
            active_exposure_epsilon=settings.ACTIVE_EXPOSURE_EPSILON,
        )

    def compute(
        self,
        daily_returns: Sequence[float],
        *,
        gross_exposures: Sequence[float] | None = None,
        active_flags: Sequence[bool] | None = None,
        underlying_vol_annual: float | None = None,
    ) -> RiskMetrics:
        if self.active_days_only and (gross_exposures is not None or active_flags is not None):
            if active_flags is not None:
                if len(active_flags) != len(daily_returns):
                    raise ValueError("active_flags and daily_returns must have equal length.")
                clean = [
                    float(r)
                    for r, flag in zip(daily_returns, active_flags)
                    if flag and math.isfinite(r)
                ]
            else:
                assert gross_exposures is not None
                if len(gross_exposures) != len(daily_returns):
                    raise ValueError("gross_exposures and daily_returns must have equal length.")
                eps = self.active_exposure_epsilon
                clean = [
                    float(r)
                    for r, exp in zip(daily_returns, gross_exposures)
                    if math.isfinite(r) and math.isfinite(exp) and abs(float(exp)) > eps
                ]
        else:
            clean = [float(r) for r in daily_returns if math.isfinite(r)]

        window = clean[-self.vol_window_days :]
        obs = len(window)

        if obs < self.min_warmup_days:
            if (
                underlying_vol_annual is not None
                and math.isfinite(underlying_vol_annual)
                and underlying_vol_annual > 0.0
            ):
                eff_u = max(float(underlying_vol_annual), self.vol_floor_annual)
                warmup_scalar = max(0.0, min(1.0, self.target_annual_vol / eff_u))
            else:
                warmup_scalar = self.pre_warmup_scalar
            return RiskMetrics(
                vol_45d_annual=None,
                var_45d_1m=None,
                vol_scalar=warmup_scalar,
                observations=obs,
                active_observations=obs,
                is_warmup=True,
            )

        arr = np.asarray(window, dtype=np.float64)
        sigma_raw = float(np.std(arr, ddof=1)) * math.sqrt(252.0)
        sigma_45d = max(sigma_raw, self.vol_floor_annual)

        var_param = 1.645 * sigma_45d / math.sqrt(12.0)
        q05 = float(np.quantile(arr, 0.05))
        var_emp = abs(min(q05, 0.0)) * math.sqrt(21.0)
        var_45d_1m = max(var_param, var_emp)

        raw_scalar = min(
            self.target_annual_vol / sigma_45d,
            self.target_monthly_var_95 / var_45d_1m,
            self.max_gross_leverage,
        )
        is_warmup = obs < self.vol_window_days
        if is_warmup:
            vol_scalar = max(0.0, min(raw_scalar, 1.0))
        else:
            vol_scalar = max(0.0, raw_scalar)

        return RiskMetrics(
            vol_45d_annual=sigma_45d,
            var_45d_1m=var_45d_1m,
            vol_scalar=vol_scalar,
            observations=obs,
            active_observations=obs,
            is_warmup=is_warmup,
        )

    def compute_causal_series(
        self,
        daily_returns: Sequence[float],
        *,
        gross_exposures: Sequence[float] | None = None,
        active_flags: Sequence[bool] | None = None,
    ) -> list[RiskMetrics]:
        results: list[RiskMetrics] = []
        for idx in range(len(daily_returns)):
            results.append(
                self.compute(
                    daily_returns[:idx],
                    gross_exposures=gross_exposures[:idx] if gross_exposures is not None else None,
                    active_flags=active_flags[:idx] if active_flags is not None else None,
                )
            )
        return results


def extract_daily_eod_equity(
    curve: Sequence[PortfolioSnapshot],
) -> dict[date, float]:
    eod: dict[date, float] = {}
    for pt in sorted(curve, key=lambda item: item.ts_utc):
        eod[trading_date_ny(pt.ts_utc)] = pt.equity
    return eod


def extract_daily_returns_map(
    curve: Sequence[PortfolioSnapshot],
) -> dict[date, float]:
    eod = extract_daily_eod_equity(curve)
    dates = sorted(eod.keys())
    returns: dict[date, float] = {}
    for prev_d, curr_d in zip(dates, dates[1:]):
        prev_eq = eod[prev_d]
        if prev_eq > 0.0:
            returns[curr_d] = (eod[curr_d] / prev_eq) - 1.0
    return returns


def compute_daily_correlation(
    curve_a: Sequence[PortfolioSnapshot],
    curve_b: Sequence[PortfolioSnapshot],
) -> dict[str, Any]:
    ret_a = extract_daily_returns_map(curve_a)
    ret_b = extract_daily_returns_map(curve_b)
    common_dates = sorted(set(ret_a.keys()) & set(ret_b.keys()))
    if len(common_dates) < 2:
        return {
            "correlation": 0.0,
            "overlapping_days": len(common_dates),
            "matrix": [[1.0, 0.0], [0.0, 1.0]],
        }

    vec_a = np.array([ret_a[d] for d in common_dates], dtype=np.float64)
    vec_b = np.array([ret_b[d] for d in common_dates], dtype=np.float64)
    std_a = float(np.std(vec_a, ddof=1))
    std_b = float(np.std(vec_b, ddof=1))
    if std_a <= 0.0 or std_b <= 0.0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(vec_a, vec_b)[0, 1])
        if not math.isfinite(corr):
            corr = 0.0

    return {
        "correlation": corr,
        "overlapping_days": len(common_dates),
        "matrix": [[1.0, corr], [corr, 1.0]],
    }


def compute_simulation_summary(
    *,
    sim_id: str,
    strategy_name: str,
    timeframe: str,
    initial_capital: float,
    curve: Sequence[PortfolioSnapshot],
    trades: Sequence[ExecutionReport],
    params: dict[str, Any] | None = None,
) -> SimulationSummary:
    ordered_curve = sorted(curve, key=lambda item: item.ts_utc)
    filled = [t for t in trades if t.status == "FILLED"]

    start_ts = ordered_curve[0].ts_utc if ordered_curve else None
    end_ts = ordered_curve[-1].ts_utc if ordered_curve else None
    final_equity = ordered_curve[-1].equity if ordered_curve else initial_capital
    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0.0 else 0.0

    daily_ret_map = extract_daily_returns_map(ordered_curve)
    daily_rets = np.array(
        [daily_ret_map[d] for d in sorted(daily_ret_map.keys())],
        dtype=np.float64,
    )

    if len(daily_rets) >= 2:
        std_daily = float(np.std(daily_rets, ddof=1))
        mean_daily = float(np.mean(daily_rets))
        annual_vol = std_daily * math.sqrt(252.0)
        var_param = 1.645 * annual_vol / math.sqrt(12.0)
        q05 = float(np.quantile(daily_rets, 0.05))
        var_emp = abs(min(q05, 0.0)) * math.sqrt(21.0)
        realized_var_95_1m = max(var_param, var_emp)
        sharpe_simple = (mean_daily / std_daily) * math.sqrt(252.0) if std_daily > 0.0 else 0.0
    else:
        annual_vol = 0.0
        realized_var_95_1m = 0.0
        sharpe_simple = 0.0

    if start_ts is not None and end_ts is not None and final_equity > 0.0 and initial_capital > 0.0:
        cal_days = (end_ts - start_ts).total_seconds() / 86400.0
        if cal_days >= 1.0:
            years = cal_days / 365.25
            cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
        else:
            cagr = total_return
    else:
        cagr = 0.0

    max_drawdown = min((pt.drawdown for pt in ordered_curve), default=0.0)
    total_commissions = sum(t.commission_usd for t in filled)
    total_slippage = sum(t.slippage_usd for t in filled)

    return SimulationSummary(
        sim_id=sim_id,
        created_at_utc=datetime.now(timezone.utc),
        strategy_name=strategy_name,
        timeframe=timeframe,
        start_ts_utc=start_ts,
        end_ts_utc=end_ts,
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return=total_return,
        cagr=cagr,
        annual_vol=annual_vol,
        realized_var_95_1m=realized_var_95_1m,
        sharpe_simple=sharpe_simple,
        max_drawdown=max_drawdown,
        total_trades=len(filled),
        total_commissions=total_commissions,
        total_slippage=total_slippage,
        params=params or {},
    )
