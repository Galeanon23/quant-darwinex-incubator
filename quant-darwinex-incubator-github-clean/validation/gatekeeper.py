from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agents.analyst import StrategyMode
from config.settings import AssetClassProfile, Settings
from core.models import Bar
from validation.cusum import (
    CUSUMResult,
    compute_cusum_monitor,
    compute_monthly_cusum_monitor,
)
from validation.darwinia import DarwinIASilverResult, simulate_darwinia_silver
from validation.dsr import DSRResult, compute_deflated_sharpe_ratio
from validation.metrics import (
    calmar_ratio,
    positive_calendar_years_ratio,
    recovery_factor,
    sortino_ratio,
)
from validation.monte_carlo import MonteCarloResult, run_block_bootstrap
from validation.plateau import PlateauResult
from validation.walk_forward import WalkForwardResult, run_walk_forward


class GateEvaluation(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    label: str
    observed: float
    threshold: str
    passed: bool
    detail: str = ""


class RealisticETFAudit(BaseModel):
    model_config = ConfigDict(frozen=True)

    verdict: Literal["GO", "NO-GO"]
    gates: tuple[GateEvaluation, ...]
    failed_gates: tuple[str, ...]


class CalibratedAudit(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: AssetClassProfile
    verdict: Literal["GO", "NO-GO"]
    gates: tuple[GateEvaluation, ...]
    failed_gates: tuple[str, ...]


class ValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    val_id: str
    created_at_utc: datetime
    strategy_name: str
    asset_class: AssetClassProfile = "etf_daily"
    verdict: Literal["GO", "NO-GO"]
    verdict_strict: Literal["GO", "NO-GO"]
    verdict_realistic: Literal["GO", "NO-GO"]
    verdict_calibrated: Literal["GO", "NO-GO"] = "NO-GO"
    gates: tuple[GateEvaluation, ...]
    failed_gates: tuple[str, ...]
    realistic_etf_audit: RealisticETFAudit
    calibrated_audit: CalibratedAudit
    plateau: PlateauResult | None = None
    diagnostics: tuple[str, ...]
    walk_forward: WalkForwardResult
    dsr: DSRResult
    monte_carlo: MonteCarloResult
    darwinia: DarwinIASilverResult
    cusum: CUSUMResult
    oos_sortino: float
    oos_calmar: float
    oos_recovery_factor: float = 0.0
    positive_oos_years_ratio: float = 0.0
    excess_return_used: bool = False


class Gatekeeper:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()

    def evaluate_walk_forward(
        self,
        wf: WalkForwardResult,
        *,
        val_id: str | None = None,
        asset_class: AssetClassProfile = "etf_daily",
        plateau_result: PlateauResult | None = None,
        profitable_assets_ratio: float | None = None,
    ) -> ValidationReport:
        cfg = self._settings
        resolved_val_id = val_id or f"val-{wf.strategy_name}-{uuid.uuid4().hex[:8]}"

        rf_seq: Sequence[float] | None = (
            wf.oos_risk_free_returns
            if (
                wf.excess_return_used
                and len(wf.oos_risk_free_returns) == len(wf.oos_daily_returns)
            )
            else None
        )

        dsr_res = compute_deflated_sharpe_ratio(
            wf.oos_daily_returns,
            n_trials=wf.n_trials_evaluated,
            sr_benchmark=0.0,
            min_dsr=cfg.GATE_MIN_DSR,
            trial_sr_std=wf.trial_sr_std,
            risk_free_returns=rf_seq,
            use_ar1_correction=True,
        )
        mc_res = run_block_bootstrap(
            wf.oos_daily_returns,
            block_size=cfg.MC_BLOCK_SIZE_DAYS,
            n_sims=cfg.MC_NUM_SIMULATIONS,
            seed=cfg.MC_SEED,
            max_p95_drawdown=cfg.MC_MAX_P95_DRAWDOWN,
            risk_free_returns=rf_seq,
        )
        darwinia_res = simulate_darwinia_silver(
            wf.oos_daily_returns,
            wf.oos_timestamps,
            wf.oos_monthly_var_series,
            target_var_1m=cfg.TARGET_MONTHLY_VAR_95,
            min_rating=cfg.DARWINIA_SILVER_MIN_RATING,
        )

        if cfg.CUSUM_FREQUENCY == "daily":
            cusum_res = compute_cusum_monitor(
                wf.oos_daily_returns,
                wf.oos_timestamps,
                k=cfg.CUSUM_K,
                h=cfg.CUSUM_H,
                ref_window=cfg.WF_TEST_DAYS,
                ref_mean=wf.is_baseline_mean,
                ref_std=wf.is_baseline_std,
                frequency="daily",
            )
            cusum_h_label = cfg.CUSUM_H
        else:
            ref_m_mean = wf.is_monthly_baseline_mean
            ref_m_std = wf.is_monthly_baseline_std
            if (
                ref_m_mean is None
                and ref_m_std is None
                and wf.is_baseline_mean is not None
                and wf.is_baseline_std is not None
            ):
                ref_m_mean = ((1.0 + wf.is_baseline_mean) ** 21.0) - 1.0
                ref_m_std = wf.is_baseline_std * math.sqrt(21.0)
            cusum_res = compute_monthly_cusum_monitor(
                wf.oos_daily_returns,
                wf.oos_timestamps,
                risk_free_returns=rf_seq,
                ref_mean_monthly=ref_m_mean,
                ref_std_monthly=ref_m_std,
                k_red=cfg.CUSUM_RED_K,
                h_red=cfg.CUSUM_RED_H,
                k_yellow=cfg.CUSUM_YELLOW_K,
                h_yellow=cfg.CUSUM_YELLOW_H,
                winsor_sigma=cfg.CUSUM_WINSOR_SIGMA,
            )
            cusum_h_label = cfg.CUSUM_RED_H

        oos_sortino_val = sortino_ratio(wf.oos_daily_returns, risk_free_returns=rf_seq)
        oos_calmar_val = calmar_ratio(wf.oos_daily_returns)
        oos_rec_val = (
            wf.oos_recovery_factor
            if wf.oos_recovery_factor > 0.0
            else recovery_factor(wf.oos_daily_returns)
        )
        pos_yrs_ratio = (
            wf.positive_oos_years_ratio
            if wf.positive_oos_years_ratio > 0.0
            else positive_calendar_years_ratio(wf.oos_daily_returns, wf.oos_timestamps)
        )

        rf_tag = (
            " (exceso vs r_f)"
            if rf_seq is not None
            else (" (CFD FX neto, r_f=0 en swap)" if asset_class == "fx_g10" else "")
        )
        dsr_detail = (
            f"PSR={dsr_res.psr:.3f}, rho1={dsr_res.rho_ar1:+.2f}, "
            f"n_trials={dsr_res.n_trials} (grid={wf.n_grid_candidates}, "
            f"folds={len(wf.folds)}), SR*={dsr_res.sr_star_annualized:.2f}"
        )
        mc_detail = (
            f"p05 Ret={mc_res.total_return.p05 * 100.0:+.2f}%, "
            f"p05 SR={mc_res.p05_sharpe:+.2f}, "
            f"p95 DD={mc_res.max_drawdown.p95 * 100.0:.2f}%, "
            f"P(DD>20%)={mc_res.prob_dd_exceeds_20pct * 100.0:.1f}%"
        )
        cusum_detail = (
            f"status={cusum_res.active_status}, max S_red={cusum_res.max_s_neg:.2f}, "
            f"max S_yel={cusum_res.max_s_yellow:.2f}, red={cusum_res.red_triggers}, "
            f"yel={cusum_res.yellow_triggers}"
        )
        darwinia_detail = (
            f"6m={darwinia_res.rating:.1f} (latest={darwinia_res.latest_rating:.1f}, "
            f"5m={darwinia_res.score_5m_67pct:.0f}/1m={darwinia_res.score_1m_22pct:.0f}/"
            f"DD={darwinia_res.score_dd6m_11pct:.0f}, +{darwinia_res.seniority_bonus:.0f}), "
            f"GOLD={'YES' if darwinia_res.gold_eligible else 'NO'}"
        )

        strict_gates = (
            GateEvaluation(
                name="wfe",
                label="Walk-Forward Efficiency (WFE)",
                observed=wf.wfe,
                threshold=f">= {cfg.GATE_MIN_WFE:.2f}",
                passed=bool(wf.wfe >= cfg.GATE_MIN_WFE),
                detail=f"OOS CAGR {wf.oos_cagr * 100.0:+.2f}% / IS CAGR {wf.is_cagr_mean * 100.0:+.2f}%",
            ),
            GateEvaluation(
                name="sharpe_oos",
                label=f"Sharpe OOS Anualizado{rf_tag}",
                observed=wf.oos_sharpe,
                threshold=f">= {cfg.GATE_MIN_OOS_SHARPE:.2f}",
                passed=bool(wf.oos_sharpe >= cfg.GATE_MIN_OOS_SHARPE),
                detail=f"Vol OOS {wf.oos_annual_vol * 100.0:.2f}%, {len(wf.folds)} folds",
            ),
            GateEvaluation(
                name="return_over_maxdd",
                label="Factor de Recuperación (Ret / MaxDD)",
                observed=oos_rec_val,
                threshold=f">= {cfg.GATE_MIN_RETURN_OVER_MAXDD:.2f}",
                passed=bool(oos_rec_val >= cfg.GATE_MIN_RETURN_OVER_MAXDD),
                detail=f"Ret OOS {wf.oos_total_return * 100.0:+.2f}%, MaxDD {wf.oos_max_drawdown * 100.0:.2f}%, Calmar {oos_calmar_val:.2f}",
            ),
            GateEvaluation(
                name="dsr",
                label="Deflated Sharpe Ratio AR(1)",
                observed=dsr_res.dsr,
                threshold=f"> {cfg.GATE_MIN_DSR:.2f}",
                passed=dsr_res.passed,
                detail=dsr_detail,
            ),
            GateEvaluation(
                name="monte_carlo",
                label="Monte Carlo Block-Bootstrap (5d)",
                observed=mc_res.total_return.p05,
                threshold=f"p05 Ret > 0% y p95 DD <= {cfg.MC_MAX_P95_DRAWDOWN * 100.0:.0f}%",
                passed=mc_res.passed,
                detail=mc_detail,
            ),
            GateEvaluation(
                name="darwinia_silver",
                label="Rating DarwinIA SILVER (6m)",
                observed=darwinia_res.rating,
                threshold=f">= {cfg.DARWINIA_SILVER_MIN_RATING:.1f} y Ret > 0%",
                passed=darwinia_res.passed,
                detail=darwinia_detail,
            ),
            GateEvaluation(
                name="cusum",
                label=f"CUSUM {'Mensual ±3σ' if cusum_res.frequency == 'monthly' else 'Diario'}",
                observed=cusum_res.max_s_neg,
                threshold=f"S_red < {cusum_h_label:.1f} (0 disparos)",
                passed=cusum_res.passed,
                detail=cusum_detail,
            ),
        )

        realistic_darwinia_passed = bool(
            (darwinia_res.rating >= cfg.REALISTIC_DARWINIA_MIN_RATING)
            and (darwinia_res.total_return > 0.0)
        )
        realistic_gates = (
            GateEvaluation(
                name="wfe",
                label="Walk-Forward Efficiency (WFE)",
                observed=wf.wfe,
                threshold=f">= {cfg.REALISTIC_GATE_MIN_WFE:.2f}",
                passed=bool(wf.wfe >= cfg.REALISTIC_GATE_MIN_WFE),
                detail=f"OOS CAGR {wf.oos_cagr * 100.0:+.2f}% / IS CAGR {wf.is_cagr_mean * 100.0:+.2f}%",
            ),
            GateEvaluation(
                name="sharpe_oos",
                label=f"Sharpe OOS Anualizado{rf_tag}",
                observed=wf.oos_sharpe,
                threshold=f">= {cfg.REALISTIC_GATE_MIN_OOS_SHARPE:.2f}",
                passed=bool(wf.oos_sharpe >= cfg.REALISTIC_GATE_MIN_OOS_SHARPE),
                detail=f"Vol OOS {wf.oos_annual_vol * 100.0:.2f}%, {len(wf.folds)} folds",
            ),
            GateEvaluation(
                name="return_over_maxdd",
                label="Factor de Recuperación (Ret / MaxDD)",
                observed=oos_rec_val,
                threshold=f">= {cfg.REALISTIC_GATE_MIN_RETURN_OVER_MAXDD:.2f}",
                passed=bool(oos_rec_val >= cfg.REALISTIC_GATE_MIN_RETURN_OVER_MAXDD),
                detail=f"Ret OOS {wf.oos_total_return * 100.0:+.2f}%, MaxDD {wf.oos_max_drawdown * 100.0:.2f}%",
            ),
            GateEvaluation(
                name="dsr",
                label="Deflated Sharpe Ratio AR(1)",
                observed=dsr_res.dsr,
                threshold=f"> {cfg.REALISTIC_GATE_MIN_DSR:.2f}",
                passed=bool(dsr_res.dsr > cfg.REALISTIC_GATE_MIN_DSR),
                detail=dsr_detail,
            ),
            GateEvaluation(
                name="monte_carlo",
                label="Monte Carlo Block-Bootstrap (5d)",
                observed=mc_res.total_return.p05,
                threshold=f"p05 Ret > 0% y p95 DD <= {cfg.MC_MAX_P95_DRAWDOWN * 100.0:.0f}%",
                passed=mc_res.passed,
                detail=mc_detail,
            ),
            GateEvaluation(
                name="darwinia_silver",
                label="Rating DarwinIA SILVER (6m)",
                observed=darwinia_res.rating,
                threshold=f">= {cfg.REALISTIC_DARWINIA_MIN_RATING:.1f} y Ret > 0%",
                passed=realistic_darwinia_passed,
                detail=darwinia_detail,
            ),
            GateEvaluation(
                name="cusum",
                label=f"CUSUM {'Mensual ±3σ' if cusum_res.frequency == 'monthly' else 'Diario'}",
                observed=cusum_res.max_s_neg,
                threshold=f"S_red < {cusum_h_label:.1f} (0 disparos)",
                passed=cusum_res.passed,
                detail=cusum_detail,
            ),
        )

        profile = cfg.get_gate_profile(asset_class)
        cal_list: list[GateEvaluation] = [
            GateEvaluation(
                name="sharpe_oos",
                label=f"Sharpe OOS{rf_tag}",
                observed=wf.oos_sharpe,
                threshold=f">= {profile.min_sharpe_oos:.2f}",
                passed=bool(wf.oos_sharpe >= profile.min_sharpe_oos),
                detail=f"Vol OOS {wf.oos_annual_vol * 100.0:.2f}%, {len(wf.folds)} folds",
            ),
            GateEvaluation(
                name="calmar",
                label="Ratio Calmar (CAGR / MaxDD)",
                observed=oos_calmar_val,
                threshold=f">= {profile.min_calmar:.2f}",
                passed=bool(oos_calmar_val >= profile.min_calmar),
                detail=f"CAGR {wf.oos_cagr * 100.0:+.2f}% / MaxDD {wf.oos_max_drawdown * 100.0:.2f}%",
            ),
            GateEvaluation(
                name="recovery_factor",
                label="Factor de Recuperación (Ret / MaxDD)",
                observed=oos_rec_val,
                threshold=f">= {profile.min_recovery_factor:.2f}",
                passed=bool(oos_rec_val >= profile.min_recovery_factor),
                detail=f"Ret acumulado {wf.oos_total_return * 100.0:+.2f}% / MaxDD {wf.oos_max_drawdown * 100.0:.2f}%",
            ),
        ]

        if profile.min_wfe is not None:
            cal_list.append(
                GateEvaluation(
                    name="wfe",
                    label="Walk-Forward Efficiency (WFE)",
                    observed=wf.wfe,
                    threshold=f">= {profile.min_wfe:.2f}",
                    passed=bool(wf.wfe >= profile.min_wfe),
                    detail=f"OOS CAGR {wf.oos_cagr * 100.0:+.2f}% / IS CAGR {wf.is_cagr_mean * 100.0:+.2f}%",
                )
            )

        if profile.min_psr is not None:
            cal_list.append(
                GateEvaluation(
                    name="psr",
                    label="Probabilistic Sharpe Ratio (PSR AR1)",
                    observed=dsr_res.psr,
                    threshold=f">= {profile.min_psr:.2f}",
                    passed=bool(dsr_res.psr >= profile.min_psr),
                    detail=f"z_PSR={dsr_res.z_stat_psr:+.2f}, rho1={dsr_res.rho_ar1:+.2f}",
                )
            )

        cal_list.append(
            GateEvaluation(
                name="dsr",
                label="Deflated Sharpe Ratio AR(1)",
                observed=dsr_res.dsr,
                threshold=f">= {profile.min_dsr:.2f}",
                passed=bool(dsr_res.dsr >= profile.min_dsr),
                detail=dsr_detail,
            )
        )

        if profile.max_trials_budget is not None:
            cal_list.append(
                GateEvaluation(
                    name="trials_budget",
                    label="Presupuesto de Ensayos (Anti-Overfit)",
                    observed=float(dsr_res.n_trials),
                    threshold=f"<= {profile.max_trials_budget}",
                    passed=bool(dsr_res.n_trials <= profile.max_trials_budget),
                    detail=f"n_trials acumulados={dsr_res.n_trials}, presupuesto={profile.max_trials_budget}",
                )
            )

        if profile.max_plateau_sharpe_drop is not None or plateau_result is not None:
            drop_limit = (
                profile.max_plateau_sharpe_drop
                if profile.max_plateau_sharpe_drop is not None
                else cfg.ETF_DAILY_MAX_PLATEAU_SHARPE_DROP
            )
            if plateau_result is not None:
                cal_list.append(
                    GateEvaluation(
                        name="plateau",
                        label="Meseta Paramétrica ±20%",
                        observed=plateau_result.max_relative_drop,
                        threshold=f"caída < {drop_limit * 100.0:.0f}% y min SR > 0",
                        passed=bool(
                            (plateau_result.base_sharpe > 0.0)
                            and (plateau_result.worst_neighbor_sharpe > 0.0)
                            and (plateau_result.max_relative_drop < drop_limit)
                        ),
                        detail=(
                            f"base={plateau_result.base_sharpe:+.2f}, "
                            f"worst={plateau_result.worst_neighbor_sharpe:+.2f}, "
                            f"drop={plateau_result.max_relative_drop * 100.0:.1f}%"
                        ),
                    )
                )
            else:
                cal_list.append(
                    GateEvaluation(
                        name="plateau",
                        label="Meseta Paramétrica ±20%",
                        observed=1.0,
                        threshold=f"caída < {drop_limit * 100.0:.0f}% y min SR > 0",
                        passed=False,
                        detail="Meseta ±20% no evaluada.",
                    )
                )

        if profile.min_positive_oos_years_ratio is not None:
            cal_list.append(
                GateEvaluation(
                    name="positive_oos_years",
                    label="Años Calendario OOS Positivos",
                    observed=pos_yrs_ratio,
                    threshold=f">= {profile.min_positive_oos_years_ratio * 100.0:.0f}%",
                    passed=bool(pos_yrs_ratio >= profile.min_positive_oos_years_ratio),
                    detail=f"{pos_yrs_ratio * 100.0:.1f}% de años OOS con retorno > 0%",
                )
            )

        if profile.min_profitable_assets_ratio is not None:
            obs_ratio = float(profitable_assets_ratio) if profitable_assets_ratio is not None else 0.0
            cal_list.append(
                GateEvaluation(
                    name="profitable_assets",
                    label="Proporción de Activos Rentables",
                    observed=obs_ratio,
                    threshold=f">= {profile.min_profitable_assets_ratio * 100.0:.0f}%",
                    passed=bool(
                        profitable_assets_ratio is not None
                        and obs_ratio >= profile.min_profitable_assets_ratio
                    ),
                    detail=(
                        f"{obs_ratio * 100.0:.1f}% de pares/activos con PnL OOS positivo"
                        if profitable_assets_ratio is not None
                        else "Ratio de activos rentables no provisto."
                    ),
                )
            )

        if profile.min_mc_p05_sharpe is not None and profile.max_mc_prob_dd_20 is not None:
            mc_cal_pass = bool(
                (mc_res.p05_sharpe >= profile.min_mc_p05_sharpe)
                and (mc_res.prob_dd_exceeds_20pct <= profile.max_mc_prob_dd_20)
            )
            cal_list.append(
                GateEvaluation(
                    name="monte_carlo",
                    label="Monte Carlo 5d (Estrés Portafolio)",
                    observed=mc_res.p05_sharpe,
                    threshold=(
                        f"p05 SR >= {profile.min_mc_p05_sharpe:.2f} y "
                        f"P(DD>20%) <= {profile.max_mc_prob_dd_20 * 100.0:.0f}%"
                    ),
                    passed=mc_cal_pass,
                    detail=mc_detail,
                )
            )
        else:
            cal_list.append(
                GateEvaluation(
                    name="monte_carlo",
                    label="Monte Carlo Block-Bootstrap (5d)",
                    observed=mc_res.total_return.p05,
                    threshold=f"p05 Ret > 0% y p95 DD <= {cfg.MC_MAX_P95_DRAWDOWN * 100.0:.0f}%",
                    passed=mc_res.passed,
                    detail=mc_detail,
                )
            )

        cal_list.append(
            GateEvaluation(
                name="darwinia_silver",
                label="Rating DarwinIA SILVER (6m)",
                observed=darwinia_res.rating,
                threshold=f">= {profile.min_darwinia_rating:.1f} y Ret > 0%",
                passed=bool(
                    (darwinia_res.rating >= profile.min_darwinia_rating)
                    and (darwinia_res.total_return > 0.0)
                ),
                detail=darwinia_detail,
            )
        )
        cal_list.append(
            GateEvaluation(
                name="cusum",
                label=f"CUSUM {'Mensual ±3σ' if cusum_res.frequency == 'monthly' else 'Diario'}",
                observed=cusum_res.max_s_neg,
                threshold=f"S_red < {cusum_h_label:.1f} (0 disparos)",
                passed=cusum_res.passed,
                detail=cusum_detail,
            )
        )

        calibrated_gates = tuple(cal_list)

        failed_strict = tuple(g.name for g in strict_gates if not g.passed)
        verdict_strict: Literal["GO", "NO-GO"] = "GO" if not failed_strict else "NO-GO"

        failed_realistic = tuple(g.name for g in realistic_gates if not g.passed)
        verdict_realistic: Literal["GO", "NO-GO"] = "GO" if not failed_realistic else "NO-GO"

        failed_cal = tuple(g.name for g in calibrated_gates if not g.passed)
        verdict_calibrated: Literal["GO", "NO-GO"] = "GO" if not failed_cal else "NO-GO"

        realistic_audit = RealisticETFAudit(
            verdict=verdict_realistic,
            gates=realistic_gates,
            failed_gates=failed_realistic,
        )
        calibrated_audit = CalibratedAudit(
            profile=asset_class,
            verdict=verdict_calibrated,
            gates=calibrated_gates,
            failed_gates=failed_cal,
        )

        main_verdict: Literal["GO", "NO-GO"] = (
            verdict_strict if cfg.GATEKEEPER_LOCK_PROFILE == "strict" else verdict_calibrated
        )

        diagnostics: list[str] = list(wf.notes)
        if verdict_calibrated == "GO":
            diagnostics.append(
                f"Perfil calibrado '{asset_class}': GO — supera todas las {len(calibrated_gates)} compuertas."
            )
        else:
            diagnostics.append(
                f"Perfil calibrado '{asset_class}': NO-GO — fallaron "
                f"{len(failed_cal)}/{len(calibrated_gates)} compuertas ({', '.join(failed_cal)})."
            )

        if verdict_strict == "NO-GO":
            diagnostics.append(
                f"Referencia histórica Strict ({cfg.GATE_MIN_OOS_SHARPE:.2f}): NO-GO — fallaron "
                f"{len(failed_strict)}/{len(strict_gates)} compuertas ({', '.join(failed_strict)})."
            )
        else:
            diagnostics.append(
                "Referencia histórica Strict: GO — todas las compuertas superadas."
            )

        if rf_seq is not None:
            diagnostics.append(
                f"Sharpe OOS calculado en exceso sobre tasa libre de riesgo: "
                f"Sharpe={wf.oos_sharpe:+.2f}, PSR={dsr_res.psr:.3f}, DSR={dsr_res.dsr:.3f}, "
                f"rho1={dsr_res.rho_ar1:+.2f}."
            )
        elif asset_class == "fx_g10":
            diagnostics.append(
                f"Contabilidad CFD FX no fondeado (r_f=0.0, diferencial de tasas ya incluido en swaps Darwinex): "
                f"Sharpe={wf.oos_sharpe:+.2f}, PSR={dsr_res.psr:.3f}, DSR={dsr_res.dsr:.3f}, "
                f"rho1={dsr_res.rho_ar1:+.2f}."
            )
        if wf.oos_total_return <= 0.0:
            diagnostics.append(
                "Retorno neto OOS negativo tras costos de ejecución; "
                "revisar rotación, tamaño de ticket nominal o señal subyacente."
            )
        if cusum_res.red_triggers > 0:
            diagnostics.append(
                f"CUSUM detectó {cusum_res.red_triggers} episodio(s) rojo(s) de deterioro "
                f"(max S_red={cusum_res.max_s_neg:.2f} >= {cusum_h_label:.1f})."
            )
        elif cusum_res.yellow_triggers > 0:
            diagnostics.append(
                f"CUSUM sin paros rojos, con {cusum_res.yellow_triggers} mes(es) en alerta amarilla "
                f"(reducción 50% de riesgo, max S_yellow={cusum_res.max_s_yellow:.2f})."
            )

        return ValidationReport(
            val_id=resolved_val_id,
            created_at_utc=datetime.now(timezone.utc),
            strategy_name=wf.strategy_name,
            asset_class=asset_class,
            verdict=main_verdict,
            verdict_strict=verdict_strict,
            verdict_realistic=verdict_realistic,
            verdict_calibrated=verdict_calibrated,
            gates=strict_gates,
            failed_gates=failed_strict,
            realistic_etf_audit=realistic_audit,
            calibrated_audit=calibrated_audit,
            plateau=plateau_result,
            diagnostics=tuple(diagnostics),
            walk_forward=wf,
            dsr=dsr_res,
            monte_carlo=mc_res,
            darwinia=darwinia_res,
            cusum=cusum_res,
            oos_sortino=oos_sortino_val,
            oos_calmar=oos_calmar_val,
            oos_recovery_factor=oos_rec_val,
            positive_oos_years_ratio=pos_yrs_ratio,
            excess_return_used=rf_seq is not None,
        )

    async def validate_strategy(
        self,
        strategy_name: StrategyMode,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
        *,
        daily_bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
        val_id: str | None = None,
        apply_deadband: bool = False,
        fixed_canonical_only: bool = False,
        prior_trials: int = 0,
        cash_yield_series: Mapping[str, float] | None = None,
        risk_free_series: Mapping[str, float] | None = None,
        asset_class: AssetClassProfile = "etf_daily",
        plateau_result: PlateauResult | None = None,
        profitable_assets_ratio: float | None = None,
    ) -> ValidationReport:
        wf = await run_walk_forward(
            strategy_name,
            bars_by_symbol,
            self._settings,
            daily_bars_by_symbol=daily_bars_by_symbol,
            apply_deadband=apply_deadband,
            fixed_canonical_only=fixed_canonical_only,
            prior_trials=prior_trials,
            cash_yield_series=cash_yield_series,
            risk_free_series=risk_free_series,
        )
        return self.evaluate_walk_forward(
            wf,
            val_id=val_id,
            asset_class=asset_class,
            plateau_result=plateau_result,
            profitable_assets_ratio=profitable_assets_ratio,
        )
