from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from core.fx_cost_model import DarwinexFXCostModel
from core.risk_engine import DarwinexRiskEngine, RiskMetrics


class FXAllocationDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_lots: dict[str, float]
    net_weights: dict[str, float]
    vol_scalar: float
    vol_45d_annual: float | None = None
    var_45d_1m: float | None = None
    circuit_breaker_active: bool = False
    micro_lot_capped: bool = False
    net_usd_lots: float = 0.0
    gross_lots: float = 0.0
    reason: str = ""


def usd_leg_sign(symbol: str) -> int:
    """Returns signed USD exposure per +1 lot: +1 for USDXXX, -1 for XXXUSD, 0 for crosses."""
    sym = symbol.upper()
    if sym.startswith("USD"):
        return 1
    if sym.endswith("USD"):
        return -1
    return 0


def compute_hard_stop_price(
    direction: int,
    entry_price: float,
    atr_20d: float,
    *,
    atr_mult: float = 2.0,
) -> float | None:
    if direction == 0 or entry_price <= 0.0 or atr_20d <= 0.0:
        return None
    offset = float(atr_mult) * float(atr_20d)
    if direction > 0:
        return max(1e-6, entry_price - offset)
    return entry_price + offset


class FXMicroLotRiskManager:
    """Centralized FX multi-sleeve netter, active-day vol targeter, and $1k micro-lot governor."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        micro_lot_cap: bool | None = None,
        target_annual_vol: float | None = None,
        rebalance_rel_deadband: float = 0.25,
    ) -> None:
        self._settings = settings or Settings()
        self._micro_lot_cap = micro_lot_cap
        self._rebalance_rel_deadband = float(rebalance_rel_deadband)
        eff_vol = float(
            target_annual_vol
            if target_annual_vol is not None
            else self._settings.FX_TARGET_UNDERLYING_VOL
        )
        self.risk_engine = DarwinexRiskEngine(
            target_annual_vol=eff_vol,
            target_monthly_var_95=self._settings.TARGET_MONTHLY_VAR_95,
            vol_window_days=self._settings.DARWINEX_VOL_WINDOW_DAYS,
            vol_floor_annual=self._settings.VOL_FLOOR_ANNUAL,
            max_gross_leverage=self._settings.FX_MAX_GROSS_LEVERAGE,
            active_days_only=self._settings.VOL_TARGET_ACTIVE_DAYS_ONLY,
            active_exposure_epsilon=self._settings.ACTIVE_EXPOSURE_EPSILON,
        )
        self.last_metrics: RiskMetrics = RiskMetrics()

    @staticmethod
    def net_sleeve_weights(
        sleeve_weights: Mapping[str, Mapping[str, float]],
        sleeve_allocations: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Nets continuous target weights across sleeves per pair before lot quantization."""
        net: dict[str, float] = {}
        for sleeve_name, pair_weights in sleeve_weights.items():
            alloc = (
                float(sleeve_allocations.get(sleeve_name, 1.0))
                if sleeve_allocations is not None
                else 1.0
            )
            if abs(alloc) <= 1e-12:
                continue
            for sym, w in pair_weights.items():
                s = sym.upper()
                net[s] = net.get(s, 0.0) + alloc * float(w)
        return {sym: (0.0 if abs(val) <= 1e-12 else val) for sym, val in sorted(net.items())}

    def _apply_live_micro_lot_cap(
        self,
        desired_weights: Mapping[str, float],
        *,
        min_conviction_weight: float = 0.03,
    ) -> tuple[dict[str, float], bool]:
        """Enforces <= 0.01 directional lot OR <= 2 strictly USD-neutral 0.01-lot legs."""
        cfg = self._settings
        unit = float(cfg.FX_MIN_LOT)
        max_dir_lots = float(cfg.FX_LIVE_MAX_DIRECTIONAL_LOTS)
        max_neutral_legs = int(cfg.FX_LIVE_MAX_USD_NEUTRAL_LEGS)

        candidates = [
            (sym, float(w))
            for sym, w in desired_weights.items()
            if abs(float(w)) >= min_conviction_weight
        ]
        if not candidates:
            return {sym: 0.0 for sym in desired_weights}, False

        candidates.sort(key=lambda item: (-abs(item[1]), item[0]))

        # Partition USD pairs by their net USD direction (+1 long USD, -1 short USD)
        long_usd: list[tuple[str, float]] = []
        short_usd: list[tuple[str, float]] = []
        for sym, w in candidates:
            u_sign = usd_leg_sign(sym)
            if u_sign == 0:
                continue
            signed_usd = u_sign * (1 if w > 0.0 else -1)
            if signed_usd > 0:
                long_usd.append((sym, w))
            else:
                short_usd.append((sym, w))

        selected: dict[str, float] = {sym: 0.0 for sym in desired_weights}
        capped = False

        # Option A: best single directional leg (0.01 lot)
        best_single_sym, best_single_w = candidates[0]
        single_score = abs(best_single_w)

        # Option B: best strictly USD-neutral pair of 2 legs (0.01 long USD + 0.01 short USD)
        neutral_pair: tuple[tuple[str, float], tuple[str, float]] | None = None
        neutral_score = 0.0
        if max_neutral_legs >= 2 and long_usd and short_usd:
            l_sym, l_w = long_usd[0]
            s_sym, s_w = short_usd[0]
            neutral_pair = ((l_sym, l_w), (s_sym, s_w))
            neutral_score = abs(l_w) + abs(s_w)

        if neutral_pair is not None and neutral_score >= single_score:
            (l_sym, l_w), (s_sym, s_w) = neutral_pair
            selected[l_sym] = math.copysign(unit, l_w)
            selected[s_sym] = math.copysign(unit, s_w)
            capped = len(candidates) > 2
        else:
            selected[best_single_sym] = math.copysign(min(unit, max_dir_lots), best_single_w)
            capped = len(candidates) > 1

        return selected, capped

    def compute_target_lots(
        self,
        *,
        sleeve_weights: Mapping[str, Mapping[str, float]],
        sleeve_allocations: Mapping[str, float] | None = None,
        equity: float,
        spot_prices: Mapping[str, float],
        usdjpy_price: float | None = None,
        daily_returns_history: Sequence[float] = (),
        daily_gross_exposures: Sequence[float] | None = None,
        current_lots: Mapping[str, float] | None = None,
        apply_vol_targeting: bool = True,
    ) -> FXAllocationDecision:
        cfg = self._settings
        net_w = self.net_sleeve_weights(sleeve_weights, sleeve_allocations)
        all_syms = sorted(set(net_w.keys()) | set((current_lots or {}).keys()))

        metrics = (
            self.risk_engine.compute(
                daily_returns_history,
                gross_exposures=daily_gross_exposures,
            )
            if apply_vol_targeting
            else RiskMetrics(vol_scalar=1.0, is_warmup=False)
        )
        self.last_metrics = metrics

        use_live_cap = (
            self._micro_lot_cap
            if self._micro_lot_cap is not None
            else (equity <= 2500.0)
        )

        # Hard circuit breaker protecting the $900 DarwinIA Silver monthly floor
        if use_live_cap and equity <= cfg.FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD:
            return FXAllocationDecision(
                target_lots={sym: 0.0 for sym in all_syms},
                net_weights={sym: 0.0 for sym in all_syms},
                vol_scalar=0.0,
                vol_45d_annual=metrics.vol_45d_annual,
                var_45d_1m=metrics.var_45d_1m,
                circuit_breaker_active=True,
                micro_lot_capped=True,
                net_usd_lots=0.0,
                gross_lots=0.0,
                reason=f"circuit_breaker_equity<={cfg.FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD:.0f}",
            )

        scaled_w: dict[str, float] = {}
        max_asset = cfg.FX_MAX_PAIR_WEIGHT
        max_gross = cfg.FX_MAX_GROSS_LEVERAGE
        for sym in all_syms:
            raw = net_w.get(sym, 0.0) * metrics.vol_scalar
            scaled_w[sym] = max(-max_asset, min(max_asset, raw))

        gross_w = sum(abs(v) for v in scaled_w.values())
        if gross_w > max_gross and gross_w > 0.0:
            renorm = max_gross / gross_w
            scaled_w = {sym: v * renorm for sym, v in scaled_w.items()}

        if use_live_cap:
            lots_map, was_capped = self._apply_live_micro_lot_cap(scaled_w)
        else:
            step = float(cfg.FX_LOT_STEP)
            lots_map = {}
            was_capped = False
            for sym in all_syms:
                w = scaled_w[sym]
                px = spot_prices.get(sym, 0.0)
                if abs(w) <= 1e-12 or px <= 0.0 or equity <= 0.0:
                    lots_map[sym] = 0.0
                    continue
                try:
                    notional_1lot = DarwinexFXCostModel.notional_usd(
                        sym, 1.0, px, usdjpy_price=usdjpy_price
                    )
                except ValueError:
                    lots_map[sym] = 0.0
                    continue
                if notional_1lot <= 0.0:
                    lots_map[sym] = 0.0
                    continue
                raw_lots = (w * equity) / notional_1lot
                q_steps = int(math.floor((abs(raw_lots) / step) + 0.5))
                quant = math.copysign(q_steps * step, raw_lots) if q_steps > 0 else 0.0
                lots_map[sym] = round(quant, 4)

        # Apply anti-churn deadband for same-side small adjustments (never blocks closes/flips)
        if current_lots is not None and not use_live_cap:
            for sym in all_syms:
                cur_l = float(current_lots.get(sym, 0.0))
                tgt_l = float(lots_map.get(sym, 0.0))
                if abs(cur_l) > 1e-9 and abs(tgt_l) > 1e-9 and (cur_l * tgt_l) > 0.0:
                    rel_diff = abs(tgt_l - cur_l) / abs(cur_l)
                    if rel_diff < self._rebalance_rel_deadband:
                        lots_map[sym] = cur_l

        net_usd = sum(usd_leg_sign(sym) * lots_map[sym] for sym in all_syms)
        gross_lots = sum(abs(lots_map[sym]) for sym in all_syms)

        return FXAllocationDecision(
            target_lots=lots_map,
            net_weights=scaled_w,
            vol_scalar=metrics.vol_scalar,
            vol_45d_annual=metrics.vol_45d_annual,
            var_45d_1m=metrics.var_45d_1m,
            circuit_breaker_active=False,
            micro_lot_capped=was_capped,
            net_usd_lots=round(net_usd, 6),
            gross_lots=round(gross_lots, 6),
            reason="live_micro_lot_cap" if use_live_cap else "continuous_quantized",
        )
