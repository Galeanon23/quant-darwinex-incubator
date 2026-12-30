from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from agents.base import BaseAgent
from config.settings import Settings
from core.models import OrderIntent, RiskDecision, Signal
from core.risk_engine import DarwinexRiskEngine, RiskMetrics


class RiskAgent(BaseAgent):
    def __init__(
        self,
        settings: Settings | None = None,
        risk_engine: DarwinexRiskEngine | None = None,
        rebalance_threshold: float = 0.25,
        apply_deadband: bool = False,
    ) -> None:
        super().__init__(name="risk")
        self._settings = settings or Settings()
        self.risk_engine = risk_engine or DarwinexRiskEngine.from_settings(self._settings)
        self._rebalance_threshold = rebalance_threshold
        self._apply_deadband = apply_deadband
        self.last_metrics: RiskMetrics = RiskMetrics()

    async def check_risk(
        self,
        signals: Sequence[Signal],
        *,
        equity: float,
        current_positions: Mapping[str, int],
        reference_prices: Mapping[str, float],
        daily_returns_history: Sequence[float],
        daily_gross_exposures: Sequence[float] | None = None,
        ts_utc: datetime | None = None,
        apply_deadband: bool | None = None,
    ) -> list[RiskDecision]:
        metrics = self.risk_engine.compute(
            daily_returns_history,
            gross_exposures=daily_gross_exposures,
        )
        self.last_metrics = metrics

        if not signals:
            return []

        cfg = self._settings
        max_asset = cfg.MAX_ASSET_WEIGHT
        max_gross = cfg.MAX_GROSS_LEVERAGE

        signal_by_symbol: dict[str, Signal] = {}
        for sig in signals:
            signal_by_symbol[sig.symbol] = sig

        clipped_weights: dict[str, float] = {}
        for sym, sig in signal_by_symbol.items():
            scaled = sig.target_weight * metrics.vol_scalar
            clipped_weights[sym] = max(-max_asset, min(max_asset, scaled))

        unmentioned_gross = 0.0
        if equity > 0.0:
            for sym, qty in current_positions.items():
                if sym not in signal_by_symbol and qty != 0:
                    px = reference_prices.get(sym, 0.0)
                    if px > 0.0:
                        unmentioned_gross += abs(float(qty) * px) / equity

        signal_gross = sum(abs(w) for w in clipped_weights.values())
        available_gross = max(0.0, max_gross - unmentioned_gross)
        if signal_gross > available_gross and signal_gross > 0.0:
            scale_down = available_gross / signal_gross
            clipped_weights = {sym: w * scale_down for sym, w in clipped_weights.items()}

        current_total_gross = 0.0
        if equity > 0.0:
            for sym, qty in current_positions.items():
                px = reference_prices.get(sym, 0.0)
                if qty != 0 and px > 0.0:
                    current_total_gross += abs(float(qty) * px) / equity

        use_deadband = self._apply_deadband if apply_deadband is None else apply_deadband
        deadband_w = cfg.REBALANCE_DEADBAND_WEIGHT
        min_notional = cfg.MIN_ORDER_NOTIONAL_USD

        decisions: list[RiskDecision] = []
        for sym in sorted(signal_by_symbol.keys()):
            sig = signal_by_symbol[sym]
            final_weight = clipped_weights[sym]
            decision_ts = ts_utc or sig.ts_utc or datetime.now(timezone.utc)
            ref_price = reference_prices.get(sym, 0.0)
            current_qty = int(current_positions.get(sym, 0))

            if equity <= 0.0 or ref_price <= 0.0:
                target_shares = 0
            else:
                target_shares = int(math.trunc((final_weight * equity) / ref_price))

            delta = target_shares - current_qty
            skip_reason = "no_position_change"

            if use_deadband and delta != 0 and equity > 0.0 and ref_price > 0.0:
                is_full_close = abs(final_weight) <= 1e-12
                order_notional = abs(float(delta) * ref_price)
                if not is_full_close:
                    if current_qty == 0:
                        if order_notional < min_notional:
                            delta = 0
                            skip_reason = "below_min_order_notional"
                    else:
                        current_signed_weight = (float(current_qty) * ref_price) / equity
                        weight_diff = abs(final_weight - current_signed_weight)
                        if weight_diff < deadband_w or order_notional < min_notional:
                            delta = 0
                            skip_reason = "rebalance_deadband"
            elif not use_deadband:
                same_side_hold = (
                    current_qty != 0
                    and target_shares != 0
                    and (current_qty * target_shares) > 0
                )
                if same_side_hold and delta != 0 and equity > 0.0 and ref_price > 0.0:
                    current_asset_weight = abs(float(current_qty) * ref_price) / equity
                    rel_change = abs(delta) / float(abs(current_qty))
                    within_limits = (
                        current_asset_weight <= max_asset + 1e-9
                        and current_total_gross <= max_gross + 1e-9
                    )
                    if within_limits and rel_change < self._rebalance_threshold:
                        delta = 0

            if delta == 0:
                decisions.append(
                    RiskDecision(
                        intent_id=f"noop-{sym}-{uuid.uuid4().hex[:8]}",
                        approved=False,
                        adjusted_quantity=0.0,
                        reason=skip_reason,
                        ts_utc=decision_ts,
                        symbol=sym,
                        side=None,
                        target_weight=final_weight,
                        vol_scalar=metrics.vol_scalar,
                        order_intent=None,
                    )
                )
                continue

            side = "BUY" if delta > 0 else "SELL"
            qty = float(abs(delta))
            intent_id = f"ord-{sym}-{uuid.uuid4().hex[:10]}"
            intent = OrderIntent(
                intent_id=intent_id,
                strategy_id=sig.strategy_id,
                symbol=sym,
                ts_utc=decision_ts,
                side=side,
                quantity=qty,
                order_type="MARKET",
                target_weight=final_weight,
                reason=sig.reason or "rebalance",
            )
            decisions.append(
                RiskDecision(
                    intent_id=intent_id,
                    approved=True,
                    adjusted_quantity=qty,
                    reason=sig.reason or "approved",
                    ts_utc=decision_ts,
                    symbol=sym,
                    side=side,
                    target_weight=final_weight,
                    vol_scalar=metrics.vol_scalar,
                    order_intent=intent,
                )
            )

        return decisions
