from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

from agents.logger import LoggerAgent
from brokers.base import PaperBrokerAdapter
from config.settings import Settings
from core.models import (
    AgentEvent,
    Bar,
    BrokerOrderStatus,
    KillSwitchEvent,
    PaperSessionSummary,
)
from core.storage import SQLiteStorage
from validation.cusum import (
    CUSUMResult,
    CUSUMStatus,
    compute_monthly_cusum_monitor,
)

KillSwitchRule = Literal[
    "MAX_DRAWDOWN",
    "CUSUM_DECAY",
    "ANOMALOUS_SLIPPAGE",
    "FEED_STALE_OR_DISCONNECTED",
]


class KillSwitchGuard:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.halted: bool = False
        self.halt_reason: str = ""

    def reset(self) -> None:
        self.halted = False
        self.halt_reason = ""

    def check_drawdown(
        self,
        current_equity: float,
        peak_equity: float,
    ) -> tuple[bool, float, float]:
        if peak_equity <= 0.0:
            return False, 0.0, self._settings.PAPER_MAX_DRAWDOWN
        dd = max(0.0, (peak_equity - current_equity) / peak_equity)
        threshold = self._settings.PAPER_MAX_DRAWDOWN
        return bool(dd >= threshold), dd, threshold

    def update_cusum(
        self,
        *,
        daily_return: float,
        prior_returns: Sequence[float],
        prev_s_neg: float,
        ref_mean: float | None = None,
        ref_std: float | None = None,
    ) -> tuple[bool, float, float, float]:
        k = self._settings.PAPER_CUSUM_K
        h = self._settings.PAPER_CUSUM_H

        if not math.isfinite(daily_return):
            return bool(prev_s_neg >= h), prev_s_neg, 0.0, h

        if (
            ref_mean is not None
            and ref_std is not None
            and math.isfinite(ref_mean)
            and math.isfinite(ref_std)
            and ref_std > 1e-8
        ):
            z_score = (daily_return - ref_mean) / ref_std
        else:
            clean = [float(r) for r in prior_returns[-63:] if math.isfinite(r)]
            if len(clean) >= 15:
                arr = np.asarray(clean, dtype=np.float64)
                sd = float(np.std(arr, ddof=1))
                mu = float(np.mean(arr))
                z_score = (daily_return - mu) / sd if sd > 1e-8 else 0.0
            else:
                z_score = 0.0

        new_s_neg = max(0.0, prev_s_neg - z_score - k)
        return bool(new_s_neg >= h), new_s_neg, z_score, h

    def evaluate_monthly_cusum(
        self,
        *,
        daily_returns: Sequence[float],
        timestamps: Sequence[str],
        risk_free_returns: Sequence[float] | None = None,
        ref_mean_monthly: float | None = None,
        ref_std_monthly: float | None = None,
    ) -> tuple[CUSUMStatus, float, float, float, CUSUMResult]:
        res = compute_monthly_cusum_monitor(
            daily_returns,
            timestamps,
            risk_free_returns=risk_free_returns,
            ref_mean_monthly=ref_mean_monthly,
            ref_std_monthly=ref_std_monthly,
            k_red=self._settings.CUSUM_RED_K,
            h_red=self._settings.CUSUM_RED_H,
            k_yellow=self._settings.CUSUM_YELLOW_K,
            h_yellow=self._settings.CUSUM_YELLOW_H,
            winsor_sigma=self._settings.CUSUM_WINSOR_SIGMA,
        )
        if res.active_status == "RED_HALT":
            risk_scale = 0.0
        elif res.active_status == "YELLOW_REDUCE_50":
            risk_scale = 0.50
        else:
            risk_scale = 1.0
        return res.active_status, res.last_s_neg, res.last_s_yellow, risk_scale, res

    async def record_yellow_alert(
        self,
        *,
        session: PaperSessionSummary,
        storage: SQLiteStorage,
        observed_s_yellow: float,
        details: dict[str, Any] | None = None,
        logger_agent: LoggerAgent | None = None,
        ts_utc: datetime | None = None,
    ) -> KillSwitchEvent:
        now_ts = ts_utc or datetime.now(timezone.utc)
        threshold = self._settings.CUSUM_YELLOW_H
        event = KillSwitchEvent(
            session_id=session.session_id,
            ts_utc=now_ts,
            rule_name="CUSUM_DECAY",
            severity="WARNING",
            observed_value=float(observed_s_yellow),
            threshold_value=float(threshold),
            action_taken="REDUCE_RISK_50PCT",
            details={
                **(details or {}),
                "status": "YELLOW_REDUCE_50",
                "risk_scale": 0.50,
            },
        )
        await storage.record_kill_switch_event(event)
        payload = {
            "session_id": session.session_id,
            "rule_name": "CUSUM_DECAY",
            "status": "YELLOW_REDUCE_50",
            "observed_s_yellow": round(observed_s_yellow, 4),
            "threshold_value": round(threshold, 4),
            "risk_scale": 0.50,
        }
        if logger_agent is not None:
            await logger_agent.log(
                agent="kill_switch",
                event_type="CUSUM_YELLOW_WARNING",
                level="WARNING",
                payload=payload,
            )
        else:
            await storage.log_event(
                AgentEvent(
                    ts_utc=now_ts,
                    agent="kill_switch",
                    level="WARNING",
                    event_type="CUSUM_YELLOW_WARNING",
                    payload=payload,
                )
            )
        return event

    def check_order_slippage(
        self,
        order: BrokerOrderStatus,
    ) -> tuple[bool, float, float]:
        threshold = self._settings.PAPER_MAX_SLIPPAGE_TICKS
        if order.status != "FILLED":
            return False, 0.0, threshold
        return bool(order.slippage_ticks > threshold), float(order.slippage_ticks), threshold

    async def check_feed_health(
        self,
        *,
        broker: PaperBrokerAdapter,
        latest_bars: Mapping[str, Bar] | None,
        reference_now_utc: datetime,
        rth_active: bool = True,
    ) -> tuple[bool, float, float, dict[str, Any]]:
        max_stale = float(self._settings.PAPER_MAX_FEED_STALE_MINUTES)
        healthy = await broker.health_check()
        if not healthy:
            return (
                True,
                max_stale + 1.0,
                max_stale,
                {"reason": "broker_health_check_failed"},
            )

        if latest_bars is None:
            return False, 0.0, max_stale, {}

        if not latest_bars:
            return (
                True,
                max_stale + 1.0,
                max_stale,
                {"reason": "empty_market_feed"},
            )

        if not rth_active:
            return False, 0.0, max_stale, {}

        oldest_age_min = 0.0
        stale_symbol = ""
        for sym, bar in latest_bars.items():
            age_min = (reference_now_utc - bar.ts_utc).total_seconds() / 60.0
            if age_min > oldest_age_min:
                oldest_age_min = age_min
                stale_symbol = sym

        if oldest_age_min > max_stale:
            return (
                True,
                oldest_age_min,
                max_stale,
                {"reason": "stale_market_feed", "symbol": stale_symbol},
            )
        return False, oldest_age_min, max_stale, {}

    async def trigger_halt(
        self,
        *,
        session: PaperSessionSummary,
        broker: PaperBrokerAdapter,
        storage: SQLiteStorage,
        rule_name: KillSwitchRule,
        observed_value: float,
        threshold_value: float,
        details: dict[str, Any] | None = None,
        logger_agent: LoggerAgent | None = None,
        ts_utc: datetime | None = None,
    ) -> tuple[PaperSessionSummary, KillSwitchEvent]:
        now_ts = ts_utc or datetime.now(timezone.utc)
        cancelled_count = 0
        flattened_orders: list[BrokerOrderStatus] = []

        try:
            if await broker.health_check():
                cancelled_count = await broker.cancel_all_orders()
                flattened_orders = await broker.flatten_all_positions()
                for ord_status in flattened_orders:
                    await storage.record_paper_order(session.session_id, ord_status)
                post_positions = await broker.get_positions()
                await storage.replace_paper_positions(session.session_id, post_positions, now_ts)
                post_account = await broker.get_account_state()
                current_equity = post_account.equity
            else:
                current_equity = session.current_equity
        except Exception:
            current_equity = session.current_equity

        action_taken = (
            f"HALTED session; cancelled_orders={cancelled_count}; "
            f"flattened_positions={len(flattened_orders)}"
        )
        halt_reason = (
            f"{rule_name}: observed={observed_value:.4f} vs threshold={threshold_value:.4f}"
        )

        event = KillSwitchEvent(
            session_id=session.session_id,
            ts_utc=now_ts,
            rule_name=rule_name,
            severity="CRITICAL",
            observed_value=float(observed_value),
            threshold_value=float(threshold_value),
            action_taken=action_taken,
            details={
                **(details or {}),
                "cancelled_orders": cancelled_count,
                "flattened_orders": len(flattened_orders),
            },
        )
        await storage.record_kill_switch_event(event)

        peak_eq = max(session.peak_equity, current_equity)
        dd = max(0.0, (peak_eq - current_equity) / peak_eq) if peak_eq > 0.0 else 0.0
        halted_session = session.model_copy(
            update={
                "updated_at_utc": now_ts,
                "status": "HALTED",
                "current_equity": current_equity,
                "peak_equity": peak_eq,
                "current_drawdown": dd,
                "halt_reason": halt_reason,
            }
        )
        await storage.upsert_paper_session(halted_session)

        log_payload = {
            "session_id": session.session_id,
            "rule_name": rule_name,
            "observed_value": round(observed_value, 4),
            "threshold_value": round(threshold_value, 4),
            "action_taken": action_taken,
        }
        if logger_agent is not None:
            await logger_agent.log(
                agent="kill_switch",
                event_type="KILL_SWITCH_TRIGGERED",
                level="ERROR",
                payload=log_payload,
            )
        else:
            await storage.log_event(
                AgentEvent(
                    ts_utc=now_ts,
                    agent="kill_switch",
                    level="ERROR",
                    event_type="KILL_SWITCH_TRIGGERED",
                    payload=log_payload,
                )
            )

        self.halted = True
        self.halt_reason = halt_reason
        return halted_session, event
