from __future__ import annotations

from datetime import datetime, timezone

from agents.logger import LoggerAgent
from brokers.base import PaperBrokerAdapter
from config.settings import Settings
from core.models import AgentEvent, ReconciliationReport
from core.storage import SQLiteStorage


class StateReconciler:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()

    async def reconcile(
        self,
        *,
        session_id: str,
        broker: PaperBrokerAdapter,
        storage: SQLiteStorage,
        logger_agent: LoggerAgent | None = None,
        ts_utc: datetime | None = None,
    ) -> ReconciliationReport:
        now_ts = ts_utc or datetime.now(timezone.utc)
        local_positions = await storage.get_paper_positions(session_id)
        local_session = await storage.get_paper_session(session_id)

        broker_positions = await broker.get_positions()
        broker_account = await broker.get_account_state()

        qty_tol = self._settings.PAPER_RECON_QTY_TOLERANCE
        cash_tol = self._settings.PAPER_RECON_CASH_TOLERANCE_USD

        qty_drifts: dict[str, dict[str, float]] = {}
        all_symbols = sorted(set(local_positions.keys()) | set(broker_positions.keys()))
        for sym in all_symbols:
            local_qty = local_positions[sym].qty if sym in local_positions else 0.0
            broker_qty = broker_positions[sym].qty if sym in broker_positions else 0.0
            diff = broker_qty - local_qty
            if abs(diff) > qty_tol:
                qty_drifts[sym] = {
                    "local": local_qty,
                    "broker": broker_qty,
                    "diff": diff,
                }

        local_equity = local_session.current_equity if local_session is not None else broker_account.equity
        equity_diff = broker_account.equity - local_equity
        has_equity_drift = (
            local_session is not None and abs(equity_diff) > cash_tol
        )
        has_drift = bool(qty_drifts) or has_equity_drift

        await storage.replace_paper_positions(session_id, broker_positions, now_ts)

        if has_drift:
            if local_session is not None:
                new_peak = max(local_session.peak_equity, broker_account.equity)
                new_dd = (
                    max(0.0, (new_peak - broker_account.equity) / new_peak)
                    if new_peak > 0.0
                    else 0.0
                )
                synced_session = local_session.model_copy(
                    update={
                        "updated_at_utc": now_ts,
                        "current_equity": broker_account.equity,
                        "peak_equity": new_peak,
                        "current_drawdown": new_dd,
                    }
                )
                await storage.upsert_paper_session(synced_session)

            payload = {
                "session_id": session_id,
                "qty_drifts": qty_drifts,
                "local_equity": round(local_equity, 2),
                "broker_equity": round(broker_account.equity, 2),
                "equity_diff_usd": round(equity_diff, 2),
                "action": "synced_sqlite_to_broker",
            }
            if logger_agent is not None:
                await logger_agent.log(
                    agent="reconciler",
                    event_type="RECONCILIATION_DRIFT",
                    level="WARNING",
                    payload=payload,
                )
            else:
                await storage.log_event(
                    AgentEvent(
                        ts_utc=now_ts,
                        agent="reconciler",
                        level="WARNING",
                        event_type="RECONCILIATION_DRIFT",
                        payload=payload,
                    )
                )

            return ReconciliationReport(
                session_id=session_id,
                ts_utc=now_ts,
                has_drift=True,
                qty_drifts=qty_drifts,
                equity_diff_usd=equity_diff,
                local_equity=local_equity,
                broker_equity=broker_account.equity,
                synced_to_broker=True,
                notes="Drift detectado; SQLite WAL sincronizado con la verdad del bróker.",
            )

        return ReconciliationReport(
            session_id=session_id,
            ts_utc=now_ts,
            has_drift=False,
            qty_drifts={},
            equity_diff_usd=equity_diff,
            local_equity=local_equity,
            broker_equity=broker_account.equity,
            synced_to_broker=False,
            notes="Estado local consistente con el bróker.",
        )
