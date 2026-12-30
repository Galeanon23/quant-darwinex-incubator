from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from config.settings import Settings, get_settings
from core.storage import SQLiteStorage
from runtime.orchestrator import compute_incubation_readiness

APP_VERSION = "0.7.0"
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "dashboard.html"


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    storage = SQLiteStorage(active_settings.DB_PATH)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await storage.initialize()
        yield

    application = FastAPI(
        title=active_settings.PROJECT_NAME,
        version=APP_VERSION,
        lifespan=lifespan,
    )

    def _render_dashboard() -> HTMLResponse:
        if not DASHBOARD_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="Dashboard template not found.")
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @application.get("/", response_class=HTMLResponse)
    async def root_dashboard() -> HTMLResponse:
        return _render_dashboard()

    @application.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_alias() -> HTMLResponse:
        return _render_dashboard()

    @application.get("/health")
    async def health() -> dict[str, Any]:
        await storage.initialize()
        journal_mode = await storage.get_journal_mode()
        return {
            "status": "ok",
            "project": active_settings.PROJECT_NAME,
            "version": APP_VERSION,
            "sqlite_journal_mode": journal_mode,
            "wal_enabled": journal_mode == "wal",
        }

    @application.get("/api/v1/data/coverage")
    async def data_coverage() -> dict[str, Any]:
        await storage.initialize()
        summary = await storage.get_coverage_summary()
        return {
            "project": active_settings.PROJECT_NAME,
            "count": len(summary),
            "coverage": summary,
        }

    @application.get("/api/v1/fx/coverage")
    async def fx_coverage() -> dict[str, Any]:
        await storage.initialize()
        summary = await storage.get_fx_coverage_summary()
        return {
            "project": active_settings.PROJECT_NAME,
            "version": APP_VERSION,
            **summary,
        }

    @application.get("/api/v1/validations/latest")
    async def latest_validations() -> dict[str, Any]:
        await storage.initialize()
        items = await storage.get_latest_validations()
        return {
            "project": active_settings.PROJECT_NAME,
            "count": len(items),
            "validations": items,
        }

    @application.get("/api/v1/validations/{val_id}")
    async def validation_detail(val_id: str) -> dict[str, Any]:
        await storage.initialize()
        detail = await storage.get_validation_detail(val_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Validation '{val_id}' not found.")
        return detail

    @application.get("/api/v1/validations/{val_id}/series")
    async def validation_series(val_id: str) -> dict[str, Any]:
        await storage.initialize()
        series = await storage.get_validation_series(val_id)
        if series is None:
            raise HTTPException(status_code=404, detail=f"Validation series '{val_id}' not found.")
        return series

    @application.get("/api/v1/paper/status")
    async def paper_status(strategy: str | None = None) -> dict[str, Any]:
        await storage.initialize()
        session = await storage.get_latest_paper_session(strategy_name=strategy)
        target_strategy = strategy or (session.strategy_name if session is not None else "mean_reversion_1d")
        verdict = await storage.get_latest_validation_verdict(target_strategy) or "NO-GO"
        readiness = await compute_incubation_readiness(target_strategy, storage, active_settings)

        positions_list: list[dict[str, Any]] = []
        snapshots: list[dict[str, Any]] = []
        recent_orders: list[dict[str, Any]] = []
        if session is not None:
            pos_map = await storage.get_paper_positions(session.session_id)
            positions_list = [p.model_dump(mode="json") for p in pos_map.values()]
            snapshots = (await storage.get_paper_equity_snapshots(session.session_id))[-60:]
            recent_orders = (await storage.get_paper_orders(session.session_id))[-20:]

        live_paper_allowed = (not active_settings.REQUIRE_GO_VERDICT) or (verdict == "GO")
        return {
            "project": active_settings.PROJECT_NAME,
            "configured_broker_mode": active_settings.BROKER_MODE,
            "require_go_verdict": active_settings.REQUIRE_GO_VERDICT,
            "gatekeeper_lock": {
                "strategy_name": target_strategy,
                "step3_verdict": verdict,
                "live_paper_allowed": live_paper_allowed,
                "blocked_brokers": [] if live_paper_allowed else ["ibkr_paper", "mt5_zmq"],
            },
            "latest_session": session.model_dump(mode="json") if session is not None else None,
            "positions": positions_list,
            "recent_orders": recent_orders,
            "equity_snapshots": snapshots,
            "incubation_readiness": readiness.model_dump(mode="json"),
        }

    @application.get("/api/v1/paper/kill-switches")
    async def paper_kill_switches(
        session_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        await storage.initialize()
        events = await storage.get_kill_switch_events(
            session_id=session_id,
            limit=max(1, min(limit, 500)),
        )
        return {
            "project": active_settings.PROJECT_NAME,
            "count": len(events),
            "events": events,
        }

    return application


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "api.app:app",
        host=cfg.FASTAPI_HOST,
        port=cfg.FASTAPI_PORT,
        reload=False,
    )
