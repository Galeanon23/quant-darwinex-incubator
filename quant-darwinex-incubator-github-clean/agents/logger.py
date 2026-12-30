from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Literal

from agents.base import BaseAgent
from core.models import AgentEvent, format_utc_iso
from core.storage import SQLiteStorage


class LoggerAgent(BaseAgent):
    def __init__(
        self,
        storage: SQLiteStorage,
        *,
        console: bool = True,
    ) -> None:
        super().__init__(name="logger")
        self._storage = storage
        self._console = console
        self._logger = logging.getLogger("quant_incubator")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    async def log(
        self,
        *,
        agent: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
    ) -> AgentEvent:
        event = AgentEvent(
            ts_utc=datetime.now(timezone.utc),
            agent=agent,
            level=level,
            event_type=event_type,
            payload=payload or {},
        )
        await self._storage.log_event(event)
        if self._console:
            compact_payload = json.dumps(event.payload, ensure_ascii=False, default=str)
            line = (
                f"[{format_utc_iso(event.ts_utc)}] [{event.level}] "
                f"[{event.agent}] {event.event_type} {compact_payload}"
            )
            log_level = getattr(logging, level, logging.INFO)
            self._logger.log(log_level, line)
        return event
