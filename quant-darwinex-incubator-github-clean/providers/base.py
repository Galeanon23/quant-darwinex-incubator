from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from core.models import Bar


class MarketDataProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        raise NotImplementedError

    def get_fetch_notes(
        self,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[str]:
        return []
