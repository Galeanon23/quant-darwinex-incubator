from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from agents.base import BaseAgent
from config.settings import Settings
from core.models import Bar, ensure_utc
from providers.alpaca import AlpacaFreeProvider
from providers.base import MarketDataProvider
from providers.yahoo import YahooFreeProvider


def build_provider(settings: Settings) -> MarketDataProvider:
    if settings.resolved_provider == "alpaca":
        if not settings.ALPACA_API_KEY or not settings.ALPACA_SECRET_KEY:
            raise ValueError(
                "DATA_PROVIDER='alpaca' requires ALPACA_API_KEY and ALPACA_SECRET_KEY."
            )
        return AlpacaFreeProvider(
            api_key=settings.ALPACA_API_KEY,
            secret_key=settings.ALPACA_SECRET_KEY,
            base_url=settings.ALPACA_DATA_BASE_URL,
        )
    return YahooFreeProvider()


class ScoutAgent(BaseAgent):
    def __init__(
        self,
        settings: Settings,
        provider: MarketDataProvider | None = None,
        max_concurrency: int = 3,
    ) -> None:
        super().__init__(name="scout")
        self._settings = settings
        self.provider: MarketDataProvider = provider or build_provider(settings)
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def fetch_series(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[list[Bar], list[str]]:
        req_start = ensure_utc(start_utc)
        req_end = ensure_utc(end_utc)
        async with self._semaphore:
            bars = await self.provider.fetch_bars(symbol, timeframe, req_start, req_end)
            notes = self.provider.get_fetch_notes(timeframe, req_start, req_end)
            return bars, notes

    async def fetch_universe(
        self,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> dict[tuple[str, str], tuple[list[Bar], list[str]]]:
        resolved_end = ensure_utc(end_utc or datetime.now(timezone.utc))
        resolved_start = ensure_utc(
            start_utc
            or (resolved_end - timedelta(days=int(self._settings.HISTORY_YEARS * 365.25)))
        )

        pairs = [
            (symbol, timeframe)
            for symbol in self._settings.UNIVERSE
            for timeframe in self._settings.TIMEFRAMES
        ]

        async def _worker(
            sym: str, tf: str
        ) -> tuple[tuple[str, str], tuple[list[Bar], list[str]]]:
            result = await self.fetch_series(sym, tf, resolved_start, resolved_end)
            return (sym, tf), result

        results = await asyncio.gather(*(_worker(sym, tf) for sym, tf in pairs))
        return dict(results)
