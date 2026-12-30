from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx

from core.calendar import NY_TZ, is_us_rth
from core.models import Bar, ensure_utc, format_utc_iso, parse_utc_iso
from providers.base import MarketDataProvider

_ALPACA_TIMEFRAME_MAP: dict[str, str] = {
    "1D": "1Day",
    "1h": "1Hour",
}


class AlpacaFreeProvider(MarketDataProvider):
    name: str = "alpaca"

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        base_url: str = "https://data.alpaca.markets/v2",
        *,
        max_retries: int = 5,
        backoff_base_seconds: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not secret_key:
            raise ValueError("Alpaca API key and secret key are required.")
        self._api_key = api_key.strip()
        self._secret_key = secret_key.strip()
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._secret_key,
            "Accept": "application/json",
        }

    async def _request_page(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        for attempt in range(self._max_retries + 1):
            response = await client.get(url, params=params, headers=self._headers())
            if response.status_code == 429 or response.status_code in {502, 503, 504}:
                if attempt >= self._max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else self._backoff_base * (2**attempt)
                )
                await asyncio.sleep(delay)
                continue

            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data

        raise RuntimeError("Exhausted retries contacting Alpaca Market Data API.")

    async def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        if timeframe not in _ALPACA_TIMEFRAME_MAP:
            raise ValueError(f"Unsupported Alpaca timeframe: {timeframe}")

        req_start = ensure_utc(start_utc)
        req_end = ensure_utc(end_utc)
        url = f"{self._base_url}/stocks/{symbol}/bars"

        base_params: dict[str, Any] = {
            "timeframe": _ALPACA_TIMEFRAME_MAP[timeframe],
            "start": format_utc_iso(req_start),
            "end": format_utc_iso(req_end),
            "limit": 10000,
            "adjustment": "split",
            "feed": "iex",
            "sort": "asc",
        }

        if self._external_client is not None:
            return await self._paginate(
                self._external_client, url, base_params, symbol, timeframe
            )

        async with httpx.AsyncClient(timeout=30.0) as client:
            return await self._paginate(client, url, base_params, symbol, timeframe)

    async def _paginate(
        self,
        client: httpx.AsyncClient,
        url: str,
        base_params: dict[str, Any],
        symbol: str,
        timeframe: str,
    ) -> list[Bar]:
        bars: list[Bar] = []
        page_token: str | None = None

        while True:
            params = dict(base_params)
            if page_token:
                params["page_token"] = page_token

            payload = await self._request_page(client, url, params)
            raw_items = payload.get("bars") or []

            for item in raw_items:
                parsed_ts = parse_utc_iso(str(item["t"]))
                if timeframe == "1D":
                    ny_date = parsed_ts.astimezone(NY_TZ).date()
                    bar_ts = datetime(
                        ny_date.year,
                        ny_date.month,
                        ny_date.day,
                        0,
                        0,
                        0,
                        tzinfo=timezone.utc,
                    )
                else:
                    bar_ts = parsed_ts.replace(microsecond=0)

                close_val = float(item["c"])
                bars.append(
                    Bar(
                        symbol=symbol,
                        timeframe=timeframe,
                        ts_utc=bar_ts,
                        open=float(item["o"]),
                        high=float(item["h"]),
                        low=float(item["l"]),
                        close=close_val,
                        volume=float(item["v"]),
                        adj_close=close_val,
                        is_us_rth=is_us_rth(bar_ts, timeframe),
                        provider=self.name,
                    )
                )

            next_token = payload.get("next_page_token")
            if not next_token:
                break
            page_token = str(next_token)

        return bars
