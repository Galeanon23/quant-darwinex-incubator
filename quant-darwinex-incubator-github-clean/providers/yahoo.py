from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf
import yfinance.cache as yf_cache

from core.calendar import NY_TZ, is_us_rth
from core.models import Bar, ensure_utc
from providers.base import MarketDataProvider

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

YAHOO_1H_LIMIT_DAYS = 725
YAHOO_1H_LIMIT_NOTE = (
    "Cobertura 1h vía Yahoo acotada a ~2 años (máx. 725 días); "
    "requiere AlpacaFreeProvider o IBKR (Paso 4) para los 6 años completos."
)

_INTERVAL_MAP: dict[str, str] = {
    "1D": "1d",
    "1h": "1h",
}

_YF_CACHE_LOCK = threading.Lock()
_YF_CACHE_READY = False


def _init_yfinance_caches() -> None:
    global _YF_CACHE_READY
    if _YF_CACHE_READY:
        return
    with _YF_CACHE_LOCK:
        if _YF_CACHE_READY:
            return
        for getter in (
            yf_cache.get_tz_cache,
            yf_cache.get_cookie_cache,
            yf_cache.get_isin_cache,
        ):
            cache_obj = getter()
            cache_obj.initialise()
        _YF_CACHE_READY = True


class YahooFreeProvider(MarketDataProvider):
    name: str = "yahoo"

    def __init__(
        self,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _resolve_window(
        self,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[datetime, datetime, bool]:
        req_start = ensure_utc(start_utc)
        req_end = ensure_utc(end_utc)
        now_utc = ensure_utc(self._now_fn())
        effective_end = min(req_end, now_utc)

        if timeframe == "1h":
            cutoff = now_utc - timedelta(days=YAHOO_1H_LIMIT_DAYS)
            if req_start < cutoff:
                return cutoff, max(effective_end, cutoff + timedelta(hours=1)), True

        return req_start, max(effective_end, req_start + timedelta(hours=1)), False

    def get_fetch_notes(
        self,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[str]:
        _, _, clamped = self._resolve_window(timeframe, start_utc, end_utc)
        if timeframe == "1h" and clamped:
            return [YAHOO_1H_LIMIT_NOTE]
        return []

    async def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        if timeframe not in _INTERVAL_MAP:
            raise ValueError(f"Unsupported Yahoo timeframe: {timeframe}")

        await asyncio.to_thread(_init_yfinance_caches)
        eff_start, eff_end, _ = self._resolve_window(timeframe, start_utc, end_utc)
        return await asyncio.to_thread(
            self._download_sync,
            symbol,
            timeframe,
            eff_start,
            eff_end,
        )

    def _download_sync(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        interval = _INTERVAL_MAP[timeframe]
        df: pd.DataFrame | None = None
        for attempt in range(4):
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(
                    start=start_utc,
                    end=end_utc,
                    interval=interval,
                    auto_adjust=False,
                    actions=False,
                    prepost=False,
                )
                break
            except Exception as exc:
                if "locked" in str(exc).lower() and attempt < 3:
                    time.sleep(0.3 * (attempt + 1))
                    continue
                raise

        if df is None or df.empty:
            return []

        if isinstance(df.columns, pd.MultiIndex):
            df = df.copy()
            df.columns = df.columns.get_level_values(0)

        has_adj_close = "Adj Close" in df.columns
        bars: list[Bar] = []

        for idx, row in df.iterrows():
            raw_dt = pd.Timestamp(idx).to_pydatetime()
            if timeframe == "1D":
                ny_date = (
                    raw_dt.astimezone(NY_TZ).date()
                    if raw_dt.tzinfo is not None
                    else raw_dt.date()
                )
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
                aware_dt = (
                    raw_dt.astimezone(timezone.utc)
                    if raw_dt.tzinfo is not None
                    else raw_dt.replace(tzinfo=NY_TZ).astimezone(timezone.utc)
                )
                bar_ts = aware_dt.replace(microsecond=0)

            open_val = float(row["Open"])
            high_val = float(row["High"])
            low_val = float(row["Low"])
            close_val = float(row["Close"])
            volume_val = float(row["Volume"])

            if has_adj_close:
                raw_adj = float(row["Adj Close"])
                adj_val = raw_adj if math.isfinite(raw_adj) else close_val
            else:
                adj_val = close_val

            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe=timeframe,
                    ts_utc=bar_ts,
                    open=open_val,
                    high=high_val,
                    low=low_val,
                    close=close_val,
                    volume=volume_val,
                    adj_close=adj_val,
                    is_us_rth=is_us_rth(bar_ts, timeframe),
                    provider=self.name,
                )
            )

        return bars
