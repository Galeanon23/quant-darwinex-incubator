from __future__ import annotations

import asyncio
import logging
import lzma
import math
import struct
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

import dukascopy_python as dp
import httpx

from core.models import FXBidAskBar, ensure_utc
from core.mt5_clock import fx_trading_day_ny17, resample_fx_1h_to_d1_ny17

DUKASCOPY_BI5_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
TICK_RECORD_FORMAT = ">IIIff"
TICK_RECORD_SIZE = struct.calcsize(TICK_RECORD_FORMAT)


class TransientFetchError(RuntimeError):
    """Raised when an upstream market data server returns HTTP 429/503 or transient errors."""


def dukascopy_price_divisor(symbol: str) -> float:
    return 1000.0 if symbol.upper().endswith("JPY") else 100_000.0


def dukascopy_pip_factor(symbol: str) -> float:
    return 100.0 if symbol.upper().endswith("JPY") else 10_000.0


def build_dukascopy_bi5_url(symbol: str, dt_utc: datetime) -> str:
    """Builds exact Dukascopy hourly .bi5 tick URL with 0-indexed month (00..11)."""
    utc = ensure_utc(dt_utc)
    month_zero_based = utc.month - 1
    return (
        f"{DUKASCOPY_BI5_BASE_URL}/{symbol.upper()}/"
        f"{utc.year:04d}/{month_zero_based:02d}/{utc.day:02d}/{utc.hour:02d}h_ticks.bi5"
    )


def decode_dukascopy_tick_bytes(
    raw_bytes: bytes,
    symbol: str,
) -> list[tuple[int, float, float, float, float]]:
    """Decodes Dukascopy tick payload (LZMA-compressed or raw >IIIff records).

    Returns list of (ms_offset, ask_price, bid_price, ask_volume, bid_volume).
    """
    if not raw_bytes:
        return []

    payload = raw_bytes
    try:
        payload = lzma.decompress(raw_bytes)
    except lzma.LZMAError:
        if len(raw_bytes) % TICK_RECORD_SIZE != 0:
            raise

    if len(payload) % TICK_RECORD_SIZE != 0:
        raise ValueError(
            f"Corrupt Dukascopy tick payload length {len(payload)} for {symbol} "
            f"(not divisible by {TICK_RECORD_SIZE})."
        )

    divisor = dukascopy_price_divisor(symbol)
    ticks: list[tuple[int, float, float, float, float]] = []
    for offset in range(0, len(payload), TICK_RECORD_SIZE):
        ms_off, ask_int, bid_int, ask_vol, bid_vol = struct.unpack_from(
            TICK_RECORD_FORMAT, payload, offset
        )
        ticks.append(
            (
                int(ms_off),
                float(ask_int) / divisor,
                float(bid_int) / divisor,
                float(ask_vol),
                float(bid_vol),
            )
        )
    return ticks


async def fetch_dukascopy_hour_bi5(
    client: httpx.AsyncClient,
    symbol: str,
    dt_utc: datetime,
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> list[tuple[int, float, float, float, float]]:
    """Fetches one hourly .bi5 tick file with 503/429 quarantine via TransientFetchError."""
    utc = ensure_utc(dt_utc)
    url = build_dukascopy_bi5_url(symbol, utc)
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = await client.get(url)
        except httpx.HTTPError as exc:
            last_err = exc
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2**attempt))
                continue
            raise TransientFetchError(
                f"Network error fetching {url}: {exc}"
            ) from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = TransientFetchError(
                f"Transient HTTP {resp.status_code} for {symbol} at {utc.isoformat()} ({url})"
            )
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2**attempt))
                continue
            raise last_err

        if resp.status_code == 404:
            if fx_trading_day_ny17(utc).weekday() >= 5:
                return []
            raise TransientFetchError(
                f"Unexpected HTTP 404 during active session for {symbol} at {utc.isoformat()}"
            )

        if resp.status_code != 200:
            raise TransientFetchError(
                f"Unexpected HTTP {resp.status_code} for {symbol} at {utc.isoformat()}"
            )

        if not resp.content:
            return []

        return decode_dukascopy_tick_bytes(resp.content, symbol)

    raise TransientFetchError(f"Failed fetching {url}: {last_err}")


def _to_dukascopy_instrument(symbol: str) -> str:
    s = symbol.upper()
    if len(s) == 6:
        return f"{s[:3]}-{s[3:]}"
    return s


def _validate_and_merge_bid_ask(
    symbol: str,
    bid_candles: Sequence[dp.Candle],
    ask_candles: Sequence[dp.Candle],
    *,
    provider: str = "dukascopy",
) -> tuple[list[FXBidAskBar], int]:
    bid_map = {ensure_utc(c.timestamp): c for c in bid_candles}
    ask_map = {ensure_utc(c.timestamp): c for c in ask_candles}
    common_ts = sorted(set(bid_map.keys()) & set(ask_map.keys()))

    pip_factor = dukascopy_pip_factor(symbol)
    valid: list[FXBidAskBar] = []
    rejected = 0

    for ts in common_ts:
        b = bid_map[ts]
        a = ask_map[ts]
        vals = (
            b.open,
            b.high,
            b.low,
            b.close,
            a.open,
            a.high,
            a.low,
            a.close,
            b.volume,
            a.volume,
        )
        if not all(math.isfinite(v) for v in vals):
            rejected += 1
            continue
        if min(b.open, b.high, b.low, b.close, a.open, a.high, a.low, a.close) <= 0.0:
            rejected += 1
            continue
        if b.high < max(b.open, b.close) or b.low > min(b.open, b.close):
            rejected += 1
            continue
        if a.high < max(a.open, a.close) or a.low > min(a.open, a.close):
            rejected += 1
            continue
        if b.close > a.close or b.open > a.open:
            rejected += 1
            continue

        ask_high = max(a.high, b.high)
        ask_low = max(a.low, b.low)
        spread_pips = (a.close - b.close) * pip_factor

        valid.append(
            FXBidAskBar(
                symbol=symbol.upper(),
                timeframe="1h",
                ts_utc=ts,
                bid_open=float(b.open),
                bid_high=float(b.high),
                bid_low=float(b.low),
                bid_close=float(b.close),
                ask_open=float(a.open),
                ask_high=float(ask_high),
                ask_low=float(ask_low),
                ask_close=float(a.close),
                mid_open=0.5 * (float(b.open) + float(a.open)),
                mid_high=0.5 * (float(b.high) + float(ask_high)),
                mid_low=0.5 * (float(b.low) + float(ask_low)),
                mid_close=0.5 * (float(b.close) + float(a.close)),
                spread_pips=float(spread_pips),
                volume=max(0.0, 0.5 * (float(b.volume) + float(a.volume))),
                provider=provider,
            )
        )

    return valid, rejected


class DukascopyFXProvider:
    """Free historical FX Bid/Ask 1h provider with NY 17:00 D1 resampling."""

    def __init__(
        self,
        *,
        concurrency: int = 2,
        max_retries: int = 4,
        base_delay: float = 1.5,
    ) -> None:
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._max_retries = max_retries
        self._base_delay = base_delay

    def _fetch_side_sync(
        self,
        instrument: str,
        offer_side: dp.OfferSide,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[dp.Candle]:
        quiet_logger = logging.getLogger("dukascopy.quiet")
        quiet_logger.setLevel(logging.WARNING)
        quiet_logger.propagate = False

        all_candles: list[dp.Candle] = []
        cursor = start_utc
        while cursor < end_utc:
            chunk_end = min(end_utc, cursor + timedelta(days=730))
            batch = list(
                dp.fetch_candles(
                    instrument=instrument,
                    interval=1,
                    time_unit=dp.TimeUnit.HOUR,
                    offer_side=offer_side,
                    start=cursor,
                    end=chunk_end,
                    version=1,
                    logger=quiet_logger,
                )
            )
            all_candles.extend(batch)
            cursor = chunk_end
        return all_candles

    async def _fetch_side_with_retry(
        self,
        symbol: str,
        offer_side: dp.OfferSide,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[dp.Candle]:
        instrument = _to_dukascopy_instrument(symbol)
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._sem:
                    return await asyncio.to_thread(
                        self._fetch_side_sync,
                        instrument,
                        offer_side,
                        start_utc,
                        end_utc,
                    )
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(self._base_delay * (2**attempt))
                    continue
                raise TransientFetchError(
                    f"Dukascopy fetch failed for {symbol} ({offer_side.value}): {exc}"
                ) from exc
        raise TransientFetchError(f"Dukascopy fetch failed for {symbol}: {last_exc}")

    async def fetch_pair_1h_and_d1(
        self,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[list[FXBidAskBar], list[FXBidAskBar], int]:
        s_utc = ensure_utc(start_utc)
        e_utc = ensure_utc(end_utc)
        now_utc = datetime.now(timezone.utc)
        eff_end = min(e_utc, now_utc)

        bid_candles = await self._fetch_side_with_retry(
            symbol, dp.OfferSide.BID, s_utc, eff_end
        )
        ask_candles = await self._fetch_side_with_retry(
            symbol, dp.OfferSide.ASK, s_utc, eff_end
        )

        bars_1h, rejected = _validate_and_merge_bid_ask(
            symbol, bid_candles, ask_candles, provider="dukascopy"
        )
        bars_1d = resample_fx_1h_to_d1_ny17(bars_1h)
        return bars_1h, bars_1d, rejected
