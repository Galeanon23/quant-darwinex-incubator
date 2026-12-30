from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from core.models import FXBidAskBar, ensure_utc

NY_TZ = ZoneInfo("America/New_York")
LONDON_TZ = ZoneInfo("Europe/London")


def darwinex_mt5_utc_offset_hours(ts_utc: datetime) -> int:
    """Dynamic UTC offset of Darwinex MT5 server anchored to 17:00 America/New_York.

    Returns +2 during US winter (EST, UTC-5) and +3 during US summer (EDT, UTC-4).
    """
    utc_dt = ensure_utc(ts_utc)
    ny_dt = utc_dt.astimezone(NY_TZ)
    offset = ny_dt.utcoffset()
    ny_offset_h = int(round(offset.total_seconds() / 3600.0)) if offset is not None else -5
    return ny_offset_h + 7


def london_fix_to_utc(trade_date: date) -> datetime:
    """Converts the 16:00:00 Europe/London WM/Refinitiv Fix on trade_date to UTC."""
    lon_dt = datetime(
        trade_date.year,
        trade_date.month,
        trade_date.day,
        16,
        0,
        0,
        tzinfo=LONDON_TZ,
    )
    return lon_dt.astimezone(timezone.utc)


def london_fix_to_mt5_server_hour(trade_date: date) -> int:
    """Returns the Darwinex MT5 server hour corresponding to 16:00 Europe/London.

    Normally 18, shifting to 19 during US/UK spring and autumn DST mismatch weeks.
    """
    fix_utc = london_fix_to_utc(trade_date)
    mt5_offset = darwinex_mt5_utc_offset_hours(fix_utc)
    return (fix_utc.hour + mt5_offset) % 24


def normalize_mt5_timestamp(
    epoch_seconds: int,
    source_fn: Literal["copy_rates", "symbol_info_tick", "copy_ticks"],
) -> datetime:
    """Normalizes MetaTrader5 epoch timestamps per API function semantics.

    - copy_rates / symbol_info_tick arrive as naive Darwinex server epoch seconds
      (America/New_York + 7h) and are converted cleanly to UTC-aware datetime.
    - copy_ticks arrive in true UTC epoch seconds and are converted directly.
    """
    if source_fn == "copy_ticks":
        return datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc)

    if source_fn in ("copy_rates", "symbol_info_tick"):
        server_wall = datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc).replace(
            tzinfo=None
        )
        ny_wall = server_wall - timedelta(hours=7)
        ny_aware = ny_wall.replace(tzinfo=NY_TZ)
        return ny_aware.astimezone(timezone.utc)

    raise ValueError(f"Unsupported MT5 source_fn: {source_fn}")


def fx_trading_day_ny17(ts_utc: datetime) -> date:
    """Maps a UTC timestamp to its FX trading session date with 17:00 NY rollover.

    Timestamps from 17:00:00 NY on day d through 16:59:59 NY on day d+1 belong to
    the session closing on date d+1 (Sunday 17:00 NY folds into Monday).
    """
    ny_dt = ensure_utc(ts_utc).astimezone(NY_TZ)
    if ny_dt.hour >= 17:
        return ny_dt.date() + timedelta(days=1)
    return ny_dt.date()


def fx_session_close_utc(trade_day: date) -> datetime:
    """Returns exact UTC close timestamp (17:00 America/New_York) for a trading day."""
    close_ny = datetime(
        trade_day.year,
        trade_day.month,
        trade_day.day,
        17,
        0,
        0,
        tzinfo=NY_TZ,
    )
    return close_ny.astimezone(timezone.utc)


def _pip_factor(symbol: str) -> float:
    return 100.0 if symbol.upper().endswith("JPY") else 10_000.0


def resample_fx_1h_to_d1_ny17(bars_1h: Sequence[FXBidAskBar]) -> list[FXBidAskBar]:
    """Resamples 1h Bid/Ask FX bars into NY 17:00 D1 bars with zero Sunday ghosts.

    Weekend closed-market timestamps (Friday >= 17:00 NY through Sunday < 17:00 NY)
    are excluded so normal weeks yield exactly 5 D1 sessions (Monday..Friday),
    closing at 22:00 UTC in EST and 21:00 UTC in EDT.
    """
    if not bars_1h:
        return []

    ordered = sorted(bars_1h, key=lambda b: b.ts_utc)
    grouped: OrderedDict[date, list[FXBidAskBar]] = OrderedDict()

    for bar in ordered:
        session_day = fx_trading_day_ny17(bar.ts_utc)
        if session_day.weekday() >= 5:
            continue
        grouped.setdefault(session_day, []).append(bar)

    daily_bars: list[FXBidAskBar] = []
    for session_day, group in grouped.items():
        first = group[0]
        last = group[-1]
        symbol = first.symbol
        close_utc = fx_session_close_utc(session_day)

        bid_open = first.bid_open
        bid_high = max(b.bid_high for b in group)
        bid_low = min(b.bid_low for b in group)
        bid_close = last.bid_close

        ask_open = first.ask_open
        ask_high = max(b.ask_high for b in group)
        ask_low = min(b.ask_low for b in group)
        ask_close = last.ask_close

        mid_open = 0.5 * (bid_open + ask_open)
        mid_high = 0.5 * (bid_high + ask_high)
        mid_low = 0.5 * (bid_low + ask_low)
        mid_close = 0.5 * (bid_close + ask_close)

        avg_spread_pips = sum(b.spread_pips for b in group) / float(len(group))
        if avg_spread_pips <= 0.0 and ask_close >= bid_close:
            avg_spread_pips = (ask_close - bid_close) * _pip_factor(symbol)

        daily_bars.append(
            FXBidAskBar(
                symbol=symbol,
                timeframe="1D",
                ts_utc=close_utc,
                bid_open=bid_open,
                bid_high=bid_high,
                bid_low=bid_low,
                bid_close=bid_close,
                ask_open=ask_open,
                ask_high=ask_high,
                ask_low=ask_low,
                ask_close=ask_close,
                mid_open=mid_open,
                mid_high=mid_high,
                mid_low=mid_low,
                mid_close=mid_close,
                spread_pips=avg_spread_pips,
                volume=sum(b.volume for b in group),
                provider=first.provider,
            )
        )

    return daily_bars
