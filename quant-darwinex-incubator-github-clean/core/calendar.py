from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
RTH_OPEN = time(9, 30)
RTH_CLOSE = time(16, 0)


def to_ny_time(ts_utc: datetime) -> datetime:
    aware_utc = (
        ts_utc.replace(tzinfo=timezone.utc)
        if ts_utc.tzinfo is None
        else ts_utc.astimezone(timezone.utc)
    )
    return aware_utc.astimezone(NY_TZ)


def trading_date_ny(ts_utc: datetime) -> date:
    aware_utc = (
        ts_utc.replace(tzinfo=timezone.utc)
        if ts_utc.tzinfo is None
        else ts_utc.astimezone(timezone.utc)
    )
    if (
        aware_utc.hour == 0
        and aware_utc.minute == 0
        and aware_utc.second == 0
        and aware_utc.microsecond == 0
    ):
        return aware_utc.date()
    return aware_utc.astimezone(NY_TZ).date()


def is_us_rth(ts_utc: datetime, timeframe: str) -> bool:
    aware_utc = (
        ts_utc.replace(tzinfo=timezone.utc)
        if ts_utc.tzinfo is None
        else ts_utc.astimezone(timezone.utc)
    )
    tf = timeframe.strip()

    if tf == "1D":
        if (
            aware_utc.hour == 0
            and aware_utc.minute == 0
            and aware_utc.second == 0
            and aware_utc.microsecond == 0
        ):
            return aware_utc.weekday() < 5
        return aware_utc.astimezone(NY_TZ).weekday() < 5

    if tf == "1h":
        ny_dt = aware_utc.astimezone(NY_TZ)
        if ny_dt.weekday() >= 5:
            return False
        local_clock = time(ny_dt.hour, ny_dt.minute, ny_dt.second, ny_dt.microsecond)
        return RTH_OPEN <= local_clock < RTH_CLOSE

    raise ValueError(f"Unsupported timeframe: {timeframe}")


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def is_nyse_friday_holiday(d: date) -> bool:
    if d.weekday() != 4:
        return False
    good_friday = _easter_sunday(d.year) - timedelta(days=2)
    if d == good_friday:
        return True
    if d.month == 1 and d.day == 1:
        return True
    if d.year >= 2022 and d.month == 6 and d.day in {18, 19}:
        juneteenth = date(d.year, 6, 19)
        if d == juneteenth or (juneteenth.weekday() == 5 and d.day == 18):
            return True
    if d.month == 7 and d.day in {3, 4}:
        july4 = date(d.year, 7, 4)
        if d == july4 or (july4.weekday() == 5 and d.day == 3):
            return True
    if d.month == 12 and d.day in {24, 25}:
        xmas = date(d.year, 12, 25)
        if d == xmas or (xmas.weekday() == 5 and d.day == 24):
            return True
    return False


def is_us_weekly_close(d: date) -> bool:
    wd = d.weekday()
    if wd == 4:
        return not is_nyse_friday_holiday(d)
    if wd == 3:
        return is_nyse_friday_holiday(d + timedelta(days=1))
    return False
