from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from config.settings import CFTCMarketSpec, FX_CFTC_MARKET_MAP_DEFAULT
from core.models import CFTCTFFRecord, ensure_utc

NY_TZ = ZoneInfo("America/New_York")
CFTC_TFF_SOCRATA_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
SEMIWEEKLY_START_DATE = date(2026, 12, 16)
SHUTDOWN_2025_START = date(2025, 9, 24)
SHUTDOWN_2025_END = date(2025, 11, 12)
SHUTDOWN_2025_RELEASE_UTC = datetime(2025, 11, 19, 20, 30, 0, tzinfo=timezone.utc)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    delta = (weekday - first.weekday()) % 7
    return first + timedelta(days=delta + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    next_m = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = next_m - timedelta(days=1)
    delta = (last.weekday() - weekday) % 7
    return last - timedelta(days=delta)


def _observed_fixed_holiday(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def us_federal_holidays(year: int) -> set[date]:
    """Deterministic US federal holiday set (observed) for CFTC release scheduling."""
    holidays: set[date] = set()
    for yr in (year - 1, year, year + 1):
        holidays.add(_observed_fixed_holiday(date(yr, 1, 1)))
        holidays.add(_nth_weekday_of_month(yr, 1, 0, 3))
        holidays.add(_nth_weekday_of_month(yr, 2, 0, 3))
        holidays.add(_last_weekday_of_month(yr, 5, 0))
        if yr >= 2021:
            holidays.add(_observed_fixed_holiday(date(yr, 6, 19)))
        holidays.add(_observed_fixed_holiday(date(yr, 7, 4)))
        holidays.add(_nth_weekday_of_month(yr, 9, 0, 1))
        holidays.add(_nth_weekday_of_month(yr, 10, 0, 2))
        holidays.add(_observed_fixed_holiday(date(yr, 11, 11)))
        holidays.add(_nth_weekday_of_month(yr, 11, 3, 4))
        holidays.add(_observed_fixed_holiday(date(yr, 12, 25)))
    return holidays


def _next_non_holiday_weekday(d: date, holidays: set[date]) -> date:
    cur = d
    while cur.weekday() >= 5 or cur in holidays:
        cur += timedelta(days=1)
    return cur


def _to_1530_et_utc(release_date: date) -> datetime:
    ny_dt = datetime(
        release_date.year,
        release_date.month,
        release_date.day,
        15,
        30,
        0,
        tzinfo=NY_TZ,
    )
    return ny_dt.astimezone(timezone.utc)


def compute_cftc_release_schedule(report_date: date) -> tuple[datetime, datetime]:
    """Returns (scheduled_release_utc, available_ts_utc) with holiday & 2025 shutdown rules."""
    holidays = us_federal_holidays(report_date.year)

    if report_date < SEMIWEEKLY_START_DATE:
        week_monday = report_date - timedelta(days=report_date.weekday())
        release_friday = week_monday + timedelta(days=4)
        week_days = {week_monday + timedelta(days=i) for i in range(5)}
        if week_days & holidays:
            shifted_monday = week_monday + timedelta(days=7)
            release_day = _next_non_holiday_weekday(shifted_monday, holidays)
        else:
            release_day = release_friday
        scheduled_utc = _to_1530_et_utc(release_day)
    else:
        if report_date.weekday() == 0:
            candidate = report_date + timedelta(days=2)
        elif report_date.weekday() == 2:
            candidate = report_date + timedelta(days=2)
        else:
            candidate = report_date + timedelta(days=2)
        release_day = _next_non_holiday_weekday(candidate, holidays)
        scheduled_utc = _to_1530_et_utc(release_day)

    available_utc = scheduled_utc
    if SHUTDOWN_2025_START <= report_date <= SHUTDOWN_2025_END:
        available_utc = max(scheduled_utc, SHUTDOWN_2025_RELEASE_UTC)

    return scheduled_utc, available_utc


def compute_cftc_release_utc(report_date: date) -> datetime:
    """Returns exact effective UTC availability timestamp for a CFTC TFF report_date."""
    _, available_utc = compute_cftc_release_schedule(report_date)
    return available_utc


def map_cftc_signal_to_mt5(
    cftc_code: str,
    delta_f_star: float,
    market_map: Mapping[str, CFTCMarketSpec] | None = None,
) -> tuple[str, float]:
    """Maps a CME CFTC code and FX-futures flow signal to MT5 pair orientation via phi."""
    normalized_code = str(cftc_code).strip().zfill(6)
    mapping = market_map or FX_CFTC_MARKET_MAP_DEFAULT
    for symbol, spec in mapping.items():
        if spec.code == normalized_code:
            return symbol, float(spec.phi) * float(delta_f_star)
    raise ValueError(f"Unknown CFTC contract market code: {cftc_code}")


def get_latest_available_cftc(
    records: Sequence[CFTCTFFRecord],
    as_of_utc: datetime,
) -> CFTCTFFRecord | None:
    """Strict point-in-time query returning latest record with available_ts_utc <= as_of_utc."""
    cutoff = ensure_utc(as_of_utc)
    eligible = [r for r in records if r.available_ts_utc <= cutoff]
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r.available_ts_utc, r.report_date))
    return eligible[-1]


def resample_cftc_weekly_fri(
    records: Sequence[CFTCTFFRecord],
) -> list[dict[str, Any]]:
    """Collapses CFTC TFF records onto a uniform weekly Friday (W-FRI, 22:00 UTC) grid.

    For each Friday cutoff, picks the latest record with available_ts_utc < Friday 22:00 UTC
    before computing rolling 52-week mean Open Interest, immunizing against the Dec 16, 2026
    semi-weekly cadence shift and preventing holiday/shutdown look-ahead.
    """
    if not records:
        return []

    by_code: dict[str, list[CFTCTFFRecord]] = {}
    for rec in records:
        by_code.setdefault(rec.cftc_contract_market_code, []).append(rec)

    output: list[dict[str, Any]] = []
    for code in sorted(by_code.keys()):
        code_recs = sorted(
            by_code[code],
            key=lambda r: (r.available_ts_utc, r.report_date),
        )
        first_dt = code_recs[0].available_ts_utc
        last_dt = code_recs[-1].available_ts_utc

        first_d = first_dt.date()
        first_fri = first_d + timedelta(days=(4 - first_d.weekday()) % 7)
        if datetime(first_fri.year, first_fri.month, first_fri.day, 22, 0, tzinfo=timezone.utc) <= first_dt:
            first_fri += timedelta(days=7)

        last_d = last_dt.date()
        last_fri = last_d + timedelta(days=(4 - last_d.weekday()) % 7)
        if datetime(last_fri.year, last_fri.month, last_fri.day, 22, 0, tzinfo=timezone.utc) <= last_dt:
            last_fri += timedelta(days=7)

        weekly_rows: list[dict[str, Any]] = []
        oi_history: list[int] = []
        cur_fri = first_fri
        cursor = 0
        latest_rec: CFTCTFFRecord | None = None

        while cur_fri <= last_fri:
            cutoff_utc = datetime(
                cur_fri.year, cur_fri.month, cur_fri.day, 22, 0, 0, tzinfo=timezone.utc
            )
            while cursor < len(code_recs) and code_recs[cursor].available_ts_utc < cutoff_utc:
                latest_rec = code_recs[cursor]
                cursor += 1

            if latest_rec is not None:
                oi_history.append(int(latest_rec.open_interest_all))
                win = oi_history[-52:]
                oi_52w_mean = sum(win) / float(len(win))
                dealer_net = (
                    int(latest_rec.dealer_positions_long_all)
                    - int(latest_rec.dealer_positions_short_all)
                )
                prev_dealer_net = (
                    weekly_rows[-1]["dealer_net"] if weekly_rows else dealer_net
                )
                delta_dealer_net = dealer_net - prev_dealer_net
                delta_f_star = (
                    (float(delta_dealer_net) / oi_52w_mean) * 100.0
                    if oi_52w_mean > 0.0
                    else 0.0
                )
                weekly_rows.append(
                    {
                        "friday_date": cur_fri.isoformat(),
                        "cutoff_utc": cutoff_utc,
                        "cftc_contract_market_code": latest_rec.cftc_contract_market_code,
                        "symbol": latest_rec.symbol,
                        "report_date": latest_rec.report_date,
                        "market_name": latest_rec.market_name,
                        "open_interest_all": int(latest_rec.open_interest_all),
                        "dealer_positions_long_all": int(latest_rec.dealer_positions_long_all),
                        "dealer_positions_short_all": int(latest_rec.dealer_positions_short_all),
                        "dealer_net": dealer_net,
                        "delta_dealer_net": delta_dealer_net,
                        "oi_52w_mean": oi_52w_mean,
                        "delta_f_star": delta_f_star,
                        "available_ts_utc": latest_rec.available_ts_utc,
                    }
                )
            cur_fri += timedelta(days=7)

        output.extend(weekly_rows)

    return output


class CFTCTFFProvider:
    """Async Socrata client for CFTC Traders in Financial Futures (Futures Only)."""

    def __init__(
        self,
        *,
        base_url: str = CFTC_TFF_SOCRATA_URL,
        market_map: Mapping[str, CFTCMarketSpec] | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        self._base_url = base_url
        self._market_map = dict(market_map or FX_CFTC_MARKET_MAP_DEFAULT)
        self._code_to_symbol = {spec.code: sym for sym, spec in self._market_map.items()}
        self._timeout = timeout_seconds
        self._max_retries = max_retries

    async def fetch_records(
        self,
        *,
        start_date: str = "2017-01-01",
        end_date: str = "2026-12-28",
    ) -> list[CFTCTFFRecord]:
        codes_sql = ", ".join(f"'{code}'" for code in sorted(self._code_to_symbol.keys()))
        where_clause = (
            f"cftc_contract_market_code in ({codes_sql}) "
            f"AND report_date_as_yyyy_mm_dd >= '{start_date}T00:00:00.000' "
            f"AND report_date_as_yyyy_mm_dd <= '{end_date}T23:59:59.999'"
        )

        limit = 50_000
        offset = 0
        raw_items: list[dict[str, Any]] = []

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            headers={"User-Agent": "quant-darwinex-incubator/0.7"},
        ) as client:
            while True:
                params = {
                    "$where": where_clause,
                    "$order": "report_date_as_yyyy_mm_dd ASC",
                    "$limit": str(limit),
                    "$offset": str(offset),
                }
                batch = await self._get_page(client, params)
                if not batch:
                    break
                raw_items.extend(batch)
                if len(batch) < limit:
                    break
                offset += limit

        dedup: dict[tuple[str, str], CFTCTFFRecord] = {}
        for item in raw_items:
            raw_code = str(item.get("cftc_contract_market_code", "")).strip().zfill(6)
            symbol = self._code_to_symbol.get(raw_code)
            if symbol is None:
                continue

            raw_dt = str(item.get("report_date_as_yyyy_mm_dd", ""))[:10]
            if len(raw_dt) != 10:
                continue
            rep_d = date.fromisoformat(raw_dt)
            sched_utc, avail_utc = compute_cftc_release_schedule(rep_d)

            rec = CFTCTFFRecord(
                cftc_contract_market_code=raw_code,
                symbol=symbol,
                report_date=raw_dt,
                market_name=str(item.get("market_and_exchange_names", "")).strip(),
                open_interest_all=item.get("open_interest_all", 0),
                dealer_positions_long_all=item.get("dealer_positions_long_all", 0),
                dealer_positions_short_all=item.get("dealer_positions_short_all", 0),
                scheduled_release_utc=sched_utc,
                available_ts_utc=avail_utc,
            )
            dedup[(raw_code, raw_dt)] = rec

        return sorted(
            dedup.values(),
            key=lambda r: (r.cftc_contract_market_code, r.report_date),
        )

    async def _get_page(
        self,
        client: httpx.AsyncClient,
        params: dict[str, str],
    ) -> list[dict[str, Any]]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await client.get(self._base_url, params=params)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt < self._max_retries:
                        await asyncio.sleep(1.0 * (2**attempt))
                        continue
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, list) else []
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue
                raise RuntimeError(f"CFTC Socrata fetch failed: {exc}") from exc
        raise RuntimeError(f"CFTC Socrata fetch failed: {last_exc}")
