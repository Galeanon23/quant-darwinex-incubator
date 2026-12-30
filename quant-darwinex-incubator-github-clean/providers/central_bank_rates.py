from __future__ import annotations

import asyncio
import csv
import io
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import httpx
from curl_cffi import requests as cf_requests

from core.models import FXShortRatePoint


@dataclass(frozen=True)
class RateFetchResult:
    currency: str
    points: list[FXShortRatePoint]
    source_used: str
    notes: str = ""


def next_business_day(d: date) -> date:
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _fetch_text_cf_sync(url: str, timeout: float = 25.0) -> tuple[int, str]:
    resp = cf_requests.get(url, impersonate="chrome", timeout=timeout)
    return int(resp.status_code), resp.text


async def fetch_text_resilient(
    url: str,
    *,
    prefer_browser_tls: bool = False,
    timeout: float = 25.0,
    max_retries: int = 3,
) -> str:
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            if prefer_browser_tls:
                status, text = await asyncio.to_thread(_fetch_text_cf_sync, url, timeout)
                if status == 200 and text.strip():
                    return text
                raise RuntimeError(f"HTTP {status} via curl_cffi for {url}")

            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            ) as client:
                resp = await client.get(url)
                if resp.status_code == 200 and resp.text.strip():
                    return resp.text
                if resp.status_code in (403, 429, 503):
                    status, text = await asyncio.to_thread(_fetch_text_cf_sync, url, timeout)
                    if status == 200 and text.strip():
                        return text
                resp.raise_for_status()
        except Exception as exc:
            last_err = exc
            if not prefer_browser_tls:
                try:
                    status, text = await asyncio.to_thread(_fetch_text_cf_sync, url, timeout)
                    if status == 200 and text.strip():
                        return text
                except Exception as cf_exc:
                    last_err = cf_exc
            if attempt < max_retries:
                await asyncio.sleep(1.0 * (2**attempt))
                continue
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def parse_fred_csv(text: str, start_date: str, end_date: str) -> dict[str, float]:
    out: dict[str, float] = {}
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    header_seen = False
    for row in reader:
        if len(row) < 2:
            continue
        if not header_seen:
            header_seen = True
            if not row[0][:4].isdigit():
                continue
        obs = row[0].strip()[:10]
        raw_val = row[1].strip()
        if not obs or raw_val in ("", ".", "NA", "NaN"):
            continue
        if obs < start_date or obs > end_date:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            out[obs] = val / 100.0
    return out


def _build_rate_points(
    currency: str,
    values: dict[str, float],
    rate_name: str,
    source: str,
) -> list[FXShortRatePoint]:
    points: list[FXShortRatePoint] = []
    for obs in sorted(values.keys()):
        d = date.fromisoformat(obs)
        points.append(
            FXShortRatePoint(
                currency=currency,
                obs_date=obs,
                rate_decimal=float(values[obs]),
                rate_name=rate_name,
                source=source,
                available_date=next_business_day(d).isoformat(),
            )
        )
    return points


async def _fetch_fred_series(series_id: str, start_date: str, end_date: str) -> dict[str, float]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    text = await fetch_text_resilient(url, prefer_browser_tls=True)
    return parse_fred_csv(text, start_date, end_date)


async def _fetch_bis_cbpol(iso2: str, start_date: str, end_date: str) -> dict[str, float]:
    url = (
        f"https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/"
        f"D.{iso2}?startPeriod={start_date}&format=csv"
    )
    text = await fetch_text_resilient(url, prefer_browser_tls=True)
    out: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    for row in reader:
        obs = (row.get("TIME_PERIOD") or "").strip()[:10]
        raw_val = (row.get("OBS_VALUE") or "").strip()
        if not obs or not raw_val or obs < start_date or obs > end_date:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            out[obs] = val / 100.0
    return out


class CentralBankRatesProvider:
    """Free keyless daily short-rate provider for the 7 G10 currencies."""

    async def fetch_usd(self, start_date: str, end_date: str) -> RateFetchResult:
        sofr = await _fetch_fred_series("SOFR", start_date, end_date)
        dff = await _fetch_fred_series("DFF", start_date, end_date)
        merged: dict[str, float] = {}
        first_sofr = min(sofr.keys()) if sofr else "9999-12-31"
        for obs, val in dff.items():
            if obs < first_sofr:
                merged[obs] = val
        merged.update(sofr)
        return RateFetchResult(
            currency="USD",
            points=_build_rate_points("USD", merged, "SOFR/DFF", "fred:SOFR+DFF"),
            source_used="fred:SOFR+DFF",
            notes=f"SOFR desde {first_sofr} ({len(sofr)} obs), empalmado pre-SOFR con DFF ({len(merged) - len(sofr)} obs).",
        )

    async def fetch_eur(self, start_date: str, end_date: str) -> RateFetchResult:
        estr: dict[str, float] = {}
        eonia: dict[str, float] = {}
        src = "fred:ECBESTR+EONIA"
        notes = ""

        try:
            estr = await _fetch_fred_series("ECBESTRVOLWGTTRMDMNRT", start_date, end_date)
        except Exception as exc:
            notes += f"FRED ESTR error ({exc}); fallback ECB Data Portal. "
            ecb_url = (
                f"https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT"
                f"?startPeriod={start_date}&format=csvdata"
            )
            text = await fetch_text_resilient(ecb_url, prefer_browser_tls=True)
            reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
            for row in reader:
                obs = (row.get("TIME_PERIOD") or "").strip()[:10]
                raw_val = (row.get("OBS_VALUE") or "").strip()
                if obs and raw_val and start_date <= obs <= end_date:
                    estr[obs] = float(raw_val) / 100.0
            src = "ecb:EST+fred:EONIA"

        try:
            eonia = await _fetch_fred_series("EONIARATE", start_date, end_date)
        except Exception as exc:
            notes += f"FRED EONIA unavailable ({exc}); using ESTR only."

        overlap = sorted(set(estr.keys()) & set(eonia.keys()))
        if overlap:
            adj_spread = sum(estr[d] - eonia[d] for d in overlap) / float(len(overlap))
        else:
            adj_spread = -0.00085

        first_estr = min(estr.keys()) if estr else "9999-12-31"
        merged: dict[str, float] = {}
        for obs, val in eonia.items():
            if obs < first_estr:
                merged[obs] = val + adj_spread
        merged.update(estr)
        notes = (
            f"{notes}ESTR desde {first_estr} ({len(estr)} obs), "
            f"pre-ESTR EONIA ajustado ({adj_spread * 10_000.0:+.2f} bps, {len(merged) - len(estr)} obs)."
        ).strip()
        return RateFetchResult(
            currency="EUR",
            points=_build_rate_points("EUR", merged, "ESTR/EONIA", src),
            source_used=src,
            notes=notes,
        )

    async def fetch_gbp(self, start_date: str, end_date: str) -> RateFetchResult:
        try:
            sonia = await _fetch_fred_series("IUDSOIA", start_date, end_date)
            if sonia:
                return RateFetchResult(
                    currency="GBP",
                    points=_build_rate_points("GBP", sonia, "SONIA", "fred:IUDSOIA"),
                    source_used="fred:IUDSOIA",
                    notes=f"FRED IUDSOIA ({len(sonia)} obs).",
                )
        except Exception:
            pass

        d_start = date.fromisoformat(start_date).strftime("%d/%b/%Y")
        d_end = date.fromisoformat(end_date).strftime("%d/%b/%Y")
        boe_url = (
            "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
            f"?csv.x=yes&Datefrom={d_start}&Dateto={d_end}"
            "&SeriesCodes=IUDSOIA&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
        )
        text = await fetch_text_resilient(boe_url, prefer_browser_tls=True)
        sonia_boe: dict[str, float] = {}
        reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
        for row in reader:
            if len(row) < 2 or row[0].strip().upper() == "DATE":
                continue
            try:
                obs = datetime.strptime(row[0].strip(), "%d %b %Y").date().isoformat()
                val = float(row[1].strip()) / 100.0
            except ValueError:
                continue
            if start_date <= obs <= end_date and math.isfinite(val):
                sonia_boe[obs] = val
        return RateFetchResult(
            currency="GBP",
            points=_build_rate_points("GBP", sonia_boe, "SONIA", "boe:IUDSOIA"),
            source_used="boe:IUDSOIA",
            notes=f"Fallback BoE IADB IUDSOIA ({len(sonia_boe)} obs).",
        )

    async def fetch_jpy(self, start_date: str, end_date: str) -> RateFetchResult:
        url = (
            "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
            "?DB=FM01&CODE=STRDCLUCON&FORMAT=CSV&LANG=EN"
        )
        try:
            text = await fetch_text_resilient(url, prefer_browser_tls=False)
            rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
            hdr_idx = next(
                (i for i, r in enumerate(rows) if r and r[0].strip() == "SERIES_CODE"),
                -1,
            )
            if hdr_idx < 0:
                raise RuntimeError("Missing SERIES_CODE header in BoJ CSV")
            header = [c.strip() for c in rows[hdr_idx]]
            date_col = header.index("SURVEY_DATES")
            val_col = header.index("VALUES")

            values: dict[str, float] = {}
            for r in rows[hdr_idx + 1 :]:
                if len(r) <= max(date_col, val_col):
                    continue
                raw_d = r[date_col].strip()
                raw_v = r[val_col].strip()
                if len(raw_d) != 8 or not raw_d.isdigit() or not raw_v:
                    continue
                obs = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
                if obs < start_date or obs > end_date:
                    continue
                try:
                    val = float(raw_v) / 100.0
                except ValueError:
                    continue
                if math.isfinite(val):
                    values[obs] = val
            if values:
                return RateFetchResult(
                    currency="JPY",
                    points=_build_rate_points("JPY", values, "TONA", "boj:STRDCLUCON"),
                    source_used="boj:STRDCLUCON",
                    notes=f"BoJ FM01 STRDCLUCON ({len(values)} obs).",
                )
        except Exception as exc:
            bis_vals = await _fetch_bis_cbpol("JP", start_date, end_date)
            return RateFetchResult(
                currency="JPY",
                points=_build_rate_points("JPY", bis_vals, "TONA/CBPOL", "bis:WS_CBPOL:JP"),
                source_used="bis:WS_CBPOL:JP",
                notes=f"Fallback BIS JP tras error BoJ ({exc}).",
            )
        raise RuntimeError("No JPY rate observations returned.")

    async def fetch_aud(self, start_date: str, end_date: str) -> RateFetchResult:
        candidates = [
            ("rba:f1-data.csv", "https://www.rba.gov.au/statistics/tables/csv/f1-data.csv"),
            ("rba:f1.1-data.csv", "https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv"),
        ]
        last_exc: Exception | None = None
        for src_label, url in candidates:
            try:
                text = await fetch_text_resilient(url, prefer_browser_tls=True)
                rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
                sid_idx = next(
                    (i for i, r in enumerate(rows) if r and r[0].strip() == "Series ID"),
                    -1,
                )
                if sid_idx < 0:
                    raise RuntimeError("Missing Series ID row in RBA CSV")
                series_ids = [c.strip() for c in rows[sid_idx]]
                col_primary = series_ids.index("FIRMMCRID") if "FIRMMCRID" in series_ids else -1
                col_fallback = series_ids.index("FIRMMCRTD") if "FIRMMCRTD" in series_ids else -1
                if col_primary < 0 and col_fallback < 0:
                    raise RuntimeError("Neither FIRMMCRID nor FIRMMCRTD found in RBA CSV")

                values: dict[str, float] = {}
                used_fallback_days = 0
                for r in rows[sid_idx + 1 :]:
                    if not r or not r[0].strip():
                        continue
                    try:
                        obs = datetime.strptime(r[0].strip(), "%d-%b-%Y").date().isoformat()
                    except ValueError:
                        continue
                    if obs < start_date or obs > end_date:
                        continue
                    raw_val = r[col_primary].strip() if (col_primary >= 0 and len(r) > col_primary) else ""
                    if not raw_val and col_fallback >= 0 and len(r) > col_fallback:
                        raw_val = r[col_fallback].strip()
                        if raw_val:
                            used_fallback_days += 1
                    if not raw_val:
                        continue
                    try:
                        val = float(raw_val) / 100.0
                    except ValueError:
                        continue
                    if math.isfinite(val):
                        values[obs] = val

                if values:
                    return RateFetchResult(
                        currency="AUD",
                        points=_build_rate_points("AUD", values, "AONIA", f"{src_label}:FIRMMCRID"),
                        source_used=f"{src_label}:FIRMMCRID",
                        notes=f"RBA FIRMMCRID ({len(values)} obs; {used_fallback_days} días cubiertos con FIRMMCRTD).",
                    )
            except Exception as exc:
                last_exc = exc

        bis_vals = await _fetch_bis_cbpol("AU", start_date, end_date)
        return RateFetchResult(
            currency="AUD",
            points=_build_rate_points("AUD", bis_vals, "AONIA/CBPOL", "bis:WS_CBPOL:AU"),
            source_used="bis:WS_CBPOL:AU",
            notes=f"Fallback BIS AU tras error RBA ({last_exc}).",
        )

    async def fetch_cad(self, start_date: str, end_date: str) -> RateFetchResult:
        for series_code in ("AVG.INTWO", "V39079"):
            url = (
                f"https://www.bankofcanada.ca/valet/observations/{series_code}/json"
                f"?start_date={start_date}&end_date={end_date}"
            )
            try:
                text = await fetch_text_resilient(url, prefer_browser_tls=False)
                payload = json.loads(text)
                obs_list = payload.get("observations", [])
                values: dict[str, float] = {}
                for item in obs_list:
                    obs = str(item.get("d", ""))[:10]
                    cell = item.get(series_code)
                    raw_val = cell.get("v") if isinstance(cell, dict) else None
                    if not obs or raw_val in (None, ""):
                        continue
                    try:
                        val = float(raw_val) / 100.0
                    except ValueError:
                        continue
                    if start_date <= obs <= end_date and math.isfinite(val):
                        values[obs] = val
                if values:
                    return RateFetchResult(
                        currency="CAD",
                        points=_build_rate_points("CAD", values, "CORRA", f"boc:{series_code}"),
                        source_used=f"boc:{series_code}",
                        notes=f"Bank of Canada Valet {series_code} ({len(values)} obs).",
                    )
            except Exception:
                continue
        raise RuntimeError("Failed fetching CAD short rate from Bank of Canada Valet.")

    async def fetch_chf(self, start_date: str, end_date: str) -> RateFetchResult:
        url = "https://data.snb.ch/api/cube/snbgwdzid/data/csv/en"
        try:
            text = await fetch_text_resilient(url, prefer_browser_tls=False)
            rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff")), delimiter=";"))
            hdr_idx = next(
                (i for i, r in enumerate(rows) if r and r[0].strip() == "Date"),
                -1,
            )
            if hdr_idx < 0:
                raise RuntimeError("Missing Date header in SNB CSV")

            saron: dict[str, float] = {}
            lz: dict[str, float] = {}
            for r in rows[hdr_idx + 1 :]:
                if len(r) < 3:
                    continue
                obs = r[0].strip()[:10]
                key = r[1].strip()
                raw_v = r[2].strip()
                if not obs or not raw_v or obs < start_date or obs > end_date:
                    continue
                try:
                    val = float(raw_v) / 100.0
                except ValueError:
                    continue
                if not math.isfinite(val):
                    continue
                if key == "SARON":
                    saron[obs] = val
                elif key == "LZ":
                    lz[obs] = val

            if saron:
                return RateFetchResult(
                    currency="CHF",
                    points=_build_rate_points("CHF", saron, "SARON", "snb:snbgwdzid:SARON"),
                    source_used="snb:snbgwdzid:SARON",
                    notes=f"SNB SARON ({len(saron)} obs).",
                )
            if lz:
                return RateFetchResult(
                    currency="CHF",
                    points=_build_rate_points("CHF", lz, "SNB_POLICY", "snb:snbgwdzid:LZ"),
                    source_used="snb:snbgwdzid:LZ",
                    notes=f"Fallback SNB LZ ({len(lz)} obs).",
                )
        except Exception as exc:
            bis_vals = await _fetch_bis_cbpol("CH", start_date, end_date)
            return RateFetchResult(
                currency="CHF",
                points=_build_rate_points("CHF", bis_vals, "SARON/CBPOL", "bis:WS_CBPOL:CH"),
                source_used="bis:WS_CBPOL:CH",
                notes=f"Fallback BIS CH tras error SNB ({exc}).",
            )
        raise RuntimeError("No CHF short-rate observations returned.")

    async def fetch_all(
        self,
        *,
        start_date: str = "2017-01-01",
        end_date: str = "2026-12-28",
    ) -> list[RateFetchResult]:
        tasks = [
            self.fetch_usd(start_date, end_date),
            self.fetch_eur(start_date, end_date),
            self.fetch_gbp(start_date, end_date),
            self.fetch_jpy(start_date, end_date),
            self.fetch_aud(start_date, end_date),
            self.fetch_cad(start_date, end_date),
            self.fetch_chf(start_date, end_date),
        ]
        return list(await asyncio.gather(*tasks))
