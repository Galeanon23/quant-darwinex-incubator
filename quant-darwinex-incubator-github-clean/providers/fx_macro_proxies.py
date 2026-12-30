from __future__ import annotations

import asyncio
import csv
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd
import yfinance as yf

from core.models import FXEquityIndexBar, FXMacroVolPoint
from providers.central_bank_rates import fetch_text_resilient, next_business_day

CBOE_FALLBACK_URLS: dict[str, str] = {
    "VIXCLS": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VXVCLS": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
}


@dataclass(frozen=True)
class MacroVolFetchResult:
    series_id: str
    points: list[FXMacroVolPoint]
    source_used: str
    notes: str = ""


def _parse_fred_level_csv(text: str, start_date: str, end_date: str) -> dict[str, float]:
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
        if math.isfinite(val) and val > 0.0:
            out[obs] = val
    return out


def _parse_cboe_csv(text: str, start_date: str, end_date: str) -> dict[str, float]:
    out: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    for row in reader:
        raw_d = (row.get("DATE") or "").strip()
        raw_c = (row.get("CLOSE") or "").strip()
        if not raw_d or not raw_c:
            continue
        try:
            obs = datetime.strptime(raw_d, "%m/%d/%Y").date().isoformat()
            val = float(raw_c)
        except ValueError:
            continue
        if start_date <= obs <= end_date and math.isfinite(val) and val > 0.0:
            out[obs] = val
    return out


async def fetch_macro_vol_series(
    *,
    start_date: str = "2017-01-01",
    end_date: str = "2026-12-28",
) -> list[MacroVolFetchResult]:
    results: list[MacroVolFetchResult] = []
    for series_id in ("VIXCLS", "VXVCLS"):
        fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
        values: dict[str, float] = {}
        source_used = f"fred:{series_id}"
        notes = ""
        try:
            text = await fetch_text_resilient(fred_url, prefer_browser_tls=True)
            values = _parse_fred_level_csv(text, start_date, end_date)
            notes = f"FRED {series_id} ({len(values)} obs)."
        except Exception as exc:
            notes = f"FRED {series_id} error ({exc}); fallback Cboe CDN."

        if not values:
            cboe_url = CBOE_FALLBACK_URLS[series_id]
            text = await fetch_text_resilient(cboe_url, prefer_browser_tls=True)
            values = _parse_cboe_csv(text, start_date, end_date)
            source_used = f"cboe:{series_id}"
            notes = f"Fallback Cboe CDN ({len(values)} obs)."

        points = [
            FXMacroVolPoint(
                series_id=series_id,
                obs_date=obs,
                value=float(values[obs]),
                source=source_used,
                available_date=next_business_day(date.fromisoformat(obs)).isoformat(),
            )
            for obs in sorted(values.keys())
        ]
        results.append(
            MacroVolFetchResult(
                series_id=series_id,
                points=points,
                source_used=source_used,
                notes=notes,
            )
        )
    return results


def _download_index_sync(
    currency: str,
    index_symbol: str,
    start_date: str,
    end_date: str,
) -> list[FXEquityIndexBar]:
    """Downloads local equity index via yfinance default curl_cffi session (no custom session)."""
    end_inclusive = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()
    df = yf.download(
        index_symbol,
        start=start_date,
        end=end_inclusive,
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return []

    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)

    bars: list[FXEquityIndexBar] = []
    seen: set[str] = set()
    for idx, row in df.iterrows():
        ts_val = pd.Timestamp(idx)
        obs = ts_val.strftime("%Y-%m-%d")
        if obs < start_date or obs > end_date or obs in seen:
            continue
        try:
            o = float(row["Open"])
            h = float(row["High"])
            low = float(row["Low"])
            c = float(row["Close"])
            adj = float(row["Adj Close"]) if "Adj Close" in row and pd.notna(row["Adj Close"]) else c
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) and v > 0.0 for v in (o, h, low, c, adj)):
            continue
        seen.add(obs)
        bars.append(
            FXEquityIndexBar(
                currency=currency.upper(),
                index_symbol=index_symbol,
                obs_date=obs,
                open=o,
                high=max(h, o, c),
                low=min(low, o, c),
                close=c,
                adj_close=adj,
                provider="yahoo",
            )
        )
    return sorted(bars, key=lambda b: b.obs_date)


async def fetch_local_equity_indices(
    index_map: Mapping[str, str],
    *,
    start_date: str = "2017-01-01",
    end_date: str = "2026-12-28",
) -> dict[str, list[FXEquityIndexBar]]:
    """Downloads all 7 local equity indices cleanly using yfinance default session."""
    out: dict[str, list[FXEquityIndexBar]] = {}
    for ccy, ticker in index_map.items():
        bars = await asyncio.to_thread(
            _download_index_sync, ccy, ticker, start_date, end_date
        )
        out[ccy.upper()] = bars
    return out


def compute_eom_local_equity_differential(
    indices_by_ccy: Mapping[str, Sequence[FXEquityIndexBar]],
    month_end_date: date,
) -> dict[str, float]:
    """Computes local-currency month-to-date equity return differentials vs USD at T-1.

    Strictly uses closes with obs_date < month_end_date (penultimate business day T-1
    relative to prior month's close) to eliminate timezone look-ahead on day T and avoid
    FX conversion contamination.
    """
    cutoff_iso = month_end_date.isoformat()
    month_start_iso = date(month_end_date.year, month_end_date.month, 1).isoformat()

    local_returns: dict[str, float] = {}
    for ccy, bars in indices_by_ccy.items():
        eligible = sorted(
            (b for b in bars if b.obs_date < cutoff_iso),
            key=lambda b: b.obs_date,
        )
        if len(eligible) < 2:
            continue

        t_minus_1 = eligible[-1]
        prior_month_bars = [b for b in eligible if b.obs_date < month_start_iso]
        ref_bar = prior_month_bars[-1] if prior_month_bars else eligible[0]
        if ref_bar.obs_date == t_minus_1.obs_date or ref_bar.adj_close <= 0.0:
            continue
        local_returns[ccy.upper()] = (t_minus_1.adj_close / ref_bar.adj_close) - 1.0

    if "USD" not in local_returns:
        return {}

    r_usd = local_returns["USD"]
    return {
        ccy: float(r_ccy - r_usd)
        for ccy, r_ccy in sorted(local_returns.items())
        if ccy != "USD"
    }
