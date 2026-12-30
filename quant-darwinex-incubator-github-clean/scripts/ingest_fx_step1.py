from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from typing import Any

from agents.logger import LoggerAgent
from config.settings import Settings, get_settings
from core.storage import SQLiteStorage
from providers.central_bank_rates import CentralBankRatesProvider
from providers.cftc_tff import CFTCTFFProvider
from providers.dukascopy_fx import DukascopyFXProvider
from providers.fx_macro_proxies import (
    fetch_local_equity_indices,
    fetch_macro_vol_series,
)


def _parse_iso_utc(date_str: str, *, end_of_day: bool = False) -> datetime:
    d = datetime.fromisoformat(date_str)
    if end_of_day:
        return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
    return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=timezone.utc)


async def run_fx_step1_ingestion(
    settings: Settings,
    *,
    pairs: list[str] | None = None,
    skip_dukascopy: bool = False,
    console_logs: bool = True,
) -> dict[str, Any]:
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()
    logger_agent = LoggerAgent(storage, console=console_logs)

    target_pairs = pairs or list(settings.FX_ALL_PAIRS)
    fx_start_utc = _parse_iso_utc(settings.FX_DUKASCOPY_START, end_of_day=False)
    fx_end_utc = _parse_iso_utc(settings.FX_DUKASCOPY_END, end_of_day=True)
    aux_start = settings.FX_AUX_START
    aux_end = settings.FX_DUKASCOPY_END

    await logger_agent.log(
        agent="fx_ingestor",
        event_type="FX_STEP1_INGESTION_STARTED",
        payload={
            "pairs": target_pairs,
            "dukascopy_range": [settings.FX_DUKASCOPY_START, settings.FX_DUKASCOPY_END],
            "aux_range": [aux_start, aux_end],
        },
    )

    notes: list[str] = []

    if not skip_dukascopy:
        duka = DukascopyFXProvider(concurrency=2)
        for idx, pair in enumerate(target_pairs, start=1):
            print(
                f"[FX-1] ({idx}/{len(target_pairs)}) Descargando Dukascopy Bid/Ask 1h+1D: {pair} "
                f"({settings.FX_DUKASCOPY_START}..{settings.FX_DUKASCOPY_END})...",
                flush=True,
            )
            bars_1h, bars_1d, rejected = await duka.fetch_pair_1h_and_d1(
                pair, fx_start_utc, fx_end_utc
            )
            n1h = await storage.upsert_fx_bars(bars_1h)
            n1d = await storage.upsert_fx_bars(bars_1d)
            avg_sp = (
                sum(b.spread_pips for b in bars_1h) / float(len(bars_1h))
                if bars_1h
                else 0.0
            )
            print(
                f"[FX-1] {pair}: 1h={n1h} filas, 1D(NY17)={n1d} filas, "
                f"rechazadas={rejected}, spread_medio={avg_sp:.2f} pips",
                flush=True,
            )
            await logger_agent.log(
                agent="fx_ingestor",
                event_type="FX_DUKASCOPY_PAIR_INGESTED",
                payload={
                    "symbol": pair,
                    "bars_1h": n1h,
                    "bars_1d": n1d,
                    "rejected": rejected,
                    "avg_spread_pips": round(avg_sp, 4),
                },
            )

    print(
        f"[FX-1] Descargando CFTC TFF Futures Only (6 contratos CME, {aux_start}..{aux_end})...",
        flush=True,
    )
    cftc_provider = CFTCTFFProvider(market_map=settings.FX_CFTC_MARKET_MAP)
    cftc_records = await cftc_provider.fetch_records(
        start_date=aux_start, end_date=aux_end
    )
    n_cftc = await storage.upsert_cftc_tff(cftc_records)
    print(f"[FX-1] CFTC TFF: {n_cftc} registros persistidos.", flush=True)
    await logger_agent.log(
        agent="fx_ingestor",
        event_type="FX_CFTC_TFF_INGESTED",
        payload={"records": n_cftc},
    )

    print(
        f"[FX-1] Descargando tasas cortas diarias de 7 bancos centrales G10 ({aux_start}..{aux_end})...",
        flush=True,
    )
    cb_provider = CentralBankRatesProvider()
    rate_results = await cb_provider.fetch_all(start_date=aux_start, end_date=aux_end)
    for res in rate_results:
        cnt = await storage.upsert_fx_short_rates(res.points)
        notes.append(f"Rate {res.currency}: {res.source_used} — {res.notes}")
        print(
            f"[FX-1] Tasa {res.currency}: {cnt} filas ({res.source_used})",
            flush=True,
        )
        await logger_agent.log(
            agent="fx_ingestor",
            event_type="FX_SHORT_RATE_INGESTED",
            payload={
                "currency": res.currency,
                "rows": cnt,
                "source": res.source_used,
                "notes": res.notes,
            },
        )

    print(
        f"[FX-1] Descargando VIXCLS y VXVCLS ({aux_start}..{aux_end})...",
        flush=True,
    )
    vol_results = await fetch_macro_vol_series(start_date=aux_start, end_date=aux_end)
    for vres in vol_results:
        vcnt = await storage.upsert_fx_macro_vol(vres.points)
        notes.append(f"Vol {vres.series_id}: {vres.source_used} — {vres.notes}")
        print(
            f"[FX-1] Vol {vres.series_id}: {vcnt} filas ({vres.source_used})",
            flush=True,
        )
        await logger_agent.log(
            agent="fx_ingestor",
            event_type="FX_MACRO_VOL_INGESTED",
            payload={
                "series_id": vres.series_id,
                "rows": vcnt,
                "source": vres.source_used,
                "notes": vres.notes,
            },
        )

    print(
        f"[FX-1] Descargando 7 indices bursatiles locales ({aux_start}..{aux_end})...",
        flush=True,
    )
    eq_map = await fetch_local_equity_indices(
        settings.FX_LOCAL_EQUITY_INDICES,
        start_date=aux_start,
        end_date=aux_end,
    )
    for ccy, bars in sorted(eq_map.items()):
        ecnt = await storage.upsert_fx_equity_indices(bars)
        ticker = settings.FX_LOCAL_EQUITY_INDICES[ccy]
        print(f"[FX-1] Indice {ccy} ({ticker}): {ecnt} filas", flush=True)
        await logger_agent.log(
            agent="fx_ingestor",
            event_type="FX_EQUITY_INDEX_INGESTED",
            payload={"currency": ccy, "index_symbol": ticker, "rows": ecnt},
        )

    coverage = await storage.get_fx_coverage_summary()
    await logger_agent.log(
        agent="fx_ingestor",
        event_type="FX_STEP1_INGESTION_COMPLETED",
        payload={
            "fx_bar_series": len(coverage["fx_bars_bid_ask"]),
            "cftc_contracts": len(coverage["cftc_tff_raw"]),
            "rate_currencies": len(coverage["fx_short_rates"]),
            "vol_series": len(coverage["fx_macro_vol"]),
            "equity_indices": len(coverage["fx_equity_indices"]),
        },
    )
    return {"coverage": coverage, "notes": notes}


def format_fx_coverage_report(result: dict[str, Any]) -> str:
    cov = result["coverage"]
    lines: list[str] = []

    def _render_table(title: str, headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        lines.append(title)
        if not rows:
            lines.append("  (sin datos)")
            lines.append("")
            return
        widths = [
            max(len(headers[c]), *(len(r[c]) for r in rows))
            for c in range(len(headers))
        ]
        lines.append("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
        for r in rows:
            lines.append("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))
        lines.append("")

    _render_table(
        "1. FX BID/ASK (fx_bars_bid_ask — Dukascopy 1h + 1D NY 17:00):",
        ("SYMBOL", "TF", "ROWS", "MIN_UTC", "MAX_UTC", "AVG_SPREAD_PIPS", "PROVIDER"),
        [
            (
                r["symbol"],
                r["timeframe"],
                str(r["rows"]),
                str(r["min_ts"]),
                str(r["max_ts"]),
                f"{r['avg_spread_pips']:.2f}" if r["avg_spread_pips"] is not None else "-",
                str(r["provider"]),
            )
            for r in cov["fx_bars_bid_ask"]
        ],
    )

    _render_table(
        "2. CFTC TFF FUTURES ONLY (cftc_tff_raw — Socrata por codigo 6 digitos):",
        ("CODE", "SYMBOL", "ROWS", "MIN_REPORT", "MAX_REPORT", "MAX_AVAILABLE_UTC"),
        [
            (
                r["cftc_code"],
                r["symbol"],
                str(r["rows"]),
                str(r["min_date"]),
                str(r["max_date"]),
                str(r["max_available_ts_utc"]),
            )
            for r in cov["cftc_tff_raw"]
        ],
    )

    _render_table(
        "3. TASAS CORTAS DIARIAS G10 (fx_short_rates — decimales):",
        ("CCY", "RATE_NAME", "ROWS", "MIN_DATE", "MAX_DATE", "SOURCE"),
        [
            (
                r["currency"],
                r["rate_name"],
                str(r["rows"]),
                str(r["min_date"]),
                str(r["max_date"]),
                r["source"],
            )
            for r in cov["fx_short_rates"]
        ],
    )

    _render_table(
        "4. VOLATILIDAD MACRO (fx_macro_vol):",
        ("SERIES", "ROWS", "MIN_DATE", "MAX_DATE", "SOURCE"),
        [
            (
                r["series_id"],
                str(r["rows"]),
                str(r["min_date"]),
                str(r["max_date"]),
                r["source"],
            )
            for r in cov["fx_macro_vol"]
        ],
    )

    _render_table(
        "5. INDICES BURSATILES LOCALES (fx_equity_indices):",
        ("CCY", "TICKER", "ROWS", "MIN_DATE", "MAX_DATE", "PROVIDER"),
        [
            (
                r["currency"],
                r["index_symbol"],
                str(r["rows"]),
                str(r["min_date"]),
                str(r["max_date"]),
                r["provider"],
            )
            for r in cov["fx_equity_indices"]
        ],
    )

    if result.get("notes"):
        lines.append("NOTAS DE PROVEEDORES Y RESPALDOS:")
        for note in result["notes"]:
            lines.append(f"  - {note}")

    return "\n".join(lines)


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta FX G10 Paso FX-1 hacia SQLite WAL.")
    parser.add_argument("--skip-dukascopy", action="store_true")
    parser.add_argument("--pairs", nargs="*", default=None)
    args = parser.parse_args()

    settings = get_settings()
    res = await run_fx_step1_ingestion(
        settings,
        pairs=args.pairs,
        skip_dukascopy=args.skip_dukascopy,
        console_logs=False,
    )
    print("\nRESUMEN DE COBERTURA FX G10 EN SQLITE WAL:")
    print(format_fx_coverage_report(res))


if __name__ == "__main__":
    asyncio.run(_main())
