from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

from agents.filter import FilterAgent
from agents.logger import LoggerAgent
from agents.scout import ScoutAgent
from config.settings import Settings, get_settings
from core.models import DataQualityReport, format_utc_iso
from core.storage import SQLiteStorage
from providers.base import MarketDataProvider


def summarize_remarks(report: DataQualityReport) -> str:
    parts: list[str] = list(report.notes)
    if report.gaps_detected > 0:
        parts.append(f"{report.gaps_detected} hueco(s) detectado(s)")
    if report.duplicates_removed > 0:
        parts.append(f"{report.duplicates_removed} duplicado(s) filtrado(s)")
    if report.rejected_corrupt > 0:
        parts.append(f"{report.rejected_corrupt} barra(s) corrupta(s)")
    return "; ".join(parts)


async def run_ingestion_pipeline(
    settings: Settings,
    *,
    provider: MarketDataProvider | None = None,
    console_logs: bool = True,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> list[DataQualityReport]:
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()

    logger_agent = LoggerAgent(storage, console=console_logs)
    scout_agent = ScoutAgent(settings, provider=provider, max_concurrency=3)
    filter_agent = FilterAgent()

    await logger_agent.log(
        agent=scout_agent.name,
        event_type="INGESTION_STARTED",
        payload={
            "provider": scout_agent.provider.name,
            "universe": settings.UNIVERSE,
            "timeframes": settings.TIMEFRAMES,
            "history_years": settings.HISTORY_YEARS,
        },
    )

    batch_started = datetime.now(timezone.utc)
    fetched_map = await scout_agent.fetch_universe(
        start_utc=start_utc,
        end_utc=end_utc,
    )

    reports: list[DataQualityReport] = []
    for symbol in settings.UNIVERSE:
        for timeframe in settings.TIMEFRAMES:
            raw_bars, fetch_notes = fetched_map[(symbol, timeframe)]
            valid_bars, report = filter_agent.audit(
                raw_bars,
                symbol=symbol,
                timeframe=timeframe,
                provider=scout_agent.provider.name,
                notes=fetch_notes,
            )
            upserted = await storage.upsert_bars(valid_bars)
            finished_at = datetime.now(timezone.utc)
            notes_text = summarize_remarks(report)

            await storage.record_ingestion_run(
                run_id=str(uuid.uuid4()),
                started_at_utc=batch_started,
                finished_at_utc=finished_at,
                provider=scout_agent.provider.name,
                symbol=symbol,
                timeframe=timeframe,
                bars_fetched=report.bars_received,
                bars_upserted=upserted,
                bars_rejected=report.bars_rejected,
                min_ts_utc=report.min_ts_utc,
                max_ts_utc=report.max_ts_utc,
                status="SUCCESS" if upserted > 0 else "EMPTY",
                notes=notes_text,
            )

            level = "WARNING" if (report.bars_rejected > 0 or report.gaps_detected > 0) else "INFO"
            await logger_agent.log(
                agent=filter_agent.name,
                event_type="SERIES_AUDITED_AND_STORED",
                level=level,
                payload={
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "provider": report.provider,
                    "bars_received": report.bars_received,
                    "bars_upserted": upserted,
                    "bars_rth": report.bars_rth,
                    "bars_rejected": report.bars_rejected,
                    "gaps_detected": report.gaps_detected,
                },
            )
            reports.append(report)

    await logger_agent.log(
        agent=scout_agent.name,
        event_type="INGESTION_COMPLETED",
        payload={"series_processed": len(reports)},
    )
    return reports


def format_coverage_table(reports: list[DataQualityReport]) -> str:
    headers = (
        "SYMBOL",
        "TF",
        "PROVIDER",
        "TOTAL",
        "RTH",
        "MIN_UTC",
        "MAX_UTC",
        "REJECTED",
        "WARNINGS / NOTES",
    )
    rows: list[tuple[str, ...]] = []
    for rep in reports:
        min_str = format_utc_iso(rep.min_ts_utc) if rep.min_ts_utc else "-"
        max_str = format_utc_iso(rep.max_ts_utc) if rep.max_ts_utc else "-"
        remarks = summarize_remarks(rep) or "OK"
        rows.append(
            (
                rep.symbol,
                rep.timeframe,
                rep.provider,
                str(rep.bars_valid),
                str(rep.bars_rth),
                min_str,
                max_str,
                str(rep.bars_rejected),
                remarks,
            )
        )

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows)) if rows else len(headers[col])
        for col in range(len(headers) - 1)
    ]

    def _fmt_row(items: tuple[str, ...]) -> str:
        fixed = [
            items[idx].ljust(widths[idx])
            if idx not in {3, 4, 7}
            else items[idx].rjust(widths[idx])
            for idx in range(len(headers) - 1)
        ]
        fixed.append(items[-1])
        return "  ".join(fixed)

    lines = [_fmt_row(headers)]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


async def _main() -> None:
    settings = get_settings()
    reports = await run_ingestion_pipeline(settings, console_logs=True)
    print("\nRESUMEN DE COBERTURA SQLITE WAL:")
    print(format_coverage_table(reports))


if __name__ == "__main__":
    asyncio.run(_main())
