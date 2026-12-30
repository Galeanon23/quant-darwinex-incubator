from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from config.settings import Settings, get_settings
from core.models import DataQualityReport, parse_utc_iso
from core.storage import SQLiteStorage
from providers.yahoo import YahooFreeProvider
from scripts.ingest_mvp import format_coverage_table, run_ingestion_pipeline


def build_v3_symbols(settings: Settings) -> list[str]:
    ordered = [*settings.V3_MACRO_UNIVERSE, settings.CASH_PARKING_SYMBOL]
    return list(dict.fromkeys(ordered))


async def run_v3_universe_ingestion(
    base_settings: Settings,
    *,
    console_logs: bool = True,
) -> list[DataQualityReport]:
    v3_symbols = build_v3_symbols(base_settings)
    storage = SQLiteStorage(base_settings.DB_PATH)
    await storage.initialize()
    coverage = await storage.get_coverage_summary()
    existing_1d_mins = [
        parse_utc_iso(str(row["min_ts_utc"]))
        for row in coverage
        if row["timeframe"] == "1D" and row["min_ts_utc"]
    ]
    end_utc = datetime.now(timezone.utc)
    default_start = end_utc - timedelta(days=int(base_settings.HISTORY_YEARS * 365.25))
    aligned_start = min([default_start, *existing_1d_mins])

    v3_settings = base_settings.model_copy(
        update={
            "UNIVERSE": v3_symbols,
            "TIMEFRAMES": ["1D"],
            "DATA_PROVIDER": "yahoo",
        }
    )
    provider = YahooFreeProvider()
    return await run_ingestion_pipeline(
        v3_settings,
        provider=provider,
        console_logs=console_logs,
        start_utc=aligned_start,
        end_utc=end_utc,
    )


async def _main() -> None:
    settings = get_settings()
    reports = await run_v3_universe_ingestion(settings, console_logs=True)
    print("\nCOBERTURA UNIVERSO V3 (12 ETFs MACRO + BIL, 1D SQLITE WAL):")
    print(format_coverage_table(reports))


if __name__ == "__main__":
    asyncio.run(_main())
