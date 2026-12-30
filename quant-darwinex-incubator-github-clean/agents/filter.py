from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

from agents.base import BaseAgent
from core.calendar import to_ny_time
from core.models import Bar, DataQualityReport, format_utc_iso


class FilterAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(name="filter")

    @staticmethod
    def _is_valid_bar(bar: Bar) -> bool:
        numeric_fields = (bar.open, bar.high, bar.low, bar.close, bar.volume)
        if not all(math.isfinite(val) for val in numeric_fields):
            return False
        if bar.adj_close is not None and not math.isfinite(bar.adj_close):
            return False
        if bar.open <= 0.0 or bar.high <= 0.0 or bar.low <= 0.0 or bar.close <= 0.0:
            return False
        if bar.adj_close is not None and bar.adj_close <= 0.0:
            return False
        if bar.high < max(bar.open, bar.close):
            return False
        if bar.low > min(bar.open, bar.close):
            return False
        if bar.high < bar.low:
            return False
        if bar.volume < 0.0:
            return False
        return True

    def audit(
        self,
        bars: Sequence[Bar],
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        provider: str | None = None,
        notes: Sequence[str] = (),
    ) -> tuple[list[Bar], DataQualityReport]:
        resolved_symbol = symbol or (bars[0].symbol if bars else "UNKNOWN")
        resolved_tf = timeframe or (bars[0].timeframe if bars else "UNKNOWN")
        resolved_provider = provider or (bars[0].provider if bars else "unknown")

        rejected_corrupt = 0
        duplicates_removed = 0
        deduped: dict[datetime, Bar] = {}

        for bar in bars:
            if not self._is_valid_bar(bar):
                rejected_corrupt += 1
                continue
            if bar.ts_utc in deduped:
                duplicates_removed += 1
            deduped[bar.ts_utc] = bar

        valid_bars = sorted(deduped.values(), key=lambda item: item.ts_utc)
        warnings: list[str] = []
        gaps_detected = 0

        if resolved_tf == "1D":
            for prev_bar, curr_bar in zip(valid_bars, valid_bars[1:]):
                delta = curr_bar.ts_utc - prev_bar.ts_utc
                if delta > timedelta(days=5):
                    gaps_detected += 1
                    warnings.append(
                        f"Hueco 1D ({delta.days}d): "
                        f"{format_utc_iso(prev_bar.ts_utc)} -> {format_utc_iso(curr_bar.ts_utc)}"
                    )
        elif resolved_tf == "1h":
            rth_bars = [b for b in valid_bars if b.is_us_rth]
            for prev_bar, curr_bar in zip(rth_bars, rth_bars[1:]):
                prev_ny = to_ny_time(prev_bar.ts_utc)
                curr_ny = to_ny_time(curr_bar.ts_utc)
                delta = curr_bar.ts_utc - prev_bar.ts_utc
                if prev_ny.date() == curr_ny.date() and delta > timedelta(hours=1):
                    gaps_detected += 1
                    warnings.append(
                        f"Hueco intradía RTH 1h: "
                        f"{format_utc_iso(prev_bar.ts_utc)} -> {format_utc_iso(curr_bar.ts_utc)}"
                    )
                elif prev_ny.date() != curr_ny.date() and delta > timedelta(days=5):
                    gaps_detected += 1
                    warnings.append(
                        f"Hueco multi-día RTH 1h ({delta.days}d): "
                        f"{format_utc_iso(prev_bar.ts_utc)} -> {format_utc_iso(curr_bar.ts_utc)}"
                    )

        bars_rejected = rejected_corrupt + duplicates_removed
        bars_rth = sum(1 for b in valid_bars if b.is_us_rth)
        min_ts = valid_bars[0].ts_utc if valid_bars else None
        max_ts = valid_bars[-1].ts_utc if valid_bars else None

        report = DataQualityReport(
            symbol=resolved_symbol,
            timeframe=resolved_tf,
            provider=resolved_provider,
            bars_received=len(bars),
            bars_valid=len(valid_bars),
            bars_rth=bars_rth,
            bars_rejected=bars_rejected,
            rejected_corrupt=rejected_corrupt,
            duplicates_removed=duplicates_removed,
            gaps_detected=gaps_detected,
            min_ts_utc=min_ts,
            max_ts_utc=max_ts,
            warnings=tuple(warnings),
            notes=tuple(notes),
        )
        return valid_bars, report
