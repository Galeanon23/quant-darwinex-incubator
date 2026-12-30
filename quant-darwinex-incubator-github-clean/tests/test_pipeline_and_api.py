from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agents.analyst import AnalystAgent
from agents.executor import ExecutorAgent
from agents.risk import RiskAgent
from api.app import create_app
from config.settings import Settings
from core.calendar import is_us_rth
from core.models import Bar, OrderIntent, RiskDecision
from providers.alpaca import AlpacaFreeProvider
from providers.base import MarketDataProvider
from providers.yahoo import YAHOO_1H_LIMIT_NOTE, YahooFreeProvider
from scripts.ingest_mvp import run_ingestion_pipeline


class MockMarketDataProvider(MarketDataProvider):
    name: str = "mock"

    async def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        if timeframe == "1D":
            t1 = datetime(2025, 1, 14, 0, 0, tzinfo=timezone.utc)
            t2 = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
            return [
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=t1,
                    open=100.0,
                    high=103.0,
                    low=99.0,
                    close=102.0,
                    volume=50_000.0,
                    adj_close=102.0,
                    is_us_rth=is_us_rth(t1, "1D"),
                    provider=self.name,
                ),
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=t2,
                    open=102.0,
                    high=106.0,
                    low=101.0,
                    close=105.0,
                    volume=60_000.0,
                    adj_close=105.0,
                    is_us_rth=is_us_rth(t2, "1D"),
                    provider=self.name,
                ),
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=t2,
                    open=-1.0,
                    high=100.0,
                    low=90.0,
                    close=95.0,
                    volume=10.0,
                    adj_close=95.0,
                    is_us_rth=True,
                    provider=self.name,
                ),
            ]

        h1 = datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc)
        h2 = datetime(2025, 1, 15, 15, 30, tzinfo=timezone.utc)
        h_after = datetime(2025, 1, 15, 21, 0, tzinfo=timezone.utc)
        return [
            Bar(
                symbol=symbol,
                timeframe="1h",
                ts_utc=h1,
                open=100.0,
                high=101.0,
                low=99.5,
                close=100.5,
                volume=10_000.0,
                adj_close=100.5,
                is_us_rth=is_us_rth(h1, "1h"),
                provider=self.name,
            ),
            Bar(
                symbol=symbol,
                timeframe="1h",
                ts_utc=h2,
                open=100.5,
                high=102.0,
                low=100.0,
                close=101.5,
                volume=12_000.0,
                adj_close=101.5,
                is_us_rth=is_us_rth(h2, "1h"),
                provider=self.name,
            ),
            Bar(
                symbol=symbol,
                timeframe="1h",
                ts_utc=h_after,
                open=101.5,
                high=102.0,
                low=101.0,
                close=101.8,
                volume=3_000.0,
                adj_close=101.8,
                is_us_rth=is_us_rth(h_after, "1h"),
                provider=self.name,
            ),
        ]


async def test_end_to_end_pipeline_and_fastapi_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "e2e_incubator.db"
    settings = Settings(
        DB_PATH=str(db_file),
        UNIVERSE=["SPY", "GLD"],
        TIMEFRAMES=["1D", "1h"],
        HISTORY_YEARS=6,
    )
    mock_provider = MockMarketDataProvider()

    reports_first = await run_ingestion_pipeline(
        settings,
        provider=mock_provider,
        console_logs=False,
    )
    assert len(reports_first) == 4

    reports_second = await run_ingestion_pipeline(
        settings,
        provider=mock_provider,
        console_logs=False,
    )
    assert len(reports_second) == 4

    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_json = health_resp.json()
        assert health_json["status"] == "ok"
        assert health_json["sqlite_journal_mode"] == "wal"
        assert health_json["wal_enabled"] is True

        cov_resp = client.get("/api/v1/data/coverage")
        assert cov_resp.status_code == 200
        cov_json = cov_resp.json()
        assert cov_json["count"] == 4

        by_key = {(item["symbol"], item["timeframe"]): item for item in cov_json["coverage"]}
        assert by_key[("SPY", "1D")]["total_bars"] == 2
        assert by_key[("SPY", "1D")]["rth_bars"] == 2
        assert by_key[("SPY", "1D")]["bars_rejected"] == 1
        assert by_key[("SPY", "1h")]["total_bars"] == 3
        assert by_key[("SPY", "1h")]["rth_bars"] == 2


async def test_alpaca_provider_pagination_and_429_retry() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        if len(calls) == 2:
            return httpx.Response(
                200,
                json={
                    "bars": [
                        {
                            "t": "2025-01-15T15:00:00Z",
                            "o": 500.0,
                            "h": 502.0,
                            "l": 499.0,
                            "c": 501.0,
                            "v": 15000,
                        }
                    ],
                    "next_page_token": "token-page-2",
                },
            )
        return httpx.Response(
            200,
            json={
                "bars": [
                    {
                        "t": "2025-01-15T16:00:00Z",
                        "o": 501.0,
                        "h": 503.0,
                        "l": 500.5,
                        "c": 502.5,
                        "v": 18000,
                    }
                ],
                "next_page_token": None,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = AlpacaFreeProvider(
            api_key="test-key",
            secret_key="test-secret",
            backoff_base_seconds=0.01,
            client=client,
        )
        bars = await provider.fetch_bars(
            "SPY",
            "1h",
            datetime(2025, 1, 15, 14, 0, tzinfo=timezone.utc),
            datetime(2025, 1, 15, 20, 0, tzinfo=timezone.utc),
        )

    assert len(calls) == 3
    assert calls[2]["page_token"] == "token-page-2"
    assert calls[0]["feed"] == "iex"
    assert calls[0]["adjustment"] == "split"
    assert len(bars) == 2
    assert all(b.is_us_rth for b in bars)


def test_yahoo_provider_clamps_1h_window_and_emits_note() -> None:
    fixed_now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    provider = YahooFreeProvider(now_fn=lambda: fixed_now)
    six_years_ago = datetime(2020, 6, 1, 12, 0, tzinfo=timezone.utc)

    notes_1h = provider.get_fetch_notes("1h", six_years_ago, fixed_now)
    assert notes_1h == [YAHOO_1H_LIMIT_NOTE]

    notes_1d = provider.get_fetch_notes("1D", six_years_ago, fixed_now)
    assert notes_1d == []


async def test_step2_to_4_agent_contracts_raise_not_implemented() -> None:
    ts = datetime(2025, 1, 15, 14, 30, tzinfo=timezone.utc)
    intent = OrderIntent(
        intent_id="ord-1",
        strategy_id="strat-1",
        symbol="SPY",
        ts_utc=ts,
        side="BUY",
        quantity=10.0,
    )
    decision = RiskDecision(
        intent_id="ord-1",
        approved=True,
        adjusted_quantity=10.0,
        ts_utc=ts,
    )

    signals = await AnalystAgent().evaluate("intraday_breakout_1h", {})
    assert signals == []

    decisions = await RiskAgent().check_risk(
        [],
        equity=10_000.0,
        current_positions={},
        reference_prices={},
        daily_returns_history=[],
    )
    assert decisions == []

    exec_reports = await ExecutorAgent().execute([], {})
    assert exec_reports == []

    with pytest.raises(NotImplementedError, match="Paso 4"):
        await ExecutorAgent().execute_live_paper(intent, decision)
