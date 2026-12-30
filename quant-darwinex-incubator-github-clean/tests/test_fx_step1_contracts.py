from __future__ import annotations

import lzma
import struct
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from config.settings import Settings
from core.fx_cost_model import DarwinexFXCostModel
from core.models import (
    CFTCTFFRecord,
    FXBidAskBar,
    FXEquityIndexBar,
    FXMacroVolPoint,
    FXShortRatePoint,
)
from core.mt5_clock import (
    darwinex_mt5_utc_offset_hours,
    fx_trading_day_ny17,
    london_fix_to_mt5_server_hour,
    london_fix_to_utc,
    normalize_mt5_timestamp,
    resample_fx_1h_to_d1_ny17,
)
from core.storage import SQLiteStorage
from providers.cftc_tff import (
    compute_cftc_release_schedule,
    compute_cftc_release_utc,
    get_latest_available_cftc,
    map_cftc_signal_to_mt5,
    resample_cftc_weekly_fri,
)
from providers.dukascopy_fx import (
    TransientFetchError,
    build_dukascopy_bi5_url,
    decode_dukascopy_tick_bytes,
    fetch_dukascopy_hour_bi5,
)
from providers.fx_macro_proxies import compute_eom_local_equity_differential


def test_cftc_cme_sign_inversion_usd_base_pairs() -> None:
    delta_dealer_net = 20_000
    oi_52w = 200_000
    delta_f_star = (delta_dealer_net / oi_52w) * 100.0
    assert delta_f_star == pytest.approx(10.0)

    expected = {
        "099741": ("EURUSD", 10.0),
        "096742": ("GBPUSD", 10.0),
        "232741": ("AUDUSD", 10.0),
        "097741": ("USDJPY", -10.0),
        "090741": ("USDCAD", -10.0),
        "092741": ("USDCHF", -10.0),
    }
    for code, (exp_sym, exp_val) in expected.items():
        sym, mapped = map_cftc_signal_to_mt5(code, delta_f_star)
        assert sym == exp_sym
        assert mapped == pytest.approx(exp_val)


async def test_cftc_semiweekly_resampling_and_gbp_code_continuity(tmp_path: Path) -> None:
    records: list[CFTCTFFRecord] = []

    first_fri = date(2026, 12, 11) - timedelta(days=7 * 25)
    for w in range(26):
        fri = first_fri + timedelta(days=7 * w)
        rep_d = fri - timedelta(days=3)
        avail = datetime(fri.year, fri.month, fri.day, 20, 30, tzinfo=timezone.utc)
        records.append(
            CFTCTFFRecord(
                cftc_contract_market_code="099741",
                symbol="EURUSD",
                report_date=rep_d.isoformat(),
                market_name="EURO FX - CHICAGO MERCANTILE EXCHANGE",
                open_interest_all=100_000,
                dealer_positions_long_all=50_000,
                dealer_positions_short_all=40_000,
                scheduled_release_utc=avail,
                available_ts_utc=avail,
            )
        )

    semi_first_fri = date(2026, 12, 18)
    for w in range(26):
        fri = semi_first_fri + timedelta(days=7 * w)
        mon_rep = fri - timedelta(days=4)
        wed_rep = fri - timedelta(days=2)
        wed_avail = datetime(wed_rep.year, wed_rep.month, wed_rep.day, 20, 30, tzinfo=timezone.utc)
        fri_avail = datetime(fri.year, fri.month, fri.day, 20, 30, tzinfo=timezone.utc)
        for rep_d, avail in ((mon_rep, wed_avail), (wed_rep, fri_avail)):
            records.append(
                CFTCTFFRecord(
                    cftc_contract_market_code="099741",
                    symbol="EURUSD",
                    report_date=rep_d.isoformat(),
                    market_name="EURO FX - CHICAGO MERCANTILE EXCHANGE",
                    open_interest_all=200_000,
                    dealer_positions_long_all=90_000,
                    dealer_positions_short_all=80_000,
                    scheduled_release_utc=avail,
                    available_ts_utc=avail,
                )
            )

    weekly = resample_cftc_weekly_fri(records)
    assert len(weekly) == 52
    assert weekly[-1]["oi_52w_mean"] == pytest.approx(150_000.0)

    gbp_records = [
        CFTCTFFRecord(
            cftc_contract_market_code="096742",
            symbol="GBPUSD",
            report_date="2022-02-01",
            market_name="BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE",
            open_interest_all="180000",
            dealer_positions_long_all="60000",
            dealer_positions_short_all="55000",
            scheduled_release_utc=compute_cftc_release_utc(date(2022, 2, 1)),
            available_ts_utc=compute_cftc_release_utc(date(2022, 2, 1)),
        ),
        CFTCTFFRecord(
            cftc_contract_market_code="096742",
            symbol="GBPUSD",
            report_date="2022-02-08",
            market_name="BRITISH POUND - CHICAGO MERCANTILE EXCHANGE",
            open_interest_all="185000",
            dealer_positions_long_all="62000",
            dealer_positions_short_all="54000",
            scheduled_release_utc=compute_cftc_release_utc(date(2022, 2, 8)),
            available_ts_utc=compute_cftc_release_utc(date(2022, 2, 8)),
        ),
        CFTCTFFRecord(
            cftc_contract_market_code="096742",
            symbol="GBPUSD",
            report_date="2022-02-15",
            market_name="BRITISH POUND - CHICAGO MERCANTILE EXCHANGE",
            open_interest_all="190000",
            dealer_positions_long_all="64000",
            dealer_positions_short_all="53000",
            scheduled_release_utc=compute_cftc_release_utc(date(2022, 2, 15)),
            available_ts_utc=compute_cftc_release_utc(date(2022, 2, 15)),
        ),
    ]

    storage = SQLiteStorage(tmp_path / "cftc_gbp.db")
    await storage.initialize()
    upserted = await storage.upsert_cftc_tff(gbp_records)
    assert upserted == 3
    loaded = await storage.load_cftc_tff(cftc_code="096742")
    assert len(loaded) == 3
    assert all(isinstance(r.cftc_contract_market_code, str) for r in loaded)
    assert all(r.cftc_contract_market_code == "096742" for r in loaded)
    assert loaded[0].market_name != loaded[1].market_name


def test_cftc_holiday_and_shutdown_no_lookahead() -> None:
    jun_prior_sched, jun_prior_avail = compute_cftc_release_schedule(date(2026, 6, 9))
    jun_hol_sched, jun_hol_avail = compute_cftc_release_schedule(date(2026, 6, 16))
    assert jun_hol_avail == datetime(2026, 6, 22, 19, 30, 0, tzinfo=timezone.utc)

    jun_recs = [
        CFTCTFFRecord(
            cftc_contract_market_code="099741",
            symbol="EURUSD",
            report_date="2026-06-09",
            market_name="EURO FX",
            open_interest_all=200_000,
            dealer_positions_long_all=70_000,
            dealer_positions_short_all=60_000,
            scheduled_release_utc=jun_prior_sched,
            available_ts_utc=jun_prior_avail,
        ),
        CFTCTFFRecord(
            cftc_contract_market_code="099741",
            symbol="EURUSD",
            report_date="2026-06-16",
            market_name="EURO FX",
            open_interest_all=210_000,
            dealer_positions_long_all=80_000,
            dealer_positions_short_all=55_000,
            scheduled_release_utc=jun_hol_sched,
            available_ts_utc=jun_hol_avail,
        ),
    ]

    monday_open = datetime(2026, 6, 21, 21, 5, 0, tzinfo=timezone.utc)
    tuesday_open = datetime(2026, 6, 23, 0, 0, 0, tzinfo=timezone.utc)
    assert get_latest_available_cftc(jun_recs, monday_open).report_date == "2026-06-09"
    assert get_latest_available_cftc(jun_recs, tuesday_open).report_date == "2026-06-16"

    pre_sd_sched, pre_sd_avail = compute_cftc_release_schedule(date(2025, 9, 23))
    sd_sched, sd_avail = compute_cftc_release_schedule(date(2025, 9, 30))
    assert sd_sched == datetime(2025, 10, 3, 19, 30, 0, tzinfo=timezone.utc)
    assert sd_avail == datetime(2025, 11, 19, 20, 30, 0, tzinfo=timezone.utc)

    sd_recs = [
        CFTCTFFRecord(
            cftc_contract_market_code="099741",
            symbol="EURUSD",
            report_date="2025-09-23",
            market_name="EURO FX",
            open_interest_all=190_000,
            dealer_positions_long_all=65_000,
            dealer_positions_short_all=60_000,
            scheduled_release_utc=pre_sd_sched,
            available_ts_utc=pre_sd_avail,
        ),
        CFTCTFFRecord(
            cftc_contract_market_code="099741",
            symbol="EURUSD",
            report_date="2025-09-30",
            market_name="EURO FX",
            open_interest_all=205_000,
            dealer_positions_long_all=90_000,
            dealer_positions_short_all=50_000,
            scheduled_release_utc=sd_sched,
            available_ts_utc=sd_avail,
        ),
    ]

    for probe_dt in (
        datetime(2025, 10, 10, 21, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 11, 18, 22, 0, 0, tzinfo=timezone.utc),
    ):
        assert get_latest_available_cftc(sd_recs, probe_dt).report_date == "2025-09-23"

    after_sd = datetime(2025, 11, 19, 20, 30, 0, tzinfo=timezone.utc)
    assert get_latest_available_cftc(sd_recs, after_sd).report_date == "2025-09-30"

    assert compute_cftc_release_utc(date(2026, 12, 30)) == datetime(
        2027, 1, 4, 20, 30, 0, tzinfo=timezone.utc
    )


def test_eom_local_equity_t_minus_1_no_fx_contamination() -> None:
    def _bar(ccy: str, ticker: str, obs_date: str, px: float) -> FXEquityIndexBar:
        return FXEquityIndexBar(
            currency=ccy,
            index_symbol=ticker,
            obs_date=obs_date,
            open=px,
            high=px,
            low=px,
            close=px,
            adj_close=px,
            provider="synthetic",
        )

    indices = {
        "JPY": [
            _bar("JPY", "^N225", "2026-02-27", 40_000.0),
            _bar("JPY", "^N225", "2026-03-30", 41_600.0),
            _bar("JPY", "^N225", "2026-03-31", 39_000.0),
        ],
        "USD": [
            _bar("USD", "^GSPC", "2026-02-27", 6_000.0),
            _bar("USD", "^GSPC", "2026-03-30", 6_000.0),
            _bar("USD", "^GSPC", "2026-03-31", 7_200.0),
        ],
    }

    diff = compute_eom_local_equity_differential(indices, month_end_date=date(2026, 3, 31))
    assert diff["JPY"] == pytest.approx(0.04, abs=1e-12)

    indices_alt = {
        **indices,
        "USD": [
            indices["USD"][0],
            indices["USD"][1],
            _bar("USD", "^GSPC", "2026-03-31", 4_800.0),
        ],
    }
    diff_alt = compute_eom_local_equity_differential(indices_alt, month_end_date=date(2026, 3, 31))
    assert diff_alt["JPY"] == pytest.approx(0.04, abs=1e-12)


def test_london_fix_dst_mismatch_mt5_mapping() -> None:
    dates = [
        date(2026, 1, 30),
        date(2026, 3, 20),
        date(2026, 7, 31),
        date(2026, 10, 30),
    ]
    assert [london_fix_to_mt5_server_hour(d) for d in dates] == [18, 19, 18, 19]
    assert [london_fix_to_utc(d).hour for d in dates] == [16, 16, 15, 16]


def test_darwinex_swap_usdcad_thursday_triple_and_lp_asymmetry() -> None:
    model = DarwinexFXCostModel(commission_bps_rt=0.50, darwinex_min_cent=True)
    week_mon = date(2026, 6, 1)
    week_days = [week_mon + timedelta(days=i) for i in range(7)]

    cad_wed = model.compute_daily_swap_usd(
        "USDCAD", -1, 0.01, 1.3700, 0.045, 0.030, week_days[2], darwinex_min_cent=True
    )
    cad_thu = model.compute_daily_swap_usd(
        "USDCAD", -1, 0.01, 1.3700, 0.045, 0.030, week_days[3], darwinex_min_cent=True
    )
    assert cad_thu / cad_wed == pytest.approx(3.0, rel=1e-9)

    eur_tue = model.compute_daily_swap_usd(
        "EURUSD", -1, 0.01, 1.1000, 0.025, 0.045, week_days[1], darwinex_min_cent=True
    )
    eur_wed = model.compute_daily_swap_usd(
        "EURUSD", -1, 0.01, 1.1000, 0.025, 0.045, week_days[2], darwinex_min_cent=True
    )
    assert eur_wed / eur_tue == pytest.approx(3.0, rel=1e-9)

    for sym, spot, rb, rq in (
        ("USDCAD", 1.3700, 0.045, 0.030),
        ("EURUSD", 1.1000, 0.025, 0.045),
        ("AUDUSD", 0.6600, 0.048, 0.045),
    ):
        for idx, d in enumerate(week_days):
            s_long = model.compute_daily_swap_usd(sym, 1, 0.01, spot, rb, rq, d)
            s_short = model.compute_daily_swap_usd(sym, -1, 0.01, spot, rb, rq, d)
            if idx in (5, 6):
                assert s_long == 0.0 and s_short == 0.0
            else:
                assert (s_long + s_short) < 0.0

    # Construct an exact theoretical swap of -0.009 USD on EURUSD (notional = 1,000 USD)
    # rate_term = (0 - m_lp) / 365 -> m_lp = 0.009 * 365 / 1000 = 0.003285
    raw_swap = model.compute_daily_swap_usd(
        "EURUSD",
        1,
        0.01,
        1.0000,
        0.04,
        0.04,
        week_days[0],
        darwinex_min_cent=False,
        stress_markup_annual=0.003285,
    )
    assert raw_swap == pytest.approx(-0.009, abs=1e-9)

    clamped_swap = model.compute_daily_swap_usd(
        "EURUSD",
        1,
        0.01,
        1.0000,
        0.04,
        0.04,
        week_days[0],
        darwinex_min_cent=True,
        stress_markup_annual=0.003285,
    )
    assert clamped_swap == pytest.approx(-0.01, abs=1e-12)

    comm_rt = model.compute_commission_usd("EURUSD", 1.0, 1.1000, round_trip=True)
    assert comm_rt == pytest.approx(5.50, abs=1e-9)


async def test_dukascopy_bi5_month_index_503_quarantine_and_jpy_scale() -> None:
    jan_url = build_dukascopy_bi5_url(
        "EURUSD", datetime(2026, 1, 15, 14, 0, tzinfo=timezone.utc)
    )
    dec_url = build_dukascopy_bi5_url(
        "EURUSD", datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    )
    assert "/2026/00/15/14h_ticks.bi5" in jan_url
    assert "/2026/11/15/14h_ticks.bi5" in dec_url

    tue_active = datetime(2026, 3, 10, 14, 0, tzinfo=timezone.utc)
    sat_closed = datetime(2026, 3, 14, 14, 0, tzinfo=timezone.utc)

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "/10/14h_ticks.bi5" in str(request.url):
            return httpx.Response(503, content=b"Service Unavailable")
        if "/14/14h_ticks.bi5" in str(request.url):
            return httpx.Response(200, content=b"")
        return httpx.Response(404)

    transport = httpx.MockTransport(_mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(TransientFetchError):
            await fetch_dukascopy_hour_bi5(
                client, "EURUSD", tue_active, max_retries=1, base_delay=0.01
            )
        sat_ticks = await fetch_dukascopy_hour_bi5(
            client, "EURUSD", sat_closed, max_retries=1, base_delay=0.01
        )
        assert sat_ticks == []

    packed = struct.pack(">IIIff", 500, 159500, 159480, 1.0, 1.0)
    decoded_raw = decode_dukascopy_tick_bytes(packed, "USDJPY")
    assert len(decoded_raw) == 1
    assert decoded_raw[0][0] == 500
    assert decoded_raw[0][1] == pytest.approx(159.500, abs=1e-9)
    assert decoded_raw[0][2] == pytest.approx(159.480, abs=1e-9)

    compressed = lzma.compress(packed)
    decoded_lzma = decode_dukascopy_tick_bytes(compressed, "USDJPY")
    assert decoded_lzma[0][1] == pytest.approx(159.500, abs=1e-9)
    assert decoded_lzma[0][2] == pytest.approx(159.480, abs=1e-9)


def test_d1_ny17_rollover_and_mt5_per_function_timezone() -> None:
    def _build_168h_week(start_utc: datetime) -> list[FXBidAskBar]:
        bars: list[FXBidAskBar] = []
        for h in range(168):
            ts = start_utc + timedelta(hours=h)
            bid = 1.1000 + 0.0001 * (h % 10)
            ask = bid + 0.0001
            bars.append(
                FXBidAskBar(
                    symbol="EURUSD",
                    timeframe="1h",
                    ts_utc=ts,
                    bid_open=bid,
                    bid_high=bid + 0.0002,
                    bid_low=bid - 0.0002,
                    bid_close=bid,
                    ask_open=ask,
                    ask_high=ask + 0.0002,
                    ask_low=ask - 0.0002,
                    ask_close=ask,
                    mid_open=0.5 * (bid + ask),
                    mid_high=0.5 * (bid + ask) + 0.0002,
                    mid_low=0.5 * (bid + ask) - 0.0002,
                    mid_close=0.5 * (bid + ask),
                    spread_pips=1.0,
                    volume=100.0,
                    provider="synthetic",
                )
            )
        return bars

    # Spring DST transition week (US switches 2026-03-08 02:00 EST -> EDT)
    spring_1h = _build_168h_week(datetime(2026, 3, 7, 0, 0, tzinfo=timezone.utc))
    spring_d1 = resample_fx_1h_to_d1_ny17(spring_1h)
    assert len(spring_d1) == 5
    assert all(b.ts_utc.weekday() < 5 for b in spring_d1)
    assert all(b.ts_utc.hour == 21 for b in spring_d1)

    # Prior winter week before DST switch (closes 22:00 UTC in EST)
    winter_1h = _build_168h_week(datetime(2026, 2, 28, 0, 0, tzinfo=timezone.utc))
    winter_d1 = resample_fx_1h_to_d1_ny17(winter_1h)
    assert len(winter_d1) == 5
    assert all(b.ts_utc.hour == 22 for b in winter_d1)

    # Autumn DST transition week (US switches 2026-11-01 02:00 EDT -> EST)
    autumn_1h = _build_168h_week(datetime(2026, 10, 31, 0, 0, tzinfo=timezone.utc))
    autumn_d1 = resample_fx_1h_to_d1_ny17(autumn_1h)
    assert len(autumn_d1) == 5
    assert all(b.ts_utc.weekday() < 5 for b in autumn_d1)
    assert all(b.ts_utc.hour == 22 for b in autumn_d1)

    # Verify Sunday 17:00 NY folds into Monday trading session (no Sunday ghost)
    sun_open_edt = datetime(2026, 3, 8, 21, 0, tzinfo=timezone.utc)
    assert fx_trading_day_ny17(sun_open_edt) == date(2026, 3, 9)

    # MT5 per-function normalization: copy_rates at GMT+3 (18:00) vs copy_ticks in UTC (15:00)
    summer_utc = datetime(2026, 7, 15, 15, 0, 0, tzinfo=timezone.utc)
    assert darwinex_mt5_utc_offset_hours(summer_utc) == 3

    server_epoch_gmt3 = int(datetime(2026, 7, 15, 18, 0, 0, tzinfo=timezone.utc).timestamp())
    tick_epoch_utc = int(summer_utc.timestamp())

    norm_rate = normalize_mt5_timestamp(server_epoch_gmt3, "copy_rates")
    norm_tick = normalize_mt5_timestamp(tick_epoch_utc, "copy_ticks")
    assert norm_rate == summer_utc
    assert norm_tick == summer_utc


async def test_fx_storage_track_isolation_and_coverage_api(tmp_path: Path) -> None:
    db_file = tmp_path / "fx_step1_api.db"
    settings = Settings(DB_PATH=str(db_file))
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    bar = FXBidAskBar(
        symbol="EURUSD",
        timeframe="1h",
        ts_utc=datetime(2026, 3, 10, 14, 0, tzinfo=timezone.utc),
        bid_open=1.1000,
        bid_high=1.1010,
        bid_low=1.0990,
        bid_close=1.1005,
        ask_open=1.1001,
        ask_high=1.1011,
        ask_low=1.0991,
        ask_close=1.1006,
        mid_open=1.10005,
        mid_high=1.10105,
        mid_low=1.09905,
        mid_close=1.10055,
        spread_pips=1.0,
        volume=500.0,
    )
    assert await storage.upsert_fx_bars([bar]) == 1
    assert await storage.upsert_fx_bars([bar]) == 1
    assert len(await storage.load_fx_bars("EURUSD", "1h")) == 1

    await storage.upsert_fx_short_rates(
        [
            FXShortRatePoint(
                currency="USD",
                obs_date="2026-03-10",
                rate_decimal=0.0435,
                rate_name="SOFR/DFF",
                source="fred:SOFR+DFF",
                available_date="2026-03-11",
            )
        ]
    )
    await storage.upsert_fx_macro_vol(
        [
            FXMacroVolPoint(
                series_id="VIXCLS",
                obs_date="2026-03-10",
                value=18.2,
                source="fred:VIXCLS",
                available_date="2026-03-11",
            )
        ]
    )
    await storage.upsert_fx_equity_indices(
        [
            FXEquityIndexBar(
                currency="USD",
                index_symbol="^GSPC",
                obs_date="2026-03-10",
                open=5900.0,
                high=5950.0,
                low=5880.0,
                close=5940.0,
                adj_close=5940.0,
            )
        ]
    )

    now = datetime.now(timezone.utc)
    await storage.record_research_trial(
        trial_id="t-etf",
        created_at_utc=now,
        strategy_name="v3_macro_orthogonal_1d",
        commission_model="ibkr_tiered",
        deadband_enabled=True,
        n_grid_candidates=2,
        cumulative_trials=2,
        verdict="NO-GO",
        track="etf_legacy",
    )
    await storage.record_research_trial(
        trial_id="t-fx",
        created_at_utc=now,
        strategy_name="fx_carry_g10",
        commission_model="darwinex_fx",
        deadband_enabled=False,
        n_grid_candidates=1,
        cumulative_trials=1,
        verdict="NO-GO",
        track="fx_g10",
    )
    assert await storage.get_cumulative_research_trials(track="etf_legacy") == 2
    assert await storage.get_cumulative_research_trials(track="fx_g10") == 1

    app = create_app(settings)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["version"] == "0.7.0"
        assert h.json()["wal_enabled"] is True

        fx_cov = client.get("/api/v1/fx/coverage")
        assert fx_cov.status_code == 200
        payload = fx_cov.json()
        assert len(payload["fx_bars_bid_ask"]) == 1
        assert len(payload["fx_short_rates"]) == 1
        assert len(payload["fx_macro_vol"]) == 1
        assert len(payload["fx_equity_indices"]) == 1
        assert payload["research_trials_by_track"]["fx_g10"]["total_trials"] == 1
