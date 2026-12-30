from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from config.settings import FX_CFTC_MARKET_MAP_DEFAULT, Settings
from core.calendar import is_us_weekly_close
from core.fx_backtester import FXPortfolioBacktester
from core.fx_cost_model import DarwinexFXCostModel
from core.fx_risk import FXMicroLotRiskManager, usd_leg_sign
from core.models import (
    CFTCTFFRecord,
    FXBidAskBar,
    FXEquityIndexBar,
    FXMacroVolPoint,
    FXShortRatePoint,
    PortfolioSnapshot,
    format_utc_iso,
)
from core.mt5_clock import fx_session_close_utc, london_fix_to_utc
from core.storage import SQLiteStorage
from strategies.fx_carry_momentum import (
    FXMacroRiskGate,
    generate_fx_carry_momentum_weights,
)
from strategies.fx_cftc_tff import generate_fx_cftc_tff_weights
from strategies.fx_eom_london_fix import generate_fx_eom_london_fix_signals
from strategies.fx_tsmom_weekly import (
    FXCrashOnlyRiskGate,
    generate_fx_tsmom_weekly_weights,
)
from validation.dsr import compute_deflated_sharpe_ratio
from validation.gatekeeper import Gatekeeper
from validation.metrics import (
    annualized_return,
    annualized_vol,
    calmar_ratio,
    max_drawdown,
    recovery_factor,
    sharpe_ratio,
    total_return,
)
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult


def _make_fx_d1_series(
    symbol: str,
    start_d: date,
    n_days: int,
    *,
    start_px: float,
    seed: int,
    drift: float = 0.0001,
    vol: float = 0.005,
    spread_pips: float = 1.0,
) -> list[FXBidAskBar]:
    rng = np.random.default_rng(seed)
    pip = 0.01 if symbol.endswith("JPY") else 0.0001
    half_sp = 0.5 * spread_pips * pip
    bars: list[FXBidAskBar] = []
    cur = start_d
    px = start_px
    created = 0
    while created < n_days:
        if cur.weekday() < 5:
            o = px
            r = float(rng.normal(drift, vol))
            c = max(0.1, o * (1.0 + r))
            hi = max(o, c) * (1.0 + abs(float(rng.normal(0.0, vol * 0.4))))
            lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, vol * 0.4))))
            bars.append(
                FXBidAskBar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=fx_session_close_utc(cur),
                    bid_open=o - half_sp,
                    bid_high=hi - half_sp,
                    bid_low=lo - half_sp,
                    bid_close=c - half_sp,
                    ask_open=o + half_sp,
                    ask_high=hi + half_sp,
                    ask_low=lo + half_sp,
                    ask_close=c + half_sp,
                    mid_open=o,
                    mid_high=hi,
                    mid_low=lo,
                    mid_close=c,
                    spread_pips=spread_pips,
                    volume=1000.0,
                    provider="synthetic",
                )
            )
            px = c
            created += 1
        cur += timedelta(days=1)
    return bars


def test_risk_microlot_vol_cap_and_aug2024_early_gate() -> None:
    settings = Settings()
    mgr = FXMicroLotRiskManager(settings, micro_lot_cap=True)
    spots = {"GBPUSD": 1.2800, "USDJPY": 152.00, "EURJPY": 165.00}

    # (a.1) Simultaneous +0.01 signals on GBPUSD, USDJPY, EURJPY with equity=$1,000
    dec_1k = mgr.compute_target_lots(
        sleeve_weights={"s3": {"GBPUSD": 0.25, "USDJPY": 0.24, "EURJPY": 0.20}},
        equity=1000.0,
        spot_prices=spots,
        usdjpy_price=152.00,
        apply_vol_targeting=False,
    )
    assert dec_1k.circuit_breaker_active is False
    assert dec_1k.micro_lot_capped is True
    open_legs = {s: l for s, l in dec_1k.target_lots.items() if abs(l) > 1e-9}
    assert len(open_legs) <= 2
    assert abs(dec_1k.net_usd_lots) <= settings.FX_LIVE_MAX_DIRECTIONAL_LOTS + 1e-9
    if len(open_legs) == 2:
        # Strictly USD-neutral pair of 2 legs (+0.01 GBPUSD short USD + +0.01 USDJPY long USD)
        assert abs(sum(usd_leg_sign(s) * l for s, l in open_legs.items())) < 1e-9
        assert dec_1k.target_lots["EURJPY"] == 0.0
    else:
        assert dec_1k.gross_lots <= settings.FX_LIVE_MAX_DIRECTIONAL_LOTS + 1e-9

    # (a.2) Same-direction USD legs must cap at strictly 1 directional micro-lot (0.01)
    dec_dir = mgr.compute_target_lots(
        sleeve_weights={"s3": {"EURUSD": 0.30, "GBPUSD": 0.25, "AUDUSD": 0.20}},
        equity=1000.0,
        spot_prices={"EURUSD": 1.10, "GBPUSD": 1.28, "AUDUSD": 0.66},
        apply_vol_targeting=False,
    )
    assert dec_dir.gross_lots == pytest.approx(0.01, abs=1e-9)
    assert sum(1 for l in dec_dir.target_lots.values() if abs(l) > 1e-9) == 1

    # (a.3) Circuit breaker at equity=$924.0 <= $925.0 blocks new entries & liquidates all
    dec_cb = mgr.compute_target_lots(
        sleeve_weights={"s3": {"GBPUSD": 0.25, "USDJPY": 0.24, "EURJPY": 0.20}},
        equity=924.0,
        spot_prices=spots,
        usdjpy_price=152.00,
        current_lots={"GBPUSD": 0.01, "USDJPY": 0.01},
        apply_vol_targeting=False,
    )
    assert dec_cb.circuit_breaker_active is True
    assert all(l == 0.0 for l in dec_cb.target_lots.values())
    assert dec_cb.gross_lots == 0.0

    # (b) Snapshot 2024-08-02 (VIX=23.39, VXV=23.41, ratio=0.999, fx_vol > Q85)
    gate = FXMacroRiskGate.from_settings(settings)
    d_aug2 = gate.step(
        date(2024, 8, 2),
        vix_ratio=23.39 / 23.41,
        fx_vol_20d=0.115,
        fx_vol_q85=0.100,
        fx_vol_q75=0.085,
        usdjpy_24h_range_atr=2.4,
    )
    assert d_aug2.state == "AMBER"
    assert d_aug2.budget_scalar == pytest.approx(0.5)
    assert d_aug2.allow_new_carry is False
    assert d_aug2.liquidate_jpy_chf_crosses is True

    # 3-day hysteresis required before returning to GREEN
    d_calm1 = gate.step(
        date(2024, 8, 6), vix_ratio=0.90, fx_vol_20d=0.075, fx_vol_q85=0.100, fx_vol_q75=0.085
    )
    d_calm2 = gate.step(
        date(2024, 8, 7), vix_ratio=0.89, fx_vol_20d=0.074, fx_vol_q85=0.100, fx_vol_q75=0.085
    )
    d_calm3 = gate.step(
        date(2024, 8, 8), vix_ratio=0.88, fx_vol_20d=0.073, fx_vol_q85=0.100, fx_vol_q75=0.085
    )
    assert d_calm1.state == "AMBER" and d_calm1.calm_streak_days == 1
    assert d_calm2.state == "AMBER" and d_calm2.calm_streak_days == 2
    assert d_calm3.state == "GREEN" and d_calm3.budget_scalar == pytest.approx(1.0)


def test_fx_sleeves_strict_no_lookahead() -> None:
    settings = Settings()
    start_d = date(2023, 1, 2)
    starts = {
        "EURUSD": 1.08,
        "GBPUSD": 1.24,
        "AUDUSD": 0.67,
        "USDJPY": 140.0,
        "USDCAD": 1.35,
        "USDCHF": 0.90,
    }
    bars_1d = {
        sym: _make_fx_d1_series(sym, start_d, 380, start_px=px, seed=10 + i)
        for i, (sym, px) in enumerate(starts.items())
    }
    d_list = sorted({b.ts_utc.date() for b in bars_1d["EURUSD"]})
    t_cut = d_list[320]

    # Mutate all D1 bars strictly after t_cut
    bars_1d_mut: dict[str, list[FXBidAskBar]] = {}
    for sym, seq in bars_1d.items():
        mut_seq: list[FXBidAskBar] = []
        for idx, b in enumerate(seq):
            if (b.ts_utc - timedelta(seconds=1)).date() > t_cut:
                mult = 1.60 if idx % 2 == 0 else 0.40
                mut_seq.append(
                    b.model_copy(
                        update={
                            "bid_open": b.bid_open * mult,
                            "bid_high": b.bid_high * mult,
                            "bid_low": b.bid_low * mult,
                            "bid_close": b.bid_close * mult,
                            "ask_open": b.ask_open * mult,
                            "ask_high": b.ask_high * mult,
                            "ask_low": b.ask_low * mult,
                            "ask_close": b.ask_close * mult,
                            "mid_open": b.mid_open * mult,
                            "mid_high": b.mid_high * mult,
                            "mid_low": b.mid_low * mult,
                            "mid_close": b.mid_close * mult,
                        }
                    )
                )
            else:
                mut_seq.append(b)
        bars_1d_mut[sym] = mut_seq

    # CFTC fixture spanning 80 weeks
    cftc_orig: list[CFTCTFFRecord] = []
    cftc_mut: list[CFTCTFFRecord] = []
    base_fri = date(2022, 9, 2)
    for w in range(110):
        fri = base_fri + timedelta(days=7 * w)
        rep = fri - timedelta(days=3)
        avail = datetime(fri.year, fri.month, fri.day, 20, 30, tzinfo=timezone.utc)
        for p_i, (sym, spec) in enumerate(FX_CFTC_MARKET_MAP_DEFAULT.items()):
            dl = 60_000 + (w * (p_i - 2) * 400)
            ds = 50_000 - (w * (p_i - 2) * 200)
            rec = CFTCTFFRecord(
                cftc_contract_market_code=spec.code,
                symbol=sym,
                report_date=rep.isoformat(),
                market_name=sym,
                open_interest_all=200_000,
                dealer_positions_long_all=max(1000, dl),
                dealer_positions_short_all=max(1000, ds),
                scheduled_release_utc=avail,
                available_ts_utc=avail,
            )
            cftc_orig.append(rec)
            if avail > fx_session_close_utc(t_cut):
                cftc_mut.append(
                    rec.model_copy(
                        update={
                            "dealer_positions_long_all": 195_000,
                            "dealer_positions_short_all": 1_000,
                        }
                    )
                )
            else:
                cftc_mut.append(rec)

    s1_orig = generate_fx_cftc_tff_weights(bars_1d, cftc_orig, settings=settings)
    s1_mut = generate_fx_cftc_tff_weights(bars_1d_mut, cftc_mut, settings=settings)
    assert any(d <= t_cut for d in s1_orig)
    for d in s1_orig:
        if d <= t_cut:
            assert s1_orig[d] == s1_mut[d]

    # Rates & VIX fixtures for Sleeve 3
    base_rates = {"USD": 0.050, "EUR": 0.035, "GBP": 0.052, "AUD": 0.044, "JPY": 0.001, "CAD": 0.048, "CHF": 0.015}
    rates_orig: dict[str, list[FXShortRatePoint]] = {c: [] for c in base_rates}
    rates_mut: dict[str, list[FXShortRatePoint]] = {c: [] for c in base_rates}
    vol_orig: dict[str, list[FXMacroVolPoint]] = {"VIXCLS": [], "VXVCLS": []}
    vol_mut: dict[str, list[FXMacroVolPoint]] = {"VIXCLS": [], "VXVCLS": []}

    for idx, d in enumerate(d_list):
        avail = (d + timedelta(days=1)).isoformat()
        for ccy, r0 in base_rates.items():
            r_val = r0 + 0.00001 * idx
            pt = FXShortRatePoint(
                currency=ccy, obs_date=d.isoformat(), rate_decimal=r_val,
                rate_name=ccy, source="syn", available_date=avail,
            )
            rates_orig[ccy].append(pt)
            rates_mut[ccy].append(
                pt.model_copy(update={"rate_decimal": r_val + 0.10}) if d > t_cut else pt
            )
        v1 = FXMacroVolPoint(series_id="VIXCLS", obs_date=d.isoformat(), value=16.0, source="syn", available_date=avail)
        v2 = FXMacroVolPoint(series_id="VXVCLS", obs_date=d.isoformat(), value=18.0, source="syn", available_date=avail)
        vol_orig["VIXCLS"].append(v1)
        vol_orig["VXVCLS"].append(v2)
        vol_mut["VIXCLS"].append(v1.model_copy(update={"value": 45.0}) if d > t_cut else v1)
        vol_mut["VXVCLS"].append(v2.model_copy(update={"value": 30.0}) if d > t_cut else v2)

    s3_orig, g3_orig = generate_fx_carry_momentum_weights(
        bars_1d, rates_orig, vol_orig, settings=settings, include_crosses=False
    )
    s3_mut, g3_mut = generate_fx_carry_momentum_weights(
        bars_1d_mut, rates_mut, vol_mut, settings=settings, include_crosses=False
    )
    for d in s3_orig:
        if d <= t_cut:
            assert s3_orig[d] == s3_mut[d]
            assert g3_orig[d] == g3_mut[d]

    # Sleeve 2 EOM no-lookahead check (Fri 2024-03-29 -> Mon 2024-04-01 12:00 London = +68h)
    t_eom = date(2024, 3, 29)
    fix_utc = london_fix_to_utc(t_eom)
    h_bars_orig: list[FXBidAskBar] = []
    for h_off in range(-30, 80):
        ts = fix_utc + timedelta(hours=h_off)
        o = 1.1000
        # Pre-fix drop on 15:00-16:00 London bar (h_off == -1) matching -phi*(+0.04) < 0
        c = 1.0940 if h_off == -1 else 1.1001
        h_bars_orig.append(
            FXBidAskBar(
                symbol="EURUSD", timeframe="1h", ts_utc=ts,
                bid_open=o - 0.00005, bid_high=max(o, c) + 0.0005, bid_low=min(o, c) - 0.0005, bid_close=c - 0.00005,
                ask_open=o + 0.00005, ask_high=max(o, c) + 0.0005, ask_low=min(o, c) - 0.0005, ask_close=c + 0.00005,
                mid_open=o, mid_high=max(o, c) + 0.0005, mid_low=min(o, c) - 0.0005, mid_close=c,
                spread_pips=1.0, volume=100.0, provider="syn",
            )
        )
    h_bars_mut = [
        b.model_copy(update={"mid_close": b.mid_close * 1.5, "bid_close": b.bid_close * 1.5, "ask_close": b.ask_close * 1.5})
        if b.ts_utc > fix_utc
        else b
        for b in h_bars_orig
    ]
    eq_idx = {
        "EUR": [
            FXEquityIndexBar(currency="EUR", index_symbol="^STOXX50E", obs_date="2024-02-29", open=100, high=100, low=100, close=100, adj_close=100),
            FXEquityIndexBar(currency="EUR", index_symbol="^STOXX50E", obs_date="2024-03-28", open=104, high=104, low=104, close=104, adj_close=104),
            FXEquityIndexBar(currency="EUR", index_symbol="^STOXX50E", obs_date="2024-03-29", open=80, high=80, low=80, close=80, adj_close=80),
        ],
        "USD": [
            FXEquityIndexBar(currency="USD", index_symbol="^GSPC", obs_date="2024-02-29", open=100, high=100, low=100, close=100, adj_close=100),
            FXEquityIndexBar(currency="USD", index_symbol="^GSPC", obs_date="2024-03-28", open=100, high=100, low=100, close=100, adj_close=100),
            FXEquityIndexBar(currency="USD", index_symbol="^GSPC", obs_date="2024-03-29", open=150, high=150, low=150, close=150, adj_close=150),
        ],
    }
    s2_orig = generate_fx_eom_london_fix_signals({"EURUSD": h_bars_orig}, eq_idx, rates_orig, settings=settings)
    s2_mut = generate_fx_eom_london_fix_signals({"EURUSD": h_bars_mut}, eq_idx, rates_orig, settings=settings)
    assert len(s2_orig) == 1
    assert s2_orig[0].direction == 1
    assert s2_orig == s2_mut


def test_fx_carry_veto_below_160bps_and_netting() -> None:
    settings = Settings(FX_CARRY_MIN_RATE_DIFF=0.016)
    start_d = date(2024, 1, 2)
    # Flat oscillating EURUSD (|M_pair| ~ 0 < 0.50) so financing veto strictly governs pure carry
    bars_1d: dict[str, list[FXBidAskBar]] = {}
    for i, (sym, px) in enumerate(
        (("EURUSD", 1.10), ("GBPUSD", 1.25), ("AUDUSD", 0.66), ("USDJPY", 150.0), ("USDCAD", 1.35), ("USDCHF", 0.88))
    ):
        if sym == "EURUSD":
            eur_bars: list[FXBidAskBar] = []
            cur_d = start_d
            c_idx = 0
            while c_idx < 100:
                if cur_d.weekday() < 5:
                    mid = 1.1000 + (0.0010 if c_idx % 2 == 0 else -0.0010)
                    eur_bars.append(
                        FXBidAskBar(
                            symbol="EURUSD", timeframe="1D", ts_utc=fx_session_close_utc(cur_d),
                            bid_open=mid - 0.00005, bid_high=mid + 0.001, bid_low=mid - 0.001, bid_close=mid - 0.00005,
                            ask_open=mid + 0.00005, ask_high=mid + 0.001, ask_low=mid - 0.001, ask_close=mid + 0.00005,
                            mid_open=mid, mid_high=mid + 0.001, mid_low=mid - 0.001, mid_close=mid,
                            spread_pips=1.0, volume=1000.0, provider="syn",
                        )
                    )
                    c_idx += 1
                cur_d += timedelta(days=1)
            bars_1d[sym] = eur_bars
        else:
            bars_1d[sym] = _make_fx_d1_series(sym, start_d, 100, start_px=px, seed=50 + i, drift=0.0, vol=0.004)

    d_list = sorted({(b.ts_utc - timedelta(seconds=1)).date() for b in bars_1d["EURUSD"]})
    # EURUSD diff = 0.005 (< 1.60% -> vetoed); USDJPY diff = 0.050 (>= 1.60% -> allowed)
    rate_vals = {"USD": 0.050, "EUR": 0.045, "GBP": 0.048, "AUD": 0.046, "CAD": 0.047, "CHF": 0.015, "JPY": 0.000}
    rates: dict[str, list[FXShortRatePoint]] = {c: [] for c in rate_vals}
    for d in d_list:
        for ccy, rv in rate_vals.items():
            rates[ccy].append(
                FXShortRatePoint(
                    currency=ccy, obs_date=d.isoformat(), rate_decimal=rv,
                    rate_name=ccy, source="syn", available_date=d.isoformat(),
                )
            )

    w_map, _ = generate_fx_carry_momentum_weights(
        bars_1d, rates, {}, settings=settings, include_crosses=False
    )
    last_w = w_map[d_list[-1]]
    assert last_w["EURUSD"] == 0.0
    assert abs(last_w["USDJPY"]) > 0.0

    # Centralized netting before lot quantization
    mgr = FXMicroLotRiskManager(settings, micro_lot_cap=False)
    dec = mgr.compute_target_lots(
        sleeve_weights={"s1": {"EURUSD": 0.20}, "s3": {"EURUSD": -0.20}},
        sleeve_allocations={"s1": 0.50, "s3": 0.50},
        equity=10_000.0,
        spot_prices={"EURUSD": 1.10},
        apply_vol_targeting=False,
    )
    assert dec.net_weights["EURUSD"] == 0.0
    assert dec.target_lots["EURUSD"] == 0.0


def test_fx_backtester_bid_ask_swaps_and_accounting() -> None:
    settings = Settings(FX_DARWINEX_MIN_CENT=True, FX_HARD_STOP_ATR_MULT=2.0)
    # Build 26 trading days of USDCAD so ATR_20d warms up, then open on Wed, hold Thu (3x swap),
    # then trigger hard stop on Friday via low wick.
    bars: list[FXBidAskBar] = []
    cur = date(2026, 5, 1)
    created = 0
    while created < 28:
        if cur.weekday() < 5:
            o = 1.3700
            c = 1.3700
            hi = 1.3740
            lo = 1.3660
            # On final day, crash bid_low well below 2*ATR stop (~1.354)
            if created == 26:
                lo = 1.3400
                c = 1.3500
            bars.append(
                FXBidAskBar(
                    symbol="USDCAD",
                    timeframe="1D",
                    ts_utc=fx_session_close_utc(cur),
                    bid_open=o - 0.0001,
                    bid_high=hi - 0.0001,
                    bid_low=lo - 0.0001,
                    bid_close=c - 0.0001,
                    ask_open=o + 0.0001,
                    ask_high=hi + 0.0001,
                    ask_low=lo + 0.0001,
                    ask_close=c + 0.0001,
                    mid_open=o,
                    mid_high=hi,
                    mid_low=lo,
                    mid_close=c,
                    spread_pips=2.0,
                    volume=1000.0,
                    provider="syn",
                )
            )
            created += 1
        cur += timedelta(days=1)

    dates = [(b.ts_utc - timedelta(seconds=1)).date() for b in bars]
    # Find a Tuesday near index 22 so next_open fills Wednesday and holds through Thursday (3x swap)
    signal_idx = next(i for i in range(21, 25) if dates[i].weekday() == 1)
    sig_weights = {
        d: {"USDCAD": (0.20 if i >= signal_idx else 0.0)}
        for i, d in enumerate(dates)
    }

    rates = {
        "USD": [FXShortRatePoint(currency="USD", obs_date=dates[0].isoformat(), rate_decimal=0.050, rate_name="SOFR", source="syn", available_date=dates[0].isoformat())],
        "CAD": [FXShortRatePoint(currency="CAD", obs_date=dates[0].isoformat(), rate_decimal=0.030, rate_name="CORRA", source="syn", available_date=dates[0].isoformat())],
    }

    bt = FXPortfolioBacktester(settings).run(
        strategy_name="test_usdcad_accounting",
        bars_1d_by_symbol={"USDCAD": bars},
        rates_by_ccy=rates,
        sleeve_weights_by_date={"s1": sig_weights},
        initial_equity=10_000.0,
        micro_lot_cap=False,
        apply_vol_targeting=False,
    )

    # First fill must be BUY at exact ask_open of Wednesday (signal_idx + 1)
    buy_trades = [t for t in bt.trades if t.side == "BUY"]
    assert len(buy_trades) >= 1
    assert buy_trades[0].fill_price == pytest.approx(bars[signal_idx + 1].ask_open, abs=1e-9)

    # Hard stop 2*ATR must trigger on the crash bar
    assert bt.stop_loss_hits >= 1
    assert any(t.reason == "hard_stop_2atr" for t in bt.trades)

    # Exact accounting reconciliation: net_pnl == gross_price_pnl + net_swap_pnl - commissions
    assert abs(
        bt.net_pnl_usd - (bt.gross_price_pnl_usd + bt.net_swap_pnl_usd - bt.total_commission_usd)
    ) < 1e-6

    # Check Thursday triple swap was applied cleanly via cost model
    cost_m = DarwinexFXCostModel()
    thu_date = dates[signal_idx + 2]
    assert thu_date.weekday() == 3
    assert cost_m.swap_multiplier("USDCAD", thu_date) == 3
    assert bt.net_swap_pnl_usd > 0.0


async def test_fx_research_track_isolation(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "track_iso.db")
    await storage.initialize()
    now = datetime.now(timezone.utc)

    for i in range(10):
        await storage.record_research_trial(
            trial_id=f"etf-{i}",
            created_at_utc=now,
            strategy_name=f"etf_strat_{i}",
            commission_model="ibkr_tiered",
            deadband_enabled=True,
            n_grid_candidates=2,
            cumulative_trials=2 * (i + 1),
            verdict="NO-GO",
            track="etf_legacy",
        )

    for i in range(3):
        await storage.record_research_trial(
            trial_id=f"fx-{i}",
            created_at_utc=now,
            strategy_name=f"fx_strat_{i}",
            commission_model="darwinex_fx",
            deadband_enabled=True,
            n_grid_candidates=1,
            cumulative_trials=i + 1,
            verdict="NO-GO",
            track="fx_g10",
        )

    n_etf = await storage.get_cumulative_research_trials(track="etf_legacy")
    n_fx = await storage.get_cumulative_research_trials(track="fx_g10")
    assert n_etf == 20
    assert n_fx == 3

    rng = np.random.default_rng(77)
    rets = [float(x) for x in rng.normal(0.0005, 0.005, size=500)]
    dsr_fx_only = compute_deflated_sharpe_ratio(rets, n_trials=n_fx)
    dsr_contaminated = compute_deflated_sharpe_ratio(rets, n_trials=n_fx + n_etf)
    assert dsr_fx_only.n_trials == 3
    assert dsr_fx_only.dsr > dsr_contaminated.dsr


def test_fx_s3_weekly_rebalance_holds_intrawk_except_gate_shift() -> None:
    settings = Settings()
    start_d = date(2024, 1, 2)
    starts = {
        "EURUSD": 1.09,
        "GBPUSD": 1.26,
        "AUDUSD": 0.67,
        "USDJPY": 145.0,
        "USDCAD": 1.34,
        "USDCHF": 0.87,
    }
    bars_1d = {
        sym: _make_fx_d1_series(sym, start_d, 140, start_px=px, seed=70 + i, drift=0.0002, vol=0.005)
        for i, (sym, px) in enumerate(starts.items())
    }
    d_list = sorted({(b.ts_utc - timedelta(seconds=1)).date() for b in bars_1d["EURUSD"]})

    rate_vals = {"USD": 0.052, "EUR": 0.035, "GBP": 0.050, "AUD": 0.044, "CAD": 0.048, "CHF": 0.015, "JPY": 0.001}
    rates: dict[str, list[FXShortRatePoint]] = {c: [] for c in rate_vals}
    vols: dict[str, list[FXMacroVolPoint]] = {"VIXCLS": [], "VXVCLS": []}

    # Pick a mid-week Monday-Tuesday for 2 consecutive AMBER days (0.98 < VIX/VXV <= 1.00)
    # and a later Tuesday for a RED spike (>1.00)
    amber_idx = next(i for i in range(95, 110) if d_list[i].weekday() == 0)
    red_idx = next(i for i in range(115, 130) if d_list[i].weekday() == 1)
    for idx, d in enumerate(d_list):
        for ccy, rv in rate_vals.items():
            rates[ccy].append(
                FXShortRatePoint(
                    currency=ccy, obs_date=d.isoformat(), rate_decimal=rv,
                    rate_name=ccy, source="syn", available_date=d.isoformat(),
                )
            )
        if idx == red_idx:
            vix_v, vxv_v = 32.0, 28.0
        elif idx in (amber_idx, amber_idx + 1):
            vix_v, vxv_v = 17.82, 18.0
        else:
            vix_v, vxv_v = 15.0, 18.0
        vols["VIXCLS"].append(
            FXMacroVolPoint(series_id="VIXCLS", obs_date=d.isoformat(), value=vix_v, source="syn", available_date=d.isoformat())
        )
        vols["VXVCLS"].append(
            FXMacroVolPoint(series_id="VXVCLS", obs_date=d.isoformat(), value=vxv_v, source="syn", available_date=d.isoformat())
        )

    w_map, g_map = generate_fx_carry_momentum_weights(
        bars_1d,
        rates,
        vols,
        settings=settings,
        include_crosses=False,
        max_pair_weight=settings.FX_MAX_PAIR_WEIGHT,
        max_gross_weight=settings.FX_MAX_GROSS_LEVERAGE,
        weekly_rebalance=True,
    )

    # Before the AMBER spell (after warmup, while GREEN), weights must stay constant Mon-Thu
    held_days_checked = 0
    for i in range(75, amber_idx):
        prev_d, curr_d = d_list[i - 1], d_list[i]
        if (
            g_map[prev_d].state == "GREEN"
            and g_map[curr_d].state == "GREEN"
            and not is_us_weekly_close(curr_d)
            and any(abs(v) > 1e-12 for v in w_map[prev_d].values())
        ):
            assert w_map[curr_d] == w_map[prev_d]
            held_days_checked += 1
    assert held_days_checked >= 8

    # Consecutive AMBER days cut once by 50% and must NOT exponentially halve (0.5^k) on day 2
    assert g_map[d_list[amber_idx]].state == "AMBER"
    assert g_map[d_list[amber_idx + 1]].state == "AMBER"
    assert w_map[d_list[amber_idx + 1]] == w_map[d_list[amber_idx]]

    # On the mid-week RED spike day (Tuesday), gate must immediately liquidate to 0.0
    assert g_map[d_list[red_idx]].state == "RED"
    assert all(v == 0.0 for v in w_map[d_list[red_idx]].values())


def test_fx_g10_unfunded_cfd_zero_rf_no_sofr_double_deduction() -> None:
    rng = np.random.default_rng(404)
    n_days = 504
    # Synthetic positive FX CFD returns (~+6% CAGR, ~5.4% vol -> Sharpe ~ +1.12 without double-deducting SOFR)
    raw = rng.normal(0.0, 1.0, size=n_days)
    raw = (raw - float(np.mean(raw))) / float(np.std(raw, ddof=1))
    rets = [float(0.00024 + 0.0034 * x) for x in raw]
    sofr_daily = [0.045 / 252.0 for _ in range(n_days)]

    base_dt = datetime(2024, 1, 2, 22, 0, tzinfo=timezone.utc)
    ts_list = [format_utc_iso(base_dt + timedelta(days=i)) for i in range(n_days)]
    eq = 10_000.0
    peak = eq
    curve = []
    for i, r in enumerate(rets):
        eq *= 1.0 + r
        peak = max(peak, eq)
        curve.append(
            PortfolioSnapshot(
                ts_utc=base_dt + timedelta(days=i),
                equity=eq,
                cash=eq,
                gross_exposure=1.0,
                net_exposure=0.5,
                vol_45d_annual=0.055,
                var_45d_1m=0.025,
                vol_scalar=1.0,
                drawdown=(eq / peak) - 1.0,
                positions={},
            )
        )

    sr_net = sharpe_ratio(rets, risk_free_returns=None)
    sr_double_deducted = sharpe_ratio(rets, risk_free_returns=sofr_daily)
    assert sr_net > 0.90
    assert sr_double_deducted < sr_net - 0.50

    cagr_v = annualized_return(rets)
    wf_fx_zero_rf = WalkForwardResult(
        strategy_name="fx_cfd_zero_rf_test",
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        folds=(
            WalkForwardFoldResult(
                fold_index=0,
                train_start="2024-01-02",
                train_end="2024-12-20",
                test_start="2025-01-02",
                test_end="2025-12-20",
                embargo_days=5,
                selected_params={"rf_cfd": 0.0},
                is_cagr=cagr_v,
                is_sharpe=sr_net,
                is_trades=10,
                oos_cagr=cagr_v,
                oos_sharpe=sr_net,
                oos_maxdd=max_drawdown(rets),
                oos_trades=10,
            ),
        ),
        n_grid_candidates=1,
        n_trials_evaluated=1,
        trial_sr_std=None,
        is_cagr_mean=cagr_v,
        oos_total_return=total_return(rets),
        oos_cagr=cagr_v,
        oos_annual_vol=annualized_vol(rets),
        oos_sharpe=sr_net,
        oos_max_drawdown=max_drawdown(rets),
        oos_return_over_maxdd=recovery_factor(rets),
        oos_calmar=calmar_ratio(rets),
        oos_recovery_factor=recovery_factor(rets),
        positive_oos_years_ratio=1.0,
        wfe=1.0,
        oos_timestamps=tuple(ts_list),
        oos_daily_returns=tuple(rets),
        oos_risk_free_returns=(),
        excess_return_used=False,
        oos_curve=tuple(curve),
        oos_monthly_var_series=tuple(0.025 for _ in range(n_days)),
    )

    rep_fx = Gatekeeper(Settings(MC_NUM_SIMULATIONS=300)).evaluate_walk_forward(
        wf_fx_zero_rf,
        asset_class="fx_g10",
        profitable_assets_ratio=0.75,
    )
    assert rep_fx.excess_return_used is False
    assert rep_fx.dsr.excess_return_used is False
    assert rep_fx.dsr.sr_obs_annualized == pytest.approx(sr_net, rel=1e-6)
    assert any("r_f=0.0" in d for d in rep_fx.diagnostics)


def test_fx_tsmom_weekly_no_lookahead_and_intrawk_hold() -> None:
    settings = Settings()
    start_d = date(2023, 1, 2)
    starts = {
        "EURUSD": 1.07,
        "GBPUSD": 1.21,
        "AUDUSD": 0.68,
        "USDJPY": 132.0,
        "USDCAD": 1.35,
        "USDCHF": 0.92,
        "EURJPY": 141.0,
        "AUDJPY": 90.0,
    }
    drifts = {
        "EURUSD": 0.0007,
        "GBPUSD": 0.0005,
        "AUDUSD": -0.0006,
        "USDJPY": 0.0009,
        "USDCAD": 0.0004,
        "USDCHF": -0.0005,
        "EURJPY": 0.0010,
        "AUDJPY": 0.0006,
    }
    bars_1d = {
        sym: _make_fx_d1_series(
            sym, start_d, 220, start_px=px, seed=120 + i, drift=drifts[sym], vol=0.0045
        )
        for i, (sym, px) in enumerate(starts.items())
    }
    d_list = sorted({(b.ts_utc - timedelta(seconds=1)).date() for b in bars_1d["EURUSD"]})

    rate_vals = {
        "USD": 0.050,
        "EUR": 0.035,
        "GBP": 0.048,
        "AUD": 0.042,
        "CAD": 0.045,
        "CHF": 0.015,
        "JPY": 0.001,
    }
    rates: dict[str, list[FXShortRatePoint]] = {c: [] for c in rate_vals}
    vols: dict[str, list[FXMacroVolPoint]] = {"VIXCLS": [], "VXVCLS": []}

    # Pick a mid-week Tuesday after 120d warmup for a 2-day severe VIX backwardation shock (>1.05)
    shock_idx = next(i for i in range(170, 195) if d_list[i].weekday() == 1)
    cut_idx = 160
    cut_date = d_list[cut_idx]

    for idx, d in enumerate(d_list):
        for ccy, rv in rate_vals.items():
            rates[ccy].append(
                FXShortRatePoint(
                    currency=ccy,
                    obs_date=d.isoformat(),
                    rate_decimal=rv,
                    rate_name=ccy,
                    source="syn",
                    available_date=d.isoformat(),
                )
            )
        if idx in (shock_idx, shock_idx + 1):
            vix_v, vxv_v = 28.0, 25.0  # R_vix = 1.12 > 1.05
        else:
            vix_v, vxv_v = 17.82, 18.0  # R_vix = 0.99 (mildly tense, stays NORMAL)
        vols["VIXCLS"].append(
            FXMacroVolPoint(
                series_id="VIXCLS",
                obs_date=d.isoformat(),
                value=vix_v,
                source="syn",
                available_date=d.isoformat(),
            )
        )
        vols["VXVCLS"].append(
            FXMacroVolPoint(
                series_id="VXVCLS",
                obs_date=d.isoformat(),
                value=vxv_v,
                source="syn",
                available_date=d.isoformat(),
            )
        )

    w_base, g_base = generate_fx_tsmom_weekly_weights(
        bars_1d, rates, vols, settings=settings
    )

    # 1) Strict causal invariance: mutate future bars, rates, and VIX after cut_date
    bars_mut: dict[str, list[FXBidAskBar]] = {}
    for sym, seq in bars_1d.items():
        mut_seq: list[FXBidAskBar] = []
        for b in seq:
            bd = (b.ts_utc - timedelta(seconds=1)).date()
            if bd > cut_date:
                mut_seq.append(
                    b.model_copy(
                        update={
                            "bid_open": b.bid_open * 1.4,
                            "bid_high": b.bid_high * 1.4,
                            "bid_low": b.bid_low * 1.4,
                            "bid_close": b.bid_close * 1.4,
                            "ask_open": b.ask_open * 1.4,
                            "ask_high": b.ask_high * 1.4,
                            "ask_low": b.ask_low * 1.4,
                            "ask_close": b.ask_close * 1.4,
                            "mid_open": b.mid_open * 1.4,
                            "mid_high": b.mid_high * 1.4,
                            "mid_low": b.mid_low * 1.4,
                            "mid_close": b.mid_close * 1.4,
                        }
                    )
                )
            else:
                mut_seq.append(b)
        bars_mut[sym] = mut_seq

    vols_mut = {
        sid: [
            pt.model_copy(update={"value": 55.0 if sid == "VIXCLS" else 20.0})
            if pt.obs_date > cut_date.isoformat()
            else pt
            for pt in seq
        ]
        for sid, seq in vols.items()
    }
    w_mut, g_mut = generate_fx_tsmom_weekly_weights(
        bars_mut, rates, vols_mut, settings=settings
    )
    for d in d_list[: cut_idx + 1]:
        assert w_mut[d] == w_base[d]
        assert g_mut[d] == g_base[d]

    # 2) Intra-week hold: Mon-Thu weights stay strictly constant while NORMAL
    held_checked = 0
    for i in range(130, shock_idx):
        prev_d, curr_d = d_list[i - 1], d_list[i]
        assert g_base[curr_d].state == "NORMAL"
        if not is_us_weekly_close(curr_d) and any(abs(v) > 1e-12 for v in w_base[prev_d].values()):
            assert w_base[curr_d] == w_base[prev_d]
            held_checked += 1
    assert held_checked >= 15

    # 3) Mid-week extreme shock cuts once by 50% and holds flat on consecutive STRESS day
    pre_shock_d = d_list[shock_idx - 1]
    shock_d1 = d_list[shock_idx]
    shock_d2 = d_list[shock_idx + 1]
    assert g_base[shock_d1].state == "STRESS"
    assert g_base[shock_d2].state == "STRESS"
    active_before = [p for p, w in w_base[pre_shock_d].items() if abs(w) > 1e-9]
    assert len(active_before) >= 2
    for p in active_before:
        assert w_base[shock_d1][p] == pytest.approx(w_base[pre_shock_d][p] * 0.5, rel=1e-9)
    assert w_base[shock_d2] == w_base[shock_d1]


def test_fx_tsmom_crash_only_gate_avoids_overthrottling() -> None:
    gate = FXCrashOnlyRiskGate(
        vix_stress_threshold=1.05,
        vix_reset_threshold=0.98,
        usdjpy_24h_atr_mult=3.5,
        hysteresis_days=3,
    )
    d0 = date(2026, 1, 5)

    # Normal & mildly tense (R_vix = 0.99 or 1.04 <= 1.05) must stay at budget_scalar = 1.0
    for offset, rv in enumerate((0.88, 0.99, 1.04)):
        dec = gate.evaluate(d0 + timedelta(days=offset), vix_ratio=rv, usdjpy_24h_range_atr=1.1)
        assert dec.state == "NORMAL"
        assert dec.budget_scalar == 1.0

    # Severe VIX backwardation (>1.05) triggers 0.5 STRESS immediately
    dec_vix = gate.evaluate(d0 + timedelta(days=3), vix_ratio=1.08, usdjpy_24h_range_atr=1.2)
    assert dec_vix.state == "STRESS"
    assert dec_vix.budget_scalar == 0.5

    # Hysteresis: 2 calm days (<0.98) keep STRESS, 3rd consecutive calm day resets to NORMAL (1.0)
    for step in (1, 2):
        dec_wait = gate.evaluate(
            d0 + timedelta(days=3 + step), vix_ratio=0.95, usdjpy_24h_range_atr=1.0
        )
        assert dec_wait.state == "STRESS"
        assert dec_wait.budget_scalar == 0.5
    dec_reset = gate.evaluate(d0 + timedelta(days=6), vix_ratio=0.95, usdjpy_24h_range_atr=1.0)
    assert dec_reset.state == "NORMAL"
    assert dec_reset.budget_scalar == 1.0

    # USDJPY 24h shock (>3.5 * ATR_20d) triggers 0.5 STRESS even under calm VIX
    dec_jpy = gate.evaluate(d0 + timedelta(days=7), vix_ratio=0.90, usdjpy_24h_range_atr=3.8)
    assert dec_jpy.state == "STRESS"
    assert dec_jpy.budget_scalar == 0.5
    for step in (1, 2):
        assert (
            gate.evaluate(
                d0 + timedelta(days=7 + step), vix_ratio=0.92, usdjpy_24h_range_atr=1.0
            ).state
            == "STRESS"
        )
    dec_jpy_reset = gate.evaluate(
        d0 + timedelta(days=10), vix_ratio=0.92, usdjpy_24h_range_atr=1.0
    )
    assert dec_jpy_reset.state == "NORMAL"
    assert dec_jpy_reset.budget_scalar == 1.0
