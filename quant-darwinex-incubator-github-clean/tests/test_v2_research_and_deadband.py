from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agents.analyst import V2_ORTHOGONAL_1D_ID, AnalystAgent
from agents.executor import ExecutorAgent, SimulationBroker
from agents.risk import RiskAgent
from config.settings import Settings
from core.models import Bar, OrderIntent, PaperSessionSummary, RiskDecision, Signal
from core.storage import SQLiteStorage
from runtime.orchestrator import compute_incubation_readiness
from strategies.trend_breakout_1d import generate_trend_breakout_portfolio


def _make_1d_bars(symbol: str, n_days: int, seed: int) -> list[Bar]:
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    cur = datetime(2023, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0 + seed * 5.0
    created = 0
    while created < n_days:
        if cur.weekday() < 5:
            ret = float(rng.normal(0.0004, 0.011))
            o = price
            c = max(5.0, o * (1.0 + ret))
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=cur,
                    open=o,
                    high=max(o, c) * 1.005,
                    low=min(o, c) * 0.995,
                    close=c,
                    volume=150_000.0,
                    adj_close=c,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            price = c
            created += 1
        cur += timedelta(days=1)
    return bars


async def test_trend_breakout_1d_and_v2_orthogonal_strict_no_lookahead() -> None:
    orig = {
        "SPY": _make_1d_bars("SPY", n_days=240, seed=1),
        "GLD": _make_1d_bars("GLD", n_days=240, seed=2),
        "TLT": _make_1d_bars("TLT", n_days=240, seed=3),
    }
    t_cut = orig["SPY"][190].ts_utc

    mutated: dict[str, list[Bar]] = {}
    for sym, seq in orig.items():
        mut_seq: list[Bar] = []
        for idx, bar in enumerate(seq):
            if bar.ts_utc > t_cut:
                mult = 1.6 if idx % 2 == 0 else 0.4
                mut_seq.append(
                    bar.model_copy(
                        update={
                            "open": bar.open * mult,
                            "high": bar.high * mult,
                            "low": bar.low * mult,
                            "close": bar.close * mult,
                            "adj_close": bar.close * mult,
                        }
                    )
                )
            else:
                mut_seq.append(bar)
        mutated[sym] = mut_seq

    trend_orig = [s for s in generate_trend_breakout_portfolio(orig) if s.ts_utc <= t_cut]
    trend_mut = [s for s in generate_trend_breakout_portfolio(mutated) if s.ts_utc <= t_cut]
    assert len(trend_orig) > 0
    assert trend_orig == trend_mut

    analyst = AnalystAgent(Settings())
    comb_orig = [
        s for s in await analyst.evaluate(V2_ORTHOGONAL_1D_ID, orig) if s.ts_utc <= t_cut
    ]
    comb_mut = [
        s for s in await analyst.evaluate(V2_ORTHOGONAL_1D_ID, mutated) if s.ts_utc <= t_cut
    ]
    assert len(comb_orig) > 0
    assert comb_orig == comb_mut


async def test_risk_agent_deadband_skips_micro_rebalance_but_always_closes() -> None:
    settings = Settings(
        REBALANCE_DEADBAND_WEIGHT=0.03,
        MIN_ORDER_NOTIONAL_USD=250.0,
        MAX_ASSET_WEIGHT=0.35,
        MAX_GROSS_LEVERAGE=1.80,
    )
    risk = RiskAgent(settings, apply_deadband=True)
    ts = datetime(2025, 2, 10, 0, 0, tzinfo=timezone.utc)
    neutral_vol_returns = [0.0072 if i % 2 == 0 else -0.0072 for i in range(45)]

    small_drift_sig = Signal(
        strategy_id="trend_breakout_1d",
        symbol="SPY",
        timeframe="1D",
        ts_utc=ts,
        direction="LONG",
        strength=0.22,
        target_weight=0.22,
        reason="trend_hold",
    )
    dec_skip = await risk.check_risk(
        [small_drift_sig],
        equity=10_000.0,
        current_positions={"SPY": 20},
        reference_prices={"SPY": 100.0},
        daily_returns_history=neutral_vol_returns,
        ts_utc=ts,
    )
    assert len(dec_skip) == 1
    assert dec_skip[0].approved is False
    assert dec_skip[0].reason == "rebalance_deadband"

    tiny_open_sig = Signal(
        strategy_id="trend_breakout_1d",
        symbol="USO",
        timeframe="1D",
        ts_utc=ts,
        direction="LONG",
        strength=0.02,
        target_weight=0.02,
        reason="tiny_entry",
    )
    dec_tiny = await risk.check_risk(
        [tiny_open_sig],
        equity=10_000.0,
        current_positions={},
        reference_prices={"USO": 50.0},
        daily_returns_history=neutral_vol_returns,
        ts_utc=ts,
    )
    assert dec_tiny[0].approved is False
    assert dec_tiny[0].reason == "below_min_order_notional"

    valid_open_sig = Signal(
        strategy_id="trend_breakout_1d",
        symbol="USO",
        timeframe="1D",
        ts_utc=ts,
        direction="LONG",
        strength=0.20,
        target_weight=0.20,
        reason="valid_entry",
    )
    dec_open = await risk.check_risk(
        [valid_open_sig],
        equity=10_000.0,
        current_positions={},
        reference_prices={"USO": 50.0},
        daily_returns_history=neutral_vol_returns,
        ts_utc=ts,
    )
    assert dec_open[0].approved is True
    assert dec_open[0].adjusted_quantity >= 5.0

    close_sig = Signal(
        strategy_id="trend_breakout_1d",
        symbol="SPY",
        timeframe="1D",
        ts_utc=ts,
        direction="FLAT",
        strength=0.0,
        target_weight=0.0,
        reason="trend_flat",
    )
    dec_close = await risk.check_risk(
        [close_sig],
        equity=10_000.0,
        current_positions={"SPY": 1},
        reference_prices={"SPY": 100.0},
        daily_returns_history=neutral_vol_returns,
        ts_utc=ts,
    )
    assert dec_close[0].approved is True
    assert dec_close[0].side == "SELL"
    assert dec_close[0].adjusted_quantity == 1.0


async def test_ibkr_tiered_vs_ibkr_fixed_commission_models() -> None:
    t0 = datetime(2025, 1, 13, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2025, 1, 14, 0, 0, tzinfo=timezone.utc)
    bar_next = Bar(
        symbol="USO",
        timeframe="1D",
        ts_utc=t1,
        open=20.0,
        high=21.0,
        low=19.5,
        close=20.5,
        volume=100_000.0,
        adj_close=20.5,
        is_us_rth=True,
        provider="synthetic",
    )

    def _decision(qty: float) -> RiskDecision:
        intent = OrderIntent(
            intent_id=f"ord-{int(qty)}",
            strategy_id="test",
            symbol="USO",
            ts_utc=t0,
            side="BUY",
            quantity=qty,
        )
        return RiskDecision(
            intent_id=intent.intent_id,
            approved=True,
            adjusted_quantity=qty,
            ts_utc=t0,
            symbol="USO",
            side="BUY",
            order_intent=intent,
        )

    tiered_cfg = Settings(COMMISSION_MODEL="ibkr_tiered")
    fixed_cfg = Settings(COMMISSION_MODEL="ibkr_fixed")

    ex_tiered_small = ExecutorAgent(tiered_cfg, broker=SimulationBroker(tiered_cfg))
    ex_fixed_small = ExecutorAgent(fixed_cfg, broker=SimulationBroker(fixed_cfg))

    fill_t_small = (await ex_tiered_small.execute([_decision(50.0)], {"USO": bar_next}))[0]
    fill_f_small = (await ex_fixed_small.execute([_decision(50.0)], {"USO": bar_next}))[0]

    assert fill_t_small.commission_usd == pytest.approx(0.35, abs=1e-9)
    assert fill_f_small.commission_usd == pytest.approx(1.00, abs=1e-9)
    assert fill_t_small.fill_price == pytest.approx(20.015, abs=1e-9)
    assert fill_f_small.fill_price == pytest.approx(20.015, abs=1e-9)

    ex_tiered_large = ExecutorAgent(tiered_cfg, broker=SimulationBroker(tiered_cfg))
    ex_fixed_large = ExecutorAgent(fixed_cfg, broker=SimulationBroker(fixed_cfg))

    fill_t_large = (await ex_tiered_large.execute([_decision(500.0)], {"USO": bar_next}))[0]
    fill_f_large = (await ex_fixed_large.execute([_decision(500.0)], {"USO": bar_next}))[0]

    assert fill_t_large.commission_usd == pytest.approx(500.0 * 0.0035, abs=1e-9)
    assert fill_f_large.commission_usd == pytest.approx(500.0 * 0.005, abs=1e-9)


async def test_incubation_readiness_requires_live_funded_equity_not_paper_equity(tmp_path: Path) -> None:
    db_file = tmp_path / "readiness_funded.db"
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    now_ts = datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc)
    session = PaperSessionSummary(
        session_id="paper-funded-check",
        started_at_utc=now_ts,
        updated_at_utc=now_ts,
        strategy_name="v2_orthogonal_1d",
        broker_mode="mock_paper",
        status="COMPLETED",
        gate_verdict="NO-GO",
        is_smoke_test=True,
        initial_equity=10_000.0,
        current_equity=10_500.0,
        peak_equity=10_500.0,
        current_drawdown=0.0,
        cusum_s_neg=0.0,
        cycles_completed=10,
    )
    await storage.upsert_paper_session(session)

    cfg_unfunded = Settings(
        DB_PATH=str(db_file),
        LIVE_FUNDED_EQUITY_USD=0.0,
        DARWINEX_LIVE_MIN_EQUITY_USD=1000.0,
    )
    rd_unfunded = await compute_incubation_readiness("v2_orthogonal_1d", storage, cfg_unfunded)
    assert rd_unfunded.current_paper_equity_usd == 10_500.0
    assert rd_unfunded.live_funded_equity_usd == 0.0
    assert rd_unfunded.equity_target_passed is False
    assert rd_unfunded.ready_for_darwinex_live is False

    cfg_funded = Settings(
        DB_PATH=str(db_file),
        LIVE_FUNDED_EQUITY_USD=1000.0,
        DARWINEX_LIVE_MIN_EQUITY_USD=1000.0,
    )
    rd_funded = await compute_incubation_readiness("v2_orthogonal_1d", storage, cfg_funded)
    assert rd_funded.live_funded_equity_usd == 1000.0
    assert rd_funded.equity_target_passed is True


async def test_research_trials_ledger_in_sqlite_wal(tmp_path: Path) -> None:
    db_file = tmp_path / "trials.db"
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    assert await storage.get_cumulative_research_trials() == 0
    await storage.record_research_trial(
        trial_id="t-1",
        created_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        strategy_name="trend_breakout_1d",
        commission_model="ibkr_tiered",
        deadband_enabled=True,
        n_grid_candidates=3,
        cumulative_trials=3,
        verdict="NO-GO",
        notes="test",
    )
    assert await storage.get_cumulative_research_trials() == 3
    rows = await storage.get_research_trials()
    assert len(rows) == 1
    assert rows[0]["n_grid_candidates"] == 3
    assert rows[0]["deadband_enabled"] is True
