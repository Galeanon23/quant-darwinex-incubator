from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agents.executor import ExecutorAgent, SimulationBroker
from agents.risk import RiskAgent
from config.settings import Settings
from core.models import Bar, Signal
from core.risk_engine import DarwinexRiskEngine
from core.storage import SQLiteStorage
from scripts.run_step2_sim import run_simulation_loop


def _make_bar(
    ts: datetime,
    *,
    symbol: str = "SPY",
    o: float,
    c: float,
    h: float | None = None,
    l: float | None = None,
    timeframe: str = "1D",
) -> Bar:
    hi = h if h is not None else max(o, c) + 0.5
    lo = l if l is not None else min(o, c) - 0.5
    return Bar(
        symbol=symbol,
        timeframe=timeframe,
        ts_utc=ts,
        open=o,
        high=hi,
        low=lo,
        close=c,
        volume=100_000.0,
        adj_close=c,
        is_us_rth=True,
        provider="synthetic",
    )


def test_darwinex_risk_engine_23pct_vol_and_low_vol_cap() -> None:
    engine = DarwinexRiskEngine(
        target_annual_vol=0.115,
        target_monthly_var_95=0.055,
        vol_window_days=45,
        vol_floor_annual=0.04,
        max_gross_leverage=1.50,
    )

    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 1.0, size=45)
    raw = raw - np.mean(raw)
    target_daily_std = 0.23 / math.sqrt(252.0)
    scaled_23pct = (raw / np.std(raw, ddof=1)) * target_daily_std

    metrics_high = engine.compute([float(x) for x in scaled_23pct])
    assert metrics_high.is_warmup is False
    assert metrics_high.vol_45d_annual == pytest.approx(0.23, rel=1e-3)
    assert metrics_high.vol_scalar == pytest.approx(0.50, abs=0.06)

    low_vol_returns = [0.0005 if i % 2 == 0 else -0.0005 for i in range(45)]
    metrics_low = engine.compute(low_vol_returns)
    assert metrics_low.vol_45d_annual == pytest.approx(0.04, rel=1e-6)
    assert metrics_low.vol_scalar == pytest.approx(1.50, rel=1e-6)

    warmup_metrics = engine.compute(low_vol_returns[:20])
    assert warmup_metrics.is_warmup is True
    assert warmup_metrics.vol_scalar <= 1.0


async def test_risk_agent_clips_weights_and_enforces_gross_leverage() -> None:
    settings = Settings(
        MAX_ASSET_WEIGHT=0.35,
        MAX_GROSS_LEVERAGE=1.50,
        INITIAL_CAPITAL_USD=10_000.0,
    )
    risk_agent = RiskAgent(settings)
    ts = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)

    symbols = ["SPY", "QQQ", "GLD", "USO", "TLT", "FXE"]
    signals = [
        Signal(
            strategy_id="test_strat",
            symbol=sym,
            timeframe="1D",
            ts_utc=ts,
            direction="LONG",
            strength=0.60,
            target_weight=0.60,
            reason="entry",
        )
        for sym in symbols
    ]
    prices = {sym: 100.0 for sym in symbols}
    low_vol_returns = [0.0005 if i % 2 == 0 else -0.0005 for i in range(45)]

    decisions = await risk_agent.check_risk(
        signals,
        equity=10_000.0,
        current_positions={},
        reference_prices=prices,
        daily_returns_history=low_vol_returns,
        ts_utc=ts,
    )
    total_abs_w = sum(abs(d.target_weight) for d in decisions)
    assert total_abs_w <= settings.MAX_GROSS_LEVERAGE + 1e-9
    for dec in decisions:
        assert abs(dec.target_weight) <= settings.MAX_ASSET_WEIGHT + 1e-9
        assert dec.approved is True
        assert dec.adjusted_quantity == float(int(dec.adjusted_quantity))


async def test_executor_next_open_slippage_commission_and_accounting() -> None:
    settings = Settings(
        INITIAL_CAPITAL_USD=50_000.0,
        SLIPPAGE_TICKS=1.5,
        TICK_SIZE_USD=0.01,
        COMMISSION_MODEL="ibkr_fixed",
        COMMISSION_PER_SHARE=0.005,
        MIN_COMMISSION_USD=1.0,
        MAX_ASSET_WEIGHT=0.50,
        MAX_GROSS_LEVERAGE=1.50,
    )
    broker = SimulationBroker(settings)
    executor = ExecutorAgent(settings, broker=broker)
    risk_agent = RiskAgent(settings)

    t0 = datetime(2025, 1, 13, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2025, 1, 14, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)

    b0 = _make_bar(t0, symbol="USO", o=19.80, c=20.00)
    b1 = _make_bar(t1, symbol="USO", o=20.10, c=21.00)
    b2 = _make_bar(t2, symbol="USO", o=21.20, c=21.50)

    broker.mark_to_market(t0, {"USO": b0})
    buy_signal = Signal(
        strategy_id="test",
        symbol="USO",
        timeframe="1D",
        ts_utc=t0,
        direction="LONG",
        strength=0.40,
        target_weight=0.40,
        reason="buy_test",
    )
    decisions_buy = await risk_agent.check_risk(
        [buy_signal],
        equity=broker.current_equity(),
        current_positions={},
        reference_prices={"USO": b0.close},
        daily_returns_history=[],
        ts_utc=t0,
    )
    fills_buy = await executor.execute(decisions_buy, {"USO": b1})
    assert len(fills_buy) == 1
    buy_fill = fills_buy[0]
    assert buy_fill.ts_utc == t1
    assert buy_fill.side == "BUY"
    assert buy_fill.filled_quantity == 500.0
    assert buy_fill.fill_price == pytest.approx(20.10 + 1.5 * 0.01, abs=1e-9)
    assert buy_fill.slippage_usd == pytest.approx(500.0 * 0.015, abs=1e-9)
    assert buy_fill.commission_usd == pytest.approx(max(1.0, 500.0 * 0.005), abs=1e-9)

    snap1 = broker.mark_to_market(t1, {"USO": b1})
    mv1 = broker.positions["USO"].quantity * b1.close
    assert abs(snap1.equity - (snap1.cash + mv1)) < 1e-6

    sell_signal = Signal(
        strategy_id="test",
        symbol="USO",
        timeframe="1D",
        ts_utc=t1,
        direction="FLAT",
        strength=0.0,
        target_weight=0.0,
        reason="exit_test",
    )
    decisions_sell = await risk_agent.check_risk(
        [sell_signal],
        equity=snap1.equity,
        current_positions=broker.current_position_quantities(),
        reference_prices={"USO": b1.close},
        daily_returns_history=[],
        ts_utc=t1,
    )
    fills_sell = await executor.execute(decisions_sell, {"USO": b2})
    assert len(fills_sell) == 1
    sell_fill = fills_sell[0]
    assert sell_fill.ts_utc == t2
    assert sell_fill.side == "SELL"
    assert sell_fill.fill_price == pytest.approx(21.20 - 1.5 * 0.01, abs=1e-9)
    assert sell_fill.commission_usd == pytest.approx(2.50, abs=1e-9)

    snap2 = broker.mark_to_market(t2, {"USO": b2})
    assert broker.positions["USO"].quantity == 0
    assert abs(snap2.equity - snap2.cash) < 1e-6

    small_signal = Signal(
        strategy_id="test",
        symbol="SPY",
        timeframe="1D",
        ts_utc=t2,
        direction="LONG",
        strength=0.10,
        target_weight=0.10,
        reason="small_test",
    )
    dec_small = await risk_agent.check_risk(
        [small_signal],
        equity=snap2.equity,
        current_positions={},
        reference_prices={"SPY": 500.0},
        daily_returns_history=[],
        ts_utc=t2,
    )
    cancelled = await executor.execute(
        dec_small,
        {},
        cancel_unfilled_at_end=True,
        final_ts_utc=t2,
    )
    assert len(cancelled) == 1
    assert cancelled[0].status == "CANCELLED"


async def test_simulation_persistence_in_sqlite_wal(tmp_path: Path) -> None:
    db_path = tmp_path / "sim_wal.db"
    settings = Settings(
        DB_PATH=str(db_path),
        UNIVERSE=["SPY"],
        INITIAL_CAPITAL_USD=10_000.0,
        COMMISSION_MODEL="ibkr_fixed",
    )
    storage = SQLiteStorage(db_path)
    await storage.initialize()
    assert await storage.get_journal_mode() == "wal"

    bars: list[Bar] = []
    signals: list[Signal] = []
    start = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    prices = [100.0, 102.0, 105.0, 103.0, 106.0]
    for i, px in enumerate(prices):
        ts = start + timedelta(days=i)
        bars.append(_make_bar(ts, symbol="SPY", o=px - 0.5, c=px))
        weight = 0.25 if i in {0, 1, 2} else 0.0
        direction = "LONG" if weight > 0 else "FLAT"
        signals.append(
            Signal(
                strategy_id="test_persist",
                symbol="SPY",
                timeframe="1D",
                ts_utc=ts,
                direction=direction,
                strength=abs(weight),
                target_weight=weight,
                reason="test",
            )
        )

    await storage.upsert_bars(bars)
    loaded = await storage.load_bars("SPY", "1D", rth_only=True)
    assert len(loaded) == 5

    res = await run_simulation_loop(
        strategy_name="mean_reversion_1d",
        timeframe="1D",
        execution_bars_by_symbol={"SPY": loaded},
        signals=signals,
        settings=settings,
        params={"test": True},
        sim_id="sim-test-001",
    )

    for pt in res.curve:
        pos_val = sum(
            qty * next(b.close for b in loaded if b.ts_utc == pt.ts_utc)
            for qty in pt.positions.values()
        )
        assert abs(pt.equity - (pt.cash + pos_val)) < 1e-6

    await storage.save_simulation(res.summary, res.trades, res.curve)

    runs = await storage.get_simulation_runs()
    saved_trades = await storage.get_simulated_trades("sim-test-001")
    saved_curve = await storage.get_equity_curve("sim-test-001")

    assert len(runs) == 1
    assert runs[0]["sim_id"] == "sim-test-001"
    assert len(saved_trades) == res.summary.total_trades
    assert len(saved_trades) >= 2
    assert saved_trades[0]["commission_usd"] == pytest.approx(1.0, abs=1e-9)
    assert len(saved_curve) == 5
