from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agents.analyst import V3_MACRO_ORTHOGONAL_1D_ID, AnalystAgent
from agents.executor import SimulationBroker, build_cash_yield_series
from brokers.ibkr_adapter import IBKRPaperAdapter
from config.settings import Settings
from core.calendar import is_us_weekly_close, trading_date_ny
from core.models import Bar, PortfolioSnapshot, Signal, format_utc_iso
from core.storage import SQLiteStorage
from runtime.orchestrator import PaperTradingOrchestrator
from scripts.run_step2_sim import run_simulation_loop
from strategies.equity_long_mr import (
    generate_equity_long_mr_portfolio,
    generate_equity_long_mr_signals,
)
from strategies.weekly_macro_momentum import generate_weekly_macro_momentum_portfolio
from validation.gatekeeper import Gatekeeper
from validation.metrics import (
    annualized_return,
    annualized_vol,
    max_drawdown,
    return_over_maxdd,
    sharpe_ratio,
    total_return,
)
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult


def _make_1d_series(
    symbol: str,
    n_days: int,
    seed: int,
    *,
    drift: float = 0.0005,
    vol: float = 0.010,
    start_dt: datetime | None = None,
) -> list[Bar]:
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    cur = start_dt or datetime(2023, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0 + seed * 3.0
    created = 0
    while created < n_days:
        if cur.weekday() < 5:
            ret = float(rng.normal(drift, vol))
            o = price
            c = max(5.0, o * (1.0 + ret))
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe="1D",
                    ts_utc=cur,
                    open=o,
                    high=max(o, c) * 1.004,
                    low=min(o, c) * 0.996,
                    close=c,
                    volume=200_000.0,
                    adj_close=c,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            price = c
            created += 1
        cur += timedelta(days=1)
    return bars


def _mutate_after(bars: list[Bar], t_cut: datetime) -> list[Bar]:
    out: list[Bar] = []
    for idx, bar in enumerate(bars):
        if bar.ts_utc > t_cut:
            mult = 1.65 if idx % 2 == 0 else 0.35
            out.append(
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
            out.append(bar)
    return out


async def test_v3_strategies_strict_no_lookahead_invariance() -> None:
    orig = {
        "SPY": _make_1d_series("SPY", n_days=260, seed=11, drift=0.0007),
        "QQQ": _make_1d_series("QQQ", n_days=260, seed=12, drift=0.0008),
        "GLD": _make_1d_series("GLD", n_days=260, seed=13, drift=0.0004),
        "TLT": _make_1d_series("TLT", n_days=260, seed=14, drift=-0.0002),
    }
    t_cut = orig["SPY"][225].ts_utc
    mutated = {sym: _mutate_after(seq, t_cut) for sym, seq in orig.items()}

    wk_orig = [
        s for s in generate_weekly_macro_momentum_portfolio(orig, top_k_assets=2)
        if s.ts_utc <= t_cut
    ]
    wk_mut = [
        s for s in generate_weekly_macro_momentum_portfolio(mutated, top_k_assets=2)
        if s.ts_utc <= t_cut
    ]
    assert len(wk_orig) > 0
    assert wk_orig == wk_mut

    eq_orig = [
        s for s in generate_equity_long_mr_portfolio(orig, equity_symbols=["SPY", "QQQ"])
        if s.ts_utc <= t_cut
    ]
    eq_mut = [
        s for s in generate_equity_long_mr_portfolio(mutated, equity_symbols=["SPY", "QQQ"])
        if s.ts_utc <= t_cut
    ]
    assert len(eq_orig) > 0
    assert eq_orig == eq_mut

    analyst = AnalystAgent(Settings())
    comb_orig = [
        s for s in await analyst.evaluate(V3_MACRO_ORTHOGONAL_1D_ID, orig)
        if s.ts_utc <= t_cut
    ]
    comb_mut = [
        s for s in await analyst.evaluate(V3_MACRO_ORTHOGONAL_1D_ID, mutated)
        if s.ts_utc <= t_cut
    ]
    assert len(comb_orig) > 0
    assert comb_orig == comb_mut


def test_weekly_macro_momentum_only_changes_weights_on_weekly_closes() -> None:
    bars_map = {
        "SPY": _make_1d_series("SPY", n_days=220, seed=21, drift=0.0009),
        "GLD": _make_1d_series("GLD", n_days=220, seed=22, drift=0.0006),
        "IEF": _make_1d_series("IEF", n_days=220, seed=23, drift=-0.0004),
    }
    signals = generate_weekly_macro_momentum_portfolio(bars_map, top_k_assets=2)

    by_ts: dict[datetime, dict[str, float]] = {}
    for sig in signals:
        assert sig.target_weight >= 0.0
        by_ts.setdefault(sig.ts_utc, {})[sig.symbol] = sig.target_weight

    ordered_ts = sorted(by_ts.keys())
    weight_changes = 0
    for prev_ts, curr_ts in zip(ordered_ts, ordered_ts[1:]):
        prev_w = by_ts[prev_ts]
        curr_w = by_ts[curr_ts]
        if curr_w != prev_w:
            weight_changes += 1
            assert is_us_weekly_close(trading_date_ny(curr_ts)) is True
        elif not is_us_weekly_close(trading_date_ny(curr_ts)):
            assert curr_w == prev_w

    assert weight_changes >= 1


def test_equity_long_mr_never_emits_negative_weights_and_respects_sma200() -> None:
    bars: list[Bar] = []
    cur = datetime(2023, 1, 2, 0, 0, tzinfo=timezone.utc)
    price = 100.0
    created = 0
    while created < 260:
        if cur.weekday() < 5:
            if created < 205:
                step = 0.006 if created % 2 == 0 else -0.0052
            elif created in {205, 206, 207}:
                step = 0.007
            elif created in {209, 210, 211}:
                step = -0.0075
            elif created >= 225:
                step = -0.007 if created % 2 == 0 else -0.004
            else:
                step = 0.003
            price = max(10.0, price * (1.0 + step))
            bars.append(
                Bar(
                    symbol="SPY",
                    timeframe="1D",
                    ts_utc=cur,
                    open=price,
                    high=price * 1.003,
                    low=price * 0.997,
                    close=price,
                    volume=100_000.0,
                    adj_close=price,
                    is_us_rth=True,
                    provider="synthetic",
                )
            )
            created += 1
        cur += timedelta(days=1)

    signals = generate_equity_long_mr_signals(bars)
    assert all(s.target_weight >= 0.0 for s in signals)
    assert all(s.direction in {"LONG", "FLAT"} for s in signals)
    assert signals[207].metadata["rsi"] is not None and signals[207].metadata["rsi"] > 85.0
    assert signals[207].target_weight == 0.0
    assert any(s.reason == "eq_mr_long_entry" for s in signals[208:215])
    assert any(s.reason == "below_sma200_filtered" for s in signals[230:])


async def test_bil_cash_yield_accrual_and_exact_accounting_reconciliation() -> None:
    start = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    bil_prices = [100.0, 100.10, 100.25, 100.40]
    spy_prices = [500.0, 502.0, 505.0, 504.0]

    bil_bars = [
        Bar(
            symbol="BIL",
            timeframe="1D",
            ts_utc=start + timedelta(days=i),
            open=px,
            high=px,
            low=px,
            close=px,
            volume=100_000.0,
            adj_close=px,
            is_us_rth=True,
            provider="synthetic",
        )
        for i, px in enumerate(bil_prices)
    ]
    spy_bars = [
        Bar(
            symbol="SPY",
            timeframe="1D",
            ts_utc=start + timedelta(days=i),
            open=px,
            high=px + 1.0,
            low=px - 1.0,
            close=px,
            volume=100_000.0,
            adj_close=px,
            is_us_rth=True,
            provider="synthetic",
        )
        for i, px in enumerate(spy_prices)
    ]
    cash_series = build_cash_yield_series(bil_bars)

    settings = Settings(INITIAL_CAPITAL_USD=10_000.0, COMMISSION_MODEL="ibkr_tiered")
    broker_all_cash = SimulationBroker(settings)
    for b in spy_bars:
        broker_all_cash.accrue_cash_yield(b.ts_utc, cash_series)
        snap = broker_all_cash.mark_to_market(b.ts_utc, {"SPY": b})
        assert abs(snap.equity - snap.cash) < 1e-6

    expected_final_cash = 10_000.0 * (100.40 / 100.0)
    assert broker_all_cash.cash == pytest.approx(expected_final_cash, rel=1e-9)
    assert broker_all_cash.total_cash_yield_usd == pytest.approx(expected_final_cash - 10_000.0, rel=1e-9)
    assert broker_all_cash.total_commissions == 0.0

    partial_signals = [
        Signal(
            strategy_id="test_cash",
            symbol="SPY",
            timeframe="1D",
            ts_utc=b.ts_utc,
            direction="LONG",
            strength=0.30,
            target_weight=0.30,
            reason="partial",
        )
        for b in spy_bars
    ]
    sim_with_bil = await run_simulation_loop(
        strategy_name="equity_long_mr_1d",
        timeframe="1D",
        execution_bars_by_symbol={"SPY": spy_bars},
        signals=partial_signals,
        settings=settings,
        apply_deadband=True,
        cash_yield_series=cash_series,
    )
    assert sim_with_bil.total_cash_yield_usd > 0.0
    for idx, pt in enumerate(sim_with_bil.curve):
        mv = sum(qty * spy_bars[idx].close for qty in pt.positions.values())
        assert abs(pt.equity - (pt.cash + mv)) < 1e-6


async def test_gatekeeper_dual_verdict_realistic_go_vs_strict_nogo_and_safety_lock(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2026)
    n_days = 630
    base_pattern = np.array([0.0055, -0.0022, 0.0048, -0.0025, 0.0042, -0.0030] * 105, dtype=np.float64)
    jitter = rng.normal(0.0, 0.0012, size=n_days)
    raw = base_pattern + jitter
    raw = (raw - float(np.mean(raw))) / float(np.std(raw, ddof=1))
    target_daily_vol = 0.095 / np.sqrt(252.0)
    target_daily_mean = (1.36 / np.sqrt(252.0)) * target_daily_vol
    rets = [float(target_daily_mean + x * target_daily_vol) for x in raw]

    base = datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
    ts_list = [format_utc_iso(base + timedelta(days=i)) for i in range(n_days)]
    eq = 10_000.0
    peak = eq
    curve = []
    for i, r in enumerate(rets):
        eq *= 1.0 + r
        peak = max(peak, eq)
        curve.append(
            PortfolioSnapshot(
                ts_utc=base + timedelta(days=i),
                equity=eq,
                cash=eq * 0.4,
                gross_exposure=0.6,
                net_exposure=0.6,
                vol_45d_annual=0.10,
                var_45d_1m=0.054,
                vol_scalar=1.0,
                drawdown=(eq / peak) - 1.0,
                positions={},
            )
        )

    oos_cagr = annualized_return(rets)
    is_cagr = oos_cagr / 0.52
    wf = WalkForwardResult(
        strategy_name="v3_macro_orthogonal_1d",
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        folds=(
            WalkForwardFoldResult(
                fold_index=0,
                train_start="2023-01-02",
                train_end="2023-12-22",
                test_start="2024-01-02",
                test_end="2025-12-10",
                embargo_days=5,
                selected_params={"v3_weights": [0.7, 0.3]},
                is_cagr=is_cagr,
                is_sharpe=1.6,
                is_trades=40,
                oos_cagr=oos_cagr,
                oos_sharpe=sharpe_ratio(rets),
                oos_maxdd=max_drawdown(rets),
                oos_trades=32,
            ),
        ),
        n_grid_candidates=2,
        n_trials_evaluated=2,
        trial_sr_std=None,
        is_cagr_mean=is_cagr,
        oos_total_return=total_return(rets),
        oos_cagr=oos_cagr,
        oos_annual_vol=annualized_vol(rets),
        oos_sharpe=sharpe_ratio(rets),
        oos_max_drawdown=max_drawdown(rets),
        oos_return_over_maxdd=return_over_maxdd(rets),
        wfe=oos_cagr / is_cagr,
        oos_timestamps=tuple(ts_list),
        oos_daily_returns=tuple(rets),
        oos_curve=tuple(curve),
        oos_monthly_var_series=tuple(0.054 for _ in range(n_days)),
        is_baseline_mean=target_daily_mean,
        is_baseline_std=target_daily_vol,
        notes=(),
    )

    db_file = tmp_path / "dual_gate.db"
    settings = Settings(DB_PATH=str(db_file), MC_NUM_SIMULATIONS=500)
    report = Gatekeeper(settings).evaluate_walk_forward(wf, val_id="val-dual-test")

    assert report.verdict_realistic == "GO"
    assert report.realistic_etf_audit.failed_gates == ()
    assert report.verdict_strict == "NO-GO"
    assert report.verdict == "NO-GO"
    assert "sharpe_oos" in report.failed_gates
    assert "wfe" in report.failed_gates

    storage = SQLiteStorage(db_file)
    await storage.initialize()
    await storage.save_validation_report(report)

    latest = await storage.get_latest_validations()
    assert latest[0]["verdict"] == "NO-GO"
    assert latest[0]["verdict_strict"] == "NO-GO"
    assert latest[0]["verdict_realistic"] == "GO"

    orch = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=IBKRPaperAdapter(port=7497),
        strategy_name="v3_macro_orthogonal_1d",
        allow_nogo_smoke_test=True,
        console_logs=False,
    )
    with pytest.raises(PermissionError, match="NO-GO"):
        await orch.run_cycles(max_cycles=1)
