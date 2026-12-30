from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from typing import Literal

from agents.analyst import StrategyMode
from brokers.base import PaperBrokerAdapter
from brokers.ibkr_adapter import IBKRPaperAdapter
from brokers.mock_broker import MockPaperBroker
from brokers.mt5_zmq_adapter import MT5ZeroMQAdapter
from config.settings import Settings, get_settings
from core.models import Bar, parse_utc_iso
from core.storage import SQLiteStorage
from runtime.orchestrator import PaperTradingOrchestrator, compute_incubation_readiness
from strategies.mean_reversion import STRATEGY_ID as MEAN_REVERSION_ID, adjust_bars_total_return


async def _build_broker(
    *,
    broker_mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"],
    strategy_name: StrategyMode,
    settings: Settings,
    storage: SQLiteStorage,
    session_id: str | None,
    cycles: int,
) -> tuple[PaperBrokerAdapter, dict[str, list[Bar]] | None]:
    if broker_mode == "ibkr_paper":
        return (
            IBKRPaperAdapter(
                host=settings.IBKR_HOST,
                port=settings.IBKR_PORT,
                client_id=settings.IBKR_CLIENT_ID,
                tick_size=settings.TICK_SIZE_USD,
            ),
            None,
        )

    if broker_mode == "mt5_zmq":
        return (
            MT5ZeroMQAdapter(
                req_addr=settings.MT5_ZMQ_REQ_ADDR,
                sub_addr=settings.MT5_ZMQ_SUB_ADDR,
                timeout_ms=settings.MT5_ZMQ_TIMEOUT_MS,
                tick_size=settings.TICK_SIZE_USD,
            ),
            None,
        )

    tf = "1D" if strategy_name == MEAN_REVERSION_ID else "1h"
    bars_by_sym: dict[str, list[Bar]] = {}
    daily_seed: dict[str, list[Bar]] | None = None

    for sym in settings.UNIVERSE:
        loaded = await storage.load_bars(sym, tf, rth_only=(tf == "1h"))
        bars_by_sym[sym] = adjust_bars_total_return(loaded) if tf == "1D" else loaded

    if strategy_name == "combined_orthogonal":
        daily_seed = {
            sym: await storage.load_bars(sym, "1D")
            for sym in settings.UNIVERSE
        }

    all_ts = sorted({b.ts_utc for seq in bars_by_sym.values() for b in seq})
    default_start = max(0, len(all_ts) - max(cycles + 15, 30))

    broker = MockPaperBroker(
        bars_by_sym,
        initial_equity=settings.PAPER_INITIAL_EQUITY_USD,
        tick_size=settings.TICK_SIZE_USD,
        default_slippage_ticks=settings.SLIPPAGE_TICKS,
        commission_per_share=settings.COMMISSION_PER_SHARE,
        min_commission_usd=settings.MIN_COMMISSION_USD,
        start_step_index=default_start,
    )

    if session_id is not None:
        existing = await storage.get_paper_session(session_id)
        if existing is not None:
            snaps = await storage.get_paper_equity_snapshots(session_id)
            positions = await storage.get_paper_positions(session_id)
            next_idx = default_start
            if snaps and all_ts:
                last_snap_ts = parse_utc_iso(str(snaps[-1]["ts_utc"]))
                later = [i for i, ts in enumerate(all_ts) if ts > last_snap_ts]
                next_idx = later[0] if later else len(all_ts) - 1
            broker.restore_state(
                equity=existing.current_equity,
                positions=positions,
                step_index=next_idx,
            )

    return broker, daily_seed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Paso 4: Orquestador de Paper Trading con candado Gatekeeper y Kill-Switches."
    )
    parser.add_argument(
        "--broker",
        choices=["mock_paper", "ibkr_paper", "mt5_zmq"],
        default=settings.BROKER_MODE,
        help="Adaptador de bróker paper a utilizar.",
    )
    parser.add_argument(
        "--strategy",
        choices=["mean_reversion_1d", "intraday_breakout_1h", "combined_orthogonal"],
        default="mean_reversion_1d",
        help="Estrategia a ejecutar en Paper Trading.",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=10,
        help="Número de ciclos/barras a ejecutar.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="ID de sesión existente en SQLite WAL para reanudar con reconciliación.",
    )
    parser.add_argument(
        "--allow-nogo-smoke-test",
        action="store_true",
        help="Permite smoke test técnico únicamente sobre mock_paper cuando el veredicto es NO-GO.",
    )
    parser.add_argument(
        "--drill-kill-switch",
        action="store_true",
        help="Ejecuta un simulacro controlado de disparo de kill-switch sobre mock_paper.",
    )
    return parser.parse_args(argv)


async def _run_cli(args: argparse.Namespace) -> int:
    settings = get_settings()
    storage = SQLiteStorage(settings.DB_PATH)
    await storage.initialize()

    if args.drill_kill_switch and args.broker != "mock_paper":
        print("ERROR: --drill-kill-switch solo puede ejecutarse sobre --broker mock_paper.")
        return 2

    session_id = args.session_id
    if args.drill_kill_switch and session_id is None:
        session_id = f"drill-ks-{args.strategy}-{uuid.uuid4().hex[:6]}"

    try:
        broker, daily_seed = await _build_broker(
            broker_mode=args.broker,
            strategy_name=args.strategy,
            settings=settings,
            storage=storage,
            session_id=session_id,
            cycles=max(1, args.cycles),
        )
    except ValueError as exc:
        print(f"SECURITY_ERROR: {exc}")
        return 2

    if args.drill_kill_switch and isinstance(broker, MockPaperBroker):
        broker.inject_slippage_ticks(settings.PAPER_MAX_SLIPPAGE_TICKS + 2.0)

    orchestrator = PaperTradingOrchestrator(
        settings=settings,
        storage=storage,
        broker=broker,
        strategy_name=args.strategy,
        allow_nogo_smoke_test=bool(args.allow_nogo_smoke_test or args.drill_kill_switch),
        console_logs=True,
        daily_history_seed=daily_seed,
    )

    try:
        summary = await orchestrator.run_cycles(
            max_cycles=max(1, args.cycles),
            session_id=session_id,
        )
        if args.drill_kill_switch and summary.status != "HALTED" and isinstance(broker, MockPaperBroker):
            broker.inject_stale_feed_minutes(settings.PAPER_MAX_FEED_STALE_MINUTES + 45)
            summary = await orchestrator.run_cycles(
                max_cycles=1,
                session_id=summary.session_id,
            )
    except PermissionError as exc:
        print(f"GATEKEEPER_BLOCKED: {exc}")
        return 2

    orders = await storage.get_paper_orders(summary.session_id)
    positions = await storage.get_paper_positions(summary.session_id)
    ks_events = await storage.get_kill_switch_events(session_id=summary.session_id, limit=10)
    readiness = await compute_incubation_readiness(args.strategy, storage, settings)

    print("\nRESUMEN SESION PAPER TRADING (SQLITE WAL):")
    print(f"  session_id      : {summary.session_id}")
    print(f"  strategy        : {summary.strategy_name}")
    print(f"  broker_mode     : {summary.broker_mode}")
    print(f"  status          : {summary.status}")
    print(f"  gate_verdict    : {summary.gate_verdict} (smoke_test={summary.is_smoke_test})")
    print(f"  cycles_completed: {summary.cycles_completed}")
    print(f"  initial_equity  : ${summary.initial_equity:,.2f}")
    print(f"  current_equity  : ${summary.current_equity:,.2f}")
    print(f"  current_drawdown: {summary.current_drawdown * 100.0:.2f}%")
    print(f"  cusum_s_neg     : {summary.cusum_s_neg:.3f}")
    print(f"  orders_logged   : {len(orders)}")
    print(f"  open_positions  : {len(positions)}")
    print(f"  kill_switches   : {len(ks_events)}")
    if summary.halt_reason:
        print(f"  halt_reason     : {summary.halt_reason}")

    print("\nINCUBATION READINESS (DARWINEX LIVE + IBKR $1,000 USD):")
    print(f"  ready_for_live  : {readiness.ready_for_darwinex_live}")
    print(f"  step3_go        : {readiness.step3_go_passed} ({readiness.step3_verdict})")
    print(
        f"  incubation_days : {readiness.incubation_days}/{readiness.min_incubation_days} "
        f"(pass={readiness.incubation_days_passed})"
    )
    print(
        f"  no_kill_switches: {readiness.no_kill_switches_passed} "
        f"(events={readiness.active_kill_switches})"
    )
    print(
        f"  paper_perf      : sharpe={readiness.paper_sharpe:.2f}, "
        f"ret={readiness.paper_total_return * 100.0:+.2f}% (pass={readiness.paper_performance_passed})"
    )
    print(
        f"  equity_target   : funded=${readiness.live_funded_equity_usd:,.2f} / "
        f"${readiness.live_min_equity_usd:,.2f} "
        f"(paper=${readiness.current_paper_equity_usd:,.2f}, pass={readiness.equity_target_passed})"
    )
    for reason in readiness.blocking_reasons:
        print(f"  - blocker: {reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
