from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, time, timezone

from agents.analyst import COMBINED_ORTHOGONAL_ID, AnalystAgent, StrategyMode
from agents.executor import ExecutorAgent
from agents.filter import FilterAgent
from agents.logger import LoggerAgent
from agents.risk import RiskAgent
from brokers.base import PaperBrokerAdapter
from brokers.mock_broker import MockPaperBroker
from config.settings import Settings
from core.calendar import is_us_rth, to_ny_time, trading_date_ny
from core.models import (
    Bar,
    BrokerPosition,
    IncubationReadiness,
    PaperSessionSummary,
    format_utc_iso,
    parse_utc_iso,
)
from core.storage import SQLiteStorage
from runtime.kill_switch import KillSwitchGuard
from runtime.reconciler import StateReconciler
from strategies.intraday_breakout import STRATEGY_ID as INTRADAY_BREAKOUT_ID
from strategies.mean_reversion import STRATEGY_ID as MEAN_REVERSION_ID
from validation.metrics import sharpe_ratio, total_return


async def compute_incubation_readiness(
    strategy_name: str,
    storage: SQLiteStorage,
    settings: Settings,
) -> IncubationReadiness:
    verdict = await storage.get_latest_validation_verdict(strategy_name) or "NO-GO"
    step3_go = verdict == "GO"
    live_funded = float(settings.LIVE_FUNDED_EQUITY_USD)
    equity_passed = live_funded >= settings.DARWINEX_LIVE_MIN_EQUITY_USD

    session = await storage.get_latest_paper_session(strategy_name)
    if session is None:
        blockers_no_sess: list[str] = []
        if not step3_go:
            blockers_no_sess.append(f"Paso 3 en estado {verdict} (requiere GO).")
        blockers_no_sess.append("Sin sesión de Paper Trading registrada.")
        if not equity_passed:
            blockers_no_sess.append(
                f"Capital real fondeado (${live_funded:,.2f}) < meta Darwinex Live "
                f"(${settings.DARWINEX_LIVE_MIN_EQUITY_USD:,.2f})."
            )
        return IncubationReadiness(
            strategy_name=strategy_name,
            ready_for_darwinex_live=False,
            step3_verdict=verdict,
            step3_go_passed=step3_go,
            incubation_days=0,
            min_incubation_days=settings.PROMOTION_MIN_INCUBATION_DAYS,
            incubation_days_passed=False,
            active_kill_switches=0,
            no_kill_switches_passed=True,
            paper_sharpe=0.0,
            paper_total_return=0.0,
            paper_performance_passed=False,
            live_min_equity_usd=settings.DARWINEX_LIVE_MIN_EQUITY_USD,
            current_paper_equity_usd=0.0,
            live_funded_equity_usd=live_funded,
            equity_target_passed=equity_passed,
            blocking_reasons=tuple(blockers_no_sess),
        )

    snapshots = await storage.get_paper_equity_snapshots(session.session_id)
    ks_events = await storage.get_kill_switch_events(session_id=session.session_id, limit=100)

    unique_days = len(
        {trading_date_ny(parse_utc_iso(str(s["ts_utc"]))) for s in snapshots}
    )
    effective_days = 0 if session.is_smoke_test else unique_days
    days_passed = effective_days >= settings.PROMOTION_MIN_INCUBATION_DAYS

    critical_ks_events = [
        e for e in ks_events if str(e.get("severity", "CRITICAL")).upper() == "CRITICAL"
    ]
    no_ks_passed = len(critical_ks_events) == 0 and session.status != "HALTED"

    daily_rets = [float(s["daily_return"]) for s in snapshots[1:]] if len(snapshots) > 1 else []
    p_sharpe = sharpe_ratio(daily_rets) if len(daily_rets) >= 2 else 0.0
    p_ret = (
        (session.current_equity / session.initial_equity) - 1.0
        if session.initial_equity > 0.0
        else 0.0
    )
    if len(daily_rets) >= 2 and abs(p_ret) < 1e-12:
        p_ret = total_return(daily_rets)
    perf_passed = bool(p_sharpe > 0.0 and p_ret > 0.0)

    blockers: list[str] = []
    if not step3_go:
        blockers.append(f"Veredicto Paso 3 = {verdict} (requiere GO).")
    if session.is_smoke_test:
        blockers.append(
            f"Sesión actual es smoke test técnico ({unique_days} días simulados; no computa para incubación real)."
        )
    elif not days_passed:
        blockers.append(
            f"Días de incubación insuficientes ({effective_days}/{settings.PROMOTION_MIN_INCUBATION_DAYS})."
        )
    if not no_ks_passed:
        blockers.append(
            f"Kill-switch activo o disparado ({len(critical_ks_events)} eventos críticos, status={session.status})."
        )
    if not perf_passed:
        blockers.append(
            f"Desempeño paper insuficiente (Sharpe={p_sharpe:.2f}, Retorno={p_ret * 100.0:+.2f}%)."
        )
    if not equity_passed:
        blockers.append(
            f"Capital real fondeado (${live_funded:,.2f}) < meta Darwinex Live "
            f"(${settings.DARWINEX_LIVE_MIN_EQUITY_USD:,.2f}); "
            f"equity paper simulado (${session.current_equity:,.2f}) no computa como fondeo real."
        )

    ready = bool(
        step3_go
        and not session.is_smoke_test
        and days_passed
        and no_ks_passed
        and perf_passed
        and equity_passed
    )

    return IncubationReadiness(
        strategy_name=strategy_name,
        ready_for_darwinex_live=ready,
        step3_verdict=verdict,
        step3_go_passed=step3_go,
        incubation_days=effective_days,
        min_incubation_days=settings.PROMOTION_MIN_INCUBATION_DAYS,
        incubation_days_passed=days_passed,
        active_kill_switches=len(critical_ks_events),
        no_kill_switches_passed=no_ks_passed,
        paper_sharpe=p_sharpe,
        paper_total_return=p_ret,
        paper_performance_passed=perf_passed,
        live_min_equity_usd=settings.DARWINEX_LIVE_MIN_EQUITY_USD,
        current_paper_equity_usd=session.current_equity,
        live_funded_equity_usd=live_funded,
        equity_target_passed=equity_passed,
        blocking_reasons=tuple(blockers),
    )


class PaperTradingOrchestrator:
    def __init__(
        self,
        *,
        settings: Settings,
        storage: SQLiteStorage,
        broker: PaperBrokerAdapter,
        strategy_name: StrategyMode,
        allow_nogo_smoke_test: bool = False,
        console_logs: bool = True,
        daily_history_seed: Mapping[str, Sequence[Bar]] | None = None,
        cusum_ref_mean: float | None = None,
        cusum_ref_std: float | None = None,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._broker = broker
        self._strategy_name = strategy_name
        self._allow_nogo_smoke_test = allow_nogo_smoke_test
        self._daily_history_seed = daily_history_seed
        self._cusum_ref_mean = cusum_ref_mean
        self._cusum_ref_std = cusum_ref_std

        self._logger = LoggerAgent(storage, console=console_logs)
        self._filter = FilterAgent()
        self._analyst = AnalystAgent(settings)
        self._risk = RiskAgent(settings)
        self._executor = ExecutorAgent(settings, paper_broker=broker)
        self._reconciler = StateReconciler(settings)
        self._kill_switch = KillSwitchGuard(settings)

    @property
    def kill_switch(self) -> KillSwitchGuard:
        return self._kill_switch

    @property
    def reconciler(self) -> StateReconciler:
        return self._reconciler

    @property
    def timeframe(self) -> str:
        return "1D" if self._strategy_name == MEAN_REVERSION_ID else "1h"

    async def enforce_gatekeeper_lock(self) -> tuple[str, bool]:
        verdict = await self._storage.get_latest_validation_verdict(self._strategy_name) or "NO-GO"
        is_smoke = False

        if self._settings.REQUIRE_GO_VERDICT and verdict != "GO":
            if self._broker.mode in {"ibkr_paper", "mt5_zmq"}:
                raise PermissionError(
                    f"Bloqueo de Gatekeeper: estrategia '{self._strategy_name}' tiene veredicto "
                    f"'{verdict}' en validation_runs. Ejecución en '{self._broker.mode}' denegada."
                )
            if not self._allow_nogo_smoke_test:
                raise PermissionError(
                    f"Bloqueo de Gatekeeper: estrategia '{self._strategy_name}' tiene veredicto "
                    f"'{verdict}'. Use --allow-nogo-smoke-test únicamente sobre mock_paper."
                )
            is_smoke = True

        return verdict, is_smoke

    async def _init_or_resume_session(
        self,
        session_id: str | None,
        verdict: str,
        is_smoke: bool,
    ) -> tuple[PaperSessionSummary, list[float], list[str], list[float], float]:
        if session_id is not None:
            existing = await self._storage.get_paper_session(session_id)
            if existing is not None:
                if existing.status == "HALTED":
                    self._kill_switch.halted = True
                    self._kill_switch.halt_reason = existing.halt_reason
                    return existing, [], [], [], existing.current_equity
                snaps = await self._storage.get_paper_equity_snapshots(session_id)
                prior_rets = [float(s["daily_return"]) for s in snaps[1:]] if len(snaps) > 1 else []
                prior_ts = [str(s["ts_utc"]) for s in snaps[1:]] if len(snaps) > 1 else []
                prior_gross = [float(s["gross_exposure"]) for s in snaps[1:]] if len(snaps) > 1 else []
                prev_eq = float(snaps[-1]["equity"]) if snaps else existing.current_equity
                resumed = existing.model_copy(
                    update={
                        "status": "RUNNING",
                        "updated_at_utc": datetime.now(timezone.utc),
                    }
                )
                await self._storage.upsert_paper_session(resumed)
                return resumed, prior_rets, prior_ts, prior_gross, prev_eq

        account = await self._broker.get_account_state()
        now_ts = account.ts_utc
        resolved_id = session_id or f"paper-{self._strategy_name}-{uuid.uuid4().hex[:8]}"
        summary = PaperSessionSummary(
            session_id=resolved_id,
            started_at_utc=now_ts,
            updated_at_utc=now_ts,
            strategy_name=self._strategy_name,
            broker_mode=self._broker.mode,
            status="RUNNING",
            gate_verdict=verdict,
            is_smoke_test=is_smoke,
            initial_equity=account.equity,
            current_equity=account.equity,
            peak_equity=account.equity,
            current_drawdown=0.0,
            cusum_s_neg=0.0,
            cycles_completed=0,
            halt_reason="",
        )
        await self._storage.upsert_paper_session(summary)
        positions = await self._broker.get_positions()
        await self._storage.replace_paper_positions(resolved_id, positions, now_ts)
        return summary, [], [], [], account.equity

    async def run_cycles(
        self,
        *,
        max_cycles: int,
        session_id: str | None = None,
    ) -> PaperSessionSummary:
        await self._storage.initialize()
        verdict, is_smoke = await self.enforce_gatekeeper_lock()
        await self._broker.connect()

        try:
            (
                session,
                daily_returns_history,
                daily_timestamps_history,
                daily_gross_exposures,
                prev_equity,
            ) = await self._init_or_resume_session(session_id, verdict, is_smoke)
            last_yellow_month_logged: str | None = None
            if session.status == "HALTED":
                await self._logger.log(
                    agent="orchestrator",
                    event_type="SESSION_ALREADY_HALTED",
                    level="WARNING",
                    payload={"session_id": session.session_id, "halt_reason": session.halt_reason},
                )
                return session

            if await self._broker.health_check():
                startup_recon = await self._reconciler.reconcile(
                    session_id=session.session_id,
                    broker=self._broker,
                    storage=self._storage,
                    logger_agent=self._logger,
                    ts_utc=(
                        self._broker.current_ts
                        if isinstance(self._broker, MockPaperBroker)
                        else datetime.now(timezone.utc)
                    ),
                )
                if startup_recon.has_drift:
                    refreshed = await self._storage.get_paper_session(session.session_id)
                    if refreshed is not None:
                        session = refreshed

            await self._logger.log(
                agent="orchestrator",
                event_type="PAPER_SESSION_STARTED",
                payload={
                    "session_id": session.session_id,
                    "strategy_name": self._strategy_name,
                    "broker_mode": self._broker.mode,
                    "gate_verdict": verdict,
                    "is_smoke_test": is_smoke,
                    "max_cycles": max_cycles,
                },
            )

            history_buffer: dict[str, list[Bar]] = {
                sym: [] for sym in self._settings.UNIVERSE
            }
            if not isinstance(self._broker, MockPaperBroker):
                for sym in self._settings.UNIVERSE:
                    history_buffer[sym] = await self._storage.load_bars(
                        sym,
                        self.timeframe,
                        rth_only=(self.timeframe == "1h"),
                    )

            for cycle_idx in range(max_cycles):
                ref_now = (
                    self._broker.current_ts
                    if isinstance(self._broker, MockPaperBroker)
                    else datetime.now(timezone.utc)
                )

                feed_bad, obs_val, thresh_val, feed_details = (
                    await self._kill_switch.check_feed_health(
                        broker=self._broker,
                        latest_bars=None,
                        reference_now_utc=ref_now,
                        rth_active=True,
                    )
                )
                if feed_bad:
                    session, _ = await self._kill_switch.trigger_halt(
                        session=session,
                        broker=self._broker,
                        storage=self._storage,
                        rule_name="FEED_STALE_OR_DISCONNECTED",
                        observed_value=obs_val,
                        threshold_value=thresh_val,
                        details=feed_details,
                        logger_agent=self._logger,
                        ts_utc=ref_now,
                    )
                    return session

                latest_bars = await self._broker.get_latest_bars(
                    self._settings.UNIVERSE,
                    self.timeframe,
                )
                rth_now = (
                    True
                    if isinstance(self._broker, MockPaperBroker)
                    else is_us_rth(ref_now, self.timeframe)
                )
                feed_bad, obs_val, thresh_val, feed_details = (
                    await self._kill_switch.check_feed_health(
                        broker=self._broker,
                        latest_bars=latest_bars,
                        reference_now_utc=ref_now,
                        rth_active=rth_now,
                    )
                )
                if feed_bad:
                    session, _ = await self._kill_switch.trigger_halt(
                        session=session,
                        broker=self._broker,
                        storage=self._storage,
                        rule_name="FEED_STALE_OR_DISCONNECTED",
                        observed_value=obs_val,
                        threshold_value=thresh_val,
                        details=feed_details,
                        logger_agent=self._logger,
                        ts_utc=ref_now,
                    )
                    return session

                valid_latest: dict[str, Bar] = {}
                for sym, bar in latest_bars.items():
                    clean_list, _ = self._filter.audit(
                        [bar],
                        symbol=sym,
                        timeframe=bar.timeframe,
                        provider=bar.provider,
                    )
                    if clean_list:
                        valid_latest[sym] = clean_list[0]

                if isinstance(self._broker, MockPaperBroker):
                    causal_bars = self._broker.get_history_up_to_current(
                        self._settings.UNIVERSE
                    )
                else:
                    for sym, bar in valid_latest.items():
                        existing_ts = {b.ts_utc for b in history_buffer[sym]}
                        if bar.ts_utc not in existing_ts:
                            history_buffer[sym].append(bar)
                            history_buffer[sym].sort(key=lambda b: b.ts_utc)
                    causal_bars = history_buffer

                account = await self._broker.get_account_state()
                positions = await self._broker.get_positions()

                peak_eq = max(session.peak_equity, account.equity)
                dd_triggered, current_dd, dd_thresh = self._kill_switch.check_drawdown(
                    account.equity, peak_eq
                )
                day_ret = (
                    (account.equity / prev_equity) - 1.0
                    if prev_equity > 0.0
                    else 0.0
                )
                gross_notional = sum(
                    abs(pos.qty * pos.market_price) for pos in positions.values()
                )
                gross_exp = gross_notional / account.equity if account.equity > 0.0 else 0.0

                cusum_risk_scale = 1.0
                yellow_alert_value: float | None = None
                z_val = 0.0

                if self._settings.CUSUM_FREQUENCY == "daily":
                    cusum_triggered, new_s_neg, z_val, cusum_thresh = (
                        self._kill_switch.update_cusum(
                            daily_return=day_ret,
                            prior_returns=daily_returns_history,
                            prev_s_neg=session.cusum_s_neg,
                            ref_mean=self._cusum_ref_mean,
                            ref_std=self._cusum_ref_std,
                        )
                    )
                    if session.cycles_completed > 0 or cycle_idx > 0:
                        daily_returns_history.append(day_ret)
                        daily_timestamps_history.append(format_utc_iso(ref_now))
                        daily_gross_exposures.append(gross_exp)
                else:
                    if session.cycles_completed > 0 or cycle_idx > 0:
                        daily_returns_history.append(day_ret)
                        daily_timestamps_history.append(format_utc_iso(ref_now))
                        daily_gross_exposures.append(gross_exp)
                    m_status, s_red, s_yellow, cusum_risk_scale, m_res = (
                        self._kill_switch.evaluate_monthly_cusum(
                            daily_returns=daily_returns_history,
                            timestamps=daily_timestamps_history,
                            ref_mean_monthly=self._cusum_ref_mean,
                            ref_std_monthly=self._cusum_ref_std,
                        )
                    )
                    new_s_neg = s_red
                    cusum_thresh = self._settings.CUSUM_RED_H
                    cusum_triggered = m_status == "RED_HALT"
                    z_val = m_res.points[-1].z_score if m_res.points else 0.0
                    if m_status == "YELLOW_REDUCE_50":
                        yellow_alert_value = s_yellow

                await self._storage.record_paper_equity_snapshot(
                    session_id=session.session_id,
                    ts_utc=ref_now,
                    equity=account.equity,
                    cash=account.cash,
                    gross_exposure=gross_exp,
                    drawdown=-current_dd,
                    daily_return=day_ret,
                    cusum_s_neg=new_s_neg,
                )

                session = session.model_copy(
                    update={
                        "updated_at_utc": ref_now,
                        "current_equity": account.equity,
                        "peak_equity": peak_eq,
                        "current_drawdown": current_dd,
                        "cusum_s_neg": new_s_neg,
                    }
                )
                await self._storage.upsert_paper_session(session)

                if dd_triggered:
                    session, _ = await self._kill_switch.trigger_halt(
                        session=session,
                        broker=self._broker,
                        storage=self._storage,
                        rule_name="MAX_DRAWDOWN",
                        observed_value=current_dd,
                        threshold_value=dd_thresh,
                        details={"equity": account.equity, "peak_equity": peak_eq},
                        logger_agent=self._logger,
                        ts_utc=ref_now,
                    )
                    return session

                if cusum_triggered:
                    session, _ = await self._kill_switch.trigger_halt(
                        session=session,
                        broker=self._broker,
                        storage=self._storage,
                        rule_name="CUSUM_DECAY",
                        observed_value=new_s_neg,
                        threshold_value=cusum_thresh,
                        details={
                            "z_score": z_val,
                            "daily_return": day_ret,
                            "frequency": self._settings.CUSUM_FREQUENCY,
                        },
                        logger_agent=self._logger,
                        ts_utc=ref_now,
                    )
                    return session

                if yellow_alert_value is not None:
                    curr_ym = format_utc_iso(ref_now)[:7]
                    if last_yellow_month_logged != curr_ym:
                        await self._kill_switch.record_yellow_alert(
                            session=session,
                            storage=self._storage,
                            observed_s_yellow=yellow_alert_value,
                            details={"z_score": z_val, "month": curr_ym},
                            logger_agent=self._logger,
                            ts_utc=ref_now,
                        )
                        last_yellow_month_logged = curr_ym

                daily_seed = None
                if self._strategy_name == COMBINED_ORTHOGONAL_ID:
                    if self._daily_history_seed is not None:
                        daily_seed = {
                            sym: [b for b in seq if b.ts_utc <= ref_now]
                            for sym, seq in self._daily_history_seed.items()
                        }
                    else:
                        daily_seed = {
                            sym: [
                                b
                                for b in await self._storage.load_bars(sym, "1D")
                                if b.ts_utc <= ref_now
                            ]
                            for sym in self._settings.UNIVERSE
                        }

                all_signals = await self._analyst.evaluate(
                    self._strategy_name,
                    causal_bars,
                    daily_bars_by_symbol=daily_seed,
                )
                latest_sig_by_sym = {}
                for sig in all_signals:
                    if sig.ts_utc <= ref_now:
                        latest_sig_by_sym[sig.symbol] = sig
                current_signals = [
                    sig
                    for sym, sig in sorted(latest_sig_by_sym.items())
                    if sym in valid_latest and sig.ts_utc == valid_latest[sym].ts_utc
                ]

                if cusum_risk_scale < 1.0:
                    current_signals = [
                        sig.model_copy(
                            update={
                                "target_weight": sig.target_weight * cusum_risk_scale,
                                "strength": sig.strength * cusum_risk_scale,
                            }
                        )
                        for sig in current_signals
                    ]

                ref_prices = {
                    sym: bar.close for sym, bar in valid_latest.items()
                }
                pos_int = {sym: int(round(pos.qty)) for sym, pos in positions.items()}

                decisions = await self._risk.check_risk(
                    current_signals,
                    equity=account.equity,
                    current_positions=pos_int,
                    reference_prices=ref_prices,
                    daily_returns_history=daily_returns_history,
                    daily_gross_exposures=daily_gross_exposures,
                    ts_utc=ref_now,
                )

                filled_this_cycle = False
                local_pos_tracker: dict[str, BrokerPosition] = dict(positions)
                for dec in decisions:
                    if not dec.approved or dec.order_intent is None:
                        continue
                    exp_px = ref_prices.get(dec.order_intent.symbol, 0.0)
                    order_status = await self._executor.execute_live_paper(
                        dec.order_intent,
                        dec,
                        paper_broker=self._broker,
                        expected_price=exp_px,
                        storage=self._storage,
                        session_id=session.session_id,
                    )
                    if order_status.status == "FILLED":
                        filled_this_cycle = True
                        sym_f = order_status.symbol
                        dq = order_status.qty if order_status.side == "BUY" else -order_status.qty
                        prev_p = local_pos_tracker.get(sym_f)
                        prev_q = prev_p.qty if prev_p is not None else 0.0
                        new_q = prev_q + dq
                        if abs(new_q) <= 1e-12:
                            local_pos_tracker.pop(sym_f, None)
                        else:
                            avg_c = (
                                order_status.fill_price
                                if prev_p is None or prev_q * dq <= 0
                                else (abs(prev_q) * prev_p.avg_cost + abs(dq) * order_status.fill_price)
                                / abs(new_q)
                            )
                            local_pos_tracker[sym_f] = BrokerPosition(
                                symbol=sym_f,
                                qty=new_q,
                                avg_cost=avg_c,
                                market_price=ref_prices.get(sym_f, order_status.fill_price),
                                unrealized_pnl=new_q
                                * (ref_prices.get(sym_f, order_status.fill_price) - avg_c),
                            )

                    slip_bad, obs_slip, slip_thresh = self._kill_switch.check_order_slippage(
                        order_status
                    )
                    if slip_bad:
                        session, _ = await self._kill_switch.trigger_halt(
                            session=session,
                            broker=self._broker,
                            storage=self._storage,
                            rule_name="ANOMALOUS_SLIPPAGE",
                            observed_value=obs_slip,
                            threshold_value=slip_thresh,
                            details={
                                "order_id": order_status.order_id,
                                "symbol": order_status.symbol,
                                "expected_price": order_status.expected_price,
                                "fill_price": order_status.fill_price,
                            },
                            logger_agent=self._logger,
                            ts_utc=ref_now,
                        )
                        return session

                if filled_this_cycle:
                    await self._storage.replace_paper_positions(
                        session.session_id, local_pos_tracker, ref_now
                    )

                post_account = await self._broker.get_account_state()
                post_peak = max(session.peak_equity, post_account.equity)
                post_dd = (
                    max(0.0, (post_peak - post_account.equity) / post_peak)
                    if post_peak > 0.0
                    else 0.0
                )
                session = session.model_copy(
                    update={
                        "updated_at_utc": ref_now,
                        "current_equity": post_account.equity,
                        "peak_equity": post_peak,
                        "current_drawdown": post_dd,
                        "cycles_completed": session.cycles_completed + 1,
                    }
                )
                await self._storage.upsert_paper_session(session)

                await self._reconciler.reconcile(
                    session_id=session.session_id,
                    broker=self._broker,
                    storage=self._storage,
                    logger_agent=self._logger,
                    ts_utc=ref_now,
                )
                prev_equity = post_account.equity

                if isinstance(self._broker, MockPaperBroker) and cycle_idx + 1 < max_cycles:
                    if not self._broker.advance_step():
                        break

            final_session = session.model_copy(
                update={"status": "COMPLETED" if session.status != "HALTED" else "HALTED"}
            )
            await self._storage.upsert_paper_session(final_session)
            await self._logger.log(
                agent="orchestrator",
                event_type="PAPER_SESSION_COMPLETED",
                payload={
                    "session_id": final_session.session_id,
                    "status": final_session.status,
                    "cycles_completed": final_session.cycles_completed,
                    "current_equity": round(final_session.current_equity, 2),
                    "current_drawdown": round(final_session.current_drawdown, 4),
                    "cusum_s_neg": round(final_session.cusum_s_neg, 4),
                },
            )
            return final_session
        finally:
            await self._broker.disconnect()

    async def run_forever(
        self,
        *,
        session_id: str | None = None,
        poll_seconds: float = 60.0,
    ) -> PaperSessionSummary:
        active_session_id = session_id
        last_bar_key: str | None = None
        last_summary: PaperSessionSummary | None = None

        while True:
            now_utc = datetime.now(timezone.utc)
            ny_dt = to_ny_time(now_utc)
            is_weekday = ny_dt.weekday() < 5
            if is_weekday:
                if self.timeframe == "1D":
                    should_run = ny_dt.time() >= time(16, 1)
                    bar_key = ny_dt.date().isoformat()
                else:
                    should_run = is_us_rth(now_utc, "1h") and ny_dt.minute >= 30
                    bar_key = f"{ny_dt.date().isoformat()}-{ny_dt.hour:02d}"

                if should_run and bar_key != last_bar_key:
                    last_summary = await self.run_cycles(
                        max_cycles=1,
                        session_id=active_session_id,
                    )
                    active_session_id = last_summary.session_id
                    last_bar_key = bar_key
                    if last_summary.status == "HALTED":
                        return last_summary

            await asyncio.sleep(poll_seconds)
