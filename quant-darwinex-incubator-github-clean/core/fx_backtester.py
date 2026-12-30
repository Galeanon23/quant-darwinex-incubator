from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from core.fx_cost_model import DarwinexFXCostModel
from core.fx_risk import FXMicroLotRiskManager, compute_hard_stop_price
from core.models import FXBidAskBar, FXShortRatePoint, PortfolioSnapshot, format_utc_iso
from core.mt5_clock import fx_session_close_utc, fx_trading_day_ny17
from strategies.fx_eom_london_fix import FXIntradayTradeSignal
from validation.metrics import (
    annualized_return,
    annualized_vol,
    calmar_ratio,
    max_drawdown,
    positive_calendar_years_ratio,
    recovery_factor,
    sharpe_ratio,
    total_return,
)


@dataclass
class _FXOpenPosition:
    symbol: str
    signed_lots: float
    avg_entry_price: float
    stop_price: float | None = None
    entry_date: date | None = None


class FXTradeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts_utc: datetime
    symbol: str
    side: str
    lots: float
    fill_price: float
    mid_price: float
    commission_usd: float
    spread_cost_usd: float
    realized_pnl_usd: float
    reason: str = ""


class FXBacktestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy_name: str
    initial_equity: float
    final_equity: float
    min_equity_usd: float
    breached_900_floor: bool
    circuit_breaker_hits: int
    total_return: float
    cagr: float
    annual_vol: float
    sharpe_total: float
    sharpe_excess_sofr: float
    calmar: float
    recovery_factor: float
    max_drawdown: float
    positive_years_ratio: float
    gross_price_pnl_usd: float
    net_swap_pnl_usd: float
    total_commission_usd: float
    estimated_spread_cost_usd: float
    net_pnl_usd: float
    total_trades: int
    stop_loss_hits: int
    annualized_turnover: float
    profitable_pairs_ratio: float
    pair_net_pnl_usd: dict[str, float]
    timestamps: tuple[str, ...]
    daily_returns: tuple[float, ...]
    sofr_daily_returns: tuple[float, ...]
    curve: tuple[PortfolioSnapshot, ...]
    monthly_var_series: tuple[float, ...]
    trades: tuple[FXTradeRecord, ...]


def _build_rate_lookup_daily(
    rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
    dates: Sequence[date],
) -> dict[str, dict[date, float]]:
    out: dict[str, dict[date, float]] = {}
    for ccy, pts in rates_by_ccy.items():
        ordered = sorted(pts, key=lambda p: p.available_date)
        cursor = 0
        last_val = 0.0
        dmap: dict[date, float] = {}
        for d in dates:
            iso = d.isoformat()
            while cursor < len(ordered) and ordered[cursor].available_date <= iso:
                last_val = float(ordered[cursor].rate_decimal)
                cursor += 1
            dmap[d] = last_val
        out[ccy.upper()] = dmap
    return out


class FXPortfolioBacktester:
    """Deterministic causal FX Bid/Ask + Darwinex Swap + Commission backtester."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        stress_markup_annual: float | None = None,
        darwinex_min_cent: bool | None = None,
        hard_stop_atr_mult: float | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._stress_markup_annual = stress_markup_annual
        self._darwinex_min_cent = (
            self._settings.FX_DARWINEX_MIN_CENT
            if darwinex_min_cent is None
            else bool(darwinex_min_cent)
        )
        self._hard_stop_atr_mult = (
            self._settings.FX_HARD_STOP_ATR_MULT
            if hard_stop_atr_mult is None
            else float(hard_stop_atr_mult)
        )
        self.cost_model = DarwinexFXCostModel(
            commission_bps_rt=self._settings.FX_DARWINEX_COMMISSION_BPS_RT,
            darwinex_min_cent=self._darwinex_min_cent,
        )

    def run(
        self,
        *,
        strategy_name: str,
        bars_1d_by_symbol: Mapping[str, Sequence[FXBidAskBar]],
        rates_by_ccy: Mapping[str, Sequence[FXShortRatePoint]],
        sleeve_weights_by_date: Mapping[str, Mapping[date, Mapping[str, float]]] = (),  # type: ignore[assignment]
        sleeve_allocations: Mapping[str, float] | None = None,
        intraday_signals: Sequence[FXIntradayTradeSignal] = (),
        bars_1h_by_symbol: Mapping[str, Sequence[FXBidAskBar]] | None = None,
        initial_equity: float | None = None,
        micro_lot_cap: bool = False,
        apply_vol_targeting: bool = True,
        start_date: date | None = None,
        end_date: date | None = None,
        intraday_allocation: float = 1.0,
        daily_exec_utc_hour: int | None = 0,
    ) -> FXBacktestResult:
        cfg = self._settings
        init_eq = float(
            initial_equity
            if initial_equity is not None
            else (cfg.FX_SIM_LIVE_EQUITY_USD if micro_lot_cap else cfg.FX_SIM_CONTINUOUS_EQUITY_USD)
        )

        symbols = sorted(bars_1d_by_symbol.keys())
        bar_d1_map: dict[str, dict[date, FXBidAskBar]] = {}
        all_dates_set: set[date] = set()

        for sym in symbols:
            dmap: dict[date, FXBidAskBar] = {}
            for b in sorted(bars_1d_by_symbol[sym], key=lambda x: x.ts_utc):
                d = fx_trading_day_ny17(b.ts_utc - timedelta(seconds=1))
                if d.weekday() >= 5:
                    continue
                if start_date is not None and d < start_date:
                    continue
                if end_date is not None and d > end_date:
                    continue
                dmap[d] = b
                all_dates_set.add(d)
            bar_d1_map[sym] = dmap

        ordered_dates = sorted(all_dates_set)
        if not ordered_dates:
            raise ValueError("No FX 1D bars available in requested date range.")

        rate_lookup = _build_rate_lookup_daily(rates_by_ccy, ordered_dates)

        # Index 1h bars by (symbol, ts_utc) for Sleeve 2 exact hourly fills
        bar_1h_map: dict[str, dict[datetime, FXBidAskBar]] = {}
        if bars_1h_by_symbol:
            for sym, seq in bars_1h_by_symbol.items():
                bar_1h_map[sym] = {b.ts_utc: b for b in seq}

        # Group Sleeve 2 intraday events by their NY17 trading session date
        intraday_entries_by_date: dict[date, list[FXIntradayTradeSignal]] = {}
        intraday_exits_by_date: dict[date, list[FXIntradayTradeSignal]] = {}
        for sig in intraday_signals:
            ent_d = fx_trading_day_ny17(sig.entry_ts_utc)
            ext_d = fx_trading_day_ny17(sig.exit_ts_utc)
            if start_date is not None and ent_d < start_date:
                continue
            if end_date is not None and ext_d > end_date:
                continue
            intraday_entries_by_date.setdefault(ent_d, []).append(sig)
            intraday_exits_by_date.setdefault(ext_d, []).append(sig)

        # Causal ATR_20d per pair (updated at close of each day t for use on t+1)
        tr_hist: dict[str, list[float]] = {sym: [] for sym in symbols}
        atr_20d: dict[str, float] = {}
        last_bar: dict[str, FXBidAskBar] = {}

        risk_mgr = FXMicroLotRiskManager(
            cfg,
            micro_lot_cap=micro_lot_cap,
            target_annual_vol=cfg.FX_TARGET_UNDERLYING_VOL,
        )

        cash = init_eq
        positions: dict[str, _FXOpenPosition] = {}
        intraday_active_lots: dict[tuple[str, date], float] = {}
        pending_target_lots: dict[str, float] | None = None
        pending_circuit_breaker = False
        stopped_direction_lock: dict[str, int] = {}

        gross_price_pnl = 0.0
        net_swap_pnl = 0.0
        total_comm = 0.0
        est_spread_cost = 0.0
        total_notional_traded = 0.0
        stop_loss_hits = 0
        circuit_breaker_hits = 0
        min_equity = init_eq
        peak_equity = init_eq

        pair_net_pnl: dict[str, float] = {sym: 0.0 for sym in symbols}
        pair_had_trade: set[str] = set()
        trades: list[FXTradeRecord] = []
        curve: list[PortfolioSnapshot] = []
        timestamps: list[str] = []
        daily_returns: list[float] = []
        daily_gross_exposures: list[float] = []
        sofr_daily_returns: list[float] = []
        monthly_vars: list[float] = []

        prev_equity = init_eq
        prev_eod_gross = 0.0
        sleeve_dict = dict(sleeve_weights_by_date) if isinstance(sleeve_weights_by_date, Mapping) else {}

        def _get_usdjpy(ref_d: date, *, use_open: bool = False) -> float | None:
            b = bar_d1_map.get("USDJPY", {}).get(ref_d) or last_bar.get("USDJPY")
            if b is None:
                return None
            return b.mid_open if use_open else b.mid_close

        def _execute_fill(
            *,
            sym: str,
            delta_lots: float,
            ts_utc: datetime,
            bid_px: float,
            ask_px: float,
            mid_px: float,
            usdjpy_px: float | None,
            extra_slippage_bps: float,
            reason: str,
            trade_date: date,
            custom_fill_px: float | None = None,
        ) -> None:
            nonlocal cash, gross_price_pnl, total_comm, est_spread_cost, total_notional_traded
            if abs(delta_lots) <= 1e-9:
                return

            side = "BUY" if delta_lots > 0.0 else "SELL"
            if custom_fill_px is not None:
                fill_px = custom_fill_px
            elif delta_lots > 0.0:
                fill_px = ask_px * (1.0 + extra_slippage_bps / 10_000.0)
            else:
                fill_px = bid_px * (1.0 - extra_slippage_bps / 10_000.0)

            q_usd = self.cost_model.quote_to_usd_factor(sym, fill_px, usdjpy_price=usdjpy_px)
            abs_lots = abs(delta_lots)
            notional = self.cost_model.notional_usd(sym, abs_lots, mid_px, usdjpy_price=usdjpy_px)
            comm = self.cost_model.compute_commission_usd(
                sym, abs_lots, mid_px, usdjpy_price=usdjpy_px, round_trip=False
            )
            half_spread = (
                max(0.0, fill_px - mid_px) if delta_lots > 0.0 else max(0.0, mid_px - fill_px)
            )
            spread_usd = abs_lots * 100_000.0 * half_spread * q_usd

            cash -= comm
            total_comm += comm
            est_spread_cost += spread_usd
            total_notional_traded += notional
            pair_net_pnl[sym] = pair_net_pnl.get(sym, 0.0) - comm
            pair_had_trade.add(sym)

            realized_usd = 0.0
            prev_pos = positions.get(sym)
            if prev_pos is None:
                new_dir = 1 if delta_lots > 0.0 else -1
                stop_px = (
                    compute_hard_stop_price(
                        new_dir, fill_px, atr_20d[sym], atr_mult=self._hard_stop_atr_mult
                    )
                    if sym in atr_20d and self._hard_stop_atr_mult > 0.0
                    else None
                )
                positions[sym] = _FXOpenPosition(
                    symbol=sym,
                    signed_lots=round(delta_lots, 6),
                    avg_entry_price=fill_px,
                    stop_price=stop_px,
                    entry_date=trade_date,
                )
            else:
                prev_lots = prev_pos.signed_lots
                if (prev_lots * delta_lots) > 0.0:
                    new_lots = prev_lots + delta_lots
                    new_avg = (
                        abs(prev_lots) * prev_pos.avg_entry_price + abs_lots * fill_px
                    ) / abs(new_lots)
                    prev_pos.signed_lots = round(new_lots, 6)
                    prev_pos.avg_entry_price = new_avg
                else:
                    close_lots = min(abs(prev_lots), abs_lots)
                    if prev_lots > 0.0:
                        pnl_q = close_lots * 100_000.0 * (fill_px - prev_pos.avg_entry_price)
                    else:
                        pnl_q = close_lots * 100_000.0 * (prev_pos.avg_entry_price - fill_px)
                    realized_usd = pnl_q * q_usd
                    cash += realized_usd
                    gross_price_pnl += realized_usd
                    pair_net_pnl[sym] = pair_net_pnl.get(sym, 0.0) + realized_usd

                    rem = round(prev_lots + delta_lots, 6)
                    if abs(rem) <= 1e-9:
                        positions.pop(sym, None)
                    elif (rem * prev_lots) > 0.0:
                        prev_pos.signed_lots = rem
                    else:
                        new_dir = 1 if rem > 0.0 else -1
                        stop_px = (
                            compute_hard_stop_price(
                                new_dir, fill_px, atr_20d[sym], atr_mult=self._hard_stop_atr_mult
                            )
                            if sym in atr_20d and self._hard_stop_atr_mult > 0.0
                            else None
                        )
                        positions[sym] = _FXOpenPosition(
                            symbol=sym,
                            signed_lots=rem,
                            avg_entry_price=fill_px,
                            stop_price=stop_px,
                            entry_date=trade_date,
                        )

            trades.append(
                FXTradeRecord(
                    ts_utc=ts_utc,
                    symbol=sym,
                    side=side,
                    lots=round(abs_lots, 6),
                    fill_price=fill_px,
                    mid_price=mid_px,
                    commission_usd=comm,
                    spread_cost_usd=spread_usd,
                    realized_pnl_usd=realized_usd,
                    reason=reason,
                )
            )

        for d in ordered_dates:
            usdjpy_open = _get_usdjpy(d, use_open=True)

            # 1) Execute pending daily next_open rebalance generated at close of t-1
            if pending_target_lots is not None:
                if pending_circuit_breaker:
                    intraday_active_lots.clear()
                for sym in sorted(set(pending_target_lots.keys()) | set(positions.keys())):
                    bar = bar_d1_map.get(sym, {}).get(d)
                    if bar is None:
                        continue
                    cur_l = positions[sym].signed_lots if sym in positions else 0.0
                    raw_daily_target = pending_target_lots.get(sym, 0.0)

                    # Release stop-loss re-entry lock only when signal clears or reverses
                    locked_dir = stopped_direction_lock.get(sym, 0)
                    if locked_dir != 0:
                        if abs(raw_daily_target) <= 1e-9 or (raw_daily_target * locked_dir) < 0.0:
                            stopped_direction_lock.pop(sym, None)
                        else:
                            raw_daily_target = 0.0

                    # Preserve any active overnight Sleeve 2 leg unless circuit breaker fired
                    s2_held = (
                        0.0
                        if pending_circuit_breaker
                        else sum(
                            l_val for (s_k, _), l_val in intraday_active_lots.items() if s_k == sym
                        )
                    )
                    desired_total = round(raw_daily_target + s2_held, 6)
                    delta = round(desired_total - cur_l, 6)
                    if abs(delta) > 1e-9:
                        # Prefer liquid post-rollover 1h bar (e.g. 00:00 UTC) when 1h bars exist
                        exec_bar = bar
                        exec_ts = bar.ts_utc - timedelta(hours=24)
                        exec_jpy = usdjpy_open
                        if daily_exec_utc_hour is not None and sym in bar_1h_map:
                            cand_ts = datetime(
                                d.year, d.month, d.day, daily_exec_utc_hour, 0, 0, tzinfo=timezone.utc
                            )
                            h_exec = bar_1h_map[sym].get(cand_ts)
                            if h_exec is not None:
                                exec_bar = h_exec
                                exec_ts = cand_ts
                                j_h = bar_1h_map.get("USDJPY", {}).get(cand_ts)
                                if j_h is not None:
                                    exec_jpy = j_h.mid_open

                        _execute_fill(
                            sym=sym,
                            delta_lots=delta,
                            ts_utc=exec_ts,
                            bid_px=exec_bar.bid_open,
                            ask_px=exec_bar.ask_open,
                            mid_px=exec_bar.mid_open,
                            usdjpy_px=exec_jpy,
                            extra_slippage_bps=0.0,
                            reason="circuit_breaker_flatten" if pending_circuit_breaker else "daily_next_open",
                            trade_date=d,
                        )
                pending_target_lots = None
                pending_circuit_breaker = False

            # 2) Process Sleeve 2 intraday exits & entries scheduled during session d
            # (Ordered chronologically by exact 1h bar timestamp!)
            day_events: list[tuple[datetime, str, FXIntradayTradeSignal]] = []
            for sig in intraday_exits_by_date.get(d, ()):
                day_events.append((sig.exit_ts_utc, "EXIT", sig))
            for sig in intraday_entries_by_date.get(d, ()):
                day_events.append((sig.entry_ts_utc, "ENTRY", sig))
            day_events.sort(key=lambda item: (item[0], 0 if item[1] == "EXIT" else 1, item[2].symbol))

            for ev_ts, ev_type, sig in day_events:
                sym = sig.symbol
                h_bar = bar_1h_map.get(sym, {}).get(ev_ts)
                if h_bar is None:
                    continue
                jpy_1h = bar_1h_map.get("USDJPY", {}).get(ev_ts)
                usdjpy_ev = jpy_1h.mid_open if jpy_1h is not None else usdjpy_open
                key = (sym, sig.month_end_date)

                if ev_type == "EXIT":
                    held_l = intraday_active_lots.pop(key, 0.0)
                    if abs(held_l) > 1e-9 and sym in positions:
                        # Only close up to currently open same-side position (stop may have closed it)
                        cur_l = positions[sym].signed_lots
                        if (cur_l * held_l) > 0.0:
                            close_l = math.copysign(min(abs(cur_l), abs(held_l)), -held_l)
                            _execute_fill(
                                sym=sym,
                                delta_lots=close_l,
                                ts_utc=ev_ts,
                                bid_px=h_bar.bid_open,
                                ask_px=h_bar.ask_open,
                                mid_px=h_bar.mid_open,
                                usdjpy_px=usdjpy_ev,
                                extra_slippage_bps=0.0,
                                reason="eom_exit",
                                trade_date=d,
                            )
                else:
                    # Respect circuit breaker & live micro-lot cap on intraday entry
                    if micro_lot_cap and cash <= cfg.FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD:
                        continue
                    eff_w = sig.target_weight * intraday_allocation
                    if abs(eff_w) <= 1e-12:
                        continue
                    if micro_lot_cap:
                        open_gross = sum(abs(p.signed_lots) for p in positions.values())
                        if open_gross >= cfg.FX_LIVE_MAX_DIRECTIONAL_LOTS * 2.0 - 1e-9:
                            continue
                        s2_lots = math.copysign(cfg.FX_MIN_LOT, eff_w)
                    else:
                        notional_1 = self.cost_model.notional_usd(
                            sym, 1.0, h_bar.mid_open, usdjpy_price=usdjpy_ev
                        )
                        raw_l = (eff_w * max(prev_equity, 1.0)) / max(notional_1, 1.0)
                        q_steps = int(math.floor((abs(raw_l) / cfg.FX_LOT_STEP) + 0.5))
                        s2_lots = math.copysign(q_steps * cfg.FX_LOT_STEP, raw_l) if q_steps > 0 else 0.0
                    if abs(s2_lots) > 1e-9:
                        _execute_fill(
                            sym=sym,
                            delta_lots=s2_lots,
                            ts_utc=ev_ts,
                            bid_px=h_bar.bid_open,
                            ask_px=h_bar.ask_open,
                            mid_px=h_bar.mid_open,
                            usdjpy_px=usdjpy_ev,
                            extra_slippage_bps=sig.extra_slippage_bps,
                            reason=sig.reason,
                            trade_date=d,
                        )
                        intraday_active_lots[key] = s2_lots

            # 3) Check hard stop-loss (2.0 * ATR_20d) on open positions during day d
            if self._hard_stop_atr_mult > 0.0:
                for sym in list(positions.keys()):
                    pos = positions[sym]
                    if pos.stop_price is None:
                        continue
                    bar = bar_d1_map.get(sym, {}).get(d)
                    if bar is None:
                        continue
                    hit = False
                    stop_fill = 0.0
                    if pos.signed_lots > 0.0 and bar.bid_low <= pos.stop_price:
                        hit = True
                        stop_fill = min(bar.bid_open, pos.stop_price)
                    elif pos.signed_lots < 0.0 and bar.ask_high >= pos.stop_price:
                        hit = True
                        stop_fill = max(bar.ask_open, pos.stop_price)

                    if hit:
                        stop_loss_hits += 1
                        stopped_direction_lock[sym] = 1 if pos.signed_lots > 0.0 else -1
                        _execute_fill(
                            sym=sym,
                            delta_lots=-pos.signed_lots,
                            ts_utc=bar.ts_utc,
                            bid_px=bar.bid_close,
                            ask_px=bar.ask_close,
                            mid_px=bar.mid_close,
                            usdjpy_px=_get_usdjpy(d, use_open=False),
                            extra_slippage_bps=0.0,
                            reason="hard_stop_2atr",
                            trade_date=d,
                            custom_fill_px=stop_fill,
                        )
                        for k_s2 in [k for k in intraday_active_lots if k[0] == sym]:
                            intraday_active_lots.pop(k_s2, None)

            # 4) Update last bars & causal ATR_20d at day d close
            for sym in symbols:
                bar = bar_d1_map[sym].get(d)
                if bar is not None:
                    prev_b = last_bar.get(sym)
                    prev_c = prev_b.mid_close if prev_b is not None else bar.mid_open
                    tr = max(
                        bar.mid_high - bar.mid_low,
                        abs(bar.mid_high - prev_c),
                        abs(bar.mid_low - prev_c),
                    )
                    tr_hist[sym].append(tr)
                    if len(tr_hist[sym]) >= 20:
                        atr_20d[sym] = float(np.mean(tr_hist[sym][-20:]))
                    last_bar[sym] = bar

            # 5) Overnight Darwinex swap rollover at 17:00 NY close of day d
            usdjpy_close = _get_usdjpy(d, use_open=False)
            for sym, pos in positions.items():
                bar = bar_d1_map.get(sym, {}).get(d) or last_bar.get(sym)
                if bar is None:
                    continue
                rb = rate_lookup.get(sym[:3], {}).get(d, 0.0)
                rq = rate_lookup.get(sym[3:], {}).get(d, 0.0)
                direction = 1 if pos.signed_lots > 0.0 else -1
                swap_usd = self.cost_model.compute_daily_swap_usd(
                    sym,
                    direction,
                    abs(pos.signed_lots),
                    bar.mid_close,
                    rb,
                    rq,
                    d,
                    usdjpy_price=usdjpy_close,
                    darwinex_min_cent=self._darwinex_min_cent,
                    stress_markup_annual=self._stress_markup_annual,
                )
                cash += swap_usd
                net_swap_pnl += swap_usd
                pair_net_pnl[sym] = pair_net_pnl.get(sym, 0.0) + swap_usd

            # 6) End-of-day mark-to-market (longs @ bid_close, shorts @ ask_close)
            unrealized_total = 0.0
            gross_notional_eod = 0.0
            net_notional_eod = 0.0
            spot_eod: dict[str, float] = {}

            for sym in symbols:
                b = bar_d1_map[sym].get(d) or last_bar.get(sym)
                if b is not None:
                    spot_eod[sym] = b.mid_close

            for sym, pos in positions.items():
                bar = bar_d1_map.get(sym, {}).get(d) or last_bar.get(sym)
                if bar is None:
                    continue
                liq_px = bar.bid_close if pos.signed_lots > 0.0 else bar.ask_close
                q_usd = self.cost_model.quote_to_usd_factor(
                    sym, liq_px, usdjpy_price=usdjpy_close
                )
                if pos.signed_lots > 0.0:
                    u_pnl = pos.signed_lots * 100_000.0 * (liq_px - pos.avg_entry_price) * q_usd
                else:
                    u_pnl = abs(pos.signed_lots) * 100_000.0 * (pos.avg_entry_price - liq_px) * q_usd
                unrealized_total += u_pnl
                notional = self.cost_model.notional_usd(
                    sym, abs(pos.signed_lots), bar.mid_close, usdjpy_price=usdjpy_close
                )
                gross_notional_eod += notional
                net_notional_eod += math.copysign(notional, pos.signed_lots)

            equity = cash + unrealized_total
            if equity < min_equity:
                min_equity = equity
            if equity > peak_equity:
                peak_equity = equity
            dd = (equity / peak_equity) - 1.0 if peak_equity > 0.0 else 0.0
            gross_exp = (gross_notional_eod / equity) if equity > 0.0 else 0.0
            net_exp = (net_notional_eod / equity) if equity > 0.0 else 0.0

            day_ret = (equity / prev_equity) - 1.0 if prev_equity > 0.0 else 0.0
            day_active_gross = max(prev_eod_gross, gross_exp)
            if curve:
                daily_returns.append(day_ret)
                daily_gross_exposures.append(day_active_gross)
            else:
                daily_returns.append(day_ret)
                daily_gross_exposures.append(day_active_gross)

            sofr_ann = rate_lookup.get("USD", {}).get(d, 0.0)
            sofr_daily_returns.append(sofr_ann / 252.0)

            close_ts = fx_session_close_utc(d)
            timestamps.append(format_utc_iso(close_ts))

            # 7) Compute causal target lots for next_open (t + 1) from close-of-t sleeve weights
            today_sleeves: dict[str, Mapping[str, float]] = {}
            for s_name, s_by_date in sleeve_dict.items():
                if d in s_by_date:
                    today_sleeves[s_name] = s_by_date[d]

            alloc_dec = risk_mgr.compute_target_lots(
                sleeve_weights=today_sleeves,
                sleeve_allocations=sleeve_allocations,
                equity=equity,
                spot_prices=spot_eod,
                usdjpy_price=usdjpy_close,
                daily_returns_history=daily_returns,
                daily_gross_exposures=daily_gross_exposures,
                current_lots={s: p.signed_lots for s, p in positions.items()},
                apply_vol_targeting=apply_vol_targeting,
            )
            if alloc_dec.circuit_breaker_active:
                circuit_breaker_hits += 1
            pending_target_lots = alloc_dec.target_lots
            pending_circuit_breaker = alloc_dec.circuit_breaker_active

            if alloc_dec.var_45d_1m is not None and math.isfinite(alloc_dec.var_45d_1m):
                monthly_vars.append(alloc_dec.var_45d_1m)

            curve.append(
                PortfolioSnapshot(
                    ts_utc=close_ts,
                    equity=equity,
                    cash=cash,
                    gross_exposure=gross_exp,
                    net_exposure=net_exp,
                    vol_45d_annual=alloc_dec.vol_45d_annual,
                    var_45d_1m=alloc_dec.var_45d_1m,
                    vol_scalar=alloc_dec.vol_scalar,
                    drawdown=dd,
                    positions={s: int(round(p.signed_lots * 100)) for s, p in positions.items()},
                )
            )

            prev_equity = equity
            prev_eod_gross = gross_exp

        # Add final unrealized PnL per pair for complete pair attribution
        usdjpy_last = _get_usdjpy(ordered_dates[-1], use_open=False)
        for sym, pos in positions.items():
            bar = last_bar.get(sym)
            if bar is None:
                continue
            liq_px = bar.bid_close if pos.signed_lots > 0.0 else bar.ask_close
            q_usd = self.cost_model.quote_to_usd_factor(sym, liq_px, usdjpy_price=usdjpy_last)
            if pos.signed_lots > 0.0:
                u_pnl = pos.signed_lots * 100_000.0 * (liq_px - pos.avg_entry_price) * q_usd
            else:
                u_pnl = abs(pos.signed_lots) * 100_000.0 * (pos.avg_entry_price - liq_px) * q_usd
            pair_net_pnl[sym] = pair_net_pnl.get(sym, 0.0) + u_pnl
            gross_price_pnl += u_pnl

        traded_pairs = sorted(pair_had_trade)
        profitable_pairs = sum(1 for sym in traded_pairs if pair_net_pnl.get(sym, 0.0) > 0.0)
        prof_ratio = float(profitable_pairs) / float(len(traded_pairs)) if traded_pairs else 0.0

        years = max(float(len(ordered_dates)) / 252.0, 1.0 / 252.0)
        avg_eq = float(np.mean([pt.equity for pt in curve])) if curve else init_eq
        ann_turnover = (total_notional_traded / max(avg_eq, 1.0)) / years

        final_equity = curve[-1].equity if curve else init_eq
        return FXBacktestResult(
            strategy_name=strategy_name,
            initial_equity=init_eq,
            final_equity=final_equity,
            min_equity_usd=min_equity,
            breached_900_floor=bool(min_equity < 900.0),
            circuit_breaker_hits=circuit_breaker_hits,
            total_return=total_return(daily_returns),
            cagr=annualized_return(daily_returns),
            annual_vol=annualized_vol(daily_returns),
            sharpe_total=sharpe_ratio(daily_returns),
            sharpe_excess_sofr=sharpe_ratio(daily_returns, risk_free_returns=sofr_daily_returns),
            calmar=calmar_ratio(daily_returns),
            recovery_factor=recovery_factor(daily_returns),
            max_drawdown=max_drawdown(daily_returns),
            positive_years_ratio=positive_calendar_years_ratio(daily_returns, timestamps),
            gross_price_pnl_usd=gross_price_pnl,
            net_swap_pnl_usd=net_swap_pnl,
            total_commission_usd=total_comm,
            estimated_spread_cost_usd=est_spread_cost,
            net_pnl_usd=final_equity - init_eq,
            total_trades=len(trades),
            stop_loss_hits=stop_loss_hits,
            annualized_turnover=ann_turnover,
            profitable_pairs_ratio=prof_ratio,
            pair_net_pnl_usd={k: round(v, 4) for k, v in sorted(pair_net_pnl.items())},
            timestamps=tuple(timestamps),
            daily_returns=tuple(daily_returns),
            sofr_daily_returns=tuple(sofr_daily_returns),
            curve=tuple(curve),
            monthly_var_series=tuple(monthly_vars),
            trades=tuple(trades),
        )
