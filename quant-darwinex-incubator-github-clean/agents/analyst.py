from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time
from typing import Any, Literal

from agents.base import BaseAgent
from config.settings import Settings
from core.calendar import to_ny_time, trading_date_ny
from core.models import Bar, PortfolioSnapshot, Signal
from core.risk_engine import compute_daily_correlation
from strategies.equity_long_mr import (
    STRATEGY_ID as EQUITY_LONG_MR_1D_ID,
    generate_equity_long_mr_portfolio,
)
from strategies.intraday_breakout import (
    STRATEGY_ID as INTRADAY_BREAKOUT_ID,
    generate_intraday_breakout_portfolio,
)
from strategies.mean_reversion import (
    STRATEGY_ID as MEAN_REVERSION_ID,
    STRATEGY_V2_ID as MEAN_REVERSION_V2_ID,
    generate_mean_reversion_portfolio,
)
from strategies.trend_breakout_1d import (
    STRATEGY_ID as TREND_BREAKOUT_1D_ID,
    generate_trend_breakout_portfolio,
)
from strategies.weekly_macro_momentum import (
    STRATEGY_ID as WEEKLY_MACRO_MOMENTUM_1D_ID,
    generate_weekly_macro_momentum_portfolio,
)

COMBINED_ORTHOGONAL_ID = "combined_orthogonal"
V2_ORTHOGONAL_1D_ID = "v2_orthogonal_1d"
V3_MACRO_ORTHOGONAL_1D_ID = "v3_macro_orthogonal_1d"

StrategyMode = Literal[
    "intraday_breakout_1h",
    "mean_reversion_1d",
    "combined_orthogonal",
    "trend_breakout_1d",
    "mean_reversion_1d_v2",
    "v2_orthogonal_1d",
    "weekly_macro_momentum_1d",
    "equity_long_mr_1d",
    "v3_macro_orthogonal_1d",
]


def _weight_direction(weight: float) -> Literal["LONG", "SHORT", "FLAT"]:
    if weight > 1e-12:
        return "LONG"
    if weight < -1e-12:
        return "SHORT"
    return "FLAT"


class AnalystAgent(BaseAgent):
    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="analyst")
        self._settings = settings or Settings()

    async def evaluate(
        self,
        strategy_name: StrategyMode,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
        *,
        daily_bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
        long_short_mr: bool = True,
        sleeve_weights: tuple[float, float] = (0.5, 0.5),
        trend_donchian_entry: int = 40,
        trend_donchian_exit: int = 20,
        v3_top_k_assets: int | None = None,
        v3_weights: tuple[float, float] | None = None,
        v3_vol_window: int = 20,
    ) -> list[Signal]:
        cfg = self._settings

        if strategy_name == INTRADAY_BREAKOUT_ID:
            return generate_intraday_breakout_portfolio(
                bars_by_symbol,
                lookback_bars=cfg.BREAKOUT_LOOKBACK_BARS,
                atr_window=cfg.BREAKOUT_ATR_WINDOW,
                stop_atr_mult=cfg.BREAKOUT_STOP_ATR_MULT,
                target_annual_vol=cfg.TARGET_ANNUAL_VOL,
            )

        if strategy_name == MEAN_REVERSION_ID:
            return generate_mean_reversion_portfolio(
                bars_by_symbol,
                rsi_window=cfg.MR_RSI_WINDOW,
                entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
                entry_rsi_short=cfg.MR_ENTRY_RSI_SHORT,
                exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
                max_hold_days=cfg.MR_MAX_HOLD_DAYS,
                vol_fast_days=cfg.MR_VOL_FAST_DAYS,
                vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
                regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
                regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
                vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
                long_short=long_short_mr,
                vol_scaled=False,
                strategy_id=MEAN_REVERSION_ID,
            )

        if strategy_name == MEAN_REVERSION_V2_ID:
            return generate_mean_reversion_portfolio(
                bars_by_symbol,
                rsi_window=cfg.MR_RSI_WINDOW,
                entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
                entry_rsi_short=cfg.MR_ENTRY_RSI_SHORT,
                exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
                max_hold_days=cfg.MR_MAX_HOLD_DAYS,
                vol_fast_days=cfg.MR_VOL_FAST_DAYS,
                vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
                regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
                regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
                vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
                long_short=long_short_mr,
                vol_scaled=True,
                target_annual_vol=cfg.TARGET_ANNUAL_VOL,
                max_asset_weight=cfg.MAX_ASSET_WEIGHT,
                strategy_id=MEAN_REVERSION_V2_ID,
            )

        if strategy_name == TREND_BREAKOUT_1D_ID:
            return generate_trend_breakout_portfolio(
                bars_by_symbol,
                donchian_entry=trend_donchian_entry,
                donchian_exit=trend_donchian_exit,
                vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
                target_annual_vol=cfg.TARGET_ANNUAL_VOL,
                max_asset_weight=cfg.MAX_ASSET_WEIGHT,
            )

        if strategy_name == V2_ORTHOGONAL_1D_ID:
            return self._combine_v2_daily_sleeves(
                daily_bars=bars_by_symbol,
                long_short_mr=long_short_mr,
                sleeve_weights=sleeve_weights,
                trend_donchian_entry=trend_donchian_entry,
                trend_donchian_exit=trend_donchian_exit,
            )

        if strategy_name == WEEKLY_MACRO_MOMENTUM_1D_ID:
            return generate_weekly_macro_momentum_portfolio(
                bars_by_symbol,
                momentum_windows=cfg.V3_MOMENTUM_WINDOWS,
                vol_window=v3_vol_window,
                top_k_assets=v3_top_k_assets or cfg.V3_TOP_K_ASSETS,
                vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
                target_annual_vol=cfg.TARGET_ANNUAL_VOL,
                max_asset_weight=cfg.MAX_ASSET_WEIGHT,
            )

        if strategy_name == EQUITY_LONG_MR_1D_ID:
            return generate_equity_long_mr_portfolio(
                bars_by_symbol,
                equity_symbols=cfg.V3_EQUITY_SYMBOLS,
                rsi_window=cfg.MR_RSI_WINDOW,
                entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
                exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
                trend_sma_window=cfg.V3_MR_EQUITY_TREND_SMA,
                max_hold_days=cfg.MR_MAX_HOLD_DAYS,
                vol_fast_days=cfg.MR_VOL_FAST_DAYS,
                vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
                regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
                regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
                vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
                target_annual_vol=cfg.TARGET_ANNUAL_VOL,
                max_asset_weight=cfg.MAX_ASSET_WEIGHT,
            )

        if strategy_name == V3_MACRO_ORTHOGONAL_1D_ID:
            resolved_v3_w = v3_weights or (cfg.V3_CORE_WEIGHT, cfg.V3_TACTICAL_WEIGHT)
            return self._combine_v3_macro_sleeves(
                daily_bars=bars_by_symbol,
                top_k_assets=v3_top_k_assets or cfg.V3_TOP_K_ASSETS,
                sleeve_weights=resolved_v3_w,
                vol_window=v3_vol_window,
            )

        if strategy_name == COMBINED_ORTHOGONAL_ID:
            if daily_bars_by_symbol is None:
                raise ValueError(
                    "combined_orthogonal requires both 1h bars_by_symbol and daily_bars_by_symbol."
                )
            return self._combine_sleeves_causal(
                intraday_bars=bars_by_symbol,
                daily_bars=daily_bars_by_symbol,
                long_short_mr=long_short_mr,
                sleeve_weights=sleeve_weights,
            )

        raise ValueError(f"Unknown strategy_name: {strategy_name}")

    def _combine_v2_daily_sleeves(
        self,
        *,
        daily_bars: Mapping[str, Sequence[Bar]],
        long_short_mr: bool,
        sleeve_weights: tuple[float, float],
        trend_donchian_entry: int,
        trend_donchian_exit: int,
    ) -> list[Signal]:
        cfg = self._settings
        w_trend, w_mr = sleeve_weights

        trend_signals = generate_trend_breakout_portfolio(
            daily_bars,
            donchian_entry=trend_donchian_entry,
            donchian_exit=trend_donchian_exit,
            vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
            target_annual_vol=cfg.TARGET_ANNUAL_VOL,
            max_asset_weight=cfg.MAX_ASSET_WEIGHT,
        )
        mr_signals = generate_mean_reversion_portfolio(
            daily_bars,
            rsi_window=cfg.MR_RSI_WINDOW,
            entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
            entry_rsi_short=cfg.MR_ENTRY_RSI_SHORT,
            exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
            max_hold_days=cfg.MR_MAX_HOLD_DAYS,
            vol_fast_days=cfg.MR_VOL_FAST_DAYS,
            vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
            regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
            regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
            vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
            long_short=long_short_mr,
            vol_scaled=True,
            target_annual_vol=cfg.TARGET_ANNUAL_VOL,
            max_asset_weight=cfg.MAX_ASSET_WEIGHT,
            strategy_id=MEAN_REVERSION_V2_ID,
        )

        trend_map: dict[tuple[datetime, str], Signal] = {
            (s.ts_utc, s.symbol): s for s in trend_signals
        }
        mr_map: dict[tuple[datetime, str], Signal] = {
            (s.ts_utc, s.symbol): s for s in mr_signals
        }

        all_keys = sorted(set(trend_map.keys()) | set(mr_map.keys()))
        combined: list[Signal] = []

        for ts, sym in all_keys:
            sig_t = trend_map.get((ts, sym))
            sig_m = mr_map.get((ts, sym))
            wt = sig_t.target_weight if sig_t is not None else 0.0
            wm = sig_m.target_weight if sig_m is not None else 0.0
            net_w = (w_trend * wt) + (w_mr * wm)

            reasons: list[str] = []
            if sig_t is not None and abs(wt) > 1e-12:
                reasons.append(f"trend:{sig_t.reason}")
            if sig_m is not None and (abs(wm) > 1e-12 or "exit" in sig_m.reason):
                reasons.append(f"mr:{sig_m.reason}")

            combined.append(
                Signal(
                    strategy_id=V2_ORTHOGONAL_1D_ID,
                    symbol=sym,
                    timeframe="1D",
                    ts_utc=ts,
                    direction=_weight_direction(net_w),
                    strength=abs(net_w),
                    target_weight=net_w,
                    reason="+".join(reasons) if reasons else "flat",
                    metadata={
                        "weight_trend_1d": wt,
                        "weight_mr_1d_v2": wm,
                        "sleeve_weights": [w_trend, w_mr],
                    },
                )
            )

        return combined

    def _combine_sleeves_causal(
        self,
        *,
        intraday_bars: Mapping[str, Sequence[Bar]],
        daily_bars: Mapping[str, Sequence[Bar]],
        long_short_mr: bool,
        sleeve_weights: tuple[float, float],
    ) -> list[Signal]:
        cfg = self._settings
        w_intraday, w_daily = sleeve_weights

        intraday_signals = generate_intraday_breakout_portfolio(
            intraday_bars,
            lookback_bars=cfg.BREAKOUT_LOOKBACK_BARS,
            atr_window=cfg.BREAKOUT_ATR_WINDOW,
            stop_atr_mult=cfg.BREAKOUT_STOP_ATR_MULT,
            target_annual_vol=cfg.TARGET_ANNUAL_VOL,
        )
        daily_signals = generate_mean_reversion_portfolio(
            daily_bars,
            rsi_window=cfg.MR_RSI_WINDOW,
            entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
            entry_rsi_short=cfg.MR_ENTRY_RSI_SHORT,
            exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
            max_hold_days=cfg.MR_MAX_HOLD_DAYS,
            vol_fast_days=cfg.MR_VOL_FAST_DAYS,
            vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
            regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
            regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
            vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
            long_short=long_short_mr,
            vol_scaled=False,
        )

        daily_by_symbol_date: dict[str, list[tuple[date, Signal]]] = defaultdict(list)
        for sig in daily_signals:
            d = trading_date_ny(sig.ts_utc)
            daily_by_symbol_date[sig.symbol].append((d, sig))
        for sym in daily_by_symbol_date:
            daily_by_symbol_date[sym].sort(key=lambda item: item[0])

        intraday_by_ts: dict[datetime, dict[str, Signal]] = defaultdict(dict)
        for sig in intraday_signals:
            intraday_by_ts[sig.ts_utc][sig.symbol] = sig

        daily_cursor: dict[str, int] = defaultdict(int)
        active_daily_sig: dict[str, Signal] = {}
        combined_signals: list[Signal] = []

        for ts in sorted(intraday_by_ts.keys()):
            ny_dt = to_ny_time(ts)
            ny_date = ny_dt.date()
            is_close_bar = ny_dt.time() >= time(15, 0)

            for sym, sig_a in sorted(intraday_by_ts[ts].items()):
                daily_list = daily_by_symbol_date.get(sym, [])
                cursor = daily_cursor[sym]
                while cursor < len(daily_list):
                    sig_date, sig_b = daily_list[cursor]
                    if sig_date < ny_date or (is_close_bar and sig_date == ny_date):
                        active_daily_sig[sym] = sig_b
                        cursor += 1
                    else:
                        break
                daily_cursor[sym] = cursor

                sig_b_now = active_daily_sig.get(sym)
                weight_a = sig_a.target_weight
                weight_b = sig_b_now.target_weight if sig_b_now is not None else 0.0
                net_weight = (w_intraday * weight_a) + (w_daily * weight_b)

                reasons = []
                if abs(weight_a) > 1e-12 or sig_a.reason == "eod_flat":
                    reasons.append(f"1h:{sig_a.reason}")
                if sig_b_now is not None and (abs(weight_b) > 1e-12 or "exit" in sig_b_now.reason):
                    reasons.append(f"1D:{sig_b_now.reason}")

                combined_signals.append(
                    Signal(
                        strategy_id=COMBINED_ORTHOGONAL_ID,
                        symbol=sym,
                        timeframe="1h",
                        ts_utc=ts,
                        direction=_weight_direction(net_weight),
                        strength=abs(net_weight),
                        target_weight=net_weight,
                        reason="+".join(reasons) if reasons else "flat",
                        metadata={
                            "weight_1h": weight_a,
                            "weight_1d": weight_b,
                            "sleeve_weights": list(sleeve_weights),
                        },
                    )
                )

        return combined_signals

    @staticmethod
    def verify_sleeve_orthogonality(
        curve_intraday: Sequence[PortfolioSnapshot],
        curve_daily: Sequence[PortfolioSnapshot],
    ) -> dict[str, Any]:
        return compute_daily_correlation(curve_intraday, curve_daily)

    def _combine_v3_macro_sleeves(
        self,
        *,
        daily_bars: Mapping[str, Sequence[Bar]],
        top_k_assets: int,
        sleeve_weights: tuple[float, float],
        vol_window: int = 20,
    ) -> list[Signal]:
        cfg = self._settings
        w_core, w_tact = sleeve_weights

        core_signals = generate_weekly_macro_momentum_portfolio(
            daily_bars,
            momentum_windows=cfg.V3_MOMENTUM_WINDOWS,
            vol_window=vol_window,
            top_k_assets=top_k_assets,
            vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
            target_annual_vol=cfg.TARGET_ANNUAL_VOL,
            max_asset_weight=cfg.MAX_ASSET_WEIGHT,
        )
        tact_signals = generate_equity_long_mr_portfolio(
            daily_bars,
            equity_symbols=cfg.V3_EQUITY_SYMBOLS,
            rsi_window=cfg.MR_RSI_WINDOW,
            entry_rsi_long=cfg.MR_ENTRY_RSI_LONG,
            exit_sma_window=cfg.MR_EXIT_SMA_WINDOW,
            trend_sma_window=cfg.V3_MR_EQUITY_TREND_SMA,
            max_hold_days=cfg.MR_MAX_HOLD_DAYS,
            vol_fast_days=cfg.MR_VOL_FAST_DAYS,
            vol_slow_days=cfg.MR_VOL_SLOW_DAYS,
            regime_ratio_min=cfg.MR_REGIME_RATIO_MIN,
            regime_ratio_max=cfg.MR_REGIME_RATIO_MAX,
            vol_floor_annual=cfg.VOL_FLOOR_ANNUAL,
            target_annual_vol=cfg.TARGET_ANNUAL_VOL,
            max_asset_weight=cfg.MAX_ASSET_WEIGHT,
        )

        core_map: dict[tuple[datetime, str], Signal] = {
            (s.ts_utc, s.symbol): s for s in core_signals
        }
        tact_map: dict[tuple[datetime, str], Signal] = {
            (s.ts_utc, s.symbol): s for s in tact_signals
        }

        all_keys = sorted(set(core_map.keys()) | set(tact_map.keys()))
        combined: list[Signal] = []

        for ts, sym in all_keys:
            sig_c = core_map.get((ts, sym))
            sig_t = tact_map.get((ts, sym))
            wc = sig_c.target_weight if sig_c is not None else 0.0
            wt = sig_t.target_weight if sig_t is not None else 0.0
            net_w = max(0.0, (w_core * wc) + (w_tact * wt))

            reasons: list[str] = []
            if sig_c is not None and (wc > 1e-12 or "rebalance" in sig_c.reason):
                reasons.append(f"core:{sig_c.reason}")
            if sig_t is not None and (wt > 1e-12 or "exit" in sig_t.reason):
                reasons.append(f"tact:{sig_t.reason}")

            combined.append(
                Signal(
                    strategy_id=V3_MACRO_ORTHOGONAL_1D_ID,
                    symbol=sym,
                    timeframe="1D",
                    ts_utc=ts,
                    direction=_weight_direction(net_w),
                    strength=net_w,
                    target_weight=net_w,
                    reason="+".join(reasons) if reasons else "flat_cash",
                    metadata={
                        "weight_core_weekly": wc,
                        "weight_tactical_mr": wt,
                        "sleeve_weights": [w_core, w_tact],
                    },
                )
            )

        return combined
