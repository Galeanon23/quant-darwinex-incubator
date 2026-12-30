from __future__ import annotations

from strategies.equity_long_mr import (
    STRATEGY_ID as EQUITY_LONG_MR_1D_ID,
    generate_equity_long_mr_portfolio,
    generate_equity_long_mr_signals,
)
from strategies.fx_tsmom_weekly import (
    STRATEGY_ID as FX_TSMOM_WEEKLY_ID,
    FXCrashOnlyRiskGate,
    generate_fx_tsmom_weekly_weights,
)
from strategies.intraday_breakout import (
    STRATEGY_ID as INTRADAY_BREAKOUT_ID,
    generate_intraday_breakout_portfolio,
    generate_intraday_breakout_signals,
)
from strategies.mean_reversion import (
    STRATEGY_ID as MEAN_REVERSION_ID,
    STRATEGY_V2_ID as MEAN_REVERSION_V2_ID,
    adjust_bar_total_return,
    adjust_bars_total_return,
    generate_mean_reversion_portfolio,
    generate_mean_reversion_signals,
)
from strategies.trend_breakout_1d import (
    STRATEGY_ID as TREND_BREAKOUT_1D_ID,
    generate_trend_breakout_portfolio,
    generate_trend_breakout_signals,
)
from strategies.weekly_macro_momentum import (
    STRATEGY_ID as WEEKLY_MACRO_MOMENTUM_1D_ID,
    generate_weekly_macro_momentum_portfolio,
    generate_weekly_macro_momentum_signals,
)

__all__ = [
    "EQUITY_LONG_MR_1D_ID",
    "FXCrashOnlyRiskGate",
    "FX_TSMOM_WEEKLY_ID",
    "INTRADAY_BREAKOUT_ID",
    "MEAN_REVERSION_ID",
    "MEAN_REVERSION_V2_ID",
    "TREND_BREAKOUT_1D_ID",
    "WEEKLY_MACRO_MOMENTUM_1D_ID",
    "adjust_bar_total_return",
    "adjust_bars_total_return",
    "generate_equity_long_mr_portfolio",
    "generate_equity_long_mr_signals",
    "generate_fx_tsmom_weekly_weights",
    "generate_intraday_breakout_portfolio",
    "generate_intraday_breakout_signals",
    "generate_mean_reversion_portfolio",
    "generate_mean_reversion_signals",
    "generate_trend_breakout_portfolio",
    "generate_trend_breakout_signals",
    "generate_weekly_macro_momentum_portfolio",
    "generate_weekly_macro_momentum_signals",
]
