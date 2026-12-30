from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


AssetClassProfile = Literal["etf_daily", "fx_g10", "portfolio_combined"]


class GateProfileSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: AssetClassProfile
    min_sharpe_oos: float
    min_calmar: float
    min_recovery_factor: float
    min_dsr: float
    min_psr: float | None = None
    min_wfe: float | None = None
    max_trials_budget: int | None = None
    max_plateau_sharpe_drop: float | None = None
    min_positive_oos_years_ratio: float | None = None
    min_profitable_assets_ratio: float | None = None
    min_mc_p05_sharpe: float | None = None
    max_mc_prob_dd_20: float | None = None
    min_darwinia_rating: float = 75.0


class CFTCMarketSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    phi: Literal[1, -1]
    currency: str


FX_CFTC_MARKET_MAP_DEFAULT: dict[str, CFTCMarketSpec] = {
    "EURUSD": CFTCMarketSpec(code="099741", phi=1, currency="EUR"),
    "GBPUSD": CFTCMarketSpec(code="096742", phi=1, currency="GBP"),
    "AUDUSD": CFTCMarketSpec(code="232741", phi=1, currency="AUD"),
    "USDJPY": CFTCMarketSpec(code="097741", phi=-1, currency="JPY"),
    "USDCAD": CFTCMarketSpec(code="090741", phi=-1, currency="CAD"),
    "USDCHF": CFTCMarketSpec(code="092741", phi=-1, currency="CHF"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PROJECT_NAME: str = "quant-darwinex-incubator"
    DB_PATH: str = "data/quant_incubator.db"
    FASTAPI_HOST: str = "127.0.0.1"
    FASTAPI_PORT: int = 8002
    UNIVERSE: list[str] = Field(
        default_factory=lambda: ["SPY", "QQQ", "GLD", "USO", "TLT", "FXE"]
    )
    TIMEFRAMES: list[str] = Field(default_factory=lambda: ["1D", "1h"])
    HISTORY_YEARS: int = 6
    DATA_PROVIDER: Literal["auto", "yahoo", "alpaca"] = "auto"
    ALPACA_API_KEY: str | None = None
    ALPACA_SECRET_KEY: str | None = None
    ALPACA_DATA_BASE_URL: str = "https://data.alpaca.markets/v2"
    SLIPPAGE_TICKS: float = 1.5
    COMMISSION_PER_SHARE: float = 0.005
    MIN_COMMISSION_USD: float = 1.0
    COMMISSION_MODEL: Literal["ibkr_fixed", "ibkr_tiered"] = "ibkr_tiered"
    IBKR_TIERED_PER_SHARE: float = 0.0035
    IBKR_TIERED_MIN_USD: float = 0.35
    REBALANCE_DEADBAND_WEIGHT: float = 0.03
    MIN_ORDER_NOTIONAL_USD: float = 250.0
    V2_MAX_GROSS_LEVERAGE: float = 1.80
    LIVE_FUNDED_EQUITY_USD: float = 0.0

    V3_MACRO_UNIVERSE: list[str] = Field(
        default_factory=lambda: [
            "SPY",
            "QQQ",
            "GLD",
            "USO",
            "TLT",
            "FXE",
            "EFA",
            "EEM",
            "IWM",
            "IEF",
            "DBA",
            "UUP",
        ]
    )
    V3_EQUITY_SYMBOLS: list[str] = Field(
        default_factory=lambda: ["SPY", "QQQ", "IWM", "EFA", "EEM"]
    )
    CASH_PARKING_SYMBOL: str = "BIL"
    V3_TOP_K_ASSETS: int = 4
    V3_MOMENTUM_WINDOWS: list[int] = Field(default_factory=lambda: [21, 63, 126])
    V3_MR_EQUITY_TREND_SMA: int = 200
    V3_CORE_WEIGHT: float = 0.70
    V3_TACTICAL_WEIGHT: float = 0.30

    REALISTIC_GATE_MIN_WFE: float = 0.50
    REALISTIC_GATE_MIN_OOS_SHARPE: float = 1.00
    REALISTIC_GATE_MIN_RETURN_OVER_MAXDD: float = 2.00
    REALISTIC_GATE_MIN_DSR: float = 0.90
    REALISTIC_DARWINIA_MIN_RATING: float = 70.0

    CUSUM_FREQUENCY: Literal["monthly", "daily"] = "monthly"
    CUSUM_WINSOR_SIGMA: float = 3.0
    CUSUM_RED_K: float = 0.25
    CUSUM_RED_H: float = 3.5
    CUSUM_YELLOW_K: float = 0.15
    CUSUM_YELLOW_H: float = 2.5

    VOL_TARGET_ACTIVE_DAYS_ONLY: bool = True
    ACTIVE_EXPOSURE_EPSILON: float = 1e-4
    UNDERLYING_CONSERVATIVE_TARGET_VOL: float = 0.07

    GATEKEEPER_LOCK_PROFILE: Literal["strict", "etf_daily", "fx_g10", "portfolio_combined"] = "strict"
    ETF_DAILY_MIN_SHARPE_OOS: float = 0.75
    ETF_DAILY_MIN_CALMAR: float = 0.65
    ETF_DAILY_MIN_RECOVERY_FACTOR: float = 3.0
    ETF_DAILY_MIN_PSR: float = 0.95
    ETF_DAILY_MIN_DSR: float = 0.80
    ETF_DAILY_MAX_TRIALS_BUDGET: int = 10
    ETF_DAILY_MAX_PLATEAU_SHARPE_DROP: float = 0.25
    ETF_DAILY_MIN_POSITIVE_OOS_YEARS_RATIO: float = 0.65

    FX_G10_MIN_SHARPE_OOS: float = 0.90
    FX_G10_MIN_CALMAR: float = 0.90
    FX_G10_MIN_RECOVERY_FACTOR: float = 4.0
    FX_G10_MIN_WFE: float = 0.45
    FX_G10_MIN_PSR: float = 0.95
    FX_G10_MIN_DSR: float = 0.85
    FX_G10_MAX_TRIALS_BUDGET: int = 15
    FX_G10_MIN_PROFITABLE_ASSETS_RATIO: float = 0.65

    PORTFOLIO_MIN_SHARPE_OOS: float = 1.30
    PORTFOLIO_MIN_CALMAR: float = 1.30
    PORTFOLIO_MIN_RECOVERY_FACTOR: float = 5.5
    PORTFOLIO_MIN_DSR: float = 0.95
    PORTFOLIO_MIN_MC_P05_SHARPE: float = 0.50
    PORTFOLIO_MAX_MC_PROB_DD_20: float = 0.05

    INITIAL_CAPITAL_USD: float = 10000.0
    TICK_SIZE_USD: float = 0.01
    TARGET_ANNUAL_VOL: float = 0.115
    TARGET_MONTHLY_VAR_95: float = 0.055
    DARWINEX_VOL_WINDOW_DAYS: int = 45
    VOL_FLOOR_ANNUAL: float = 0.04
    MAX_GROSS_LEVERAGE: float = 1.50
    MAX_ASSET_WEIGHT: float = 0.35

    BREAKOUT_LOOKBACK_BARS: int = 20
    BREAKOUT_ATR_WINDOW: int = 14
    BREAKOUT_STOP_ATR_MULT: float = 2.0

    MR_RSI_WINDOW: int = 2
    MR_ENTRY_RSI_LONG: float = 15.0
    MR_ENTRY_RSI_SHORT: float = 85.0
    MR_EXIT_SMA_WINDOW: int = 5
    MR_MAX_HOLD_DAYS: int = 5
    MR_VOL_FAST_DAYS: int = 20
    MR_VOL_SLOW_DAYS: int = 126
    MR_REGIME_RATIO_MIN: float = 0.65
    MR_REGIME_RATIO_MAX: float = 1.35

    GATE_MIN_WFE: float = 0.55
    GATE_MIN_OOS_SHARPE: float = 1.50
    GATE_MIN_RETURN_OVER_MAXDD: float = 2.50
    GATE_MIN_DSR: float = 0.95
    MC_BLOCK_SIZE_DAYS: int = 5
    MC_NUM_SIMULATIONS: int = 2000
    MC_SEED: int = 42
    MC_MAX_P95_DRAWDOWN: float = 0.25
    DARWINIA_SILVER_MIN_RATING: float = 75.0
    CUSUM_K: float = 0.50
    CUSUM_H: float = 5.0
    WF_TRAIN_DAYS: int = 252
    WF_TEST_DAYS: int = 63
    WF_STEP_DAYS: int = 63
    WF_EMBARGO_DAYS: int = 5

    BROKER_MODE: Literal["mock_paper", "ibkr_paper", "mt5_zmq"] = "mock_paper"
    IBKR_HOST: str = "127.0.0.1"
    IBKR_PORT: int = 7497
    IBKR_CLIENT_ID: int = 17
    MT5_ZMQ_REQ_ADDR: str = "tcp://127.0.0.1:5555"
    MT5_ZMQ_SUB_ADDR: str = "tcp://127.0.0.1:5556"
    MT5_ZMQ_TIMEOUT_MS: int = 5000
    PAPER_INITIAL_EQUITY_USD: float = 10000.0
    PAPER_MAX_DRAWDOWN: float = 0.15
    PAPER_CUSUM_K: float = 0.50
    PAPER_CUSUM_H: float = 5.0
    PAPER_MAX_SLIPPAGE_TICKS: float = 4.5
    PAPER_MAX_FEED_STALE_MINUTES: int = 90
    PAPER_RECON_QTY_TOLERANCE: float = 1e-6
    PAPER_RECON_CASH_TOLERANCE_USD: float = 5.0
    PROMOTION_MIN_INCUBATION_DAYS: int = 60
    DARWINEX_LIVE_MIN_EQUITY_USD: float = 1000.0
    REQUIRE_GO_VERDICT: bool = True

    FX_PRIMARY_PAIRS: list[str] = Field(
        default_factory=lambda: [
            "EURUSD",
            "GBPUSD",
            "AUDUSD",
            "USDJPY",
            "USDCAD",
            "USDCHF",
        ]
    )
    FX_CROSS_PAIRS: list[str] = Field(
        default_factory=lambda: ["EURJPY", "AUDJPY"]
    )
    FX_ALL_PAIRS: list[str] = Field(
        default_factory=lambda: [
            "EURUSD",
            "GBPUSD",
            "AUDUSD",
            "USDJPY",
            "USDCAD",
            "USDCHF",
            "EURJPY",
            "AUDJPY",
        ]
    )
    FX_DUKASCOPY_START: str = "2019-01-01"
    FX_DUKASCOPY_END: str = "2026-12-28"
    FX_AUX_START: str = "2017-01-01"
    FX_DARWINEX_COMMISSION_BPS_RT: float = 0.50
    FX_DARWINEX_MIN_CENT: bool = True
    FX_LOCAL_EQUITY_INDICES: dict[str, str] = Field(
        default_factory=lambda: {
            "USD": "^GSPC",
            "EUR": "^STOXX50E",
            "GBP": "^FTSE",
            "JPY": "^N225",
            "AUD": "^AXJO",
            "CAD": "^GSPTSE",
            "CHF": "^SSMI",
        }
    )
    FX_CFTC_MARKET_MAP: dict[str, CFTCMarketSpec] = Field(
        default_factory=lambda: dict(FX_CFTC_MARKET_MAP_DEFAULT)
    )

    FX_SIM_CONTINUOUS_EQUITY_USD: float = 10000.0
    FX_SIM_LIVE_EQUITY_USD: float = 1000.0
    FX_LIVE_EQUITY_CIRCUIT_BREAKER_USD: float = 925.0
    FX_MIN_LOT: float = 0.01
    FX_LOT_STEP: float = 0.01
    FX_LIVE_MAX_DIRECTIONAL_LOTS: float = 0.01
    FX_LIVE_MAX_USD_NEUTRAL_LEGS: int = 2
    FX_HARD_STOP_ATR_MULT: float = 2.0
    FX_TARGET_UNDERLYING_VOL: float = 0.075
    FX_CARRY_MIN_RATE_DIFF: float = 0.016
    FX_TFF_ZSCORE_THRESHOLD: float = 0.75
    FX_EOM_MIN_EQ_DIFF: float = 0.02
    FX_EOM_PREFIX_ATR_MULT: float = 0.50
    FX_EOM_WMR_EXTRA_SLIPPAGE_BPS: float = 1.0
    FX_GATE_VIX_AMBER: float = 0.98
    FX_GATE_VIX_RED: float = 1.00
    FX_GATE_VIX_RESET: float = 0.95
    FX_GATE_VOL_PCTL_AMBER: float = 0.85
    FX_GATE_VOL_PCTL_RESET: float = 0.75
    FX_GATE_USDJPY_24H_ATR_MULT: float = 3.5
    FX_GATE_HYSTERESIS_DAYS: int = 3
    FX_MAX_GROSS_LEVERAGE: float = 4.0
    FX_MAX_PAIR_WEIGHT: float = 1.0
    FX_S3_REBALANCE_WEEKLY: bool = True

    @property
    def has_alpaca_credentials(self) -> bool:
        return bool(
            self.ALPACA_API_KEY
            and self.ALPACA_API_KEY.strip()
            and self.ALPACA_SECRET_KEY
            and self.ALPACA_SECRET_KEY.strip()
        )

    @property
    def resolved_provider(self) -> Literal["yahoo", "alpaca"]:
        if self.DATA_PROVIDER == "alpaca":
            return "alpaca"
        if self.DATA_PROVIDER == "yahoo":
            return "yahoo"
        return "alpaca" if self.has_alpaca_credentials else "yahoo"

    def calculate_commission(self, qty: float) -> float:
        shares = abs(float(qty))
        if shares <= 0.0:
            return 0.0
        if self.COMMISSION_MODEL == "ibkr_tiered":
            return max(self.IBKR_TIERED_MIN_USD, shares * self.IBKR_TIERED_PER_SHARE)
        return max(self.MIN_COMMISSION_USD, shares * self.COMMISSION_PER_SHARE)

    def get_gate_profile(self, asset_class: AssetClassProfile) -> GateProfileSpec:
        if asset_class == "etf_daily":
            return GateProfileSpec(
                name="etf_daily",
                min_sharpe_oos=self.ETF_DAILY_MIN_SHARPE_OOS,
                min_calmar=self.ETF_DAILY_MIN_CALMAR,
                min_recovery_factor=self.ETF_DAILY_MIN_RECOVERY_FACTOR,
                min_psr=self.ETF_DAILY_MIN_PSR,
                min_dsr=self.ETF_DAILY_MIN_DSR,
                max_trials_budget=self.ETF_DAILY_MAX_TRIALS_BUDGET,
                max_plateau_sharpe_drop=self.ETF_DAILY_MAX_PLATEAU_SHARPE_DROP,
                min_positive_oos_years_ratio=self.ETF_DAILY_MIN_POSITIVE_OOS_YEARS_RATIO,
                min_darwinia_rating=self.DARWINIA_SILVER_MIN_RATING,
            )
        if asset_class == "fx_g10":
            return GateProfileSpec(
                name="fx_g10",
                min_sharpe_oos=self.FX_G10_MIN_SHARPE_OOS,
                min_calmar=self.FX_G10_MIN_CALMAR,
                min_recovery_factor=self.FX_G10_MIN_RECOVERY_FACTOR,
                min_wfe=self.FX_G10_MIN_WFE,
                min_psr=self.FX_G10_MIN_PSR,
                min_dsr=self.FX_G10_MIN_DSR,
                max_trials_budget=self.FX_G10_MAX_TRIALS_BUDGET,
                min_profitable_assets_ratio=self.FX_G10_MIN_PROFITABLE_ASSETS_RATIO,
                min_darwinia_rating=self.DARWINIA_SILVER_MIN_RATING,
            )
        if asset_class == "portfolio_combined":
            return GateProfileSpec(
                name="portfolio_combined",
                min_sharpe_oos=self.PORTFOLIO_MIN_SHARPE_OOS,
                min_calmar=self.PORTFOLIO_MIN_CALMAR,
                min_recovery_factor=self.PORTFOLIO_MIN_RECOVERY_FACTOR,
                min_dsr=self.PORTFOLIO_MIN_DSR,
                min_mc_p05_sharpe=self.PORTFOLIO_MIN_MC_P05_SHARPE,
                max_mc_prob_dd_20=self.PORTFOLIO_MAX_MC_PROB_DD_20,
                min_darwinia_rating=self.DARWINIA_SILVER_MIN_RATING,
            )
        raise ValueError(f"Unsupported asset_class gate profile: {asset_class}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
