from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def format_utc_iso(value: datetime) -> str:
    return ensure_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
    return ensure_utc(datetime.fromisoformat(normalized))


class Bar(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    timeframe: str
    ts_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    adj_close: float | None = None
    is_us_rth: bool
    provider: str

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class DataQualityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    timeframe: str
    provider: str
    bars_received: int
    bars_valid: int
    bars_rth: int
    bars_rejected: int
    rejected_corrupt: int = 0
    duplicates_removed: int = 0
    gaps_detected: int = 0
    min_ts_utc: datetime | None = None
    max_ts_utc: datetime | None = None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @field_validator("min_ts_utc", "max_ts_utc")
    @classmethod
    def _normalize_optional_ts(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return ensure_utc(value)


class Signal(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy_id: str
    symbol: str
    timeframe: str
    ts_utc: datetime
    direction: Literal["LONG", "SHORT", "FLAT"]
    strength: float = 1.0
    target_weight: float = 0.0
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class OrderIntent(BaseModel):
    model_config = ConfigDict(frozen=True)

    intent_id: str
    strategy_id: str
    symbol: str
    ts_utc: datetime
    side: Literal["BUY", "SELL"]
    quantity: float
    order_type: Literal["MARKET", "LIMIT", "STOP"] = "MARKET"
    limit_price: float | None = None
    stop_price: float | None = None
    target_weight: float | None = None
    reason: str = ""

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class RiskDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    intent_id: str
    approved: bool
    adjusted_quantity: float
    reason: str = ""
    ts_utc: datetime
    symbol: str = ""
    side: Literal["BUY", "SELL"] | None = None
    target_weight: float = 0.0
    vol_scalar: float = 1.0
    order_intent: OrderIntent | None = None

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class ExecutionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    execution_id: str
    intent_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    filled_quantity: float
    fill_price: float
    commission_usd: float
    slippage_usd: float
    status: Literal["FILLED", "PARTIAL", "REJECTED", "CANCELLED"]
    ts_utc: datetime
    strategy_name: str = ""
    signal_ts_utc: datetime | None = None
    realized_pnl: float = 0.0
    reason: str = ""

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("signal_ts_utc")
    @classmethod
    def _normalize_signal_ts(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return ensure_utc(value)


class PositionState(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    quantity: int = 0
    avg_entry_price: float = 0.0
    last_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    entry_ts_utc: datetime | None = None
    bars_held: int = 0

    @field_validator("entry_ts_utc")
    @classmethod
    def _normalize_entry_ts(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return ensure_utc(value)


class PortfolioSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts_utc: datetime
    equity: float
    cash: float
    gross_exposure: float
    net_exposure: float
    vol_45d_annual: float | None = None
    var_45d_1m: float | None = None
    vol_scalar: float = 1.0
    drawdown: float = 0.0
    positions: dict[str, int] = Field(default_factory=dict)

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class SimulationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    sim_id: str
    created_at_utc: datetime
    strategy_name: str
    timeframe: str
    initial_capital: float
    final_equity: float
    total_return: float
    cagr: float
    annual_vol: float
    realized_var_95_1m: float
    sharpe_simple: float
    max_drawdown: float
    total_trades: int
    total_commissions: float
    total_slippage: float
    params: dict[str, Any] = Field(default_factory=dict)
    start_ts_utc: datetime | None = None
    end_ts_utc: datetime | None = None

    @field_validator("created_at_utc")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("start_ts_utc", "end_ts_utc")
    @classmethod
    def _normalize_optional_bounds(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return ensure_utc(value)


class AgentEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent: str
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class BrokerAccountState(BaseModel):
    model_config = ConfigDict(frozen=True)

    ts_utc: datetime
    equity: float
    cash: float
    buying_power: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    currency: str = "USD"

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class BrokerPosition(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    qty: float
    avg_cost: float
    market_price: float
    unrealized_pnl: float = 0.0


class BrokerOrderStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    order_id: str
    broker_order_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    qty: float
    expected_price: float
    fill_price: float
    slippage_ticks: float
    commission_usd: float
    status: Literal["FILLED", "SUBMITTED", "PARTIAL", "CANCELLED", "REJECTED"]
    ts_utc: datetime
    reason: str = ""

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class ReconciliationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_id: str
    ts_utc: datetime
    has_drift: bool
    qty_drifts: dict[str, dict[str, float]] = Field(default_factory=dict)
    equity_diff_usd: float = 0.0
    local_equity: float = 0.0
    broker_equity: float = 0.0
    synced_to_broker: bool = False
    notes: str = ""

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class KillSwitchEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_id: str
    ts_utc: datetime
    rule_name: Literal[
        "MAX_DRAWDOWN",
        "CUSUM_DECAY",
        "ANOMALOUS_SLIPPAGE",
        "FEED_STALE_OR_DISCONNECTED",
    ]
    severity: Literal["CRITICAL", "WARNING"] = "CRITICAL"
    observed_value: float
    threshold_value: float
    action_taken: str
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ts_utc")
    @classmethod
    def _normalize_ts_utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class PaperSessionSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_id: str
    started_at_utc: datetime
    updated_at_utc: datetime
    strategy_name: str
    broker_mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"]
    status: Literal["RUNNING", "COMPLETED", "HALTED"]
    gate_verdict: str
    is_smoke_test: bool
    initial_equity: float
    current_equity: float
    peak_equity: float
    current_drawdown: float
    cusum_s_neg: float
    cycles_completed: int
    halt_reason: str = ""

    @field_validator("started_at_utc", "updated_at_utc")
    @classmethod
    def _normalize_session_ts(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class IncubationReadiness(BaseModel):
    model_config = ConfigDict(frozen=True)

    strategy_name: str
    ready_for_darwinex_live: bool
    step3_verdict: str
    step3_go_passed: bool
    incubation_days: int
    min_incubation_days: int
    incubation_days_passed: bool
    active_kill_switches: int
    no_kill_switches_passed: bool
    paper_sharpe: float
    paper_total_return: float
    paper_performance_passed: bool
    live_min_equity_usd: float
    current_paper_equity_usd: float
    live_funded_equity_usd: float = 0.0
    equity_target_passed: bool
    blocking_reasons: tuple[str, ...] = ()


class FXBidAskBar(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    timeframe: str
    ts_utc: datetime
    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    mid_open: float
    mid_high: float
    mid_low: float
    mid_close: float
    spread_pips: float
    volume: float = 0.0
    provider: str = "dukascopy"

    @field_validator("ts_utc")
    @classmethod
    def _normalize_fx_ts(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class CFTCTFFRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    cftc_contract_market_code: str
    symbol: str
    report_date: str
    market_name: str
    open_interest_all: int
    dealer_positions_long_all: int
    dealer_positions_short_all: int
    scheduled_release_utc: datetime
    available_ts_utc: datetime

    @field_validator("cftc_contract_market_code", mode="before")
    @classmethod
    def _preserve_leading_zero_code(cls, value: Any) -> str:
        s = str(value).strip()
        return s.zfill(6) if s.isdigit() and len(s) < 6 else s

    @field_validator(
        "open_interest_all",
        "dealer_positions_long_all",
        "dealer_positions_short_all",
        mode="before",
    )
    @classmethod
    def _cast_int_string(cls, value: Any) -> int:
        if isinstance(value, str):
            return int(float(value.strip()))
        return int(value)

    @field_validator("scheduled_release_utc", "available_ts_utc")
    @classmethod
    def _normalize_release_ts(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class FXShortRatePoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    currency: str
    obs_date: str
    rate_decimal: float
    rate_name: str
    source: str
    available_date: str


class FXMacroVolPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    series_id: str
    obs_date: str
    value: float
    source: str
    available_date: str


class FXEquityIndexBar(BaseModel):
    model_config = ConfigDict(frozen=True)

    currency: str
    index_symbol: str
    obs_date: str
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    provider: str = "yahoo"


class FXCoverageSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    table: str
    key: str
    timeframe: str = ""
    rows: int
    min_ts: str | None = None
    max_ts: str | None = None
    avg_spread_pips: float | None = None
    source: str = ""
    notes: str = ""
