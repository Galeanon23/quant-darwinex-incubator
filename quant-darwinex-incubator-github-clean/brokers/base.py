from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from core.models import Bar, BrokerAccountState, BrokerOrderStatus, BrokerPosition, OrderIntent


def compute_adverse_slippage_ticks(
    side: Literal["BUY", "SELL"],
    expected_price: float,
    fill_price: float,
    tick_size: float = 0.01,
) -> float:
    if tick_size <= 0.0:
        return 0.0
    if side == "BUY":
        return (fill_price - expected_price) / tick_size
    return (expected_price - fill_price) / tick_size


class PaperBrokerAdapter(ABC):
    mode: Literal["mock_paper", "ibkr_paper", "mt5_zmq"]

    @abstractmethod
    async def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def disconnect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def get_account_state(self) -> BrokerAccountState:
        raise NotImplementedError

    @abstractmethod
    async def get_positions(self) -> dict[str, BrokerPosition]:
        raise NotImplementedError

    @abstractmethod
    async def get_latest_bars(
        self,
        symbols: list[str],
        timeframe: str,
    ) -> dict[str, Bar]:
        raise NotImplementedError

    @abstractmethod
    async def submit_order(
        self,
        intent: OrderIntent,
        expected_price: float,
    ) -> BrokerOrderStatus:
        raise NotImplementedError

    @abstractmethod
    async def cancel_all_orders(self) -> int:
        raise NotImplementedError

    @abstractmethod
    async def flatten_all_positions(self) -> list[BrokerOrderStatus]:
        raise NotImplementedError
