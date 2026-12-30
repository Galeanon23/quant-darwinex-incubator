from __future__ import annotations

from datetime import date

LP_MARKUP_ANNUAL: dict[str, float] = {
    "EURUSD": 0.0105,
    "GBPUSD": 0.0105,
    "USDCAD": 0.0105,
    "EURJPY": 0.0105,
    "USDJPY": 0.0115,
    "AUDUSD": 0.0115,
    "AUDJPY": 0.0115,
    "USDCHF": 0.0130,
}

DEFAULT_LP_MARKUP_ANNUAL = 0.0115


class DarwinexFXCostModel:
    """Calibrated Darwinex FX G10 swap, LP markup, and commission model."""

    def __init__(
        self,
        *,
        commission_bps_rt: float = 0.50,
        darwinex_min_cent: bool = True,
        lp_markup_map: dict[str, float] | None = None,
    ) -> None:
        self.commission_bps_rt = float(commission_bps_rt)
        self.darwinex_min_cent = bool(darwinex_min_cent)
        self._lp_markup_map = dict(lp_markup_map or LP_MARKUP_ANNUAL)

    def get_lp_markup_annual(
        self,
        symbol: str,
        *,
        stress_markup_annual: float | None = None,
    ) -> float:
        if stress_markup_annual is not None:
            return float(stress_markup_annual)
        return self._lp_markup_map.get(symbol.upper(), DEFAULT_LP_MARKUP_ANNUAL)

    @staticmethod
    def triple_swap_weekday(symbol: str) -> int:
        """Returns Python weekday (0=Mon..6=Sun) carrying 3x rollover swap.

        USDCAD settles T+1 -> triple swap on Thursday (weekday == 3).
        Other G10 FX pairs settle T+2 -> triple swap on Wednesday (weekday == 2).
        """
        return 3 if symbol.upper() == "USDCAD" else 2

    @classmethod
    def swap_multiplier(cls, symbol: str, ny_date: date) -> int:
        wd = ny_date.weekday()
        if wd in (5, 6):
            return 0
        if wd == cls.triple_swap_weekday(symbol):
            return 3
        return 1

    @staticmethod
    def quote_to_usd_factor(
        symbol: str,
        spot_price: float,
        usdjpy_price: float | None = None,
    ) -> float:
        sym = symbol.upper()
        if len(sym) != 6:
            raise ValueError(f"Invalid 6-char FX symbol: {symbol}")
        if spot_price <= 0.0:
            raise ValueError(f"spot_price must be positive, got {spot_price}")

        base, quote = sym[:3], sym[3:]
        if quote == "USD":
            return 1.0
        if base == "USD":
            return 1.0 / spot_price
        if quote == "JPY":
            if usdjpy_price is None or usdjpy_price <= 0.0:
                raise ValueError(
                    f"usdjpy_price (> 0) is required to convert {sym} quote notional to USD."
                )
            return 1.0 / usdjpy_price
        raise ValueError(f"Unsupported cross currency conversion to USD for {sym}")

    @classmethod
    def notional_usd(
        cls,
        symbol: str,
        lots: float,
        spot_price: float,
        usdjpy_price: float | None = None,
    ) -> float:
        if lots <= 0.0:
            return 0.0
        q_usd = cls.quote_to_usd_factor(symbol, spot_price, usdjpy_price=usdjpy_price)
        return float(lots) * 100_000.0 * float(spot_price) * q_usd

    def compute_daily_swap_usd(
        self,
        symbol: str,
        direction: int,
        lots: float,
        spot_price: float,
        r_base: float,
        r_quote: float,
        ny_date: date,
        usdjpy_price: float | None = None,
        darwinex_min_cent: bool | None = None,
        stress_markup_annual: float | None = None,
    ) -> float:
        if direction not in (-1, 0, 1):
            raise ValueError(f"direction must be -1, 0, or +1, got {direction}")
        if direction == 0 or lots <= 0.0:
            return 0.0

        mult = self.swap_multiplier(symbol, ny_date)
        if mult == 0:
            return 0.0

        notional = self.notional_usd(
            symbol, lots, spot_price, usdjpy_price=usdjpy_price
        )
        m_lp = self.get_lp_markup_annual(
            symbol, stress_markup_annual=stress_markup_annual
        )
        rate_term = (float(direction) * (float(r_base) - float(r_quote)) - m_lp) / 365.0
        swap_usd = notional * rate_term * float(mult)

        use_min_cent = self.darwinex_min_cent if darwinex_min_cent is None else darwinex_min_cent
        if use_min_cent and (-0.01 < swap_usd < 0.0):
            return -0.01
        return float(swap_usd)

    def compute_commission_usd(
        self,
        symbol: str,
        lots: float,
        spot_price: float,
        usdjpy_price: float | None = None,
        round_trip: bool = False,
        darwinex_min_cent: bool | None = None,
    ) -> float:
        if lots <= 0.0:
            return 0.0

        notional = self.notional_usd(
            symbol, lots, spot_price, usdjpy_price=usdjpy_price
        )
        per_side_rate = (self.commission_bps_rt / 2.0) / 10_000.0
        one_side = notional * per_side_rate

        use_min_cent = self.darwinex_min_cent if darwinex_min_cent is None else darwinex_min_cent
        if use_min_cent and one_side > 0.0:
            one_side = max(0.01, one_side)

        return float(2.0 * one_side if round_trip else one_side)
