from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.calendar import is_us_rth


def test_winter_est_intraday_boundaries() -> None:
    assert is_us_rth(datetime(2025, 1, 15, 14, 29, 59, tzinfo=timezone.utc), "1h") is False
    assert is_us_rth(datetime(2025, 1, 15, 14, 30, 0, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 1, 15, 17, 30, 0, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 1, 15, 20, 59, 59, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 1, 15, 21, 0, 0, tzinfo=timezone.utc), "1h") is False
    assert is_us_rth(datetime(2025, 1, 15, 22, 30, 0, tzinfo=timezone.utc), "1h") is False


def test_summer_edt_intraday_boundaries() -> None:
    assert is_us_rth(datetime(2025, 7, 16, 13, 29, 59, tzinfo=timezone.utc), "1h") is False
    assert is_us_rth(datetime(2025, 7, 16, 13, 30, 0, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 7, 16, 16, 30, 0, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 7, 16, 19, 59, 59, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 7, 16, 20, 0, 0, tzinfo=timezone.utc), "1h") is False
    assert is_us_rth(datetime(2025, 7, 16, 21, 0, 0, tzinfo=timezone.utc), "1h") is False


def test_dst_shift_distinguishes_winter_and_summer() -> None:
    assert is_us_rth(datetime(2025, 1, 15, 13, 30, 0, tzinfo=timezone.utc), "1h") is False
    assert is_us_rth(datetime(2025, 7, 16, 13, 30, 0, tzinfo=timezone.utc), "1h") is True

    assert is_us_rth(datetime(2025, 1, 15, 20, 30, 0, tzinfo=timezone.utc), "1h") is True
    assert is_us_rth(datetime(2025, 7, 16, 20, 30, 0, tzinfo=timezone.utc), "1h") is False


def test_weekends_and_daily_bars() -> None:
    saturday_intraday = datetime(2025, 1, 18, 15, 30, 0, tzinfo=timezone.utc)
    sunday_intraday = datetime(2025, 7, 20, 15, 30, 0, tzinfo=timezone.utc)
    assert is_us_rth(saturday_intraday, "1h") is False
    assert is_us_rth(sunday_intraday, "1h") is False

    assert is_us_rth(datetime(2025, 1, 13, 0, 0, 0, tzinfo=timezone.utc), "1D") is True
    assert is_us_rth(datetime(2025, 1, 17, 0, 0, 0, tzinfo=timezone.utc), "1D") is True
    assert is_us_rth(datetime(2025, 1, 18, 0, 0, 0, tzinfo=timezone.utc), "1D") is False
    assert is_us_rth(datetime(2025, 1, 19, 0, 0, 0, tzinfo=timezone.utc), "1D") is False


def test_invalid_timeframe_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        is_us_rth(datetime(2025, 1, 15, 15, 0, tzinfo=timezone.utc), "5m")
