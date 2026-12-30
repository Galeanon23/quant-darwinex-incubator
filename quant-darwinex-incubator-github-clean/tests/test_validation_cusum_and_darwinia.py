from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from core.models import format_utc_iso
from validation.cusum import compute_cusum_monitor
from validation.darwinia import simulate_darwinia_silver


def _make_timestamps(n: int) -> list[str]:
    base = datetime(2025, 1, 2, 0, 0, tzinfo=timezone.utc)
    return [format_utc_iso(base + timedelta(days=i)) for i in range(n)]


def test_cusum_stable_series_vs_abrupt_negative_regime_shift() -> None:
    rng = np.random.default_rng(7)
    stable = [float(x) for x in rng.normal(0.0008, 0.005, size=140)]
    timestamps = _make_timestamps(len(stable))

    res_stable = compute_cusum_monitor(
        stable, timestamps, k=0.50, h=5.0, ref_window=63, frequency="daily"
    )
    assert res_stable.trigger_count == 0
    assert res_stable.ever_triggered is False
    assert res_stable.active_alarm is False
    assert res_stable.passed is True
    assert res_stable.max_s_neg < 5.0

    broken = stable[:100] + [-0.012 + float(rng.normal(0.0, 0.002)) for _ in range(40)]
    res_broken = compute_cusum_monitor(
        broken, timestamps, k=0.50, h=5.0, ref_window=63, frequency="daily"
    )
    assert res_broken.ever_triggered is True
    assert res_broken.trigger_count >= 1
    assert res_broken.max_s_neg >= 5.0
    assert res_broken.passed is False
    assert any(pt.triggered for pt in res_broken.points[100:])


def test_darwinia_silver_rewards_institutional_and_penalizes_losing_series() -> None:
    rng = np.random.default_rng(55)
    good_rets = [float(x) for x in rng.normal(0.0010, 0.0068, size=320)]
    stable_vars = [0.055 + float(rng.normal(0.0, 0.002)) for _ in range(280)]

    good = simulate_darwinia_silver(good_rets, stable_vars, target_var_1m=0.055)
    assert good.rating >= 75.0
    assert good.estimated_tier == "SILVER_ELIGIBLE"
    assert good.passed is True

    bad_rets = [float(x) for x in rng.normal(-0.0008, 0.014, size=320)]
    erratic_vars = [0.12 for _ in range(280)]
    bad = simulate_darwinia_silver(bad_rets, erratic_vars, target_var_1m=0.055)
    assert bad.rating < 75.0
    assert bad.estimated_tier == "BELOW_SILVER"
    assert bad.passed is False
