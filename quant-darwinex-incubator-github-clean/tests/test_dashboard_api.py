from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from config.settings import Settings
from core.models import Bar, PortfolioSnapshot, format_utc_iso
from core.storage import SQLiteStorage
from validation.gatekeeper import Gatekeeper
from validation.walk_forward import WalkForwardFoldResult, WalkForwardResult


async def test_dashboard_and_validation_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "dashboard_api.db"
    settings = Settings(DB_PATH=str(db_file), MC_NUM_SIMULATIONS=200)
    storage = SQLiteStorage(db_file)
    await storage.initialize()

    base = datetime(2025, 1, 2, 0, 0, tzinfo=timezone.utc)
    bars = [
        Bar(
            symbol="SPY",
            timeframe="1D",
            ts_utc=base + timedelta(days=i),
            open=500.0 + i,
            high=502.0 + i,
            low=499.0 + i,
            close=501.0 + i,
            volume=100_000.0,
            adj_close=501.0 + i,
            is_us_rth=True,
            provider="mock",
        )
        for i in range(5)
    ]
    await storage.upsert_bars(bars)

    rets = [0.001 if i % 2 == 0 else -0.002 for i in range(60)]
    ts_list = [format_utc_iso(base + timedelta(days=i)) for i in range(60)]
    eq = 10_000.0
    peak = eq
    curve = []
    for i, r in enumerate(rets):
        eq *= 1.0 + r
        peak = max(peak, eq)
        curve.append(
            PortfolioSnapshot(
                ts_utc=base + timedelta(days=i),
                equity=eq,
                cash=eq,
                gross_exposure=0.25,
                net_exposure=0.1,
                vol_45d_annual=0.08,
                var_45d_1m=0.04,
                vol_scalar=1.0,
                drawdown=(eq / peak) - 1.0,
                positions={},
            )
        )

    wf = WalkForwardResult(
        strategy_name="mean_reversion_1d",
        train_days=252,
        test_days=63,
        step_days=63,
        embargo_days=5,
        folds=(
            WalkForwardFoldResult(
                fold_index=0,
                train_start="2024-01-02",
                train_end="2024-12-20",
                test_start="2025-01-02",
                test_end="2025-03-02",
                embargo_days=5,
                selected_params={"MR_ENTRY_RSI_LONG": 15.0},
                is_cagr=0.05,
                is_sharpe=0.8,
                is_trades=20,
                oos_cagr=-0.04,
                oos_sharpe=-0.5,
                oos_maxdd=0.06,
                oos_trades=12,
            ),
        ),
        n_trials_evaluated=6,
        trial_sr_std=0.02,
        is_cagr_mean=0.05,
        oos_total_return=-0.03,
        oos_cagr=-0.04,
        oos_annual_vol=0.08,
        oos_sharpe=-0.5,
        oos_max_drawdown=0.06,
        oos_return_over_maxdd=0.0,
        wfe=0.0,
        oos_timestamps=tuple(ts_list),
        oos_daily_returns=tuple(rets),
        oos_curve=tuple(curve),
        oos_monthly_var_series=tuple(0.04 for _ in range(60)),
    )

    report = Gatekeeper(settings).evaluate_walk_forward(wf, val_id="val-test-001")
    await storage.save_validation_report(report)

    app = create_app(settings)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["wal_enabled"] is True

        cov = client.get("/api/v1/data/coverage")
        assert cov.status_code == 200
        assert cov.json()["count"] == 1

        latest = client.get("/api/v1/validations/latest")
        assert latest.status_code == 200
        latest_json = latest.json()
        assert latest_json["count"] == 1
        assert latest_json["validations"][0]["val_id"] == "val-test-001"
        assert latest_json["validations"][0]["verdict"] == "NO-GO"

        detail = client.get("/api/v1/validations/val-test-001")
        assert detail.status_code == 200
        detail_json = detail.json()
        assert len(detail_json["walk_forward"]["folds"]) == 1
        assert "monte_carlo" in detail_json
        assert "darwinia" in detail_json
        assert "dsr_detail" in detail_json

        series = client.get("/api/v1/validations/val-test-001/series")
        assert series.status_code == 200
        series_json = series.json()
        assert len(series_json["oos_curve"]) == 60
        assert series_json["cusum_frequency"] == "monthly"
        assert len(series_json["cusum"]) >= 2
        assert series_json["cusum_threshold_h"] == 3.5
        assert series_json["cusum_yellow_h"] == 2.5

        missing = client.get("/api/v1/validations/nonexistent")
        assert missing.status_code == 404

        root_html = client.get("/")
        assert root_html.status_code == 200
        assert "quant-darwinex-incubator" in root_html.text
        assert "/api/v1/validations/latest" in root_html.text

        dash_html = client.get("/dashboard")
        assert dash_html.status_code == 200
