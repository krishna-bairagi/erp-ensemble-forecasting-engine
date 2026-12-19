"""Unit tests for walk-forward backtester and forecasting accuracy metrics."""

from __future__ import annotations

import numpy as np
import pytest

from erp_forecasting.evaluator import (
    WalkForwardBacktester,
    compute_metrics,
    format_benchmark_markdown,
    mae,
    mape,
    rmse,
    smape,
    wape,
)
from erp_forecasting.models import SKUSeries


def test_exact_error_metrics_calculations() -> None:
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 330.0, 370.0])

    # |errors| = [10, 10, 30, 30] -> sum = 80, mean = 20
    assert pytest.approx(mae(y_true, y_pred), abs=1e-9) == 20.0
    # sq errors = [100, 100, 900, 900] -> mean = 500 -> sqrt(500)
    assert pytest.approx(rmse(y_true, y_pred), abs=1e-9) == np.sqrt(500.0)
    # pct errors = [0.10, 0.05, 0.10, 0.075] -> mean = 0.08125 -> 8.125%
    assert pytest.approx(mape(y_true, y_pred), abs=1e-9) == 8.125
    # wape = 80 / 1000 * 100 = 8.0%
    assert pytest.approx(wape(y_true, y_pred), abs=1e-9) == 8.0
    # smape should be finite and close to mape for moderate errors
    sm = smape(y_true, y_pred)
    assert 7.5 < sm < 9.0


def test_metrics_handle_zero_actuals_safely() -> None:
    y_true = np.array([0.0, 50.0, 100.0])
    y_pred = np.array([5.0, 55.0, 95.0])
    metrics = compute_metrics("ZeroSafe", y_true, y_pred, weight=0.5)

    assert metrics.mae == 5.0
    assert np.isfinite(metrics.mape)
    assert np.isfinite(metrics.smape)
    assert pytest.approx(metrics.wape, abs=1e-2) == 10.0
    assert metrics.weight == 0.5


def test_walk_forward_backtester_evaluates_all_models_and_formats_markdown() -> None:
    rng = np.random.default_rng(101)
    n = 98
    t = np.arange(n, dtype=np.float64)
    weekly = np.array([-8.0, -5.0, -1.0, 2.0, 5.0, 9.0, -2.0])
    vals = 75.0 + 0.25 * t + weekly[np.arange(n) % 7] + rng.normal(0.0, 2.0, n)

    series = SKUSeries(sku_id="SKU-WF-01", values=vals.tolist(), seasonal_period=7)
    backtester = WalkForwardBacktester(horizon=7, n_splits=3, seasonal_period=7)
    comparison = backtester.evaluate(series)

    assert comparison.sku_id == "SKU-WF-01"
    assert comparison.n_splits == 3
    model_names = [m.model_name for m in comparison.metrics]
    assert "SeasonalNaive" in model_names
    assert "HoltWinters" in model_names
    assert "LagFeatureGBDT" in model_names
    assert "LagFeatureRidge" in model_names
    assert "InverseErrorEnsemble" in model_names
    assert pytest.approx(sum(comparison.ensemble_weights.values()), abs=1e-2) == 1.0

    md_single = format_benchmark_markdown(comparison)
    assert "| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | WAPE (%) | Ensemble Weight |" in md_single
    assert "InverseErrorEnsemble" in md_single

    md_multi = format_benchmark_markdown([comparison])
    assert "Multi-SKU Walk-Forward Benchmark (1 SKUs" in md_multi


def test_walk_forward_backtester_rejects_short_series() -> None:
    series = SKUSeries(sku_id="SKU-SHORT", values=[10.0] * 12, seasonal_period=7)
    backtester = WalkForwardBacktester(horizon=7, n_splits=2, seasonal_period=7)
    with pytest.raises(ValueError, match="too short"):
        backtester.evaluate(series)
