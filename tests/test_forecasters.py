"""Unit tests for base forecasters and InverseErrorWeightedEnsemble."""

from __future__ import annotations

from typing import Self

import numpy as np
import pytest

from erp_forecasting.forecasters import (
    BaseForecaster,
    HoltWintersForecaster,
    InverseErrorWeightedEnsemble,
    LagFeatureGBDTForecaster,
    LagFeatureRidgeForecaster,
    SeasonalNaiveForecaster,
)
from erp_forecasting.models import SKUSeries


def _make_seasonal_trend_series(n: int = 84, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    weekly_pattern = np.array([-10.0, -6.0, -2.0, 2.0, 8.0, 12.0, -4.0])
    return 60.0 + 0.35 * t + weekly_pattern[np.arange(n) % 7] + rng.normal(0.0, 1.5, n)


class _ConstantBadForecaster:
    """Deliberately poor base forecaster used to test inverse-error weighting."""

    def __init__(self, constant: float = 0.0, name: str = "ConstantBad") -> None:
        self.constant = constant
        self.name = name

    def clone(self) -> _ConstantBadForecaster:
        return _ConstantBadForecaster(constant=self.constant, name=self.name)

    def fit(self, y: np.ndarray) -> Self:
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.constant, dtype=np.float64)


class _OracleLinearForecaster:
    """Near-exact forecaster for a known linear sequence to verify exact inverse-error math."""

    def __init__(self, bias: float = 0.0, name: str = "LinearModel") -> None:
        self.bias = bias
        self.name = name
        self._last_val = 0.0

    def clone(self) -> _OracleLinearForecaster:
        return _OracleLinearForecaster(bias=self.bias, name=self.name)

    def fit(self, y: np.ndarray) -> Self:
        self._last_val = float(y[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return self._last_val + np.arange(1, horizon + 1, dtype=np.float64) + self.bias


def test_base_forecasters_satisfy_protocol_and_shapes() -> None:
    y = _make_seasonal_trend_series(n=70)
    models: list[BaseForecaster] = [
        SeasonalNaiveForecaster(seasonal_period=7),
        HoltWintersForecaster(seasonal_period=7),
        LagFeatureGBDTForecaster(seasonal_period=7),
        LagFeatureRidgeForecaster(seasonal_period=7),
    ]
    for model in models:
        assert isinstance(model, BaseForecaster)
        model.fit(y)
        preds = model.predict(14)
        assert preds.shape == (14,)
        assert np.all(np.isfinite(preds))
        assert np.all(preds >= 0.0)


def test_seasonal_naive_repeats_last_weekly_cycle() -> None:
    y = np.array([10, 20, 30, 40, 50, 60, 70, 11, 21, 31, 41, 51, 61, 71], dtype=np.float64)
    model = SeasonalNaiveForecaster(seasonal_period=7).fit(y)
    preds = model.predict(10)
    expected = np.array([11, 21, 31, 41, 51, 61, 71, 11, 21, 31], dtype=np.float64)
    np.testing.assert_allclose(preds, expected)


def test_holt_winters_captures_weekly_seasonality_and_trend() -> None:
    t = np.arange(84, dtype=np.float64)
    seasonal = np.array([-15.0, -8.0, -2.0, 0.0, 6.0, 14.0, 5.0])
    y_full = 50.0 + 0.5 * t + seasonal[np.arange(84) % 7]
    y_train, y_test = y_full[:70], y_full[70:]

    hw = HoltWintersForecaster(seasonal_period=7, damped_phi=1.0).fit(y_train)
    preds = hw.predict(14)
    mae_err = float(np.mean(np.abs(y_test - preds)))

    assert mae_err < 1.5, f"Expected HoltWinters MAE < 1.5 on clean series, got {mae_err:.3f}"
    # Peak day (index 5 in cycle) should remain strictly above trough day (index 0 in cycle)
    assert preds[5] > preds[0] + 20.0


def test_lag_feature_gbdt_and_ridge_predict_intervals() -> None:
    y = _make_seasonal_trend_series(n=77)
    for model in (LagFeatureGBDTForecaster(seasonal_period=7), LagFeatureRidgeForecaster()):
        model.fit(y)
        mean, lower, upper = model.predict_with_intervals(horizon=10, confidence_level=0.95)
        assert mean.shape == lower.shape == upper.shape == (10,)
        assert np.all(lower <= mean + 1e-9)
        assert np.all(mean <= upper + 1e-9)
        assert np.all(lower >= 0.0)


def test_inverse_error_weighting_exact_math() -> None:
    # Exact linear sequence y_t = t; bias=1.0 -> MAE=1.0, bias=3.0 -> MAE=3.0
    y = np.arange(1.0, 41.0, dtype=np.float64)
    m1 = _OracleLinearForecaster(bias=1.0, name="Err1")
    m2 = _OracleLinearForecaster(bias=3.0, name="Err3")

    ens = InverseErrorWeightedEnsemble(
        forecasters=[m1, m2],
        metric="mae",
        validation_horizon=5,
        n_validation_splits=2,
        eps=1e-9,
        power=1.0,
    ).fit(y)

    # w1 = (1/1) / (1/1 + 1/3) = 0.75, w2 = 0.25
    assert pytest.approx(ens.weights_["Err1"], abs=1e-4) == 0.75
    assert pytest.approx(ens.weights_["Err3"], abs=1e-4) == 0.25
    assert pytest.approx(sum(ens.weights_.values()), abs=1e-9) == 1.0


def test_ensemble_downweights_poor_model_and_outperforms_it() -> None:
    y_full = _make_seasonal_trend_series(n=91, seed=12)
    y_train, y_test = y_full[:77], y_full[77:]

    bad = _ConstantBadForecaster(constant=1.0, name="TerribleBaseline")
    good_hw = HoltWintersForecaster(seasonal_period=7)
    good_ridge = LagFeatureRidgeForecaster(seasonal_period=7)

    ens = InverseErrorWeightedEnsemble(
        forecasters=[bad, good_hw, good_ridge],
        seasonal_period=7,
        metric="mae",
        power=2.0,
    ).fit(y_train)

    assert ens.weights_["TerribleBaseline"] < 0.05
    ens_preds = ens.predict(14)
    bad_preds = bad.fit(y_train).predict(14)

    ens_mae = float(np.mean(np.abs(y_test - ens_preds)))
    bad_mae = float(np.mean(np.abs(y_test - bad_preds)))
    assert ens_mae < bad_mae * 0.25


def test_ensemble_forecast_sku_returns_dates_weights_and_intervals() -> None:
    y = _make_seasonal_trend_series(n=56)
    dates = [f"2026-01-{day:02d}" for day in range(1, 32)] + [
        f"2026-02-{day:02d}" for day in range(1, 26)
    ]
    series = SKUSeries(sku_id="SKU-TEST-01", values=y.tolist(), dates=dates, seasonal_period=7)
    ens = InverseErrorWeightedEnsemble(seasonal_period=7)
    result = ens.forecast_sku(series, horizon=7, confidence_level=0.90)

    assert result.sku_id == "SKU-TEST-01"
    assert result.horizon == 7
    assert len(result.predictions) == 7
    assert result.lower_bounds is not None and result.upper_bounds is not None
    assert result.weights is not None
    assert pytest.approx(sum(result.weights.values()), abs=1e-2) == 1.0
    assert result.forecast_dates is not None
    assert result.forecast_dates[0] == "2026-02-26"
    assert all(
        lo <= pred <= hi
        for lo, pred, hi in zip(
            result.lower_bounds, result.predictions, result.upper_bounds, strict=True
        )
    )


def test_predict_before_fit_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        SeasonalNaiveForecaster().predict(5)
    with pytest.raises(RuntimeError):
        HoltWintersForecaster().predict(5)
    with pytest.raises(RuntimeError):
        InverseErrorWeightedEnsemble().predict(5)
