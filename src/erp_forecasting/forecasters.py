"""Time-series forecasting models and inverse-error weighted ensemble engine."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from erp_forecasting.models import ForecastResult, SKUSeries


@runtime_checkable
class BaseForecaster(Protocol):
    """Protocol implemented by all univariate demand forecasters."""

    name: str

    def fit(self, y: np.ndarray) -> Self:
        """Fit the forecasting model on a 1D historical demand array."""
        ...

    def predict(self, horizon: int) -> np.ndarray:
        """Forecast demand for the next ``horizon`` time steps."""
        ...


def _as_1d_float_array(y: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D series, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError(f"Series must contain at least 2 observations, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Series contains NaN or infinite values")
    return arr


def _validate_horizon(horizon: int) -> int:
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    return int(horizon)


def _compute_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Literal["mae", "rmse", "wape"] = "mae",
) -> float:
    diff = y_true - y_pred
    if metric == "mae":
        return float(np.mean(np.abs(diff)))
    if metric == "rmse":
        return float(np.sqrt(np.mean(diff**2)))
    if metric == "wape":
        denom = float(np.sum(np.abs(y_true)))
        if denom <= 1e-12:
            return float(np.mean(np.abs(diff)))
        return float(np.sum(np.abs(diff)) / denom)
    raise ValueError(f"Unsupported metric: {metric!r}")


def _interval_from_std(
    preds: np.ndarray,
    residual_std: float,
    confidence_level: float = 0.95,
    non_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    z = float(norm.ppf(0.5 + confidence_level / 2.0))
    steps = np.arange(1, len(preds) + 1, dtype=np.float64)
    scale = residual_std * np.sqrt(1.0 + 0.1 * (steps - 1.0))
    lower = preds - z * scale
    upper = preds + z * scale
    if non_negative:
        preds = np.maximum(preds, 0.0)
        lower = np.maximum(lower, 0.0)
        upper = np.maximum(upper, 0.0)
    return preds, lower, upper


class SeasonalNaiveForecaster:
    """Seasonal naive baseline repeating the last seasonal cycle."""

    def __init__(
        self,
        seasonal_period: int = 7,
        non_negative: bool = True,
        name: str = "SeasonalNaive",
    ) -> None:
        if seasonal_period < 1:
            raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}")
        self.seasonal_period = seasonal_period
        self.non_negative = non_negative
        self.name = name
        self._last_season: np.ndarray | None = None
        self.residual_std_: float = 0.0

    def clone(self) -> SeasonalNaiveForecaster:
        return SeasonalNaiveForecaster(
            seasonal_period=self.seasonal_period,
            non_negative=self.non_negative,
            name=self.name,
        )

    def fit(self, y: np.ndarray) -> Self:
        arr = _as_1d_float_array(y)
        period = min(self.seasonal_period, arr.size)
        self._last_season = arr[-period:].copy()
        if arr.size > period:
            residuals = arr[period:] - arr[:-period]
            self.residual_std_ = float(np.std(residuals, ddof=1)) if residuals.size > 1 else float(
                np.abs(residuals[0])
            )
        else:
            self.residual_std_ = float(np.std(arr))
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = _validate_horizon(horizon)
        if self._last_season is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        period = self._last_season.size
        indices = np.arange(h) % period
        preds = self._last_season[indices].astype(np.float64, copy=True)
        return np.maximum(preds, 0.0) if self.non_negative else preds

    def predict_with_intervals(
        self, horizon: int, confidence_level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict(horizon)
        return _interval_from_std(preds, self.residual_std_, confidence_level, self.non_negative)


class HoltWintersForecaster:
    """Pure-NumPy additive Holt-Winters triple exponential smoothing with damped trend."""

    def __init__(
        self,
        seasonal_period: int = 7,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        damped_phi: float = 0.98,
        non_negative: bool = True,
        name: str = "HoltWinters",
    ) -> None:
        if seasonal_period < 2:
            raise ValueError(f"seasonal_period must be >= 2, got {seasonal_period}")
        if not (0.0 < damped_phi <= 1.0):
            raise ValueError(f"damped_phi must be in (0, 1], got {damped_phi}")
        self.seasonal_period = seasonal_period
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.damped_phi = damped_phi
        self.non_negative = non_negative
        self.name = name

        self.alpha_: float = 0.3
        self.beta_: float = 0.05
        self.gamma_: float = 0.2
        self.level_: float = 0.0
        self.trend_: float = 0.0
        self.seasonals_: np.ndarray | None = None
        self.residual_std_: float = 0.0
        self._effective_period: int = seasonal_period

    def clone(self) -> HoltWintersForecaster:
        return HoltWintersForecaster(
            seasonal_period=self.seasonal_period,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            damped_phi=self.damped_phi,
            non_negative=self.non_negative,
            name=self.name,
        )

    @staticmethod
    def _initialize_components(y: np.ndarray, m: int) -> tuple[float, float, np.ndarray]:
        n = y.size
        if n >= 2 * m:
            n_seasons = n // m
            reshaped = y[: n_seasons * m].reshape(n_seasons, m)
            season_means = reshaped.mean(axis=1, keepdims=True)
            seasonals = np.mean(reshaped - season_means, axis=0)
            seasonals -= np.mean(seasonals)
            level = float(season_means[0, 0])
            trend = float(np.mean((y[m : 2 * m] - y[:m]) / m))
        else:
            level = float(np.mean(y[: min(m, n)]))
            trend = float((y[-1] - y[0]) / max(n - 1, 1))
            seasonals = np.zeros(m, dtype=np.float64)
            usable = min(m, n)
            seasonals[:usable] = y[:usable] - level
            seasonals -= np.mean(seasonals)
        return level, trend, seasonals

    def _run_filter(
        self,
        y: np.ndarray,
        m: int,
        alpha: float,
        beta: float,
        gamma: float,
        init_level: float,
        init_trend: float,
        init_seasonals: np.ndarray,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        n = y.size
        phi = self.damped_phi
        level = init_level
        trend = init_trend
        seasonals = init_seasonals.copy()
        residuals = np.empty(n, dtype=np.float64)

        for t in range(n):
            s_idx = t % m
            prev_seasonal = seasonals[s_idx]
            y_hat = level + phi * trend + prev_seasonal
            residuals[t] = y[t] - y_hat

            prev_level = level
            level = alpha * (y[t] - prev_seasonal) + (1.0 - alpha) * (prev_level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
            seasonals[s_idx] = gamma * (y[t] - level) + (1.0 - gamma) * prev_seasonal

        return level, trend, seasonals, residuals

    def fit(self, y: np.ndarray) -> Self:
        arr = _as_1d_float_array(y)
        m = min(self.seasonal_period, max(2, arr.size // 2)) if arr.size >= 4 else 2
        self._effective_period = m
        init_level, init_trend, init_seasonals = self._initialize_components(arr, m)

        if self.alpha is not None and self.beta is not None and self.gamma is not None:
            alpha, beta, gamma = self.alpha, self.beta, self.gamma
        else:
            start = np.array(
                [
                    self.alpha if self.alpha is not None else 0.25,
                    self.beta if self.beta is not None else 0.05,
                    self.gamma if self.gamma is not None else 0.25,
                ],
                dtype=np.float64,
            )
            bounds = [
                (self.alpha, self.alpha) if self.alpha is not None else (0.01, 0.95),
                (self.beta, self.beta) if self.beta is not None else (0.001, 0.50),
                (self.gamma, self.gamma) if self.gamma is not None else (0.01, 0.95),
            ]
            # Warm-up skip reduces sensitivity to initial seasonal state during optimization
            warmup = min(m, max(0, arr.size - m))

            def objective(params: np.ndarray) -> float:
                a, b, g = float(params[0]), float(params[1]), float(params[2])
                _, _, _, res = self._run_filter(
                    arr, m, a, b, g, init_level, init_trend, init_seasonals
                )
                eval_res = res[warmup:] if res.size > warmup else res
                return float(np.mean(eval_res**2))

            opt = minimize(
                objective,
                x0=start,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 60},
            )
            alpha, beta, gamma = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])

        level, trend, seasonals, residuals = self._run_filter(
            arr, m, alpha, beta, gamma, init_level, init_trend, init_seasonals
        )
        self.alpha_ = alpha
        self.beta_ = beta
        self.gamma_ = gamma
        self.level_ = level
        self.trend_ = trend
        # Rotate seasonals so index 0 aligns with the next step (t = len(arr))
        offset = arr.size % m
        self.seasonals_ = np.roll(seasonals, -offset)
        eval_res = residuals[m:] if residuals.size > m + 1 else residuals
        self.residual_std_ = float(np.std(eval_res, ddof=1)) if eval_res.size > 1 else 0.0
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = _validate_horizon(horizon)
        if self.seasonals_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        m = self._effective_period
        phi = self.damped_phi
        preds = np.empty(h, dtype=np.float64)
        phi_sum = 0.0
        phi_pow = 1.0
        for step in range(h):
            phi_pow *= phi
            phi_sum += phi_pow
            preds[step] = self.level_ + phi_sum * self.trend_ + self.seasonals_[step % m]

        return np.maximum(preds, 0.0) if self.non_negative else preds

    def predict_with_intervals(
        self, horizon: int, confidence_level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict(horizon)
        return _interval_from_std(preds, self.residual_std_, confidence_level, self.non_negative)


class _LagFeatureMixin:
    """Shared feature engineering and recursive forecasting for tabular lag models."""

    seasonal_period: int
    lags: tuple[int, ...]
    non_negative: bool
    include_time_trend: bool

    def _select_active_lags(self, n: int) -> tuple[int, ...]:
        max_allowed = max(1, n - 5)
        valid = tuple(sorted({lag for lag in self.lags if 1 <= lag <= max_allowed}))
        return valid if valid else (1,)

    def _build_feature_row(
        self,
        history: list[float] | np.ndarray,
        t: int,
        active_lags: tuple[int, ...],
        train_len: int,
    ) -> list[float]:
        features: list[float] = []
        for lag in active_lags:
            features.append(float(history[t - lag]))

        # Short and medium rolling statistics (mean + std)
        w_short = min(self.seasonal_period, t)
        short_slice = history[t - w_short : t]
        short_mean = float(np.mean(short_slice))
        short_std = float(np.std(short_slice))
        features.extend([short_mean, short_std])

        w_long = min(2 * self.seasonal_period, t)
        long_slice = history[t - w_long : t]
        long_mean = float(np.mean(long_slice))
        long_std = float(np.std(long_slice))
        features.extend([long_mean, long_std])

        # Momentum / recent deviation
        features.append(float(history[t - 1]) - short_mean)
        if self.seasonal_period in active_lags:
            features.append(float(history[t - 1]) - float(history[t - self.seasonal_period]))
        else:
            features.append(short_mean - long_mean)

        # Cyclical calendar encodings (1st and 2nd harmonics of seasonal period)
        angle = 2.0 * np.pi * (t % self.seasonal_period) / self.seasonal_period
        features.extend(
            [
                float(np.sin(angle)),
                float(np.cos(angle)),
                float(np.sin(2.0 * angle)),
                float(np.cos(2.0 * angle)),
            ]
        )

        if self.include_time_trend:
            features.append(float(t) / float(max(train_len, 1)))

        return features

    def _build_supervised_dataset(
        self, y: np.ndarray, active_lags: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        start_idx = max(active_lags)
        n = y.size
        if n <= start_idx:
            raise ValueError(
                f"Series length ({n}) must exceed maximum active lag ({start_idx})."
            )
        rows = [
            self._build_feature_row(y, t, active_lags, n)
            for t in range(start_idx, n)
        ]
        x_mat = np.asarray(rows, dtype=np.float64)
        y_vec = y[start_idx:].astype(np.float64, copy=True)
        return x_mat, y_vec

    def _recursive_predict(
        self,
        estimator: object,
        history: np.ndarray,
        active_lags: tuple[int, ...],
        horizon: int,
    ) -> np.ndarray:
        buf = history.tolist()
        train_len = history.size
        preds = np.empty(horizon, dtype=np.float64)
        for step in range(horizon):
            t = len(buf)
            row = np.asarray(
                [self._build_feature_row(buf, t, active_lags, train_len)], dtype=np.float64
            )
            pred = float(estimator.predict(row)[0])  # type: ignore[attr-defined]
            if self.non_negative:
                pred = max(0.0, pred)
            preds[step] = pred
            buf.append(pred)
        return preds


class LagFeatureGBDTForecaster(_LagFeatureMixin):
    """HistGradientBoostingRegressor with lag, rolling, and cyclical calendar features."""

    def __init__(
        self,
        seasonal_period: int = 7,
        lags: Sequence[int] | None = None,
        max_iter: int = 150,
        learning_rate: float = 0.06,
        max_depth: int = 4,
        min_samples_leaf: int = 5,
        l2_regularization: float = 1.0,
        random_state: int = 42,
        non_negative: bool = True,
        name: str = "LagFeatureGBDT",
    ) -> None:
        self.seasonal_period = seasonal_period
        self.lags = (
            tuple(lags)
            if lags is not None
            else (1, 2, 3, seasonal_period, 2 * seasonal_period)
        )
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state
        self.non_negative = non_negative
        self.include_time_trend = False
        self.name = name

        self._model: HistGradientBoostingRegressor | None = None
        self._history: np.ndarray | None = None
        self._active_lags: tuple[int, ...] = (1,)
        self.residual_std_: float = 0.0

    def clone(self) -> LagFeatureGBDTForecaster:
        return LagFeatureGBDTForecaster(
            seasonal_period=self.seasonal_period,
            lags=self.lags,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
            non_negative=self.non_negative,
            name=self.name,
        )

    def fit(self, y: np.ndarray) -> Self:
        arr = _as_1d_float_array(y)
        self._active_lags = self._select_active_lags(arr.size)
        x_train, y_train = self._build_supervised_dataset(arr, self._active_lags)

        leaf_size = min(self.min_samples_leaf, max(2, x_train.shape[0] // 4))
        model = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=leaf_size,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        )
        model.fit(x_train, y_train)
        fitted_vals = model.predict(x_train)
        residuals = y_train - fitted_vals

        self._model = model
        self._history = arr.copy()
        self.residual_std_ = float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = _validate_horizon(horizon)
        if self._model is None or self._history is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self._recursive_predict(self._model, self._history, self._active_lags, h)

    def predict_with_intervals(
        self, horizon: int, confidence_level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict(horizon)
        return _interval_from_std(preds, self.residual_std_, confidence_level, self.non_negative)


class LagFeatureRidgeForecaster(_LagFeatureMixin):
    """Regularized Ridge forecaster with lag, rolling, calendar, and linear trend features."""

    def __init__(
        self,
        seasonal_period: int = 7,
        lags: Sequence[int] | None = None,
        alpha: float = 2.0,
        non_negative: bool = True,
        name: str = "LagFeatureRidge",
    ) -> None:
        self.seasonal_period = seasonal_period
        self.lags = (
            tuple(lags)
            if lags is not None
            else (1, 2, 3, seasonal_period, 2 * seasonal_period)
        )
        self.alpha = alpha
        self.non_negative = non_negative
        self.include_time_trend = True
        self.name = name

        self._model: Pipeline | None = None
        self._history: np.ndarray | None = None
        self._active_lags: tuple[int, ...] = (1,)
        self.residual_std_: float = 0.0

    def clone(self) -> LagFeatureRidgeForecaster:
        return LagFeatureRidgeForecaster(
            seasonal_period=self.seasonal_period,
            lags=self.lags,
            alpha=self.alpha,
            non_negative=self.non_negative,
            name=self.name,
        )

    def fit(self, y: np.ndarray) -> Self:
        arr = _as_1d_float_array(y)
        self._active_lags = self._select_active_lags(arr.size)
        x_train, y_train = self._build_supervised_dataset(arr, self._active_lags)

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )
        model.fit(x_train, y_train)
        fitted_vals = model.predict(x_train)
        residuals = y_train - fitted_vals

        self._model = model
        self._history = arr.copy()
        self.residual_std_ = float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = _validate_horizon(horizon)
        if self._model is None or self._history is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self._recursive_predict(self._model, self._history, self._active_lags, h)

    def predict_with_intervals(
        self, horizon: int, confidence_level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict(horizon)
        return _interval_from_std(preds, self.residual_std_, confidence_level, self.non_negative)


def _clone_forecaster(forecaster: BaseForecaster) -> BaseForecaster:
    clone_fn = getattr(forecaster, "clone", None)
    if callable(clone_fn):
        return clone_fn()  # type: ignore[no-any-return]
    return copy.deepcopy(forecaster)


class InverseErrorWeightedEnsemble:
    """Inverse-error weighted multi-model demand forecasting ensemble.

    Fits each base forecaster on walk-forward holdout validation splits to measure
    out-of-sample error ``err_i``, derives inverse-error weights:

        w_i = (1 / (err_i + eps)^power) / sum_j (1 / (err_j + eps)^power)

    then refits all base forecasters on the full history and combines forecasts
    with calibrated uncertainty intervals.
    """

    def __init__(
        self,
        forecasters: Sequence[BaseForecaster] | None = None,
        seasonal_period: int = 7,
        metric: Literal["mae", "rmse", "wape"] = "mae",
        validation_horizon: int | None = None,
        n_validation_splits: int = 3,
        eps: float = 1e-6,
        power: float = 1.0,
        non_negative: bool = True,
        name: str = "InverseErrorEnsemble",
    ) -> None:
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if power <= 0:
            raise ValueError(f"power must be > 0, got {power}")
        if n_validation_splits < 1:
            raise ValueError(f"n_validation_splits must be >= 1, got {n_validation_splits}")

        self.seasonal_period = seasonal_period
        self.metric = metric
        self.validation_horizon = validation_horizon
        self.n_validation_splits = n_validation_splits
        self.eps = eps
        self.power = power
        self.non_negative = non_negative
        self.name = name

        if forecasters is None:
            self._templates: list[BaseForecaster] = [
                SeasonalNaiveForecaster(
                    seasonal_period=seasonal_period, non_negative=non_negative
                ),
                HoltWintersForecaster(
                    seasonal_period=seasonal_period, non_negative=non_negative
                ),
                LagFeatureGBDTForecaster(
                    seasonal_period=seasonal_period, non_negative=non_negative
                ),
                LagFeatureRidgeForecaster(
                    seasonal_period=seasonal_period, non_negative=non_negative
                ),
            ]
        else:
            if len(forecasters) < 1:
                raise ValueError("forecasters must contain at least one forecaster")
            self._templates = list(forecasters)

        self.fitted_forecasters_: list[BaseForecaster] = []
        self.weights_: dict[str, float] = {}
        self.validation_errors_: dict[str, float] = {}
        self.residual_std_: float = 0.0

    def clone(self) -> InverseErrorWeightedEnsemble:
        return InverseErrorWeightedEnsemble(
            forecasters=[_clone_forecaster(f) for f in self._templates],
            seasonal_period=self.seasonal_period,
            metric=self.metric,
            validation_horizon=self.validation_horizon,
            n_validation_splits=self.n_validation_splits,
            eps=self.eps,
            power=self.power,
            non_negative=self.non_negative,
            name=self.name,
        )

    def _compute_validation_splits(self, n: int) -> list[tuple[int, int]]:
        min_train = min(max(self.seasonal_period * 2, 10), max(4, n - 2))
        available = n - min_train
        if available < 1:
            raise ValueError(f"Series of length {n} is too short for holdout validation.")

        val_h = self.validation_horizon or min(self.seasonal_period, max(1, available // 2))
        val_h = max(1, min(val_h, available))

        max_splits = max(1, (available - val_h) // val_h + 1)
        n_splits = min(self.n_validation_splits, max_splits)

        splits: list[tuple[int, int]] = []
        for split_idx in range(n_splits):
            val_end = n - (n_splits - 1 - split_idx) * val_h
            val_start = val_end - val_h
            if val_start >= min_train:
                splits.append((val_start, val_end))

        if not splits:
            splits.append((n - val_h, n))
        return splits

    def fit(self, y: np.ndarray) -> Self:
        arr = _as_1d_float_array(y)
        splits = self._compute_validation_splits(arr.size)

        per_model_preds: dict[str, list[np.ndarray]] = {f.name: [] for f in self._templates}
        actual_blocks: list[np.ndarray] = []

        for val_start, val_end in splits:
            y_train = arr[:val_start]
            y_val = arr[val_start:val_end]
            val_h = y_val.size
            actual_blocks.append(y_val)

            for template in self._templates:
                model = _clone_forecaster(template)
                model.fit(y_train)
                preds = np.asarray(model.predict(val_h), dtype=np.float64)
                per_model_preds[template.name].append(preds)

        y_val_all = np.concatenate(actual_blocks)
        errors: dict[str, float] = {}
        raw_weights: dict[str, float] = {}
        for template in self._templates:
            pred_all = np.concatenate(per_model_preds[template.name])
            err = _compute_error(y_val_all, pred_all, metric=self.metric)
            errors[template.name] = err
            raw_weights[template.name] = 1.0 / ((err + self.eps) ** self.power)

        total_raw = sum(raw_weights.values())
        self.validation_errors_ = errors
        self.weights_ = {name: raw / total_raw for name, raw in raw_weights.items()}

        # Compute ensemble out-of-sample validation residuals for prediction intervals
        ens_val_pred = np.zeros_like(y_val_all, dtype=np.float64)
        for name, weight in self.weights_.items():
            ens_val_pred += weight * np.concatenate(per_model_preds[name])
        val_residuals = y_val_all - ens_val_pred
        self.residual_std_ = (
            float(np.std(val_residuals, ddof=1))
            if val_residuals.size > 1
            else float(np.abs(val_residuals[0]))
        )

        # Refit all base forecasters on full historical series
        self.fitted_forecasters_ = []
        for template in self._templates:
            fitted = _clone_forecaster(template)
            fitted.fit(arr)
            self.fitted_forecasters_.append(fitted)

        return self

    def predict_components(self, horizon: int) -> dict[str, np.ndarray]:
        """Return individual forecasts from every fitted base model."""
        h = _validate_horizon(horizon)
        if not self.fitted_forecasters_:
            raise RuntimeError("Ensemble must be fitted before calling predict().")
        return {
            model.name: np.asarray(model.predict(h), dtype=np.float64)
            for model in self.fitted_forecasters_
        }

    def predict(self, horizon: int) -> np.ndarray:
        components = self.predict_components(horizon)
        combined = np.zeros(horizon, dtype=np.float64)
        for name, preds in components.items():
            combined += self.weights_[name] * preds
        return np.maximum(combined, 0.0) if self.non_negative else combined

    def predict_with_intervals(
        self, horizon: int, confidence_level: float = 0.95
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Combine forecasts with prediction intervals incorporating model disagreement."""
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
        components = self.predict_components(horizon)
        combined = np.zeros(horizon, dtype=np.float64)
        for name, preds in components.items():
            combined += self.weights_[name] * preds

        # Weighted variance across base model forecasts (epistemic disagreement)
        model_var = np.zeros(horizon, dtype=np.float64)
        for name, preds in components.items():
            model_var += self.weights_[name] * (preds - combined) ** 2

        steps = np.arange(1, horizon + 1, dtype=np.float64)
        resid_var = (self.residual_std_**2) * (1.0 + 0.08 * (steps - 1.0))
        total_std = np.sqrt(resid_var + model_var)

        z = float(norm.ppf(0.5 + confidence_level / 2.0))
        lower = combined - z * total_std
        upper = combined + z * total_std

        if self.non_negative:
            combined = np.maximum(combined, 0.0)
            lower = np.maximum(lower, 0.0)
            upper = np.maximum(upper, 0.0)
        return combined, lower, upper

    def forecast_sku(
        self,
        series: SKUSeries,
        horizon: int = 14,
        confidence_level: float = 0.95,
    ) -> ForecastResult:
        """Fit on an ``SKUSeries`` and return a structured ``ForecastResult``."""
        self.fit(np.asarray(series.values, dtype=np.float64))
        preds, lower, upper = self.predict_with_intervals(
            horizon=horizon, confidence_level=confidence_level
        )

        forecast_dates: list[str] | None = None
        if series.dates:
            try:
                last_dt = date.fromisoformat(series.dates[-1])
                forecast_dates = [
                    (last_dt + timedelta(days=step)).isoformat() for step in range(1, horizon + 1)
                ]
            except ValueError:
                forecast_dates = None

        return ForecastResult(
            sku_id=series.sku_id,
            model_name=self.name,
            horizon=horizon,
            predictions=[round(float(x), 4) for x in preds],
            lower_bounds=[round(float(x), 4) for x in lower],
            upper_bounds=[round(float(x), 4) for x in upper],
            confidence_level=confidence_level,
            weights={k: round(v, 4) for k, v in self.weights_.items()},
            forecast_dates=forecast_dates,
        )
