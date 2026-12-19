"""Walk-forward time-series backtesting, error metrics, and Markdown reporting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from erp_forecasting.forecasters import (
    BaseForecaster,
    HoltWintersForecaster,
    InverseErrorWeightedEnsemble,
    LagFeatureGBDTForecaster,
    LagFeatureRidgeForecaster,
    SeasonalNaiveForecaster,
    _clone_forecaster,
)
from erp_forecasting.models import EnsembleComparison, ModelMetrics, SKUSeries


def mae(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mape(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Mean Absolute Percentage Error (expressed as a percentage, 0-100+)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    nonzero = np.abs(yt) > eps
    if not np.any(nonzero):
        return 0.0
    return float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0)


def smape(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Symmetric Mean Absolute Percentage Error (expressed as a percentage, 0-200)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    denom = np.abs(yt) + np.abs(yp)
    safe = denom > eps
    if not np.any(safe):
        return 0.0
    return float(np.mean(2.0 * np.abs(yt[safe] - yp[safe]) / denom[safe]) * 100.0)


def wape(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Weighted Absolute Percentage Error (sum(|y - y_hat|) / sum(|y|) * 100)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    denom = float(np.sum(np.abs(yt)))
    if denom <= eps:
        return 0.0
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0)


def compute_metrics(
    model_name: str,
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    weight: float | None = None,
) -> ModelMetrics:
    """Compute the full ERP forecasting metric suite for a model."""
    return ModelMetrics(
        model_name=model_name,
        mae=round(mae(y_true, y_pred), 4),
        rmse=round(rmse(y_true, y_pred), 4),
        mape=round(mape(y_true, y_pred), 2),
        smape=round(smape(y_true, y_pred), 2),
        wape=round(wape(y_true, y_pred), 2),
        weight=round(weight, 4) if weight is not None else None,
    )


class WalkForwardBacktester:
    """Expanding-window walk-forward time-series backtester.

    Evaluates each base forecaster alongside ``InverseErrorWeightedEnsemble`` on
    identical out-of-sample forecast horizons without data leakage.
    """

    def __init__(
        self,
        horizon: int = 14,
        n_splits: int = 3,
        step_size: int | None = None,
        seasonal_period: int = 7,
        ensemble_metric: Literal["mae", "rmse", "wape"] = "mae",
        ensemble_power: float = 1.0,
        forecasters: Sequence[BaseForecaster] | None = None,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        self.horizon = horizon
        self.n_splits = n_splits
        self.step_size = step_size or horizon
        self.seasonal_period = seasonal_period
        self.ensemble_metric = ensemble_metric
        self.ensemble_power = ensemble_power
        self._custom_forecasters = list(forecasters) if forecasters is not None else None

    def _default_base_forecasters(self, seasonal_period: int) -> list[BaseForecaster]:
        if self._custom_forecasters is not None:
            return [_clone_forecaster(f) for f in self._custom_forecasters]
        return [
            SeasonalNaiveForecaster(seasonal_period=seasonal_period),
            HoltWintersForecaster(seasonal_period=seasonal_period),
            LagFeatureGBDTForecaster(seasonal_period=seasonal_period),
            LagFeatureRidgeForecaster(seasonal_period=seasonal_period),
        ]

    def _build_folds(self, n: int, seasonal_period: int) -> list[tuple[int, int]]:
        min_train = max(seasonal_period * 3, 21)
        total_eval_span = self.horizon + (self.n_splits - 1) * self.step_size
        if n < min_train + self.horizon:
            raise ValueError(
                f"Series length ({n}) is too short for min_train ({min_train}) + "
                f"horizon ({self.horizon})."
            )

        effective_splits = self.n_splits
        while effective_splits > 1 and n - (
            self.horizon + (effective_splits - 1) * self.step_size
        ) < min_train:
            effective_splits -= 1

        if total_eval_span > n - min_train:
            total_eval_span = self.horizon + (effective_splits - 1) * self.step_size

        first_val_start = n - total_eval_span
        return [
            (
                first_val_start + k * self.step_size,
                first_val_start + k * self.step_size + self.horizon,
            )
            for k in range(effective_splits)
        ]

    def evaluate(self, series: SKUSeries) -> EnsembleComparison:
        """Run walk-forward evaluation on a single ``SKUSeries``."""
        y = np.asarray(series.values, dtype=np.float64)
        period = series.seasonal_period or self.seasonal_period
        base_templates = self._default_base_forecasters(period)
        folds = self._build_folds(y.size, period)

        ensemble_template = InverseErrorWeightedEnsemble(
            forecasters=[_clone_forecaster(f) for f in base_templates],
            seasonal_period=period,
            metric=self.ensemble_metric,
            validation_horizon=min(self.horizon, period),
            n_validation_splits=2,
            power=self.ensemble_power,
        )

        all_actuals: list[np.ndarray] = []
        model_preds: dict[str, list[np.ndarray]] = {f.name: [] for f in base_templates}
        model_preds[ensemble_template.name] = []

        for val_start, val_end in folds:
            y_train = y[:val_start]
            y_val = y[val_start:val_end]
            all_actuals.append(y_val)

            for template in base_templates:
                model = _clone_forecaster(template)
                model.fit(y_train)
                model_preds[template.name].append(np.asarray(model.predict(self.horizon)))

            ens = ensemble_template.clone()
            ens.fit(y_train)
            model_preds[ens.name].append(np.asarray(ens.predict(self.horizon)))

        y_true_all = np.concatenate(all_actuals)

        # Fit ensemble on full series to obtain production weights for reporting
        full_ens = ensemble_template.clone()
        full_ens.fit(y)

        metrics_list: list[ModelMetrics] = []
        for template in base_templates:
            preds_all = np.concatenate(model_preds[template.name])
            metrics_list.append(
                compute_metrics(
                    model_name=template.name,
                    y_true=y_true_all,
                    y_pred=preds_all,
                    weight=full_ens.weights_.get(template.name),
                )
            )

        ens_preds_all = np.concatenate(model_preds[ensemble_template.name])
        ens_metrics = compute_metrics(
            model_name=ensemble_template.name,
            y_true=y_true_all,
            y_pred=ens_preds_all,
            weight=1.0,
        )
        metrics_list.append(ens_metrics)

        best_model = min(metrics_list, key=lambda m: m.mae).model_name
        mean_base_mae = float(np.mean([m.mae for m in metrics_list[:-1]]))
        improvement_pct = (
            ((mean_base_mae - ens_metrics.mae) / mean_base_mae) * 100.0
            if mean_base_mae > 1e-12
            else 0.0
        )

        return EnsembleComparison(
            sku_id=series.sku_id,
            horizon=self.horizon,
            n_splits=len(folds),
            metrics=metrics_list,
            best_model=best_model,
            ensemble_weights={k: round(v, 4) for k, v in full_ens.weights_.items()},
            ensemble_improvement_vs_mean_base_pct=round(improvement_pct, 2),
        )


def format_benchmark_markdown(
    comparisons: EnsembleComparison | Sequence[EnsembleComparison],
) -> str:
    """Format one or more walk-forward backtest comparisons into a Markdown table."""
    if isinstance(comparisons, EnsembleComparison):
        comp = comparisons
        lines = [
            f"### Walk-Forward Backtest — `{comp.sku_id}` "
            f"(horizon={comp.horizon}d, splits={comp.n_splits})",
            "",
            "| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | WAPE (%) | Ensemble Weight |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in comp.metrics:
            weight_str = f"{m.weight:.3f}" if m.weight is not None else "—"
            bold = "**" if m.model_name == comp.best_model else ""
            lines.append(
                f"| {bold}{m.model_name}{bold} | {m.mae:.2f} | {m.rmse:.2f} | "
                f"{m.mape:.2f}% | {m.smape:.2f}% | {m.wape:.2f}% | {weight_str} |"
            )
        lines.append("")
        lines.append(
            f"> Best model by MAE: **{comp.best_model}** | "
            f"Ensemble vs. mean base MAE improvement: "
            f"**{comp.ensemble_improvement_vs_mean_base_pct:+.2f}%**"
        )
        return "\n".join(lines)

    comp_list = list(comparisons)
    if not comp_list:
        return "_No benchmark results to display._"

    # Aggregate mean metrics per model across all SKUs
    model_order = [m.model_name for m in comp_list[0].metrics]
    agg: dict[str, list[ModelMetrics]] = {name: [] for name in model_order}
    for comp in comp_list:
        for m in comp.metrics:
            agg.setdefault(m.model_name, []).append(m)

    lines = [
        f"### Multi-SKU Walk-Forward Benchmark ({len(comp_list)} SKUs, "
        f"horizon={comp_list[0].horizon}d, splits={comp_list[0].n_splits})",
        "",
        "| Model | Avg MAE | Avg RMSE | Avg MAPE (%) | Avg sMAPE (%) | Avg WAPE (%) | Avg Weight |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    avg_maes = {
        name: float(np.mean([m.mae for m in items])) for name, items in agg.items() if items
    }
    best_overall = min(avg_maes, key=avg_maes.__getitem__)

    for name in model_order:
        items = agg[name]
        mean_mae = float(np.mean([m.mae for m in items]))
        mean_rmse = float(np.mean([m.rmse for m in items]))
        mean_mape = float(np.mean([m.mape for m in items]))
        mean_smape = float(np.mean([m.smape for m in items]))
        mean_wape = float(np.mean([m.wape for m in items]))
        weights = [m.weight for m in items if m.weight is not None]
        weight_str = f"{float(np.mean(weights)):.3f}" if weights else "—"
        bold = "**" if name == best_overall else ""
        lines.append(
            f"| {bold}{name}{bold} | {mean_mae:.2f} | {mean_rmse:.2f} | "
            f"{mean_mape:.2f}% | {mean_smape:.2f}% | {mean_wape:.2f}% | {weight_str} |"
        )

    return "\n".join(lines)
