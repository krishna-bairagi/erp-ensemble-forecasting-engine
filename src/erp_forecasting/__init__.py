"""ERP Ensemble Forecasting Engine.

Multi-SKU e-commerce ensemble demand forecasting, walk-forward backtesting,
anomaly detection, inventory risk analytics, and RTO risk scoring.
"""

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
from erp_forecasting.forecasters import (
    BaseForecaster,
    HoltWintersForecaster,
    InverseErrorWeightedEnsemble,
    LagFeatureGBDTForecaster,
    LagFeatureRidgeForecaster,
    SeasonalNaiveForecaster,
)
from erp_forecasting.inventory import (
    RTORiskScorer,
    SalesAnomalyDetector,
    assess_inventory_risk,
)
from erp_forecasting.models import (
    AnomalyPoint,
    AnomalyReport,
    EnsembleComparison,
    ForecastResult,
    InventoryRiskAssessment,
    InventoryRiskRequest,
    ModelMetrics,
    OrderFeatures,
    RTORiskResult,
    SKUSeries,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnomalyPoint",
    "AnomalyReport",
    "BaseForecaster",
    "EnsembleComparison",
    "ForecastResult",
    "HoltWintersForecaster",
    "InventoryRiskAssessment",
    "InventoryRiskRequest",
    "InverseErrorWeightedEnsemble",
    "LagFeatureGBDTForecaster",
    "LagFeatureRidgeForecaster",
    "ModelMetrics",
    "OrderFeatures",
    "RTORiskResult",
    "RTORiskScorer",
    "SKUSeries",
    "SalesAnomalyDetector",
    "SeasonalNaiveForecaster",
    "WalkForwardBacktester",
    "assess_inventory_risk",
    "compute_metrics",
    "format_benchmark_markdown",
    "mae",
    "mape",
    "rmse",
    "smape",
    "wape",
]
