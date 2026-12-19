"""Pydantic v2 data contracts for ERP forecasting, inventory risk, and anomaly analytics."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class SKUSeries(BaseModel):
    """Historical demand series for a single e-commerce SKU."""

    sku_id: str = Field(..., min_length=1, description="Unique SKU identifier")
    values: list[float] = Field(
        ..., min_length=7, description="Historical daily demand / unit sales observations"
    )
    dates: list[str] | None = Field(
        default=None, description="Optional ISO-8601 date strings (YYYY-MM-DD) aligned with values"
    )
    seasonal_period: int = Field(
        default=7, ge=2, le=365, description="Primary seasonality period (e.g., 7 for weekly)"
    )
    returns: list[float] | None = Field(
        default=None, description="Optional daily return unit counts aligned with values"
    )
    promotions: list[int] | None = Field(
        default=None, description="Optional binary promotion indicators (0/1) aligned with values"
    )

    @field_validator("values")
    @classmethod
    def _validate_values_finite(cls, v: list[float]) -> list[float]:
        for idx, val in enumerate(v):
            if not math.isfinite(val):
                raise ValueError(f"values[{idx}] must be finite, got {val!r}")
        return v

    @model_validator(mode="after")
    def _validate_aligned_lengths(self) -> SKUSeries:
        n = len(self.values)
        if self.dates is not None and len(self.dates) != n:
            raise ValueError(f"dates length ({len(self.dates)}) must match values length ({n})")
        if self.returns is not None:
            if len(self.returns) != n:
                raise ValueError(
                    f"returns length ({len(self.returns)}) must match values length ({n})"
                )
            for idx, val in enumerate(self.returns):
                if not math.isfinite(val) or val < 0:
                    raise ValueError(f"returns[{idx}] must be finite and >= 0, got {val!r}")
        if self.promotions is not None and len(self.promotions) != n:
            raise ValueError(
                f"promotions length ({len(self.promotions)}) must match values length ({n})"
            )
        return self


class ForecastResult(BaseModel):
    """Multi-step demand forecast with optional prediction intervals and ensemble weights."""

    sku_id: str
    model_name: str
    horizon: int = Field(..., ge=1)
    predictions: list[float]
    lower_bounds: list[float] | None = None
    upper_bounds: list[float] | None = None
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    weights: dict[str, float] | None = None
    forecast_dates: list[str] | None = None


class ModelMetrics(BaseModel):
    """Accuracy metrics for a single forecasting model on walk-forward evaluation."""

    model_name: str
    mae: float = Field(..., ge=0.0)
    rmse: float = Field(..., ge=0.0)
    mape: float = Field(..., ge=0.0, description="Mean Absolute Percentage Error (%)")
    smape: float = Field(..., ge=0.0, description="Symmetric Mean Absolute Percentage Error (%)")
    wape: float = Field(..., ge=0.0, description="Weighted Absolute Percentage Error (%)")
    weight: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Assigned inverse-error ensemble weight"
    )


class EnsembleComparison(BaseModel):
    """Walk-forward backtest comparison across individual forecasters and the ensemble."""

    sku_id: str
    horizon: int = Field(..., ge=1)
    n_splits: int = Field(..., ge=1)
    metrics: list[ModelMetrics]
    best_model: str
    ensemble_weights: dict[str, float]
    ensemble_improvement_vs_mean_base_pct: float


class InventoryRiskRequest(BaseModel):
    """Input payload for hybrid ML + operations inventory risk assessment."""

    sku_id: str = Field(..., min_length=1)
    current_stock: float = Field(..., ge=0.0)
    forecasted_daily_demand: list[float] = Field(..., min_length=1)
    demand_std: float = Field(..., ge=0.0)
    lead_time_days: int = Field(default=7, ge=1)
    service_level: float = Field(default=0.95, gt=0.5, lt=0.9999)
    review_period_days: int = Field(default=14, ge=1)
    holding_days_threshold: int = Field(default=90, ge=1)
    min_daily_velocity_for_listing: float = Field(default=0.5, ge=0.0)
    unit_cost: float | None = Field(default=None, ge=0.0)

    @field_validator("forecasted_daily_demand")
    @classmethod
    def _validate_non_negative_demand(cls, v: list[float]) -> list[float]:
        for idx, val in enumerate(v):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"forecasted_daily_demand[{idx}] must be finite and >= 0, got {val!r}"
                )
        return v


class InventoryRiskAssessment(BaseModel):
    """Actionable inventory risk metrics, reorder policy, and delisting signal."""

    sku_id: str
    current_stock: float = Field(..., ge=0.0)
    avg_daily_demand: float = Field(..., ge=0.0)
    days_of_inventory: float = Field(..., ge=0.0)
    stockout_risk_score: float = Field(..., ge=0.0, le=1.0)
    overstock_risk_score: float = Field(..., ge=0.0, le=1.0)
    safety_stock: float = Field(..., ge=0.0)
    reorder_point: float = Field(..., ge=0.0)
    recommended_reorder_qty: float = Field(..., ge=0.0)
    delisting_candidate: bool
    risk_tier: Literal[
        "CRITICAL_STOCKOUT", "REORDER_SOON", "HEALTHY", "OVERSTOCK", "DELIST_CANDIDATE"
    ]
    rationale: str


class AnomalyPoint(BaseModel):
    """Single detected demand or return-rate anomaly."""

    index: int = Field(..., ge=0)
    date: str | None = None
    value: float
    z_score: float
    anomaly_score: float
    anomaly_type: Literal["DEMAND_SPIKE", "DEMAND_DROP", "RETURN_SURGE", "MULTIVARIATE_OUTLIER"]


class AnomalyReport(BaseModel):
    """Summary of detected anomalies across a SKU time series."""

    sku_id: str
    total_observations: int = Field(..., ge=0)
    anomaly_count: int = Field(..., ge=0)
    anomaly_rate: float = Field(..., ge=0.0, le=1.0)
    anomalies: list[AnomalyPoint]


class OrderFeatures(BaseModel):
    """E-commerce order attributes used for Return-to-Origin (RTO) risk scoring."""

    order_id: str = Field(..., min_length=1)
    is_cod: bool = Field(..., description="True for Cash-on-Delivery orders, False for prepaid")
    order_value: float = Field(..., gt=0.0, description="Gross order value in currency units")
    customer_prior_orders: int = Field(default=0, ge=0)
    customer_prior_rto_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    pincode_rto_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    item_count: int = Field(default=1, ge=1)
    discount_pct: float = Field(default=0.0, ge=0.0, le=100.0)


class RTORiskResult(BaseModel):
    """Predicted Return-to-Origin probability and fulfillment recommendation."""

    order_id: str
    rto_probability: float = Field(..., ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: Literal[
        "AUTO_APPROVE",
        "WHATSAPP_OR_IVR_CONFIRMATION",
        "REQUIRE_PREPAID_OR_MANUAL_REVIEW",
    ]
