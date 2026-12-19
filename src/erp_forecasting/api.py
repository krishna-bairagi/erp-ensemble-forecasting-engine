"""FastAPI microservice exposing forecasting, inventory risk, and anomaly endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from erp_forecasting.forecasters import InverseErrorWeightedEnsemble
from erp_forecasting.inventory import SalesAnomalyDetector, assess_inventory_risk
from erp_forecasting.models import (
    AnomalyReport,
    ForecastResult,
    InventoryRiskAssessment,
    InventoryRiskRequest,
    SKUSeries,
)

app = FastAPI(
    title="ERP Ensemble Forecasting Engine",
    version="0.1.0",
    description=(
        "Multi-SKU e-commerce ensemble demand forecasting, IsolationForest anomaly detection, "
        "and operations inventory risk service."
    ),
)


class ForecastRequest(BaseModel):
    """Request payload for multi-step SKU demand forecasting."""

    series: SKUSeries
    horizon: int = Field(default=14, ge=1, le=180)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.999)
    metric: Literal["mae", "rmse", "wape"] = Field(default="mae")


class AnomalyRequest(BaseModel):
    """Request payload for demand and return-rate anomaly detection."""

    series: SKUSeries
    window: int = Field(default=14, ge=3, le=90)
    z_threshold: float = Field(default=2.75, gt=1.0, le=10.0)
    contamination: float = Field(default=0.05, gt=0.001, le=0.5)


class HealthResponse(BaseModel):
    """Service liveness probe response."""

    status: Literal["ok"]
    service: str
    version: str


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Return service health metadata."""
    return HealthResponse(
        status="ok",
        service="erp-ensemble-forecasting-engine",
        version="0.1.0",
    )


@app.post("/forecast", response_model=ForecastResult, tags=["Forecasting"])
def create_forecast(payload: ForecastRequest) -> ForecastResult:
    """Fit the inverse-error weighted ensemble on a SKU history and forecast ``horizon`` days."""
    try:
        ensemble = InverseErrorWeightedEnsemble(
            seasonal_period=payload.series.seasonal_period,
            metric=payload.metric,
        )
        return ensemble.forecast_sku(
            series=payload.series,
            horizon=payload.horizon,
            confidence_level=payload.confidence_level,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/inventory-risk", response_model=InventoryRiskAssessment, tags=["Inventory"])
def evaluate_inventory_risk(payload: InventoryRiskRequest) -> InventoryRiskAssessment:
    """Compute safety stock, reorder point, stockout/overstock risk, and delisting signal."""
    try:
        return assess_inventory_risk(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/anomalies", response_model=AnomalyReport, tags=["Anomaly Detection"])
def detect_anomalies(payload: AnomalyRequest) -> AnomalyReport:
    """Run hybrid IsolationForest + rolling z-score anomaly detection on a SKU series."""
    try:
        detector = SalesAnomalyDetector(
            window=payload.window,
            z_threshold=payload.z_threshold,
            contamination=payload.contamination,
        )
        return detector.detect(payload.series)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
