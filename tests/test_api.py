"""Integration tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from erp_forecasting.api import app

client = TestClient(app)


def _sample_values(n: int = 56) -> list[float]:
    weekly = np.array([-6.0, -3.0, -1.0, 1.0, 4.0, 7.0, -2.0])
    return [round(float(50.0 + 0.2 * i + weekly[i % 7]), 2) for i in range(n)]


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "erp-ensemble-forecasting-engine"


def test_forecast_endpoint_returns_predictions_and_intervals() -> None:
    payload = {
        "series": {
            "sku_id": "SKU-API-01",
            "values": _sample_values(56),
            "seasonal_period": 7,
        },
        "horizon": 10,
        "confidence_level": 0.95,
        "metric": "mae",
    }
    resp = client.post("/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["sku_id"] == "SKU-API-01"
    assert body["horizon"] == 10
    assert len(body["predictions"]) == 10
    assert len(body["lower_bounds"]) == 10
    assert len(body["upper_bounds"]) == 10
    assert sum(body["weights"].values()) > 0.99


def test_inventory_risk_endpoint() -> None:
    payload = {
        "sku_id": "SKU-API-INV",
        "current_stock": 120.0,
        "forecasted_daily_demand": [25.0] * 14,
        "demand_std": 5.0,
        "lead_time_days": 7,
        "service_level": 0.95,
    }
    resp = client.post("/inventory-risk", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["sku_id"] == "SKU-API-INV"
    assert body["risk_tier"] == "CRITICAL_STOCKOUT"
    assert body["recommended_reorder_qty"] > 0.0


def test_anomalies_endpoint_detects_injected_spike() -> None:
    vals = _sample_values(56)
    vals[30] = 260.0
    payload = {
        "series": {
            "sku_id": "SKU-API-ANOM",
            "values": vals,
            "seasonal_period": 7,
        },
        "window": 14,
        "z_threshold": 2.75,
        "contamination": 0.05,
    }
    resp = client.post("/anomalies", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["sku_id"] == "SKU-API-ANOM"
    indices = {pt["index"] for pt in body["anomalies"]}
    assert 30 in indices


def test_forecast_endpoint_validates_bad_payload() -> None:
    payload = {
        "series": {
            "sku_id": "SKU-BAD",
            "values": [10.0, 20.0],  # Below min_length=7
        },
        "horizon": 7,
    }
    resp = client.post("/forecast", json=payload)
    assert resp.status_code == 422
