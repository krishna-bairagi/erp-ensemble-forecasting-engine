# ERP Ensemble Forecasting Engine

[![CI](https://github.com/krishna-bairagi/erp-ensemble-forecasting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/erp-ensemble-forecasting-engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular, production-grade **Multi-SKU E-Commerce Ensemble Demand Forecasting, Anomaly Detection, Inventory Risk & RTO Scoring Engine** built for ERP Business Intelligence ML pipelines.

Zero C-compiler dependencies — powered purely by `numpy`, `scipy`, `scikit-learn`, `pydantic` v2, and `fastapi`.

## Architecture

```mermaid
flowchart LR
    A["SKU Demand & Return History<br/>(SKUSeries)"] --> B1["SeasonalNaiveForecaster"]
    A --> B2["HoltWintersForecaster<br/>(Pure-NumPy Additive TES)"]
    A --> B3["LagFeatureGBDTForecaster<br/>(HistGradientBoosting + Cyclical Lags)"]
    A --> B4["LagFeatureRidgeForecaster<br/>(Ridge + Trend + Lags)"]

    B1 & B2 & B3 & B4 --> C["Walk-Forward Holdout Validation"]
    C --> D["InverseErrorWeightedEnsemble<br/>w_i = (1 / (err_i + eps)) / sum(...)"]
    D --> E["Multi-Step Forecast +<br/>Calibrated Prediction Intervals"]

    E --> F["Inventory Risk Engine<br/>(Safety Stock, ROP, Stockout/Overstock, Delisting)"]
    A --> G["SalesAnomalyDetector<br/>(IsolationForest + Rolling Z-Score)"]
    H["E-Commerce Order Stream<br/>(OrderFeatures)"] --> I["RTORiskScorer<br/>(RandomForestClassifier)"]

    E & F & G --> J["FastAPI Service<br/>(/forecast, /inventory-risk, /anomalies, /health)"]
```

## Key Capabilities

- **Diverse Base Forecasters (`erp_forecasting.forecasters`)**:
  - `SeasonalNaiveForecaster` — seasonal baseline with configurable cycle length (e.g., 7-day weekly seasonality).
  - `HoltWintersForecaster` — pure-NumPy additive triple exponential smoothing (level, damped trend, seasonal components) with L-BFGS-B parameter tuning.
  - `LagFeatureGBDTForecaster` — `HistGradientBoostingRegressor` with automated lag features, rolling mean/std windows, momentum deltas, cyclical sin/cos encodings, and recursive multi-step forecasting.
  - `LagFeatureRidgeForecaster` — standardized `Ridge` autoregressive forecaster with lag, calendar, and linear trend extrapolation.
  - `InverseErrorWeightedEnsemble` — evaluates base models on expanding-window validation splits, assigns inverse-error weights (`w_i = (1 / (err_i + eps)^p) / sum(...)`), refits on full history, and outputs prediction intervals combining out-of-sample residual variance with cross-model disagreement.
- **Walk-Forward Backtester (`erp_forecasting.evaluator`)**:
  - Computes exact `MAE`, `RMSE`, `MAPE`, `sMAPE`, and `WAPE` on leak-free expanding folds and formats GitHub-ready Markdown benchmark tables.
- **Inventory Operations & Risk (`erp_forecasting.inventory`)**:
  - `assess_inventory_risk(...)` — computes Safety Stock (`z * sigma * sqrt(lead_time)`), Reorder Point, Order-Up-To Reorder Quantity, calibrated Stockout Risk (`0..1`), Overstock Risk (`0..1`), and Slow-Mover Delisting flags.
  - `SalesAnomalyDetector` — hybrid `IsolationForest` + leave-one-out robust rolling z-score detector for `DEMAND_SPIKE`, `DEMAND_DROP`, and `RETURN_SURGE` events.
  - `RTORiskScorer` — `RandomForestClassifier` pipeline scoring Return-to-Origin (RTO) and cancellation probability from COD status, order value, customer history, and pin-code risk.
- **FastAPI Microservice (`erp_forecasting.api`)**:
  - Typed Pydantic v2 endpoints: `POST /forecast`, `POST /inventory-risk`, `POST /anomalies`, and `GET /health`.

## Walk-Forward Benchmark Results

Measured via `python examples/run_sku_benchmark.py` across 4 multi-regime synthetic e-commerce SKUs (126 days history, 14-day forecast horizon, 3 walk-forward folds):

| Model | Avg MAE | Avg RMSE | Avg MAPE (%) | Avg sMAPE (%) | Avg WAPE (%) | Avg Weight |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeasonalNaive | 4.23 | 5.39 | 4.16% | 4.23% | 4.15% | 0.235 |
| HoltWinters | 3.55 | 4.29 | 3.50% | 3.54% | 3.52% | 0.270 |
| LagFeatureGBDT | 4.46 | 5.49 | 4.43% | 4.50% | 4.44% | 0.221 |
| LagFeatureRidge | 3.95 | 4.92 | 4.33% | 4.42% | 4.24% | 0.273 |
| **InverseErrorEnsemble** | **3.49** | **4.31** | **3.52%** | **3.56%** | **3.52%** | **1.000** |

### Inventory Risk & Anomaly Output Sample

| SKU | Current Stock | Avg Forecast/d | DOI (d) | Stockout Risk | Overstock Risk | ROP | Reorder Qty | Tier | Anomalies |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| SKU-ELEC-101 | 420 | 129.55 | 3.2 | 1.00 | 0.00 | 929 | 2323 | CRITICAL_STOCKOUT | 4 |
| SKU-APP-204 | 1250 | 62.25 | 20.1 | 0.00 | 0.00 | 641 | 0 | HEALTHY | 3 |
| SKU-HOME-309 | 7800 | 69.49 | 112.2 | 0.00 | 1.00 | 500 | 0 | OVERSTOCK | 3 |
| SKU-FMCG-412 | 1450 | 167.54 | 8.7 | 0.00 | 0.00 | 1027 | 0 | HEALTHY | 4 |
| SKU-SLOW-599 | 65 | 0.20 | 318.6 | 0.00 | 1.00 | 3 | 0 | DELIST_CANDIDATE | 6 |

## Quickstart

### Installation

```bash
git clone https://github.com/krishna-bairagi/erp-ensemble-forecasting-engine.git
cd erp-ensemble-forecasting-engine

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### Run the Multi-SKU Benchmark & Test Suite

```bash
.venv/bin/python examples/run_sku_benchmark.py
.venv/bin/pytest -v
.venv/bin/ruff check src tests examples
```

### Python SDK Usage

```python
from erp_forecasting import (
    InverseErrorWeightedEnsemble,
    OrderFeatures,
    RTORiskScorer,
    SKUSeries,
    SalesAnomalyDetector,
    WalkForwardBacktester,
    assess_inventory_risk,
    format_benchmark_markdown,
)

series = SKUSeries(
    sku_id="SKU-ELEC-101",
    values=[72, 78, 81, 86, 94, 102, 88] * 12,
    seasonal_period=7,
)

# 1. Fit inverse-error weighted ensemble and forecast 14 days ahead
ensemble = InverseErrorWeightedEnsemble(seasonal_period=7, metric="mae")
forecast = ensemble.forecast_sku(series, horizon=14, confidence_level=0.95)
print("Weights:", forecast.weights)
print("Predictions:", forecast.predictions[:5])

# 2. Walk-forward backtest report
comparison = WalkForwardBacktester(horizon=14, n_splits=3).evaluate(series)
print(format_benchmark_markdown(comparison))

# 3. Inventory risk & replenishment policy
risk = assess_inventory_risk(
    sku_id=series.sku_id,
    current_stock=420,
    forecasted_daily_demand=forecast.predictions,
    demand_std=8.5,
    lead_time_days=7,
    service_level=0.95,
)
print(risk.risk_tier, risk.reorder_point, risk.recommended_reorder_qty)

# 4. Anomaly detection
anomalies = SalesAnomalyDetector().detect(series)
print("Anomalies found:", anomalies.anomaly_count)

# 5. Return-to-Origin (RTO) risk scoring
rto_scorer = RTORiskScorer().fit_default_synthetic()
order_risk = rto_scorer.score_one(
    OrderFeatures(
        order_id="ORD-9002",
        is_cod=True,
        order_value=4899.0,
        customer_prior_orders=0,
        customer_prior_rto_rate=0.55,
        pincode_rto_rate=0.48,
    )
)
print(order_risk.rto_probability, order_risk.risk_band, order_risk.recommended_action)
```

## FastAPI Service

Launch the API server locally:

```bash
.venv/bin/uvicorn erp_forecasting.api:app --reload --port 8000
```

### Example Requests

```bash
# Health probe
curl http://localhost:8000/health

# Multi-step ensemble forecast
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "series": {
      "sku_id": "SKU-ELEC-101",
      "values": [70, 74, 79, 82, 91, 98, 85, 73, 76, 80, 84, 93, 101, 88, 75, 79, 83, 87, 96, 104, 90, 78, 81, 85, 89, 98, 107, 92],
      "seasonal_period": 7
    },
    "horizon": 7,
    "confidence_level": 0.95
  }'

# Inventory risk assessment
curl -X POST http://localhost:8000/inventory-risk \
  -H "Content-Type: application/json" \
  -d '{
    "sku_id": "SKU-ELEC-101",
    "current_stock": 180,
    "forecasted_daily_demand": [42, 44, 45, 48, 52, 55, 47],
    "demand_std": 6.5,
    "lead_time_days": 7,
    "service_level": 0.95
  }'

# Demand & return anomaly detection
curl -X POST http://localhost:8000/anomalies \
  -H "Content-Type: application/json" \
  -d '{
    "series": {
      "sku_id": "SKU-APP-204",
      "values": [50, 52, 49, 51, 53, 55, 48, 51, 50, 185, 52, 49, 51, 54, 52, 50, 49, 53, 51, 50, 52],
      "seasonal_period": 7
    }
  }'
```

## Repository Structure

```text
erp-ensemble-forecasting-engine/
├── .github/workflows/ci.yml      # GitHub Actions (Python 3.11 & 3.12: ruff + pytest + benchmark)
├── examples/
│   └── run_sku_benchmark.py      # End-to-end synthetic multi-SKU benchmark & risk summary
├── src/erp_forecasting/
│   ├── __init__.py               # Public package exports
│   ├── models.py                 # Pydantic v2 schemas
│   ├── forecasters.py            # BaseForecaster, HoltWinters, GBDT, Ridge, InverseErrorWeightedEnsemble
│   ├── evaluator.py              # Walk-forward backtester & MAE/RMSE/MAPE/sMAPE/WAPE metrics
│   ├── inventory.py              # Inventory risk engine, SalesAnomalyDetector, RTORiskScorer
│   └── api.py                    # FastAPI service (/health, /forecast, /inventory-risk, /anomalies)
├── tests/
│   ├── test_forecasters.py       # Base models, Holt-Winters seasonality, inverse-error math
│   ├── test_evaluator.py         # Metric accuracy, walk-forward folds, Markdown formatting
│   ├── test_inventory.py         # Safety stock/ROP, anomaly detection, RTO RandomForest scoring
│   └── test_api.py               # FastAPI TestClient integration tests
├── LICENSE                       # MIT License
└── pyproject.toml
```

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).
