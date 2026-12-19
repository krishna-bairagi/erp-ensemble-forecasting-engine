"""Unit tests for inventory risk assessment, anomaly detection, and RTO risk scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from erp_forecasting.inventory import (
    RTORiskScorer,
    SalesAnomalyDetector,
    assess_inventory_risk,
)
from erp_forecasting.models import OrderFeatures, SKUSeries


def test_inventory_safety_stock_and_reorder_point_formula() -> None:
    lead_time = 9
    demand_std = 6.0
    service_level = 0.95
    daily_demand = [20.0] * 14

    result = assess_inventory_risk(
        sku_id="SKU-INV-01",
        current_stock=150.0,
        forecasted_daily_demand=daily_demand,
        demand_std=demand_std,
        lead_time_days=lead_time,
        service_level=service_level,
        review_period_days=14,
    )

    expected_ss = norm.ppf(service_level) * demand_std * math.sqrt(lead_time)
    expected_rop = 20.0 * lead_time + expected_ss
    assert pytest.approx(result.safety_stock, abs=0.05) == expected_ss
    assert pytest.approx(result.reorder_point, abs=0.05) == expected_rop
    assert result.stockout_risk_score > 0.5
    assert result.risk_tier == "CRITICAL_STOCKOUT"
    assert result.recommended_reorder_qty > 0.0
    assert result.delisting_candidate is False


def test_inventory_overstock_and_healthy_states() -> None:
    healthy = assess_inventory_risk(
        sku_id="SKU-HEALTHY",
        current_stock=500.0,
        forecasted_daily_demand=[20.0] * 14,
        demand_std=3.0,
        lead_time_days=7,
    )
    assert healthy.risk_tier == "HEALTHY"
    assert healthy.stockout_risk_score < 0.05
    assert healthy.recommended_reorder_qty == 0.0

    overstock = assess_inventory_risk(
        sku_id="SKU-OVER",
        current_stock=3500.0,
        forecasted_daily_demand=[20.0] * 14,
        demand_std=3.0,
        lead_time_days=7,
        holding_days_threshold=90,
    )
    assert overstock.risk_tier == "OVERSTOCK"
    assert overstock.overstock_risk_score >= 0.95
    assert overstock.recommended_reorder_qty == 0.0


def test_inventory_delisting_candidate_flag() -> None:
    assessment = assess_inventory_risk(
        sku_id="SKU-DEAD",
        current_stock=80.0,
        forecasted_daily_demand=[0.2] * 14,
        demand_std=0.1,
        lead_time_days=7,
        holding_days_threshold=90,
        min_daily_velocity_for_listing=0.5,
    )
    assert assessment.delisting_candidate is True
    assert assessment.risk_tier == "DELIST_CANDIDATE"
    assert assessment.recommended_reorder_qty == 0.0


def test_sales_anomaly_detector_flags_spike_drop_and_return_surge() -> None:
    rng = np.random.default_rng(77)
    n = 70
    values = 100.0 + rng.normal(0.0, 3.0, n)
    returns = np.maximum(0.0, values * rng.uniform(0.04, 0.06, n))

    # Inject clear anomalies
    values[20] = 220.0  # Demand spike
    values[40] = 15.0  # Demand drop
    returns[55] = values[55] * 0.55  # Return-rate surge

    series = SKUSeries(
        sku_id="SKU-ANOM-01",
        values=values.tolist(),
        returns=returns.tolist(),
        seasonal_period=7,
    )
    detector = SalesAnomalyDetector(window=14, z_threshold=2.75, contamination=0.05)
    report = detector.detect(series)

    by_index = {pt.index: pt for pt in report.anomalies}
    assert 20 in by_index and by_index[20].anomaly_type == "DEMAND_SPIKE"
    assert 40 in by_index and by_index[40].anomaly_type == "DEMAND_DROP"
    assert 55 in by_index and by_index[55].anomaly_type == "RETURN_SURGE"
    assert report.anomaly_count == len(report.anomalies)
    assert 0.0 < report.anomaly_rate < 0.25


def test_rto_risk_scorer_ranks_high_risk_cod_above_loyal_prepaid() -> None:
    scorer = RTORiskScorer(n_estimators=100, random_state=42).fit_default_synthetic(
        n_samples=800, seed=42
    )
    safe_order = OrderFeatures(
        order_id="ORD-SAFE",
        is_cod=False,
        order_value=900.0,
        customer_prior_orders=8,
        customer_prior_rto_rate=0.0,
        pincode_rto_rate=0.05,
        item_count=1,
        discount_pct=5.0,
    )
    risky_order = OrderFeatures(
        order_id="ORD-RISKY",
        is_cod=True,
        order_value=6500.0,
        customer_prior_orders=0,
        customer_prior_rto_rate=0.70,
        pincode_rto_rate=0.60,
        item_count=2,
        discount_pct=45.0,
    )

    safe_res, risky_res = scorer.score([safe_order, risky_order])
    assert safe_res.rto_probability < 0.30
    assert safe_res.risk_band == "LOW"
    assert safe_res.recommended_action == "AUTO_APPROVE"

    assert risky_res.rto_probability > 0.60
    assert risky_res.risk_band == "HIGH"
    assert risky_res.recommended_action == "REQUIRE_PREPAID_OR_MANUAL_REVIEW"
    assert risky_res.rto_probability > safe_res.rto_probability + 0.40


def test_rto_risk_scorer_requires_fit_before_scoring() -> None:
    scorer = RTORiskScorer()
    order = OrderFeatures(order_id="ORD-1", is_cod=True, order_value=1200.0)
    with pytest.raises(RuntimeError):
        scorer.score_one(order)
