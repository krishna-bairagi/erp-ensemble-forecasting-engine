"""Inventory risk analytics, IsolationForest anomaly detection, and RTO risk scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from erp_forecasting.models import (
    AnomalyPoint,
    AnomalyReport,
    InventoryRiskAssessment,
    InventoryRiskRequest,
    OrderFeatures,
    RTORiskResult,
    SKUSeries,
)


def assess_inventory_risk(
    sku_id: str | InventoryRiskRequest,
    current_stock: float | None = None,
    forecasted_daily_demand: Sequence[float] | None = None,
    demand_std: float | None = None,
    lead_time_days: int = 7,
    service_level: float = 0.95,
    review_period_days: int = 14,
    holding_days_threshold: int = 90,
    min_daily_velocity_for_listing: float = 0.5,
) -> InventoryRiskAssessment:
    """Compute safety stock, reorder policy, stockout/overstock risk, and delisting signal.

    Accepts either an ``InventoryRiskRequest`` object or explicit keyword arguments.
    """
    if isinstance(sku_id, InventoryRiskRequest):
        req = sku_id
    else:
        if current_stock is None or forecasted_daily_demand is None or demand_std is None:
            raise ValueError(
                "current_stock, forecasted_daily_demand, and demand_std are required."
            )
        req = InventoryRiskRequest(
            sku_id=sku_id,
            current_stock=current_stock,
            forecasted_daily_demand=list(forecasted_daily_demand),
            demand_std=demand_std,
            lead_time_days=lead_time_days,
            service_level=service_level,
            review_period_days=review_period_days,
            holding_days_threshold=holding_days_threshold,
            min_daily_velocity_for_listing=min_daily_velocity_for_listing,
        )

    avg_daily_demand = float(np.mean(req.forecasted_daily_demand))
    z_score = float(norm.ppf(req.service_level))
    lead_time_std = req.demand_std * math.sqrt(req.lead_time_days)
    safety_stock = z_score * lead_time_std
    lead_time_demand = avg_daily_demand * req.lead_time_days
    reorder_point = lead_time_demand + safety_stock

    if avg_daily_demand > 1e-9:
        days_of_inventory = req.current_stock / avg_daily_demand
    else:
        days_of_inventory = float(req.holding_days_threshold * 4) if req.current_stock > 0 else 0.0

    # Calibrated stockout probability over lead time: P(Demand_LT > Current_Stock)
    if lead_time_demand <= 1e-9 and lead_time_std <= 1e-9:
        stockout_risk = 0.0
    elif lead_time_std > 1e-9:
        z_buffer = (req.current_stock - lead_time_demand) / lead_time_std
        stockout_risk = float(np.clip(1.0 - norm.cdf(z_buffer), 0.0, 1.0))
    else:
        stockout_risk = 1.0 if req.current_stock < lead_time_demand else 0.0

    # Smooth overstock score in [0, 1] relative to holding threshold
    healthy_cover_days = max(req.lead_time_days + req.review_period_days, 21)
    if days_of_inventory <= healthy_cover_days:
        overstock_risk = 0.0
    else:
        span = max(float(req.holding_days_threshold - healthy_cover_days), 1.0)
        raw_over = (days_of_inventory - healthy_cover_days) / span
        overstock_risk = float(np.clip(raw_over, 0.0, 1.0))

    # Delisting candidate: slow-moving SKU tying up excessive holding days or near-zero demand
    delisting_candidate = bool(
        avg_daily_demand < req.min_daily_velocity_for_listing
        and (
            days_of_inventory >= req.holding_days_threshold
            or avg_daily_demand < 0.25 * req.min_daily_velocity_for_listing
        )
    )

    # Order-up-to target stock = ROP + demand over review period
    target_stock = reorder_point + avg_daily_demand * req.review_period_days
    if delisting_candidate or req.current_stock > reorder_point:
        recommended_reorder_qty = 0.0
    else:
        recommended_reorder_qty = max(0.0, target_stock - req.current_stock)

    risk_tier: Literal[
        "CRITICAL_STOCKOUT", "REORDER_SOON", "HEALTHY", "OVERSTOCK", "DELIST_CANDIDATE"
    ]
    if delisting_candidate:
        risk_tier = "DELIST_CANDIDATE"
        rationale = (
            f"Slow velocity ({avg_daily_demand:.2f} units/day) with "
            f"{days_of_inventory:.1f} days of cover; halt replenishment and evaluate delisting."
        )
    elif stockout_risk >= 0.50:
        risk_tier = "CRITICAL_STOCKOUT"
        rationale = (
            f"Stock ({req.current_stock:.0f}) is below lead-time demand ({lead_time_demand:.1f}); "
            f"expedite reorder of {recommended_reorder_qty:.0f} units immediately."
        )
    elif req.current_stock <= reorder_point:
        risk_tier = "REORDER_SOON"
        rationale = (
            f"Stock ({req.current_stock:.0f}) crossed reorder point ({reorder_point:.1f}); "
            f"place PO for {recommended_reorder_qty:.0f} units to protect "
            f"{req.service_level * 100:.0f}% service level."
        )
    elif overstock_risk >= 0.65:
        risk_tier = "OVERSTOCK"
        rationale = (
            f"Excess inventory ({days_of_inventory:.1f} days of cover vs "
            f"{req.holding_days_threshold}d threshold); pause purchasing or run promotion."
        )
    else:
        risk_tier = "HEALTHY"
        rationale = (
            f"Inventory healthy at {days_of_inventory:.1f} days of cover "
            f"(ROP={reorder_point:.1f}, Safety Stock={safety_stock:.1f})."
        )

    return InventoryRiskAssessment(
        sku_id=req.sku_id,
        current_stock=round(req.current_stock, 2),
        avg_daily_demand=round(avg_daily_demand, 4),
        days_of_inventory=round(days_of_inventory, 2),
        stockout_risk_score=round(stockout_risk, 4),
        overstock_risk_score=round(overstock_risk, 4),
        safety_stock=round(safety_stock, 2),
        reorder_point=round(reorder_point, 2),
        recommended_reorder_qty=round(recommended_reorder_qty, 2),
        delisting_candidate=delisting_candidate,
        risk_tier=risk_tier,
        rationale=rationale,
    )


class SalesAnomalyDetector:
    """Hybrid IsolationForest + rolling z-score demand and return-rate anomaly detector."""

    def __init__(
        self,
        window: int = 14,
        z_threshold: float = 2.75,
        return_z_threshold: float = 2.5,
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        if window < 3:
            raise ValueError(f"window must be >= 3, got {window}")
        if not (0.0 < contamination <= 0.5):
            raise ValueError(f"contamination must be in (0, 0.5], got {contamination}")
        self.window = window
        self.z_threshold = z_threshold
        self.return_z_threshold = return_z_threshold
        self.contamination = contamination
        self.random_state = random_state

    @staticmethod
    def _robust_rolling_zscores(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute leave-one-out local rolling z-scores robust to isolated spikes."""
        n = arr.size
        z_scores = np.zeros(n, dtype=np.float64)
        deviations = np.zeros(n, dtype=np.float64)
        half = window // 2

        global_med = float(np.median(arr))
        global_mad = float(np.median(np.abs(arr - global_med))) * 1.4826
        global_std = float(np.std(arr))
        fallback_scale = max(global_mad, global_std, 1e-6)

        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            neighbors = np.concatenate((arr[lo:i], arr[i + 1 : hi]))
            if neighbors.size < 3:
                loc = global_med
                scale = fallback_scale
            else:
                loc = float(np.median(neighbors))
                mad_scale = float(np.median(np.abs(neighbors - loc))) * 1.4826
                std_scale = float(np.std(neighbors))
                scale = max(mad_scale, 0.5 * std_scale, 0.1 * fallback_scale, 1e-6)
            deviations[i] = arr[i] - loc
            z_scores[i] = deviations[i] / scale

        return z_scores, deviations

    def detect(self, series: SKUSeries) -> AnomalyReport:
        """Detect demand spikes, sudden drops, and return-rate surges on a SKU series."""
        y = np.asarray(series.values, dtype=np.float64)
        n = y.size
        w = min(self.window, max(3, n // 2))

        demand_z, demand_dev = self._robust_rolling_zscores(y, w)
        day_diff = np.diff(y, prepend=y[0])

        feature_cols = [y, demand_dev, day_diff]
        return_z = np.zeros(n, dtype=np.float64)
        has_returns = series.returns is not None
        if series.returns is not None:
            ret = np.asarray(series.returns, dtype=np.float64)
            return_rate = ret / np.maximum(y, 1.0)
            return_z, _ = self._robust_rolling_zscores(return_rate, w)
            feature_cols.append(return_rate)

        features = np.column_stack(feature_cols)
        iso = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        iso_preds = iso.fit_predict(features)
        # Convert decision_function so higher score = more anomalous
        iso_anomaly_scores = -iso.decision_function(features)

        anomalies: list[AnomalyPoint] = []
        for idx in range(n):
            z_val = float(demand_z[idx])
            ret_z_val = float(return_z[idx]) if has_returns else 0.0
            is_iso_outlier = int(iso_preds[idx]) == -1

            is_return_surge = has_returns and ret_z_val >= self.return_z_threshold
            is_demand_z_outlier = abs(z_val) >= self.z_threshold
            is_confirmed_iso = is_iso_outlier and (
                abs(z_val) >= 1.8 or (has_returns and ret_z_val >= 1.8)
            )

            if not (is_return_surge or is_demand_z_outlier or is_confirmed_iso):
                continue

            anomaly_type: Literal[
                "DEMAND_SPIKE", "DEMAND_DROP", "RETURN_SURGE", "MULTIVARIATE_OUTLIER"
            ]
            if is_return_surge and abs(z_val) < self.z_threshold:
                anomaly_type = "RETURN_SURGE"
                reported_z = ret_z_val
            elif z_val >= self.z_threshold or (is_confirmed_iso and z_val >= 1.8):
                anomaly_type = "DEMAND_SPIKE"
                reported_z = z_val
            elif z_val <= -self.z_threshold or (is_confirmed_iso and z_val <= -1.8):
                anomaly_type = "DEMAND_DROP"
                reported_z = z_val
            else:
                anomaly_type = "MULTIVARIATE_OUTLIER"
                reported_z = z_val

            anomalies.append(
                AnomalyPoint(
                    index=idx,
                    date=series.dates[idx] if series.dates else None,
                    value=round(float(y[idx]), 4),
                    z_score=round(reported_z, 3),
                    anomaly_score=round(float(iso_anomaly_scores[idx]), 4),
                    anomaly_type=anomaly_type,
                )
            )

        return AnomalyReport(
            sku_id=series.sku_id,
            total_observations=n,
            anomaly_count=len(anomalies),
            anomaly_rate=round(len(anomalies) / max(n, 1), 4),
            anomalies=anomalies,
        )


class RTORiskScorer:
    """RandomForestClassifier-backed Return-to-Origin (RTO) & cancellation risk scorer."""

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 6,
        random_state: int = 42,
        medium_threshold: float = 0.30,
        high_threshold: float = 0.60,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold
        self._model: RandomForestClassifier | None = None

    @staticmethod
    def _featurize(orders: Sequence[OrderFeatures]) -> np.ndarray:
        rows = [
            [
                1.0 if o.is_cod else 0.0,
                math.log1p(o.order_value),
                float(o.customer_prior_orders),
                o.customer_prior_rto_rate,
                o.pincode_rto_rate,
                float(o.item_count),
                o.discount_pct / 100.0,
            ]
            for o in orders
        ]
        return np.asarray(rows, dtype=np.float64)

    def fit(self, orders: Sequence[OrderFeatures], labels: Sequence[int]) -> Self:
        """Fit the RandomForestClassifier on historical labeled orders (1 = RTO, 0 = Delivered)."""
        if len(orders) != len(labels) or len(orders) < 10:
            raise ValueError("orders and labels must have equal length >= 10.")
        x_mat = self._featurize(orders)
        y_vec = np.asarray(labels, dtype=np.int64)
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=self.random_state,
        )
        clf.fit(x_mat, y_vec)
        self._model = clf
        return self

    def fit_default_synthetic(self, n_samples: int = 800, seed: int = 42) -> Self:
        """Train on a realistic synthetic e-commerce RTO dataset for quickstart/benchmarking."""
        rng = np.random.default_rng(seed)
        orders: list[OrderFeatures] = []
        labels: list[int] = []

        for idx in range(n_samples):
            is_cod = bool(rng.random() < 0.55)
            order_value = float(np.exp(rng.normal(7.2, 0.8)))  # ~INR 500 - 8000 range
            prior_orders = int(rng.poisson(3.0))
            prior_rto = float(np.clip(rng.beta(1.5, 6.0), 0.0, 1.0)) if prior_orders > 0 else 0.2
            pincode_rto = float(np.clip(rng.beta(2.0, 8.0), 0.02, 0.85))
            item_count = int(rng.integers(1, 6))
            discount_pct = float(np.clip(rng.normal(15.0, 12.0), 0.0, 70.0))

            # True data-generating log-odds for RTO risk
            logit = (
                -3.1
                + (1.8 if is_cod else -0.6)
                + 0.25 * max(0.0, math.log1p(order_value) - 7.0)
                - 0.22 * min(prior_orders, 10)
                + 2.8 * prior_rto
                + 2.6 * pincode_rto
                + 0.015 * discount_pct
            )
            prob = 1.0 / (1.0 + math.exp(-logit))
            label = int(rng.random() < prob)

            orders.append(
                OrderFeatures(
                    order_id=f"SYN-{idx:05d}",
                    is_cod=is_cod,
                    order_value=round(order_value, 2),
                    customer_prior_orders=prior_orders,
                    customer_prior_rto_rate=round(prior_rto, 4),
                    pincode_rto_rate=round(pincode_rto, 4),
                    item_count=item_count,
                    discount_pct=round(discount_pct, 2),
                )
            )
            labels.append(label)

        return self.fit(orders, labels)

    def score(self, orders: Sequence[OrderFeatures]) -> list[RTORiskResult]:
        """Predict RTO probabilities and fulfillment actions for a batch of orders."""
        if self._model is None:
            raise RuntimeError(
                "RTORiskScorer must be fitted via fit() or fit_default_synthetic() before scoring."
            )
        if not orders:
            return []

        x_mat = self._featurize(orders)
        proba = self._model.predict_proba(x_mat)
        class_list = list(self._model.classes_)
        rto_col = class_list.index(1) if 1 in class_list else -1

        results: list[RTORiskResult] = []
        for order, row_prob in zip(orders, proba, strict=True):
            p = float(row_prob[rto_col]) if rto_col >= 0 else 0.0
            band: Literal["LOW", "MEDIUM", "HIGH"]
            action: Literal[
                "AUTO_APPROVE",
                "WHATSAPP_OR_IVR_CONFIRMATION",
                "REQUIRE_PREPAID_OR_MANUAL_REVIEW",
            ]
            if p >= self.high_threshold:
                band = "HIGH"
                action = "REQUIRE_PREPAID_OR_MANUAL_REVIEW"
            elif p >= self.medium_threshold:
                band = "MEDIUM"
                action = "WHATSAPP_OR_IVR_CONFIRMATION"
            else:
                band = "LOW"
                action = "AUTO_APPROVE"

            results.append(
                RTORiskResult(
                    order_id=order.order_id,
                    rto_probability=round(p, 4),
                    risk_band=band,
                    recommended_action=action,
                )
            )
        return results

    def score_one(self, order: OrderFeatures) -> RTORiskResult:
        """Score a single e-commerce order."""
        return self.score([order])[0]
