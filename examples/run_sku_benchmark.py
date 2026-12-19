"""Multi-SKU e-commerce demand forecasting benchmark, anomaly detection & inventory risk demo.

Generates realistic synthetic ERP SKU histories featuring:
- Weekly seasonality (weekend surges)
- Linear growth / decay trends
- Promotional spikes and stockout dips
- Return-rate surges

Runs walk-forward backtesting across all base forecasters vs InverseErrorWeightedEnsemble,
prints a Markdown benchmark table, and evaluates inventory risk, anomalies, and RTO orders.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from erp_forecasting import (
    InverseErrorWeightedEnsemble,
    OrderFeatures,
    RTORiskScorer,
    SalesAnomalyDetector,
    SKUSeries,
    WalkForwardBacktester,
    assess_inventory_risk,
    format_benchmark_markdown,
)


def generate_sku_catalog(
    n_days: int = 126, seed: int = 42
) -> list[tuple[SKUSeries, float, int]]:
    """Create synthetic multi-SKU histories alongside (current_stock, lead_time_days)."""
    rng = np.random.default_rng(seed)
    start_date = date(2025, 11, 1)
    dates = [(start_date + timedelta(days=i)).isoformat() for i in range(n_days)]
    t = np.arange(n_days, dtype=np.float64)
    weekly = np.array([-0.14, -0.10, -0.06, 0.0, 0.08, 0.14, 0.08])

    catalog: list[tuple[SKUSeries, float, int]] = []

    # 1. Fast-growing electronics SKU (strong trend + weekly cycle + promo spike)
    elec_base = 85.0 + 0.35 * t
    elec_vals = elec_base * (1.0 + weekly[np.arange(n_days) % 7]) + rng.normal(0.0, 3.8, n_days)
    elec_promos = np.zeros(n_days, dtype=int)
    elec_promos[[32, 74]] = 1
    elec_vals[32] += 55.0
    elec_vals[74] += 62.0
    elec_vals = np.maximum(elec_vals, 5.0)
    elec_returns = np.maximum(0.0, elec_vals * rng.uniform(0.03, 0.06, n_days))
    catalog.append(
        (
            SKUSeries(
                sku_id="SKU-ELEC-101",
                values=[round(float(x), 2) for x in elec_vals],
                dates=dates,
                seasonal_period=7,
                returns=[round(float(x), 2) for x in elec_returns],
                promotions=elec_promos.tolist(),
            ),
            420.0,  # Low stock -> triggers critical/reorder alert
            7,
        )
    )

    # 2. Apparel SKU (pronounced weekend seasonality + sudden return-rate surge)
    app_base = 52.0 + 0.08 * t
    app_season = np.array([-0.22, -0.18, -0.10, 0.02, 0.14, 0.22, 0.12])
    app_vals = app_base * (1.0 + app_season[np.arange(n_days) % 7]) + rng.normal(0.0, 2.5, n_days)
    app_vals = np.maximum(app_vals, 3.0)
    app_returns = np.maximum(0.0, app_vals * rng.uniform(0.07, 0.11, n_days))
    app_returns[90] = app_vals[90] * 0.48  # Defective batch return surge
    catalog.append(
        (
            SKUSeries(
                sku_id="SKU-APP-204",
                values=[round(float(x), 2) for x in app_vals],
                dates=dates,
                seasonal_period=7,
                returns=[round(float(x), 2) for x in app_returns],
            ),
            1250.0,  # Healthy stock
            10,
        )
    )

    # 3. Home & Kitchen SKU (steady demand + sudden supply outage drop)
    home_vals = (
        65.0
        + 0.05 * t
        + 9.5 * np.sin(2.0 * np.pi * t / 7.0)
        + 4.0 * np.cos(2.0 * np.pi * t / 7.0)
        + rng.normal(0.0, 2.8, n_days)
    )
    home_vals[55] = 8.0  # Listing outage / sudden drop
    home_vals = np.maximum(home_vals, 2.0)
    catalog.append(
        (
            SKUSeries(
                sku_id="SKU-HOME-309",
                values=[round(float(x), 2) for x in home_vals],
                dates=dates,
                seasonal_period=7,
            ),
            7800.0,  # Excess stock -> triggers overstock alert
            7,
        )
    )

    # 4. Daily Essentials FMCG SKU (high volume, subtle upward trend + weekly cycle)
    fmcg_base = 140.0 + 0.22 * t
    fmcg_season = np.array([-0.08, -0.05, -0.02, 0.01, 0.05, 0.07, 0.02])
    fmcg_vals = fmcg_base * (1.0 + fmcg_season[np.arange(n_days) % 7]) + rng.normal(
        0.0, 4.5, n_days
    )
    fmcg_vals = np.maximum(fmcg_vals, 20.0)
    catalog.append(
        (
            SKUSeries(
                sku_id="SKU-FMCG-412",
                values=[round(float(x), 2) for x in fmcg_vals],
                dates=dates,
                seasonal_period=7,
            ),
            1450.0,  # Near reorder point
            6,
        )
    )

    # 5. Slow-moving Long-Tail SKU (delisting candidate)
    slow_vals = np.maximum(0.0, 0.25 + rng.normal(0.0, 0.12, n_days))
    catalog.append(
        (
            SKUSeries(
                sku_id="SKU-SLOW-599",
                values=[round(float(x), 2) for x in slow_vals],
                dates=dates,
                seasonal_period=7,
            ),
            65.0,  # > 200 days of inventory on near-zero velocity
            14,
        )
    )

    return catalog


def main() -> None:
    catalog = generate_sku_catalog(n_days=126, seed=42)
    backtester = WalkForwardBacktester(horizon=14, n_splits=3, seasonal_period=7)
    detector = SalesAnomalyDetector(window=14, z_threshold=2.75, contamination=0.04)

    # Benchmark active demand SKUs (first 4)
    comparisons = [backtester.evaluate(series) for series, _, _ in catalog[:4]]

    print("=" * 84)
    print("ERP ENSEMBLE FORECASTING ENGINE — WALK-FORWARD BENCHMARK")
    print("=" * 84)
    print()
    print(format_benchmark_markdown(comparisons))
    print()

    print("### Per-SKU Best Model & Ensemble Weights")
    print()
    for comp in comparisons:
        w_str = ", ".join(f"{k}={v:.2f}" for k, v in comp.ensemble_weights.items())
        print(
            f"- {comp.sku_id}: best={comp.best_model} | "
            f"ensemble vs mean base={comp.ensemble_improvement_vs_mean_base_pct:+.2f}% | "
            f"weights=({w_str})"
        )

    print()
    print("### Inventory Risk & Anomaly Summary")
    print()
    print(
        "| SKU | Current Stock | Avg Forecast/d | DOI (d) | Stockout Risk | "
        "Overstock Risk | ROP | Reorder Qty | Tier | Anomalies |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |")

    for series, current_stock, lead_time in catalog:
        ensemble = InverseErrorWeightedEnsemble(seasonal_period=series.seasonal_period)
        forecast = ensemble.forecast_sku(series, horizon=14)
        anomaly_report = detector.detect(series)
        assessment = assess_inventory_risk(
            sku_id=series.sku_id,
            current_stock=current_stock,
            forecasted_daily_demand=forecast.predictions,
            demand_std=max(ensemble.residual_std_, float(np.std(series.values[-28:])) * 0.35),
            lead_time_days=lead_time,
        )
        print(
            f"| {assessment.sku_id} | {assessment.current_stock:.0f} | "
            f"{assessment.avg_daily_demand:.2f} | {assessment.days_of_inventory:.1f} | "
            f"{assessment.stockout_risk_score:.2f} | {assessment.overstock_risk_score:.2f} | "
            f"{assessment.reorder_point:.0f} | {assessment.recommended_reorder_qty:.0f} | "
            f"{assessment.risk_tier} | {anomaly_report.anomaly_count} |"
        )

    print()
    print("### Return-to-Origin (RTO) Risk Scoring Sample")
    print()
    rto_scorer = RTORiskScorer().fit_default_synthetic(n_samples=800, seed=42)
    sample_orders = [
        OrderFeatures(
            order_id="ORD-9001",
            is_cod=False,
            order_value=1499.0,
            customer_prior_orders=6,
            customer_prior_rto_rate=0.0,
            pincode_rto_rate=0.06,
            item_count=2,
            discount_pct=10.0,
        ),
        OrderFeatures(
            order_id="ORD-9002",
            is_cod=True,
            order_value=4899.0,
            customer_prior_orders=0,
            customer_prior_rto_rate=0.55,
            pincode_rto_rate=0.48,
            item_count=1,
            discount_pct=35.0,
        ),
    ]
    for res in rto_scorer.score(sample_orders):
        print(
            f"- {res.order_id}: rto_prob={res.rto_probability:.3f} | "
            f"band={res.risk_band} | action={res.recommended_action}"
        )


if __name__ == "__main__":
    main()
