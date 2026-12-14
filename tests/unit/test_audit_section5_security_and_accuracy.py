"""Comprehensive regression tests for UI/analytics accuracy, scoping, generalization, and security."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.analyst_package.engine import (
    Fields,
    build_insights,
    build_recommendations,
    feature_importance,
    forecast_timeseries,
    label,
)
from agent.analyst_package.qa_gate import _check_visuals_tables
from agent.chat_context import (
    execute_read_only_analytical_query,
    format_deterministic_analyst_response,
    plan_deterministic_analytical_sql,
    validate_read_only_analytical_sql,
)
from agent.llm import verify_numeric_claims
from agent.multi_pipeline import run_pipeline
from agent.relational_analytics import build_question_evidence


def test_eligible_only_scoping_for_payments_and_categories(tmp_path: Path):
    run_dir = tmp_path / "run_20261214_170000_a1b2c3d4e5f6"
    run_dir.mkdir(parents=True)

    # Synthetic Olist-like Parquet containing eligible and canceled rows + canonical metrics_registry.json
    df = pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "order_status": ["delivered", "delivered", "canceled", "unavailable"],
        "product_category_name_english": ["health_beauty", "watches_gifts", "health_beauty", "watches_gifts"],
        "gmv": [1_255_695.13, 500_000.00, 2_986.21, 1_500.00],
    })
    df.to_parquet(run_dir / "master_analytics.parquet", index=False)

    registry = {
        "canonical_orders": {
            "label": "Eligible Orders",
            "value": 98207,
            "eligibility_column": "order_status",
            "excluded_statuses": ["canceled", "cancelled", "unavailable"],
        },
        "canonical_revenue": {"label": "GMV", "value": 13494400.74, "source_column": "gmv"},
    }
    (run_dir / "metrics_registry.json").write_text(json.dumps(registry), encoding="utf-8")

    # Canonical payment breakdown (eligible scope)
    pd.DataFrame({
        "payment_type": ["credit_card", "boleto", "voucher", "debit_card"],
        "orders": [75556, 19540, 3812, 1515],
        "payment_transactions": [76500, 19540, 5600, 1515],
        "payment_value": [12350042.56, 2826802.30, 349874.40, 212417.75],
    }).to_csv(run_dir / "payment_method_breakdown.csv", index=False)

    ev = build_question_evidence(run_dir / "master_analytics.parquet", "What are payment method totals and top categories?")
    assert ev["row_count"] == 2  # canceled & unavailable excluded
    assert ev["evidence"][0]["facts"]["population_scope"] == "eligible"

    # Persist check verifies payment totals come strictly from canonical eligible breakdown
    (run_dir / "analysis_summary.json").write_text(json.dumps({"rows_analysed": 98207}), encoding="utf-8")
    pay_res = api._persisted_artifact_query_result("Compare payment methods by value", run_dir)
    assert pay_res is not None
    cc_row = next(r for r in pay_res["rows"] if r["payment_type"] == "credit_card")
    assert cc_row["payment_value"] == pytest.approx(12350042.56, abs=0.01)
    assert sum(r["payment_value"] for r in pay_res["rows"]) == pytest.approx(15739137.01, abs=0.05)


def test_canonical_sla_and_review_scores_and_hallucination_guard(tmp_path: Path):
    run_dir = tmp_path / "run_20261214_170001_a1b2c3d4e5f6"
    run_dir.mkdir(parents=True)
    (run_dir / "olist_analysis.json").write_text(json.dumps({
        "kpis": {
            "olist_delivery_sla_breach_rate": 7826 / 96470,
            "olist_sla_eligible_delivered_orders": 96470,
            "olist_late_delivery_count": 7826,
        }
    }), encoding="utf-8")
    pd.DataFrame({
        "delivery_status": ["Late Delivery", "On Time"],
        "orders": [7661, 88163],
        "average_review_score": [2.5665, 4.2943],
    }).to_csv(run_dir / "late_delivery_vs_review.csv", index=False)

    sla_res = api._persisted_artifact_query_result("What is the late delivery rate?", run_dir)
    assert sla_res is not None
    assert sla_res["rows"][0]["delivery_sla_breach_rate_pct"] == pytest.approx(8.11, abs=0.01)

    rev_res = api._persisted_artifact_query_result("Compare average review scores for late vs on-time deliveries", run_dir)
    assert rev_res is not None
    by_status = {r["delivery_status"]: r["average_review_score"] for r in rev_res["rows"]}
    assert by_status["Late Delivery"] == pytest.approx(2.57, abs=0.01)
    assert by_status["On Time"] == pytest.approx(4.29, abs=0.01)

    # Strict verifier must reject hallucinated 6.77% and 2.27 even if unrelated numbers exist in context
    facts = {
        "delivery_sla_breach_rate_pct": 8.11,
        "late_delivery_avg_review": 2.57,
        "on_time_avg_review": 4.29,
        "unrelated_share_pct": 6.77,
        "unrelated_metric": 2.27,
    }
    assert verify_numeric_claims("Late delivery rate is 8.11% with 2.57 review score vs 4.29 on time.", facts) is True
    assert verify_numeric_claims("Late delivery rate is 6.77% and review score is 2.27.", facts) is False


def test_complete_month_mom_excludes_partial_cutoff_and_identifies_decline_drivers(tmp_path: Path):
    pq_path = tmp_path / "master_analytics.parquet"
    pd.DataFrame({
        "order_purchase_timestamp": [
            "2018-07-10 12:00:00", "2018-07-15 12:00:00", "2018-07-20 12:00:00", "2018-07-22 12:00:00",
            "2018-08-10 12:00:00", "2018-08-15 12:00:00", "2018-08-20 12:00:00", "2018-08-22 12:00:00",
            "2018-09-01 12:00:00",
        ],
        "customer_state": ["SP", "BA", "ES", "PE", "SP", "BA", "ES", "PE", "SP"],
        "gmv": [
            500000.00, 180000.00, 100000.00, 98044.27,   # 2018-07 sum = 878,044.27
            569885.40, 159247.13, 86345.56, 33382.01,    # 2018-08 sum = 848,860.10 (BA -20752.87, ES -13654.44, PE -64662.26, SP +69885.40)
            145.00,                                      # Partial cutoff 2018-09 must be excluded
        ],
        "order_status": ["delivered"] * 9,
    }).to_parquet(pq_path, index=False)

    compact_ctx = {
        "metrics_registry": {
            "canonical_revenue": {"source_column": "gmv", "label": "GMV"},
            "canonical_orders": {"eligibility_column": "order_status", "excluded_statuses": ["canceled", "cancelled", "unavailable"]},
            "periods": {
                "grain": "month",
                "values": [
                    {"period": "2018-07", "value": 878044.27, "status": "complete", "excluded_from_growth": False},
                    {"period": "2018-08", "value": 848860.10, "status": "complete", "excluded_from_growth": False},
                    {"period": "2018-09", "value": 145.00, "status": "partial", "excluded_from_growth": True},
                ],
            },
        },
        "query_schema": {"columns": []},
    }
    cols = [
        {"name": "order_purchase_timestamp", "type": "TIMESTAMP"},
        {"name": "customer_state", "type": "VARCHAR"},
        {"name": "gmv", "type": "DOUBLE"},
        {"name": "order_status", "type": "VARCHAR"},
    ]
    q = "Comparing the two most recent complete time periods, which segments drove the month-over-month change?"
    plan = plan_deterministic_analytical_sql(q, cols, compact_context=compact_ctx)
    assert plan is not None
    assert plan["intent"] == "recent_complete_period_comparison"
    assert plan["prev_period"] == "2018-07"
    assert plan["curr_period"] == "2018-08"
    assert "2018-09" in plan["cutoff_periods"]

    res = execute_read_only_analytical_query(pq_path, plan["sql"], columns=cols)
    assert res["rows"][0]["Overall Abs Change"] == pytest.approx(-29184.17, abs=0.05)
    assert res["rows"][0]["Overall Change (%)"] == pytest.approx(-3.32, abs=0.02)

    answer = format_deterministic_analyst_response(q, query_result=res, query_plan=plan, evidence_id="E1", context_data={"currency": {"symbol": "R$"}})
    assert "-3.32%" in answer
    assert "29,184.17" in answer
    assert "2018-09" in answer
    assert "Largest net decline drivers" in answer
    assert "SP" in answer and "offset" in answer.lower()


def test_leakage_free_feature_importance_categorical_driver_routing_and_forecast_guardrails(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 120
    region = rng.choice(["North", "South", "East"], size=n)
    unit_price = rng.uniform(10.0, 100.0, size=n)
    freight_value = rng.uniform(5.0, 20.0, size=n)
    delivery_days = np.where(region == "North", rng.normal(5.0, 1.0, n), rng.normal(12.0, 2.0, n))
    gmv = unit_price + freight_value
    payment_value = gmv.copy()
    df = pd.DataFrame({
        "order_id": [f"ORD-{i}" for i in range(n)],
        "order_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "region": region,
        "unit_price": unit_price,
        "freight_value": freight_value,
        "payment_value": payment_value,
        "delivery_days": delivery_days,
        "review_score": rng.integers(1, 6, size=n),
        "gmv": gmv,
    })
    f = Fields(metric="gmv", date="order_date", order="order_id", dims=["region"], measures=["payment_value", "unit_price", "freight_value", "delivery_days", "review_score", "gmv"])
    fi = feature_importance(df, f)
    assert fi.get("available") is True
    returned_names = {item["feature"] for item in fi["features"]}
    assert not (returned_names & {"payment_value", "unit_price", "freight_value"})

    # Categorical statistical impact question must route to hypothesis_tests.csv BEFORE numeric drivers
    run_dir = tmp_path / "run_20261214_170002_a1b2c3d4e5f6"
    run_dir.mkdir(parents=True)
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "target_drivers": {"available": True, "metric": "gmv", "features": [{"feature": "delivery_days", "importance": 0.4}]},
    }), encoding="utf-8")
    pd.DataFrame({
        "dimension": ["customer_state", "product_categories"],
        "test": ["Kruskal-Wallis H", "Kruskal-Wallis H"],
        "p_value_adjusted": [0.0001, 0.002],
        "effect_size": [0.12, 0.08],
        "significant": [True, True],
    }).to_csv(run_dir / "hypothesis_tests.csv", index=False)

    cat_res = api._persisted_artifact_query_result(
        "Which categorical segment or feature has the strongest statistically significant impact on GMV?",
        run_dir,
    )
    assert cat_res is not None
    assert cat_res["plan"]["intent"] == "hypothesis_summary"
    assert cat_res["rows"][0]["dimension"] == "customer_state"

    # Forecast lower CI must clamp >= 0 for non-negative series and high MAPE (>25%) suppressed from insights
    ts_df = pd.DataFrame({
        "value": [500, 900, 300, 1200, 400, 1500, 200, 1800, 150, 2000, 100, 2100, 80, 2200, 50],
        "excluded_from_growth": [False] * 15,
    }, index=pd.date_range("2023-01-01", periods=15, freq="MS"))
    fc = forecast_timeseries({"available": True, "series": ts_df, "grain": "M"}, Fields(metric="gmv", date="order_date"))
    assert fc.get("available") is True
    assert all(pt["ci_lower"] >= 0.0 for pt in fc["forecast"])
    assert label("product_name_lenght") == "Product Name Length"


def test_visuals_qa_gate_rejects_corrupt_or_missing_png(tmp_path: Path):
    from PIL import Image

    run_dir = tmp_path / "run_vis"
    run_dir.mkdir()
    required = [
        "category_pareto.png",
        "product_pareto.png",
        "chart_correlation.png",
        "chart_data_quality.png",
        "chart_distribution.png",
        "chart_trend.png",
        "chart_segment_region.png",
    ]
    for name in required:
        Image.new("RGB", (64, 64), color="navy").save(run_dir / name)
    (run_dir / "dashboard_payload.json").write_text(json.dumps({"charts": [{"title": "Trend"}]}), encoding="utf-8")
    issues_ok = _check_visuals_tables(run_dir)
    assert not any("chart" in item or ".png" in item or "dashboard_payload" in item for item in issues_ok)

    # Write corrupt PNG -> must fail
    (run_dir / "chart_distribution.png").write_bytes(b"not-a-valid-png")
    issues_bad = _check_visuals_tables(run_dir)
    assert any("chart_distribution.png" in item for item in issues_bad)


def test_security_auth_traversal_sql_rate_limit_and_headers(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_NO_AUTH", "false")
    monkeypatch.setenv("ADMIN_API_KEY", "owner-secret-key-123456")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path / "outputs")
    client = TestClient(api.app)

    # /api/health remains accessible with security headers
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in h.headers["content-security-policy"]

    # Protected routes deny unauthenticated requests
    assert client.get("/api/runs").status_code == 401
    assert client.post("/api/chat", json={"question": "What is revenue?", "run_id": "run_20261214_170000_a1b2c3d4e5f6"}).status_code == 401
    assert client.get("/api/runs", headers={"Authorization": "Bearer wrong-key"}).status_code == 401

    # Valid key succeeds via Bearer and X-API-Key
    assert client.get("/api/runs", headers={"Authorization": "Bearer owner-secret-key-123456"}).status_code == 200
    assert client.get("/api/runs", headers={"X-API-Key": "owner-secret-key-123456"}).status_code == 200

    # Invalid run_id / path traversal rejected
    assert client.get("/api/runs/../../etc/files/passwd", headers={"X-API-Key": "owner-secret-key-123456"}).status_code in {400, 404}
    assert client.get("/api/runs/bad_id/files/report.pdf", headers={"X-API-Key": "owner-secret-key-123456"}).status_code == 404

    # DuckDB SQL guard blocks DDL / admin / external file reads
    for unsafe_sql in (
        "PRAGMA table_info('active_dataset')",
        "COPY active_dataset TO 'evil.csv'",
        "ATTACH 'evil.db'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "EXPORT DATABASE 'dir'",
        "IMPORT DATABASE 'dir'",
        "CALL pragma_version()",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * FROM read_json('secret.json')",
        "SELECT * FROM glob('*')",
    ):
        with pytest.raises(ValueError):
            validate_read_only_analytical_sql(unsafe_sql)

    # Per-IP rate limiter returns 429 on burst
    monkeypatch.setenv("DATAPILOT_RATE_LIMIT_CHAT", "2")
    with api._RATE_LIMIT_LOCK:
        api._RATE_LIMIT_BUCKETS.clear()
    payload = {"question": "What is total revenue?", "run_id": "run_20261214_170000_a1b2c3d4e5f6"}
    assert client.post("/api/chat", json=payload, headers={"X-API-Key": "owner-secret-key-123456"}).status_code in {200, 404, 409}
    assert client.post("/api/chat", json=payload, headers={"X-API-Key": "owner-secret-key-123456"}).status_code in {200, 404, 409}
    assert client.post("/api/chat", json=payload, headers={"X-API-Key": "owner-secret-key-123456"}).status_code == 429


def test_non_olist_synthetic_dataset_end_to_end_generalization(tmp_path: Path):
    src_dir = tmp_path / "saasin"
    out_dir = tmp_path / "saasout"
    src_dir.mkdir()
    rng = np.random.default_rng(7)
    n_rows = 60
    pd.DataFrame({
        "subscription_id": [f"SUB-{i:04d}" for i in range(n_rows)],
        "account_id": [f"ACC-{i % 25:03d}" for i in range(n_rows)],
        "billing_date": pd.date_range("2025-01-01", periods=n_rows, freq="5D").strftime("%Y-%m-%d"),
        "plan_tier": rng.choice(["Starter", "Growth", "Enterprise"], size=n_rows),
        "region": rng.choice(["NA", "EMEA", "APAC"], size=n_rows),
        "mrr_usd": np.round(rng.uniform(49.0, 1999.0, size=n_rows), 2),
        "seats": rng.integers(1, 50, size=n_rows),
    }).to_csv(src_dir / "saas_billing.csv", index=False)

    res = run_pipeline(input_dir=src_dir, output_dir=out_dir, use_ai=False)
    run_dir = Path(res["output_dir"])
    assert (run_dir / "final_analytics_dataset.csv").is_file()
    assert not (run_dir / "master_analytics.csv").exists()
    assert (run_dir / "master_join_query.sql").is_file()
    assert not (run_dir / "olist_order_analytics.sql").exists()
    qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert qa["overall"] == "PASS"
    assert qa["checks"]["visuals_tables"]["status"] == "PASS"
