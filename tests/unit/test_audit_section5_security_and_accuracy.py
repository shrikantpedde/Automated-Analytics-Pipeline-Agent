"""Comprehensive regression tests for UI/analytics accuracy, scoping, generalization, and security."""
from __future__ import annotations

import json
import os
import stat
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
    gmv = unit_price + freight_value + np.where(region == "North", 80.0, 0.0) + delivery_days * 4.0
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
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path / "outputs")
    client = TestClient(api.app)

    # /api/health remains accessible with security headers
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in h.headers["content-security-policy"]

    # Protected routes are directly accessible without a password/key
    assert client.get("/api/runs").status_code == 200

    # Invalid run_id / path traversal rejected
    assert client.get("/api/runs/../../etc/files/passwd").status_code in {400, 404}
    assert client.get("/api/runs/bad_id/files/report.pdf").status_code == 404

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
    assert client.post("/api/chat", json=payload).status_code in {200, 404, 409}
    assert client.post("/api/chat", json=payload).status_code in {200, 404, 409}
    assert client.post("/api/chat", json=payload).status_code == 429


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


def test_fresh_run_q2_mom_uses_purchase_timestamp_and_includes_state_drivers(tmp_path: Path, monkeypatch):
    from agent.config import Settings
    from agent.llm_router import clear_provider_cooldowns

    run_id = "run_20261214_180000_a1b2c3d4e5f6"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    # Include 22 states (>20) so SP (+69,885.40) would be truncated by a naive LIMIT 20,
    # plus skewed order_approved_at / order_delivered_customer_date and is_delivered boolean.
    extra_states = [f"S{i:02d}" for i in range(1, 20)]
    rows = [
        ("o_sp_07", "SP", 500_000.00, "2018-07-10 10:00:00", "2018-09-05 10:00:00", "2018-10-05 10:00:00", "delivered", True),
        ("o_ba_07", "BA", 180_000.00, "2018-07-12 10:00:00", "2018-09-05 10:00:00", "2018-10-05 10:00:00", "delivered", True),
        ("o_es_07", "ES", 100_000.00, "2018-07-15 10:00:00", "2018-09-05 10:00:00", "2018-10-05 10:00:00", "delivered", True),
        ("o_pe_07", "PE", 98_044.27 - 19_000.00, "2018-07-18 10:00:00", "2018-09-05 10:00:00", "2018-10-05 10:00:00", "delivered", True),
        ("o_sp_08", "SP", 569_885.40, "2018-08-10 10:00:00", "2018-10-05 10:00:00", "2018-11-05 10:00:00", "delivered", True),
        ("o_ba_08", "BA", 159_247.13, "2018-08-12 10:00:00", "2018-10-05 10:00:00", "2018-11-05 10:00:00", "delivered", True),
        ("o_es_08", "ES", 86_345.56, "2018-08-15 10:00:00", "2018-10-05 10:00:00", "2018-11-05 10:00:00", "delivered", True),
        ("o_pe_08", "PE", 98_044.27 - 19_000.00 - 12_562.27, "2018-08-18 10:00:00", "2018-10-05 10:00:00", "2018-11-05 10:00:00", "delivered", True),
        # Trailing incomplete cutoff months (2018-09 with R$ 145.00, 2018-10)
        ("o_cut_09", "SP", 145.00, "2018-09-03 09:06:57", "2018-09-03 09:10:00", "2018-09-10 10:00:00", "delivered", True),
        ("o_cut_10", "SP", 999.00, "2018-10-01 15:30:09", "2018-10-01 15:35:00", "2018-10-10 10:00:00", "canceled", False),
    ]
    # Distribute 19,000 across 19 extra states in 2018-07 (1,000 each) and reduce each by small amounts summing to net -52,102.99?
    # Wait: BA (-20752.87) + ES (-13654.44) + PE (-12562.27) + SP (+69885.40) = +22,915.82;
    # to match 2018-08 total = 848,860.10 (-29,184.17), extra 19 states net -52,099.99 across July->August.
    per_state_drop = round(52_099.99 / len(extra_states), 2)
    extra_july_total = 0.0
    extra_aug_total = 0.0
    for idx, st in enumerate(extra_states):
        jul_val = 5_000.0 if idx < len(extra_states) - 1 else 5_000.0
        aug_val = round(jul_val - (52_099.99 - per_state_drop * (len(extra_states) - 1) if idx == len(extra_states) - 1 else per_state_drop), 2)
        extra_july_total += jul_val
        extra_aug_total += aug_val
        rows.append((f"o_{st}_07", st, jul_val, "2018-07-20 12:00:00", "2018-09-10 12:00:00", "2018-10-10 12:00:00", "delivered", True))
        rows.append((f"o_{st}_08", st, aug_val, "2018-08-20 12:00:00", "2018-10-10 12:00:00", "2018-11-10 12:00:00", "delivered", True))
    # Adjust PE July so July total is exact 878,044.27 and PE delta stays -12,562.27
    pe_jul = round(878_044.27 - (500_000.00 + 180_000.00 + 100_000.00 + extra_july_total), 2)
    pe_aug = round(pe_jul - 12_562.27, 2)
    rows[3] = ("o_pe_07", "PE", pe_jul, "2018-07-18 10:00:00", "2018-09-05 10:00:00", "2018-10-05 10:00:00", "delivered", True)
    rows[7] = ("o_pe_08", "PE", pe_aug, "2018-08-18 10:00:00", "2018-10-05 10:00:00", "2018-11-05 10:00:00", "delivered", True)

    pd.DataFrame(
        rows,
        columns=[
            "order_id", "customer_state", "gmv", "order_purchase_timestamp",
            "order_approved_at", "order_delivered_customer_date", "order_status", "is_delivered",
        ],
    ).to_parquet(run_dir / "master_analytics.parquet", index=False)

    (run_dir / "metrics_registry.json").write_text(json.dumps({
        "canonical_revenue": {
            "label": "Net Merchandise Revenue", "value": 13494400.74, "source_column": "gmv",
            "aggregation": "sum", "currency_code": "BRL", "currency_symbol": "R$",
        },
        "canonical_orders": {
            "label": "Eligible Orders", "value": 98207, "source_column": "order_id",
            "aggregation": "count_distinct", "eligibility_column": "order_status",
            "excluded_statuses": ["canceled", "cancelled", "unavailable"],
        },
        "periods": {
            "grain": "month",
            "values": [
                {"period": "2018-07", "value": 878044.27, "status": "complete", "excluded_from_growth": False},
                {"period": "2018-08", "value": 848860.10, "status": "complete", "excluded_from_growth": False},
                {"period": "2018-09", "value": 145.00, "status": "incomplete", "excluded_from_growth": True},
                {"period": "2018-10", "value": 0.0, "status": "incomplete", "excluded_from_growth": True},
            ],
        },
    }), encoding="utf-8")
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "rows_analysed": 98207,
        "currency": {"code": "BRL", "symbol": "R$"},
        "target_drivers": {"available": True, "metric": "delivery_delay_days", "features": [{"feature": "freight_value", "importance": 0.4}]},
    }), encoding="utf-8")
    (run_dir / "relational_analysis.json").write_text(json.dumps({"currency": {"code": "BRL", "symbol": "R$"}}), encoding="utf-8")

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("ALLOW_LOCAL_NO_AUTH", "true")
    for _env_k in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY_3",
        "GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2", "OPENROUTER_API_KEY_3",
        "OPENAI_API_KEYS", "OPENAI_API_KEY", "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY", "CLOUDFLARE_ACCOUNT_ID",
        "FREELLMAPI_API_KEYS", "FREELLMAPI_API_KEY", "ASK_AI_PROVIDER_ORDER", "LLM_PROVIDER_ORDER",
    ):
        monkeypatch.setenv(_env_k, "")
    monkeypatch.setenv("FREELLMAPI_ENABLED", "false")
    clear_provider_cooldowns()
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_a, **_kw: Settings(_env_file=None, llm_provider="disabled", freellmapi_enabled=False, ollama_chat_base_url=""),
    )

    client = TestClient(api.app)
    for question in (
        "What is the MoM revenue change in the most recent complete month vs prior complete month?",
        "Compare the most recent complete month to the prior complete month and what were the main drivers?",
    ):
        resp = client.post("/api/chat", json={"run_id": run_id, "question": question})
        assert resp.status_code == 200, resp.text
        ans = resp.json()["answer"]
        assert "878,044.27" in ans and "848,860.10" in ans
        assert "29,184.17" in ans and "-3.32%" in ans
        assert "2018-09" in ans and "2018-10" in ans
        assert "BA" in ans and "20,752.87" in ans
        assert "ES" in ans and "13,654.44" in ans
        assert "PE" in ans and "12,562.27" in ans
        assert "SP" in ans and "69,885.40" in ans
        assert "no state drivers" not in ans.lower()
        assert "Is Delivered" not in ans


def test_fresh_run_q4_payment_and_category_scope_resolution_and_canonical_routing(tmp_path: Path, monkeypatch):
    from agent.config import Settings
    from agent.llm_router import clear_provider_cooldowns

    run_id = "run_20261214_180001_a1b2c3d4e5f6"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "order_status": ["delivered", "delivered", "delivered"],
        "customer_state": ["SP", "RJ", "MG"],
        "payment_methods": ["credit_card", "boleto", "voucher"],
        "product_categories": ["health_beauty", "watches_gifts", "bed_bath_table"],
        "gmv": [500.0, 300.0, 200.0],
    }).to_parquet(run_dir / "master_analytics.parquet", index=False)

    pd.DataFrame({
        "payment_type": ["credit_card", "boleto", "voucher", "debit_card"],
        "payment_transactions": [75905, 19539, 5613, 1516],
        "orders": [75618, 19539, 3745, 1515],
        "payment_value": [12350042.56, 2826802.30, 349874.40, 212417.75],
    }).to_csv(run_dir / "payment_method_breakdown.csv", index=False)

    pd.DataFrame({
        "product_category": ["health_beauty", "watches_gifts", "other_categories"],
        "gmv": [1255695.13, 1198185.21, 11040520.40],
        "units_sold": [9634, 5970, 90000],
        "orders": [8800, 5604, 83803],
    }).to_csv(run_dir / "category_breakdown.csv", index=False)

    (run_dir / "olist_analysis.json").write_text(json.dumps({
        "gross_merchandise_value": 13494400.74,
        "eligible_orders": 98207,
    }), encoding="utf-8")
    (run_dir / "metrics_registry.json").write_text(json.dumps({
        "canonical_revenue": {
            "label": "Net Merchandise Revenue", "value": 13494400.74, "source_column": "gmv",
            "aggregation": "sum", "currency_code": "BRL", "currency_symbol": "R$",
        },
        "canonical_orders": {
            "label": "Eligible Orders", "value": 98207, "source_column": "order_id",
            "aggregation": "count_distinct", "eligibility_column": "order_status",
            "excluded_statuses": ["canceled", "cancelled", "unavailable"],
        },
    }), encoding="utf-8")
    (run_dir / "relational_analysis.json").write_text(json.dumps({"currency": {"code": "BRL", "symbol": "R$"}}), encoding="utf-8")

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("ALLOW_LOCAL_NO_AUTH", "true")
    for _env_k in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY_3",
        "GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2", "OPENROUTER_API_KEY_3",
        "OPENAI_API_KEYS", "OPENAI_API_KEY", "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY", "CLOUDFLARE_ACCOUNT_ID",
        "FREELLMAPI_API_KEYS", "FREELLMAPI_API_KEY", "ASK_AI_PROVIDER_ORDER", "LLM_PROVIDER_ORDER",
    ):
        monkeypatch.setenv(_env_k, "")
    monkeypatch.setenv("FREELLMAPI_ENABLED", "false")
    clear_provider_cooldowns()
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_a, **_kw: Settings(_env_file=None, llm_provider="disabled", freellmapi_enabled=False, ollama_chat_base_url=""),
    )

    client = TestClient(api.app)

    for pay_q in (
        "Compare payment methods including credit_card, boleto, voucher, debit_card and share",
        "Break down payment_type and payment_methods by value",
    ):
        resp = client.post("/api/chat", json={"run_id": run_id, "question": pay_q})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["provider"] != "schema-validation", f"False refusal for {pay_q}: {body}"
        ans = body["answer"]
        assert "credit_card" in ans and "12,350,042.56" in ans
        assert "15,739,137.01" in ans
        assert "currency" not in ans

    for cat_q in (
        "What are the top product categories such as health_beauty by GMV and share?",
        "Break down revenue by product_category, product_categories, and product_category_name_english",
    ):
        resp = client.post("/api/chat", json={"run_id": run_id, "question": cat_q})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["provider"] != "schema-validation", f"False refusal for {cat_q}: {body}"
        ans = body["answer"]
        assert "health_beauty" in ans and "1,255,695.13" in ans and "9.31%" in ans
        assert "13,494,400.74" in ans
        assert "currency" not in ans

    # Genuinely absent snake_case metric must still be schema-refused
    refused = client.post("/api/chat", json={"run_id": run_id, "question": "What is the value of xyz_metric?"})
    assert refused.status_code == 200
    assert refused.json()["provider"] == "schema-validation"


def test_delete_run_removes_readonly_raw_files_and_closes_duckdb_connections(tmp_path: Path, monkeypatch):
    from agent.chat_context import _register_run_duckdb_connection

    run_id = "run_20261214_180002_a1b2c3d4e5f6"
    run_dir = tmp_path / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True)
    ro_csv = raw_dir / "orders.csv"
    ro_csv.write_text("order_id,gmv\no1,10.0\n", encoding="utf-8")
    os.chmod(ro_csv, stat.S_IREAD)
    assert not os.access(ro_csv, os.W_OK)

    tracked_conn = duckdb.connect(database=":memory:")
    _register_run_duckdb_connection(str(run_dir), tracked_conn)

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("ALLOW_LOCAL_NO_AUTH", "true")
    client = TestClient(api.app)

    resp = client.delete(f"/api/runs/{run_id}")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"status": "deleted", "run_id": run_id}
    assert not run_dir.exists()
    with pytest.raises(duckdb.ConnectionException):
        tracked_conn.execute("SELECT 1").fetchall()
