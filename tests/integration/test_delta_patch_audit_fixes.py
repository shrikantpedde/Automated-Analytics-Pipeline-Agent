"""Regression tests for the 5-point final delta audit hardening patch."""
from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from agent.analyst_package.decisions import _operational_next_step
from agent.analyst_package.deck import _slide_text, build_deck
from agent.analyst_package.engine import (
    Fields,
    analyze,
    build_timeseries,
    fmt_p,
    forecast_timeseries,
)
from agent.analyst_package.qa_gate import _check_forecast_ci_integrity
from agent.analyst_package.quality import issues_register, overall_score, table_scorecard
from agent.multi_pipeline import make_clean_table
from src.analytics_guardrails import infer_geo_bounding_box
from src.features import analyze_delivery_drivers


def test_geolocation_exact_duplicate_dedup_and_unkeyed_event_detection():
    con = duckdb.connect(":memory:")
    # Lookup table with 3 exact duplicate rows out of 5 (60% unique -> 40% duplicate)
    geo_df = pd.DataFrame({
        "geolocation_zip_code_prefix": ["01001", "01001", "01001", "02002", "02002"],
        "geolocation_lat": [-23.55, -23.55, -23.55, -23.52, -23.52],
        "geolocation_lng": [-46.63, -46.63, -46.63, -46.64, -46.64],
        "__agent_source_row__": [1, 2, 3, 4, 5],
    })
    con.register("raw_olist_geolocation_dataset", geo_df)
    q_geo = make_clean_table(con, "raw_olist_geolocation_dataset", "clean_olist_geolocation_dataset")
    assert q_geo["exact_duplicate_rows_detected"] == 3
    assert q_geo["duplicate_rows_removed"] == 3
    assert q_geo["cleaned_rows"] == 2

    # Unkeyed event table still retains repeated rows while reporting exact_duplicate_rows_detected honestly
    ev_df = pd.DataFrame({
        "sensor_id": ["S1", "S1", "S2"],
        "reading": [10.0, 10.0, 12.0],
        "__agent_source_row__": [1, 2, 3],
    })
    con.register("raw_sensor_events", ev_df)
    q_ev = make_clean_table(con, "raw_sensor_events", "clean_sensor_events")
    assert q_ev["exact_duplicate_rows_detected"] == 1
    assert q_ev["duplicate_rows_removed"] == 0
    assert q_ev["cleaned_rows"] == 3
    con.close()


def test_severity_and_criticality_weighted_dq_score_caps_green_on_high_issues():
    quality = {
        "olist_geolocation_dataset": {
            "raw_rows": 1_000_000,
            "cleaned_rows": 738_000,
            "empty_rows_removed": 0,
            "duplicate_rows_removed": 262_000,
            "exact_duplicate_rows_detected": 262_000,
            "before_null_counts": {"zip": 0, "lat": 0, "lng": 0},
            "after_null_counts": {"zip": 0, "lat": 0, "lng": 0},
            "data_columns": ["zip", "lat", "lng"],
        },
        "olist_orders_dataset": {
            "raw_rows": 99_441,
            "cleaned_rows": 98_207,
            "empty_rows_removed": 0,
            "duplicate_rows_removed": 0,
            "exact_duplicate_rows_detected": 0,
            "business_rule_quarantined": 1_234,
            "before_null_counts": {"order_id": 0, "customer_id": 0},
            "after_null_counts": {"order_id": 0, "customer_id": 0},
            "data_columns": ["order_id", "customer_id"],
        },
    }
    profiles = {
        "olist_geolocation_dataset": {"rows": 738_000, "columns": [{"name": "zip"}, {"name": "lat"}, {"name": "lng"}]},
        "olist_orders_dataset": {"rows": 98_207, "columns": [{"name": "order_id"}, {"name": "customer_id"}]},
    }
    domain_dq = [
        {"rule": "lifecycle_order_purchase_before_approved", "source_table": "olist_orders_dataset", "source_column": "approved", "flagged_count": 1350, "rows_checked": 99441, "action": "Flagged"},
    ]
    blocked_joins = [
        {"fact_table": "orders", "fact_column": "order_id", "dimension_table": "items", "dimension_column": "order_id", "cardinality": "one-to-many", "join_allowed": False, "block_reason": "1:N fan-out risk"},
    ]
    sc = table_scorecard(quality, profiles, domain_dq_rows=domain_dq)
    iss = issues_register(quality, profiles, blocked_joins=blocked_joins, domain_dq_rows=domain_dq)
    overall = overall_score(sc, issues=iss, blocked_joins=blocked_joins)
    assert overall["rag"] in {"AMBER", "RED"}
    assert overall["after"] < 95.0
    assert (sc["dq_score_after"] >= sc["dq_score_before"] - 1e-9).all()


def test_geospatial_bounding_box_filters_bad_gps_coords():
    con = duckdb.connect(":memory:")
    # 95 valid Sao Paulo / Rio points + 5 corrupted points in Europe/North Pole
    valid_lats = [-23.55 + 0.01 * (i % 10) for i in range(95)]
    valid_lngs = [-46.63 + 0.01 * (i % 10) for i in range(95)]
    bad_lats = [45.0, 52.5, 0.0, 60.1, -85.0]
    bad_lngs = [2.35, 13.4, 0.0, 100.0, 170.0]
    df = pd.DataFrame({"lat": valid_lats + bad_lats, "lng": valid_lngs + bad_lngs})
    con.register("geo_tbl", df)
    box = infer_geo_bounding_box(con, "geo_tbl", "lat", "lng")
    assert box["country"] == "Brazil"
    assert box["lat_min"] == -34.0 and box["lat_max"] == 5.5
    assert box["lng_min"] == -74.0 and box["lng_max"] == -34.0
    assert box["max_distance_km"] == 4500.0
    con.close()


def test_pvalue_formatting_uci_cleanup_and_empty_slide_skipping(tmp_path: Path):
    assert fmt_p(1e-8) == "< 0.001"
    assert "p < 0.001" in _slide_text("Significant difference (p < 0.0001, ε²=0.045)")
    assert "< 0.00 " not in _slide_text("p < 0.0001")

    # Minimal PackageContext without trend or recommendations or statistical tests
    ctx = SimpleNamespace(
        run_id="test_clean_pptx",
        generated_at="2026-12-18",
        source_row_count=100,
        currency="USD",
        audit={"dataset_reconciliation": {"metric_totals": {"primary_revenue_value": 1200.0, "primary_revenue_label": "Net Merchandise Revenue"}}},
        metrics_registry={"canonical_revenue": {"label": "Net Merchandise Revenue", "value": 1200.0}},
        analysis=SimpleNamespace(
            n_rows=100,
            fields=Fields(metric="revenue", metric_agg="sum"),
            kpis=[{"key": "metric_total", "name": "Net Merchandise Revenue", "value": 1200.0, "display": "$1,200", "definition": "Sum", "unit": "amount"}],
            timeseries={"available": True, "grain_name": "Month", "first": pd.Timestamp("2026-01-01"), "last": pd.Timestamp("2026-01-31"), "series": pd.DataFrame({"value": [100.0], "ma3": [100.0], "partial": [True]}, index=pd.PeriodIndex(["2026-01"], freq="M"))},
            segments=[],
            customers={"available": False},
            dist={},
            hypothesis_tests={"tests": [{"dimension": "region", "test": "Kruskal", "p_value": 1e-6, "effect_size": 0.002, "effect_size_name": "epsilon_squared"}]},
            forecast={"available": False},
        ),
        insights=[],
        strategic_insights=[],
        recommendations=[],
        assumptions=["Sample note"],
        scorecard=pd.DataFrame(),
        overall_dq={},
        issues=pd.DataFrame(),
        product_revenue=pd.DataFrame(),
        cohort_rfm={},
        audit_lines=lambda: [],
        run_dir=tmp_path,
    )
    out = build_deck(tmp_path / "exec.pptx", ctx)
    from pptx import Presentation
    prs = Presentation(str(out))
    all_text = []
    for s in prs.slides:
        for sh in s.shapes:
            if getattr(sh, "has_text_frame", False):
                all_text.append(sh.text_frame.text)
        if s.has_notes_slide:
            all_text.append(s.notes_slide.notes_text_frame.text)
    joined = "\n".join(all_text).casefold()
    assert "postage" not in joined
    assert "manual and fee" not in joined
    assert "trend unavailable" not in joined


def test_decision_next_step_coherence_and_comma_joined_dimension_exclusion():
    ctx = SimpleNamespace(analysis=SimpleNamespace(fields=Fields(metric="gmv", order="order_id", entity="customer_id")))
    nxt = _operational_next_step(ctx, "Focus on credit_card payment volume", "Compare volume, pricing, and eligibility mix.")
    assert "freight" not in nxt.casefold()
    assert "payment_type" in nxt.casefold() or "payment" in nxt.casefold()


def test_regime_shift_wide_ci_forecast_suppression_and_sla_review_tests(tmp_path: Path):
    # Ramp-up then flat plateau across 15 months
    dates = pd.date_range("2024-01-01", periods=15, freq="MS")
    vals = [100, 150, 220, 310, 420, 560, 720, 900, 1000, 1010, 1005, 1012, 1008, 1010, 1015]
    rows = []
    for d, v in zip(dates, vals):
        rows.append({"order_date": d, "revenue": float(v), "order_id": f"o-{d}", "category": "Electronics" if v > 500 else "Books"})
    df = pd.DataFrame(rows)
    ts = build_timeseries(df, Fields(date="order_date", metric="revenue", order="order_id", metric_agg="sum"))
    assert ts.get("regime_shift") is not None
    assert ts["regime_shift"]["type"] == "plateau"

    # Wide-CI oscillating series suppressed in QA and analyze()
    ts_wide = build_timeseries(
        pd.DataFrame({
            "order_date": pd.date_range("2024-01-01", periods=12, freq="MS"),
            "revenue": [500, 900, 300, 1200, 400, 1000, 350, 1150, 420, 1050, 380, 1180],
            "order_id": [f"w-{i}" for i in range(12)],
        }),
        Fields(date="order_date", metric="revenue", order="order_id", metric_agg="sum"),
    )
    fc = forecast_timeseries(ts_wide, Fields(date="order_date", metric="revenue", metric_agg="sum"))
    assert fc.get("suppressed") is True

    # QA fails if a wide-CI forecast leaks into analysis_summary.json with available=True
    (tmp_path / "analysis_summary.json").write_text(
        json.dumps({"forecast": {"available": True, "forecast": [{"period": "Forecast +1M", "value": 955_000, "ci_lower": 0, "ci_upper": 1_910_000}]}}),
        encoding="utf-8",
    )
    assert _check_forecast_ci_integrity(tmp_path)

    # SLA breach vs average_review_score test produces Welch & Mann-Whitney stats
    rng = np.random.default_rng(42)
    n = 120
    sla_df = pd.DataFrame({
        "sla_breach": np.r_[np.zeros(90, dtype=int), np.ones(30, dtype=int)],
        "delivery_delay_days": np.r_[rng.normal(-5, 3, 90), rng.normal(7, 4, 30)],
        "average_review_score": np.r_[rng.normal(4.5, 0.5, 90), rng.normal(2.1, 1.0, 30)],
        "freight_value": rng.uniform(10, 40, n),
        "gmv": rng.uniform(50, 200, n),
        "item_count": rng.integers(1, 3, n),
        "customer_state": rng.choice(["SP", "RJ"], n),
    })
    drv = analyze_delivery_drivers(sla_df)
    rev_tests = [t for t in drv["statistical_tests"] if t.get("driver") == "average_review_score"]
    assert {t["test"] for t in rev_tests} >= {"welch_t_test", "mann_whitney_u"}


def test_multitable_router_and_ollama_low_vram_exclusion(monkeypatch):
    import agent.api as api
    import agent.llm_router as router
    from agent.config import Settings

    settings = Settings(_env_file=None, gemini_api_key="g", groq_api_key="gr", cloudflare_api_key="c", cloudflare_account_id="acc", openrouter_api_key="or")
    multi_ctx = json.dumps({
        "registered_duckdb_view_names": ["active_dataset", "olist_orders_dataset", "olist_order_items_dataset"],
        "tables": [{"name": "olist_orders_dataset"}, {"name": "olist_order_items_dataset"}],
    })
    assert router._context_is_multi_table(multi_ctx) is True
    assert router._is_low_vram_ollama_model(Settings(_env_file=None, ollama_chat_model="qwen2.5:3b")) is True
    mt_order = router._provider_order(settings, {}, ask_ai=True, task="multi_table_sql")
    assert mt_order[:3] == ["gemini", "groq", "openrouter"]
    assert api._ask_repairable_duckdb_error(Exception('Binder Error: Ambiguous reference to column name "order_id"')) is True
