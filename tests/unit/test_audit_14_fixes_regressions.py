"""Targeted regressions covering the 14 pipeline, SQL, verifier, and UI backend fixes."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from agent import llm
from agent.analyst_package.engine import Analysis, Fields, build_recommendations, feature_importance
from agent.chat_context import validate_read_only_analytical_sql
from agent.config import duckdb_connection_config
from agent.format_ingest import csv_identifier_type_overrides
from agent.governance import _is_preserved_string_code
from agent.multi_pipeline import integerize_identifier_columns
from src.analytics_guardrails import compute_weighted_cohort_retention, detect_boundary_cutoffs
from src.features import analyze_delivery_drivers, score_rfm_quantiles


def test_rfm_frequency_domain_thresholds_never_promote_one_time_buyers() -> None:
    rows = [
        {"customer_key": f"c_{i}", "recency_days": (i % 60) + 1, "frequency": 1, "historical_clv_proxy": 50.0 + (i % 100)}
        for i in range(80)
    ] + [
        {"customer_key": f"c_r2_{i}", "recency_days": 5, "frequency": 2, "historical_clv_proxy": 300.0}
        for i in range(5)
    ] + [
        {"customer_key": f"c_r3_{i}", "recency_days": 3, "frequency": 3, "historical_clv_proxy": 500.0}
        for i in range(3)
    ] + [
        {"customer_key": f"c_r4_{i}", "recency_days": 1, "frequency": 4, "historical_clv_proxy": 900.0}
        for i in range(3)
    ]
    scored = score_rfm_quantiles(pd.DataFrame(rows))
    f1 = scored[scored["frequency"] == 1]
    assert set(f1["frequency_score"].unique()) == {1}
    assert not f1["segment"].isin(["Champions", "Loyal"]).any()
    assert set(f1["segment"].unique()).issubset({"New Customers", "Promising", "At Risk", "Hibernating"})
    assert set(scored.loc[scored["frequency"] == 2, "frequency_score"].unique()) == {3}
    assert set(scored.loc[scored["frequency"] == 3, "frequency_score"].unique()) == {4}
    assert set(scored.loc[scored["frequency"] >= 4, "frequency_score"].unique()) == {5}


def test_weighted_cohort_retention_excludes_sparse_and_right_censored_cohorts() -> None:
    cohort_long = pd.DataFrame([
        {"cohort_month": "2016-12", "month_index": 0, "active_customers": 1, "cohort_size": 1, "retention_rate": 1.0},
        {"cohort_month": "2016-12", "month_index": 1, "active_customers": 1, "cohort_size": 1, "retention_rate": 1.0},
        {"cohort_month": "2017-01", "month_index": 0, "active_customers": 1000, "cohort_size": 1000, "retention_rate": 1.0},
        {"cohort_month": "2017-01", "month_index": 1, "active_customers": 5, "cohort_size": 1000, "retention_rate": 0.005},
        {"cohort_month": "2017-02", "month_index": 0, "active_customers": 1000, "cohort_size": 1000, "retention_rate": 1.0},
        {"cohort_month": "2017-02", "month_index": 1, "active_customers": 4, "cohort_size": 1000, "retention_rate": 0.004},
        {"cohort_month": "2017-03", "month_index": 0, "active_customers": 500, "cohort_size": 500, "retention_rate": 1.0},
        {"cohort_month": "2017-03", "month_index": 1, "active_customers": 1, "cohort_size": 500, "retention_rate": 0.002},
    ])
    rate, meta = compute_weighted_cohort_retention(
        cohort_long,
        month_index=1,
        min_cohort_size=30,
        sparse_periods={"2016-12"},
        last_complete_period="2017-03",
    )
    assert rate == pytest.approx(9 / 2000)
    assert meta["eligible_cohorts"] == 2


def test_duckdb_connection_config_enforces_utc_timezone() -> None:
    con = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        ts = con.execute("SELECT CAST('2018-08-31T23:00:00Z'::TIMESTAMPTZ AS TIMESTAMP)").fetchone()[0]
        assert ts.year == 2018 and ts.month == 8 and ts.day == 31
    finally:
        con.close()


def test_interior_sparse_cutoff_flags_partial_days_low_median_and_zero_gap() -> None:
    periods = ["2016-09", "2016-10", "2016-11", "2016-12", "2017-01", "2017-02", "2017-03", "2017-04"]
    volumes = [2, 290, 0, 1, 787, 1718, 2617, 2377]
    active_days = [1, 8, 0, 1, 29, 28, 31, 30]
    flags, _ = detect_boundary_cutoffs(
        periods,
        volumes,
        threshold=0.15,
        baseline_periods=6,
        baseline_median=True,
        trailing_only=False,
        active_days=active_days,
        detect_interior_sparse=True,
    )
    assert flags[:4] == [True, True, True, True]
    assert flags[4:] == [False, False, False, False]


def test_zero_signal_ml_models_are_suppressed() -> None:
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame({
        "revenue": rng.normal(100.0, 20.0, n),
        "cat_a": rng.choice(["x", "y", "z"], n),
        "num_b": rng.normal(0.0, 1.0, n),
        "late_flag": rng.integers(0, 2, n),
    })
    res = feature_importance(df, Fields(metric="revenue"), target_col="revenue")
    assert res["available"] is False
    assert res["suppressed"] is True
    assert res["features"] == []
    assert "No statistically significant predictive relationship found" in res["reason"]

    driver_df = pd.DataFrame({
        "sla_breach": rng.integers(0, 2, 120),
        "freight_value": rng.uniform(5.0, 50.0, 120),
        "gmv": rng.uniform(20.0, 300.0, 120),
        "customer_state": rng.choice(["SP", "RJ", "MG"], 120),
    })
    dres = analyze_delivery_drivers(driver_df)
    if (dres.get("validation_auc") or 0) <= 0.55:
        assert dres.get("model_suppressed") is True
        assert dres["feature_importance"] == []


def test_recommendations_prioritize_sla_and_freight_over_payment_concentration() -> None:
    rng = np.random.default_rng(11)
    n = 200
    is_late = (np.arange(n) < 30).astype(int)
    df = pd.DataFrame({
        "gmv": np.full(n, 100.0),
        "freight_value": np.where(np.arange(n) < 100, 45.0, 10.0),
        "sla_breach": is_late,
        "average_review_score": np.where(is_late == 1, 2.5, 4.3),
        "payment_methods": np.where(np.arange(n) < 160, "credit_card", "boleto"),
    })
    seg_pay = pd.DataFrame({
        "records": [160, 40],
        "value": [16000.0, 4000.0],
        "share": [0.80, 0.20],
        "record_share": [0.80, 0.20],
        "avg_per_record": [100.0, 100.0],
        "index_vs_avg": [1.0, 1.0],
    }, index=["credit_card", "boleto"])
    analysis = Analysis(
        fields=Fields(metric="gmv"),
        n_rows=n,
        n_cols=df.shape[1],
        sampled=False,
        kpis=[],
        timeseries={},
        segments=[{"dim": "payment_methods", "table": seg_pay, "full": seg_pay, "n_segments": 2, "top1_share": 0.8, "top3_share": 1.0, "overall_avg": 100.0}],
        cross=[],
        dist={},
        corr={},
        customers={},
        missing=pd.DataFrame({"column": [], "missing": [], "missing_pct": []}),
        insights=[],
        recommendations=[],
        notes=[],
        totals={"metric_total": 20000.0, "records": n},
        analyzed_frame=df,
    )
    recs = build_recommendations(analysis)
    titles = [r["title"] for r in recs]
    assert any("SLA" in t or "late delivery" in t.lower() for t in titles)
    assert any("freight" in t.lower() for t in titles)
    assert not any("Protect and de-risk the top Payment Methods" in t for t in titles)


def test_schema_overrides_integerize_and_preserve_leading_zeros(tmp_path: Path) -> None:
    sample_csv = tmp_path / "items.csv"
    sample_csv.write_text(
        "order_id,order_item_id,payment_sequential,customer_zip_code_prefix\n"
        "abc123,1,1,01001\n"
        "abc123,2,2,09790\n",
        encoding="utf-8",
    )
    overrides = csv_identifier_type_overrides(sample_csv, ",")
    assert overrides.get("customer_zip_code_prefix") == "VARCHAR"
    assert overrides.get("order_id") == "VARCHAR"
    assert "order_item_id" not in overrides
    assert "payment_sequential" not in overrides
    assert _is_preserved_string_code("customer_zip_code_prefix") is True
    assert _is_preserved_string_code("order_item_id") is False

    con = duckdb.connect(":memory:", config=duckdb_connection_config())
    try:
        con.execute("CREATE TABLE items_t (order_item_id VARCHAR, customer_zip_code_prefix VARCHAR)")
        con.execute("INSERT INTO items_t VALUES ('1', '01001'), ('2', '09790'), ('21', '12345')")
        changed = integerize_identifier_columns(
            con,
            "items_t",
            [{"name": "order_item_id", "type": "VARCHAR"}, {"name": "customer_zip_code_prefix", "type": "VARCHAR"}],
        )
        assert changed == ["order_item_id"]
        types = {r[0]: r[1] for r in con.execute("DESCRIBE items_t").fetchall()}
        assert "BIGINT" in types["order_item_id"]
        assert "VARCHAR" in types["customer_zip_code_prefix"]
    finally:
        con.close()


def test_ask_ai_verifier_sla_pair_and_sql_fences() -> None:
    facts = {
        "evidence": [{
            "id": "E1",
            "label": "Verified delivery status vs review score comparison",
            "facts": {
                "delivery_review_rows": [
                    {"delivery_status": "Late Delivery", "average_review_score": 2.57, "late_rate": 0.0811},
                    {"delivery_status": "On Time", "average_review_score": 4.29},
                ],
            },
        }],
    }
    assert llm.unverified_numeric_claims(
        "Late deliveries average 2.57 stars vs 4.29 stars on time (8.11% late).",
        facts,
        allow_rounding=True,
    ) == []
    assert validate_read_only_analytical_sql("```sql\n-- check rows\nSELECT COUNT(*) FROM active_dataset;\n```") == "SELECT COUNT(*) FROM active_dataset"
    with pytest.raises(ValueError, match="Only SELECT or WITH"):
        validate_read_only_analytical_sql("DESCRIBE active_dataset")
