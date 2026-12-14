"""Regression tests for P0-P3 universal Senior/Lead Data Analyst audit fixes."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from agent.analyst_package.engine import (
    Fields,
    analyze,
    detect_fields,
    feature_importance,
    forecast_timeseries,
    hypothesis_tests,
)
from agent.analyst_package.status_schema import AnalystPackageStatus, ensure_status_contract
from agent.chat_context import missing_schema_capability, plan_deterministic_analytical_sql
from agent.format_ingest import csv_identifier_type_overrides, detect_delimiter, preflight_csv
from agent.governance import apply_governance_outputs
from agent.llm import build_strategic_prompts
from agent.multi_pipeline import detect_joins, key_like, make_clean_table, run_pipeline
from agent.semantic_profile import is_order_eligibility_applicable, resolve_semantic_contract
from src.analytics_guardrails import classify_column_role
from src.cleaning import is_date_like_column


def test_p0_1_failed_status_contract_is_always_valid(tmp_path: Path):
    minimal = {"status": "failed", "warnings": ["Hostile file crashed early."]}
    normalized = ensure_status_contract(minimal, run_dir=tmp_path, run_id="run-hostile", elapsed_seconds=-2.5)
    validated = AnalystPackageStatus.model_validate(normalized)
    assert validated.status == "failed"
    assert validated.run_id == "run-hostile"
    assert validated.seconds >= 0.0
    assert "analyst_package_status.json" in validated.files
    assert validated.verification.invalid == {}
    assert validated.verification.missing == []


def test_p0_3_and_p0_4_semantic_contract_and_domain_gated_eligibility():
    columns = [
        {"name": "subscriber_id", "type": "VARCHAR"},
        {"name": "signup_date", "type": "TIMESTAMP"},
        {"name": "customer_status", "type": "VARCHAR"},
        {"name": "mrr", "type": "DOUBLE"},
        {"name": "state", "type": "VARCHAR"},
        {"name": "lat", "type": "DOUBLE"},
        {"name": "lon", "type": "DOUBLE"},
        {"name": "temperature_c", "type": "DOUBLE"},
    ]
    assert is_order_eligibility_applicable(columns, domain="saas") is False
    assert is_order_eligibility_applicable([
        {"name": "order_id", "type": "VARCHAR"},
        {"name": "order_status", "type": "VARCHAR"},
    ], domain="ecommerce") is True

    saas_profile = {
        "domain": "saas",
        "primary_metric": "mrr",
        "columns": [
            {"name": "mrr", "dtype": "DOUBLE", "role": "metric", "semantic_role": "metric", "aggregation": "sum"},
            {"name": "lat", "dtype": "DOUBLE", "role": "geolocation_coordinate", "semantic_role": "geolocation_coordinate", "aggregation": "mean"},
            {"name": "temperature_c", "dtype": "DOUBLE", "role": "metric", "semantic_role": "physical_measurement", "aggregation": "mean"},
        ],
    }
    contract = resolve_semantic_contract(saas_profile, columns, domain="saas")
    assert contract["metric"] == "mrr"
    assert contract["metric_agg"] == "sum"
    assert contract["entity_col"] == "subscriber_id"

    df = pd.DataFrame({
        "lat": [37.7, 40.7, 34.0, 41.8] * 10,
        "lon": [-122.4, -74.0, -118.2, -87.6] * 10,
        "temperature_c": [21.5, 22.1, 19.8, 20.4] * 10,
        "region": ["West", "East", "West", "Central"] * 10,
    })
    fields, _ = detect_fields(df, hints={"metric": "temperature_c", "metric_agg": "mean"})
    assert fields.metric == "temperature_c"
    assert fields.metric_agg == "mean"
    assert "lat" not in fields.measures
    assert "lon" not in fields.measures


def test_p1_1_csv_leading_banner_semicolon_cp1252_and_leading_zeros(tmp_path: Path):
    raw_csv = tmp_path / "hostile_export.csv"
    content = (
        "# Confidential ERP Export\r\n"
        "Generated on: 2025-03-01;;;\r\n"
        "zip_code;cust_fk;amount_eur;invoice_date\r\n"
        "02139;1001;€1.234,50;15/01/2025\r\n"
        "00420;1002;€950,25;2025-02-01\r\n"
    )
    raw_csv.write_bytes(content.encode("cp1252"))
    assert detect_delimiter(raw_csv) == ";"
    overrides = csv_identifier_type_overrides(raw_csv, ";", encoding="cp1252")
    assert overrides.get("zip_code") == "VARCHAR"

    staged, report = preflight_csv(raw_csv, tmp_path / "staging")
    assert report["delimiter"] == ";"
    assert report["skipped_banner_lines"] == 2
    first_line = staged.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("zip_code;cust_fk;amount_eur;invoice_date")


def test_p1_2_and_p1_3_numeric_sentinels_currency_dates_and_roles(tmp_path: Path):
    assert is_date_like_column("created_at") is True
    assert is_date_like_column("order_approved_at") is True
    assert is_date_like_column("created_by") is False
    assert is_date_like_column("purchase_amount") is False
    assert is_date_like_column("delivery_days") is False
    assert is_date_like_column("OverTime") is False
    assert classify_column_role("cust_fk") == "identifier"
    assert classify_column_role("latitude") == "geolocation_coordinate"

    con = duckdb.connect()
    try:
        con.execute(
            """
            CREATE TABLE raw_t AS SELECT * FROM (VALUES
                (1, '00101', '€95,000', '45', '15/01/2025'),
                (2, '00102', '€1.234,50', '(N/A)', '2025-02-10'),
                (3, '00103', '(N/A)', '12', '--'),
                (4, '00104', '(120.50)', '8', 'Mar 05, 2025'),
                (5, '00105', '€250.00', '15', '2025-04-01')
            ) AS v(__agent_source_row__, cust_fk, mrr, seats, billed_at)
            """
        )
        res = make_clean_table(con, "raw_t", "clean_t")
        dtypes = {c["name"]: c["type"].upper() for c in res["columns"]}
        assert any(t in dtypes["mrr"] for t in ("DOUBLE", "FLOAT"))
        assert any(t in dtypes["seats"] for t in ("DOUBLE", "FLOAT"))
        assert any(t in dtypes["billed_at"] for t in ("TIMESTAMP", "DATE"))
        assert res["raw_currency_hints"]["mrr"]["code"] == "EUR"
        vals = con.execute("SELECT mrr, seats FROM clean_t ORDER BY __agent_source_row__").fetchall()
        assert vals[0] == pytest.approx((95000.0, 45.0))
        assert vals[1][0] == pytest.approx(1234.50)
        assert vals[1][1] is None
        assert vals[2][0] is None
        assert vals[3][0] == pytest.approx(-120.50)
    finally:
        con.close()


def test_p2_1_multihop_fk_to_pk_and_sparse_refunds_join(tmp_path: Path):
    data_dir = tmp_path / "inputs"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    n_orders = 60
    pd.DataFrame({
        "order_id": [f"ORD-{i:04d}" for i in range(n_orders)],
        "cust_fk": [100 + (i % 10) for i in range(n_orders)],
        "order_date": pd.date_range("2024-01-01", periods=n_orders, freq="5D").strftime("%Y-%m-%d"),
        "revenue": np.round(rng.uniform(50.0, 500.0, n_orders), 2),
    }).to_csv(data_dir / "orders.csv", index=False)
    pd.DataFrame({
        "id": list(range(100, 110)),
        "seg_fk": [1 + (i % 3) for i in range(10)],
        "customer_region": ["North", "South", "West", "North", "East"] * 2,
    }).to_csv(data_dir / "customers.csv", index=False)
    pd.DataFrame({
        "segment_id": [1, 2, 3],
        "segment_tier": ["Enterprise", "Mid-Market", "SMB"],
    }).to_csv(data_dir / "segments.csv", index=False)
    # Sparse 10% refund rate (below 20% forward threshold, 100% matching reverse coverage)
    pd.DataFrame({
        "refund_id": [f"RF-{i}" for i in range(6)],
        "order_id": [f"ORD-{i:04d}" for i in range(6)],
        "refund_amount": [25.0] * 6,
    }).to_csv(data_dir / "refunds.csv", index=False)

    assert key_like("cust_fk") is True
    assert key_like("seg_fk") is True

    _ret = run_pipeline(data_dir, out_dir, use_ai=False)
    run_dir = Path(_ret["output_dir"])
    schema = json.loads((run_dir / "model_schema.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    pkg = json.loads((run_dir / "analyst_package_status.json").read_text(encoding="utf-8"))

    assert pkg["status"] == "completed"
    assert qa["overall"] == "PASS"
    assert summary["rows_analysed"] == n_orders
    rels = schema.get("masterTableRelationships") or []
    rel_edges = {(r["fromTable"], r["toTable"]) for r in rels}
    assert ("orders", "customers") in rel_edges
    assert ("customers", "segments") in rel_edges
    assert ("orders", "refunds") in rel_edges
    master = pd.read_csv(run_dir / "final_analytics_dataset.csv")
    assert len(master) == n_orders
    assert "segments_segment_tier" in master.columns
    assert "refunds_refund_amount" in master.columns


def test_p2_2_wired_stats_ml_forecast_and_fdr():
    rng = np.random.default_rng(11)
    n = 180
    segment = rng.choice(["A", "B", "C"], size=n, p=[0.4, 0.35, 0.25])
    attrition = np.where(
        (segment == "A") & (rng.random(n) < 0.7), "Yes",
        np.where(rng.random(n) < 0.15, "Yes", "No"),
    )
    df = pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(n)],
        "hire_date": pd.date_range("2022-01-01", periods=n, freq="5D"),
        "segment": segment,
        "monthly_hours": np.where(attrition == "Yes", rng.normal(210, 15, n), rng.normal(165, 12, n)),
        "salary": rng.normal(75000, 12000, n),
        "attrition": attrition,
    })
    ht_cat = hypothesis_tests(df, Fields(metric="attrition", dims=["segment"]), "segment")
    assert ht_cat.get("available") is True
    assert ht_cat["tests"][0]["test"] == "Chi-Square Test of Independence"

    f = Fields(metric="salary", metric_agg="sum", date="hire_date", dims=["segment", "attrition"], entity="employee_id")
    ht_bin = hypothesis_tests(df, f, "attrition")
    mw = next(t for t in ht_bin["tests"] if t["test"] == "Mann-Whitney U")
    assert mw["effect_size"] is not None

    clf = feature_importance(df, f, target_col="attrition")
    assert clf.get("available") is True
    assert clf.get("task_type") == "classification"
    assert "roc_auc" in (clf.get("validation") or {})

    analysis = analyze(df, hints={"metric": "salary", "metric_agg": "sum"}, semantic_profile={"domain": "hr"})
    assert analysis.hypothesis_tests.get("available") is True
    assert all("p_value_adjusted" in t for t in analysis.hypothesis_tests["tests"])
    assert analysis.feature_importance.get("available") is True or analysis.target_drivers.get("available") is True


def test_p3_1_and_p3_2_governance_dates_and_ask_ai_forecast_and_prompts(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame({
        "order_id": ["O1", "O2", "O3"],
        "order_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
        "revenue": [100.0, 200.0, 300.0],
    }).to_csv(run_dir / "master_analytics.csv", index=False)
    apply_governance_outputs(run_dir, run_id="gov-date-test", input_files=[])
    con = duckdb.connect()
    try:
        cols = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{(run_dir / 'master_analytics.parquet').as_posix()}')").fetchall()}
        assert "TIMESTAMP" in str(cols["order_date"]).upper() or "DATE" in str(cols["order_date"]).upper()
    finally:
        con.close()

    cols_meta = [{"name": "order_date", "type": "DATE"}, {"name": "revenue", "type": "DOUBLE"}]
    assert missing_schema_capability("Forecast next year's revenue beyond the observed data range.", cols_meta, has_forecast=True) is not None
    assert missing_schema_capability("What is the short-term revenue forecast?", cols_meta, has_forecast=True) is None

    compact_ctx = {
        "context": {
            "summary": {
                "forecast": {
                    "available": True,
                    "method": "Holt-Winters",
                    "grain": "M",
                    "forecast": [{"period": "Forecast +1M", "value": 1200.0, "ci_lower": 1000.0, "ci_upper": 1400.0, "method": "Holt-Winters"}],
                    "validation": {"holdout_periods": 2, "rmse": 45.0, "mape": 0.08},
                }
            }
        }
    }
    plan = plan_deterministic_analytical_sql("What is the revenue forecast?", cols_meta, compact_context=compact_ctx)
    assert plan is not None and plan.get("intent") == "forecast_summary"

    wide_facts = {
        "primary_revenue": {"label": "Total Revenue", "value": 12345.67},
        "rows_analysed": 500,
        "kpis": [{"name": "Total Revenue", "value": 12345.67}],
        "giant_unnecessary_blob": [{"text": "x" * 2000} for _ in range(30)],
    }
    _sys, user_prompt = build_strategic_prompts(wide_facts, "")
    assert "FACTS JSON:\n{}" not in user_prompt
    assert "12345.67" in user_prompt


def test_p3_3_na_region_preserved_and_unit_price_ranking(tmp_path: Path):
    from agent.semantic_profile import profile_dataset

    run_dir = tmp_path / "run_na"
    run_dir.mkdir()
    pd.DataFrame({
        "region": ["NA", "EMEA", "APAC", "NA"],
        "order_date": ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"],
        "sales": [100.0, 200.0, 300.0, 400.0],
    }).to_csv(run_dir / "master_analytics.csv", index=False)
    apply_governance_outputs(run_dir, run_id="gov-na-test", input_files=[])
    pq_df = pd.read_parquet(run_dir / "master_analytics.parquet")
    assert pq_df["region"].isna().sum() == 0
    assert set(pq_df["region"]) == {"NA", "EMEA", "APAC"}

    star_like = pd.DataFrame({
        "order_id": [f"O-{i}" for i in range(20)],
        "Unit Price": [19.75 + (i % 5) for i in range(20)],
        "sales_amount": [100.0 + i for i in range(20)],
    })
    prof = profile_dataset(star_like)
    assert prof.primary_metric == "sales_amount"
    by_name = {c.name: c for c in prof.columns}
    assert by_name["Unit Price"].semantic_role == "measure_ratio_or_rate"

    sc_like = pd.DataFrame({
        "warehouse": ["WH-1", "WH-2"] * 10,
        "sku": [f"SKU-{i % 4}" for i in range(20)],
        "units": [10 + i for i in range(20)],
        "stock_adjustment": [1, -1] * 10,
        "freight_cost": [25.0 + i for i in range(20)],
        "ship_date": pd.date_range("2025-01-01", periods=20, freq="D").strftime("%Y-%m-%d"),
    })
    assert profile_dataset(sc_like).domain == "supply_chain"
