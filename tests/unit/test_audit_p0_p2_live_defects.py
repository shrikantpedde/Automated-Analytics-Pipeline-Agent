"""Regression suite covering all 11 P0-P2 live defects in DataPilot AI (dataset-agnostic)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

from agent import api
from agent.analyst_package.engine import phrase_label, pluralize_dim
from agent.chat_context import (
    build_pipeline_audit_evidence,
    context_with_question_evidence,
    format_deterministic_analyst_response,
)
from agent.domains.legacy_olist_adapter import plan_commerce_delivery_review as _plan_olist_delivery_review
from agent.governance import apply_governance_outputs
from agent.insights import action_chart_titles
from agent.llm import verify_numeric_claims
from agent.multi_pipeline import _render_numeric_distribution, infer_model_relationships
from agent.relational_analytics import run_hive_analytics
from agent.config import duckdb_connection_config


def test_p01_full_monthly_series_and_forecast_preserved_in_ask_context(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_p01"
    run_dir.mkdir()
    monthly_vals = [
        {"period": f"2016-{m:02d}", "value": 10000.0 + m * 500.0, "status": "complete"}
        for m in range(9, 13)
    ] + [
        {"period": f"2017-{m:02d}", "value": (1187458.12 if m == 11 else 250000.0 + m * 12000.0), "status": "complete"}
        for m in range(1, 13)
    ] + [
        {"period": f"2018-{m:02d}", "value": 420000.0 + m * 8000.0, "status": "complete"}
        for m in range(1, 9)
    ]
    (run_dir / "metrics_registry.json").write_text(
        json.dumps({
            "canonical_revenue": {"label": "GMV", "value": 13494400.74, "currency_code": "BRL", "currency_symbol": "R$"},
            "canonical_orders": {"label": "Eligible Orders", "value": 98207},
            "periods": {"grain": "month", "values": monthly_vals},
        }),
        encoding="utf-8",
    )
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({
            "source_rows": 99441,
            "rows_received": 99441,
            "rows_analyzed": 98207,
            "forecast": {
                "available": True,
                "method": "Holt-Winters",
                "grain": "month",
                "horizon": 3,
                "forecast": [
                    {"period": "2018-09", "value": 856300.0, "ci_lower": 790000.0, "ci_upper": 920000.0},
                    {"period": "2018-10", "value": 890100.0, "ci_lower": 815000.0, "ci_upper": 965000.0},
                    {"period": "2018-11", "value": 912400.0, "ci_lower": 830000.0, "ci_upper": 995000.0},
                ],
            },
        }),
        encoding="utf-8",
    )
    items = build_pipeline_audit_evidence(run_dir)
    monthly_item = next(i for i in items if i["label"] == "Monthly revenue time-series with peak and trough periods")
    assert len(monthly_item["facts"]["monthly_totals"]) == len(monthly_vals) == 24
    assert monthly_item["facts"]["peak_month"] == "2017-11"
    assert monthly_item["facts"]["peak_value"] == pytest.approx(1187458.12)

    forecast_item = next(i for i in items if i["label"] == "Deterministic time-series forecast and projections")
    assert len(forecast_item["facts"]["forecast"]) == 3
    assert forecast_item["facts"]["forecast"][0]["value"] == pytest.approx(856300.0)

    scope_item = next(i for i in items if i["label"] == "Population scope and cleaning vs outlier retention")
    assert scope_item["facts"]["raw_source_rows"] == 99441
    assert scope_item["facts"]["eligible_analyzed_rows"] == 98207
    assert scope_item["facts"]["outlier_rows_excluded"] == 0

    serialized = context_with_question_evidence(
        {"summary": {"monthly_series": monthly_vals, "forecast": forecast_item["facts"]["forecast"]}},
        {"evidence": items},
    )
    assert len(serialized) <= 5536
    assert "2017-11" in serialized
    assert "1187458.12" in serialized
    assert "856300.0" in serialized


def test_p02_verifier_derived_currency_diffs_and_clean_mom_fallback() -> None:
    facts = {
        "currency": {"code": "BRL", "symbol": "R$"},
        "evidence": [
            {"label": "Monthly revenue", "facts": {"rows": [{"period": "2018-04", "value": 120750.07}, {"period": "2018-05", "value": 100000.00}]}}
        ],
    }
    assert verify_numeric_claims("Revenue fell by R$ 20,750.07 month-over-month.", facts) is True

    # Verify strictness against false matches (e.g. 20.0 / 0.02 = 1000 must still reject 999.99)
    strict_facts = {"evidence": [{"label": "Base", "facts": {"a": 20.0, "b": 0.02}}]}
    assert verify_numeric_claims("Metric value is 999.99.", strict_facts) is False

    # Deterministic formatter must render currency deltas as currency (never +69,885.40%) and humanize dimension
    formatted = format_deterministic_analyst_response(
        "Which customer_state had the biggest MoM change?",
        query_result={
            "columns": ["customer_state", "mom_change", "mom_change_pct"],
            "rows": [["SP", 69885.40, 12.5], ["RJ", -20750.07, -4.1]],
        },
        query_plan={
            "intent": "top_n",
            "dimension": "customer_state",
            "unit_hint": "BRL",
            "unit_hints": {"mom_change": "currency", "mom_change_pct": "percent"},
        },
        evidence_id="EV-1",
    )
    assert formatted is not None
    assert "Customer State" in formatted
    assert "`Segment`" not in formatted
    assert "R$ +69,885.40" in formatted
    assert "R$ -20,750.07" in formatted
    assert "69,885.40%" not in formatted
    assert "+12.50%" in formatted


def test_p03_governance_masks_final_analytics_dataset_csv(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_p03"
    run_dir.mkdir()
    df = pd.DataFrame({
        "customer_id": ["3ce436f183e68e07877b285a838db11a", "9a12b34c56d78e9012f345a678b9012c"],
        "email": ["alice@example.com", "bob@example.com"],
        "revenue": [125.50, 240.00],
    })
    df.to_csv(run_dir / "master_analytics.csv", index=False)
    df.to_csv(run_dir / "final_analytics_dataset.csv", index=False)

    apply_governance_outputs(run_dir, run_id="run_p03", input_files=[], master_csv="master_analytics.csv")

    master_out = pd.read_csv(run_dir / "master_analytics.csv")
    final_out = pd.read_csv(run_dir / "final_analytics_dataset.csv")
    assert "alice@example.com" not in final_out["email"].astype(str).tolist()
    assert final_out["customer_id"].astype(str).tolist() == ["3ce436f183e68e07877b285a838db11a", "9a12b34c56d78e9012f345a678b9012c"]
    assert final_out["email"].tolist() == master_out["email"].tolist()
    assert final_out["customer_id"].tolist() == master_out["customer_id"].tolist()


def test_p04_sla_delivery_review_uses_canonical_timestamp_denominator() -> None:
    con = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        con.execute(
            """
            CREATE TABLE orders (
                order_id VARCHAR, order_status VARCHAR,
                order_delivered_customer_date TIMESTAMP, order_estimated_delivery_date TIMESTAMP
            );
            INSERT INTO orders VALUES
                ('o1', 'delivered', TIMESTAMP '2018-01-10', TIMESTAMP '2018-01-08'),
                ('o2', 'delivered', TIMESTAMP '2018-01-05', TIMESTAMP '2018-01-08'),
                ('o3', 'delivered', TIMESTAMP '2018-01-06', TIMESTAMP '2018-01-08'),
                ('o4', 'canceled',  TIMESTAMP '2018-01-20', TIMESTAMP '2018-01-08');
            CREATE TABLE reviews (order_id VARCHAR, review_score DOUBLE);
            INSERT INTO reviews VALUES ('o1', 2.0), ('o1', 3.0), ('o2', 5.0), ('o3', 4.0), ('o4', 1.0);
            """
        )
        schemas = [
            {
                "name": "orders",
                "columns": [
                    {"name": "order_id"}, {"name": "order_status"},
                    {"name": "order_delivered_customer_date"}, {"name": "order_estimated_delivery_date"},
                ],
            },
            {"name": "reviews", "columns": [{"name": "order_id"}, {"name": "review_score"}]},
        ]
        plan = _plan_olist_delivery_review("How does late delivery affect review score and SLA?", schemas)
        assert plan is not None
        res = con.execute(plan["sql"]).fetchall()
        cols = [d[0] for d in con.description]
        assert "Orders with Dates" in cols
        assert "Share of Timestamped Orders (%)" in cols
        by_status = {row[0]: dict(zip(cols, row)) for row in res}
        assert set(by_status.keys()) == {"Late", "On time"}
        # o4 canceled is excluded -> 1 Late + 2 On Time = 3 orders total; o1 duplicated review averages 2.5
        assert by_status["Late"]["Orders with Dates"] == 1
        assert by_status["On time"]["Orders with Dates"] == 2
        assert by_status["Late"]["Share of Timestamped Orders (%)"] == pytest.approx(33.33, abs=0.01)
        assert by_status["Late"]["Average Review Score"] == pytest.approx(2.5)
    finally:
        con.close()


def test_p11_drilldown_endpoint_filters_and_csv_formula_safe(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    run_id = "run_20261211_120001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    pd.DataFrame({
        "order_date": ["2017-10-15", "2017-11-15", "2017-12-01", "2018-02-01"],
        "country": ["UK", "UK", "DE", None],
        "note": ["ok", "=SUM(A1)", "ok", "ok"],
        "revenue": [50.0, 120.0, 80.0, 40.0],
    }).to_csv(run_dir / "master_analytics.csv", index=False)
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({"exports_status": "completed", "rows_analysed": 4, "source_rows": 4}),
        encoding="utf-8",
    )
    (run_dir / "analyst_package_status.json").write_text(
        json.dumps({"status": "completed", "qa_audit": {"overall": "PASS", "checks": {}}}),
        encoding="utf-8",
    )
    (run_dir / "dashboard_payload.json").write_text(
        json.dumps({
            "model": {
                "available": True,
                "date_key": "order_date",
                "dim_keys": {"country": "country"},
                "records": {"columns": ["order_date", "country", "note", "revenue"]},
            }
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        api,
        "_cached_dashboard_model",
        lambda *_args, **_kwargs: {
            "available": True,
            "date_key": "order_date",
            "dim_keys": {"country": "country"},
            "records": {"columns": ["order_date", "country", "note", "revenue"]},
        },
    )
    client = TestClient(api.app)

    resp = client.get(
        f"/api/runs/{run_id}/drilldown",
        params={"date_from": "2017-11-01", "date_to": "2018-10-31", "filters": json.dumps({"country": ["UK"]})},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_rows"] == 1
    assert body["rows"][0][0].startswith("2017-11-15")
    assert body["rows"][0][1] == "UK"

    csv_resp = client.get(
        f"/api/runs/{run_id}/drilldown",
        params={"date_from": "2017-11-01", "date_to": "2018-10-31", "filters": json.dumps({"country": ["UK"]}), "format": "csv"},
    )
    assert csv_resp.status_code == 200
    assert "'=SUM(A1)" in csv_resp.text


def test_p12_infer_model_relationships_dedupes_and_infers_true_cardinalities() -> None:
    con = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        con.execute(
            """
            CREATE TABLE clean_fact (order_id VARCHAR, customer_id VARCHAR, category_id VARCHAR);
            INSERT INTO clean_fact VALUES
                ('o1', 'c1', 'cat1'),
                ('o2', 'c2', 'cat1'),
                ('o3', 'c3', 'cat2');
            CREATE TABLE clean_customers (customer_id VARCHAR, state VARCHAR);
            INSERT INTO clean_customers VALUES ('c1', 'SP'), ('c2', 'RJ'), ('c3', 'MG');
            CREATE TABLE clean_categories (category_id VARCHAR, category_name VARCHAR);
            INSERT INTO clean_categories VALUES ('cat1', 'Tech'), ('cat2', 'Home');
            """
        )
        clean_tables = {"fact": "clean_fact", "customers": "clean_customers", "categories": "clean_categories"}
        profiles: dict[str, dict] = {
            "fact": {
                "row_count": 3,
                "columns": [
                    {"name": "order_id", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 3},
                    {"name": "customer_id", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 3},
                    {"name": "category_id", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 2},
                ],
            },
            "customers": {
                "row_count": 3,
                "columns": [
                    {"name": "customer_id", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 3},
                    {"name": "state", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 3},
                ],
            },
            "categories": {
                "row_count": 2,
                "columns": [
                    {"name": "category_id", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 2},
                    {"name": "category_name", "type": "VARCHAR", "null_pct": 0.0, "distinct_count": 2},
                ],
            },
        }
        rels = infer_model_relationships(con, clean_tables, profiles, "fact")
        pairs = [frozenset(((r["fromTable"], tuple(r["fromColumns"])), (r["toTable"], tuple(r["toColumns"])))) for r in rels]
        assert len(pairs) == len(set(pairs)), f"Duplicate bidirectional relationships returned: {rels}"
        by_target = {r["toTable"]: r for r in rels if r["fromTable"] == "fact"}
        assert by_target["customers"]["cardinality"] == "one-to-one"
        assert by_target["categories"]["cardinality"] == "many-to-one"
    finally:
        con.close()


def test_p13_measure_summary_sql_matches_six_columns(tmp_path: Path) -> None:
    pq = tmp_path / "data.parquet"
    pd.DataFrame({"order_id": ["o1", "o2", "o3"], "gmv": [10.0, 20.0, 60.0], "state": ["SP", "SP", "RJ"]}).to_parquet(pq, index=False)
    res = run_hive_analytics(pq, tmp_path, preferred_metric="gmv", preferred_agg="sum")
    sql_entries = res.get("queries") or []
    summary_q = next(q for q in sql_entries if "measure_summary" in str(q.get("name", "")) or "observed_rows" in str(q.get("sql", "")))
    sql_text = summary_q["sql"]
    for alias in ("observed_rows", "total", "average", "median", "minimum", "maximum"):
        assert f"AS {alias}" in sql_text
    assert "MEDIAN(" in sql_text and "AS minimum" not in sql_text.splitlines()[0]
    assert set(summary_q["columns"]) == {"observed_rows", "total", "average", "median", "minimum", "maximum"}


def test_p21_discrete_chart_renders_clean_bar_png() -> None:
    png_bytes = _render_numeric_distribution({
        "name": "review_score",
        "median": 5.0,
        "q1": 4.0,
        "q3": 5.0,
        "sample": [1, 2, 3, 4, 5, 5, 5, 4, 5],
    })
    assert png_bytes.startswith(b"\x89PNG")


def test_p22_xlsx_preview_skips_cover_and_humanizes_acronyms(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("openpyxl")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from openpyxl import Workbook

    run_id = "run_20261211_120002"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    wb = Workbook()
    cover = wb.active
    cover.title = "Cover"
    cover.append([None, None, None])
    cover.append(["Executive Report"])
    summary = wb.create_sheet("KPI_Summary")
    summary.append(["Metric", "Value", "Notes"])
    summary.append(["GMV", "13494400.74", "Eligible"])
    summary.append(["Orders", "98207", "Delivered/Invoiced"])
    wb.save(run_dir / "test_wb.xlsx")
    (run_dir / "analyst_package_status.json").write_text(
        json.dumps({"status": "completed", "qa_audit": {"overall": "PASS", "checks": {}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    resp = TestClient(api.app).get(f"/api/runs/{run_id}/preview/test_wb.xlsx")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sheet_name"] == "KPI_Summary"
    assert data["columns"] == ["Metric", "Value", "Notes"]
    assert data["total_rows"] == 2
    assert data["available_sheets"] == ["Cover", "KPI_Summary"]

    assert phrase_label("gmv") == "GMV"
    assert pluralize_dim("payment_methods") == "payment methods"
    titles = action_chart_titles({"trend": {"direction": "up", "magnitude_pct": 12.5}}, {}, metric_column="gmv")
    assert "GMV" in titles["trend"] and "gmv" not in titles["trend"]
