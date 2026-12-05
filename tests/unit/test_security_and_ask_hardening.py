from __future__ import annotations

import json

import duckdb
from fastapi.testclient import TestClient
import pytest

from agent import api
from agent.config import Settings
from agent.chat_context import (
    execute_read_only_analytical_query,
    format_deterministic_analyst_response,
    plan_deterministic_analytical_sql,
    validate_read_only_analytical_sql,
)


def test_unknown_job_id_returns_404_even_when_a_run_exists(tmp_path, monkeypatch):
    output_root = tmp_path / "outputs"
    latest_run = output_root / "run_20261201_120000"
    latest_run.mkdir(parents=True)
    (latest_run / "quality_report.json").write_text(json.dumps({"tables": {}}), encoding="utf-8")
    (latest_run / "eda.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(api, "JOB_STATE_ROOT", tmp_path / "jobs")
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)

    response = TestClient(api.app).get("/api/jobs/unknown-job-id")

    assert response.status_code == 404
    assert "job was not found" in response.json()["detail"].lower()


def test_client_cannot_enable_pickle_loading_with_form_field(monkeypatch):
    monkeypatch.delenv("DATAPILOT_ALLOW_PICKLE", raising=False)
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)

    response = TestClient(api.app).post(
        "/api/uploads",
        files=[("files", ("trusted.pkl", b"not-a-pickle", "application/octet-stream"))],
        data={"allow_pickle": "true"},
    )

    assert response.status_code == 422
    assert "DATAPILOT_ALLOW_PICKLE" in response.json()["detail"]


def test_sql_sandbox_rejects_literal_relation_and_allows_keyword_columns(tmp_path):
    with pytest.raises(ValueError, match="unsupported relation|may read only"):
        validate_read_only_analytical_sql("SELECT 1 FROM '/etc/passwd' active_dataset")

    allowed = validate_read_only_analytical_sql(
        "SELECT export, call, use, set, load FROM active_dataset"
    )
    assert allowed.startswith("SELECT export, call, use, set, load")

    parquet_path = tmp_path / "export.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE sample AS SELECT 7 AS export")
        connection.execute(f"COPY sample TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    result = execute_read_only_analytical_query(
        parquet_path,
        "SELECT export FROM active_dataset",
        columns=[{"name": "export", "type": "INTEGER"}],
    )
    assert result["rows"] == [{"export": 7}]


def test_ask_refuses_telco_churn_when_active_schema_is_retail():
    retail_columns = [
        {"name": "StockCode", "type": "VARCHAR"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
        {"name": "InvoiceDate", "type": "TIMESTAMP"},
    ]

    plan = plan_deterministic_analytical_sql(
        "What is the Telco customer churn rate?",
        retail_columns,
    )

    assert plan is not None
    assert plan["intent"] == "schema_refusal"
    assert "churn or attrition outcome column" in plan["refusal"]
    assert "SUM(Price)" not in plan.get("sql", "")


def test_revenue_line_item_uses_quantity_times_price_without_grouping():
    columns = [
        {"name": "StockCode", "type": "VARCHAR"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
    ]

    plan = plan_deterministic_analytical_sql("single highest revenue line item", columns)

    assert plan["intent"] == "row_lookup"
    assert "ORDER BY (TRY_CAST(\"Quantity\" AS DOUBLE) * TRY_CAST(\"Price\" AS DOUBLE)) DESC" in plan["sql"]
    assert "SUM(" not in plan["sql"]


def test_ask_live_query_uses_verified_line_item_plan_before_llm_sql(tmp_path, monkeypatch):
    parquet_path = tmp_path / "retail.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE retail AS SELECT * FROM (VALUES ('A', 2, 5.0), ('B', 1, 20.0)) AS t(StockCode, Quantity, Price)")
        connection.execute(f"COPY retail TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()
    monkeypatch.setattr(api, "generate_readonly_sql", lambda *_args, **_kwargs: pytest.fail("The deterministic row plan should be used."))
    columns = [
        {"name": "StockCode", "type": "VARCHAR"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
    ]

    result = api._ask_live_query(
        "single highest revenue line item",
        "run_test",
        parquet_path,
        {"query_schema": {"columns": columns, "categorical_samples": {}}},
        {"evidence": []},
        Settings(llm_provider="groq", groq_api_key="configured"),
    )

    assert result["status"] == "ok"
    assert result["plan"]["intent"] == "row_lookup"
    assert result["rows"][0]["StockCode"] == "B"


def test_least_revenue_query_applies_ascending_order_and_year_filter():
    columns = [
        {"name": "Country", "type": "VARCHAR"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
        {"name": "InvoiceDate", "type": "TIMESTAMP"},
    ]

    plan = plan_deterministic_analytical_sql("Which country had the least revenue in 2011?", columns)

    assert plan["intent"] == "bottom_n"
    assert "ORDER BY sum_val ASC" in plan["sql"]
    assert "EXTRACT(YEAR FROM TRY_CAST(\"InvoiceDate\" AS TIMESTAMP)) IN (2011)" in plan["sql"]


def test_explicit_missing_dimension_does_not_fall_back_to_an_unrelated_group():
    columns = [
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
        {"name": "StockCode", "type": "VARCHAR"},
    ]

    plan = plan_deterministic_analytical_sql("Which country had the highest revenue?", columns)

    assert plan["intent"] == "schema_refusal"
    assert "country or nation column" in plan["refusal"]


def test_at_risk_customer_question_uses_customer_semantics_and_single_period_wording():
    columns = [
        {"name": "InvoiceDate", "type": "TIMESTAMP"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
        {"name": "StockCode", "type": "VARCHAR"},
    ]
    plan = plan_deterministic_analytical_sql("What about at-risk customers?", columns)
    assert plan["intent"] == "schema_refusal"
    assert "customer, client, account, or user identifier" in plan["refusal"]

    answer = format_deterministic_analyst_response(
        "Show a revenue trend",
        query_result={
            "columns": ["Period", "Records", "Total Revenue", "Avg Revenue", "Change (%)", "Share (%)"],
            "rows": [["2011", 4, 12.0, 3.0, None, 100.0]],
        },
        query_plan={"intent": "time_trend"},
    )
    assert "across 1 periods" not in answer
    assert "Only one period is available" in answer
