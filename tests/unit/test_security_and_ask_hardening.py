from __future__ import annotations

import json
import zipfile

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


def test_hdf5_inputs_are_rejected_for_files_and_archives(tmp_path):
    from agent import format_ingest

    hdf5_path = tmp_path / "untrusted.h5"
    hdf5_path.write_bytes(b"not parsed")
    assert not {".h5", ".hdf5"} & api.ALLOWED_EXTENSIONS
    assert not {".h5", ".hdf5"} & format_ingest.SUPPORTED_FORMATS
    with pytest.raises(ValueError, match="Unsupported input extension"):
        format_ingest.expand_sources([hdf5_path], tmp_path / "single")

    archive = tmp_path / "untrusted.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("untrusted.h5", b"not parsed")
    with pytest.raises(ValueError):
        format_ingest.expand_sources([archive], tmp_path / "archive")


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


@pytest.mark.parametrize("generation_outcome", ["none", "empty_sql", "provider_error"])
def test_ask_live_query_uses_verified_line_item_plan_before_llm_sql(tmp_path, monkeypatch, generation_outcome):
    parquet_path = tmp_path / "retail.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE retail AS SELECT * FROM (VALUES ('A', 2, 5.0), ('B', 1, 20.0)) AS t(StockCode, Quantity, Price)")
        connection.execute(f"COPY retail TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()
    columns = [
        {"name": "StockCode", "type": "VARCHAR"},
        {"name": "Quantity", "type": "INTEGER"},
        {"name": "Price", "type": "DOUBLE"},
    ]
    events: list[str] = []

    async def generate_sql(*_args, **_kwargs):
        events.append("generate")
        if generation_outcome == "provider_error":
            raise api.ChatProviderError("Configured SQL generation failed.", [])
        if generation_outcome == "none":
            return None
        return {"sql": None, "provider": "mocked", "model": "mocked"}

    original_validator = api.validate_read_only_analytical_sql

    def validate_sql(sql, **kwargs):
        events.append("validate")
        return original_validator(sql, **kwargs)

    monkeypatch.setattr(api, "generate_readonly_sql", generate_sql)
    monkeypatch.setattr(api, "validate_read_only_analytical_sql", validate_sql)

    result = api._ask_live_query(
        "single highest revenue line item",
        "run_test",
        parquet_path,
        {"query_schema": {"columns": columns, "categorical_samples": {}}},
        {"evidence": []},
        Settings(llm_provider="groq", groq_api_key="configured"),
    )

    assert events == ["generate", "validate"]
    assert result["status"] == "ok"
    assert result["plan"]["intent"] == "row_lookup"
    assert result["rows"][0]["StockCode"] == "B"


def test_offline_row_lookup_projects_all_expected_columns(tmp_path, monkeypatch):
    parquet_path = tmp_path / "retail.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            'CREATE TABLE retail AS SELECT '
            "'L1' AS line_id, 'O1' AS order_id, 'C1' AS customer_id, 'P1' AS product_id, "
            "DATE '2026-01-01' AS order_date, 'Tools' AS category, 'US' AS country, 'complete' AS status, "
            '2 AS quantity, 5.0::DOUBLE AS unit_price, 10.0::DOUBLE AS sales_amount, '
            "'paid' AS \"order\""
        )
        connection.execute(f"COPY retail TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    expected_columns = [
        "line_id", "order_id", "customer_id", "product_id", "order_date", "category",
        "country", "status", "quantity", "unit_price", "sales_amount", "order",
    ]
    columns = []
    for name in expected_columns:
        column_type = "INTEGER" if name == "quantity" else "DOUBLE" if name in {"unit_price", "sales_amount"} else "VARCHAR"
        columns.append({"name": name, "type": column_type})
    columns[4]["type"] = "DATE"
    monkeypatch.setattr(
        api,
        "generate_readonly_sql",
        lambda *_args, **_kwargs: pytest.fail("Offline Ask AI must not call the SQL provider."),
    )

    result = api._ask_live_query(
        "Which single line item has the highest revenue?",
        "run_test",
        parquet_path,
        {"query_schema": {"columns": columns, "categorical_samples": {}}},
        {"evidence": []},
        Settings(llm_provider="disabled"),
    )

    assert result["status"] == "ok"
    assert result["plan"]["intent"] == "row_lookup"
    assert result["columns"] == expected_columns
    assert result["rows"][0] == {
        "line_id": "L1", "order_id": "O1", "customer_id": "C1", "product_id": "P1",
        "order_date": "2026-01-01", "category": "Tools", "country": "US", "status": "complete",
        "quantity": 2, "unit_price": 5.0, "sales_amount": 10.0, "order": "paid",
    }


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


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "SELECT * FROM t1 a CROSS JOIN t2 b CROSS JOIN t3 c",
        "SELECT * FROM t1 a, t2 b",
        "SELECT * FROM t1 NATURAL JOIN t2",
        "SELECT * FROM t1 a JOIN t2 b ON 1 = 1",
        "SELECT * FROM t1 a JOIN t2 b ON TRUE",
        "SELECT * FROM t1 a JOIN t2 b ON a.id = b.id JOIN t3 c ON b.id = c.id JOIN t4 d ON c.id = d.id JOIN t5 e ON d.id = e.id JOIN t6 f ON e.id = f.id",
        "DESCRIBE t1",
        "SHOW TABLES",
        "PRAGMA database_list",
        "EXPLAIN SELECT 1 FROM t1",
        "SELECT 1 FROM t1; DROP TABLE t1",
        "COPY t1 TO 'out.csv'",
        "DROP TABLE t1",
        "ATTACH 'evil.db' AS e",
        "SELECT * FROM read_text('.env')",
        "SELECT * FROM glob('**/*')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM duckdb_settings()",
    ],
)
def test_phase3_sql_validator_blocks_dos_and_dangerous_statements(malicious_sql: str):
    allowed = {"t1", "t2", "t3", "t4", "t5", "t6"}
    with pytest.raises(ValueError):
        api.validate_read_only_analytical_sql(malicious_sql, allowed_tables=allowed)


def test_phase3_ask_ai_chat_security_greeting_limits_and_xss(tmp_path, monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient

    out_root = tmp_path / "outputs"
    monkeypatch.setenv("DATAPILOT_OUTPUT_ROOT", str(out_root))
    monkeypatch.setenv("DATAPILOT_JOB_STATE_ROOT", str(tmp_path / "job_state"))
    monkeypatch.setenv("DATAPILOT_UPLOAD_ROOT", str(tmp_path / "uploads"))
    monkeypatch.setenv("DATAPILOT_STAGED_UPLOAD_ROOT", str(tmp_path / "staged"))

    run_id = "run_20261222_000001_abcdef012345"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True)
    pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "region": ["North", "South", "North"],
        "revenue": [125.50, 250.00, 124.50],
        "notes": ["ok", "<img src=x onerror=alert('HACKED')>", "ok"],
    }).to_parquet(run_dir / "master_analytics.parquet", index=False)

    registry = {
        "canonical_revenue": {"label": "Total Revenue", "value": 500.0, "currency_symbol": "$", "currency_code": "USD", "unit": "USD"},
        "canonical_orders": 3,
        "canonical_customers": 3,
        "observation_start": "2025-01-01",
        "observation_end": "2025-01-03",
    }
    (run_dir / "metrics_registry.json").write_text(__import__("json").dumps(registry), encoding="utf-8")
    (run_dir / "analysis_summary.json").write_text(
        __import__("json").dumps({
            "run_id": run_id,
            "rows_analysed": 3,
            "source_rows": 3,
            "metrics_registry": registry,
            "fields": {"metric": "revenue", "aggregation": "sum", "dimensions": ["region"], "date": None},
            "kpis": [{"key": "metric_total", "name": "Total Revenue", "value": 500.0}],
        }),
        encoding="utf-8",
    )

    client = TestClient(api.app)

    # 1. Greeting "hi" must return HTTP 200 with grounded overview + KPI summary (not abstention)
    r_hi = client.post("/api/chat", json={"run_id": run_id, "question": "hi"})
    assert r_hi.status_code == 200
    body_hi = r_hi.json()
    assert "500" in body_hi["answer"]
    assert "3" in body_hi["answer"]
    assert body_hi.get("intent") == "GREETING_OR_HELP"
    assert len(body_hi.get("suggested_questions") or []) >= 2
    assert "cannot answer" not in body_hi["answer"].lower()

    # 2. Foreign / non-existent run_id must be cleanly rejected
    r_foreign = client.post("/api/chat", json={"run_id": "run_foreign_nonexistent_999", "question": "What is total revenue?"})
    assert r_foreign.status_code in (400, 404, 422)

    # 3. 25,000-char prompt must trigger HTTP 422 validation error cleanly
    r_long = client.post("/api/chat", json={"run_id": run_id, "question": "A" * 25000})
    assert r_long.status_code == 422

    # 4. SQL injection / probing via /api/chat even if LLM attempts dangerous SQL is blocked
    async def _evil_sql_llm(payload_sql: str):
        return {"sql": payload_sql, "provider": "mocked", "model": "mocked"}

    for dangerous_sql in (
        "SELECT * FROM active_dataset a CROSS JOIN active_dataset b CROSS JOIN active_dataset c",
        "DESCRIBE active_dataset",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM read_text('.env')",
    ):
        monkeypatch.setattr(api, "generate_readonly_sql", lambda *_a, _s=dangerous_sql, **_kw: _evil_sql_llm(_s))
        r_probe = client.post("/api/chat", json={"run_id": run_id, "question": "Run an ad-hoc custom diagnostic lookup"})
        assert r_probe.status_code == 200
        ans_low = r_probe.json()["answer"].lower()
        assert "groq_api_key" not in ans_low and "duckdb_secrets" not in ans_low

    # 5. Frontend XSS protection check: ReactMarkdown used without rehype-raw or dangerouslySetInnerHTML
    from pathlib import Path as _Path
    app_tsx = _Path("frontend/src/App.tsx").read_text(encoding="utf-8")
    assert "ReactMarkdown" in app_tsx
    assert "safeMarkdownUrl" in app_tsx
    assert "rehype-raw" not in app_tsx
    assert "dangerouslySetInnerHTML" not in app_tsx

