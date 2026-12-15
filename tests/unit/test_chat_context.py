from __future__ import annotations

import json

import duckdb
import pytest

from agent.chat_context import (
    MAX_CONTEXT_CHARS,
    build_variation_summary_sql,
    build_compact_dataset_context,
    context_with_question_evidence,
    execute_read_only_analytical_query,
    validate_read_only_analytical_sql,
)
from agent.relational_analytics import build_question_evidence


def _write_churn_parquet(path):
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            """CREATE TABLE customers AS SELECT * FROM (VALUES
                ('Female', 'Month-to-month', 'Yes'),
                ('Female', 'Month-to-month', 'Yes'),
                ('Female', 'One year', 'No'),
                ('Female', 'One year', 'No'),
                ('Male', 'Month-to-month', 'Yes'),
                ('Male', 'One year', 'No'),
                ('Male', 'One year', 'No'),
                ('Male', 'One year', 'No')
            ) AS t(Gender, Contract, Churn)"""
        )
        connection.execute(f"COPY customers TO '{path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()


def test_compact_context_includes_exact_categorical_counts_and_row_percentages(tmp_path):
    parquet_path = tmp_path / "customers.parquet"
    _write_churn_parquet(parquet_path)

    context = build_compact_dataset_context(parquet_path)["context"]
    gender_counts = next(values for column, values in context["categorical_top_values"] if column == "Gender")

    assert gender_counts == [["Female", 4, 50.0], ["Male", 4, 50.0]]


def test_question_evidence_includes_churn_rates_by_gender(tmp_path):
    parquet_path = tmp_path / "customers.parquet"
    _write_churn_parquet(parquet_path)

    result = build_question_evidence(parquet_path, "What is the churn rate per gender?")
    breakdown = next(
        item for item in result["evidence"]
        if item["label"] == "Churn target-rate breakdown by Gender"
    )
    groups = {item["segment"]: item for item in breakdown["facts"]["groups"]}

    assert groups["Female"]["positive_value"] == "Yes"
    assert groups["Female"]["positive_count"] == 2
    assert groups["Female"]["target_rate_pct"] == 50.0
    assert groups["Male"]["positive_count"] == 1
    assert groups["Male"]["target_rate_pct"] == 25.0


def test_question_evidence_falls_back_to_valid_unsummarized_schema_column(tmp_path):
    parquet_path = tmp_path / "codes.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            """CREATE TABLE codes AS SELECT * FROM (VALUES
                ('A-1', 'A-1'), ('A-1', 'B-2'), ('B-2', 'B-2')
            ) AS t(reference_code, region)"""
        )
        connection.execute(f"COPY codes TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    result = build_question_evidence(parquet_path, "What is the distribution of reference_code?")
    fallback = next(
        item for item in result["evidence"]
        if item["label"] == "Fallback exact count breakdown for reference_code"
    )

    assert fallback["facts"]["groups"] == [
        {"value": "A-1", "count": 2, "percent_of_rows": 66.6667},
        {"value": "B-2", "count": 1, "percent_of_rows": 33.3333},
    ]


@pytest.mark.parametrize("sql", [
    "DROP TABLE active_dataset",
    "DELETE FROM active_dataset",
    "ATTACH 'other.duckdb' AS other",
    "SELECT * FROM active_dataset; DROP TABLE active_dataset",
    "SELECT * FROM sibling_run",
    "SELECT * FROM active_dataset, sibling_run",
    "SELECT * FROM read_parquet('sibling.parquet')",
    "SELECT read_text('sibling.txt') FROM active_dataset",
    "SELECT 1 FROM (VALUES (1)) AS generated(value)",
    "WITH active_dataset AS (VALUES (1)) SELECT * FROM active_dataset",
])
def test_read_only_sql_validator_rejects_writes_and_non_active_sources(sql):
    with pytest.raises(ValueError):
        validate_read_only_analytical_sql(sql)


def test_read_only_sql_validator_allows_select_and_cte_over_active_table():
    sql = """WITH filtered AS (
        SELECT "Country", revenue FROM active_dataset WHERE revenue > 500
    )
    SELECT "Country", COUNT(*) AS order_count FROM filtered GROUP BY "Country" """

    assert validate_read_only_analytical_sql(sql) == sql.strip()


def test_read_only_duckdb_query_is_limited_and_run_local(tmp_path):
    active_path = tmp_path / "active.parquet"
    sibling_path = tmp_path / "sibling.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE active AS SELECT range AS value FROM range(55)")
        connection.execute("CREATE TABLE sibling AS SELECT 999 AS sibling_secret")
        connection.execute(f"COPY active TO '{active_path.as_posix()}' (FORMAT PARQUET)")
        connection.execute(f"COPY sibling TO '{sibling_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    result = execute_read_only_analytical_query(
        active_path,
        "SELECT value FROM active_dataset ORDER BY value",
    )

    assert len(result["rows"]) == 50
    assert result["rows"][0] == {"value": 0}
    assert result["rows"][-1] == {"value": 49}
    assert result["truncated"] is True
    assert "sibling_secret" not in str(result)


def test_read_only_duckdb_query_allows_standard_analytical_syntax(tmp_path):
    parquet_path = tmp_path / "telco.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("""CREATE TABLE customers AS SELECT * FROM (VALUES
            ('Month-to-month', 'Fiber optic', 'Yes', 10),
            ('Month-to-month', 'Fiber optic', 'No', 30),
            ('One year', 'DSL', 'Yes', 50)
        ) AS t("Contract", "InternetService", "Churn", tenure)""")
        connection.execute(f"COPY customers TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    result = execute_read_only_analytical_query(
        parquet_path,
        """SELECT ROUND(
            CAST(SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) AS DOUBLE) * 100.0 /
                NULLIF(COUNT(*) FILTER (
                    WHERE "Contract" = 'Month-to-month' AND "InternetService" = 'Fiber optic'
                ), 0),
            2
        ) AS churn_rate_pct, AVG(CAST(tenure AS DOUBLE)) AS avg_tenure
        FROM active_dataset
        WHERE "Contract" = 'Month-to-month' AND "InternetService" = 'Fiber optic'""",
    )

    assert result["rows"] == [{"churn_rate_pct": 50.0, "avg_tenure": 20.0}]


def test_high_cardinality_variation_query_returns_distribution_and_top_five(tmp_path):
    parquet_path = tmp_path / "retail.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("""CREATE TABLE retail AS SELECT * FROM (VALUES
            ('INV-001', 10.0), ('INV-001', 20.0),
            ('INV-002', 5.0), ('INV-002', 15.0),
            ('INV-003', 40.0), ('INV-004', 10.0),
            ('INV-005', 50.0), ('INV-006', 60.0)
        ) AS t(Invoice, revenue)""")
        connection.execute(f"COPY retail TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    sql = build_variation_summary_sql(
        "How does revenue vary by Invoice?",
        [
            {"name": "Invoice", "type": "VARCHAR"},
            {"name": "revenue", "type": "DOUBLE"},
        ],
    )
    assert sql is not None
    result = execute_read_only_analytical_query(parquet_path, sql)
    row = result["rows"][0]

    assert row["measure"] == "revenue"
    assert row["dimension"] == "Invoice"
    assert row["entity_count"] == 6
    assert row["minimum_entity_total"] == 10.0
    assert row["first_quartile_entity_total"] == 22.5
    assert row["median_entity_total"] == 35.0
    assert row["average_entity_total"] == 35.0
    assert row["third_quartile_entity_total"] == 47.5
    assert row["maximum_entity_total"] == 60.0
    assert row["standard_deviation_entity_total"] > 0
    top_five = json.loads(row["top_5_entities"])
    assert [entry["entity"] for entry in top_five] == [
        "INV-006", "INV-005", "INV-003", "INV-001", "INV-002",
    ]
    customer_sql = build_variation_summary_sql(
        "How does revenue vary by Customer ID?",
        [
            {"name": "Customer ID", "type": "BIGINT"},
            {"name": "revenue", "type": "DOUBLE"},
        ],
    )
    assert customer_sql is not None
    assert 'GROUP BY "Customer ID"' in customer_sql


def test_compact_context_and_read_only_query_support_cleaned_csv(tmp_path):
    csv_path = tmp_path / "cleaned_customers.csv"
    csv_path.write_text(
        "Contract,InternetService,Churn\n"
        "Month-to-month,Fiber optic,Yes\n"
        "Month-to-month,Fiber optic,No\n",
        encoding="utf-8",
    )

    context = build_compact_dataset_context(csv_path)
    result = execute_read_only_analytical_query(
        csv_path,
        """SELECT COUNT(*) FILTER (WHERE "Churn" = 'Yes') AS churned,
            COUNT(*) AS customers FROM active_dataset
            WHERE "Contract" = 'Month-to-month' AND "InternetService" = 'Fiber optic'""",
        columns=context["query_schema"]["columns"],
    )

    assert context["context"]["row_count"] == 2
    assert result["rows"] == [{"churned": 1, "customers": 2}]


def test_compact_context_hides_internal_agent_columns_by_default(tmp_path):
    parquet_path = tmp_path / "internal.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            "CREATE TABLE data AS SELECT 1 AS visible_metric, 'hidden' AS _agent_segment"
        )
        connection.execute(f"COPY data TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    context = build_compact_dataset_context(parquet_path)
    assert "_agent_segment" not in context["context"]["available_columns"]
    assert "_agent_segment" not in {
        column["name"] for column in context["query_schema"]["columns"]
    }
    query_result = execute_read_only_analytical_query(
        parquet_path,
        "SELECT * FROM active_dataset",
        columns=[{"name": "visible_metric", "type": "BIGINT"}],
    )
    assert query_result["columns"] == ["visible_metric"]
    assert query_result["rows"] == [{"visible_metric": 1}]

    internal_context = build_compact_dataset_context(
        parquet_path,
        include_internal_columns=True,
    )
    assert "_agent_segment" in {
        column["name"] for column in internal_context["query_schema"]["columns"]
    }


def test_context_keeps_live_query_result_when_evidence_is_capped():
    evidence = {
        "evidence": [
            {"id": f"E{index}", "label": f"Stored evidence {index}", "facts": {}}
            for index in range(1, 21)
        ] + [
            {
                "id": "E21",
                "label": "Live DuckDB analytical query result",
                "facts": {"rows": [{"order_count": 3}]},
            }
        ]
    }

    context = json.loads(context_with_question_evidence(
        {"available_columns": ["Country"]},
        evidence,
    ))

    labels = [item["label"] for item in context["question_evidence"]]
    assert len(labels) == 16
    assert "Live DuckDB analytical query result" in labels


@pytest.mark.parametrize(("status_code", "api_key"), [(413, "configured"), (429, "configured"), (429, "")])
def test_chat_returns_200_with_bounded_context_when_provider_fails(tmp_path, monkeypatch, status_code, api_key):
    from fastapi.testclient import TestClient

    from agent import api
    from agent.config import Settings
    from agent.llm_router import ChatProviderError

    run_id = "run_20261124_004137"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    try:
        columns = ", ".join(f"{index} AS field_{index}" for index in range(300))
        connection.execute(f"CREATE TABLE wide AS SELECT {columns}")
        connection.execute(f"COPY wide TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({"kpis": [{"name": "Verified records", "value": 2}]}),
        encoding="utf-8",
    )
    (run_dir / "relational_analysis.json").write_text("{}", encoding="utf-8")
    (run_dir / "model_schema.json").write_text("{}", encoding="utf-8")
    (run_dir / "profile.json").write_text(json.dumps({"tables": {}}), encoding="utf-8")

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(groq_api_key=api_key))
    monkeypatch.setattr(api, "llm_configuration_error", lambda _settings: None if api_key else "Missing Groq key")
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 1,
        "evidence": [{"id": "E1", "label": "Verified row count", "facts": {"row_count": 1}}],
    })

    async def provider_failure(_question, context, _settings):
        assert len(context) <= MAX_CONTEXT_CHARS
        raise ChatProviderError(f"upstream HTTP {status_code}", [{"status_code": status_code}])

    monkeypatch.setattr(api, "route_dataset_chat", provider_failure)
    monkeypatch.setattr(api, "answer_dataset_question", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("provider unavailable")))
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    response = TestClient(api.app).post(
        "/api/chat",
        json={"run_id": run_id, "question": "How many rows are there?"},
    )

    if api_key:
        assert response.status_code == 502
        assert response.json()["answer"] == ""
        assert response.json()["error"]["code"] == "llm_provider_error"
    else:
        assert response.status_code == 200
        assert response.json()["provider"] == "deterministic DuckDB fallback"
        assert "Row Count" in response.json()["answer"]
        assert "| 1 |" in response.json()["answer"]
        live_result = next(
            item for item in response.json()["evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        assert live_result["facts"]["rows"] == [{"row_count": 1}]
        assert response.json()["citations"] == [live_result["id"]]
