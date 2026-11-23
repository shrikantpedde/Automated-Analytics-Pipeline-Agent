from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import duckdb
from fastapi.testclient import TestClient
from agent import api
from agent.config import Settings
from agent import llm
from agent import llm_router
from agent.llm import LLMUpstreamError


def test_ask_api_requires_an_active_run():
    response = api.ask_dataset(api.AskRequest(question="How many rows?"))

    assert response.status_code == 409
    payload = json.loads(response.body)
    assert payload["answer"] == ""
    assert payload["citations"] == []
    assert payload["error"]["code"] == "no_active_run"
    assert "analyze a dataset" in payload["error"]["message"]


def test_ask_api_isolates_context_to_requested_run(tmp_path: Path, monkeypatch):
    active_run = "run_20261119_100000"
    sibling_run = "run_20261119_100001"
    active_dir = tmp_path / active_run
    sibling_dir = tmp_path / sibling_run
    active_dir.mkdir()
    sibling_dir.mkdir()
    (active_dir / "master_analytics.parquet").write_bytes(b"active")
    (sibling_dir / "master_analytics.parquet").write_bytes(b"sibling")
    (sibling_dir / "analysis_summary.json").write_text(
        json.dumps({"rows_analyzed": 999, "insight": "sibling-only leak"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))

    def evidence_for_run(parquet_path: Path, _question: str):
        if parquet_path.resolve().parent == active_dir.resolve():
            return {
                "row_count": 11,
                "evidence": [{"id": "E1", "label": "Active run evidence", "facts": {"row_count": 11}}],
            }
        return {
            "row_count": 999,
            "evidence": [{"id": "E1", "label": "Sibling run evidence", "facts": {"row_count": 999}}],
        }

    monkeypatch.setattr(api, "build_question_evidence", evidence_for_run)
    monkeypatch.setattr(api, "_cached_ask_dataset_context", lambda *_args: {"context": {
        "active_run_id": active_run,
        "available_columns": ["active_column"],
        "schema": [["active_column", "VARCHAR", 0]],
    }})
    monkeypatch.setattr(api, "build_pipeline_audit_evidence", lambda run_dir, **_kwargs: [
        {"label": "Active audit", "facts": {"source_rows": 11}},
    ] if run_dir.resolve() == active_dir.resolve() else [
        {"label": "Sibling audit", "facts": {"source_rows": 999}},
    ])

    captured_context = {}

    async def route_only_active(_question, context_json, _settings, **_kwargs):
        captured_context.update(json.loads(context_json))
        return {"answer": "The active run contains 11 rows [E1].", "provider": "groq", "model": "test"}

    monkeypatch.setattr(api, "route_dataset_chat", route_only_active)
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()

    response = api.ask_dataset(api.AskRequest(question="How many rows?", run_id=active_run))

    assert response["run_id"] == active_run
    assert response["evidence"][0]["facts"]["row_count"] == 11
    assert "sibling-only leak" not in json.dumps(captured_context)
    assert "999" not in json.dumps(captured_context)
    assert captured_context["active_run_id"] == active_run


def test_ask_api_explains_missing_llm_configuration(tmp_path: Path, monkeypatch):
    run_id = "run_20261115_101530"
    (tmp_path / run_id).mkdir()
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(llm_provider="disabled"))

    response = api.ask_dataset(api.AskRequest(question="Summarize the dataset", run_id=run_id))

    assert response.status_code == 503
    payload = json.loads(response.body)
    assert payload["error"]["code"] == "llm_not_configured"
    assert "LLM_PROVIDER" in payload["error"]["message"]


def test_ask_api_rejects_whitespace_only_question():
    response = api.ask_dataset(api.AskRequest(question="   ", run_id="run_20261115_101530"))

    assert response.status_code == 422
    payload = json.loads(response.body)
    assert payload["error"]["code"] == "invalid_question"
    assert "three non-space characters" in payload["error"]["message"]


def test_ask_api_returns_structured_upstream_model_errors(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_115500"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute("CREATE TABLE fact AS SELECT * FROM (VALUES ('o1', 120.0)) AS t(order_id, gmv)")
    connection.execute(f"COPY fact TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    connection.close()
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured",
    ))

    def reject_model(*_args, **_kwargs):
        raise LLMUpstreamError(
            "llm_model_unavailable",
            "Gemini API returned HTTP 404 NOT_FOUND: model is unavailable.",
            "gemini",
            status_code=404,
            reason="model is unavailable",
            attempts=[{"model": "gemini-3.8-flash", "status_code": 404, "reason": "model is unavailable"}],
        )

    monkeypatch.setattr(api, "answer_dataset_question", reject_model)
    response = api.ask_dataset(api.AskRequest(question="What is total GMV?", run_id=run_id))

    assert response.status_code == 502
    payload = json.loads(response.body)
    assert payload["answer"] == ""
    assert payload["citations"] == []
    assert payload["error"]["code"] == "llm_model_unavailable"
    assert payload["error"]["status_code"] == 404
    assert payload["error"]["reason"] == "model is unavailable"
    assert payload["error"]["attempts"][0]["model"] == "gemini-3.8-flash"
    assert "HTTP 404 NOT_FOUND" in payload["error"]["message"]


def test_legacy_gemini_model_normalizes_to_current_stable_model(monkeypatch):
    settings = Settings(llm_provider="gemini", llm_model="gemini-2.5-flash", gemini_api_key="configured")
    monkeypatch.setattr(llm, "_provider", lambda _settings: SimpleNamespace(name="gemini"))
    attempted_models = []

    def generate(_client, _system, _user, model):
        attempted_models.append(model)
        return json.dumps({"answer": "There is 1 row [E1]."})

    monkeypatch.setattr(llm, "_generate", generate)
    result = llm.answer_dataset_question(
        "How many rows are there?",
        {"row_count": 1, "evidence": [{"id": "E1", "facts": {"row_count": 1}}]},
        settings,
    )

    assert attempted_models == ["gemini-3.8-flash"]
    assert result["model"] == "gemini-3.8-flash"


@pytest.mark.parametrize("status_code", [400, 429])
def test_gemini_non_not_found_errors_do_not_retry_models(monkeypatch, status_code):
    settings = Settings(llm_provider="gemini", llm_model="gemini-2.5-flash", gemini_api_key="configured")
    monkeypatch.setattr(llm, "_provider", lambda _settings: SimpleNamespace(name="gemini"))
    attempted_models = []

    class ProviderFailure(Exception):
        def __init__(self, status):
            self.code = status
            self.status_code = status
            self.message = "upstream request rejected"
            self.status = SimpleNamespace(name="BAD_REQUEST" if status == 400 else "RESOURCE_EXHAUSTED")
            super().__init__(self.message)

    def reject(_client, _system, _user, model):
        attempted_models.append(model)
        raise ProviderFailure(status_code)

    monkeypatch.setattr(llm, "_generate", reject)

    with pytest.raises(LLMUpstreamError) as failure:
        llm.answer_dataset_question("What is the total?", {"evidence": []}, settings)

    assert failure.value.status_code == status_code
    assert attempted_models == ["gemini-3.8-flash"]


def test_answer_accepts_currency_rounding_and_grouped_citations(monkeypatch):
    settings = Settings(llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured")
    monkeypatch.setattr(llm, "_provider", lambda _settings: SimpleNamespace(name="gemini"))
    monkeypatch.setattr(
        llm,
        "_generate",
        lambda *_args, **_kwargs: json.dumps({"answer": "Total GMV: R$ 13,494,400.74 [E1, E2]."}),
    )
    evidence = {"evidence": [
        {"id": "E1", "facts": {"total": 13_494_400.740012063}},
        {"id": "E2", "facts": {"distinct_orders": 99_441}},
    ]}

    answer = llm.answer_dataset_question(
        "What is the total GMV?", evidence, settings,
    )

    assert answer["citations"] == ["E1", "E2"]


def test_gemini_uses_only_the_current_stable_model(monkeypatch):
    settings = Settings(llm_provider="gemini", llm_model="gemini-3.0-flash", gemini_api_key="configured")
    calls: list[str] = []

    class FakeGemini:
        name = "gemini"

        def generate(self, _system_prompt: str, _user_prompt: str, model: str) -> str:
            calls.append(model)
            return json.dumps({"answer": "Total GMV is 120. [E1]"})

    monkeypatch.setattr(llm, "_provider", lambda _settings: FakeGemini())
    evidence = {"evidence": [{"id": "E1", "facts": {"total": 120}}]}

    answer = llm.answer_dataset_question("What is total GMV?", evidence, settings)

    assert calls == ["gemini-3.8-flash"]
    assert answer["model"] == "gemini-3.8-flash"
    assert answer["citations"] == ["E1"]


@pytest.mark.parametrize(("status_code", "status", "reason", "error_code"), [
    (429, "RESOURCE_EXHAUSTED", "Quota exceeded for this project.", "llm_quota_exceeded"),
    (400, "INVALID_ARGUMENT", "The request was invalid.", "llm_provider_error"),
])
def test_gemini_non404_errors_do_not_try_fallback_models(monkeypatch, status_code, status, reason, error_code):
    class ClientError(Exception):
        def __init__(self):
            self.code = status_code
            self.status = status
            self.message = reason
            super().__init__(reason)

    settings = Settings(llm_provider="gemini", llm_model="gemini-2.5-flash", gemini_api_key="configured")
    calls: list[str] = []

    class RateLimitedGemini:
        name = "gemini"

        def generate(self, _system_prompt: str, _user_prompt: str, model: str) -> str:
            calls.append(model)
            raise ClientError()

    monkeypatch.setattr(llm, "_provider", lambda _settings: RateLimitedGemini())

    with pytest.raises(LLMUpstreamError) as raised:
        llm.answer_dataset_question(
            "How many distinct orders are in this dataset?",
            {"evidence": [{"id": "E1", "facts": {"distinct_orders": 99_441}}]},
            settings,
        )

    assert calls == ["gemini-3.8-flash"]
    assert raised.value.code == error_code
    assert raised.value.status_code == status_code
    assert raised.value.reason == reason


def test_single_metric_order_answer_passes_numeric_and_citation_validation(monkeypatch):
    settings = Settings(llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured")
    monkeypatch.setattr(llm, "_provider", lambda _settings: SimpleNamespace(name="gemini"))
    monkeypatch.setattr(
        llm,
        "_generate",
        lambda *_args, **_kwargs: json.dumps({"answer": "There are 99,441 distinct orders [E1]."}),
    )
    evidence = {"evidence": [{"id": "E1", "facts": {"distinct_orders": 99_441}}]}

    answer = llm.answer_dataset_question(
        "How many distinct orders are in this dataset?",
        evidence,
        settings,
    )

    assert answer["answer"] == "There are 99,441 distinct orders [E1]."
    assert answer["citations"] == ["E1"]


def test_ask_api_preserves_raw_client_error_status_and_reason(tmp_path: Path, monkeypatch):
    class ClientError(Exception):
        code = 429
        status = "RESOURCE_EXHAUSTED"
        message = "Quota exceeded for this project."

    run_id = "run_20261116_124000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute("CREATE TABLE fact AS SELECT 'o1' AS order_id, 120.0 AS gmv")
    connection.execute(f"COPY fact TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    connection.close()
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="gemini", llm_model="gemini-2.5-flash", gemini_api_key="configured",
    ))

    def fail_with_client_error(*_args, **_kwargs):
        raise ClientError("SDK error wrapper text")

    monkeypatch.setattr(api, "answer_dataset_question", fail_with_client_error)
    response = api.ask_dataset(api.AskRequest(
        question="How many distinct orders are in this dataset?", run_id=run_id,
    ))

    assert response.status_code == 502
    payload = json.loads(response.body)
    assert payload["error"]["status_code"] == 429
    assert payload["error"]["reason"] == "Quota exceeded for this project."
    assert "HTTP 429 RESOURCE_EXHAUSTED" in payload["error"]["message"]


def test_ask_api_reuses_evidence_for_normalized_question(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_020101"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "master_analytics.parquet").write_bytes(b"parquet fixture")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured",
    ))
    monkeypatch.setattr(api, "llm_configuration_error", lambda _settings: None)
    calls = 0

    def build_evidence(_path: Path, _question: str):
        nonlocal calls
        calls += 1
        return {"row_count": 3, "columns": [{"name": "order_id", "type": "VARCHAR"}],
                "evidence": [{"id": "E1", "label": "Dataset rows", "facts": {"row_count": 3}}]}

    monkeypatch.setattr(api, "build_question_evidence", build_evidence)
    monkeypatch.setattr(api, "answer_dataset_question", lambda *_args, **_kwargs: {
        "answer": "There are 3 rows [E1].", "provider": "gemini", "model": "gemini-3.8-flash", "citations": ["E1"],
    })
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()

    first = api.ask_dataset(api.AskRequest(question="How many rows are there?", run_id=run_id))
    second = api.ask_dataset(api.AskRequest(question="  HOW   MANY rows are there? ", run_id=run_id))

    assert first["answer"] == second["answer"] == "There are 3 rows [E1]."
    assert calls == 1


@pytest.mark.parametrize("question", [
    "Which month had the highest revenue?",
    "How many At-Risk customers are there?",
    "Based on this dataset, what are the top 3 data-backed actions to grow revenue and reduce risk?",
])
def test_ask_api_routes_groq_questions_with_full_verified_evidence(tmp_path: Path, monkeypatch, question):
    run_id = "run_20261118_222001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "master_analytics.parquet").write_bytes(b"parquet fixture")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 1,
        "columns": [{"name": "revenue", "type": "DOUBLE"}],
        "evidence": [{"id": "E1", "label": "Question evidence", "facts": {"row_count": 1}}],
    })
    monkeypatch.setattr(api, "_cached_ask_dataset_context", lambda *_args: {"context": {
        "available_columns": ["purchase_month", "revenue", "customer_id"],
        "schema": [["purchase_month", "VARCHAR", 0], ["revenue", "DOUBLE", 0], ["customer_id", "VARCHAR", 0]],
    }})
    monkeypatch.setattr(api, "build_pipeline_audit_evidence", lambda *_args, **_kwargs: [
        {"label": "Monthly revenue time-series", "facts": {"monthly_totals": [{"period": "2025-01", "value": 20}], "peak_month": "2025-01"}},
        {"label": "RFM customer segmentation summary", "facts": {"segment_counts": {"At-Risk": 12}}},
        {"label": "Top category and payment breakdowns", "facts": {"top_categories": "books", "top_payment_methods": "credit_card"}},
        {"label": "Pipeline audit reconciliation", "facts": {"source_rows": 10, "retained_rows": 8}},
    ])
    async def no_live_query(*_args, **_kwargs):
        return {"sql": None, "provider": "groq", "model": "test"}

    monkeypatch.setattr(api, "generate_readonly_sql", no_live_query)
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    seen_contexts = []

    async def fake_groq(_question, context_json, _settings, model=None):
        seen_contexts.append(json.loads(context_json))
        return "The supplied evidence addresses the question [E1].", model or "openai/gpt-oss-20b"

    async def fail_ollama(*_args, **_kwargs):
        pytest.fail("Ollama should not run when Groq succeeds")

    monkeypatch.setattr(llm_router, "_groq_answer", fake_groq)
    monkeypatch.setattr(llm_router, "_ollama_answer", fail_ollama)

    result = api.ask_dataset(api.AskRequest(question=question, run_id=run_id))

    assert result["provider"] == "groq"
    assert seen_contexts[0]["available_columns"] == ["purchase_month", "revenue", "customer_id"]
    labels = {item["label"] for item in seen_contexts[0]["question_evidence"]}
    assert {
        "Monthly revenue time-series",
        "RFM customer segmentation summary",
        "Top category and payment breakdowns",
        "Pipeline audit reconciliation",
    } <= labels


def _write_ask_parquet(run_dir: Path, create_sql: str, filename: str = "master_analytics.parquet") -> Path:
    parquet_path = run_dir / filename
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(create_sql)
        connection.execute(
            f"COPY ask_source TO '{parquet_path.as_posix()}' (FORMAT PARQUET)"
        )
    finally:
        connection.close()
    return parquet_path


def test_ask_requires_live_sql_for_columns_categories_and_aggregations():
    columns = [
        {"name": "Contract", "type": "VARCHAR"},
        {"name": "InternetService", "type": "VARCHAR"},
        {"name": "Churn", "type": "VARCHAR"},
    ]
    categories = {
        "Contract": ["Month-to-month", "One year", "Two year"],
        "InternetService": ["Fiber optic", "DSL", "No"],
        "Churn": ["Yes", "No"],
    }

    assert api._ask_requires_dynamic_sql("Tell me about Contract", columns)
    assert api._ask_requires_dynamic_sql("How many rows are there?")
    assert api._ask_requires_dynamic_sql("How many customers have Fiber optic?", columns, categories)


def test_ask_skips_stage_one_for_cached_executive_questions_but_not_slices():
    columns = [
        {"name": "revenue", "type": "DOUBLE"},
        {"name": "Country", "type": "VARCHAR"},
    ]
    categories = {"Country": ["Germany", "France"]}
    evidence = {"evidence": [{"id": "E1", "label": "Run summary", "facts": {"total_revenue": 10}}]}

    assert not api._ask_requires_dynamic_sql(
        "Give me an executive summary of revenue in this dataset",
        columns,
        categories,
        evidence,
    )
    assert not api._ask_requires_dynamic_sql(
        "What recommendations do you have to improve revenue?",
        columns,
        categories,
        evidence,
    )
    assert api._ask_requires_dynamic_sql(
        "Summarize revenue by country",
        columns,
        categories,
        evidence,
    )
    assert api._ask_requires_dynamic_sql(
        "What insights do you see for Germany?",
        columns,
        categories,
        evidence,
    )


def test_ask_dataset_context_cache_is_scoped_by_workspace_and_run(tmp_path: Path, monkeypatch):
    run_id = "run_20261120_190000"
    first_run = tmp_path / "workspace_a" / run_id
    second_run = tmp_path / "workspace_b" / run_id
    first_run.mkdir(parents=True)
    second_run.mkdir(parents=True)
    calls = []

    def build_context(dataset_path, **_kwargs):
        calls.append(str(dataset_path))
        return {"context": {"source": str(dataset_path)}, "query_schema": {"columns": []}}

    monkeypatch.setattr(api, "build_compact_dataset_context", build_context)
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()

    def cached_for(run_dir):
        dataset_path = run_dir / "master_analytics.parquet"
        return api._cached_ask_dataset_context(
            str(run_dir.parent),
            run_id,
            str(run_dir),
            str(dataset_path),
            "data-fingerprint",
            "metadata-fingerprint",
        )

    first_result = cached_for(first_run)
    assert cached_for(first_run) is first_result
    cached_for(second_run)

    assert calls == [
        str(first_run / "master_analytics.parquet"),
        str(second_run / "master_analytics.parquet"),
    ]


def test_ask_uses_deterministic_fallback_when_groq_is_unconfigured(tmp_path: Path, monkeypatch):
    run_id = "run_20261119_120003"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(
        run_dir,
        "CREATE TABLE ask_source AS SELECT 1 AS visible_value UNION ALL SELECT 2",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 2,
        "columns": [],
        "evidence": [{"id": "E1", "label": "Dataset size", "facts": {"row_count": 2}}],
    })
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()

    response = api.ask_dataset(api.AskRequest(
        question="How many rows?",
        run_id=run_id,
    ))

    assert response["provider"] == "local-deterministic"
    assert response["answer"] == "The dataset contains 2 rows [E1]."


@pytest.mark.parametrize(
    ("question", "create_sql", "query_sql", "expected_rows", "expected_answer"),
    [
        (
            "What is the churn rate for Month-to-month customers with Fiber optic?",
            """CREATE TABLE ask_source AS SELECT * FROM (VALUES
                ('Month-to-month', 'Fiber optic', 'Yes'),
                ('Month-to-month', 'Fiber optic', 'No'),
                ('Month-to-month', 'DSL', 'Yes'),
                ('One year', 'Fiber optic', 'No'),
                ('Two year', 'DSL', 'No'),
                ('Two year', 'No', 'Yes'),
                ('One year', 'No', 'No'),
                ('Two year', 'Fiber optic', 'No')
            ) AS t(Contract, InternetService, Churn)""",
            """SELECT ROUND(CAST(SUM(CASE WHEN "Churn" = 'Yes' THEN 1 ELSE 0 END) AS DOUBLE)
                * 100.0 / NULLIF(COUNT(*) FILTER (
                    WHERE "Contract" = 'Month-to-month' AND "InternetService" = 'Fiber optic'
                ), 0), 2) AS churn_rate_pct, COUNT(*) AS customers
                FROM active_dataset
                WHERE "Contract" = 'Month-to-month' AND "InternetService" = 'Fiber optic'""",
            [{"churn_rate_pct": 50.0, "customers": 2}],
            "50.00%",
        ),
        (
            "How many orders in Germany had revenue above 500?",
            """CREATE TABLE ask_source AS SELECT * FROM (VALUES
                ('Germany', 700.0), ('Germany', 400.0), ('Germany', 800.0), ('France', 900.0)
            ) AS t(Country, revenue)""",
            """SELECT COUNT(*) AS order_count FROM active_dataset
                WHERE "Country" = 'Germany' AND "revenue" > 500""",
            [{"order_count": 2}],
            "2 orders",
        ),
    ],
)
def test_ask_executes_live_filtered_duckdb_query(
    tmp_path: Path,
    monkeypatch,
    question,
    create_sql,
    query_sql,
    expected_rows,
    expected_answer,
):
    run_id = "run_20261119_120000"
    run_dir = tmp_path / "telco-workspace" / run_id
    run_dir.mkdir(parents=True)
    filename = "cleaned.parquet" if "churn rate" in question.casefold() else "master_analytics.parquet"
    _write_ask_parquet(run_dir, create_sql, filename)
    if "churn rate" in question.casefold():
        (run_dir / "analysis_summary.json").write_text(
            json.dumps({"kpis": [{"name": "churn_rate_pct", "value": 99.0}]}),
            encoding="utf-8",
        )
    sibling = tmp_path / "run_20261119_120099"
    sibling.mkdir()
    _write_ask_parquet(
        sibling,
        "CREATE TABLE ask_source AS SELECT 'sibling-only' AS sibling_secret",
    )
    (sibling / "analysis_summary.json").write_text(
        json.dumps({"key_insights": ["sibling-only summary"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 4,
        "columns": [],
        "evidence": [{"id": "E1", "label": "Active run row count", "facts": {"row_count": 4}}],
    })
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    generated_contexts = []
    live_ids = []

    async def generate_sql(_question, context_json, _settings, **_kwargs):
        generated_contexts.append(json.loads(context_json))
        return {"sql": query_sql, "provider": "groq", "model": "test"}

    async def synthesize(_question, context_json, _settings, **_kwargs):
        context = json.loads(context_json)
        live = next(
            item for item in context["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        assert live["facts"]["rows"] == expected_rows
        live_ids.append(live["id"])
        if "churn rate" in question.casefold():
            return {
                "answer": (
                    "If you run a query that filters on Contract and InternetService, the summary "
                    "does not include a pre-computed churn rate."
                ),
                "provider": "groq",
                "model": "test",
            }
        detail = (
            f"The churn rate is {expected_answer}"
            if "churn rate" in question.casefold()
            else f"The verified count is {expected_answer}"
        )
        text = f"{detail} [E{len(context['question_evidence'])}]."
        return {"answer": text, "provider": "groq", "model": "test"}

    monkeypatch.setattr(api, "generate_readonly_sql", generate_sql)
    monkeypatch.setattr(api, "route_dataset_chat", synthesize)
    response = api.ask_dataset(api.AskRequest(question=question, run_id=run_id))

    assert response["provider"] == "groq"
    assert response["answer"].startswith("The ")
    assert generated_contexts[0]["run_id"] == run_id
    assert generated_contexts[0]["table_name"] == "active_dataset"
    assert "sibling_secret" not in json.dumps(generated_contexts[0])
    assert "sibling-only" not in json.dumps(generated_contexts[0])
    assert {column["name"] for column in generated_contexts[0]["columns"]} >= (
        {"Contract", "InternetService", "Churn"}
        if "churn rate" in question.casefold()
        else {"Country", "revenue"}
    )
    if "Germany" in question:
        assert "Germany" in json.dumps(generated_contexts[0]["categorical_samples"])
    else:
        categorical_samples = generated_contexts[0]["categorical_samples"]
        assert {key: set(values) for key, values in categorical_samples.items()} == {
            "Contract": {"Month-to-month", "One year", "Two year"},
            "InternetService": {"Fiber optic", "DSL", "No"},
            "Churn": {"Yes", "No"},
        }
        assert generated_contexts[0]["verified_run_summary"]["kpis"][0]["value"] == 99.0
        assert response["answer"] == (
            f"The live DuckDB query returned churn rate pct: 50.00%, customers: 2 [{live_ids[0]}]."
        )


def test_ask_executes_distribution_summary_for_high_cardinality_variation(tmp_path: Path, monkeypatch):
    run_id = "run_20261120_161804"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(
        run_dir,
        """CREATE TABLE ask_source AS
        SELECT Invoice, CAST(revenue AS DOUBLE) AS revenue FROM (VALUES
            ('INV-001', 10.0), ('INV-001', 20.0),
            ('INV-002', 5.0), ('INV-002', 15.0),
            ('INV-003', 40.0), ('INV-004', 10.0),
            ('INV-005', 50.0), ('INV-006', 60.0)
        ) AS t(Invoice, revenue)""",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 8, "columns": [], "evidence": [],
    })
    monkeypatch.setattr(api, "generate_readonly_sql", lambda *_args, **_kwargs: pytest.fail(
        "A named-entity variation query should use the verified distribution query",
    ))
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    executed_queries = []

    execute_query = api.execute_read_only_analytical_query

    def record_query(path, sql, **kwargs):
        executed_queries.append((Path(path), sql, kwargs.get("columns")))
        return execute_query(path, sql, **kwargs)

    async def synthesize(_question, context_json, _settings, **_kwargs):
        context = json.loads(context_json)
        live = next(
            item for item in context["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        row = live["facts"]["rows"][0]
        assert row["entity_count"] == 6
        assert row["median_entity_total"] == 35.0
        assert len(json.loads(row["top_5_entities"])) == 5
        return {
            "answer": f"Revenue varies by Invoice based on the verified distribution [{live['id']}].",
            "provider": "groq",
            "model": "test",
        }

    monkeypatch.setattr(api, "execute_read_only_analytical_query", record_query)
    monkeypatch.setattr(api, "route_dataset_chat", synthesize)
    response = api.ask_dataset(api.AskRequest(
        question="How does revenue vary by Invoice?",
        run_id=run_id,
    ))

    assert response["provider"] == "groq"
    assert response["answer"].startswith("Revenue varies by Invoice")
    assert len(executed_queries) == 1
    source_path, sql, columns = executed_queries[0]
    assert source_path.name == "master_analytics.parquet"
    assert {column["name"]: column["type"] for column in columns} == {
        "Invoice": "VARCHAR",
        "revenue": "DOUBLE",
    }
    sql_folded = " ".join(sql.casefold().split())
    for requirement in (
        "count(distinct entity)",
        "min(entity_total)",
        "percentile_cont(0.25)",
        "median(entity_total)",
        "avg(entity_total)",
        "percentile_cont(0.75)",
        "max(entity_total)",
        "stddev(entity_total)",
        "limit 5",
    ):
        assert requirement in sql_folded


@pytest.mark.parametrize("filename", [
    "cleaned.parquet",
    "fact_telco_customers.parquet",
    "cleaned_telco_customers.csv",
])
def test_ask_resolves_cleaned_sources_under_workspace_runs(tmp_path: Path, monkeypatch, filename):
    run_id = "run_20261119_120050"
    run_dir = tmp_path / "telco-workspace" / run_id
    run_dir.mkdir(parents=True)
    if filename.endswith(".csv"):
        source = run_dir / filename
        source.write_text(
            "Contract,InternetService,Churn\nMonth-to-month,Fiber optic,Yes\n",
            encoding="utf-8",
        )
    else:
        source = _write_ask_parquet(
            run_dir,
            """CREATE TABLE ask_source AS SELECT * FROM (VALUES
                ('Month-to-month', 'Fiber optic', 'Yes')
            ) AS t(Contract, InternetService, Churn)""",
            filename,
        )

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    assert api._run_directory(run_id) == run_dir.resolve()
    assert api._ask_dataset_path(run_dir) == source.resolve()


def test_ask_repairs_duckdb_column_error_once(tmp_path: Path, monkeypatch):
    run_id = "run_20261119_120001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, """CREATE TABLE ask_source AS SELECT * FROM (VALUES
        ('Germany', 700.0), ('Germany', 400.0), ('France', 900.0)
    ) AS t("Country Name", revenue)""")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 3, "columns": [], "evidence": [],
    })
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    generation_calls = []

    async def generate_sql(_question, context_json, _settings, **kwargs):
        generation_calls.append(kwargs)
        if kwargs.get("repair_error"):
            assert "Parser Error" in kwargs["repair_error"] or "Binder Error" in kwargs["repair_error"]
            assert kwargs["previous_sql"]
            assert "Country Name" in context_json
            return {
                "sql": """SELECT COUNT(*) AS order_count FROM active_dataset
                    WHERE "Country Name" = 'Germany' AND "revenue" > 500""",
                "provider": "groq",
                "model": "test",
            }
        return {
            "sql": "SELECT COUNT(*) AS order_count FROM active_dataset WHERE Country Name = 'Germany'",
            "provider": "groq",
            "model": "test",
        }

    async def synthesize(_question, context_json, _settings, **_kwargs):
        context = json.loads(context_json)
        live = next(
            item for item in context["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        assert live["facts"]["rows"] == [{"order_count": 1}]
        live_id = live["id"]
        return {"answer": f"There was 1 matching order [{live_id}].", "provider": "groq", "model": "test"}

    monkeypatch.setattr(api, "generate_readonly_sql", generate_sql)
    monkeypatch.setattr(api, "route_dataset_chat", synthesize)
    response = api.ask_dataset(api.AskRequest(
        question="How many orders in Germany had revenue above 500?",
        run_id=run_id,
    ))

    assert response["answer"].startswith("There was 1 matching order")
    assert len(generation_calls) == 2
    assert generation_calls[1]["repair_error"]


@pytest.mark.parametrize("question", [
    "What is the profit margin?",
    "How much was marketing spend?",
])
def test_ask_refuses_metrics_absent_from_active_schema(tmp_path: Path, monkeypatch, question):
    run_id = "run_20261119_120002"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, """CREATE TABLE ask_source AS SELECT * FROM (VALUES
        (2, 10.0), (3, 15.0)
    ) AS t(Quantity, Price)""")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))
    monkeypatch.setattr(api, "build_question_evidence", lambda *_args: {
        "row_count": 2, "columns": [], "evidence": [],
    })
    monkeypatch.setattr(api, "generate_readonly_sql", lambda *_args, **_kwargs: pytest.fail(
        "A missing metric should be refused before SQL generation",
    ))
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()

    response = api.ask_dataset(api.AskRequest(question=question, run_id=run_id))

    assert response["provider"] == "schema-validation"
    assert "cannot" in response["answer"].casefold()
    assert "Quantity" in response["answer"]
    assert "Price" in response["answer"]
    assert not any(token in response["answer"] for token in ("£", "$"))


def test_ask_starters_prioritize_business_fields_and_skip_identifiers():
    schema = {"tables": [{"columns": [
        {"name": "customer_id", "type": "VARCHAR", "semantic_role": "identifier"},
        {"name": "customer_zip_code_prefix", "type": "VARCHAR"},
        {"name": "geolocation_lat", "type": "DOUBLE", "semantic_role": "geolocation_coordinate"},
        {"name": "gmv", "type": "DOUBLE", "semantic_role": "business_lever"},
        {"name": "payment_value", "type": "DOUBLE", "semantic_role": "business_lever"},
        {"name": "payment_type", "type": "VARCHAR", "semantic_role": "business_lever"},
        {"name": "product_category_name", "type": "VARCHAR", "semantic_role": "business_lever"},
        {"name": "customer_state", "type": "VARCHAR", "semantic_role": "identifier"},
        {"name": "order_id", "type": "VARCHAR", "semantic_role": "identifier"},
    ]}]}

    prompts = api._ask_starter_questions(schema)
    combined = " ".join(prompts).casefold()

    assert prompts[0] == "What are the total GMV and total orders?"
    assert "payment type" in combined
    assert "product category" in combined
    assert not any(token in combined for token in ("customer_id", "zip", "geolocation_lat", "order_id"))


def test_model_schema_starters_include_derived_final_table_metrics(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_122000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "model_schema.json").write_text(json.dumps({"tables": [{"name": "orders", "columns": [
        {"name": "order_id", "type": "VARCHAR", "semantic_role": "identifier"},
        {"name": "payment_type", "type": "VARCHAR", "semantic_role": "business_lever"},
        {"name": "product_category_name", "type": "VARCHAR", "semantic_role": "business_lever"},
    ]}]}), encoding="utf-8")
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute("CREATE TABLE fact AS SELECT 'o1' AS order_id, 120.0 AS gmv, 130.0 AS payment_value")
    connection.execute(f"COPY fact TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    connection.close()
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    response = TestClient(api.app).get(f"/api/runs/{run_id}/model-schema")

    assert response.status_code == 200
    prompts = response.json()["suggested_questions"]
    assert prompts[0] == "What are the total GMV and total orders?"
    assert "payment" in prompts[1]
    assert "product category" in prompts[2]
