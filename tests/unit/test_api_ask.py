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
from agent.llm import LLMUpstreamError


def test_ask_api_requires_an_active_run():
    response = api.ask_dataset(api.AskRequest(question="How many rows?"))

    assert response.status_code == 409
    payload = json.loads(response.body)
    assert payload["answer"] == ""
    assert payload["citations"] == []
    assert payload["error"]["code"] == "no_active_run"
    assert "analyze a dataset" in payload["error"]["message"]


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
