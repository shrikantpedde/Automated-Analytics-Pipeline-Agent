from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent import api
from agent.config import Settings


def _write_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        "CREATE TABLE fact AS SELECT * FROM (VALUES "
        "('o-1', 25.5, 'card'), ('o-2', 44.5, 'wallet')) "
        "AS data(order_id, payment_value, payment_type)"
    )
    connection.execute(f"COPY fact TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    connection.close()
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({"run_id": run_dir.name, "rows_analyzed": 2, "key_insights": []}), encoding="utf-8"
    )
    (run_dir / "relational_analysis.json").write_text("{}", encoding="utf-8")
    (run_dir / "model_schema.json").write_text(
        json.dumps({"modelName": "Test Model", "factTable": "fact", "tables": [], "relationships": []}), encoding="utf-8"
    )
    (run_dir / "profile.json").write_text(json.dumps({"tables": {}}), encoding="utf-8")


@pytest.fixture
def chat_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    run_id = "run_20261116_123456"
    run_dir = tmp_path / run_id
    _write_run(run_dir)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(groq_api_key="configured"))
    for variable in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENAI_API_KEYS", "OPENAI_API_KEY",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
    ):
        monkeypatch.setenv(variable, "")
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()
    return run_id


def test_chat_route_returns_array_defaults_and_uses_active_run(chat_run: str, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    async def answer(question, _context, _settings):
        calls.append(question)
        return {"answer": "The dataset contains 2 rows [E1].", "provider": "test", "model": "test-model"}

    monkeypatch.setattr(api, "route_dataset_chat", answer)
    client = TestClient(api.app)
    response = client.post("/api/chat", json={"session_id": chat_run, "question": "How many rows are there?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The dataset contains 2 rows [E1]."
    assert body["session_id"] == chat_run
    assert body["charts"] == []
    assert body["insights"] == []
    assert calls == ["How many rows are there?"]


def test_chat_response_cache_uses_normalized_question(chat_run: str, monkeypatch: pytest.MonkeyPatch):
    calls = 0

    async def answer(_question, _context, _settings):
        nonlocal calls
        calls += 1
        return {"answer": "There are 2 rows [E1].", "provider": "test", "model": "test-model"}

    monkeypatch.setattr(api, "route_dataset_chat", answer)
    client = TestClient(api.app)
    first = client.post("/api/chat", json={"run_id": chat_run, "question": "How many rows are there?"})
    second = client.post("/api/chat", json={"run_id": chat_run, "question": "  HOW MANY   ROWS ARE THERE?  "})

    assert first.status_code == second.status_code == 200
    assert first.json()["answer"] == second.json()["answer"]
    assert calls == 1


def test_chat_uses_verified_local_metrics_when_external_providers_fail(chat_run: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import agent.llm_router as router

    run_dir = tmp_path / chat_run
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "run_id": chat_run,
        "kpis": [{"name": "Customer lifetime value", "value": 9.5, "unit": "BRL"}],
    }), encoding="utf-8")

    async def provider_failure(*_args, **_kwargs):
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(router, "_groq_answer", provider_failure)
    monkeypatch.setattr(router, "_ollama_answer", provider_failure)
    api.CHAT_RESPONSE_CACHE.clear()
    client = TestClient(api.app)
    response = client.post("/api/chat", json={
        "session_id": chat_run,
        "question": "What is the customer lifetime value?",
    })

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "local-deterministic"
    assert body["answer"].startswith("Customer lifetime value is 9.50 [")
    assert body["citations"]
    assert body["answer"].rstrip().endswith(f"[{body['citations'][0]}].")
    assert body["error"] is None


def test_cached_question_evidence_avoids_repeating_duckdb_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = 0

    def build(_path: Path, question: str):
        nonlocal calls
        calls += 1
        return {"question": question, "evidence": []}

    monkeypatch.setattr(api, "build_question_evidence", build)
    api._cached_question_evidence.cache_clear()
    first = api._cached_question_evidence("run_20261116_123456", str(tmp_path), "fp", "how many rows")
    second = api._cached_question_evidence("run_20261116_123456", str(tmp_path), "fp", "how many rows")

    assert first == second
    assert calls == 1


def test_compact_run_context_is_cached(chat_run: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    run_dir = tmp_path / chat_run
    original_builder = api.build_compact_dataset_context
    calls = 0

    def build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(api, "build_compact_dataset_context", build)
    api._cached_ask_dataset_context.cache_clear()
    args = (
        str(run_dir.parent),
        chat_run,
        str(run_dir),
        str(run_dir / "master_analytics.parquet"),
        api._parquet_fingerprint(run_dir / "master_analytics.parquet"),
        api._metadata_fingerprint(run_dir),
    )
    first = api._cached_ask_dataset_context(*args)
    second = api._cached_ask_dataset_context(*args)

    assert first == second
    assert first["estimated_tokens"] <= 2500
    assert first["sample_rows"] <= 15
    assert calls == 1


def test_unknown_api_endpoint_returns_json_not_spa_html():
    response = TestClient(api.app).get("/api/endpoint-that-does-not-exist")

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "not_found"


def test_global_exception_handler_returns_json():
    app = FastAPI()
    app.add_exception_handler(Exception, api.json_unhandled_exception)

    @app.get("/api/test")
    async def raise_error():
        raise RuntimeError("unexpected test failure")

    response = TestClient(app, raise_server_exceptions=False).get("/api/test")

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "unexpected test failure"
    assert "RuntimeError" in response.json()["detail"]
