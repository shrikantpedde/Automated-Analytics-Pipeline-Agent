from __future__ import annotations

from pathlib import Path
import json
import asyncio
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
from agent.chat_context import plan_deterministic_analytical_sql


@pytest.fixture(autouse=True)
def _isolated_provider_cooldowns(monkeypatch):
    llm_router.clear_provider_cooldowns()
    llm_router.clear_nvidia_model_cache()
    for variable in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY_3",
        "GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2", "OPENROUTER_API_KEY_3",
        "OPENAI_API_KEYS", "OPENAI_API_KEY", "OPENAI_API_KEY_1", "OPENAI_API_KEY_2", "OPENAI_API_KEY_3",
        "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_MODELS",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "NVIDIA_API_KEY_1", "NVIDIA_API_KEY_2", "NVIDIA_API_KEY_3",
        "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY",
        "FREELLMAPI_API_KEYS", "FREELLMAPI_API_KEY", "FREELLMAPI_MODELS", "FREELLMAPI_MODEL",
        "FREELLMAPI_BASE_URL", "CLOUDFLARE_ACCOUNT_ID", "ASK_AI_PROVIDER_ORDER",
    ):
        monkeypatch.setenv(variable, "")
    monkeypatch.setenv("FREELLMAPI_ENABLED", "false")
    yield
    llm_router.clear_provider_cooldowns()
    llm_router.clear_nvidia_model_cache()


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"])
def test_groq_ask_payload_caps_completion_tokens_at_800(monkeypatch, model):
    requests = []

    class FakeResponse:
        status_code = 200
        is_error = False
        reason_phrase = "OK"
        text = ""

        def __init__(self):
            self.request = SimpleNamespace(url="https://api.groq.com/openai/v1/chat/completions")

        def json(self):
            return {"model": model, "choices": [{"message": {"content": json.dumps({
                "answer": "The verified result is available [E1]."
            })}}]}

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, headers, json):
            requests.append(json)
            return FakeResponse()

    monkeypatch.setattr(llm_router.httpx, "AsyncClient", FakeAsyncClient)
    result = asyncio.run(llm_router._groq_answer(
        "What does the evidence show?",
        json.dumps({"question_evidence": [{"id": "E1"}]}),
        Settings(groq_api_key="configured"),
        model=model,
    ))

    assert result[1] == model
    assert requests[0]["max_completion_tokens"] <= 800
    assert requests[0]["max_completion_tokens"] == 800


def test_groq_ask_rotates_models_immediately_after_429(monkeypatch):
    configured_models = ("qwen/qwen3.8-27b", "openai/gpt-oss-120b")
    attempted = []

    class RateLimited(Exception):
        status_code = 429
        code = 429

    async def fake_groq(_question, _context, _settings, model=None):
        attempted.append(model)
        if len(attempted) == 1:
            raise RateLimited("Groq OTPM 429")
        return "Verified response from fallback [E1].", model

    monkeypatch.setattr(llm_router, "_groq_answer", fake_groq)
    result = asyncio.run(llm_router.route_dataset_chat(
        "What does the evidence show?",
        "{}",
        Settings(
            _env_file=None,
            groq_api_key="configured",
            groq_model=configured_models[0],
            groq_models=",".join(configured_models),
        ),
        allow_ollama=False,
    ))

    assert attempted == list(configured_models)
    assert result["provider"] == "groq"
    assert result["model"] == configured_models[-1]


def test_gpt_oss_reasoning_and_markdown_json_extraction():
    parsed = llm_router._extract_sql_json(
        '<think>Inspect the table schema and choose a safe aggregate.</think>\n'
        '```json\n{"sql":"SELECT COUNT(*) FROM active_dataset"}\n```'
    )

    assert parsed == {"sql": "SELECT COUNT(*) FROM active_dataset"}


def test_openpyxl_extension_warning_filter_is_narrow():
    import warnings

    from agent.excel_warnings import suppress_openpyxl_extension_warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with suppress_openpyxl_extension_warnings():
            warnings.warn("Unknown extension is not supported and will be removed", UserWarning)
            warnings.warn("Conditional Formatting extension is not supported", UserWarning)
            warnings.warn("An unrelated warning remains visible", UserWarning)

    assert [str(item.message) for item in caught] == ["An unrelated warning remains visible"]


def test_legacy_groq_ask_uses_configured_qwen_model_and_800_token_cap(monkeypatch):
    requests = []

    def create_completion(**request):
        requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"answer": "There is 1 row [E1]."})
        ))])

    provider = object.__new__(llm.OpenAICompatibleProvider)
    provider.name = "groq"
    provider.is_groq = True
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_completion)))
    monkeypatch.setattr(llm, "_provider", lambda _settings: provider)

    result = llm.answer_dataset_question(
        "How many rows are there?",
        {"evidence": [{"id": "E1", "facts": {"row_count": 1}}]},
        Settings(llm_provider="groq", groq_api_key="configured", groq_model="qwen/qwen3.8-27b"),
    )

    assert result["provider"] == "groq"
    assert result["model"] == "qwen/qwen3.8-27b"
    assert requests[0]["model"] == "qwen/qwen3.8-27b"
    assert requests[0]["max_completion_tokens"] <= 800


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
    for variable in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENAI_API_KEYS", "OPENAI_API_KEY",
        "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_MODELS",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="disabled",
        groq_api_key="", groq_api_keys="",
        gemini_api_key="", gemini_api_keys="",
        openrouter_api_key="", openrouter_api_keys="",
        openai_api_key="", openai_api_keys="",
        nvidia_api_key="", nvidia_api_keys="",
        cloudflare_api_key="", cloudflare_api_keys="", cloudflare_account_id="",
    ))

    response = api.ask_dataset(api.AskRequest(question="Summarize the dataset", run_id=run_id))

    assert response.status_code == 503
    payload = json.loads(response.body)
    assert payload["error"]["code"] == "llm_not_configured"
    assert "LLM_PROVIDER" in payload["error"]["message"]


def test_ask_api_uses_verified_duckdb_plan_without_configured_llm(tmp_path: Path, monkeypatch):
    run_id = "run_20261207_120000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    pd = pytest.importorskip("pandas")
    pd.DataFrame({
        "team": ["Alpha", "Alpha", "Beta", "Beta"],
        "revenue": [10.0, 15.0, 22.0, 8.0],
    }).to_parquet(run_dir / "master_analytics.parquet", index=False)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(
            _env_file=None, llm_provider="disabled", freellmapi_enabled=False, ollama_chat_base_url="",
        ),
    )
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    response = TestClient(api.app).post("/api/ask", json={
        "question": "Top 1 team by revenue",
        "run_id": run_id,
    })

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["provider"] == "deterministic DuckDB fallback"
    assert "Beta" in payload["answer"]
    assert payload["error"] is None


def test_ask_api_counts_rows_with_verified_duckdb_plan_when_llm_is_disabled(tmp_path: Path, monkeypatch):
    run_id = "run_20261207_120001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    pd = pytest.importorskip("pandas")
    pd.DataFrame({"record_key": ["A", "B", "C"], "measure": [1.0, 2.0, 3.0]}).to_parquet(
        run_dir / "master_analytics.parquet", index=False
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(
            _env_file=None, llm_provider="disabled", freellmapi_enabled=False, ollama_chat_base_url="",
        ),
    )
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    response = TestClient(api.app).post("/api/ask", json={
        "question": "How many rows are in the dataset?",
        "run_id": run_id,
    })

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["provider"] == "deterministic DuckDB fallback"
    assert "row count: 3" in payload["answer"].casefold()
    assert payload["error"] is None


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


def test_ask_api_uses_deterministic_evidence_fallback_on_gemini_503(tmp_path: Path, monkeypatch):
    run_id = "run_20261127_101001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, "CREATE TABLE ask_source AS SELECT 19454747.92 AS revenue")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured",
    ))

    def unavailable(*_args, **_kwargs):
        raise LLMUpstreamError(
            "llm_provider_error", "Gemini API returned HTTP 503 UNAVAILABLE.", "gemini",
            status_code=503, reason="UNAVAILABLE",
        )

    monkeypatch.setattr(api, "answer_dataset_question", unavailable)
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()

    response = api.ask_dataset(api.AskRequest(question="What is total revenue?", run_id=run_id))

    assert isinstance(response, dict)
    assert response["provider"] == "deterministic DuckDB fallback"
    assert response["run_id"] == run_id
    assert response["citations"]
    assert "revenue" in response["answer"].casefold()


def test_ask_api_logs_rejected_numeric_tokens_and_uses_evidence_fallback(tmp_path: Path, monkeypatch, caplog):
    run_id = "run_20261127_101002"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, "CREATE TABLE ask_source AS SELECT 42.0 AS revenue")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured",
    ))
    def reject_numeric_claim(*_args, **_kwargs):
        raise llm.NumericClaimVerificationError(["GBP 999M"])

    monkeypatch.setattr(api, "answer_dataset_question", reject_numeric_claim)
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()

    response = api.ask_dataset(api.AskRequest(question="What is revenue?", run_id=run_id))

    assert isinstance(response, dict)
    assert response["provider"] == "deterministic DuckDB fallback"
    assert "GBP 999M" in caplog.text
    assert "999" not in response["answer"]


def test_legacy_gemini_model_normalizes_to_current_stable_model(monkeypatch):
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured")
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
def test_gemini_rotates_on_rate_limit_but_stops_on_bad_request(monkeypatch, status_code):
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured")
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
    assert attempted_models == (
        ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
        if status_code == 429
        else ["gemini-3.8-flash"]
    )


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
def test_gemini_rate_limit_rotates_but_bad_request_does_not(monkeypatch, status_code, status, reason, error_code):
    class ClientError(Exception):
        def __init__(self):
            self.code = status_code
            self.status = status
            self.message = reason
            super().__init__(reason)

    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured")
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


def test_numeric_verifier_accepts_currency_codes_scales_percentages_and_formatted_facts():
    facts = {"evidence": [
        {"id": "E1", "label": "Aggregate summary for revenue", "facts": {
            "field": "revenue", "total": "19,454,747.92", "currency_code": "GBP",
        }},
        {"id": "E2", "label": "Dataset counts", "facts": {
            "distinct_orders": "1,234", "growth_rate": "18.4%",
        }},
    ]}

    assert llm.verify_numeric_claims(
        "Revenue was GBP 19.45M across 1,234 orders, with 18.4 percent growth.", facts,
    )
    for formatted in ("£19.45M", "GBP 19.45M", "19.45M GBP"):
        assert llm.verify_numeric_claims(f"Revenue was {formatted}.", facts)
    for formatted in ("$19.45M", "€19.45M", "USD 19.45M", "EUR 19.45M"):
        assert not llm.verify_numeric_claims(f"Revenue was {formatted}.", facts)

    for code, symbol in (("GBP", "£"), ("EUR", "€"), ("USD", "$")):
        currency_facts = {"revenue_total": "19,454,747.92", "currency_code": code}
        assert llm.verify_numeric_claims(f"Revenue was {code} 19.45M.", currency_facts)
        assert llm.verify_numeric_claims(f"Revenue was {symbol}19.45M.", currency_facts)


def test_numeric_verifier_rejects_fabricated_amounts_counts_and_reports_tokens():
    facts = {"evidence": [
        {"id": "E1", "label": "Aggregate summary for revenue", "facts": {
            "field": "revenue", "total": 19_454_747.92, "currency_code": "GBP",
        }},
        {"id": "E2", "label": "Dataset counts", "facts": {"distinct_orders": 1_234}},
    ]}
    answer = "Revenue was GBP 19.50M across 1,235 orders."

    assert not llm.verify_numeric_claims(answer, facts)
    assert llm.unverified_numeric_claims(answer, facts) == ["GBP 19.50M", "1,235"]
    assert not llm.verify_numeric_claims(
        "Total revenue was 50.00.", {"revenue": 19_454_747.92, "cost": 50.0},
    )
    assert not llm.verify_numeric_claims(
        "Revenue was 19.454M.", {"revenue": 19_454_500.0},
    )


def test_ask_numeric_verifier_accepts_question_numbers_and_calendar_date_tokens():
    facts = {"evidence": [{"id": "E1", "facts": {"revenue": 1500}}]}

    assert llm.unverified_numeric_claims(
        "The peak period was 2016-09 and the comparison period was 2018-07.",
        facts,
        question="Which complete months are being compared?",
    ) == []
    assert llm.unverified_numeric_claims(
        "The requested month 09 and day 07 were used.",
        facts,
        question="Show the requested calendar period.",
    ) == []
    assert llm.unverified_numeric_claims(
        "The question asked for 7, and the answer is 987.",
        facts,
        question="Show 7 records.",
    ) == ["987"]


def test_numeric_verifier_accepts_calendar_years_in_month_year_and_period_phrases():
    q13_context = {
        "evidence": [{
            "id": "E1",
            "label": "Live DuckDB analytical query result",
            "facts": {
                "columns": ["january_revenue", "february_revenue", "change_pct"],
                "rows": [{"january_revenue": 243.25, "february_revenue": 31.0, "change_pct": -87.26}],
            },
        }],
        "_verified_numeric_values": ["-87.260000", "31.000000", "243.250000"],
    }
    assert llm.verify_numeric_claims(
        "The month-over-month revenue change from January to February 2024 was -87.26%, "
        "representing a decrease from $243.25 in January to $31.00 in February [E1].",
        q13_context,
        allow_rounding=True,
    )
    assert not llm.verify_numeric_claims("Revenue was 2024.", q13_context, allow_rounding=True)

    period_facts = {
        "evidence": [{"id": "E1", "facts": {"rows": [{"period": "2024-02", "revenue": 31.0}]}}],
        "_verified_numeric_values": ["31.000000", "2024.000000"],
    }
    assert llm.verify_numeric_claims(
        "February 2024 revenue was $31.00 [E1].",
        period_facts,
        allow_rounding=True,
    )
    assert not llm.verify_numeric_claims(
        "February 2099 revenue was $31.00 [E1].",
        period_facts,
        allow_rounding=True,
    )


def test_numeric_verifier_keeps_decimal_currency_amount_as_one_claim():
    facts = {
        "currency": {"code": "BRL", "symbol": "R$"},
        "revenue_total": "120.67",
    }

    assert llm.unverified_numeric_claims("Revenue was R$ 120.67.", facts) == []
    assert llm.unverified_numeric_claims("Revenue was R$ 121.67.", facts) == ["R$ 121.67"]
    assert api._unwrap_chat_answer(json.dumps({"answer": json.dumps({"response": "Revenue was R$ 120.67."})})) == "Revenue was R$ 120.67."


def test_deterministic_fallback_turns_serialized_month_evidence_into_bullets():
    evidence = {"evidence": [{
        "id": "E1",
        "label": "Verified monthly revenue with complete-period peak and cutoff flags",
        "facts": {
            "monthly_summary": json.dumps({
                "complete_month_peak": {
                    "period": "2016-09",
                    "value": 125.0,
                    "currency_symbol": "$",
                },
                "latest_complete_month": "2018-07",
                "cutoff_periods": [{"period": "2018-08", "status": "partial"}],
            }),
        },
    }]}

    result = api._deterministic_chat_fallback("run-test", evidence, question="Which month peaked?")

    assert "{" not in result["answer"]
    assert '"complete_month_peak"' not in result["answer"]
    assert "peak complete month" in result["answer"].casefold()
    assert "2016-09" in result["answer"]
    assert "peak month value" in result["answer"].casefold()


def test_verify_llm_response_accepts_run_currency_prefix_cent_rounding_and_markdown_ranks():
    facts = {
        "currency_code": "GBP",
        "evidence": [
            {"id": "E1", "label": "Revenue totals", "facts": {
                "field": "revenue", "total": 19_454_747.92, "revenue_millions": 19.46,
            }},
            {"id": "E2", "label": "Revenue by segment", "facts": {
                "field": "revenue", "total": 16_647_071.44,
            }},
        ],
    }

    assert llm.verify_llm_response("Revenue was £19,454,747.92.", facts)
    assert llm.verify_llm_response("Revenue was £19.46.", facts)
    assert llm.verify_llm_response("Segment revenue was £16,647,071.45.", facts)
    assert not llm.verify_llm_response("Segment revenue was £16,647,071.46.", facts)
    assert not llm.verify_llm_response("Revenue was £19,454,748.00.", facts)
    assert llm.verify_llm_response(
        "Top countries:\n1. United Kingdom\n2. Germany\n3. France",
        facts,
    )
    assert not llm.verify_llm_response("Revenue changed by 3%.", facts)


def test_currency_claims_match_unlabeled_values_from_all_live_sql_rows_and_fail_closed():
    facts = {
        "currency": {"code": "GBP", "symbol": "£"},
        "_verified_active_run_context": {
            "revenue_total": 19_454_747.92,
            "revenue_display": 19.46,
        },
        "evidence": [{
            "id": "E3",
            "label": "Live DuckDB analytical query result",
            "facts": {
                "unit_hint": "GBP",
                "rows": [{"value": 536.41}, {"value": 707.48}, {"value": 949.82}],
            },
        }],
    }
    answer = (
        "Revenue was £19,454,747.92 with a rounded display of £19.46. "
        "The returned amounts were £536.41, £707.48, and £949.82."
    )

    assert llm.unverified_numeric_claims(answer, facts) == []
    assert llm.unverified_numeric_claims(answer + " The fabricated amount was £999.99.", facts) == ["£999.99"]

    yen_facts = {"currency": {"code": "JPY", "symbol": "¥"}, "revenue_total": 1_250}
    assert llm.unverified_numeric_claims("Revenue was ¥1,250.", yen_facts) == []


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
        _env_file=None, llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured",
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
    assert result["active_provider_model"].startswith("groq:")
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


def test_ask_live_query_generates_live_sql_before_duckdb_execution(tmp_path: Path, monkeypatch):
    from agent import chat_context

    run_id = "run_20261208_103000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    parquet_path = _write_ask_parquet(run_dir, "CREATE TABLE ask_source AS SELECT 7 AS order_id")
    (run_dir / "metrics_registry.json").write_text(json.dumps({
        "canonical_revenue": {"value": 75.0, "source_column": "revenue"},
        "periods": {"observation_start": "2024-01", "latest_period_label": "2024-02"},
    }), encoding="utf-8")
    (run_dir / "olist_analysis.json").write_text(
        json.dumps({"kpis": {"verified_order_count": 7}}), encoding="utf-8",
    )
    (run_dir / "delivery_driver_analysis.json").write_text(json.dumps({
        "statistical_tests": [{"test": "chi_square_independence", "driver": "delivery", "p_value": 0.04}],
    }), encoding="utf-8")
    (run_dir / "insights.csv").write_text(
        "id,category,title,finding,so_what,evidence,confidence\n"
        "I1,Delivery,Review delivery,Verified finding,Review timings,Local evidence,High\n",
        encoding="utf-8",
    )

    visible_columns = [{"name": "order_id", "type": "VARCHAR", "table": "active_dataset"}]
    captured = {}
    events = []

    def deterministic_plan(_question, _columns, *, evidence, **_kwargs):
        events.append("plan_context")
        captured["labels"] = {item["label"] for item in evidence["evidence"]}
        captured["evidence"] = evidence
        return {
            "sql": "SELECT COUNT(*) AS order_count FROM active_dataset",
            "intent": "row_count",
        }

    monkeypatch.setattr(chat_context, "plan_deterministic_analytical_sql", deterministic_plan)
    monkeypatch.setattr(api, "_ask_schema_columns", lambda _context: visible_columns)
    monkeypatch.setattr(api, "_ask_requires_dynamic_sql", lambda *_args: True)
    monkeypatch.setattr(api, "build_variation_summary_sql", lambda *_args: None)
    monkeypatch.setattr(api, "_ask_full_population_metrics", lambda *_args: {})

    async def generate_live_sql(_question, _context, _settings, **_kwargs):
        events.append("generate_live_sql")
        return {"sql": "SELECT COUNT(*) AS order_count FROM active_dataset", "provider": "groq", "model": "configured"}

    def execute_live_sql(*_args, **_kwargs):
        events.append("execute_duckdb")
        return {"columns": ["order_count"], "rows": [{"order_count": 7}], "truncated": False}

    monkeypatch.setattr(api, "generate_readonly_sql", generate_live_sql)
    monkeypatch.setattr(api, "execute_read_only_analytical_query", execute_live_sql)

    result = api._ask_live_query(
        "How many orders were recorded?",
        run_id,
        parquet_path,
        {"query_schema": {"tables": [{"name": "active_dataset", "columns": visible_columns}]}},
        {"evidence": []},
        Settings(_env_file=None, llm_provider="groq", groq_api_key="configured"),
        allow_row_count_query=True,
    )

    assert captured["labels"] >= {
        "Verified commerce order, customer, cancellation, and delivery KPIs",
        "Verified delivery driver statistical and feature analyses",
        "Stored full-run findings and recommendations",
        "Canonical full-population observation window and period growth",
    }
    assert result["status"] == "ok"
    assert result["rows"] == [{"order_count": 7}]
    assert events.index("generate_live_sql") < events.index("execute_duckdb")


def test_api_chat_timeout_returns_verified_summary_with_http_200(tmp_path: Path, monkeypatch):
    run_id = "run_20261208_103100"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "kpis": [{"name": "total_orders", "value": 42}],
    }), encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "ASK_CHAT_BACKEND_TIMEOUT_SECONDS", 0.0)
    api._cached_ask_run_context.cache_clear()

    response = TestClient(api.app).post("/api/chat", json={
        "question": "How many orders were recorded?", "run_id": run_id,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "deterministic DuckDB fallback"
    assert payload["answer"]
    assert "42" in payload["answer"]


def test_api_chat_provider_failure_returns_verified_summary_with_http_200(tmp_path: Path, monkeypatch):
    run_id = "run_20261208_103200"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    parquet_path = run_dir / "master_analytics.parquet"
    parquet_path.write_bytes(b"local fixture")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings())
    monkeypatch.setattr(api, "_ask_dataset_sources", lambda *_args: {"active_dataset": parquet_path})
    monkeypatch.setattr(api, "_metadata_fingerprint", lambda *_args: "metadata")
    monkeypatch.setattr(api, "_parquet_fingerprint", lambda *_args: "parquet")
    monkeypatch.setattr(api, "_cached_question_evidence", lambda *_args: {
        "row_count": 42,
        "evidence": [{"id": "E1", "label": "Verified total orders", "facts": {"total_orders": 42}}],
    })
    monkeypatch.setattr(api, "_cached_ask_dataset_context", lambda *_args: {
        "context": {"run_id": run_id, "available_columns": [], "schema": []},
        "query_schema": {"tables": [{"name": "active_dataset", "columns": []}]},
    })
    monkeypatch.setattr(api, "_cached_ask_run_context", lambda *_args: {
        "analysis_summary": {}, "relational_analysis": {}, "model_schema": {}, "profile": {},
        "metric_verification": {}, "metrics_registry": {}, "cohort_rfm": {}, "quality_report": {},
    })
    monkeypatch.setattr(api, "build_pipeline_audit_evidence", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(api, "_ask_live_query", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(api, "_partial_period_notes", lambda *_args: [])

    async def all_providers_failed(*_args, **_kwargs):
        raise llm_router.ChatProviderError("All configured providers failed", attempts=[])

    monkeypatch.setattr(api, "route_dataset_chat", all_providers_failed)
    api.CHAT_RESPONSE_CACHE.clear()

    response = TestClient(api.app).post("/api/chat", json={
        "question": "How many orders were recorded?", "run_id": run_id,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "deterministic DuckDB fallback"
    assert "42" in payload["answer"]


def test_api_chat_verifies_active_context_and_live_query_currency_evidence(tmp_path: Path, monkeypatch):
    run_id = "run_20261127_105233"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, """
        CREATE TABLE ask_source AS
        SELECT i::BIGINT AS transaction_id,
            0.02 / 5339 AS fee_amount,
            228.82 / 5339 AS shipping_charge,
            970.28 / 5339 AS handling_fee,
            3643.89 / 5339 AS service_charge,
            3181.47 / 5339 AS discount_amount,
            314163.22 / 5339 AS adjustment_amount,
            10687.16 / 5339 AS processing_fee,
            CASE WHEN i = 0 THEN 'A' WHEN i = 1 THEN 'B' WHEN i = 2 THEN 'C' END AS segment,
            CASE WHEN i = 0 THEN 536.41 WHEN i = 1 THEN 707.48 WHEN i = 2 THEN 949.82 END AS segment_revenue,
            CASE WHEN i = 0 THEN 'Market A' WHEN i = 1 THEN 'Market B' WHEN i = 2 THEN 'Market C'
                WHEN i = 3 THEN 'Market D' WHEN i = 4 THEN 'Market E' END AS country,
            CASE WHEN i = 0 THEN 309847.39 WHEN i = 1 THEN 251681.22 WHEN i = 2 THEN 200848.50
                WHEN i = 3 THEN 147076.48 WHEN i = 4 THEN 99000.00 END AS country_revenue
        FROM range(5339) AS source_rows(i)
    """)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("DATAPILOT_CURRENCY", "GBP")
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))

    active_context = {
        "row_count": 5_339,
        "summary": {"kpis": [{"name": "transaction_count", "value": 5_339}]},
        "numeric_statistics": [
            ["transaction_count", 5_339, 5_339, 5_339, 5_339],
            ["revenue_total", 19_454_747.92, 19_454_747.92, 19_454_747.92, 19_454_747.92],
            ["revenue_display", 19.46, 19.46, 19.46, 19.46],
        ],
        "categorical_top_values": [["country", [
            ["Market A", 1, 0.2], ["Market B", 1, 0.2], ["Market C", 1, 0.2],
            ["Market D", 1, 0.2], ["Market E", 1, 0.2],
        ]]],
        "top_categories": [
            {"country": "Market A", "revenue": 309847.39},
            {"country": "Market B", "revenue": 251681.22},
            {"country": "Market C", "revenue": 200848.50},
            {"country": "Market D", "revenue": 147076.48},
            {"country": "Market E", "revenue": 99000.00},
        ],
        "schema": [["transaction_count", "BIGINT", 0]],
    }
    monkeypatch.setattr(api, "_cached_question_evidence", lambda *_args: {
        "row_count": 5_339,
        "evidence": [{
            "id": "E1", "label": "Verified revenue aggregate",
            "facts": {"revenue_total": 19_454_747.92},
        }],
    })
    monkeypatch.setattr(api, "_cached_ask_dataset_context", lambda *_args: {
        "context": active_context,
        "query_schema": {"table_name": "active_dataset", "columns": [
            {"name": "transaction_id", "type": "BIGINT"},
            {"name": "fee_amount", "type": "DOUBLE"},
            {"name": "shipping_charge", "type": "DOUBLE"},
            {"name": "handling_fee", "type": "DOUBLE"},
            {"name": "service_charge", "type": "DOUBLE"},
            {"name": "discount_amount", "type": "DOUBLE"},
            {"name": "adjustment_amount", "type": "DOUBLE"},
            {"name": "processing_fee", "type": "DOUBLE"},
            {"name": "segment", "type": "VARCHAR"},
            {"name": "segment_revenue", "type": "DOUBLE"},
            {"name": "country", "type": "VARCHAR"},
            {"name": "country_revenue", "type": "DOUBLE"},
        ]},
    })
    monkeypatch.setattr(api, "_cached_ask_run_context", lambda *_args: {
        "analysis_summary": {"kpis": [{"name": "transaction_count", "value": 5_339}]},
        "relational_analysis": {},
        "model_schema": {}, "profile": {}, "metric_verification": {},
        "cohort_rfm": {}, "quality_report": {},
    })
    monkeypatch.setattr(api, "build_pipeline_audit_evidence", lambda *_args, **_kwargs: [])

    live_sql = (
        "SELECT COUNT(*) AS transaction_count, "
        "SUM(fee_amount) AS fee_amount, SUM(shipping_charge) AS shipping_charge, "
        "SUM(handling_fee) AS handling_fee, SUM(service_charge) AS service_charge, "
        "SUM(discount_amount) AS discount_amount, SUM(adjustment_amount) AS adjustment_amount, "
        "SUM(processing_fee) AS processing_fee FROM active_dataset"
    )
    grouped_live_sql = (
        "SELECT segment, SUM(segment_revenue) AS revenue FROM active_dataset "
        "WHERE segment IS NOT NULL GROUP BY segment ORDER BY segment"
    )
    top_countries_sql = (
        "SELECT country, SUM(country_revenue) AS revenue FROM active_dataset "
        "WHERE country IS NOT NULL GROUP BY country ORDER BY revenue DESC LIMIT 5"
    )

    async def generate_live_sql(question, *_args, **_kwargs):
        if "countr" in question.casefold():
            sql = top_countries_sql
        else:
            sql = grouped_live_sql if "segment" in question.casefold() else live_sql
        return {"sql": sql, "provider": "groq", "model": "test-groq"}

    monkeypatch.setattr(api, "generate_readonly_sql", generate_live_sql)
    monkeypatch.setattr(api, "_enrich_entity_labels", lambda _run_dir, result: result)

    answers = {
        "standard": (
            "Revenue was £19,454,747.92 [E1], with a rounded display of £19.46. "
            "The result shows 5,339 transactions, "
            "fee amount £0.02, shipping charge £228.82, handling fee £970.28, "
            "service charge £3,643.89, discount amount £3,181.47, adjustment amount "
            "£314,163.22, and processing fee £10,687.16 [E3]."
        ),
        "multi_row": "The returned amounts were £536.41, £707.48, and £949.82 [E3].",
        "fabricated": "Revenue was £19,454,747.92 [E1], plus a fabricated £999.99 [E1].",
        "top_5": (
            "Top 5 countries by revenue: Market A revenue £309,847.39, Market B revenue £251,681.22, "
            "Market C revenue £200,848.50, Market D revenue £147,076.48, Market E revenue £99,000.00 [E3]."
        ),
    }

    async def fake_route(question, _context_json, _settings, **_kwargs):
        if "countr" in question.casefold():
            answer_key = "top_5"
        elif "segment" in question.casefold():
            answer_key = "multi_row"
        else:
            answer_key = "fabricated" if "extra value" in question.casefold() else "standard"
        return {"answer": answers[answer_key], "provider": "groq", "model": "test-groq"}

    monkeypatch.setattr(api, "route_dataset_chat", fake_route)
    actual_verifier = api.unverified_numeric_claims
    verifier_inputs = []

    def capture_verifier(text, evidence, **kwargs):
        verifier_inputs.append(json.loads(json.dumps(evidence, ensure_ascii=False)))
        return actual_verifier(text, evidence, **kwargs)

    monkeypatch.setattr(api, "unverified_numeric_claims", capture_verifier)
    api.CHAT_RESPONSE_CACHE.clear()

    client = TestClient(api.app)
    response = client.post("/api/chat", json={"run_id": run_id, "question": "Show revenue and fee breakdown"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "groq"
    assert "£19,454,747.92" in payload["answer"]
    assert "£19.46" in payload["answer"]
    assert "£10,687.16" in payload["answer"]
    assert verifier_inputs[0]["currency"]["code"] == "GBP"
    assert verifier_inputs[0]["currency"]["symbol"] == "£"
    assert verifier_inputs[0]["_verified_active_run_context"]["summary"]["kpis"][0]["value"] == 5_339
    live_item = next(item for item in verifier_inputs[0]["evidence"] if item["label"] == "Live DuckDB analytical query result")
    live_result = live_item["facts"]["rows"][0]
    assert live_result["transaction_count"] == 5_339
    assert round(live_result["fee_amount"], 2) == 0.02
    assert round(live_result["shipping_charge"], 2) == 228.82

    api.CHAT_RESPONSE_CACHE.clear()
    multi_row = client.post("/api/chat", json={"run_id": run_id, "question": "Show revenue by segment"})
    assert multi_row.status_code == 200
    multi_payload = multi_row.json()
    assert multi_payload["provider"] == "groq"
    assert all(amount in multi_payload["answer"] for amount in ("£536.41", "£707.48", "£949.82"))
    grouped_item = next(item for item in verifier_inputs[1]["evidence"] if item["label"] == "Live DuckDB analytical query result")
    assert len(grouped_item["facts"]["rows"]) == 3
    assert [float(row["revenue"]) for row in grouped_item["facts"]["rows"]] == [536.41, 707.48, 949.82]

    api.CHAT_RESPONSE_CACHE.clear()
    rejected = client.post("/api/chat", json={"run_id": run_id, "question": "Check revenue with an extra value"})
    assert rejected.status_code == 502
    rejected_payload = rejected.json()
    assert rejected_payload["error"]["code"] == "numeric_verification_failed"
    assert rejected_payload["answer"] == ""
    assert "999.99" not in rejected_payload["answer"]

    api.CHAT_RESPONSE_CACHE.clear()
    top_five = client.post(
        "/api/chat",
        json={"run_id": run_id, "question": "What are the top 5 countries with most revenue?"},
    )
    assert top_five.status_code == 200
    top_five_payload = top_five.json()
    assert top_five_payload["provider"] == "groq"
    assert "Top 5 countries" in top_five_payload["answer"]
    assert "£309,847.39" in top_five_payload["answer"]
    assert "£251,681.22" in top_five_payload["answer"]
    top_five_live = next(
        item for item in verifier_inputs[-1]["evidence"]
        if item["label"] == "Live DuckDB analytical query result"
    )
    assert len(top_five_live["facts"]["rows"]) == 5
    assert verifier_inputs[-1]["_verified_active_run_context"]["top_categories"][0]["revenue"] == 309847.39
    assert verifier_inputs[-1]["_verified_active_run_context"]["categorical_top_values"]["country"]["top_values"][1]["percent_of_rows"] == 0.2


def test_pipeline_prompt_budget_holds_for_large_run_facts():
    facts = {
        "verified_kpis": {"total_revenue": 19_454_747.92, "row_count": 999_589},
        "top_segments": [{"segment": f"Segment {index}", "revenue": index * 123.45} for index in range(100)],
        "anomalies": [{"evidence_id": f"E{index}", "description": "verified anomaly " + "detail " * 500} for index in range(100)],
        "evidence_ids": [f"E{index}" for index in range(1_000)],
        "verbose_diagnostics": [{"notes": "large payload " * 2_000} for _ in range(2_000)],
    }
    system_prompt, user_prompt = llm.build_strategic_prompts(facts, "context " * 100_000)
    estimated_total = llm.estimate_prompt_tokens(system_prompt, user_prompt) + llm.PIPELINE_MAX_OUTPUT_TOKENS

    assert llm.PIPELINE_MAX_INPUT_TOKENS == 4_000
    assert llm.PIPELINE_MAX_OUTPUT_TOKENS == 2_048
    assert llm.PIPELINE_MAX_TOTAL_TOKENS == 6_400
    assert estimated_total < 6_500
    assert estimated_total <= llm.PIPELINE_MAX_TOTAL_TOKENS
    assert "total_revenue" in user_prompt
    assert "evidence_ids" in user_prompt


def test_run_retention_keeps_latest_configured_count(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "_jobs", {})
    monkeypatch.setenv("DATAPILOT_MAX_STORED_RUNS", "5")

    run_ids = [f"run_20261127_{hour:02d}0000" for hour in range(1, 8)]
    for run_id in run_ids:
        (tmp_path / run_id).mkdir()

    assert api._cleanup_stored_runs() == 2
    assert {path.name for path in tmp_path.iterdir()} == set(run_ids[-5:])


@pytest.mark.parametrize("configured_limit", [None, "", "invalid", "0"])
def test_run_retention_defaults_to_twenty_for_missing_or_invalid_limit(tmp_path, monkeypatch, configured_limit):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "_jobs", {})
    monkeypatch.setattr(api, "_active_job_id", None)
    if configured_limit is None:
        monkeypatch.delenv("DATAPILOT_MAX_STORED_RUNS", raising=False)
    else:
        monkeypatch.setenv("DATAPILOT_MAX_STORED_RUNS", configured_limit)

    run_ids = [f"run_20261127_{hour:02d}0000" for hour in range(1, 22)]
    for run_id in run_ids:
        (tmp_path / run_id).mkdir()

    assert api._cleanup_stored_runs() == 1
    assert {path.name for path in tmp_path.iterdir()} == set(run_ids[-20:])


def test_pipeline_prompt_includes_run_currency_and_preserves_verified_share_metrics(monkeypatch):
    monkeypatch.setenv("DATAPILOT_CURRENCY", "GBP")
    facts = {
        "verified_kpis": {"total_revenue": 450.33, "row_count": 5_339},
        "metrics": [
            {"name": "conversion_rate", "value": 10.68, "unit": "percent"},
            {"name": "revenue_share", "value": 2.85, "unit": "%"},
            {"name": "gross_margin_share", "value": 22.94, "unit": "percentage"},
            {"name": "service_rate", "value": 6.42, "unit": "%"},
        ],
        "semantic_profile": {"metrics": [{"name": "revenue", "unit": "currency:GBP"}]},
        "verbose_diagnostics": [{"notes": "irrelevant diagnostic " * 2_000} for _ in range(300)],
    }

    system_prompt, user_prompt = llm.build_strategic_prompts(facts)

    assert "RUN CURRENCY: GBP (£)" in system_prompt
    assert "NEVER use $ unless the run currency is USD" in system_prompt
    assert all(value in user_prompt for value in ("450.33", "10.68", "2.85", "22.94", "6.42"))
    assert llm.estimate_prompt_tokens(system_prompt, user_prompt) <= llm.PIPELINE_MAX_INPUT_TOKENS


def test_active_context_numeric_registry_keeps_original_statistics_and_category_values():
    context = {
        "numeric_statistics": [["amount_metric", 1.0, 2.0, 3.0, 4.0, 555.67]],
        "categorical_top_values": [["channel", [["Online", 1, 0.2, 777.5]]]],
    }

    facts = api._verified_active_run_context_facts(context)
    registered_values = {value for _key, value in llm._fact_numeric_values(facts)}

    assert llm.Decimal("555.67") in registered_values
    assert llm.Decimal("777.5") in registered_values


def test_pipeline_currency_symbol_sanitization_requires_verified_amount():
    facts = {
        "currency": {"code": "GBP", "symbol": "£"},
        "total_revenue": 450.33,
    }

    sanitized = llm._sanitize_mismatched_pipeline_currency_symbols(
        "Revenue was $450.33; an unsupported amount was $999.99.",
        facts,
    )

    assert "Revenue was £450.33" in sanitized
    assert "unsupported amount was $999.99" in sanitized


def test_api_chat_harvests_all_non_currency_context_and_live_sql_numbers(tmp_path: Path, monkeypatch):
    run_id = "run_20261127_145544"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    _write_ask_parquet(run_dir, """
        CREATE TABLE ask_source AS
        SELECT i::BIGINT AS row_id,
            CASE WHEN i = 0 THEN 'Month-to-month' WHEN i = 1 THEN 'One year'
                WHEN i = 2 THEN 'Two year' END AS contract,
            CASE WHEN i = 0 THEN 1544 WHEN i = 1 THEN 1522 WHEN i = 2 THEN 1612 END AS customer_count,
            CASE WHEN i = 0 THEN 0.1509 WHEN i = 1 THEN 0.1452 END AS avg_senior_citizen
        FROM range(7043) AS source_rows(i)
    """)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("DATAPILOT_CURRENCY", "GBP")
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(
        llm_provider="groq", groq_api_key="configured",
    ))

    active_context = {
        "row_count": 7043,
        "rows_received": 7043,
        "rows_kept": 7043,
        "column_count": 4,
        "summary": {"kpis": [{"name": "total_rows", "value": 7043}]},
        "numeric_statistics": [
            ["customer_count", 1522, 1612, 1559.3, 1544],
            ["avg_senior_citizen", 0.0, 0.1509, 0.075, 0.1452],
        ],
        "schema": [
            ["customer_count", "BIGINT", 7040],
            ["avg_senior_citizen", "DOUBLE", 5441],
        ],
    }
    monkeypatch.setattr(api, "_cached_question_evidence", lambda *_args: {
        "row_count": 7043,
        "evidence": [{"id": "E1", "label": "Active run row count", "facts": {"row_count": 7043}}],
    })
    monkeypatch.setattr(api, "_cached_ask_dataset_context", lambda *_args: {
        "context": active_context,
        "query_schema": {"table_name": "active_dataset", "columns": [
            {"name": "row_id", "type": "BIGINT"},
            {"name": "contract", "type": "VARCHAR"},
            {"name": "customer_count", "type": "BIGINT"},
            {"name": "avg_senior_citizen", "type": "DOUBLE"},
        ]},
    })
    monkeypatch.setattr(api, "_cached_ask_run_context", lambda *_args: {
        "analysis_summary": {"kpis": [{"name": "total_rows", "value": 7043}]},
        "relational_analysis": {}, "model_schema": {}, "profile": {},
        "metric_verification": {}, "cohort_rfm": {}, "quality_report": {},
    })
    monkeypatch.setattr(api, "build_pipeline_audit_evidence", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(api, "_enrich_entity_labels", lambda _run_dir, result: result)

    async def generate_live_sql(_question, *_args, **_kwargs):
        return {
            "sql": "SELECT contract, customer_count, avg_senior_citizen FROM active_dataset "
                   "WHERE contract IS NOT NULL ORDER BY customer_count DESC",
            "provider": "groq", "model": "test-groq",
        }

    monkeypatch.setattr(api, "generate_readonly_sql", generate_live_sql)
    prompts = []

    async def fake_route(question, context_json, _settings, **_kwargs):
        prompt = json.loads(context_json)
        prompts.append(prompt)
        if "fabricated" in question.casefold():
            answer = "There are 9,999 customers with a 42.5% senior-citizen rate."
        else:
            answer = (
                "The run contains 7,043 rows. Customer counts are 1,544, 1,522, and 1,612. "
                "Average Senior Citizen ratios are 15.09% and 14.52%; the first ratio is 0.15."
            )
        return {"answer": answer, "provider": "groq", "model": "test-groq"}

    monkeypatch.setattr(api, "route_dataset_chat", fake_route)
    actual_verifier = api.unverified_numeric_claims
    verifier_inputs = []

    def capture_verifier(text, evidence, **kwargs):
        verifier_inputs.append(json.loads(json.dumps(evidence, ensure_ascii=False)))
        return actual_verifier(text, evidence, **kwargs)

    monkeypatch.setattr(api, "unverified_numeric_claims", capture_verifier)
    api.CHAT_RESPONSE_CACHE.clear()
    client = TestClient(api.app)

    valid_response = client.post("/api/chat", json={
        "run_id": run_id,
        "question": "Show customer counts and average senior citizen ratios by contract",
    })
    assert valid_response.status_code == 200
    valid_payload = valid_response.json()
    assert valid_payload["provider"] == "groq"
    assert all(value in valid_payload["answer"] for value in ("7,043", "1,544", "1,522", "1,612", "15.09%", "14.52%"))
    assert "currency" not in prompts[0]
    assert actual_verifier("The average flag was £0.15.", verifier_inputs[0], question="average flag") == []

    api.CHAT_RESPONSE_CACHE.clear()
    fabricated_response = client.post("/api/chat", json={
        "run_id": run_id,
        "question": "Show customer counts and average senior citizen ratios by contract, with a fabricated answer.",
    })
    assert fabricated_response.status_code == 502
    fabricated_payload = fabricated_response.json()
    assert fabricated_payload["error"]["code"] == "numeric_verification_failed"
    assert fabricated_payload["answer"] == ""
    assert "9,999" not in fabricated_payload["answer"]
    assert "42.5%" not in fabricated_payload["answer"]
    assert "£" not in fabricated_payload["answer"]


def test_context_number_harvester_normalizes_numeric_strings_and_percentages():
    numbers = llm._harvest_all_context_numbers({
        "row_count": "7,043",
        "rows": [{"customers": "1,544", "senior_ratio": 0.1509}, {"senior_ratio": 0.1452}],
    })

    assert llm.Decimal("7043") in numbers
    assert llm.Decimal("1544") in numbers
    assert llm.Decimal("0.1509") in numbers
    assert llm.Decimal("15.09") in numbers
    assert llm.Decimal("15.1") in numbers
    assert llm.Decimal("14.52") in numbers
    assert llm.Decimal("14.5") in numbers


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
        _env_file=None, llm_provider="groq", groq_api_key="", freellmapi_enabled=False, ollama_chat_base_url="",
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

    assert response["provider"] == "local-deterministic-sql"
    assert "row count" in response["answer"].casefold()
    assert "| 2 |" in response["answer"]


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
    generation_options = []
    live_ids = []

    async def generate_sql(_question, context_json, _settings, **kwargs):
        generated_contexts.append(json.loads(context_json))
        generation_options.append(kwargs)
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
    assert generation_options[0]["ask_ai"] is True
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
    generated_sql = []

    async def generate_live_distribution_sql(question, query_context, _settings, **_kwargs):
        sql = api.build_variation_summary_sql(question, [
            {"name": "Invoice", "type": "VARCHAR"},
            {"name": "revenue", "type": "DOUBLE"},
        ])
        assert sql is not None
        generated_sql.append(sql)
        return {"sql": sql, "provider": "groq", "model": "test"}

    monkeypatch.setattr(api, "generate_readonly_sql", generate_live_distribution_sql)
    api._cached_question_evidence.cache_clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    executed_queries = []

    execute_query = api.execute_read_only_analytical_query

    def record_query(path, sql, **kwargs):
        primary_path = path["active_dataset"] if isinstance(path, dict) else path
        executed_queries.append((Path(primary_path), sql, kwargs.get("columns")))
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
    assert generated_sql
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
    assert generation_calls[0]["ask_ai"] is True
    assert generation_calls[1]["ask_ai"] is True
    assert generation_calls[1]["repair_error"]


@pytest.mark.parametrize("question", [
    "What is the profit margin?",
    "What is the 38.4% net profit margin?",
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


@pytest.mark.parametrize("monetary_column", ["gmv", "total_revenue", "revenue", "payment_value", "item_price", "price"])
def test_rfm_sql_uses_a_monetary_column_present_in_the_active_schema(monetary_column):
    columns = [
        {"name": "customer_id", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "order_purchase_timestamp", "type": "TIMESTAMP", "table": "active_dataset"},
        {"name": monetary_column, "type": "DOUBLE", "table": "active_dataset"},
    ]

    plan = plan_deterministic_analytical_sql("Show RFM customer segments", columns)

    assert plan is not None and plan["intent"] == "rfm_segments"
    assert f'COALESCE(SUM("{monetary_column}"), 0) AS monetary' in plan["sql"]

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            f'CREATE TABLE active_dataset (customer_id VARCHAR, order_purchase_timestamp TIMESTAMP, "{monetary_column}" DOUBLE)'
        )
        connection.executemany(
            f'INSERT INTO active_dataset VALUES (?, ?, ?)',
            [
                ("a", "2025-01-01", 10.0), ("a", "2025-01-02", 15.0),
                ("b", "2025-01-02", 45.0), ("c", "2025-01-03", 5.0),
                ("d", "2025-01-04", 25.0),
            ],
        )
        rows = connection.execute(plan["sql"]).fetchall()
    finally:
        connection.close()

    assert sum(row[1] for row in rows) == 4
    assert sum(row[3] for row in rows) == pytest.approx(100.0)


@pytest.mark.parametrize("monetary_column", ["gmv", "item_price", "payment_value", "revenue", "price"])
def test_average_price_sql_uses_a_present_active_dataset_monetary_column(monetary_column):
    columns = [
        {"name": "category", "type": "VARCHAR", "table": "active_dataset"},
        {"name": monetary_column, "type": "DOUBLE", "table": "active_dataset"},
        {"name": "price", "type": "DOUBLE", "table": "pricing_lookup"},
    ]

    plan = plan_deterministic_analytical_sql("What is the average price by category?", columns)

    assert plan is not None
    assert f'AVG("{monetary_column}")' in plan["sql"]
    if monetary_column != "price":
        assert 'AVG("price")' not in plan["sql"]

    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            f'CREATE TABLE active_dataset (category VARCHAR, "{monetary_column}" DOUBLE)'
        )
        connection.execute(
            f'CREATE TABLE pricing_lookup ("price" DOUBLE)'
        )
        connection.executemany(
            f'INSERT INTO active_dataset VALUES (?, ?)',
            [("A", 10.0), ("A", 20.0), ("B", 30.0)],
        )
        connection.execute('INSERT INTO pricing_lookup VALUES (999.0)')
        connection.execute(plan["sql"]).fetchall()
    finally:
        connection.close()


def test_ask_full_population_metrics_uses_persisted_artifacts_and_caches(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run_cached_metrics"
    run_dir.mkdir()
    parquet = run_dir / "master_analytics.parquet"
    parquet.write_bytes(b"fingerprint-only")
    (run_dir / "metrics_registry.json").write_text(json.dumps({
        "canonical_revenue": {
            "label": "Full Revenue", "value": 140.0, "source_column": "gmv", "aggregation": "sum",
        },
        "canonical_orders": {
            "label": "Eligible Orders", "value": 12, "source_column": "order_id", "aggregation": "count_distinct",
        },
    }), encoding="utf-8")
    (run_dir / "metric_verification.json").write_text(json.dumps({
        "master_metric": {"metric_name": "gmv", "status": "verified", "verified": True},
    }), encoding="utf-8")
    api._ASK_POPULATION_METRICS_CACHE.clear()
    monkeypatch.setattr(
        api,
        "execute_read_only_analytical_query",
        lambda *_args, **_kwargs: pytest.fail("Persisted metrics should avoid a population scan"),
    )

    first = api._ask_full_population_metrics(
        parquet,
        {"tables": [{"name": "active_dataset", "columns": [{"name": "gmv", "type": "DOUBLE"}]}]},
        {"canonical_revenue": {"value": 12.5}},
    )
    first["canonical_revenue"]["value"] = -1
    second = api._ask_full_population_metrics(
        parquet,
        {"tables": [{"name": "active_dataset", "columns": [{"name": "gmv", "type": "DOUBLE"}]}]},
    )

    assert second["canonical_revenue"]["value"] == 140.0
    assert second["canonical_orders"]["value"] == 12
    assert second["metric_verification"]["status"] == "verified"


def test_olist_payment_and_delivery_plans_use_registered_source_tables(tmp_path: Path):
    run_dir = tmp_path / "run_olist_tables"
    run_dir.mkdir()
    (run_dir / "master_analytics.csv").write_text("order_id\norder-1\norder-2\n", encoding="utf-8")
    (run_dir / "olist_order_payments_dataset.csv").write_text(
        "order_id,payment_type,payment_value\norder-1,credit_card,10\norder-2,voucher,25\n",
        encoding="utf-8",
    )
    (run_dir / "olist_order_reviews_dataset.csv").write_text(
        "order_id,review_score\norder-1,5\norder-2,2\n", encoding="utf-8"
    )
    (run_dir / "olist_orders_dataset.csv").write_text(
        "order_id,order_delivered_customer_date,order_estimated_delivery_date\n"
        "order-1,2020-01-01,2020-01-02\norder-2,2020-01-05,2020-01-03\n",
        encoding="utf-8",
    )
    sources = api._ask_dataset_sources(run_dir)
    assert "olist_order_payments_dataset" in sources
    assert "olist_order_reviews_dataset" in sources
    assert "olist_orders_dataset" in sources

    tables = [
        {"name": "active_dataset", "columns": [{"name": "order_id", "type": "VARCHAR"}]},
        {"name": "master_analytics", "columns": [{"name": "order_id", "type": "VARCHAR"}]},
        {"name": "olist_order_payments_dataset", "columns": [
            {"name": "order_id", "type": "VARCHAR"},
            {"name": "payment_type", "type": "VARCHAR"},
            {"name": "payment_value", "type": "DOUBLE"},
        ]},
        {"name": "olist_order_reviews_dataset", "columns": [
            {"name": "order_id", "type": "VARCHAR"}, {"name": "review_score", "type": "DOUBLE"},
        ]},
        {"name": "olist_orders_dataset", "columns": [
            {"name": "order_id", "type": "VARCHAR"},
            {"name": "order_delivered_customer_date", "type": "TIMESTAMP"},
            {"name": "order_estimated_delivery_date", "type": "TIMESTAMP"},
        ]},
    ]
    context = {"query_schema": {"tables": tables}}
    active_columns = tables[0]["columns"]

    payment_plan = plan_deterministic_analytical_sql(
        "Show payment methods and payment value", active_columns, compact_context=context
    )
    assert payment_plan["intent"] == "payment_method_breakdown"
    payment_result = api.execute_read_only_analytical_query(
        sources, payment_plan["sql"], columns=active_columns, table_schemas=tables
    )
    assert {row["Payment Type"]: row["Total Payment Value"] for row in payment_result["rows"]} == {
        "credit_card": 10.0, "voucher": 25.0,
    }

    review_plan = plan_deterministic_analytical_sql(
        "Compare review scores for late versus on-time deliveries", active_columns, compact_context=context
    )
    assert review_plan["intent"] == "delivery_review_comparison"
    review_result = api.execute_read_only_analytical_query(
        sources, review_plan["sql"], columns=active_columns, table_schemas=tables
    )
    assert {row["Delivery Status"]: row["Average Review Score"] for row in review_result["rows"]} == {
        "Late": 2.0, "On time": 5.0,
    }


def test_pipeline_audit_passes_delivery_and_insight_artifacts_as_bounded_evidence(tmp_path: Path):
    (tmp_path / "delivery_driver_analysis.json").write_text(json.dumps({
        "sample_rows": 42,
        "statistical_tests": [{"test": "chi_square_independence", "driver": "payment_methods", "p_value": 0.03}],
        "feature_importance": [{"feature": "freight_value", "mean_roc_auc_drop": 0.12}],
        "warnings": ["Association is not causation."],
    }), encoding="utf-8")
    (tmp_path / "insights.csv").write_text(
        "id,category,title,finding,so_what,evidence,confidence\n"
        "I1,Delivery,Improve delivery,Delayed orders score lower,Review carrier SLAs,Verified comparison,High\n",
        encoding="utf-8",
    )

    evidence = api.build_pipeline_audit_evidence(tmp_path)

    delivery = next(item for item in evidence if item["label"] == "Verified delivery driver statistical and feature analyses")
    insight = next(item for item in evidence if item["label"] == "Stored full-run findings and recommendations")
    assert delivery["facts"]["sample_rows"] == 42
    assert delivery["facts"]["statistical_tests"][0]["p_value"] == 0.03
    assert delivery["facts"]["feature_importance"][0]["feature"] == "freight_value"
    assert insight["facts"]["insights"][0]["finding"] == "Delayed orders score lower"


def test_ask_ai_multitable_olist_5_canonical_questions_return_http_200_with_verified_metrics(tmp_path: Path, monkeypatch):
    import pandas as pd

    run_id = "run_20261208_120001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()

    # Construct an Olist-shaped multi-table run directory with master parquet + source CSVs + persisted artifacts
    pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "customer_unique_id": ["cu1", "cu2", "cu3", "cu4"],
        "order_status": ["delivered", "delivered", "delivered", "canceled"],
        "customer_state": ["SP", "SP", "RJ", "MG"],
        "gmv": [500.0, 300.0, 200.0, 0.0],
        "product_categories": ["health_beauty", "watches_gifts", "health_beauty", "tools"],
        "payment_methods": ["credit_card", "boleto", "voucher", "debit_card"],
        "order_purchase_timestamp": ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"],
        "order_delivered_customer_date": ["2018-01-05", "2018-01-12", "2018-01-06", None],
        "order_estimated_delivery_date": ["2018-01-10", "2018-01-10", "2018-01-10", "2018-01-10"],
        "average_review_score": [5.0, 2.0, 4.0, 1.0],
    }).to_parquet(run_dir / "master_analytics.parquet", index=False)

    pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "order_status": ["delivered", "delivered", "delivered", "canceled"],
        "order_delivered_customer_date": ["2018-01-05", "2018-01-12", "2018-01-06", None],
        "order_estimated_delivery_date": ["2018-01-10", "2018-01-10", "2018-01-10", "2018-01-10"],
    }).to_csv(run_dir / "cleaned_olist_orders_dataset.csv", index=False)
    pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "payment_type": ["credit_card", "boleto", "voucher", "debit_card"],
        "payment_value": [500.0, 300.0, 200.0, 50.0],
    }).to_csv(run_dir / "cleaned_olist_order_payments_dataset.csv", index=False)
    pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "review_score": [5.0, 2.0, 4.0, 1.0],
    }).to_csv(run_dir / "cleaned_olist_order_reviews_dataset.csv", index=False)
    pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o3"],
        "product_id": ["p1", "p1", "p2", "p1"],
        "price": [250.0, 250.0, 300.0, 200.0],
    }).to_csv(run_dir / "cleaned_olist_order_items_dataset.csv", index=False)
    pd.DataFrame({
        "product_id": ["p1", "p2"],
        "product_category_name": ["beleza_saude", "relogios_presentes"],
    }).to_csv(run_dir / "cleaned_olist_products_dataset.csv", index=False)
    pd.DataFrame({
        "product_category_name": ["beleza_saude", "relogios_presentes"],
        "product_category_name_english": ["health_beauty", "watches_gifts"],
    }).to_csv(run_dir / "cleaned_product_category_name_translation.csv", index=False)
    (run_dir / "olist_analysis.json").write_text(json.dumps({
        "gross_merchandise_value": 1000.0,
        "eligible_orders": 3,
        "total_orders": 4,
        "top_categories": [
            {"category_english": "health_beauty", "total_item_revenue": 700.0, "units_sold": 3},
            {"category_english": "watches_gifts", "total_item_revenue": 300.0, "units_sold": 1},
        ],
        "top_states": [
            {"state": "SP", "gmv": 800.0, "share_pct": 80.0},
            {"state": "RJ", "gmv": 200.0, "share_pct": 20.0},
        ],
    }), encoding="utf-8")
    (run_dir / "payment_method_breakdown.csv").write_text(
        "payment_type,orders,payment_value\n"
        "credit_card,1,500.0\nboleto,1,300.0\nvoucher,1,200.0\ndebit_card,1,50.0\n",
        encoding="utf-8",
    )
    (run_dir / "delivery_driver_analysis.json").write_text(json.dumps({
        "delivery_timing_impact": {"on_time_avg_review": 4.5, "late_avg_review": 2.0, "gap": 2.5},
    }), encoding="utf-8")
    (run_dir / "metrics_registry.json").write_text(json.dumps({
        "canonical_revenue": {"label": "GMV", "value": 1000.0, "source_column": "gmv", "aggregation": "sum"},
        "canonical_orders": {"label": "Eligible Orders", "value": 3, "source_column": "order_id", "aggregation": "count_distinct"},
    }), encoding="utf-8")

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(
            _env_file=None, llm_provider="disabled", freellmapi_enabled=False, ollama_chat_base_url="",
        ),
    )
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    client = TestClient(api.app)

    questions_and_checks = [
        ("What are the total GMV and total orders?", ("1,000", "3", "4")),
        ("Compare payment methods and their share", ("credit_card", "boleto", "voucher", "debit_card", "47.6")),
        ("What are the top product categories by GMV and units sold?", ("health_beauty", "700")),
        ("Which customer states generate the most GMV and what is their share?", ("SP", "800")),
        ("Compare average review scores for on-time vs late deliveries", ("4.5", "2")),
    ]
    for question, expected_tokens in questions_and_checks:
        response = client.post("/api/chat", json={"run_id": run_id, "question": question})
        assert response.status_code == 200, f"{question}: {response.text}"
        ans = response.json()["answer"]
        assert "could not derive" not in ans.casefold(), f"{question}: gave up: {ans}"
        for token in expected_tokens:
            assert token in ans, f"{question}: expected {token!r} in {ans!r}"


def test_ask_routes_gemini_and_ollama_with_live_sql_evidence(tmp_path: Path, monkeypatch):
    import pandas as pd

    run_id = "run_20261208_150000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    pd.DataFrame({
        "customer_state": ["SP", "SP", "RJ"],
        "gmv": [500.0, 300.0, 200.0],
        "order_id": ["o1", "o2", "o3"],
    }).to_parquet(run_dir / "master_analytics.parquet", index=False)

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    seen_contexts: list[dict] = []

    async def fake_gemini(_question, context_json, _candidate):
        payload = json.loads(context_json)
        seen_contexts.append(payload)
        live = next(
            item for item in payload["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        return f"SP leads with 800.00 [{live['id']}].", "gemini-3.8-flash"

    async def generate_gemini_sql(question, context_json, _settings, **_kwargs):
        query_context = json.loads(context_json)
        plan = plan_deterministic_analytical_sql(question, query_context["columns"])
        assert plan is not None
        return {"sql": plan["sql"], "provider": "gemini", "model": "gemini-3.8-flash"}

    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(llm_provider="gemini", gemini_api_key="configured"),
    )
    monkeypatch.setattr(llm_router, "_gemini_answer", fake_gemini)
    monkeypatch.setattr(api, "generate_readonly_sql", generate_gemini_sql)
    monkeypatch.setattr(
        llm_router,
        "_ollama_candidate_available",
        lambda _settings: asyncio.sleep(0, result=True),
    )

    response = api.ask_dataset(api.AskRequest(
        question="Which customer states generate the most GMV?",
        run_id=run_id,
    ))
    assert response["provider"] == "gemini"
    assert response["model"] == "gemini-3.8-flash"
    assert "SP leads with 800.00" in response["answer"]
    assert any(
        item["label"] == "Live DuckDB analytical query result"
        for item in seen_contexts[0]["question_evidence"]
    )

    async def fake_ollama(_question, context_json, _settings):
        payload = json.loads(context_json)
        live = next(
            item for item in payload["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        return f"Ollama verified SP at 800.00 [{live['id']}].", "qwen2.5:3b"

    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(llm_provider="groq", groq_api_key=""),
    )
    monkeypatch.setattr(llm_router, "_ollama_answer", fake_ollama)

    ollama_response = api.ask_dataset(api.AskRequest(
        question="Which customer states generate the most GMV?",
        run_id=run_id,
    ))
    assert ollama_response["provider"] == "ollama"
    assert ollama_response["model"] == "qwen2.5:3b"
    assert "Ollama verified SP at 800.00" in ollama_response["answer"]


def test_deterministic_planner_returns_none_for_unmapped_domain_concepts():
    olist_columns = [
        {"name": "order_id", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "customer_state", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "freight_value", "type": "DOUBLE", "table": "active_dataset"},
        {"name": "price", "type": "DOUBLE", "table": "active_dataset"},
        {"name": "product_category_name", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "payment_type", "type": "VARCHAR", "table": "active_dataset"},
    ]

    for question in (
        "What is our CAC and marketing ROI by channel?",
        "Show marketing ROI by acquisition channel",
        "What is our conversion rate by state?",
        "What is the average widget weight by warehouse?",
        "What is our CAC by product category?",
    ):
        assert plan_deterministic_analytical_sql(question, olist_columns) is None, question

    marketing_columns = [
        {"name": "channel", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "marketing_spend", "type": "DOUBLE", "table": "active_dataset"},
        {"name": "cac", "type": "DOUBLE", "table": "active_dataset"},
        {"name": "marketing_roi", "type": "DOUBLE", "table": "active_dataset"},
    ]
    mapped_plan = plan_deterministic_analytical_sql(
        "What is our CAC and marketing ROI by channel?",
        marketing_columns,
    )
    assert mapped_plan is not None
    assert mapped_plan["dimension"] == "channel"


def test_repeat_customer_rate_plan_uses_full_population_not_rfm_segments():
    columns = [
        {"name": "order_id", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "customer_unique_id", "type": "VARCHAR", "table": "active_dataset"},
        {"name": "order_status", "type": "VARCHAR", "table": "active_dataset"},
    ]
    compact_context = {"metrics_registry": {
        "canonical_orders": {
            "source_column": "order_id",
            "eligibility_column": "order_status",
            "excluded_statuses": ["canceled", "cancelled", "unavailable"],
        },
        "canonical_customers": {"source_column": "customer_unique_id"},
    }}

    plan = plan_deterministic_analytical_sql(
        "How many eligible orders, unique customers, and what is the repeat customer rate?",
        columns,
        compact_context=compact_context,
    )

    assert plan is not None
    assert plan["intent"] == "repeat_rate"
    assert '"order_status"' in plan["sql"]
    assert '"Eligible Orders"' in plan["sql"]
    assert '"Unique Customers"' in plan["sql"]
    assert '"Repeat Customer Rate (%)"' in plan["sql"]
    assert "RFM" not in plan["sql"]


def test_complete_month_plan_uses_registered_metric_and_cutoff_metadata():
    columns = [
        {"name": "order_purchase_timestamp", "type": "TIMESTAMP", "table": "active_dataset"},
        {"name": "order_approved_at", "type": "TIMESTAMP", "table": "active_dataset"},
        {"name": "order_delivered_customer_date", "type": "TIMESTAMP", "table": "active_dataset"},
        {"name": "gmv", "type": "DOUBLE", "table": "active_dataset"},
    ]
    complete_periods = [
        {"period": "2017-11", "status": "complete", "excluded_from_growth": False},
        {
            "period": "2018-09", "status": "incomplete", "period_status": "Incomplete / Cutoff Period",
            "excluded_from_growth": True, "observed_start": "2018-09-03T09:06:57",
            "observed_end": "2018-09-29T09:13:03", "records": 1, "source_records": 16,
        },
        {
            "period": "2018-10", "status": "incomplete", "period_status": "Incomplete / Cutoff Period",
            "excluded_from_growth": True, "observed_start": "2018-10-01T15:30:09",
            "observed_end": "2018-10-17T17:30:18", "records": 0, "source_records": 4,
        },
    ]
    plan = plan_deterministic_analytical_sql(
        "What is the highest revenue among complete months, and why are September and October 2018 flagged?",
        columns,
        compact_context={"metrics_registry": {
            "canonical_revenue": {"source_column": "gmv", "label": "Net Merchandise Revenue"},
            "periods": {"grain": "Month", "values": complete_periods},
        }},
    )

    assert plan is not None
    assert plan["intent"] == "complete_period_ranking"
    assert plan["time_col"] == "order_purchase_timestamp"
    assert '"gmv"' in plan["sql"]
    assert "2017-11" in plan["sql"]
    assert "2018-09" not in plan["sql"] and "2018-10" not in plan["sql"]
    assert {row["period"] for row in plan["period_completeness"]["cutoff_periods"]} == {"2018-09", "2018-10"}
    formatted = __import__("agent.chat_context", fromlist=["format_deterministic_analyst_response"]).format_deterministic_analyst_response(
        "What is the highest revenue among complete months, and why are September and October 2018 flagged?",
        query_result={"columns": ["Year Month", "Total Revenue"], "rows": [["2017-11", 1003862.14]]},
        query_plan=plan,
        evidence_id="E1",
        context_data={"currency": {"symbol": "R$"}},
    )
    assert "2018-09" in formatted and "2018-10" in formatted
    assert "2018-09-03" in formatted
    assert "not treated as a null month" in formatted

    annual_context = {"metrics_registry": {
        "canonical_revenue": {"source_column": "gmv", "label": "Net Merchandise Revenue"},
        "periods": {"grain": "Year", "values": complete_periods},
    }}
    assert plan_deterministic_analytical_sql(
        "What is the highest revenue among complete months?",
        columns,
        compact_context=annual_context,
    ) is None


def test_english_category_plan_uses_three_table_join_and_returns_revenue_and_units():
    item_table = {"name": "cleaned_olist_order_items_dataset", "columns": [
        {"name": "order_id", "type": "VARCHAR"}, {"name": "product_id", "type": "VARCHAR"},
        {"name": "price", "type": "DOUBLE"}, {"name": "quantity", "type": "INTEGER"},
    ]}
    product_table = {"name": "cleaned_olist_products_dataset", "columns": [
        {"name": "product_id", "type": "VARCHAR"}, {"name": "product_category_name", "type": "VARCHAR"},
    ]}
    translation_table = {"name": "cleaned_product_category_name_translation", "columns": [
        {"name": "product_category_name", "type": "VARCHAR"},
        {"name": "product_category_name_english", "type": "VARCHAR"},
    ]}
    query_schema = {"tables": [item_table, product_table, translation_table], "relationships": [
        {"fromTable": item_table["name"], "fromColumn": "product_id", "toTable": product_table["name"],
         "toColumn": "product_id", "cardinality": "many-to-one", "preaggregationMode": "deduplicate"},
        {"fromTable": product_table["name"], "fromColumn": "product_category_name", "toTable": translation_table["name"],
         "toColumn": "product_category_name", "cardinality": "many-to-one", "preaggregationMode": "deduplicate"},
    ]}
    columns = [
        {"name": name, "type": dtype, "table": "active_dataset"}
        for name, dtype in (("order_purchase_timestamp", "TIMESTAMP"), ("gmv", "DOUBLE"))
    ]

    plan = plan_deterministic_analytical_sql(
        "Top 10 product categories in English by total item revenue and units sold",
        columns,
        compact_context={"query_schema": query_schema},
    )

    assert plan is not None
    assert plan["multitable_category"] is True
    assert "cleaned_olist_order_items_dataset" in plan["sql"]
    assert "cleaned_olist_products_dataset" in plan["sql"]
    assert "cleaned_product_category_name_translation" in plan["sql"]
    assert "cleaned_olist_orders_dataset" not in plan["sql"]
    assert '"Total Item Revenue"' in plan["sql"]
    assert '"Units Sold"' in plan["sql"]
    assert '"Order Count"' not in plan["sql"]
    assert "SUM(TRY_CAST(f.\"quantity\" AS DOUBLE))" in plan["sql"]


def test_dynamic_fallback_title_uses_actual_requested_metrics():
    from agent.chat_context import _dynamic_query_title

    title = _dynamic_query_title(
        "What are the average item price and product photos count?",
        {"title": "Top 10 Product Categories by Gmv", "dimension": "product_category"},
        ["Average Item Price", "Product Photos Count"],
    )

    assert title == "Average Item Price and Product Photos Count"


def test_greeting_reports_source_table_count_not_duckdb_relation_count(tmp_path: Path, monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient
    import agent.api as api

    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("DATAPILOT_OUTPUT_ROOT", str(tmp_path))
    run_id = "run_20261223_000001_abcdef012345"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    # Primary parquet + 9 cleaned source CSVs + derived CSV marts (produces 28+ DuckDB catalog aliases)
    pd.DataFrame({"order_id": ["o1", "o2"], "customer_unique_id": ["c1", "c2"], "payment_value": [50.0, 75.0]}).to_parquet(
        run_dir / "master_analytics.parquet", index=False
    )
    table_names = [
        "olist_customers_dataset",
        "olist_geolocation_dataset",
        "olist_order_items_dataset",
        "olist_order_payments_dataset",
        "olist_order_reviews_dataset",
        "olist_orders_dataset",
        "olist_products_dataset",
        "olist_sellers_dataset",
        "product_category_name_translation",
    ]
    for tbl in table_names:
        pd.DataFrame({"id": [1]}).to_csv(run_dir / f"cleaned_{tbl}.csv", index=False)
    for derived in ("category_revenue", "product_revenue", "cohort_retention", "payment_method_breakdown"):
        pd.DataFrame({"k": [1]}).to_csv(run_dir / f"{derived}.csv", index=False)

    (run_dir / "quality_report.json").write_text(
        json.dumps({"gate_status": "PASS", "tables": {name: {"cleaned_rows": 1} for name in table_names}}),
        encoding="utf-8",
    )
    (run_dir / "metrics_registry.json").write_text(
        json.dumps({
            "canonical_revenue": {"label": "Net Merchandise Revenue", "value": 125.0, "currency_code": "BRL", "currency_symbol": "R$"},
            "canonical_orders": {"label": "Eligible orders", "value": 2},
            "canonical_customers": {"label": "Unique customers", "value": 2},
        }),
        encoding="utf-8",
    )
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({"run_id": run_id, "rows_analysed": 2, "table_count": 9}),
        encoding="utf-8",
    )

    async def _no_llm(*_args, **_kwargs):
        return {"answer": "", "provider": "local-deterministic", "model": None}

    monkeypatch.setattr(api, "route_dataset_chat", _no_llm)
    api.CHAT_RESPONSE_CACHE.clear()

    sources = api._ask_dataset_sources(run_dir)
    assert len(sources) > 20  # Confirm internal DuckDB aliases exceed 9

    client = TestClient(api.app)
    resp = client.post("/api/chat", json={"run_id": run_id, "question": "hi"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["intent"] == "GREETING_OR_HELP"
    assert "9 source table(s)" in body["answer"]
    assert f"{len(sources)} table(s)" not in body["answer"]


