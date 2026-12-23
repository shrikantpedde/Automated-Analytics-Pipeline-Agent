from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agent.config import Settings
from agent.llm import verify_numeric_claims
from agent.llm_router import (
    ChatProviderError,
    clear_provider_cooldowns,
    clear_nvidia_model_cache,
    cool_provider_candidate,
    configured_provider_credentials,
    _failover_reason,
    max_output_tokens_for_model,
    OLLAMA_CONNECT_TIMEOUT_SECONDS,
    ProviderModelCandidate,
    provider_model_cooling,
    deterministic_local_answer,
    generate_readonly_sql,
    pipeline_reasoning_effort,
    route_dataset_chat,
    should_failover_provider_error,
    unwrap_answer_text,
)


@pytest.fixture(autouse=True)
def _isolated_provider_cooldowns(monkeypatch):
    clear_provider_cooldowns()
    clear_nvidia_model_cache()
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
    clear_provider_cooldowns()
    clear_nvidia_model_cache()


def _http_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": {"message": "provider error"}})
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def test_pipeline_reasoning_effort_is_low_only_for_gpt_oss_models():
    assert pipeline_reasoning_effort("openai/gpt-oss-20b") == "low"
    assert pipeline_reasoning_effort("openai/gpt-oss-120b") == "low"
    assert pipeline_reasoning_effort("qwen/qwen3.8-27b") is None


def test_groq_advances_through_configured_model_fallbacks_on_404(monkeypatch):
    import agent.llm_router as router

    configured_models = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
    settings = Settings(
        _env_file=None,
        groq_api_key="configured",
        groq_model=configured_models[0],
        groq_models=",".join(configured_models),
    )
    attempted: list[str] = []

    async def fake_groq(_question, _context, _settings, model=None):
        attempted.append(model)
        if len(attempted) < len(configured_models):
            raise _http_error(404)
        return "A concise answer [E1].", model

    monkeypatch.setattr(router, "_groq_answer", fake_groq)
    result = asyncio.run(route_dataset_chat("Question?", "{}", settings))

    assert attempted == list(configured_models)
    assert result["provider"] == "groq"
    assert result["model"] == configured_models[-1]


def test_provider_order_retains_ollama_at_its_configured_position():
    import agent.llm_router as router

    settings = Settings(
        llm_provider="groq",
        llm_provider_order="groq,nvidia,ollama,gemini,openrouter,cloudflare",
    )
    candidates = [
        ProviderModelCandidate(provider=provider, api_key="configured", model=f"{provider}-model")
        for provider in ("groq", "nvidia", "gemini", "openrouter", "cloudflare")
    ]

    sequence = router._provider_attempt_sequence(settings, candidates, include_ollama=True)

    assert [item if isinstance(item, str) else item.provider for item in sequence] == [
        "groq", "nvidia", "ollama", "gemini", "openrouter", "cloudflare",
    ]


def test_ask_ai_provider_order_is_dedicated_and_keeps_configured_model_failovers():
    import agent.llm_router as router

    settings = Settings(
        llm_provider="ollama",
        llm_provider_order="groq,nvidia,ollama,gemini,openrouter,cloudflare",
        ask_ai_provider_order="openrouter,groq,cloudflare,nvidia,gemini,ollama",
    )
    candidates = [
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="groq-primary"),
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="groq-fallback"),
        ProviderModelCandidate(provider="openrouter", api_key="router-key", model="router-primary"),
        ProviderModelCandidate(provider="openrouter", api_key="router-key", model="router-fallback"),
        ProviderModelCandidate(provider="cloudflare", api_key="cf-key", model="cf-primary"),
        ProviderModelCandidate(provider="nvidia", api_key="nvidia-key", model="nvidia-primary"),
        ProviderModelCandidate(provider="gemini", api_key="gemini-key", model="gemini-primary"),
    ]

    sequence = router._provider_attempt_sequence(settings, candidates, include_ollama=True, ask_ai=True)

    assert [item if isinstance(item, str) else f"{item.provider}:{item.model}" for item in sequence] == [
        "openrouter:router-primary",
        "openrouter:router-fallback",
        "groq:groq-primary",
        "groq:groq-fallback",
        "cloudflare:cf-primary",
        "nvidia:nvidia-primary",
        "gemini:gemini-primary",
        "ollama",
    ]


def test_ask_ai_sql_null_response_fails_over_to_next_configured_provider(monkeypatch):
    import agent.llm_router as router

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="groq-key",
        gemini_api_key="gemini-key",
        ask_ai_provider_order="groq,gemini",
    )
    candidates = [
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="configured-groq"),
        ProviderModelCandidate(provider="gemini", api_key="gemini-key", model="configured-gemini"),
    ]
    attempted = []

    async def no_query(_question, _context, _settings, *, model, **_kwargs):
        attempted.append(("groq", model))
        return None, model

    async def query(_question, _context, candidate, **_kwargs):
        attempted.append((candidate.provider, candidate.model))
        return "SELECT COUNT(*) FROM active_dataset", candidate.model

    monkeypatch.setattr(router, "provider_model_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(router, "_groq_sql", no_query)
    monkeypatch.setattr(router, "_gemini_sql", query)

    result = asyncio.run(generate_readonly_sql("How many rows?", "{}", settings, ask_ai=True))

    assert attempted == [("groq", "configured-groq"), ("gemini", "configured-gemini")]
    assert result["provider"] == "gemini"
    assert result["sql"] == "SELECT COUNT(*) FROM active_dataset"
    assert result["routing_diagnostics"]["failover_count"] == 1


def test_ask_ai_uses_configured_provider_models_and_fast_budgets(monkeypatch):
    import agent.llm_router as router

    groq_settings = Settings(
        llm_provider="groq",
        llm_model="global-model-must-not-win",
        groq_model="openai/gpt-oss-20b",
    )
    assert router.provider_models(
        "groq",
        groq_settings,
        {"GROQ_MODEL": "openai/gpt-oss-20b", "LLM_MODEL": "global-model-must-not-win"},
    )[0] == "openai/gpt-oss-20b"

    router_settings = Settings(
        llm_provider="openrouter",
        llm_model="global-model-must-not-win",
        openrouter_models="",
        openrouter_model="router-specific-model",
    )
    assert router.provider_models(
        "openrouter",
        router_settings,
        {"OPENROUTER_MODEL": "router-specific-model", "LLM_MODEL": "global-model-must-not-win"},
    )[0] == "router-specific-model"

    assert router.MAX_ASK_AI_ANSWER_ROUTING_SECONDS == 25.0
    assert router._provider_attempt_timeout_seconds(
        Settings(llm_timeout_seconds=12),
        max_timeout_seconds=router.MAX_ASK_AI_ANSWER_ATTEMPT_TIMEOUT_SECONDS,
        ask_ai=True,
    ) == 8.0
    assert router.MAX_ASK_AI_SQL_ROUTING_SECONDS == 25.0
    assert router.MAX_ASK_AI_SQL_ATTEMPT_TIMEOUT_SECONDS == 8.0
    assert router._provider_attempt_timeout_seconds(
        Settings(_env_file=None, llm_timeout_seconds=90),
        max_timeout_seconds=router.MAX_ASK_AI_ANSWER_ATTEMPT_TIMEOUT_SECONDS,
        ask_ai=True,
    ) == 8.0
    assert router._provider_http_timeout(Settings(_env_file=None, llm_timeout_seconds=12), ask_ai=True).read == 8.0


def test_openrouter_free_model_precedes_legacy_configured_pool():
    import agent.llm_router as router

    settings = Settings(
        openrouter_model="meta-llama/llama-3.3-70b-instruct:free",
        openrouter_models="legacy/router-model,backup/router-model",
    )

    models = router.provider_models("openrouter", settings, {})

    assert models == (
        "meta-llama/llama-3.3-70b-instruct:free",
        "legacy/router-model",
        "backup/router-model",
    )


def test_openrouter_preset_model_is_passed_to_api_verbatim(monkeypatch):
    import agent.llm_router as router

    preset = "@preset/free-stack"
    settings = Settings(openrouter_model=preset, openrouter_models="")
    assert router.provider_models("openrouter", settings, {}) == (preset,)
    candidate = ProviderModelCandidate(
        provider="openrouter",
        api_key="test-key",
        model=router.provider_models(
            "openrouter",
            settings,
            {"OPENROUTER_MODEL": preset, "OPENROUTER_MODELS": preset},
        )[0],
        base_url="https://openrouter.ai/api/v1",
    )
    requests = []

    class FakeResponse:
        status_code = 200
        is_error = False

        def json(self):
            return {
                "model": preset,
                "choices": [{"message": {"content": '{"sql":"SELECT 1"}'}}],
            }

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

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeAsyncClient)

    generated = asyncio.run(router._openai_compatible_sql("Count rows", "{}", candidate))

    assert generated[0] == "SELECT 1"
    assert requests[0]["model"] == "@preset/free-stack"


def test_ask_ai_sql_uses_dedicated_provider_order_and_fast_waterfall(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setattr(router.time, "monotonic", lambda: 100.0)
    settings = Settings(
        llm_provider="ollama",
        llm_provider_order="ollama,gemini",
        ask_ai_provider_order="openrouter,groq,cloudflare,nvidia,gemini,ollama",
    )
    candidates = [
        ProviderModelCandidate(provider=provider, api_key=f"{provider}-key", model=f"{provider}-model")
        for provider in ("gemini", "nvidia", "cloudflare", "groq", "openrouter")
    ]
    attempted = []
    deadlines = []
    timeouts = []

    def fake_candidates(_settings, *, discover_nvidia=True):
        assert discover_nvidia is False
        return candidates

    async def unavailable(provider, *_args, **_kwargs):
        attempted.append(provider)
        raise RuntimeError("provider unavailable")

    async def run_attempt(operation, _settings, *, deadline=None, max_timeout_seconds=None, ask_ai=False):
        deadlines.append(deadline)
        timeouts.append(max_timeout_seconds)
        return await operation()

    monkeypatch.setattr(router, "provider_model_candidates", fake_candidates)
    monkeypatch.setattr(router, "_ollama_candidate_available", lambda _settings: asyncio.sleep(0, result=True))

    async def fake_compatible(_question, _context_json, candidate, **_kwargs):
        return await unavailable(candidate.provider)

    async def fake_groq(*_args, **_kwargs):
        return await unavailable("groq")

    async def fake_gemini(_question, _context, candidate, **_kwargs):
        return await unavailable(candidate.provider)

    async def fake_ollama(*_args, **_kwargs):
        return await unavailable("ollama")

    monkeypatch.setattr(router, "_openai_compatible_sql", fake_compatible)
    monkeypatch.setattr(router, "_groq_sql", fake_groq)
    monkeypatch.setattr(router, "_gemini_sql", fake_gemini)
    monkeypatch.setattr(router, "_generate_ollama_sql", fake_ollama)
    monkeypatch.setattr(router, "_run_provider_attempt", run_attempt)

    with pytest.raises(ChatProviderError):
        asyncio.run(generate_readonly_sql("Count rows", "{}", settings, ask_ai=True))

    assert attempted == ["openrouter", "groq", "cloudflare", "nvidia", "gemini", "ollama"]
    assert deadlines == [125.0] * 6
    assert timeouts == [8.0] * 6


@pytest.mark.parametrize("model", ["auto:fastest", "auto:most-reliable", "auto:balanced"])
def test_freellmapi_preserves_auto_models_and_routes_with_bearer_auth(monkeypatch, model):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="freellmapi",
        freellmapi_enabled=True,
        freellmapi_api_keys="first-key,second-key",
        freellmapi_model=model,
        freellmapi_models="",
    )
    candidates = router.provider_model_candidates(
        settings,
        environ={"FREELLMAPI_BASE_URL": "https://api.freellmapi.com/v1"},
    )
    candidate = next(item for item in candidates if item.provider == "freellmapi")
    assert candidate.model == model
    assert candidate.base_url == "https://api.freellmapi.com/v1"

    requests = []

    class FakeResponse:
        status_code = 200
        is_error = False
        text = ""

        def json(self):
            return {
                "model": model,
                "choices": [{"message": {"content": json.dumps({"answer": "Verified answer [E1]."})}}],
            }

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url, *, headers, json):
            requests.append((url, headers, json))
            return FakeResponse()

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeAsyncClient)
    answer, used_model = asyncio.run(
        router._openai_compatible_answer("freellmapi", "Question?", "{}", candidate)
    )

    assert answer == "Verified answer [E1]."
    assert used_model == model
    assert requests[0][0] == "https://api.freellmapi.com/v1/chat/completions"
    assert requests[0][1]["Authorization"] == "Bearer first-key"
    assert requests[0][2]["model"] == model


def test_freellmapi_blank_key_skips_sql_routing_without_cooldown(monkeypatch):
    import agent.llm_router as router

    settings = Settings(
        _env_file=None,
        llm_provider="freellmapi",
        freellmapi_enabled=True,
        freellmapi_api_key="",
        freellmapi_api_keys="",
        ask_ai_provider_order="freellmapi",
        ollama_chat_base_url="",
    )
    candidates = router.provider_model_candidates(
        settings,
        environ={"FREELLMAPI_API_KEY": "", "FREELLMAPI_API_KEYS": ""},
        discover_nvidia=False,
    )

    result = asyncio.run(generate_readonly_sql("Count rows", "{}", settings, ask_ai=True))
    chat_result = asyncio.run(route_dataset_chat(
        "Summarize the verified data", "{}", settings, allow_ollama=False,
    ))

    assert candidates == []
    assert result == {"sql": None, "provider": "unconfigured", "model": None}
    assert chat_result["provider"] == "local-deterministic"
    assert not any(key[0] == "freellmapi" for key in router._PROVIDER_MODEL_COOLDOWNS)


def test_freellmapi_respects_disable_flag_while_preserving_explicit_enable():
    import agent.llm_router as router

    disabled = Settings(
        _env_file=None,
        llm_provider="freellmapi",
        freellmapi_enabled=False,
        freellmapi_api_key="free-key",
    )
    assert router.provider_model_candidates(disabled, environ={}, discover_nvidia=False) == []
    assert router.provider_model_candidates(
        Settings(_env_file=None, llm_provider="disabled"),
        environ={"FREELLMAPI_ENABLED": "0", "FREELLMAPI_API_KEY": "free-key"},
        discover_nvidia=False,
    ) == []

    enabled = Settings(
        _env_file=None,
        llm_provider="freellmapi",
        freellmapi_enabled=True,
        freellmapi_api_key="free-key",
    )
    candidates = router.provider_model_candidates(enabled, environ={}, discover_nvidia=False)
    assert [(item.provider, item.model) for item in candidates] == [("freellmapi", "auto:fastest")]


def test_ask_ai_fails_over_from_openrouter_403_to_configured_groq_model(monkeypatch):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="groq",
        groq_api_key="groq-key",
        groq_model="openai/gpt-oss-20b",
        openrouter_api_key="router-key",
        ask_ai_provider_order="openrouter,groq,cloudflare,nvidia,gemini,ollama",
    )
    candidates = [
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="openai/gpt-oss-20b"),
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="groq-fallback"),
        ProviderModelCandidate(provider="openrouter", api_key="router-key", model="router-primary"),
        ProviderModelCandidate(provider="openrouter", api_key="router-key", model="router-fallback"),
    ]
    attempts = []

    async def fake_compatible(provider, _question, _context, candidate):
        attempts.append((provider, candidate.model))
        if provider == "openrouter":
            raise _http_error(403)
        return "Verified answer [E1].", candidate.model

    async def fake_groq(_question, _context, _settings, *, model=None):
        attempts.append(("groq", model))
        return "Verified Groq answer [E1].", model

    monkeypatch.setattr(router, "provider_model_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(router, "_openai_compatible_answer", fake_compatible)
    monkeypatch.setattr(router, "_groq_answer", fake_groq)

    result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))

    assert attempts == [
        ("openrouter", "router-primary"),
        ("openrouter", "router-fallback"),
        ("groq", "openai/gpt-oss-20b"),
    ]
    assert result["provider"] == "groq"
    assert result["model"] == "openai/gpt-oss-20b"


def test_chat_attempt_timeout_fails_over_to_next_provider(monkeypatch):
    import agent.llm_router as router

    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_timeout_seconds=1,
        groq_api_key="configured",
        ask_ai_provider_order="groq,nvidia",
    )
    candidates = [
        ProviderModelCandidate(provider="groq", api_key="groq-key", model="slow-model"),
        ProviderModelCandidate(provider="nvidia", api_key="nvidia-key", model="fast-model"),
    ]
    attempted = []

    async def slow_groq(*_args, **_kwargs):
        attempted.append("groq")
        await asyncio.sleep(1.1)
        return "Late answer [E1].", "slow-model"

    async def fast_compatible(provider, _question, _context, candidate):
        attempted.append(provider)
        return "Fallback answer [E1].", candidate.model

    monkeypatch.setattr(router, "provider_model_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(router, "_groq_answer", slow_groq)
    monkeypatch.setattr(router, "_openai_compatible_answer", fast_compatible)
    monkeypatch.setattr(router, "_provider_attempt_timeout_seconds", lambda *_args, **_kwargs: 0.01)

    result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))

    assert attempted == ["groq", "nvidia"]
    assert result["provider"] == "nvidia"
    assert result["routing_diagnostics"]["failover_count"] == 1


@pytest.mark.parametrize("wrapper", ["answer", "response", "text"])
def test_answer_unwrapper_recursively_handles_fenced_and_double_encoded_json(wrapper):
    wrapped = json.dumps({wrapper: json.dumps({"answer": "Verified total: R$ 120.67 [E1]."})})
    fenced = f"```json\n{wrapped}\n```"

    assert unwrap_answer_text(fenced) == "Verified total: R$ 120.67 [E1]."


def test_ask_ai_default_order_prioritizes_configured_live_providers():
    import agent.llm_router as router

    settings = Settings(_env_file=None, llm_provider="groq")
    order = router._provider_order(settings, {}, ask_ai=True)

    assert order[:5] == ["gemini", "groq", "openai", "anthropic", "openrouter"]


def test_offline_ollama_candidate_probe_skips_quietly(monkeypatch, caplog):
    import agent.llm_router as router

    class OfflineAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(router.httpx, "AsyncClient", OfflineAsyncClient)
    settings = Settings(_env_file=None)
    with caplog.at_level("WARNING", logger="agent.llm_router"):
        available = asyncio.run(router._ollama_candidate_available(settings))

    assert not available
    assert not caplog.records


@pytest.mark.parametrize("question", [
    "Which month had the highest revenue?",
    "How many At-Risk customers are there?",
    "What is the total profit margin?",
    "Based on this dataset, what are the top 3 data-backed actions to grow revenue and reduce risk?",
])
def test_groq_answers_dataset_questions_with_full_context(monkeypatch, question):
    import agent.llm_router as router

    settings = Settings(groq_api_key="configured")
    context = json.dumps({
        "available_columns": ["purchase_month", "revenue", "customer_id"],
        "question_evidence": [
            {"id": "E1", "label": "Monthly time-series", "facts": {"peak_month": "2025-01"}},
            {"id": "E2", "label": "RFM segments", "facts": {"segment_counts": {"At-Risk": 12}}},
            {"id": "E3", "label": "Pipeline audit reconciliation", "facts": {"retained_rows": 100}},
        ],
    })
    calls = []

    async def fake_groq(groq_question, groq_context, _settings, model=None):
        calls.append((groq_question, json.loads(groq_context)))
        return "The supplied evidence answers the question [E1].", model

    async def fail_ollama(*_args, **_kwargs):
        pytest.fail("Ollama should not run when Groq succeeds")

    monkeypatch.setattr(router, "_groq_answer", fake_groq)
    monkeypatch.setattr(router, "_ollama_answer", fail_ollama)
    monkeypatch.setattr(router, "deterministic_local_answer", lambda *_args: pytest.fail("Local fallback should not run"))

    result = asyncio.run(route_dataset_chat(question, context, settings))

    assert result["provider"] == "groq"
    assert calls == [(question, json.loads(context))]


def test_groq_rate_limit_rotates_without_retrying_same_model(monkeypatch):
    import agent.llm_router as router

    configured_models = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
    settings = Settings(
        _env_file=None,
        groq_api_key="configured",
        groq_model=configured_models[0],
        groq_models=",".join(configured_models),
    )
    groq_attempts: list[str] = []
    ollama_calls: list[bool] = []

    async def rate_limited(_question, _context, _settings, model=None):
        groq_attempts.append(model)
        raise _http_error(429)

    async def ollama(_question, _context, _settings):
        ollama_calls.append(True)
        return "The answer is 1 [E1].", "qwen2.5-coder"

    monkeypatch.setattr(router, "_groq_answer", rate_limited)
    monkeypatch.setattr(router, "_ollama_answer", ollama)
    monkeypatch.setattr(router, "_ollama_candidate_available", lambda _settings: asyncio.sleep(0, result=True))
    result = asyncio.run(route_dataset_chat("Question?", "{}", settings))

    assert groq_attempts == [configured_models[0]]
    assert router.PROVIDER_HEALTH_REGISTRY.is_open("groq")
    assert ollama_calls == [True]
    assert result["provider"] == "ollama"


def test_provider_cooldown_logs_sanitized_status_and_failure_reason(monkeypatch, caplog):
    import agent.llm_router as router

    monkeypatch.setenv("GROQ_MODELS", "test-model")

    class RateLimited(Exception):
        status_code = 429

    async def rate_limited(*_args, **_kwargs):
        raise RateLimited("HTTP 429: rejected sentinel-provider-key")

    monkeypatch.setattr(router, "_groq_answer", rate_limited)
    settings = Settings(
        llm_provider="groq",
        groq_api_key="sentinel-provider-key",
        groq_model="test-model",
        llm_rate_limit_cooldown_seconds=60,
    )

    with caplog.at_level("WARNING", logger="agent.llm_router"):
        with pytest.raises(ChatProviderError):
            asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))

    assert "status_code=429" in caplog.text
    assert "failure_reason=rate_limit_or_quota" in caplog.text
    assert "sentinel-provider-key" not in caplog.text


def test_multi_key_provider_waterfall_rotates_to_gemini_without_sleep(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setenv("GROQ_API_KEYS", "groq-key-one,\ngroq-key-two")
    monkeypatch.setenv("GROQ_MODELS", "groq-primary")
    monkeypatch.setenv("GEMINI_API_KEYS", "gemini-key-one")
    attempted: list[tuple[str, str]] = []

    class QuotaLimited(Exception):
        status_code = 429
        code = 429

    async def groq(_question, _context, keyed_settings, model=None):
        key = keyed_settings.groq_api_key
        attempted.append(("groq", key))
        raise QuotaLimited("TPD daily quota exhausted")

    async def gemini(_question, _context, candidate):
        attempted.append(("gemini", candidate.api_key))
        return "Verified answer [E1].", candidate.model

    monkeypatch.setattr(router, "_groq_answer", groq)
    monkeypatch.setattr(router, "_gemini_answer", gemini)
    monkeypatch.setattr(asyncio, "sleep", lambda *_args: pytest.fail("provider rotation must not sleep"))

    result = asyncio.run(route_dataset_chat(
        "Question?", "{}", Settings(
            _env_file=None,
            llm_provider="groq",
            groq_api_key="",
            ask_ai_provider_order="groq,gemini",
        ), allow_ollama=False,
    ))

    assert attempted[:2] == [("groq", "groq-key-one"), ("groq", "groq-key-two")]
    assert attempted[2] == ("gemini", "gemini-key-one")
    assert result["provider"] == "gemini"
    assert result["active_provider_model"] == f"gemini:{result['model']}"


def test_qwen_ask_output_limit_is_capped_at_800_tokens():
    assert max_output_tokens_for_model("qwen/qwen3.8-27b", ask_ai=True, requested=1024) == 800


def test_provider_key_discovery_reads_plural_settings_and_prioritizes_selected_provider():
    settings = Settings(
        llm_provider="openrouter",
        groq_api_keys="groq-one\ngroq-two",
        gemini_api_keys="gemini-one",
        openrouter_api_keys="router-one, router-two",
        openai_api_keys="openai-one",
        groq_api_key="",
        gemini_api_key="",
        openrouter_api_key="",
        openai_api_key="",
    )
    credentials = configured_provider_credentials(settings, environ={})

    assert [(item.provider, item.api_key) for item in credentials] == [
        ("openrouter", "router-one"),
        ("openrouter", "router-two"),
        ("groq", "groq-one"),
        ("groq", "groq-two"),
        ("gemini", "gemini-one"),
        ("openai", "openai-one"),
    ]
    assert "router-one" not in repr(credentials)


def test_credential_discovery_ignores_unexpanded_placeholders_and_deduplicates():
    settings = Settings(
        llm_provider="disabled",
        groq_api_key="", groq_api_keys="",
        gemini_api_key="", gemini_api_keys="",
        openrouter_api_key="", openrouter_api_keys="",
        openai_api_key="", openai_api_keys="",
        nvidia_api_key="", nvidia_api_keys="",
        cloudflare_api_key="", cloudflare_api_keys="", cloudflare_account_id="",
    )
    credentials = configured_provider_credentials(settings, environ={
        "GROQ_API_KEYS": "${GROQ_API_KEY},live-groq-key, live-groq-key, ${MISSING}",
        "GEMINI_API_KEYS": "${GEMINI_API_KEY}",
    })

    assert [(item.provider, item.api_key) for item in credentials] == [("groq", "live-groq-key")]


@pytest.mark.parametrize("status_code", [404, 410])
def test_missing_or_retired_model_gets_configurable_short_cooldown(status_code):
    candidate = ProviderModelCandidate(
        provider="nvidia", api_key="nvidia-test-key", model="model-that-is-gone",
    )
    error = _http_error(status_code)
    cooldown_seconds = cool_provider_candidate(
        candidate,
        error,
        Settings(llm_provider="nvidia", nvidia_api_key="nvidia-test-key"),
        environ={},
    )

    assert _failover_reason(status_code, error) == "model_unavailable"
    assert should_failover_provider_error(error)
    assert cooldown_seconds == 900
    assert provider_model_cooling(candidate)


def test_ollama_probe_uses_bounded_connect_timeout(monkeypatch):
    import agent.llm_router as router

    captured_timeouts = []

    class TagsResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "gemma4:12b"}]}

    class FakeAsyncClient:
        def __init__(self, *, timeout):
            captured_timeouts.append(timeout)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            return TagsResponse()

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeAsyncClient)
    asyncio.run(router._require_ollama_model("http://localhost:11434", "gemma4:12b"))

    assert captured_timeouts
    assert captured_timeouts[0].connect == OLLAMA_CONNECT_TIMEOUT_SECONDS
    assert captured_timeouts[0].connect <= 2.0


def test_nvidia_and_cloudflare_candidates_rotate_after_429(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setenv("NVIDIA_API_KEYS", "nvidia-key-one")
    monkeypatch.setenv("CLOUDFLARE_API_KEYS", "cloudflare-key-one")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "cf-account-one")

    model_requests = []

    def discover_models(url, **kwargs):
        model_requests.append((url, kwargs["headers"]["Authorization"]))
        return ModelResponse()

    monkeypatch.setattr(router.httpx, "get", discover_models)
    settings = Settings(
        llm_provider="nvidia", llm_model="",
        groq_api_keys="",
        groq_api_key="", gemini_api_key="", openrouter_api_key="", openai_api_key="",
        nvidia_api_key="", cloudflare_api_key="", cloudflare_account_id="",
    )
    candidates = router.provider_model_candidates(settings)
    assert [(item.provider, item.model) for item in candidates[:2]] == [
        ("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
        ("cloudflare", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
    ]
    assert candidates[1].base_url == (
        "https://api.cloudflare.com/client/v4/accounts/cf-account-one/ai/v1"
    )
    router.provider_model_candidates(settings)
    assert model_requests == []

    attempted: list[tuple[str, str]] = []

    async def fake_openai_compatible(provider, _question, _context, candidate):
        attempted.append((provider, candidate.model))
        if provider == "nvidia":
            raise _http_error(429)
        return "Verified response [E1].", candidate.model

    monkeypatch.setattr(router, "_openai_compatible_answer", fake_openai_compatible)
    monkeypatch.setattr(asyncio, "sleep", lambda *_args: pytest.fail("provider rotation must not sleep"))
    result = asyncio.run(route_dataset_chat(
        "Question?", "{}", settings, allow_ollama=False,
    ))

    assert attempted == [
        ("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
        ("cloudflare", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
    ]
    assert result["provider"] == "cloudflare"


def test_router_returns_clear_local_guidance_when_offline_fallback_returns_none(monkeypatch):
    import agent.llm_router as router

    async def unavailable_groq(*_args, **_kwargs):
        raise RuntimeError("Groq is unavailable")

    async def unavailable_ollama(*_args, **_kwargs):
        raise RuntimeError("Ollama is unavailable")

    monkeypatch.setattr(router, "_groq_answer", unavailable_groq)
    monkeypatch.setattr(router, "_ollama_answer", unavailable_ollama)
    async def offline_probe(*_args, **_kwargs):
        return False
    monkeypatch.setattr(router, "_ollama_candidate_available", offline_probe)
    monkeypatch.setattr(router, "deterministic_local_answer", lambda *_args: None)

    result = asyncio.run(route_dataset_chat(
        "What is the churn rate?",
        "{}",
        Settings(_env_file=None, groq_api_key="", freellmapi_enabled=False, ask_ai_provider_order="groq,ollama", ollama_chat_base_url=""),
    ))

    assert result["provider"] == "local-deterministic"
    assert "could not derive a verified result" in result["answer"]
    assert "specify a dataset field" in result["answer"]


def test_readonly_sql_generation_passes_schema_and_repair_error_to_groq(monkeypatch):
    import agent.llm_router as router

    calls = []

    async def fake_sql(_question, context_json, _settings, *, model, repair_error=None, previous_sql=None, ask_ai=False):
        calls.append((json.loads(context_json), repair_error, previous_sql, model))
        return "SELECT COUNT(*) FROM active_dataset", model

    monkeypatch.setattr(router, "_groq_sql", fake_sql)
    result = asyncio.run(generate_readonly_sql(
        "How many orders in Germany?",
        json.dumps({
            "run_id": "run_20261119_120000",
            "table_name": "active_dataset",
            "columns": [{"name": "Country", "type": "VARCHAR"}],
            "categorical_samples": {"Country": ["Germany"]},
        }),
        Settings(groq_api_key="configured"),
        repair_error='Binder Error: column "Counrty" not found',
        previous_sql='SELECT COUNT(*) FROM active_dataset WHERE "Counrty" = \'Germany\'',
    ))

    assert result["sql"] == "SELECT COUNT(*) FROM active_dataset"
    assert calls[0][0]["run_id"] == "run_20261119_120000"
    assert calls[0][0]["categorical_samples"]["Country"] == ["Germany"]
    assert calls[0][1].startswith("Binder Error")
    assert "Counrty" in calls[0][2]


def test_gpt_oss_sql_generation_extracts_reasoning_prefixed_json_without_json_mode(monkeypatch):
    import agent.llm_router as router

    calls = []

    class FakeResponse:
        def __init__(self, status_code, *, body=None, text=""):
            self.status_code = status_code
            self.is_error = status_code >= 400
            self.reason_phrase = "Bad Request" if self.is_error else "OK"
            self._body = body
            self.text = text
            self.request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

        def json(self):
            if self._body is None:
                raise ValueError("no JSON body")
            return self._body

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, headers, json):
            calls.append({**json, "messages": [dict(message) for message in json["messages"]]})
            return FakeResponse(200, body={"model": "openai/gpt-oss-20b", "choices": [{
                "message": {"content": '<think>Check the schema and count rows.</think>\nThe query is:\n```json\n{"sql":"SELECT COUNT(*) FROM active_dataset"}\n```'},
            }]})

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeAsyncClient)
    sql, model = asyncio.run(router._groq_sql(
        "How many rows?",
        json.dumps({"table_name": "active_dataset", "columns": [{"name": "id", "type": "INTEGER"}]}),
        Settings(groq_api_key="configured"),
        model="openai/gpt-oss-20b",
    ))

    assert sql == "SELECT COUNT(*) FROM active_dataset"
    assert model == "openai/gpt-oss-20b"
    assert len(calls) == 1
    assert "response_format" not in calls[0]
    assert "JSON" in calls[0]["messages"][0]["content"]
    assert "exact column names" in calls[0]["messages"][0]["content"]


def test_provider_pools_use_requested_current_model_order():
    from agent.llm_router import PROVIDER_MODEL_POOLS

    assert PROVIDER_MODEL_POOLS["gemini"] == ("gemini-3.8-flash", "gemini-3.5-flash-lite")
    assert PROVIDER_MODEL_POOLS["groq"] == ()
    assert PROVIDER_MODEL_POOLS["cloudflare"] == (
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "@cf/meta/llama-3.1-8b-instruct-fast",
    )


def test_nvidia_default_model_avoids_catalog_request(monkeypatch, caplog):
    import agent.llm_router as router

    monkeypatch.setenv("NVIDIA_API_KEYS", "nvidia-key-one")
    settings = Settings(
        llm_provider="nvidia", nvidia_api_key="", nvidia_api_keys="",
        groq_api_key="", gemini_api_key="", openrouter_api_key="", openai_api_key="",
        cloudflare_api_key="", cloudflare_api_keys="", cloudflare_account_id="",
    )
    calls = []

    def unavailable(*_args, **_kwargs):
        calls.append(True)
        raise httpx.ConnectError("model catalog unavailable")

    monkeypatch.setattr(router.httpx, "get", unavailable)
    with caplog.at_level("WARNING", logger="agent.llm_router"):
        first = router.provider_model_candidates(settings)
        second = router.provider_model_candidates(settings)

    assert first == second
    assert first[0].model == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    assert calls == []
    assert not caplog.records


def test_groq_only_route_uses_deterministic_fallback_without_ollama(monkeypatch):
    import agent.llm_router as router

    async def unavailable_ollama(*_args, **_kwargs):
        pytest.fail("The /api/ask Groq route must not use Ollama")

    monkeypatch.setattr(router, "_ollama_answer", unavailable_ollama)
    monkeypatch.setattr(
        router,
        "deterministic_local_answer",
        lambda *_args: "There are 4 rows [E1].",
    )
    result = asyncio.run(route_dataset_chat(
        "How many rows?",
        json.dumps({"question_evidence": [{"id": "E1", "facts": {"row_count": 4}}]}),
        Settings(groq_api_key="", groq_api_keys=""),
        allow_ollama=False,
    ))

    assert result["provider"] == "local-deterministic"
    assert result["answer"] == "There are 4 rows [E1]."


def test_deterministic_responder_answers_from_computed_evidence():
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Dataset size", "facts": {"row_count": 100, "distinct_orders": 37}},
        {"id": "E2", "label": "Payment breakdown", "facts": {
            "dimension": "payment_type", "measure": "payment_value",
            "groups": [{"segment": "credit_card", "aggregate_value": 250.5, "records": 8}],
        }},
    ]})

    orders = deterministic_local_answer("How many distinct orders are there?", context)
    payment = deterministic_local_answer("Which payment method contributes the most payment value?", context)

    assert orders == "There are 37 distinct orders in the dataset [E1]."
    assert payment == "credit card is the leading payment type by payment value, at 250.50 [E2]."


def test_deterministic_responder_returns_none_when_metric_is_missing():
    answer = deterministic_local_answer("What is the churn rate?", json.dumps({
        "question_evidence": [{"id": "E1", "label": "Dataset size", "facts": {"row_count": 4}}],
    }))

    assert answer is None


def test_deterministic_responder_bypasses_strategy_questions():
    question = "Based on this dataset, what are the top 3 data-backed actions to grow revenue and reduce risk?"
    context = json.dumps({
        "available_columns": ["revenue", "_agent_revenue_class"],
        "question_evidence": [
            {"id": "E1", "label": "Revenue metrics", "facts": {"field": "revenue", "total": 1000}},
            {"id": "E2", "label": "Agent revenue class", "facts": {
                "dimension": "_agent_revenue_class",
                "measure": "total_revenue",
                "ranked": [{"rank": 1, "segment": "High", "aggregate_value": 800}],
                "groups": [{"segment": "High", "aggregate_value": 800}],
            }},
        ],
    })

    assert deterministic_local_answer(question, context) is None


def test_deterministic_responder_handles_multi_part_aggregate_questions():
    """Test that Ask AI answers ALL requested statistics in multi-part questions."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 13494400.74,
            "average": 456.78,
            "median": 345.67,
            "minimum": 12.50,
            "maximum": 12000.00
        }},
    ]})

    # Single aggregate question
    single = deterministic_local_answer("What is the total revenue?", context)
    assert single == "The total revenue is 13,494,400.74 [E1]."

    # Multi-part question asking for multiple statistics
    multi = deterministic_local_answer("What is the total and average revenue?", context)
    # Should return both statistics
    assert "The total revenue is 13,494,400.74 [E1]." in multi
    assert "The average revenue is 456.78 [E1]." in multi

    # Multi-part question with sum and median
    multi2 = deterministic_local_answer("What are the sum and median of revenue?", context)
    assert "The total revenue is 13,494,400.74 [E1]." in multi2
    assert "The median revenue is 345.67 [E1]." in multi2


def test_deterministic_responder_handles_ordinal_aggregate_questions():
    """Test handling of ordinal questions without explicit breakdown dimensions."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 20349660.90,
            "average": 20.23,
            "median": 10.08,
        }},
        {"id": "E2", "label": "Agent revenue class breakdown", "facts": {
            "dimension": "_agent_revenue_class",
            "measure": "total_revenue",
            "ranked": [
                {"rank": 1, "segment": "High", "aggregate_value": 15000000.00},
                {"rank": 2, "segment": "Medium", "aggregate_value": 4000000.00},
                {"rank": 3, "segment": "Low", "aggregate_value": 1349660.90},
            ],
            "groups": [
                {"segment": "High", "aggregate_value": 15000000.00},
                {"segment": "Medium", "aggregate_value": 4000000.00},
                {"segment": "Low", "aggregate_value": 1349660.90},
            ],
        }},
    ]})

    # Ordinal aggregate question WITHOUT dimension must NOT match _agent_revenue_class
    # Instead, it clearly states that there is only one revenue metric in the dataset
    answer = deterministic_local_answer("What are the 3rd total and average revenue?", context)
    assert "Low" not in answer
    assert "_agent_revenue_class" not in answer
    assert "only one revenue metric" in answer.lower()
    assert "Total: 20,349,660.90" in answer
    assert "Average: 20.23" in answer
    assert "3rd" in answer
    assert "[E1]" in answer

    # Ordinal question '2nd largest total revenue' also clearly states single metric
    ordinal = deterministic_local_answer("What is the 2nd largest total revenue?", context)
    assert "only one revenue metric" in ordinal.lower()
    assert "2nd" in ordinal
    assert "[E1]" in ordinal

    # Word ordinal 'third' also handled
    word_ord = deterministic_local_answer("What is the third total revenue?", context)
    assert "only one revenue metric" in word_ord.lower()
    assert "3rd" in word_ord
    assert "[E1]" in word_ord

    # 'nth' ordinal also handled
    nth_ord = deterministic_local_answer("What is the nth total revenue?", context)
    assert "only one revenue metric" in nth_ord.lower()
    assert "nth" in nth_ord
    assert "[E1]" in nth_ord

    # Ordinal with non-matching metric routes to the LLM.
    missing_ord = deterministic_local_answer("What is the 3rd total unknown_metric?", context)
    assert missing_ord is None


def test_deterministic_responder_handles_breakdown_by_dimension():
    """Test GROUP BY breakdown questions like 'How does revenue vary by Invoice?'."""
    context = json.dumps({"question_evidence": [
        {"id": "E3", "label": "Revenue by Invoice", "facts": {
            "dimension": "Invoice",
            "measure": "total_revenue",
            "ranked": [
                {"rank": 1, "segment": "INV-001", "aggregate_value": 50000.00},
                {"rank": 2, "segment": "INV-002", "aggregate_value": 35000.00},
                {"rank": 3, "segment": "INV-003", "aggregate_value": 20000.00},
            ],
            "groups": [
                {"segment": "INV-001", "aggregate_value": 50000.00},
                {"segment": "INV-002", "aggregate_value": 35000.00},
                {"segment": "INV-003", "aggregate_value": 20000.00},
            ],
            "total": 105000.00,
            "record_count": 150,
        }},
    ]})

    # Full breakdown question
    answer = deterministic_local_answer("How does revenue vary by Invoice?", context)
    assert "INV-001" in answer
    assert "INV-002" in answer
    assert "[E3]" in answer

    # Ordinal question on breakdown
    ordinal = deterministic_local_answer("What is the 2nd largest total revenue by Invoice?", context)
    assert "INV-002" in ordinal
    assert "2nd" in ordinal
    assert "[E3]" in ordinal


def test_deterministic_responder_summarizes_live_entity_distribution():
    context = json.dumps({
        "schema": [["revenue", "DOUBLE", 0], ["Invoice", "VARCHAR", 0]],
        "question_evidence": [{
            "id": "E4",
            "label": "Live DuckDB analytical query result",
            "facts": {"rows": [{
                "measure": "revenue",
                "dimension": "Invoice",
                "entity_count": 6,
                "minimum_entity_total": 10.0,
                "first_quartile_entity_total": 22.5,
                "median_entity_total": 35.0,
                "average_entity_total": 35.0,
                "third_quartile_entity_total": 47.5,
                "maximum_entity_total": 60.0,
                "standard_deviation_entity_total": 18.71,
                "top_5_entities": json.dumps([
                    {"entity": "INV-006", "total": 60.0},
                    {"entity": "INV-005", "total": 50.0},
                ]),
            }]},
        }],
    })

    answer = deterministic_local_answer("How does revenue vary by Invoice?", context)

    assert answer is not None
    assert "entity count 6" in answer
    assert "first quartile entity total 22.50" in answer
    assert "standard deviation entity total 18.71" in answer
    assert "INV-006 (60)" in answer
    assert "[E4]" in answer
    assert verify_numeric_claims(answer, json.loads(context), allow_rounding=True)


def test_deterministic_responder_bypasses_missing_column_questions():
    """Questions about columns not in the dataset should not be hijacked."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 13494400.74,
            "average": 456.78,
        }},
    ], "schema": [["revenue", "DOUBLE", 0], ["Quantity", "INTEGER", 0], ["Price", "DOUBLE", 0]]})

    answer = deterministic_local_answer("What is the total profit margin and marketing spend?", context)
    assert answer is None

    # A simple total revenue question should still work (not bypassed)
    normal = deterministic_local_answer("What is the total revenue?", context)
    assert "13,494,400.74" in normal


def test_deterministic_responder_bypasses_monthly_peak_questions():
    """Monthly peak/trend questions should route to LLM, not return generic aggregate."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 13494400.74,
        }},
    ]})

    for question in [
        "Which month had the peak revenue?",
        "What is the seasonal trend in revenue?",
        "What was the monthly revenue trend?",
    ]:
        answer = deterministic_local_answer(question, context)
        assert answer is None, f"Should bypass for: {question}"


def test_deterministic_responder_bypasses_rfm_segment_questions():
    """RFM and segment questions should route to LLM."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 13494400.74,
        }},
    ]})

    for question in [
        "How many customers are in the at-risk segment?",
        "What is the RFM breakdown of customers?",
        "How many Champions are there in the customer cohort?",
    ]:
        answer = deterministic_local_answer(question, context)
        assert answer is None, f"Should bypass for: {question}"


def test_deterministic_responder_ignores_internal_agent_columns():
    """Internal _agent_ columns should not be used for answers unless explicitly named."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue class", "facts": {
            "field": "_agent_revenue_class",
            "total": 999.99,
        }},
    ], "schema": [["revenue", "DOUBLE", 0]]})

    # Question about revenue should NOT match _agent_revenue_class
    answer = deterministic_local_answer("What is the total revenue?", context)
    assert answer is None

    # Explicitly naming the internal column SHOULD match
    context_explicit = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue class", "facts": {
            "field": "_agent_revenue_class",
            "total": 999.99,
        }},
    ]})
    answer2 = deterministic_local_answer("What is the total _agent_revenue_class?", context_explicit)
    assert "999.99" in answer2


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        (400, "Organization has been restricted"),
        (401, "Invalid authentication credentials"),
        (403, "Quota exceeded"),
        (404, "Model not found"),
        (410, "Model retired"),
    ],
)
def test_restricted_org_400_and_auth_codes_cool_down_for_15_minutes(status_code: int, detail: str):
    import agent.llm_router as router

    candidate = ProviderModelCandidate(
        provider="openrouter",
        api_key="test-key",
        model="meta-llama/llama-3.3-70b-instruct:free",
        base_url="https://openrouter.ai/api/v1",
    )
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": {"message": detail}})
    error = router._http_provider_error("openrouter", response)

    assert should_failover_provider_error(error)
    cooldown_seconds = cool_provider_candidate(
        candidate,
        error,
        Settings(llm_provider="openrouter", openrouter_api_key="or-restricted-key"),
        environ={},
    )
    assert cooldown_seconds == 900
    assert provider_model_cooling(candidate)


def test_local_provider_connect_error_fails_fast_and_cools_5_minutes():
    import agent.llm_router as router

    freellm = ProviderModelCandidate(
        provider="freellmapi",
        api_key="free-key",
        model="auto:fastest",
        base_url="http://127.0.0.1:31415/v1",
    )
    local_timeout = router._provider_http_timeout(base_url=freellm.base_url)
    assert local_timeout.connect == pytest.approx(0.25)

    req = httpx.Request("POST", "http://127.0.0.1:31415/v1/chat/completions")
    conn_err = httpx.ConnectError("Connection refused", request=req)
    assert should_failover_provider_error(conn_err)
    cooldown_seconds = cool_provider_candidate(
        freellm,
        conn_err,
        Settings(llm_provider="freellmapi", freellmapi_api_key="free-key"),
        environ={},
    )
    assert cooldown_seconds == 300
    assert provider_model_cooling(freellm)


def test_deterministic_local_answer_covers_all_five_olist_questions():
    evidence_payload = json.dumps({"question_evidence": [
        {
            "id": "E1",
            "label": "Verified Olist order, customer, cancellation, and delivery KPIs",
            "facts": {
                "olist_gross_merchandise_value": 13494400.74,
                "olist_eligible_orders": 98207,
                "olist_total_orders": 99441,
                "olist_on_time_delivery_review_average": 4.29,
                "olist_late_delivery_review_average": 2.27,
                "olist_late_delivery_review_score_gap": 2.02,
                "olist_reviewed_delivery_order_count": 95824,
                "top_categories": [
                    {"category_english": "health_beauty", "total_item_revenue": 1258681.34, "units_sold": 9670},
                    {"category_english": "watches_gifts", "total_item_revenue": 1205005.68, "units_sold": 5991},
                ],
                "payment_methods": [
                    {"payment_type": "credit_card", "orders": 76505, "payment_value": 12542084.19, "share_pct": 78.34},
                    {"payment_type": "boleto", "orders": 19784, "payment_value": 2869361.27, "share_pct": 17.92},
                    {"payment_type": "voucher", "orders": 3866, "payment_value": 379436.87, "share_pct": 2.37},
                    {"payment_type": "debit_card", "orders": 1528, "payment_value": 217989.79, "share_pct": 1.36},
                ],
                "top_states": [
                    {"state": "SP", "gmv": 5202955.05, "share_pct": 38.56},
                    {"state": "RJ", "gmv": 1824092.67, "share_pct": 13.52},
                ],
            },
        },
    ]})

    gmv_ans = deterministic_local_answer("What are the total GMV and total orders?", evidence_payload)
    assert gmv_ans and "13,494,400.74" in gmv_ans and "98,207" in gmv_ans and "99,441" in gmv_ans

    pay_ans = deterministic_local_answer("Compare payment methods and their share", evidence_payload)
    assert pay_ans and "credit_card" in pay_ans and "78.34%" in pay_ans and "boleto" in pay_ans

    cat_ans = deterministic_local_answer("What are the top product categories by GMV and units sold?", evidence_payload)
    assert cat_ans and "health_beauty" in cat_ans and "1,258,681.34" in cat_ans and "9,670" in cat_ans

    state_ans = deterministic_local_answer("Which customer states generate the most GMV and what is their share?", evidence_payload)
    assert state_ans and "SP" in state_ans and "38.56%" in state_ans

    rev_ans = deterministic_local_answer("Compare average review scores for on-time vs late deliveries", evidence_payload)
    assert rev_ans and "4.29" in rev_ans and "2.27" in rev_ans


def test_ask_ai_dynamic_priority_queue_starts_with_gemini_and_includes_anthropic(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-2.5-flash")
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")

    settings = Settings(_env_file=None, llm_provider="disabled")
    candidates = router.provider_model_candidates(settings, discover_nvidia=False)
    sequence = router._provider_attempt_sequence(settings, candidates, include_ollama=False, ask_ai=True)

    assert [(item.provider, item.model) for item in sequence] == [
        ("gemini", "gemini-2.5-flash"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-3-5-sonnet-latest"),
    ]


def test_route_dataset_chat_escalates_from_gemini_to_anthropic_without_deterministic_fallback(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-2.5-flash")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-3-5-sonnet")

    settings = Settings(_env_file=None, llm_provider="disabled")
    attempted: list[tuple[str, str]] = []

    async def failing_gemini(_question, _context, candidate, **_kwargs):
        attempted.append((candidate.provider, candidate.model))
        raise _http_error(429)

    async def ok_anthropic(_question, _context, candidate, **_kwargs):
        attempted.append((candidate.provider, candidate.model))
        return "Verified total is 42 [E1].", candidate.model

    monkeypatch.setattr(router, "_gemini_answer", failing_gemini)
    monkeypatch.setattr(router, "_anthropic_answer", ok_anthropic)

    result = asyncio.run(route_dataset_chat("What is total?", "{}", settings, allow_ollama=False))

    assert attempted == [("gemini", "gemini-2.5-flash"), ("anthropic", "claude-3-5-sonnet")]
    assert result["provider"] == "anthropic"
    assert result["model"] == "claude-3-5-sonnet"
    assert result["active_provider_model"] == "anthropic:claude-3-5-sonnet"


def test_route_dataset_chat_raises_instead_of_canned_fallback_when_all_configured_keys_fail(monkeypatch):
    import agent.llm_router as router

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    settings = Settings(_env_file=None, llm_provider="disabled")

    async def fail_gemini(*_args, **_kwargs):
        raise TimeoutError("Gemini timed out")

    async def fail_groq(*_args, **_kwargs):
        raise _http_error(503)

    monkeypatch.setattr(router, "_gemini_answer", fail_gemini)
    monkeypatch.setattr(router, "_groq_answer", fail_groq)
    monkeypatch.setattr(router, "deterministic_local_answer", lambda *_args: pytest.fail("Must not fall back to canned local text"))

    with pytest.raises(ChatProviderError) as exc_info:
        asyncio.run(route_dataset_chat("What is total?", "{}", settings, allow_ollama=False))

    assert [a["provider"] for a in exc_info.value.attempts] == ["gemini", "groq"]


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_circuit_breaker_opens_120s_on_breaker_http_statuses_and_skips_in_0ms(monkeypatch, status_code: int):
    import agent.llm_router as router

    settings = Settings(
        _env_file=None,
        groq_api_key="groq-key",
        gemini_api_key="gemini-key",
        ask_ai_provider_order="groq,gemini",
    )
    groq_calls = 0

    async def fail_groq(*_args, **_kwargs):
        nonlocal groq_calls
        groq_calls += 1
        raise _http_error(status_code)

    async def ok_gemini(_question, _context, candidate, **_kwargs):
        return "Verified Gemini total: 42 [E1].", candidate.model

    monkeypatch.setattr(router, "_groq_answer", fail_groq)
    monkeypatch.setattr(router, "_gemini_answer", ok_gemini)

    first = asyncio.run(route_dataset_chat("Q1?", "{}", settings, allow_ollama=False))
    assert first["provider"] == "gemini"
    assert groq_calls == 1
    assert router.PROVIDER_HEALTH_REGISTRY.is_open("groq") is True
    snap = router.get_provider_health_snapshot()
    assert snap["groq"]["status"] == "OPEN"
    assert snap["groq"]["cooldown_remaining_seconds"] > 100.0
    assert snap["gemini"]["status"] == "HEALTHY"
    assert snap["gemini"]["ewma_latency_ms"] is not None

    # Subsequent request skips tripped groq in 0ms without invoking _groq_answer again
    second = asyncio.run(route_dataset_chat("Q2?", "{}", settings, allow_ollama=False))
    assert second["provider"] == "gemini"
    assert groq_calls == 1


def test_ollama_300ms_probe_marks_open_and_caches_60s(monkeypatch):
    import agent.llm_router as router

    probe_calls = 0

    class TimeoutClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            nonlocal probe_calls
            probe_calls += 1
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(router.httpx, "AsyncClient", TimeoutClient)
    settings = Settings(_env_file=None)

    assert asyncio.run(router.probe_ollama_health(settings)) is False
    assert probe_calls == 1
    assert router.PROVIDER_HEALTH_REGISTRY.status_of("ollama") == "OPEN"
    # Second probe within 60s returns False from cache in 0ms
    assert asyncio.run(router.probe_ollama_health(settings)) is False
    assert probe_calls == 1


def test_hedged_parallel_racing_triggers_secondary_and_cancels_slow_primary(monkeypatch):
    import agent.llm_router as router

    settings = Settings(
        _env_file=None,
        groq_api_key="groq-key",
        gemini_api_key="gemini-key",
        ask_ai_provider_order="gemini,groq",
    )
    cancelled = []

    async def slow_gemini(_question, _context, candidate, **_kwargs):
        try:
            await asyncio.sleep(5.0)
            return "Slow Gemini answer [E1].", candidate.model
        except asyncio.CancelledError:
            cancelled.append("gemini")
            raise

    async def fast_groq(_question, _context, _settings, model=None, **_kwargs):
        await asyncio.sleep(0.02)
        return "Fast hedged Groq answer [E1].", model

    monkeypatch.setattr(router, "HEDGED_RACE_DELAY_SECONDS", 0.05)
    monkeypatch.setattr(router, "_gemini_answer", slow_gemini)
    monkeypatch.setattr(router, "_groq_answer", fast_groq)

    result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))
    assert result["provider"] == "groq"
    assert "Fast hedged Groq answer" in result["answer"]
    assert cancelled == ["gemini"]


def test_task_tiered_routing_prefers_sql_vs_synthesis_tiers():
    import agent.llm_router as router

    settings = Settings(_env_file=None, groq_api_key="g", cloudflare_api_key="c", cloudflare_account_id="acc", gemini_api_key="gem", nvidia_api_key="nv")
    sql_order = router._provider_order(settings, {}, ask_ai=True, task="sql")
    synth_order = router._provider_order(settings, {}, ask_ai=True, task="synthesis")
    assert sql_order[:4] == ["groq", "cloudflare", "gemini", "openrouter"]
    assert synth_order[:4] == ["gemini", "nvidia", "groq", "openrouter"]


def test_sql_sanitizer_strips_fences_and_intercepts_describe_show():
    from agent.llm_router import sanitize_sql_text, _validated_sql_output

    fenced_sql = "```sql\n-- sample comment\nSELECT COUNT(*) FROM orders;\n```"
    cleaned, is_introspect = sanitize_sql_text(fenced_sql)
    assert cleaned == "SELECT COUNT(*) FROM orders"
    assert is_introspect is False

    desc_sql, is_desc = sanitize_sql_text("```sql\nDESCRIBE orders;\n```")
    assert desc_sql == "DESCRIBE orders"
    assert is_desc is True

    out = _validated_sql_output({"sql": "SHOW TABLES;"}, "test-model")
    sql, _model = out
    assert sql is None
    assert out.metadata["intercepted_schema_query"] == "SHOW TABLES"


def test_explicit_disabled_provider_suppresses_ollama_even_when_healthy(monkeypatch):
    import agent.llm_router as router

    probe_calls: list[bool] = []

    async def healthy_probe(_settings):
        probe_calls.append(True)
        return True

    async def fail_ollama(*_args, **_kwargs):
        pytest.fail("Ollama must not be invoked when llm_provider='disabled' is explicitly set.")

    monkeypatch.setattr(router, "_ollama_candidate_available", healthy_probe)
    monkeypatch.setattr(router, "_ollama_answer", fail_ollama)

    disabled_settings = Settings(_env_file=None, llm_provider="disabled")
    assert router._ollama_explicitly_suppressed(disabled_settings, {}) is True
    assert "ollama" not in router._provider_order(disabled_settings, {}, ask_ai=True, task="fast")

    result = asyncio.run(route_dataset_chat("Question?", "{}", disabled_settings))
    assert result["provider"] == "local-deterministic"
    assert probe_calls == []

    explicit_ollama = Settings(_env_file=None, llm_provider="disabled", ask_ai_provider_order="ollama")
    assert router._ollama_explicitly_suppressed(explicit_ollama, {}) is False


def test_ollama_warmup_requires_active_ask_ai_and_ram_headroom(monkeypatch):
    import agent.config as config
    import agent.llm_router as router

    post_calls: list[dict] = []

    class FakeTagsResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "qwen2.5:3b"}]}

    class FakeWarmResp:
        status_code = 200
        is_error = False

        def raise_for_status(self):
            return None

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            return FakeTagsResp()

        async def post(self, url, json):
            post_calls.append({"url": url, "json": json})
            return FakeWarmResp()

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(config, "ollama_resident_models", lambda *_a, **_kw: [])
    router.clear_provider_cooldowns()

    settings_inactive = Settings(_env_file=None, llm_provider="groq", ollama_chat_base_url="http://127.0.0.1:11434")
    monkeypatch.setattr(config, "live_available_memory_bytes", lambda: int(6.5 * (1024 ** 3)))
    res_inactive = asyncio.run(router.warmup_ollama_model(settings_inactive, ask_ai_active=False))
    assert res_inactive["status"] == "skipped"
    assert res_inactive["reason"] == "warmup_skipped_ask_ai_inactive"
    assert post_calls == []

    monkeypatch.setattr(config, "live_available_memory_bytes", lambda: int(4.2 * (1024 ** 3)))
    res_low_ram = asyncio.run(router.warmup_ollama_model(settings_inactive, ask_ai_active=True))
    assert res_low_ram["status"] == "skipped"
    assert res_low_ram["reason"] == "warmup_skipped_low_free_ram"
    assert res_low_ram["available_ram_gb"] == pytest.approx(4.2, abs=0.05)
    assert post_calls == []

    monkeypatch.setattr(config, "live_available_memory_bytes", lambda: int(6.0 * (1024 ** 3)))
    res_warmed = asyncio.run(router.warmup_ollama_model(settings_inactive, ask_ai_active=True, force=True))
    assert res_warmed["status"] == "warmed"
    assert len(post_calls) == 1
    assert post_calls[0]["json"]["options"]["num_ctx"] == router.OLLAMA_ANSWER_NUM_CTX
    assert post_calls[0]["json"]["options"]["num_predict"] == 1
    assert router.get_ollama_warmup_status()["status"] == "warmed"


def test_ollama_streaming_and_timeout_failover_reason(monkeypatch):
    import agent.llm_router as router

    router.clear_provider_cooldowns()
    captured: list[dict] = []

    class FakeStreamResponse:
        status_code = 200
        is_error = False
        reason_phrase = "OK"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def aiter_lines(self):
            yield json.dumps({"model": "qwen2.5:3b", "message": {"content": '{"answer": "Revenue is 42 '}, "done": False})
            yield json.dumps({"model": "qwen2.5:3b", "message": {"content": '[E1]."}'}, "done": True})

    class FakeStreamClient:
        def __init__(self, *, timeout):
            captured.append({"timeout": timeout})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            class TagsResp:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {"models": [{"name": "qwen2.5:3b"}]}

            return TagsResp()

        def stream(self, _method, _url, *, json):
            captured.append({"payload": json})
            return FakeStreamResponse()

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeStreamClient)
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        ollama_chat_model="qwen2.5:3b",
        ollama_chat_base_url="http://127.0.0.1:11434",
        groq_api_key="",
        gemini_api_key="",
        openai_api_key="",
        anthropic_api_key="",
        openrouter_api_key="",
        nvidia_api_key="",
        cloudflare_api_key="",
        freellmapi_enabled=False,
    )
    ans, model = asyncio.run(router._ollama_answer("Revenue?", json.dumps({"evidence": [{"id": "E1", "facts": {"total": 42}}]}), settings))
    assert ans == "Revenue is 42 [E1]."
    assert model == "qwen2.5:3b"
    chat_capture = [c for c in captured if "payload" in c][0]["payload"]
    assert chat_capture["stream"] is True
    assert chat_capture["options"]["num_ctx"] == 4096
    assert chat_capture["options"]["num_predict"] == router.OLLAMA_ANSWER_NUM_PREDICT
    stream_timeout = [c for c in captured if "timeout" in c][-1]["timeout"]
    assert stream_timeout.connect == router.OLLAMA_CONNECT_TIMEOUT_SECONDS
    assert stream_timeout.read == router.OLLAMA_CHUNK_IDLE_TIMEOUT_SECONDS

    async def timeout_ollama(*_args, **_kwargs):
        raise httpx.ReadTimeout("Ollama chunk idle timeout")

    monkeypatch.setattr(router, "_ollama_answer", timeout_ollama)
    monkeypatch.setattr(router, "_ollama_candidate_available", lambda _s: asyncio.sleep(0, result=True))
    fallback = asyncio.run(router.route_dataset_chat(
        "What is total revenue?",
        json.dumps({"question_evidence": [{"id": "E1", "label": "KPIs", "facts": {"total": 42}}]}),
        settings,
    ))
    assert fallback["provider"] in {"local-deterministic", "local-deterministic-sql"}
    assert fallback["failover_reason"] == "provider_timeout_or_connection_error"


def test_mocked_cloud_llm_http_failover_timeout_429_500_401(monkeypatch):
    import agent.llm_router as router

    router.clear_provider_cooldowns()
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="groq-secret-key",
        groq_model="llama-3.3-70b-versatile",
        gemini_api_key="gemini-secret-key",
        gemini_models="gemini-2.5-flash",
        openai_api_key="openai-secret-key",
        openai_models="gpt-4o-mini",
        anthropic_api_key="anthropic-secret-key",
        anthropic_model="claude-3-5-sonnet-latest",
        openrouter_api_key="openrouter-secret-key",
        openrouter_models="openrouter/free",
        ask_ai_provider_order="groq,gemini,openai,anthropic,openrouter",
    )
    attempted: list[str] = []

    async def fail_groq(*_args, **_kwargs):
        attempted.append("groq:timeout")
        raise httpx.ReadTimeout("mocked upstream timeout")

    async def fail_gemini(*_args, **_kwargs):
        attempted.append("gemini:429")
        raise _http_error(429)

    async def fail_openai_or_anthropic(provider, _q, _ctx, candidate, **_kwargs):
        if provider == "openai":
            attempted.append("openai:500")
            raise _http_error(500)
        attempted.append(f"{provider}:200")
        return "Verified Answer [E1].", candidate.model

    async def fail_anthropic(*_args, **_kwargs):
        attempted.append("anthropic:401")
        raise _http_error(401)

    monkeypatch.setattr(router, "_groq_answer", fail_groq)
    monkeypatch.setattr(router, "_gemini_answer", fail_gemini)
    monkeypatch.setattr(router, "_openai_compatible_answer", fail_openai_or_anthropic)
    monkeypatch.setattr(router, "_anthropic_answer", fail_anthropic)

    res = asyncio.run(router.route_dataset_chat(
        "Revenue?",
        json.dumps({"question_evidence": [{"id": "E1", "facts": {"total": 10}}]}),
        settings,
        allow_ollama=False,
    ))
    assert attempted == ["groq:timeout", "gemini:429", "openai:500", "anthropic:401", "openrouter:200"]
    assert res["provider"] == "openrouter"
    assert res["failover_reason"] == "authentication_failed"
    assert res["routing_diagnostics"]["failover_count"] == 4
    serialized = json.dumps(res)
    for secret in ("groq-secret-key", "gemini-secret-key", "openai-secret-key", "anthropic-secret-key", "openrouter-secret-key"):
        assert secret not in serialized

