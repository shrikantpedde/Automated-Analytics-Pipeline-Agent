from __future__ import annotations

import asyncio
import json
import time

import pytest

from agent.config import Settings
from agent.llm_router import (
    ProviderModelCandidate,
    _provider_status,
    clear_provider_cooldowns,
    configured_provider_credentials,
    provider_model_candidates,
    provider_model_cooling,
    route_dataset_chat,
)


class ProviderFailure(Exception):
    def __init__(self, message: str, status_code: int):
        self.status_code = status_code
        self.code = status_code
        super().__init__(message)


@pytest.fixture(autouse=True)
def isolate_provider_configuration(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "LLM_PROVIDER_ORDER", "ASK_AI_PROVIDER_ORDER", "GEMINI_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEY_1",
        "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_MODELS", "GROQ_API_KEYS",
        "GROQ_API_KEY", "GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY_3",
        "GROQ_MODELS", "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1",
        "OPENROUTER_API_KEY_2", "OPENROUTER_API_KEY_3", "OPENROUTER_MODELS",
        "OPENAI_API_KEYS", "OPENAI_API_KEY", "OPENAI_API_KEY_1", "OPENAI_API_KEY_2",
        "OPENAI_API_KEY_3", "OPENAI_MODELS", "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL", "ANTHROPIC_MODELS", "NVIDIA_API_KEYS", "NVIDIA_API_KEY",
        "NVIDIA_API_KEY_1", "NVIDIA_API_KEY_2", "NVIDIA_API_KEY_3", "CLOUDFLARE_API_KEYS",
        "CLOUDFLARE_API_KEY", "CLOUDFLARE_API_KEY_1", "CLOUDFLARE_API_KEY_2",
        "CLOUDFLARE_API_KEY_3", "CLOUDFLARE_ACCOUNT_ID", "FREELLMAPI_API_KEYS",
        "FREELLMAPI_API_KEY", "FREELLMAPI_MODELS", "FREELLMAPI_MODEL", "FREELLMAPI_BASE_URL",
    ):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("FREELLMAPI_ENABLED", "0")
    clear_provider_cooldowns()
    yield
    clear_provider_cooldowns()


def test_credentials_parse_plural_single_and_numbered_keys_in_order():
    settings = Settings(
        llm_provider="gemini",
        gemini_api_keys="plural-one, base-key\nplural-two",
        gemini_api_key="base-key",
        gemini_api_key_1="plural-two",
        gemini_api_key_2="numbered-two",
        gemini_api_key_3="numbered-three",
    )

    credentials = configured_provider_credentials(settings, environ={})
    gemini = [item for item in credentials if item.provider == "gemini"]

    assert [(item.api_key, item.key_index, item.key_count) for item in gemini] == [
        ("plural-one", 1, 5),
        ("base-key", 2, 5),
        ("plural-two", 3, 5),
        ("numbered-two", 4, 5),
        ("numbered-three", 5, 5),
    ]
    assert "plural-one" not in repr(gemini)


def test_model_and_provider_order_expands_key_first_for_each_model():
    settings = Settings(
        llm_provider="groq",
        llm_provider_order="gemini,groq",
        gemini_api_keys="g1,g2",
        gemini_models="gemini-primary,gemini-lite",
        groq_api_keys="r1,r2",
        groq_models="groq-primary,groq-lite",
    )

    candidates = provider_model_candidates(settings, environ={})

    assert [(item.provider, item.model, item.key_index) for item in candidates] == [
        ("gemini", "gemini-primary", 1),
        ("gemini", "gemini-primary", 2),
        ("gemini", "gemini-lite", 1),
        ("gemini", "gemini-lite", 2),
        ("groq", "groq-primary", 1),
        ("groq", "groq-primary", 2),
        ("groq", "groq-lite", 1),
        ("groq", "groq-lite", 2),
    ]


def test_rate_limit_rotates_to_next_key_without_sleep(monkeypatch: pytest.MonkeyPatch, caplog):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="groq",
        groq_api_key="",
        groq_api_keys="secret-groq-one,secret-groq-two",
        groq_models="groq-primary",
    )
    attempted: list[tuple[str, str]] = []

    async def fake_groq(_question, _context, keyed_settings, model=None):
        key = keyed_settings.groq_api_key
        attempted.append((key, model))
        if key == "secret-groq-one":
            raise ProviderFailure(f"429 RateLimitError for {key}", 429)
        return "Verified response [E1].", model

    monkeypatch.setattr(router, "_groq_answer", fake_groq)
    monkeypatch.setattr(router.time, "sleep", lambda *_args: pytest.fail("failover must not sleep"))
    monkeypatch.setattr(asyncio, "sleep", lambda *_args: pytest.fail("failover must not await a delay"))

    started = time.perf_counter()
    with caplog.at_level("DEBUG", logger="agent.llm_router"):
        result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))
    elapsed = time.perf_counter() - started

    assert attempted == [("secret-groq-one", "groq-primary"), ("secret-groq-two", "groq-primary")]
    assert elapsed < 0.5
    assert result["active_key_index"] == 2
    assert result["active_key_count"] == 2
    assert result["failover_reason"] == "rate_limit_or_quota"
    assert "secret-groq-one" not in caplog.text
    assert "secret-groq-two" not in json.dumps(result)


@pytest.mark.parametrize("message, expected_status", [
    ("RESOURCE_EXHAUSTED: request quota reached", 429),
    ("QuotaExceeded: daily request quota", 429),
    ("503 Overloaded", 503),
    ("401 Unauthorized", 401),
    ("403 Forbidden", 403),
])
def test_provider_error_text_maps_to_failover_status(message: str, expected_status: int):
    assert _provider_status(RuntimeError(message)) == expected_status


def test_sql_quota_failure_cools_provider_key_and_fails_over_without_same_key_retry(monkeypatch: pytest.MonkeyPatch):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="groq",
        groq_api_keys="quota-key",
        groq_models="primary,secondary",
    )
    attempted_models: list[str] = []

    async def fake_sql(_question, _context, _settings, *, model=None, **_kwargs):
        attempted_models.append(str(model))
        if model == "primary":
            raise ProviderFailure("QuotaExceeded: daily token quota", 429)
        return "SELECT COUNT(*) AS record_count FROM active_dataset", str(model)

    monkeypatch.setattr(router, "_groq_sql", fake_sql)
    with pytest.raises(router.ChatProviderError):
        asyncio.run(router.generate_readonly_sql("Count rows", "{}", settings))
    candidates = provider_model_candidates(settings, environ={})

    assert attempted_models == ["primary"]
    assert provider_model_cooling(candidates[0])
    assert provider_model_cooling(candidates[1])


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_failure_rotates_to_next_key_and_cools_only_failed_key_models(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="groq",
        groq_api_keys="bad-key,good-key",
        groq_models="primary,secondary",
        llm_cooldown_auth_seconds=60,
    )
    attempted: list[tuple[str, str]] = []

    async def fake_groq(_question, _context, keyed_settings, model=None):
        attempted.append((keyed_settings.groq_api_key, model or ""))
        if keyed_settings.groq_api_key == "bad-key":
            raise ProviderFailure(f"HTTP {status_code} credentials rejected", status_code)
        return "Verified response [E1].", model

    monkeypatch.setattr(router, "_groq_answer", fake_groq)
    candidate = ProviderModelCandidate("groq", "bad-key", "secondary")
    result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))

    assert attempted == [("bad-key", "primary"), ("good-key", "primary")]
    assert result["active_key_index"] == 2
    assert provider_model_cooling(candidate)


def test_rate_limit_falls_through_models_and_provider_to_next_healthy_key(monkeypatch: pytest.MonkeyPatch):
    import agent.llm_router as router

    settings = Settings(
        llm_provider="gemini",
        llm_provider_order="gemini,groq",
        ask_ai_provider_order="",
        gemini_api_keys="gemini-one,gemini-two",
        gemini_models="gemini-primary,gemini-lite",
        groq_api_keys="groq-one,groq-two",
        groq_models="groq-primary",
    )
    attempted: list[tuple[str, str, str]] = []

    async def failed_gemini(_question, _context, candidate):
        attempted.append((candidate.provider, candidate.model, candidate.api_key))
        raise ProviderFailure("429 rate limit reached", 429)

    async def keyed_groq(_question, _context, keyed_settings, model=None):
        attempted.append(("groq", model or "", keyed_settings.groq_api_key))
        if keyed_settings.groq_api_key == "groq-one":
            raise ProviderFailure("503 overloaded", 503)
        return "Verified response [E1].", model

    monkeypatch.setattr(router, "_gemini_answer", failed_gemini)
    monkeypatch.setattr(router, "_groq_answer", keyed_groq)
    monkeypatch.setattr(router.time, "sleep", lambda *_args: pytest.fail("failover must not sleep"))
    monkeypatch.setattr(asyncio, "sleep", lambda *_args: pytest.fail("failover must not await a delay"))

    result = asyncio.run(route_dataset_chat("Question?", "{}", settings, allow_ollama=False))

    assert attempted == [
        ("gemini", "gemini-primary", "gemini-one"),
        ("gemini", "gemini-primary", "gemini-two"),
        ("gemini", "gemini-lite", "gemini-one"),
        ("gemini", "gemini-lite", "gemini-two"),
        ("groq", "groq-primary", "groq-one"),
        ("groq", "groq-primary", "groq-two"),
    ]
    assert result["provider"] == "groq"
    assert result["active_key_index"] == 2
    assert result["routing_diagnostics"]["failover_count"] == 5


def test_pipeline_direct_answer_uses_key_failover_and_redacts_secrets(monkeypatch: pytest.MonkeyPatch, caplog):
    import agent.llm as llm

    settings = Settings(
        llm_provider="groq",
        groq_api_key="",
        groq_api_keys="pipeline-secret-one,pipeline-secret-two",
        groq_models="groq-primary",
    )
    evidence = {
        "evidence": [{"id": "E1", "facts": {"row_count": 2}}],
    }

    class StubClient:
        def __init__(self, candidate_settings):
            self.name = candidate_settings.llm_provider
            self.api_key = candidate_settings.groq_api_key

    monkeypatch.setattr(llm, "_provider", StubClient)

    def fake_generate(client, _system, _user, _model):
        if client.api_key == "pipeline-secret-one":
            raise ProviderFailure(f"429 temporary failure for {client.api_key}", 429)
        return json.dumps({"answer": "There are 2 rows [E1].", "citations": ["E1"]})

    monkeypatch.setattr(llm, "_generate_ask_answer", fake_generate)
    with caplog.at_level("DEBUG", logger="agent.llm"):
        result = llm.answer_dataset_question("How many rows?", evidence, settings)

    assert result["answer"] == "There are 2 rows [E1]."
    assert result["provider"] == "groq"
    assert result["active_key_index"] == 2
    assert "pipeline-secret-one" not in caplog.text
    assert "pipeline-secret-two" not in json.dumps(result)


def test_all_failed_direct_candidates_redact_keys_from_exception_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import agent.llm as llm

    from agent.llm import LLMUpstreamError

    settings = Settings(
        llm_provider="groq",
        groq_api_keys="exception-secret-one,exception-secret-two",
        groq_models="groq-primary",
    )

    class StubClient:
        def __init__(self, candidate_settings):
            self.name = candidate_settings.llm_provider
            self.api_key = candidate_settings.groq_api_key

    monkeypatch.setattr(llm, "_provider", StubClient)

    def always_rate_limited(client, _system, _user, _model):
        raise ProviderFailure(f"429 rate limit for {client.api_key}", 429)

    monkeypatch.setattr(llm, "_generate_ask_answer", always_rate_limited)
    with caplog.at_level("DEBUG", logger="agent.llm"):
        with pytest.raises(LLMUpstreamError) as raised:
            llm.answer_dataset_question("How many rows?", {"evidence": []}, settings)

    serialized_attempts = json.dumps(raised.value.attempts)
    for secret in ("exception-secret-one", "exception-secret-two"):
        assert secret not in str(raised.value)
        assert secret not in serialized_attempts
        assert secret not in caplog.text


def test_pipeline_direct_answer_uses_plural_keys_when_provider_is_disabled(monkeypatch: pytest.MonkeyPatch):
    import agent.llm as llm

    settings = Settings(
        llm_provider="disabled",
        gemini_api_keys="configured-gemini-key",
        gemini_models="gemini-primary",
    )

    class StubClient:
        name = "gemini"

    monkeypatch.setattr(llm, "_provider", lambda _settings: StubClient())
    monkeypatch.setattr(
        llm,
        "_generate_ask_answer",
        lambda *_args: json.dumps({"answer": "Grounded answer [E1].", "citations": ["E1"]}),
    )

    result = llm.answer_dataset_question(
        "How many rows?",
        {"evidence": [{"id": "E1", "facts": {"row_count": 2}}]},
        settings,
    )

    assert result["provider"] == "gemini"
    assert result["model"] == "gemini-primary"


def test_answer_dataset_question_escalates_across_providers_after_numeric_verification_retry(monkeypatch: pytest.MonkeyPatch):
    import agent.llm as llm

    settings = Settings(
        _env_file=None,
        llm_provider="disabled",
        gemini_api_key="gemini-key",
        gemini_models="gemini-2.5-flash",
        openai_api_key="openai-key",
        openai_models="gpt-4o-mini",
    )
    calls: list[tuple[str, str]] = []

    class StubClient:
        def __init__(self, candidate_settings):
            self.name = candidate_settings.llm_provider

    monkeypatch.setattr(llm, "_provider", StubClient)

    def fake_generate(client, _system, user_prompt, model):
        calls.append((client.name, model))
        if client.name == "gemini":
            # Both initial attempt and 1 self-repair retry hallucinate 9999.
            return json.dumps({"answer": "There are 9999 rows [E1].", "citations": ["E1"]})
        assert "There are 2 rows" in user_prompt or '"row_count": 2' in user_prompt
        return json.dumps({"answer": "There are 2 rows [E1].", "citations": ["E1"]})

    monkeypatch.setattr(llm, "_generate_ask_answer", fake_generate)

    result = llm.answer_dataset_question(
        "How many rows?",
        {"evidence": [{"id": "E1", "facts": {"row_count": 2}}]},
        settings,
    )

    assert calls == [
        ("gemini", "gemini-2.5-flash"),
        ("gemini", "gemini-2.5-flash"),
        ("openai", "gpt-4o-mini"),
    ]
    assert result["provider"] == "openai"
    assert result["model"] == "gpt-4o-mini"
    assert result["active_provider_model"] == "openai:gpt-4o-mini"
    assert result["answer"] == "There are 2 rows [E1]."
