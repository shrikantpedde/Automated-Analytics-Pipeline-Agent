from __future__ import annotations

import asyncio
import json

import httpx

from agent.config import Settings
from agent.llm_router import GROQ_MODEL_FALLBACKS, deterministic_local_answer, route_dataset_chat


def _http_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": {"message": "provider error"}})
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def test_groq_advances_through_configured_model_fallbacks_on_404(monkeypatch):
    import agent.llm_router as router

    settings = Settings(groq_api_key="configured")
    attempted: list[str] = []

    async def fake_groq(_question, _context, _settings, model=None):
        attempted.append(model)
        if len(attempted) < len(GROQ_MODEL_FALLBACKS):
            raise _http_error(404)
        return "A concise answer [E1].", model

    monkeypatch.setattr(router, "_groq_answer", fake_groq)
    result = asyncio.run(route_dataset_chat("Question?", "{}", settings))

    assert attempted == list(GROQ_MODEL_FALLBACKS)
    assert result["provider"] == "groq"
    assert result["model"] == "qwen/qwen3.8-27b"


def test_groq_rate_limit_skips_other_groq_models_then_uses_ollama(monkeypatch):
    import agent.llm_router as router

    settings = Settings(groq_api_key="configured")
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
    result = asyncio.run(route_dataset_chat("Question?", "{}", settings))

    assert groq_attempts == [GROQ_MODEL_FALLBACKS[0]]
    assert ollama_calls == [True]
    assert result["provider"] == "ollama"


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


def test_deterministic_responder_returns_cited_limit_when_metric_is_missing():
    answer = deterministic_local_answer("What is the churn rate?", json.dumps({
        "question_evidence": [{"id": "E1", "label": "Dataset size", "facts": {"row_count": 4}}],
    }))

    assert answer == "The available dataset evidence does not contain enough information to answer this question reliably [E1]."
