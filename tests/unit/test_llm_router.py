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
    """Test handling of ordinal questions like '2nd total revenue'."""
    context = json.dumps({"question_evidence": [
        {"id": "E1", "label": "Revenue metrics", "facts": {
            "field": "revenue",
            "total": 13494400.74,
            "average": 456.78,
            "median": 345.67,
        }},
    ]})

    # Ordinal questions without breakdown groups should still return the relevant statistic
    ordinal = deterministic_local_answer("What is the 2nd largest total revenue?", context)
    assert "total revenue" in ordinal.lower() or "revenue" in ordinal.lower()
    assert "[E1]" in ordinal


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
