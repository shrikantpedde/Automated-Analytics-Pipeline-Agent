from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, field_validator

from .config import Settings


ANALYSIS_DOCUMENTATION_RULE = """
Strict data-engineering / analytics rule:
Use only metrics and fields present in the supplied run facts. Preserve validated relational joins and state the analyzed table grain; never describe a multi-table run as a single source table. Compute profit margin, YoY, seasonality, regional variance, shipping lag, and return rate only when the required fields and valid observations exist; otherwise state that the metric was unavailable and why. Summaries and recommendations must cite actual run metrics, detected risks, or anomalies; static boilerplate and invented values are prohibited. Correlation and statistical associations do not establish causation.

Strict EDA/preprocessing reporting rule:
Whenever you describe an exploratory-analysis or preprocessing step, include a clear step name and objective, the exact mathematical formula (Markdown/LaTeX where suitable), the implementation actually executed, and a two- or three-sentence business interpretation.
Never claim an operation or Python snippet was executed unless pipeline evidence confirms it. If the agent used DuckDB/SQL, name that exact implementation and label any Python equivalent as reference/not executed. For Z-score, min-max scaling, IQR outlier fences, Pearson correlation, or mean imputation, state whether it was actually applied and why. Do not invent results, code, values, or causal conclusions.
"""


class LLMResponse(BaseModel):
    """Validated LLM response structure."""
    text: str | None = None
    provider: str = "disabled"
    status: str = "fallback"
    error_code: str | None = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        allowed = {"ok", "fallback", "disabled", "error"}
        if v not in allowed:
            raise ValueError(f"Invalid status {v!r}; must be one of {allowed}")
        return v


@dataclass
class LLMResult(LLMResponse):
    """Result from LLM generation with fallback handling."""


class Provider(Protocol):
    name: str
    def generate(self, prompt: str, model: str) -> str: ...

    def __init__(self, settings: Settings): ...


class OpenAIProvider:
    name = "openai"

    def __init__(self, settings: Settings):
        api_key = settings.openai_api_key.strip() if settings.openai_api_key else ""
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, timeout=settings.llm_timeout_seconds)

    def generate(self, prompt: str, model: str) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return (response.choices[0].message.content or "").strip()


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, settings: Settings):
        from openai import OpenAI
        self.name = settings.llm_provider  # Set dynamically: openai-compatible, ollama, or lmstudio
        key = settings.llm_api_key.strip() if settings.llm_api_key else "local"
        urls = {
            "ollama": "http://localhost:11434/v1",
            "lmstudio": "http://localhost:1234/v1",
            "openai-compatible": settings.llm_base_url,
        }
        url = urls.get(settings.llm_provider, settings.llm_base_url)
        self.client = OpenAI(
            base_url=url if url else None,
            api_key=key,
            timeout=settings.llm_timeout_seconds,
        )

    def generate(self, prompt: str, model: str) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return (response.choices[0].message.content or "").strip()


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings):
        from anthropic import Anthropic
        api_key = settings.anthropic_api_key.strip() if settings.anthropic_api_key else ""
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        self.client = Anthropic(api_key=api_key, timeout=settings.llm_timeout_seconds)

    def generate(self, prompt: str, model: str) -> str:
        response = self.client.messages.create(
            model=model,
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}],
        )
        return "\n".join(
            part.text for part in response.content if getattr(part, "type", None) == "text"
        ).strip()


class GeminiProvider:
    name = "gemini"

    def __init__(self, settings: Settings):
        from google import genai
        api_key = settings.gemini_api_key.strip() if settings.gemini_api_key else ""
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self.client = genai.Client(api_key=api_key, http_options={"timeout": settings.llm_timeout_seconds * 1000})

    def generate(self, prompt: str, model: str) -> str:
        response = self.client.models.generate_content(model=model, contents=prompt)
        return (response.text or "").strip()


def _provider(settings: Settings) -> Provider:
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    if settings.llm_provider in {"openai-compatible", "ollama", "lmstudio"}:
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(settings)
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings)
    raise ValueError(f"No provider is configured for {settings.llm_provider!r}.")


def _retry_on_exception(exception: Exception) -> bool:
    """Determine if an exception is retryable."""
    from openai import RateLimitError, APIError, APIConnectionError
    import anthropic

    # OpenAI errors
    if isinstance(exception, (RateLimitError, APIError, APIConnectionError)):
        return True
    # Anthropic errors
    if isinstance(exception, anthropic.RateLimitError):
        return True
    # Google errors (lazy import to avoid import issues when not using Gemini)
    try:
        import google.api_core.exceptions as google_exceptions
        resource_unavailable = getattr(google_exceptions, 'ResourceUnavailable', google_exceptions.ServiceUnavailable)
        internal_error = getattr(google_exceptions, 'InternalError', None)
        if internal_error:
            if isinstance(exception, (resource_unavailable, internal_error)):
                return True
        elif isinstance(exception, resource_unavailable):
            return True
    except ImportError:
        pass
    return False


def summarize_facts(facts: dict[str, Any], settings: Settings, fallback: str) -> LLMResponse:
    """Summarize aggregated facts only; bounded retries, deterministic fallback, secret-safe errors.

    Uses tenacity for exponential backoff retry logic on transient failures.
    Falls back to rules-based summary when LLM is unavailable or fails multiple times.
    """
    provider_name = settings.llm_provider
    if provider_name == "disabled":
        return LLMResponse(text=fallback, provider="rules", status="fallback", error_code="disabled")

    model = settings.llm_model.strip()
    if not model:
        return LLMResponse(text=fallback, provider=provider_name, status="fallback", error_code="model_not_configured")

    try:
        client = _provider(settings)
    except Exception as exc:
        return LLMResponse(text=fallback, provider=provider_name, status="fallback", error_code=type(exc).__name__)

    prompt = (
        ANALYSIS_DOCUMENTATION_RULE
        + "\nTask: write a concise executive summary using only the aggregate JSON facts below. "
        "Do not invent figures, claim causation, infer private details, or expose records. "
        "Do not describe unreported preprocessing as executed. If facts are insufficient, say so. "
        "Return plain text only.\n\n"
        + json.dumps(facts, ensure_ascii=False, default=str)
    )

    # Exponential backoff retry logic
    max_attempts = settings.llm_max_retries + 1
    base_delay = 1.0
    max_delay = 8.0

    for attempt in range(max_attempts):
        try:
            text = client.generate(prompt, model)
            if not text:
                raise RuntimeError("empty_response")
            # Validate response length
            if len(text) > 10000:
                raise RuntimeError("response_too_long")
            return LLMResponse(text=text.strip(), provider=client.name, status="ok")
        except Exception as exc:
            last_error = type(exc).__name__
            if attempt + 1 < max_attempts and _retry_on_exception(exc):
                delay = min(base_delay * (2**attempt), max_delay)
                time.sleep(delay)
            else:
                return LLMResponse(text=fallback, provider=provider_name, status="fallback", error_code=last_error)

    return LLMResponse(text=fallback, provider=provider_name, status="fallback", error_code="unavailable")