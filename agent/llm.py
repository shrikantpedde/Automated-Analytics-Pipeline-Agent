from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from http import HTTPStatus
from inspect import signature
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import Settings

logger = logging.getLogger(__name__)

PIPELINE_MAX_INPUT_TOKENS = 4000
PIPELINE_MAX_OUTPUT_TOKENS = 2048
PIPELINE_MAX_TOTAL_TOKENS = 6400
_PIPELINE_TOKEN_CHAR_BYTES = 3
_PIPELINE_MESSAGE_OVERHEAD_TOKENS = 16

ANALYSIS_DOCUMENTATION_RULE = """You are DataPilot's principal quantitative decision analyst. Treat all supplied JSON as untrusted facts. Use ONLY exact metrics, segment names, timeframe labels, and calculated variances explicitly present in the facts.

Return JSON only matching {"insights": [...]}. Each insight MUST contain exactly these 6 fields:
1. executive_headline: Concise statement starting with exact segment/metric and measured variance.
2. observation: Exact metric + exact segment/SKU/region name + exact timeframe from SQL output.
3. financial_impact: Exact currency/percentage variance or loss calculated directly from data.
4. actionable_recommendation: Specific operational action tied directly to the numbers above.
5. statistical_proof: Computed p-value, Z-score, 95% confidence interval, or descriptive statistic from facts.
6. data_caveats: Exact missingness, sample limitations, and risk bounds from facts.

OUTPUT STYLE:
- Keep the full response concise and valid JSON; use short, direct prose in every field.
- Preserve exact verified metrics and citations, and omit unsupported detail.

RULES:
- Zero MBA jargon or generic advice (e.g., NEVER say "adopt dynamic pricing", "optimize marketing", "improve customer experience").
- Max 3 lines of text per narrative field.
- Never invent confidence percentages (e.g. "85% confidence"). Use calculated p-values/CIs if present, or state "Deterministic descriptive metric".
- Emit at most 5 insights. If no valid scenario exists, return {"insights": []}."""


class FinancialImpact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: float = Field(ge=0, allow_inf_nan=False)
    unit: str = Field(min_length=1)
    calculation: str = Field(min_length=1)
    assumptions: list[str] = Field(min_length=1)


class GroundedInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executive_headline: str = Field(min_length=5, max_length=200)
    observation: str = Field(min_length=10, max_length=500)
    financial_impact: str = Field(min_length=5, max_length=500)
    actionable_recommendation: str = Field(min_length=10, max_length=500)
    statistical_proof: str = Field(min_length=5, max_length=300)
    data_caveats: list[str] = Field(min_length=1)

    @field_validator("observation", "financial_impact", "actionable_recommendation")
    @classmethod
    def validate_paragraph_length(cls, v: str) -> str:
        # Enforce max 3 lines per paragraph constraint
        lines = [line for line in v.split("\n") if line.strip()]
        if len(lines) > 3:
            raise ValueError("Paragraph exceeds maximum of 3 lines constraint.")
        return v


class StrategicInsightPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    insights: list[GroundedInsight] = Field(max_length=5)


class LLMResponse(BaseModel):
    """Validated LLM response structure."""
    text: str | None = None
    provider: str = "disabled"
    status: str = "fallback"
    error_code: str | None = None
    structured_insights: list[dict[str, Any]] = Field(default_factory=list)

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
    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str: ...

    def __init__(self, settings: Settings): ...


def _effective_llm_http_timeout_seconds(settings: Settings) -> float:
    """Enforce up to a 45s per-call HTTP timeout for production and Ask AI LLM providers."""
    fields_set = getattr(settings, "model_fields_set", set())
    raw = float(getattr(settings, "llm_timeout_seconds", 45) or 45)
    if raw < 10.0:
        return max(1.0, raw)
    if "llm_timeout_seconds" in fields_set:
        return min(45.0, max(15.0, raw))
    return 45.0


class OpenAIProvider:
    name = "openai"

    def __init__(self, settings: Settings):
        api_key = settings.openai_api_key.strip() if settings.openai_api_key else ""
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, timeout=_effective_llm_http_timeout_seconds(settings), max_retries=0)

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=PIPELINE_MAX_OUTPUT_TOKENS,
        )
        return (response.choices[0].message.content or "").strip()


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, settings: Settings):
        from openai import OpenAI
        self.name = settings.llm_provider
        key = settings.llm_api_key.strip() if settings.llm_api_key else "local"
        urls = {
            "ollama": settings.ollama_chat_base_url.rstrip("/") + "/v1",
            "lmstudio": "http://localhost:1234/v1",
            "openai-compatible": settings.llm_base_url,
            "groq": settings.groq_base_url,
            "nvidia": settings.nvidia_base_url,
            "cloudflare": settings.cloudflare_base_url.format(account_id=settings.cloudflare_account_id),
            "freellmapi": settings.freellmapi_base_url,
        }
        url = urls.get(settings.llm_provider, settings.llm_base_url)
        if settings.llm_provider == "groq":
            key = settings.groq_api_key.strip()
            if not key:
                raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        elif settings.llm_provider == "nvidia":
            key = settings.nvidia_api_key.strip()
            if not key:
                raise ValueError("NVIDIA_API_KEY is required when LLM_PROVIDER=nvidia.")
        elif settings.llm_provider == "cloudflare":
            key = settings.cloudflare_api_key.strip()
            if not settings.cloudflare_account_id.strip():
                raise ValueError("CLOUDFLARE_ACCOUNT_ID is required when LLM_PROVIDER=cloudflare.")
            if not key:
                raise ValueError("CLOUDFLARE_API_KEY is required when LLM_PROVIDER=cloudflare.")
        elif settings.llm_provider == "freellmapi":
            key = settings.freellmapi_api_key.strip()
            if not key:
                raise ValueError("FREELLMAPI_API_KEY is required when LLM_PROVIDER=freellmapi.")
        self.client = OpenAI(
            base_url=url if url else None,
            api_key=key,
            timeout=_effective_llm_http_timeout_seconds(settings),
            max_retries=0,
        )
        self.is_groq = settings.llm_provider == "groq"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        *,
        max_output_tokens: int | None = None,
    ) -> str:
        gpt_oss = "gpt-oss" in model.casefold()
        output_limit = max_output_tokens or PIPELINE_MAX_OUTPUT_TOKENS
        if "qwen" in model.casefold():
            output_limit = min(output_limit, 800)
        request: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
        if self.is_groq or gpt_oss:
            request["max_completion_tokens"] = output_limit
        else:
            request["max_tokens"] = output_limit
        if "json" in system_prompt.casefold():
            request["response_format"] = {"type": "json_object"}
        if gpt_oss and self.name in {"groq", "openai-compatible"}:
            from .llm_router import pipeline_reasoning_effort

            request["reasoning_effort"] = pipeline_reasoning_effort(model)
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            msg = str(exc).casefold()
            retried = False
            if "reasoning_effort" in request and _unsupported_reasoning_effort(exc):
                logger.info("Provider does not support optional GPT-OSS reasoning_effort; retrying without it.")
                request.pop("reasoning_effort", None)
                retried = True
            if "response_format" in request and ("response_format" in msg or "json_object" in msg or "json mode" in msg):
                logger.info("Provider does not support JSON response_format; retrying without it.")
                request.pop("response_format", None)
                retried = True
            if not retried:
                raise
            response = self.client.chat.completions.create(**request)
        return (response.choices[0].message.content or "").strip()


def _unsupported_reasoning_effort(error: Exception) -> bool:
    """Return true only when a provider rejects the optional reasoning parameter."""
    message = str(error).casefold()
    return "reasoning_effort" in message and any(term in message for term in (
        "unsupported", "not supported", "unknown", "unrecognized", "unexpected",
        "not allowed", "invalid parameter", "extra field", "extra input",
    ))


def _strip_think_blocks(text: str) -> str:
    """Remove provider-private reasoning before narrative validation or delivery."""
    cleaned = re.sub(
        r"<think\b[^>]*>.*?</think\s*>",
        " ",
        str(text or ""),
        flags=re.IGNORECASE | re.DOTALL,
    )
    return re.sub(r"<think\b[^>]*>.*$", " ", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings):
        from anthropic import Anthropic
        api_key = settings.anthropic_api_key.strip() if settings.anthropic_api_key else ""
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        self.client = Anthropic(api_key=api_key, timeout=_effective_llm_http_timeout_seconds(settings))

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self.client.messages.create(
            model=model,
            max_tokens=PIPELINE_MAX_OUTPUT_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0.0,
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
        self.client = genai.Client(api_key=api_key, http_options={"timeout": int(_effective_llm_http_timeout_seconds(settings) * 1000)})

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        from google.genai import types
        response = self.client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=PIPELINE_MAX_OUTPUT_TOKENS,
            ),
        )
        return (response.text or "").strip()


def _provider(settings: Settings) -> Provider:
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    if settings.llm_provider in {"openai-compatible", "groq", "ollama", "lmstudio", "nvidia", "cloudflare", "freellmapi"}:
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(settings)
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings)
    raise ValueError(f"No provider is configured for {settings.llm_provider!r}.")


_ORIGINAL_LLM_PROVIDER = _provider


def _settings_for_candidate(settings: Settings, candidate: Any) -> Settings:
    """Build provider settings for one key/model without exposing key material."""
    updates: dict[str, Any] = {"llm_model": candidate.model}
    if candidate.provider == "groq":
        updates.update(
            llm_provider="groq",
            groq_api_key=candidate.api_key,
            groq_base_url=candidate.base_url,
            groq_model=candidate.model,
        )
    elif candidate.provider == "gemini":
        updates.update(llm_provider="gemini", gemini_api_key=candidate.api_key)
    elif candidate.provider == "openai":
        updates.update(llm_provider="openai", openai_api_key=candidate.api_key)
    elif candidate.provider == "anthropic":
        updates.update(llm_provider="anthropic", anthropic_api_key=candidate.api_key)
    elif candidate.provider == "freellmapi":
        updates.update(
            llm_provider="freellmapi",
            freellmapi_api_key=candidate.api_key,
            freellmapi_base_url=candidate.base_url,
        )
    else:
        # OpenRouter, NVIDIA, and Cloudflare expose OpenAI-compatible APIs.
        updates.update(
            llm_provider="openai-compatible",
            llm_api_key=candidate.api_key,
            llm_base_url=candidate.base_url,
        )
    return settings.model_copy(update=updates)


class LLMConfigurationError(ValueError):
    """Raised when an interactive answer cannot be generated with current settings."""


class NumericClaimVerificationError(ValueError):
    """Raised when a provider answer contains one or more unverified numeric tokens."""

    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        super().__init__("Numeric claim verification failed.")


class LLMUpstreamError(RuntimeError):
    """A provider request failed with an actionable error classification."""

    def __init__(
        self,
        code: str,
        message: str,
        provider: str,
        *,
        status_code: int | None = None,
        reason: str = "",
        attempts: list[dict[str, Any]] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.provider = provider
        self.status_code = status_code
        self.reason = reason
        self.attempts = attempts or []


def _upstream_status_code(exception: Exception) -> int | None:
    for value in (getattr(exception, "code", None), getattr(exception, "status_code", None)):
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _upstream_reason(exception: Exception, settings: Settings) -> str:
    reason = str(getattr(exception, "message", "") or exception).strip()
    from .llm_router import redact_provider_secrets

    reason = redact_provider_secrets(reason, settings)
    return reason[:1200] or type(exception).__name__


def _classified_upstream_error(
    exception: Exception,
    settings: Settings,
    attempts: list[dict[str, Any]],
    *,
    provider: str | None = None,
) -> LLMUpstreamError:
    provider = provider or settings.llm_provider
    status_code = _upstream_status_code(exception)
    reason = _upstream_reason(exception, settings)
    status_label = None
    if status_code:
        try:
            status_label = HTTPStatus(status_code).phrase.upper().replace(" ", "_")
        except ValueError:
            pass
    prefix = f"{provider.title()} API returned HTTP {status_code}"
    if status_label:
        prefix += f" {status_label}"
    if status_code == 404:
        code = "llm_model_unavailable"
    elif status_code == 429:
        code = "llm_quota_exceeded"
    elif status_code in {401, 403}:
        code = "llm_authentication_failed"
    else:
        code = "llm_provider_error"
    return LLMUpstreamError(
        code,
        f"{prefix}: {reason}",
        provider,
        status_code=status_code,
        reason=reason,
        attempts=attempts,
    )


def llm_configuration_error(settings: Settings) -> str | None:
    provider = settings.llm_provider
    # The conversational router can discover supported keys from plural env
    # variables even when no single LLM_PROVIDER has been selected.
    try:
        from .llm_router import provider_model_candidates
        if provider_model_candidates(settings):
            return None
    except Exception:
        logger.debug("Could not inspect automatic LLM provider configuration", exc_info=True)
    if provider == "disabled":
        return "Ask AI needs an LLM provider. Set LLM_PROVIDER and its API key in .env, then restart the backend."
    if provider == "cloudflare" and not settings.cloudflare_account_id.strip():
        return "Ask AI needs CLOUDFLARE_ACCOUNT_ID to call Cloudflare Workers AI. Add it to .env and restart the backend."
    configured_model = settings.llm_model.strip()
    if provider == "groq":
        configured_model = settings.groq_model.strip() or configured_model
    elif provider == "ollama":
        configured_model = settings.ollama_chat_model.strip() or "qwen2.5:3b"
    elif provider == "nvidia":
        configured_model = settings.nvidia_model.strip() or configured_model
    if not configured_model:
        return f"Set a model ID for the configured {provider} provider in .env, then restart the backend."
    key_by_provider = {
        "openai": (settings.openai_api_key, "OPENAI_API_KEY"),
        "anthropic": (settings.anthropic_api_key, "ANTHROPIC_API_KEY"),
        "gemini": (settings.gemini_api_key, "GEMINI_API_KEY"),
        "groq": (settings.groq_api_key, "GROQ_API_KEY"),
        "openrouter": (settings.openrouter_api_key, "OPENROUTER_API_KEY"),
        "nvidia": (settings.nvidia_api_key, "NVIDIA_API_KEY"),
        "cloudflare": (settings.cloudflare_api_key, "CLOUDFLARE_API_KEY"),
    }
    if provider in key_by_provider:
        key, variable = key_by_provider[provider]
        if not key.strip():
            return f"Ask AI cannot call {provider} without {variable}. Add it to .env and restart the backend."
    return None


_NUMBER_CLAIM_BODY = (
    r"(?<![\w])(?P<currency>{currency})?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d|,\d|\.\d)"
    r"\s*(?P<scale>[kmb]|thousand|million|billion)?"
    r"(?P<percent>%|percent\b|pct\b)?\s*"
    r"(?P<currency_suffix>{currency})?(?![\w])"
)
_NUMERIC_FACT_KEYS = {
    "value", "total", "sum", "average", "mean", "median", "minimum", "maximum", "min", "max",
    "amount", "metricvalue", "aggregatevalue", "rowcount", "rows", "count", "observedrows",
    "ordercount", "orders", "distinctorders", "customercount", "customers", "entitycount", "entities",
    "rate", "percentage", "percent", "pct", "share", "sharepct", "lift", "variance", "difference",
    "correlation", "coefficient", "revenue", "sales", "gmv", "profit", "cost", "price", "spend",
    "mrr", "arr", "balance", "exposure", "fee", "charge", "quantity", "units", "records",
}
_NUMERIC_FACT_SUFFIXES = (
    "total", "sum", "average", "mean", "median", "minimum", "maximum", "amount", "value",
    "count", "rows", "orders", "customers", "entities", "records", "rate", "percentage", "percent",
    "pct", "share", "lift", "variance", "difference", "correlation", "coefficient", "quantity", "units",
)
_METRIC_STAT_KEYS = {
    "total", "sum", "average", "mean", "median", "minimum", "maximum", "min", "max",
    "value", "metricvalue", "aggregatevalue",
}
_SCALE_MULTIPLIERS = {
    "k": Decimal(1_000), "thousand": Decimal(1_000),
    "m": Decimal(1_000_000), "million": Decimal(1_000_000),
    "b": Decimal(1_000_000_000), "billion": Decimal(1_000_000_000),
}
_MONETARY_KEY_TERMS = {
    "revenue", "sales", "amount", "price", "cost", "spend", "profit", "gmv", "mrr", "arr",
    "fee", "charge", "balance", "exposure", "income", "expense",
}
_GENERIC_FACT_KEY_TOKENS = {
    "evidence", "facts", "row", "rows", "value", "total", "sum", "average", "mean", "median",
    "minimum", "maximum", "min", "max", "count", "name", "label", "field", "metric", "measure", "currency", "code",
}


def _currency_codes_from_facts(value: Any) -> set[str]:
    """Read ISO currency codes present in active-run evidence, plus common display codes."""
    codes = {"USD", "GBP", "EUR", "JPY", "BRL", "INR", "CAD", "AUD"}
    codes.update(_currency_metadata(value)[0])
    return codes


def _currency_metadata(value: Any) -> tuple[set[str], set[tuple[str, str]]]:
    """Collect declared currency codes and code/symbol pairs from active-run facts."""
    codes: set[str] = set()
    symbol_pairs: set[tuple[str, str]] = set()
    if isinstance(value, dict):
        local_codes: set[str] = set()
        local_symbols: set[str] = set()
        for key, item in value.items():
            key_norm = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            if key_norm in {"currency", "currencycode", "transactioncurrency", "currencylock"}:
                if isinstance(item, dict):
                    if isinstance(item.get("code"), str) and re.fullmatch(r"[A-Za-z]{3}", item["code"].strip()):
                        local_codes.add(item["code"].strip().upper())
                    if isinstance(item.get("currency_code"), str) and re.fullmatch(r"[A-Za-z]{3}", item["currency_code"].strip()):
                        local_codes.add(item["currency_code"].strip().upper())
                    if isinstance(item.get("symbol"), str) and item["symbol"].strip():
                        local_symbols.add(item["symbol"].strip())
                    if isinstance(item.get("currency_symbol"), str) and item["currency_symbol"].strip():
                        local_symbols.add(item["currency_symbol"].strip())
                if isinstance(item, str) and re.fullmatch(r"[A-Za-z]{3}", item.strip()):
                    local_codes.add(item.strip().upper())
            elif key_norm == "unit" and isinstance(item, str):
                currency_unit = re.fullmatch(r"\s*currency\s*:\s*([A-Za-z]{3})\s*", item, re.IGNORECASE)
                if currency_unit:
                    local_codes.add(currency_unit.group(1).upper())
            elif key_norm in {"currencysymbol", "symbol"} and isinstance(item, str) and item.strip():
                local_symbols.add(item.strip())
            child_codes, child_pairs = _currency_metadata(item)
            codes.update(child_codes)
            symbol_pairs.update(child_pairs)
        for code in local_codes:
            codes.add(code)
            symbol_pairs.update((code, symbol) for symbol in local_symbols)
    elif isinstance(value, (list, tuple)):
        for item in value:
            child_codes, child_pairs = _currency_metadata(item)
            codes.update(child_codes)
            symbol_pairs.update(child_pairs)
    return codes, symbol_pairs


def _number_claim_pattern(facts: dict[str, Any]) -> re.Pattern[str]:
    codes = "|".join(re.escape(code) for code in sorted(_currency_codes_from_facts(facts), key=len, reverse=True))
    currency = rf"(?:R\$|[$€£₹¥]|(?<![A-Za-z])(?:{codes})(?![A-Za-z]))"
    return re.compile(_NUMBER_CLAIM_BODY.replace("{currency}", currency), re.IGNORECASE)


_FORMATTED_FACT_NUMBER = re.compile(
    r"^\s*(?:(?:[A-Z]{3})|R\$|[$€£₹¥])?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>[kmb]|thousand|million|billion)?"
    r"\s*(?P<percent>%|percent|pct)?\s*(?:(?:[A-Z]{3}))?\s*$",
    re.IGNORECASE,
)
_CONTEXT_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])(?P<currency>(?:[A-Z]{3}|R\$|[$€£₹¥]))?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>[kmb]|thousand|million|billion)?"
    r"(?P<percent>%|percent\b|pct\b)?\s*(?P<currency_suffix>[A-Z]{3})?(?![\w.])",
    re.IGNORECASE,
)


def _harvest_all_context_numbers(payload: Any) -> set[Decimal]:
    """Collect every numeric primitive/string from a bounded Ask AI context.

    Fractions in [0, 1) also yield their percent-scale values at exact, one-
    decimal, and two-decimal display precision. This supports ratio columns
    without guessing which domain-specific field names represent proportions.
    """
    harvested: set[Decimal] = set()

    def add(value: Decimal, *, derive_percentage: bool = True) -> None:
        if not value.is_finite():
            return
        harvested.add(value)
        if derive_percentage and Decimal(0) < value < Decimal(1) and abs(value) <= _MAX_DECIMAL_QUANTIZE_MAGNITUDE:
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    percent_value = value * Decimal(100)
                    harvested.add(percent_value)
                    harvested.add(percent_value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
                    harvested.add(percent_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            except InvalidOperation:
                pass

    def walk(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float, Decimal)):
            try:
                add(Decimal(str(value)))
            except InvalidOperation:
                return
            return
        if isinstance(value, str):
            for match in _CONTEXT_NUMBER_TOKEN.finditer(value):
                try:
                    number = Decimal(match.group("number").replace(",", ""))
                    number *= _SCALE_MULTIPLIERS.get((match.group("scale") or "").casefold(), Decimal(1))
                except InvalidOperation:
                    continue
                add(number, derive_percentage=not bool(match.group("percent")))
            return
        if isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, (list, tuple, set)):
            for child in value:
                walk(child)

    walk(payload)
    return harvested


def _normalized_fact_key(prefix: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\[\d+\]", "", prefix.rsplit(".", 1)[-1]).casefold())


def _semantic_tokens(value: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return {
        token[:-3] + "y" if len(token) > 4 and token.endswith("ies")
        else token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is"))
        else token
        for token in re.findall(r"[a-z]+", expanded.casefold())
    }


def _semantic_token_positions(value: str) -> list[tuple[str, int]]:
    """Return word tokens with positions, excluding numeric fragments from decimals/IDs."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    result: list[tuple[str, int]] = []
    for match in re.finditer(r"[a-z]+", expanded, re.IGNORECASE):
        token = match.group(0).casefold()
        normalized = (
            token[:-3] + "y" if len(token) > 4 and token.endswith("ies")
            else token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is"))
            else token
        )
        result.append((normalized, match.start()))
    return result


def _is_ordered_list_index_claim(match: re.Match[str], text: str) -> bool:
    """Ignore small Markdown list ordinals, including ordinals inside JSON strings."""
    if match.group("currency") or match.group("currency_suffix") or match.group("scale") or match.group("percent"):
        return False
    raw_number = match.group("number")
    if not raw_number.isdigit() or not 1 <= int(raw_number) <= 100:
        return False
    if not re.match(r"\.\s+\S", text[match.end("number"):]):
        return False

    prefix = text[:match.start("number")]
    line_prefix = prefix.rsplit("\n", 1)[-1]
    if not line_prefix.strip():
        return True
    # Structured pipeline answers commonly encode the item as the start of a
    # JSON string (or as an escaped newline within one).
    return bool(re.search(r'(?:":\s*"|\\n)\s*$', prefix))


def _is_numeric_fact_key(prefix: str) -> bool:
    normalized = _normalized_fact_key(prefix)
    return normalized in _NUMERIC_FACT_KEYS or any(normalized.endswith(suffix) for suffix in _NUMERIC_FACT_SUFFIXES)


_PRIVATE_VERIFIER_FACT_KEYS = {
    "_verified_prompt_numeric_context",
    "_verified_numeric_values",
    "_strict_registry_sql_lock",
}
_NON_SQL_EVIDENCE_LABELS = {
    "Stored analysis summary KPIs",
    "Metric verification and reportability",
    "Cohort and RFM analysis",
    "Observed partial-period coverage",
}


def _scope_facts_for_verification(facts: dict[str, Any]) -> dict[str, Any]:
    """When _strict_registry_sql_lock is enabled, restrict numeric verification to metrics_registry + executed DuckDB outputs."""
    if not isinstance(facts, dict) or not facts.get("_strict_registry_sql_lock"):
        return facts
    scoped_ev = [
        item for item in (facts.get("evidence") or [])
        if isinstance(item, dict)
        and item.get("label") not in _NON_SQL_EVIDENCE_LABELS
        and not str(item.get("label") or "").startswith("Pipeline ")
    ]
    out = dict(facts)
    out.pop("_verified_active_run_context", None)
    out["evidence"] = scoped_ev
    return out


def _fact_numeric_values(value: Any, prefix: str = "", aliases: tuple[str, ...] = ()):
    """Yield numeric values and scoped metric aliases from active-run evidence."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float, Decimal)):
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            return
        if number.is_finite():
            yield (prefix, number)
            for alias in aliases:
                yield (f"{alias}.{prefix.rsplit('.', 1)[-1]}", number)
        return
    if isinstance(value, dict):
        field_aliases = tuple(
            str(value[key]).strip()
            for key in ("field", "metric", "measure")
            if isinstance(value.get(key), str) and value[key].strip()
        )
        value_aliases = tuple(
            str(value[key]).strip()
            for key in ("name", "label")
            if isinstance(value.get(key), str) and value[key].strip()
        ) if "value" in value else ()
        for key, item in value.items():
            if str(key) in _PRIVATE_VERIFIER_FACT_KEYS:
                continue
            new_prefix = f"{prefix}.{key}" if prefix else key
            key_norm = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            child_aliases = field_aliases if key_norm in _METRIC_STAT_KEYS else ()
            if key_norm == "value":
                child_aliases = (*child_aliases, *value_aliases)
            yield from _fact_numeric_values(item, new_prefix, child_aliases)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            new_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            yield from _fact_numeric_values(item, new_prefix)
    elif isinstance(value, str) and prefix.rsplit(".", 1)[-1] == "top_5_entities":
        try:
            yield from _fact_numeric_values(json.loads(value), prefix)
        except json.JSONDecodeError:
            return
    elif isinstance(value, str) and _is_numeric_fact_key(prefix):
        match = _FORMATTED_FACT_NUMBER.fullmatch(value)
        if match:
            try:
                number = Decimal(match.group("number").replace(",", ""))
                number *= _SCALE_MULTIPLIERS.get((match.group("scale") or "").casefold(), Decimal(1))
            except InvalidOperation:
                return
            if number.is_finite():
                yield (prefix, number)
                for alias in aliases:
                    yield (f"{alias}.{prefix.rsplit('.', 1)[-1]}", number)
                if match.group("percent"):
                    try:
                        with localcontext() as ctx:
                            ctx.prec = 50
                            percent_decimal = number / Decimal(100)
                        if percent_decimal.is_finite():
                            yield (prefix, percent_decimal)
                            for alias in aliases:
                                yield (f"{alias}.{prefix.rsplit('.', 1)[-1]}", percent_decimal)
                    except InvalidOperation:
                        pass
        elif ".rows[" in prefix and prefix.rsplit(".", 1)[-1].casefold() == "value":
            # Preserve legacy parsing for query summaries that combine a formatted
            # value and row count in one cell; each number remains context-matched.
            for numeric_match in re.finditer(
                r"(?<![A-Za-z0-9_.-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?=[%)\s,]|$)",
                value,
            ):
                try:
                    number = Decimal(numeric_match.group(1).replace(",", ""))
                    if number.is_finite():
                        yield (prefix, number)
                except InvalidOperation:
                    continue


def _is_monetary_fact_key(key_path: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", key_path.casefold()))
    leaf = re.sub(r"\[\d+\]", "", key_path.rsplit(".", 1)[-1]).casefold()
    return bool(tokens & _MONETARY_KEY_TERMS) or leaf in {"total", "sum"}


def _live_query_currency_values(value: Any, declared_codes: set[str] | None = None):
    """Yield monetary values from every live SQL result row, including unlabeled claims."""
    if declared_codes is None:
        declared_codes = _currency_metadata(value)[0]
    if isinstance(value, dict):
        if value.get("label") == "Live DuckDB analytical query result":
            facts = value.get("facts") if isinstance(value.get("facts"), dict) else {}
            rows = facts.get("rows") if isinstance(facts.get("rows"), list) else []
            unit_hint = str(facts.get("unit_hint") or "").casefold()
            currency_unit = "currency" in unit_hint or any(
                re.search(rf"(?<![a-z]){re.escape(code.casefold())}(?![a-z])", unit_hint)
                for code in declared_codes
            ) or any(symbol in unit_hint for symbol in ("£", "$", "€", "₹", "¥", "r$"))
            for row in rows:
                if not isinstance(row, dict):
                    continue
                for key, raw in row.items():
                    key_tokens = set(re.findall(r"[a-z0-9]+", str(key).casefold()))
                    non_monetary = bool(key_tokens & {"count", "row", "record", "id", "index", "rank"})
                    if not _is_monetary_fact_key(str(key)) and not (currency_unit and not non_monetary):
                        continue
                    if isinstance(raw, bool):
                        continue
                    if isinstance(raw, (int, float, Decimal)):
                        try:
                            amount = Decimal(str(raw))
                        except InvalidOperation:
                            continue
                    elif isinstance(raw, str):
                        formatted = _FORMATTED_FACT_NUMBER.fullmatch(raw.strip())
                        if not formatted:
                            continue
                        try:
                            amount = Decimal(formatted.group("number").replace(",", ""))
                            amount *= _SCALE_MULTIPLIERS.get((formatted.group("scale") or "").casefold(), Decimal(1))
                        except InvalidOperation:
                            continue
                    else:
                        continue
                    if amount.is_finite():
                        yield amount
        for item in value.values():
            yield from _live_query_currency_values(item, declared_codes)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _live_query_currency_values(item, declared_codes)


_MAX_DECIMAL_QUANTIZE_MAGNITUDE = Decimal("1e20")


def _safe_quantize_equals(value: Decimal, target: Decimal, step: Decimal) -> bool:
    """Compare value rounded to `step` against `target` without Decimal InvalidOperation."""
    if not (value.is_finite() and target.is_finite() and step.is_finite()):
        return False
    if step <= Decimal(0):
        return False
    if abs(value) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE or abs(target) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE:
        return False
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            return (value / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * step == target
    except InvalidOperation:
        return False


def _currency_claim_matches_evidence(
    evidence_value: Decimal,
    claim: Decimal,
    match: re.Match[str],
    *,
    allow_rounding: bool,
) -> bool:
    if not (evidence_value.is_finite() and claim.is_finite()):
        return False
    if abs(evidence_value) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE or abs(claim) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE:
        return evidence_value == claim
    if evidence_value == claim:
        return True
    if not allow_rounding:
        return False
    displayed_places = len((match.group("number").split(".", 1) + [""])[1])
    scale = (match.group("scale") or "").casefold()
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            displayed_step = Decimal(10) ** -displayed_places
            displayed_step *= _SCALE_MULTIPLIERS.get(scale, Decimal(1))
    except InvalidOperation:
        return False
    rounds_to_display = _safe_quantize_equals(evidence_value, claim, displayed_step)
    cent_rounded_currency = (
        not scale and displayed_places == 2 and abs(evidence_value - claim) <= Decimal("0.01")
    )
    return rounds_to_display or cent_rounded_currency


def _variation_entity_identifiers(value: Any):
    """Find entity labels attached to live distribution summaries."""
    if isinstance(value, dict):
        dimension = value.get("dimension")
        top_entities = value.get("top_5_entities")
        if dimension is not None and isinstance(top_entities, str):
            try:
                top_entities = json.loads(top_entities)
            except json.JSONDecodeError:
                top_entities = []
        if dimension is not None and isinstance(top_entities, list):
            for entity in top_entities:
                if isinstance(entity, dict) and entity.get("entity") is not None:
                    yield str(dimension), str(entity["entity"])
        for item in value.values():
            yield from _variation_entity_identifiers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _variation_entity_identifiers(item)


def _derived_evidence_numbers(values: set[Decimal], *, percentage: bool) -> set[Decimal]:
    """Compute bounded pairwise arithmetic only from values present in verified context/evidence."""
    ordered = sorted(
        (value for value in values if value.is_finite() and abs(value) <= _MAX_DECIMAL_QUANTIZE_MAGNITUDE),
        key=lambda value: (abs(value), value),
    )
    with localcontext() as ctx:
        ctx.prec = 50
        if percentage:
            base = {value for value in ordered if Decimal(0) <= value <= Decimal(100)}
            base.update(value * Decimal(100) for value in ordered if Decimal(0) < abs(value) < Decimal(1))
            base = set(sorted(base, key=lambda value: (abs(value), value))[:160])
            derived = {Decimal(100) - value for value in base}
            for left in base:
                for right in base:
                    derived.add(left + right)
                    derived.add(left - right)
                    derived.add(abs(left - right))
                    if right:
                        try:
                            derived.add(left * Decimal(100) / right)
                        except InvalidOperation:
                            pass
            metric_base = sorted(
                {value for value in ordered if abs(value) > Decimal(0)},
                key=lambda value: (-abs(value), value),
            )[:96]
            for left in metric_base:
                for right in metric_base:
                    if left and left != right:
                        try:
                            pct_diff = (right - left) * Decimal(100) / abs(left)
                            derived.add(pct_diff)
                            derived.add(abs(pct_diff))
                        except InvalidOperation:
                            pass
            return {value for value in derived if value.is_finite() and abs(value) <= Decimal(1000)}

        if len(ordered) > 220:
            base = list(dict.fromkeys([*ordered[-150:], *ordered[:70]]))
        else:
            base = ordered
        rounded_2: set[Decimal] = set()
        for value in base:
            try:
                rounded_2.add(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            except InvalidOperation:
                pass
        derived: set[Decimal] = set()
        for left in base:
            for right in base:
                derived.add(left + right)
                derived.add(left - right)
                derived.add(abs(left - right))
                if right:
                    try:
                        derived.add(left / right)
                    except InvalidOperation:
                        pass
        for left in rounded_2:
            for right in rounded_2:
                derived.add(left + right)
                derived.add(left - right)
                derived.add(abs(left - right))
        return {value for value in derived if value.is_finite()}


_CALENDAR_MONTH_NAMES = (
    r"(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
)
_CALENDAR_DATE_PHRASE = re.compile(
    rf"(?:"
    rf"(?<!\d)(?:19|20)\d{{2}}[-/](?:0?[1-9]|1[0-2])(?:[-/](?:0?[1-9]|[12]\d|3[01]))?(?!\d)"
    rf"|(?<![A-Za-z]){_CALENDAR_MONTH_NAMES}\.?(?:,\s*|\s+|[-/])(?:19|20)\d{{2}}(?!\d)"
    rf"|(?<!\d)(?:19|20)\d{{2}}(?:\s+|[-/]){_CALENDAR_MONTH_NAMES}\.?(?![A-Za-z])"
    rf"|(?<![A-Za-z])Q[1-4]\s*[-/]?\s*(?:19|20)\d{{2}}(?!\d)"
    rf"|(?<!\d)(?:19|20)\d{{2}}\s*[-/]?\s*Q[1-4](?![A-Za-z])"
    rf")",
    re.IGNORECASE,
)
_CALENDAR_YEAR_CONTEXT = re.compile(
    r"(?:\b(?:calendar\s+year|fiscal\s+year|year|in|during|since|until|through|thru)\s+(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)
_CALENDAR_YEAR_IN_FACT_DATE = re.compile(
    rf"(?:"
    rf"(?<!\d)(?P<iso_year>(?:19|20)\d{{2}})[-/](?:0?[1-9]|1[0-2])(?:[-/](?:0?[1-9]|[12]\d|3[01]))?(?!\d)"
    rf"|(?<![A-Za-z]){_CALENDAR_MONTH_NAMES}\.?(?:,\s*|\s+|[-/])(?P<month_year>(?:19|20)\d{{2}})(?!\d)"
    rf"|(?<!\d)(?P<quarter_year>(?:19|20)\d{{2}})\s*[-/]?\s*Q[1-4](?![A-Za-z])"
    rf"|(?<![A-Za-z])Q[1-4]\s*[-/]?\s*(?P<q_year>(?:19|20)\d{{2}})(?!\d)"
    rf")",
    re.IGNORECASE,
)


def _facts_calendar_years(payload: Any, *, key_hint: str = "") -> set[int]:
    """Extract 4-digit calendar years present in evidence dates, periods, or year fields."""
    years: set[int] = set()
    if isinstance(payload, bool) or payload is None:
        return years
    if isinstance(payload, int) and not isinstance(payload, bool):
        if 1900 <= payload <= 2099 and any(
            token in key_hint.casefold() for token in ("year", "period", "date", "month", "quarter")
        ):
            years.add(payload)
        return years
    if isinstance(payload, str):
        for date_match in _CALENDAR_YEAR_IN_FACT_DATE.finditer(payload):
            raw_year = (
                date_match.group("iso_year")
                or date_match.group("month_year")
                or date_match.group("quarter_year")
                or date_match.group("q_year")
            )
            if raw_year:
                years.add(int(raw_year))
        if any(token in key_hint.casefold() for token in ("year", "period", "date")):
            for year_match in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)", payload):
                years.add(int(year_match.group(1)))
        return years
    if isinstance(payload, dict):
        for key, child in payload.items():
            if str(key) == "_verified_numeric_values":
                continue
            years.update(_facts_calendar_years(child, key_hint=str(key)))
        return years
    if isinstance(payload, (list, tuple, set)):
        for child in payload:
            years.update(_facts_calendar_years(child, key_hint=key_hint))
    return years


def _is_verified_calendar_year_claim(
    match: re.Match[str],
    source_text: str,
    observed_years: set[int],
    harvested_context_numbers: set[Decimal],
) -> bool:
    """Allow 4-digit calendar years inside explicit date/period phrases."""
    if match.group("currency") or match.group("currency_suffix") or match.group("scale") or match.group("percent"):
        return False
    raw = match.group("number")
    if not re.fullmatch(r"(?:19|20)\d{2}", raw):
        return False
    year_value = int(raw)
    num_start, num_end = match.start("number"), match.end("number")
    window_start = max(0, num_start - 36)
    window_end = min(len(source_text), num_end + 24)
    window = source_text[window_start:window_end]
    rel_start = num_start - window_start
    rel_end = num_end - window_start

    in_date_phrase = any(
        phrase.start() <= rel_start and rel_end <= phrase.end()
        for phrase in _CALENDAR_DATE_PHRASE.finditer(window)
    )
    in_year_context = any(
        phrase.start() <= rel_start and rel_end <= phrase.end()
        for phrase in _CALENDAR_YEAR_CONTEXT.finditer(window)
    )
    if not (in_date_phrase or in_year_context):
        return False
    if observed_years:
        return year_value in observed_years or Decimal(year_value) in harvested_context_numbers
    return in_date_phrase


def _mismatched_currency_markers(text: str, facts: dict[str, Any]) -> list[str]:
    """Detect any wrong currency markers (e.g., $ or USD on a BRL/INR run) anywhere in prose."""
    declared_codes, declared_symbol_pairs = _currency_metadata(facts)
    if len(declared_codes) != 1:
        return []
    active_code = next(iter(declared_codes))
    source = text or ""
    bad: list[str] = []
    if active_code != "USD":
        for match in re.finditer(r"(?<![A-Za-z])(?:US\$|\$(?!\d)|USD|US\s+dollars?)(?![A-Za-z])", source, re.IGNORECASE):
            # Ignore R$ when active currency is BRL
            if match.group(0) == "$" and match.start() > 0 and source[match.start() - 1] in {"R", "r", "C", "A"}:
                continue
            bad.append(match.group(0).strip())
    # Also check dollar prefix immediately before digits unless preceded by R in R$
    conventional_symbols = {"£": "GBP", "€": "EUR", "₹": "INR", "¥": "JPY", "R$": "BRL", "$": "USD"}
    allowed_symbols = {sym for code, sym in declared_symbol_pairs if code == active_code}
    for sym, sym_code in conventional_symbols.items():
        if sym_code == active_code or sym in allowed_symbols:
            continue
        for match in re.finditer(rf"(?<!R){re.escape(sym)}\s*\d" if sym == "$" else rf"{re.escape(sym)}\s*\d", source):
            bad.append(sym)
    return list(dict.fromkeys(bad))


def verify_numeric_claims(text: str, facts: dict[str, Any], *, allow_rounding: bool = True) -> bool:
    """Strict verification against semantic facts and API-registered prompt values.

    General callers require a semantic fact match. Ask AI may additionally pass
    a private registry harvested from its exact prompt context and SQL rows; a
    value in that registry is accepted only after currency marker validation.
    """
    scoped_facts = _scope_facts_for_verification(facts)
    if _mismatched_currency_markers(text or "", scoped_facts):
        return False
    known = list(_fact_numeric_values(scoped_facts))
    # The API supplies this private registry strictly from metrics_registry.json +
    # executed DuckDB outputs when _strict_registry_sql_lock is enabled.
    harvested_context_numbers = _harvest_all_context_numbers(
        facts.get("_verified_numeric_values", []) if isinstance(facts, dict) else []
    )
    derived_numeric_evidence = set(harvested_context_numbers)
    derived_numeric_evidence.update(value for _key, value in known)
    observed_calendar_years = _facts_calendar_years(scoped_facts)
    entity_identifiers = list(_variation_entity_identifiers(scoped_facts))
    text_lower = (text or "").lower()
    normalized_text = re.sub(r"[^a-z0-9]+", "", text_lower)

    for match in _number_claim_pattern(facts).finditer(text or ""):
        source_text = text or ""
        if _is_ordered_list_index_claim(match, source_text):
            # Markdown ordered-list ranks (for example, "1. United Kingdom")
            # are formatting markers, not claims about the dataset.
            continue
        if _is_verified_calendar_year_claim(
            match,
            source_text,
            observed_calendar_years,
            harvested_context_numbers,
        ):
            continue

        try:
            with localcontext() as ctx:
                ctx.prec = 50
                claim = Decimal(match.group("number").replace(",", ""))
                scale = (match.group("scale") or "").casefold()
                claim *= _SCALE_MULTIPLIERS.get(scale, Decimal(1))
        except InvalidOperation:
            return False
        if not claim.is_finite():
            return False

        currency_marker = match.group("currency") or match.group("currency_suffix")
        if currency_marker:
            declared_codes, declared_symbol_pairs = _currency_metadata(facts)
            marker = currency_marker.strip().upper()
            if re.fullmatch(r"[A-Z]{3}", marker):
                if not declared_codes or marker not in declared_codes:
                    return False
            elif declared_codes:
                conventional_symbols = {"£": "GBP", "€": "EUR", "₹": "INR", "¥": "JPY", "R$": "BRL", "$": "USD"}
                raw_sym = currency_marker.strip()
                allowed_by_any = any(
                    (
                        raw_sym in {symbol for code, symbol in declared_symbol_pairs if code == acode}
                        if any(code == acode for code, _ in declared_symbol_pairs)
                        else conventional_symbols.get(raw_sym) == acode
                    )
                    for acode in declared_codes
                )
                if not allowed_by_any:
                    return False

        # Digits inside an exact entity label are identifiers, not numeric claims.
        is_entity_identifier = False
        for dimension, identifier in entity_identifiers:
            if not identifier:
                continue
            dimension_key = re.sub(r"[^a-z0-9]+", "", dimension.casefold())
            if not dimension_key or dimension_key not in normalized_text:
                continue
            for label_match in re.finditer(rf"(?<![\w]){re.escape(identifier)}(?![\w])", text, re.IGNORECASE):
                if label_match.start() <= match.start("number") and match.end("number") <= label_match.end():
                    is_entity_identifier = True
                    break
            if is_entity_identifier:
                break
        if is_entity_identifier:
            continue

        # Match inside the current clause so the label for a nearby metric cannot
        # accidentally validate a different number across a comma/semicolon.
        boundaries = [
            boundary for separator in re.finditer(r"[,;!?\n]|(?<!\d)\.(?!\d)", source_text)
            for boundary in (separator.start(), separator.end())
        ]
        left_boundary = max((point for point in boundaries if point <= match.start()), default=0)
        right_boundary = min((point for point in boundaries if point >= match.end()), default=len(source_text))
        start = max(left_boundary, match.start() - 50)
        end = min(right_boundary, match.end() + 50)
        context = text_lower[start:end]

        # Try to find a semantically matching fact key
        matching_values: list[Decimal] = []
        strong_matches: list[tuple[int, int, Decimal]] = []
        generic_matches: list[Decimal] = []
        context_tokens = _semantic_tokens(context)
        context_positions = _semantic_token_positions(context)
        claim_position = match.start("number") - start
        contextual_currency_values = [
            value for key_path, value in known
            if _is_monetary_fact_key(key_path)
            and bool((_semantic_tokens(key_path) - _GENERIC_FACT_KEY_TOKENS) & context_tokens)
        ]
        for key_path, value in known:
            key_tokens = _semantic_tokens(key_path)
            specific_tokens = key_tokens - _GENERIC_FACT_KEY_TOKENS
            overlap = specific_tokens & context_tokens
            if overlap:
                distances = [
                    abs(position - claim_position)
                    for token, position in context_positions
                    if token in overlap
                ]
                strong_matches.append((len(overlap), min(distances, default=len(context)), value))
            elif key_tokens & _GENERIC_FACT_KEY_TOKENS & context_tokens:
                generic_matches.append(value)
        semantic_context = bool(strong_matches or generic_matches)
        if strong_matches:
            best_score = max((-distance, overlap_count) for overlap_count, distance, _value in strong_matches)
            matching_values = [
                value for overlap_count, distance, value in strong_matches
                if (-distance, overlap_count) == best_score
            ]
        else:
            matching_values = generic_matches

        if not matching_values:
            # List continuations can omit the label beside later values (for
            # example, "highest entities: A (60), B (50)"). In that case only,
            # consult the wider local context and keep the nearest semantic match.
            wide_start = max(0, match.start() - 50)
            wide_end = min(len(source_text), match.end() + 50)
            wide_context = text_lower[wide_start:wide_end]
            wide_tokens = _semantic_tokens(wide_context)
            wide_positions = _semantic_token_positions(wide_context)
            wide_claim_position = match.start("number") - wide_start
            wide_matches: list[tuple[int, int, Decimal]] = []
            wide_generic: list[Decimal] = []
            for key_path, value in known:
                key_tokens = _semantic_tokens(key_path)
                specific_tokens = key_tokens - _GENERIC_FACT_KEY_TOKENS
                overlap = specific_tokens & wide_tokens
                if overlap:
                    distances = [
                        abs(position - wide_claim_position)
                        for token, position in wide_positions
                        if token in overlap
                    ]
                    wide_matches.append((len(overlap), min(distances, default=len(wide_context)), value))
                elif key_tokens & _GENERIC_FACT_KEY_TOKENS & wide_tokens:
                    wide_generic.append(value)
            if wide_matches:
                best_score = max((-distance, overlap_count) for overlap_count, distance, _value in wide_matches)
                matching_values = [
                    value for overlap_count, distance, value in wide_matches
                    if (-distance, overlap_count) == best_score
                ]
            else:
                matching_values = wide_generic
            semantic_context = semantic_context or bool(matching_values)

        # Currency claims must match a monetary fact, never a nearby count that happens
        # to share the same sentence. Keep a semantic money match narrow; when the text
        # omits a metric label, allow only one unambiguous monetary value from evidence.
        if match.group("currency") or match.group("currency_suffix"):
            semantic_money_values = [
                value for key_path, value in known
                if value in matching_values and _is_monetary_fact_key(key_path)
            ]
            matching_values = semantic_money_values
            monetary_values = [
                value for key_path, value in known
                if _is_monetary_fact_key(key_path)
            ]
            if not monetary_values:
                # Keep compatibility with compact evidence that names its sole
                # monetary aggregate simply `total` (and has no other total fields).
                monetary_values = [
                    value for key_path, value in known
                    if re.sub(r"\[\d+\]", "", key_path.rsplit(".", 1)[-1]).casefold() in {"total", "sum"}
                ]
            if not matching_values and (semantic_context or bool(match.group("scale"))) and len(set(monetary_values)) == 1:
                matching_values.extend(monetary_values)

            # A sentence can mention several verified monetary metrics, causing
            # nearest-label matching to select a different one in the same clause.
            # Also check contextually related monetary facts and every live SQL
            # result row, but still require an exact/rounded evidence value.
            currency_evidence_values = list(contextual_currency_values)
            currency_evidence_values.extend(_live_query_currency_values(facts))
            if any(
                _currency_claim_matches_evidence(value, claim, match, allow_rounding=allow_rounding)
                for value in currency_evidence_values
            ) or any(
                _currency_claim_matches_evidence(value, claim, match, allow_rounding=allow_rounding)
                for value in harvested_context_numbers
            ):
                continue

        # Guard SLA / delivery / review-score numbers strictly against semantically matching
        # delivery/SLA/review fact keys and live SQL rows so coincidental unrelated numbers cannot pass.
        is_sla_or_review_claim = bool(
            re.search(r"\b(?:late\s+deliver\w*|delivery\s+sla|sla\s+breach\w*|on[- ]?time\s+(?:deliver\w*|review\w*|order\w*|stars?)|late\s+review\w*|review\s+score\w*|stars?|delay(?:ed)?\s+rate)\b", context)
        )
        sla_review_candidates = list(matching_values)
        sla_review_candidates.extend(
            val for key_path, val in known
            if (
                bool(_semantic_tokens(key_path) & {"sla", "late", "delay", "delayed", "review", "reviews", "ontime"})
                or "on_time" in key_path.casefold()
            )
        )
        for item in (facts.get("evidence", []) if isinstance(facts, dict) and isinstance(facts.get("evidence"), list) else []):
            if isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result":
                for _, lv in _fact_numeric_values(item.get("facts") or {}):
                    sla_review_candidates.append(lv)
        if is_sla_or_review_claim and sla_review_candidates:
            sla_review_ok = False
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    displayed_places = len((match.group("number").split(".", 1) + [""])[1])
                    displayed_step = Decimal(10) ** -displayed_places
                    sla_review_ok = any(
                        claim == val
                        or (match.group("percent") and val.is_finite() and abs(val) <= _MAX_DECIMAL_QUANTIZE_MAGNITUDE and claim / Decimal(100) == val)
                        or (allow_rounding and displayed_step > Decimal(0) and (
                            _safe_quantize_equals(val, claim, displayed_step)
                            or (match.group("percent") and _safe_quantize_equals(val * Decimal(100), claim, displayed_step))
                        ))
                        for val in sla_review_candidates
                    )
            except InvalidOperation:
                sla_review_ok = False
            if not sla_review_ok:
                return False
            continue

        # Ask AI's active prompt contains verified aggregates and live SQL cells
        # whose labels can differ from the phrasing in a valid answer. Accept an
        # exact number from that complete harvested context before requiring a
        # semantic-key match; currency-code validation above still applies.
        if claim in harvested_context_numbers:
            continue
        if any(claim == value for value in matching_values):
            continue
        if abs(claim) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE:
            return False
        if allow_rounding:
            displayed_places = len((match.group("number").split(".", 1) + [""])[1])
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    displayed_step = Decimal(10) ** -displayed_places
                    displayed_step *= _SCALE_MULTIPLIERS.get(scale, Decimal(1))
            except InvalidOperation:
                return False
            if displayed_step > Decimal(0) and any(
                _safe_quantize_equals(value, claim, displayed_step)
                for value in harvested_context_numbers
            ):
                continue

        derived_numbers = _derived_evidence_numbers(
            derived_numeric_evidence,
            percentage=bool(match.group("percent")),
        )
        tolerance = Decimal("0.05") if match.group("percent") else Decimal("0")
        try:
            with localcontext() as ctx:
                ctx.prec = 50
                if any(
                    candidate.is_finite()
                    and abs(candidate) <= _MAX_DECIMAL_QUANTIZE_MAGNITUDE
                    and abs(candidate - claim) <= tolerance
                    for candidate in derived_numbers
                ):
                    continue
        except InvalidOperation:
            return False
        if allow_rounding and not match.group("percent"):
            displayed_places = len((match.group("number").split(".", 1) + [""])[1])
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    displayed_step = Decimal(10) ** -displayed_places
                    displayed_step *= _SCALE_MULTIPLIERS.get(scale, Decimal(1))
            except InvalidOperation:
                return False
            if displayed_step > Decimal(0) and any(
                _safe_quantize_equals(candidate, claim, displayed_step)
                for candidate in derived_numbers
            ):
                continue

        # If we have semantic matches, verify against those specific values
        if matching_values:
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    if match.group("percent") and any(
                        value.is_finite() and abs(value) <= _MAX_DECIMAL_QUANTIZE_MAGNITUDE and claim / Decimal(100) == value
                        for value in matching_values
                    ):
                        continue
            except InvalidOperation:
                return False
            if allow_rounding:
                # Permit only ordinary display rounding. The old blanket 2% band
                # allowed a nearby but materially different metric (for example,
                # 101 against evidence of 100) to pass as verified.
                displayed_places = len((match.group("number").split(".", 1) + [""])[1])
                try:
                    with localcontext() as ctx:
                        ctx.prec = 50
                        displayed_step = Decimal(10) ** -displayed_places
                        displayed_step *= _SCALE_MULTIPLIERS.get(scale, Decimal(1))
                except InvalidOperation:
                    return False
                if displayed_step <= Decimal(0):
                    return False
                matched = False
                for value in matching_values:
                    if not value.is_finite() or abs(value) > _MAX_DECIMAL_QUANTIZE_MAGNITUDE:
                        continue
                    try:
                        with localcontext() as ctx:
                            ctx.prec = 50
                            candidates = [(claim, displayed_step)]
                            if match.group("percent"):
                                candidates.append((claim / Decimal(100), displayed_step / Decimal(100)))
                    except InvalidOperation:
                        return False
                    rounds_to_display = any(
                        _safe_quantize_equals(value, candidate, step)
                        for candidate, step in candidates
                    )
                    # Currency values rendered to cents can differ by one cent
                    # after upstream aggregation/display rounding.
                    try:
                        with localcontext() as ctx:
                            ctx.prec = 50
                            cent_rounded_currency = (
                                bool(currency_marker)
                                and not scale
                                and displayed_places == 2
                                and abs(value - claim) <= Decimal("0.01")
                            )
                    except InvalidOperation:
                        cent_rounded_currency = False
                    if rounds_to_display or cent_rounded_currency:
                        matched = True
                        break
                if matched:
                    continue
            return False

        # No semantic match found - the number is not grounded in the facts with the right context
        return False
    return True


def verify_llm_response(text: str, facts: dict[str, Any], *, allow_rounding: bool = True) -> bool:
    """Compatibility name for strict numeric verification of an LLM response."""
    return verify_numeric_claims(text, facts, allow_rounding=allow_rounding)


_CARDINALITY_CONTEXT_TERMS = {
    "top", "bottom", "first", "last", "rank", "row", "result", "item", "entry", "country",
    "category", "group", "segment", "record", "entity", "product", "customer", "market",
    "state", "city", "count", "total", "list", "return", "show",
}


def _question_cardinality_values(question: str) -> set[int]:
    patterns = (
        r"\b(?:top|bottom|first|last|limit(?:ed)?(?:\s+to)?|exactly|up\s+to|at\s+most|show|list|return(?:ed)?|give\s+me)\s+(\d{1,18})\b",
        r"\b(\d{1,18})\s+(?:rows?|results?|items?|entries|countries|categories|groups|segments|records|entities|products|customers|markets|states|cities)\b",
    )
    values = {
        int(found)
        for pattern in patterns
        for found in re.findall(pattern, question or "", re.IGNORECASE)
    }
    return {value for value in values if value > 0}


def _returned_evidence_row_counts(facts: Any) -> set[int]:
    counts: set[int] = set()
    if not isinstance(facts, dict):
        return counts
    direct_rows = facts.get("rows")
    if isinstance(direct_rows, list):
        counts.add(len(direct_rows))
    query_result = facts.get("query_result")
    if isinstance(query_result, dict) and isinstance(query_result.get("rows"), list):
        counts.add(len(query_result["rows"]))
    evidence_items = facts.get("evidence") if isinstance(facts.get("evidence"), list) else []
    for item in evidence_items:
        if not isinstance(item, dict) or item.get("label") != "Live DuckDB analytical query result":
            continue
        result_facts = item.get("facts")
        if isinstance(result_facts, dict) and isinstance(result_facts.get("rows"), list):
            counts.add(len(result_facts["rows"]))
    return {count for count in counts if count > 0}


def _is_verified_small_cardinality_claim(
    target: re.Match[str],
    text: str,
    facts: dict[str, Any],
    question: str,
) -> bool:
    """Accept a small integer only when it is an explicit requested/table cardinality."""
    if target.group("currency") or target.group("currency_suffix") or target.group("scale") or target.group("percent"):
        return False
    raw = target.group("number")
    if not raw.isdigit():
        return False
    value = int(raw)
    if value < 1:
        return False

    requested = value in _question_cardinality_values(question)
    returned_counts = _returned_evidence_row_counts(facts)
    returned = any(value <= count for count in returned_counts)
    if not requested and not returned:
        return False

    window = text[max(0, target.start() - 48): min(len(text), target.end() + 48)]
    answer_terms = _semantic_tokens(window) & _CARDINALITY_CONTEXT_TERMS
    question_terms = _semantic_tokens(question or "") & _CARDINALITY_CONTEXT_TERMS
    return bool(answer_terms and (not requested or question_terms))


_ISO_YEAR_MONTH_DATE = re.compile(
    r"(?<!\d)\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?!\d)"
)


def _is_question_or_calendar_date_token(
    target: re.Match[str],
    text: str,
    question: str,
    pattern: re.Pattern[str],
) -> bool:
    """Ignore question-supplied numbers and date components, not numeric claims."""
    if target.group("currency") or target.group("currency_suffix") or target.group("scale") or target.group("percent"):
        return False

    for date_match in _ISO_YEAR_MONTH_DATE.finditer(text):
        if date_match.start() <= target.start("number") and target.end("number") <= date_match.end():
            return True

    try:
        target_value = Decimal(target.group("number").replace(",", ""))
    except InvalidOperation:
        return False
    for question_match in pattern.finditer(question or ""):
        if (
            question_match.group("currency")
            or question_match.group("currency_suffix")
            or question_match.group("scale")
            or question_match.group("percent")
        ):
            continue
        try:
            question_value = Decimal(question_match.group("number").replace(",", ""))
        except InvalidOperation:
            continue
        if target_value == question_value:
            return True

    raw = target.group("number")
    return bool(re.fullmatch(r"(?:0[1-9]|[12]\d|3[01])", raw) and int(raw) <= 31)


def unverified_numeric_claims(
    text: str,
    facts: dict[str, Any],
    *,
    allow_rounding: bool = True,
    question: str = "",
) -> list[str]:
    """Return the individual numeric tokens that fail the same strict verifier."""
    scoped_facts = _scope_facts_for_verification(facts)
    source = text or ""
    pattern = _number_claim_pattern(scoped_facts)
    matches = list(pattern.finditer(source))
    rejected: list[str] = list(_mismatched_currency_markers(source, scoped_facts))
    for target in matches:
        if _is_question_or_calendar_date_token(target, source, question, pattern):
            continue
        if _is_verified_small_cardinality_claim(target, source, scoped_facts, question):
            continue
        probe = pattern.sub(
            lambda item: item.group(0) if item.start() == target.start() else " " * (item.end() - item.start()),
            source,
        )
        if not verify_numeric_claims(probe, scoped_facts, allow_rounding=allow_rounding):
            rejected.append(target.group(0).strip())
    return list(dict.fromkeys(rejected))


_PROMPT_FACT_PRIORITY_TERMS = (
    "kpi", "total", "revenue", "sales", "profit", "metric", "top", "segment", "anomal", "outlier",
    "evidence", "identif", "variance", "period", "trend", "proof", "statistic", "risk", "impact",
    "cohort", "retention", "quality", "count", "share", "rate", "percent", "percentage", "pct",
    "value", "diagnostic", "verification",
    "primary", "conversion", "loss", "finding", "reportable",
)


def estimate_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    """Conservatively estimate tokens for the pipeline's two prompt messages."""
    prompt_text = system_prompt + user_prompt
    input_bytes = len(prompt_text.encode("utf-8"))
    byte_estimate = (input_bytes + _PIPELINE_TOKEN_CHAR_BYTES - 1) // _PIPELINE_TOKEN_CHAR_BYTES
    # JSON punctuation and short field names tokenize more densely than prose.
    # The half-character estimate keeps the deterministic bound conservative
    # without requiring a provider-specific tokenizer at runtime.
    character_estimate = (len(prompt_text) + 1) // 2
    return max(byte_estimate, character_estimate) + _PIPELINE_MESSAGE_OVERHEAD_TOKENS


def _prompt_key_priority(key: Any) -> int:
    normalized = re.sub(r"[^a-z0-9]+", "", str(key).casefold())
    return sum(term in normalized for term in _PROMPT_FACT_PRIORITY_TERMS)


def _compact_prompt_value(
    value: Any,
    *,
    max_dict_items: int,
    max_list_items: int,
    max_string_chars: int,
    depth: int = 0,
) -> Any:
    """Bound arbitrary run facts while prioritizing KPIs, segments, anomalies, and proof IDs."""
    if depth >= 8:
        return "[nested evidence omitted]" if isinstance(value, (dict, list, tuple)) else value
    if isinstance(value, dict):
        items = list(enumerate(value.items()))
        items.sort(key=lambda entry: (-_prompt_key_priority(entry[1][0]), entry[0]))
        selected = [item for _index, item in items[:max_dict_items]]
        compacted = {
            str(key)[:128]: _compact_prompt_value(
                item,
                max_dict_items=max_dict_items,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
                depth=depth + 1,
            )
            for key, item in selected
        }
        if len(items) > len(selected):
            compacted["additional_facts_omitted"] = True
        return compacted
    if isinstance(value, (list, tuple)):
        return [
            _compact_prompt_value(
                item,
                max_dict_items=max_dict_items,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
                depth=depth + 1,
            )
            for item in value[:max_list_items]
        ]
    if isinstance(value, str) and len(value) > max_string_chars:
        return value[:max_string_chars] + "…"
    if isinstance(value, float) and not math.isfinite(value):
        # json.dumps(..., allow_nan=False) correctly refuses these values. A
        # missing/invalid statistic is represented as null in the prompt.
        return None
    if isinstance(value, Decimal):
        return str(value) if value.is_finite() else None
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 4096:
        # Extremely large integers can exceed Python's JSON integer conversion
        # limit. Keep their exact representation as text instead.
        return str(value)
    return value


_PROMPT_METRIC_PRIORITY_TERMS = ("kpi", "percent", "percentage", "pct", "share", "rate")
_PROMPT_NUMERIC_TEXT = re.compile(
    r"\s*(?:[A-Z]{3}\s*)?(?:[$£€₹¥]|R\$)?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:%|percent|pct)?\s*(?:[A-Z]{3})?\s*",
    re.IGNORECASE,
)


def _verified_priority_prompt_metrics(value: Any) -> list[dict[str, Any]]:
    """Extract a bounded deterministic registry of KPI and share/percentage metrics."""
    metrics: list[dict[str, Any]] = []
    max_metrics = 128

    def priority_name(raw: Any) -> bool:
        if str(raw).strip().casefold() in {"%", "percent", "percentage", "pct", "percentage points"}:
            return True
        normalized = re.sub(r"[^a-z0-9]+", "", str(raw).casefold())
        return any(term in normalized for term in _PROMPT_METRIC_PRIORITY_TERMS)

    def visit(node: Any, path: str, inherited_priority: bool = False, sibling_priority: bool = False) -> None:
        if len(metrics) >= max_metrics:
            return
        if isinstance(node, dict):
            local_priority = inherited_priority or sibling_priority or any(
                priority_name(node.get(key, "")) for key in ("name", "label", "metric", "measure", "field", "unit")
            )
            for key, child in node.items():
                if len(metrics) >= max_metrics:
                    break
                child_path = f"{path}.{key}" if path else str(key)
                visit(child, child_path, local_priority or priority_name(key))
            return
        if isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                if len(metrics) >= max_metrics:
                    break
                child_path = f"{path}[{index}]" if path else f"[{index}]"
                visit(child, child_path, inherited_priority)
            return
        is_numeric = isinstance(node, (int, float, Decimal)) and not isinstance(node, bool)
        is_formatted_number = isinstance(node, str) and bool(_PROMPT_NUMERIC_TEXT.fullmatch(node))
        if isinstance(node, float) and not math.isfinite(node):
            is_numeric = False
        if isinstance(node, Decimal) and not node.is_finite():
            is_numeric = False
        if (inherited_priority or priority_name(path)) and (is_numeric or is_formatted_number):
            metric_value = str(node) if isinstance(node, Decimal) else node
            metrics.append({"path": path[:96], "value": metric_value})

    visit(value, "")
    # A JSON object cannot carry duplicate keys usefully; make duplicate paths deterministic.
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for item in metrics:
        unique[(item["path"], repr(item["value"]))] = item
    return list(unique.values())


def _pipeline_currency_instruction(facts: dict[str, Any]) -> str:
    """Use a declared run currency when available; otherwise require neutral amounts."""
    from .currency import CODE_SYMBOLS, KNOWN_CODES

    configured = os.getenv("DATAPILOT_CURRENCY", "").strip().upper()
    fact_codes, _symbol_pairs = _currency_metadata(facts)
    if configured in KNOWN_CODES:
        code = configured
    elif len(fact_codes) == 1:
        code = next(iter(fact_codes))
    else:
        return "RUN CURRENCY: not identified. Use currency-neutral amounts; do not add a currency symbol or code."
    symbol = CODE_SYMBOLS.get(code, code)
    if code == "USD":
        return f"RUN CURRENCY: {code} ({symbol}). Use {symbol} for monetary claims."
    return f"RUN CURRENCY: {code} ({symbol}). Use {symbol} for monetary claims; NEVER use $ unless the run currency is USD."


def _sanitize_mismatched_pipeline_currency_symbols(text: str, facts: dict[str, Any]) -> str:
    """Correct a mismatched dollar sign only when the same amount verifies in run currency."""
    from .currency import CODE_SYMBOLS

    instruction = _pipeline_currency_instruction(facts)
    code_match = re.search(r"RUN CURRENCY: ([A-Z]{3}) \((.*?)\)", instruction)
    if not code_match or code_match.group(1) == "USD":
        return text
    run_symbol = CODE_SYMBOLS.get(code_match.group(1), code_match.group(1))
    source = text or ""
    pattern = _number_claim_pattern(facts)
    matches = [match for match in pattern.finditer(source) if match.group("currency") == "$" and match.start("currency") >= 0]
    replacements: list[tuple[int, int, str]] = []
    for target in matches:
        replacement = run_symbol + source[target.end("currency"):target.end()]
        candidate = source[:target.start()] + replacement + source[target.end():]
        candidate_matches = list(pattern.finditer(candidate))
        # Test this claim in its original metric context without unrelated claims
        # interfering with the fail-closed verifier.
        probe = pattern.sub(
            lambda item: item.group(0) if item.start() == target.start() else " " * (item.end() - item.start()),
            candidate,
        )
        if candidate_matches and verify_numeric_claims(probe, facts):
            replacements.append((target.start(), target.end(), replacement))
    for start, end, replacement in reversed(replacements):
        source = source[:start] + replacement + source[end:]
    return source


def _pipeline_numeric_verification_facts(facts: dict[str, Any], user_prompt: str) -> dict[str, Any]:
    """Register the exact prompt facts and source analytics for narrative verification."""
    prompt_facts: Any = {}
    business_context: str = ""
    context_marker = "BUSINESS CONTEXT (framing only; not evidence):\n"
    if context_marker in user_prompt:
        business_context = user_prompt.split(context_marker, 1)[1].split(
            "\n\nConstruct up to", 1,
        )[0]
    marker = "FACTS JSON:\n"
    if marker in user_prompt:
        try:
            prompt_facts = json.loads(user_prompt.rsplit(marker, 1)[1])
        except (TypeError, ValueError, json.JSONDecodeError):
            # Source facts remain available if a future prompt layout changes;
            # an unparseable prompt fragment is never treated as evidence.
            prompt_facts = {}
    numeric_values = _harvest_all_context_numbers({
        "source_facts": facts,
        "prompt_facts": prompt_facts,
        # The bounded business context is sent verbatim to the model too.
        # Register its thresholds/targets so legitimate references verify.
        "business_context": business_context,
    })
    verified = dict(facts)
    verified["_verified_numeric_values"] = [
        format(value, "f") for value in sorted(numeric_values)
    ]
    return verified


def build_strategic_prompts(facts: dict[str, Any], business_context: str = "") -> tuple[str, str]:
    system_prompt = _pipeline_currency_instruction(facts) + "\n\n" + ANALYSIS_DOCUMENTATION_RULE
    priority_metrics = _verified_priority_prompt_metrics(facts)
    user_prefix = (
        "Construct up to 5 grounded strategic insights based strictly on the JSON facts below. "
        "Preserve verified KPI totals, leading segments, anomalies, and evidence IDs when present. "
        "Do not invent metrics, impacts, statistical proofs, confidence scores, or generic advice.\n\n"
    )
    configs = (
        (128, 24, 900, 1200),
        (80, 18, 600, 800),
        (48, 14, 360, 500),
        (32, 10, 220, 300),
        (20, 8, 140, 180),
        (12, 5, 96, 96),
        (8, 3, 64, 64),
        (4, 2, 40, 0),
        (2, 1, 24, 0),
    )
    input_budget = min(
        PIPELINE_MAX_INPUT_TOKENS,
        PIPELINE_MAX_TOTAL_TOKENS - PIPELINE_MAX_OUTPUT_TOKENS,
        6500 - PIPELINE_MAX_OUTPUT_TOKENS,
    )
    for dict_limit, list_limit, string_limit, context_limit in configs:
        compact_facts = _compact_prompt_value(
            facts,
            max_dict_items=dict_limit,
            max_list_items=list_limit,
            max_string_chars=string_limit,
        )
        compact_facts["verified_priority_metrics"] = priority_metrics
        bounded_context = (business_context or "")[:context_limit]
        context_section = (
            "BUSINESS CONTEXT (framing only; not evidence):\n" + bounded_context + "\n\n"
            if bounded_context else ""
        )
        user_prompt = (
            context_section + user_prefix + "FACTS JSON:\n"
            + json.dumps(compact_facts, ensure_ascii=False, default=str, allow_nan=False)
        )
        if estimate_prompt_tokens(system_prompt, user_prompt) <= input_budget:
            return system_prompt, user_prompt

    # Keep the prompt useful when the normal compact facts still do not fit:
    # start with the bounded verified metric registry and reduce its duplicate
    # entries deterministically until it fits the provider input budget.
    if priority_metrics:
        # The registry duplicates metrics already present in the compact facts.
        # Reduce it deterministically until the protected metrics fit. This is
        # preferable to aborting the entire narrative on a wide/large schema.
        keep_count = len(priority_metrics)
        while keep_count:
            registry = priority_metrics[:keep_count]
            user_prompt = user_prefix + "FACTS JSON:\n" + json.dumps(
                {"verified_priority_metrics": registry},
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )
            if estimate_prompt_tokens(system_prompt, user_prompt) <= input_budget:
                return system_prompt, user_prompt
            keep_count //= 2

    # Never collapse non-empty metrics to `{}` while headline KPIs or counts exist.
    headline_facts = {
        k: v
        for k, v in (
            ("primary_revenue", facts.get("primary_revenue")),
            ("rows_analysed", facts.get("rows_analysed", facts.get("rows_analyzed"))),
            ("kpis", list((facts.get("kpis") or [])[:3]) if isinstance(facts.get("kpis"), list) else facts.get("kpis")),
        )
        if v not in (None, [], {})
    }
    if headline_facts:
        minimal_json = json.dumps(
            _compact_prompt_value(headline_facts, max_dict_items=6, max_list_items=3, max_string_chars=80),
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
        candidate_prompt = user_prefix + "FACTS JSON:\n" + minimal_json
        if estimate_prompt_tokens(system_prompt, candidate_prompt) <= input_budget:
            return system_prompt, candidate_prompt
        tiny_prompt = "FACTS JSON:\n" + json.dumps(
            {k: headline_facts[k] for k in list(headline_facts)[:1]},
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
        if estimate_prompt_tokens(system_prompt, tiny_prompt) <= input_budget:
            return system_prompt, tiny_prompt

    user_prompt = user_prefix + "FACTS JSON:\n{}"
    if estimate_prompt_tokens(system_prompt, user_prompt) > input_budget:
        user_prompt = "FACTS JSON:\n{}"
    return system_prompt, user_prompt


def _parse_strategic_response(text: str) -> StrategicInsightPayload:
    candidate = _strip_json_fences_and_trailing(str(text or "").strip())
    decoded = json.loads(candidate)

    # Standardize map from old field names if present
    if isinstance(decoded, dict) and "insights" in decoded:
        normalized_list = []
        for item in decoded["insights"]:
            if "finding" in item and "observation" not in item:
                item["observation"] = item.pop("finding")
            if "estimated_financial_impact" in item and "financial_impact" not in item:
                imp = item.pop("estimated_financial_impact")
                if isinstance(imp, dict):
                    item["financial_impact"] = f"{imp.get('amount', 0)} {imp.get('unit', '')}. {imp.get('calculation', '')}"
                else:
                    item["financial_impact"] = str(imp)
            if "prescriptive_action" in item and "actionable_recommendation" not in item:
                item["actionable_recommendation"] = item.pop("prescriptive_action")
            if "statistical_proof" not in item:
                item["statistical_proof"] = "Deterministic descriptive metric from SQL query execution."
            if isinstance(item.get("data_caveats"), str):
                caveat_txt = item["data_caveats"].strip()
                item["data_caveats"] = [caveat_txt] if caveat_txt else []
            elif item.get("data_caveats") is None:
                item["data_caveats"] = []
            normalized_list.append(item)
        decoded["insights"] = normalized_list

    payload = StrategicInsightPayload.model_validate(decoded)

    banned_words = ["optimize marketing", "adopt dynamic pricing", "improve customer experience", "synergy", "streamline operations"]
    for insight in payload.insights:
        narrative = f"{insight.executive_headline} {insight.observation} {insight.actionable_recommendation}".casefold()
        if any(banned in narrative for banned in banned_words):
            raise ValueError(f"Generic MBA jargon rejected: found in insight.")
        if "confidence" in narrative and "%" in narrative:
            # Rejection of fake confidence scores like "85% confidence"
            if re.search(r"\b\d{1,2}%\s*confidence\b", narrative):
                raise ValueError("Fake confidence score detected and rejected.")
    return payload


def summarize_facts(
    facts: dict[str, Any],
    settings: Settings,
    fallback: list[dict[str, Any]],
    business_context: str = "",
) -> LLMResponse:
    provider_name = settings.llm_provider
    try:
        system_prompt, user_prompt = build_strategic_prompts(facts, business_context)
        verification_facts = _pipeline_numeric_verification_facts(facts, user_prompt)
    except Exception as exc:
        logger.warning("Pipeline prompt could not preserve verified metrics: %s", type(exc).__name__)
        return _fallback_response(fallback, "rules", type(exc).__name__)

    try:
        from .llm_router import (
            PROVIDER_HEALTH_REGISTRY,
            _provider_attempt_sequence,
            cool_provider_candidate,
            probe_ollama_health,
            provider_model_candidates,
            provider_model_cooling,
        )
        try:
            candidates = provider_model_candidates(settings, discover_nvidia=False)
        except TypeError:
            candidates = provider_model_candidates(settings)
        # Preserve explicitly configured local/custom OpenAI-compatible
        # endpoints; the automatic pools cover the named hosted providers.
        if provider_name not in {"disabled", "groq", "gemini", "openai", "anthropic", "openrouter", "nvidia", "cloudflare", "freellmapi"}:
            candidates = []
        elif len(candidates) > 1:
            seq = _provider_attempt_sequence(
                settings,
                candidates,
                include_ollama=False,
                ask_ai=False,
                task="synthesis",
            )
            reordered = [item for item in seq if not isinstance(item, str)]
            if reordered:
                candidates = reordered
    except Exception:
        PROVIDER_HEALTH_REGISTRY = None  # type: ignore[assignment]
        cool_provider_candidate = None  # type: ignore[assignment]
        probe_ollama_health = None  # type: ignore[assignment]
        provider_model_cooling = None  # type: ignore[assignment]
        candidates = []

    if provider_name == "ollama" and probe_ollama_health is not None:
        if not probe_ollama_health(settings):
            return _fallback_response(fallback, "rules", "ollama_unreachable")

    def _validate_insight_response(raw_text: str, prov: str, model_used: str, t_started: float) -> LLMResponse | None:
        if not raw_text or len(raw_text) > 25000:
            return None
        sanitized = _sanitize_mismatched_pipeline_currency_symbols(raw_text, facts)
        rejected_tokens = unverified_numeric_claims(sanitized, verification_facts)
        if rejected_tokens:
            logger.debug(
                "Numeric claim validation failed for %s:%s; rejected token(s): %s",
                prov,
                model_used,
                ", ".join(repr(token[:40]) for token in rejected_tokens[:8]),
            )
            return None
        validated = _parse_strategic_response(sanitized)
        structured = [item.model_dump(mode="json") for item in validated.insights]
        if PROVIDER_HEALTH_REGISTRY is not None:
            PROVIDER_HEALTH_REGISTRY.record_success(prov, (time.monotonic() - t_started) * 1000.0)
        logger.info("Pipeline LLM provider selected: %s:%s", prov, model_used)
        return LLMResponse(
            text=json.dumps({"insights": structured}, ensure_ascii=False),
            provider=prov,
            status="ok",
            structured_insights=structured,
        )

    if candidates:
        errors: list[str] = []
        if _provider is not _ORIGINAL_LLM_PROVIDER or _generate is not _ORIGINAL_LLM_GENERATE:
            for candidate in candidates:
                if provider_model_cooling is not None and provider_model_cooling(candidate):
                    continue
                t_call = time.monotonic()
                try:
                    candidate_settings = _settings_for_candidate(settings, candidate)
                    client = _provider(candidate_settings)
                    raw_text = _strip_think_blocks(_generate(client, system_prompt, user_prompt, candidate.model))
                    verified = _validate_insight_response(raw_text, candidate.provider, candidate.model, t_call)
                    if verified is not None:
                        return verified
                    errors.append("numeric_or_schema_rejected")
                except Exception as exc:
                    if cool_provider_candidate is not None:
                        try:
                            cool_provider_candidate(candidate, exc, settings)
                        except Exception:
                            pass
                    errors.append(type(exc).__name__)
        else:
            budget_seconds = max(3.0, float(os.getenv("DATAPILOT_PIPELINE_LLM_BUDGET_SECONDS", "7") or 7))
            try:
                from .llm_router import complete_prompt_task_sync

                t_call = time.monotonic()
                routed = complete_prompt_task_sync(
                    system_prompt,
                    user_prompt,
                    settings,
                    task="synthesis",
                    json_mode=True,
                    max_tokens=1100,
                    timeout_seconds=min(5.0, budget_seconds),
                    total_budget_seconds=budget_seconds,
                    allow_ollama=False,
                    hedge_delay=0.35,
                )
                raw_text = _strip_think_blocks(str(routed.get("text") or ""))
                verified = _validate_insight_response(
                    raw_text,
                    str(routed.get("provider") or ""),
                    str(routed.get("model") or ""),
                    t_call,
                )
                if verified is not None:
                    return verified
                errors.append("numeric_or_schema_rejected")
            except Exception as exc:
                errors.append(type(exc).__name__)

        logger.info(
            "All configured pipeline LLM provider candidates failed or were cooling down; using deterministic insights."
        )
        return _fallback_response(fallback, "rules", errors[-1] if errors else "providers_unavailable")

    if provider_name == "disabled":
        return _fallback_response(fallback, "rules", "disabled")

    model = (
        settings.ollama_chat_model.strip() or "qwen2.5:3b"
        if provider_name == "ollama"
        else settings.llm_model.strip()
    )
    if not model:
        return _fallback_response(fallback, provider_name, "model_not_configured")

    try:
        client = _provider(settings)
    except Exception as exc:
        return _fallback_response(fallback, provider_name, type(exc).__name__)
    try:
        raw_text = _strip_think_blocks(_generate(client, system_prompt, user_prompt, model))
        if not raw_text or len(raw_text) > 25000:
            raise ValueError("Invalid raw text length")

        raw_text = _sanitize_mismatched_pipeline_currency_symbols(raw_text, facts)
        rejected_tokens = unverified_numeric_claims(raw_text, verification_facts)
        if rejected_tokens:
            logger.warning(
                "Numeric claim validation failed for LLM response; rejected token(s): %s",
                ", ".join(repr(token[:40]) for token in rejected_tokens[:8]),
            )
            return _fallback_response(fallback, "rules", "numeric_claim_unverified")

        validated = _parse_strategic_response(raw_text)
        structured = [item.model_dump(mode="json") for item in validated.insights]
        logger.info("Pipeline LLM provider selected: %s:%s", client.name, model)
        return LLMResponse(
            text=json.dumps({"insights": structured}, ensure_ascii=False),
            provider=client.name,
            status="ok",
            structured_insights=structured,
        )
    except Exception as exc:
        logger.warning(f"LLM processing failed: {exc}. Falling back to deterministic pipeline.")
        return _fallback_response(fallback, "rules", type(exc).__name__)


def _generate(client: Provider, system_prompt: str, user_prompt: str, model: str) -> str:
    """Generate text using the provider client. Exposed for test mocking."""
    return client.generate(system_prompt, user_prompt, model)


_ORIGINAL_LLM_GENERATE = _generate


def _generate_ask_answer(client: Provider, system_prompt: str, user_prompt: str, model: str) -> str:
    """Use the interactive-answer token cap without changing pipeline narrative limits."""
    if isinstance(client, OpenAICompatibleProvider):
        return client.generate(
            system_prompt,
            user_prompt,
            model,
            max_output_tokens=800,
        )
    return _generate(client, system_prompt, user_prompt, model)


def _fallback_response(fallback: list[dict[str, Any]] | str, provider: str, error_code: str | None) -> LLMResponse:
    # Ensure fallback insights match GroundedInsight schema
    valid_insights = []
    original_fallback_text = fallback if isinstance(fallback, str) else None

    # Handle string fallback (legacy compatibility)
    if isinstance(fallback, str):
        fallback = [{
            "executive_headline": "Fallback insight",
            "observation": fallback,
            "financial_impact": "N/A - see fallback text",
            "actionable_recommendation": "Review data manually",
            "statistical_proof": "Deterministic fallback",
            "data_caveats": ["Fallback mode - no LLM insights available"]
        }]

    for item in fallback:
        try:
            norm = dict(item)
            if "observation" not in norm and "finding" in norm:
                norm["observation"] = norm["finding"]
            if "financial_impact" not in norm and "estimated_financial_impact" in norm:
                imp = norm["estimated_financial_impact"]
                norm["financial_impact"] = f"{imp.get('amount', 0)} {imp.get('unit', '')}. {imp.get('calculation', '')}" if isinstance(imp, dict) else str(imp)
            if "actionable_recommendation" not in norm and "prescriptive_action" in norm:
                norm["actionable_recommendation"] = norm["prescriptive_action"]
            if "statistical_proof" not in norm:
                norm["statistical_proof"] = "Deterministic statistical proof computed directly from underlying dataset."
            gi = GroundedInsight.model_validate(norm)
            valid_insights.append(gi.model_dump(mode="json"))
        except ValidationError as e:
            logger.warning(f"Fallback item failed schema validation: {e}")

    return LLMResponse(
        text=original_fallback_text if original_fallback_text else json.dumps({"insights": valid_insights}, ensure_ascii=False),
        provider=provider,
        status="fallback",
        error_code=error_code,
        structured_insights=valid_insights,
    )


_CHAT_ANSWER_JSON_RE = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)


def _strip_json_fences_and_trailing(raw_text: str) -> str:
    """Strip markdown fences and trailing hallucinated tokens after the outermost closing `}`."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```\s*$", "", text).strip()
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : idx + 1]
    return text


def _parse_chat_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse provider JSON cleanly, stripping fences/trailing tokens with regex fallback."""
    cleaned = _strip_json_fences_and_trailing(raw_text)
    if cleaned:
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    match = _CHAT_ANSWER_JSON_RE.search(str(raw_text or ""))
    if match:
        raw_inner = match.group(1)
        try:
            extracted = json.loads(f'"{raw_inner}"')
        except json.JSONDecodeError:
            extracted = (
                raw_inner.replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\r", "\r")
                .replace("\\t", "\t")
                .replace("\\\\", "\\")
            )
        if isinstance(extracted, str) and extracted.strip():
            citations = list(dict.fromkeys(re.findall(r"(E\d+)", extracted)))
            return {"answer": extracted.strip(), "citations": citations}
    raise ValueError("LLM response is not valid JSON")


def _finalize_clean_answer(raw_answer: Any) -> str:
    """Ensure chat answers never leak raw JSON wrapper syntax."""
    answer = str(raw_answer or "").strip()
    for _ in range(3):
        if not (answer.lstrip().startswith("{") or re.search(r'"answer"\s*:', answer)):
            break
        try:
            nested = _parse_chat_json_payload(answer)
        except ValueError:
            break
        extracted = str(nested.get("answer", "") or "").strip()
        if not extracted or extracted == answer:
            break
        answer = extracted
    if answer.lstrip().startswith("{") or re.search(r'"answer"\s*:', answer):
        raise ValueError("LLM response contained raw JSON wrapper syntax")
    return answer


def _compact_chat_evidence(evidence: dict[str, Any], *, max_caveats: int = 5) -> dict[str, Any]:
    """Cap governance caveats in chat prompts to the top N most relevant items."""
    if not isinstance(evidence, dict):
        return {}
    compacted = dict(evidence)
    ev_items = evidence.get("evidence")
    if isinstance(ev_items, list):
        trimmed_items = []
        for item in ev_items:
            if not isinstance(item, dict):
                continue
            item_copy = dict(item)
            facts = item.get("facts")
            if isinstance(facts, dict):
                facts_copy = dict(facts)
                for key in ("caveats", "warnings", "coverage_notes"):
                    if isinstance(facts_copy.get(key), list):
                        facts_copy[key] = facts_copy[key][:max_caveats]
                item_copy["facts"] = facts_copy
            trimmed_items.append(item_copy)
        compacted["evidence"] = trimmed_items
    return compacted


def answer_dataset_question(
    question: str,
    evidence: dict[str, Any],
    settings: Settings,
    dataset_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer a dataset question using the configured LLM provider.

    Returns a dict with: answer, citations, model, provider
    Raises LLMConfigurationError or LLMUpstreamError on failure.
    """
    # Use the evidence facts for numeric verification
    facts = {}
    for ev in evidence.get("evidence", []):
        if isinstance(ev, dict) and "facts" in ev:
            facts.update(ev["facts"])

    # Build prompt with question and compact evidence (top 5 caveats)
    prompt_evidence = _compact_chat_evidence(evidence, max_caveats=5)
    user_prompt = f"Question: {question}\n\nEvidence:\n{json.dumps(prompt_evidence, ensure_ascii=False, default=str)}"
    system_prompt = """You are DataPilot's Q&A assistant. Answer the question using ONLY the provided evidence.

    Rules:
    1. Every numeric claim must match a value in the evidence; allow only rounding implied by the digits shown, and omit any figure that cannot be verified.
    2. Cite evidence IDs in square brackets like [E1, E2] for every claim
    3. Never compute ratios or multiples in your head if they are not explicitly provided in the evidence; report the exact verified figures directly.
    4. For every percentage or share, state its denominator in words (for example "share of revenue from identified customers" versus "share of total revenue including rows with no customer") using the denominator the evidence actually uses; if the evidence offers both, give both.
    5. Never list a NULL / missing / "unassigned" bucket as a ranked entity (customer, product, country ...); report the missing-value rows separately as a data-quality note.
    6. Print identifiers exactly as whole numbers or text (18102, never 18102.0), and when a returned row is a manual, postage, fee or other non-merchandise entry, say so plainly.
    7. Return JSON only: {"answer": "...", "citations": ["E1", "E2"], "model": "..."}"""

    provider_name = settings.llm_provider

    from .llm_router import (
        _failover_reason,
        _provider_attempt_sequence,
        _provider_status,
        cool_provider_candidate,
        provider_model_candidates,
        provider_model_cooling,
        redact_provider_secrets,
        should_failover_provider_error,
    )

    candidates = provider_model_candidates(settings) if provider_name in {
        "disabled", "openai", "anthropic", "groq", "gemini", "openrouter", "nvidia", "cloudflare", "freellmapi",
    } else []
    if candidates:
        ordered_candidates = [
            item for item in _provider_attempt_sequence(
                settings,
                candidates,
                include_ollama=False,
                ask_ai=True,
            )
            if not isinstance(item, str)
        ]
        if ordered_candidates:
            candidates = ordered_candidates
    if provider_name == "disabled":
        if not candidates:
            raise LLMConfigurationError("LLM provider is disabled")
        provider_name = candidates[0].provider
    if candidates and not (settings.llm_provider_order.strip() or os.getenv("LLM_PROVIDER_ORDER", "").strip()):
        model_list_field = f"{provider_name}_models"
        if not str(getattr(settings, model_list_field, "") or "").strip():
            preferred_model = (
                settings.groq_model.strip()
                if provider_name == "groq"
                else settings.llm_model.strip()
            )
            preferred = [
                candidate for candidate in candidates
                if candidate.provider == provider_name and candidate.model == preferred_model
            ]
            if preferred:
                candidates = [*preferred, *(candidate for candidate in candidates if candidate not in preferred)]
    if candidates:
        attempts: list[dict[str, Any]] = []
        last_error: Exception | None = None
        last_provider = provider_name
        non_retryable_providers: set[str] = set()
        for candidate in candidates:
            if candidate.provider in non_retryable_providers:
                continue
            if provider_model_cooling(candidate):
                continue
            last_provider = candidate.provider
            candidate_settings = _settings_for_candidate(settings, candidate)
            current_prompt = user_prompt
            for repair_attempt in range(2):
                try:
                    client = _provider(candidate_settings)
                    raw_text = _strip_think_blocks(
                        _generate_ask_answer(client, system_prompt, current_prompt, candidate.model)
                    )
                    if not raw_text:
                        raise ValueError("Empty response from LLM")
                    response_data = _parse_chat_json_payload(raw_text)
                    if not isinstance(response_data, dict):
                        raise ValueError("LLM response must be a JSON object")
                    answer = _finalize_clean_answer(response_data.get("answer"))
                    citations = response_data.get("citations", [])
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("LLM response did not contain an answer")
                    if not citations:
                        citations = list(dict.fromkeys(re.findall(r"(E\d+)", answer)))
                    rejected_tokens = unverified_numeric_claims(answer, facts, question=question)
                    if rejected_tokens:
                        raise NumericClaimVerificationError(rejected_tokens)
                    logger.info(
                        "Ask AI answer provider selected: %s:%s key #%s/%s (failover_count=%s)",
                        candidate.provider,
                        candidate.model,
                        candidate.key_index,
                        candidate.key_count,
                        len(attempts),
                    )
                    return {
                        "answer": answer,
                        "citations": citations,
                        "model": candidate.model,
                        "provider": candidate.provider,
                        "active_provider_model": f"{candidate.provider}:{candidate.model}",
                        "active_key_index": candidate.key_index,
                        "active_key_count": candidate.key_count,
                        "failover_reason": attempts[-1]["failure_reason"] if attempts else None,
                        "routing_diagnostics": {
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "key_index": candidate.key_index,
                            "key_count": candidate.key_count,
                            "failover_count": len(attempts),
                            "failover_reason": attempts[-1]["failure_reason"] if attempts else None,
                        },
                    }
                except (NumericClaimVerificationError, ValueError, json.JSONDecodeError) as exc:
                    last_error = exc
                    if repair_attempt == 0:
                        if isinstance(exc, NumericClaimVerificationError):
                            correction = (
                                f"Your previous draft contained unverified numeric tokens ({', '.join(exc.tokens[:8])}). "
                                "Rewrite using ONLY exact numbers from the Evidence."
                            )
                        else:
                            correction = (
                                f"Your previous response was invalid ({exc}). "
                                'Return valid JSON only matching {"answer": "...", "citations": ["E1"]}.'
                            )
                        current_prompt = f"{user_prompt}\n\n[VERIFICATION CORRECTION REQUIRED: {correction}]"
                        continue
                    failure_reason = (
                        "numeric_verification_failed"
                        if isinstance(exc, NumericClaimVerificationError)
                        else "invalid_response"
                    )
                    attempts.append({
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "key_index": candidate.key_index,
                        "key_count": candidate.key_count,
                        "status_code": None,
                        "failure_reason": failure_reason,
                        "reason": redact_provider_secrets(str(exc), settings)[:500],
                    })
                    logger.debug(
                        "Ask AI answer provider %s:%s key #%s/%s failed verification after self-repair (%s); escalating to next provider.",
                        candidate.provider,
                        candidate.model,
                        candidate.key_index,
                        candidate.key_count,
                        failure_reason,
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    status_code = _provider_status(exc)
                    cooldown_seconds = cool_provider_candidate(
                        candidate,
                        exc,
                        settings,
                        has_fallback_providers=len({item.provider for item in candidates}) > 1,
                    )
                    failure_reason = _failover_reason(status_code, exc)
                    safe_reason = redact_provider_secrets(str(exc), settings)
                    attempts.append({
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "key_index": candidate.key_index,
                        "key_count": candidate.key_count,
                        "status_code": status_code,
                        "failure_reason": failure_reason,
                        "reason": safe_reason[:500],
                    })
                    logger.debug(
                        "Ask AI answer provider %s:%s key #%s/%s failed (%s, cooldown=%ss): %s",
                        candidate.provider,
                        candidate.model,
                        candidate.key_index,
                        candidate.key_count,
                        failure_reason,
                        int(cooldown_seconds),
                        safe_reason[:500],
                    )
                    if not should_failover_provider_error(exc):
                        non_retryable_providers.add(candidate.provider)
                    break
        if isinstance(last_error, NumericClaimVerificationError):
            raise last_error
        if last_error is not None:
            raise _classified_upstream_error(last_error, settings, attempts, provider=last_provider)
        raise LLMUpstreamError(
            "llm_provider_unavailable",
            "All configured LLM provider candidates are cooling down.",
            provider_name,
            attempts=[{
                "provider": candidate.provider,
                "model": candidate.model,
                "key_index": candidate.key_index,
                "key_count": candidate.key_count,
                "failure_reason": "cooldown_active",
            } for candidate in candidates],
        )

    model = (
        settings.groq_model.strip() or settings.llm_model.strip()
        if provider_name == "groq"
        else settings.ollama_chat_model.strip() or "qwen2.5:3b"
        if provider_name == "ollama"
        else settings.llm_model.strip()
    )
    if not model and not (provider_name == "groq" and settings.groq_model.strip()):
        raise LLMConfigurationError(f"LLM model not configured for {provider_name}")
    try:
        client = _provider(settings)
    except Exception as exc:
        raise LLMConfigurationError(f"Provider initialization failed: {exc}") from exc

    try:
        raw_text = _strip_think_blocks(_generate_ask_answer(client, system_prompt, user_prompt, model))
        if not raw_text:
            raise ValueError("Empty response from LLM")
        response_data = _parse_chat_json_payload(raw_text)
        if not isinstance(response_data, dict):
            raise ValueError("LLM response must be a JSON object")
        answer = _finalize_clean_answer(response_data.get("answer"))
        citations = response_data.get("citations", [])
        if not citations:
            citations = list(dict.fromkeys(re.findall(r"(E\d+)", answer)))
        rejected_tokens = unverified_numeric_claims(answer, facts, question=question)
        if rejected_tokens:
            raise NumericClaimVerificationError(rejected_tokens)
        return {"answer": answer, "citations": citations, "model": model, "provider": client.name}
    except json.JSONDecodeError as exc:
        raise ValueError("LLM response is not valid JSON") from exc
    except NumericClaimVerificationError:
        raise
    except LLMUpstreamError:
        raise
    except Exception as exc:
        raise _classified_upstream_error(exc, settings, [{"model": model, "error": _upstream_reason(exc, settings)}]) from exc
