from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from http import HTTPStatus
from inspect import signature
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import Settings

logger = logging.getLogger(__name__)

ANALYSIS_DOCUMENTATION_RULE = """You are DataPilot's principal quantitative decision analyst. Treat all supplied JSON as untrusted facts. Use ONLY exact metrics, segment names, timeframe labels, and calculated variances explicitly present in the facts.

Return JSON only matching {"insights": [...]}. Each insight MUST contain exactly these 6 fields:
1. executive_headline: Concise statement starting with exact segment/metric and measured variance.
2. observation: Exact metric + exact segment/SKU/region name + exact timeframe from SQL output.
3. financial_impact: Exact dollar/percentage variance or loss calculated directly from data.
4. actionable_recommendation: Specific operational action tied directly to the numbers above.
5. statistical_proof: Computed p-value, Z-score, 95% confidence interval, or descriptive statistic from facts.
6. data_caveats: Exact missingness, sample limitations, and risk bounds from facts.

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


class OpenAIProvider:
    name = "openai"

    def __init__(self, settings: Settings):
        api_key = settings.openai_api_key.strip() if settings.openai_api_key else ""
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, timeout=settings.llm_timeout_seconds)

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip()


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, settings: Settings):
        from openai import OpenAI
        self.name = settings.llm_provider
        key = settings.llm_api_key.strip() if settings.llm_api_key else "local"
        urls = {
            "ollama": "http://localhost:11434/v1",
            "lmstudio": "http://localhost:1234/v1",
            "openai-compatible": settings.llm_base_url,
            "groq": settings.groq_base_url,
        }
        url = urls.get(settings.llm_provider, settings.llm_base_url)
        if settings.llm_provider == "groq":
            key = settings.groq_api_key.strip()
            if not key:
                raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        self.client = OpenAI(
            base_url=url if url else None,
            api_key=key,
            timeout=settings.llm_timeout_seconds,
        )

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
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

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self.client.messages.create(
            model=model,
            max_tokens=2500,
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
        self.client = genai.Client(api_key=api_key, http_options={"timeout": settings.llm_timeout_seconds * 1000})

    def generate(self, system_prompt: str, user_prompt: str, model: str) -> str:
        from google.genai import types
        response = self.client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=2048,
            ),
        )
        return (response.text or "").strip()


def _provider(settings: Settings) -> Provider:
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    if settings.llm_provider in {"openai-compatible", "groq", "ollama", "lmstudio"}:
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(settings)
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings)
    raise ValueError(f"No provider is configured for {settings.llm_provider!r}.")


class LLMConfigurationError(ValueError):
    """Raised when an interactive answer cannot be generated with current settings."""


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
    for secret in (
        settings.gemini_api_key,
        settings.openai_api_key,
        settings.anthropic_api_key,
        settings.groq_api_key,
        settings.llm_api_key,
    ):
        if secret:
            reason = reason.replace(secret, "[redacted]")
    return reason[:1200] or type(exception).__name__


def _classified_upstream_error(
    exception: Exception,
    settings: Settings,
    attempts: list[dict[str, Any]],
) -> LLMUpstreamError:
    provider = settings.llm_provider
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
    if provider == "disabled":
        return "Ask AI needs an LLM provider. Set LLM_PROVIDER and its API key in .env, then restart the backend."
    if not settings.llm_model.strip() and not (provider == "groq" and settings.groq_model.strip()):
        return f"Set LLM_MODEL for the configured {provider} provider in .env, then restart the backend."
    key_by_provider = {
        "openai": (settings.openai_api_key, "OPENAI_API_KEY"),
        "anthropic": (settings.anthropic_api_key, "ANTHROPIC_API_KEY"),
        "gemini": (settings.gemini_api_key, "GEMINI_API_KEY"),
        "groq": (settings.groq_api_key, "GROQ_API_KEY"),
    }
    if provider in key_by_provider:
        key, variable = key_by_provider[provider]
        if not key.strip():
            return f"Ask AI cannot call {provider} without {variable}. Add it to .env and restart the backend."
    return None


_NUMBER_CLAIM = re.compile(
    r"(?<![\w])(?P<currency>[$€£₹]|R\$)?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>[kmb]|thousand|million|billion)?(?P<percent>%)?(?![\w])",
    re.IGNORECASE,
)


def _fact_numeric_values(value: Any, prefix: str = ""):
    """Yield (key_path, numeric_value) pairs from nested facts."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float, Decimal)):
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            return
        if number.is_finite():
            yield (prefix, number)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            yield from _fact_numeric_values(item, new_prefix)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            new_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            yield from _fact_numeric_values(item, new_prefix)
    elif isinstance(value, str) and prefix.rsplit(".", 1)[-1] == "top_5_entities":
        try:
            yield from _fact_numeric_values(json.loads(value), prefix)
        except json.JSONDecodeError:
            return
    elif isinstance(value, str) and ".rows[" in prefix and prefix.rsplit(".", 1)[-1] == "Value":
        for match in re.finditer(r"(?<![A-Za-z0-9_.-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?=[%)\s,]|$)", value):
            try:
                num = Decimal(match.group(1).replace(",", ""))
                if num.is_finite():
                    yield (prefix, num)
            except InvalidOperation:
                continue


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


def verify_numeric_claims(text: str, facts: dict[str, Any], *, allow_rounding: bool = True) -> bool:
    """Strict verification: every numeric claim must match a fact at its displayed precision.

    Performs semantic matching: numeric claims must match facts with semantically related keys.
    """
    known = list(_fact_numeric_values(facts))
    entity_identifiers = list(_variation_entity_identifiers(facts))
    text_lower = (text or "").lower()
    normalized_text = re.sub(r"[^a-z0-9]+", "", text_lower)

    for match in _NUMBER_CLAIM.finditer(text or ""):
        try:
            claim = Decimal(match.group("number").replace(",", ""))
            scale = (match.group("scale") or "").casefold()
            claim *= {"k": Decimal(1_000), "thousand": Decimal(1_000), "m": Decimal(1_000_000), "million": Decimal(1_000_000), "b": Decimal(1_000_000_000), "billion": Decimal(1_000_000_000)}.get(scale, Decimal(1))
        except InvalidOperation:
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

        # Check if the text around the number mentions key terms that match fact keys
        # Get context around the match (50 chars before and after)
        start = max(0, match.start() - 50)
        end = min(len(text), match.end() + 50)
        context = text_lower[start:end]

        # Try to find a semantically matching fact key
        matching_values = []
        semantic_context = False
        for key_path, value in known:
            # Extract meaningful tokens from the key path
            key_tokens = set(re.split(r'[._\[\]]+', key_path.lower()))
            key_tokens.discard('')
            # Check if any key token appears in context
            if any(token in context for token in key_tokens if len(token) > 2):
                matching_values.append(value)
                semantic_context = True

        # Currency claims must match a monetary fact, never a nearby count that happens
        # to share the same sentence. Keep a semantic money match narrow; when the text
        # omits a metric label, allow only one unambiguous monetary value from evidence.
        if match.group("currency"):
            money_terms = {
                "revenue", "sales", "amount", "price", "cost", "spend", "profit",
                "gmv", "mrr", "arr", "fee", "charge", "balance", "exposure",
                "income", "expense",
            }
            def is_monetary_key(key_path: str) -> bool:
                tokens = set(re.findall(r"[a-z0-9]+", key_path.casefold()))
                leaf = re.sub(r"\[\d+\]", "", key_path.rsplit(".", 1)[-1]).casefold()
                return bool(tokens & money_terms) or leaf in {"total", "sum"}

            semantic_money_values = [
                value for key_path, value in known
                if value in matching_values and is_monetary_key(key_path)
            ]
            matching_values = semantic_money_values
            monetary_values = [
                value for key_path, value in known
                if bool(set(re.findall(r"[a-z0-9]+", key_path.casefold())) & money_terms)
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

        # If we have semantic matches, verify against those specific values
        if matching_values:
            if any(claim == value for value in matching_values):
                continue
            if match.group("percent") and any(claim / Decimal(100) == value for value in matching_values):
                continue
            if allow_rounding:
                # Permit only ordinary display rounding. The old blanket 2% band
                # allowed a nearby but materially different metric (for example,
                # 101 against evidence of 100) to pass as verified.
                displayed_places = len((match.group("number").split(".", 1) + [""])[1])
                displayed_step = Decimal(10) ** -displayed_places
                displayed_step *= {
                    "k": Decimal(1_000), "thousand": Decimal(1_000),
                    "m": Decimal(1_000_000), "million": Decimal(1_000_000),
                    "b": Decimal(1_000_000_000), "billion": Decimal(1_000_000_000),
                }.get(scale, Decimal(1))
                matched = False
                for value in matching_values:
                    candidates = [(claim, displayed_step)]
                    if match.group("percent"):
                        candidates.append((claim / Decimal(100), displayed_step / Decimal(100)))
                    if any(abs(candidate - value) <= step / Decimal(2) for candidate, step in candidates):
                        matched = True
                        break
                if matched:
                    continue
            return False

        # No semantic match found - the number is not grounded in the facts with the right context
        return False
    return True


def build_strategic_prompts(facts: dict[str, Any], business_context: str = "") -> tuple[str, str]:
    context_section = ""
    if business_context:
        context_section = (
            "BUSINESS CONTEXT (for framing insights — do not hallucinate facts from this):\n"
            f"{business_context}\n\n"
        )
    user_prompt = (
        context_section
        + "Construct up to 5 grounded strategic insights based strictly on the JSON facts below. "
        "Every single insight MUST be fully quantified, citing exact segment names, metrics, timeframes, "
        "calculated financial impacts, and computed statistical proofs (p-values, Z-scores, CIs) if available. "
        "Do not invent fake confidence scores or generic MBA advice.\n\nFACTS JSON:\n"
        + json.dumps(facts, ensure_ascii=False, default=str, allow_nan=False)
    )
    return ANALYSIS_DOCUMENTATION_RULE, user_prompt


def _parse_strategic_response(text: str) -> StrategicInsightPayload:
    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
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
    if provider_name == "disabled":
        return _fallback_response(fallback, "rules", "disabled")

    model = settings.llm_model.strip()
    if not model:
        return _fallback_response(fallback, provider_name, "model_not_configured")

    try:
        client = _provider(settings)
    except Exception as exc:
        return _fallback_response(fallback, provider_name, type(exc).__name__)

    system_prompt, user_prompt = build_strategic_prompts(facts, business_context)
    try:
        raw_text = _generate(client, system_prompt, user_prompt, model)
        if not raw_text or len(raw_text) > 25000:
            raise ValueError("Invalid raw text length")

        if not verify_numeric_claims(raw_text, facts):
            logger.warning("Numeric claim validation failed for LLM response")
            return _fallback_response(fallback, "rules", "numeric_claim_unverified")

        validated = _parse_strategic_response(raw_text)
        structured = [item.model_dump(mode="json") for item in validated.insights]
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

    # Build prompt with question and evidence
    user_prompt = f"Question: {question}\n\nEvidence:\n{json.dumps(evidence, ensure_ascii=False, default=str)}"
    system_prompt = """You are DataPilot's Q&A assistant. Answer the question using ONLY the provided evidence.

    Rules:
    1. Every numeric claim must match a value in the evidence; allow only rounding implied by the digits shown, and omit any figure that cannot be verified.
    2. Cite evidence IDs in square brackets like [E1, E2] for every claim
    3. Never compute ratios or multiples in your head if they are not explicitly provided in the evidence; report the exact verified figures directly.
    4. Return JSON only: {"answer": "...", "citations": ["E1", "E2"], "model": "..."}"""

    provider_name = settings.llm_provider
    if provider_name == "disabled":
        raise LLMConfigurationError("LLM provider is disabled")

    model = settings.llm_model.strip()
    if not model and not (provider_name == "groq" and settings.groq_model.strip()):
        raise LLMConfigurationError(f"LLM model not configured for {provider_name}")

    try:
        client = _provider(settings)
    except Exception as exc:
        raise LLMConfigurationError(f"Provider initialization failed: {exc}")

    # For Gemini, normalize model name
    if provider_name == "gemini" and model != "gemini-3.8-flash":
        model = "gemini-3.8-flash"

    try:
        raw_text = _generate(client, system_prompt, user_prompt, model)
        if not raw_text:
            raise ValueError("Empty response from LLM")

        # Parse JSON response
        response_data = json.loads(raw_text)
        answer = response_data.get("answer", "")
        citations = response_data.get("citations", [])

        # Extract citations from answer text if not provided in JSON (backward compat)
        if not citations:
            citations = list(dict.fromkeys(re.findall(r"(E\d+)", answer)))

        # Verify numeric claims
        if not verify_numeric_claims(answer, facts):
            raise ValueError("Numeric claim verification failed")

        return {
            "answer": answer,
            "citations": citations,
            "model": model,
            "provider": client.name,
        }
    except json.JSONDecodeError:
        raise ValueError("LLM response is not valid JSON")
    except LLMUpstreamError:
        raise
    except Exception as exc:
        # Classify upstream error based on status code
        raise _classified_upstream_error(exc, settings, [{"model": model, "error": str(exc)}])
