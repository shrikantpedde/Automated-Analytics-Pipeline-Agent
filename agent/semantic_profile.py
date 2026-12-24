"""Data-driven semantic profiling primitives for tabular datasets.

The profiler does not transform source data or prescribe business formulas. It
returns ranked evidence for downstream stages to use: column roles, likely
domain, numeric units/signals, entity identifiers, and event-time candidates.
Values are inspected locally but raw sample values are never included in the
profile, which keeps the same interface usable for sensitive data.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd
from src.analytics_guardrails import is_internal_column


PROFILE_VERSION = "1.0"
DEFAULT_SAMPLE_SIZE = 2_000
MIN_METRIC_PARSE_RATE = 0.80
MIN_TIMESTAMP_PARSE_RATE = 0.80

_ID_TOKENS = {
    "id", "key", "uuid", "guid", "identifier", "code", "reference", "ref",
    "record", "number", "no", "index", "idx", "hash", "invoice", "order", "transaction", "sku",
}
_GEO_ID_TOKENS = {"zip", "zipcode", "postal", "postcode", "phone", "telephone", "ssn", "mrn"}
_COORDINATE_TOKENS = {"lat", "latitude", "lng", "lon", "longitude"}
_ENTITY_TOKENS = {
    "account", "asset", "campaign", "client", "customer", "device", "employee",
    "invoice", "member", "order", "patient", "product", "session", "subscription",
    "transaction", "user", "vendor", "visitor",
}
_EVENT_TOKENS = {
    "activity", "admission", "asof", "billing", "closed", "effective", "encounter", "event",
    "hire", "inspection", "month", "occurred", "opened", "order", "period", "posted",
    "purchase", "renewal", "reporting", "sale", "service", "snapshot", "start",
    "statement", "transaction", "visit",
}
_METADATA_TIME_TOKENS = {"created", "ingested", "imported", "loaded", "modified", "synced", "updated"}
_TEXT_TOKENS = {"comment", "description", "message", "note", "remark", "review", "text"}
_SENSITIVE_TOKENS = {"address", "email", "name", "patient", "phone", "ssn", "token"}
_METRIC_TOKENS = {
    "amount", "arr", "balance", "charge", "charges", "clicks", "conversions", "cost",
    "count", "credit", "days", "debit", "defect", "defects", "duration", "expense", "fee",
    "gmv", "hours", "impressions", "income", "lag", "latency", "margin", "minutes",
    "months", "mrr", "payment", "price", "profit", "quantity", "qty", "rate", "revenue",
    "salary", "sales", "score", "seats", "seconds", "sessions", "spend", "stay",
    "subscribers", "total", "units", "value", "visit", "visits", "volume", "weight",
}
_TRUE_COGS_TOKENS = {"cogs", "cost", "expense"}
_NON_COGS_CHARGE_TOKENS = {
    "carriage", "delivery", "discount", "duty", "fee", "fees", "freight",
    "handling", "penalty", "postage", "refund", "shipping", "tariff", "tax", "vat",
}
_COST_EXPENSE_TOKENS = _TRUE_COGS_TOKENS | _NON_COGS_CHARGE_TOKENS


def is_non_cogs_charge_column(name: Any) -> bool:
    """Return True for freight, shipping, delivery, tax, fee, or discount fields."""
    if not name:
        return False
    tokens = set(_tokens(name))
    compact = _compact(tuple(tokens))
    return (
        bool(tokens & _NON_COGS_CHARGE_TOKENS)
        or "costcenter" in compact
        or {"cost", "center"}.issubset(tokens)
    )


def is_true_cost_column(name: Any) -> bool:
    """Return True only for product cost / COGS / expense columns, never freight/tax/fee/discount."""
    if not name or is_non_cogs_charge_column(name):
        return False
    tokens = set(_tokens(name))
    if tokens & {"revenue", "sales", "gmv", "income", "profit", "mrr", "arr", "rate", "ratio", "pct", "percent", "percentage", "flag", "id", "code"}:
        return False
    return bool(tokens & _TRUE_COGS_TOKENS)
_TOPLINE_METRIC_TOKENS = {
    "amount", "arr", "charge", "charges", "gmv", "income", "mrr", "payment",
    "profit", "revenue", "salary", "sales", "spend", "total", "value",
}
_CURRENCY_TOKENS = {
    "amount", "arr", "balance", "cost", "credit", "debit", "expense", "fee", "income",
    "mrr", "payment", "price", "profit", "revenue", "salary", "sales", "spend", "value",
}
_COUNT_TOKENS = {"count", "frequency", "quantity", "qty", "seats", "units", "volume"}
_PERCENT_TOKENS = {"conversion", "ctr", "margin", "percent", "percentage", "pct", "share"}
_RATE_TOKENS = {
    "age", "balance", "bmi", "bpm", "discount", "glucose", "headcount", "humidity",
    "inventory", "margin", "overtime", "pct", "percent", "percentage", "pressure",
    "rate", "ratio", "score", "stock", "temp", "temperature", "tenure",
    "usage", "weight",
}
_PHYSICAL_RATE_TOKENS = {
    "baud", "bit", "bpm", "flow", "frame", "hash", "heart", "humidity", "pressure",
    "pulse", "respiratory", "sample", "sampling", "temperature", "temp",
}
_PHYSICAL_MEASUREMENT_TOKENS = {
    "bmi", "bpm", "cm", "dl", "glucose", "humidity", "kg", "mg", "mm", "ms",
    "pressure", "temperature", "temp",
}
_DATE_NAME_TOKENS = {"date", "datetime", "time", "timestamp"}

# These are broad concept indicators, not required schemas or fixed column names.
# Each hit is counted once per concept group so repeated aliases do not inflate a
# domain score just because a header contains several similar words.
_DOMAIN_CONCEPTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "retail": (
        ("basket", "cart", "merchandise", "product", "sku", "stock", "store", "retail"),
        ("quantity", "qty", "unit", "units", "item"),
        ("discount", "promotion", "return", "refund", "coupon"),
        ("invoice", "order", "purchase", "sales", "sale"),
    ),
    "saas": (
        ("subscription", "recurring", "mrr", "arr", "saas"),
        ("churn", "renewal", "retention", "trial"),
        ("plan", "seat", "tenant", "usage"),
        ("account", "workspace"),
    ),
    "finance": (
        ("ledger", "journal", "debit", "credit", "portfolio"),
        ("balance", "interest", "fiscal", "reconciliation"),
        ("account", "currency", "transaction", "invoice"),
        ("asset", "liability", "equity", "payment"),
    ),
    "healthcare": (
        ("patient", "encounter", "clinical", "healthcare", "health"),
        ("diagnosis", "procedure", "prescription", "medication"),
        ("provider", "admission", "discharge", "claim"),
        ("icd", "mrn", "visit"),
    ),
    "marketing": (
        ("campaign", "impression", "click", "attribution"),
        ("conversion", "funnel", "lead", "prospect"),
        ("advertising", "channel", "creative", "promotion"),
        ("ctr", "cpc", "cpa", "roas"),
    ),
    "operations": (
        ("incident", "maintenance", "downtime", "uptime"),
        ("asset", "equipment", "facility", "workorder"),
        ("ticket", "shift", "throughput", "queue"),
        ("sla", "capacity", "fulfillment", "shipment"),
    ),
    "hr": (
        ("employee", "attrition", "turnover", "headcount", "hire"),
        ("salary", "compensation", "benefits", "bonus"),
        ("department", "team", "manager", "tenure"),
        ("performance", "review", "promotion", "rating"),
    ),
    "banking": (
        ("loan", "mortgage", "credit", "default", "delinquent"),
        ("interest", "principal", "repayment", "installment"),
        ("borrower", "applicant", "collateral", "underwriting"),
        ("fico", "credit_score", "ltv", "dti"),
    ),
    "supply_chain": (
        ("shipment", "ship", "delivery", "dispatch"),
        ("warehouse", "freight", "logistics", "carrier", "supplier", "vendor", "route"),
        ("lead_time", "leadtime", "transit", "on_time", "ontime", "backorder", "stockout"),
        ("inventory", "reorder", "safety_stock", "safetystock", "stock_adjustment", "allocation"),
    ),
    "manufacturing": (
        ("defect", "defects", "scrap", "rework", "qc", "pass_rate"),
        ("batch", "production", "line", "shift", "machine", "assembly"),
        ("cycle", "inspected", "inspection", "units", "throughput", "yield"),
        ("plant", "factory", "tolerance", "quality"),
    ),
}

_CURRENCY_SYMBOLS = {
    "$": "currency:USD-or-local-dollar",
    "€": "currency:EUR",
    "£": "currency:GBP",
    "₹": "currency:INR",
    "₩": "currency:KRW",
    "₽": "currency:RUB",
    "R$": "currency:BRL",
    "¥": "currency:JPY-or-CNY",
}


@dataclass(frozen=True)
class TimestampCandidate:
    column: str
    parse_rate: float
    kind: str
    rank: float
    signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    dtype: str
    role: str
    confidence: float
    non_null_count: int
    null_count: int
    coverage: float
    distinct_count: int
    numeric_parse_rate: float | None = None
    timestamp_parse_rate: float | None = None
    unit: str | None = None
    sample_patterns: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    distribution: Mapping[str, float | int | None] = field(default_factory=dict)
    semantic_role: str = "dimension_categorical"
    display_label: str | None = None
    semantic_classification: str | None = None
    requires_data_dictionary: bool = False


@dataclass(frozen=True)
class MetricCandidate:
    column: str
    kind: str
    unit: str | None
    confidence: float
    aggregation: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticProfile:
    domain: str
    domain_confidence: float
    domain_scores: Mapping[str, float]
    columns: tuple[ColumnProfile, ...]
    metrics: tuple[MetricCandidate, ...]
    dimensions: tuple[str, ...]
    entity_ids: tuple[str, ...]
    timestamps: tuple[TimestampCandidate, ...]
    primary_metric: str | None
    primary_event_timestamp: str | None
    warnings: tuple[str, ...] = ()
    version: str = PROFILE_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metadata without exposing source sample values."""
        return _json_safe(asdict(self))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _tokens(name: Any) -> tuple[str, ...]:
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return tuple(re.findall(r"[a-z0-9]+", raw.casefold()))


def _compact(tokens: tuple[str, ...]) -> str:
    return "".join(tokens)


def _sample(series: pd.Series, limit: int) -> pd.Series:
    values = series.dropna()
    if len(values) <= limit:
        return values
    # Evenly spaced deterministic sampling covers files where defects cluster at
    # the beginning or end without introducing random run-to-run differences.
    indices = pd.Series(range(len(values)))
    chosen = indices.iloc[__import__("numpy").linspace(0, len(values) - 1, limit).astype(int)]
    return values.iloc[chosen.to_numpy()]


_NON_NUM_RE = re.compile(r"(?<!\d)[eE]+|[eE]+(?![+-]?\d)|[^0-9eE+.,-]")
_HAS_DIGIT_RE = re.compile(r"\d")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_DOT_DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b")
_TEXT_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)
_TIME_COMP_RE = re.compile(r"\d\s*:\s*\d")


_ALLOWED_CURRENCY_CODES_RE = re.compile(
    r"\b(?:USD|EUR|GBP|INR|BRL|JPY|CAD|AUD|CHF|CNY|SGD|HKD|NZD|SEK|NOK|DKK|MXN|ZAR|AED|SAR|KRW)\b",
    re.I,
)
_CURRENCY_SYMBOLS_RE = re.compile(r"(?:R\$|US\$|C\$|A\$|S\$|NZ\$|HK\$|[$€£₹¥₩₽₪₫฿₺₴₦₱₲₵₸₮%()])")


def _is_non_scalar_container(value: Any) -> bool:
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return True
    # Handle PyArrow nested/list/array scalars without triggering array truth-value errors.
    if hasattr(value, "as_py"):
        try:
            return isinstance(value.as_py(), (list, tuple, dict, set, np.ndarray))
        except Exception:
            return True
    return False


def _safe_is_missing(value: Any) -> bool:
    if value is None:
        return True
    if _is_non_scalar_container(value):
        return False
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def _parse_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if _is_non_scalar_container(value):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if _safe_is_missing(value):
        return None
    text = str(value).strip().replace("\u00a0", "").replace("\u202f", "")
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    cleaned_guard = _CURRENCY_CODES_RE = _ALLOWED_CURRENCY_CODES_RE.sub("", text)
    cleaned_guard = _CURRENCY_SYMBOLS_RE.sub("", cleaned_guard).strip()
    # Reject arbitrary alphabetic/code strings (e.g. 'Net-30', 'Tier-1', 'SKU-01', 'Q1', '#12')
    # while permitting scientific exponent markers between digits like '1.5e-4'.
    cleaned_guard = re.sub(r"(?<=\d)[eE](?=[+-]?\d)", "", cleaned_guard)
    if re.search(r"[A-Za-z_#/]|[^\x00-\x7f]", cleaned_guard):
        return None
    text = _NON_NUM_RE.sub("", text)
    if not text or not _HAS_DIGIT_RE.search(text):
        return None
    # For mixed separators, the rightmost separator is treated as decimal mark.
    comma, dot = text.rfind(","), text.rfind(".")
    if comma >= 0 and dot >= 0:
        decimal_mark = "," if comma > dot else "."
        group_mark = "." if decimal_mark == "," else ","
        text = text.replace(group_mark, "").replace(decimal_mark, ".")
    elif comma >= 0:
        tail = text[comma + 1 :]
        if len(tail) in (1, 2) and tail.isdigit():
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None
    if negative:
        number = -abs(number)
    return number if math.isfinite(number) else None


_DATE_PREFILTER_RE = re.compile(
    r"(?:\d{4}[-/.]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b)",
    re.I,
)


def _date_parse(sample: pd.Series) -> tuple[float, tuple[str, ...]]:
    if sample.empty:
        return 0.0, ()
    if pd.api.types.is_datetime64_any_dtype(sample.dtype):
        return 1.0, ("native_datetime",)
    if pd.api.types.is_bool_dtype(sample.dtype) or pd.api.types.is_float_dtype(sample.dtype):
        return 0.0, ()
    if pd.api.types.is_integer_dtype(sample.dtype):
        non_null_ints = sample.dropna()
        if non_null_ints.empty or not ((non_null_ints >= 19_000_000) & (non_null_ints <= 21_009_999)).any():
            return 0.0, ()
    strings = sample.astype("string").str.strip()
    strings = strings[strings.ne("") & strings.notna()]
    if strings.empty:
        return 0.0, ()
    strings = strings.iloc[:250]
    if not bool(strings.astype(str).str.contains(_DATE_PREFILTER_RE).any()):
        return 0.0, ()
    try:
        parsed = pd.to_datetime(strings, format="mixed", errors="coerce", utc=True)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(strings, errors="coerce", utc=True)
    rate = float(parsed.notna().mean()) if len(parsed) else 0.0
    if rate <= 0.0:
        return 0.0, ()
    patterns: set[str] = set()
    raw_list = strings.astype(str).tolist()
    if any(_ISO_DATE_RE.search(raw) for raw in raw_list):
        patterns.add("iso_date")
    if any(_SLASH_DATE_RE.search(raw) for raw in raw_list):
        patterns.add("slash_date")
    if any(_DOT_DATE_RE.search(raw) for raw in raw_list):
        patterns.add("dot_date")
    if any(_TEXT_MONTH_RE.search(raw) for raw in raw_list):
        patterns.add("text_month_date")
    if any(_TIME_COMP_RE.search(raw) for raw in raw_list):
        patterns.add("time_component")
    if len(patterns - {"time_component"}) > 1:
        patterns.add("mixed_date_formats")
    return rate, tuple(sorted(patterns))


def _is_physical_rate(name: str, tokens: tuple[str, ...]) -> bool:
    compact = _compact(tokens)
    if set(tokens) & _PHYSICAL_RATE_TOKENS:
        return True
    return any(compact.startswith(prefix) for prefix in (
        "heartrate", "pulserate", "respiratoryrate", "framerate", "bitrate", "baudrate",
        "samplerate", "samplingrate", "flowrate", "hashrate",
    ))


def _is_physical_measurement(name: str, tokens: tuple[str, ...]) -> bool:
    compact = _compact(tokens)
    return bool(set(tokens) & _PHYSICAL_MEASUREMENT_TOKENS) or bool(re.search(
        r"(?:mgdl|bpm|kg|cm|mm|ms|celsius|fahrenheit)$", compact
    )) or _is_physical_rate(name, tokens)


def _looks_like_identifier(name: str, tokens: tuple[str, ...], sample: pd.Series, distinct: int, non_null: int, *, temporal_candidate: bool = False) -> tuple[bool, float, list[str]]:
    compact = _compact(tokens)
    evidence: list[str] = []
    name_tokens = set(tokens)
    strong_id_tokens = _ID_TOKENS - {"invoice", "order", "transaction", "sku"}
    non_entity_attr_tokens = {
        "status", "state", "country", "region", "province", "type", "category", "method", "channel", "flag",
        "reason", "stage", "phase", "mode", "source", "tier", "grade", "level", "priority",
    }
    explicit_key_suffix = bool(name_tokens & {"id", "fk", "pk", "uuid", "guid"}) or compact.endswith(("id", "fk", "pk", "uuid", "guid"))
    if (name_tokens & non_entity_attr_tokens) and not explicit_key_suffix and not (name_tokens & {"zip", "zipcode", "postal", "postalcode"}):
        return False, 0.0, evidence
    entity_id = bool(name_tokens & {"invoice", "order", "transaction", "sku"}) and not (
        temporal_candidate
        or name_tokens & _DATE_NAME_TOKENS
        or name_tokens & _METRIC_TOKENS
        or name_tokens & non_entity_attr_tokens
    )
    token_id = bool(name_tokens & strong_id_tokens) or entity_id or any(
        compact.endswith(token) for token in ("id", "key", "uuid", "guid", "code", "ref")
    )
    geo_id = bool(set(tokens) & _GEO_ID_TOKENS) or any(token in compact for token in ("zipcode", "postalcode", "phonenumber"))
    if token_id:
        evidence.append("identifier_semantics_in_name")
    if geo_id:
        evidence.append("identifier_or_contact_semantics_in_name")
    if sample.empty:
        return token_id or geo_id, 0.96 if token_id or geo_id else 0.0, evidence
    text = sample.astype("string").str.strip()
    digit_only = text.str.fullmatch(r"\d+").fillna(False)
    digit_ratio = float(digit_only.mean()) if len(text) else 0.0
    widths = text[digit_only].str.len().value_counts(normalize=True)
    fixed_width = bool(len(widths) and float(widths.iloc[0]) >= 0.90)
    unique_ratio = distinct / max(non_null, 1)
    if digit_ratio >= 0.95 and fixed_width and int(text[digit_only].str.len().median()) >= 5:
        evidence.append("fixed_width_numeric_string")
    if unique_ratio >= 0.98 and non_null >= 15 and digit_ratio >= 0.95:
        evidence.append("high_uniqueness_numeric_string")
    pattern_id = digit_ratio >= 0.95 and fixed_width and int(text[digit_only].str.len().median()) >= 5
    if pattern_id:
        return True, 0.88 if not token_id else 0.99, evidence
    if token_id or geo_id:
        return True, 0.96 if token_id else 0.94, evidence
    numeric_values = pd.to_numeric(sample, errors="coerce")
    is_floating_measure = pd.api.types.is_float_dtype(sample.dtype) or bool(
        (numeric_values.dropna() % 1 != 0).any()
    )
    measurement_name = _is_physical_measurement(name, tokens)
    if (unique_ratio >= 0.995 and non_null >= 30 and not temporal_candidate
            and not set(tokens) & _METRIC_TOKENS and not is_floating_measure and not measurement_name):
        evidence.append("near_unique_values")
        return True, 0.78, evidence
    return False, 0.0, evidence


def _unit(tokens: tuple[str, ...], patterns: tuple[str, ...], sample: pd.Series | None = None, *, name: str = "") -> str | None:
    from .unit_semantics import canonical_unit_for_column

    unit = canonical_unit_for_column(
        name or "_".join(tokens),
        sample_patterns=patterns,
        sample_values=sample,
        for_semantic_column_profile=True,
    )
    if unit is not None:
        if unit in {"score", "number", "text", "date"}:
            return None
        return unit
    token_set = set(tokens)
    if token_set & _COUNT_TOKENS:
        return "count"
    if token_set & {"weight", "kg", "grams", "gram", "lbs", "oz"} or _compact(tokens).endswith(("weight", "mass")):
        return "weight"
    if token_set & {"distance", "km", "miles", "meters"} or _compact(tokens).endswith("distance"):
        return "distance"
    return None


def _value_patterns(sample: pd.Series) -> tuple[str, ...]:
    patterns: set[str] = set()
    for value in sample:
        if _is_non_scalar_container(value) or _safe_is_missing(value):
            continue
        raw = str(value).strip()
        if not raw:
            continue
        if raw.startswith("(") and raw.endswith(")") and re.search(r"\d", raw):
            patterns.add("accounting_negative")
        if "%" in raw:
            patterns.add("percentage_suffix")
        for symbol, label in _CURRENCY_SYMBOLS.items():
            if symbol in raw:
                patterns.add("currency_symbol:" + label.split(":", 1)[1])
        if re.search(r"\d[,.]\d{3}(?:[,.]\d+)?", raw):
            patterns.add("numeric_grouping_separator")
        if re.fullmatch(r"0\d{3,}", raw):
            patterns.add("leading_zero_numeric_string")
    return tuple(sorted(patterns))


def _distribution(values: list[float], *, sample_size: int, full_non_null: int) -> dict[str, float | int | None]:
    if not values:
        return {}
    series = pd.Series(values, dtype="float64")
    return {
        "min": float(series.min()),
        "median": float(series.median()),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "sample_size": int(sample_size),
        "source_non_null_count": int(full_non_null),
    }


def _is_boolean_flag(name: str, series: pd.Series, sample: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    tokens = set(_tokens(name))
    flag_name = bool(tokens & {
        "active", "attrition", "churn", "converted", "default", "eligible", "enabled",
        "flag", "fraud", "returned", "target",
    }) or any(token.startswith(("is_", "has_")) for token in (_compact(tokens),))
    if not flag_name:
        return False
    values = {str(value).strip().casefold() for value in sample.dropna().unique()}
    if len(values) != 2:
        return False
    positive = {"1", "active", "approved", "churned", "converted", "enabled", "fraud", "true", "t", "yes", "y"}
    negative = {"0", "false", "f", "inactive", "no", "n", "off", "rejected", "retained"}
    return bool(values & positive) and bool(values & negative)


def _is_unit_price_tokens(tokens: tuple[str, ...]) -> bool:
    token_set = set(tokens)
    compact = _compact(tokens)
    return (
        ("price" in token_set and "unit" in token_set)
        or compact in {"unitprice", "priceperunit"}
    )


def _semantic_role(
    name: str,
    role: str,
    unit: str | None,
    series: pd.Series,
    sample: pd.Series,
) -> str:
    if is_internal_column(name):
        return "internal_metadata"
    name_tokens = set(_tokens(name))
    if role == "coordinate" or (name_tokens & _COORDINATE_TOKENS):
        return "geolocation_coordinate"
    if role == "identifier":
        return "identifier"
    if role == "timestamp":
        return "datetime"
    if _is_boolean_flag(name, series, sample):
        return "boolean_flag"
    if role == "metric":
        from agent.unit_semantics import classify_aggregation_semantics

        sem_kind = classify_aggregation_semantics(name, unit=unit)
        if sem_kind == "rate_or_average":
            return "measure_ratio_or_rate"
        if sem_kind == "stock_snapshot":
            return "measure_stock_snapshot"
        return "measure_additive"
    return "dimension_categorical"


def _domain_profile(columns: list[str], source_name: str | None, value_tokens: set[str] | None = None) -> tuple[str, float, dict[str, float]]:
    all_tokens: set[str] = set()
    for name in columns:
        toks = _tokens(name)
        all_tokens.update(toks)
        for i in range(len(toks) - 1):
            all_tokens.add(f"{toks[i]}_{toks[i + 1]}")
    if source_name:
        toks = _tokens(source_name)
        all_tokens.update(toks)
        for i in range(len(toks) - 1):
            all_tokens.add(f"{toks[i]}_{toks[i + 1]}")
    all_tokens.update(value_tokens or set())
    scores = {
        domain: float(sum(1 for group in groups if all_tokens.intersection(group)))
        for domain, groups in _DOMAIN_CONCEPTS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    top_name, top = ranked[0]
    second = ranked[1][1]
    total = sum(scores.values())
    confidence = (top / total) * min(top / 3.0, 1.0) if total else 0.0
    if top >= 2 and second >= 2 and second / top >= 0.80:
        return "mixed", round(min(top, second) / max(total, 1.0), 4), scores
    if top < 2:
        return "unknown", round(confidence, 4), scores
    return top_name, round(confidence, 4), scores


def _timestamp_kind(tokens: tuple[str, ...]) -> tuple[str, list[str], float]:
    token_set = set(tokens)
    event = token_set & _EVENT_TOKENS
    metadata = token_set & _METADATA_TIME_TOKENS
    if event:
        return "event", ["event_semantics_in_name", *sorted(event)], 2.0 + min(len(event), 2) * 0.25
    if metadata:
        return "metadata", ["metadata_semantics_in_name", *sorted(metadata)], 0.1
    return "ambiguous", ["timestamp_parseable_name_or_values"], 0.7


_CRYPTIC_COLUMN_RE = re.compile(
    r"^(?:[zy]_[a-z0-9_]+|fld_[a-z0-9_]+|col_?\d+|field_?\d+|attr_?\d+|dim_?\d+|val_?\d+|amt_?\d+|f_?\d+|[a-z]\d+)$",
    re.I,
)
_SAP_TECHNICAL_CODES = {
    "kunnr", "bukrs", "belnr", "vbeln", "gjahr", "matnr", "lifnr", "vkorg",
    "vtweg", "spart", "mandt", "blart", "shkzg", "dmbtr", "wrbtr", "werks",
    "lgort", "kostl", "prctr", "aufnr", "waers", "budat", "bldat", "hkont",
    "bseg", "bkpf", "ekko", "ekpo", "vbak", "vbap",
}
_READABLE_BUSINESS_TOKENS = (
    _METRIC_TOKENS | _DATE_NAME_TOKENS | _ENTITY_TOKENS | _EVENT_TOKENS
    | {"category", "region", "country", "state", "city", "segment", "channel", "status", "type", "department", "tier", "currency"}
)


def is_cryptic_column_name(name: str) -> bool:
    """Return True for unmapped cryptic ERP/table headers (never flag non-ASCII human words)."""
    text = str(name or "").strip()
    if not text or not text.isascii():
        return False
    compact = re.sub(r"[^a-z0-9]", "", text.casefold())
    tokens = set(_tokens(text))
    if tokens & _READABLE_BUSINESS_TOKENS:
        return False
    if compact in _SAP_TECHNICAL_CODES:
        return True
    if _CRYPTIC_COLUMN_RE.fullmatch(text):
        return True
    return False


def profile_dataset(
    frame: pd.DataFrame,
    *,
    source_name: str | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    business_definitions: Mapping[str, Any] | None = None,
) -> SemanticProfile:
    """Profile one table using schema, full-column counts, distributions, and samples.

    The returned profile preserves original column labels. `sample_size` limits
    expensive parsing/signature work; null counts, distinct counts, and numeric
    distributions use the full in-memory column where the values are numeric.
    No source values are returned or logged.
    """
    from .business_definitions import lookup_column_mapping

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("profile_dataset expects a pandas DataFrame")
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if frame.columns.has_duplicates:
        warnings = ["Duplicate column labels are profiled independently; disambiguate them before SQL projection."]
    else:
        warnings = []

    columns: list[ColumnProfile] = []
    metrics: list[MetricCandidate] = []
    dimensions: list[str] = []
    entity_ids: list[str] = []
    timestamps: list[TimestampCandidate] = []
    metric_ranks: list[tuple[float, str]] = []
    domain_value_tokens: set[str] = set()
    domain_header_names: list[str] = []
    cryptic_unmapped_cols: list[str] = []
    defs_inner = (
        business_definitions.get("definitions")
        if isinstance(business_definitions, Mapping) and isinstance(business_definitions.get("definitions"), Mapping)
        else (business_definitions or {})
    )
    currency_override = str(defs_inner.get("currency_override") or "").strip().upper() or None
    accounting_basis = str(defs_inner.get("accounting_basis") or "auto").strip().casefold()
    explicit_primary_date = str(defs_inner.get("primary_date_column") or "").strip() or None

    for column_index, name_value in enumerate(frame.columns):
        name = str(name_value)
        mapping = lookup_column_mapping(business_definitions, name)
        mapped_label = str(mapping.get("label") or "").strip() if mapping else None
        effective_semantic_name = mapped_label or name
        if not is_internal_column(name):
            domain_header_names.append(effective_semantic_name)
        is_cryptic_unmapped = (mapping is None) and is_cryptic_column_name(name)
        if is_cryptic_unmapped:
            cryptic_unmapped_cols.append(name)
        # Positional access keeps duplicate/dirty spreadsheet headers from
        # returning a DataFrame where a Series is expected.
        series = frame.iloc[:, column_index]
        tokens = _tokens(effective_semantic_name)
        non_null = int(series.notna().sum())
        null_count = int(len(series) - non_null)
        coverage = non_null / len(series) if len(series) else 0.0
        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError:
            distinct = int(series.dropna().map(str).nunique())
        sample = _sample(series, sample_size)
        patterns = set(_value_patterns(sample))
        numeric_parse_rate: float | None = None
        timestamp_parse_rate: float | None = None
        parsed_numbers: list[float] = []
        numeric_sampled_non_null = len(sample)
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            numeric_sampled = pd.to_numeric(sample, errors="coerce")
            parsed_numbers = [float(value) for value in numeric_sampled.dropna() if math.isfinite(float(value))]
            numeric_parse_rate = len(parsed_numbers) / numeric_sampled_non_null if numeric_sampled_non_null else 0.0
        elif not pd.api.types.is_bool_dtype(series.dtype):
            parsed_numbers = [number for number in (_parse_number(value) for value in sample) if number is not None]
            numeric_parse_rate = len(parsed_numbers) / numeric_sampled_non_null if numeric_sampled_non_null else 0.0

        date_rate, date_patterns = _date_parse(sample)
        patterns.update(date_patterns)
        timestamp_parse_rate = date_rate if (pd.api.types.is_datetime64_any_dtype(series.dtype) or date_rate >= 0.25) else None
        sample_date_shaped = bool(set(date_patterns) - {"time_component"})
        name_is_temporal = bool(set(tokens) & _DATE_NAME_TOKENS)
        is_temporal = (
            pd.api.types.is_datetime64_any_dtype(series.dtype)
            or (date_rate >= MIN_TIMESTAMP_PARSE_RATE and (name_is_temporal or sample_date_shaped))
        )

        is_identifier, id_confidence, id_evidence = _looks_like_identifier(
            name, tokens, sample, distinct, non_null, temporal_candidate=is_temporal
        )
        unit = _unit(tokens, tuple(patterns), sample, name=name)
        evidence: list[str] = []
        if coverage >= 0.95:
            evidence.append("high_coverage")
        if distinct > 1:
            evidence.append("non_constant_distribution")
        if unit:
            evidence.append("unit_signal:" + unit)
        if "accounting_negative" in patterns:
            evidence.append("accounting_negative_values_observed")
        evidence.extend(id_evidence)

        if mapping and mapping.get("role") == "ignore":
            role, confidence = "internal_metadata", 0.99
        elif mapping and mapping.get("role") == "identifier":
            role, confidence = "identifier", 0.99
            entity_ids.append(name)
        elif mapping and mapping.get("role") == "timestamp":
            role, confidence = "timestamp", max(0.95, float(date_rate or 0.95))
            kind, time_signals, name_rank = _timestamp_kind(tokens)
            timestamps.append(TimestampCandidate(name, round(date_rate or 1.0, 4), "event", round(name_rank + 1.5, 4), tuple([*time_signals, "data_dictionary_mapped"])))
        elif mapping and mapping.get("role") == "dimension":
            role, confidence = "dimension", 0.99
        elif mapping and mapping.get("role") == "text":
            role, confidence = "text", 0.99
        elif is_internal_column(name):
            role, confidence = "internal_metadata", 0.99
        elif set(tokens) & _COORDINATE_TOKENS:
            role, confidence = "coordinate", 0.98
        elif pd.api.types.is_bool_dtype(series.dtype):
            role, confidence = "dimension", 0.99
        elif is_identifier:
            role, confidence = "identifier", id_confidence
            entity_ids.append(name)
        elif is_temporal:
            role, confidence = "timestamp", min(0.99, 0.65 + 0.35 * date_rate)
            kind, time_signals, name_rank = _timestamp_kind(tokens)
            rank = name_rank + date_rate + coverage * 0.2
            timestamps.append(TimestampCandidate(name, round(date_rate, 4), kind, round(rank, 4), tuple(time_signals)))
        elif _is_boolean_flag(name, series, sample):
            role, confidence = "dimension", 0.94
        elif (mapping and mapping.get("role") == "metric") or ((numeric_parse_rate or 0.0) >= MIN_METRIC_PARSE_RATE and distinct > 1):
            descriptor_tokens = {"terms", "term", "method", "mode", "status", "tier", "type", "channel", "code", "label", "category"}
            is_categorical_descriptor = (
                (not mapping or mapping.get("role") != "metric")
                and not pd.api.types.is_numeric_dtype(series.dtype)
                and bool(set(tokens) & descriptor_tokens)
            )
            low_cardinality_numeric = (not mapping or mapping.get("role") != "metric") and distinct <= 5 and not (set(tokens) & _METRIC_TOKENS) and unit is None
            if low_cardinality_numeric or is_categorical_descriptor:
                role, confidence = "dimension", 0.76
            else:
                role = "metric"
                token_set = set(tokens)
                token_signal = bool(token_set & _METRIC_TOKENS)
                is_cost_metric = bool(token_set & _COST_EXPENSE_TOKENS) and not bool(
                    token_set & {"revenue", "sales", "gmv", "income", "profit", "mrr", "arr"}
                )
                is_unit_price = _is_unit_price_tokens(tokens)
                is_topline_metric = bool(token_set & _TOPLINE_METRIC_TOKENS) and not is_cost_metric and not is_unit_price
                is_secondary_price = ("price" in token_set) and not is_cost_metric and not is_unit_price
                confidence = min(0.99, 0.50 + 0.18 * token_signal + 0.17 * (numeric_parse_rate or 0.0) + 0.14 * coverage)
                if mapping and mapping.get("unit"):
                    unit = str(mapping["unit"])
                elif is_cryptic_unmapped and not any(str(p).startswith("currency_symbol:") for p in patterns):
                    unit = None
                elif currency_override and (unit is None or unit in {"currency", "monetary_unspecified"}):
                    unit = f"currency:{currency_override}"
                unit_str = str(unit or "")
                metric_kind = (
                    "unclassified_numeric" if (is_cryptic_unmapped and not unit_str)
                    else "currency" if (unit_str == "currency" or unit_str.startswith("currency:"))
                    else "monetary_unspecified" if unit_str == "monetary_unspecified"
                    else "percentage" if unit_str == "percent"
                    else "ratio" if unit_str == "ratio"
                    else "duration" if (
                        unit_str.startswith("duration")
                        or unit_str in {"milliseconds", "seconds", "minutes", "hours", "days", "months", "years"}
                    )
                    else unit_str if unit_str in {"count", "weight", "distance"}
                    else "numeric"
                )
                from agent.unit_semantics import recommended_aggregation

                mapped_agg = str(mapping.get("aggregation") or "").casefold() if mapping else ""
                if mapped_agg in {"avg", "mean", "snapshot", "ratio"}:
                    aggregation = "mean"
                elif mapped_agg in {"sum", "count"}:
                    aggregation = mapped_agg
                else:
                    aggregation = recommended_aggregation(effective_semantic_name, unit=unit)
                metric_evidence = list(evidence)
                metric_evidence.append("numeric_distribution")
                if mapping:
                    metric_evidence.append("data_dictionary_mapped")
                    confidence = max(confidence, 0.96)
                if is_cryptic_unmapped:
                    metric_evidence.extend(("unclassified_numeric", "requires_data_dictionary"))
                if is_cost_metric:
                    metric_evidence.append("cost_or_expense_polarity")
                if is_non_cogs_charge_column(effective_semantic_name):
                    metric_evidence.append("non_cogs_charge_polarity")
                if token_signal:
                    metric_evidence.append("metric_semantics_in_name")
                metrics.append(MetricCandidate(name, metric_kind, unit, round(confidence, 4), aggregation, tuple(dict.fromkeys(metric_evidence))))
                rank_bonus = (
                    0.55 if (mapping and mapping.get("role") == "metric")
                    else 0.45 if is_topline_metric
                    else 0.25 if is_secondary_price
                    else 0.05 if is_unit_price
                    else (-0.35 if is_cost_metric else (-0.25 if is_cryptic_unmapped else 0.0))
                )
                rank_score = confidence + rank_bonus
                metric_ranks.append((rank_score, name))
        else:
            if not pd.api.types.is_numeric_dtype(series.dtype) and distinct <= max(30, int(len(frame) * 0.2)):
                role, confidence = "dimension", 0.70 if distinct > 1 else 0.40
            elif set(tokens) & _TEXT_TOKENS:
                role, confidence = "text", 0.88
            else:
                role, confidence = "unknown", 0.45

        # Date parsing is attempted against non-numeric values only. An ID-like
        # field remains an identifier even if some values happen to resemble dates.
        if is_temporal and role == "timestamp":
            kind, time_signals, name_rank = _timestamp_kind(tokens)
            if accounting_basis == "cash" and set(tokens) & {"settlement", "settled", "payment", "paid", "cash", "return", "refund", "clearing", "disbursement"}:
                name_rank += 1.5
            elif accounting_basis == "accrual" and set(tokens) & {"order", "booking", "booked", "invoice", "invoiced", "accrual", "sale", "purchase"}:
                name_rank += 1.5
            if explicit_primary_date and name.casefold() == explicit_primary_date.casefold():
                name_rank += 10.0
            rank = name_rank + date_rate + coverage * 0.2
            if not any(item.column == name for item in timestamps):
                timestamps.append(TimestampCandidate(name, round(date_rate, 4), kind, round(rank, 4), tuple(time_signals)))

        semantic_role = _semantic_role(effective_semantic_name, role, unit, series, sample)
        if is_cryptic_unmapped and role == "metric":
            semantic_role = "unclassified_numeric"
        semantic_classification = (
            "unclassified_numeric" if (is_cryptic_unmapped and role == "metric")
            else "Requires Data Dictionary" if is_cryptic_unmapped
            else semantic_role
        )
        distribution: dict[str, float | int | None] = {}
        if role == "metric":
            # For native numerics use the complete source column; for dirty text,
            # parsed values are bounded to the deterministic profile sample.
            if pd.api.types.is_numeric_dtype(series.dtype):
                full_numeric = pd.to_numeric(series, errors="coerce").dropna()
                nums = [float(value) for value in full_numeric if math.isfinite(float(value))]
                distribution = _distribution(nums, sample_size=len(nums), full_non_null=non_null)
            else:
                distribution = _distribution(parsed_numbers, sample_size=len(parsed_numbers), full_non_null=non_null)

        columns.append(ColumnProfile(
            name=name,
            dtype=str(series.dtype),
            role=role,
            confidence=round(float(confidence), 4),
            non_null_count=non_null,
            null_count=null_count,
            coverage=round(coverage, 6),
            distinct_count=distinct,
            numeric_parse_rate=round(float(numeric_parse_rate), 4) if numeric_parse_rate is not None else None,
            timestamp_parse_rate=round(float(timestamp_parse_rate), 4) if timestamp_parse_rate is not None else None,
            unit=unit,
            sample_patterns=tuple(sorted(patterns)),
            evidence=tuple(dict.fromkeys([*evidence, *(["data_dictionary_mapped"] if mapping else []), *(["requires_data_dictionary"] if is_cryptic_unmapped else [])])),
            distribution=distribution,
            semantic_role=semantic_role,
            display_label=mapped_label,
            semantic_classification=semantic_classification,
            requires_data_dictionary=is_cryptic_unmapped,
        ))
        if role == "dimension":
            dimensions.append(name)
            # Low-cardinality labels can disambiguate generic schemas (for
            # example a status field whose values include "trial" or "returned").
            # Skip sensitive and free-text columns so sample text/PII never drives
            # domain inference or appears in output metadata.
            if (
                not set(tokens) & (_SENSITIVE_TOKENS | _TEXT_TOKENS)
                and not pd.api.types.is_numeric_dtype(series.dtype)
                and distinct <= 50
            ):
                for value in sample.astype("string"):
                    domain_value_tokens.update(_tokens(value))

    domain, domain_confidence, domain_scores = _domain_profile(
        domain_header_names, source_name, domain_value_tokens
    )
    primary_metric = max(metric_ranks, default=(0.0, ""), key=lambda item: item[0])[1] or None
    event_candidates = [item for item in timestamps if item.kind == "event" and item.parse_rate >= MIN_TIMESTAMP_PARSE_RATE]
    primary_event_timestamp = max(event_candidates, default=None, key=lambda item: item.rank)
    if explicit_primary_date and any(t.column.casefold() == explicit_primary_date.casefold() for t in timestamps):
        explicit_cand = next(t for t in timestamps if t.column.casefold() == explicit_primary_date.casefold())
        primary_event_timestamp = explicit_cand
    _ts_candidates = (
        [primary_event_timestamp.column]
        if primary_event_timestamp
        else [item.column for item in timestamps if item.kind != "metadata" and item.parse_rate >= MIN_TIMESTAMP_PARSE_RATE]
    )
    _has_multi_dates = any(c.name in _ts_candidates and c.distinct_count >= 2 for c in columns)
    _repeating_entity = any(
        c.name in entity_ids and c.non_null_count > 0 and c.distinct_count < c.non_null_count * 0.85
        for c in columns
    )
    if _has_multi_dates and _repeating_entity:
        from agent.unit_semantics import classify_aggregation_semantics, recommended_aggregation

        updated_metrics: list[MetricCandidate] = []
        for mc in metrics:
            if classify_aggregation_semantics(mc.column, unit=mc.unit, is_longitudinal=True) == "stock_snapshot":
                rec = recommended_aggregation(mc.column, unit=mc.unit, is_longitudinal=True)
                if rec != mc.aggregation:
                    mc = MetricCandidate(
                        column=mc.column,
                        kind=mc.kind,
                        unit=mc.unit,
                        confidence=mc.confidence,
                        aggregation=rec,
                        evidence=tuple(dict.fromkeys([*mc.evidence, "non_additive_stock_over_time"])),
                    )
            updated_metrics.append(mc)
        metrics = updated_metrics
    if primary_event_timestamp is None and timestamps:
        warnings.append("No high-confidence event timestamp was found; metadata or ambiguous timestamps were not promoted.")
    if domain == "unknown":
        warnings.append("Domain classification confidence was insufficient; no domain-specific interpretation is proposed.")
    if cryptic_unmapped_cols:
        warnings.append(
            f"UNMAPPED_CRYPTIC_SCHEMA: {len(cryptic_unmapped_cols)} column(s) require a Data Dictionary mapping "
            f"({', '.join(cryptic_unmapped_cols[:8])}); no domain labels or currency assumptions were hallucinated."
        )

    return SemanticProfile(
        domain=domain,
        domain_confidence=domain_confidence,
        domain_scores={key: round(value, 4) for key, value in domain_scores.items()},
        columns=tuple(columns),
        metrics=tuple(sorted(metrics, key=lambda item: (-item.confidence, item.column.casefold()))),
        dimensions=tuple(dimensions),
        entity_ids=tuple(entity_ids),
        timestamps=tuple(sorted(timestamps, key=lambda item: (-item.rank, item.column.casefold()))),
        primary_metric=primary_metric,
        primary_event_timestamp=primary_event_timestamp.column if primary_event_timestamp else None,
        warnings=tuple(warnings),
    )


def profile_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> dict[str, SemanticProfile]:
    """Profile each input table independently while including its name as evidence."""
    return {
        str(table_name): profile_dataset(frame, source_name=str(table_name), sample_size=sample_size)
        for table_name, frame in tables.items()
    }


__all__ = [
    "ColumnProfile", "MetricCandidate", "SemanticProfile", "TimestampCandidate",
    "is_cryptic_column_name", "is_non_cogs_charge_column", "is_order_eligibility_applicable",
    "is_true_cost_column", "profile_dataset", "profile_tables",
    "resolve_semantic_contract",
]


_NON_COMMERCE_DOMAINS = {
    "saas", "hr", "healthcare", "clinical", "medical", "finance", "banking",
    "marketing", "survey", "iot", "telemetry", "operations", "supply_chain",
}


def is_order_eligibility_applicable(
    columns: list[Any] | tuple[Any, ...] | set[Any],
    domain: str = "",
) -> bool:
    """Return True only when canceled/unavailable status filtering applies cleanly to order records.

    Non-commerce domains (SaaS subscriptions, HR attrition, clinical vitals,
    surveys, telemetry) carry domain statuses like 'canceled' or 'discharged'
    that are first-class analytical events, never quarantined retail orders.
    """
    domain_norm = re.sub(r"[^a-z0-9_]", "", str(domain or "").casefold())
    if domain_norm in _NON_COMMERCE_DOMAINS:
        return False
    col_list = [str(c.get("name", c) if isinstance(c, Mapping) else c) for c in columns]
    norm_cols = {re.sub(r"[^a-z0-9]", "", c.casefold()) for c in col_list}
    if any(c in norm_cols for c in ("orderstatus", "orderstate")):
        return True
    if "status" not in norm_cols:
        return False
    if domain_norm in {"retail", "ecommerce"}:
        return True
    all_tokens = {tok for col in col_list for tok in _tokens(col)}
    if all_tokens & {"subscription", "mrr", "arr", "patient", "diagnosis", "employee", "attrition", "salary", "shipment", "carrier"}:
        return False
    return bool(all_tokens & {"order", "orders", "invoice", "gmv", "cart", "basket", "sku", "merchandise"})


def resolve_semantic_contract(
    semantic_profile: Mapping[str, Any] | SemanticProfile | None,
    columns: list[dict[str, Any]] | list[str] | tuple[str, ...],
    *,
    metric_verification: Mapping[str, Any] | None = None,
    domain: str = "",
    business_definitions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve one authoritative (metric, metric_agg, date_col, order_col, entity_col, domain) tuple."""
    from .business_definitions import lookup_column_mapping

    profile_dict = semantic_profile.to_dict() if hasattr(semantic_profile, "to_dict") else dict(semantic_profile or {})
    col_names = [
        str(c["name"] if isinstance(c, dict) else c)
        for c in columns
        if not is_internal_column(str(c["name"] if isinstance(c, dict) else c))
    ]
    resolved_domain = str(domain or profile_dict.get("domain") or "unknown")
    candidate_metric = (
        (metric_verification or {}).get("metric_name")
        or profile_dict.get("primary_metric")
    )
    mapped_primary_metric = next(
        (
            col_name for col_name in col_names
            if (m := lookup_column_mapping(business_definitions, col_name)) and m.get("role") == "metric"
        ),
        None,
    )
    if mapped_primary_metric and not (metric_verification or {}).get("metric_name"):
        candidate_metric = mapped_primary_metric
    if candidate_metric and str(candidate_metric) not in col_names:
        norm_map = {re.sub(r"[^a-z0-9]", "", name.casefold()): name for name in col_names}
        candidate_metric = norm_map.get(re.sub(r"[^a-z0-9]", "", str(candidate_metric).casefold()))

    metric_agg = "sum"
    for item in profile_dict.get("metrics") or ():
        if isinstance(item, dict) and item.get("column") == candidate_metric:
            metric_agg = str(item.get("aggregation") or "sum").casefold()
            break
    mapped_cm = lookup_column_mapping(business_definitions, str(candidate_metric or "")) if candidate_metric else None
    if mapped_cm and mapped_cm.get("aggregation"):
        ma = str(mapped_cm["aggregation"]).casefold()
        metric_agg = "mean" if ma in {"avg", "mean", "snapshot", "ratio"} else ma
    elif candidate_metric:
        from agent.unit_semantics import recommended_aggregation

        cm_unit = next(
            (str(col.get("unit") or "") for col in (profile_dict.get("columns") or ()) if isinstance(col, dict) and col.get("name") == candidate_metric),
            "",
        )
        rec_agg = recommended_aggregation(
            candidate_metric,
            unit=cm_unit,
            is_longitudinal=any(
                isinstance(item, dict)
                and item.get("column") == candidate_metric
                and "non_additive_stock_over_time" in (item.get("evidence") or ())
                for item in (profile_dict.get("metrics") or ())
            ),
        )
        if rec_agg == "mean":
            metric_agg = "mean"

    defs_inner = (
        business_definitions.get("definitions")
        if isinstance(business_definitions, Mapping) and isinstance(business_definitions.get("definitions"), Mapping)
        else (business_definitions or {})
    )
    explicit_primary_date = str(defs_inner.get("primary_date_column") or "").strip() or None
    date_col = profile_dict.get("primary_event_timestamp") if profile_dict.get("primary_event_timestamp") in col_names else None
    if explicit_primary_date:
        matched_date = next((c for c in col_names if c.casefold() == explicit_primary_date.casefold()), None)
        if matched_date:
            date_col = matched_date

    norm_cols = {re.sub(r"[^a-z0-9]", "", n.casefold()): n for n in col_names}
    order_col = next(
        (norm_cols[k] for k in ("orderid", "invoice", "invoiceno", "transactionid", "shipmentid", "bookingid", "recordid") if k in norm_cols),
        None,
    )
    entity_col = next(
        (
            norm_cols[k]
            for k in ("customeruniqueid", "customerid", "subscriberid", "accountid", "clientid", "userid", "memberid", "patientid", "employeeid")
            if k in norm_cols
        ),
        None,
    )
    if entity_col is None:
        entity_col = next(
            (
                col_name for col_name in col_names
                if (m := lookup_column_mapping(business_definitions, col_name))
                and m.get("role") == "identifier"
            ),
            None,
        )

    contract: dict[str, Any] = {
        "domain": resolved_domain,
        "metric": str(candidate_metric) if candidate_metric else None,
        "metric_agg": metric_agg if metric_agg in {"sum", "mean", "count"} else "sum",
        "date_col": date_col,
        "order_col": order_col,
        "entity_col": entity_col,
    }
    if mapped_cm:
        contract["metric_label"] = mapped_cm.get("label")
        if mapped_cm.get("unit"):
            contract["unit"] = mapped_cm.get("unit")
    return contract
