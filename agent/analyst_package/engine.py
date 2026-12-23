"""Analysis engine: turns a cleaned, analysis-ready table into analyst-grade findings.

Everything here is deterministic pandas/scipy code (no LLM, no DuckDB) so every number that
appears in the workbook, dashboard, deck and reports can be reproduced and reconciled.

The engine answers the questions a senior analyst asks of an unfamiliar dataset:
  * What is the grain, the primary measure, the time axis and the business dimensions?
  * How big is it, how is it trending, is it seasonal, are any periods anomalous?
  * Where does the value come from (segments, concentration, Pareto) and do segments differ
    in a statistically (and practically) meaningful way?
  * How is the measure distributed, what do outliers do to the totals?
  * Which measures move together?
  * Who are the customers (RFM, repeat rate, cohorts) when an entity key exists?
  * So what?  -> ranked insights and an impact/effort prioritised action list.
"""
from __future__ import annotations

from contextlib import contextmanager
import contextvars
import math
import re
from itertools import combinations
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Iterator

import numpy as np
import pandas as pd
from src.analytics_guardrails import classify_column_role, compute_weighted_cohort_retention, detect_boundary_cutoffs, is_derived_pair, is_internal_column, verified_primary_metric
from ..semantic_profile import is_cryptic_column_name, is_non_cogs_charge_column, is_order_eligibility_applicable, is_true_cost_column
from .presentation import is_high_cardinality

_COLUMN_LABELS: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("_COLUMN_LABELS", default={})


@contextmanager
def column_label_scope(mapping: dict[str, str] | None) -> Iterator[None]:
    """Temporarily map source column names to human business labels during package rendering."""
    cleaned = {str(k): str(v) for k, v in (mapping or {}).items() if k and v}
    lowered = {k.casefold(): v for k, v in cleaned.items()}
    merged = {**_COLUMN_LABELS.get(), **cleaned, **lowered}
    token = _COLUMN_LABELS.set(merged)
    try:
        yield
    finally:
        _COLUMN_LABELS.reset(token)

try:  # scipy is a declared dependency, but never let a stats failure kill the package
    from scipy import stats as sps
except Exception:  # pragma: no cover
    sps = None

# --------------------------------------------------------------------------------------
# Naming helpers
# --------------------------------------------------------------------------------------
SENSITIVE_TOKENS = (
    "email", "phone", "mobile", "address", "password", "passwd", "token", "ssn", "passport",
    "creditcard", "cardnumber", "iban", "birth", "dob", "firstname", "lastname", "fullname",
    "customername", "contactname", "taxid", "nationalid",
)


def snake(name: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_sensitive(name: str) -> bool:
    c = compact(name)
    normalized = snake(name)
    if normalized in {"customer_city", "geolocation_city"}:
        return False
    if normalized in {"customer_id", "customer_unique_id"}:
        return True
    if normalized == "city":
        return True
    return any(token in c for token in SENSITIVE_TOKENS)


def _is_analysis_diagnostic(name: str) -> bool:
    """Keep quality flags in the master export without treating them as business measures."""
    normalized = snake(name)
    return normalized.endswith(("_missing_flag", "_outlier_flag", "_raw_audit"))


_ACRONYMS = {
    "id", "sku", "uk", "gmv", "kpi", "rfm", "sla", "pii", "iqr",
    "aov", "roas", "ctr", "cvr", "ltv", "cac", "yoy", "mom", "url", "api", "sql",
}

_SCHEMA_WORD_TYPOS = {
    "lenght": "length",
}


def label(name: str) -> str:
    text = str(name)
    col_map = _COLUMN_LABELS.get() or {}
    if text in col_map:
        return col_map[text]
    if text.casefold() in col_map:
        return col_map[text.casefold()]
    if "__" in text:  # dimension__column from the master join
        text = text.split("__", 1)[1]
        if text in col_map:
            return col_map[text]
        if text.casefold() in col_map:
            return col_map[text.casefold()]
    if is_cryptic_column_name(text):
        return text
    words = re.sub(r"\s+", " ", text.replace("_", " ")).strip().split(" ")
    normalized_words = [_SCHEMA_WORD_TYPOS.get(word.casefold(), word) for word in words if word]
    # Title-case, but keep identifiers and numerals readable: "customer id" -> "Customer ID", "retail ii" -> "Retail II".
    return " ".join(
        word.upper() if word.casefold() in _ACRONYMS or re.fullmatch(r"(?i)ii|iii|iv|vi|vii|viii|ix|xi|xii", word)
        else word.capitalize() for word in normalized_words)


def phrase_label(name: str | None) -> str:
    """Prose-safe metric/dimension phrasing keeping acronyms uppercase and ordinary words lowercase."""
    text = str(name or "").strip()
    if not text:
        return "records"
    col_map = _COLUMN_LABELS.get() or {}
    mapped = col_map.get(text) or col_map.get(text.casefold())
    if mapped:
        return mapped
    if "__" in text:
        text = text.split("__", 1)[1]
        mapped = col_map.get(text) or col_map.get(text.casefold())
        if mapped:
            return mapped
    if is_cryptic_column_name(text):
        return text
    words = re.sub(r"\s+", " ", text.replace("_", " ")).strip().split(" ")
    normalized_words = [_SCHEMA_WORD_TYPOS.get(word.casefold(), word) for word in words if word]
    return " ".join(
        word.upper() if word.casefold() in _ACRONYMS or re.fullmatch(r"(?i)ii|iii|iv|vi|vii|viii|ix|xi|xii", word)
        else word.lower()
        for word in normalized_words
    ) or "records"


def pluralize_dim(name: str | None) -> str:
    """Pluralize humanized dimension names without creating double-'s' like 'payment methodss'."""
    low = phrase_label(name)
    if low.endswith("s"):
        return low
    if len(low) >= 2 and low.endswith("y") and low[-2] not in "aeiou":
        return f"{low[:-1]}ies"
    if low.endswith(("x", "z", "ch", "sh")):
        return f"{low}es"
    return f"{low}s"


def entity_label(name: str | None, plural: bool = True) -> str:
    """'order_id' -> 'Orders', 'customer_unique_id' -> 'Customers'."""
    text = label(name or "Record")
    text = re.sub(r"\s+(Id|Key|No|Number|Code|Uuid|Unique)$", "", text, flags=re.I)
    text = re.sub(r"\s+Unique$", "", text, flags=re.I)
    return text + ("s" if plural and not text.endswith("s") else "")


def fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    try:
        pf = float(p)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(pf):
        return "n/a"
    return "< 0.001" if pf < 1e-3 else f"{pf:.3f}"


def fmt_num(value: Any, decimals: int | None = None) -> str:
    """Compact human number: 1,234 / 12.3K / 4.56M / 7.8B."""
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "n/a"
    a = abs(v)
    if decimals is not None:
        return f"{v:,.{decimals}f}"
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}K"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.2f}"
    return f"{v:.3g}"


def fmt_pct(value: Any, decimals: int = 1, signed: bool = False) -> str:
    if value is None or not isinstance(value, (int, float, np.floating)) or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value) * 100:{'+' if signed else ''}.{decimals}f}%"


def include_headline_kpi(kpi: dict[str, Any]) -> bool:
    """Exclude raw category labels and zero-variance trivia from headline KPI tables."""
    if str(kpi.get("unit") or "").casefold() in {"text", "category", "label"}:
        return False
    key, value = str(kpi.get("key") or "").casefold(), kpi.get("value")
    if "missing" in key:
        try:
            if float(value) == 0.0:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------------------
# Field detection
# --------------------------------------------------------------------------------------
_ID_RE = re.compile(r"(^|_)(id|key|uuid|guid|zip|zipcode|postal|postcode|code|sku|index|idx|no|num|number|hash|prefix|lat|lng|lon|latitude|longitude)$|.*(_id|_key|_uuid|row_id|record_id)$")
_REVENUE_TOKENS = (
    "revenue", "gmv", "netsales", "grosssales", "sales", "turnover", "paymentvalue", "payment",
    "amount", "totalprice", "total", "spend", "income", "value", "price",
    "precio", "importe", "monto", "ventas", "ingresos",
    "umsatz", "betrag", "preis", "erlos",
    "montant", "prix", "ventes", "chiffre",
    "receita", "faturamento", "valor",
)
_MEAN_NAME = re.compile(r"(rate|ratio|pct|percent|percentage|score|rating|age|avg|average|mean|median|margin|discount|temperature|temp|humidity|pressure|bpm|bmi|glucose|balance|stock|inventory|headcount|overtime|usage|days|delay|duration|lag|satisfaction|weight|height|length|unit_?price)")
_PRIMARY_DATE_GOOD = ("order", "purchase", "transaction", "sale", "invoice", "booking", "created", "event", "posted", "date", "time")
_PRIMARY_DATE_BAD = ("ship", "deliver", "estimat", "birth", "updat", "modif", "due", "approv", "carrier", "limit", "return", "expir", "end", "dob", "refund")
_DIM_GOOD = ("region", "state", "country", "category", "segment", "channel", "status", "type", "department", "brand", "city", "payment", "gender", "tier", "class", "product", "store", "market", "territory", "source", "group", "plan", "service", "specialty", "provider", "payer", "portfolio", "fund", "instrument", "branch", "facility", "warehouse", "route", "carrier", "supplier", "vendor", "program", "diagnosis", "campaign")
_ENTITY_RE = re.compile(r"(customer|client|user|account|member|buyer|shopper|patient|subscriber|employee|vendor|supplier|provider|household|policyholder)(_?unique)?_?(id|key|no|number|code)$")
_ORDER_RE = re.compile(r"(order|invoice|transaction|txn|ticket|booking|receipt|basket|claim|encounter|subscription|shipment|case|loan|payment|application|visit|service)_?(id|key|no|number|code)$")


_COST_TOKENS = ("profit", "cost", "cogs", "expense", "tax", "vat", "fee", "fees", "discount", "freight", "shipping", "duty", "tariff")


def _is_cost_measure(name: str | None) -> bool:
    if not name:
        return False
    tokens = _semantic_name_tokens(name)
    return bool(tokens & set(_COST_TOKENS)) and not bool(tokens & {"revenue", "sales", "gmv", "income", "profit", "mrr", "arr"})
def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _parse_dates(s: pd.Series) -> pd.Series:
    """Parse to naive datetime64, tolerant of mixed formats; implausible years -> NaT."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    else:
        from ..date_parsing import parse_dates
        try:
            out = parse_dates(s)
        except Exception:
            out = pd.Series(pd.NaT, index=s.index)
    try:
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_convert(None)
    except Exception:
        pass
    year = out.dt.year
    return out.where((year >= 1900) & (year <= 2100))


@dataclass
class Fields:
    metric: str | None = None
    metric_agg: str = "sum"            # "sum" for additive measures, "mean" for rate-like
    date: str | None = None
    dims: list[str] = field(default_factory=list)
    secondary: list[str] = field(default_factory=list)
    entity: str | None = None
    order: str | None = None
    cost: str | None = None
    profit: str | None = None
    id_cols: list[str] = field(default_factory=list)
    date_cols: list[str] = field(default_factory=list)
    measures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metric_block_reason: str | None = None


def _is_longitudinal_panel(df: pd.DataFrame | None, date_col: str | None, entity_col: str | None) -> bool:
    """Return True when multiple observations over time represent repeated snapshots rather than a single snapshot."""
    if df is None or not date_col or date_col not in df.columns or len(df) < 4:
        return False
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if dates.nunique() < 2:
        return False
    # If entities repeat across periods (e.g. account/employee monthly panel), summing stock balances across time double-counts.
    if entity_col and entity_col in df.columns:
        ent_n = int(df[entity_col].nunique(dropna=True))
        if 0 < ent_n < len(df) * 0.85:
            # Verify entity actually spans >1 distinct date
            per_ent_dates = df.groupby(entity_col, observed=True)[date_col].nunique()
            if int((per_ent_dates > 1).sum()) >= max(2, int(ent_n * 0.2)):
                return True
        return False
    # Aggregate timeseries table without entity ID where >1 date periods exist (e.g. monthly ARR/headcount log)
    return int(dates.dt.to_period("M").nunique()) >= 2


def _measure_agg(
    name: str,
    *,
    df: pd.DataFrame | None = None,
    date_col: str | None = None,
    entity_col: str | None = None,
) -> str:
    from agent.unit_semantics import classify_aggregation_semantics, recommended_aggregation

    n = snake(name)
    if re.search(r"(unit|avg|average|mean|median)_?(price|cost)", n):
        return "mean"
    sem_kind = classify_aggregation_semantics(name)
    if sem_kind == "rate_or_average":
        return "mean"
    if sem_kind == "stock_snapshot":
        is_long = _is_longitudinal_panel(df, date_col, entity_col)
        if recommended_aggregation(name, is_longitudinal=is_long) == "mean":
            return "mean"
    if any(tok in compact(n) for tok in _REVENUE_TOKENS) and not _MEAN_NAME.search(n.replace("price", "")):
        return "sum"
    return "mean" if _MEAN_NAME.search(n) else "sum"


def detect_fields(
    df: pd.DataFrame,
    hints: dict[str, Any] | None = None,
    *,
    semantic_profile: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
) -> tuple[Fields, pd.DataFrame]:
    """Infer roles for every column. Returns Fields and df with the chosen date column parsed."""
    hints = hints or {}
    semantic_profile = semantic_profile or hints.get("_semantic_profile") or {}
    metric_verification = metric_verification or hints.get("_metric_verification") or {}
    f = Fields()
    n = len(df)
    if n == 0:
        return f, df
    df = df.copy()

    # ---- date columns -------------------------------------------------------------
    date_cols: list[str] = []
    for col in df.columns:
        if is_internal_column(str(col)) or _is_analysis_diagnostic(str(col)):
            continue
        s = df[col]
        if _is_numeric(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
            continue
        nm = snake(col)
        name_hit = bool(re.search(r"(date|time|timestamp|_at$|^dt_|_dt$|day$|period|month$)", nm))
        sample = s.dropna().astype("string").head(400)
        if sample.empty:
            continue
        # cheap structural filter so ordinary text is never run through the date parser
        looks_like = sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}", regex=True).mean()
        if looks_like < 0.8 and not (name_hit and looks_like >= 0.5):
            continue
        parsed = _parse_dates(sample)
        if parsed.notna().mean() >= 0.9:
            date_cols.append(col)
    f.date_cols = date_cols

    def date_rank(col: str) -> tuple[int, int, float]:
        c = compact(col)
        good = -sum(tok in c for tok in _PRIMARY_DATE_GOOD)
        bad = sum(tok in c for tok in _PRIMARY_DATE_BAD)
        return (bad, good, -float(df[col].notna().mean()))

    profile_date = semantic_profile.get("primary_event_timestamp")
    hinted_date = hints.get("order_date")
    if profile_date in date_cols:
        f.date = profile_date
    elif hinted_date in date_cols:
        f.date = hinted_date
    elif date_cols:
        f.date = sorted(date_cols, key=date_rank)[0]
    if f.date:
        df[f.date] = _parse_dates(df[f.date])
        if df[f.date].notna().sum() < 3:
            f.date = None

    metric_selection = verified_primary_metric(semantic_profile, metric_verification, available_columns=df.columns)
    profiled_metric = metric_selection.get("metric_name")
    profile_columns: dict[str, dict[str, Any]] = {}
    for item in semantic_profile.get("columns", []):
        if isinstance(item, dict) and item.get("name"):
            cname = str(item["name"])
            profile_columns[cname] = item
            profile_columns.setdefault(cname.casefold(), item)

    # ---- identifiers ----------------------------------------------------------------
    for col in df.columns:
        if col in date_cols or is_internal_column(str(col)) or _is_analysis_diagnostic(str(col)):
            continue
        nm = snake(col)
        s = df[col]
        nn = int(s.notna().sum())
        if not nn:
            continue
        _prof_role = str((profile_columns.get(str(col)) or profile_columns.get(str(col).casefold()) or {}).get("role") or "").casefold()
        if _ID_RE.search(nm):
            f.id_cols.append(col)
        elif (
            _is_numeric(s)
            and nn >= 15
            and col != profiled_metric
            and _prof_role != "metric"
            and not (_semantic_name_tokens(col) & (set(_REVENUE_TOKENS) | set(_COST_TOKENS)))
        ):
            # Dynamic statistical uniqueness & integer sequence check
            is_int = pd.api.types.is_integer_dtype(s) or (s.dropna() % 1 == 0).all()
            uniq_ratio = s.nunique(dropna=True) / nn
            if is_int and uniq_ratio >= 0.95:
                s_clean = s.dropna().astype(float)
                span = s_clean.max() - s_clean.min() + 1
                if 0 < span <= len(s_clean) * 1.25 or s_clean.is_monotonic_increasing:
                    f.id_cols.append(col)
        elif not _is_numeric(s) and s.nunique(dropna=True) >= 0.95 * nn and nn >= 15 and snake(col).endswith(("id", "key", "code")):
            f.id_cols.append(col)

    profile_entities = [c for c in semantic_profile.get("entity_ids", []) if c in df.columns]
    normalized_entities = {
        re.sub(r"[^a-z0-9]", "", snake(column)): column for column in df.columns
    }
    explicit_entity = next((
        normalized_entities[name]
        for name in (
            "customeruniqueid", "hashedcustomeruniqueid", "customeruniqueidhash",
            "customerid", "hashedcustomerid", "customeridhash", "userid", "hasheduserid",
            "accountid", "hashedaccountid", "accountidhash", "clientid", "hashedclientid",
            "clientidhash",
        )
        if name in normalized_entities
    ), None)
    semantic_entity = next((c for c in profile_entities if re.search(r"customer|client|account|member|patient|subscriber|user|employee|vendor", snake(c))), None)
    f.entity = explicit_entity or semantic_entity or next((c for c in df.columns if _ENTITY_RE.search(snake(c))), None)
    order_non_key_suffix = re.compile(r"(?:^|_)(?:status|state|type|category|flag|reason|method|channel|stage|phase|mode|source|tier|date|time|at|amount|total|price|value)$")
    f.order = next(
        (c for c in profile_entities if _ORDER_RE.search(snake(c))),
        None,
    )
    f.order = f.order or next(
        (
            c for c in profile_entities
            if re.search(r"order|invoice|transaction|event|encounter|visit|subscription", snake(c))
            and not order_non_key_suffix.search(snake(c))
        ),
        None,
    )
    f.order = f.order or next((c for c in df.columns if _ORDER_RE.search(snake(c))), None)
    if f.entity is None and profile_entities:
        f.entity = next((c for c in profile_entities if c != f.order and not _ORDER_RE.search(snake(c))), None)
    if f.entity:  # prefer the de-duplicated customer key when both exist
        unique_pref = next((c for c in df.columns if "unique" in snake(c) and _ENTITY_RE.search(snake(c))), None)
        f.entity = unique_pref or f.entity

    # ---- measures -------------------------------------------------------------------
    profile_metric = next((item for item in semantic_profile.get("metrics", []) if item.get("column") == profiled_metric), {})
    verification = metric_verification.get("verification", metric_verification) if isinstance(metric_verification, dict) else {}
    metric_reportable = metric_selection.get("reportable", True)
    metric_block_reason = None
    if metric_reportable is False:
        blocks = verification.get("findings", []) if isinstance(verification, dict) else []
        reasons = [str(item.get("message")) for item in blocks if isinstance(item, dict) and item.get("kind") == "hard_block" and item.get("message")]
        metric_block_reason = metric_selection.get("block_reason") or "; ".join(reasons) or "The verified primary metric is hard-blocked by the verification audit."
        f.metric_block_reason = metric_block_reason
        f.notes.append(f"Primary metric analyses suppressed: {metric_block_reason}")

    measures: list[str] = []
    from agent.unit_semantics import canonical_unit_for_column, classify_aggregation_semantics

    for col in df.columns:
        s = df[col]
        if is_internal_column(str(col)) or _is_analysis_diagnostic(str(col)) or col in f.id_cols or col in date_cols or not _is_numeric(s):
            continue
        if classify_column_role(str(col), s.dropna().head(50).tolist(), str(s.dtype)) == "geolocation_coordinate":
            continue
        nn = int(s.notna().sum())
        is_profile_metric = col == profiled_metric and profile_columns.get(str(col), {}).get("role") == "metric"
        _col_unit = canonical_unit_for_column(col) or ""
        _col_snake = snake(col)
        _has_explicit_measure_semantics = (
            classify_aggregation_semantics(col, unit=_col_unit, is_longitudinal=True) in {"additive_flow", "stock_snapshot", "rate_or_average"}
            or _col_unit in {"monetary_unspecified", "days", "seconds", "minutes", "hours", "months", "duration", "count", "percent"}
            or _col_unit.startswith("currency:")
        ) and not re.search(r"(^|_)flag$", _col_snake) and not _col_snake.startswith(("is_", "has_"))
        _min_uniq = 2 if _has_explicit_measure_semantics else 3
        if (nn < max(5, 0.2 * n) or s.nunique(dropna=True) < _min_uniq) and not is_profile_metric:
            continue
        if re.search(r"(^|_)(year|month|day|week|quarter|hour)$", _col_snake):
            continue
        measures.append(col)
    f.measures = measures

    def metric_rank(col: str) -> tuple[int, float]:
        c = compact(col)
        is_cost = _is_cost_measure(col)
        for i, tok in enumerate(_REVENUE_TOKENS):
            if tok in c and not is_cost and not any(b in c for b in _COST_TOKENS):
                return (i, -float(df[col].notna().mean()))
        if is_cost:
            return (len(_REVENUE_TOKENS) + 1, -float(df[col].notna().mean()))
        return (len(_REVENUE_TOKENS) + 10, -float(df[col].notna().mean()))

    hinted_metric = hints.get("metric")
    if hinted_metric and hinted_metric not in measures:
        hint_norm = re.sub(r"[^a-z0-9]", "", snake(hinted_metric))
        hinted_metric = next((m for m in measures if re.sub(r"[^a-z0-9]", "", snake(m)) == hint_norm), None)
    if metric_reportable is False:
        f.metric = None
    elif hinted_metric in measures:
        f.metric = hinted_metric
        if hints.get("metric_agg") in {"sum", "mean"}:
            f.metric_agg = str(hints["metric_agg"])
    elif profiled_metric in measures and (
        not _is_cost_measure(profiled_metric)
        or all(_is_cost_measure(m) or any(tok in snake(m) for tok in ("age", "tenure", "year")) for m in measures)
    ):
        f.metric = profiled_metric
        if profile_metric.get("aggregation") in {"sum", "mean"}:
            f.metric_agg = profile_metric["aggregation"]
    elif measures:
        ranked = sorted(measures, key=metric_rank)
        best_tier = metric_rank(ranked[0])[0]
        f.metric = ranked[0]
        if best_tier > len(_REVENUE_TOKENS) + 1:  # neither revenue nor cost: take widest-coverage, most variable
            f.notes.append("No revenue-like measure found; the measure with the best coverage and variability was used.")
            f.metric = max(measures, key=lambda c: (float(df[c].notna().mean()), float(df[c].std() or 0)))
        elif best_tier == len(_REVENUE_TOKENS) + 1:
            # Among multiple cost/expense columns, pick the one with highest coverage & variability
            cost_pool = [m for m in measures if _is_cost_measure(m)]
            f.metric = max(cost_pool, key=lambda c: (float(df[c].notna().mean()), float(df[c].std() or 0)))
    if f.metric:
        from agent.unit_semantics import classify_aggregation_semantics

        computed_agg = _measure_agg(f.metric, df=df, date_col=f.date, entity_col=f.entity)
        if hinted_metric == f.metric and hints.get("metric_agg") in {"sum", "mean"}:
            # Never override non-additive rate/longitudinal-stock safety guard
            if computed_agg == "mean" and str(hints["metric_agg"]).lower() == "sum":
                f.metric_agg = "mean"
                if classify_aggregation_semantics(f.metric, is_longitudinal=True) == "stock_snapshot":
                    f.notes.append(
                        f"Stock/snapshot metric '{f.metric}' is aggregated as period average/snapshot rather than summing across periods to avoid double-counting."
                    )
            else:
                f.metric_agg = str(hints["metric_agg"])
        elif f.metric != profiled_metric or not profile_metric.get("aggregation"):
            f.metric_agg = computed_agg
        elif f.metric_agg == "sum" and computed_agg == "mean":
            f.metric_agg = "mean"
            if classify_aggregation_semantics(f.metric, is_longitudinal=True) == "stock_snapshot":
                f.notes.append(
                    f"Stock/snapshot metric '{f.metric}' is aggregated as period average/snapshot rather than summing across periods to avoid double-counting."
                )

    cost_hint, profit_hint = hints.get("cost"), hints.get("profit")
    if cost_hint in measures and cost_hint != f.metric and not is_non_cogs_charge_column(cost_hint):
        f.cost = cost_hint
    else:
        f.cost = next(
            (c for c in measures if c != f.metric and is_true_cost_column(c)),
            None,
        )
    f.profit = profit_hint if profit_hint in measures and profit_hint != f.metric else next(
        (c for c in measures if c != f.metric and "profit" in snake(c)), None
    )
    f.secondary = [c for c in sorted(measures, key=lambda c: (-float(df[c].notna().mean()), c)) if c != f.metric][:6]

    # ---- dimensions -----------------------------------------------------------------
    max_card = int(min(50, max(15, 0.05 * n)))
    scored: list[tuple[float, str]] = []

    # Domain-specific dimension boost from semantic profile if available
    domain = semantic_profile.get("domain", "generic")
    from .schema_profiler import DOMAIN_INDICATORS
    from src.analytics_guardrails import classify_column_role as _guardrail_role
    domain_dims = DOMAIN_INDICATORS.get(domain, {}).get("dimensions", [])

    for col in df.columns:
        if (
            is_internal_column(str(col))
            or _is_analysis_diagnostic(str(col))
            or compact(col) == "entityvaluetier"
            or re.fullmatch(r"(?:order_?|event_?|sale_?|invoice_?|transaction_?)?period", snake(col))
            or col in f.id_cols
            or col in date_cols
            or col == f.metric
            or is_sensitive(col)
        ):
            continue
        s = df[col]
        nn = int(s.notna().sum())
        if nn < 0.3 * n:  # Lowered from 0.5 to catch high-signal but sparse dimensions
            continue
        nu = int(s.nunique(dropna=True))
        textual = not _is_numeric(s)
        small_int = _is_numeric(s) and nu <= 12 and bool(re.search(r"(rating|score|class|tier|grade|level|type|status|flag|rank|stars?)", snake(col)))
        boolean = pd.api.types.is_bool_dtype(s)
        if not (textual or small_int or boolean) or nu < 2 or nu > max_card:
            continue
        col_role = _guardrail_role(str(col), s.dropna().head(50).tolist(), str(s.dtype))
        if col_role in {"free_text", "identifier", "internal_metadata", "pii", "sensitive", "datetime"}:
            continue
        c = compact(col)
        score = 0.0

        # Domain-specific dimension boost
        if any(d in c for d in domain_dims):
            score += 5.0

        score += 3.0 if any(tok in c for tok in _DIM_GOOD) else 0.0
        score += 2.5 if 3 <= nu <= 30 else 0.0
        score += 1.0 * float(s.notna().mean())
        score -= 0.5 if "__" in col else 0.0   # dims joined from other tables rank a little lower than own columns
        sample_strs = s.dropna().head(200).astype(str)
        if not sample_strs.empty and sample_strs.str.contains(r",\s+", regex=True).any() and (
            c.endswith("methods") or c.endswith("states") or c.endswith("categories") or c.endswith("types")
        ):
            score -= 6.5
        score -= 0.02 * nu
        scored.append((score, col))
    f.dims = [col for _, col in sorted(scored, key=lambda t: (-t[0], t[1]))][:6]
    return f, df


# --------------------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------------------
def _agg(s: pd.Series, how: str) -> float:
    return float(s.sum()) if how == "sum" else float(s.mean())


def build_timeseries(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False}
    if not (f.date and f.metric):
        return out
    d = df[[f.date, f.metric] + ([f.order] if f.order else [])].dropna(subset=[f.date])
    if len(d) < 5:
        return out
    lo, hi = d[f.date].min(), d[f.date].max()
    span_days = max(1, (hi - lo).days)
    grain = "M" if span_days >= 75 else ("W" if span_days >= 21 else "D")
    gname = {"M": "Month", "W": "Week", "D": "Day"}[grain]
    d = d.assign(_p=d[f.date].dt.to_period(grain), _day=d[f.date].dt.floor("D"))
    g = d.groupby("_p")
    ts = pd.DataFrame({"value": g[f.metric].agg("sum" if f.metric_agg == "sum" else "mean")})
    ts["records"] = (g[f.order].nunique() if f.order else g[f.metric].size())
    ts["records"] = ts["records"].fillna(0)
    ts["active_days"] = g["_day"].nunique().fillna(0).astype(int)
    ts["avg_per_record"] = ts["value"] / ts["records"] if f.metric_agg == "sum" else ts["value"]
    full = pd.period_range(ts.index.min(), ts.index.max(), freq=grain)
    ts = ts.reindex(full)
    if f.metric_agg == "sum":
        ts[["value", "records"]] = ts[["value", "records"]].fillna(0)
    ts["active_days"] = ts["active_days"].fillna(0).astype(int)
    ts.index.name = "period"
    # partial first / last period: compare observed day coverage with the calendar period
    ts["partial"] = False
    ts["calendar_partial"] = False
    ts["cutoff_reason"] = ""
    if grain == "M":
        last = ts.index[-1]
        if hi.day < last.days_in_month - 2:
            ts.loc[last, "partial"] = True
            ts.loc[last, "calendar_partial"] = True
            ts.loc[last, "cutoff_reason"] = "Last calendar month does not cover the full month."
        if lo.day > 3 and len(ts) > 1:
            ts.loc[ts.index[0], "partial"] = True
            ts.loc[ts.index[0], "calendar_partial"] = True
            ts.loc[ts.index[0], "cutoff_reason"] = "First calendar month does not cover the full month."
    elif grain == "W":
        if (hi - ts.index[-1].start_time).days < 5:
            ts.loc[ts.index[-1], "partial"] = True
            ts.loc[ts.index[-1], "cutoff_reason"] = "Last observed week is incomplete."
    volume_flags, volume_reasons = detect_boundary_cutoffs(
        ts.index.astype(str), ts["records"].tolist(), threshold=0.15,
        baseline_periods=6, baseline_median=True, trailing_only=False,
        active_days=ts["active_days"].tolist(), detect_interior_sparse=(grain == "M"),
    )
    for period, flagged, reason in zip(ts.index, volume_flags, volume_reasons):
        if flagged:
            ts.loc[period, "partial"] = True
            ts.loc[period, "cutoff_reason"] = "; ".join(filter(None, (str(ts.loc[period, "cutoff_reason"]), reason)))
    ts["period_status"] = np.where(ts["partial"], "Incomplete / Cutoff Period", "Complete")
    ts["excluded_from_growth"] = ts["partial"].astype(bool)
    ts["excluded_from_anomaly"] = ts["partial"].astype(bool)
    no_observations = ts["records"].le(0) | ts["value"].isna()
    ts.loc[no_observations, "cutoff_reason"] = ts.loc[no_observations, "cutoff_reason"].astype(str).where(
        ts.loc[no_observations, "cutoff_reason"].astype(str).str.len().gt(0), "No source rows were recorded in this period."
    )
    sparse = ts["cutoff_reason"].astype(str).str.contains(r"Volume |No source rows|active day|zero-volume", regex=True)
    ts["period_status"] = np.where(
        ts["partial"] & sparse & ~ts["calendar_partial"],
        "Sparse / Cutoff Period",
        np.where(ts["partial"], "Incomplete / Cutoff Period", np.where(no_observations, "No observations", "Complete")),
    )
    ts["excluded_from_growth"] = ts["partial"] | no_observations
    ts["excluded_from_anomaly"] = ts["partial"] | no_observations
    eligible = ~ts["excluded_from_growth"]
    mom = ts["value"].pct_change(fill_method=None)
    ts["mom_pct"] = mom.where(eligible & eligible.shift(1, fill_value=False))
    ts["ma3"] = ts["value"].where(eligible).rolling(3, min_periods=3).mean()
    shift = 12 if grain == "M" else (52 if grain == "W" else 365)
    yoy = ts["value"].pct_change(periods=shift, fill_method=None)
    ts["yoy_pct"] = yoy.where(eligible & eligible.shift(shift, fill_value=False))
    complete = ts[eligible]
    out.update(available=True, grain=grain, grain_name=gname, series=ts, first=lo, last=hi,
               n_periods=len(ts), n_complete=len(complete))

    # growth on the last two COMPLETE periods + exact Volume vs Price/Rate Variance Bridge
    if len(complete) >= 2 and complete["value"].iloc[-2] not in (0, np.nan):
        out["latest_period"] = str(complete.index[-1])
        out["latest_value"] = float(complete["value"].iloc[-1])
        prev = float(complete["value"].iloc[-2])
        out["mom"] = (out["latest_value"] / prev - 1) if prev else None
        v0 = float(complete["records"].iloc[-2] or 0.0)
        v1 = float(complete["records"].iloc[-1] or 0.0)
        val0 = float(complete["value"].iloc[-2] or 0.0)
        val1 = float(complete["value"].iloc[-1] or 0.0)
        if v0 > 0 and v1 > 0:
            r0 = val0 / v0
            r1 = val1 / v1
            vol_eff = (v1 - v0) * r0
            rate_eff = (r1 - r0) * v1
            total_delta = val1 - val0
            out["variance_bridge"] = {
                "basis": "MoM",
                "prior_period": str(complete.index[-2]),
                "latest_period": str(complete.index[-1]),
                "prior_value": round(val0, 2),
                "latest_value": round(val1, 2),
                "total_delta": round(total_delta, 2),
                "volume_effect": round(vol_eff, 2),
                "rate_mix_effect": round(rate_eff, 2),
                "prior_records": int(round(v0)),
                "latest_records": int(round(v1)),
                "prior_rate": round(r0, 4),
                "latest_rate": round(r1, 4),
            }
    if grain == "M" and len(complete) > 12:
        cur = complete["value"].iloc[-1]
        yo = complete["value"].iloc[-13]
        out["yoy"] = (cur / yo - 1) if yo else None
    if grain == "M" and len(ts) >= 24 and not ts["partial"].iloc[-24:].any() and f.metric_agg == "sum":
        t12 = ts["value"].iloc[-12:].sum()
        p12 = ts["value"].iloc[-24:-12].sum()
        out["t12m"] = float(t12)
        out["t12m_growth"] = float(t12 / p12 - 1) if p12 else None

    # linear trend + recent regime shift / plateau detection over complete periods
    vals = complete["value"].astype(float).to_numpy()
    if sps is not None and len(vals) >= 8 and np.nanstd(vals) > 0:
        x = np.arange(len(vals))
        lr = sps.linregress(x, vals)
        mean = float(np.nanmean(vals))
        out["trend"] = {
            "slope_per_period": float(lr.slope), "p_value": float(lr.pvalue), "r2": float(lr.rvalue ** 2),
            "pct_per_period": float(lr.slope / mean) if mean else None,
            "direction": "up" if lr.slope > 0 else "down",
            "significant": bool(lr.pvalue < 0.05),
        }
        if len(vals) >= 10:
            recent_k = min(6, max(4, len(vals) // 3))
            early_vals = vals[:-recent_k]
            recent_vals = vals[-recent_k:]
            if len(early_vals) >= 4 and len(recent_vals) >= 4 and np.nanstd(early_vals) > 0:
                lr_e = sps.linregress(np.arange(len(early_vals)), early_vals)
                lr_r = sps.linregress(np.arange(len(recent_vals)), recent_vals)
                e_mean = float(np.nanmean(early_vals))
                r_mean = float(np.nanmean(recent_vals))
                early_pct = float(lr_e.slope / e_mean) if e_mean else 0.0
                recent_pct = float(lr_r.slope / r_mean) if r_mean else 0.0
                recent_cov = float(np.nanstd(recent_vals) / max(abs(r_mean), 1e-9))
                plateau_like = (
                    (abs(recent_pct) < 0.025 or recent_cov < 0.10 or float(lr_r.pvalue) >= 0.10)
                    and abs(early_pct) >= 0.04
                    and abs(recent_pct) <= 0.40 * abs(early_pct)
                )
                reversal_like = (early_pct * recent_pct < 0) and (abs(early_pct) >= 0.04 and abs(recent_pct) >= 0.03)
                if plateau_like or reversal_like:
                    regime_type = "plateau" if plateau_like else "reversal"
                    early_s, early_e = str(complete.index[0]), str(complete.index[len(vals) - recent_k - 1])
                    rec_s, rec_e = str(complete.index[-recent_k]), str(complete.index[-1])
                    out["regime_shift"] = {
                        "type": regime_type,
                        "early_window": f"{early_s} to {early_e}",
                        "recent_window": f"{rec_s} to {rec_e}",
                        "recent_periods": int(recent_k),
                        "early_pct_per_period": round(early_pct, 4),
                        "recent_pct_per_period": round(recent_pct, 4),
                        "recent_cov": round(recent_cov, 4),
                        "full_pct_per_period": round(float(lr.slope / mean), 4) if mean else None,
                    }
                    g_low = gname.lower()
                    if plateau_like:
                        out["regime_headline"] = f"{label(f.metric)} ramped ({early_s}–{early_e}) then plateaued ({rec_s}–{rec_e})"
                        out["regime_note"] = (
                            f"Two regimes observed: early ramp ({early_pct * 100:+.1f}%/{g_low} across {early_s}–{early_e}) "
                            f"flattened into a plateau across {rec_s}–{rec_e} ({recent_pct * 100:+.1f}%/{g_low}, CoV {recent_cov:.1%}); "
                            f"headline {float(lr.slope / mean) * 100:+.1f}%/{g_low} blends both phases."
                        )
                    else:
                        out["regime_headline"] = f"{label(f.metric)} shifted trend between {early_s}–{early_e} and {rec_s}–{rec_e}"
                        out["regime_note"] = (
                            f"Trend reversal observed: early phase ({early_pct * 100:+.1f}%/{g_low} across {early_s}–{early_e}) "
                            f"shifted to {recent_pct * 100:+.1f}%/{g_low} in {rec_s}–{rec_e}."
                        )
    # Seasonality: classical decomposition. Each month is divided by a centred 2x12 moving average (which
    # removes level and trend), the ratios are averaged per calendar month and normalised to mean 1.
    # Needs >= 24 complete months; dividing by the calendar-year mean instead would let within-year growth
    # masquerade as seasonality.
    out["seasonality"] = None
    if grain == "M" and len(complete) >= 24 and complete["value"].gt(0).all():
        v = complete["value"].astype(float)
        cma = v.rolling(12).mean().rolling(2).mean().shift(-6)
        ratio = (v / cma).dropna()
        if len(ratio) >= 12:
            by_month = ratio.groupby([p.month for p in ratio.index]).mean()
            if len(by_month) == 12 and by_month.notna().all():
                si = by_month / by_month.mean()
                norm = float(by_month.median())      # a 'typical' month; the mean would be pulled up by the peak months
                rel = {str(per): float(r_ / norm) for per, r_ in ratio.items()}     # month / trend, relative to a typical month
                out["seasonality"] = {
                    "relative_ratios": rel,
                    "index": {int(k): float(x) for k, x in si.items()},
                    "peak_month": int(si.idxmax()), "peak_index": float(si.max()),
                    "trough_month": int(si.idxmin()), "trough_index": float(si.min()),
                }
    # Anomalies: robust z-score (MAD) of the residual from a centred rolling median, |z| > 3.5.
    # A month that is high (or low) in EVERY observed year is seasonal, not anomalous, so it is excluded;
    # a one-off spike in a single year is kept even if its calendar month is usually busy.
    out["anomalies"] = []
    if len(vals) >= 8:
        v = pd.Series(vals, index=complete.index)
        roll = v.rolling(5, center=True, min_periods=3).median()
        resid = v - roll
        mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
        rel = (out.get("seasonality") or {}).get("relative_ratios", {}) if grain == "M" else {}

        def recurring(per: pd.Period, up: bool) -> bool:
            """Leave-one-out: is this calendar month also unusually high/low in the OTHER years?"""
            others = [r_ for k, r_ in rel.items() if pd.Period(k, freq="M").month == per.month and k != str(per)]
            return bool(others) and (all(r_ > 1.4 for r_ in others) if up else all(r_ < 0.7 for r_ in others))
        if mad > 0:
            z = 0.6745 * (resid - np.nanmedian(resid)) / mad
            for per, zz in z.items():
                if bool(ts.loc[per, "excluded_from_anomaly"]):
                    continue
                if abs(zz) <= 3.5 or not roll[per] or abs(v[per] / roll[per] - 1) < 0.50:   # statistical AND practical significance
                    continue
                if rel and recurring(per, zz > 0):
                    continue
                out["anomalies"].append({"period": str(per), "value": float(complete.loc[per, "value"]), "robust_z": float(zz),
                                         "direction": "spike" if zz > 0 else "dip"})
    return out


# --------------------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------------------
def _semantic_name_tokens(column: Any) -> set[str]:
    """Tokenize a schema label without losing PascalCase/camelCase words."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return set(re.findall(r"[a-z0-9]+", spaced.casefold()))


def _entity_label_lookup(frame: pd.DataFrame, id_column: str) -> tuple[str | None, dict[str, str]]:
    """Select the strongest same-table descriptive label for an item identifier."""
    label_terms = {"name", "label", "title", "description", "display"}
    best_column: str | None = None
    best_labels: dict[str, str] = {}
    best_score = -1.0
    ids = frame[id_column]
    for column in frame.columns:
        if column == id_column or not _semantic_name_tokens(column).intersection(label_terms):
            continue
        role = classify_column_role(str(column), frame[column].dropna().head(50).tolist(), str(frame[column].dtype))
        if role not in {"free_text", "categorical", "identifier", "business_lever"}:
            continue
        labels = frame[[id_column, column]].copy()
        labels[column] = labels[column].astype("string").str.strip()
        labels = labels.dropna(subset=[id_column, column])
        labels = labels[labels[column].ne("")]
        if labels.empty:
            continue
        modes = labels.groupby(id_column, sort=False)[column].agg(
            lambda values: values.value_counts().sort_values(ascending=False, kind="stable").index[0]
        )
        coverage = float(modes.index.nunique()) / max(1, int(ids.nunique(dropna=True)))
        consistency = float(labels.groupby(id_column, sort=False)[column].apply(
            lambda values: values.value_counts().max() / max(1, len(values))
        ).mean())
        score = coverage * consistency
        if score > best_score:
            best_score, best_column = score, str(column)
            best_labels = {str(key): str(value) for key, value in modes.items()}
    return best_column, best_labels


def compute_product_revenue(frame: pd.DataFrame, fields: Any = None, top_n: int = 20) -> pd.DataFrame:
    """Compute true Product / SKU performance breakdown for Top N products.

    Columns: StockCode, Description, Total Revenue, Units Sold, Order Count, Revenue Share %, Cumulative Pareto %
    """
    cols = ["StockCode", "Description", "Total Revenue", "Units Sold", "Order Count", "Revenue Share %", "Cumulative Pareto %"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=cols)

    def _tok(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).casefold())

    item_terms = {"product", "item", "sku", "article", "service", "offering", "asset", "stock", "inventory", "catalog", "catalogue"}
    name_terms = {"name", "label", "title", "description", "display"}

    id_candidates = []
    for column in frame.columns:
        tokens = _semantic_name_tokens(column)
        role = classify_column_role(str(column), frame[column].dropna().head(50).tolist(), str(frame[column].dtype))
        if role in {"identifier", "categorical"} and tokens.intersection(item_terms) and (
            role == "identifier" or "id" in tokens or "key" in tokens
        ):
            id_candidates.append(column)
    stock_col = id_candidates[0] if id_candidates else None
    desc_candidates = []
    for column in frame.columns:
        if column == stock_col:
            continue
        tokens = _semantic_name_tokens(column)
        role = classify_column_role(str(column), frame[column].dropna().head(50).tolist(), str(frame[column].dtype))
        if role in {"free_text", "categorical", "identifier", "business_lever"} and tokens.intersection(name_terms):
            desc_candidates.append(column)
    desc_col = desc_candidates[0] if desc_candidates else None

    if not stock_col and not desc_col:
        return pd.DataFrame(columns=cols)

    df = frame.copy()
    metric = getattr(fields, "metric", None) if fields else None
    if not metric or metric not in df.columns:
        metric = next((c for c in df.columns if _tok(c) in {"revenue", "totalamount", "linetotal", "sales", "gmv", "price"}), None)

    excluded_mask = pd.Series(False, index=df.index)
    revenue_class = next((c for c in df.columns if c == "__agent_revenue_class"), None)
    if revenue_class:
        excluded_mask = excluded_mask | (df[revenue_class] == "non_merchandise_charge")
    if desc_col and desc_col in df.columns:
        # Detect non-product line labels from their accounting/service meaning,
        # independent of the source system's product-code vocabulary.
        charge_label = df[desc_col].astype("string").str.contains(
            r"\b(?:postage|shipping|freight|fee|fees|charge|charges|commission|adjustment|adjustments|discount|manual|sample|samples|carriage)\b",
            case=False, regex=True, na=False,
        )
        excluded_mask = excluded_mask | charge_label

    excluded_count = int(excluded_mask.sum())
    excluded_total = 0.0
    if excluded_count > 0 and metric and metric in df.columns:
        excluded_total = float(pd.to_numeric(df.loc[excluded_mask, metric], errors="coerce").fillna(0.0).sum())
    if 0 < excluded_count < len(df):
        df = df.loc[~excluded_mask].copy()

    group_col = stock_col or desc_col

    # Normalize presentation whitespace while retaining source label casing.
    if desc_col and desc_col in df.columns:
        df[desc_col] = df[desc_col].astype("string").str.strip()

    # Persist a canonical ID -> most frequent cleaned label mapping before any
    # high-cardinality text fields are omitted from compact dashboard records.
    desc_map = {}
    if stock_col and desc_col and stock_col in df.columns and desc_col in df.columns:
        _, desc_map = _entity_label_lookup(df, stock_col)

    qty_col = next((c for c in df.columns if any(tok in _tok(c) for tok in ("quantity", "qty", "units"))), None)
    order_col = getattr(fields, "order", None) if fields else None
    if not order_col or order_col not in df.columns:
        order_col = next((c for c in df.columns if any(tok in _tok(c) for tok in ("invoice", "orderid", "ordernumber", "order"))), None)

    agg_dict = {}
    if metric:
        df["_rev_val"] = pd.to_numeric(df[metric], errors="coerce").fillna(0.0)
        agg_dict["Total Revenue"] = ("_rev_val", "sum")
    else:
        df["_rev_val"] = 1.0
        agg_dict["Total Revenue"] = ("_rev_val", "sum")

    # Keep a true record-level mean alongside the sum so generic segment
    # consumers never mistake a total for an average.
    agg_dict["Measure Average"] = ("_rev_val", "mean")

    if qty_col:
        df["_qty_val"] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0)
        agg_dict["Units Sold"] = ("_qty_val", "sum")
    else:
        agg_dict["Units Sold"] = ("_rev_val", "count")

    if order_col:
        agg_dict["Order Count"] = (order_col, "nunique")
    else:
        agg_dict["Order Count"] = ("_rev_val", "count")

    grouped = df.groupby(group_col, as_index=False).agg(**agg_dict)

    if stock_col and desc_col:
        grouped["StockCode"] = grouped[stock_col]
        desc_series = pd.Series(desc_map)
        # Map StockCode to Description using the desc_map; fill with StockCode as string if no mapping
        mapped_desc = grouped[stock_col].map(desc_series)
        grouped["Description"] = mapped_desc.fillna(grouped[stock_col].astype(str))
        # Ensure Description is a proper string column
        grouped["Description"] = grouped["Description"].astype(str)
    elif stock_col:
        grouped["StockCode"] = grouped[stock_col]
        grouped["Description"] = grouped[stock_col].astype(str)
    else:
        grouped["StockCode"] = grouped[desc_col].astype(str)
        grouped["Description"] = grouped[desc_col]

    grouped["Total Revenue"] = grouped["Total Revenue"].round(2)
    grouped = grouped.sort_values("Total Revenue", ascending=False).reset_index(drop=True)

    tot_revenue = float(grouped["Total Revenue"].sum())
    if tot_revenue > 0:
        grouped["Revenue Share %"] = ((grouped["Total Revenue"] / tot_revenue) * 100).round(2)
    else:
        grouped["Revenue Share %"] = 0.0
    grouped["Cumulative Pareto %"] = grouped["Revenue Share %"].cumsum().round(2)

    out = grouped[cols + ["Measure Average"]].head(top_n).copy()
    # Mirror the canonical metric name onto the generic aggregation schema so downstream
    # category/grouping writers can sort on a stable column regardless of the source metric.
    out["measure_total"] = out["Total Revenue"]
    out["records"] = out["Order Count"]
    out["measure_average"] = out["Measure Average"]
    out["segment"] = out["StockCode"]
    out["dataset_dimension"] = "product"
    out["metric"] = "Total Revenue"
    out.attrs["non_merchandise_excluded_total"] = round(excluded_total, 2)
    out.attrs["non_merchandise_excluded_count"] = excluded_count
    out.attrs["entity_label_lookups"] = (
        {str(stock_col): {str(key): str(value) for key, value in desc_map.items()}}
        if stock_col and desc_map else {}
    )
    full_cumulative = grouped["Revenue Share %"].cumsum()
    reached_80 = np.flatnonzero(full_cumulative.to_numpy(dtype=float) >= 80.0)
    out.attrs["skus_for_80pct"] = int(reached_80[0] + 1) if len(reached_80) else int(len(grouped))
    out.attrs["total_skus"] = int(grouped[group_col].nunique())
    out.attrs["merchandise_revenue_total"] = round(float(grouped["Total Revenue"].sum()), 2)
    return out


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------
def segment_table(df: pd.DataFrame, f: Fields, dim: str, top_n: int = 10) -> dict[str, Any]:
    columns = [dim, f.metric] + ([f.order] if f.order else [])
    revenue_class = "__agent_revenue_class"
    product_dimension = any(token in compact(dim) for token in ("product", "sku", "stockcode", "itemcode"))
    if product_dimension and revenue_class in df.columns:
        columns.append(revenue_class)
    d = df[list(dict.fromkeys(columns))].copy()
    if product_dimension and revenue_class in d.columns:
        d = d.loc[d[revenue_class].ne("non_merchandise_charge")].copy()
    d[dim] = d[dim].astype("string").fillna("(missing)")
    g = d.groupby(dim, observed=True)
    t = pd.DataFrame({"value": g[f.metric].agg("sum" if f.metric_agg == "sum" else "mean"),
                      "rows": g[f.metric].size()})
    t["records"] = g[f.order].nunique() if f.order else t["rows"]
    t = t.sort_values("value", ascending=False)
    total_value = float(t["value"].sum()) if f.metric_agg == "sum" else float(df[f.metric].mean())
    total_records = float(t["records"].sum())
    overall_avg = float(df[f.metric].sum() / max(1, t["records"].sum())) if f.metric_agg == "sum" else float(df[f.metric].mean())
    if f.metric_agg == "sum":
        t["share"] = t["value"] / total_value if total_value else np.nan
        t["avg_per_record"] = t["value"] / t["records"].replace(0, np.nan)
    else:
        t["share"] = t["records"] / total_records if total_records else np.nan
        t["avg_per_record"] = t["value"]
    t["record_share"] = t["records"] / total_records if total_records else np.nan
    t["index_vs_avg"] = t["avg_per_record"] / overall_avg if overall_avg else np.nan
    t["cum_share"] = t["share"].cumsum()
    top = t.head(top_n).copy()
    rest = t.iloc[top_n:]
    if len(rest):
        other = pd.DataFrame({
            "value": [rest["value"].sum() if f.metric_agg == "sum" else np.average(rest["value"], weights=rest["rows"])],
            "rows": [rest["rows"].sum()], "records": [rest["records"].sum()],
            "share": [rest["share"].sum()], "record_share": [rest["record_share"].sum()],
        }, index=[f"Other ({len(rest)} more)"])
        other["avg_per_record"] = (other["value"] / other["records"]) if f.metric_agg == "sum" else other["value"]
        other["index_vs_avg"] = other["avg_per_record"] / overall_avg if overall_avg else np.nan
        other["cum_share"] = 1.0 if f.metric_agg == "sum" else np.nan
        top = pd.concat([top, other])
    top.index.name = dim

    res: dict[str, Any] = {"dim": dim, "table": top, "n_segments": int(len(t)), "full": t,
                           "overall_avg": overall_avg}
    shares = t["share"].dropna()
    if f.metric_agg == "sum" and len(shares) and shares.sum() > 0:
        s = shares / shares.sum()
        res["top1_share"] = float(s.iloc[0])
        res["top3_share"] = float(s.head(3).sum())
        res["hhi"] = float((s ** 2).sum())
        res["n_for_80pct"] = int((s.cumsum() < 0.8).sum() + 1)
    # do segments differ? Kruskal-Wallis + epsilon-squared effect size on row-level values
    res["test"] = None
    if sps is not None and len(t) >= 2:
        sub = d[[dim, f.metric]].dropna()
        keep = t.index[t["rows"] >= 5][:12]
        sub = sub[sub[dim].isin(keep)]
        if sub[dim].nunique() >= 2 and len(sub) >= 30:
            if len(sub) > 200_000:
                sub = sub.sample(200_000, random_state=7)
            groups = [grp[f.metric].to_numpy(dtype=float) for _, grp in sub.groupby(dim, observed=True) if len(grp) >= 5]
            if len(groups) >= 2 and not all(np.ptp(g_) == 0 for g_ in groups):
                try:
                    h, p = sps.kruskal(*groups)
                    n_tot, k = sum(len(g_) for g_ in groups), len(groups)
                    eps2 = max(0.0, (h - k + 1) / (n_tot - k)) if n_tot > k else 0.0
                    size = "negligible" if eps2 < 0.01 else "small" if eps2 < 0.06 else "moderate" if eps2 < 0.14 else "large"
                    res["test"] = {"name": "Kruskal-Wallis H", "statistic": float(h), "p_value": float(p),
                                   "effect_size_epsilon2": float(eps2), "effect": size, "groups": k, "n": int(n_tot)}
                except Exception:
                    pass
    return res


def crosstab(df: pd.DataFrame, f: Fields, d1: str, d2: str, top: int = 8) -> pd.DataFrame | None:
    if not f.metric:
        return None
    try:
        a = df[d1].astype("string").fillna("(missing)")
        b = df[d2].astype("string").fillna("(missing)")
        keep_a = a.value_counts().head(top).index
        keep_b = b.value_counts().head(top).index
        m = df[f.metric].where(a.isin(keep_a) & b.isin(keep_b))
        piv = pd.pivot_table(pd.DataFrame({"a": a, "b": b, "m": m}).dropna(subset=["m"]), index="a", columns="b",
                             values="m", aggfunc="sum" if f.metric_agg == "sum" else "mean", observed=True)
        piv.index.name, piv.columns.name = d1, d2
        return piv.reindex(index=[x for x in keep_a if x in piv.index], columns=[x for x in keep_b if x in piv.columns])
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Distribution, correlation
# --------------------------------------------------------------------------------------
def distribution(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    if not f.metric:
        return {}
    s = df[f.metric].dropna().astype(float)
    if len(s) < 5:
        return {}
    q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995])
    q1, q3 = q[0.25], q[0.75]
    iqr = q3 - q1
    skew_val = _finite(s.skew())
    if (s >= 0).all() and (skew_val or 0.0) > 1.5:
        log_vals = np.log1p(s)
        log_med = float(log_vals.median())
        log_mad = float((log_vals - log_med).abs().median())
        mad_upper = float(np.expm1(log_med + 3.5 * (log_mad / 0.6745))) if log_mad > 0 else float(q[0.995])
        lo_b = 0.0
        hi_b = max(float(q[0.995]), mad_upper)
        out_lo = 0
        out_hi = int((s > hi_b).sum()) if math.isfinite(hi_b) else 0
    else:
        lo_b, hi_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out_hi = int((s > hi_b).sum()) if iqr > 0 else 0
        out_lo = int((s < lo_b).sum()) if iqr > 0 else 0
    clip = s.clip(q[0.01], q[0.99])
    counts, edges = np.histogram(clip, bins=20)
    top1 = s.sort_values(ascending=False).head(max(1, int(round(len(s) * 0.01))))
    tot = s.sum()
    return {
        "count": int(len(s)), "mean": float(s.mean()), "median": float(s.median()), "std": float(s.std()),
        "min": float(s.min()), "max": float(s.max()), "skew": _finite(s.skew()), "kurtosis": _finite(s.kurt()),
        "pct": {str(k): float(v) for k, v in q.items()},
        "iqr_bounds": [float(lo_b), float(hi_b)], "iqr_outliers_high": out_hi, "iqr_outliers_low": out_lo,
        "iqr_outlier_share": float((out_hi + out_lo) / len(s)),
        "top1pct_share_of_total": float(top1.sum() / tot) if tot and f.metric_agg == "sum" and tot > 0 else None,
        "negative_share": float((s < 0).mean()), "zero_share": float((s == 0).mean()),
        "hist": {"counts": counts.tolist(), "edges": [float(e) for e in edges], "clipped_to": "1st-99th percentile"},
    }


def correlations(df: pd.DataFrame, f: Fields, max_cols: int = 10) -> dict[str, Any]:
    cols = [c for c in f.measures if not is_sensitive(c)]
    cols = sorted(cols, key=lambda c: (-float(df[c].notna().mean()), -float(df[c].std() or 0)))[:max_cols]
    if f.metric and f.metric not in cols and f.metric in f.measures:
        cols = [f.metric] + cols[: max_cols - 1]
    if len(cols) < 2:
        return {"available": False}
    source_rows = len(df)
    sub = df[cols].astype(float)
    sampled = len(sub) > 200_000
    if sampled:
        sub = sub.sample(200_000, random_state=7)
    sub = sub.loc[:, sub.std(skipna=True) > 0]
    cols = list(sub.columns)
    if len(cols) < 2:
        return {"available": False}
    pear = sub.corr(method="pearson", min_periods=30)
    spear = sub.corr(method="spearman", min_periods=30)
    arr = sub.to_numpy(dtype=float, copy=False)
    finite_mask = np.isfinite(arr)
    col_idx = {c: idx for idx, c in enumerate(cols)}
    pairs = []
    for i, a in enumerate(cols):
        ia = col_idx[a]
        ma = finite_mask[:, ia]
        for b in cols[i + 1:]:
            ib = col_idx[b]
            r, rs = pear.loc[a, b], spear.loc[a, b]
            n = int(np.count_nonzero(ma & finite_mask[:, ib]))
            if not np.isfinite(r) or n < 30:
                continue
            p = None
            if sps is not None and n >= 3:
                try:
                    r_f = float(r)
                    if abs(r_f) >= 1.0 - 1e-15:
                        p = 0.0
                    else:
                        t_stat = abs(r_f) * math.sqrt((n - 2) / (1.0 - r_f * r_f))
                        p = float(2.0 * sps.t.sf(t_stat, df=n - 2))
                except Exception:
                    p = None
            strength = "very strong" if abs(r) >= 0.9 else "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            derived, reason = is_derived_pair(a, b, float(r))
            pairs.append({"x": a, "y": b, "pearson": float(r), "spearman": _finite(rs), "n": n, "p_value": p,
                          "strength": strength, "possibly_derived": derived,
                          "eligible_for_test": not derived, "exclusion_reason": reason})
    pairs.sort(key=lambda p: -abs(p["pearson"]))
    return {"available": True, "columns": cols, "pearson": pear, "spearman": spear, "pairs": pairs,
            "sampled": sampled, "source_rows": source_rows, "sample_rows": len(sub)}


# --------------------------------------------------------------------------------------
# Statistical hypothesis testing
# --------------------------------------------------------------------------------------
def hypothesis_tests(df: pd.DataFrame, f: Fields, dim: str, *, target_col: str | None = None) -> dict[str, Any]:
    """Run statistical tests comparing metric/outcome across dimension segments.

    Returns Welch's t-test + Mann-Whitney U (with rank-biserial r) for binary segments,
    One-way ANOVA + Kruskal-Wallis H for multi-class segments, and Chi-Square + Cramér's V
    for categorical outcomes.
    """
    metric_col = target_col or f.metric
    if not metric_col or metric_col not in df.columns or dim not in df.columns or metric_col == dim:
        return {"available": False}

    d = df[[dim, metric_col]].dropna()
    if len(d) < 30:
        return {"available": False, "reason": "insufficient sample size"}
    if len(d) > 20_000:
        d = d.sample(20_000, random_state=42)

    segments = d[dim].astype("string").fillna("(missing)").unique()
    n_segments = len(segments)
    numeric_series = pd.to_numeric(d[metric_col], errors="coerce")
    is_numeric_metric = pd.api.types.is_numeric_dtype(df[metric_col]) or (
        numeric_series.notna().mean() >= 0.80 and int(numeric_series.nunique(dropna=True)) > 2
    )

    res: dict[str, Any] = {"dimension": dim, "metric": metric_col, "n_segments": int(n_segments), "tests": []}
    if sps is None:
        return {"available": False, "reason": "scipy unavailable"}

    # Binary numeric comparison: t-test + Mann-Whitney U (with rank-biserial effect size)
    if n_segments == 2 and is_numeric_metric:
        dim_col = d[dim].astype("string").fillna("(missing)")
        valid_mask = numeric_series.notna()
        seg_vals = [
            numeric_series.loc[valid_mask & (dim_col == s)].to_numpy(dtype=float)
            for s in segments
        ]
        if len(seg_vals[0]) >= 10 and len(seg_vals[1]) >= 10:
            try:
                t_stat, p_val = sps.ttest_ind(seg_vals[0], seg_vals[1], equal_var=False)
                pooled_sd = np.sqrt((np.var(seg_vals[0], ddof=1) + np.var(seg_vals[1], ddof=1)) / 2)
                cohen_d = (np.mean(seg_vals[0]) - np.mean(seg_vals[1])) / pooled_sd if pooled_sd > 0 else 0.0
                res["tests"].append({
                    "test": "Welch's t-test",
                    "dimension": dim,
                    "metric": metric_col,
                    "comparison": f"{segments[0]} vs {segments[1]}",
                    "statistic": float(t_stat),
                    "p_value": float(p_val),
                    "effect_size": float(cohen_d),
                    "effect_size_name": "Cohen's d",
                    "significant": bool(p_val < 0.05),
                    "interpretation": f"{'Significant' if p_val < 0.05 else 'Not significant'} difference in {metric_col} between {segments[0]} and {segments[1]} (p={p_val:.4f}, d={cohen_d:+.2f})",
                })
            except (ValueError, FloatingPointError) as exc:
                res.setdefault("warnings", []).append(f"Welch t-test skipped on {dim}: {type(exc).__name__}")

            try:
                u_stat, p_val = sps.mannwhitneyu(seg_vals[0], seg_vals[1], alternative="two-sided")
                n1, n2 = len(seg_vals[0]), len(seg_vals[1])
                rank_biserial = 1.0 - (2.0 * float(u_stat)) / (n1 * n2) if n1 * n2 > 0 else 0.0
                res["tests"].append({
                    "test": "Mann-Whitney U",
                    "dimension": dim,
                    "metric": metric_col,
                    "comparison": f"{segments[0]} vs {segments[1]}",
                    "statistic": float(u_stat),
                    "p_value": float(p_val),
                    "effect_size": float(rank_biserial),
                    "effect_size_name": "rank_biserial",
                    "significant": bool(p_val < 0.05),
                    "interpretation": f"{'Significant' if p_val < 0.05 else 'Not significant'} rank shift in {metric_col} (p={p_val:.4f}, r={rank_biserial:+.3f})",
                })
            except (ValueError, FloatingPointError) as exc:
                res.setdefault("warnings", []).append(f"Mann-Whitney skipped on {dim}: {type(exc).__name__}")

    # Multi-class numeric: ANOVA + Kruskal-Wallis
    elif 3 <= n_segments <= 12 and is_numeric_metric:
        dim_col = d[dim].astype("string").fillna("(missing)")
        valid_mask = numeric_series.notna()
        groups = [numeric_series.loc[valid_mask & (dim_col == s)].to_numpy(dtype=float) for s in segments]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) >= 3:
            try:
                f_stat, p_val = sps.f_oneway(*groups)
                all_vals = np.concatenate(groups)
                ss_between = sum(len(g) * (np.mean(g) - np.mean(all_vals)) ** 2 for g in groups)
                ss_total = np.sum((all_vals - np.mean(all_vals)) ** 2)
                eta2 = ss_between / ss_total if ss_total > 0 else 0.0
                res["tests"].append({
                    "test": "One-way ANOVA",
                    "dimension": dim,
                    "metric": metric_col,
                    "statistic": float(f_stat),
                    "p_value": float(p_val),
                    "effect_size": float(eta2),
                    "effect_size_name": "eta_squared",
                    "significant": bool(p_val < 0.05),
                    "interpretation": f"{'Significant' if p_val < 0.05 else 'Not significant'} differences in {metric_col} across {len(groups)} segments (p={p_val:.4f}, η²={eta2:.3f})",
                })
            except (ValueError, FloatingPointError) as exc:
                res.setdefault("warnings", []).append(f"ANOVA skipped on {dim}: {type(exc).__name__}")

            try:
                h_stat, p_val = sps.kruskal(*groups)
                n_tot = sum(len(g) for g in groups)
                eps2 = max(0.0, (h_stat - len(groups) + 1) / (n_tot - len(groups))) if n_tot > len(groups) else 0.0
                size = "negligible" if eps2 < 0.01 else "small" if eps2 < 0.06 else "moderate" if eps2 < 0.14 else "large"
                res["tests"].append({
                    "test": "Kruskal-Wallis H",
                    "dimension": dim,
                    "metric": metric_col,
                    "statistic": float(h_stat),
                    "p_value": float(p_val),
                    "effect_size": float(eps2),
                    "effect_size_name": "epsilon_squared",
                    "effect": size,
                    "significant": bool(p_val < 0.05),
                    "interpretation": f"{'Significant' if p_val < 0.05 else 'Not significant'} differences in {metric_col} ranks across {len(groups)} segments (p={p_val:.4f}, ε²={eps2:.3f})",
                })
            except (ValueError, FloatingPointError) as exc:
                res.setdefault("warnings", []).append(f"Kruskal-Wallis skipped on {dim}: {type(exc).__name__}")

    # Categorical vs categorical (or binned outcome fallback): Chi-Square test of independence + Cramér's V
    if not res["tests"] and 2 <= n_segments <= 25:
        try:
            metric_cat = d[metric_col].astype("string")
            if is_numeric_metric and numeric_series.nunique(dropna=True) > 10:
                metric_cat = pd.qcut(numeric_series, q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop").astype("string")
            ct = pd.crosstab(d[dim].astype("string"), metric_cat)
            if ct.shape[0] >= 2 and ct.shape[1] >= 2 and ct.shape[1] <= 25:
                chi2, p_val, dof, _expected = sps.chi2_contingency(ct)
                n = int(ct.sum().sum())
                min_dim = min(ct.shape[0], ct.shape[1]) - 1
                cramers_v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0
                res["tests"].append({
                    "test": "Chi-Square Test of Independence",
                    "dimension": dim,
                    "metric": metric_col,
                    "statistic": float(chi2),
                    "dof": int(dof),
                    "p_value": float(p_val),
                    "effect_size": float(cramers_v),
                    "effect_size_name": "Cramér's V",
                    "significant": bool(p_val < 0.05),
                    "interpretation": f"{'Significant' if p_val < 0.05 else 'Not significant'} association between {dim} and {metric_col} (p={p_val:.4f}, V={cramers_v:.3f})",
                })
        except (ValueError, FloatingPointError) as exc:
            res.setdefault("warnings", []).append(f"Chi-Square skipped on {dim}: {type(exc).__name__}")

    if res["tests"]:
        res["available"] = True
        return res
    return {"available": False, "reason": "no applicable test", "warnings": res.get("warnings", [])}


def _apply_fdr_adjustment(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply Benjamini-Hochberg FDR adjustment across hypothesis tests in-place."""
    indexed = [(i, float(t["p_value"])) for i, t in enumerate(tests) if isinstance(t.get("p_value"), (int, float)) and math.isfinite(float(t["p_value"]))]
    m = len(indexed)
    if not m:
        return tests
    indexed.sort(key=lambda pair: pair[1])
    adjusted: dict[int, float] = {}
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, raw_p = indexed[rank_rev]
        rank = rank_rev + 1
        bh = min(1.0, (raw_p * m) / rank)
        running_min = min(running_min, bh)
        adjusted[orig_idx] = float(running_min)
    for idx, adj_p in adjusted.items():
        tests[idx]["p_value_adjusted"] = round(adj_p, 8)
        tests[idx]["correction"] = "Benjamini-Hochberg FDR"
        tests[idx]["significant"] = bool(adj_p < 0.05)
    return tests


# --------------------------------------------------------------------------------------
# Feature importance / driver analysis
# --------------------------------------------------------------------------------------
def feature_importance(
    df: pd.DataFrame,
    f: Fields,
    max_features: int = 20,
    *,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Compute held-out permutation feature importance for continuous or categorical/binary targets."""
    target = target_col or f.metric
    if not target or target not in df.columns:
        return {"available": False, "status": "skipped", "reason": "no target column"}
    if len(df) > 25_000:
        df = df.sample(n=25_000, random_state=42)

    excluded_roles = {"identifier", "geographic_identifier", "geolocation_coordinate", "free_text", "internal_metadata"}
    exclude_cols = {target, f.date, f.order, f.entity} if f.date else {target, f.order, f.entity}
    target_snake = snake(str(target))
    is_monetary_target = target_snake in {
        "gmv", "revenue", "sales", "total_sales", "gross_sales", "net_sales",
        "payment_value", "order_total", "total", "amount", "profit",
    }
    accounting_leakage = {
        "payment_value", "unit_price", "price", "item_price", "line_total",
        "freight_value", "freight", "shipping", "subtotal", "total", "order_total",
        "tax", "discount", "gross_sales", "net_sales", "total_sales", "revenue", "gmv",
    }
    feature_cols: list[str] = []
    for c in df.columns:
        if c in exclude_cols or is_internal_column(str(c)) or _is_analysis_diagnostic(str(c)):
            continue
        sc = snake(str(c))
        if sc == "entity_value_tier" or sc.endswith("_analysis") or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if is_derived_pair(str(c), str(target))[0]:
            continue
        if is_monetary_target and sc in accounting_leakage:
            continue
        sample_vals = df[c].dropna().head(100).tolist()
        if classify_column_role(str(c), sample_vals, str(df[c].dtype)) in excluded_roles:
            continue
        nu = int(df[c].nunique(dropna=True))
        if nu <= 1:
            continue
        # Drop extremely high-cardinality text identifiers that are noisy as features
        if not pd.api.types.is_numeric_dtype(df[c]) and nu > max(50, int(len(df) * 0.5)):
            continue
        feature_cols.append(str(c))

    if len(feature_cols) < 2:
        return {"available": False, "status": "skipped", "reason": "insufficient non-leakage features"}

    raw_target = df[target]
    y_num = pd.to_numeric(raw_target, errors="coerce")
    numeric_ratio = float(y_num.notna().mean()) if len(raw_target) else 0.0
    n_unique_target = int(raw_target.dropna().nunique())
    is_classification = (
        not pd.api.types.is_numeric_dtype(raw_target) and numeric_ratio < 0.80 and 2 <= n_unique_target <= 10
    ) or (numeric_ratio >= 0.80 and n_unique_target == 2)

    if is_classification:
        valid_mask = raw_target.notna() & raw_target.astype("string").str.strip().ne("")
        if int(valid_mask.sum()) < 20:
            return {"available": False, "status": "skipped", "reason": "insufficient non-null target rows"}
        X = df.loc[valid_mask, feature_cols].copy()
        y_raw = raw_target.loc[valid_mask].astype("string").str.strip()
    else:
        y = y_num.astype(float)
        valid_mask = y.notna() & np.isfinite(y)
        if int(valid_mask.sum()) < 20:
            return {"available": False, "status": "skipped", "reason": "insufficient finite target values"}
        X = df.loc[valid_mask, feature_cols].copy()
        y_raw = y.loc[valid_mask].copy()

    if len(X) > 5000:
        idx = np.random.RandomState(42).choice(len(X), 5000, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y_raw = y_raw.iloc[idx].reset_index(drop=True)

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    res: dict[str, Any] = {
        "available": False,
        "status": "ok",
        "metric": target,
        "task_type": "classification" if is_classification else "regression",
        "features": [],
        "validation": {},
    }

    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

        transformers: list[tuple[str, Any, list[str]]] = []
        if num_cols:
            transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
        if cat_cols:
            for c in cat_cols:
                X[c] = X[c].astype("string").fillna("(missing)").astype(str)
            transformers.append(("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="(missing)")),
                ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]), cat_cols))
        prep = ColumnTransformer(transformers=transformers, remainder="drop")
        encoded_feature_names = num_cols + cat_cols

        n_repeats = 2
        if is_classification:
            le = LabelEncoder()
            y_enc = le.fit_transform(y_raw.astype(str))
            class_counts = np.bincount(y_enc)
            if len(class_counts) < 2 or min(class_counts) < 3:
                return {"available": False, "status": "skipped", "reason": "insufficient minority class support"}
            strat = y_enc if min(class_counts) >= 4 else None
            X_train, X_val, y_train, y_val = (
                train_test_split(X, y_enc, test_size=0.25, random_state=42, stratify=strat)
                if len(X) >= 40 else (X, X, y_enc, y_enc)
            )
            clf = Pipeline([
                ("prep", prep),
                ("model", RandomForestClassifier(n_estimators=35, max_depth=6, random_state=42, class_weight="balanced", n_jobs=1)),
            ])
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)
            res["validation"]["split"] = "holdout_25pct" if len(X) >= 40 else "in_sample"
            res["validation"]["f1_weighted"] = round(float(f1_score(y_val, y_pred, average="weighted", zero_division=0)), 4)
            if len(le.classes_) == 2 and hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_val)[:, 1]
                if len(np.unique(y_val)) == 2:
                    res["validation"]["roc_auc"] = round(float(roc_auc_score(y_val, probs)), 4)
                    res["validation"]["pr_auc"] = round(float(average_precision_score(y_val, probs)), 4)
                res["validation"]["baseline_positive_rate"] = round(float(np.mean(y_enc == 1)), 4)
                res["positive_class"] = str(le.classes_[1])
            model_pipe = clf
        else:
            y_float = y_raw.to_numpy(dtype=float)
            X_train, X_val, y_train, y_val = (
                train_test_split(X, y_float, test_size=0.25, random_state=42)
                if len(X) >= 40 else (X, X, y_float, y_float)
            )
            reg = Pipeline([
                ("prep", prep),
                ("model", RandomForestRegressor(n_estimators=35, max_depth=6, random_state=42, n_jobs=1)),
            ])
            reg.fit(X_train, y_train)
            y_pred = reg.predict(X_val)
            res["validation"]["split"] = "holdout_25pct" if len(X) >= 40 else "in_sample"
            res["validation"]["r2"] = round(float(r2_score(y_val, y_pred)), 4)
            res["validation"]["mae"] = round(float(mean_absolute_error(y_val, y_pred)), 4)
            model_pipe = reg

        val_r2 = res["validation"].get("r2")
        val_auc = res["validation"].get("roc_auc")
        if (not is_classification and val_r2 is not None and float(val_r2) < 0.15) or (
            is_classification and val_auc is not None and float(val_auc) < 0.60
        ):
            res["suppressed"] = True
            res["model_quality_tag"] = "low_explanatory_power"
            res["available"] = False
            res["features"] = []
            res["status"] = "insufficient_signal"
            if not is_classification and val_r2 is not None:
                res["reason"] = (
                    f"No statistically significant predictive relationship found (Holdout R² = {float(val_r2):.3f} < 0.15); "
                    "metric variance is driven by unmeasured operational factors."
                )
            else:
                res["reason"] = (
                    f"No statistically significant predictive relationship found (Holdout ROC-AUC = {float(val_auc):.3f} < 0.60); "
                    "metric variance is driven by unmeasured operational factors."
                )
        else:
            res["model_quality_tag"] = "acceptable"
            perm = permutation_importance(model_pipe, X_val, y_val, n_repeats=n_repeats, random_state=42, n_jobs=1)
            importances = pd.DataFrame({
                "feature": X.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
                "importance_ci_lower": perm.importances_mean - 1.96 * perm.importances_std / np.sqrt(n_repeats),
                "importance_ci_upper": perm.importances_mean + 1.96 * perm.importances_std / np.sqrt(n_repeats),
            }).sort_values("importance_mean", ascending=False).head(max_features)

            for _, row in importances.iterrows():
                res["features"].append({
                    "feature": str(row["feature"]),
                    "importance": float(row["importance_mean"]),
                    "importance_std": float(row["importance_std"]),
                    "ci_lower": float(row["importance_ci_lower"]),
                    "ci_upper": float(row["importance_ci_upper"]),
                    "method": "permutation_importance_clf" if is_classification else "permutation_importance_rf",
                })
            res["available"] = bool(res["features"])
    except ImportError as exc:
        res["status"] = "skipped"
        res["reason"] = f"scikit-learn unavailable ({exc})"
    except Exception as exc:
        res["status"] = "failed"
        res["reason"] = f"Driver importance failed ({type(exc).__name__}: {exc})"

    # Mutual Information fallback only if RF produced no features and signal wasn't suppressed
    if not res["features"] and not res.get("suppressed"):
        try:
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            X_enc = X.copy()
            for col in num_cols:
                med = float(X_enc[col].median()) if X_enc[col].notna().any() else 0.0
                X_enc[col] = X_enc[col].fillna(med if math.isfinite(med) else 0.0)
            for col in cat_cols:
                X_enc[col] = X_enc[col].astype("category").cat.codes.astype(float)
            if is_classification:
                y_mi = y_raw.astype("category").cat.codes.to_numpy()
                mi = mutual_info_classif(X_enc, y_mi, random_state=42)
                method_name = "mutual_info_classification"
            else:
                mi = mutual_info_regression(X_enc, y_raw.to_numpy(dtype=float), random_state=42)
                method_name = "mutual_info_regression"
            mi_df = pd.DataFrame({"feature": X_enc.columns, "mi_score": mi}).sort_values("mi_score", ascending=False).head(max_features)
            for _, row in mi_df.iterrows():
                res["features"].append({
                    "feature": str(row["feature"]),
                    "importance": float(row["mi_score"]),
                    "method": method_name,
                })
            res["available"] = bool(res["features"])
            if res["available"] and res.get("status") == "failed":
                res["status"] = "fallback_mi"
        except Exception as exc:
            res["mi_error"] = f"{type(exc).__name__}: {exc}"

    if res.get("suppressed"):
        return res
    return res if res["features"] else {"available": False, "status": res.get("status", "skipped"), "reason": res.get("reason", "no features computed")}


# --------------------------------------------------------------------------------------
# Time-series forecasting with confidence intervals
# --------------------------------------------------------------------------------------
def forecast_timeseries(ts: dict[str, Any], f: Fields, horizon: int = 3) -> dict[str, Any]:
    """Generate forecasts using Holt-Winters Exponential Smoothing with holdout backtest & 95% CIs.

    Falls back cleanly to linear trend with prediction intervals when statsmodels is unavailable or diverges.
    """
    if not ts.get("available") or ts.get("series") is None:
        return {"available": False}

    series = ts["series"]
    if len(series) < 8:
        return {"available": False, "reason": "insufficient history"}

    # Use complete periods only
    complete = series[~series["excluded_from_growth"]]
    if len(complete) < 6:
        return {"available": False, "reason": "insufficient complete periods"}

    y = complete["value"].astype(float).to_numpy()
    grain = ts.get("grain", "M")
    res: dict[str, Any] = {"available": False, "grain": grain, "horizon": horizon, "method": "naive", "forecast": [], "warnings": []}

    seasonal_periods = 12 if grain == "M" else (52 if grain == "W" else 0)
    use_seasonal = len(y) >= 2 * seasonal_periods and seasonal_periods > 0

    rmse_val: float | None = None

    def _fit_hw(train_y: np.ndarray, h: int, *, allow_seasonal: bool) -> tuple[np.ndarray, float]:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(
            train_y,
            trend="add",
            seasonal="add" if allow_seasonal else None,
            seasonal_periods=seasonal_periods if allow_seasonal else None,
        )
        fitted = model.fit()
        fc = fitted.forecast(h)
        resid = np.asarray(train_y, dtype=float) - np.asarray(fitted.fittedvalues, dtype=float)
        resid = resid[np.isfinite(resid)]
        resid_sigma = (
            float(np.std(resid, ddof=1)) if len(resid) >= 2
            else float(np.sqrt(np.mean(resid ** 2))) if len(resid) == 1
            else 0.0
        )
        return np.asarray(fc, dtype=float), resid_sigma

    # Out-of-sample holdout validation when sufficient complete periods exist
    if len(y) >= 8:
        holdout = min(3, max(1, len(y) // 5))
        y_train, y_test = y[:-holdout], y[-holdout:]
        hw_val_ok = False
        try:
            val_pred, _ = _fit_hw(y_train, holdout, allow_seasonal=bool(len(y_train) >= 2 * seasonal_periods and seasonal_periods > 0))
            hw_val_ok = bool(np.all(np.isfinite(val_pred)))
        except Exception:
            hw_val_ok = False
        if not hw_val_ok and len(y_train) >= 3:
            x_tr = np.arange(len(y_train))
            x_te = np.arange(len(y_train), len(y))
            lr_v = sps.linregress(x_tr, y_train) if sps is not None else None
            val_pred = lr_v.slope * x_te + lr_v.intercept if lr_v is not None else np.repeat(float(np.mean(y_train)), holdout)
        if hw_val_ok or len(y_train) >= 3:
            err = y_test - val_pred
            rmse_val = float(np.sqrt(np.mean(err ** 2)))
            mae_val = float(np.mean(np.abs(err)))
            nz = np.abs(y_test) > 1e-9
            mape_val = float(np.mean(np.abs(err[nz] / y_test[nz]))) if np.any(nz) else None
            res["validation"] = {
                "holdout_periods": int(holdout),
                "rmse": round(rmse_val, 4),
                "mae": round(mae_val, 4),
                "mape": round(mape_val, 4) if mape_val is not None else None,
            }

    diffs = np.diff(y)
    diffs = diffs[np.isfinite(diffs)]
    sigma_diff = (
        float(np.std(diffs, ddof=1)) if len(diffs) >= 2
        else float(abs(diffs[0])) if len(diffs) == 1
        else 0.0
    )
    sigma_y = float(np.std(y, ddof=1)) if len(y) >= 2 else 0.0
    mape_positive = bool(((res.get("validation") or {}).get("mape") or 0.0) > 0.0)
    non_negative_series = bool(len(y) and float(np.min(y)) >= 0.0)

    hw_ok = False
    try:
        forecast, resid_sigma = _fit_hw(y, horizon, allow_seasonal=use_seasonal)
        if np.all(np.isfinite(forecast)):
            sigma = max(resid_sigma, float(rmse_val or 0.0))
            if mape_positive or sigma_y > 0.0:
                vol_floor = max(
                    sigma_diff * 0.25,
                    sigma_y * 0.15,
                    abs(float(np.mean(y))) * 0.01 if mape_positive else 0.0,
                    1e-6 if mape_positive else 0.0,
                )
                sigma = max(sigma, vol_floor)
            for i in range(horizon):
                val = float(forecast[i])
                margin = 1.96 * sigma * math.sqrt(i + 1)
                ci_lo = val - margin
                ci_hi = val + margin
                if mape_positive and not (ci_lo < val < ci_hi):
                    fallback_margin = max(abs(val) * 0.02, 1e-3) * math.sqrt(i + 1)
                    ci_lo = val - fallback_margin
                    ci_hi = val + fallback_margin
                if non_negative_series:
                    val = max(0.0, val)
                    ci_lo = max(0.0, ci_lo)
                    ci_hi = max(ci_hi, val)
                res["forecast"].append({
                    "period": f"Forecast +{i + 1}{grain}",
                    "value": val,
                    "ci_lower": ci_lo,
                    "ci_upper": ci_hi,
                    "method": "Holt-Winters",
                })
            res["method"] = "Holt-Winters"
            res["model_params"] = {"trend": "add", "seasonal": "add" if use_seasonal else None}
            res["available"] = True
            hw_ok = True
    except ImportError:
        res["warnings"].append("statsmodels unavailable; used OLS linear trend forecast.")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        res["warnings"].append(f"Holt-Winters fit unstable ({type(exc).__name__}); used linear trend fallback.")

    if not hw_ok and sps is not None:
        try:
            x = np.arange(len(y))
            lr = sps.linregress(x, y)
            if lr is not None and math.isfinite(lr.slope):
                future_x = np.arange(len(y), len(y) + horizon)
                forecast_vals = lr.slope * future_x + lr.intercept
                y_pred = lr.slope * x + lr.intercept
                rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
                if mape_positive or sigma_y > 0.0:
                    rmse = max(rmse, float(rmse_val or 0.0), sigma_diff * 0.25, sigma_y * 0.15)
                denom = max(1e-9, float(np.sum((x - x.mean()) ** 2)))
                se = rmse * np.sqrt(1 + 1 / len(y) + (future_x - x.mean()) ** 2 / denom)
                for i in range(horizon):
                    val = float(forecast_vals[i])
                    margin = max(1.96 * float(se[i]), abs(val) * 0.01 if mape_positive else 0.0)
                    ci_lo = float(val - margin)
                    ci_hi = float(val + margin)
                    if non_negative_series:
                        val = max(0.0, val)
                        ci_lo = max(0.0, ci_lo)
                        ci_hi = max(ci_hi, val)
                    res["forecast"].append({
                        "period": f"Forecast +{i + 1}{grain}",
                        "value": val,
                        "ci_lower": ci_lo,
                        "ci_upper": ci_hi,
                        "method": "linear_trend",
                    })
                res["method"] = "linear_trend_with_CI"
                res["r2"] = float(lr.rvalue ** 2)
                res["trend_p_value"] = float(lr.pvalue)
                res["available"] = True
        except Exception as exc:
            res["warnings"].append(f"Linear trend forecast failed ({type(exc).__name__}: {exc}).")

    if not res["forecast"]:
        return {"available": False, "warnings": res.get("warnings", [])}
    ci_ratios = [
        (float(pt["ci_upper"]) - float(pt["ci_lower"])) / max(abs(float(pt["value"])), 1e-9)
        for pt in res["forecast"]
    ]
    max_ci_ratio = max(ci_ratios) if ci_ratios else 0.0
    res["ci_width_ratio_max"] = round(max_ci_ratio, 4)
    if max_ci_ratio > 1.0:
        res["suppressed"] = True
        res["suppression_reason"] = (
            f"Forecast suppressed from executive reporting: 95% confidence interval width "
            f"exceeds 100% of point estimate ({max_ci_ratio:.0%})."
        )
        res["warnings"].append(res["suppression_reason"])
    return res


# --------------------------------------------------------------------------------------
# Customers: RFM, repeat rate, cohorts
# --------------------------------------------------------------------------------------
def customer_analysis(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False}
    if not (f.entity and f.date and f.metric and f.metric_agg == "sum"):
        return out
    missing_entity_rows = int(df[f.entity].isna().sum())
    missing_entity_rate = missing_entity_rows / max(1, len(df))
    identified_entities = int(df[f.entity].nunique(dropna=True))
    missing_entity_metric = float(pd.to_numeric(df.loc[df[f.entity].isna(), f.metric], errors="coerce").sum(min_count=1))
    total_metric = float(pd.to_numeric(df[f.metric], errors="coerce").sum(min_count=1))
    missing_entity_metric_rate = missing_entity_metric / total_metric if pd.notna(missing_entity_metric) and total_metric else None
    if identified_entities < 100:
        out.update(hard_block=True, block_reason=(
            f"{entity_label(f.entity, False)} segmentation is blocked because only {identified_entities:,} distinct non-null {f.entity} values are available; "
            "at least 100 are required for stable segmentation."
        ), missing_entity_rows=missing_entity_rows, missing_entity_rate=missing_entity_rate,
            identified_entities=identified_entities, missing_entity_metric=missing_entity_metric,
            missing_entity_metric_rate=missing_entity_metric_rate)
        return out
    cols = list(dict.fromkeys([f.entity, f.date, f.metric] + ([f.order] if f.order else [])))
    d = df[cols].dropna(subset=[f.entity, f.date])
    if d[f.entity].nunique() < 30:
        return out
    freq_src = (
        d.groupby(f.entity)[f.order].nunique()
        if (f.order and f.order != f.entity)
        else d.groupby(f.entity).size()
    )
    snap = d[f.date].max() + pd.Timedelta(days=1)
    c = pd.DataFrame({
        "recency_days": (snap - d.groupby(f.entity)[f.date].max()).dt.days,
        "frequency": freq_src,
        "monetary": d.groupby(f.entity)[f.metric].sum(),
    }).dropna()
    n = len(c)
    out.update(available=True, customers=int(n), snapshot=str(snap.date()),
               missing_entity_rows=missing_entity_rows, missing_entity_rate=missing_entity_rate,
               identified_entities=identified_entities, missing_entity_metric=missing_entity_metric,
               missing_entity_metric_rate=missing_entity_metric_rate,
               total_metric=total_metric)
    out["repeat_rate"] = float((c["frequency"] >= 2).mean())
    ms = c["monetary"].sort_values(ascending=False)
    pos_total = float(ms[ms > 0].sum())
    out["top10pct_revenue_share"] = float(ms.head(max(1, int(n * 0.1))).sum() / pos_total) if pos_total > 0 else None
    out["avg_orders_per_customer"] = float(c["frequency"].mean())
    out["avg_value_per_customer"] = float(c["monetary"].mean())

    def qscore(s: pd.Series, higher_better: bool) -> pd.Series:
        r = s.rank(method="first", ascending=higher_better)
        return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    c["R"] = qscore(c["recency_days"], higher_better=False)          # smaller recency -> higher score
    freq = pd.to_numeric(c["frequency"], errors="coerce").fillna(0)
    c["F"] = np.select([freq >= 4, freq == 3, freq == 2], [5, 4, 3], 1)
    out["frequency_scoring"] = "explicit domain thresholds (1->1, 2->3, 3->4, 4+->5)"
    c["M"] = qscore(c["monetary"], higher_better=True)
    R, F, M = c["R"], c["F"], c["M"]
    is_repeat = freq >= 2
    c["segment"] = np.select(
        [
            is_repeat & (R >= 4) & (F >= 4),
            is_repeat & (R >= 3) & (F >= 3),
            (~is_repeat) & (R >= 4) & (M <= 3),
            (~is_repeat) & (R >= 3),
            (R <= 2) & (is_repeat | (M >= 4)),
            (~is_repeat) & (R <= 2) & (M <= 3),
        ],
        ["Champions", "Loyal", "New Customers", "Promising", "At Risk", "Hibernating"],
        default="Promising",
    )
    seg = c.groupby("segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                                   avg_recency_days=("recency_days", "mean"), avg_orders=("frequency", "mean"),
                                   avg_value=("monetary", "mean"))
    seg["customer_share"] = seg["customers"] / n
    seg["revenue_share"] = seg["revenue"] / seg["revenue"].sum() if seg["revenue"].sum() else np.nan
    order = ["Champions", "Loyal", "New Customers", "Promising", "At Risk", "Hibernating"]
    out["segments"] = seg.reindex([s for s in order if s in seg.index])
    out["scores"] = c

    # cohort retention (first purchase month -> activity N months later), capped at 12x12
    try:
        dd = d.assign(_m=d[f.date].dt.to_period("M"))
        first = dd.groupby(f.entity)["_m"].min().rename("cohort")
        dd = dd.join(first, on=f.entity)
        dd["age"] = (dd["_m"] - dd["cohort"]).apply(lambda x: x.n)
        # Preserve every observed cohort; the workbook/report should not hide
        # older cohorts merely because the display once used a 12-row window.
        cohorts = sorted(dd["cohort"].unique())
        dd = dd[dd["cohort"].isin(cohorts) & (dd["age"] <= 11)]
        sizes = dd[dd["age"] == 0].groupby("cohort")[f.entity].nunique()
        act = dd.groupby(["cohort", "age"])[f.entity].nunique().unstack(fill_value=0)
        ret = act.div(sizes, axis=0)
        # a cell is only meaningful if that calendar month is complete in the data
        last_complete = d[f.date].max().to_period("M")
        if d[f.date].max().day < d[f.date].max().days_in_month - 2:
            last_complete = last_complete - 1
        for coh in ret.index:
            for age in ret.columns:
                if coh + int(age) > last_complete:
                    ret.loc[coh, age] = np.nan
        if len(ret) >= 3 and sizes.sum() >= 100:
            ret.index = [str(i) for i in ret.index]
            out["cohort_retention"] = ret
            out["cohort_sizes"] = sizes.rename(index=str)
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------------------
# Senior concentration, basket, and subscription modules
# --------------------------------------------------------------------------------------
def whale_core_split(df: pd.DataFrame, f: Fields) -> pd.DataFrame:
    """Profile concentration at entity grain when available, otherwise row grain."""
    if not f.metric or f.metric not in df.columns:
        return pd.DataFrame()
    values = pd.to_numeric(df[f.metric], errors="coerce")
    if f.entity and f.entity in df.columns:
        work = pd.DataFrame({"entity": df[f.entity], "metric": values}).dropna(subset=["entity", "metric"])
        grouped = work.groupby("entity", sort=False)["metric"].sum(min_count=1).dropna()
        grain = "identified entities"
    else:
        grouped = values.dropna().reset_index(drop=True)
        grain = "records"
    grouped = pd.to_numeric(grouped, errors="coerce").dropna()
    if len(grouped) < 20:
        return pd.DataFrame()
    skew = float(grouped.skew())
    sorted_values = grouped.sort_values(ascending=False, kind="stable")
    top1_n = max(1, int(math.ceil(len(sorted_values) * 0.01)))
    top5_n = max(top1_n, int(math.ceil(len(sorted_values) * 0.05)))
    total = float(sorted_values.sum())
    positive_total = float(sorted_values[sorted_values > 0].sum())
    top1_share = float(sorted_values.head(top1_n).clip(lower=0).sum() / positive_total) if positive_total else 0.0
    if not (skew > 3.0 or top1_share > 0.15):
        return pd.DataFrame()

    def result_row(name: str, series: pd.Series) -> dict[str, Any]:
        return {
            "cohort": name, "entities_or_records": int(len(series)),
            "share_of_population": float(len(series) / len(sorted_values)),
            "metric_total": float(series.sum()),
            "share_of_positive_metric": float(series.clip(lower=0).sum() / positive_total) if positive_total else None,
            "mean_metric": float(series.mean()) if len(series) else None,
            "grain": grain, "skewness": skew, "population_metric_total": positive_total if positive_total else total,
        }
    return pd.DataFrame([
        result_row("Top 1%", sorted_values.head(top1_n)),
        result_row("Top 5% (inclusive)", sorted_values.head(top5_n)),
        result_row("Remaining 95%", sorted_values.iloc[top5_n:]),
    ])


# Codes/labels that are charges or bookkeeping lines, never products a customer chose to put in a basket.
# Unambiguous multi-letter markers only. Single letters (M, S, D, B) are legitimate item codes elsewhere (clothing sizes),
# so those lines are caught by their LABEL ("Manual", "Discount", "Samples", "Adjust bad debt") instead of their code.
_NON_ITEM_CODES = frozenset({"POST", "DOT", "AMAZONFEE", "BANK CHARGES", "ADJUST", "ADJUST2", "CRUK",
                             "TEST001", "TEST002", "MANUAL", "CARRIAGE", "SHIPPING", "POSTAGE"})
_NON_ITEM_LABEL = re.compile(r"\b(?:postage|carriage|shipping|freight|manual|bank charges?|amazon fee|adjust(?:ment)?|discount|commission|samples?|test)\b", re.I)


def basket_support_floor(basket_count: int) -> int:
    """Minimum co-occurrence count for a pair to be reported: max(30, 0.1% of baskets)."""
    return max(30, int(math.ceil(0.001 * max(0, int(basket_count)))))


def _same_item_family(item_a: str, item_b: str) -> bool:
    """True when two items are variants of one base item (suffix letter, adjacent numeric code, near-identical label)."""
    code_a, _, label_a = item_a.partition(" — ")
    code_b, _, label_b = item_b.partition(" — ")
    code_a, code_b = code_a.strip(), code_b.strip()
    stem_a, stem_b = re.fullmatch(r"(.+\d)([A-Za-z])", code_a), re.fullmatch(r"(.+\d)([A-Za-z])", code_b)
    if stem_a and stem_b and stem_a.group(1).casefold() == stem_b.group(1).casefold() and stem_a.group(2).casefold() != stem_b.group(2).casefold():
        return True
    if code_a.isdigit() and code_b.isdigit() and len(code_a) >= 5 and len(code_a) == len(code_b) and abs(int(code_a) - int(code_b)) <= 5:
        return True                      # adjacent codes (22879 / 22880) are colourways of one design
    tokens_a, tokens_b = set(re.findall(r"[a-z0-9]+", label_a.casefold())), set(re.findall(r"[a-z0-9]+", label_b.casefold()))
    if len(tokens_a) >= 3 and len(tokens_b) >= 3:
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b) >= 0.5
    return False


MAX_BASKET_VOCABULARY = 250
MAX_ITEMS_PER_BASKET = 50


def _bound_basket_items(baskets: Any) -> list[list[str]]:
    """Keep the most frequent items and bound each basket before pair enumeration."""
    item_counts: dict[str, int] = {}
    for basket in baskets:
        for item in basket:
            item_counts[item] = item_counts.get(item, 0) + 1
    vocabulary = sorted(item_counts, key=lambda item: (-item_counts[item], item))[:MAX_BASKET_VOCABULARY]
    allowed = set(vocabulary)
    return [
        sorted(
            (item for item in basket if item in allowed),
            key=lambda item: (-item_counts[item], item),
        )[:MAX_ITEMS_PER_BASKET]
        for basket in baskets
    ]


def basket_pairs(df: pd.DataFrame, f: Fields, *, top_n: int = 25) -> pd.DataFrame:
    """Calculate bounded item co-occurrence metrics from detected transaction fields.

    Noise controls: charge/bookkeeping lines are dropped before baskets are formed; a pair must co-occur in at least
    ``basket_support_floor`` baskets (max(30, 0.1% of baskets)); variants of one base item are never paired.
    Pair enumeration is limited to the 250 most frequent items and 50 items per basket.
    """
    if not (f.entity and f.date and f.entity in df and f.date in df):
        return pd.DataFrame()
    item_terms = {"product", "item", "sku", "article", "service", "offering", "asset", "stock", "inventory"}
    candidates = []
    for column in df.columns:
        if column in {f.entity, f.date, f.order, f.metric}:
            continue
        tokens = _semantic_name_tokens(column)
        role = classify_column_role(str(column), df[column].dropna().head(50).tolist(), str(df[column].dtype))
        if tokens.intersection(item_terms) and role in {"identifier", "categorical"}:
            candidates.append(column)
    if not candidates:
        return pd.DataFrame()
    item_col = candidates[0]
    label_column, item_labels = _entity_label_lookup(df, item_col)
    transaction_key = f.order if f.order and f.order in df else None
    columns = [f.entity, f.date, item_col] + ([transaction_key] if transaction_key else [])
    transactions = df[columns].dropna(subset=[f.entity, f.date, item_col]).copy()
    if transactions.empty:
        return pd.DataFrame()
    _codes = transactions[item_col].astype(str).str.strip().str.upper()
    _keep = ~_codes.isin(_NON_ITEM_CODES)
    if label_column and item_labels:
        _labels = transactions[item_col].astype(str).map(lambda value: item_labels.get(str(value), ""))
        _keep &= ~_labels.str.contains(_NON_ITEM_LABEL, na=False)
    transactions = transactions[_keep]
    if transactions.empty:
        return pd.DataFrame()
    if label_column and item_labels:
        transactions[item_col] = transactions[item_col].map(
            lambda value: f"{value} — {item_labels.get(str(value), '')}".rstrip(" —")
        )
    if transaction_key:
        baskets = transactions.groupby(transaction_key, sort=False)[item_col].agg(lambda values: sorted(set(map(str, values))))
    else:
        # With no explicit transaction key, exact entity/timestamp pairs are the
        # narrowest defensible observed basket grain; do not merge across dates.
        baskets = transactions.groupby([f.entity, f.date], sort=False)[item_col].agg(
            lambda values: sorted(set(map(str, values)))
        )
    basket_count = int(len(baskets))
    if basket_count < 2:
        return pd.DataFrame()
    bounded_baskets = _bound_basket_items(baskets)
    item_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}
    for basket in bounded_baskets:
        for item in basket:
            item_counts[item] = item_counts.get(item, 0) + 1
        for pair in combinations(basket, 2):
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
    rows = []
    for (item_a, item_b), count in pair_counts.items():
        support = count / basket_count
        support_a, support_b = item_counts[item_a] / basket_count, item_counts[item_b] / basket_count
        lift = support / (support_a * support_b) if support_a and support_b else 0.0
        # One-off pairs are noisy. Keep pairs only when they clear the
        # documented minimum support or have at least ten observed baskets.
        if lift <= 1.0 or count < basket_support_floor(basket_count):
            continue
        if _same_item_family(item_a, item_b):
            continue
        rows.append({
            "item_a": item_a, "item_b": item_b, "cooccurrence_count": count,
            "support": support, "confidence_a_to_b": count / item_counts[item_a],
            "confidence_b_to_a": count / item_counts[item_b], "lift": lift,
            "transaction_count": basket_count,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["lift", "support", "cooccurrence_count"], ascending=False, kind="stable"
    ).head(top_n).reset_index(drop=True)


def subscription_revenue_bridge(df: pd.DataFrame, f: Fields, domain: str) -> pd.DataFrame:
    """Monthly entity revenue movement; only routed for detected SaaS/subscription data."""
    domain_key = re.sub(r"[^a-z0-9]+", "_", domain.casefold()).strip("_")
    if not any(token in domain_key for token in ("saas", "subscription")) or not (f.entity and f.date and f.metric):
        return pd.DataFrame()
    work = df[[f.entity, f.date, f.metric]].dropna(subset=[f.entity, f.date]).copy()
    work["_period"] = work[f.date].dt.to_period("M")
    values = pd.to_numeric(work[f.metric], errors="coerce")
    monthly = work.assign(_value=values).groupby(["_period", f.entity], observed=True)["_value"].sum(min_count=1).unstack(fill_value=0)
    if monthly.empty:
        return pd.DataFrame()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"), fill_value=0)
    rows = []
    previous = pd.Series(0.0, index=monthly.columns)
    for period, current in monthly.iterrows():
        aligned_previous = previous.reindex(current.index, fill_value=0)
        new = float(current[(aligned_previous == 0) & (current > 0)].sum())
        expansion = float((current - aligned_previous)[(current > aligned_previous) & (aligned_previous > 0)].sum())
        contraction = float((current - aligned_previous)[(current < aligned_previous) & (current > 0)].sum())
        churned = float(-aligned_previous[(aligned_previous > 0) & (current == 0)].sum())
        retained_opening = float(aligned_previous[aligned_previous > 0].sum())
        rows.append({
            "period": str(period), "opening_mrr": float(aligned_previous.sum()), "new_mrr": new,
            "expansion_mrr": expansion, "contraction_mrr": contraction, "churned_mrr": churned,
            "closing_mrr": float(current.sum()),
            "logo_retention": float((current > 0).sum() / max(1, (aligned_previous > 0).sum())),
            "net_revenue_retention": float(current[aligned_previous > 0].sum() / retained_opening) if retained_opening else None,
        })
        previous = current
    return pd.DataFrame(rows)


def classification_modules(
    df: pd.DataFrame,
    f: Fields,
    semantic_profile: dict[str, Any] | None = None,
) -> tuple[str | None, Any, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build event-rate, association, and score-decile tables from a detected binary target."""
    profile_columns = {
        str(column.get("name")): str(column.get("role") or "").casefold()
        for column in (semantic_profile or {}).get("columns", []) if isinstance(column, dict)
    }
    target_terms = {"target", "outcome", "event", "label", "class", "churn", "fraud", "default", "attrition"}
    target_column = None
    positive_value: Any = None
    for column in df.columns:
        values = df[column].dropna()
        if values.nunique() != 2:
            continue
        roles = {token for token in re.findall(r"[a-z0-9]+", profile_columns.get(str(column), ""))}
        if not (_semantic_name_tokens(column).intersection(target_terms) or roles.intersection({"target", "outcome", "event", "binary_target", "class_label"})):
            continue
        target_column = str(column)
        observed = list(values.unique())
        if pd.api.types.is_bool_dtype(values.dtype):
            positive_value = True
        elif pd.api.types.is_numeric_dtype(values.dtype):
            positive_value = max(observed)
        else:
            normalized = {str(value).casefold(): value for value in observed}
            positive_value = next(
                (normalized[token] for token in ("yes", "true", "positive", "event", "churned", "fraud", "default", "1") if token in normalized),
                sorted(observed, key=lambda value: str(value).casefold())[-1],
            )
        break
    if not target_column:
        empty = pd.DataFrame()
        return None, None, empty, empty.copy(), empty.copy()

    target = df[target_column].eq(positive_value)
    usable = target.notna() & df[target_column].notna()
    event_rate = float(target.loc[usable].mean()) if usable.any() else None
    segment_rows: list[dict[str, Any]] = []
    association_rows: list[dict[str, Any]] = []
    candidate_dims = list(dict.fromkeys([*f.dims, *df.columns]))
    for column in candidate_dims:
        if column not in df.columns or column == target_column or is_sensitive(str(column)):
            continue
        values = df[column]
        role = classify_column_role(str(column), values.dropna().head(100).tolist(), str(values.dtype))
        if role in {"identifier", "free_text", "internal_metadata", "sensitive", "pii", "datetime"}:
            continue
        n_values = int(values.dropna().nunique())
        if n_values < 2 or n_values > 50:
            continue
        valid = df.loc[usable & values.notna(), [column]].copy()
        valid["_event"] = target.loc[valid.index].astype(int)
        if not valid.empty:
            grouped = valid.groupby(column, dropna=True, observed=True)["_event"].agg(["size", "sum", "mean"])
            for segment, row in grouped.sort_values("size", ascending=False).head(10).iterrows():
                segment_rows.append({
                    "target": target_column, "event_value": str(positive_value), "dimension": str(column),
                    "segment": str(segment), "rows": int(row["size"]), "events": int(row["sum"]),
                    "event_rate": float(row["mean"]), "baseline_event_rate": event_rate,
                    "lift": float(row["mean"] / event_rate) if event_rate else None,
                })
        if sps is not None and len(valid) >= 2:
            try:
                contingency = pd.crosstab(values.loc[usable], target.loc[usable])
                if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
                    chi2 = float(sps.chi2_contingency(contingency, correction=False)[0])
                    n_obs = float(contingency.to_numpy().sum())
                    rows_n, cols_n = contingency.shape
                    phi2 = chi2 / n_obs
                    correction = ((cols_n - 1) * (rows_n - 1)) / max(n_obs - 1, 1)
                    phi2_corrected = max(0.0, phi2 - correction)
                    rows_corrected = rows_n - ((rows_n - 1) ** 2) / max(n_obs - 1, 1)
                    cols_corrected = cols_n - ((cols_n - 1) ** 2) / max(n_obs - 1, 1)
                    denom = min(cols_corrected - 1, rows_corrected - 1)
                    association_rows.append({
                        "target": target_column, "dimension": str(column), "cramers_v": math.sqrt(phi2_corrected / denom) if denom > 0 else 0.0,
                        "rows": int(n_obs), "segments": int(rows_n),
                    })
            except (ValueError, ZeroDivisionError):
                continue

    score_terms = {"risk", "propensity", "probability", "score", "prediction"}
    score_column = next((
        column for column in df.columns
        if column != target_column and pd.api.types.is_numeric_dtype(df[column])
        and df[column].nunique(dropna=True) >= 10
        and _semantic_name_tokens(column).intersection(score_terms)
    ), None)
    decile_rows: list[dict[str, Any]] = []
    if score_column and event_rate is not None:
        work = pd.DataFrame({"score": pd.to_numeric(df[score_column], errors="coerce"), "event": target.astype(float)}).dropna()
        if len(work) >= 10:
            work["decile"] = pd.qcut(work["score"].rank(method="first"), q=min(10, len(work)), labels=False) + 1
            grouped = work.groupby("decile", observed=True)["event"].agg(["size", "sum", "mean"])
            for decile, row in grouped.sort_index(ascending=False).iterrows():
                decile_rows.append({
                    "score": str(score_column), "decile": int(decile), "rows": int(row["size"]),
                    "events": int(row["sum"]), "event_rate": float(row["mean"]),
                    "baseline_event_rate": event_rate, "lift": float(row["mean"] / event_rate) if event_rate else None,
                })
    return (
        target_column, positive_value, pd.DataFrame(segment_rows),
        pd.DataFrame(association_rows).sort_values("cramers_v", ascending=False).reset_index(drop=True) if association_rows else pd.DataFrame(),
        pd.DataFrame(decile_rows),
    )


# --------------------------------------------------------------------------------------
# Orchestrated analysis + insights
# --------------------------------------------------------------------------------------
@dataclass
class Analysis:
    fields: Fields
    n_rows: int
    n_cols: int
    sampled: bool
    kpis: list[dict[str, Any]]
    timeseries: dict[str, Any]
    segments: list[dict[str, Any]]
    cross: dict[str, Any] | None
    dist: dict[str, Any]
    corr: dict[str, Any]
    customers: dict[str, Any]
    missing: pd.DataFrame
    insights: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    notes: list[str]
    totals: dict[str, Any]
    metric_block_reason: str | None = None
    whale_vs_core: pd.DataFrame = field(default_factory=pd.DataFrame)
    basket_analysis: pd.DataFrame = field(default_factory=pd.DataFrame)
    recurring_revenue_bridge: pd.DataFrame = field(default_factory=pd.DataFrame)
    classification_target: str | None = None
    classification_positive_value: Any = None
    classification_segments: pd.DataFrame = field(default_factory=pd.DataFrame)
    association_ranking: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_decile_lift: pd.DataFrame = field(default_factory=pd.DataFrame)
    hypothesis_tests: dict[str, Any] = field(default_factory=dict)
    feature_importance: dict[str, Any] = field(default_factory=dict)
    target_drivers: dict[str, Any] = field(default_factory=dict)
    forecast: dict[str, Any] = field(default_factory=dict)
    analyzed_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    hints: dict[str, Any] = field(default_factory=dict)


def _kpi(key: str, name: str, value: Any, display: str, definition: str, formula: str, source: str, unit: str = "", grain: str = "") -> dict[str, Any]:
    return {"key": key, "name": name, "value": value, "display": display, "unit": unit,
            "definition": definition, "formula": formula, "source_columns": source, "grain": grain}


def analyze(
    df: pd.DataFrame,
    hints: dict[str, Any] | None = None,
    *,
    sampled: bool = False,
    semantic_profile: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
    raw_status_counts: dict[str, int] | None = None,
    skip_customer_rfm: bool = False,
) -> Analysis:
    f, df = detect_fields(df, hints, semantic_profile=semantic_profile, metric_verification=metric_verification)
    profile_columns: dict[str, dict[str, Any]] = {}
    for col in (semantic_profile or {}).get("columns", []):
        if isinstance(col, dict) and col.get("name"):
            cname = str(col["name"])
            profile_columns[cname] = col
            profile_columns.setdefault(cname.casefold(), col)
    n = len(df)
    notes = list(f.notes)
    if sampled:
        notes.append("The analysis table exceeded the in-memory analysis limit; a repeatable bounded sample was analysed. Detailed totals are sample estimates; pipeline totals remain full-table DuckDB results.")
    ml = label(f.metric) if f.metric else "Records"
    mlp = phrase_label(f.metric) if f.metric else "records"
    grain_txt = f"one row per {entity_label(f.order, False).lower() if f.order else 'record'}"

    # ---- missingness ---------------------------------------------------------------
    miss = pd.DataFrame({"column": df.columns, "missing": df.isna().sum().to_numpy()})
    miss["missing_pct"] = miss["missing"] / max(1, n)
    miss = miss.sort_values("missing_pct", ascending=False).reset_index(drop=True)

    ts = build_timeseries(df, f)
    segs = []
    _rating_dim_re = re.compile(r"(?:^|_|\b)(?:rating|review_?score|stars?|nps|sentiment)(?:\b|_|$)", re.I)
    for dim in f.dims:
        if len(segs) >= 3:
            break
        if _rating_dim_re.search(str(dim)):
            continue
        if is_high_cardinality(df[dim], str(dim)):
            notes.append(f"Segment analysis for {dim} was skipped because it has high cardinality.")
            continue
        if classify_column_role(dim, df[dim].dropna().head(100).tolist(), str(df[dim].dtype)) == "lifecycle_status":
            notes.append(f"Segment concentration/recommendations for {dim} were suppressed because it is a lifecycle status field.")
            continue
        if f.metric:
            try:
                segs.append(segment_table(df, f, dim))
            except Exception as exc:  # one bad dimension must not stop the package
                notes.append(f"Segment analysis for {dim} was skipped ({type(exc).__name__}).")
    eligible_dims = [
        dim for dim in f.dims
        if classify_column_role(dim, df[dim].dropna().head(100).tolist(), str(df[dim].dtype)) != "lifecycle_status"
        and not is_high_cardinality(df[dim], str(dim))
    ]
    cross = None
    if f.metric and len(eligible_dims) >= 2:
        ct = crosstab(df, f, eligible_dims[0], eligible_dims[1])
        if ct is not None and ct.size:
            cross = {"d1": eligible_dims[0], "d2": eligible_dims[1], "table": ct}
    dist = distribution(df, f)
    corr = correlations(df, f)
    cust = {} if skip_customer_rfm else customer_analysis(df, f)
    concentration = whale_core_split(df, f)
    baskets = basket_pairs(df, f)
    domain = str((semantic_profile or {}).get("domain") or "")
    recurring_bridge = subscription_revenue_bridge(df, f, domain)
    target_column, positive_value, target_segments, association_ranking, risk_deciles = classification_modules(
        df, f, semantic_profile
    )

    # ---- Statistical hypothesis tests -------------------------------------------------
    hypothesis_test_results: list[dict[str, Any]] = []
    if (f.metric or target_column) and eligible_dims:
        for dim in eligible_dims[:3]:
            ht = hypothesis_tests(df, f, dim)
            if ht.get("available"):
                hypothesis_test_results.extend(ht.get("tests", []))
        if target_column and target_column != f.metric:
            for dim in eligible_dims[:2]:
                ht_t = hypothesis_tests(df, f, dim, target_col=target_column)
                if ht_t.get("available"):
                    hypothesis_test_results.extend(ht_t.get("tests", []))
    hypothesis_test_results = _apply_fdr_adjustment(hypothesis_test_results)
    if hypothesis_test_results:
        notes.append(f"Hypothesis tests run: {len(hypothesis_test_results)} test(s) with Benjamini-Hochberg FDR correction.")

    # ---- Feature importance / driver analysis -----------------------------------------
    feature_importance_result = feature_importance(df, f)
    target_drivers_result = (
        feature_importance(df, f, target_col=target_column, max_features=8)
        if target_column and target_column != f.metric
        else {}
    )

    # ---- Time-series forecasting ------------------------------------------------------
    forecast_result = forecast_timeseries(ts, f)
    if isinstance(forecast_result, dict) and forecast_result.get("suppressed"):
        supp_msg = str(forecast_result.get("suppression_reason") or "Forecast suppressed due to >100% CI width.")
        notes.append(supp_msg)
        forecast_result = {
            "available": False,
            "suppressed": True,
            "method": forecast_result.get("method"),
            "validation": forecast_result.get("validation"),
            "ci_width_ratio_max": forecast_result.get("ci_width_ratio_max"),
            "reason": supp_msg,
            "forecast": [],
            "warnings": list(forecast_result.get("warnings") or [supp_msg]),
        }

    # ---- KPIs ----------------------------------------------------------------------
    kpis: list[dict[str, Any]] = []
    # Distinct order count - use for grain-denominated KPIs
    distinct_orders = int(df[f.order].nunique()) if f.order else n
    total_rows = n

    rec_label = entity_label(f.order) if f.order else "Records"
    kpis.append(_kpi("records", f"Total {rec_label}", distinct_orders, f"{distinct_orders:,}",
                     f"Number of {'distinct ' + f.order if f.order else 'rows'} in the analysis table.",
                     f"COUNT(DISTINCT {f.order})" if f.order else "COUNT(*)", f.order or "(all rows)", "count", grain_txt))

    # Also record total row count for reference
    if f.order and total_rows != distinct_orders:
        kpis.append(_kpi("total_rows", "Total Rows (incl. line items)", total_rows, f"{total_rows:,}",
                         f"Total row count including multiple lines per {f.order}.",
                         "COUNT(*)", f.order or "(all rows)", "count", grain_txt))

    total = None
    if f.metric:
        from agent.unit_semantics import canonical_unit_for_column

        _currency_ctx = hints.get("currency") if isinstance(hints, dict) else None
        _metric_unit = canonical_unit_for_column(f.metric, currency=_currency_ctx) or "number"
        if _metric_unit == "score":
            _metric_unit = "number"
        s = df[f.metric].dropna()
        total = float(s.sum()) if f.metric_agg == "sum" else float(s.mean())
        total_prefix = "" if ml.casefold().startswith("total ") or ml.casefold() == "total" else "Total "
        name = f"{total_prefix}{ml}" if f.metric_agg == "sum" else f"Average {ml}"
        kpis.append(_kpi("metric_total", name, total, fmt_num(total),
                         f"{'Sum' if f.metric_agg == 'sum' else 'Mean'} of {f.metric} over all non-missing rows.",
                         f"{'SUM' if f.metric_agg == 'sum' else 'AVG'}({f.metric})", f.metric, _metric_unit, grain_txt))
        # Add total_gmv alias expected by report_builder
        if f.metric_agg == "sum":
            ord_scope = entity_label(f.order).lower() if f.order else "records"
            kpis.append(_kpi("total_gmv", f"{total_prefix}{ml}", total, fmt_num(total),
                             f"Sum of {f.metric} across all validated {ord_scope}.",
                             f"SUM({f.metric})", f.metric, _metric_unit, grain_txt))
        if f.metric_agg == "sum" and f.order:
            # avg_order_value uses DISTINCT order/record-key count, not raw line count
            ord_label = entity_label(f.order, False)
            avg_order_value = total / distinct_orders if distinct_orders else None
            kpis.append(_kpi("avg_order_value", f"Average {ml} per {ord_label}", avg_order_value,
                             fmt_num(avg_order_value), f"Total measure divided by distinct {ord_label.lower()} count.",
                             f"SUM({f.metric}) / COUNT(DISTINCT {f.order})", f.metric, _metric_unit))
        elif f.metric_agg == "sum":
            avg = float(s.mean()) if len(s) else None
            kpis.append(_kpi("avg_per_record", f"Average {ml} per {entity_label(f.order, False) if f.order else 'Record'}", avg,
                             fmt_num(avg), "Mean over non-missing records.", f"AVG({f.metric})",
                             f.metric, _metric_unit))
        if f.metric and (profile_columns.get(f.metric) or profile_columns.get(str(f.metric).casefold()) or {}).get("requires_data_dictionary"):
            kpis[-1]["definition"] = f"Mean of unclassified numeric column '{f.metric}' (Requires Data Dictionary mapping; no revenue/currency label assumed)."
            for kpi_item in kpis:
                if kpi_item.get("key") in {"metric_total", "total_gmv"}:
                    kpi_item["name"] = f"Unclassified Numeric ({f.metric})"
                    kpi_item["unit"] = "unclassified_numeric"
                    kpi_item["definition"] = f"Unclassified numeric sum of '{f.metric}' (Requires Data Dictionary mapping; no domain or currency label assumed)."
        kpis.append(_kpi("median", f"Median {ml}", float(s.median()), fmt_num(s.median()),
                         "Middle row-level value; robust to outliers.", f"MEDIAN({f.metric})", f.metric, _metric_unit))
        kpis.append(_kpi("p90", f"90th Percentile {ml}", float(s.quantile(0.9)), fmt_num(s.quantile(0.9)),
                         "90% of rows are at or below this value.", f"PERCENTILE_CONT(0.9) OF {f.metric}", f.metric, _metric_unit))
        if (f.profit and f.profit != f.metric) or (
            f.cost and f.cost != f.metric and not _is_cost_measure(f.metric) and is_true_cost_column(f.cost)
        ):
            if f.profit and f.profit != f.metric and f.metric_agg == "sum":
                prof = float(df[f.profit].sum())
                src, formula = f.profit, f"SUM({f.profit}) / SUM({f.metric})"
            elif (
                f.cost and f.cost != f.metric and not _is_cost_measure(f.metric)
                and is_true_cost_column(f.cost) and f.metric_agg == "sum"
            ):
                prof = float(df[f.metric].sum() - df[f.cost].sum())
                src, formula = f"{f.metric}, {f.cost}", f"(SUM({f.metric}) - SUM({f.cost})) / SUM({f.metric})"
            else:
                prof = None
            if prof is not None and total:
                kpis.append(_kpi("margin", "Profit Margin", prof / total, fmt_pct(prof / total),
                                 "Profit (or measure less true product cost) as a share of the primary measure.", formula, src, "percent"))
    # Deterministic Ratio-of-Sums KPIs (always SUM(numerator) / NULLIF(SUM(denominator), 0), never AVG(row_ratio))
    from agent.unit_semantics import detect_ratio_of_sums_specs

    _existing_kpi_keys = {k.get("key") for k in kpis}
    _currency_ctx_ratio = hints.get("currency") if isinstance(hints, dict) else None
    for spec in detect_ratio_of_sums_specs([str(c) for c in df.columns]):
        if spec["key"] in _existing_kpi_keys:
            continue
        num_col, den_col = spec["num"], spec["den"]
        if num_col not in df.columns:
            continue
        if den_col == "*":
            valid_vals = df[num_col].dropna()
            if valid_vals.empty:
                continue
            num_s = valid_vals.astype("string").str.strip().str.casefold().isin({"1", "true", "yes", "y", "readmitted"})
            val_ratio = float(num_s.mean()) if pd.api.types.is_string_dtype(valid_vals) or valid_vals.dtype == object else float(pd.to_numeric(valid_vals, errors="coerce").gt(0).mean())
            kpis.append(_kpi(spec["key"], spec["name"], val_ratio, fmt_pct(val_ratio),
                             f"Ratio-of-sums rate across {len(valid_vals):,} observed records.", spec["formula"], num_col, "percent"))
        elif den_col in df.columns:
            num_sum = float(pd.to_numeric(df[num_col], errors="coerce").fillna(0.0).sum())
            den_sum = float(pd.to_numeric(df[den_col], errors="coerce").fillna(0.0).sum())
            if den_sum <= 0:
                continue
            val_ratio = num_sum / den_sum
            if spec["unit"] == "percent":
                disp_r = fmt_pct(val_ratio, 2)
                unit_r = "percent"
            elif spec["unit"] == "monetary":
                from agent.unit_semantics import canonical_unit_for_column
                disp_r = fmt_num(val_ratio)
                unit_r = canonical_unit_for_column(num_col, currency=_currency_ctx_ratio) or "monetary_unspecified"
            else:
                disp_r = f"{val_ratio:.2f}x"
                unit_r = "ratio"
            kpis.append(_kpi(spec["key"], spec["name"], val_ratio, disp_r,
                             f"Ratio-of-sums ({spec['formula']}); avoids bias from averaging row-level ratios.",
                             spec["formula"], f"{num_col}, {den_col}", unit_r))
    if target_column and target_column in df.columns:
        usable_target = df[target_column].dropna()
        if len(usable_target):
            event_rate = float(usable_target.eq(positive_value).mean())
            t_label = label(target_column)
            pos_scalar = positive_value.item() if hasattr(positive_value, "item") else positive_value
            kpis.append(_kpi(
                "target_event_rate", f"{t_label} Rate ({pos_scalar})", event_rate, fmt_pct(event_rate),
                f"Proportion of non-missing rows where {target_column} equals {pos_scalar!r}.",
                f"COUNT(*) FILTER (WHERE {target_column} = {pos_scalar!r}) / COUNT({target_column})",
                target_column, "percent", grain_txt,
            ))
    if f.entity:
        cu = int(df[f.entity].nunique())
        kpis.append(_kpi("customers", f"Distinct {entity_label(f.entity)}", cu, f"{cu:,}", "Unique entities in the analysis table.",
                         f"COUNT(DISTINCT {f.entity})", f.entity, "count"))
        # Add unique_customers alias expected by report_builder
        kpis.append(_kpi("unique_customers", f"Distinct {entity_label(f.entity)}", cu, f"{cu:,}", "Unique entities in the analysis table.",
                         f"COUNT(DISTINCT {f.entity})", f.entity, "count"))
        if cust.get("available"):
            ent_sing = entity_label(f.entity, False)
            ent_plur_low = entity_label(f.entity, True).lower()
            ord_plur_low = entity_label(f.order, True).lower() if f.order else "records"
            kpis.append(_kpi("repeat_rate", f"Repeat {ent_sing} Rate", cust["repeat_rate"], fmt_pct(cust["repeat_rate"], 2),
                             f"Share of {ent_plur_low} with two or more {ord_plur_low}.", f"{ent_plur_low} with frequency >= 2 / all {ent_plur_low}",
                             f"{f.entity}, {f.order or 'rows'}", "percent"))

    # Add orders KPI (distinct order count) expected by report_builder
    if f.order:
        kpis.append(_kpi("orders", f"Total {entity_label(f.order)}", distinct_orders, f"{distinct_orders:,}",
                         f"Total distinct {f.order} successfully placed and validated.",
                         f"COUNT(DISTINCT {f.order})", f.order, "count", grain_txt))
        domain_hint = str((semantic_profile or {}).get("domain") or "")
        status_cols = (
            [
                c for c in df.columns
                if re.sub(r"[^a-z0-9]", "", str(c).casefold()) in {"orderstatus", "orderstate", "status"}
                and classify_column_role(str(c), df[c].dropna().head(50).tolist(), str(df[c].dtype)) != "geographic_identifier"
            ]
            if is_order_eligibility_applicable([str(c) for c in df.columns], domain_hint)
            else []
        )
        if status_cols:
            status_col = status_cols[0]
            raw_counts = raw_status_counts or {}
            canceled_count = int(raw_counts.get("cancelled_or_unavailable", -1))
            raw_total = int(raw_counts.get("total", -1))
            if canceled_count >= 0 and raw_total > 0:
                cancel_rate = canceled_count / raw_total
                cancel_formula = f"COUNT(*) FILTER (WHERE {status_col} IN ('canceled','cancelled','unavailable')) / COUNT(*) on raw source population ({canceled_count:,}/{raw_total:,})"
            else:
                canceled = df[status_col].astype("string").str.strip().str.casefold().isin(["canceled", "cancelled", "unavailable"])
                cancel_rate = float(canceled.mean()) if len(df) else 0.0
                cancel_formula = f"COUNT(*) FILTER (WHERE {status_col} IN ('canceled','cancelled','unavailable')) / COUNT(*)"
            kpis.append(_kpi("cancel_rate", "Cancel/Unavailable Rate", cancel_rate, fmt_pct(cancel_rate),
                             f"Proportion of raw {f.order} records marked as canceled/unavailable.", cancel_formula,
                             status_col, "percent"))

    if ts.get("available"):
        from agent.unit_semantics import period_change_metadata

        kpis.append(_kpi("period", "Data Coverage", f"{ts['first'].date()} to {ts['last'].date()}",
                         f"{ts['first']:%b %Y} - {ts['last']:%b %Y}",
                         f"First and last {f.date} observed.", f"MIN/MAX({f.date})", f.date or "", "date"))
        if ts.get("mom") is not None:
            _pchg_name, _pchg_tag, _pchg_def = period_change_metadata(ts.get("grain"), ts.get("latest_period"))
            kpis.append(_kpi("mom", _pchg_name, ts["mom"], fmt_pct(ts["mom"], signed=True),
                             _pchg_def,
                             "(latest / previous) - 1", f"{f.date}, {f.metric}", "percent"))
        if ts.get("yoy") is not None:
            kpis.append(_kpi("yoy", "Year-over-Year Change", ts["yoy"], fmt_pct(ts["yoy"], signed=True),
                             "Latest complete month versus the same month one year earlier (YoY).", "(latest / same month last year) - 1",
                             f"{f.date}, {f.metric}", "percent"))
        if ts.get("t12m_growth") is not None:
            kpis.append(_kpi("t12m", "Trailing-12-Month Growth", ts["t12m_growth"], fmt_pct(ts["t12m_growth"], signed=True),
                             "Last 12 complete months versus the 12 before them.", "SUM(last 12M) / SUM(prior 12M) - 1",
                             f"{f.date}, {f.metric}", "percent"))
    if segs:
        from agent.unit_semantics import canonical_unit_for_column

        _currency_ctx = hints.get("currency") if isinstance(hints, dict) else None
        _seg_unit = (canonical_unit_for_column(f.metric, currency=_currency_ctx) or "number") if f.metric else "number"
        s0 = segs[0]
        t0 = s0["table"]
        if len(t0):
            top_name = str(t0.index[0])
            kpis.append(_kpi("top_segment", f"Top {label(s0['dim'])}", top_name, top_name,
                             f"Segment of {label(s0['dim'])} with the highest {mlp}.", f"argmax by {s0['dim']}", s0["dim"], "text"))
            # Add aliases expected by report_builder with human-readable KPI names (never duplicated code tokens like SP | SP)
            kpis.append(_kpi("top_category", f"Top {label(s0['dim'])}", top_name, top_name,
                             f"Top {label(s0['dim'])} by {mlp}.", f"argmax by {s0['dim']}", s0["dim"], "text"))
            if s0.get("top1_share") is not None:
                kpis.append(_kpi("top_share", f"Top {label(s0['dim'])} Share", s0["top1_share"], fmt_pct(s0["top1_share"]),
                                 "Share of the measure contributed by the largest segment.", "segment total / grand total", s0["dim"], "percent"))
                # Add alias expected by report_builder
                kpis.append(_kpi("top_category_share", f"Top {label(s0['dim'])} Share", s0["top1_share"], fmt_pct(s0["top1_share"]),
                                 "Share of the measure contributed by the largest segment.", "segment total / grand total", s0["dim"], "percent"))
                kpis.append(_kpi("hhi", f"Concentration (HHI) - {label(s0['dim'])}", s0["hhi"], f"{s0['hhi']:.3f}",
                                 "Herfindahl index: 1/N = perfectly even, 1 = a single segment.", "SUM(share^2)", s0["dim"], "index"))
            # Add top_category_gmv
            metric_tag = "GMV" if any(tok in (f.metric or "").lower() for tok in ("gmv", "revenue", "sales")) else ml
            top_gmv = float(t0.iloc[0]["measure_total"]) if "measure_total" in t0.columns else None
            if top_gmv is not None:
                kpis.append(_kpi("top_category_gmv", f"Top {label(s0['dim'])} {metric_tag}", top_gmv, fmt_num(top_gmv),
                                 f"{ml} contribution of the top {label(s0['dim'])}.", "segment sum", s0["dim"], _seg_unit))
            # Add bottom_category: the real lowest entity from the FULL table (never the "Other (N more)" bucket
            # or the "(missing)" placeholder).
            full0 = s0.get("full") if s0.get("full") is not None else t0
            _names = full0.index.astype(str)
            named0 = full0[~(_names.str.startswith("Other (") | (_names == "(missing)"))]
            if len(named0) > 1:
                bottom_name = str(named0.index[-1])
                t0 = named0  # the bottom KPIs below read t0.iloc[-1]
                kpis.append(_kpi("bottom_category", f"Bottom {label(s0['dim'])}", bottom_name, bottom_name,
                                 f"Lowest {mlp} {label(s0['dim'])} (of {int(s0.get('n_segments', len(named0)))} {pluralize_dim(s0['dim'])}).", f"argmin by {s0['dim']}", s0["dim"], "text"))
                bottom_gmv = float(t0.iloc[-1]["measure_total"] if "measure_total" in t0.columns else t0.iloc[-1]["value"]) if ("measure_total" in t0.columns or "value" in t0.columns) else None
                if bottom_gmv is not None:
                    kpis.append(_kpi("bottom_category_gmv", f"Bottom {label(s0['dim'])} {metric_tag}", bottom_gmv, fmt_num(bottom_gmv),
                                     f"{ml} contribution of the lowest {label(s0['dim'])}.", "segment sum", s0["dim"], _seg_unit))
                    kpis.append(_kpi("bottom_category_share", f"Bottom {label(s0['dim'])} Share",
                                     float(t0.iloc[-1]["share"]) if "share" in t0.columns else 0.0,
                                     fmt_pct(float(t0.iloc[-1]["share"]) if "share" in t0.columns else 0.0),
                                     f"Share of the lowest {label(s0['dim'])}.", "segment sum / grand total", s0["dim"], "percent"))
            # Add top5_category_share
            top5_share = float(t0.head(5)["share"].sum()) if "share" in t0.columns else 0.0
            kpis.append(_kpi("top5_category_share", f"Top 5 {label(s0['dim'])} Share", top5_share, fmt_pct(top5_share),
                             f"Cumulative share of top 5 {label(s0['dim'])}.", "sum of top 5 segment shares / grand total", s0["dim"], "percent"))

    # Add total_freight and Freight-to-Revenue Ratio if a freight/shipping column exists
    freight_cols = [c for c in df.columns if ("freight" in str(c).casefold() or "shipping" in str(c).casefold()) and _is_numeric(df[c])]
    if freight_cols:
        from agent.unit_semantics import canonical_unit_for_column

        _currency_ctx = hints.get("currency") if isinstance(hints, dict) else None
        freight_col = freight_cols[0]
        total_freight = float(pd.to_numeric(df[freight_col], errors="coerce").sum())
        kpis.append(_kpi("total_freight", "Total Freight Value", total_freight, fmt_num(total_freight),
                         "Total shipping and logistics fees.", f"SUM({freight_col})", freight_col,
                         canonical_unit_for_column(freight_col, currency=_currency_ctx) or "monetary_unspecified"))
        if f.metric and freight_col != f.metric and f.metric_agg == "sum" and not _is_cost_measure(f.metric) and total and total > 0:
            freight_ratio = total_freight / total
            kpis.append(_kpi(
                "freight_to_revenue",
                "Freight-to-Revenue Ratio",
                freight_ratio,
                fmt_pct(freight_ratio),
                "Shipping / freight charges as a share of the primary revenue measure (reported instead of margin when true product cost/COGS is absent).",
                f"SUM({freight_col}) / SUM({f.metric})",
                f"{freight_col}, {f.metric}",
                "percent",
            ))

    # Add quarterly_baseline and quarterly_variance_pct from time series
    if ts.get("available") and ts.get("t12m_growth") is not None:
        from agent.unit_semantics import canonical_unit_for_column

        _currency_ctx = hints.get("currency") if isinstance(hints, dict) else None
        _q_unit = (canonical_unit_for_column(f.metric, currency=_currency_ctx) or "number") if f.metric else "number"
        if ts.get("t12m") is not None:
            baseline_label = "Quarterly Revenue Baseline" if any(tok in (f.metric or "").lower() for tok in ("gmv", "revenue", "sales")) else f"Quarterly {ml} Baseline"
            kpis.append(_kpi("quarterly_baseline", baseline_label, ts["t12m"] / 4, fmt_num(ts["t12m"] / 4),
                             f"Average quarterly {mlp} (trailing 12 months / 4).", "SUM(last 12M) / 4", f.date or "", _q_unit))
            kpis.append(_kpi("quarterly_variance_pct", "Quarterly Variance %", ts["t12m_growth"], fmt_pct(ts["t12m_growth"], signed=True),
                             "Trailing 12-month growth as proxy for QoQ variance.", "(SUM(last 12M) / SUM(prior 12M)) - 1", f.date or "", "percent"))

    # Add top_state / top_state_share if state/region column exists
    state_cols = [c for c in df.columns if "state" in str(c).casefold() or "province" in str(c).casefold() or "region" in str(c).casefold()]
    _primary_seg_dim = segs[0]["dim"] if segs else None
    if state_cols and state_cols[0] != _primary_seg_dim and f.metric and f.metric_agg == "sum":
        state_col = state_cols[0]
        state_totals = df.groupby(state_col)[f.metric].sum().sort_values(ascending=False)
        if len(state_totals) > 0:
            top_state = str(state_totals.index[0])
            top_state_gmv = float(state_totals.iloc[0])
            top_state_share = top_state_gmv / float(state_totals.sum()) if state_totals.sum() > 0 else 0.0
            kpis.append(_kpi("top_state", "Top State/Region", top_state, top_state,
                             f"State/region with highest {mlp}.", f"argmax by {state_col}", state_col, "text"))
            kpis.append(_kpi("top_state_share", "Top State/Region Share", top_state_share, fmt_pct(top_state_share),
                             f"Share of total {mlp} from top state/region.", "top state sum / grand total", state_col, "percent"))

    miss_pct = float(df[f.metric].isna().mean()) if f.metric else None
    if miss_pct is not None:
        kpis.append(_kpi("metric_missing", f"{ml} Missing", miss_pct, fmt_pct(miss_pct, 2),
                         "Share of rows with no value for the primary measure.", f"COUNT(*) FILTER (WHERE {f.metric} IS NULL) / COUNT(*)", f.metric, "percent"))

    analysis = Analysis(
        fields=f, n_rows=n, n_cols=df.shape[1], sampled=sampled, kpis=kpis, timeseries=ts, segments=segs, cross=cross,
        dist=dist, corr=corr, customers=cust, missing=miss, insights=[], recommendations=[], notes=notes,
        totals={"metric_total": total, "records": total_rows, "distinct_orders": distinct_orders, "total_rows": total_rows}, metric_block_reason=f.metric_block_reason,
        whale_vs_core=concentration, basket_analysis=baskets, recurring_revenue_bridge=recurring_bridge,
        classification_target=target_column, classification_positive_value=positive_value,
        classification_segments=target_segments, association_ranking=association_ranking,
        risk_decile_lift=risk_deciles,
        hypothesis_tests={"available": bool(hypothesis_test_results), "tests": hypothesis_test_results},
        feature_importance=feature_importance_result,
        target_drivers=target_drivers_result,
        forecast=forecast_result,
        analyzed_frame=df,
        hints=dict(hints or {}),
    )
    analysis.insights = build_insights(analysis)
    analysis.recommendations = build_recommendations(analysis)
    return analysis


# --------------------------------------------------------------------------------------
# Insights & recommendations (every sentence carries the number that supports it)
# --------------------------------------------------------------------------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def build_insights(a: Analysis) -> list[dict[str, Any]]:
    f, ts = a.fields, a.timeseries
    ml = label(f.metric) if f.metric else "records"
    mlp = phrase_label(f.metric) if f.metric else "records"
    out: list[dict[str, Any]] = []

    def add(category: str, title: str, finding: str, so_what: str, evidence: str, priority: float, confidence: str = "High") -> None:
        out.append({"category": category, "title": title, "finding": finding, "so_what": so_what,
                    "evidence": evidence, "priority": priority, "confidence": confidence})

    headline_totals = getattr(a, "totals", {}) or {}
    if getattr(a, "mixed_currency", False):
        add("Data caveat", "Mixed unconverted currencies partitioned",
            "Source dataset contains multiple currencies without verified FX rates; headline metric sums are reported strictly per currency and never combined.",
            "Compare currency partitions separately or supply verified FX conversion rates.",
            "KPI_Summary", 99)
    total = None if getattr(a, "mixed_currency", False) else headline_totals.get("metric_total")
    if total is not None and f.metric:
        word = "totals" if f.metric_agg == "sum" else "averages"
        span = f" between {ts['first']:%d %b %Y} and {ts['last']:%d %b %Y}" if ts.get("available") else ""
        records = a.totals.get("records")
        distinct_orders = a.totals.get("distinct_orders")
        n_rows = a.n_rows
        if f.order and distinct_orders:
            is_commerce = any(tok in (f.metric or "").lower() + (f.order or "").lower() for tok in ("order", "invoice", "revenue", "sales", "gmv", "purchase"))
            unit_noun = "transaction lines" if is_commerce else "records"
            order_noun = entity_label(f.order).lower()
            if not order_noun.endswith("s"):
                order_noun = f"{order_noun}s"
            line_count = records if records and int(records) != int(distinct_orders) else n_rows
            grain = f"{distinct_orders:,} distinct {order_noun} ({line_count:,} {unit_noun})"
        elif records:
            grain = f"{records:,} records"
        else:
            grain = f"{n_rows:,} rows"
        add("Overview", f"{ml} {word} {fmt_num(total)}",
            f"{ml} {word} {fmt_num(total)} across {grain}{span}.",
            "Establishes the baseline every other number in this pack is measured against.",
            "KPI_Summary", 100)

    if ts.get("available"):
        tr = ts.get("trend")
        gname = ts["grain_name"].lower()
        regime = ts.get("regime_shift") or {}
        if ts.get("regime_note") and regime:
            add("Trend", str(ts.get("regime_headline") or f"{ml} regime shift detected"),
                str(ts["regime_note"]),
                "Plan operational run-rate around the recent trailing plateau/regime rather than extrapolating the early ramp-up growth rate.",
                "Trend", 94, "High")
        elif tr and tr["significant"] and tr["pct_per_period"] is not None:
            add("Trend", f"{ml} is trending {tr['direction']} (~{abs(tr['pct_per_period']) * 100:.1f}% per {gname})",
                f"A linear fit over {ts['n_complete']} complete {gname}s shows {mlp} {'rising' if tr['direction'] == 'up' else 'falling'} by about "
                f"{fmt_num(abs(tr['slope_per_period']))} per {gname} ({abs(tr['pct_per_period']) * 100:.1f}% of the average), R²={tr['r2']:.2f}, p={fmt_p(tr['p_value'])}.",
                "A statistically reliable direction, not just month-to-month noise." if tr["r2"] >= 0.3 else
                "The direction is statistically detectable but explains little of the variation; treat it as weak evidence.",
                "Trend", 90 + 10 * min(1, tr["r2"]), "High" if tr["r2"] >= 0.3 else "Medium")
        elif tr:
            add("Trend", f"No reliable linear trend in {mlp}",
                f"A linear fit over {ts['n_complete']} complete {gname}s is not statistically significant (p={fmt_p(tr['p_value'])}, R²={tr['r2']:.2f}).",
                "Treat period-to-period moves as volatility unless a specific cause is identified.", "Trend", 60, "Medium")
        if ts.get("mom") is not None:
            digits = 2 if ts["mom"] is not None and 0 < abs(ts["mom"]) < 0.01 else 1
            add("Trend", f"Latest complete {gname} ({ts['latest_period']}): {fmt_pct(ts['mom'], signed=True)} vs prior",
                f"{ml} in {ts['latest_period']} was {fmt_num(ts['latest_value'])}, {fmt_pct(ts['mom'], signed=True)} MoM versus the previous {gname}"
                + (f" and {fmt_pct(ts['yoy'], signed=True)} Latest-Complete-Month YoY ({ts['latest_period']} vs {ts.get('yoy_comparison_period') or 'same month prior year'})." if ts.get("yoy") is not None else "."),
                "Most recent momentum; distinguish Latest-Complete-Month YoY from multi-month YTD Like-for-Like YoY.", "Trend", 85)
        if ts.get("t12m_growth") is not None:
            add("Trend", f"Trailing-12-month {mlp} {fmt_pct(ts['t12m_growth'], signed=True)}",
                f"The last 12 complete months total {fmt_num(ts['t12m'])}, {fmt_pct(ts['t12m_growth'], signed=True)} against the 12 months before.",
                "The cleanest like-for-like growth figure because it removes seasonality.", "Trend", 88)
        series = ts["series"]
        if series["partial"].any():
            parts = [str(p) for p in series.index[series["partial"]]]
            add("Data caveat", "Partial periods excluded from growth rates",
                f"The period(s) {', '.join(parts)} do not cover the full calendar {gname}, so they were excluded from growth, trend and seasonality maths.",
                "Including them would show a false drop (or spike) in the latest/first period.", "Trend", 70)
        if ts.get("seasonality"):
            se = ts["seasonality"]
            if se["peak_index"] / max(se["trough_index"], 1e-9) >= 1.2:
                add("Seasonality", f"{MONTHS[se['peak_month'] - 1]} is the seasonal peak, {MONTHS[se['trough_month'] - 1]} the trough",
                    f"Averaged over complete years, {MONTHS[se['peak_month'] - 1]} runs at {se['peak_index']:.2f}x a typical month and {MONTHS[se['trough_month'] - 1]} at {se['trough_index']:.2f}x.",
                    "Plan inventory, staffing and campaign timing around the seasonal shape.", "Seasonality", 65)
        for an in ts.get("anomalies", [])[:3]:
            add("Anomaly", f"Unusual {an['direction']} in {an['period']}",
                f"{ml} in {an['period']} was {fmt_num(an['value'])}, a robust z-score of {an['robust_z']:+.1f} versus its neighbouring periods.",
                "Confirm whether this is a genuine event (promotion, outage, holiday) or a data problem before it drives a decision.",
                "Trend", 62, "Medium")

    for s in a.segments:
        t = s["table"]
        dim = label(s["dim"])
        if len(t) < 2:
            continue
        top = t.iloc[0]
        if s.get("top1_share") is not None:
            few = s["n_segments"] <= 3
            conc = s["top1_share"] >= 0.5 or (not few and s["top3_share"] >= 0.7)
            body = (f"{t.index[0]} contributes {fmt_pct(s['top1_share'], 0)} of {mlp} across {s['n_segments']} {dim} values (HHI={s['hhi']:.3f})."
                    if few else
                    f"The top 3 of {s['n_segments']} {dim} values account for {fmt_pct(s['top3_share'], 0)} of {mlp}; "
                    f"{s['n_for_80pct']} segment(s) are needed to reach 80% (HHI={s['hhi']:.3f}).")
            add("Segments", f"{t.index[0]} leads {dim} with {fmt_pct(s['top1_share'], 0)} of {mlp}", body,
                "High concentration means performance depends on a few segments." if conc else
                "Value is reasonably spread across segments.", "Segments", 80 if conc else 55)
        full = s["full"]
        big = full[full["record_share"] >= 0.02]
        under = big[big["index_vs_avg"] < 0.8].sort_values("index_vs_avg").head(2)
        over = big[big["index_vs_avg"] > 1.2].sort_values("index_vs_avg", ascending=False).head(2)
        if f.metric_agg == "sum" and (len(under) or len(over)):
            bits = []
            if len(over):
                bits.append("above average: " + ", ".join(f"{i} ({r.index_vs_avg:.2f}x)" for i, r in over.iterrows()))
            if len(under):
                bits.append("below average: " + ", ".join(f"{i} ({r.index_vs_avg:.2f}x)" for i, r in under.iterrows()))
            add("Segments", f"{dim}: value per record differs by segment",
                f"Average {mlp} per record versus the overall {fmt_num(s['overall_avg'])} - " + "; ".join(bits) + ".",
                "Segments with large volume but low value per record are the most direct improvement targets.", "Segments", 70)
        te = s.get("test")
        if te:
            sig = te["p_value"] < 0.05
            add("Segments", f"{dim} differences are {'statistically significant' if sig else 'not significant'} ({te['effect']} effect)",
                f"{te['name']} across {te['groups']} {dim} groups: H={te['statistic']:.1f}, p={fmt_p(te['p_value'])}, ε²={te['effect_size_epsilon2']:.3f} ({te['effect']} effect).",
                ("Segment membership meaningfully explains differences in row-level value." if te["effect"] in ("moderate", "large") else
                 "With large samples tiny differences become 'significant'; the effect size says this one is practically small." if sig else
                 "Observed differences between segments are consistent with chance."), "Segments", 58, "High")

    d = a.dist
    if d:
        if d.get("top1pct_share_of_total") is not None and d["top1pct_share_of_total"] >= 0.1:
            add("Distribution", f"Top 1% of rows hold {fmt_pct(d['top1pct_share_of_total'], 0)} of {mlp}",
                f"The largest 1% of records contribute {fmt_pct(d['top1pct_share_of_total'], 0)} of the total; the median row is {fmt_num(d['median'])} versus a mean of {fmt_num(d['mean'])}.",
                "A heavy tail: averages overstate the typical record, so use medians for 'typical' and manage the tail separately.", "Distribution", 66)
        if d.get("skew") is not None and abs(d["skew"]) >= 2:
            add("Distribution", f"{ml} is highly skewed (skewness {d['skew']:.1f})",
                f"Skewness {d['skew']:.1f}, {d['iqr_outliers_high']:,} high and {d['iqr_outliers_low']:,} low IQR outliers ({fmt_pct(d['iqr_outlier_share'], 1)} of rows). Outliers were flagged, never deleted.",
                "Report median and percentiles alongside the mean; test any model on log-transformed values.", "Distribution", 50)
        if d.get("negative_share", 0) > 0:
            add("Data caveat", f"{fmt_pct(d['negative_share'], 1)} of {mlp} values are negative",
                "Negative values are present in the primary measure (refunds, credits, or sign errors).",
                "Confirm business meaning before summing; totals are net of these values.", "Distribution", 55, "Medium")

    c = a.corr
    if c.get("available"):
        strong = [
            p for p in c["pairs"]
            if abs(p["pearson"]) >= 0.5
            and (is_derived_pair(str(p.get("x") or ""), str(p.get("y") or ""), p.get("pearson"))[1] or "")
            not in {"known direct or ratio derivation", "deterministic accounting identity or component derivation", "deterministic accounting-identity component collinearity"}
        ][:3]
        for p in strong:
            tag = " (near-duplicate measure; probably derived)" if p["possibly_derived"] else ""
            sample_note = (
                f"Spearman rank correlation from a deterministic {c['sample_rows']:,}-row sample "
                f"of {c['source_rows']:,} source rows; {p['n']:,} paired observations."
                if c.get("sampled") else
                f"Spearman rank correlation across {p['n']:,} paired observations from the full analysis table."
            )
            add("Correlation", f"{label(p['x'])} and {label(p['y'])} move together (r={p['pearson']:+.2f})",
                f"Pearson r={p['pearson']:+.2f}, Spearman ρ={p['spearman']:+.2f} ({p['strength']}); {sample_note}{tag}",
                "Correlation is not causation - use this to pick hypotheses to test, not to claim a driver.", "Correlation", 45 + 10 * abs(p["pearson"]), "Medium")

    if not a.whale_vs_core.empty:
        top = a.whale_vs_core.iloc[0]
        add("Concentration", "Whale vs. core concentration split",
            f"At {top['grain']} grain, the top 1% cohort holds {fmt_pct(float(top['share_of_positive_metric'] or 0), 1)} of positive {mlp} "
            f"(metric skewness {float(top['skewness']):.2f}); the workbook compares the top 1%, top 5%, and remaining population.",
            "Set concentration limits and resilience plans using entity-level totals; validate exposure before changing policy.",
            "Whale_vs_Core_Split", 72, "High")
    if not a.basket_analysis.empty:
        pair = a.basket_analysis.iloc[0]
        add("Basket analysis", f"{pair['item_a']} and {pair['item_b']} co-occur above independence",
            f"The pair appears in {fmt_pct(float(pair['support']), 1)} of {int(pair['transaction_count']):,} transactions; "
            f"lift is {float(pair['lift']):.2f} and confidence is {fmt_pct(float(pair['confidence_a_to_b']), 1)} from the first item to the second.",
            "Use observed co-occurrence to test bundles or placement; it does not establish causal cross-sell effects.",
            "Basket_Analysis", 68, "Medium")
    if not a.recurring_revenue_bridge.empty:
        latest = a.recurring_revenue_bridge.iloc[-1]
        add("Subscription bridge", f"Latest monthly recurring revenue closes at {fmt_num(latest['closing_mrr'])}",
            f"{latest['period']} bridge: opening {fmt_num(latest['opening_mrr'])}, new {fmt_num(latest['new_mrr'])}, "
            f"expansion {fmt_num(latest['expansion_mrr'])}, contraction {fmt_num(latest['contraction_mrr'])}, "
            f"churned {fmt_num(latest['churned_mrr'])}, closing {fmt_num(latest['closing_mrr'])}.",
            "Track logo retention separately from net revenue retention when reviewing recurring revenue movement.",
            "Recurring_Revenue_Bridge", 70, "Medium")

    if not a.classification_segments.empty:
        observed = a.classification_segments.sort_values(
            ["event_rate", "rows"], ascending=[False, False], kind="stable"
        ).iloc[0]
        add(
            "Target analysis", f"Highest observed event rate: {observed['dimension']} = {observed['segment']}",
            f"The segment has {int(observed['events']):,} events among {int(observed['rows']):,} rows, an observed rate of {fmt_pct(float(observed['event_rate']))} versus {fmt_pct(float(observed['baseline_event_rate']))} overall for target {observed['target']}.",
            "Treat this as a segment to validate with owners; the observational rate does not establish cause.",
            "Target_Event_Rates", 68, "Medium",
        )
    if not a.association_ranking.empty:
        strongest = a.association_ranking.iloc[0]
        add(
            "Target analysis", f"Strongest categorical association: {strongest['dimension']}",
            f"Bias-corrected Cramér's V is {float(strongest['cramers_v']):.2f} across {int(strongest['rows']):,} complete rows for target {strongest['target']}.",
            "Use the ranking to prioritize stratified review; association alone does not identify a causal driver.",
            "Cramers_V_Associations", 63, "Medium",
        )
    if not a.risk_decile_lift.empty:
        top_decile = a.risk_decile_lift.iloc[0]
        add(
            "Target analysis", f"Highest score decile event lift: {float(top_decile['lift']):.2f}x",
            f"Score {top_decile['score']} decile {int(top_decile['decile'])} has {int(top_decile['events']):,} events among {int(top_decile['rows']):,} rows; event rate is {fmt_pct(float(top_decile['event_rate']))} versus {fmt_pct(float(top_decile['baseline_event_rate']))} overall.",
            "Validate calibration and stability before using the score for operational decisions.",
            "Risk_Decile_Lift", 64, "Medium",
        )

    cu = a.customers
    if cu.get("available"):
        ent_plur = entity_label(f.entity).lower() if f.entity else "customers"
        ent_sing = entity_label(f.entity, False).lower() if f.entity else "customer"
        ord_plur = entity_label(f.order).lower() if f.order else "records"
        retention = cu.get("cohort_retention")
        if retention is not None and not retention.empty:
            first_cohort = str(retention.index[0])
            cohort_sizes = cu.get("cohort_sizes")
            cohort_size = int(cohort_sizes.get(first_cohort, 0) or 0) if isinstance(cohort_sizes, pd.Series) else 0
            add("Cohort retention", "Period-over-period cohort retention matrix is available",
                f"The cohort matrix compares first-activity cohorts across periods; the earliest displayed cohort began with {cohort_size:,} identified entities.",
                "Compare retention by cohort age and investigate structural changes in onboarding or recurring engagement.",
                "Cohort_Retention", 65, "Medium")
        is_commerce = any(tok in (f.metric or "").lower() + (f.order or "").lower() for tok in ("order", "invoice", "revenue", "sales", "gmv", "purchase"))
        entity_category = "Customers" if "customer" in ent_plur or is_commerce else entity_label(f.entity)
        add(entity_category, f"Repeat {ent_sing} rate is {fmt_pct(cu['repeat_rate'], 2)}",
            f"{cu['customers']:,} {ent_plur} recorded {cu['avg_orders_per_customer']:.2f} {ord_plur} on average; the top 10% of {ent_plur} account for "
            f"{fmt_pct(cu['top10pct_revenue_share'], 0) if cu.get('top10pct_revenue_share') is not None else 'n/a'} of value.",
            "Use this repeat rate as the baseline for retention experiments. This dataset does not establish acquisition economics because campaign or marketing spend is not measured.", entity_category,
            82 if cu["repeat_rate"] < 0.2 else 60)
        seg = cu["segments"]
        if "At Risk" in seg.index and seg.loc["At Risk", "revenue_share"] >= 0.05:
            add(entity_category, f"At-risk {ent_plur} hold {fmt_pct(seg.loc['At Risk', 'revenue_share'], 0)} of {ent_sing} value",
                f"{int(seg.loc['At Risk', 'customers']):,} previously active {ent_plur} have had no recent activity (avg {seg.loc['At Risk', 'avg_recency_days']:.0f} days).",
                f"Priority segment to retain or re-engage before {mlp} drops further.", entity_category, 75)
        ret = cu.get("cohort_retention")
        cohort_sizes = cu.get("cohort_sizes")
        sparse_periods = []
        ts_series = (a.timeseries or {}).get("series") if isinstance(a.timeseries, dict) else None
        if isinstance(ts_series, pd.DataFrame) and "excluded_from_growth" in ts_series.columns:
            sparse_periods = [str(idx) for idx in ts_series.index[ts_series["excluded_from_growth"]]]
        if ret is not None and 1 in ret.columns and ret[1].notna().sum():
            m1_weighted, m1_meta = compute_weighted_cohort_retention(
                retention_matrix=ret,
                cohort_sizes=cohort_sizes,
                month_index=1,
                min_cohort_size=30,
                sparse_periods=sparse_periods,
            )
            m1 = m1_weighted if m1_weighted is not None else float(ret[1].mean())
            cu["month_1_retention"] = m1
            digits = 2 if 0 < abs(m1) < 0.01 else 1
            elig_n = int(m1_meta.get("eligible_cohorts") or int(ret[1].notna().sum()))
            add(entity_category, f"Month-1 cohort retention averages {fmt_pct(m1, digits)}",
                f"Weighted across {elig_n} complete non-sparse cohorts, {fmt_pct(m1, digits)} of {ent_plur} remain active in the month after their first observed {entity_label(f.order, False).lower() if f.order else 'record'}.",
                "Benchmark retention actions against this baseline.", entity_category, 58)

    miss = a.missing
    bad = miss[(miss["missing_pct"] >= 0.2) & (miss["missing"] > 0)].head(5)
    if len(bad):
        rows = []
        for item in bad.itertuples():
            missing_count = int(item.missing)
            total_count = int(a.n_rows)
            present_count = max(0, total_count - missing_count)
            rows.append(
                f"Column {item.column} has {fmt_pct(item.missing_pct, 1)} missing values "
                f"({missing_count:,} of {total_count:,} rows); analyses that require this field "
                f"use {present_count:,} non-missing rows."
            )
        add("Data caveat", f"{len(bad)} column(s) are more than 20% empty",
            " ".join(rows),
            "Analyses depending on these columns cover only part of the data; improve capture at source.", "Quality", 63, "High")

    ht_list = [
        t for t in ((a.hypothesis_tests or {}).get("tests") or [])
        if t.get("significant")
        and not (
            str(t.get("effect_size_name") or "").lower() in {"eta_squared", "epsilon_squared"}
            and isinstance(t.get("effect_size"), (int, float))
            and float(t["effect_size"]) < 0.01
        )
    ]
    for ht in ht_list[:2]:
        adj_p = ht.get("p_value_adjusted", ht.get("p_value"))
        es_name = ht.get("effect_size_name") or "effect"
        es_val = ht.get("effect_size")
        es_txt = f", {es_name}={float(es_val):.3f}" if isinstance(es_val, (int, float)) else ""
        add("Hypothesis test", f"{ht.get('test')}: {label(str(ht.get('dimension') or ''))} vs {label(str(ht.get('metric') or ml))}",
            f"{ht.get('interpretation')} (FDR-adjusted p={fmt_p(adj_p)}{es_txt}).",
            "Statistical test confirms segment differences exceed chance after FDR multiple-testing correction; verify practical effect size before acting.",
            "Hypothesis_Tests", 66, "High")

    for drv_block, prefix in ((a.target_drivers, "Outcome driver"), (a.feature_importance, "Metric driver")):
        if not isinstance(drv_block, dict):
            continue
        val_meta = drv_block.get("validation") or {}
        low_power = (
            bool(drv_block.get("suppressed"))
            or str(drv_block.get("model_quality_tag") or "").lower() == "low_explanatory_power"
            or (val_meta.get("r2") is not None and float(val_meta["r2"]) < 0.15)
            or (val_meta.get("roc_auc") is not None and float(val_meta["roc_auc"]) < 0.60)
        )
        if low_power:
            continue
        if drv_block.get("available") and drv_block.get("features"):
            top_f = drv_block["features"][0]
            qual = (
                f"ROC-AUC={val_meta['roc_auc']:.3f}" if val_meta.get("roc_auc") is not None
                else f"holdout R²={val_meta['r2']:.3f}" if val_meta.get("r2") is not None
                else f"F1={val_meta['f1_weighted']:.3f}" if val_meta.get("f1_weighted") is not None
                else top_f.get("method", "permutation")
            )
            add("Predictive drivers", f"{prefix}: {label(str(top_f['feature']))} ranks #1 for {label(str(drv_block.get('metric') or ml))}",
                f"Out-of-sample permutation importance identifies {top_f['feature']} as top predictor (importance={float(top_f['importance']):.3f}, {qual}).",
                "Use top predictors to prioritize segmentation and controlled feature/process experiments rather than assuming causality.",
                "Feature_Importance", 67, "Medium")
            break

    fc_block = a.forecast or {}
    if fc_block.get("available") and fc_block.get("forecast") and not fc_block.get("suppressed"):
        first_fc = fc_block["forecast"][0]
        last_fc = fc_block["forecast"][-1]
        val_fc = fc_block.get("validation") or {}
        mape_val = val_fc.get("mape")
        wide_ci = any(
            (float(pt.get("ci_upper") or 0.0) - float(pt.get("ci_lower") or 0.0)) > max(abs(float(pt.get("value") or 0.0)), 1e-9)
            for pt in fc_block["forecast"]
        )
        if wide_ci or (isinstance(mape_val, (int, float)) and float(mape_val) > 0.25):
            pass
        else:
            mape_txt = f" (holdout MAPE={float(mape_val) * 100:.1f}%)" if isinstance(mape_val, (int, float)) else ""
            add("Forecast", f"Short-horizon {mlp} projection: {fmt_num(last_fc['value'])} by {last_fc['period']}",
                f"{fc_block.get('method', 'Time-series')} projects {fmt_num(first_fc['value'])} next period and {fmt_num(last_fc['value'])} at {last_fc['period']} (95% CI {fmt_num(last_fc['ci_lower'])} to {fmt_num(last_fc['ci_upper'])}){mape_txt}.",
                "Use forecast intervals for capacity/budget buffers and track holdout error each refresh.",
                "Forecast", 61, "Medium")

    out.sort(key=lambda i: -i["priority"])
    for i, item in enumerate(out, 1):
        finding = str(item.get("finding") or "").strip()
        if len(finding) < 35:
            item["finding"] = finding.rstrip(" .") + ". Review the source evidence before acting."
        elif re.search(r"\([^()]*\d+(?:\.\d+)?%\)\.?$", finding):
            item["finding"] = finding.rstrip(" .") + "; see the accompanying counts and denominator."
        item["id"] = f"INS-{i:02d}"
    return out


def _bucket(share: float | None) -> str:
    if share is None:
        return "Medium"
    return "High" if share >= 0.20 else "Medium" if share >= 0.05 else "Low"


def build_recommendations(a: Analysis) -> list[dict[str, Any]]:
    f, ts = a.fields, a.timeseries
    ml = label(f.metric) if f.metric else "performance"
    mlp = phrase_label(f.metric) if f.metric else "performance"
    recs: list[dict[str, Any]] = []

    def seasonal_growth_evidence(peak_month: int) -> str:
        """Attach observed peak-month YoY and T12M rates when both are computable."""
        details: list[str] = []
        series = ts.get("series")
        if isinstance(series, pd.DataFrame) and "yoy_pct" in series.columns:
            try:
                periods = pd.PeriodIndex(series.index, freq="M")
                values = pd.to_numeric(series["yoy_pct"], errors="coerce")
                candidates = [i for i, period in enumerate(periods) if period.month == int(peak_month) and pd.notna(values.iloc[i])]
                if candidates:
                    index = candidates[-1]
                    period = periods[index]
                    details.append(
                        f"Latest complete {MONTHS[int(peak_month) - 1]} YoY ({period} vs {period - 12}) was "
                        f"{fmt_pct(float(values.iloc[index]), signed=True)}"
                    )
            except (TypeError, ValueError, OverflowError):
                pass
        if ts.get("t12m_growth") is not None:
            details.append(f"trailing-12-month growth was {fmt_pct(ts['t12m_growth'], signed=True)}")
        return "; ".join(details)

    def add(title: str, action: str, why: str, impact: str, effort: str, owner: str, kpi: str, ref: str, *, impact_score: float = 0.0) -> None:
        recs.append({"title": title, "action": action, "rationale": why, "impact": impact, "effort": effort,
                     "owner": owner, "kpi_to_track": kpi, "evidence": ref, "impact_score": float(impact_score or 0.0)})

    if ts.get("available"):
        tr, mom, yoy, t12 = ts.get("trend"), ts.get("mom"), ts.get("yoy"), ts.get("t12m_growth")
        # Strict sign-consistency: separate long-term T12M from short-term MoM/YoY
        t12_declining = t12 is not None and t12 < -0.05
        yoy_declining = yoy is not None and yoy < -0.05
        trend_declining = tr and tr["significant"] and tr["direction"] == "down"
        declining = t12_declining or yoy_declining or trend_declining

        growing = (t12 is not None and t12 > 0.10) or (tr and tr["significant"] and tr["direction"] == "up" and (tr.get("pct_per_period") or 0) > 0.01)

        if declining:
            # Build evidence string that distinguishes long-term vs short-term
            evidence_parts = []
            if t12_declining:
                evidence_parts.append(f"T12M {fmt_pct(t12, signed=True)}")
            if yoy_declining:
                evidence_parts.append(f"YoY {fmt_pct(yoy, signed=True)}")
            if trend_declining and not t12_declining and not yoy_declining:
                evidence_parts.append("significant downward trend (linear fit)")
            ev = "; ".join(evidence_parts) if evidence_parts else "significant downward trend"

            # Never say "falling" when T12M is positive - explicitly separate
            if t12 is not None and t12 > 0 and (yoy_declining or (trend_declining and not t12_declining)):
                rationale = f"{ml} shows a short-term dip ({ev}) but T12M remains positive ({fmt_pct(t12, signed=True)}). Investigate whether this is seasonal or a structural shift."
            else:
                rationale = f"{ml} is declining ({ev})."

            add(f"Diagnose the decline in {mlp}",
                f"Break the decline down by segment, product mix and channel to isolate where {mlp} is being lost; compare the same mix year over year before setting targets.",
                rationale, "High", "Medium", "Commercial analytics", f"{ml} (T12M)", "Trend")
        elif growing:
            # Build evidence string for growth too
            evidence_parts = []
            if t12 is not None and t12 > 0.10:
                evidence_parts.append(f"T12M {fmt_pct(t12, signed=True)}")
            if tr and tr["significant"] and tr["direction"] == "up" and (tr.get("pct_per_period") or 0) > 0.01:
                evidence_parts.append(f"linear trend +{abs(tr.get('pct_per_period', 0))*100:.1f}% per period")
            ev = "; ".join(evidence_parts) if evidence_parts else "significant upward trend"

            # Note if short-term contradicts long-term
            if mom is not None and mom < -0.05 and t12 is not None and t12 > 0:
                rationale = f"{ml} is growing long-term ({ev}) but latest MoM is negative ({fmt_pct(mom, signed=True)}); verify sustainability."
            else:
                rationale = f"{ml} is rising ({ev})."

            _has_seg_split = any(int(s.get("n_segments") or 0) >= 2 for s in (a.segments or []))
            _vb_delta = (ts.get("variance_bridge") or {}).get("total_delta") if isinstance(ts.get("variance_bridge"), dict) else None
            _latest_flat = (mom is not None and abs(float(mom)) <= 0.005) or (_vb_delta is not None and abs(float(_vb_delta)) <= 1e-9)
            if _latest_flat or not _has_seg_split:
                add(f"Monitor post-step-change plateau in {mlp}",
                    "Latest period held flat versus prior complete period or lacks multi-segment breakdown; verify whether run-rate plateau reflects steady state or capacity cap over upcoming periods.",
                    rationale, "Medium", "Low", "Commercial analytics", f"{ml} run-rate stability", "Trend")
            else:
                add(f"Reinforce what is driving growth in {mlp}",
                    "Identify which segments and periods contribute most of the growth and direct incremental budget and inventory to them.",
                    rationale, "Medium", "Low", "Commercial analytics", f"{ml} growth by segment", "Trend")
        if ts.get("anomalies"):
            per = ", ".join(x["period"] for x in ts["anomalies"][:3])
            add("Validate anomalous periods", f"Confirm with the business what happened in {per}; if the cause is a data issue, correct it at source.",
                f"{len(ts['anomalies'])} period(s) deviate strongly from their neighbours.", "Medium", "Low", "Data owner", "Anomaly count", "Trend")
        se = ts.get("seasonality")
        if se and se["peak_index"] / max(se["trough_index"], 1e-9) >= 1.3:
            growth_evidence = seasonal_growth_evidence(int(se["peak_month"]))
            rationale = "Seasonality is material."
            if growth_evidence:
                rationale += f" {growth_evidence}."
            add(f"Plan around the {MONTHS[se['peak_month'] - 1]} peak", f"Align stock, staffing and campaigns to the seasonal shape (peak {MONTHS[se['peak_month'] - 1]} {se['peak_index']:.2f}x, trough {MONTHS[se['trough_month'] - 1]} {se['trough_index']:.2f}x).",
                rationale, "Medium", "Low", "Operations / Planning", "Forecast accuracy (MAPE)", "Trend")

    df_rec = getattr(a, "analyzed_frame", None)
    if isinstance(df_rec, pd.DataFrame) and not df_rec.empty:
        col_map = {compact(c): c for c in df_rec.columns}
        metric_col = f.metric if f.metric and f.metric in df_rec.columns else None
        sla_col = next((col_map[k] for k in col_map if k in {"slabreach", "islate", "lateflag"}), None)
        delay_col = next((col_map[k] for k in col_map if k in {"deliverydelaydays", "delaydays"}), None)
        review_col = next((col_map[k] for k in col_map if k in {"averagereviewscore", "reviewscore"}), None)
        freight_col = next((col_map[k] for k in col_map if k in {"freightvalue", "shippingcost", "freight"}), None)

        late_mask = None
        if sla_col is not None:
            late_vals = pd.to_numeric(df_rec[sla_col], errors="coerce")
            valid_sla = late_vals.notna()
            if valid_sla.any():
                late_mask = late_vals.eq(1)
        elif delay_col is not None:
            delay_vals = pd.to_numeric(df_rec[delay_col], errors="coerce")
            valid_sla = delay_vals.notna()
            if valid_sla.any():
                late_mask = delay_vals > 0

        if late_mask is not None and valid_sla.sum() >= 20:
            breach_rate = float(late_mask.loc[valid_sla].mean())
            if breach_rate >= 0.02:
                late_rev = float(pd.to_numeric(df_rec.loc[late_mask, metric_col], errors="coerce").fillna(0).sum()) if metric_col else float(late_mask.sum())
                pop_scale = max(1.0, float(a.totals.get("metric_total") or 0.0) / max(1.0, float(pd.to_numeric(df_rec[metric_col], errors="coerce").fillna(0).sum())) if metric_col else 1.0)
                full_late_rev = late_rev * pop_scale
                review_note = ""
                impact_mult = 1.0
                if review_col is not None:
                    rev_scores = pd.to_numeric(df_rec[review_col], errors="coerce")
                    late_avg = rev_scores.loc[valid_sla & late_mask].mean()
                    ontime_avg = rev_scores.loc[valid_sla & ~late_mask].mean()
                    if pd.notna(late_avg) and pd.notna(ontime_avg):
                        delta = float(ontime_avg - late_avg)
                        review_note = f" Average review score drops from {ontime_avg:.2f} (on-time) to {late_avg:.2f} (late, -{delta:.2f} stars)."
                        impact_mult = 1.0 + max(0.0, delta)
                add(
                    "Reduce late delivery SLA breaches on high-delay fulfillment routes",
                    f"Target the {int(round(int(late_mask.loc[valid_sla].sum()) * pop_scale)):,} late deliveries ({breach_rate:.1%} SLA breach rate) with carrier/dispatch SLA alerts and fulfillment buffer tuning.",
                    f"{breach_rate:.1%} of delivered orders missed estimated delivery dates, exposing {fmt_num(full_late_rev)} in downstream retention/reputation risk.{review_note}",
                    "High", "Medium", "Fulfillment & Logistics", f"Delivery SLA breach rate; {review_col or 'delivery delay'}", "Operational_SLA",
                    impact_score=max(full_late_rev, breach_rate * 1_000_000.0) * impact_mult,
                )

        if freight_col is not None and metric_col is not None:
            freight_vals = pd.to_numeric(df_rec[freight_col], errors="coerce")
            price_vals = pd.to_numeric(df_rec[metric_col], errors="coerce")
            valid_fr = freight_vals.notna() & price_vals.notna() & price_vals.gt(0) & freight_vals.ge(0)
            if valid_fr.sum() >= 20:
                high_fr_mask = valid_fr & freight_vals.gt(0.30 * price_vals)
                high_fr_share = float(high_fr_mask.loc[valid_fr].mean())
                if high_fr_share >= 0.05:
                    pop_scale_fr = max(1.0, float(a.totals.get("metric_total") or 0.0) / max(1.0, float(price_vals.fillna(0).sum())))
                    exposed_freight = float(freight_vals.loc[high_fr_mask].sum()) * pop_scale_fr
                    add(
                        "Address high shipping/freight cost drag (>30% of item price)",
                        f"Audit fulfillment zones, carrier rate tiers, and free-shipping/bundle thresholds on the {high_fr_share:.1%} of records where freight exceeds 30% of price.",
                        f"{high_fr_share:.1%} of valid records incur shipping/freight above 30% of price ({fmt_num(exposed_freight)} in high-ratio freight cost), squeezing conversion and unit economics.",
                        "High", "Medium", "Supply Chain & Pricing", "Freight-to-price ratio; cart conversion", "Freight_Economics",
                        impact_score=max(exposed_freight, high_fr_share * 500_000.0),
                    )

    for s in a.segments[:2]:
        dim = label(s["dim"])
        if s.get("top1_share") is None:
            continue
        is_payment_or_tender = any(tok in compact(str(s["dim"])) for tok in ("payment", "tender", "currency"))
        if not is_payment_or_tender and ((s["n_segments"] >= 4 and s["top3_share"] >= 0.7) or s["top1_share"] >= 0.5):
            exposed_val = float(s["table"].iloc[0]["value"]) if "value" in s["table"].columns and len(s["table"]) else 0.0
            add(f"Protect and de-risk the top {dim} segments",
                f"Put account/coverage plans around {', '.join(map(str, s['table'].index[:3]))}, and set a target to grow the smaller segments so dependency falls.",
                f"{s['table'].index[0]} alone is {fmt_pct(s['top1_share'], 0)} of {mlp} (top 3 = {fmt_pct(s['top3_share'], 0)}).", "Medium" if s["top1_share"] < 0.8 else "High", "High", "Commercial leadership", f"Top-3 {dim} share", "Segments",
                impact_score=exposed_val * 0.1)
        full = s["full"]
        big = full[(full["record_share"] >= 0.02) & (full["index_vs_avg"] < 0.8)].sort_values("record_share", ascending=False).head(2)
        if len(big) and f.metric_agg == "sum":
            names = ", ".join(map(str, big.index))
            gap = float(((s["overall_avg"] - big["avg_per_record"]) * big["records"]).sum())
            add(f"Lift value per record in {names}", f"Review pricing, mix and fulfilment in {names}; these segments have volume but earn well below the average {mlp} per record.",
                f"Closing the gap to average would add about {fmt_num(gap)} of {mlp}.", _bucket(gap / a.totals["metric_total"] if a.totals.get("metric_total") else None), "Low", "Segment owners", f"{ml} per record by {dim}", "Segments",
                impact_score=max(0.0, gap))
        tail = full[full["share"] < 0.01]
        if len(tail) >= 10 and tail["share"].sum() < 0.10 and f.metric_agg == "sum":
            add(f"Review the long tail of {dim}", f"{len(tail)} {dim} values each contribute under 1% (together {fmt_pct(tail['share'].sum(), 1)}). Review support costs, service levels and consolidation options before changing coverage.",
                "Low revenue share alone does not establish negative margin or poor service outcomes.", "Medium", "Medium", "Category / portfolio management", "Number of active segments", "Segments",
                impact_score=float(tail["value"].sum()) if "value" in tail.columns else 0.0)

    d = a.dist
    if d and d.get("top1pct_share_of_total") is not None and d["top1pct_share_of_total"] >= 0.2:
        add("Manage the high-value tail separately", f"The top 1% of rows hold {fmt_pct(d['top1pct_share_of_total'], 0)} of {mlp}. Verify these records and give them dedicated handling (key-account treatment, fraud/error checks).",
            "A few records move the totals.", "High", "Medium", "Finance / Risk", "Top-1% share", "Distribution",
            impact_score=float(a.totals.get("metric_total") or 0) * float(d["top1pct_share_of_total"]) * 0.2)

    cu = a.customers
    if cu.get("available"):
        ent_plur = entity_label(f.entity).lower() if f.entity else "customers"
        ent_sing = entity_label(f.entity, False).lower() if f.entity else "customer"
        is_commerce = any(tok in (f.metric or "").lower() + (f.order or "").lower() for tok in ("order", "invoice", "revenue", "sales", "gmv", "purchase"))
        if cu["repeat_rate"] < 0.2:
            churn_opp = float(a.totals.get("metric_total") or 0) * (1.0 - float(cu["repeat_rate"])) * 0.05
            if is_commerce:
                add("Build a repeat-purchase programme", f"Only {fmt_pct(cu['repeat_rate'], 2)} of {ent_plur} transact twice. Test post-purchase journeys, loyalty incentives and replenishment reminders aimed at the second order.",
                    "Low repeat rate.", "High", "Medium", "CRM / Marketing", f"Repeat {ent_sing} rate; month-1 retention", "Customers",
                    impact_score=churn_opp)
            else:
                add(f"Improve repeat {ent_sing} retention", f"Only {fmt_pct(cu['repeat_rate'], 2)} of {ent_plur} appear more than once. Audit cohort follow-up workflows and test targeted retention interventions.",
                    "Low repeat rate.", "High", "Medium", "Operations / Retention", f"Repeat {ent_sing} rate; month-1 retention", "Customers",
                    impact_score=churn_opp)
        seg = cu["segments"]
        if "At Risk" in seg.index and seg.loc["At Risk", "revenue_share"] >= 0.05:
            at_risk_rev = float(seg.loc["At Risk", "revenue"]) if "revenue" in seg.columns else 0.0
            add(f"Run a win-back programme for at-risk {ent_plur}", f"Target the {int(seg.loc['At Risk', 'customers']):,} at-risk {ent_plur} ({fmt_pct(seg.loc['At Risk', 'revenue_share'], 0)} of {ent_sing} value) with a tailored intervention; hold out a control group to measure uplift.",
                f"High-value {ent_plur} are becoming inactive.", "High", "Low", "CRM / Operations", "Reactivation rate", "Customers",
                impact_score=at_risk_rev)

    _common_levers = (
        "category", "product", "region", "state", "province", "country", "city", "payment",
        "seller", "freight", "shipping", "delivery", "sla", "service", "specialty", "provider",
        "payer", "portfolio", "fund", "instrument", "branch", "facility", "warehouse", "route",
        "carrier", "supplier", "vendor", "plan", "tier", "department", "channel", "campaign",
        "diagnosis", "program", "segment", "market", "territory", "grade", "loan", "attrition",
        "tenure", "severity", "insurance", "term", "readmission", "cohort", "retention",
    )
    c = a.corr
    if c.get("available"):
        p = next((
            p for p in c["pairs"]
            if abs(p["pearson"]) >= 0.5
            and p.get("eligible_for_test")
            and not p.get("possibly_derived")
            and not is_derived_pair(str(p.get("x") or ""), str(p.get("y") or ""), p.get("pearson"))[0]
            and any(token in compact(p["x"] + p["y"]) for token in _common_levers)
        ), None)
        if p:
            grain_txt = f"{f.order}-level" if f.order else (f"{f.entity}-level" if f.entity else "record-level")
            add(f"Investigate driver link between {label(p['x'])} and {label(p['y'])}",
                f"Segment {label(p['y'])} across quartiles of {label(p['x'])} at {grain_txt} grain (observed r={p['pearson']:+.2f}) while controlling for mix shifts before adjusting operating thresholds.",
                f"Strong descriptive association (r={p['pearson']:+.2f}); segment attribution isolates operational leverage.", "Low", "Medium", "Operations / Analytics", f"{label(p['y'])} by {label(p['x'])} quartile", "Correlation")

    bad = a.missing[(a.missing["missing_pct"] >= 0.2) & (a.missing["missing"] > 0)].head(3)
    if len(bad):
        add("Fix data capture for sparsely populated fields", "Make these fields mandatory or default-validated at the source system: " + ", ".join(bad["column"]) + ".",
            "Large missing shares limit what can be analysed.", "Medium", "Medium", "Data engineering / System owners", "Completeness %", "Quality")

    # Keep action suggestions tied to operating levers with a measured field behind them.
    recs = [r for r in recs if any(token in compact(" ".join(str(r.get(k, "")) for k in ("title", "action", "kpi_to_track", "evidence"))) for token in _common_levers)]
    rank = {"High": 3, "Medium": 2, "Low": 1}
    recs.sort(key=lambda r: (-(rank[r["impact"]] * 2 - rank[r["effort"]]), -float(r.get("impact_score", 0.0)), r["title"]))
    for i, r in enumerate(recs, 1):
        r["id"] = f"REC-{i:02d}"
        r["priority"] = i
        r["quadrant"] = f"{r['impact']} Impact / {r['effort']} Effort"
    return recs


def impact_effort_lines(recs: list[dict[str, Any]]) -> list[str]:
    """Report-ready lines in the directive format the existing PDF/DOCX writers understand."""
    if not recs:
        return ["No data-driven priorities could be derived from the available fields."]
    lines: list[str] = []
    for imp in ("High", "Medium", "Low"):
        for eff in ("Low", "Medium", "High"):
            items = [r for r in recs if r["impact"] == imp and r["effort"] == eff]
            if not items:
                continue
            lines.append(f"### {imp} Impact / {eff} Effort")
            lines.extend(f"- {r['title']}: {r['action']}" for r in items)
    return lines


def as_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas containers to plain JSON types (used for analysis_summary.json)."""
    if obj is None or type(obj) is str or type(obj) is bool or type(obj) is int:
        return obj
    if type(obj) is float:
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {str(k): as_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_jsonable(v) for v in obj]
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, Decimal):
        number = float(obj)
        return number if math.isfinite(number) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.datetime64):
        return None if np.isnat(obj) else pd.Timestamp(obj).isoformat()
    if isinstance(obj, np.ndarray):
        return as_jsonable(obj.tolist())
    if isinstance(obj, pd.Period):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return json_frame(obj)
    if isinstance(obj, pd.Series):
        return {str(k): as_jsonable(v) for k, v in obj.items()}
    return obj


def json_frame(df: pd.DataFrame) -> list[dict[str, Any]]:
    d = df.reset_index()
    return [{str(k): as_jsonable(v) for k, v in row.items()} for row in d.to_dict("records")]
