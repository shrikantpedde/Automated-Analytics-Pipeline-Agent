"""Canonical unit classification, period-change labeling, domain owners, and unit QA validation.

Single source of truth shared across ``semantic_profile.py``, ``semantic_plan.py``,
``metrics_registry.py``, ``chat_context.py``, ``engine.py``, ``docs.py``, ``api.py``,
and ``qa_gate.py`` so units, period labels, and owners never contradict across artifacts.
"""
from __future__ import annotations

import re
from typing import Any


_ISO_CURRENCY_TOKENS = {
    "AED", "AUD", "BRL", "CAD", "CHF", "CNY", "EUR", "GBP",
    "INR", "JPY", "KRW", "MXN", "NZD", "RUB", "SEK", "SGD", "USD", "ZAR",
}

_MONETARY_NAME_TOKENS = {
    "amount", "arr", "balance", "bookings", "charge", "charges", "cost", "cogs",
    "credit", "debit", "expense", "fee", "fees", "freight", "gmv", "income",
    "mrr", "payment", "price", "profit", "revenue", "salary", "sales",
    "spend", "total_value", "turnover",
}

_PHYSICAL_RATE_TOKENS = {
    "baud", "bit", "bpm", "flow", "frame", "hash", "heart", "pulse", "respiratory",
    "sample", "sampling",
}

_COUNT_EXACT_TOKENS = {
    "count", "cnt", "headcount", "seats", "seat", "quantity", "qty",
    "defects", "tickets", "visits", "orders", "customers", "accounts",
    "subscribers", "patients", "employees", "clicks", "impressions",
    "conversions", "sessions", "incidents", "units",
}

_PERCENT_TOKENS = {"pct", "percent", "percentage", "ctr", "cvr"}
_RATE_WORD_TOKENS = {
    "attrition", "breach", "churn", "conversion", "default", "dropout",
    "margin", "pass", "rate", "readmission", "retention", "share", "utilization",
}

_DURATION_SUFFIX_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("milliseconds", "millisecond", "msec", "ms"), "milliseconds"),
    (("seconds", "second", "secs", "sec"), "seconds"),
    (("minutes", "minute", "mins", "min"), "minutes"),
    (("hours", "hour", "hrs", "hr"), "hours"),
    (("days", "day", "los"), "days"),
    (("months", "month", "tenure"), "months"),
    (("years", "year"), "years"),
)

_GRAIN_CHANGE_META: dict[str, tuple[str, str]] = {
    "D": ("Day-over-Day Change", "DoD"),
    "DAY": ("Day-over-Day Change", "DoD"),
    "DAILY": ("Day-over-Day Change", "DoD"),
    "W": ("Week-over-Week Change", "WoW"),
    "WEEK": ("Week-over-Week Change", "WoW"),
    "WEEKLY": ("Week-over-Week Change", "WoW"),
    "M": ("Month-over-Month Change", "MoM"),
    "MONTH": ("Month-over-Month Change", "MoM"),
    "MONTHLY": ("Month-over-Month Change", "MoM"),
    "Q": ("Quarter-over-Quarter Change", "QoQ"),
    "QUARTER": ("Quarter-over-Quarter Change", "QoQ"),
    "QUARTERLY": ("Quarter-over-Quarter Change", "QoQ"),
    "Y": ("Year-over-Year Change", "YoY"),
    "A": ("Year-over-Year Change", "YoY"),
    "YEAR": ("Year-over-Year Change", "YoY"),
    "YEARLY": ("Year-over-Year Change", "YoY"),
    "ANNUAL": ("Year-over-Year Change", "YoY"),
}


def name_tokens(name: Any) -> tuple[str, ...]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name or ""))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return tuple(re.findall(r"[a-z0-9]+", spaced.casefold()))


def _currency_iso_from_text(text: Any) -> str | None:
    toks = name_tokens(text)
    for tok in toks:
        up = tok.upper()
        if up in _ISO_CURRENCY_TOKENS:
            return up
    return None


def _verified_currency_code(currency: dict[str, Any] | None, *, name: Any = "", patterns: tuple[str, ...] = ()) -> str | None:
    if isinstance(currency, dict):
        if currency.get("mixed"):
            return "MIXED"
        code = str(currency.get("code") or "").strip().upper()
        if code in _ISO_CURRENCY_TOKENS:
            return code
    iso_col = _currency_iso_from_text(name)
    if iso_col:
        return iso_col
    for pat in patterns:
        ps = str(pat)
        if ps.startswith("currency_symbol:"):
            marker = ps.split(":", 1)[1].strip()
            if marker in _ISO_CURRENCY_TOKENS:
                return marker
            if marker == "USD-or-local-dollar":
                return "USD"
    return None


def _is_physical_rate_tokens(tokens: tuple[str, ...]) -> bool:
    return bool(set(tokens) & _PHYSICAL_RATE_TOKENS) and not bool(set(tokens) & _PERCENT_TOKENS)


def canonical_unit_for_column(
    name: Any,
    *,
    dtype: Any = "",
    sample_patterns: tuple[str, ...] = (),
    sample_values: Any = None,
    currency: dict[str, Any] | None = None,
    display: Any = "",
    kpi_key: Any = "",
    for_semantic_column_profile: bool = False,
) -> str | None:
    """Return the canonical unit classification for a column or KPI name/metadata.

    Guarantees domain-neutral, fail-closed semantics:
    - Duration columns return ``seconds`` / ``minutes`` / ``hours`` / ``days`` / ``months`` / ``milliseconds`` / ``duration`` (NEVER ``percent``).
    - Count columns return ``count`` (NEVER ``amount`` or ``number``).
    - Percentage KPIs / columns formatted as ``%`` or ``*_pct``/``*_percent``/rate metrics return ``percent`` (distinct from decimal ``ratio``).
    - Monetary columns return ``currency:<ISO>`` (or ``currency`` in raw column profiles with currency evidence) ONLY when currency is verified in source data, otherwise ``monetary_unspecified``.
    """
    text = str(name or "").strip()
    key_text = str(kpi_key or "").strip().casefold()
    disp = str(display or "").strip()
    tokens = name_tokens(text)
    key_tokens = name_tokens(key_text) if key_text else ()
    all_tokens = tokens + tuple(t for t in key_tokens if t not in tokens)
    token_set = set(all_tokens)
    compact = "".join(tokens)

    # 1. Explicit date / text types from dtype when no numeric override
    dtype_upper = str(dtype or "").upper()
    if any(t in dtype_upper for t in ("TIMESTAMP", "DATE")) and not (token_set & _COUNT_EXACT_TOKENS):
        return "date"

    # 1b. Missingness share KPIs (e.g. "Defect Count Missing", key="metric_missing") measure percentage, never count/duration
    is_missing_share_kpi = (
        key_text in {"metric_missing", "quarantined_rows"}
        or (len(tokens) >= 2 and tokens[-1] == "missing" and (disp.endswith("%") or tokens[0] != "is"))
    )
    if is_missing_share_kpi:
        return "percent"

    # 1c. Explicit boolean indicators (_flag, is_*, has_*) are indicators, not durations or ratios
    if ("flag" in token_set or (tokens and tokens[0] in {"is", "has"})) and not (token_set & _PERCENT_TOKENS):
        return "number"

    # 2. Duration check MUST run BEFORE generic rate/ratio/percent checks so
    # substrings like "duration" never collide with "ratio".
    is_rate_of_duration = bool(token_set & (_PERCENT_TOKENS | {"rate", "ratio"})) and not _is_physical_rate_tokens(tokens)
    if not is_rate_of_duration:
        for suffixes, canonical_unit in _DURATION_SUFFIX_MAP:
            if (tokens and tokens[-1] in suffixes) or (token_set & set(suffixes) and "score" not in token_set):
                # Avoid matching standalone "day" inside identifiers like "order_day_of_week" if not numeric duration
                if canonical_unit == "days" and tokens[-1] == "day" and "date" in token_set:
                    continue
                return canonical_unit
        if (token_set & {"duration", "latency", "lag", "delay"}) or compact.endswith(("duration", "latency", "delay")):
            return "duration"

    # 3. Physical sensor/signal rates without percentage indicators remain plain numeric rates
    if _is_physical_rate_tokens(tokens):
        return "number"

    # 4. Percentage vs Ratio (distinct: NEVER mix percent with raw decimal ratio unless % formatted)
    has_pct_suffix = ("percentage_suffix" in (sample_patterns or ())) or disp.endswith("%")
    is_period_pct_key = key_text in {"mom", "yoy", "wow", "qoq", "dod", "t12m", "repeat_rate", "cancel_rate", "top_share", "top_category_share", "top5_category_share", "bottom_category_share", "margin", "freight_to_revenue", "target_event_rate"}
    if is_period_pct_key or has_pct_suffix or (token_set & _PERCENT_TOKENS):
        if has_pct_suffix or is_period_pct_key or (token_set & _PERCENT_TOKENS):
            return "percent"

    if any(
        w in text.casefold()
        for w in ("week-over-week", "month-over-month", "quarter-over-quarter", "year-over-year", "day-over-day")
    ):
        return "percent"

    # Explicit non-count rate / share KPIs (pass_rate, defect_rate, churn_rate, readmission_rate, attrition_rate, sla_breach_rate)
    if ("rate" in token_set or "share" in token_set) and not _is_physical_rate_tokens(tokens):
        if disp and not disp.endswith("%") and "ratio" in token_set:
            return "ratio"
        return "percent"
    if "margin" in token_set and "amount" not in token_set and "profit" not in token_set:
        return "percent"
    if ("ratio" in token_set or "roas" in token_set or "index" in token_set) and not has_pct_suffix:
        return "ratio"

    # 5. Count indicators (must beat monetary/number defaults on *_count, *_cnt, num_*, defect*, seats, etc.)
    is_price_or_cost = bool(token_set & {"price", "cost", "fee", "value", "amount", "revenue", "sales", "salary", "mrr", "arr", "spend"})
    if (
        compact.startswith("num") and len(tokens) >= 2 and tokens[0] in {"num", "number", "count", "cnt", "total"}
    ) or (
        bool(token_set & {"count", "cnt", "headcount", "seats", "seat", "quantity", "qty", "units"})
        and not is_price_or_cost
    ) or (
        not is_price_or_cost
        and not (token_set & {"rate", "ratio", "pct", "percent", "percentage", "duration", "seconds", "minutes", "hours", "days"})
        and any(t.startswith(("defect", "ticket", "visit", "incident", "order", "customer", "subscriber")) for t in tokens)
        and (token_set & {"total", "count", "cnt", "defects", "defect", "tickets", "visits", "incidents", "orders", "customers", "seats", "headcount", "units", "qty", "quantity"} or compact.startswith(("total", "distinct", "num", "unique")))
    ):
        return "count"

    # Fallback count detection for column names ending with plural entity nouns or count suffixes
    if not is_price_or_cost and tokens and tokens[-1] in {
        "count", "cnt", "defects", "defect", "tickets", "visits", "headcount", "seats",
        "orders", "customers", "sessions", "clicks", "impressions", "conversions", "rows", "records", "incidents",
    }:
        return "count"

    # 6. Scores / distances / weights / physical units
    if "score" in token_set or "rating" in token_set or "stars" in token_set:
        if "credit" in token_set or not (token_set & _MONETARY_NAME_TOKENS):
            return "score"
    if token_set & {"weight", "kg", "grams", "gram", "lbs", "oz"} or compact.endswith(("weight", "mass")):
        return "weight"
    if token_set & {"distance", "km", "miles", "meters"} or compact.endswith("distance"):
        return "distance"

    # 7. Monetary metrics (NEVER invent USD/BRL/INR when source has no verified currency)
    has_currency_pattern = any(str(p).startswith("currency_symbol:") for p in (sample_patterns or ()))
    is_monetary = bool(token_set & _MONETARY_NAME_TOKENS) or has_currency_pattern or bool(_currency_iso_from_text(text))
    if not is_monetary and key_text in {"metric_total", "total_gmv", "avg_order_value", "avg_per_record", "median", "p90", "total_freight", "top_category_gmv", "bottom_category_gmv"}:
        # Delegate strictly to column semantics if available
        pass

    if is_monetary:
        code = _verified_currency_code(currency, name=text, patterns=tuple(sample_patterns or ()))
        if for_semantic_column_profile:
            if code and code != "MIXED":
                return "currency"
            return "monetary_unspecified"
        if code and code != "MIXED":
            return f"currency:{code}"
        return "monetary_unspecified"

    # 8. String / numeric fallbacks
    if any(t in dtype_upper for t in ("VARCHAR", "TEXT", "STRING", "CHAR")) and not is_monetary:
        return "text"
    return "number" if any(t in dtype_upper for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUM", "BIGINT")) else None


def period_change_metadata(
    grain: Any,
    latest_period: Any = None,
    comparison_period: Any = None,
) -> tuple[str, str, str]:
    """Return consistent ``(kpi_name, short_tag, definition_template)`` for a period grain."""
    key = str(grain or "M").strip().upper()
    name, tag = _GRAIN_CHANGE_META.get(key, ("Period-over-Period Change", "PoP"))
    comp = str(comparison_period or "").strip()
    if comp:
        definition = f"Latest complete period versus {comp} ({tag})."
    elif latest_period:
        definition = f"Latest complete period ({latest_period}) versus prior complete period ({tag})."
    else:
        definition = f"Latest complete period versus prior complete period ({tag})."
    return name, tag, definition


def derive_kpi_owner(domain: Any = "", kpi_key: Any = "", kpi_name: Any = "", metric_name: Any = "") -> str:
    """Derive a domain-appropriate KPI owner without hardcoding retail titles everywhere."""
    dom = str(domain or "").strip().casefold()
    combined = f"{kpi_key} {kpi_name} {metric_name}".casefold()

    if any(tok in combined for tok in ("quarantine", "data quality", "completeness", "validity", "duplicate")):
        return "Data Governance / Analytics Engineering"
    if any(tok in combined for tok in ("repeat", "churn", "retention", "cohort", "rfm", "ltv", "customer")):
        if any(k in dom for k in ("saas", "subscription")):
            return "Customer Success / Retention"
        return "CRM / Retention"
    if any(tok in combined for tok in ("sla", "delivery", "freight", "shipping", "transit", "carrier", "fulfillment")):
        return "Fulfillment & Logistics"

    if any(k in dom for k in ("manufactur", "quality_control", "qc", "industrial", "operations")):
        if any(tok in combined for tok in ("cycle", "duration", "latency", "throughput")):
            return "Production / Industrial Engineering"
        return "Quality / Operations"
    if any(k in dom for k in ("saas", "subscription")):
        return "Revenue / Subscription Operations"
    if any(k in dom for k in ("health", "clinical", "medical", "hospital")):
        return "Clinical Operations"
    if any(k in dom for k in ("hr", "human resource", "human_resource", "people", "workforce", "talent")):
        return "People Operations"
    if any(k in dom for k in ("finance", "banking", "ledger", "accounting", "loan", "credit")):
        return "Finance / Accounting"
    if any(k in dom for k in ("market", "campaign", "ad_", "ads", "funnel")):
        return "Growth / Marketing Operations"
    if any(k in dom for k in ("supply", "logistics", "inventory")):
        return "Supply Chain / Operations"
    if any(tok in combined for tok in ("margin", "profit", "balance", "debit", "credit")):
        return "Finance / Accounting"
    return "Commercial / Revenue Operations"


def derive_quarantine_definition(
    domain: Any = "",
    quarantine_by_table: dict[str, Any] | None = None,
    row_counts: dict[str, Any] | None = None,
) -> str:
    """Describe actual triggered quarantine rules cleanly rather than injecting retail prose."""
    rules: list[str] = []
    if isinstance(quarantine_by_table, dict):
        for entry in quarantine_by_table.values():
            if not isinstance(entry, dict):
                continue
            for item in entry.get("rules") or []:
                if isinstance(item, dict):
                    rtxt = str(item.get("rule") or "").strip()
                    rcnt = int(item.get("rows") or 0)
                    if rtxt and rcnt > 0 and rtxt not in rules:
                        rules.append(rtxt)
    quarantined = int((row_counts or {}).get("business_rule_quarantined_rows") or 0)
    conflicts = int((row_counts or {}).get("conflicting_key_rows") or 0)
    parts: list[str] = []
    if rules:
        parts.append("triggered rules: " + "; ".join(rules[:4]))
    if conflicts > 0:
        parts.append(f"{conflicts:,} conflicting duplicate-key row(s)")
    if parts:
        return (
            f"Share of raw source rows excluded by data-integrity/business-rule quarantine "
            f"({', '.join(parts)})."
        )
    if quarantined == 0:
        return "Share of raw source rows excluded by data-integrity/business-rule quarantine (0 rows triggered)."
    dom = str(domain or "").strip()
    dom_note = f" within {dom} domain rules" if dom and dom.lower() not in {"unknown", "generic", "general"} else ""
    return f"Share of raw source rows excluded by data-integrity/business-rule quarantine{dom_note}."


def validate_unit_semantics(kpi_records: list[dict[str, Any]]) -> list[str]:
    """Fail-closed validation checking KPI metadata for impossible or contradictory units/labels."""
    issues: list[str] = []
    for item in kpi_records or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("kpi") or item.get("key") or "").strip()
        key = str(item.get("key") or "").strip().casefold()
        unit = str(item.get("unit") or "").strip().casefold()
        definition = str(item.get("definition") or "").strip()
        display = str(item.get("display") or item.get("value") or "").strip()
        src = str(item.get("source_columns") or item.get("source_column") or name).strip()
        if not name and not key:
            continue

        combined = f"{key} {name} {src}"
        toks = set(name_tokens(combined))
        name_low = name.casefold()
        def_low = definition.casefold()
        is_period_change = (
            key in {"mom", "wow", "yoy", "qoq", "dod", "t12m"}
            or any(
                p in name_low
                for p in ("week-over-week", "month-over-month", "quarter-over-quarter", "year-over-year", "day-over-day", "period-over-period")
            )
        )
        name_toks = name_tokens(name)
        is_missing_share = (
            key in {"metric_missing", "quarantined_rows"}
            or (len(name_toks) >= 2 and name_toks[-1] == "missing")
        )

        # Rule 1: Duration fields MUST NOT carry percent, ratio, amount, or currency units
        is_duration_subject = (
            not is_period_change
            and not is_missing_share
            and bool(
                toks & {"seconds", "second", "sec", "minutes", "minute", "min", "hours", "hour", "hrs", "days", "months", "duration", "latency"}
            )
            and not bool(toks & (_PERCENT_TOKENS | {"rate", "ratio"}))
        )
        if is_duration_subject and (
            unit in {"percent", "%", "ratio", "amount"} or unit.startswith("currency") or unit == "monetary_unspecified"
        ):
            issues.append(f"Unit contradiction for duration KPI {name!r}: labeled unit={unit!r}.")

        # Rule 2: Count fields MUST NOT carry amount, number, percent, or currency units
        is_price_or_money = bool(toks & {"price", "cost", "fee", "revenue", "gmv", "mrr", "arr", "salary", "amount", "payment", "spend", "freight"})
        is_count_subject = (
            not is_period_change
            and not is_missing_share
            and not is_price_or_money
            and not bool(toks & (_PERCENT_TOKENS | {"rate", "ratio"}))
            and (
                bool(toks & {"count", "cnt", "headcount", "seats"})
                or (key in {"orders", "customers", "unique_customers", "total_rows"} or key.startswith("count_"))
                or any(tok in {"defects", "defect", "tickets", "visits", "incidents"} for tok in toks) and "score" not in toks
            )
        )
        if is_count_subject and unit in {"amount", "number", "percent", "%"} or (is_count_subject and unit.startswith("currency")):
            issues.append(f"Unit contradiction for count KPI {name!r}: labeled unit={unit!r}.")

        # Rule 3: Period-over-period wording consistency
        for phrase, expected_tag in (
            ("week-over-week", "(wow)"),
            ("month-over-month", "(mom)"),
            ("quarter-over-quarter", "(qoq)"),
            ("year-over-year", "(yoy)"),
            ("day-over-day", "(dod)"),
        ):
            if phrase in name_low:
                for other_tag in ("(wow)", "(mom)", "(qoq)", "(yoy)", "(dod)"):
                    if other_tag != expected_tag and other_tag in def_low:
                        issues.append(
                            f"Period label contradiction for {name!r}: definition contains {other_tag} instead of {expected_tag}."
                        )

        # Rule 4: Percentage-formatted rate/change KPIs must NOT mix % display with non-percent/amount/count units
        if display.endswith("%") and unit in {"amount", "count", "number", "seconds", "minutes", "hours", "days"}:
            issues.append(f"Display/unit contradiction for {name!r}: display={display!r} with unit={unit!r}.")
        if (toks & _PERCENT_TOKENS) and unit in {"amount", "count", "number", "monetary_unspecified"}:
            issues.append(f"Percent KPI {name!r} has invalid unit={unit!r}.")
        # Strict distinction: % formatted change/rate KPIs in kpi_definitions / custom_kpis must use percent, not ambiguous 'ratio' or 'amount'
        if any(p in name_low for p in ("week-over-week", "month-over-month", "quarter-over-quarter", "year-over-year")) and unit != "percent":
            issues.append(f"Period-change KPI {name!r} must have unit='percent', got unit={unit!r}.")

    return issues


_RATE_OR_AVG_TOKENS = {
    "duration", "latency", "lag", "delay", "milliseconds", "seconds", "second", "sec",
    "minutes", "minute", "min", "hours", "hour", "hrs", "days", "months", "years",
    "score", "rating", "stars", "pct", "percent", "percentage", "rate", "ratio",
    "roas", "ctr", "cvr", "cac", "aov", "arpu", "avg", "average", "mean", "median",
    "tenure", "age", "los",
}

_STOCK_SNAPSHOT_TOKENS = {
    "balance", "headcount", "employees", "inventory", "subscribers",
    "seats", "mrr", "arr", "salary",
}

_FLOW_ADDITIVE_TOKENS = {
    "revenue", "gmv", "sales", "amount", "debit", "credit", "spend", "profit",
    "cost", "cogs", "freight", "payment", "clicks", "impressions", "conversions",
    "defects", "defect", "visits", "orders", "quantity", "qty", "units", "tickets",
}


def classify_aggregation_semantics(
    name: Any,
    *,
    unit: str | None = None,
    is_longitudinal: bool = False,
) -> str:
    """Classify a numeric measure into ``rate_or_average``, ``stock_snapshot``, or ``flow_additive``."""
    tokens = name_tokens(name)
    tset = set(tokens)
    compact = "".join(tokens)
    u = str(unit or "").strip().casefold()

    # Unit price / unit cost must never be summed vertically as total revenue/cost
    if (
        ("price" in tset and "unit" in tset)
        or ("cost" in tset and "unit" in tset)
        or compact in {"unitprice", "priceperunit", "unitcost", "costperunit", "avgsalary"}
    ):
        return "rate_or_average"

    if u in {"percent", "ratio", "score", "milliseconds", "seconds", "minutes", "hours", "days", "months", "years", "duration"}:
        return "rate_or_average"

    # Exception: explicit counts of discrete events like defect_count, visit_count are flow/additive
    is_discrete_event_count = bool(tset & {"count", "cnt"}) and not bool(tset & {"headcount"})
    if is_discrete_event_count and not (tset & {"avg", "average", "mean", "median", "rate", "pct", "percent"}):
        return "flow_additive"

    # Physical measurements (vitals, biometrics, physical dimensions) aggregate by mean, never ratio/percent
    if _is_physical_rate_tokens(tokens) or (
        (tset & {"weight", "height", "length", "width", "depth", "bmi", "glucose", "cholesterol", "temperature", "temp", "humidity", "pressure"})
        and not bool(tset & (_PERCENT_TOKENS | {"ratio"}))
    ):
        return "physical_measurement"

    if (tset & _RATE_OR_AVG_TOKENS) and not (tset & {"count", "cnt", "revenue", "sales", "gmv", "spend", "amount"}):
        return "rate_or_average"

    if (tset & _STOCK_SNAPSHOT_TOKENS) or compact in {"inventoryonhand", "stockonhand", "accountbalance", "closingbalance", "activesubscribers", "activeemployees"}:
        if is_longitudinal or "salary" in tset:
            return "stock_snapshot"
        # Single-snapshot per-account MRR/ARR sums cleanly across distinct accounts
        if tset & {"mrr", "arr", "balance", "headcount", "subscribers", "inventory", "seats"}:
            return "stock_snapshot"

    return "flow_additive"


def recommended_aggregation(
    name: Any,
    *,
    unit: str | None = None,
    is_longitudinal: bool = False,
) -> str:
    """Return ``mean`` / ``snapshot`` / ``sum`` respecting Stock-vs-Flow and non-additive invariants."""
    sem = classify_aggregation_semantics(name, unit=unit, is_longitudinal=is_longitudinal)
    if sem in {"rate_or_average", "physical_measurement"}:
        return "mean"
    if sem == "stock_snapshot":
        tokens = set(name_tokens(name))
        if is_longitudinal or "salary" in tokens or "seats" in tokens:
            return "mean"
    return "sum"


def detect_ratio_of_sums_specs(columns: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Detect numerator/denominator column pairs that must be aggregated as SUM(num) / NULLIF(SUM(den), 0)."""
    norm_map = {re.sub(r"[^a-z0-9]", "", str(c).casefold()): str(c) for c in columns}

    def _find(*candidates: str) -> str | None:
        for cand in candidates:
            if cand in norm_map:
                return norm_map[cand]
        return None

    specs: list[dict[str, Any]] = []
    clicks = _find("clicks", "adclicks", "totalclicks")
    impr = _find("impressions", "adimpressions", "totalimpressions")
    conv = _find("conversions", "totalconversions", "leads", "signups")
    spend = _find("spend", "adspend", "cost", "marketingcost", "mediacost")
    rev = _find("revenue", "conversionvalue", "attrrevenue", "sales", "gmv")
    defects = _find("defects", "defectcount", "totaldefects", "rejectedunits")
    inspected = _find("unitsinspected", "inspectedunits", "batchsize", "totalunits", "samplecount", "producedunits")
    readmit = _find("readmitted", "readmissionflag", "isreadmitted")

    if clicks and impr:
        specs.append({"key": "ctr", "name": "Click-Through Rate (CTR)", "num": clicks, "den": impr, "unit": "percent", "formula": f"SUM({clicks}) / SUM({impr})"})
    if conv and clicks:
        specs.append({"key": "cvr", "name": "Conversion Rate (CVR)", "num": conv, "den": clicks, "unit": "percent", "formula": f"SUM({conv}) / SUM({clicks})"})
    if rev and spend:
        specs.append({"key": "roas", "name": "Return on Ad Spend (ROAS)", "num": rev, "den": spend, "unit": "ratio", "formula": f"SUM({rev}) / SUM({spend})"})
    if spend and conv:
        specs.append({"key": "cac", "name": "Cost per Acquisition (CPA / CAC)", "num": spend, "den": conv, "unit": "monetary", "formula": f"SUM({spend}) / SUM({conv})"})
    if defects and inspected:
        specs.append({"key": "defect_rate", "name": "Defect Rate", "num": defects, "den": inspected, "unit": "percent", "formula": f"SUM({defects}) / SUM({inspected})"})
    if readmit:
        specs.append({"key": "readmission_rate", "name": "Readmission Rate", "num": readmit, "den": "*", "unit": "percent", "formula": f"AVG(positive {readmit})"})
    return specs

