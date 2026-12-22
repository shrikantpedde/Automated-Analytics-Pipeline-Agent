"""Role-aware preparation of the canonical master table for statistical analysis."""
from __future__ import annotations

import math
import re
from typing import Any

from src.analytics_guardrails import classify_column_role, is_internal_column
from src.cleaning import is_date_like_column

from .sql_utils import qi, ql


_DIMENSION_ROLES = {
    "categorical", "business_segment", "business_lever", "geography",
    "geographic_identifier", "lifecycle_status",
}
_ACCOUNTING_TOKENS = (
    "revenue", "sales", "gmv", "amount", "price", "cost", "expense", "spend",
    "income", "payment", "balance", "debit", "credit", "charge", "fee", "tax",
    "transaction", "turnover", "profit", "total", "margin", "discount", "freight", "shipping",
    "refund", "adjustment", "rebate", "mrr", "arr", "recurring", "subscription", "billing",
    "ledger", "journal", "posting", "movement",
)
_ENTITY_TOKENS = ("customer", "client", "user", "account", "member", "patient", "subscriber", "employee", "vendor", "supplier", "provider")
_NUMERIC_TEXT_TOKENS = (
    "revenue", "sales", "gmv", "amount", "price", "cost", "expense", "spend", "income",
    "payment", "balance", "debit", "credit", "charge", "fee", "tax", "transaction", "turnover",
    "profit", "total", "margin", "discount", "refund", "adjustment", "rebate", "freight",
    "quantity", "qty", "units", "count", "days", "duration", "delay", "weight", "distance", "rate",
)
_DIMENSION_NAME_TOKENS = (
    "category", "categories", "city", "state", "country", "region", "segment", "status", "method",
    "type", "class", "group", "brand", "gender", "channel", "department", "territory", "source", "plan",
)
_LIFECYCLE_MEASURE_TOKENS = ("delivery", "deliver", "ship", "delay", "duration", "leadtime", "lag", "sla", "breach")


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _snake(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_") or "field"


def _numeric_type(dtype: str) -> bool:
    return any(token in str(dtype).upper() for token in (
        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
        "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL",
    ))


def _fresh_name(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def _column_roles(con: Any, table: str, columns: list[dict[str, str]]) -> dict[str, str]:
    sample = con.execute(f"SELECT * FROM {qi(table)} LIMIT 1000").fetchdf()
    roles: dict[str, str] = {}
    for column in columns:
        name, dtype = str(column["name"]), str(column["type"])
        values = sample[name].dropna().head(500).tolist() if name in sample else None
        roles[name] = classify_column_role(name, values, dtype)
    return roles


def _choose(columns: list[dict[str, str]], predicate: Any, priorities: tuple[str, ...]) -> str | None:
    candidates = [str(column["name"]) for column in columns if predicate(str(column["name"]), str(column["type"]))]
    if not candidates:
        return None
    normalized = {_normalized(name): name for name in candidates}
    for preferred in priorities:
        for key, name in normalized.items():
            if preferred in key:
                return name
    return candidates[0]


def _measure_stats(con: Any, table: str, candidates: list[str]) -> dict[str, dict[str, Any]]:
    if not candidates:
        return {}
    expressions: list[str] = []
    indexes: dict[str, dict[str, int]] = {}
    for index, name in enumerate(candidates):
        value = f"TRY_CAST({qi(name)} AS DOUBLE)"
        finite = f"{value} IS NOT NULL AND isfinite({value})"
        positive_value = f"CASE WHEN {finite} AND {value} > 0 THEN {value} ELSE NULL END"
        fields: dict[str, int] = {}
        for key, expression in (
            ("count", f"COUNT(*) FILTER (WHERE {finite})"),
            ("minimum", f"MIN({value}) FILTER (WHERE {finite})"),
            ("median", f"MEDIAN({value}) FILTER (WHERE {finite})"),
            ("q1", f"quantile_cont({value}, 0.25) FILTER (WHERE {finite})"),
            ("q3", f"quantile_cont({value}, 0.75) FILTER (WHERE {finite})"),
            ("skew", f"SKEWNESS({value}) FILTER (WHERE {finite})"),
            ("p995", f"quantile_cont({value}, 0.995) FILTER (WHERE {finite})"),
            ("log_med", f"MEDIAN(CASE WHEN {finite} AND {value} >= 0 THEN LN({value} + 1.0) ELSE NULL END)"),
            ("log_q1", f"quantile_cont(LN({positive_value}), 0.25)"),
            ("log_q3", f"quantile_cont(LN({positive_value}), 0.75)"),
            ("missing", f"COUNT(*) FILTER (WHERE {qi(name)} IS NULL OR NOT isfinite(TRY_CAST({qi(name)} AS DOUBLE)))"),
        ):
            fields[key] = len(expressions)
            expressions.append(expression)
        indexes[name] = fields
    row = con.execute(f"SELECT {', '.join(expressions)} FROM {qi(table)}").fetchone() or ()
    stats = {name: {key: row[position] for key, position in fields.items()} for name, fields in indexes.items()}
    medians = {name: item["median"] for name, item in stats.items() if item["count"] and item["median"] is not None}
    if medians:
        mad_expressions: list[str] = []
        mad_indexes: dict[str, int] = {}
        log_mad_indexes: dict[str, int] = {}
        for name, median in medians.items():
            value = f"TRY_CAST({qi(name)} AS DOUBLE)"
            finite = f"{value} IS NOT NULL AND isfinite({value})"
            mad_indexes[name] = len(mad_expressions)
            mad_expressions.append(
                f"MEDIAN(ABS({value} - {float(median):.17g})) FILTER (WHERE {finite})"
            )
            log_med = stats[name].get("log_med")
            if log_med is not None and math.isfinite(float(log_med)):
                log_mad_indexes[name] = len(mad_expressions)
                mad_expressions.append(
                    f"MEDIAN(CASE WHEN {finite} AND {value} >= 0 THEN ABS(LN({value} + 1.0) - {float(log_med):.17g}) ELSE NULL END)"
                )
        mad_row = con.execute(f"SELECT {', '.join(mad_expressions)} FROM {qi(table)}").fetchone() or ()
        for name, position in mad_indexes.items():
            stats[name]["mad"] = mad_row[position]
        for name, position in log_mad_indexes.items():
            stats[name]["log_mad"] = mad_row[position]
    return stats


def _numeric_text_fields(con: Any, table: str, columns: list[dict[str, str]]) -> set[str]:
    """Find measure-like text fields that are consistently numeric and should be cast."""
    candidates = [
        str(column["name"]) for column in columns
        if any(token in _normalized(str(column["name"])) for token in _NUMERIC_TEXT_TOKENS)
        and not any(token in _normalized(str(column["name"])) for token in _DIMENSION_NAME_TOKENS)
        and any(token in str(column["type"]).upper() for token in ("VARCHAR", "CHAR", "STRING", "TEXT"))
    ]
    if not candidates:
        return set()
    expressions: list[str] = []
    indexes: dict[str, tuple[int, int]] = {}
    for name in candidates:
        text = f"NULLIF(TRIM(CAST({qi(name)} AS VARCHAR)), '')"
        numeric = f"TRY_CAST({text} AS DOUBLE)"
        finite = f"{numeric} IS NOT NULL AND isfinite({numeric})"
        indexes[name] = (len(expressions), len(expressions) + 1)
        expressions.extend((
            f"COUNT(*) FILTER (WHERE {text} IS NOT NULL)",
            f"COUNT(*) FILTER (WHERE {text} IS NOT NULL AND {finite})",
        ))
    row = con.execute(f"SELECT {', '.join(expressions)} FROM {qi(table)}").fetchone() or ()
    numeric_fields: set[str] = set()
    for name, (nonblank_index, numeric_index) in indexes.items():
        nonblank, numeric = int(row[nonblank_index] or 0), int(row[numeric_index] or 0)
        if nonblank >= 5 and numeric / nonblank >= 0.95:
            numeric_fields.add(name)
    return numeric_fields


def _bounds(item: dict[str, Any]) -> tuple[float, float, str] | None:
    count, q1, q3 = int(item.get("count") or 0), item.get("q1"), item.get("q3")
    if count < 5 or q1 is None or q3 is None:
        return None
    q1, q3 = float(q1), float(q3)
    iqr = q3 - q1
    skew = float(item.get("skew") or 0.0)
    minimum = float(item.get("minimum") or 0.0)
    if count >= 30 and skew > 1.0 and minimum >= 0.0:
        p995 = float(item.get("p995") or q3)
        log_med = item.get("log_med")
        log_mad = item.get("log_mad")
        if log_med is not None and log_mad is not None and float(log_mad) > 0.0:
            upper = max(p995, math.expm1(min(700.0, float(log_med) + 3.5 * float(log_mad) / 0.6745)))
        else:
            upper = p995
        return 0.0, upper, f"upper-tail log-MAD / P99.5 (skew {skew:.1f})"
    mad = item.get("mad")
    if abs(skew) > 1.0 and mad is not None and float(mad) > 0:
        half_width = 3.5 * float(mad) / 0.6745
        median = float(item["median"])
        lower = max(0.0, median - half_width) if minimum >= 0.0 else (median - half_width)
        return lower, median + half_width, f"MAD 3.5 (skew {skew:.1f})"
    if iqr <= 0 or not math.isfinite(iqr):
        return None
    lower = max(0.0, q1 - 1.5 * iqr) if minimum >= 0.0 else (q1 - 1.5 * iqr)
    return lower, q3 + 1.5 * iqr, "IQR 1.5x"


def prepare_master_analytics_for_eda(con: Any, table: str) -> dict[str, Any]:
    """Build a clean, auditable analytical table without changing accounting values or grain."""
    columns = [
        {"name": str(row[0]), "type": str(row[1])}
        for row in con.execute(f"DESCRIBE SELECT * FROM {qi(table)}").fetchall()
    ]
    row_count = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0] or 0)
    if not row_count or not columns:
        target = "_agent_master_eda_ready"
        con.execute(f"CREATE OR REPLACE TEMP TABLE {qi(target)} AS SELECT * FROM {qi(table)}")
        statistics_table = "_agent_master_statistical"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {qi(statistics_table)} AS SELECT * FROM {qi(target)}")
        return {"table": target, "statistics_table": statistics_table, "audit": {"row_count": row_count, "categorical_columns": [], "imputation_checks": [], "outlier_columns": [], "features": []}}

    roles = _column_roles(con, table, columns)
    numeric_text_fields = _numeric_text_fields(con, table, columns)
    names = [str(column["name"]) for column in columns]
    types = {str(column["name"]): str(column["type"]) for column in columns}
    used = {name.casefold() for name in names}
    categorical: list[dict[str, Any]] = []
    imputation_checks: list[dict[str, Any]] = []
    outlier_columns: list[dict[str, Any]] = []
    missing_counts: dict[str, int] = {}
    eligible_numeric: list[str] = []

    for name in names:
        dtype = types[name].upper()
        role = roles[name]
        normalized = _normalized(name)
        explicit_dimension = any(token in normalized for token in _DIMENSION_NAME_TOKENS)
        categorical_role = role in _DIMENSION_ROLES and (not _numeric_type(dtype) or explicit_dimension)
        if categorical_role and name not in numeric_text_fields and not is_internal_column(name):
            count = int(con.execute(
                f"SELECT COUNT(*) FROM {qi(table)} WHERE NULLIF(TRIM(CAST({qi(name)} AS VARCHAR)), '') IS NULL"
            ).fetchone()[0] or 0)
            if count:
                label = "Uncategorized" if any(token in normalized for token in ("category", "categories", "class", "type")) else "Unknown"
                categorical.append({"column": name, "label": label, "missing_filled": count})
        excluded_numeric_role = role in {
            "identifier", "free_text", "geographic_identifier", "geolocation_coordinate",
            "bounded_ordinal", "lifecycle_status", "internal_metadata",
        } or (role in _DIMENSION_ROLES and explicit_dimension)
        if (not _numeric_type(dtype) and name not in numeric_text_fields) or (excluded_numeric_role and name not in numeric_text_fields):
            continue
        duration_measure = any(token in normalized for token in ("days", "duration", "delay", "lag"))
        if is_date_like_column(name) and not duration_measure:
            continue
        eligible_numeric.append(name)

    stats = _measure_stats(con, table, eligible_numeric)
    bounds_by_name = {name: _bounds(item) for name, item in stats.items()}
    count_exprs: list[str] = []
    count_indexes: dict[str, int] = {}
    for name, bounds in bounds_by_name.items():
        if bounds is None:
            continue
        value = f"TRY_CAST({qi(name)} AS DOUBLE)"
        lower, upper, _ = bounds
        count_indexes[name] = len(count_exprs)
        count_exprs.append(
            f"COUNT(*) FILTER (WHERE {value} IS NOT NULL AND isfinite({value}) AND ({value} < {lower:.17g} OR {value} > {upper:.17g}))"
        )
    flagged_counts: dict[str, int] = {}
    if count_exprs:
        values = con.execute(f"SELECT {', '.join(count_exprs)} FROM {qi(table)}").fetchone() or ()
        flagged_counts = {name: int(values[position] or 0) for name, position in count_indexes.items()}

    projection: list[str] = []
    additional: list[str] = []
    categorical_names = {item["column"]: item for item in categorical}
    for name in names:
        col = f"s.{qi(name)}"
        role = roles[name]
        if name in categorical_names:
            label = categorical_names[name]["label"]
            projection.append(
                f"COALESCE(NULLIF(TRIM(CAST({col} AS VARCHAR)), ''), {ql(label)}) AS {qi(name)}"
            )
        elif name in stats:
            item = stats[name]
            median = item.get("median")
            missing = int(item.get("missing") or 0)
            bounds = bounds_by_name[name]
            flagged = flagged_counts.get(name, 0)
            accounting = any(token in _normalized(name) for token in _ACCOUNTING_TOKENS)
            lifecycle_measure = any(token in _normalized(name) for token in _LIFECYCLE_MEASURE_TOKENS)
            impute = not accounting and not lifecycle_measure and missing > 0 and int(item.get("count") or 0) >= 3 and median is not None
            cap = bounds is not None and flagged > 0
            value = f"TRY_CAST({col} AS DOUBLE)"
            raw_alias = _fresh_name(f"{_snake(name)}_raw_audit", used) if (
                impute or cap or (accounting and name in numeric_text_fields)
            ) else None
            if raw_alias:
                additional.append(f"{col} AS {qi(raw_alias)}")
            if cap and bounds:
                source_value = f"TRY_CAST(NULLIF(TRIM(CAST({col} AS VARCHAR)), '') AS DOUBLE)" if name in numeric_text_fields else col
                base_value = f"COALESCE({value}, {float(median):.17g})" if impute else source_value
                projection.append(f"{base_value} AS {qi(name)}" if (name in numeric_text_fields or impute) else col)
                analytical_value = f"COALESCE({value}, {float(median):.17g})" if impute else value
                lower, upper, _ = bounds
                analysis_alias = _fresh_name(f"{_snake(name)}_analysis", used)
                capped_value = f"LEAST(GREATEST({analytical_value}, {lower:.17g}), {upper:.17g})"
                if accounting:
                    capped_value = f"ROUND({capped_value}, 2)"
                additional.append(
                    f"CASE WHEN {analytical_value} IS NOT NULL AND isfinite({analytical_value}) "
                    f"THEN {capped_value} ELSE NULL END AS {qi(analysis_alias)}"
                )
            elif impute or cap:
                filled = f"COALESCE({value}, {float(median):.17g})" if impute else value
                if cap and bounds:
                    lower, upper, _ = bounds
                    transformed = f"LEAST(GREATEST({filled}, {lower:.17g}), {upper:.17g})"
                else:
                    transformed = filled
                projection.append(f"{transformed} AS {qi(name)}")
            elif name in numeric_text_fields:
                projection.append(f"TRY_CAST(NULLIF(TRIM(CAST({col} AS VARCHAR)), '') AS DOUBLE) AS {qi(name)}")
            else:
                projection.append(col)
            if missing:
                missing_name = _fresh_name(f"{_snake(name)}_missing_flag", used)
                additional.append(f"({value} IS NULL OR NOT isfinite({value})) AS {qi(missing_name)}")
                missing_counts[name] = missing
            if bounds is not None:
                lower, upper, method = bounds
                flag_name = _fresh_name(f"{_snake(name)}_outlier_flag", used)
                additional.append(
                    f"({value} IS NOT NULL AND isfinite({value}) AND ({value} < {lower:.17g} OR {value} > {upper:.17g})) AS {qi(flag_name)}"
                )
                if flagged:
                    outlier_columns.append({
                        "column": name, "method": method, "flagged_rows": flagged,
                        "lower_bound": lower, "upper_bound": upper,
                        "cap_applied": "analysis_companion",
                    })
            if impute:
                imputation_checks.append({"column": name, "strategy": "median", "value": float(median), "missing_filled": missing, "role": role})
        else:
            projection.append(col)

    source_date = _choose(
        columns,
        lambda name, dtype: ("DATE" in dtype.upper() or "TIME" in dtype.upper() or is_date_like_column(name))
        and not any(token in _normalized(name) for token in ("deliver", "ship", "estim", "expect", "birth", "updated", "modified", "refund", "return")),
        ("order", "purchase", "transaction", "invoice", "booking", "event", "created"),
    )
    delivery_date = _choose(
        columns,
        lambda name, dtype: ("DATE" in dtype.upper() or "TIME" in dtype.upper() or is_date_like_column(name))
        and "deliver" in _normalized(name),
        ("deliveredcustomer", "deliverydate", "delivered"),
    )
    estimated_date = _choose(
        columns,
        lambda name, dtype: ("DATE" in dtype.upper() or "TIME" in dtype.upper() or is_date_like_column(name))
        and any(token in _normalized(name) for token in ("estim", "expect", "promis")) and "deliver" in _normalized(name),
        ("estimateddelivery", "expecteddelivery", "promiseddelivery"),
    )
    status_column = _choose(columns, lambda name, dtype: "status" in _normalized(name), ("orderstatus", "status"))
    feature_names = {_normalized(name) for name in names}
    features: list[str] = []
    is_order_domain = any(
        any(tok in _normalized(n) for tok in ("order", "purchase", "transaction", "invoice", "booking", "shipment"))
        for n in names
    )
    period_base = "order_period" if is_order_domain else "analysis_period"
    if source_date and _normalized(period_base) not in feature_names:
        period_name = _fresh_name(period_base, used)
        additional.append(f"strftime(TRY_CAST(s.{qi(source_date)} AS TIMESTAMP), '%Y-%m') AS {qi(period_name)}")
        features.append(period_name)
    if delivery_date and status_column:
        delivered = f"TRY_CAST(s.{qi(delivery_date)} AS TIMESTAMP)"
        status = f"LOWER(TRIM(CAST(s.{qi(status_column)} AS VARCHAR)))"
        if "isdelivered" not in feature_names:
            is_delivered = _fresh_name("is_delivered", used)
            additional.append(
                f"CASE WHEN {delivered} IS NOT NULL OR {status} IN ('delivered','complete','completed','fulfilled') THEN 'True' "
                f"WHEN {status} IN ('canceled','cancelled','unavailable','rejected','refunded','returned','shipped','processing','pending','created','approved','in transit','in_transit') THEN 'False' "
                f"ELSE 'Unknown' END AS {qi(is_delivered)}"
            )
            features.append(is_delivered)
        if "deliverystatusflag" not in feature_names:
            delivery_flag = _fresh_name("delivery_status_flag", used)
            additional.append(
                f"CASE WHEN {delivered} IS NOT NULL THEN 'delivered' "
                f"WHEN {status} IN ('canceled','cancelled','unavailable','rejected','refunded','returned') THEN 'not_applicable' "
                f"WHEN {status} IN ('shipped','processing','pending','created','approved','in transit','in_transit') THEN 'in_progress' "
                f"WHEN {status} IN ('delivered','complete','completed','fulfilled') THEN 'delivered_date_missing' "
                f"ELSE 'unknown' END AS {qi(delivery_flag)}"
            )
            features.append(delivery_flag)
        if source_date and not feature_names.intersection({"deliverydurationdays", "deliverydays"}):
            duration = _fresh_name("delivery_duration_days", used)
            additional.append(
                f"CASE WHEN {delivered} IS NOT NULL AND s.{qi(source_date)} IS NOT NULL "
                f"THEN DATE_DIFF('day', CAST(s.{qi(source_date)} AS DATE), CAST({delivered} AS DATE)) ELSE NULL END AS {qi(duration)}"
            )
            features.append(duration)
        elif feature_names.intersection({"deliverydurationdays", "deliverydays"}):
            features.append(next(name for name in names if _normalized(name) in {"deliverydurationdays", "deliverydays"}))
        if estimated_date and "deliverydelaydays" not in feature_names:
            delay = _fresh_name("delivery_delay_days", used)
            estimated = f"TRY_CAST(s.{qi(estimated_date)} AS TIMESTAMP)"
            additional.append(
                f"CASE WHEN {delivered} IS NOT NULL AND {estimated} IS NOT NULL "
                f"THEN DATE_DIFF('day', CAST({estimated} AS DATE), CAST({delivered} AS DATE)) ELSE NULL END AS {qi(delay)}"
            )
            features.append(delay)
        elif "deliverydelaydays" in feature_names:
            features.append(next(name for name in names if _normalized(name) == "deliverydelaydays"))

    quantity = _choose(
        columns,
        lambda name, dtype: _numeric_type(dtype) and (
            _normalized(name) in {"quantity", "qty", "units", "unitssold", "soldquantity"}
            or _normalized(name).endswith(("quantity", "qty", "unitssold", "soldquantity", "itemcount", "itemsold"))
        ),
        ("quantity", "qty", "units"),
    )
    metric = _choose(
        columns,
        lambda name, dtype: _numeric_type(dtype) and any(token in _normalized(name) for token in ("revenue", "sales", "gmv", "paymentvalue", "totalprice", "amount")),
        ("revenue", "sales", "gmv", "paymentvalue", "totalprice", "amount"),
    )
    if quantity and metric and "unitprice" not in feature_names:
        unit_price = _fresh_name("unit_price", used)
        q_value, m_value = f"TRY_CAST(s.{qi(quantity)} AS DOUBLE)", f"TRY_CAST(s.{qi(metric)} AS DOUBLE)"
        additional.append(f"CASE WHEN {q_value} IS NOT NULL AND {q_value} <> 0 AND {m_value} IS NOT NULL THEN {m_value} / {q_value} ELSE NULL END AS {qi(unit_price)}")
        features.append(unit_price)

    entity = _choose(
        columns,
        lambda name, dtype: roles[name] == "identifier" and any(token in _normalized(name) for token in _ENTITY_TOKENS)
        and _normalized(name).endswith(("id", "key", "number", "no", "code")),
        ("customer", "client", "account", "member", "patient", "user"),
    )
    entity_count = int(con.execute(f"SELECT COUNT(DISTINCT {qi(entity)}) FROM {qi(table)} WHERE {qi(entity)} IS NOT NULL").fetchone()[0] or 0) if entity and metric else 0
    tier_alias = _fresh_name("entity_value_tier", used) if entity and metric and entity_count >= 4 and "entityvaluetier" not in feature_names else None

    target = "_agent_master_eda_ready"
    select_sql = ", ".join([*projection, *additional])
    if tier_alias:
        sql = (
            f"CREATE OR REPLACE TEMP TABLE {qi(target)} AS WITH base AS (SELECT {select_sql} FROM {qi(table)} s), "
            f"entity_totals AS (SELECT {qi(entity)} AS entity_key, SUM(TRY_CAST({qi(metric)} AS DOUBLE)) AS metric_total "
            f"FROM base WHERE {qi(entity)} IS NOT NULL GROUP BY {qi(entity)}), "
            f"ranked AS (SELECT entity_key, NTILE(4) OVER (ORDER BY metric_total DESC NULLS LAST) AS value_rank FROM entity_totals) "
            f"SELECT b.*, CASE r.value_rank WHEN 1 THEN 'Tier 1 (highest)' WHEN 2 THEN 'Tier 2' WHEN 3 THEN 'Tier 3' WHEN 4 THEN 'Tier 4' ELSE 'Unscored' END AS {qi(tier_alias)} "
            f"FROM base b LEFT JOIN ranked r ON b.{qi(entity)} IS NOT DISTINCT FROM r.entity_key"
        )
        features.append(tier_alias)
    else:
        sql = f"CREATE OR REPLACE TEMP TABLE {qi(target)} AS SELECT {select_sql} FROM {qi(table)} s"
    con.execute(sql)

    prepared_names = [
        str(row[0]) for row in con.execute(f"DESCRIBE SELECT * FROM {qi(target)}").fetchall()
    ]
    normalized_columns = {_normalized(name): name for name in prepared_names}
    companions = {
        normalized[:-8]: name for name in prepared_names
        if (normalized := _normalized(name)).endswith("analysis") and normalized[:-8] in normalized_columns
    }
    statistics_projection: list[str] = []
    companion_names = set(companions.values())
    for name in prepared_names:
        normalized = _normalized(name)
        if name in companion_names or normalized.endswith(("rawaudit", "missingflag", "outlierflag")):
            continue
        source_name = companions.get(normalized, name)
        statistics_projection.append(f"{qi(source_name)} AS {qi(name)}")
    statistics_table = "_agent_master_statistical"
    stats_select = ", ".join(statistics_projection) or "*"
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {qi(statistics_table)} AS SELECT {stats_select} FROM {qi(target)}"
    )

    return {
        "table": target,
        "statistics_table": statistics_table,
        "audit": {
            "row_count": row_count,
            "categorical_columns": categorical,
            "imputation_checks": imputation_checks,
            "missing_counts": missing_counts,
            "outlier_columns": outlier_columns,
            "features": features,
            "raw_accounting_values_preserved": True,
            "deduplication_and_grain_unchanged": True,
        },
    }
