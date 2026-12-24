"""LLM-assisted domain-agnostic Semantic Plan generator & deterministic DuckDB executor."""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from .chat_context import validate_read_only_analytical_sql
from .config import Settings
from .governance import _value_pii_kind, is_pii_column_name, scrub_pii_text
from .llm_router import complete_prompt_task_sync, sanitize_sql_text

logger = logging.getLogger(__name__)


def _qi(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def _pii_column_sets(
    profiles: dict[str, Any] | None = None,
    extra_pii: list[str] | set[str] | tuple[str, ...] | None = None,
) -> tuple[set[str], set[str]]:
    """Return (raw_names, casefolded_names) for columns flagged as PII or sensitive."""
    raw: set[str] = set()
    for info in (profiles or {}).values():
        if not isinstance(info, dict):
            continue
        for col in info.get("columns") or []:
            if isinstance(col, dict) and col.get("pii_redacted") and col.get("name"):
                raw.add(str(col["name"]))
    for name in (extra_pii or ()):
        if name:
            raw.add(str(name))
    return raw, {n.casefold() for n in raw}


def _is_blocked_pii_column(cname: str, pii_lower: set[str] | None = None) -> bool:
    """True when column name is explicitly flagged as PII or carries a sensitive/PII name."""
    from .analyst_package.engine import is_sensitive

    s = str(cname or "").strip()
    if not s:
        return False
    if pii_lower and s.casefold() in pii_lower:
        return True
    return bool(is_pii_column_name(s) or is_sensitive(s))


def _sql_references_blocked_pii(sql: str, blocked_names: set[str]) -> bool:
    """Check if a SQL statement references any blocked PII/sensitive column identifier."""
    if not sql or not blocked_names:
        return False
    sql_cf = sql.casefold()
    quoted_idents = {m.replace('""', '"').casefold() for m in re.findall(r'"((?:[^"]|"")*)"', sql)}
    bare_tokens = {tok.casefold() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql)}
    for col in blocked_names:
        ccf = col.casefold()
        if ccf in quoted_idents or ccf in bare_tokens:
            return True
        if not ccf.isascii() or " " in ccf:
            if re.search(rf'(?<![A-Za-z0-9_]){re.escape(ccf)}(?![A-Za-z0-9_])', sql_cf):
                return True
    return False


def _scrub_pii_obj(value: Any) -> Any:
    """Recursively scrub any PII patterns (emails, phones, SSNs) in strings before JSON export."""
    if isinstance(value, str):
        return scrub_pii_text(value)
    if isinstance(value, list):
        return [_scrub_pii_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub_pii_obj(v) for k, v in value.items()}
    return value


def classify_geo_column(column_name: str, samples: list[Any] | None = None) -> dict[str, str] | None:
    """Infer true geographic hierarchy level from column name & sample cardinality/format."""
    raw = str(column_name or "").strip()
    norm = re.sub(r"[^a-z0-9]+", "_", raw.casefold()).strip("_")
    tokens = set(norm.split("_"))
    human = re.sub(r"[_\-]+", " ", raw).strip().title()

    if any(t in tokens for t in ("lat", "latitude", "lng", "lon", "longitude")):
        return {"column": raw, "level": "lat_lng", "label": human, "share_label": f"{human} Share"}
    if any(t in tokens for t in ("zip", "zipcode", "postal", "postcode", "prefix")):
        return {"column": raw, "level": "postal_code", "label": human, "share_label": f"{human} Share"}
    if any(t in tokens for t in ("city", "town", "municipality")):
        return {"column": raw, "level": "city", "label": human, "share_label": f"{human} Share"}
    if any(t in tokens for t in ("state", "province", "prefecture", "canton", "uf")):
        return {"column": raw, "level": "state_province", "label": human, "share_label": f"{human} Share"}
    if any(t in tokens for t in ("region", "territory", "zone", "area", "district")):
        cleaned_samples = [str(s).strip() for s in (samples or []) if str(s or "").strip()]
        if cleaned_samples and all(re.fullmatch(r"[A-Z]{2}", s) for s in cleaned_samples[:10]):
            return {"column": raw, "level": "state_province", "label": human, "share_label": f"{human} Share"}
        return {"column": raw, "level": "region", "label": human, "share_label": f"{human} Share"}
    if any(t in tokens for t in ("country", "nation", "nationality")):
        cleaned_samples = [str(s).strip() for s in (samples or []) if str(s or "").strip()]
        # Protect against a state column misnamed as country only if strictly 2-letter US/BR codes? No, honor explicit country unless clearly state.
        return {"column": raw, "level": "country", "label": human, "share_label": f"{human} Share"}
    return None


def _detect_mixed_currencies(con: Any, table: str, columns: list[dict[str, Any]], *, raw_currency_warnings: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Detect whether any monetary/text-numeric column or currency column mixes multiple currencies."""
    findings: list[dict[str, Any]] = []
    seen_cols: set[str] = set()
    for warn in (raw_currency_warnings or []):
        if isinstance(warn, dict) and warn.get("column") and (warn.get("detected_markers") or []):
            findings.append(dict(warn))
            seen_cols.add(str(warn["column"]).casefold())
    symbol_re = r"(R\$|BRL|INR|USD|EUR|GBP|JPY|CAD|AUD|CHF|CNY|MXN|\$|€|£|₹|¥)"
    currency_col_names = {"currency", "currencycode", "transactioncurrency", "ccy", "curr", "currencyiso", "isocurrency"}
    for col in columns:
        name = str(col.get("name") or "")
        dtype = str(col.get("type") or "").upper()
        if not name or name.startswith("_") or name.casefold() in seen_cols:
            continue
        if "CHAR" not in dtype and "STRING" not in dtype and "TEXT" not in dtype:
            continue
        norm_name = re.sub(r"[^a-z0-9]", "", name.casefold())
        if norm_name in currency_col_names:
            try:
                rows = con.execute(
                    f"SELECT UPPER(TRIM(CAST({_qi(name)} AS VARCHAR))) AS code, COUNT(*) AS cnt "
                    f"FROM {_qi(table)} WHERE {_qi(name)} IS NOT NULL AND TRIM(CAST({_qi(name)} AS VARCHAR)) <> '' "
                    f"GROUP BY 1 ORDER BY 2 DESC LIMIT 20"
                ).fetchall()
                codes = [str(r[0]).upper() for r in rows if r and r[0]]
                if len(codes) > 1:
                    findings.append({"column": name, "detected_markers": codes, "currency_counts": {str(r[0]).upper(): int(r[1]) for r in rows}})
                    seen_cols.add(name.casefold())
            except Exception:
                continue
            continue
        if not re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight)", name, re.I):
            continue
        try:
            rows = con.execute(
                f"SELECT DISTINCT UPPER(REGEXP_EXTRACT(CAST({_qi(name)} AS VARCHAR), '{symbol_re}', 1)) AS sym, COUNT(*) AS cnt "
                f"FROM {_qi(table)} WHERE {_qi(name)} IS NOT NULL GROUP BY 1 HAVING sym <> '' ORDER BY 2 DESC LIMIT 10"
            ).fetchall()
            syms = [str(r[0]).upper() for r in rows if r and r[0]]
            if len(syms) > 1:
                findings.append({"column": name, "detected_markers": syms})
                seen_cols.add(name.casefold())
        except Exception:
            continue
    # Fallback check for internal preserved per-row currency tag if symbol stripping occurred earlier
    try:
        tbl_cols = {str(r[0]) for r in con.execute(f"DESCRIBE {_qi(table)}").fetchall()}
        if "__agent_row_currency" in tbl_cols and not findings:
            rows = con.execute(
                f"SELECT UPPER(TRIM(CAST({_qi('__agent_row_currency')} AS VARCHAR))) AS c, COUNT(*) AS cnt "
                f"FROM {_qi(table)} WHERE {_qi('__agent_row_currency')} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 20"
            ).fetchall()
            codes = [str(r[0]).upper() for r in rows if r and r[0]]
            if len(codes) > 1:
                findings.append({"column": "__agent_row_currency", "detected_markers": codes, "currency_counts": {str(r[0]).upper(): int(r[1]) for r in rows}})
    except Exception:
        pass
    return findings


def _deterministic_heuristic_plan(
    con: Any,
    analysis_table: str,
    fact_name: str,
    profiles: dict[str, Any],
    semantic_profiles: dict[str, Any],
    model_schema: dict[str, Any],
    currency: dict[str, Any] | None = None,
    pii_columns: set[str] | list[str] | tuple[str, ...] | None = None,
    raw_currency_warnings: list[dict[str, Any]] | None = None,
    preferred_metric: str | None = None,
    preferred_agg: str | None = None,
) -> dict[str, Any]:
    """Build a reliable domain-agnostic semantic plan deterministically when offline or as seed."""
    pii_raw, pii_lower = _pii_column_sets(profiles, pii_columns)
    fact_profile = semantic_profiles.get(fact_name) or {}
    domain_raw = str(fact_profile.get("domain") or "general_tabular").strip()
    domain_map = {
        "retail": "Retail / E-Commerce",
        "ecommerce": "E-Commerce",
        "saas": "B2B SaaS",
        "finance": "Fintech / Financial Services",
        "lending": "Fintech / Lending",
        "healthcare": "Healthcare",
        "hr": "Human Resources",
        "logistics": "Supply Chain & Logistics",
        "marketing": "Marketing & Growth",
    }
    domain_context = domain_map.get(domain_raw.casefold(), domain_raw.replace("_", " ").title())

    cols_desc = [
        {"name": str(r[0]), "type": str(r[1]).upper()}
        for r in con.execute(f"DESCRIBE {_qi(analysis_table)}").fetchall()
        if not str(r[0]).startswith("_")
    ]
    col_names = [c["name"] for c in cols_desc]
    col_lower_map = {c["name"].casefold(): c["name"] for c in cols_desc}

    # Grain & entity detection (never treat name/phone/email/address PII as grain).
    # Distinguish actor/subject entity keys (account_id, customer_id, supplier_id) from
    # row/event/order keys so Distinct Primary Entities reflects unique entities, not raw events.
    actor_entity_candidates = [
        c["name"] for c in cols_desc
        if re.search(
            r"(?:customer|client|account|member|patient|subscriber|user|employee|vendor|supplier|partner|company|org)(?:_?unique)?(?:_?id|_?key|_?code)$",
            c["name"],
            re.I,
        )
        and (not _is_blocked_pii_column(c["name"], pii_lower) or (c["name"].casefold().endswith("id") and "email" not in c["name"].casefold()))
    ]
    entity_candidates = [
        c["name"] for c in cols_desc
        if re.search(r"(?:order_id|loan_id|invoice_id|transaction_id|encounter_id|subscription_id|ticket_id|account_id|customer_id|id)$", c["name"], re.I)
        and (not _is_blocked_pii_column(c["name"], pii_lower) or (c["name"].casefold().endswith("id") and "email" not in c["name"].casefold()))
    ]
    non_pii_cols = [c["name"] for c in cols_desc if not _is_blocked_pii_column(c["name"], pii_lower)]
    primary_entity_col = actor_entity_candidates[0] if actor_entity_candidates else None
    entity_col = primary_entity_col or (entity_candidates[0] if entity_candidates else (non_pii_cols[0] if non_pii_cols else None))

    # Lifecycle exclusions detection
    status_col = next(
        (c["name"] for c in cols_desc if not _is_blocked_pii_column(c["name"], pii_lower) and re.search(r"(?:status|state_flag|lifecycle|outcome|stage)$", c["name"], re.I) and "state" not in c["name"].casefold()),
        None,
    )
    excluded_statuses: list[str] = []
    if status_col:
        try:
            vals = [str(r[0]) for r in con.execute(f"SELECT DISTINCT CAST({_qi(status_col)} AS VARCHAR) FROM {_qi(analysis_table)} WHERE {_qi(status_col)} IS NOT NULL LIMIT 30").fetchall()]
            excluded_statuses = [v for v in vals if v.strip().casefold() in {"canceled", "cancelled", "unavailable", "void", "voided", "test", "rejected", "aborted", "invalid"}]
        except Exception:
            excluded_statuses = []

    # Geo columns (skip PII-redacted quasi-identifier columns such as standalone City)
    geo_columns: dict[str, dict[str, str]] = {}
    for col in cols_desc:
        if _is_blocked_pii_column(col["name"], pii_lower):
            continue
        info = classify_geo_column(col["name"])
        if info:
            try:
                samples = [r[0] for r in con.execute(f"SELECT DISTINCT {_qi(col['name'])} FROM {_qi(analysis_table)} WHERE {_qi(col['name'])} IS NOT NULL LIMIT 10").fetchall()]
            except Exception:
                samples = []
            geo_columns[col["name"]] = classify_geo_column(col["name"], samples) or info

    # Numeric measures, flags, dates, categorical dimensions (strictly excluding PII columns)
    numeric_cols = [
        c["name"] for c in cols_desc
        if not _is_blocked_pii_column(c["name"], pii_lower)
        and any(t in c["type"] for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "NUMERIC", "REAL"))
    ]
    metric_candidates = [c for c in numeric_cols if not re.search(r"(?:_id$|prefix|zip|lat$|lng$|lon$|year$|month$|day$)", c, re.I)]
    dim_cols = [
        c["name"] for c in cols_desc
        if not _is_blocked_pii_column(c["name"], pii_lower)
        and ("CHAR" in c["type"] or "STRING" in c["type"])
    ]
    dim_candidates = [c for c in dim_cols if not re.search(r"(?:_id$|comment|note|description|message|url|email)", c, re.I)]
    date_col = next((c["name"] for c in cols_desc if not _is_blocked_pii_column(c["name"], pii_lower) and (any(t in c["type"] for t in ("DATE", "TIMESTAMP")) or re.search(r"(?:date|timestamp|created_at|purchase_timestamp)", c["name"], re.I))), None)

    pref_col = None
    if preferred_metric:
        pref_norm = re.sub(r"[^a-z0-9]", "", str(preferred_metric).casefold())
        pref_col = next(
            (c["name"] for c in cols_desc if re.sub(r"[^a-z0-9]", "", c["name"].casefold()) == pref_norm),
            None,
        )
    fact_pm = fact_profile.get("primary_metric")
    fact_pm_col = col_lower_map.get(str(fact_pm).casefold()) if fact_pm else None
    primary_metric = (
        pref_col
        or (fact_pm_col if fact_pm_col in metric_candidates else None)
        or next(
            (
                col_lower_map[k]
                for k in (
                    "gmv", "net_merchandise_revenue", "net_revenue", "revenue",
                    "mrr", "arr", "total_amount", "total_cost", "production_cost",
                    "loan_amount", "sales", "amount", "payment_value", "price",
                )
                if k in col_lower_map
            ),
            metric_candidates[0] if metric_candidates else None,
        )
    )
    mixed_currencies = _detect_mixed_currencies(con, analysis_table, cols_desc, raw_currency_warnings=raw_currency_warnings)
    mixed_currency_detected = bool(mixed_currencies)

    from .unit_semantics import canonical_unit_for_column, detect_ratio_of_sums_specs, recommended_aggregation

    custom_kpis: list[dict[str, Any]] = []
    _is_long = False
    if date_col and entity_col:
        try:
            _cnt_r = con.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT {_qi(entity_col)}), COUNT(DISTINCT CAST({_qi(date_col)} AS DATE)) FROM {_qi(analysis_table)}"
            ).fetchone()
            if _cnt_r and int(_cnt_r[2] or 0) >= 2 and 0 < int(_cnt_r[1] or 0) < int(_cnt_r[0] or 0) * 0.85:
                _is_long = True
        except Exception:
            _is_long = False
    elif date_col:
        try:
            _dt_cnt = con.execute(
                f"SELECT COUNT(DISTINCT strftime(TRY_CAST({_qi(date_col)} AS TIMESTAMP), '%Y-%m')) FROM {_qi(analysis_table)} WHERE TRY_CAST({_qi(date_col)} AS TIMESTAMP) IS NOT NULL"
            ).fetchone()
            if _dt_cnt and int(_dt_cnt[0] or 0) >= 2:
                _is_long = True
        except Exception:
            _is_long = False
    if primary_metric and mixed_currency_detected:
        pm_q = _qi(primary_metric)
        curr_col = next(
            (c["name"] for c in cols_desc if re.sub(r"[^a-z0-9]", "", c["name"].casefold()) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr"}),
            None,
        )
        if not curr_col:
            try:
                all_cols = {str(r[0]) for r in con.execute(f"DESCRIBE {_qi(analysis_table)}").fetchall()}
                if "__agent_row_currency" in all_cols:
                    curr_col = "__agent_row_currency"
            except Exception:
                curr_col = None
        if curr_col:
            try:
                part_codes = [
                    str(r[0]) for r in con.execute(
                        f"SELECT DISTINCT UPPER(TRIM(CAST({_qi(curr_col)} AS VARCHAR))) AS c FROM {_qi(analysis_table)} "
                        f"WHERE {_qi(curr_col)} IS NOT NULL AND TRIM(CAST({_qi(curr_col)} AS VARCHAR)) <> '' ORDER BY 1 LIMIT 20"
                    ).fetchall()
                    if r and r[0]
                ]
                for ccode in part_codes:
                    custom_kpis.append({
                        "key": f"total_{primary_metric}_{ccode.lower()}",
                        "name": f"Total {primary_metric.replace('_', ' ').title()} ({ccode})",
                        "sql": (
                            f"SELECT SUM(TRY_CAST({pm_q} AS DOUBLE)) AS value FROM eligible_analytics_dataset "
                            f"WHERE UPPER(TRIM(CAST({_qi(curr_col)} AS VARCHAR))) = '{ccode.replace(chr(39), chr(39)*2)}'"
                        ),
                        "unit": f"currency:{ccode}",
                        "grain": f"{entity_col or 'record'} ({ccode})",
                    })
            except Exception:
                pass
    elif primary_metric:
        pm_q = _qi(primary_metric)
        pm_unit = canonical_unit_for_column(primary_metric, currency=currency) or "number"
        _pm_agg = (
            str(preferred_agg).casefold()
            if preferred_agg and str(preferred_agg).casefold() in {"sum", "mean", "avg", "average"}
            else recommended_aggregation(primary_metric, unit=pm_unit, is_longitudinal=_is_long)
        )
        if _pm_agg in {"sum", "total"}:
            custom_kpis.append({
                "key": "total_primary_metric",
                "name": f"Total {primary_metric.replace('_', ' ').title()}",
                "sql": f"SELECT SUM(TRY_CAST({pm_q} AS DOUBLE)) AS value FROM eligible_analytics_dataset",
                "unit": pm_unit,
                "grain": entity_col or "record",
            })
        custom_kpis.append({
            "key": "avg_primary_metric",
            "name": f"Average {primary_metric.replace('_', ' ').title()}",
            "sql": f"SELECT AVG(TRY_CAST({pm_q} AS DOUBLE)) AS value FROM eligible_analytics_dataset",
            "unit": pm_unit,
            "grain": f"per-period snapshot ({entity_col or 'record'})" if _is_long else (entity_col or "record"),
        })
    if primary_entity_col:
        custom_kpis.append({
            "key": "distinct_primary_entities",
            "name": f"Distinct {primary_entity_col.replace('_', ' ').title()}",
            "sql": f"SELECT COUNT(DISTINCT {_qi(primary_entity_col)}) AS value FROM eligible_analytics_dataset",
            "unit": "count",
            "grain": primary_entity_col,
        })
    for spec in detect_ratio_of_sums_specs([c["name"] for c in cols_desc]):
        if spec["den"] == "*":
            continue
        if mixed_currency_detected and spec["unit"] == "monetary":
            continue
        custom_kpis.append({
            "key": spec["key"],
            "name": spec["name"],
            "sql": (
                f"SELECT SUM(TRY_CAST({_qi(spec['num'])} AS DOUBLE)) * 1.0 / "
                f"NULLIF(SUM(TRY_CAST({_qi(spec['den'])} AS DOUBLE)), 0) AS value "
                f"FROM eligible_analytics_dataset"
            ),
            "unit": spec["unit"] if spec["unit"] != "monetary" else (canonical_unit_for_column(spec["num"], currency=currency) or "monetary_unspecified"),
            "grain": f"ratio of sums ({spec['formula']})",
        })

    for m in metric_candidates[:4]:
        if m == primary_metric:
            continue
        m_unit = canonical_unit_for_column(m, currency=currency) or "number"
        is_monetary_m = (
            m_unit in {"currency", "monetary_unspecified"}
            or m_unit.startswith("currency:")
            or bool(re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight|spend|budget|margin)", m, re.I))
        )
        if mixed_currency_detected and is_monetary_m:
            # Never compute an unconverted cross-currency average across mixed currencies.
            continue
        custom_kpis.append({
            "key": f"avg_{m.casefold()}",
            "name": f"Average {m.replace('_', ' ').title()}",
            "sql": f"SELECT AVG(TRY_CAST({_qi(m)} AS DOUBLE)) AS value FROM eligible_analytics_dataset",
            "unit": m_unit,
            "grain": entity_col or "record",
        })

    deep_dives: list[dict[str, Any]] = []
    curr_group_col = None
    if mixed_currency_detected:
        curr_group_col = next(
            (c["name"] for c in cols_desc if re.sub(r"[^a-z0-9]", "", c["name"].casefold()) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr"}),
            None,
        )
        if not curr_group_col:
            try:
                if "__agent_row_currency" in {str(r[0]) for r in con.execute(f"DESCRIBE {_qi(analysis_table)}").fetchall()}:
                    curr_group_col = "__agent_row_currency"
            except Exception:
                curr_group_col = None
    _pm_agg_mode = (
        str(preferred_agg).casefold()
        if preferred_agg and str(preferred_agg).casefold() in {"sum", "mean", "avg", "average"}
        else recommended_aggregation(
            primary_metric,
            unit=canonical_unit_for_column(primary_metric, currency=currency) or "number",
            is_longitudinal=_is_long,
        )
        if primary_metric
        else "sum"
    )
    _pm_agg_sql = "AVG" if _pm_agg_mode in {"mean", "avg", "average"} else "SUM"
    _pm_value_alias = "avg_value" if _pm_agg_sql == "AVG" else "total_value"
    for dim in dim_candidates[:3]:
        if primary_metric and not (mixed_currency_detected and not curr_group_col):
            group_cols_sql = (
                f"COALESCE(CAST({_qi(dim)} AS VARCHAR), '(missing)') AS segment, "
                f"UPPER(TRIM(CAST({_qi(curr_group_col)} AS VARCHAR))) AS currency"
                if curr_group_col
                else f"COALESCE(CAST({_qi(dim)} AS VARCHAR), '(missing)') AS segment"
            )
            group_by_sql = "GROUP BY 1, 2" if curr_group_col else "GROUP BY 1"
            _extra_col_sql = (
                f", SUM(TRY_CAST({_qi(primary_metric)} AS DOUBLE)) AS total_value, "
                f"AVG(TRY_CAST({_qi(primary_metric)} AS DOUBLE)) AS avg_value "
                if _pm_agg_mode != "mean"
                else f", AVG(TRY_CAST({_qi(primary_metric)} AS DOUBLE)) AS avg_value "
            )
            deep_dives.append({
                "title": f"{primary_metric.replace('_', ' ').title()} by {dim.replace('_', ' ').title()}" + (" and Currency" if curr_group_col else ""),
                "category": "segment_mix",
                "sql": (
                    f"SELECT {group_cols_sql}, "
                    f"COUNT(*) AS records"
                    f"{_extra_col_sql}"
                    f"FROM eligible_analytics_dataset {group_by_sql} ORDER BY {_pm_value_alias} DESC NULLS LAST LIMIT 15"
                ),
            })
    if date_col and primary_metric and not (mixed_currency_detected and not curr_group_col):
        month_group_sql = (
            f"strftime(TRY_CAST({_qi(date_col)} AS TIMESTAMP), '%Y-%m') AS month, "
            f"UPPER(TRIM(CAST({_qi(curr_group_col)} AS VARCHAR))) AS currency"
            if curr_group_col
            else f"strftime(TRY_CAST({_qi(date_col)} AS TIMESTAMP), '%Y-%m') AS month"
        )
        month_by_sql = "GROUP BY 1, 2 ORDER BY 1, 2" if curr_group_col else "GROUP BY 1 ORDER BY 1"
        deep_dives.append({
            "title": f"Monthly Trajectory ({primary_metric.replace('_', ' ').title()})" + (" by Currency" if curr_group_col else ""),
            "category": "time_series",
            "sql": (
                f"SELECT {month_group_sql}, "
                f"COUNT(*) AS records, {_pm_agg_sql}(TRY_CAST({_qi(primary_metric)} AS DOUBLE)) AS {_pm_value_alias} "
                f"FROM eligible_analytics_dataset WHERE TRY_CAST({_qi(date_col)} AS TIMESTAMP) IS NOT NULL "
                f"{month_by_sql}"
            ),
        })

    return {
        "source": "heuristic",
        "domain_context": domain_context,
        "primary_entity_grain": entity_col or "record",
        "fact_table": fact_name,
        "currency_or_unit": {"code": "MIXED", "symbol": "", "mixed": True} if mixed_currency_detected else (currency or {"code": None, "symbol": None}),
        "mixed_currency": mixed_currency_detected,
        "fx_converted": False,
        "mixed_currency_warnings": mixed_currencies,
        "lifecycle_exclusions": {
            "status_column": status_col,
            "excluded_statuses": excluded_statuses,
        },
        "geographic_columns": geo_columns,
        "custom_kpi_formulas": custom_kpis[:8],
        "deep_dive_queries": deep_dives[:8],
    }


def _compact_schema_prompt_payload(
    con: Any,
    analysis_table: str,
    fact_name: str,
    profiles: dict[str, Any],
    model_schema: dict[str, Any],
    currency: dict[str, Any] | None,
    pii_columns: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Build compact JSON describing final_analytics_dataset, source tables, stats, samples, and FKs."""
    _pii_raw, pii_lower = _pii_column_sets(profiles, pii_columns)
    cols = []
    for row in con.execute(f"DESCRIBE {_qi(analysis_table)}").fetchall():
        cname, ctype = str(row[0]), str(row[1]).upper()
        if cname.startswith("_") or _is_blocked_pii_column(cname, pii_lower):
            continue
        samples: list[Any] = []
        try:
            samples = [
                r[0]
                for r in con.execute(
                    f"SELECT DISTINCT {_qi(cname)} FROM {_qi(analysis_table)} WHERE {_qi(cname)} IS NOT NULL LIMIT 5"
                ).fetchall()
            ]
        except Exception:
            samples = []
        str_samples = [str(s) for s in samples if s is not None]
        if str_samples and _value_pii_kind(str_samples) is not None:
            continue
        cols.append({"name": cname, "type": ctype, "samples": [str(scrub_pii_text(str(s)))[:28] for s in samples[:3]]})

    table_summaries = [
        {
            "table": name,
            "rows": int(info.get("rows") or 0),
            "columns": [str(c.get("name")) for c in (info.get("columns") or [])[:16] if not str(c.get("name", "")).startswith("_")],
        }
        for name, info in list(profiles.items())[:10]
    ]
    return {
        "primary_view": "eligible_analytics_dataset",
        "fact_table": fact_name,
        "detected_currency": currency or {},
        "columns": cols[:32],
        "source_tables": table_summaries,
        "relationships": (model_schema.get("relationships") or [])[:12],
    }


_SEMANTIC_PLAN_SYSTEM_PROMPT = (
    "You are a Principal Data Architect generating a deterministic analytical semantic plan in JSON.\n"
    "Analyze the provided DuckDB schema (`eligible_analytics_dataset` plus source tables), samples, and FK relationships.\n"
    "Output strictly valid JSON with keys:\n"
    "- `domain_context`: string (e.g. 'E-Commerce', 'B2B SaaS', 'Fintech / Lending', 'Healthcare', 'Supply Chain', etc.)\n"
    "- `primary_entity_grain`: string (exact column name representing the main grain, e.g. 'order_id', 'loan_id', 'account_id')\n"
    "- `fact_table`: string\n"
    "- `currency_or_unit`: {\"code\": string|null, \"symbol\": string|null}\n"
    "- `lifecycle_exclusions`: {\"status_column\": string|null, \"excluded_statuses\": [string, ...]}\n"
    "- `geographic_columns`: mapping of exact geo column names to {\"level\": \"country\"|\"state_province\"|\"city\"|\"postal_code\"|\"region\"|\"lat_lng\", \"label\": string, \"share_label\": string}. CRITICAL: NEVER label a state/province column (like state, customer_state, uf, province) as 'country'!\n"
    "- `custom_kpi_formulas`: 4 to 5 compact objects `[{\"key\": snake_case, \"name\": string, \"sql\": \"SELECT ... AS value FROM eligible_analytics_dataset ...\", \"unit\": \"currency\"|\"percent\"|\"count\"|\"number\", \"grain\": string}]`\n"
    "- `deep_dive_queries`: 4 to 5 compact single-line objects `[{\"title\": string, \"category\": string, \"sql\": \"SELECT ... FROM eligible_analytics_dataset ... LIMIT 10\"}]`\n"
    "SQL RULES:\n"
    "- Keep SQL concise on one line, never invent columns/values, quote special identifiers, guard divisions with `NULLIF(..., 0)`, use `TRY_CAST(... AS DOUBLE)` only where needed, read-only SELECT/WITH on `eligible_analytics_dataset` or listed source tables (no read_csv/read_parquet/DESCRIBE/SHOW)."
)


def _execute_plan_queries(
    con: Any,
    analysis_table: str,
    plan: dict[str, Any],
    allowed_tables: set[str],
    seed_plan: dict[str, Any],
    *,
    pii_columns: set[str] | None = None,
) -> dict[str, Any]:
    """Validate and execute every LLM-proposed SQL KPI and deep-dive query in DuckDB."""
    # Ensure both `eligible_analytics_dataset` and `final_analytics_dataset` views point to active analysis_table
    if analysis_table != "eligible_analytics_dataset":
        con.execute(f"CREATE OR REPLACE TEMP VIEW eligible_analytics_dataset AS SELECT * FROM {_qi(analysis_table)}")
    if analysis_table != "final_analytics_dataset":
        con.execute(f"CREATE OR REPLACE TEMP VIEW final_analytics_dataset AS SELECT * FROM {_qi(analysis_table)}")

    allowed = {t.casefold() for t in allowed_tables} | {"eligible_analytics_dataset", "final_analytics_dataset"}
    try:
        all_cols = [str(r[0]) for r in con.execute("DESCRIBE eligible_analytics_dataset").fetchall()]
    except Exception:
        all_cols = []
    pii_lower = {c.casefold() for c in (pii_columns or set())}
    blocked_pii_cols = {c for c in all_cols if _is_blocked_pii_column(c, pii_lower)} | set(pii_columns or set())
    non_id_blocked_cols = {
        c for c in blocked_pii_cols
        if not (c.casefold().endswith("id") and "email" not in c.casefold())
    }
    executed_kpis: list[dict[str, Any]] = []
    seen_kpi_keys: set[str] = set()

    def _run_kpi_sql(item: dict[str, Any]) -> dict[str, Any] | None:
        raw_sql = str(item.get("sql") or item.get("formula") or "").strip()
        if not raw_sql:
            return None
        cleaned, is_introspect = sanitize_sql_text(raw_sql)
        if is_introspect or not cleaned:
            return None
        if _sql_references_blocked_pii(cleaned, non_id_blocked_cols):
            return None
        if not re.match(r"^(?:SELECT|WITH)\b", cleaned, re.I):
            cleaned = f"SELECT ({cleaned}) AS value FROM eligible_analytics_dataset"
        try:
            validated = validate_read_only_analytical_sql(cleaned, table_name="eligible_analytics_dataset", allowed_tables=allowed)
            row = con.execute(validated).fetchone()
            if not row or row[0] is None:
                return None
            val = float(row[0])
            if not math.isfinite(val):
                return None
            key = re.sub(r"[^a-z0-9_]+", "_", str(item.get("key") or item.get("name") or "kpi").casefold()).strip("_") or "kpi"
            unit_str = str(item.get("unit") or "number")
            if bool(seed_plan.get("mixed_currency")) and not bool(seed_plan.get("fx_converted")):
                from .unit_semantics import canonical_unit_for_column
                _inferred_u = canonical_unit_for_column(str(item.get("name") or key), kpi_key=key) or ""
                _is_mon = (
                    unit_str in {"currency", "monetary_unspecified"}
                    or unit_str.startswith("currency:")
                    or _inferred_u in {"currency", "monetary_unspecified"}
                    or _inferred_u.startswith("currency:")
                    or bool(re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight|spend|budget)", f"{key} {item.get('name', '')}", re.I))
                )
                _has_curr_filter = bool(re.search(r"\bWHERE\b", validated, re.I) and re.search(r"\b(?:USD|EUR|GBP|INR|BRL|JPY|CAD|AUD|CHF|CNY|MXN)\b", validated, re.I))
                if _is_mon and not _has_curr_filter:
                    return None
            out_val: int | float = int(round(val)) if ((unit_str == "count" or key.startswith(("distinct_", "count_"))) and val.is_integer()) else round(val, 4)
            return {
                "key": key,
                "name": str(item.get("name") or key.replace("_", " ").title()),
                "sql": validated,
                "value": out_val,
                "unit": unit_str,
                "grain": str(item.get("grain") or plan.get("primary_entity_grain") or "record"),
                "validated": True,
            }
        except Exception as exc:
            logger.debug("Semantic plan custom KPI %r failed validation/exec: %s", item.get("name"), exc)
            return None

    seed_keys = {
        re.sub(r"[^a-z0-9_]+", "_", str(it.get("key") or it.get("name") or "").casefold()).strip("_")
        for it in (seed_plan.get("custom_kpi_formulas") or [])
        if isinstance(it, dict)
    }
    seed_has_total = "total_primary_metric" in seed_keys
    filtered_plan_kpis = [
        it for it in (plan.get("custom_kpi_formulas") or [])
        if isinstance(it, dict)
        and (
            re.sub(r"[^a-z0-9_]+", "_", str(it.get("key") or it.get("name") or "").casefold()).strip("_")
            not in ({"distinct_primary_entities", "avg_primary_metric", "total_primary_metric"} if not seed_has_total else {"distinct_primary_entities", "avg_primary_metric", "total_primary_metric"})
        )
    ]
    for item in (seed_plan.get("custom_kpi_formulas") or []) + filtered_plan_kpis:
        if not isinstance(item, dict):
            continue
        res = _run_kpi_sql(item)
        if res and res["key"] not in seen_kpi_keys:
            seen_kpi_keys.add(res["key"])
            executed_kpis.append(res)
            if len(executed_kpis) >= 8:
                break

    executed_deep_dives: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for item in (plan.get("deep_dive_queries") or []) + (seed_plan.get("deep_dive_queries") or []):
        if not isinstance(item, dict):
            continue
        raw_sql = str(item.get("sql") or "").strip()
        cleaned, is_introspect = sanitize_sql_text(raw_sql)
        if is_introspect or not cleaned:
            continue
        if _sql_references_blocked_pii(cleaned, blocked_pii_cols):
            continue
        title = str(item.get("title") or "Deep Dive Query").strip()
        if title.casefold() in seen_titles:
            continue
        try:
            validated = validate_read_only_analytical_sql(cleaned, table_name="eligible_analytics_dataset", allowed_tables=allowed)
            df = con.execute(validated).fetchdf()
            if df is None or df.empty:
                continue
            rows: list[dict[str, Any]] = []
            for rec in df.head(15).to_dict(orient="records"):
                clean_row = {}
                for k, v in rec.items():
                    if _is_blocked_pii_column(str(k), pii_lower):
                        clean_row[str(k)] = "[redacted: PII]"
                    elif isinstance(v, float) and not math.isfinite(v):
                        clean_row[str(k)] = None
                    elif hasattr(v, "isoformat"):
                        clean_row[str(k)] = v.isoformat()
                    elif isinstance(v, str):
                        clean_row[str(k)] = scrub_pii_text(v)
                    else:
                        clean_row[str(k)] = v
                rows.append(clean_row)
            seen_titles.add(title.casefold())
            executed_deep_dives.append({
                "title": title,
                "category": str(item.get("category") or "deep_dive"),
                "sql": validated,
                "columns": [str(c) for c in df.columns],
                "row_count": int(len(df)),
                "rows": rows,
                "validated": True,
            })
            if len(executed_deep_dives) >= 8:
                break
        except Exception as exc:
            logger.debug("Semantic plan deep-dive %r failed validation/exec: %s", title, exc)
            continue

    plan["executed_custom_kpis"] = executed_kpis
    plan["executed_deep_dives"] = executed_deep_dives
    return plan


def launch_semantic_plan_llm_future(
    con: Any,
    *,
    analysis_table: str,
    fact_name: str,
    profiles: dict[str, Any],
    model_schema: dict[str, Any],
    currency: dict[str, Any] | None = None,
    use_ai: bool = True,
    settings: Settings | None = None,
    pii_columns: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[Any, Any] | None:
    """Snapshot schema context synchronously and run the semantic-plan LLM call in parallel."""
    if not use_ai:
        return None
    from concurrent.futures import ThreadPoolExecutor

    active_settings = settings or Settings()
    schema_prompt = _compact_schema_prompt_payload(
        con, analysis_table, fact_name, profiles, model_schema, currency, pii_columns=pii_columns
    )
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(
        complete_prompt_task_sync,
        _SEMANTIC_PLAN_SYSTEM_PROMPT,
        json.dumps(schema_prompt, ensure_ascii=False, default=str),
        active_settings,
        task="planning",
        json_mode=True,
        max_tokens=1500,
        timeout_seconds=8.5,
        total_budget_seconds=13.0,
        allow_ollama=True,
        hedge_delay=0.35,
    )
    return pool, fut


def generate_and_execute_semantic_plan(
    con: Any,
    run_dir: Path,
    *,
    analysis_table: str,
    fact_name: str,
    profiles: dict[str, Any],
    semantic_profiles: dict[str, Any],
    model_schema: dict[str, Any],
    clean_tables: dict[str, str] | None = None,
    currency: dict[str, Any] | None = None,
    use_ai: bool = True,
    settings: Settings | None = None,
    on_llm_pending: Any = None,
    llm_future: tuple[Any, Any] | None = None,
    pii_columns: set[str] | list[str] | tuple[str, ...] | None = None,
    raw_currency_warnings: list[dict[str, Any]] | None = None,
    preferred_metric: str | None = None,
    preferred_agg: str | None = None,
) -> dict[str, Any]:
    """Generate structured semantic_plan.json once per run and execute SQL deterministically in DuckDB."""
    pii_raw, _pii_lower = _pii_column_sets(profiles, pii_columns)
    seed_plan = _deterministic_heuristic_plan(
        con, analysis_table, fact_name, profiles, semantic_profiles, model_schema,
        currency=currency, pii_columns=pii_raw, raw_currency_warnings=raw_currency_warnings,
        preferred_metric=preferred_metric, preferred_agg=preferred_agg,
    )
    plan = dict(seed_plan)
    if use_ai:
        active_settings = settings or Settings()
        _owned_pool = None
        try:
            if llm_future is not None:
                _owned_pool, _llm_fut = llm_future
            else:
                from concurrent.futures import ThreadPoolExecutor

                schema_prompt = _compact_schema_prompt_payload(
                    con, analysis_table, fact_name, profiles, model_schema, currency, pii_columns=pii_raw
                )
                _owned_pool = ThreadPoolExecutor(max_workers=1)
                _llm_fut = _owned_pool.submit(
                    complete_prompt_task_sync,
                    _SEMANTIC_PLAN_SYSTEM_PROMPT,
                    json.dumps(schema_prompt, ensure_ascii=False, default=str),
                    active_settings,
                    task="planning",
                    json_mode=True,
                    max_tokens=1500,
                    timeout_seconds=8.5,
                    total_budget_seconds=13.0,
                    allow_ollama=True,
                    hedge_delay=0.35,
                )
            if callable(on_llm_pending):
                on_llm_pending()
            resp = _llm_fut.result()
            raw_text = str(resp.get("text") or "").strip()
            raw_text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw_text, flags=re.I)
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                start_idx = raw_text.find("{")
                end_idx = raw_text.rfind("}")
                parsed = json.loads(raw_text[start_idx : end_idx + 1]) if (start_idx != -1 and end_idx > start_idx) else None
            if isinstance(parsed, dict):
                plan["source"] = f"llm:{resp.get('provider')}:{resp.get('model')}"
                for k in ("domain_context", "primary_entity_grain", "fact_table"):
                    if parsed.get(k) and isinstance(parsed[k], str):
                        plan[k] = parsed[k].strip()
                if isinstance(parsed.get("lifecycle_exclusions"), dict):
                    plan["lifecycle_exclusions"] = parsed["lifecycle_exclusions"]
                raw_geo = parsed.get("geographic_columns")
                if isinstance(raw_geo, (dict, list)):
                    # Merge LLM geo classification while keeping safety guard against country/state swaps
                    merged_geo = dict(seed_plan.get("geographic_columns") or {})
                    geo_items = (
                        [(str(k), v) for k, v in raw_geo.items() if isinstance(v, dict)]
                        if isinstance(raw_geo, dict)
                        else [(str(v.get("column") or ""), v) for v in raw_geo if isinstance(v, dict) and v.get("column")]
                    )
                    for col, info in geo_items:
                        lvl = str(info.get("level") or "").strip()
                        if re.search(r"\b(?:state|province|uf|prefecture)\b", str(col), re.I) and lvl == "country":
                            lvl = "state_province"
                        lbl = str(info.get("label") or col.replace("_", " ").title()).strip()
                        sh_lbl = str(info.get("share_label") or f"{lbl} Share").strip()
                        merged_geo[str(col)] = {"column": str(col), "level": lvl or "region", "label": lbl, "share_label": sh_lbl}
                    plan["geographic_columns"] = merged_geo
                if isinstance(parsed.get("custom_kpi_formulas"), list) and parsed["custom_kpi_formulas"]:
                    plan["custom_kpi_formulas"] = parsed["custom_kpi_formulas"]
                if isinstance(parsed.get("deep_dive_queries"), list) and parsed["deep_dive_queries"]:
                    plan["deep_dive_queries"] = parsed["deep_dive_queries"]
        except Exception as exc:
            logger.info("Semantic plan LLM step fell back to deterministic planner (%s).", type(exc).__name__)
        finally:
            if _owned_pool is not None:
                _owned_pool.shutdown(wait=False)

    # Normalize geographic_columns heuristic guard even if LLM ran
    final_geo: dict[str, dict[str, str]] = {}
    for col, info in (plan.get("geographic_columns") or {}).items():
        if isinstance(info, dict):
            lvl = str(info.get("level") or "region")
            if re.search(r"(?:^|_)(?:state|province|uf)(?:$|_)", str(col), re.I) and lvl == "country":
                lvl = "state_province"
            lbl = str(info.get("label") or str(col).replace("_", " ").title()).strip()
            sh_lbl = str(info.get("share_label") or f"{lbl} Share").strip()
            final_geo[str(col)] = {"column": str(col), "level": lvl, "label": lbl, "share_label": sh_lbl}
    plan["geographic_columns"] = final_geo

    # Register cleaned source views so SQL referencing eligible_analytics_dataset, final_analytics_dataset, or source tables works
    allowed_tables = {"eligible_analytics_dataset", "final_analytics_dataset", analysis_table}
    if clean_tables:
        for logical_name, tbl_name in clean_tables.items():
            allowed_tables.add(str(logical_name))
            allowed_tables.add(str(tbl_name))
            if logical_name != tbl_name:
                try:
                    con.execute(f"CREATE OR REPLACE TEMP VIEW {_qi(logical_name)} AS SELECT * FROM {_qi(tbl_name)}")
                except Exception:
                    pass

    plan = _execute_plan_queries(con, analysis_table, plan, allowed_tables, seed_plan, pii_columns=pii_raw)
    from .unit_semantics import canonical_unit_for_column

    for ck in plan.get("executed_custom_kpis") or []:
        if isinstance(ck, dict):
            normalized_u = canonical_unit_for_column(
                ck.get("name") or ck.get("key") or "",
                currency=currency,
                display=str(ck.get("value") or ""),
                kpi_key=str(ck.get("key") or ""),
            )
            if normalized_u:
                ck["unit"] = normalized_u
    plan = _scrub_pii_obj(plan)
    try:
        (run_dir / "semantic_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    except OSError:
        logger.exception("Failed writing semantic_plan.json")
    return plan
