from __future__ import annotations

import argparse
import csv
import hashlib
import json
import asyncio
import logging
import math
import ntpath
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape

import duckdb
import numpy as np
import pandas as pd
from .format_ingest import SUPPORTED_FORMATS, csv_identifier_type_overrides, detect_delimiter, expand_sources, safe_name
from .excel_cache import (
    publish_cached_file,
    temporary_parquet_path,
    workbook_cache_directory,
    write_workbook_cache_manifest,
)
from .config import duckdb_connection_config, open_duckdb_connection
from .ingest import _configure_duckdb_pragmas
from .semantic_profile import is_order_eligibility_applicable, profile_dataset, resolve_semantic_contract
from .verification import ExclusionImpact, MetricEvidence, verify_metric
from .dataset_kpis import build_dataset_kpi_cards
from .standardize import plan_value_standardization
from .methodology import formula_methodology_lines, numeric_correlation_analysis
from .relational_analytics import infer_currency_metadata, run_hive_analytics
from .report_styling import pdf_report as styled_pdf_report, docx_report as styled_docx_report
from .sql_utils import qi, ql, extract_currency_symbol
from .domains import detect_domain, DOMAIN_PLUGINS, register_plugin
from .analysis_ready import prepare_master_analytics_for_eda
from src.cleaning import (
    detect_iqr_outliers, is_date_like_column, validate_schema_profiles,
    write_timestamp_flags,
)
from src.analytics_guardrails import classify_column_role, is_free_text_column, is_internal_column, verified_primary_metric

# Register Olist plugin (import triggers registration)
from .domains import olist_plugin  # noqa: F401
from .governance import apply_governance_outputs, finalize_sidecar, is_pii_column_name, protected_output_path, redact_profile_stats
from .yoy import like_for_like_from_duckdb
from .returns_netting import apply_return_netting, plan_return_matches, returns_excluded_not_netted
from .charge_segregation import segregate_non_merchandise_charges
from .revenue_bridge import build_revenue_bridge


LLM_CALLS = 0
SUPPORTED = SUPPORTED_FORMATS
log = logging.getLogger(__name__)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return json_safe(float(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _sanitize_ingestion_paths(value: Any, *, key: str = "") -> Any:
    """Remove host-specific source paths before writing portable run metadata."""
    if isinstance(value, dict):
        return {str(name): _sanitize_ingestion_paths(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_ingestion_paths(item, key=key) for item in value]
    if not isinstance(value, str):
        return value
    path_key = bool(re.search(r"(?:^|_)(?:path|file|filename|source)(?:_|$)", key, re.IGNORECASE))
    looks_absolute = bool(re.match(r"^(?:[A-Za-z]:[\\/]|\\\\|/(?:Users|home|tmp|private|var|mnt)/)", value))
    if path_key or looks_absolute:
        normalized = value.replace("/", "\\")
        basename = ntpath.basename(normalized.rstrip("\\"))
        return basename or "source file"
    return value


def generate_hash_key(*columns: str) -> str:
    """Generate a deterministic MD5 surrogate key for Data Vault 2.0.

    Args:
        *columns: Column values to combine into a hash key

    Returns:
        MD5 hash string (32 hex characters)
    """
    combined = "||".join(str(c) for c in columns)
    return hashlib.md5(combined.encode("utf-8")).hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(json_safe(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _materialize_master_analytics_csv(run_dir: Path) -> Path:
    """Ensure analyst-package consumers can read the canonical master CSV (final_analytics_dataset.csv)."""
    target = run_dir / "final_analytics_dataset.csv"
    if target.is_file() and target.stat().st_size:
        return target

    work_run_dir = run_dir.parent.parent / "work" / run_dir.name
    candidates = [
        directory / name
        for directory in (run_dir, work_run_dir)
        for name in (
            "final_analytics_dataset.csv",
            "master_analytics.csv",
            "master_analytics.parquet",
        )
    ]
    source = next((path for path in candidates if path.is_file() and path.stat().st_size), None)
    if source is None:
        raise FileNotFoundError(
            f"final_analytics_dataset.csv, master_analytics.parquet, or a work/{run_dir.name} master was not found"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.casefold() == ".csv":
        shutil.copy2(source, target)
    else:
        spill_base = run_dir / ".duckdb_tmp"
        with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False, heavy=True) as connection:
            connection.execute(
                f"COPY (SELECT * FROM read_parquet({ql(str(source))})) "
                f"TO {ql(str(target))} (HEADER, DELIMITER ',')"
            )
        try:
            spill_base.rmdir()
        except OSError:
            pass

    if not target.is_file() or target.stat().st_size == 0:
        raise OSError(f"Could not materialize a non-empty final_analytics_dataset.csv in {run_dir}")
    return target


def write_data_dictionary(
    path: Path,
    profiles: dict[str, Any],
    relationships: list[dict[str, Any]],
    *,
    semantic_profiles: dict[str, dict[str, Any]] | None = None,
    quality: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Write a readable schema dictionary and the validated relationship map."""
    def _inferred_meaning(column_name: str, column_type: str) -> str:
        """Describe a field by measured role and storage type, not domain-specific names."""
        kind = str(column_type).upper()
        role = classify_column_role(column_name, dtype=kind)
        if role == "identifier":
            return "Identifier or high-cardinality key; excluded from measure statistics."
        if role == "datetime":
            return "Date/time attribute; interpretation follows the source event definition."
        if role == "free_text":
            return "Free-text attribute; not treated as a categorical dimension."
        if any(token in kind for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")):
            return "Numeric field; aggregation depends on the measured data and analysis grain."
        if any(token in kind for token in ("CHAR", "TEXT", "STRING", "VARCHAR")):
            return "Categorical or descriptive attribute; cardinality is measured from the data."
        return "Role inferred from the measured schema and storage type."

    lines = [
        "# Data dictionary and schema", "",
        "Generated from cleaned source tables. Types, null rates, and distinct counts are measured from the data. "
        "Descriptions marked '(inferred ...)' are heuristics from column names/types, not documentation from the data owner.", "",
    ]
    for table_name, info in profiles.items():
        columns = info.get("columns", [])
        lines.extend([
            f"## {table_name}", "", f"Rows: {int(info.get('rows', 0)):,}", "",
            "| Source column | Type | Nulls | Distinct | Meaning / mapping |", "|---|---|---:|---:|---|",
        ])
        for column in columns:
            name = str(column.get("name", ""))
            if is_internal_column(name):
                continue
            null_count = int(column.get("null_count") or 0)
            null_percent = float(column.get("null_percent") or 0)
            distinct_count = int(column.get("distinct_count") or 0)
            safe_name = name.replace("|", "\\|")
            meaning = _inferred_meaning(name, str(column.get("type", "")))
            lines.append(
                f"| {safe_name} | {column.get('type', '')} | {null_count:,} ({null_percent:.2f}%) "
                f"| {distinct_count:,} | {meaning} |"
            )
        lines.append("")
    lines.extend([
        "## Validated relationships", "",
        "| From | To | Cardinality | FK coverage |", "|---|---|---|---:|",
    ])
    for relationship in relationships:
        lines.append(
            f"| {relationship.get('fromTable')}.{relationship.get('fromColumn')} "
            f"| {relationship.get('toTable')}.{relationship.get('toColumn')} "
            f"| {relationship.get('cardinality', 'many-to-one')} "
            f"| {float(relationship.get('fkValueCoverage') or 0):.1%} |"
        )
    if not relationships:
        lines.append("No primary-key/foreign-key relationship passed validation.")
    profiled_definitions: list[str] = []
    for table_name, profile in (semantic_profiles or {}).items():
        if not isinstance(profile, dict):
            continue
        table_quality = (quality or {}).get(table_name, {})
        table_definitions: list[str] = []
        measures = list(profile.get("available_measures") or [])
        metric_records = profile.get("metrics") or []
        if not measures:
            measures = [
                str(item.get("column"))
                for item in metric_records
                if isinstance(item, dict) and item.get("column")
            ]
        primary_metric = profile.get("primary_metric")
        if primary_metric and primary_metric not in measures:
            measures.insert(0, str(primary_metric))
        if measures:
            table_definitions.append("**Profiled measures:**")
            aggregation = profile.get("metric_aggregation")
            metric_details = {
                str(item.get("column")): item
                for item in metric_records
                if isinstance(item, dict) and item.get("column")
            }
            for measure in dict.fromkeys(str(item) for item in measures if str(item).strip()):
                details = []
                metric = metric_details.get(measure, {})
                if measure == primary_metric:
                    details.append("primary profiled measure")
                kind = metric.get("kind")
                if kind:
                    details.append(f"kind: {kind}")
                measure_aggregation = metric.get("aggregation") or (
                    aggregation if measure == primary_metric else None
                )
                if measure_aggregation:
                    details.append(f"aggregation: {measure_aggregation}")
                unit = metric.get("unit")
                if unit:
                    details.append(f"unit: {unit}")
                suffix = f" ({'; '.join(details)})" if details else ""
                table_definitions.append(f"- `{measure}`{suffix}.")

        entities = profile.get("entity_ids") or []
        if profile.get("entity_id"):
            entities = [*entities, profile["entity_id"]]
        entities = list(dict.fromkeys(str(item) for item in entities if str(item).strip()))
        if entities:
            table_definitions.append(f"**Profiled entities:** {', '.join(f'`{item}`' for item in entities)}.")

        metric_definition = table_quality.get("metric_definition") or {}
        expression = metric_definition.get("exact_expression")
        if metric_definition.get("status") == "proposed" and expression:
            metric_name = metric_definition.get("metric_name") or primary_metric or "profiled measure"
            table_definitions.append(f"**Proposed derived measure:** `{metric_name} = {expression}`.")

        rules = table_quality.get("business_rule_quarantine_rules") or []
        if rules:
            table_definitions.append("**Profiled business rules:**")
            for rule in rules:
                if not isinstance(rule, dict) or not rule.get("rule"):
                    continue
                row_count = rule.get("rows")
                count_text = f" ({int(row_count):,} rows)" if isinstance(row_count, (int, float)) else ""
                table_definitions.append(f"- {rule['rule']}{count_text}.")

        if table_definitions:
            profiled_definitions.extend(["", f"### {table_name}", "", *table_definitions])

    if profiled_definitions:
        lines.extend(["", "## Profiled metric definitions", *profiled_definitions])
    lines.extend(["", "Derived CSV files use UTF-8 with BOM for spreadsheet-friendly opening."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_DOMAIN_KPI_LABELS = {
    "total_orders": "Orders (all statuses)",
    "eligible_orders": "Eligible orders (excluding canceled/unavailable)",
    "cancelled_order_count": "Cancelled order count",
    "net_merchandise_revenue": "Net Merchandise Revenue",
    "average_order_value": "Average order value",
    "average_delivery_days": "Average purchase-to-delivery days",
    "delivery_sla_breach_rate": "Delivery SLA breach rate",
    "unique_customers": "Eligible unique customers",
    "repeat_customers": "Repeat customers",
    "repeat_customer_rate": "Repeat customer rate",
    "high_freight_item_share": "High freight item share (>30% of price, item-level grain)",
    "high_freight_order_share": "High freight order share (>30% of value, order-level grain)",
    "top_20pct_category_gmv_share": "Top 20% category GMV share",
    "historical_clv_proxy_mean": "Mean historical customer value (CLV proxy)",
    "review_score_delivery_delay_correlation": "Review score / delivery-delay Pearson correlation",
    "month_1_cohort_retention": "Month 1 cohort retention",
    "freight_to_price_ratio": "Freight-to-price ratio",
    "product_revenue": "Product revenue",
    "shipping_revenue": "Shipping / Freight Revenue",
    "shipping_fees_manual_adjustments": "Shipping / Freight Revenue",
    "freight_to_revenue_pct": "Freight-to-Revenue Ratio",
}


def format_kpi_line(
    name: str,
    value: Any,
    currency_sym: str = "",
    *,
    kpi_labels: dict[str, str] | None = None,
    currency_keys: set[str] | None = None,
) -> str:
    label = (kpi_labels or {}).get(name) or _DOMAIN_KPI_LABELS.get(name, name.replace("_", " ").title())
    if value is None:
        rendered = "not available"
    elif (
        name.endswith(("_rate", "_pct", "_share", "_ratio", "_retention"))
        or name in {"profit_margin_pct", "yoy_growth_pct"}
    ):
        num = float(value)
        rendered = f"{num:.2%}" if 0 < abs(num) < 0.1 else f"{num:.1%}"
    elif (currency_keys and name in currency_keys) or name in {
        "net_merchandise_revenue",
        "average_order_value",
        "historical_clv_proxy_mean",
        "product_revenue",
        "shipping_revenue",
        "shipping_fees_manual_adjustments",
        "all_eligible_revenue",
    } or name.endswith(("_revenue", "_gmv", "_clv_proxy_mean")):
        rendered = f"{currency_sym} {float(value):,.2f}" if currency_sym else f"{float(value):,.2f}"
    elif "correlation" in name:
        rendered = f"{float(value):.3f}"
    elif name.endswith("_days"):
        rendered = f"{float(value):,.1f}"
    elif "year" in name.lower() and isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        rendered = str(int(fval)) if math.isfinite(fval) and 1900 <= fval <= 2100 and fval.is_integer() else str(value)
    elif isinstance(value, (int, float)):
        rendered = f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"
    else:
        rendered = str(value)
    return f"{label}: {rendered}"


def _display_number(value: Any, decimals: int | None = None) -> str:
    if value is None:
        return "—"
    number = float(value)
    if decimals is None:
        decimals = 0 if number.is_integer() else 2
    return f"{number:,.{decimals}f}"


def _generic_joined_dataset(
    con: duckdb.DuckDBPyConnection,
    master_sql: str,
    fact_name: str,
    table_columns: list[dict[str, Any]],
    *,
    fact_table: str | None = None,
    metric_definition: dict[str, Any] | None = None,
    fact_quality: dict[str, Any] | None = None,
    applied_relationships: list[dict[str, Any]] | None = None,
    preferred_metric: str | None = None,
    preferred_agg: str = "sum",
    clean_tables: dict[str, str] | None = None,
    business_definitions: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize the actual exported master join without loading it into Python memory."""
    names = [str(column.get("name", "")) for column in table_columns]
    normalized = {name.casefold().replace(" ", "_").replace("-", "_"): name for name in names}

    def choose_key(needles: tuple[str, ...], preferred: tuple[str, ...]) -> str | None:
        for candidate in preferred:
            if candidate in normalized:
                return normalized[candidate]
        return next((name for name in names if all(token in name.casefold() for token in needles)), None)

    order_column = choose_key(("order", "id"), ("order_id", "orderid"))
    customer_column = choose_key(("customer", "id"), ("customer_unique_id", "customer_id", "customerid"))
    if customer_column is None:
        customer_column = next((name for name in names if "customer" in name.casefold() and "unique" in name.casefold()), None)

    numeric_columns = [column for column in table_columns if _numeric_type(str(column.get("type", "")))]
    metric_words = (
        "revenue", "gmv", "sales", "amount", "payment_value", "line_total", "linetotal",
        "extended_price", "total_price", "price", "freight_value", "profit", "cost",
    )
    metric_priority = (
        "revenue", "gmv", "sales", "amount", "payment_value", "line_total", "linetotal",
        "extended_price", "total_price", "price", "freight_value", "profit", "cost",
    )
    has_quantity = any(_column_matches(str(column.get("name", "")), _QUANTITY_COLUMN_TOKENS) for column in numeric_columns)
    unit_price_names = {
        "price", "unitprice", "priceperunit", "rateperunit", "unitrate", "itemprice",
    }
    unit_price_candidates = [
        column for column in numeric_columns
        if _column_tokens(str(column.get("name", ""))) in unit_price_names
    ]
    has_extended_amount = any(
        column not in unit_price_candidates
        and any(token in _column_tokens(str(column.get("name", ""))) for token in (
            "revenue", "gmv", "sales", "amount", "paymentvalue", "total", "extended", "linetotal",
        ))
        for column in numeric_columns
    )
    metric_candidates = numeric_columns
    if has_quantity and unit_price_candidates and not has_extended_amount:
        # A price-per-unit is not additive. A verified derived ``revenue`` column
        # wins above; if derivation was blocked, omit the unsafe fallback total.
        metric_candidates = [column for column in numeric_columns if column not in unit_price_candidates]
    metric = min(
        (column for column in metric_candidates if any(word in str(column.get("name", "")).casefold() for word in metric_words)),
        key=lambda column: next(index for index, word in enumerate(metric_priority) if word in str(column.get("name", "")).casefold()),
        default=None,
    )
    if preferred_metric:
        pref_norm = re.sub(r"[^a-z0-9]", "", str(preferred_metric).casefold())
        matched = next(
            (col for col in numeric_columns if re.sub(r"[^a-z0-9]", "", str(col.get("name", "")).casefold()) == pref_norm),
            None,
        )
        if matched is not None:
            metric = matched

    expressions = ["COUNT(*) AS joined_rows"]
    result_keys = ["joined_rows"]
    if order_column:
        expressions.append(f"COUNT(DISTINCT {qi(order_column)}) AS distinct_orders")
        result_keys.append("distinct_orders")
    if customer_column:
        expressions.append(f"COUNT(DISTINCT {qi(customer_column)}) AS distinct_customers")
        result_keys.append("distinct_customers")
    metric_name = str(metric.get("name")) if metric else None
    agg_sql = "AVG" if str(preferred_agg or "sum").casefold() == "mean" else "SUM"
    if metric_name:
        expressions.append(f"{agg_sql}(CAST({qi(metric_name)} AS DOUBLE)) AS metric_total")
        result_keys.append("metric_total")

    result = con.execute(
        f"SELECT {', '.join(expressions)} FROM ({master_sql}) AS final_joined"
    ).fetchone()
    values = dict(zip(result_keys, result or []))
    row_count = int(values.get("joined_rows") or 0)
    kpis: dict[str, Any] = {"master_joined_rows": row_count}
    cards: list[dict[str, str]] = [{
        "key": "joined_rows", "label": "Joined rows", "display": _display_number(row_count),
        "note": "Rows in the final joined dataset",
    }]
    order_count = int(values.get("distinct_orders") or 0) if order_column else 0
    customer_count = int(values.get("distinct_customers") or 0) if customer_column else 0
    if order_column:
        kpis["distinct_orders"] = order_count
        cards.append({"key": "distinct_orders", "label": "Distinct orders", "display": _display_number(order_count), "note": f"Unique values in {order_column}"})
    if customer_column:
        kpis["distinct_customers"] = customer_count
        cards.append({"key": "distinct_customers", "label": "Distinct customers", "display": _display_number(customer_count), "note": f"Unique values in {customer_column}"})

    total = values.get("metric_total") if metric_name else None
    metric_verification = None
    metric_semantics = None
    if metric_name:
        metric_semantics = profile_dataset(
            con.execute(f"SELECT * FROM ({master_sql}) AS metric_sample LIMIT 5000").fetchdf(),
            source_name=fact_name,
            business_definitions=business_definitions,
        )
        metric_column_profile = next((item for item in metric_semantics.columns if item.name == metric_name), None)
        derived = (metric_definition or {}).get("status") == "proposed" and metric_name == (metric_definition or {}).get("metric_name", "revenue")
        source_rates = (metric_definition or {}).get("numeric_parse_rates", {})
        parse_rate = min(source_rates.values()) if derived and source_rates else (metric_column_profile.numeric_parse_rate if metric_column_profile else None)
        null_count = int(con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {qi(metric_name)} IS NULL) FROM ({master_sql}) AS metric_nulls"
        ).fetchone()[0])
        applied = applied_relationships or []
        joined_rows = int(values.get("joined_rows") or 0)
        fact_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(fact_table)}").fetchone()[0]) if fact_table else joined_rows
        fact_total = None
        reconcile_source = False
        fact_cols = {str(col["name"]) for col in columns_for(con, fact_table)} if fact_table else set()
        if fact_table and metric_name in fact_cols:
            fact_total = con.execute(f"SELECT SUM(TRY_CAST({qi(metric_name)} AS DOUBLE)) FROM {qi(fact_table)}").fetchone()[0]
            reconcile_source = bool(applied) and agg_sql == "SUM"
        elif applied and "__" in metric_name and clean_tables:
            child_tbl, _, orig_col = metric_name.partition("__")
            matching_rel = next((r for r in applied if str(r.get("toTable") or "") == child_tbl), None)
            if child_tbl in clean_tables and matching_rel and fact_table:
                child_phys = clean_tables[child_tbl]
                child_cols = {str(col["name"]) for col in columns_for(con, child_phys)}
                fk_cols = list(matching_rel.get("fromColumns") or [matching_rel.get("fromColumn")])
                dk_cols = list(matching_rel.get("toColumns") or [matching_rel.get("toColumn")])
                if (
                    orig_col in child_cols
                    and len(fk_cols) == len(dk_cols) == 1
                    and fk_cols[0] in fact_cols
                    and dk_cols[0] in child_cols
                ):
                    fk_q, dk_q = qi(fk_cols[0]), qi(dk_cols[0])
                    fact_total = con.execute(
                        f"SELECT SUM(TRY_CAST(c.{qi(orig_col)} AS DOUBLE)) FROM {qi(child_phys)} c "
                        f"WHERE EXISTS (SELECT 1 FROM {qi(fact_table)} f "
                        f"WHERE NULLIF(TRIM(CAST(f.{fk_q} AS VARCHAR)), '') = NULLIF(TRIM(CAST(c.{dk_q} AS VARCHAR)), ''))"
                    ).fetchone()[0]
                    reconcile_source = (agg_sql == "SUM")
        exclusions: dict[str, ExclusionImpact] = {}
        for key, label in (("empty_rows_removed", "blank rows"), ("sparse_rows_removed", "near-empty rows"),
                           ("duplicate_rows_removed", "exact duplicates"), ("business_rule_quarantined", "eligibility quarantine")):
            count = int((fact_quality or {}).get(key, 0) or 0)
            if count:
                impact = None
                reconciliation = (fact_quality or {}).get("metric_reconciliation") or {}
                if key == "business_rule_quarantined":
                    impact_data = reconciliation.get("business_rule_total") or {}
                    impact = impact_data.get("excluded_value")
                exclusions[label] = ExclusionImpact(count, metric_impact=impact, reason="Rows were excluded and counted in the run audit.")
        tolerance = max(1e-6, abs(float(fact_total or 0)) * 1e-9)
        mixed_currency_flag = bool((fact_quality or {}).get("mixed_currency_detected")) or (
            metric_column_profile is not None and str(metric_column_profile.unit or "") == "currency:MIXED"
        )
        metric_verification = verify_metric(MetricEvidence(
            metric_name=metric_name, value=None if mixed_currency_flag else total,
            unit=(
                "currency:MIXED"
                if mixed_currency_flag
                else ((metric_definition or {}).get("result_unit") if derived else (metric_column_profile.unit if metric_column_profile else None))
            ),
            expected_unit="currency" if derived else (metric_column_profile.unit if metric_column_profile else None),
            units_compatible=False if mixed_currency_flag else ((metric_definition or {}).get("units_compatible") if derived else True),
            formula=(metric_definition or {}).get("exact_expression") if derived else None,
            formula_is_derived=derived, formula_valid=True if derived else None,
            formula_assumptions=tuple((metric_definition or {}).get("assumptions", [])) if derived else (),
            join_used=bool(applied),
            join_cardinality=("many-to-one" if any(item.get("cardinality") == "many-to-one" for item in applied) else "1:1") if applied else None,
            join_fanout=bool(applied and joined_rows != fact_rows),
            expected_numeric=True, numeric_parse_rate=parse_rate,
            unexpected_null_rows=null_count,
            unexpected_null_rate=null_count / joined_rows if joined_rows else 0.0,
            exclusions=exclusions,
            expected_total=fact_total if reconcile_source else None,
            actual_total=total if reconcile_source else None,
            reconciliation_required=reconcile_source, reconciliation_tolerance=tolerance,
        )).to_dict()
        if not metric_verification["reportable"]:
            metric_name = None
            total = None
    if metric_name:
        kpis["total_revenue_or_amount"] = json_safe(total)
        from .business_definitions import lookup_column_mapping as _lookup_col_map
        _mapped_metric_info = _lookup_col_map(business_definitions, metric_name)
        _is_cryptic_unmapped = bool(metric_column_profile and getattr(metric_column_profile, "requires_data_dictionary", False))
        if _mapped_metric_info and _mapped_metric_info.get("label"):
            metric_label = f"Total {_mapped_metric_info['label']}" if agg_sql == "SUM" else f"Average {_mapped_metric_info['label']}"
        elif _is_cryptic_unmapped:
            metric_label = f"Unclassified Numeric ({metric_name}; Requires Data Dictionary)"
        else:
            metric_label = next((label for term, label in (
                ("revenue", "Total revenue"), ("gmv", "Gross merchandise value"),
                ("sales", "Total sales"), ("amount", "Total amount"),
                ("payment_value", "Total payment value"), ("price", "Total price"),
                ("freight_value", "Total freight"), ("profit", "Total profit"),
                ("cost", "Total cost"),
            ) if term in metric_name.casefold()), "Total " + metric_name.replace("_", " ").title())
        cards.append({"key": "metric_total", "label": metric_label, "display": _display_number(total, 2), "note": f"{agg_sql}({metric_name}) from the final joined rows"})
        if order_count:
            average = float(total) / order_count if total is not None else None
            kpis["average_order_value"] = average
            if average is not None:
                cards.append({"key": "average_per_order", "label": "Average per order", "display": _display_number(average, 2), "note": f"{metric_label} divided by {order_count:,} unique orders"})

    # Cards derived from the columns this dataset actually has (categories, measures, time span),
    # so non-sales data is not stuck with "Total revenue: Not available".
    try:
        cards.extend(build_dataset_kpi_cards(
            con, master_sql, table_columns,
            semantic_profile=metric_semantics.to_dict() if metric_semantics is not None else None,
            metric_verification=metric_verification,
            metric_definition=metric_definition,
        ))
    except Exception:  # KPI cards are advisory; they must never fail the analysis run
        logging.getLogger(__name__).warning("Dataset KPI cards could not be built.", exc_info=True)

    return ({
        "file": "final_analytics_dataset.csv",
        "row_count": row_count,
        "grain": f"Fact-table grain: {fact_name}",
        "kpi_cards": cards[:10],
        "metric_verification": metric_verification,
    }, kpis)


def analyze_joined_business_metrics(
    con: duckdb.DuckDBPyConnection,
    table: str,
    columns: list[dict[str, str]],
    *,
    preferred_metric: str | None = None,
    preferred_agg: str = "sum",
    domain: str = "unknown",
    mixed_currency: bool = False,
    fiscal_year_start_month: int = 1,
    business_definitions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate only metrics supported by fields in the final fact-grain join."""
    columns = [
        column for column in columns
        if not is_internal_column(str(column.get("name", "")))
    ]
    kpis: dict[str, Any] = {}
    findings: list[str] = []
    recommendations: list[str] = []
    warnings: list[str] = []
    chart_data: dict[str, Any] = {
        "monthly": [], "category": [], "category_profit": [],
        "profit_loss_distribution": [], "region": []
    }
    normalized = {
        str(column["name"]): re.sub(r"[^a-z0-9]", "", str(column["name"]).casefold())
        for column in columns
    }
    numeric = [column for column in columns if _numeric_type(str(column.get("type", "")))]
    categorical = [
        column for column in columns
        if str(column.get("type", "")).upper().startswith(("VARCHAR", "ENUM"))
    ]
    dates = [
        column for column in columns
        if any(token in str(column.get("type", "")).upper() for token in ("DATE", "TIMESTAMP"))
        or is_date_like_column(str(column.get("name", "")))
    ]

    def pick(items: list[dict[str, str]], priorities: tuple[str, ...], *, exclude: tuple[str, ...] = ()) -> dict[str, str] | None:
        for token in priorities:
            match = next((item for item in items if token in normalized[str(item["name"])]
                          and not any(block in normalized[str(item["name"])] for block in exclude)), None)
            if match:
                return match
        return None

    revenue = None
    if preferred_metric:
        pref_norm = re.sub(r"[^a-z0-9]", "", str(preferred_metric).casefold())
        revenue = next(
            (item for item in numeric if normalized.get(str(item["name"])) == pref_norm),
            None,
        )
    if revenue is None:
        revenue = pick(
            numeric,
            ("revenue", "gmv", "grosssales", "salesamount", "sales", "amount", "paymentvalue", "price", "total"),
            exclude=("profit", "cost", "cogs", "expense", "freight", "shipping", "tax", "vat", "fee", "discount"),
        )
    agg_fn = "AVG" if str(preferred_agg or "sum").casefold() == "mean" else "SUM"
    agg_verb = "averages" if agg_fn == "AVG" else "totals"
    profit = pick(numeric, ("netprofit", "grossprofit", "operatingprofit", "profit"))
    cost = pick(
        numeric,
        ("totalcost", "cogs", "cost", "expense"),
        exclude=(
            "costcenter", "freight", "shipping", "delivery", "tax", "vat",
            "fee", "fees", "discount", "duty", "tariff", "postage", "carriage", "handling",
        ),
    )
    defs_inner = (
        (business_definitions.get("definitions") if isinstance(business_definitions, dict) and isinstance(business_definitions.get("definitions"), dict) else business_definitions)
        or {}
    )
    fy_start = max(1, min(12, int(fiscal_year_start_month or defs_inner.get("fiscal_year_start_month") or 1)))
    accounting_basis = str(defs_inner.get("accounting_basis") or "auto").strip().casefold()
    explicit_primary_date = str(defs_inner.get("primary_date_column") or "").strip() or None
    order_date = None
    if explicit_primary_date:
        order_date = next((d for d in dates if str(d.get("name") or "").casefold() == explicit_primary_date.casefold()), None)
    if order_date is None:
        date_priorities = (
            ("settlementdate", "paymentdate", "cashdate", "returndate", "refunddate", "orderdate", "purchasedate", "transactiondate", "createdat", "date")
            if accounting_basis == "cash"
            else ("orderdate", "orderdatetime", "purchasedate", "purchasetimestamp", "invoicedate", "bookingdate", "transactiondate", "saledate", "createdat", "createddate", "date")
        )
        order_date = pick(dates, date_priorities)
    ship_date = pick(dates, ("shipdate", "shippedat", "shippingdate", "dispatchdate", "dispatchtime"))
    region = pick(categorical, ("region", "state", "province", "country", "market", "territory", "city"))
    category = pick(
        categorical,
        ("category", "segment", "department", "producttype", "class"),
        exclude=("productcategories", "categorylist", "categories"),
    )
    return_field = pick(columns, ("isreturned", "returned", "returnstatus", "returnflag", "return_date", "returndate", "isrefunded", "refunded", "refundstatus", "refunddate"))

    def query_one(label: str, sql: str) -> Any:
        try:
            return con.execute(sql).fetchone()
        except Exception as exc:
            warnings.append(f"{label} was skipped ({type(exc).__name__}: {exc})")
            return None

    metric_name = str(revenue["name"]) if revenue else None
    is_mixed_currency = bool(mixed_currency)
    if revenue and not is_mixed_currency:
        curr_cand = next(
            (
                str(col["name"])
                for col in columns
                if str(col["name"]) == "__agent_row_currency"
                or normalized.get(str(col["name"])) in {"currency", "currencycode", "ccy", "curr"}
            ),
            None,
        )
        if curr_cand:
            row_curr = query_one(
                "currency cardinality",
                f"SELECT COUNT(DISTINCT NULLIF(UPPER(TRIM(CAST({qi(curr_cand)} AS VARCHAR))), '')) FROM {qi(table)}",
            )
            if row_curr and int(row_curr[0] or 0) > 1:
                is_mixed_currency = True

    if revenue and is_mixed_currency and agg_fn != "COUNT":
        from .analyst_package.engine import label as _humanize_label
        kpis["joined_metric_total"] = None
        kpis["joined_metric_column"] = metric_name
        kpis["joined_metric_agg"] = str(preferred_agg or "sum").casefold()
        kpis["mixed_currency"] = True
        findings.append(
            f"{_humanize_label(metric_name)} contains multiple unconverted currencies; "
            "cross-currency totals are withheld pending verified FX normalization."
        )
        warnings.append(
            f"Cross-currency {metric_name} aggregations were withheld because multiple unconverted currencies are present."
        )
    elif revenue:
        metric = qi(metric_name)
        row = query_one(
            "revenue summary",
            f"SELECT {agg_fn}(CAST({metric} AS DOUBLE)), COUNT({metric}) FROM {qi(table)}",
        )
        if row:
            total = json_safe(row[0])
            kpis["joined_metric_total"] = total
            kpis["joined_metric_column"] = metric_name
            kpis["joined_metric_agg"] = str(preferred_agg or "sum").casefold()
            if total is not None:
                from .analyst_package.engine import label as _humanize_label
                findings.append(f"{_humanize_label(metric_name)} {agg_verb} {_display_number(total, 2)} across {int(row[1] or 0):,} non-null final-join rows.")

    if revenue and (profit or cost) and not is_mixed_currency:
        revenue_col = qi(str(revenue["name"]))
        if profit:
            numerator = f"SUM(CAST({qi(str(profit['name']))} AS DOUBLE))"
            numerator_name = str(profit["name"])
        else:
            numerator = f"SUM(CAST({revenue_col} AS DOUBLE)) - SUM(CAST({qi(str(cost['name']))} AS DOUBLE))"
            numerator_name = f"{revenue['name']} minus {cost['name']}"
        row = query_one(
            "profit margin",
            f"SELECT {numerator} / NULLIF(SUM(CAST({revenue_col} AS DOUBLE)), 0) FROM {qi(table)}",
        )
        if row and row[0] is not None and math.isfinite(float(row[0])):
            kpis["profit_margin_pct"] = float(row[0])
            findings.append(f"Profit margin is {float(row[0]):.1%}, calculated from {numerator_name} divided by {revenue['name']}.")
            if float(row[0]) < 0:
                recommendations.append("Review the revenue and profit/cost definitions: the observed aggregate margin is below zero.")

    if revenue and order_date and not is_mixed_currency:
        date_col = qi(str(order_date["name"]))
        revenue_col = qi(str(revenue["name"]))
        date_type = str(order_date.get("type", "")).upper()
        date_expr = (
            f"CAST({date_col} AS TIMESTAMP)"
            if any(token in date_type for token in ("DATE", "TIME", "TIMESTAMP"))
            else f"TRY_CAST({date_col} AS TIMESTAMP)"
        )
        status_col = next(
            (str(col["name"]) for col in columns if normalized.get(str(col["name"])) in {"orderstatus", "orderstate", "status"}),
            None,
        )
        ts_table_ref = qi(table)
        if status_col and is_order_eligibility_applicable([str(c["name"]) for c in columns], domain):
            ts_view = "_eligible_timeseries_source"
            st_q = qi(status_col)
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {qi(ts_view)} AS SELECT * FROM {qi(table)} "
                f"WHERE COALESCE(NULLIF(UPPER(TRIM(CAST({st_q} AS VARCHAR))), ''), 'UNKNOWN') NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE')"
            )
            ts_table_ref = qi(ts_view)
        fy_expr = (
            f"EXTRACT(YEAR FROM {date_expr})::INTEGER"
            if fy_start == 1
            else (
                f"(CASE WHEN EXTRACT(MONTH FROM {date_expr})::INTEGER >= {fy_start} "
                f"THEN EXTRACT(YEAR FROM {date_expr})::INTEGER "
                f"ELSE EXTRACT(YEAR FROM {date_expr})::INTEGER - 1 END)"
            )
        )
        try:
            years = con.execute(
                f"SELECT {fy_expr} AS year, "
                f"{agg_fn}(CAST({revenue_col} AS DOUBLE)) AS metric_total FROM {ts_table_ref} "
                f"WHERE {date_expr} IS NOT NULL AND {revenue_col} IS NOT NULL "
                "GROUP BY 1 ORDER BY 1 DESC LIMIT 2"
            ).fetchall()
        except Exception as exc:
            years = []
            warnings.append(f"Skipped year-over-year comparison: {exc}")
        if years:
            if len(years) >= 2 and years[1][1] not in (None, 0):
                latest_year, latest_total = int(years[0][0]), float(years[0][1])
                prior_year, prior_total = int(years[1][0]), float(years[1][1])
                from .yoy import fiscal_year_label as _fy_lbl_fn
                latest_fy_lbl = _fy_lbl_fn(latest_year, None, fy_start, short=True) if fy_start != 1 else str(latest_year)
                prior_fy_lbl = _fy_lbl_fn(prior_year, None, fy_start, short=True) if fy_start != 1 else str(prior_year)
                lfl = None
                if latest_year - prior_year == 1:
                    # Like-for-like: never compare a full year with a partial one (Jan-Nov vs Jan-Nov or Apr-Sep vs Apr-Sep).
                    lfl = like_for_like_from_duckdb(
                        con, ts_table_ref, date_expr, f"CAST({revenue_col} AS DOUBLE)",
                        fiscal_year_start_month=fy_start,
                    )
                    growth = lfl["growth"] if lfl and lfl.get("status") == "ok" else latest_total / prior_total - 1
                else:
                    growth = None
                    warnings.append(
                        f"YoY growth was not calculated: latest available {'fiscal' if fy_start != 1 else 'calendar'} years "
                        f"({latest_fy_lbl} and {prior_fy_lbl}) are not consecutive."
                    )
                if growth is not None and math.isfinite(growth):
                    kpis["yoy_growth_pct"] = growth
                    kpis["yoy_latest_year"] = latest_year
                    kpis["yoy_prior_year"] = prior_year
                    kpis["yoy_latest_fy_label"] = latest_fy_lbl
                    kpis["yoy_prior_fy_label"] = prior_fy_lbl
                    kpis["fiscal_year_start_month"] = fy_start
                    from .analyst_package.engine import label as _humanize_label
                    from .business_definitions import lookup_column_mapping as _lookup_col_map2
                    _mapped_m2 = _lookup_col_map2(business_definitions, str(revenue['name']))
                    label = str(_mapped_m2["label"]) if (_mapped_m2 and _mapped_m2.get("label")) else _humanize_label(str(revenue['name']))
                    if lfl and lfl.get("status") == "ok" and lfl["basis"] == "like_for_like":
                        kpis["yoy_basis"], kpis["yoy_months"] = "like_for_like", lfl["months_label"]
                        why = f"{latest_fy_lbl} data ends {lfl['latest_data_ends']}" + (f"; the partial month {lfl['dropped_partial_month']} is excluded" if lfl.get("dropped_partial_month") else "")
                        prefix = "FY YTD like-for-like YoY" if fy_start != 1 else "YTD like-for-like YoY"
                        findings.append(f"{prefix}: {label} changed {growth:+.1%}, {lfl['months_label']} {prior_fy_lbl} vs {lfl['months_label']} {latest_fy_lbl} ({why}).")
                    else:
                        kpis["yoy_basis"] = "full_year"
                        prefix = "Full-Fiscal-Year YoY" if fy_start != 1 else "Full-Year YoY"
                        cal_desc = "fiscal years" if fy_start != 1 else "calendar years"
                        findings.append(f"{prefix}: {label} changed {growth:+.1%} from {prior_fy_lbl} to {latest_fy_lbl} (two complete {cal_desc}).")
                    if growth < 0:
                        recommendations.append(f"Investigate the {abs(growth):.1%} decline between {prior_fy_lbl} and {latest_fy_lbl}" + (" (like-for-like months)" if kpis.get("yoy_basis") == "like_for_like" else "") + "; compare the same product and region mix before changing targets.")

        try:
            values = con.execute(
                f"SELECT EXTRACT(MONTH FROM {date_expr})::INTEGER AS month, "
                f"COUNT(DISTINCT EXTRACT(YEAR FROM {date_expr}))::INTEGER AS year_count, "
                f"{agg_fn}(CAST({revenue_col} AS DOUBLE)) AS metric_total FROM {ts_table_ref} "
                f"WHERE {date_expr} IS NOT NULL AND {revenue_col} IS NOT NULL "
                "GROUP BY 1 ORDER BY 1"
            ).fetchall()
        except Exception as exc:
            values = []
            warnings.append(f"Skipped monthly seasonality: {exc}")
        if values:
            import calendar as _calendar

            normalized_values = [
                (
                    int(m),
                    int(yc or 1),
                    float(v or 0),
                    float(v or 0) / max(1, int(yc or 1)),
                )
                for m, yc, v in values
            ]
            max_years = max(item[1] for item in normalized_values)
            chart_data["seasonality"] = [
                {
                    "month": m,
                    "month_name": _calendar.month_name[m] if 1 <= m <= 12 else f"Month {m}",
                    "years_observed": yc,
                    "value": json_safe(avg_v if max_years > 1 else tot_v),
                    "total_value": json_safe(tot_v),
                }
                for m, yc, tot_v, avg_v in normalized_values
            ]
            peak_m, peak_yc, peak_tot, peak_avg = max(
                normalized_values,
                key=lambda item: item[3] if max_years > 1 else item[2],
            )
            peak_name = _calendar.month_name[peak_m] if 1 <= peak_m <= 12 else f"Month {peak_m}"
            kpis["seasonality_peak_month"] = int(peak_m)
            if max_years > 1:
                findings.append(
                    f"Across multi-year calendar months normalized by years observed, {peak_name} averages the highest monthly total at {_display_number(peak_avg, 2)}/year ({_display_number(peak_tot, 2)} cumulative across {peak_yc} observed year(s))."
                )
            else:
                findings.append(
                    f"The strongest month-of-year total is {peak_name} at {_display_number(peak_tot, 2)} across the observed period."
                )

        try:
            series = con.execute(
                f"SELECT strftime(date_trunc('month', {date_expr}), '%Y-%m') AS period, "
                f"{agg_fn}(CAST({revenue_col} AS DOUBLE)) AS metric_total FROM {qi(table)} "
                f"WHERE {date_expr} IS NOT NULL AND {revenue_col} IS NOT NULL "
                "GROUP BY 1 ORDER BY 1 DESC LIMIT 120"
            ).fetchall()
        except Exception as exc:
            series = []
            warnings.append(f"Skipped monthly time series: {exc}")
        if series:
            latest_observation = con.execute(
                f"SELECT MAX({date_expr}) FROM {qi(table)} "
                f"WHERE {date_expr} IS NOT NULL"
            ).fetchone()[0]
            excluded_partial_period = None
            if latest_observation is not None:
                latest_stamp = pd.Timestamp(latest_observation)
                latest_period = latest_stamp.strftime("%Y-%m")
                if latest_stamp.date() < latest_stamp.to_period("M").end_time.date():
                    excluded_partial_period = latest_period
                    series = [item for item in series if str(item[0]) != latest_period]
            chart_data["monthly"] = [{"period": str(period), "value": json_safe(value)} for period, value in reversed(series)]
            if excluded_partial_period:
                chart_data["excluded_partial_period"] = excluded_partial_period

    if ship_date and order_date:
        row = query_one(
            "shipping lag",
            f"SELECT AVG(date_diff('second', TRY_CAST({qi(str(order_date['name']))} AS TIMESTAMP), "
            f"TRY_CAST({qi(str(ship_date['name']))} AS TIMESTAMP)) / 86400.0), "
            f"COUNT(*) FILTER (WHERE TRY_CAST({qi(str(order_date['name']))} AS TIMESTAMP) IS NOT NULL "
            f"AND TRY_CAST({qi(str(ship_date['name']))} AS TIMESTAMP) IS NOT NULL), "
            f"COUNT(*) FILTER (WHERE TRY_CAST({qi(str(order_date['name']))} AS TIMESTAMP) IS NOT NULL "
            f"AND TRY_CAST({qi(str(ship_date['name']))} AS TIMESTAMP) IS NOT NULL "
            f"AND TRY_CAST({qi(str(ship_date['name']))} AS TIMESTAMP) < "
            f"TRY_CAST({qi(str(order_date['name']))} AS TIMESTAMP)) FROM {qi(table)}",
        )
        if row and row[0] is not None and math.isfinite(float(row[0])):
            kpis["shipping_lag_days"] = float(row[0])
            findings.append(f"Average order-to-ship lag is {float(row[0]):,.2f} days across {int(row[1] or 0):,} rows with both dates.")
            if int(row[2] or 0):
                kpis["negative_shipping_lag_rows"] = int(row[2])
                warnings.append(
                    f"{int(row[2]):,} rows have a ship/dispatch timestamp earlier than the order timestamp."
                )
                recommendations.append(
                    "Check timezone, source-system, and timestamp parsing for rows where shipping precedes the order date."
                )

    if return_field:
        return_col = qi(str(return_field["name"]))
        return_type = str(return_field.get("type", "")).upper()
        if "TIMESTAMP" in return_type or return_type.startswith("DATE"):
            flag = f"CASE WHEN {return_col} IS NOT NULL THEN 1.0 ELSE 0.0 END"
            observed = f"COUNT(*)"
        elif _numeric_type(return_type) or return_type == "BOOLEAN":
            flag = f"CASE WHEN TRY_CAST({return_col} AS DOUBLE) > 0 OR {return_col} IS TRUE THEN 1.0 ELSE 0.0 END"
            observed = f"COUNT({return_col})"
        else:
            text_value = f"lower(trim(CAST({return_col} AS VARCHAR)))"
            flag = (
                f"CASE WHEN {text_value} IN ('true','t','1','yes','y','returned','refunded','return','refund') "
                f"OR ((contains({text_value}, 'returned') OR contains({text_value}, 'refunded') OR contains({text_value}, 'refund')) "
                f"AND NOT contains({text_value}, 'not ')) THEN 1.0 ELSE 0.0 END"
            )
            observed = f"COUNT({return_col})"
        row = query_one(
            "return rate",
            f"SELECT SUM({flag}) / NULLIF({observed}, 0), {observed} FROM {qi(table)} "
            f"WHERE {return_col} IS NOT NULL" if observed != "COUNT(*)" else
            f"SELECT SUM({flag}) / NULLIF({observed}, 0), {observed} FROM {qi(table)}",
        )
        if row and row[0] is not None and math.isfinite(float(row[0])):
            kpis["return_rate_pct"] = float(row[0])
            findings.append(f"Observed return/refund rate is {float(row[0]):.1%} based on {int(row[1] or 0):,} records in {return_field['name']}.")
            if float(row[0]) > 0:
                recommendations.append("Review return/refund reasons and compare the observed return rate across product and customer segments before changing policy.")

    if region and revenue and not is_mixed_currency:
        region_col, metric_col = qi(str(region["name"])), qi(str(revenue["name"]))
        rows = query_one(
            "regional variance",
            f"WITH region_totals AS (SELECT CAST({region_col} AS VARCHAR) AS region, "
            f"{agg_fn}(CAST({metric_col} AS DOUBLE)) AS metric_total, COUNT(*) AS row_count FROM {qi(table)} "
            f"WHERE {region_col} IS NOT NULL AND {metric_col} IS NOT NULL GROUP BY 1), "
            "eligible_regions AS (SELECT region, metric_total, row_count FROM region_totals "
            "WHERE row_count >= 30 OR ((SELECT SUM(row_count) FROM region_totals) < 60 AND row_count >= 2)) "
            "SELECT (MAX(metric_total) - MIN(metric_total)) / NULLIF(ABS(AVG(metric_total)), 0), "
            "COUNT(*), MAX_BY(region, metric_total), MAX(metric_total), MIN_BY(region, metric_total), MIN(metric_total) "
            "FROM eligible_regions",
        )
        if rows and int(rows[1] or 0) >= 2:
            if rows[0] is not None and math.isfinite(float(rows[0])):
                kpis["regional_variance_pct"] = float(rows[0])
            from .analyst_package.engine import label as _humanize_label
            findings.append(f"Regional {_humanize_label(str(revenue['name']))} ranges from {rows[4]} ({_display_number(rows[5], 2)}) to {rows[2]} ({_display_number(rows[3], 2)}); relative max-to-min spread is {_display_number(rows[0] * 100, 1) if rows[0] is not None else 'not defined'}% of the mean regional {'average' if agg_fn == 'AVG' else 'total'}.")
            region_rows = con.execute(
                f"WITH region_totals AS (SELECT CAST({region_col} AS VARCHAR) AS region, "
                f"{agg_fn}(CAST({metric_col} AS DOUBLE)) AS metric_total, COUNT(*) AS row_count "
                f"FROM {qi(table)} WHERE {region_col} IS NOT NULL AND {metric_col} IS NOT NULL GROUP BY 1) "
                "SELECT region, metric_total FROM region_totals "
                "WHERE row_count >= 30 OR ((SELECT SUM(row_count) FROM region_totals) < 60 AND row_count >= 2) "
                "ORDER BY metric_total DESC LIMIT 12"
            ).fetchall()
            chart_data["region"] = [{"label": str(label), "value": json_safe(value)} for label, value in region_rows]

    if category and revenue and not is_mixed_currency:
        category_col, metric_col = qi(str(category["name"])), qi(str(revenue["name"]))
        revenue_class = next((str(column["name"]) for column in columns if str(column["name"]) == "__agent_revenue_class"), None)
        product_dimension = any(token in _column_tokens(str(category["name"])) for token in ("product", "sku", "stockcode", "itemcode"))
        merchandise_filter = f" AND {qi(revenue_class)} <> 'non_merchandise_charge'" if revenue_class and product_dimension else ""
        values = query_one(
            "category performance",
            f"SELECT COUNT(*) FROM (SELECT CAST({category_col} AS VARCHAR) AS label "
            f"FROM {qi(table)} WHERE {category_col} IS NOT NULL "
            f"AND LOWER(TRIM(CAST({category_col} AS VARCHAR))) NOT IN ('uncategorized', 'unknown'){merchandise_filter} "
            "GROUP BY 1) categories",
        )
        if values and int(values[0] or 0) > 1:
            category_rows = con.execute(
                f"SELECT CAST({category_col} AS VARCHAR) AS label, {agg_fn}(CAST({metric_col} AS DOUBLE)) AS metric_total "
                f"FROM {qi(table)} WHERE {category_col} IS NOT NULL AND {metric_col} IS NOT NULL{merchandise_filter} "
                "GROUP BY 1 ORDER BY 2 DESC LIMIT 12"
            ).fetchall()
            chart_data["category"] = [{"label": str(label), "value": json_safe(value)} for label, value in category_rows]
            if category_rows:
                label, value = category_rows[0]
                findings.append(f"Top {category['name']} by {revenue['name']} is {label} ({_display_number(value, 2)}).")

            profit_expression = None
            profit_label = None
            if profit:
                profit_expression = f"SUM(CAST({qi(str(profit['name']))} AS DOUBLE))"
                profit_label = str(profit["name"])
            elif cost:
                profit_expression = (
                    f"SUM(CAST({metric_col} AS DOUBLE)) - "
                    f"SUM(CAST({qi(str(cost['name']))} AS DOUBLE))"
                )
                profit_label = f"{revenue['name']} minus {cost['name']}"
            if profit_expression:
                profit_rows = con.execute(
                    f"SELECT CAST({category_col} AS VARCHAR) AS label, {profit_expression} AS metric_total "
                    f"FROM {qi(table)} WHERE {category_col} IS NOT NULL{merchandise_filter} "
                    f"AND {metric_col} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 12"
                ).fetchall()
                chart_data["category_profit"] = [
                    {"label": str(label), "value": json_safe(value)}
                    for label, value in profit_rows
                ]
                if profit_rows:
                    label, value = profit_rows[0]
                    findings.append(
                        f"Top {category['name']} by calculated profit ({profit_label}) is "
                        f"{label} ({_display_number(value, 2)})."
                    )
                row_profit_expression = (
                    f"CAST({qi(str(profit['name']))} AS DOUBLE)"
                    if profit else
                    f"CAST({metric_col} AS DOUBLE) - "
                    f"CAST({qi(str(cost['name']))} AS DOUBLE)"
                )
                profit_loss_rows = con.execute(
                    f"SELECT CAST({category_col} AS VARCHAR) AS label, "
                    f"SUM(CASE WHEN ({row_profit_expression}) > 0 THEN ({row_profit_expression}) ELSE 0 END) AS profit, "
                    f"SUM(CASE WHEN ({row_profit_expression}) < 0 THEN ({row_profit_expression}) ELSE 0 END) AS loss "
                    f"FROM {qi(table)} WHERE {category_col} IS NOT NULL{merchandise_filter} "
                    f"AND {metric_col} IS NOT NULL GROUP BY 1 "
                    f"ORDER BY SUM(ABS({row_profit_expression})) DESC LIMIT 12"
                ).fetchall()
                chart_data["profit_loss_distribution"] = [
                    {"label": str(label), "profit": json_safe(positive), "loss": json_safe(negative)}
                    for label, positive, negative in profit_loss_rows
                ]

    if not findings:
        if not numeric:
            findings.append(
                "Categorical dataset profile completed: descriptive group frequencies, completeness, and quality checks are summarized without fabricating numeric totals."
            )
        else:
            findings.append(
                f"Descriptive summary completed across {domain or 'general'} fields; non-commerce metrics and quality diagnostics are documented in the data dictionary and KPI summary."
            )
    metric_availability = {
        "profit": {
            "available": profit is not None,
            "reason": None if profit is not None else "No explicit profit column exists in the final joined dataset.",
        },
        "profit_margin_pct": {
            "available": revenue is not None and (profit is not None or cost is not None),
            "reason": None if revenue is not None and (profit is not None or cost is not None) else "Margin requires a revenue measure and an explicit profit or cost column.",
        },
    }
    return {
        "kpis": kpis,
        "metric_availability": metric_availability,
        "findings": findings,
        "recommendations": recommendations,
        "warnings": warnings,
        "chart_data": chart_data,
        "selected_fields": {
            "metric": metric_name,
            "profit": str(profit["name"]) if profit else None,
            "cost": str(cost["name"]) if cost else None,
            "order_date": str(order_date["name"]) if order_date else None,
            "ship_date": str(ship_date["name"]) if ship_date else None,
            "region": str(region["name"]) if region else None,
            "category": str(category["name"]) if category else None,
            "return_field": str(return_field["name"]) if return_field else None,
            "return_type": str(return_field.get("type", "")) if return_field else None,
        },
    }


def _domain_joined_dataset(domain_analysis: dict[str, Any]) -> dict[str, Any]:
    """Use the domain plugin's joined_dataset output, with domain-neutral fallback."""
    if "joined_dataset" in domain_analysis:
        return domain_analysis["joined_dataset"]
    kpis = domain_analysis.get("kpis", {})
    specs = [
        (("eligible_orders", "olist_eligible_orders"), "Eligible orders", "count", "Distinct orders excluding canceled/unavailable status"),
        (("net_merchandise_revenue", "olist_gross_merchandise_value"), "Net merchandise revenue", "amount", "Eligible item price; freight is reported separately"),
        (("average_order_value", "olist_average_order_value"), "Average order value", "amount", "Net merchandise revenue divided by eligible positive-value orders"),
        (("average_delivery_days", "olist_average_delivery_days"), "Average delivery time", "days", "Purchase to customer delivery"),
        (("delivery_sla_breach_rate", "olist_delivery_sla_breach_rate"), "Delivery SLA breach rate", "percent", "Delivered after the estimated calendar date"),
        (("unique_customers", "olist_unique_customers"), "Unique customers", "count", "Eligible customer identities in the final joined data"),
        (("repeat_customer_rate", "olist_repeat_customer_rate"), "Repeat customer rate", "percent", "Eligible customers with at least two orders"),
    ]
    cards = []
    for keys, label, kind, note in specs:
        key = next((k for k in keys if kpis.get(k) is not None), None)
        if key is None:
            continue
        value = kpis[key]
        if kind == "amount":
            display = f"{float(value):,.2f}"
        elif kind == "percent":
            display = f"{float(value):.2%}"
        elif kind == "days":
            display = f"{float(value):,.1f} days"
        else:
            display = _display_number(value, 0)
        cards.append({"key": keys[0], "label": label, "display": display, "note": note})
    eligible_val = kpis.get("eligible_orders", kpis.get("olist_eligible_orders")) or 0
    return {
        "file": str(domain_analysis.get("master_file") or "eligible_analytics_dataset.csv"),
        "row_count": int(eligible_val),
        "grain": "One row per eligible order",
        "kpi_cards": cards,
    }


def discover_inputs(input_dir: Path) -> list[Path]:
    from .business_definitions import is_business_definition_config_file

    if not input_dir.exists():
        raise ValueError(f"Input path does not exist: {input_dir}")
    if input_dir.is_file():
        if input_dir.suffix.lower() in SUPPORTED:
            return [input_dir]
        raise ValueError(f"Unsupported file format: {input_dir}")

    all_paths = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED
        and not any(
            part.startswith(".")
            for part in path.relative_to(input_dir).parts
        )
    )
    data_paths = [p for p in all_paths if not is_business_definition_config_file(p)]
    return data_paths or all_paths


def register_sources(
    con: Any,
    files: list[Path],
    staging: Path,
    allow_pickle: bool = False,
    *,
    return_metadata: bool = False,
) -> dict[str, str] | tuple[dict[str, str], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    sources = expand_sources(files, staging, allow_pickle=allow_pickle, include_metadata=True)
    registry: dict[str, str] = {}
    source_metadata: dict[str, dict[str, Any]] = {}
    used_names: set[str] = set()

    workbook_groups: dict[str, list[dict[str, Any]]] = {}
    workbook_cache_keys: dict[str, str] = {}
    workbook_cache_sheets: dict[str, list[dict[str, str]]] = {}
    partition_name = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_–/](?:19|20)\d{2}(?!\d)")

    def is_column_count_error(exc: Exception) -> bool:
        message = str(exc).casefold()
        return (
            any(token in message for token in (
                "null_padding", "column count", "number of columns", "expected number of columns",
                "expected columns", "found more columns", "found fewer columns", "different number of columns",
            ))
            or re.search(r"\bexpected\s+\d+\s+columns?\b", message) is not None
            or re.search(r"\bfound\s+\d+\s+columns?\b", message) is not None
        )

    def is_type_conversion_error(exc: Exception) -> bool:
        message = str(exc).casefold()
        return any(token in message for token in (
            "conversion error", "could not convert", "invalid input",
            "date/time", "timestamp", "try_cast", "cast",
        ))

    for proposed_name, source_path, reader_kind, provenance in sources:
        name = proposed_name
        suffix = 2
        while name.casefold() in used_names:
            name = f"{proposed_name}_{suffix}"
            suffix += 1
        used_names.add(name.casefold())

        raw_table = f"raw_{name}"
        types_option = ""
        if reader_kind in {"csv", "tsv", "txt"}:
            delimiter = chr(9) if reader_kind == "tsv" else detect_delimiter(Path(source_path)) if reader_kind in {"csv", "txt"} else ","
            delimiter_option = f", delim={ql(delimiter)}" if reader_kind in {"csv", "tsv", "txt"} else ""
            type_overrides = csv_identifier_type_overrides(source_path, delimiter)
            if type_overrides:
                types_sql = "{" + ", ".join(f"{ql(name)}: {ql(dtype)}" for name, dtype in type_overrides.items()) + "}"
                types_option = f", types={types_sql}"
            source_query = (
                "read_csv_auto("
                f"{ql(source_path)}, header=true{delimiter_option}, "
                f"sample_size=20480{types_option}, parallel=true, null_padding=false, "
                "quote='\"', escape='\"', ignore_errors=false)"
            )
        elif reader_kind == "json":
            source_query = f"read_json_auto({ql(source_path)})"
        elif reader_kind == "jsonl":
            source_query = (
                f"read_json_auto({ql(source_path)}, "
                "format='newline_delimited')"
            )
        elif reader_kind == "parquet":
            source_query = f"read_parquet({ql(source_path)})"
        else:
            raise ValueError(f"No DuckDB reader is configured for {reader_kind}.")

        create_source = (
            f"CREATE TABLE {qi(raw_table)} AS "
            "SELECT row_number() OVER () AS __agent_source_row__, * "
            f"FROM {source_query}"
        )
        try:
            con.execute(create_source)
        except Exception as first_error:
            if reader_kind not in {"csv", "tsv", "txt"}:
                raise
            if not is_column_count_error(first_error) and not is_type_conversion_error(first_error):
                raise ValueError(
                    f"Could not parse {Path(source_path).name} after CSV preflight: "
                    f"{type(first_error).__name__}: {first_error}"
                ) from first_error
            fallback_source = source_query
            if types_option:
                fallback_source = fallback_source.replace(types_option, "")
            fallback_source = fallback_source.replace("parallel=true", "parallel=false").replace("null_padding=false", "null_padding=true")
            if is_type_conversion_error(first_error):
                fallback_source = fallback_source.replace("ignore_errors=false)", "all_varchar=true, ignore_errors=false)")
            try:
                con.execute(create_source.replace(source_query, fallback_source))
            except Exception as padded_error:
                if "all_varchar=true" not in fallback_source and is_type_conversion_error(padded_error):
                    varchar_source = fallback_source.replace("ignore_errors=false)", "all_varchar=true, ignore_errors=false)")
                    con.execute(create_source.replace(source_query, varchar_source))
                else:
                    raise ValueError(
                        f"Could not preserve every row in {Path(source_path).name} after CSV preflight: "
                        f"{type(padded_error).__name__}: {padded_error}"
                    ) from padded_error
        registry[name] = raw_table
        metadata = dict(provenance or {})
        cache_key = metadata.pop("_excel_cache_sha256", None)
        metadata.update({"source_table_name": name})
        source_metadata[name] = metadata
        if metadata.get("source_kind") == "excel":
            workbook_path = str(metadata["source_file"])
            workbook_groups.setdefault(workbook_path, []).append({
                "name": name, "raw_table": raw_table, "metadata": metadata,
            })
            if cache_key and Path(workbook_path).suffix.casefold() in {".xlsx", ".xlsm"} and reader_kind == "csv":
                workbook_cache_keys[workbook_path] = str(cache_key)
                sheet_index = len(workbook_cache_sheets.setdefault(workbook_path, [])) + 1
                cache_file = workbook_cache_directory(str(cache_key)) / f"sheet_{sheet_index:04d}.parquet"
                temporary = temporary_parquet_path(cache_file)
                try:
                    con.execute(
                        f"COPY (SELECT * EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(raw_table)}) "
                        f"TO {ql(temporary)} (FORMAT PARQUET, COMPRESSION 'ZSTD')"
                    )
                    publish_cached_file(temporary, cache_file)
                    workbook_cache_sheets[workbook_path].append({
                        "sheet_name": str(metadata.get("sheet_name") or name),
                        "file": cache_file.name,
                    })
                except Exception as exc:
                    temporary.unlink(missing_ok=True)
                    logging.getLogger(__name__).debug(
                        "Could not persist parsed Excel cache for %s (%s)",
                        Path(workbook_path).name,
                        type(exc).__name__,
                    )

    if not registry:
        raise ValueError("No readable tabular data was found in the input files.")

    temporal_csv_groups: dict[str, list[dict[str, Any]]] = {}
    for name, raw_table in registry.items():
        metadata = source_metadata.get(name) or {}
        if str(metadata.get("source_kind", "")).casefold() not in {"csv", "tsv", "txt", "parquet"}:
            continue
        source_stem = Path(str(metadata.get("source_file") or name)).stem
        match = partition_name.search(source_stem)
        if not match:
            continue
        base_name = partition_name.sub("", source_stem, count=1)
        base_name = re.sub(r"[^a-z0-9]+", "", base_name.casefold())
        if not base_name:
            continue
        temporal_csv_groups.setdefault(base_name, []).append({
            "name": name,
            "raw_table": raw_table,
            "metadata": {**metadata, "sheet_name": source_stem},
        })

    partition_decisions: list[dict[str, Any]] = []
    for base_name, partitions in temporal_csv_groups.items():
        if len(partitions) < 2:
            continue
        decision = classify_excel_sheets(con, partitions)
        partition_decisions.append(decision)
        if decision["action"] != "union":
            continue
        proposed_name = safe_name(f"{base_name}_combined")
        combined_name = proposed_name
        suffix = 2
        while combined_name.casefold() in used_names:
            combined_name = f"{proposed_name}_{suffix}"
            suffix += 1
        used_names.add(combined_name.casefold())
        raw_table = f"raw_{combined_name}"
        union_queries = [
            f"SELECT {qi('__agent_source_row__')} + {offset} AS {qi('__agent_source_row__')}, "
            f"* EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(item['raw_table'])}"
            for item, offset in ((item, index * 10**12) for index, item in enumerate(partitions))
        ]
        con.execute(f"CREATE TABLE {qi(raw_table)} AS " + " UNION ALL BY NAME ".join(union_queries))
        for item in partitions:
            registry.pop(item["name"], None)
            source_metadata.pop(item["name"], None)
        registry[combined_name] = raw_table
        source_metadata[combined_name] = {
            "source_kind": "temporal_partition_union",
            "source_files": [Path(str(item["metadata"].get("source_file") or item["name"])).name for item in partitions],
            "classification": decision,
        }

    for workbook_path, cache_key in workbook_cache_keys.items():
        sheets = workbook_cache_sheets.get(workbook_path, [])
        if sheets and len(sheets) == len(workbook_groups.get(workbook_path, [])):
            try:
                write_workbook_cache_manifest(cache_key, sheets)
            except OSError as exc:
                logging.getLogger(__name__).debug(
                    "Could not publish parsed Excel cache manifest for %s (%s)",
                    Path(workbook_path).name,
                    type(exc).__name__,
                )

    sheet_decisions: list[dict[str, Any]] = []
    for workbook_path, sheets in workbook_groups.items():
        if len(sheets) < 2:
            continue
        decision = classify_excel_sheets(con, sheets)
        sheet_decisions.append(decision)
        if decision["action"] != "union":
            continue
        combined_name = safe_name(Path(workbook_path).stem)
        proposed_name = f"{combined_name}_combined"
        name = proposed_name
        suffix = 2
        while name.casefold() in used_names:
            name = f"{proposed_name}_{suffix}"
            suffix += 1
        used_names.add(name.casefold())
        raw_table = f"raw_{name}"
        union_queries = [
            f"SELECT {qi('__agent_source_row__')} + {offset} AS {qi('__agent_source_row__')}, "
            f"* EXCLUDE ({qi('__agent_source_row__')}), {ql(str(item['metadata'].get('sheet_name', item['name'])))} AS {qi('_source_sheet')} "
            f"FROM {qi(item['raw_table'])}"
            for item, offset in ((item, index * 10**12) for index, item in enumerate(sheets))
        ]
        con.execute(f"CREATE TABLE {qi(raw_table)} AS " + " UNION ALL BY NAME ".join(union_queries))
        for item in sheets:
            registry.pop(item["name"], None)
            source_metadata.pop(item["name"], None)
        registry[name] = raw_table
        source_metadata[name] = {
            "source_file": workbook_path,
            "source_kind": "excel_union",
            "sheets": [item["metadata"].get("sheet_name") for item in sheets],
            "classification": decision,
        }

    if return_metadata:
        return registry, source_metadata, sheet_decisions
    return registry


def _header_key_candidates(columns: list[dict[str, Any]]) -> list[str]:
    candidates = []
    for column in columns:
        name = str(column["name"])
        tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
        if tokens.intersection({"id", "key", "uuid", "guid", "reference", "ref", "transaction", "invoice", "record"}):
            candidates.append(name)
    return candidates


def classify_excel_sheets(con: Any, sheets: list[dict[str, Any]]) -> dict[str, Any]:
    """Union source partitions only when names, schema, and dates support one entity."""
    inspected: list[dict[str, Any]] = []
    blocked_signals = re.compile(r"(^|[^a-z])(actuals?|budget|returns?|refunds?|summary|totals?|pivot|dashboard|forecast)([^a-z]|$)", re.I)
    temporal_name = re.compile(r"(?:19|20)\d{2}\s*[-_–/]\s*(?:19|20)\d{2}")
    region_name = re.compile(r"(?:^|[^a-z])(region|territory|area|zone|division)(?:[^a-z]|$)", re.I)

    for item in sheets:
        table = item["raw_table"]
        described = con.execute(f"DESCRIBE {qi(table)}").fetchall()
        columns = [{"name": str(row[0]), "type": str(row[1])} for row in described if row[0] != "__agent_source_row__"]
        row_count = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0])
        timestamp_name = _event_date_column(columns)
        date_range = None
        if timestamp_name:
            date_ref = qi(timestamp_name)
            dtype = next((str(col["type"]).upper() for col in columns if col["name"] == timestamp_name), "")
            if any(token in dtype for token in ("DATE", "TIMESTAMP")):
                date_expr = f"TRY_CAST({date_ref} AS TIMESTAMP)"
            elif _numeric_type(dtype):
                date_expr = _excel_serial_date_sql(date_ref)
            else:
                date_expr, _, _ = _date_parse_plan(con, table, date_ref)
            date_stats = con.execute(
                f"SELECT MIN({date_expr}), MAX({date_expr}), COUNT({date_expr}) FROM {qi(table)}"
            ).fetchone()
            if date_stats and date_stats[2]:
                def as_utc_iso(value: Any) -> str:
                    parsed = pd.Timestamp(value)
                    return (parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")).isoformat()
                date_range = [as_utc_iso(date_stats[0]), as_utc_iso(date_stats[1])]
        summary_rows = 0
        label_columns = [column["name"] for column in columns if re.search(r"description|name|type|category|status|label", column["name"], re.I)][:6]
        for column in label_columns:
            summary_rows = max(summary_rows, int(con.execute(
                f"SELECT COUNT(*) FROM {qi(table)} WHERE regexp_matches(LOWER(TRIM(CAST({qi(column)} AS VARCHAR))), '^(grand\\s+)?(sub)?total$|^subtotal$')"
            ).fetchone()[0] or 0))
        key_candidates = []
        for key in _header_key_candidates(columns):
            stats = con.execute(
                f"SELECT COUNT(*), COUNT({qi(key)}), COUNT(DISTINCT CAST({qi(key)} AS VARCHAR)) FROM {qi(table)}"
            ).fetchone()
            if stats[0] and stats[1] == stats[0] == stats[2]:
                key_candidates.append(key)
        sheet_name = str(item["metadata"].get("sheet_name", item["name"]))
        inspected.append({
            **item, "sheet_name": sheet_name, "columns": columns,
            "schema_signature": [col["name"].casefold() for col in columns],
            "row_count": row_count, "date_range": date_range,
            "date_column": timestamp_name, "key_candidates": key_candidates,
            "summary_rows": summary_rows,
            "blocked_name": bool(blocked_signals.search(sheet_name)),
            "temporal_name": bool(temporal_name.search(sheet_name)),
            "regional_name": bool(region_name.search(sheet_name)),
        })

    if any(item["blocked_name"] or item["summary_rows"] for item in inspected):
        return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "separate", "reason": "A sheet name signals a distinct scenario/return/summary/pivot role or a sheet contains embedded total rows.", "sheets": [_sheet_decision_view(item) for item in inspected]}
    schema_overlap = min(
        len(set.intersection(*(set(item["schema_signature"]) for item in inspected)))
        / max(len(set(item["schema_signature"])) for item in inspected),
        1.0,
    )
    if schema_overlap < 0.90:
        return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "separate", "reason": f"Column schemas match only {schema_overlap:.1%}; at least 90% is required.", "schema_match": schema_overlap, "sheets": [_sheet_decision_view(item) for item in inspected]}
    shared_keys = set.intersection(*(set(item["key_candidates"]) for item in inspected)) if all(item["key_candidates"] for item in inspected) else set()
    overlap: dict[str, int] = {}
    for key in sorted(shared_keys):
        maximum = 0
        for left_index, left in enumerate(inspected):
            for right in inspected[left_index + 1:]:
                count = int(con.execute(
                    f"SELECT COUNT(*) FROM (SELECT CAST({qi(key)} AS VARCHAR) AS k FROM {qi(left['raw_table'])} INTERSECT SELECT CAST({qi(key)} AS VARCHAR) AS k FROM {qi(right['raw_table'])})"
                ).fetchone()[0] or 0)
                maximum = max(maximum, count)
        overlap[key] = maximum
    temporal = all(item["temporal_name"] and item["date_range"] and item["date_column"] for item in inspected)
    regional = all(item["regional_name"] for item in inspected)
    if not (temporal or regional):
        return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "separate", "reason": "Sheet names do not establish temporal or regional partitions.", "schema_match": schema_overlap, "key_overlap": overlap, "sheets": [_sheet_decision_view(item) for item in inspected]}
    if temporal:
        periods = [tuple(map(int, match.groups())) for item in inspected if (match := re.search(r"((?:19|20)\d{2})\s*[-_–/]\s*((?:19|20)\d{2})", item["sheet_name"]))]
        if len(periods) != len(inspected) or len({item["date_column"].casefold() for item in inspected}) != 1:
            return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "separate", "reason": "Temporal partition names or event date columns are inconsistent.", "schema_match": schema_overlap, "key_overlap": overlap, "sheets": [_sheet_decision_view(item) for item in inspected]}
        ordered_periods = sorted(periods)
        if any(ordered_periods[index][1] < ordered_periods[index][0] or ordered_periods[index][1] > ordered_periods[index + 1][0]
               for index in range(len(ordered_periods) - 1)):
            return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "separate", "reason": "Named temporal partitions are not ordered adjacent periods.", "schema_match": schema_overlap, "key_overlap": overlap, "sheets": [_sheet_decision_view(item) for item in inspected]}
    return {"source_file": sheets[0]["metadata"].get("source_file"), "action": "union", "partition_kind": "temporal" if temporal else "regional", "reason": f"Column schemas match {schema_overlap:.1%}; sheet names establish {('temporal' if temporal else 'regional')} partitions. Cross-sheet duplicate records will be reconciled after stacking.", "schema_match": schema_overlap, "key_overlap": overlap, "sheets": [_sheet_decision_view(item) for item in inspected]}


def _event_date_column(
    columns: list[dict[str, Any]],
    *,
    accounting_basis: str = "auto",
    primary_date_column: str | None = None,
) -> str | None:
    """Prefer explicit date column, accounting basis, then business-event timestamps over metadata timestamps."""
    if primary_date_column:
        matched = next((str(c["name"]) for c in columns if str(c["name"]).casefold() == str(primary_date_column).strip().casefold()), None)
        if matched:
            return matched
    candidates = []
    basis = str(accounting_basis or "auto").strip().casefold()
    for column in columns:
        name = str(column["name"])
        norm = re.sub(r"[^a-z0-9]", "", name.casefold())
        if not any(token in norm for token in ("date", "datetime", "timestamp", "time")):
            continue
        if basis == "cash" and any(token in norm for token in ("settlement", "settled", "payment", "paid", "cash", "return", "refund", "clearing")):
            priority = -1
        elif basis == "accrual" and any(token in norm for token in ("order", "invoice", "booking", "booked", "purchase", "accrual", "sale")):
            priority = -1
        elif any(token in norm for token in ("updated", "modified", "loaded", "created", "ingested")):
            priority = 3
        elif any(token in norm for token in ("order", "invoice", "purchase", "transaction", "event", "sale", "occurred")):
            priority = 0
        else:
            priority = 2
        candidates.append((priority, name.casefold(), name))
    return min(candidates, default=(0, "", None))[2]


def _excel_serial_date_sql(value_sql: str) -> str:
    numeric = f"TRY_CAST({value_sql} AS DOUBLE)"
    return (
        f"CASE WHEN {numeric} BETWEEN 1 AND 2958465 "
        f"THEN TIMESTAMP '1899-12-30' + ({numeric} * INTERVAL 1 DAY) "
        f"WHEN {numeric} BETWEEN 1e8 AND 1e10 THEN CAST(to_timestamp({numeric}) AS TIMESTAMP) "
        f"WHEN {numeric} BETWEEN 1e11 AND 1e13 THEN CAST(to_timestamp({numeric} / 1000.0) AS TIMESTAMP) "
        f"WHEN {numeric} BETWEEN 1e14 AND 1e16 THEN CAST(to_timestamp({numeric} / 1000000.0) AS TIMESTAMP) "
        "ELSE NULL END"
    )


def _sheet_decision_view(item: dict[str, Any]) -> dict[str, Any]:
    return {"name": item["sheet_name"], "rows": item["row_count"], "columns": [column["name"] for column in item["columns"]], "date_column": item["date_column"], "date_range": item["date_range"], "key_candidates": item["key_candidates"], "summary_rows": item["summary_rows"]}

def columns_for(con: Any, table: str) -> list[dict[str, str]]:
    rows = con.execute(f"DESCRIBE {qi(table)}").fetchall()
    result = []
    for row in rows:
        if row[0] == "__agent_source_row__":
            continue
        raw_name = str(row[0])
        # Use original name directly - DuckDB supports quoted identifiers with spaces
        result.append({"name": raw_name, "type": str(row[1]), "safe_name": raw_name})
    return result


def _numeric_type(dtype: str) -> bool:
    return any(
        token in dtype.upper()
        for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")
    )


def _correlation_identifier_column(name: str) -> bool:
    words = _semantic_words(name)
    return bool(words & {"id", "key", "invoice", "invoiceno", "invoice_number", "customer", "account", "port", "protocol", "status"})


_SENTINEL_NULL_LITERALS = (
    "'n/a'", "'(n/a)'", "'n.a.'", "'null'", "'none'", "'nil'",
    "'nan'", "'#n/a'", "'#value!'", "'#ref!'", "'#div/0!'",
    "'-'", "'--'", "'---'", "'?'", "'tbd'", "'not available'", "'missing'",
)


def _clean_sentinel_text_sql(source_col: str, *, include_symbolic: bool = True) -> str:
    """Normalize blank and sentinel null strings (N/A, (N/A), --, ?, null) to SQL NULL."""
    trimmed = f"NULLIF(TRIM(CAST({source_col} AS VARCHAR)), '')"
    if not include_symbolic:
        return trimmed
    literals = ", ".join(_SENTINEL_NULL_LITERALS)
    return f"list_transform([{trimmed}], _t -> CASE WHEN LOWER(_t) IN ({literals}) THEN NULL ELSE _t END)[1]"


_STRICT_NUMERIC_TEXT_REGEX = (
    r"(?i)^\(?\s*[+-]?\s*(?:R\$|US\$|CA\$|AU\$|[$€£¥₹]|USD|EUR|GBP|BRL|CAD|AUD|INR|JPY|CHF|CNY|MXN|SEK|NZD|ZAR|SGD|AED)?\s*"
    r"\(?\s*[+-]?\s*(?:[0-9]{1,3}(?:[.,\s][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?"
    r"(?:[eE][+-]?[0-9]+)?\s*\)?(?:\s*(?:%|USD|EUR|GBP|BRL|CAD|AUD|INR|JPY|CHF|CNY|MXN|SEK|NZD|ZAR|SGD|AED|[$€£¥₹]))?$"
)


def _numeric_text_candidate(name: str) -> bool:
    if key_like(name) or classify_column_role(name) in {"free_text", "geographic_identifier", "lifecycle_status", "internal_metadata"}:
        return False
    words = _semantic_words(name)
    measure_tokens = (
        "revenue", "sales", "gmv", "amount", "price", "cost", "profit",
        "value", "freight", "fee", "tax", "discount", "quantity", "qty",
        "count", "weight", "distance", "duration", "age", "salary", "income",
        "comp", "compensation", "pay", "wage", "margin", "rate", "percent",
        "pct", "ratio", "score", "balance", "total", "installment", "units",
        "volume", "mrr", "arr", "seats", "headcount", "tenure", "usage",
        "budget", "spend", "quota", "temp", "temperature", "humidity",
        "pressure", "bpm", "bmi", "glucose", "cholesterol", "hours", "days",
        "latitude", "longitude", "lat", "lon", "lng",
    )
    return any(token in words for token in measure_tokens)


def _numeric_text_content_ratio(con: duckdb.DuckDBPyConnection, table: str, col: str) -> tuple[int, float, bool]:
    """Return (nonempty_non_sentinel_count, strict_numeric_ratio, has_leading_zero_codes)."""
    ref = qi(col)
    text = _clean_sentinel_text_sql(ref, include_symbolic=True)
    nonempty, matched, leading_zero = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {text} IS NOT NULL), "
        f"COUNT(*) FILTER (WHERE {text} IS NOT NULL AND regexp_matches({text}, {ql(_STRICT_NUMERIC_TEXT_REGEX)})), "
        f"COUNT(*) FILTER (WHERE {text} IS NOT NULL AND regexp_matches({text}, '^0[0-9]{{2,}}$')) "
        f"FROM {qi(table)}"
    ).fetchone()
    nonempty_i, matched_i, lz_i = int(nonempty or 0), int(matched or 0), int(leading_zero or 0)
    has_leading_zero_codes = bool(nonempty_i and lz_i / nonempty_i > 0.05)
    return nonempty_i, (matched_i / nonempty_i if nonempty_i else 0.0), has_leading_zero_codes


def _extract_raw_currency_hint(con: duckdb.DuckDBPyConnection, table: str, col: str) -> dict[str, Any] | None:
    """Capture explicit currency symbol/ISO markers from raw text before symbol stripping."""
    ref = qi(col)
    specs = [
        ("BRL", "R$", f"contains(CAST({ref} AS VARCHAR), 'R$') OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])BRL([^A-Z]|$)')"),
        ("EUR", "€", f"contains(CAST({ref} AS VARCHAR), '€') OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])EUR([^A-Z]|$)')"),
        ("GBP", "£", f"contains(CAST({ref} AS VARCHAR), '£') OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])GBP([^A-Z]|$)')"),
        ("INR", "₹", f"contains(CAST({ref} AS VARCHAR), '₹') OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])INR([^A-Z]|$)')"),
        ("JPY", "¥", f"contains(CAST({ref} AS VARCHAR), '¥') OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])JPY([^A-Z]|$)')"),
        ("USD", "$", f"(contains(CAST({ref} AS VARCHAR), '$') AND NOT contains(CAST({ref} AS VARCHAR), 'R$')) OR regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])USD([^A-Z]|$)')"),
        ("CHF", "CHF", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])CHF([^A-Z]|$)')"),
        ("CAD", "C$", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])CAD([^A-Z]|$)')"),
        ("AUD", "A$", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])AUD([^A-Z]|$)')"),
        ("SGD", "S$", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])SGD([^A-Z]|$)')"),
        ("MXN", "MX$", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])MXN([^A-Z]|$)')"),
        ("ZAR", "R", f"regexp_matches(UPPER(CAST({ref} AS VARCHAR)), '(^|[^A-Z])ZAR([^A-Z]|$)')"),
    ]
    expr = ", ".join(f"COUNT(*) FILTER (WHERE {cond})" for _, _, cond in specs)
    row = con.execute(f"SELECT {expr} FROM {qi(table)}").fetchone()
    present = sorted(
        [(int(row[i] or 0), code, sym) for i, (code, sym, _) in enumerate(specs) if int(row[i] or 0) > 0],
        key=lambda item: item[0],
        reverse=True,
    )
    if not present:
        return None
    if len(present) == 1:
        cnt, code, sym = present[0]
        return {"code": code, "symbol": sym, "count": str(cnt)}
    return {
        "code": "MIXED",
        "symbol": "MIXED",
        "mixed": True,
        "currencies": [code for _, code, _ in present],
        "counts": {code: int(cnt) for cnt, code, _ in present},
        "count": str(sum(cnt for cnt, _, _ in present)),
    }


def _inline_currency_case_sql(source_col: str) -> str:
    """Return a SQL CASE expression extracting ISO currency code from inline numeric text."""
    return (
        "CASE "
        f"WHEN contains(CAST({source_col} AS VARCHAR), 'R$') OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])BRL([^A-Z]|$)') THEN 'BRL' "
        f"WHEN contains(CAST({source_col} AS VARCHAR), '€') OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])EUR([^A-Z]|$)') THEN 'EUR' "
        f"WHEN contains(CAST({source_col} AS VARCHAR), '£') OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])GBP([^A-Z]|$)') THEN 'GBP' "
        f"WHEN contains(CAST({source_col} AS VARCHAR), '₹') OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])INR([^A-Z]|$)') THEN 'INR' "
        f"WHEN contains(CAST({source_col} AS VARCHAR), '¥') OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])JPY([^A-Z]|$)') THEN 'JPY' "
        f"WHEN (contains(CAST({source_col} AS VARCHAR), '$') AND NOT contains(CAST({source_col} AS VARCHAR), 'R$')) OR regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])USD([^A-Z]|$)') THEN 'USD' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])CHF([^A-Z]|$)') THEN 'CHF' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])CAD([^A-Z]|$)') THEN 'CAD' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])AUD([^A-Z]|$)') THEN 'AUD' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])SGD([^A-Z]|$)') THEN 'SGD' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])MXN([^A-Z]|$)') THEN 'MXN' "
        f"WHEN regexp_matches(UPPER(CAST({source_col} AS VARCHAR)), '(^|[^A-Z])ZAR([^A-Z]|$)') THEN 'ZAR' "
        "ELSE NULL END"
    )


def _date_content_candidate(con: duckdb.DuckDBPyConnection, table: str, col: str) -> bool:
    """Detect whether an arbitrarily-named VARCHAR column predominantly holds calendar dates."""
    if key_like(col) or classify_column_role(col) in {"free_text", "geographic_identifier", "geolocation_coordinate", "lifecycle_status", "internal_metadata", "metric"}:
        return False
    ref = qi(col)
    text = _clean_sentinel_text_sql(ref, include_symbolic=True)
    # Require explicit date punctuation (-, /, .) or alphabetic month tokens + length >= 6 so plain numbers/years aren't mistaken.
    nonempty, date_shaped = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {text} IS NOT NULL), "
        f"COUNT(*) FILTER (WHERE {text} IS NOT NULL AND length({text}) >= 6 AND ("
        f"regexp_matches({text}, '^[0-9]{{4}}[-/][0-9]{{1,2}}[-/][0-9]{{1,2}}') OR "
        f"regexp_matches({text}, '^[0-9]{{1,2}}[-/.][0-9]{{1,2}}[-/.][0-9]{{2,4}}') OR "
        f"regexp_matches({text}, '(?i)\\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\b.*[0-9]{{4}}'))) "
        f"FROM (SELECT {ref} FROM {qi(table)} WHERE {ref} IS NOT NULL LIMIT 500) s"
    ).fetchone()
    nonempty_i, date_i = int(nonempty or 0), int(date_shaped or 0)
    return bool(nonempty_i >= 2 and (date_i / nonempty_i) >= 0.80)


def _semantic_words(name: str) -> set[str]:
    """Split column names on separators and camel-case boundaries."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return set(re.findall(r"[a-z0-9]+", spaced.casefold()))


def _digit_content_ratio(con: duckdb.DuckDBPyConnection, table: str, col: str) -> float:
    """Fraction of non-null values in `col` that contain at least one digit.

    Pure alphabetic categorical columns (Country, City, Category, Description) have
    essentially zero digit content. Attempting currency/numeric parsing on them is
    meaningless and only produces bogus validity issues, so callers use this to gate
    numeric parsing. A column is treated as numeric text only when >= 20% of its
    non-null values contain a digit.
    """
    ref = '"' + col.replace('"', '""') + '"'
    nonempty, with_digit = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE NULLIF(TRIM(CAST({ref} AS VARCHAR)), '') IS NOT NULL), "
        f"COUNT(*) FILTER (WHERE NULLIF(TRIM(CAST({ref} AS VARCHAR)), '') IS NOT NULL "
        f"AND regexp_matches(CAST({ref} AS VARCHAR), '[0-9]')) "
        f"FROM {qi(table)}"
    ).fetchone()
    nonempty, with_digit = int(nonempty or 0), int(with_digit or 0)
    return with_digit / nonempty if nonempty else 0.0


def _numeric_text_expression(source_col: str) -> str:
    """Parse common currency/number strings without changing identifier columns."""
    sentinel_clean = _clean_sentinel_text_sql(source_col, include_symbolic=True)
    cleaned_expr = (
        "regexp_replace(regexp_replace(regexp_replace(_s, "
        "'[^0-9eE+.,()-]', '', 'g'), '(^|[^0-9])[eE]+', '\\1', 'g'), "
        "'[eE]+([^0-9+-]|$)', '\\1', 'g')"
    )
    normalized_expr = (
        "CASE "
        "WHEN contains(_u, ',') AND contains(_u, '.') "
        "AND strpos(_u, ',') > strpos(_u, '.') "
        "THEN replace(replace(_u, '.', ''), ',', '.') "
        "WHEN contains(_u, ',') AND contains(_u, '.') "
        "THEN replace(_u, ',', '') "
        "WHEN regexp_matches(_u, '^[+-]?[0-9]{1,3}(\\.[0-9]{3}){2,}$') "
        "THEN replace(_u, '.', '') "
        "WHEN contains(_u, ',') AND regexp_matches(_u, ',[0-9]{1,2}$') "
        "THEN replace(_u, ',', '.') "
        "ELSE replace(_u, ',', '') END"
    )
    inner_u = (
        f"list_transform([replace(replace(_c, '(', ''), ')', '')], _u -> "
        f"list_transform([TRY_CAST(({normalized_expr}) AS DOUBLE)], _p -> "
        f"CASE WHEN left(_c, 1) = '(' AND right(_c, 1) = ')' THEN -abs(_p) ELSE _p END)[1])[1]"
    )
    inner_c = f"list_transform([{cleaned_expr}], _c -> {inner_u})[1]"
    return (
        f"list_transform([{sentinel_clean}], _s -> "
        f"CASE WHEN _s IS NOT NULL AND regexp_matches(_s, {ql(_STRICT_NUMERIC_TEXT_REGEX)}) "
        f"THEN {inner_c} ELSE NULL END)[1]"
    )


_ID_SUFFIXES = ("id", "key", "number", "num", "no", "code")


def integerize_identifier_columns(con: duckdb.DuckDBPyConnection, table: str, columns: list[dict[str, Any]]) -> list[str]:
    """Store whole-number identifier and sequential columns as BIGINT cleanly.

    Preserves postal/zip/phone/hash/account codes as VARCHAR so leading zeros are never stripped,
    while casting sequential/count IDs (e.g., ``order_item_id``, ``payment_sequential``) and
    whole-number float IDs to ``BIGINT``.
    """
    changed: list[str] = []
    preserved_code_tokens = {
        "zip", "postal", "postcode", "pincode", "phone", "mobile", "tel", "fax",
        "ssn", "ein", "iban", "upc", "sku", "hash", "uuid", "guid", "account", "invoice",
    }
    for column in columns:
        name, dtype = str(column["name"]), str(column["type"]).upper()
        if name.startswith("__agent_"):
            continue
        normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
        words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
        if words & preserved_code_tokens or any(tok in normalized for tok in ("zip", "postal", "postcode", "pincode", "phone", "hash", "uuid", "guid")):
            continue

        is_float_id = (
            (dtype in {"DOUBLE", "FLOAT", "REAL"} or dtype.startswith("DECIMAL"))
            and normalized.endswith(_ID_SUFFIXES)
        )
        is_varchar_seq = (
            dtype.startswith("VARCHAR")
            and (
                normalized.endswith(("itemid", "sequential", "seq"))
                or bool(words & {"sequential", "seq", "installments"})
                or normalized == "count"
                or normalized.endswith("count")
            )
            and not any(tok in normalized for tok in ("customer", "order", "product", "seller", "review"))
            or (dtype.startswith("VARCHAR") and normalized.endswith("itemid"))
        )
        if not (is_float_id or is_varchar_seq):
            continue

        ref = qi(name)
        if is_float_id:
            non_null, fractional = con.execute(
                f"SELECT COUNT({ref}), COUNT(*) FILTER (WHERE {ref} IS NOT NULL AND (NOT isfinite({ref}::DOUBLE) "
                f"OR {ref}::DOUBLE <> floor({ref}::DOUBLE) OR abs({ref}::DOUBLE) > 9e15)) FROM {qi(table)}"
            ).fetchone()
            if non_null and not fractional:
                con.execute(f"ALTER TABLE {qi(table)} ALTER COLUMN {ref} SET DATA TYPE BIGINT")
                changed.append(name)
        elif is_varchar_seq:
            non_null, invalid_or_lz = con.execute(
                f"SELECT COUNT(*) FILTER (WHERE NULLIF(TRIM(CAST({ref} AS VARCHAR)), '') IS NOT NULL), "
                f"COUNT(*) FILTER (WHERE NULLIF(TRIM(CAST({ref} AS VARCHAR)), '') IS NOT NULL AND ("
                f"TRY_CAST(TRIM(CAST({ref} AS VARCHAR)) AS BIGINT) IS NULL "
                f"OR (LEFT(TRIM(CAST({ref} AS VARCHAR)), 1) = '0' AND LENGTH(TRIM(CAST({ref} AS VARCHAR))) > 1 AND TRIM(CAST({ref} AS VARCHAR)) <> '0')"
                f")) FROM {qi(table)}"
            ).fetchone()
            if non_null and not invalid_or_lz:
                con.execute(
                    f"ALTER TABLE {qi(table)} ALTER COLUMN {ref} SET DATA TYPE BIGINT USING TRY_CAST(NULLIF(TRIM(CAST({ref} AS VARCHAR)), '') AS BIGINT)"
                )
                changed.append(name)
    return changed


def impute_missing_values(
    con: Any,
    table: str,
    columns: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Fill eligible measure/category nulls in the cleaned copy and record the exact rule."""
    checks: list[dict[str, Any]] = []
    row_count = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0])
    if not row_count:
        return checks

    sensitive_tokens = (
        "name", "email", "phone", "address", "ssn", "passport", "token",
        "password", "birth", "dob", "comment", "message", "description",
        "freeform", "notes", "reviewtext", "title", "remark",
    )
    financial_tokens = (
        "amount", "revenue", "sales", "gmv", "price", "cost", "expense", "spend",
        "income", "payment", "balance", "debit", "credit", "charge", "fee", "tax",
        "transaction", "turnover", "profit", "value", "total", "rate", "margin",
    )
    for column in columns:
        name = str(column["name"])
        dtype = str(column["type"]).upper()
        normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
        role = classify_column_role(name, dtype=dtype)
        if key_like(name) or is_date_like_column(name) or role in {"metric", "free_text", "geographic_identifier", "geolocation_coordinate", "lifecycle_status"} or any(
            token in normalized for token in sensitive_tokens
        ) or any(token in normalized for token in financial_tokens) or _COORDINATE_COLUMN.search(re.sub(r"[^a-z0-9]+", "_", name.casefold())):
            continue  # Do not fabricate measures, identifiers, dates, or locations.

        col = '"' + name.replace(chr(34), chr(34)*2) + '"'
        missing = int(
            con.execute(
                f'SELECT COUNT(*) FROM {qi(table)} WHERE {col} IS NULL'
            ).fetchone()[0]
        )
        if not missing:
            continue

        if _numeric_type(dtype):
            stats = con.execute(
                f"WITH numeric_values AS ("
                f"SELECT TRY_CAST({col} AS DOUBLE) AS value FROM {qi(table)} "
                f"WHERE {col} IS NOT NULL AND isfinite(TRY_CAST({col} AS DOUBLE))"
                f"), scale AS (SELECT NULLIF(MAX(ABS(value)), 0.0) AS factor FROM numeric_values), "
                f"scaled AS (SELECT value, CASE WHEN factor IS NULL THEN value "
                f"ELSE value / factor END AS normalized FROM numeric_values CROSS JOIN scale) "
                f"SELECT AVG(normalized) * COALESCE(MAX(factor), 1.0), "
                f"MEDIAN(normalized) * COALESCE(MAX(factor), 1.0), "
                f"SKEWNESS(normalized), COUNT(*) FROM scaled CROSS JOIN scale"
            ).fetchone()
            mean, median, skew, observed = stats
            if not observed or mean is None or median is None:
                continue
            strategy = "median" if skew is not None and abs(float(skew)) >= 1.0 else "mean"
            value = median if strategy == "median" else mean
            con.execute(
                f"UPDATE {qi(table)} SET {col} = ? WHERE {col} IS NULL",
                [value],
            )
            checks.append({
                "column": name,
                "type": dtype,
                "strategy": strategy,
                "value": json_safe(value),
                "missing_filled": missing,
                "skewness": json_safe(skew),
            })
            continue

        if dtype.startswith(("VARCHAR", "BOOLEAN", "ENUM")):
            # Mode imputation is only defensible for compact categorical dimensions.
            # Do not manufacture free-text values, high-cardinality labels, or IDs.
            distinct = int(con.execute(
                f"SELECT COUNT(DISTINCT {col}) FROM {qi(table)} WHERE {col} IS NOT NULL"
            ).fetchone()[0] or 0)
            if distinct > min(50, max(10, int(row_count ** 0.5))):
                continue
            mode = con.execute(
                f"SELECT {col} FROM {qi(table)} WHERE {col} IS NOT NULL "
                f"GROUP BY {col} ORDER BY COUNT(*) DESC, CAST({col} AS VARCHAR) LIMIT 1"
            ).fetchone()
            if mode is None:
                continue
            con.execute(
                f"UPDATE {qi(table)} SET {col} = ? WHERE {col} IS NULL",
                [mode[0]],
            )
            checks.append({
                "column": name,
                "type": dtype,
                "strategy": "mode",
                "value": json_safe(mode[0]),
                "missing_filled": missing,
                "skewness": None,
            })
    return checks


# Order is the tie-break priority. Day-first precedes month-first because ties are only
# possible when every value is ambiguous (day <= 12), and day-first is the common default.
from .date_parsing import DATE_FORMATS as _DATE_FORMATS  # single source of truth for SQL and pandas parsing


def _date_parse_plan(
    con: Any,
    raw_table: str,
    source_col: str,
    *,
    preferred_order: str | None = None,
) -> tuple[str, list[str], bool]:
    """Build one SQL expression that parses a text date column holding mixed formats.

    Real columns mix ``03.01.2024``, ``5 May 2024`` and ``03.22.2024`` (month-first, the only
    reading of day 22). Every known format is counted; the most common one is tried first and
    the others act as fallbacks, so each row is parsed by the format that actually fits it.
    Returns (sql expression, formats used in priority order, day/month order was ambiguous).
    """
    text = _clean_sentinel_text_sql(source_col, include_symbolic=True)
    dt_var = "_dt"
    dt_candidates = [("native", f"TRY_CAST({dt_var} AS TIMESTAMP)")]
    dt_candidates += [(fmt, f"try_strptime({dt_var}, {ql(fmt)})") for fmt in _DATE_FORMATS]
    dt_candidates.append(("Excel serial", _excel_serial_date_sql(dt_var)))
    text_counts = (
        "SELECT " + ", ".join(
            f"COUNT(*) FILTER (WHERE {dt_var} IS NOT NULL AND {expr} IS NOT NULL)"
            for _, expr in dt_candidates
        ) + f" FROM (SELECT {text} AS {dt_var} FROM {qi(raw_table)}) _dt_src"
    )
    counts = con.execute(text_counts).fetchone()
    scored = [(int(count or 0), index) for index, count in enumerate(counts) if count]
    ranked = sorted(
        scored,
        key=lambda item: (-item[0], item[1]),
    )[:6]
    if not ranked:
        return f"TRY_CAST({text} AS TIMESTAMP)", [], False
    chosen = [dt_candidates[index] for _, index in ranked]
    best_score = max(count for count, _ in scored)
    best_formats = [dt_candidates[index][0] for count, index in scored if count == best_score]

    def day_month_order(fmt: str) -> str | None:
        tokens = re.findall(r"%[dmY]", fmt)
        if tokens[:2] == ["%d", "%m"]:
            return "day-first"
        if tokens[:2] == ["%m", "%d"]:
            return "month-first"
        return None

    orders = {day_month_order(fmt) for fmt in best_formats}
    ambiguous = "day-first" in orders and "month-first" in orders
    if ambiguous:
        pref = str(preferred_order or "").strip().upper()
        target_order = "month-first" if pref == "MDY" else "day-first"
        prioritized = [item for item in chosen if day_month_order(item[0]) == target_order]
        chosen = prioritized + [item for item in chosen if item not in prioritized]
    inner_expr = chosen[0][1] if len(chosen) == 1 else "COALESCE(" + ", ".join(e for _, e in chosen) + ")"
    expression = f"list_transform([{text}], {dt_var} -> {inner_expr})[1]"
    return expression, [name for name, _ in chosen], ambiguous


# Physical quantities that cannot be negative. "amount"/"price"/"balance"/"temperature" are
# deliberately absent: refunds, credits and sub-zero readings are legitimate negatives.
_NON_NEGATIVE_QUANTITY = re.compile(
    r"(^|_)(weight|length|height|width|depth|age|distance|area|volume|duration|quantity_in_stock)(_|$)"
)
MAX_SIGN_ERROR_SHARE = 0.02

_COORDINATE_COLUMN = re.compile(r"(^|_)(lat|latitude|lon|lng|long|longitude)(_|$)")


# Tokens that name an existing line-item revenue/total column. If one of these is already
# present, the pipeline uses it directly and does not synthesize a derived revenue column.
_REVENUE_COLUMN_TOKENS = (
    "revenue", "sales", "gmv", "total_amount", "total_sales", "line_total",
    "amount", "sales_amount", "salesvalue", "net_sales",
    "mrr", "arr", "acv", "ltv", "bookings", "billings", "payment_value",
    "subscription_revenue", "recurring_revenue", "subscription_fee",
    "contract_value", "fee", "payout", "turnover",
)
# Tokens that name a unit quantity column.
_QUANTITY_COLUMN_TOKENS = ("quantity", "qty", "units", "unit_qty", "unitquantity", "units_sold", "volume")
# Tokens that name a unit price column. "rate" is included because many datasets store a
# per-unit price under that name (e.g. "rate", "unit_rate", "price_per_unit").
_PRICE_COLUMN_TOKENS = ("unit_price", "unitprice", "rate_per_unit", "unit_rate", "unitrate",
                        "price_per_unit", "priceperunit", "item_price", "itemprice")


def _column_tokens(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def _is_excel_date_name(name: str) -> bool:
    normalized = _column_tokens(name)
    return normalized in {"ts", "unixtime", "unixts", "epoch", "epochtime"} or any(
        token in normalized for token in ("date", "datetime", "timestamp", "eventtime", "ordertime")
    )


def _is_stock_code_name(name: str) -> bool:
    normalized = _column_tokens(name)
    return normalized in {"stockcode", "itemcode", "productcode", "sku", "skucode"}


def _is_description_name(name: str) -> bool:
    normalized = _column_tokens(name)
    return normalized in {"description", "productdescription", "itemdescription", "productname", "itemname", "product"}


def _column_matches(name: str, tokens: tuple[str, ...]) -> bool:
    norm = _column_tokens(name)
    return any(token in norm for token in tokens)


def derive_revenue_column(
    con: Any,
    columns: list[dict[str, Any]],
    *,
    table: str | None = None,
    return_metadata: bool = False,
    precomputed_profile: Any = None,
) -> tuple[str | None, str | None] | tuple[str | None, str | None, dict[str, Any]]:
    """Propose a primary revenue/currency metric formula from semantic evidence.

    1) When paired quantity (`count`) and unit price (`currency`) columns exist, derive `Quantity * Price`.
    2) Otherwise, propose a standalone verified currency/numeric primary KPI (`revenue`, `amount`, `price`,
       `mrr`, `arr`, `cost`, `balance`, `payment_value`) directly without requiring a paired quantity column.
    """
    blocked: dict[str, Any] = {"status": "not_proposed", "reason": "No supported primary revenue/monetary metric was identified."}
    def result(expression: str | None, name: str | None, metadata: dict[str, Any]):
        return (expression, name, metadata) if return_metadata else (expression, name)

    names = [str(col["name"]) for col in columns]
    if not table:
        return result(None, None, {**blocked, "reason": "Semantic profiling requires a source table."})

    if precomputed_profile is not None:
        profile = precomputed_profile
    else:
        sample = con.execute(f"SELECT * EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(table)} LIMIT 5000").fetchdf()
        profile = profile_dataset(sample, source_name=table)
    column_profile_by_name = {column.name: column for column in profile.columns}

    def _propose_standalone() -> tuple[str | None, str | None, dict[str, Any]] | None:
        standalone_priority = (
            "revenue", "netrevenue", "grossrevenue", "totalrevenue", "gmv", "netsales",
            "totalsales", "grosssales", "salesamount", "linetotal", "totalamount", "salesvalue",
            "sales", "mrr", "arr", "acv", "recurringrevenue", "subscriptionrevenue",
            "subscriptionfee", "contractvalue", "bookings", "billings",
            "paymentvalue", "amount", "price", "unitprice", "itemprice", "fee", "payout",
            "cost", "balance",
        )
        excluded_tokens = ("freight", "shipping", "tax", "discount", "weight", "length", "height", "width", "score")
        best_name: str | None = None
        best_rank = len(standalone_priority) + 10
        for cname in names:
            cp = column_profile_by_name.get(cname)
            if cp is None or cp.role != "metric":
                continue
            norm = _column_tokens(cname)
            if any(ex in norm for ex in excluded_tokens):
                continue
            rank = next((idx for idx, tok in enumerate(standalone_priority) if tok in norm), None)
            if rank is None and str(cp.unit or "").startswith("currency"):
                rank = len(standalone_priority)
            if rank is not None and rank < best_rank:
                best_rank = rank
                best_name = cname
        if best_name is None and profile.primary_metric and profile.primary_metric in column_profile_by_name:
            cp = column_profile_by_name[profile.primary_metric]
            if cp.role == "metric" and (
                str(cp.unit or "").startswith("currency")
                or (not quantity_candidates_hint and not price_candidates_hint and profile.domain not in {"retail", "ecommerce"})
            ):
                best_name = cp.name
        if not best_name:
            return None
        cp = column_profile_by_name[best_name]
        parse_rate = float(cp.numeric_parse_rate or 0.0)
        if parse_rate < 0.95:
            return result(None, None, {
                **blocked, "status": "blocked", "standalone": True, "metric_name": best_name,
                "formula": best_name, "exact_expression": f"SUM({best_name})",
                "source_columns": [best_name], "source_units": {best_name: cp.unit},
                "numeric_parse_rates": {best_name: parse_rate},
                "reason": "Standalone metric column did not meet the 95% numeric parse threshold.",
                "units_compatible": True, "hard_block": True,
            })
        unit_label = str(cp.unit or ("currency" if _column_matches(best_name, _REVENUE_COLUMN_TOKENS) else "numeric"))
        _metric_meta = next((m for m in getattr(profile, "metrics", []) or [] if getattr(m, "column", None) == best_name), None)
        _pref_agg = str(getattr(_metric_meta, "aggregation", "") or ("mean" if _column_tokens(best_name) == "balance" else "sum")).casefold()
        _sql_fn = "AVG" if _pref_agg in {"mean", "avg", "average"} else "SUM"
        return result(None, best_name, {
            "status": "proposed", "standalone": True, "metric_name": best_name,
            "unit": unit_label, "formula": best_name, "exact_expression": f"{_sql_fn}({best_name})",
            "aggregation": _pref_agg,
            "source_columns": [best_name], "source_units": {best_name: cp.unit},
            "result_unit": unit_label, "units_compatible": True,
            "numeric_parse_rates": {best_name: parse_rate},
            "assumptions": [
                f"Standalone column '{best_name}' ({unit_label}) is proposed directly as the primary KPI without requiring a paired quantity column.",
                "Eligible row filtering and exclusions are applied cleanly during downstream aggregation.",
            ],
            "modifier_columns_detected": [], "modifier_caveats": [],
            "domain_profile": profile.domain,
        })

    quantity_candidates_hint = [
        name for name in names
        if _column_matches(name, _QUANTITY_COLUMN_TOKENS)
        and name in column_profile_by_name
        and column_profile_by_name[name].role == "metric"
    ]
    price_candidates_hint = [
        name for name in names
        if _column_matches(name, _PRICE_COLUMN_TOKENS)
        and name in column_profile_by_name
        and column_profile_by_name[name].role == "metric"
    ]

    if any(_column_matches(name, _REVENUE_COLUMN_TOKENS) for name in names):
        standalone_res = _propose_standalone()
        if standalone_res is not None:
            return standalone_res
        return result(None, None, {**blocked, "reason": "An explicit revenue/amount field is present; derivation is unnecessary."})

    quantity_candidates = quantity_candidates_hint
    explicit_price_candidates = price_candidates_hint
    if not explicit_price_candidates:
        explicit_price_candidates = [
            name for name in names
            if _column_tokens(name) in {"price", "amount", "mrr", "arr", "cost", "balance"}
            and name in column_profile_by_name
            and column_profile_by_name[name].role == "metric"
        ]
    if len(quantity_candidates) != 1 or len(explicit_price_candidates) != 1:
        if len(quantity_candidates) == 0 or not explicit_price_candidates:
            standalone_res = _propose_standalone()
            if standalone_res is not None:
                return standalone_res
        return result(None, None, {**blocked, "reason": "A unique quantity measure and a unique unit-price measure with count/currency units were not established.", "quantity_candidates": quantity_candidates, "price_candidates": explicit_price_candidates, "domain": profile.domain})

    quantity, price = quantity_candidates[0], explicit_price_candidates[0]
    q_profile, p_profile = column_profile_by_name[quantity], column_profile_by_name[price]
    formula = f"{quantity} * {price}"
    p_unit_str = str(p_profile.unit or "")
    if q_profile.unit != "count" or not (
        p_unit_str in {"currency", "monetary_unspecified"}
        or (p_unit_str.startswith("currency:") and p_unit_str != "currency:MIXED")
    ):
        return result(None, None, {
            **blocked, "status": "blocked", "metric_name": "revenue", "formula": formula,
            "exact_expression": f"SUM({formula})", "source_columns": [quantity, price],
            "source_units": {quantity: q_profile.unit, price: p_profile.unit},
            "reason": "Quantity and unit-price columns do not have compatible count and currency units.",
            "units_compatible": False, "hard_block": True,
        })
    parse_rates = {quantity: q_profile.numeric_parse_rate, price: p_profile.numeric_parse_rate}
    if any(rate is None or rate < 0.95 for rate in parse_rates.values()):
        return result(None, None, {**blocked, "status": "blocked", "metric_name": "revenue", "formula": formula, "exact_expression": f"SUM({formula})", "source_columns": [quantity, price], "source_units": {quantity: q_profile.unit, price: p_profile.unit}, "numeric_parse_rates": parse_rates, "reason": "A source operand did not meet the 95% numeric parse threshold.", "units_compatible": True, "hard_block": True})

    modifiers = []
    for name in names:
        normalized = _column_tokens(name)
        if any(token in normalized for token in ("discount", "tax", "refund", "adjustment", "credit", "rebate")):
            modifiers.append(name)
    assumptions = [
        f"{price} is interpreted as a per-unit currency amount based on its explicit unit-price name or the profiled retail transaction context.",
        "The formula represents gross line value; cancellation and adjustment eligibility rules are applied separately where detected.",
    ]
    caveats = []
    if modifiers:
        assumptions.append("Detected modifier fields were not applied because their row-level sign and scope could not be established safely: " + ", ".join(modifiers) + ".")
        caveats.append("Unadjusted modifier fields: " + ", ".join(modifiers))
    q_ref, p_ref = qi(quantity), qi(price)
    q_type = next(str(col["type"]).upper() for col in columns if str(col["name"]) == quantity)
    p_type = next(str(col["type"]).upper() for col in columns if str(col["name"]) == price)
    q_expr = q_ref if not q_type.startswith(("VARCHAR", "TEXT", "STRING")) else _numeric_text_expression(q_ref)
    p_expr = p_ref if not p_type.startswith(("VARCHAR", "TEXT", "STRING")) else _numeric_text_expression(p_ref)
    expression = f"CASE WHEN {q_expr} IS NOT NULL AND {p_expr} IS NOT NULL THEN CAST({q_expr} AS DOUBLE) * CAST({p_expr} AS DOUBLE) ELSE NULL END AS {qi('revenue')}"
    metadata = {
        "status": "proposed", "metric_name": "revenue", "unit": "currency",
        "formula": formula, "exact_expression": f"SUM({formula})",
        "source_columns": [quantity, price], "source_units": {quantity: "count", price: "currency"},
        "result_unit": "currency", "units_compatible": True,
        "numeric_parse_rates": parse_rates, "assumptions": assumptions,
        "modifier_columns_detected": modifiers, "modifier_caveats": caveats,
        "domain_profile": profile.domain,
    }
    return result(expression, "revenue", metadata)


def make_clean_table(
    con: Any,
    raw_table: str,
    clean_table: str,
    *,
    business_definitions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    columns = columns_for(con, raw_table)
    if not columns:
        raise ValueError(f"Table {raw_table} has no columns.")

    # Determine the archetype before applying any retail-only line-code logic.
    # Profiling is bounded and schema-led; it does not depend on a fixed dataset or field name.
    _raw_profile = None
    try:
        from .semantic_profile import is_order_eligibility_applicable, profile_dataset, resolve_semantic_contract
        profile_sample = con.execute(
            f"SELECT * EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(raw_table)} LIMIT 1000"
        ).fetchdf()
        _raw_profile = profile_dataset(
            profile_sample,
            source_name=raw_table,
            business_definitions=business_definitions,
        )
        domain = _raw_profile.domain
    except Exception:
        domain = "unknown"

    _defs_inner = (
        business_definitions.get("definitions")
        if isinstance(business_definitions, Mapping) and isinstance(business_definitions.get("definitions"), Mapping)
        else (business_definitions or {})
    )
    _pref_date_order = str(_defs_inner.get("ambiguous_date_order") or "fail_closed").strip()

    _raw_col_map: dict[str, Any] = {}
    if _raw_profile is not None:
        _raw_col_map = {str(cp.name): cp for cp in _raw_profile.columns}

    # Use original column names directly
    names = [col["name"] for col in columns]
    expressions = []

    timestamp_checks: list[dict[str, Any]] = []
    numeric_cast_checks: list[dict[str, Any]] = []
    nonfinite_numeric_checks: list[dict[str, Any]] = []
    float_col_names = [col["name"] for col in columns if col["type"].upper().startswith(("DOUBLE", "FLOAT", "REAL"))]
    nonfinite_counts_by_col: dict[str, int] = {}
    if float_col_names:
        nf_exprs = ", ".join(
            f'COUNT(*) FILTER (WHERE "{n.replace(chr(34), chr(34)*2)}" IS NOT NULL AND NOT isfinite("{n.replace(chr(34), chr(34)*2)}"))'
            for n in float_col_names
        )
        nf_row = con.execute(f"SELECT {nf_exprs} FROM {qi(raw_table)}").fetchone()
        if nf_row:
            nonfinite_counts_by_col = {n: int(nf_row[idx] or 0) for idx, n in enumerate(float_col_names)}
    value_standardizations: list[dict[str, Any]] = []
    raw_currency_hints: dict[str, dict[str, Any]] = {}
    inline_currency_source_cols: list[str] = []
    for column in columns:
        name = column["name"]
        dtype = column["type"].upper()
        _col_prof = _raw_col_map.get(name)
        _has_sample_dates = (
            _col_prof is None
            or _col_prof.timestamp_parse_rate is not None
            or bool(set(_col_prof.sample_patterns) & {"iso_date", "slash_date", "dot_date", "text_month_date"})
        )
        # Always use original column name for source queries (DuckDB preserves original names)
        source_col = '"' + name.replace(chr(34), chr(34)*2) + '"'
        is_date_varchar = dtype.startswith("VARCHAR") and (is_date_like_column(name) or (_has_sample_dates and _date_content_candidate(con, raw_table, name)))
        if _is_excel_date_name(name) and _numeric_type(dtype):
            parse_expr = _excel_serial_date_sql(source_col)
            nonempty, parsed = con.execute(
                f"SELECT COUNT({source_col}), COUNT({parse_expr}) FROM {qi(raw_table)}"
            ).fetchone()
            nonempty, parsed = int(nonempty or 0), int(parsed or 0)
            invalid = nonempty - parsed
            parse_ratio = parsed / nonempty if nonempty else 0.0
            converted = bool(nonempty and parsed > 0)
            timestamp_checks.append({
                "column": name, "attempted": bool(nonempty), "converted": converted,
                "nonempty_values": nonempty, "parsed_values": parsed,
                "invalid_values": invalid, "parse_ratio": round(parse_ratio, 5),
                "action": (
                    "parsed numeric Excel serial or Unix epoch timestamps by magnitude; unparseable values become NULL"
                    if converted else "kept numeric values; no supported timestamp magnitudes were found"
                ),
                "formats": ["Excel serial days", "Unix epoch seconds", "Unix epoch milliseconds", "Unix epoch microseconds"],
                "parse_sql": parse_expr,
            })
            expressions.append(f"{parse_expr} AS {source_col}" if converted else f"{source_col} AS {source_col}")
        elif is_date_varchar:
            parse_expr, date_formats, date_order_ambiguous = _date_parse_plan(
                con,
                raw_table,
                source_col,
                preferred_order=_pref_date_order if _pref_date_order in {"DMY", "MDY"} else None,
            )
            _ambiguous_unresolved = bool(date_order_ambiguous and _pref_date_order not in {"DMY", "MDY"})
            _ambiguous_override = _pref_date_order if (date_order_ambiguous and _pref_date_order in {"DMY", "MDY"}) else None
            cleaned_date_text = _clean_sentinel_text_sql(source_col, include_symbolic=True)
            nonempty, parsed = con.execute(
                f"SELECT COUNT(*) FILTER (WHERE {cleaned_date_text} IS NOT NULL), "
                f"COUNT(*) FILTER (WHERE {cleaned_date_text} IS NOT NULL AND {parse_expr} IS NOT NULL) "
                f"FROM {qi(raw_table)}"
            ).fetchone()
            nonempty, parsed = int(nonempty or 0), int(parsed or 0)
            parse_ratio = parsed / nonempty if nonempty else 0.0
            converted = bool(nonempty and parse_ratio >= 0.80)
            invalid = nonempty - parsed
            _ambig_note = (
                f"; AMBIGUOUS_DATE_FORMAT (no value > 12 disambiguates DD/MM vs MM/DD; fallback DMY used pending user confirmation)"
                if _ambiguous_unresolved
                else (f"; DD/MM vs MM/DD tie resolved by user override ({_ambiguous_override})" if _ambiguous_override else "")
            )
            timestamp_checks.append({
                "column": name, "attempted": bool(nonempty), "converted": converted,
                "nonempty_values": nonempty, "parsed_values": parsed,
                "invalid_values": invalid, "parse_ratio": round(parse_ratio, 5),
                "ambiguous_date_format": _ambiguous_unresolved,
                "ambiguous_date_raw_tie": bool(date_order_ambiguous),
                "ambiguous_date_override": _ambiguous_override,
                "flag_code": "AMBIGUOUS_DATE_FORMAT" if _ambiguous_unresolved else None,
                "action": (
                    "parsed to TIMESTAMP using "
                    + ", ".join(date_formats or ["native"])
                    + _ambig_note
                    + "; unparseable values become NULL"
                ) if converted else "kept as text; parse rate below 80%",
                "formats": date_formats,
                "parse_sql": parse_expr,
            })
            if converted:
                expressions.append(f"{parse_expr} AS {source_col}")
            else:
                expressions.append(f"{cleaned_date_text} AS {source_col}")
        elif dtype.startswith("VARCHAR") and not key_like(name) and classify_column_role(name) not in {"identifier", "free_text", "geographic_identifier", "lifecycle_status", "internal_metadata"}:
            name_candidate = _numeric_text_candidate(name)
            _sample_num_rate = float(_col_prof.numeric_parse_rate or 0.0) if _col_prof is not None else 1.0
            if not name_candidate and _col_prof is not None and _sample_num_rate < 0.15:
                should_try_numeric = False
            else:
                nonempty_cnt, strict_ratio, has_lz_codes = _numeric_text_content_ratio(con, raw_table, name)
                content_candidate = bool(nonempty_cnt and not has_lz_codes and strict_ratio >= 0.80)
                should_try_numeric = (name_candidate and not has_lz_codes and _digit_content_ratio(con, raw_table, name) >= 0.20) or content_candidate
            if not should_try_numeric:
                if _is_description_name(name) or _is_stock_code_name(name):
                    expressions.append(f"NULLIF(UPPER(TRIM(CAST({source_col} AS VARCHAR))), '') AS {source_col}")
                else:
                    expressions.append(f"NULLIF(TRIM({source_col}), '') AS {source_col}")
                continue
            parse_expr = _numeric_text_expression(source_col)
            cleaned_num_text = _clean_sentinel_text_sql(source_col, include_symbolic=True)
            nonempty, parsed = con.execute(
                f"SELECT COUNT(*) FILTER (WHERE {cleaned_num_text} IS NOT NULL), "
                f"COUNT(*) FILTER (WHERE {cleaned_num_text} IS NOT NULL "
                f"AND {parse_expr} IS NOT NULL AND isfinite({parse_expr})) "
                f"FROM {qi(raw_table)}"
            ).fetchone()
            nonempty, parsed = int(nonempty or 0), int(parsed or 0)
            parse_ratio = parsed / nonempty if nonempty else 0.0
            converted = bool(nonempty and parse_ratio >= 0.80)
            currency_hint = _extract_raw_currency_hint(con, raw_table, name) if converted else None
            if currency_hint:
                raw_currency_hints[name] = currency_hint
                if currency_hint.get("mixed"):
                    inline_currency_source_cols.append(source_col)
            numeric_cast_checks.append({
                "column": name,
                "attempted": bool(nonempty),
                "converted": converted,
                "nonempty_values": nonempty,
                "parsed_values": parsed,
                "invalid_values": nonempty - parsed,
                "parse_ratio": round(parse_ratio, 5),
                "action": "currency/numeric text converted to DOUBLE" if converted else "kept as text; parse rate below 80%",
                **({"raw_currency": currency_hint} if currency_hint else {}),
            })
            if converted:
                expressions.append(
                    f"list_transform([{parse_expr}], _v -> CASE WHEN isfinite(_v) THEN _v ELSE NULL END)[1] AS {source_col}"
                )
            else:
                expressions.append(f"{cleaned_num_text} AS {source_col}")
        elif dtype.startswith("VARCHAR"):
            if _is_description_name(name) or _is_stock_code_name(name):
                expressions.append(f"NULLIF(UPPER(TRIM(CAST({source_col} AS VARCHAR))), '') AS {source_col}")
            else:
                expressions.append(f"NULLIF(TRIM({source_col}), '') AS {source_col}")
        elif dtype.startswith(("DOUBLE", "FLOAT", "REAL")):
            source_col = '"' + name.replace(chr(34), chr(34)*2) + '"'
            nonfinite_count = nonfinite_counts_by_col.get(name, 0)
            if nonfinite_count:
                nonfinite_numeric_checks.append(
                    {"column": name, "count": nonfinite_count}
                )
            expressions.append(
                f"CASE WHEN isfinite({source_col}) THEN {source_col} "
                f"ELSE NULL END AS {source_col}"
            )
        else:
            expressions.append(f"{source_col} AS {source_col}")

    # Propose line revenue only after semantic numeric and unit checks.
    revenue_expr, revenue_name, metric_definition = derive_revenue_column(
        con, columns, table=raw_table, return_metadata=True, precomputed_profile=_raw_profile
    )
    if revenue_expr:
        expressions.append(revenue_expr)
        names.append(revenue_name)

    stock_code = next((str(column["name"]) for column in columns if _is_stock_code_name(str(column["name"]))), None)
    revenue_class_name = "__agent_revenue_class"
    if stock_code and domain == "retail":
        special_codes = (
            "POST", "DOT", "M", "MANUAL", "D", "C2", "S", "BANK CHARGES",
            "ADJUST", "ADJUST2", "ADJUST BAD DEBT", "AMAZONFEE", "CRUK", "B", "SAMPLES",
        )
        code_ref = qi(stock_code)
        literals = ", ".join(ql(code) for code in special_codes)
        description_column = next(
            (str(column["name"]) for column in columns if _is_description_name(str(column["name"]))), None
        )
        fee_description = (
            f" OR regexp_matches(UPPER(TRIM(CAST({qi(description_column)} AS VARCHAR))), "
            "'(^|[^A-Z])(SHIPPING|POSTAGE|FREIGHT|HANDLING|SERVICE FEE|BANK CHARGE|MANUAL ADJUSTMENT|BAD DEBT|NON[- ]?MERCHANDISE)([^A-Z]|$)')"
            if description_column else ""
        )
        expressions.append(
            f"CASE WHEN UPPER(TRIM(CAST({code_ref} AS VARCHAR))) IN ({literals}){fee_description} "
            f"THEN 'non_merchandise_charge' ELSE 'merchandise' END AS {qi(revenue_class_name)}"
        )
        names.append(revenue_class_name)

    existing_curr_col = next(
        (
            n for n in names
            if _column_tokens(n) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr", "currencyiso", "isocurrency"}
        ),
        None,
    )
    if inline_currency_source_cols and existing_curr_col is None and "__agent_row_currency" not in names:
        coalesce_parts = [_inline_currency_case_sql(sc) for sc in inline_currency_source_cols]
        curr_expr = coalesce_parts[0] if len(coalesce_parts) == 1 else f"COALESCE({', '.join(coalesce_parts)})"
        expressions.append(f"{curr_expr} AS {qi('__agent_row_currency')}")
        names.append("__agent_row_currency")

    row_id = '"__agent_source_row__"'
    data_cols = ", ".join('"' + name.replace(chr(34), chr(34)*2) + '"' for name in names)
    normalized = f"normalized_{clean_table}"

    con.execute(
        f"CREATE TABLE {qi(normalized)} AS "
        f"SELECT {row_id}, {', '.join(expressions)} FROM {qi(raw_table)}"
    )

    # Standardize inconsistent category spellings BEFORE de-duplication, so rows that only
    # differed by a typo collapse into true duplicates instead of surviving as separate rows.
    for column in columns_for(con, normalized):
        name = column["name"]
        if name == "__agent_source_row__" or not str(column["type"]).upper().startswith("VARCHAR"):
            continue
        if key_like(name):
            continue
        col_ref = '"' + name.replace(chr(34), chr(34)*2) + '"'
        distinct_rows = con.execute(
            f"SELECT {col_ref}, COUNT(*) FROM {qi(normalized)} "
            f"WHERE {col_ref} IS NOT NULL GROUP BY {col_ref} LIMIT 251"
        ).fetchall()
        if len(distinct_rows) > 250:
            continue
        counts = dict(distinct_rows)
        for change in plan_value_standardization(counts, column=name):
            con.execute(
                f"UPDATE {qi(normalized)} SET {col_ref} = ? WHERE {col_ref} = ?",
                [change["to"], change["from"]],
            )
            value_standardizations.append({"column": name, **change})

    # A negative weight/length/age is a sign typo (-0.251 kg for a squirrel). Flip it, but only
    # when such values are rare; a column that is often negative is probably legitimately signed.
    for column in columns_for(con, normalized):
        name = column["name"]
        if name == "__agent_source_row__" or not _numeric_type(str(column["type"])):
            continue
        if not _NON_NEGATIVE_QUANTITY.search(re.sub(r"[^a-z0-9]+", "_", name.casefold())):
            continue
        col_ref = '"' + name.replace(chr(34), chr(34)*2) + '"'
        negatives, filled = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {col_ref} < 0), COUNT({col_ref}) FROM {qi(normalized)}"
        ).fetchone()
        negatives, filled = int(negatives or 0), int(filled or 0)
        if negatives and filled and negatives <= MAX_SIGN_ERROR_SHARE * filled:
            con.execute(f"UPDATE {qi(normalized)} SET {col_ref} = ABS({col_ref}) WHERE {col_ref} < 0")
            value_standardizations.append({
                "column": name, "from": "negative values", "to": "absolute value",
                "rows": negatives, "rule": "sign error: this quantity cannot be negative",
            })

    dq = chr(34) + chr(34)  # ""
    real_names = [name for name in names if name != "__agent_row_currency"]
    all_null = " AND ".join(f'"{name.replace(chr(34), dq)}" IS NULL' for name in real_names)
    keep_predicate = f"NOT ({all_null})"
    if len(real_names) >= 4:
        filled = " + ".join(f'CASE WHEN "{name.replace(chr(34), dq)}" IS NOT NULL THEN 1 ELSE 0 END' for name in real_names)
        threshold = max(1, int(0.25 * len(real_names)))
        counts_row = con.execute(
            f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {all_null}), "
            f"COUNT(*) FILTER (WHERE NOT ({all_null}) AND ({filled}) <= {threshold}) "
            f"FROM {qi(normalized)}"
        ).fetchone()
        raw_rows = int(counts_row[0] or 0)
        empty_rows = int(counts_row[1] or 0)
        sparse_rows_observed = int(counts_row[2] or 0)
    else:
        counts_row = con.execute(
            f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {all_null}) FROM {qi(normalized)}"
        ).fetchone()
        raw_rows = int(counts_row[0] or 0)
        empty_rows = int(counts_row[1] or 0)
        sparse_rows_observed = 0

    normalized_cols = columns_for(con, normalized)
    if integerize_identifier_columns(con, normalized, normalized_cols):
        names_set = set(names)
        names = [
            col["name"]
            for col in columns_for(con, normalized)
            if col["name"] in names_set
        ]
    dedup_names = [name for name in names if name != "_source_sheet"]
    dedup_cols = ", ".join(qi(name) for name in dedup_names)
    explicit_key_cols = _explicit_primary_key_columns(dedup_names)
    cross_sheet_duplicates = 0
    within_sheet_duplicates = 0
    duplicate_rows = 0
    conflicting_key_rows = 0
    conflicting_key_distinct_keys = 0
    pk_conflict_table: str | None = None
    exact_dup_table = f"{clean_table}__exact_dups"

    if explicit_key_cols:
        key_cols = ", ".join(qi(name) for name in explicit_key_cols)
        valid_key = " AND ".join(f"{qi(name)} IS NOT NULL" for name in explicit_key_cols)
        if "_source_sheet" in names:
            sheet_counts = con.execute(
                f"WITH exact_ranked AS (SELECT {qi('_source_sheet')} AS sheet, {row_id} AS source_row, "
                f"ROW_NUMBER() OVER (PARTITION BY {dedup_cols} ORDER BY {row_id}) AS rn_exact, "
                f"MIN({qi('_source_sheet')}) OVER (PARTITION BY {dedup_cols}) AS canonical_sheet "
                f"FROM {qi(normalized)} WHERE {keep_predicate} AND {valid_key}) "
                "SELECT COUNT(*) FILTER (WHERE rn_exact > 1 AND sheet <> canonical_sheet), "
                "COUNT(*) FILTER (WHERE rn_exact > 1 AND sheet = canonical_sheet) FROM exact_ranked"
            ).fetchone()
            cross_sheet_duplicates, within_sheet_duplicates = map(lambda value: int(value or 0), sheet_counts)
            duplicate_rows = cross_sheet_duplicates + within_sheet_duplicates
        # Step 1: Remove ONLY exact full-row duplicates and keep exact removed rows for metric conservation.
        con.execute(
            f"CREATE TEMP TABLE {qi(exact_dup_table)} AS "
            f"WITH exact_ranked AS ("
            f"SELECT {row_id} AS source_row, ROW_NUMBER() OVER (PARTITION BY {dedup_cols} ORDER BY {row_id}) AS rn_exact "
            f"FROM {qi(normalized)} WHERE {keep_predicate} AND {valid_key}) "
            f"SELECT n.* FROM {qi(normalized)} n JOIN exact_ranked r ON n.{row_id} = r.source_row WHERE r.rn_exact > 1"
        )
        duplicate_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(exact_dup_table)}").fetchone()[0] or 0)
        if "_source_sheet" not in names:
            within_sheet_duplicates = duplicate_rows
        exact_duplicate_rows_detected = duplicate_rows
        # Step 2: Quarantine conflicting duplicate primary keys (same explicit PK, different non-key values).
        conflict_candidate_table = f"{clean_table}__pk_conflicts"
        pk_cols_label = ", ".join(explicit_key_cols)
        pk_val_expr = (
            f"CAST({qi(explicit_key_cols[0])} AS VARCHAR)"
            if len(explicit_key_cols) == 1
            else "concat_ws('|', " + ", ".join(f"CAST({qi(k)} AS VARCHAR)" for k in explicit_key_cols) + ")"
        )
        json_snapshot_cols = [c for c in names if not str(c).startswith("__agent_")]
        json_snapshot_sql = (
            "json_object(" + ", ".join(f"{ql(c)}, {qi(c)}" for c in json_snapshot_cols) + ")"
            if json_snapshot_cols else "'{}'"
        )
        con.execute(
            f"CREATE TEMP TABLE {qi(conflict_candidate_table)} AS "
            f"WITH exact_dedup AS ("
            f"SELECT n.* FROM {qi(normalized)} n "
            f"WHERE {keep_predicate} AND {valid_key} AND n.{row_id} NOT IN (SELECT {row_id} FROM {qi(exact_dup_table)})"
            f"), pk_groups AS ("
            f"SELECT *, COUNT(*) OVER (PARTITION BY {key_cols}) AS __dp_pk_cnt FROM exact_dedup"
            f") SELECT {ql(raw_table)} AS __dp_source_table, CAST({row_id} AS BIGINT) AS __dp_source_row_number, "
            f"{ql(pk_cols_label)} AS __dp_pk_columns, {pk_val_expr} AS __dp_pk_value, "
            f"'Conflicting duplicate primary key (distinct non-key values)' AS __dp_conflict_reason, "
            f"{json_snapshot_sql} AS __dp_source_values_json, * "
            f"FROM pk_groups WHERE __dp_pk_cnt > 1 ORDER BY {row_id}"
        )
        conflicting_key_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(conflict_candidate_table)}").fetchone()[0] or 0)
        if conflicting_key_rows > 0:
            conflicting_key_distinct_keys = int(
                con.execute(f"SELECT COUNT(DISTINCT __dp_pk_value) FROM {qi(conflict_candidate_table)}").fetchone()[0] or 0
            )
            pk_conflict_table = conflict_candidate_table
        else:
            con.execute(f"DROP TABLE IF EXISTS {qi(conflict_candidate_table)}")
        order_clause = "" if raw_rows > 100_000 else f" ORDER BY n.{row_id}"
        con.execute(
            f"CREATE TABLE {qi(clean_table)} AS "
            f"SELECT n.{row_id}, {', '.join('n.' + qi(name) for name in names)} FROM {qi(normalized)} n "
            f"WHERE {keep_predicate} "
            f"AND n.{row_id} NOT IN (SELECT {row_id} FROM {qi(exact_dup_table)}) "
            f"{f'AND n.{row_id} NOT IN (SELECT __dp_source_row_number FROM {qi(conflict_candidate_table)}) ' if conflicting_key_rows > 0 else ''}"
            f"{order_clause}"
        )
    elif "_source_sheet" in names:
        # Only remove row signatures that overlap between sheets. Repeated events
        # within a sheet remain; extra occurrences beyond the first sheet's count
        # also remain because their provenance does not establish a duplicate.
        per_sheet = (
            f"SELECT {dedup_cols}, {qi('_source_sheet')} AS sheet, COUNT(*) AS sheet_rows "
            f"FROM {qi(normalized)} WHERE {keep_predicate} GROUP BY {dedup_cols}, {qi('_source_sheet')}"
        )
        canonical = (
            f"SELECT {dedup_cols}, sheet AS canonical_sheet, sheet_rows AS canonical_rows FROM per_sheet "
            f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {dedup_cols} ORDER BY sheet) = 1"
        )
        row_join = " AND ".join(f"r.{qi(name)} IS NOT DISTINCT FROM c.{qi(name)}" for name in dedup_names)
        overlaps = (
            f"WITH per_sheet AS ({per_sheet}), canonical AS ({canonical}), ranked AS ("
            f"SELECT {row_id} AS source_row, {qi('_source_sheet')} AS sheet, "
            f"ROW_NUMBER() OVER (PARTITION BY {dedup_cols}, {qi('_source_sheet')} ORDER BY {row_id}) AS occurrence, "
            f"{dedup_cols} FROM {qi(normalized)} WHERE {keep_predicate}) "
            f"SELECT r.source_row FROM ranked r JOIN canonical c ON {row_join} "
            f"WHERE r.sheet <> c.canonical_sheet AND r.occurrence <= c.canonical_rows"
        )
        duplicate_rows = int(con.execute(f"SELECT COUNT(*) FROM ({overlaps}) overlapping_rows").fetchone()[0] or 0)
        cross_sheet_duplicates = duplicate_rows
        con.execute(
            f"CREATE TABLE {qi(clean_table)} AS SELECT {row_id}, {data_cols} FROM {qi(normalized)} "
            f"WHERE {keep_predicate} AND {row_id} NOT IN ({overlaps}) ORDER BY {row_id}"
        )
        exact_duplicate_rows_detected = duplicate_rows
    else:
        # Always measure exact full-row duplicates across ALL tables regardless of row count.
        exact_duplicate_rows_detected = 0
        if dedup_names:
            try:
                exact_duplicate_rows_detected = int(
                    con.execute(
                        f"SELECT COALESCE(SUM(cnt - 1), 0) FROM ("
                        f"SELECT COUNT(*) AS cnt FROM {qi(normalized)} "
                        f"WHERE {keep_predicate} GROUP BY {dedup_cols} HAVING COUNT(*) > 1)"
                    ).fetchone()[0] or 0
                )
            except Exception:
                exact_duplicate_rows_detected = 0
        col_cf = {n.casefold() for n in dedup_names}
        raw_cf = raw_table.casefold()
        has_geo_lookup_cols = (
            {"geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"}.issubset(col_cf)
            or (
                any(k in raw_cf for k in ("geolocation", "zip_lookup", "postal_lookup"))
                and any("lat" in c for c in col_cf)
                and any(k in c for c in col_cf for k in ("lng", "lon"))
            )
        )
        if has_geo_lookup_cols and dedup_names:
            con.execute(
                f"CREATE TABLE {qi(clean_table)} AS "
                f"SELECT MIN({row_id}) AS {row_id}, {dedup_cols} "
                f"FROM {qi(normalized)} WHERE {keep_predicate} "
                f"GROUP BY {dedup_cols}"
            )
        else:
            # Without a declared row-level key on an event/transaction table, identical rows
            # can be legitimate repeated POS scans or sensor readings; retain them while
            # reporting exact_duplicate_rows_detected honestly in DQ telemetry.
            order_clause = "" if raw_rows > 100_000 else f" ORDER BY {row_id}"
            con.execute(
                f"CREATE TABLE {qi(clean_table)} AS SELECT {row_id}, {data_cols} FROM {qi(normalized)} "
                f"WHERE {keep_predicate}{order_clause}"
            )

    clean_columns = columns_for(con, clean_table)
    # Nulls remain explicit in the canonical table; downstream aggregates report
    # their observed non-null population rather than fabricating replacements.
    imputation_checks: list[dict[str, Any]] = []
    cleaned_rows = int(
        con.execute(f"SELECT COUNT(*) FROM {qi(clean_table)}").fetchone()[0]
    )
    if (explicit_key_cols or (not explicit_key_cols and "_source_sheet" not in names and raw_rows - empty_rows > cleaned_rows)) and "_source_sheet" not in names:
        if explicit_key_cols:
            duplicate_rows = max(0, (raw_rows - empty_rows - conflicting_key_rows) - cleaned_rows)
        else:
            duplicate_rows = max(0, (raw_rows - empty_rows) - cleaned_rows)
        within_sheet_duplicates = duplicate_rows
    if explicit_key_cols and "_source_sheet" not in names:
        exact_duplicate_rows_detected = duplicate_rows
    elif "_source_sheet" not in names:
        exact_duplicate_rows_detected = max(int(locals().get("exact_duplicate_rows_detected", 0) or 0), duplicate_rows)

    null_sql = ", ".join(
        f'COUNT(*) FILTER (WHERE "{name.replace(chr(34), chr(34)*2)}" IS NULL)'
        for name in names
    )
    before_nulls = con.execute(
        f"SELECT {null_sql} FROM {qi(normalized)}"
    ).fetchone()
    after_nulls = con.execute(
        f"SELECT {null_sql} FROM {qi(clean_table)}"
    ).fetchone()

    dropped_samples = (
        con.execute(
            f"SELECT {row_id} FROM {qi(normalized)} WHERE {all_null} "
            f"ORDER BY {row_id} LIMIT 100"
        ).fetchall()
        if empty_rows > 0
        else []
    )

    curr_col = "__agent_row_currency" if "__agent_row_currency" in names else existing_curr_col
    detected_currencies: list[str] = []
    mixed_currency_detected = False
    raw_currency_partitions: list[dict[str, Any]] = []
    if curr_col and curr_col in names:
        c_ref = qi(curr_col)
        curr_rows = con.execute(
            f"SELECT UPPER(TRIM(CAST({c_ref} AS VARCHAR))) AS c, COUNT(*) AS cnt "
            f"FROM {qi(normalized)} WHERE NULLIF(TRIM(CAST({c_ref} AS VARCHAR)), '') IS NOT NULL "
            f"GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 25"
        ).fetchall()
        detected_currencies = [str(r[0]).upper() for r in curr_rows if r[0]]
        if len(detected_currencies) > 1:
            mixed_currency_detected = True

    metric_reconciliation = None
    reconcile_metric: str | None = revenue_name if revenue_name else None
    if reconcile_metric is None and any(
        _numeric_type(str(c["type"]))
        and not key_like(str(c["name"]))
        and not re.search(r"(?:^|_)(?:lat|lng|lon|latitude|longitude|zip|postal|year|month|day)(?:$|_)", str(c["name"]), re.I)
        for c in clean_columns
        if not str(c["name"]).startswith("__agent_")
    ):
        explicit_metric = getattr(_raw_profile, "primary_metric", None) if _raw_profile is not None else None
        if not (explicit_metric and explicit_metric in names):
            exclude_cols = ", ".join(qi(c) for c in ("__agent_source_row__", "__agent_row_currency") if c in names or c == "__agent_source_row__")
            metric_sample = con.execute(f"SELECT * EXCLUDE ({exclude_cols}) FROM {qi(clean_table)} LIMIT 5000").fetchdf()
            metric_profile = profile_dataset(metric_sample, source_name=clean_table)
            explicit_metric = metric_profile.primary_metric
        if explicit_metric and explicit_metric in names:
            reconcile_metric = explicit_metric

    if reconcile_metric and reconcile_metric in names:
        m_ref = f"TRY_CAST({qi(reconcile_metric)} AS DOUBLE)"
        raw_total = con.execute(f"SELECT SUM({m_ref}) FROM {qi(normalized)}").fetchone()[0]
        clean_total = con.execute(f"SELECT SUM({m_ref}) FROM {qi(clean_table)}").fetchone()[0]
        blank_removed_total = con.execute(
            f"SELECT COALESCE(SUM({m_ref}), 0.0) FROM {qi(normalized)} WHERE NOT ({keep_predicate})"
        ).fetchone()[0]
        exact_dup_removed_total = 0.0
        if explicit_key_cols:
            exact_dup_removed_total = float(
                con.execute(f"SELECT COALESCE(SUM({m_ref}), 0.0) FROM {qi(exact_dup_table)}").fetchone()[0] or 0.0
            )
        elif duplicate_rows > 0:
            nonblank_total = float(
                con.execute(f"SELECT COALESCE(SUM({m_ref}), 0.0) FROM {qi(normalized)} WHERE {keep_predicate}").fetchone()[0] or 0.0
            )
            exact_dup_removed_total = nonblank_total - float(clean_total or 0.0)
        conflict_removed_total = 0.0
        if pk_conflict_table:
            conflict_removed_total = float(
                con.execute(f"SELECT COALESCE(SUM({m_ref}), 0.0) FROM {qi(pk_conflict_table)}").fetchone()[0] or 0.0
            )
        if mixed_currency_detected and curr_col:
            c_expr = f"COALESCE(NULLIF(UPPER(TRIM(CAST({qi(curr_col)} AS VARCHAR))), ''), 'UNSPECIFIED')"
            norm_by_c = {
                str(r[0]): (float(r[1] or 0.0), float(r[2] or 0.0), int(r[3] or 0))
                for r in con.execute(
                    f"SELECT {c_expr}, COALESCE(SUM({m_ref}), 0.0), "
                    f"COALESCE(SUM({m_ref}) FILTER (WHERE NOT ({keep_predicate})), 0.0), COUNT(*) "
                    f"FROM {qi(normalized)} GROUP BY 1"
                ).fetchall()
            }
            clean_by_c = {
                str(r[0]): (float(r[1] or 0.0), int(r[2] or 0))
                for r in con.execute(
                    f"SELECT {c_expr}, COALESCE(SUM({m_ref}), 0.0), COUNT(*) FROM {qi(clean_table)} GROUP BY 1"
                ).fetchall()
            }
            dup_by_c: dict[str, float] = {}
            if explicit_key_cols:
                dup_by_c = {
                    str(r[0]): float(r[1] or 0.0)
                    for r in con.execute(f"SELECT {c_expr}, COALESCE(SUM({m_ref}), 0.0) FROM {qi(exact_dup_table)} GROUP BY 1").fetchall()
                }
            conf_by_c: dict[str, float] = {}
            if pk_conflict_table:
                conf_by_c = {
                    str(r[0]): float(r[1] or 0.0)
                    for r in con.execute(f"SELECT {c_expr}, COALESCE(SUM({m_ref}), 0.0) FROM {qi(pk_conflict_table)} GROUP BY 1").fetchall()
                }
            for code in sorted(set(norm_by_c) | set(clean_by_c) | set(dup_by_c) | set(conf_by_c)):
                r_tot, b_rem, r_cnt = norm_by_c.get(code, (0.0, 0.0, 0))
                c_tot, c_cnt = clean_by_c.get(code, (0.0, 0))
                d_rem = dup_by_c.get(code, 0.0)
                cf_rem = conf_by_c.get(code, 0.0)
                raw_currency_partitions.append({
                    "currency_code": code,
                    "metric": reconcile_metric,
                    "raw_rows": int(r_cnt),
                    "cleaned_rows": int(c_cnt),
                    "raw_total": json_safe(r_tot),
                    "blank_sparse_removed": json_safe(b_rem),
                    "exact_duplicate_removed": json_safe(d_rem),
                    "conflict_quarantined": json_safe(cf_rem),
                    "cleaned_total": json_safe(c_tot),
                })
        metric_reconciliation = {
            "metric": reconcile_metric,
            "normalized_total": None if mixed_currency_detected else json_safe(raw_total),
            "cleaned_total": None if mixed_currency_detected else json_safe(clean_total),
            "difference": None if mixed_currency_detected else json_safe(float(clean_total or 0) - float(raw_total or 0)),
            "blank_sparse_metric_removed": None if mixed_currency_detected else json_safe(blank_removed_total),
            "exact_duplicate_metric_removed": None if mixed_currency_detected else json_safe(exact_dup_removed_total),
            "conflict_quarantined_metric_value": None if mixed_currency_detected else json_safe(conflict_removed_total),
            "rows_before": raw_rows,
            "rows_after": cleaned_rows,
            "excluded_rows": max(0, raw_rows - cleaned_rows),
            "conflicting_key_rows": conflicting_key_rows,
            "conflict_quarantine_logged": True,
            "mixed_currency": mixed_currency_detected,
            "currencies": detected_currencies,
            "currency_partitions": raw_currency_partitions,
            "interpretation": (
                f"Mixed currencies detected ({', '.join(detected_currencies)}); totals partitioned strictly by currency without cross-currency aggregation."
                if mixed_currency_detected
                else (
                    "Derived revenue metric; differences reflect blank/duplicate/conflict cleaning removals and are conserved cleanly."
                    if revenue_name
                    else "Explicit profiled source metric; differences reflect blank/duplicate/conflict cleaning removals and are conserved cleanly."
                )
            ),
        }
    if explicit_key_cols:
        con.execute(f"DROP TABLE IF EXISTS {qi(exact_dup_table)}")
    return {
        "columns": clean_columns,
        "domain": domain,
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "empty_rows_removed": empty_rows,
        "sparse_rows_removed": 0,
        "_sparse_rows_observed": sparse_rows_observed,
        "duplicate_rows_removed": duplicate_rows,
        "conflicting_key_rows": conflicting_key_rows,
        "conflicting_key_distinct_keys": conflicting_key_distinct_keys,
        "pk_conflict_table": pk_conflict_table,
        "explicit_key_columns": explicit_key_cols,
        "exact_duplicate_rows_detected": int(locals().get("exact_duplicate_rows_detected", duplicate_rows) or duplicate_rows),
        "cross_sheet_duplicate_rows_removed": cross_sheet_duplicates,
        "within_sheet_duplicate_rows_removed": within_sheet_duplicates,
        "revenue_class_column": revenue_class_name if stock_code else None,
        "special_code_source_column": stock_code,
        "value_standardizations": value_standardizations,
        "retention": cleaned_rows / raw_rows if raw_rows else 1.0,
        "before_null_counts": {
            names[i]: int(before_nulls[i]) for i in range(len(names))
        },
        "after_null_counts": {
            names[i]: int(after_nulls[i]) for i in range(len(names))
        },
        "empty_row_number_samples": [
            int(row[0]) for row in dropped_samples
        ],
        "source_row_column": "__agent_source_row__",
        "data_columns": names,
        "timestamp_checks": timestamp_checks,
        "numeric_cast_checks": numeric_cast_checks,
        "nonfinite_numeric_checks": nonfinite_numeric_checks,
        "imputation_checks": imputation_checks,
        "raw_currency_hints": raw_currency_hints,
        "currency_column": curr_col,
        "mixed_currency_detected": mixed_currency_detected,
        "detected_currencies": detected_currencies,
        "metric_definition": metric_definition,
        "metric_reconciliation": metric_reconciliation,
        "cryptic_unmapped_columns": [
            str(cp.name) for cp in (_raw_profile.columns if _raw_profile is not None else ())
            if getattr(cp, "requires_data_dictionary", False)
        ],
    }


def _batch_column_profile_stats(
    con: Any,
    table: str,
    columns: list[dict[str, str]],
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Compute exact per-column profile aggregates in one DuckDB scan per table."""
    expressions = ["COUNT(*)"]
    offsets: dict[str, dict[str, int | None]] = {}
    for column in columns:
        name, dtype = str(column["name"]), str(column.get("type", ""))
        col = qi(name)
        upper_type = dtype.upper()
        numeric_type = any(token in upper_type for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT"))
        textual_type = upper_type.startswith(("VARCHAR", "STRING", "TEXT", "CHAR"))
        comparable_type = numeric_type or textual_type or any(token in upper_type for token in ("DATE", "TIME", "TIMESTAMP", "BOOL"))
        stat_col = col if comparable_type else f"CAST({col} AS VARCHAR)"
        entry: dict[str, int | None] = {}
        for key, expression in (
            ("non_null", f"COUNT({col})"),
            ("distinct", f"COUNT(DISTINCT {col})"),
            ("min", f"MIN({stat_col})"),
            ("max", f"MAX({stat_col})"),
        ):
            entry[key] = len(expressions)
            expressions.append(expression)
        if numeric_type:
            entry["mean"] = len(expressions)
            expressions.append(f"AVG({col})")
            entry["median"] = len(expressions)
            expressions.append(f"quantile_cont({col}, 0.5)")
        if classify_column_role(name, dtype=dtype) == "free_text":
            text = f"CAST({col} AS VARCHAR)"
            entry["average_length"] = len(expressions)
            expressions.append(f"AVG(LENGTH({text}))")
            entry["median_length"] = len(expressions)
            expressions.append(f"quantile_cont(LENGTH({text}), 0.5)")
            entry["max_length"] = len(expressions)
            expressions.append(f"MAX(LENGTH({text}))")
            entry["replacement_character_rows"] = len(expressions)
            expressions.append(f"COUNT(*) FILTER (WHERE contains({text}, '�'))")
            entry["control_character_rows"] = len(expressions)
            expressions.append(f"COUNT(*) FILTER (WHERE regexp_matches({text}, '[[:cntrl:]]'))")
        offsets[name] = entry

    row = con.execute(f"SELECT {', '.join(expressions)} FROM {qi(table)}").fetchone() or ()
    row_count = int(row[0] or 0)
    result: dict[str, dict[str, Any]] = {}
    for name, positions in offsets.items():
        result[name] = {key: row[position] for key, position in positions.items()}
        result[name]["rows"] = row_count
    return row_count, result


def column_profile(
    con: Any,
    table: str,
    column: dict[str, str],
    *,
    profile_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    name = str(column["name"])
    col = qi(name)
    if profile_stats is None:
        _rows, stats_by_name = _batch_column_profile_stats(con, table, [column])
        profile_stats = stats_by_name[name]
    rows = int(profile_stats.get("rows", 0) or 0)
    non_null = int(profile_stats.get("non_null", 0) or 0)
    distinct_count = int(profile_stats.get("distinct", 0) or 0)
    minimum, maximum = profile_stats.get("min"), profile_stats.get("max")
    role_values = None
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    if "status" in normalized or "state" in normalized:
        role_values = [row[0] for row in con.execute(
            f"SELECT DISTINCT CAST({col} AS VARCHAR) FROM {qi(table)} WHERE {col} IS NOT NULL LIMIT 100"
        ).fetchall()]
    semantic_role = classify_column_role(name, role_values, str(column["type"]))
    text_profile = None
    if semantic_role == "free_text":
        text_profile = {
            "average_length": float(profile_stats["average_length"]) if profile_stats.get("average_length") is not None else None,
            "median_length": float(profile_stats["median_length"]) if profile_stats.get("median_length") is not None else None,
            "max_length": int(profile_stats.get("max_length") or 0),
            "replacement_character_rows": int(profile_stats.get("replacement_character_rows") or 0),
            "control_character_rows": int(profile_stats.get("control_character_rows") or 0),
        }

    numeric_type = any(
        token in str(column["type"]).upper()
        for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")
    )
    normalized_name = re.sub(r"[^a-z0-9]", "", name.casefold())
    name_tokens = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
    if distinct_count > 1_000 and semantic_role in {"categorical", "business_segment", "numeric_measure"}:
        unique_ratio = distinct_count / max(non_null, 1)
        identifier_tokens = {"id", "key", "code", "invoice", "order", "transaction", "reference", "number", "uuid", "guid"}
        if name_tokens.intersection(identifier_tokens) or unique_ratio >= 0.9:
            semantic_role = "identifier"
    metric_tokens = {"revenue", "sales", "amount", "quantity", "qty", "units", "price", "cost", "spend", "profit", "balance", "value", "count", "volume"}
    has_explicit_key = normalized_name.endswith(("id", "key", "code", "uuid", "guid"))
    if numeric_type and semantic_role == "identifier" and name_tokens.intersection(metric_tokens) and not has_explicit_key:
        semantic_role = "numeric_measure"
    additive: bool | None = None
    if numeric_type:
        non_additive_tokens = {"price", "rate", "ratio", "percent", "percentage", "average", "avg", "mean", "score", "index", "margin"}
        additive = semantic_role == "numeric_measure" and not bool(name_tokens.intersection(non_additive_tokens)) and not any(
            token in normalized_name for token in ("unitprice", "unitcost", "conversionrate", "percent", "percentage")
        )
    mean = profile_stats.get("mean") if numeric_type else None
    median = profile_stats.get("median") if numeric_type else None

    # Never publish raw PII through the profile (an email column's alphabetical min/max IS an email).
    pii_samples: list[str] | None = None
    if str(column.get("type", "")).upper().startswith(("VARCHAR", "STRING", "TEXT", "CHAR")) and non_null:
        pii_samples = [r[0] for r in con.execute(
            f"SELECT CAST({col} AS VARCHAR) FROM {qi(table)} WHERE {col} IS NOT NULL LIMIT 500").fetchall()]
    minimum, maximum, mean, median, pii_redacted = redact_profile_stats(name, str(column["type"]), minimum, maximum, mean, median, pii_samples)
    return {
        "name": name,
        "type": column["type"],
        "rows": rows,
        "null_count": rows - non_null,
        "null_percent": float(round((rows - non_null) * 100 / rows, 2)) if rows else 0.0,
        "distinct_count": distinct_count,
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "median": median,
        "semantic_role": semantic_role,
        "additive": additive,
        "text_profile": text_profile,
        **({"pii_redacted": True} if pii_redacted else {}),
    }


def _retention_payload_from_duckdb(con: Any, base: str) -> tuple[dict[str, Any], int]:
    """Build the cohort matrix from bounded cohort-month aggregates, never customer rows."""
    activity_cte = f"""
        WITH base AS ({base}), activity AS (
            SELECT customer_value, DATE_TRUNC('month', event_date) AS activity_month
            FROM base
            WHERE customer_value IS NOT NULL AND event_date IS NOT NULL
            GROUP BY customer_value, activity_month
        ), cohorts AS (
            SELECT customer_value, MIN(activity_month) AS cohort_month
            FROM activity GROUP BY customer_value
        )
    """
    size_rows = con.execute(
        activity_cte + "SELECT cohort_month, COUNT(*) FROM cohorts GROUP BY 1 ORDER BY 1"
    ).fetchall()
    if not size_rows:
        return ({
            "method": "unique customers active by calendar month from first observed purchase",
            "month_columns": [f"M{month}" for month in range(13)],
            "cohorts": [],
            "benchmarks": {"month_1": None, "month_1_excluding_opening_cohort": None, "month_3": None},
            "left_censored_opening_cohort": None,
        }, 0)

    observed_rows = con.execute(
        activity_cte + """
        SELECT c.cohort_month,
               DATE_DIFF('month', c.cohort_month, a.activity_month) AS month_index,
               COUNT(*) AS active_customers
        FROM activity a JOIN cohorts c USING (customer_value)
        WHERE DATE_DIFF('month', c.cohort_month, a.activity_month) BETWEEN 0 AND 12
        GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).fetchall()
    cohort_sizes = {
        pd.Period(pd.Timestamp(month), freq="M"): int(count)
        for month, count in size_rows
    }
    observed = {
        (pd.Period(pd.Timestamp(month), freq="M"), int(index)): int(count)
        for month, index, count in observed_rows
    }
    latest_month = max(cohort_month + max(
        (index for month, index in observed if month == cohort_month), default=0
    ) for cohort_month in cohort_sizes)
    latest_ordinal = latest_month.year * 12 + latest_month.month
    ordered_cohorts = sorted(cohort_sizes)
    active_by_cohort: dict[Any, dict[int, int]] = {}
    cohort_rows = []
    for cohort_month in ordered_cohorts:
        cohort_ordinal = cohort_month.year * 12 + cohort_month.month
        cohort_size = cohort_sizes[cohort_month]
        available_age = min(12, max(0, latest_ordinal - cohort_ordinal))
        active_counts: dict[int, int] = {}
        active_customers: dict[str, int | None] = {}
        retention_pct: dict[str, float | None] = {}
        for month_index in range(13):
            key = f"M{month_index}"
            if month_index > available_age:
                active_customers[key] = None
                retention_pct[key] = None
            else:
                count = observed.get((cohort_month, month_index), 0)
                active_counts[month_index] = count
                active_customers[key] = count
                retention_pct[key] = round(count / cohort_size * 100, 2) if cohort_size else None
        active_by_cohort[cohort_month] = active_counts
        cohort_rows.append({
            "cohort_month": str(cohort_month),
            "cohort_size": cohort_size,
            "active_customers": active_customers,
            "retention_pct": retention_pct,
        })

    opening_cohort = ordered_cohorts[0]
    max_cohort_size = max(cohort_sizes.values()) if cohort_sizes else 0
    min_cohort_threshold = 30 if max_cohort_size >= 30 else 1

    def benchmark(month_index: int, *, exclude_opening: bool = False) -> dict[str, Any]:
        eligible = [
            cohort for cohort in ordered_cohorts
            if cohort.year * 12 + cohort.month + month_index <= latest_ordinal
            and cohort_sizes.get(cohort, 0) >= min_cohort_threshold
            and not (exclude_opening and cohort == opening_cohort)
        ]
        denominator = sum(cohort_sizes[cohort] for cohort in eligible)
        numerator = sum(active_by_cohort.get(cohort, {}).get(month_index, 0) for cohort in eligible)
        return {
            "retention_pct": round(numerator / denominator * 100, 2) if denominator else None,
            "active_customers": int(numerator),
            "eligible_customers": int(denominator),
            "eligible_cohort_count": int(len(eligible)),
            "reason": None if denominator else f"No complete non-sparse cohort has {month_index}-month follow-up.",
        }

    adjusted_month_one = benchmark(1, exclude_opening=True)
    if not adjusted_month_one["eligible_customers"]:
        adjusted_month_one["reason"] = "No non-opening cohort has complete one-month follow-up."
    payload = {
        "method": "unique customers active by calendar month from first observed purchase",
        "month_columns": [f"M{month}" for month in range(13)],
        "cohorts": cohort_rows,
        "benchmarks": {
            "month_1": benchmark(1),
            "month_1_excluding_opening_cohort": adjusted_month_one,
            "month_3": benchmark(3),
        },
        "left_censored_opening_cohort": str(opening_cohort),
        "latest_observed_month": str(latest_month),
    }
    return payload, sum(cohort_sizes.values())


def _cohort_rfm_from_duckdb(
    con: Any,
    table: str,
    columns: list[dict[str, Any]],
    customer_column: str,
    date_column: str,
    metric_column: str,
    order_column: str | None,
    semantic_profile: dict[str, Any],
    metric_verification: dict[str, Any] | None,
    metric_definition: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the full-population cohort/RFM payload from DuckDB customer aggregates."""
    definition = metric_definition or {}
    profile = semantic_profile or {}
    result: dict[str, Any] = {
        "module": "cohort_rfm", "schema_version": 1, "status": "skipped", "reason": None,
        "columns": {"customer_id": customer_column, "date": date_column, "monetary": metric_column, "transaction_id": order_column},
        "data_quality": {}, "verification": metric_verification, "rfm": None, "retention": None,
    }

    audit = metric_verification or {}
    if isinstance(audit, dict) and "reportable" not in audit and "metric_name" not in audit:
        candidate = audit.get(profile.get("primary_metric"))
        if isinstance(candidate, dict) and "reportable" in candidate:
            audit = candidate
    available_columns = {str(column.get("name")) for column in columns}
    selection = verified_primary_metric(profile, audit, available_columns=available_columns)
    if selection.get("reportable") is False:
        result.update(status="blocked", reason=selection.get("block_reason") or "The verified primary metric is hard-blocked.", metric_block=selection.get("block_reason"))
        result["verification"] = audit
        return result

    profile_columns = {str(item.get("name")): item for item in profile.get("columns", []) if isinstance(item, dict)}
    profile_metrics = {str(item.get("column")): item for item in profile.get("metrics", []) if isinstance(item, dict)}
    unit = (profile_columns.get(metric_column, {}).get("unit")
            or profile_metrics.get(metric_column, {}).get("unit")
            or definition.get("result_unit"))
    if not (unit in {"currency", "monetary_unspecified"} or (str(unit or "").startswith("currency:") and str(unit or "") != "currency:MIXED")):
        result.update(
            status="blocked",
            reason=f"RFM monetary analysis is blocked: verified primary metric {metric_column!r} has unverified currency units ({unit or 'unknown'}).",
            metric_block=f"Verified primary metric {metric_column!r} has unverified currency units ({unit or 'unknown'}).",
        )
        result["verification"] = verify_metric(MetricEvidence(
            metric_name=metric_column, value=None, unit=str(unit or "unknown"),
            expected_unit="currency", units_compatible=False,
        )).to_dict()
        return result

    type_by_name = {str(column.get("name")): str(column.get("type", "")) for column in columns}
    date_q, customer_q, metric_q = qi(date_column), qi(customer_column), qi(metric_column)
    date_expr = date_q if any(token in type_by_name.get(date_column, "").upper() for token in ("DATE", "TIME", "TIMESTAMP")) else f"TRY_CAST({date_q} AS TIMESTAMP)"
    metric_expr = metric_q if any(token in type_by_name.get(metric_column, "").upper() for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")) else f"TRY_CAST({metric_q} AS DOUBLE)"
    order_q = qi(order_column) if order_column else None
    base = (
        f"SELECT {customer_q} AS customer_value, CAST({date_expr} AS TIMESTAMP) AS event_date, "
        f"CAST({metric_expr} AS DOUBLE) AS amount_value"
        + (f", {order_q} AS transaction_value" if order_q else "")
        + f" FROM {qi(table)}"
    )
    summary_sql = f"""
        WITH base AS ({base})
        SELECT COUNT(*) AS input_rows,
               COUNT(*) FILTER (WHERE customer_value IS NULL) AS missing_customer_rows,
               COUNT(DISTINCT customer_value) AS identified_customers,
               SUM(CASE WHEN customer_value IS NULL AND amount_value IS NOT NULL AND isfinite(amount_value) THEN amount_value END) AS missing_customer_revenue,
               SUM(CASE WHEN amount_value IS NOT NULL AND isfinite(amount_value) THEN amount_value END) AS total_revenue,
               COUNT(*) FILTER (WHERE customer_value IS NOT NULL AND event_date IS NOT NULL) AS valid_customer_date_rows,
               COUNT(*) FILTER (WHERE customer_value IS NOT NULL AND event_date IS NOT NULL AND amount_value IS NOT NULL AND isfinite(amount_value)) AS valid_monetary_rows,
               COUNT(*) FILTER (WHERE customer_value IS NOT NULL AND event_date IS NULL) AS invalid_customer_dates,
               COUNT(*) FILTER (WHERE customer_value IS NOT NULL AND event_date IS NOT NULL AND (amount_value IS NULL OR NOT isfinite(amount_value))) AS invalid_customer_metrics
        FROM base
    """
    summary_row = con.execute(summary_sql).fetchone() or (0,) * 9
    (input_rows, missing_customer_rows, identified_customers, missing_customer_revenue, total_revenue,
     valid_rows, valid_monetary_rows, invalid_dates, invalid_metrics) = summary_row
    input_rows = int(input_rows or 0)
    missing_customer_rows = int(missing_customer_rows or 0)
    identified_customers = int(identified_customers or 0)
    valid_rows = int(valid_rows or 0)
    valid_monetary_rows = int(valid_monetary_rows or 0)
    invalid_dates, invalid_metrics = int(invalid_dates or 0), int(invalid_metrics or 0)
    missing_rate = missing_customer_rows / max(1, input_rows)
    missing_customer_revenue = float(missing_customer_revenue) if missing_customer_revenue is not None and math.isfinite(float(missing_customer_revenue)) else None
    total_revenue = float(total_revenue) if total_revenue is not None and math.isfinite(float(total_revenue)) else None
    missing_revenue_rate = missing_customer_revenue / total_revenue if missing_customer_revenue is not None and total_revenue not in (None, 0.0) else None
    result["data_quality"] = {
        "input_rows": input_rows,
        "rows_missing_customer_id": missing_customer_rows,
        "missing_customer_id_rate": round(missing_rate, 6),
        "distinct_identified_customers": identified_customers,
        "revenue_missing_customer_id": missing_customer_revenue,
        "missing_customer_revenue_rate": round(missing_revenue_rate, 6) if missing_revenue_rate is not None else None,
        "total_revenue": total_revenue,
        "monetary_unit": unit,
        "metric_formula": definition.get("exact_expression"),
    }
    if identified_customers < 100:
        reason = f"RFM is blocked because only {identified_customers:,} distinct non-null customer IDs are available; at least 100 are required for stable segmentation."
        result.update(status="blocked", reason=reason, metric_block=reason)
        return result
    if valid_rows == 0 or valid_monetary_rows == 0:
        result["reason"] = "No rows have valid customer, date, and monetary values."
        result["data_quality"].update(valid_customer_date_rows=valid_rows, valid_monetary_rows=valid_monetary_rows)
        return result

    # A transaction field is only used when it has at least two non-null values, matching
    # RFMMart._infer_transaction_column. Missing IDs still count as one transaction per row.
    transaction_column = order_column
    if transaction_column:
        tx_stats = con.execute(
            f"SELECT COUNT({order_q}), COUNT(DISTINCT CAST({order_q} AS VARCHAR)) FROM {qi(table)}"
        ).fetchone()
        if not tx_stats or int(tx_stats[0] or 0) == 0 or int(tx_stats[1] or 0) < 2:
            transaction_column = None
            order_q = None
    if transaction_column:
        frequency_expr = f"COUNT(DISTINCT CAST(transaction_value AS VARCHAR)) + COUNT(*) FILTER (WHERE transaction_value IS NULL)"
        frequency_basis = f"distinct values in {transaction_column}; rows with missing transaction IDs counted individually"
    else:
        frequency_expr = "COUNT(*)"
        frequency_basis = "valid customer/date rows because no transaction ID was inferred"

    customer_ctes = f"""
        WITH base AS ({base}),
        customer_orders AS (
            SELECT customer_value, MAX(event_date) AS latest_date,
                   {frequency_expr} AS frequency,
                   SUM(CASE WHEN amount_value IS NOT NULL AND isfinite(amount_value) THEN amount_value END) AS monetary,
                   COUNT(*) FILTER (WHERE amount_value IS NOT NULL AND isfinite(amount_value)) AS valid_amount_rows
            FROM base
            WHERE customer_value IS NOT NULL AND event_date IS NOT NULL
            GROUP BY customer_value
        ), eligible_customers AS (
            SELECT customer_value, latest_date, frequency, COALESCE(monetary, 0.0) AS monetary
            FROM customer_orders WHERE valid_amount_rows > 0
        ), latest_reference AS (
            SELECT DATE_TRUNC('day', MAX(latest_date)) + INTERVAL '1 day' AS reference_date
            FROM eligible_customers
        ), recency_values AS (
            SELECT customer_value, latest_date, frequency, monetary,
                   CAST(FLOOR(DATE_DIFF('microsecond', latest_date, reference_date) / 86400000000.0) AS BIGINT) AS recency
            FROM eligible_customers CROSS JOIN latest_reference
        ), ranked_values AS (
            SELECT *,
                   RANK() OVER (ORDER BY recency) AS r_rank,
                   COUNT(*) OVER (PARTITION BY recency) AS r_ties,
                   RANK() OVER (ORDER BY frequency) AS f_rank,
                   COUNT(*) OVER (PARTITION BY frequency) AS f_ties,
                   RANK() OVER (ORDER BY monetary) AS m_rank,
                   COUNT(*) OVER (PARTITION BY monetary) AS m_ties,
                   COUNT(*) OVER () AS population,
                   MIN(recency) OVER () AS min_recency, MAX(recency) OVER () AS max_recency,
                   MIN(frequency) OVER () AS min_frequency, MAX(frequency) OVER () AS max_frequency,
                   MIN(monetary) OVER () AS min_monetary, MAX(monetary) OVER () AS max_monetary
            FROM recency_values
        ), scored AS (
            SELECT *,
                   CASE WHEN min_recency = max_recency THEN 3 ELSE 6 - CAST(LEAST(5, GREATEST(1, CEIL(((r_rank + (r_ties - 1) / 2.0) / population) * 5))) AS INTEGER) END AS r_score,
                   CASE WHEN frequency >= 4 THEN 5 WHEN frequency = 3 THEN 4 WHEN frequency = 2 THEN 3 ELSE 1 END AS f_score,
                   CASE WHEN min_monetary = max_monetary THEN 3 ELSE CAST(LEAST(5, GREATEST(1, CEIL(((m_rank + (m_ties - 1) / 2.0) / population) * 5))) AS INTEGER) END AS m_score
            FROM ranked_values
        ), segmented AS (
            SELECT *, CASE
                WHEN frequency > 1 AND r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
                WHEN frequency > 1 AND r_score >= 3 AND ((f_score >= 4 AND m_score >= 3) OR f_score >= 4) THEN 'Loyal'
                WHEN frequency <= 1 AND r_score >= 4 AND m_score <= 3 THEN 'New Customers'
                WHEN r_score >= 3 THEN 'Promising'
                WHEN r_score <= 2 AND (frequency > 1 OR m_score >= 4) THEN 'At Risk'
                ELSE 'Hibernating' END AS segment
            FROM scored
        )
    """
    aggregate_rows = con.execute(
        customer_ctes + """
        SELECT segment, COUNT(*) AS customer_count, SUM(frequency) AS orders,
               SUM(monetary) AS monetary_total, AVG(recency) AS average_recency_days,
               AVG(frequency) AS average_frequency_orders, AVG(monetary) AS average_monetary_per_customer,
               AVG(r_score) AS average_r_score, AVG(f_score) AS average_f_score, AVG(m_score) AS average_m_score
        FROM segmented GROUP BY segment
        """
    ).fetchall()
    if not aggregate_rows:
        result["reason"] = "No customers remained after RFM eligibility checks."
        return result
    summary = con.execute(
        customer_ctes + """
        SELECT SUM(customer_count), SUM(orders), SUM(monetary_total), MAX(reference_date)
        FROM (
            SELECT segment, COUNT(*) AS customer_count, SUM(frequency) AS orders,
                   SUM(monetary) AS monetary_total
            FROM segmented GROUP BY segment
        ) totals CROSS JOIN latest_reference
        """
    ).fetchone()
    customer_count, total_orders, total_monetary, latest_date = summary
    customer_count = int(customer_count or 0)
    total_orders = int(total_orders or 0)
    total_monetary = float(total_monetary or 0.0)
    latest_date = pd.Timestamp(latest_date).tz_localize("UTC") if pd.Timestamp(latest_date).tzinfo is None else pd.Timestamp(latest_date).tz_convert("UTC")
    score_rows = con.execute(
        customer_ctes + """
        SELECT 'recency' AS score_type, r_score AS score, COUNT(*) AS customers FROM segmented GROUP BY 1, 2
        UNION ALL
        SELECT 'frequency', f_score, COUNT(*) FROM segmented GROUP BY 1, 2
        UNION ALL
        SELECT 'monetary', m_score, COUNT(*) FROM segmented GROUP BY 1, 2
        """
    ).fetchall()
    score_distribution = {
        score_type: {str(score): 0 for score in range(1, 6)}
        for score_type in ("recency", "frequency", "monetary")
    }
    for score_type, score, count in score_rows:
        score_distribution[str(score_type)][str(int(score))] = int(count)
    segment_rows = []
    for segment in ("Champions", "Loyal", "New Customers", "Promising", "At Risk", "Hibernating"):
        aggregate = next((row for row in aggregate_rows if row[0] == segment), None)
        if aggregate is None:
            count, orders, monetary = 0, 0, 0.0
            averages = (None,) * 6
        else:
            (_name, count, orders, monetary, *averages) = aggregate
            count, orders, monetary = int(count or 0), int(orders or 0), float(monetary or 0.0)
        segment_rows.append({
            "segment": segment, "customer_count": count,
            "customer_share_pct": round(count / customer_count * 100, 2) if customer_count else None,
            "orders": orders, "monetary_total": round(monetary, 2),
            "revenue_share_pct": round(monetary / total_monetary * 100, 2) if total_monetary != 0 else None,
            "average_order_value": round(monetary / orders, 2) if orders else None,
            "average_recency_days": round(float(averages[0]), 2) if count else None,
            "average_frequency_orders": round(float(averages[1]), 2) if count else None,
            "average_monetary_per_customer": round(float(averages[2]), 2) if count else None,
            "average_r_score": round(float(averages[3]), 2) if count else None,
            "average_f_score": round(float(averages[4]), 2) if count else None,
            "average_m_score": round(float(averages[5]), 2) if count else None,
        })

    retention, valid_cohort_customers = _retention_payload_from_duckdb(con, base)
    result.update({
        "status": "ok", "reason": None, "frequency_basis": frequency_basis,
        "data_quality": {
            "input_rows": input_rows,
            "valid_customer_date_rows": valid_rows,
            "valid_monetary_rows": valid_monetary_rows,
            "rows_missing_customer_id": missing_customer_rows,
            "missing_customer_id_rate": round(missing_rate, 6),
            "distinct_identified_customers": identified_customers,
            "revenue_missing_customer_id": missing_customer_revenue,
            "missing_customer_revenue_rate": round(missing_revenue_rate, 6) if missing_revenue_rate is not None else None,
            "total_revenue": total_revenue,
            "rows_with_invalid_date_for_customer": invalid_dates,
            "rows_with_missing_or_invalid_monetary_value": invalid_metrics,
            "rfm_customers": customer_count,
            "cohort_customers": valid_cohort_customers,
        },
        "rfm": {
            "score_scale": {"minimum": 1, "maximum": 5, "recency": "5 is most recent", "frequency": "5 is most frequent", "monetary": "5 is highest monetary value"},
            "segmentation_rules": {
                "Champions": "R >= 4, F >= 4, M >= 4",
                "Loyal": "R >= 3, F >= 4, M >= 3 after Champions",
                "At Risk": "R <= 2 and more than one distinct order or M >= 4",
                "Hibernating": "R <= 2, at most one distinct order, and M <= 3",
                "New/Promising": "All remaining customers not assigned to Champions, Loyal, At Risk, or Hibernating",
            },
            "recency_reference_date": latest_date.isoformat(),
            "summary": {
                "customer_count": customer_count, "order_count": total_orders,
                "monetary_total": round(total_monetary, 2),
                "average_order_value": round(total_monetary / total_orders, 2) if total_orders else None,
                "segment_counts": {row["segment"]: row["customer_count"] for row in segment_rows},
                "score_distribution": score_distribution,
            },
            "segments": segment_rows,
        },
        "retention": retention,
    })
    if valid_rows < input_rows or valid_monetary_rows < valid_rows:
        caveats = []
        if missing_customer_rows:
            revenue_note = (
                f"; excluded revenue was {missing_customer_revenue:,.2f} source-currency units ({missing_revenue_rate:.1%} of total revenue)"
                if missing_revenue_rate is not None else
                f"; excluded revenue was {missing_customer_revenue:,.2f} source-currency units"
                if missing_customer_revenue is not None else
                "; excluded revenue amount is unavailable because no finite metric values were observed"
            )
            caveats.append(
                f"Excluded {missing_customer_rows:,} of {input_rows:,} rows ({missing_rate:.1%}) with missing customer IDs{revenue_note}. "
                f"RFM includes all {identified_customers:,} distinct identified customers."
            )
        if invalid_dates:
            caveats.append(f"Excluded {invalid_dates:,} rows with invalid event dates for identified entities.")
        if invalid_metrics:
            caveats.append(f"Excluded {invalid_metrics:,} rows with missing or invalid primary metric values.")
        result["status"] = "partial"
        result["caveats"] = caveats
        result["reason"] = "Partial cohort coverage: " + (caveats[0] if caveats else "some rows lacked a usable entity, timestamp, or primary metric value.")
    return result


def key_like(name: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    words = re.findall(r"[a-z0-9]+", spaced.casefold())
    normalized = "".join(words)
    if normalized in {
        "id", "fk", "pk", "key", "code", "sku", "customer", "product",
        "order", "account", "store", "employee", "vendor",
    }:
        return True
    if words and (
        words[-1] in {"id", "fk", "pk", "key", "code", "sku", "ref", "uuid", "guid", "identifier"}
        or words[0] in {"fk", "pk"}
        or (len(words) >= 2 and words[-1] in {"no", "num", "number"})
    ):
        return True
    return normalized.endswith(("id", "fk", "key", "code", "uuid", "guid", "categoryname"))


def _explicit_primary_key_columns(names: list[str]) -> list[str]:
    """Return conventional row-level key fields, excluding reusable entity IDs."""
    explicit = {
        "pk", "primarykey", "recordid", "rowid", "eventid", "scanid",
        "readingid", "logid", "lineid", "transactionlineid", "invoiceitemid",
        "recordkey", "eventkey", "txnid", "txnkey", "entryid", "ledgerid",
        "inspectionid", "claimid", "ticketid", "visitid",
    }
    return [
        name for name in names
        if re.sub(r"[^a-z0-9]", "", str(name).casefold()) in explicit
    ]


def detect_joins(
    con: Any,
    fact_name: str,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    *,
    include_blocked: bool = False,
    _cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    fact_table = clean_tables[fact_name]
    fact_columns = profiles[fact_name]["columns"]
    candidates: list[dict[str, Any]] = []
    def normalized(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).casefold())

    def integer_type(dtype: str) -> bool:
        upper = dtype.upper()
        return any(token in upper for token in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT"))

    def compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
        left_type, right_type = str(left.get("type", "")).upper(), str(right.get("type", "")).upper()
        left_string = any(token in left_type for token in ("VARCHAR", "CHAR", "STRING", "TEXT"))
        right_string = any(token in right_type for token in ("VARCHAR", "CHAR", "STRING", "TEXT"))
        return (_numeric_type(left_type) and _numeric_type(right_type)) or (left_string and right_string) or (integer_type(left_type) and right_string) or (integer_type(right_type) and left_string)

    def _key_stem(name: str) -> str:
        text = normalized(name)
        for suffix in ("identifier", "categoryname", "number", "code", "uuid", "guid", "num", "key", "ref", "fk", "pk", "id", "no"):
            if text.endswith(suffix) and len(text) > len(suffix):
                return text[:-len(suffix)]
        return text

    def _table_stem(dim_name: str) -> str:
        table = normalized(dim_name)
        for prefix in ("dimension", "lookup", "dim", "table", "tbl"):
            if table.startswith(prefix) and len(table) > len(prefix):
                table = table[len(prefix):]
                break
        return table

    def _stem_variants(stem: str) -> set[str]:
        variants = {stem}
        if stem.endswith("ies") and len(stem) > 3:
            variants.add(stem[:-3] + "y")
        elif stem.endswith("s") and not stem.endswith("ss") and len(stem) > 2:
            variants.add(stem[:-1])
        else:
            variants.add(stem + "s")
        return {v for v in variants if v}

    def table_name_matches(fk_name: str, dim_name: str) -> bool:
        key = normalized(fk_name)
        if key in {"id", "pk", "fk", "key"}:
            return False
        base = _key_stem(fk_name)
        dim_variants = _stem_variants(_table_stem(dim_name))
        if base in dim_variants:
            return True
        if len(base) >= 3:
            return any(dv.startswith(base) or base.startswith(dv) for dv in dim_variants if len(dv) >= 3)
        return False

    def _stems_affine(fk_col: str, pk_col: str, dim_name: str) -> bool:
        fk_norm, pk_norm = normalized(fk_col), normalized(pk_col)
        if fk_norm == pk_norm:
            return True
        if pk_norm in {"id", "pk", "key", "code"} and table_name_matches(fk_col, dim_name):
            return True
        fk_stem = _key_stem(fk_col)
        pk_stem = _key_stem(pk_col)
        dim_variants = _stem_variants(_table_stem(dim_name))
        fk_variants = _stem_variants(fk_stem)
        pk_variants = _stem_variants(pk_stem)
        if fk_variants & pk_variants:
            return True
        if fk_variants & dim_variants and (pk_variants & dim_variants or pk_norm == "id"):
            return True
        if len(fk_stem) >= 3:
            if any(pv.startswith(fk_stem) or fk_stem.startswith(pv) for pv in pk_variants if len(pv) >= 3):
                return True
            if any(dv.startswith(fk_stem) or fk_stem.startswith(dv) for dv in dim_variants if len(dv) >= 3) and (
                pk_norm == "id" or any(dv.startswith(pk_stem) or pk_stem.startswith(dv) for dv in dim_variants if len(pk_stem) >= 3 and len(dv) >= 3)
            ):
                return True
        return False

    def _entity_conflict(fk_col: str, pk_col: str, dim_name: str) -> bool:
        """Prevent accidental numeric overlap joins between explicitly named different entities."""
        entity_words = ("order", "customer", "product", "item", "seller", "vendor", "supplier", "employee", "patient", "shipment", "warehouse", "store", "segment", "category", "payment", "refund", "invoice", "account", "user")
        fk_l, pk_l, dim_l = fk_col.casefold(), pk_col.casefold(), dim_name.casefold()
        fk_entities = {tok for tok in entity_words if tok in fk_l or tok[:4] in _semantic_words(fk_col)}
        target_entities = {tok for tok in entity_words if tok in pk_l or tok in dim_l}
        return bool(fk_entities and target_entities and not (fk_entities & target_entities))

    def key_expression(alias: str, column: dict[str, Any], peer: dict[str, Any]) -> str:
        value = f"{alias}.{qi(str(column['name']))}"
        dtype, peer_type = str(column.get("type", "")).upper(), str(peer.get("type", "")).upper()
        if integer_type(dtype) and any(token in peer_type for token in ("VARCHAR", "CHAR", "STRING", "TEXT")):
            return f"TRY_CAST(NULLIF(TRIM(CAST({value} AS VARCHAR)), '') AS HUGEINT)"
        if integer_type(peer_type) and any(token in dtype for token in ("VARCHAR", "CHAR", "STRING", "TEXT")):
            return f"TRY_CAST(NULLIF(TRIM(CAST({value} AS VARCHAR)), '') AS HUGEINT)"
        if _numeric_type(dtype):
            return f"TRY_CAST({value} AS DOUBLE)" if any(token in dtype for token in ("FLOAT", "DOUBLE", "REAL", "DECIMAL")) else f"TRY_CAST({value} AS HUGEINT)"
        return f"NULLIF(TRIM(CAST({value} AS VARCHAR)), '')"

    def pair_join(fact_alias: str, dim_alias: str, fact_column: dict[str, Any], dim_column: dict[str, Any]) -> str:
        return f"{key_expression(fact_alias, fact_column, dim_column)} = {key_expression(dim_alias, dim_column, fact_column)}"

    for dim_name, dim_table in clean_tables.items():
        if dim_name == fact_name:
            continue
        dim_columns = profiles[dim_name]["columns"]
        dim_rows = int((profiles.get(dim_name) or {}).get("rows") or 0)
        matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        seen_pair_names: set[tuple[str, str]] = set()
        for fact_column in fact_columns:
            if not key_like(fact_column["name"]):
                continue
            for dim_column in dim_columns:
                if not key_like(dim_column["name"]) or not compatible(fact_column, dim_column):
                    continue
                if _stems_affine(fact_column["name"], dim_column["name"], dim_name):
                    pair_key = (str(fact_column["name"]), str(dim_column["name"]))
                    if pair_key not in seen_pair_names:
                        seen_pair_names.add(pair_key)
                        matched_pairs.append((fact_column, dim_column))

        # Tier-2 content/overlap discovery when key names do not share stem/table affinity
        if not matched_pairs and dim_rows > 0:
            unique_dim_keys = [
                col for col in dim_columns
                if key_like(col["name"])
                and int(col.get("null_count") or 0) == 0
                and int(col.get("distinct_count") or 0) == dim_rows
                and int(col.get("distinct_count") or 0) >= 2
            ]
            for fact_column in fact_columns:
                if not key_like(fact_column["name"]):
                    continue
                for dim_column in unique_dim_keys:
                    if not compatible(fact_column, dim_column):
                        continue
                    if _entity_conflict(str(fact_column["name"]), str(dim_column["name"]), dim_name):
                        continue
                    pair_key = (str(fact_column["name"]), str(dim_column["name"]))
                    if pair_key not in seen_pair_names:
                        seen_pair_names.add(pair_key)
                        matched_pairs.append((fact_column, dim_column))

        col_cache = _cache.setdefault("col", {}) if _cache is not None else None
        overlap_cache = _cache.setdefault("overlap", {}) if _cache is not None else None
        pair_stats: list[dict[str, Any]] = []
        for fact_column, dim_column in matched_pairs:
            predicate = pair_join("f", "d", fact_column, dim_column)
            fact_value = key_expression("f", fact_column, dim_column)
            dim_value = key_expression("d", dim_column, fact_column)
            fact_cache_key = (fact_table, fact_value.replace("f.", "", 1))
            if col_cache is not None and fact_cache_key in col_cache:
                fact_total, fact_non_null, fact_distinct = col_cache[fact_cache_key]
            else:
                fact_total, fact_non_null, fact_distinct = con.execute(
                    f"SELECT COUNT(*), COUNT({fact_value}), COUNT(DISTINCT {fact_value}) FROM {qi(fact_table)} f"
                ).fetchone()
                if col_cache is not None:
                    col_cache[fact_cache_key] = (fact_total, fact_non_null, fact_distinct)
            dim_cache_key = (dim_table, dim_value.replace("d.", "", 1))
            if col_cache is not None and dim_cache_key in col_cache:
                dim_total, dim_non_null, dim_distinct = col_cache[dim_cache_key]
            else:
                dim_total, dim_non_null, dim_distinct = con.execute(
                    f"SELECT COUNT(*), COUNT({dim_value}), COUNT(DISTINCT {dim_value}) FROM {qi(dim_table)} d"
                ).fetchone()
                if col_cache is not None:
                    col_cache[dim_cache_key] = (dim_total, dim_non_null, dim_distinct)
            denominator = int(fact_distinct or 0)
            ov_key = frozenset((fact_cache_key, dim_cache_key))
            if overlap_cache is not None and ov_key in overlap_cache:
                numerator = overlap_cache[ov_key]
            else:
                numerator = int(con.execute(
                    f"SELECT COUNT(DISTINCT {fact_value}) FROM {qi(fact_table)} f JOIN {qi(dim_table)} d ON {predicate}"
                ).fetchone()[0] or 0)
                if overlap_cache is not None:
                    overlap_cache[ov_key] = numerator
            fact_total, dim_total = int(fact_total or 0), int(dim_total or 0)
            fact_unique = int(fact_non_null or 0) > 1 and int(fact_distinct or 0) == int(fact_non_null or 0)
            dim_unique = dim_total > 0 and int(dim_non_null or 0) == dim_total and int(dim_distinct or 0) == dim_total
            dim_non_null_distinct = int(dim_distinct or 0)
            reverse_coverage = numerator / dim_non_null_distinct if dim_non_null_distinct else 0.0
            dim_role = table_model_role(dim_name, dim_columns, fact_name)
            coverage = numerator / denominator if denominator else 0.0
            is_affine = _stems_affine(str(fact_column["name"]), str(dim_column["name"]), dim_name)
            min_coverage = 0.20 if is_affine else (0.50 if any(tok in str(fact_column.get("type", "")).upper() for tok in ("VARCHAR", "CHAR", "STRING", "TEXT")) else 0.80)
            if not is_affine and (not dim_unique or denominator < 2):
                continue
            sparse_child_fact = bool(
                is_affine
                and dim_role == "child_line_item"
                and coverage > 0.0
                and reverse_coverage >= 0.50
            )
            pair_stats.append({
                "fact": fact_column, "dim": dim_column, "fact_rows": fact_total, "dim_rows": dim_total,
                "fact_unique": fact_unique, "dim_unique": dim_unique, "coverage": coverage,
            })
            if (coverage >= min_coverage or sparse_child_fact) and (dim_unique or include_blocked):
                cardinality = "1:1" if fact_unique and dim_unique else "N:1" if dim_unique else "1:N" if fact_unique else "N:M"
                allowed = dim_unique
                candidates.append({
                    "id": f"J{len(candidates) + 1:04d}", "fact_table": fact_name,
                    "fact_column": fact_column["name"], "dimension_table": dim_name,
                    "dimension_column": dim_column["name"], "fact_columns": [fact_column["name"]],
                    "dimension_columns": [dim_column["name"]], "pk_unique_non_null": dim_unique,
                    "fact_key_unique_non_null": fact_unique, "cardinality": cardinality,
                    "join_allowed": allowed,
                    "preaggregation_mode": None if dim_unique else (
                        "aggregate" if table_model_role(dim_name, dim_columns, fact_name) == "child_line_item" else "deduplicate"
                    ),
                    "dimension_role": table_model_role(dim_name, dim_columns, fact_name) if dim_unique else "lookup_many_to_many",
                    "block_reason": None if allowed else (
                        "N:M cardinality may multiply both sides and is blocked."
                        if cardinality == "N:M"
                        else "Dimension key is non-unique, so the fact-grain join could fan out."
                    ),
                    "fact_rows": fact_total, "dimension_rows": dim_total,
                    "pre_join_metric_totals": {}, "post_join_metric_totals": {},
                    "fk_value_coverage": round(coverage, 4),
                })

        composite_pool = [item for item in pair_stats if not item["dim_unique"] and item["coverage"] >= 0.20]
        for left_index in range(len(composite_pool)):
            for right_index in range(left_index + 1, len(composite_pool)):
                selected_pairs = [composite_pool[left_index], composite_pool[right_index]]
                fact_pair = [item["fact"] for item in selected_pairs]
                dim_pair = [item["dim"] for item in selected_pairs]
                if len({item["fact"]["name"] for item in selected_pairs}) != 2 or len({item["dim"]["name"] for item in selected_pairs}) != 2:
                    continue
                fact_exprs = [key_expression("f", item["fact"], item["dim"]) for item in selected_pairs]
                dim_exprs = [key_expression("d", item["dim"], item["fact"]) for item in selected_pairs]
                fact_tuple = "(" + ", ".join(fact_exprs) + ")"
                dim_tuple = "(" + ", ".join(dim_exprs) + ")"
                fact_non_null = " AND ".join(f"{expr} IS NOT NULL" for expr in fact_exprs)
                dim_non_null = " AND ".join(f"{expr} IS NOT NULL" for expr in dim_exprs)
                fact_total = int(con.execute(f"SELECT COUNT(*) FROM {qi(fact_table)}").fetchone()[0] or 0)
                dim_total, dim_valid, dim_distinct = con.execute(
                    f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {dim_non_null}), COUNT(DISTINCT {dim_tuple}) FROM {qi(dim_table)} d"
                ).fetchone()
                dim_unique = int(dim_total or 0) > 0 and int(dim_valid or 0) == int(dim_total or 0) and int(dim_distinct or 0) == int(dim_total or 0)
                denominator = int(con.execute(
                    f"SELECT COUNT(DISTINCT {fact_tuple}) FROM {qi(fact_table)} f WHERE {fact_non_null}"
                ).fetchone()[0] or 0)
                predicate = " AND ".join(pair_join("f", "d", fact_column, dim_column) for fact_column, dim_column in zip(fact_pair, dim_pair))
                numerator = int(con.execute(
                    f"SELECT COUNT(DISTINCT {fact_tuple}) FROM {qi(fact_table)} f JOIN {qi(dim_table)} d ON {predicate}"
                ).fetchone()[0] or 0)
                coverage = numerator / denominator if denominator else 0.0
                if dim_unique and coverage >= 0.20:
                    candidates.append({
                        "id": f"J{len(candidates) + 1:04d}", "fact_table": fact_name,
                        "fact_column": fact_pair[0]["name"], "dimension_table": dim_name,
                        "dimension_column": dim_pair[0]["name"],
                        "fact_columns": [column["name"] for column in fact_pair],
                        "dimension_columns": [column["name"] for column in dim_pair],
                        "pk_unique_non_null": True, "fact_key_unique_non_null": False,
                        "cardinality": "N:1", "join_allowed": True, "block_reason": None,
                        "fact_rows": fact_total, "dimension_rows": int(dim_total or 0),
                        "pre_join_metric_totals": {}, "post_join_metric_totals": {},
                        "fk_value_coverage": round(coverage, 4),
                    })

    return sorted(candidates, key=lambda item: item["fk_value_coverage"], reverse=True)


def select_fact_table(quality: dict[str, Any], profiles: dict[str, Any]) -> str:
    """Choose a transaction-grain table instead of blindly choosing max rows."""
    metric_tokens = (
        "revenue", "sales", "amount", "total", "price", "payment_value",
        "freight_value", "quantity", "qty", "cost",
    )
    dimension_tokens = (
        "geolocation", "customer", "product", "seller", "category",
        "translation", "calendar", "date_dim",
    )
    transaction_tokens = (
        "transactions", "transaction", "sales", "fact_", "orders",
    )
    child_tokens = ("order_items", "orderitems", "line_items", "lineitems", "payment", "review", "event_detail")

    def score(name: str) -> float:
        normalized_name = name.lower()
        columns = profiles[name]["columns"]
        score_value = 0.0
        if any(token in normalized_name for token in transaction_tokens):
            score_value += 100.0
        if any(token in normalized_name for token in child_tokens):
            score_value -= 115.0
        if normalized_name.endswith("orders") or "_orders_" in normalized_name:
            score_value += 18.0
        if any(token in normalized_name for token in dimension_tokens):
            score_value -= 45.0
        metric_count = sum(
            1 for column in columns
            if any(token in column["name"].lower() for token in metric_tokens)
            and column.get("mean") is not None
        )
        score_value += min(metric_count, 5) * 12.0
        foreign_key_count = sum(
            1 for column in columns
            if column["name"].lower().endswith("_id")
            and column["name"].lower() not in {"id", "order_id"}
        )
        score_value += min(foreign_key_count, 6) * 3.0
        rows = max(0, int(quality[name].get("cleaned_rows", 0)))
        score_value += min(rows / 1_000_000, 8.0)
        if rows:
            unique_key = any(
                key_like(str(column.get("name", "")))
                and int(column.get("distinct_count", 0) or 0) == rows
                and int(column.get("null_count", 0) or 0) == 0
                for column in columns
            )
            if unique_key:
                score_value += 125.0
        return score_value

    ranked = sorted(quality, key=score, reverse=True)
    if not ranked or score(ranked[0]) <= 0:
        return max(quality, key=lambda name: quality[name]["cleaned_rows"])
    return ranked[0]


def _cardinality_label(observed: Any) -> str:
    """Map observed uniqueness ratio (1:1, N:1, 1:N, N:M) to canonical relationship cardinality."""
    mapping = {
        "1:1": "one-to-one",
        "N:1": "many-to-one",
        "1:N": "one-to-many",
        "N:M": "many-to-many",
        "M:N": "many-to-many",
    }
    return mapping.get(str(observed or "").strip().upper(), "many-to-one")


def infer_model_relationships(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    master_fact: str,
    *,
    _join_cache: dict[str, Any] | None = None,
    _precomputed_joins: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Infer deduplicated, true-cardinality relationships across table pairs."""
    cache = _join_cache if _join_cache is not None else {"col": {}, "overlap": {}}
    precomputed = _precomputed_joins or {}
    raw_candidates: list[dict[str, Any]] = []
    for source_name in clean_tables:
        source_joins = precomputed.get(source_name)
        if source_joins is None:
            source_joins = detect_joins(con, source_name, clean_tables, profiles, include_blocked=True, _cache=cache)
        for candidate in source_joins:
            if not candidate.get("join_allowed") and not candidate.get("preaggregation_mode"):
                continue
            raw_candidates.append(candidate)

    # Identify peer child-to-child N:M shortcuts sharing a common parent key already linked to master_fact
    master_linked_keys: set[tuple[str, tuple[str, ...]]] = set()
    for cand in raw_candidates:
        if cand["fact_table"] == master_fact:
            dim_cols = tuple(cand.get("dimension_columns") or [cand["dimension_column"]])
            master_linked_keys.add((cand["dimension_table"], dim_cols))

    best_by_pair: dict[frozenset[tuple[str, tuple[str, ...]]], dict[str, Any]] = {}
    for candidate in raw_candidates:
        fact_t = str(candidate["fact_table"])
        dim_t = str(candidate["dimension_table"])
        fact_cols = tuple(candidate.get("fact_columns") or [candidate["fact_column"]])
        dim_cols = tuple(candidate.get("dimension_columns") or [candidate["dimension_column"]])
        obs_card = str(candidate.get("cardinality") or "").strip().upper()
        # Drop redundant N:M child-to-child peer shortcuts when both tables already connect via master_fact on the same key
        if (
            fact_t != master_fact
            and dim_t != master_fact
            and obs_card in {"N:M", "M:N"}
            and (fact_t, fact_cols) in master_linked_keys
            and (dim_t, dim_cols) in master_linked_keys
        ):
            continue
        pair_key = frozenset(((fact_t, fact_cols), (dim_t, dim_cols)))
        # Rank preferred direction: master_fact first -> N:1 / 1:1 (many/child -> one/parent) -> higher FK coverage
        score = (
            0 if fact_t == master_fact else 1,
            0 if obs_card in {"N:1", "1:1"} else 1,
            -float(candidate.get("fk_value_coverage") or 0.0),
            fact_t,
            dim_t,
        )
        prev = best_by_pair.get(pair_key)
        if prev is None or score < prev["_score"]:
            best_by_pair[pair_key] = {**candidate, "_score": score}

    relationships: list[dict[str, Any]] = []
    for candidate in sorted(best_by_pair.values(), key=lambda c: c["_score"]):
        fact_columns = tuple(candidate.get("fact_columns") or [candidate["fact_column"]])
        dimension_columns = tuple(candidate.get("dimension_columns") or [candidate["dimension_column"]])
        obs_card = candidate.get("cardinality")
        relationships.append({
            "fromTable": candidate["fact_table"],
            "fromColumn": candidate["fact_column"],
            "fromColumns": list(fact_columns),
            "toTable": candidate["dimension_table"],
            "toColumn": candidate["dimension_column"],
            "toColumns": list(dimension_columns),
            "cardinality": _cardinality_label(obs_card),
            "observed_cardinality": obs_card,
            "crossFilterDirection": "single",
            "fkValueCoverage": candidate["fk_value_coverage"],
            "preaggregationMode": candidate.get("preaggregation_mode"),
            "usedInMasterTable": candidate["fact_table"] == master_fact,
        })
    return relationships


def table_model_role(name: str, columns: list[dict[str, Any]], fact_name: str) -> str:
    if name == fact_name:
        return "fact"
    normalized = name.lower()
    if "geolocation" in normalized or "geo_location" in normalized:
        return "lookup_many_to_many"
    if any(token in normalized for token in ("payment", "review", "order_item", "orderitem", "line_item", "lineitem", "event_detail", "refund", "return", "claim", "chargeback", "invoice_line")):
        return "child_line_item"
    metric_tokens = ("revenue", "sales", "amount", "payment_value", "price", "freight_value", "refund", "credit")
    has_measure = any(
        any(token in col["name"].lower() for token in metric_tokens)
        and col.get("mean") is not None
        for col in columns
    )
    has_foreign_key = any(key_like(col["name"]) for col in columns)
    if has_measure and has_foreign_key:
        return "child_line_item"
    return "dimension"


def llm_choose(
    candidates: list[dict[str, Any]],
    profiles: dict[str, Any] | None = None,
    planner_context: dict[str, Any] | None = None,
) -> list[str]:
    """Route a validated semantic-join ranking request through the configured LLM failover router."""
    global LLM_CALLS
    if not candidates:
        return []
    safe_candidates = [
        {
            "id": item["id"],
            "fact_table": item["fact_table"],
            "fact_column": item["fact_column"],
            "fact_columns": item.get("fact_columns") or [item["fact_column"]],
            "dimension_table": item["dimension_table"],
            "dimension_column": item["dimension_column"],
            "dimension_columns": item.get("dimension_columns") or [item["dimension_column"]],
            "coverage": item["fk_value_coverage"],
            "observed_cardinality": item.get("cardinality"),
            "dimension_role": item.get("dimension_role"),
            "preaggregation_mode": item.get("preaggregation_mode"),
        }
        for item in candidates[:100]
    ]
    allowed = {item["id"] for item in safe_candidates}
    if not safe_candidates:
        return []
    graph = planner_context or {}
    graph["validated_candidates"] = safe_candidates
    question = (
        'Choose a useful subset of the locally validated joins. Return JSON only as '
        '{"joins":["J0001"]}. Never invent a join or return SQL. Prefer the declared fact grain; '
        "use child aggregates/deduplicated lookups when indicated, and leave unrelated tables isolated."
    )
    try:
        from .config import Settings
        from .llm_router import complete_prompt_task_sync

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            return []

        raw_res = complete_prompt_task_sync(
            question,
            json.dumps(graph, ensure_ascii=False, separators=(",", ":")),
            Settings(),
            task="fast",
            json_mode=True,
            max_tokens=300,
            timeout_seconds=3.5,
            total_budget_seconds=5.0,
            allow_ollama=False,
        )
        LLM_CALLS += int(bool(raw_res.get("provider")))
        match = re.search(r"\{.*\}", str(raw_res.get("text") or ""), flags=re.DOTALL)
        if match:
            selected = json.loads(match.group(0)).get("joins", [])
            if isinstance(selected, list) and all(isinstance(item, str) and item in allowed for item in selected):
                return list(dict.fromkeys(selected))
    except (RuntimeError, ValueError, TypeError, json.JSONDecodeError, ImportError) as exc:
        log.info("AI join planner unavailable; using deterministic candidate order (%s).", type(exc).__name__)
    return []


def _join_planner_context(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    candidates: list[dict[str, Any]],
    fact_name: str,
) -> dict[str, Any]:
    """Build bounded row counts, candidate-key uniqueness, overlap, roles, and safe examples."""
    candidate_tables = set(clean_tables)
    for candidate in candidates:
        candidate_tables.add(str(candidate["fact_table"]))
        candidate_tables.add(str(candidate["dimension_table"]))
    overlap_by_table: dict[str, list[dict[str, Any]]] = {name: [] for name in candidate_tables}
    for candidate in candidates:
        overlap = {
            "other_table": candidate["dimension_table"],
            "fact_columns": candidate.get("fact_columns") or [candidate["fact_column"]],
            "other_columns": candidate.get("dimension_columns") or [candidate["dimension_column"]],
            "match_rate": candidate.get("fk_value_coverage"),
            "cardinality": candidate.get("cardinality"),
            "preaggregation_mode": candidate.get("preaggregation_mode"),
        }
        overlap_by_table.setdefault(str(candidate["fact_table"]), []).append(overlap)

    tables = []
    for table_name in sorted(candidate_tables):
        columns = list((profiles.get(table_name) or {}).get("columns", []))
        rows = int((profiles.get(table_name) or {}).get("rows", 0) or 0)
        primary_keys = [
            str(column.get("name")) for column in columns
            if key_like(str(column.get("name", "")))
            and int(column.get("distinct_count", 0) or 0) == rows - int(column.get("null_count", 0) or 0)
            and int(column.get("null_count", 0) or 0) == 0
            and rows > 0
        ]
        safe_columns = [
            str(column.get("name")) for column in columns
            if not is_internal_column(str(column.get("name", "")))
            and not is_pii_column_name(column.get("name", ""))
            and not re.search(r"(?:^|_)(?:id|key|token|password|address|city|email|phone)(?:_|$)", str(column.get("name", "")).casefold())
            and str(column.get("semantic_role") or "").casefold() not in {"identifier", "free_text", "pii", "sensitive"}
        ][:8]
        examples = []
        if safe_columns:
            projection = ", ".join(qi(column) for column in safe_columns)
            examples = [
                {str(key): json_safe(value) for key, value in row.items()}
                for row in con.execute(f"SELECT {projection} FROM {qi(clean_tables[table_name])} LIMIT 3").fetchdf().to_dict(orient="records")
            ]
        role = "fact" if table_name == fact_name else table_model_role(table_name, columns, fact_name)
        if role == "dimension" and not overlap_by_table.get(table_name):
            role = "standalone"
        tables.append({
            "table": table_name,
            "row_count": rows,
            "role": role,
            "candidate_primary_keys": primary_keys[:8],
            "columns": [
                {"name": str(item.get("name", "")), "type": str(item.get("type", "")),
                 "distinct_count": int(item.get("distinct_count", 0) or 0),
                 "null_count": int(item.get("null_count", 0) or 0)}
                for item in columns if not is_internal_column(str(item.get("name", "")))
            ],
            "overlaps": overlap_by_table.get(table_name, []),
            "sample_rows": examples,
        })
    return {"primary_fact_table": fact_name, "schema_graph": tables}


def _materialize_grain_safe_join_source(
    con: Any,
    source_table: str,
    output_table: str,
    columns: list[dict[str, Any]],
    key_columns: list[str],
    normalized_key_expressions: list[str],
) -> str:
    """Aggregate child facts or deterministically collapse lookup duplicates to one row per join key."""
    key_set = set(key_columns)
    projections = [
        f"{expression} AS {qi(column)}"
        for column, expression in zip(key_columns, normalized_key_expressions)
    ]
    for column in columns:
        name = str(column.get("name", ""))
        if name in key_set or is_internal_column(name) or is_pii_column_name(name):
            continue
        dtype = str(column.get("type", "")).upper()
        compact_name = re.sub(r"[^a-z0-9]", "", name.casefold())
        raw = f"d.{qi(name)}"
        score_or_rate = any(token in compact_name for token in ("score", "rate", "ratio", "percent", "pct", "delay", "days", "latitude", "longitude", "lat", "lon"))
        additive = any(token in compact_name for token in ("revenue", "sales", "amount", "amt", "price", "value", "quantity", "qty", "units", "cost", "freight", "payment", "refund", "credit", "count"))
        if key_like(name):
            expression = f"MIN({raw})"
        elif _numeric_type(dtype):
            if additive and not score_or_rate:
                expression = f"SUM(TRY_CAST({raw} AS DOUBLE))"
            elif score_or_rate:
                expression = f"AVG(TRY_CAST({raw} AS DOUBLE))"
            else:
                expression = f"MAX(TRY_CAST({raw} AS DOUBLE))"
        elif any(token in dtype for token in ("VARCHAR", "CHAR", "STRING", "TEXT")):
            expression = f"MODE(CAST({raw} AS VARCHAR))"
        else:
            expression = f"MODE(CAST({raw} AS VARCHAR))"
        projections.append(f"{expression} AS {qi(name)}")
    child_count_name = "__joined_child_row_count"
    projections.append(f"COUNT(*) AS {qi(child_count_name)}")
    group_by = ", ".join(normalized_key_expressions)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {qi(output_table)} AS "
        f"SELECT {', '.join(projections)} FROM {qi(source_table)} d GROUP BY {group_by}"
    )
    return output_table


def pdf_report(path: Path, title: str, lines: list[str], images: list[str] | None = None) -> None:
    """Render reports with the shared DataPilot typography, spacing, and callouts."""
    safe_lines = [str(line) for line in lines if not re.search(r"(?<![A-Za-z0-9])_{1,2}[A-Za-z0-9][A-Za-z0-9_]*", str(line))]
    styled_pdf_report(path, title, safe_lines, images or [])


def make_docx(path: Path, title: str, lines: list[str], images: list[str] | None = None) -> None:
    """Render editable Word reports with the shared DataPilot template."""
    safe_lines = [str(line) for line in lines if not re.search(r"(?<![A-Za-z0-9])_{1,2}[A-Za-z0-9][A-Za-z0-9_]*", str(line))]
    styled_docx_report(path, title, safe_lines, images or [])


def write_cleaning_script(path: Path) -> None:
    script = r'''"""Re-run the same deterministic cleaning and reconciliation pipeline used for this run.

The pipeline performs type coercion, text normalization, blank/sparse-row handling,
deduplication, business-rule quarantine, and matched return netting. It writes one
canonical master_analytics.csv plus its audit sidecars.
"""
from pathlib import Path
import argparse
import json
import os
import sys

def find_project_root(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else []
    candidates.extend([Path.cwd(), Path(__file__).resolve().parent])
    candidates.extend(Path.cwd().parents)
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        if candidate and (candidate / "agent" / "multi_pipeline.py").is_file():
            return candidate.resolve()
    raise RuntimeError("DataPilot source was not found. Pass --project-root or set DATAPILOT_PROJECT_ROOT.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path(os.environ["DATAPILOT_PROJECT_ROOT"]) if os.environ.get("DATAPILOT_PROJECT_ROOT") else None)
    args = parser.parse_args()
    project_root = find_project_root(args.project_root)
    sys.path.insert(0, str(project_root))
    from agent.multi_pipeline import run_pipeline
    result = run_pipeline(args.input_dir, args.output_dir, use_ai=False)
    print(json.dumps({"output_dir": result["output_dir"], "status": result.get("status", "completed")}, indent=2))

if __name__ == "__main__":
    main()
'''
    path.write_text(script, encoding="utf-8")


def _full_population_quantiles(con: Any, table: str, column: str) -> tuple[float, float, float]:
    """Calculate exact continuous quartiles over every valid value in DuckDB."""
    ref = qi(column)
    type_row = con.execute(f"DESCRIBE SELECT {ref} FROM {qi(table)}").fetchone()
    value_expr = ref if type_row and _numeric_type(str(type_row[1])) else f"TRY_CAST({ref} AS DOUBLE)"
    values = con.execute(
        f"SELECT quantile_cont(value, 0.25), quantile_cont(value, 0.50), "
        f"quantile_cont(value, 0.75) FROM (SELECT CAST({value_expr} AS DOUBLE) AS value "
        f"FROM {qi(table)} WHERE {value_expr} IS NOT NULL AND isfinite(CAST({value_expr} AS DOUBLE))) population"
    ).fetchone()
    if not values or any(value is None for value in values):
        raise ValueError(f"No valid numeric values for {table}.{column} quantiles")
    return tuple(float(value) for value in values)  # type: ignore[return-value]


def _reservoir_numeric_sample(con: Any, table: str, column: str, sample_rows: int = 10_000) -> pd.DataFrame:
    """Return a deterministic sample for callers that need a standalone numeric preview."""
    ref = qi(column)
    type_row = con.execute(f"DESCRIBE SELECT {ref} FROM {qi(table)}").fetchone()
    value_expr = ref if type_row and _numeric_type(str(type_row[1])) else f"TRY_CAST({ref} AS DOUBLE)"
    return con.execute(
        f"SELECT value FROM (SELECT CAST({value_expr} AS DOUBLE) AS value "
        f"FROM {qi(table)} WHERE {value_expr} IS NOT NULL AND isfinite(CAST({value_expr} AS DOUBLE))) valid "
        f"USING SAMPLE {int(sample_rows)} ROWS (reservoir, 42)"
    ).fetchdf()


def _humanize_chart_field(name: str) -> str:
    acronyms = {"id", "sku", "uk", "gmv", "kpi", "rfm", "sla", "pii", "iqr", "aov", "roas", "mom", "yoy"}
    parts = re.sub(r"[_\-]+", " ", str(name or "")).strip().split()
    return " ".join(p.upper() if p.lower() in acronyms else p.capitalize() for p in parts if p) or str(name)


def _render_numeric_distribution(spec: dict[str, Any]) -> bytes:
    """Render a thread-safe distribution chart; discrete bar chart for low-cardinality ints."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    fig = Figure(figsize=(8, 4.5), facecolor="white")
    FigureCanvasAgg(fig)
    axis = fig.subplots()

    sample_arr = np.asarray(
        [float(v) for v in (spec.get("sample") or []) if v is not None and np.isfinite(float(v))],
        dtype=float,
    )
    median = float(spec["median"])
    pretty_name = _humanize_chart_field(str(spec["name"]))
    iqr = float(spec["q3"]) - float(spec["q1"])

    unique_vals = np.unique(sample_arr) if sample_arr.size else np.array([])
    is_discrete_int = (
        1 < len(unique_vals) <= 10
        and bool(np.all(np.isclose(unique_vals, np.round(unique_vals), atol=1e-6)))
    )
    if is_discrete_int:
        vals_int = np.round(unique_vals).astype(int)
        counts = [int(np.sum(np.isclose(sample_arr, u, atol=1e-6))) for u in unique_vals]
        positions = np.arange(len(vals_int))
        axis.bar(positions, counts, width=0.55, color="#4B6B94", edgecolor="white", linewidth=0.5)
        axis.set_xticks(positions)
        axis.set_xticklabels([str(v) for v in vals_int])
    else:
        axis.hist(sample_arr, bins=30, color="#B0B0B0", edgecolor="white", linewidth=0.35)
        axis.axvline(median, color="#1B365D", linewidth=1.6, label=f"Median {median:,.2f}")
        axis.legend(frameon=False)

    axis.set_title(f"{pretty_name} distribution · median {median:,.2f}, IQR {iqr:,.2f}")
    axis.set_xlabel(pretty_name)
    axis.set_ylabel("Rows")
    axis.grid(axis="y", alpha=0.15, linewidth=0.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    fig.clear()
    return buffer.getvalue()


def make_charts_pdf(
    con: Any,
    path: Path,
    table_profiles: dict[str, Any],
    clean_tables: dict[str, str],
    fact_name: str,
    extra_charts: list[str] | None = None,
    business_analysis: dict[str, Any] | None = None,
    correlation_analysis: dict[str, Any] | None = None,
    canonical_metric_value: float | None = None,
    analysis_table: str | None = None,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams["axes.unicode_minus"] = False
    from matplotlib.backends.backend_pdf import PdfPages

    chart_count = 0
    preview_images: list[str] = []
    chart_table = analysis_table or clean_tables[fact_name]
    chart_columns = columns_for(con, chart_table)
    pii_columns = {
        str(column.get("name", ""))
        for profile in table_profiles.values()
        for column in profile.get("columns", [])
        if column.get("pii_redacted")
    }
    normalized_chart_names = {re.sub(r"[^a-z0-9]", "", str(col["name"]).casefold()): str(col["name"]) for col in chart_columns}
    numeric_candidates: list[str] = []
    for column in chart_columns:
        name, typ = str(column["name"]), str(column["type"]).upper()
        normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
        if (
            not any(token in typ for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL"))
            or is_internal_column(name) or is_pii_column_name(name) or name in pii_columns
            or is_date_like_column(name)
            or normalized.endswith(("missingflag", "outlierflag", "rawaudit"))
        ):
            continue
        if normalized.endswith("analysis"):
            numeric_candidates.append(name)
            continue
        if normalized_chart_names.get(normalized + "analysis"):
            continue  # use the winsorized companion for statistical charts
        numeric_candidates.append(name)

    # Read one stable reservoir for all candidate measures and exact full-population
    # quartiles in one DuckDB query, rather than scanning the source twice per column.
    numeric_candidates = numeric_candidates[:24]
    sample_indexes = {name: index for index, name in enumerate(numeric_candidates)}
    row_count = int(con.execute(f"SELECT COUNT(*) FROM {qi(chart_table)}").fetchone()[0] or 0)
    numeric_specs: list[dict[str, Any]] = []
    if numeric_candidates:
        aliases = [f"__sample_{index}" for index in range(len(numeric_candidates))]
        sample_query = "SELECT " + ", ".join(
            f"TRY_CAST({qi(name)} AS DOUBLE) AS {qi(alias)}" for name, alias in zip(numeric_candidates, aliases)
        ) + f" FROM {qi(chart_table)} USING SAMPLE 10000 ROWS (reservoir, 42)"
        sample_frame = con.execute(sample_query).fetchdf()
        numeric_candidates = [
            name for index, name in enumerate(numeric_candidates)
            if not sample_frame.empty and sample_frame.iloc[:, index].notna().any()
            and classify_column_role(name, sample_frame.iloc[:, index].dropna().head(500).tolist(), str(next(col["type"] for col in chart_columns if col["name"] == name))) != "identifier"
        ][:8]
        if numeric_candidates:
            quantiles: list[str] = []
            for index, name in enumerate(numeric_candidates):
                value = f"TRY_CAST({qi(name)} AS DOUBLE)"
                finite = f"{value} IS NOT NULL AND isfinite({value})"
                quantiles.extend(
                    f"quantile_cont({value}, {quantile}) FILTER (WHERE {finite})"
                    for quantile in (0.25, 0.5, 0.75)
                )
            quantile_row = con.execute(f"SELECT {', '.join(quantiles)} FROM {qi(chart_table)}").fetchone() or ()
            for index, name in enumerate(numeric_candidates):
                sample_column = f"__sample_{sample_indexes[name]}"
                values = sample_frame[sample_column].dropna().tolist() if sample_column in sample_frame else []
                q1, median, q3 = quantile_row[index * 3:index * 3 + 3]
                if values and q1 is not None and median is not None and q3 is not None:
                    numeric_specs.append({"name": name, "sample": values, "q1": float(q1), "median": float(median), "q3": float(q3)})

    with PdfPages(path) as pdf:
        def save_page(fig: Any) -> None:
            """Save the chart to the full PDF and retain a few compact report previews."""
            pdf.savefig(fig)
            if len(preview_images) < 4:
                preview = path.with_name(f"report_chart_{len(preview_images) + 1:02d}.png")
                fig.savefig(preview, dpi=130, bbox_inches="tight")
                preview_images.append(str(preview))

        rendered = [_render_numeric_distribution(spec) for spec in numeric_specs]
        for png_bytes in rendered:
            fig, axis = plt.subplots(figsize=(8, 4.5))
            axis.imshow(plt.imread(BytesIO(png_bytes)))
            axis.axis("off")
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        # Add category driver charts using SUM(uncapped primary_metric) on high-signal low/medium-cardinality dimensions (2..50 distinct).
        fact_cols = chart_columns
        _non_accounting_suffixes = ("analysis", "missingflag", "outlierflag", "rawaudit")
        primary_metric_col = next(
            (
                str(c["name"])
                for c in fact_cols
                if not is_internal_column(str(c.get("name", "")))
                and not is_pii_column_name(str(c.get("name", "")))
                and not re.sub(r"[^a-z0-9]", "", str(c["name"]).casefold()).endswith(_non_accounting_suffixes)
                and any(t in str(c.get("type", "")).upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL"))
                and any(k in str(c["name"]).lower() for k in ("revenue", "sales", "amount", "gmv", "total", "profit", "mrr", "arr", "value"))
            ),
            next(
                (
                    str(c["name"])
                    for c in fact_cols
                    if not is_internal_column(str(c.get("name", "")))
                    and not is_pii_column_name(str(c.get("name", "")))
                    and not re.sub(r"[^a-z0-9]", "", str(c["name"]).casefold()).endswith(_non_accounting_suffixes)
                    and any(t in str(c.get("type", "")).upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL"))
                    and classify_column_role(str(c["name"]), dtype=str(c.get("type", ""))) != "identifier"
                ),
                None,
            ),
        )
        if chart_count < 10:
            for column in fact_cols:
                cname = str(column["name"])
                if "VARCHAR" not in column["type"].upper() or cname in pii_columns or is_pii_column_name(cname) or is_internal_column(cname):
                    continue  # category charts print raw labels; PII must never be charted
                col_ref = '"' + cname.replace('"', '""') + '"'
                if primary_metric_col:
                    m_ref = qi(primary_metric_col)
                    aggregate = con.execute(
                        f"SELECT CAST({col_ref} AS VARCHAR) AS label, SUM(TRY_CAST({m_ref} AS DOUBLE)) AS val "
                        f"FROM {qi(chart_table)} WHERE {col_ref} IS NOT NULL AND TRIM(CAST({col_ref} AS VARCHAR)) <> '' "
                        f"AND TRY_CAST({m_ref} AS DOUBLE) IS NOT NULL "
                        f"GROUP BY 1 ORDER BY val DESC NULLS LAST LIMIT 51"
                    ).fetchdf()
                    title_prefix = f"Top {cname} by {primary_metric_col}"
                else:
                    aggregate = con.execute(
                        f"SELECT CAST({col_ref} AS VARCHAR) AS label, COUNT(*) AS val "
                        f"FROM {qi(chart_table)} WHERE {col_ref} IS NOT NULL AND TRIM(CAST({col_ref} AS VARCHAR)) <> '' "
                        f"GROUP BY 1 ORDER BY val DESC NULLS LAST LIMIT 51"
                    ).fetchdf()
                    title_prefix = f"Top values by row count · {cname}"
                if len(aggregate) < 2 or len(aggregate) > 50:
                    continue
                sample_vals = aggregate["label"].tolist()
                col_role = classify_column_role(cname, sample_vals, str(column["type"]))
                if col_role in {"identifier", "free_text", "pii", "sensitive", "internal_metadata"}:
                    continue
                frame = aggregate.head(10)
                if len(frame) < 2:
                    continue
                fig, axis = plt.subplots(figsize=(8.5, 4.6))
                short_labels = [
                    (str(v)[:22] + "...") if len(str(v)) > 25 else str(v)
                    for v in frame["label"]
                ]
                vals = frame["val"].astype(float)
                total_v = float(vals.sum()) or 1.0
                category_colors = ["#94A3B8"] * len(frame)
                if category_colors:
                    category_colors[0] = "#1B365D"
                bars = axis.barh(short_labels[::-1], vals.iloc[::-1], color=category_colors[::-1], edgecolor="none")
                axis.set_title(title_prefix, loc="left", fontweight="bold")
                is_country = re.sub(r"[^a-z0-9]", "", cname.casefold()) in {"country", "countryname", "countrycode"}
                share_denominator = float(canonical_metric_value) if is_country and canonical_metric_value not in (None, 0) else total_v
                share_digits = 2 if is_country else 1
                bar_labels = [
                    f"{v:,.0f} ({100.0 * v / share_denominator:.{share_digits}f}%)" if abs(v) >= 100 else f"{v:,.2f} ({100.0 * v / share_denominator:.{share_digits}f}%)"
                    for v in vals.iloc[::-1]
                ]
                axis.bar_label(bars, labels=bar_labels, padding=4, fontsize=8)
                max_v = float(vals.max()) if len(vals) else 1.0
                axis.set_xlim(min(0.0, float(vals.min()) * 1.15), max(1e-6, max_v * 1.28))
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
                fig.tight_layout()
                save_page(fig)
                plt.close(fig)
                chart_count += 1
                if chart_count >= 12:
                    break

        # Dataset-specific analytical charts use aggregates from the final joined grain.
        business_analysis = business_analysis or {}
        chart_data = business_analysis.get("chart_data", {})

        def add_bar_chart(items: list[dict[str, Any]], title: str, value_label: str) -> None:
            nonlocal chart_count
            if len(items) < 2:
                return
            labels = [str(item.get("label", "")) for item in items]
            values = [float(item.get("value") or 0) for item in items]
            fig, axis = plt.subplots(figsize=(9, 5.2))
            max_index = max(range(len(values)), key=values.__getitem__)
            colors = ["#1B365D" if index == max_index else "#B0B0B0" for index in reversed(range(len(values)))]
            bars = axis.barh(labels[::-1], values[::-1], color=colors, edgecolor="none")
            axis.set_title(f"{labels[max_index]} leads {title.lower()} ({values[max_index]:,.2f})")
            axis.set_xlabel(value_label)
            axis.bar_label(bars, labels=[f"{value:,.2f}" for value in values[::-1]], padding=2, fontsize=8)
            axis.grid(axis="x", alpha=0.15, linewidth=0.5)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        monthly = chart_data.get("monthly", [])
        if len(monthly) >= 2:
            labels = [str(item["period"]) for item in monthly]
            values = [float(item["value"] or 0) for item in monthly]
            fig, axis = plt.subplots(figsize=(10.5, 5.4))
            axis.plot(labels, values, color="#1B365D", marker="o", markersize=3.5, label="Observed")
            peak_index = max(range(len(values)), key=values.__getitem__)
            min_index = min(range(len(values)), key=values.__getitem__)
            latest_index = len(values) - 1
            key_points: dict[int, tuple[int, str]] = {}
            for idx, offset, va in ((peak_index, 8, "bottom"), (latest_index, 8, "bottom"), (min_index, -12, "top")):
                key_points.setdefault(idx, (offset, va))
            for idx, (offset_y, va) in key_points.items():
                axis.annotate(
                    f"{values[idx]:,.2f}",
                    (labels[idx], values[idx]),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    va=va,
                    fontsize=7.5,
                    fontweight="bold" if idx == peak_index else "normal",
                )
            all_x_labels = list(labels)
            if len(values) >= 6 and len(set(values)) > 1:
                import numpy as np
                x = np.arange(len(values), dtype=float)
                slope, intercept = np.polyfit(x, np.asarray(values, dtype=float), 1)
                future_x = np.arange(len(values), len(values) + 3, dtype=float)
                forecast = np.maximum(0, slope * future_x + intercept)
                axis.plot(labels, (slope * x + intercept).tolist(), color="#B0B0B0", linestyle="--", label="Linear trend")
                future_labels = [f"Forecast +{index}m" for index in range(1, 4)]
                axis.plot(future_labels, forecast.tolist(), color="#1B365D", linestyle="--", marker="o", label="Naive 3-month trend")
                all_x_labels.extend(future_labels)
            if len(all_x_labels) > 10:
                step = max(1, len(all_x_labels) // 10)
                tick_indices = list(range(0, len(all_x_labels), step))
                if (len(all_x_labels) - 1) not in tick_indices:
                    tick_indices.append(len(all_x_labels) - 1)
                axis.set_xticks(tick_indices)
                axis.set_xticklabels([all_x_labels[i] for i in tick_indices], rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
            else:
                axis.tick_params(axis="x", rotation=45, labelsize=8)
            max_m = max(values)
            if max_m > 0:
                axis.set_ylim(min(0.0, min(values) * 1.1), max_m * 1.15)
            excluded_partial = chart_data.get("excluded_partial_period")
            partial_note = f" · excluded incomplete trailing period {excluded_partial}" if excluded_partial else ""
            axis.set_title(f"Monthly total peaks at {values[peak_index]:,.2f} in {labels[peak_index]}{partial_note}")
            axis.set_ylabel("Sum")
            axis.grid(axis="y", alpha=0.15, linewidth=0.5)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.legend(frameon=False, loc="upper left", fontsize=8)
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        seasonality = chart_data.get("seasonality", [])
        if len(seasonality) > 1:
            labels = [str(item["month"]) for item in seasonality]
            values = [float(item["value"] or 0) for item in seasonality]
            fig, axis = plt.subplots(figsize=(8.5, 4.8))
            colors = ["#B0B0B0"] * len(values)
            colors[max(range(len(values)), key=values.__getitem__)] = "#1B365D"
            bars = axis.bar(labels, values, color=colors, edgecolor="none")
            axis.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=2, fontsize=8)
            peak = max(range(len(values)), key=values.__getitem__)
            axis.set_title(
                f"Month {labels[peak]} leads seasonal avg/year ({values[peak]:,.2f})"
                if any(int(item.get("years_observed") or 1) > 1 for item in seasonality)
                else f"Month {labels[peak]} leads seasonal totals ({values[peak]:,.2f})"
            )
            axis.set_xlabel("Month number")
            axis.set_ylabel("Sum")
            axis.grid(axis="y", alpha=0.15, linewidth=0.5)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        add_bar_chart(chart_data.get("category", []), "Category / segment performance", "Metric total")
        add_bar_chart(chart_data.get("category_profit", []), "Category profitability (profit or revenue minus cost)", "Profit")
        profit_loss = chart_data.get("profit_loss_distribution", [])
        if len(profit_loss) > 1:
            labels = [str(item.get("label", "")) for item in profit_loss]
            profits = [float(item.get("profit") or 0) for item in profit_loss]
            losses = [float(item.get("loss") or 0) for item in profit_loss]
            positions = list(range(len(labels)))
            fig, axis = plt.subplots(figsize=(9, 5.2))
            axis.barh(positions, profits, color="#1B365D", label="Positive profit")
            axis.barh(positions, losses, color="#B0B0B0", label="Loss")
            axis.set_yticks(positions, labels)
            axis.axvline(0, color="#666666", linewidth=0.8)
            axis.set_title("Segmented profit / loss distribution")
            axis.set_xlabel("Calculated profit or loss")
            axis.grid(axis="x", alpha=0.2)
            axis.legend()
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1
        add_bar_chart(chart_data.get("region", []), "Regional performance", "Metric total")

        pairs = [pair for pair in (correlation_analysis or {}).get("pairs", []) if pair.get("pearson_r") is not None]
        names = list((correlation_analysis or {}).get("columns", []))
        if len(names) >= 3 and pairs:
            import numpy as np
            matrix = np.eye(len(names), dtype=float)
            name_index = {name: index for index, name in enumerate(names)}
            for pair in pairs:
                left, right = pair.get("x"), pair.get("y")
                if left in name_index and right in name_index:
                    matrix[name_index[left], name_index[right]] = float(pair["pearson_r"])
                    matrix[name_index[right], name_index[left]] = float(pair["pearson_r"])
            fig, axis = plt.subplots(figsize=(max(9.0, 0.8 * len(names) + 2.5), max(7.2, 0.72 * len(names) + 1.8)))
            from matplotlib.colors import LinearSegmentedColormap
            neutral_navy = LinearSegmentedColormap.from_list("neutral_navy", ["#B0B0B0", "#FFFFFF", "#1B365D"])
            image = axis.imshow(matrix, cmap=neutral_navy, vmin=-1, vmax=1, aspect="auto")
            pretty_names = [str(n).replace("_", " ").title() for n in names]
            axis.set_xticks(range(len(names)))
            axis.set_xticklabels(pretty_names, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
            axis.set_yticks(range(len(names)))
            axis.set_yticklabels(pretty_names, fontsize=8)
            axis.set_title("Pearson correlation heatmap (final joined dataset)")
            cbar = fig.colorbar(image, ax=axis, label="Pearson r", format=FuncFormatter(lambda v, _: f"{v:.2f}"))
            cbar.ax.tick_params(labelsize=8.5)
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        # Include every domain-specific PNG in the downloadable chart PDF.
        import matplotlib.image as mpimg
        for chart_path in extra_charts or []:
            image_path = Path(chart_path)
            if not image_path.is_file():
                continue
            fig, axis = plt.subplots(figsize=(11, 8.5))
            axis.imshow(mpimg.imread(image_path))
            axis.set_title(image_path.stem.replace("_", " ").title(), pad=12)
            axis.axis("off")
            fig.tight_layout()
            save_page(fig)
            plt.close(fig)
            chart_count += 1

        if chart_count == 0:
            fig, axis = plt.subplots(figsize=(8, 4.5))
            axis.text(0.1, 0.5, "No chartable numeric or category columns found.")
            axis.axis("off")
            save_page(fig)
            plt.close(fig)
    return preview_images

def make_model_schema_image(path: Path, schema: dict[str, Any]) -> None:
    """Render table names and column names with curved arrows attached to related columns."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    tables = [t for t in (schema.get("tables", []) or []) if t.get("name") and t.get("name") != "final_analytics_dataset"]
    if not tables:
        return
    table_by_name = {str(table["name"]): table for table in tables if table.get("name")}
    names = list(table_by_name)
    relationships = []
    for rel in (schema.get("relationships", schema.get("applied_relationships", [])) or []):
        source_name = str(rel.get("fromTable", rel.get("from_table", "")))
        target_name = str(rel.get("toTable", rel.get("to_table", "")))
        source_column = str(rel.get("fromColumn", rel.get("from_column", "")))
        target_column = str(rel.get("toColumn", rel.get("to_column", "")))
        if source_name not in table_by_name or target_name not in table_by_name:
            continue
        source_columns = {str(col.get("name", "")) for col in table_by_name[source_name].get("columns", []) or []}
        target_columns = {str(col.get("name", "")) for col in table_by_name[target_name].get("columns", []) or []}
        if source_column in source_columns and target_column in target_columns:
            relationships.append((source_name, source_column, target_name, target_column))

    source_names = {source for source, _, _, _ in relationships}
    target_names = {target for _, _, target, _ in relationships}
    fact_name = str(schema.get("factTable", ""))
    groups: list[list[str]] = [[], [], []]
    for name in names:
        if name == fact_name or (name in source_names and name not in target_names):
            groups[2].append(name)
        elif name in source_names and name in target_names:
            groups[1].append(name)
        else:
            groups[0].append(name)
    degree = {name: 0 for name in names}
    for source, _, target, _ in relationships:
        degree[source] += 1
        degree[target] += 1
    for group in groups:
        group.sort(key=lambda name: (-degree[name], name.casefold()))

    role_colors = {"fact": ("#282448", "#a78bfa"), "dimension": ("#102e3b", "#22d3ee"), "transaction": ("#352b1d", "#fbbf24")}
    x_positions = [0.45, 6.18, 11.91]
    card_width, line_height, card_gap, body_top = 5.05, 0.145, 0.20, 0.64
    cards: dict[str, dict[str, Any]] = {}
    group_heights = [0.0, 0.0, 0.0]

    for group_index, group in enumerate(groups):
        y = 1.04
        for name in group:
            table = table_by_name[name]
            role = str(table.get("role", "dimension")).lower()
            column_rows, cursor, anchors, text_ends = [], 0.0, {}, {}
            for column in table.get("columns", []) or []:
                column_name = str(column.get("name", ""))
                if not column_name:
                    continue
                wrapped = textwrap.wrap(column_name, width=62, break_long_words=True) or [column_name]
                row_height = max(0.205, len(wrapped) * line_height + 0.045)
                anchors[column_name] = y + body_top + cursor + row_height / 2
                visible_chars = max(len(line) for line in wrapped)
                text_ends[column_name] = x_positions[group_index] + 0.17 + min(visible_chars * 0.057, card_width - 0.44)
                column_rows.append((wrapped, cursor, row_height))
                cursor += row_height
            card_height = body_top + max(cursor, 0.22) + 0.12
            cards[name] = {"x": x_positions[group_index], "y": y, "w": card_width, "h": card_height,
                           "role": role, "column_rows": column_rows, "column_anchors": anchors, "column_text_ends": text_ends}
            y += card_height + card_gap
        group_heights[group_index] = max(0.0, y - 1.04)

    figure_height = max(5.0, 1.15 + max(group_heights, default=0.0))
    fig = Figure(figsize=(17.4, figure_height), dpi=120)
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    all_diagram_text = "".join([
        str(schema.get("modelName") or ""),
        *names,
        *(str(col.get("name", "")) for table in tables for col in (table.get("columns", []) or [])),
    ])
    cjk_font = None
    if not all_diagram_text.isascii():
        for family in ("Yu Gothic", "Microsoft YaHei", "Noto Sans CJK JP", "Noto Sans CJK SC", "SimHei"):
            try:
                cjk_font = font_manager.FontProperties(
                    fname=font_manager.findfont(family, fallback_to_default=False)
                )
                break
            except ValueError:
                continue
    background = "#0b1220"
    fig.patch.set_facecolor(background)
    axis.set_facecolor(background)
    axis.set_xlim(0, 17.4)
    axis.set_ylim(figure_height, 0)
    axis.axis("off")
    axis.text(0.45, 0.32, str(schema.get("modelName") or "Data model schema"), color="#edf3ff", fontsize=20, fontweight="bold", va="center", fontproperties=cjk_font)
    axis.text(0.47, 0.70, f"{len(tables)} tables · {len(relationships)} validated column relationships shown with arrows",
              color="#a5b4cf", fontsize=10, va="center", fontproperties=cjk_font)

    for name, card in cards.items():
        fill, accent = role_colors.get(card["role"], ("#172941", "#60a5fa"))
        x, y, width, height = card["x"], card["y"], card["w"], card["h"]
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=0.10",
                                     linewidth=1.15, edgecolor=accent, facecolor=fill, zorder=2))
        axis.text(x + 0.17, y + 0.23, name, color="#f1f5ff", fontsize=9.2, fontweight="bold", va="center", zorder=3, fontproperties=cjk_font)
        axis.plot([x + 0.15, x + width - 0.15], [y + 0.46, y + 0.46], color="#ffffff24", linewidth=0.7, zorder=3)
        for wrapped, cursor, row_height in card["column_rows"]:
            text_y = y + body_top + cursor + row_height / 2
            axis.text(x + 0.17, text_y, "\n".join(wrapped), color="#dce6f6", fontsize=6.8,
                      family="DejaVu Sans Mono" if cjk_font is None else None,
                      fontproperties=cjk_font, va="center", linespacing=1.0, zorder=5)

    pair_offsets: dict[tuple[str, str], int] = {}
    for source_name, source_column, target_name, target_column in relationships:
        source, target = cards[source_name], cards[target_name]
        source_y = source["column_anchors"][source_column]
        target_y = target["column_anchors"][target_column]
        sx, sy, sw, sh = source["x"], source["y"], source["w"], source["h"]
        tx, ty, tw, th = target["x"], target["y"], target["w"], target["h"]
        source_center_x, target_center_x = sx + sw / 2, tx + tw / 2
        if source_center_x < target_center_x:
            source_side, target_side = "right", "left"
        elif source_center_x > target_center_x:
            source_side, target_side = "left", "right"
        else:
            source_side, target_side = "right", "right"

        source_text_end = source["column_text_ends"][source_column] + 0.07
        target_text_end = target["column_text_ends"][target_column] + 0.07
        source_anchor_x = sx + 0.12 if source_side == "left" else source_text_end
        target_anchor_x = tx + 0.12 if target_side == "left" else target_text_end
        source_edge_x = sx if source_side == "left" else sx + sw
        target_edge_x = tx if target_side == "left" else tx + tw

        # These field-level stubs make each curved relationship visibly start
        # at the exact source column and continue to the exact target column.
        if source_side == "left":
            axis.plot([source_edge_x, source_anchor_x], [source_y, source_y],
                      color="#72cce1", alpha=0.82, linewidth=1.0, zorder=4)
        else:
            axis.plot([source_anchor_x, source_edge_x], [source_y, source_y],
                      color="#72cce1", alpha=0.82, linewidth=1.0, zorder=4)
        if target_side == "left":
            axis.plot([target_edge_x, target_anchor_x], [target_y, target_y],
                      color="#a99af5", alpha=0.82, linewidth=1.0, zorder=4)
        else:
            axis.plot([target_anchor_x, target_edge_x], [target_y, target_y],
                      color="#a99af5", alpha=0.82, linewidth=1.0, zorder=4)
        axis.scatter([source_anchor_x], [source_y], s=8, color="#72cce1", zorder=6, linewidths=0)
        axis.scatter([target_anchor_x], [target_y], s=8, color="#c0b4ff", zorder=6, linewidths=0)

        pair = (source_name, target_name)
        offset = pair_offsets.get(pair, 0)
        pair_offsets[pair] = offset + 1
        bend = (0.10 if offset % 2 == 0 else -0.10)
        if source_side == target_side:
            bend = 0.20 if source_y <= target_y else -0.20
        start_point, end_point = (source_edge_x, source_y), (target_edge_x, target_y)
        axis.add_patch(FancyArrowPatch(start_point, end_point, arrowstyle="-|>", mutation_scale=12,
                                      linewidth=1.25, color="#9aaee0", alpha=0.94,
                                      connectionstyle=f"arc3,rad={bend}", zorder=4.5))

    # Schema diagrams are embedded in DOCX/PDF exports and need enough pixels
    # to remain legible when viewed or printed at page width.
    fig.savefig(path, facecolor=background, bbox_inches="tight", pad_inches=0.22, dpi=120)
def _retention_gate_exemption(name: str, item: dict[str, Any]) -> str | None:
    """Avoid a false retention failure for coordinate/reference lookup tables.

    Reference coordinate tables often repeat identical postal-code coordinate samples.
    Only exempt when every removed row is an exact duplicate and no blank
    row was dropped; the raw retention and duplicate count remain in reports.
    """
    columns = {
        str(column.get("name", "")).casefold()
        for column in item.get("columns", [])
        if isinstance(column, dict)
    }
    has_geo_lookup_cols = (
        {"geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"}.issubset(columns)
        or (
            any(tok in name.casefold() for tok in ("geolocation", "zip_lookup", "postal_lookup"))
            and any("lat" in c for c in columns)
            and any(k in c for c in columns for k in ("lng", "lon"))
        )
    )
    raw_rows = int(item.get("raw_rows", 0) or 0)
    cleaned_rows = int(item.get("cleaned_rows", 0) or 0)
    duplicates = int(item.get("duplicate_rows_removed", 0) or 0)
    blank_rows = int(item.get("empty_rows_removed", 0) or 0)
    scd2_info = item.get("scd2") if isinstance(item.get("scd2"), dict) else {}
    if scd2_info.get("applied") and int(scd2_info.get("superseded_rows") or 0) > 0:
        return (
            f"SCD Type 2 history table: {int(scd2_info['superseded_rows']):,} superseded historical version(s) "
            f"were filtered to keep {int(scd2_info.get('active_rows') or cleaned_rows):,} active snapshot records "
            "without double-counting."
        )
    if (
        has_geo_lookup_cols
        and duplicates > 0
        and blank_rows == 0
        and raw_rows - cleaned_rows == duplicates
    ):
        return (
            "Coordinate/geolocation lookup table: all removed rows were exact "
            "duplicates and no blank rows were removed. The raw retention "
            "and duplicate count remain reported; this table does not fail "
            "the minimum-retention gate for intentional exact deduplication."
        )
    return None


def write_value_standardization_log(path: Path, quality: dict[str, Any]) -> int:
    """Write every category rewrite (table, column, from, to, rows, rule); returns the row count."""
    import csv as _csv

    written = 0
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = _csv.writer(handle)
        writer.writerow(["table", "column", "original_value", "standardized_value", "rows_changed", "rule"])
        for table, details in quality.items():
            for item in details.get("value_standardizations", []):
                writer.writerow([table, item["column"], item["from"], item["to"], item["rows"], item["rule"]])
                written += 1
    return written


def _business_rule_plan(columns: list[dict[str, Any]], *, domain: str | None = None) -> list[dict[str, str]]:
    """Build high-confidence, auditable eligibility rules from schema semantics."""
    names = {str(column["name"]): column for column in columns}
    normalized = {
        re.sub(r"[^a-z0-9]", "", name.casefold()): name
        for name in names
    }
    plan: list[dict[str, str]] = []

    for normalized_name, name in normalized.items():
        words = _semantic_words(name)
        cancellation_column = any(word in {"status", "void", "cancelled", "canceled", "cancellation"} for word in words)
        if _is_sales_transaction(domain, normalized, include_revenue=True) and cancellation_column:
            plan.append({
                "rule": f"{name} indicates a cancelled or void record",
                "predicate": f"regexp_matches(LOWER(TRIM(CAST({qi(name)} AS VARCHAR))), '(^|[^a-z])(cancelled|canceled|void|unavailable)([^a-z]|$)')",
            })
        if domain == "retail" and "invoice" in normalized_name and not any(token in normalized_name for token in ("date", "time", "amount", "total")):
            plan.append({
                "rule": f"{name} has a cancellation prefix",
                "predicate": f"left(UPPER(TRIM(CAST({qi(name)} AS VARCHAR))), 1) = 'C'",
            })

    for normalized_name, name in normalized.items():
        words = _semantic_words(name)
        is_subtotal_dim = bool(words & {
                "description", "product", "item", "charge", "category", "label", "type", "name",
                "department", "region", "country", "state", "carrier", "segment", "channel",
                "branch", "facility", "warehouse", "group", "tier", "grade", "team", "division",
            })
        if not is_subtotal_dim or is_pii_column_name(name):
            continue
        value = f"LOWER(TRIM(CAST({qi(name)} AS VARCHAR)))"
        plan.append({
            "rule": f"{name} is an embedded total/subtotal row",
            "predicate": f"regexp_matches({value}, '^(grand\\s+)?(sub-?)?total$|^sub-?total$|^note:|^(source|footnote|disclaimer):')",
        })
        if domain == "retail" and bool(words & {"description", "product", "item", "charge", "category", "label", "type", "name"}):
            plan.append({
                "rule": f"{name} identifies a non-product adjustment row",
                "predicate": f"regexp_matches({value}, '^(postage|shipping|bank charges?|discounts?|adjustments?|fees?)$')",
            })

    order_dates = [
        (norm, name) for norm, name in normalized.items()
        if any(token in norm for token in ("orderdate", "orderdatetime", "orderat", "purchasedate", "purchasetimestamp", "purchaseat", "createdat", "createddate", "placedat"))
        and not any(token in norm for token in ("deliver", "ship", "estimate"))
    ]
    delivery_dates = [
        (norm, name) for norm, name in normalized.items()
        if any(token in norm for token in ("deliverydate", "deliverytimestamp", "deliveredat", "delivereddate", "deliveredtimestamp", "receivedat", "receiveddate"))
        and "estimate" not in norm
    ]
    if order_dates and delivery_dates:
        # Prefer actual purchase and delivered timestamps over generic/estimated fields.
        order_dates.sort(key=lambda pair: ("purchase" not in pair[0], "order" not in pair[0], pair[0]))
        delivery_dates.sort(key=lambda pair: ("delivered" not in pair[0], "delivery" not in pair[0], pair[0]))
        order_col, delivery_col = order_dates[0][1], delivery_dates[0][1]
        order_ref, delivery_ref = qi(order_col), qi(delivery_col)
        order_type = str(names[order_col].get("type", "")).upper()
        delivery_type = str(names[delivery_col].get("type", "")).upper()
        order_expr = f"CAST({order_ref} AS TIMESTAMP)" if any(token in order_type for token in ("DATE", "TIME", "TIMESTAMP")) else f"TRY_CAST({order_ref} AS TIMESTAMP)"
        delivery_expr = f"CAST({delivery_ref} AS TIMESTAMP)" if any(token in delivery_type for token in ("DATE", "TIME", "TIMESTAMP")) else f"TRY_CAST({delivery_ref} AS TIMESTAMP)"
        plan.append({
            "rule": f"{delivery_col} is earlier than {order_col}",
            "predicate": f"{delivery_expr} < {order_expr}",
        })

    for name, column in names.items():
        normalized_name = re.sub(r"[^a-z0-9]", "", name.casefold())
        if _is_sales_transaction(domain, normalized) and "price" in normalized_name and _numeric_type(str(column.get("type", ""))):
            # Retained as an explicit review rule for existing callers; the exact
            # zero/negative exclusions are surfaced as caveats in the run audit.
            plan.append({"rule": f"{name} must be greater than zero", "predicate": f"CAST({qi(name)} AS DOUBLE) <= 0"})
        if domain == "retail" and any(token in normalized_name for token in ("quantity", "qty", "units")) and _numeric_type(str(column.get("type", ""))):
            plan.append({"rule": f"{name} is a negative quantity adjustment", "predicate": f"CAST({qi(name)} AS DOUBLE) < 0"})
    return plan


def _is_sales_transaction(
    domain: str | None,
    normalized: dict[str, str],
    *,
    include_revenue: bool = False,
) -> bool:
    """True for sales-transaction tables, where a zero/negative UNIT PRICE or canceled status is not a valid sale line.

    Retail and e-commerce qualify. An unclassified table also qualifies when it carries an ORDER/INVOICE key next
    to a price column (or, for status eligibility, a monetary revenue/sales/amount column). Ledgers, HR, clinical,
    SaaS-billing and supply-chain tables are excluded unless explicitly typed as retail/ecommerce.
    """
    if domain in {"retail", "ecommerce"}:
        return True
    if domain not in (None, "", "unknown", "generic"):
        return False
    keys = list(normalized)
    has_transaction_key = any(k in {
        "orderid", "ordernumber", "orderno", "invoice", "invoiceno", "invoicenumber",
        "transactionid", "transactionnumber",
    } for k in keys)
    if any("price" in k for k in keys):
        return has_transaction_key
    if include_revenue and any(tok in k for k in keys for tok in ("revenue", "sales", "gmv", "linetotal", "amount", "ordertotal", "subtotal")):
        return has_transaction_key
    return False


def quarantine_business_rule_rows(
    con: Any,
    table: str,
    table_name: str,
    columns: list[dict[str, Any]],
    quarantine_table: str = "_datapilot_business_quarantine",
    *,
    domain: str | None = None,
    metric_hint: str | None = None,
    currency_column: str | None = None,
) -> dict[str, Any]:
    """Write rule violations to a shared audit table and exclude them from analysis.

    Dimension rows are never joined based on this check. The source-row key and
    JSON snapshot make each exclusion traceable without widening a union across
    tables with unrelated schemas.
    """
    plan = _business_rule_plan(columns, domain=domain)
    if not plan:
        return {"rows": 0, "rules": [], "metric_impact": {}}

    con.execute(
        f"CREATE TEMP TABLE IF NOT EXISTS {qi(quarantine_table)} ("
        "source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
    )
    # A predicate that evaluates to NULL (e.g. regexp_matches on a NULL description) must mean "no violation".
    # Without COALESCE, `WHERE NOT (a OR NULL)` is NULL and the row would be silently deleted - uncounted and unlogged.
    predicates = [f"COALESCE(({item['predicate']}), FALSE)" for item in plan]
    where_sql = " OR ".join(predicates)
    reason_sql = "concat_ws('; ', " + ", ".join(
        f"CASE WHEN COALESCE(({item['predicate']}), FALSE) THEN {ql(item['rule'])} ELSE NULL END"
        for item in plan
    ) + ")"
    row_id = qi("__agent_source_row__")
    json_args = ", ".join(
        f"{ql(str(column['name']))}, {qi(str(column['name']))}"
        for column in columns
    )
    con.execute(
        f"INSERT INTO {qi(quarantine_table)} "
        f"SELECT ?, CAST({row_id} AS BIGINT), {reason_sql}, json_object({json_args}) "
        f"FROM {qi(table)} WHERE {where_sql}",
        [table_name],
    )
    col_names = [str(column["name"]) for column in columns]
    metric_candidates = []
    if metric_hint and metric_hint in col_names:
        metric_candidates.append(metric_hint)
    for column in columns:
        cname = str(column["name"])
        tok = _column_tokens(cname)
        if tok in {"revenue", "sales", "gmv", "amount", "totalamount", "linetotal", "mrr", "arr", "price", "value", "total"} and cname not in metric_candidates:
            metric_candidates.append(cname)
    metric_column = metric_candidates[0] if metric_candidates else None
    curr_col = currency_column if currency_column and currency_column in col_names else next(
        (n for n in col_names if _column_tokens(n) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr", "currencyiso", "isocurrency"} or n == "__agent_row_currency"),
        None,
    )
    metric_total_before = None
    by_curr_before: dict[str, float] = {}
    if metric_column:
        m_expr = f"TRY_CAST({qi(metric_column)} AS DOUBLE)"
        metric_total_before = con.execute(f"SELECT SUM({m_expr}) FROM {qi(table)}").fetchone()[0]
        if curr_col:
            c_expr = f"COALESCE(NULLIF(UPPER(TRIM(CAST({qi(curr_col)} AS VARCHAR))), ''), 'UNSPECIFIED')"
            by_curr_before = {
                str(r[0]): float(r[1] or 0.0)
                for r in con.execute(f"SELECT {c_expr}, COALESCE(SUM({m_expr}), 0.0) FROM {qi(table)} GROUP BY 1").fetchall()
            }
    per_rule = []
    for item, predicate in zip(plan, predicates):
        count = int(con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {predicate}) FROM {qi(table)}"
        ).fetchone()[0] or 0)
        per_rule.append({"rule": item["rule"], "rows": count})
    removed = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)} WHERE {where_sql}").fetchone()[0] or 0)
    metric_total_after = metric_total_before
    by_curr_excluded: dict[str, float] = {}
    if removed:
        if metric_column:
            m_expr = f"TRY_CAST({qi(metric_column)} AS DOUBLE)"
            metric_total_after = con.execute(
                f"SELECT SUM({m_expr}) FROM {qi(table)} WHERE NOT ({where_sql})"
            ).fetchone()[0]
            if curr_col:
                c_expr = f"COALESCE(NULLIF(UPPER(TRIM(CAST({qi(curr_col)} AS VARCHAR))), ''), 'UNSPECIFIED')"
                by_curr_after = {
                    str(r[0]): float(r[1] or 0.0)
                    for r in con.execute(f"SELECT {c_expr}, COALESCE(SUM({m_expr}), 0.0) FROM {qi(table)} WHERE NOT ({where_sql}) GROUP BY 1").fetchall()
                }
                for code in set(by_curr_before) | set(by_curr_after):
                    by_curr_excluded[code] = float(by_curr_before.get(code, 0.0)) - float(by_curr_after.get(code, 0.0))
        replacement = f"{table}_business_clean"
        con.execute(
            f"CREATE TABLE {qi(replacement)} AS SELECT * FROM {qi(table)} WHERE NOT ({where_sql})"
        )
        con.execute(f"DROP TABLE {qi(table)}")
        con.execute(f"ALTER TABLE {qi(replacement)} RENAME TO {qi(table)}")
    impact = {}
    if metric_column:
        impact[metric_column] = {
            "before": json_safe(metric_total_before),
            "after": json_safe(metric_total_after),
            "excluded_value": json_safe(float(metric_total_before or 0) - float(metric_total_after or 0)),
            **({"excluded_by_currency": json_safe(by_curr_excluded)} if by_curr_excluded else {}),
        }
    return {"rows": removed, "rules": per_rule, "metric_impact": impact}


def _dataset_reconciliation(
    con: Any,
    fact_name: str,
    fact_table: str,
    table_quality: dict[str, Any],
    semantic_profile: dict[str, Any],
    *,
    metric_override: str | None = None,
    metric_agg: str = "sum",
    analysis_table: str | None = None,
    domain_override: str | None = None,
) -> dict[str, Any]:
    """Return full-table row, metric, entity, and merchandise tie-outs."""
    columns = columns_for(con, fact_table)
    normalized = {column["name"]: _column_tokens(column["name"]) for column in columns}
    definition = table_quality.get("metric_definition") or {}
    metric = definition.get("metric_name")
    if metric not in normalized and metric_override:
        if metric_override in normalized:
            metric = metric_override
        else:
            over_tok = _column_tokens(metric_override)
            metric = next((name for name, tok in normalized.items() if tok == over_tok), None)
    if metric not in normalized and semantic_profile.get("primary_metric") in normalized:
        metric = semantic_profile.get("primary_metric")
    if metric not in normalized:
        metric = next((name for name, tokens in normalized.items() if tokens in {"revenue", "sales", "gmv", "amount", "totalamount", "linetotal"}), None)
    entity_tokens = ("customer", "client", "account", "member", "patient", "subscriber", "user")
    entity = next((column for column in semantic_profile.get("entity_ids", [])
                   if column in normalized and any(token in normalized[column] for token in entity_tokens)), None)
    if entity is None:
        entity = next((name for name, tokens in normalized.items() if any(token in tokens for token in entity_tokens) and tokens.endswith("id")), None)
    order = next((name for name, tokens in normalized.items()
                  if any(token in tokens for token in ("invoice", "orderid", "transactionid", "purchaseid"))
                  and not any(token in tokens for token in ("date", "time", "amount", "total"))), None)
    row = con.execute(f"SELECT COUNT(*) FROM {qi(fact_table)}").fetchone()
    eligible_rows = int(row[0] or 0)
    raw_rows = int(table_quality.get("raw_rows", eligible_rows) or 0)
    duplicates = int(table_quality.get("duplicate_rows_removed", 0) or 0)
    conflict_rows = int(table_quality.get("conflicting_key_rows", 0) or 0)
    empty_rows = int(table_quality.get("empty_rows_removed", 0) or 0)
    sparse_rows = int(table_quality.get("sparse_rows_removed", 0) or 0)
    quarantine_rows = int(table_quality.get("business_rule_quarantined", 0) or 0)
    adjustment_rows = int((table_quality.get("returns_netting") or {}).get("unmatched_adjustment_rows", 0) or 0)
    within_duplicates = int(table_quality.get("within_sheet_duplicate_rows_removed", duplicates) or 0)
    cross_duplicates = int(table_quality.get("cross_sheet_duplicate_rows_removed", 0) or 0)
    post_dedup_rows = max(0, raw_rows - empty_rows - sparse_rows - duplicates - conflict_rows)
    metric_reconciliation = table_quality.get("metric_reconciliation") or {}
    mixed_currency = bool(table_quality.get("mixed_currency_detected") or metric_reconciliation.get("mixed_currency"))
    _is_non_additive_mean = str(metric_agg or "sum").casefold() == "mean"
    raw_metric_total = None if (mixed_currency or _is_non_additive_mean) else metric_reconciliation.get("normalized_total")
    deduplicated_metric_total = None if (mixed_currency or _is_non_additive_mean) else metric_reconciliation.get("cleaned_total")
    eligible_metric_total = None
    headline_metric_value = None
    merchandise_total = None
    charge_total = None
    charge_rows = 0
    metric_table = fact_table
    if metric and metric in normalized and not mixed_currency:
        metric_ref = qi(metric)
        metric_type = next((str(column.get("type", "")).upper() for column in columns if str(column.get("name")) == metric), "")
        metric_value = f"CAST({metric_ref} AS DOUBLE)" if _numeric_type(metric_type) else f"TRY_CAST({metric_ref} AS DOUBLE)"
        values = con.execute(f"SELECT SUM({metric_value}), AVG({metric_value}) FROM {qi(fact_table)}").fetchone()
        eligible_metric_total = None if _is_non_additive_mean else json_safe(values[0] if values else None)
        analysis_mean = None
        if str(metric_agg or "sum").casefold() == "mean" and analysis_table:
            analysis_cols = {str(col["name"]) for col in columns_for(con, analysis_table)}
            if metric in analysis_cols:
                a_expr = f"TRY_CAST({metric_ref} AS DOUBLE)"
                analysis_mean = con.execute(f"SELECT AVG({a_expr}) FROM {qi(analysis_table)}").fetchone()[0]
        headline_metric_value = json_safe(
            analysis_mean
            if analysis_mean is not None
            else (values[1] if values and str(metric_agg or "sum").casefold() == "mean" else (values[0] if values else None))
        )
        revenue_class = next((name for name, tokens in normalized.items() if tokens == "agentrevenueclass"), None)
        if revenue_class:
            class_ref = qi(revenue_class)
            splits = con.execute(
                f"SELECT SUM({metric_value}) FILTER (WHERE {class_ref} <> 'non_merchandise_charge'), "
                f"SUM({metric_value}) FILTER (WHERE {class_ref} = 'non_merchandise_charge'), "
                f"COUNT(*) FILTER (WHERE {class_ref} = 'non_merchandise_charge') FROM {qi(fact_table)}"
            ).fetchone()
            merchandise_total, charge_total = json_safe(splits[0]), json_safe(splits[1])
            charge_rows = int(splits[2] or 0)
    elif analysis_table and not mixed_currency:
        # Multi-table joined fact metrics (e.g., orders + pre-aggregated order_items__revenue)
        # live in analysis_table rather than the pre-join orders fact table.
        analysis_col_dicts = columns_for(con, analysis_table)
        analysis_col_names = [str(col["name"]) for col in analysis_col_dicts]
        analysis_norm = {name: _column_tokens(name) for name in analysis_col_names}
        joined_metric = None
        if metric_override and metric_override in analysis_norm:
            joined_metric = metric_override
        elif metric_override:
            over_tok = _column_tokens(metric_override)
            joined_metric = next((name for name, tok in analysis_norm.items() if tok == over_tok), None)
        if joined_metric is None and semantic_profile.get("primary_metric") in analysis_norm:
            joined_metric = str(semantic_profile["primary_metric"])
        if joined_metric is None:
            joined_metric = next(
                (name for name in analysis_col_names if any(tok in _column_tokens(name) for tok in ("revenue", "sales", "gmv", "linetotal", "amount"))),
                None,
            )
        if joined_metric and joined_metric in analysis_norm:
            metric = joined_metric
            metric_table = str(analysis_table)
            m_ref = qi(joined_metric)
            m_type = next((str(col.get("type", "")).upper() for col in analysis_col_dicts if str(col.get("name")) == joined_metric), "")
            m_expr = f"CAST({m_ref} AS DOUBLE)" if _numeric_type(m_type) else f"TRY_CAST({m_ref} AS DOUBLE)"
            from .semantic_profile import is_order_eligibility_applicable
            domain_hint = str(domain_override or (semantic_profile or {}).get("domain") or table_quality.get("domain") or "")
            status_col = (
                next((name for name, tok in analysis_norm.items() if tok in {"orderstatus", "orderstate", "status"}), None)
                if is_order_eligibility_applicable(analysis_col_names, domain_hint) else None
            )
            elig_where = (
                f"COALESCE(NULLIF(LOWER(TRIM(CAST({qi(status_col)} AS VARCHAR))), ''), 'unknown') NOT IN ('canceled', 'cancelled', 'unavailable')"
                if status_col else "TRUE"
            )
            row_stats = con.execute(
                f"SELECT SUM({m_expr}) FILTER (WHERE {elig_where}), AVG({m_expr}) FILTER (WHERE {elig_where}), SUM({m_expr}) "
                f"FROM {qi(analysis_table)}"
            ).fetchone()
            if row_stats:
                eligible_sum = json_safe(row_stats[0])
                eligible_avg = json_safe(row_stats[1])
                gross_joined = json_safe(row_stats[2])
                eligible_metric_total = None if _is_non_additive_mean else eligible_sum
                headline_metric_value = eligible_avg if _is_non_additive_mean else eligible_sum
                if status_col and gross_joined is not None and eligible_sum is not None and not _is_non_additive_mean:
                    excl_val = json_safe(float(gross_joined) - float(eligible_sum))
    fact_metric_total = eligible_metric_total          # real rows in the analysis table only
    segregated = table_quality.get("non_merchandise_charges") or {}
    if segregated.get("applied"):
        # Charge lines were moved out of the fact table (quarantined_rows.csv); their net value is still reported.
        charge_total = json_safe(segregated.get("value"))
        charge_rows = int(segregated.get("rows") or 0)
        if eligible_metric_total is not None:
            eligible_metric_total = json_safe(float(eligible_metric_total) + float(charge_total or 0.0))
        if merchandise_total is None and fact_metric_total is not None:
            merchandise_total = fact_metric_total
    missing_entity_rows = 0
    missing_entity_metric = None
    missing_entity_rate = 0.0
    missing_entity_metric_rate = None
    distinct_entities = 0
    if entity:
        entity_ref = qi(entity)
        missing_entity_rows, distinct_entities = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {entity_ref} IS NULL), COUNT(DISTINCT {entity_ref}) FROM {qi(fact_table)}"
        ).fetchone()
        missing_entity_rows, distinct_entities = int(missing_entity_rows or 0), int(distinct_entities or 0)
        missing_entity_rate = missing_entity_rows / max(eligible_rows, 1)
        if metric:
            metric_cols = {str(c["name"]) for c in columns_for(con, metric_table)}
            if metric in metric_cols and entity in metric_cols:
                missing_entity_metric = json_safe(con.execute(
                    f"SELECT SUM(TRY_CAST({qi(metric)} AS DOUBLE)) FROM {qi(metric_table)} WHERE {entity_ref} IS NULL"
                ).fetchone()[0])
                if fact_metric_total not in (None, 0):
                    missing_entity_metric_rate = float(missing_entity_metric or 0) / float(fact_metric_total)
    distinct_orders = int(con.execute(f"SELECT COUNT(DISTINCT {qi(order)}) FROM {qi(fact_table)} WHERE {qi(order)} IS NOT NULL").fetchone()[0] or 0) if order else None
    netting = table_quality.get("returns_netting") or {}
    bridge: dict[str, Any] = {}
    if netting.get("applied") and netting.get("gross_sales") is not None:
        bridge = {
            "gross_sales_value": netting["gross_sales"], "matched_returns_value": netting.get("matched_returns"),
            "net_revenue_value": netting.get("net_revenue"), "unmatched_returns_value": netting.get("unmatched_returns"),
            "net_after_all_credits_value": netting.get("net_after_all_credits"),
            "matched_reversal_units": netting.get("matched_reversal_units"), "reversal_units": netting.get("reversal_units"),
            "sale_rows_fully_reversed": netting.get("sale_rows_fully_reversed"), "sale_rows_partially_reversed": netting.get("sale_rows_partially_reversed"),
            "largest_reversals": netting.get("largest_reversals") or [], "returns_netted": True,
        }
    elif netting.get("skipped") or netting.get("error"):
        bridge = {"returns_netted": False, "returns_note": netting.get("skipped") or netting.get("error")}
    elif returns_excluded_not_netted(table_quality.get("business_rule_quarantine_rules") or [], netting):
        _q_rules = table_quality.get("business_rule_quarantine_rules") or []
        _has_return_or_neg = any(
            int(r.get("rows") or 0) > 0
            and re.search(r"negative\s+quantity|credit|return", str(r.get("rule", "")), re.I)
            for r in _q_rules
        )
        _impact_entry = (table_quality.get("business_rule_metric_impact") or {}).get(metric) if metric else None
        _excl_canc = abs(float(_impact_entry.get("excluded_value") or 0.0)) if isinstance(_impact_entry, dict) else 0.0
        _dedup_val = json_safe(deduplicated_metric_total)
        if (
            not _has_return_or_neg
            and eligible_metric_total is not None
            and _dedup_val is not None
            and _excl_canc > 0.0
            and abs((float(_dedup_val) - _excl_canc) - float(eligible_metric_total)) <= 0.01
        ):
            bridge = {
                "gross_sales_value": float(_dedup_val),
                "excluded_cancelled_sales_value": _excl_canc,
                "net_revenue_value": float(eligible_metric_total),
                "returns_data_present": False,
                "returns_or_reversals_present": False,
                "returns_netted": None,
                "returns_note": "No source return or credit-note table was present; order cancellations were excluded and reconciled cleanly.",
            }
        else:
            bridge = {
                "returns_netted": False,
                "returns_data_present": True,
                "returns_or_reversals_present": True,
                "returns_note": "Cancellation/negative-quantity rows were excluded, not netted against sales.",
            }
    else:
        bridge = {"returns_data_present": False, "returns_or_reversals_present": False}
    # The fact table holds real rows only. Canonical net = merchandise in the fact table less any unmatched
    # MERCHANDISE credits (credits on non-merchandise codes never reduce merchandise revenue).
    canonical_net = None
    if bridge.get("returns_netted") and merchandise_total is not None:
        unmatched_merch = float(netting.get("unmatched_returns") or 0.0)
        canonical_net = float(merchandise_total) - unmatched_merch
        bridge["net_before_unmatched_credits_value"] = float(merchandise_total)
        bridge["unmatched_returns_value"] = unmatched_merch
        bridge["net_revenue_value"] = float(merchandise_total)      # Gross - Matched (before unmatched credits)
        bridge["net_after_all_credits_value"] = canonical_net        # canonical: also after unmatched MERCHANDISE credits
        bridge["unmatched_non_merchandise_credits_value"] = netting.get("unmatched_non_merchandise_credits")
        bridge["matched_non_merchandise_returns_value"] = netting.get("matched_non_merchandise_returns")
        bridge["matched_price_drift_value"] = netting.get("matched_price_drift")
        bridge["non_merchandise_gross_value"] = netting.get("non_merchandise_gross")
        bridge["net_reconciliation_difference"] = json_safe(
            float(bridge.get("gross_sales_value") or 0.0)
            - float(bridge.get("matched_returns_value") or 0.0)
            - unmatched_merch
            - canonical_net
        )
        if charge_total is not None and netting.get("unmatched_non_merchandise_credits") is not None:
            bridge["non_merchandise_net_after_credits_value"] = json_safe(
                float(charge_total) - float(netting.get("unmatched_non_merchandise_credits") or 0.0))
    elif merchandise_total is not None and charge_total is not None and eligible_metric_total is not None:
        bridge["net_reconciled_revenue_value"] = eligible_metric_total
        bridge["revenue_reconciliation_difference"] = json_safe(
            float(merchandise_total) + float(charge_total) - float(eligible_metric_total)
        )
    if mixed_currency:
        primary_revenue_label = (
            f"{metric.replace('_', ' ').title()} (Mixed Unconverted Currencies)"
            if metric else "Primary Metric (Mixed Unconverted Currencies)"
        )
        primary_revenue_value = None
    elif merchandise_total is not None:
        primary_revenue_label = "Net Merchandise Revenue"
        primary_revenue_value = canonical_net if canonical_net is not None else merchandise_total
    elif bridge.get("returns_netted") and bridge.get("net_revenue_value") is not None:
        primary_revenue_label = "Net Revenue"
        primary_revenue_value = bridge["net_revenue_value"]
    else:
        from .analyst_package.engine import label as _metric_label
        primary_revenue_label = (
            f"Average {_metric_label(metric)}"
            if metric and str(metric_agg or "sum").casefold() == "mean"
            else _metric_label(metric)
            if metric
            else "Primary Metric"
        )
        primary_revenue_value = headline_metric_value if headline_metric_value is not None else eligible_metric_total
    impact_by_column = table_quality.get("business_rule_metric_impact") or {}
    impact_entry = impact_by_column.get(metric) if metric else None
    impact_value = None if mixed_currency else (impact_entry.get("excluded_value") if isinstance(impact_entry, dict) else None)
    impact_by_curr = (impact_entry.get("excluded_by_currency") if isinstance(impact_entry, dict) else {}) or {}

    currency_partitions: list[dict[str, Any]] = []
    if mixed_currency:
        curr_col = table_quality.get("currency_column")
        if not curr_col:
            curr_col = next(
                (
                    n for n in normalized
                    if normalized[n] in {"currency", "currencycode", "transactioncurrency", "ccy", "curr", "currencyiso", "isocurrency"}
                    or n == "__agent_row_currency"
                ),
                None,
            )
        elig_by_c: dict[str, tuple[float, int]] = {}
        if curr_col and metric and metric in normalized:
            c_expr = f"COALESCE(NULLIF(UPPER(TRIM(CAST({qi(curr_col)} AS VARCHAR))), ''), 'UNSPECIFIED')"
            m_expr = f"TRY_CAST({qi(metric)} AS DOUBLE)"
            elig_by_c = {
                str(r[0]): (float(r[1] or 0.0), int(r[2] or 0))
                for r in con.execute(
                    f"SELECT {c_expr}, COALESCE(SUM({m_expr}), 0.0), COUNT(*) FROM {qi(fact_table)} GROUP BY 1"
                ).fetchall()
            }
        raw_parts = list(metric_reconciliation.get("currency_partitions") or [])
        part_codes = list(dict.fromkeys([*(str(p.get("currency_code") or "") for p in raw_parts), *elig_by_c.keys()]))
        raw_map = {str(p.get("currency_code") or ""): p for p in raw_parts if isinstance(p, dict)}
        for code in sorted(c for c in part_codes if c):
            rp = raw_map.get(code, {})
            r_tot = float(rp.get("raw_total") or 0.0)
            b_rem = float(rp.get("blank_sparse_removed") or 0.0)
            d_rem = float(rp.get("exact_duplicate_removed") or 0.0)
            cf_rem = float(rp.get("conflict_quarantined") or 0.0)
            bz_rem = float(impact_by_curr.get(code) or 0.0)
            el_tot, el_cnt = elig_by_c.get(code, (float(rp.get("cleaned_total") or 0.0), int(rp.get("cleaned_rows") or 0)))
            expected_el = r_tot - b_rem - d_rem - cf_rem - bz_rem
            c_diff = expected_el - el_tot
            currency_partitions.append({
                "currency_code": code,
                "metric": rp.get("metric") or metric,
                "raw_rows": int(rp.get("raw_rows") or 0),
                "eligible_rows": int(el_cnt),
                "raw_total": json_safe(r_tot),
                "blank_sparse_removed": json_safe(b_rem),
                "exact_duplicate_removed": json_safe(d_rem),
                "conflict_quarantined": json_safe(cf_rem),
                "business_rule_removed": json_safe(bz_rem),
                "eligible_total": json_safe(el_tot),
                "conservation_diff": json_safe(c_diff),
                "conserves": abs(c_diff) <= 0.01,
            })

    result = {
        "fact_table": fact_name,
        "metric_column": metric,
        "customer_column": entity,
        "order_column": order,
        "row_counts": {
            "raw_ingested_rows": raw_rows,
            "cross_sheet_duplicate_rows_removed": cross_duplicates,
            "within_sheet_duplicate_rows_removed": within_duplicates,
            "duplicate_rows_removed": duplicates,
            "conflicting_key_rows": conflict_rows,
            "blank_rows_removed": empty_rows,
            "sparse_rows_removed": sparse_rows,
            "rows_after_deduplication": post_dedup_rows,
            "business_rule_quarantined_rows": quarantine_rows,
            "reconciliation_adjustment_rows": adjustment_rows,
            "eligible_rows": eligible_rows,
        },
        "metric_totals": {
            "raw_normalized_total": raw_metric_total,
            "after_deduplication_total": deduplicated_metric_total,
            "blank_sparse_metric_removed": None if (mixed_currency or _is_non_additive_mean) else metric_reconciliation.get("blank_sparse_metric_removed"),
            "exact_duplicate_metric_removed": None if (mixed_currency or _is_non_additive_mean) else metric_reconciliation.get("exact_duplicate_metric_removed"),
            "conflict_quarantined_metric_value": None if (mixed_currency or _is_non_additive_mean) else metric_reconciliation.get("conflict_quarantined_metric_value"),
            "conflict_quarantine_logged": bool(metric_reconciliation.get("conflict_quarantine_logged", True)),
            "all_eligible_revenue": None if (mixed_currency or _is_non_additive_mean) else eligible_metric_total,
            "net_merchandise_revenue": None if (mixed_currency or _is_non_additive_mean) else (canonical_net if canonical_net is not None else merchandise_total),
            "shipping_fees_manual_adjustments": None if (mixed_currency or _is_non_additive_mean) else charge_total,
            "non_merchandise_label": (
                "Shipping / Non-Merchandise Fees" if (charge_total is not None and not _is_non_additive_mean) else None
            ),
            "non_merchandise_charge_rows": charge_rows,
            "net_reconciled_revenue_value": None if (mixed_currency or _is_non_additive_mean) else eligible_metric_total,
            "primary_revenue_label": primary_revenue_label,
            "primary_revenue_value": primary_revenue_value,
            "primary_revenue_currency_basis": (
                "mixed unconverted currencies (partitioned only)"
                if mixed_currency
                else ("run currency" if primary_revenue_value is not None else None)
            ),
            "mixed_currency": mixed_currency,
            "fx_converted": False,
            "currencies": list(table_quality.get("detected_currencies") or metric_reconciliation.get("currencies") or []),
            "currency_partitions": currency_partitions,
            "quarantined_metric_value": impact_value,
            **bridge,
        },
        "entity_coverage": {
            "entity_column": entity,
            "distinct_identified_entities": distinct_entities,
            "rows_missing_entity_id": missing_entity_rows,
            "missing_entity_row_rate": missing_entity_rate,
            "revenue_missing_entity_id": missing_entity_metric,
            "missing_entity_revenue_rate": missing_entity_metric_rate,
            "eligible_orders": distinct_orders,
        },
    }
    revenue_bridge = build_revenue_bridge(result["metric_totals"])
    result["metric_totals"]["revenue_bridge"] = revenue_bridge["steps"]
    result["metric_totals"]["revenue_bridge_foots"] = bool(revenue_bridge["foots"])
    result["metric_totals"]["revenue_bridge_difference"] = revenue_bridge.get("difference")
    return result


def _olist_grain_reconciliation(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    analysis_table: str,
) -> dict[str, Any]:
    """Reconcile an Olist order mart against source orders and eligible item rows."""
    normalized_profiles = {
        table_name: {
            re.sub(r"[^a-z0-9]", "", str(column.get("name", "")).casefold()): str(column.get("name", ""))
            for column in (profiles.get(table_name) or {}).get("columns", [])
        }
        for table_name in clean_tables
    }
    orders_name = next((
        name for name, columns in normalized_profiles.items()
        if {"orderid", "orderstatus"}.issubset(columns)
    ), None)
    items_name = next((
        name for name, columns in normalized_profiles.items()
        if "orderid" in columns and any(key in columns for key in ("price", "linetotal", "salesamount", "amount"))
    ), None)
    counts = {
        "total_source_orders": None,
        "eligible_orders": None,
        "eligible_item_rows": None,
        "eligible_source_items": None,
        "grain_counts_status": "FAIL",
    }
    totals: dict[str, Any] = {
        "gross_sales_value": None,
        "matched_returns_value": None,
        "excluded_cancelled_sales_value": None,
        "net_revenue_value": None,
        "primary_revenue_value": None,
        "shipping_fees_manual_adjustments": None,
        "returns_data_present": False,
        "returns_netted": None,
        "returns_note": "Source return or credit-note table not present in schema (NOT_APPLICABLE); order cancellations were excluded from eligible merchandise sales.",
    }
    if not orders_name or not items_name:
        counts["grain_counts_status"] = "MISSING_SOURCE_TABLES"
        return {"row_counts": {"grain_counts": counts}, "metric_totals": totals, "entity_coverage": {}}

    order_columns, item_columns = normalized_profiles[orders_name], normalized_profiles[items_name]
    order_key, order_status = order_columns["orderid"], order_columns["orderstatus"]
    item_key = item_columns["orderid"]
    metric = next((item_columns[key] for key in ("price", "linetotal", "salesamount", "amount") if key in item_columns), None)
    freight = next((item_columns[key] for key in ("freightvalue", "shippingfee", "shippingamount") if key in item_columns), None)
    eligible_status = f"UPPER(TRIM(COALESCE(CAST(o.{qi(order_status)} AS VARCHAR), ''))) NOT IN ('CANCELED','CANCELLED','UNAVAILABLE')"
    order_match = (
        f"EXISTS (SELECT 1 FROM {qi(clean_tables[orders_name])} o WHERE "
        f"CAST(o.{qi(order_key)} AS VARCHAR) = CAST(i.{qi(item_key)} AS VARCHAR) AND {eligible_status})"
    )
    total_orders = con.execute(
        f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(order_key)} AS VARCHAR)), '')) FROM {qi(clean_tables[orders_name])}"
    ).fetchone()[0]
    eligible_orders = con.execute(
        f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(order_key)} AS VARCHAR)), '')) FROM {qi(clean_tables[orders_name])} o WHERE {eligible_status}"
    ).fetchone()[0]
    analysis_columns = {
        re.sub(r"[^a-z0-9]", "", str(column.get("name", "")).casefold()): str(column.get("name", ""))
        for column in columns_for(con, analysis_table)
    }
    customer_aliases = (
        "customeruniqueid", "hashedcustomeruniqueid", "customeruniqueidhash",
        "customerid", "hashedcustomerid", "customeridhash", "userid", "hasheduserid",
        "useridhash", "accountid", "hashedaccountid", "accountidhash", "clientid",
        "hashedclientid", "clientidhash",
    )
    customer_column = next((analysis_columns[name] for name in customer_aliases if name in analysis_columns), None)
    customer_expr = (
        f"COUNT(DISTINCT NULLIF(TRIM(CAST({qi(customer_column)} AS VARCHAR)), ''))"
        if customer_column else "0"
    )
    eligible_where = "TRUE"
    if "orderstatus" in analysis_columns:
        eligible_where = (
            f"UPPER(TRIM(COALESCE(CAST({qi(analysis_columns['orderstatus'])} AS VARCHAR), ''))) "
            f"NOT IN ('CANCELED','CANCELLED','UNAVAILABLE')"
        )
    mart_rows = con.execute(f"SELECT COUNT(*) FROM {qi(analysis_table)}").fetchone()[0]
    customer_count = con.execute(
        f"SELECT {customer_expr} FROM {qi(analysis_table)} WHERE {eligible_where}"
    ).fetchone()[0]
    eligible_item_rows = con.execute(
        f"SELECT COUNT(*) FROM {qi(clean_tables[items_name])} i WHERE {order_match}"
    ).fetchone()[0]
    eligible_source_items = int(eligible_item_rows or 0)
    counts.update({
        "total_source_orders": int(total_orders or 0),
        "eligible_orders": int(eligible_orders or 0),
        "eligible_item_rows": eligible_source_items,
        "eligible_source_items": eligible_source_items,
        "order_mart_rows": int(mart_rows or 0),
        "distinct_customers": int(customer_count or 0),
        "grain_counts_status": "PASS",
    })
    price_ref = f"TRY_CAST(i.{qi(metric)} AS DOUBLE)" if metric else "NULL::DOUBLE"
    price_totals = con.execute(
        f"SELECT SUM({price_ref}), SUM({price_ref}) FILTER (WHERE {order_match}) "
        f"FROM {qi(clean_tables[items_name])} i"
    ).fetchone()
    freight_value = con.execute(
        f"SELECT SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE)) FROM {qi(clean_tables[items_name])} i WHERE {order_match}"
    ).fetchone()[0] if freight else 0.0
    gross = json_safe(price_totals[0])
    eligible_sales = json_safe(price_totals[1])
    delivered_sales = None
    in_flight_sales = None
    delivered_orders_count = None
    in_flight_orders_count = None
    eligible_payment_total = None
    product_plus_freight = json_safe(float(eligible_sales or 0.0) + float(freight_value or 0.0))
    payment_diff = None
    in_flight_status_breakdown: list[dict[str, Any]] = []
    try:
        if "orderstatus" in analysis_columns:
            st_col = qi(analysis_columns["orderstatus"])
            gmv_col = qi(analysis_columns["gmv"]) if "gmv" in analysis_columns else "NULL::DOUBLE"
            fr_col = qi(analysis_columns["freightvalue"]) if "freightvalue" in analysis_columns else "0.0"
            pay_col = qi(analysis_columns["paymentvalue"]) if "paymentvalue" in analysis_columns else "NULL::DOUBLE"
            elig_filter = eligible_where
            if "iseligible" in analysis_columns:
                elig_filter = f"COALESCE({qi(analysis_columns['iseligible'])}, TRUE)"
            split_row = con.execute(
                f"SELECT "
                f"COALESCE(SUM({gmv_col}) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) = 'delivered'), 0.0), "
                f"COUNT(*) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) = 'delivered'), "
                f"COALESCE(SUM({gmv_col}) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered'), 0.0), "
                f"COUNT(*) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered'), "
                f"SUM({pay_col}) "
                f"FROM {qi(analysis_table)} WHERE {elig_filter}"
            ).fetchone()
            if split_row:
                delivered_sales = json_safe(split_row[0])
                delivered_orders_count = int(split_row[1] or 0)
                in_flight_sales = json_safe(split_row[2])
                in_flight_orders_count = int(split_row[3] or 0)
                eligible_payment_total = json_safe(split_row[4]) if split_row[4] is not None else None
                if eligible_payment_total is not None and product_plus_freight is not None:
                    payment_diff = json_safe(round(float(eligible_payment_total) - float(product_plus_freight), 2))
            bd_rows = con.execute(
                f"SELECT LOWER(COALESCE(CAST({st_col} AS VARCHAR), 'unknown')) AS st, "
                f"COUNT(*)::BIGINT, COALESCE(SUM({gmv_col}), 0.0) "
                f"FROM {qi(analysis_table)} WHERE {elig_filter} "
                f"AND LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered' "
                f"GROUP BY 1 ORDER BY 3 DESC"
            ).fetchall()
            in_flight_status_breakdown = [
                {"status": str(r[0]), "orders": int(r[1] or 0), "gmv": round(float(r[2] or 0.0), 2)}
                for r in bd_rows
            ]
    except Exception:
        pass
    totals.update({
        "gross_sales_value": gross,
        "matched_returns_value": 0.0,
        "excluded_cancelled_sales_value": json_safe(float(gross or 0.0) - float(eligible_sales or 0.0)),
        "net_revenue_value": eligible_sales,
        "all_eligible_revenue": product_plus_freight,
        "net_reconciled_revenue_value": product_plus_freight,
        "net_merchandise_revenue": eligible_sales,
        "recognized_delivered_revenue": delivered_sales,
        "recognized_delivered_orders": delivered_orders_count,
        "in_flight_pending_gmv": in_flight_sales,
        "in_flight_pending_orders": in_flight_orders_count,
        "in_flight_status_breakdown": in_flight_status_breakdown,
        "eligible_payment_total": eligible_payment_total,
        "product_plus_freight_revenue": product_plus_freight,
        "price_plus_freight_vs_payment_diff": payment_diff,
        "primary_revenue_label": "Net Merchandise Revenue",
        "primary_revenue_value": eligible_sales,
        "metric_column": analysis_columns.get("gmv") or metric or "gmv",
        "shipping_fees_manual_adjustments": json_safe(freight_value or 0.0),
        "non_merchandise_label": "Shipping / Freight Revenue",
    })
    try:
        existing_q = int(con.execute(
            "SELECT COUNT(*) FROM _datapilot_business_quarantine WHERE source_table = ?",
            [orders_name],
        ).fetchone()[0] or 0)
    except duckdb.Error:
        con.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _datapilot_business_quarantine ("
            "source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
        )
        existing_q = 0
    if existing_q == 0 and int(total_orders or 0) > int(eligible_orders or 0):
        order_cols = columns_for(con, clean_tables[orders_name])
        row_id_col = qi("__agent_source_row__") if any(c["name"] == "__agent_source_row__" for c in order_cols) else "rowid"
        json_args = ", ".join(
            f"{ql(str(c['name']))}, o.{qi(str(c['name']))}"
            for c in order_cols
            if not is_internal_column(str(c["name"]))
        )
        con.execute(
            f"INSERT INTO _datapilot_business_quarantine "
            f"SELECT ?, CAST(o.{row_id_col} AS BIGINT), "
            f"'Order status canceled or unavailable (excluded from eligible revenue)', "
            f"json_object({json_args}) "
            f"FROM {qi(clean_tables[orders_name])} o WHERE NOT ({eligible_status})",
            [orders_name],
        )
    revenue_bridge = build_revenue_bridge(totals)
    totals["revenue_bridge"] = revenue_bridge["steps"]
    totals["revenue_bridge_foots"] = bool(revenue_bridge["foots"])
    totals["revenue_bridge_difference"] = revenue_bridge.get("net_difference") if revenue_bridge.get("difference") == 0.0 else revenue_bridge.get("difference")
    return {
        "orders_table": orders_name,
        "row_counts": {
            "eligible_rows": int(eligible_orders or 0),
            "business_rule_quarantined_rows": max(0, int(total_orders or 0) - int(eligible_orders or 0)),
            "grain_counts": counts,
        },
        "metric_totals": totals,
        "entity_coverage": {"distinct_identified_entities": int(customer_count or 0), "eligible_orders": int(eligible_orders or 0)},
    }


def _new_run_name(now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("run_%Y%m%d_%H%M%S")
    return f"{timestamp}_{uuid.uuid4().hex[:12]}"


def run_pipeline(
    input_dir: str | Path,
    output_dir: str | Path,
    memory_limit: str | None = None,
    min_retention: float = 0.80,
    max_quarantine_rate: float | None = None,
    use_ai: bool = True,
    allow_pickle: bool = False,
    on_core_ready: Callable[[dict[str, Any]], None] | None = None,
    business_definitions: Mapping[str, Any] | str | Path | None = None,
    data_dictionary: str | Path | None = None,
) -> dict[str, Any]:
    global LLM_CALLS
    LLM_CALLS = 0
    started = time.time()
    _perf_started = time.perf_counter()
    _timings: dict[str, float] = {
        "ingest": 0.0,
        "clean": 0.0,
        "semantic_profile": 0.0,
        "join_mart": 0.0,
        "domain_plugin": 0.0,
        "stats_ml": 0.0,
        "excel": 0.0,
        "pptx": 0.0,
        "pdf": 0.0,
        "docx": 0.0,
        "html": 0.0,
        "qa_gate": 0.0,
        "total": 0.0,
    }

    from .config import dotenv_disabled

    if not dotenv_disabled():
        from dotenv import load_dotenv
        load_dotenv()

    # Overlap pure-Python delivery library cold imports with clean/join CPU & DuckDB SQL AFTER CSV ingest completes.
    import sys as _sys
    import threading as _threading
    _preload_thread: _threading.Thread | None = None
    def _preload_heavy_delivery_libs() -> None:
        for _mod in (
            "openpyxl",
            "xlsxwriter",
            "docx",
            "pptx",
            "reportlab.platypus",
            "sklearn.ensemble",
            "scipy.stats",
            "statsmodels.tsa.holtwinters",
        ):
            try:
                __import__(_mod)
            except Exception:
                pass

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    files = discover_inputs(input_dir)
    if not files:
        raise ValueError(f"No supported data files found in {input_dir}")

    from .business_definitions import (
        assumptions_and_definitions_lines,
        load_business_definitions,
    )
    biz_defs_doc = load_business_definitions(
        input_dir,
        explicit=business_definitions,
        data_dictionary=data_dictionary,
    )
    biz_defs = biz_defs_doc["definitions"]
    fy_start_month = int(biz_defs.get("fiscal_year_start_month") or 1)
    accounting_basis = str(biz_defs.get("accounting_basis") or "auto")
    explicit_primary_date = biz_defs.get("primary_date_column")
    scd2_mode = str(biz_defs.get("scd2_mode") or "current_only")
    scd2_as_of = biz_defs.get("scd2_as_of_date")
    currency_override = biz_defs.get("currency_override")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    for _attempt in range(5):
        run_name = _new_run_name()
        run_dir = output_root / run_name
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("Could not allocate a unique run directory after five attempts.")
    _ws_id = os.getenv("DATAPILOT_WORKSPACE", "").strip() or os.getenv("DATAPILOT_WORKSPACE_ID", "").strip() or None
    _ws_tok = os.getenv("DATAPILOT_WORKSPACE_TOKEN", "").strip() or os.getenv("DATAPILOT_SESSION_TOKEN", "").strip() or None
    _ws_scope: dict[str, Any] = {
        "output_root": str(output_root.resolve()),
        "workspace_id": _ws_id,
    }
    if _ws_tok:
        import hashlib as _hashlib
        _ws_scope["workspace_token_sha256"] = _hashlib.sha256(_ws_tok.encode("utf-8")).hexdigest()
    write_json(run_dir / ".workspace_scope.json", _ws_scope)
    write_json(run_dir / "business_definitions.json", {
        **biz_defs_doc,
        "assumptions_and_definitions_applied": assumptions_and_definitions_lines(biz_defs_doc),
    })
    # A run directory must remain discoverable even when setup fails before the
    # analyst-package phase. The completed package replaces this partial status.
    write_json(run_dir / "analyst_package_status.json", {
        "status": "partial",
        "run_id": run_name,
        "files": ["analyst_package_status.json"],
        "warnings": ["Pipeline started; analyst-package verification is pending."],
        "seconds": 0.0,
        "verification": {
            "missing": [],
            "empty": [],
            "invalid": {},
            "file_sizes_bytes": {},
        },
    })
    # Preserve the original uploads in a read-only baseline before any transformation.
    raw_checksums: dict[str, str] | None = None
    try:
        from .governance import preserve_raw_baseline
        raw_checksums = preserve_raw_baseline(files, run_dir)
    except Exception:
        raw_checksums = None

    temp_root = Path(tempfile.mkdtemp(prefix="analytics_agent_"))
    spill_dir = temp_root / "duckdb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    db_path = temp_root / "work.duckdb"
    con = duckdb.connect(str(db_path))
    # Preserve source row order during raw CSV ingestion so __agent_source_row__ matches file rows,
    # then disable insertion-order preservation for out-of-core cleaning, joins, and aggregations.
    _configure_duckdb_pragmas(con, spill_dir, memory_limit, preserve_insertion_order=True)

    import contextlib as _contextlib
    from .analyst_package.engine import column_label_scope as _column_label_scope
    _pipeline_col_labels = {
        str(k): str(v.get("label"))
        for k, v in (biz_defs.get("column_mappings") or {}).items()
        if isinstance(v, dict) and v.get("label")
    }
    _pipeline_label_stack = _contextlib.ExitStack()
    _pipeline_label_stack.enter_context(_column_label_scope(_pipeline_col_labels))

    try:
        _t_ing0 = time.perf_counter()
        registry, source_metadata, sheet_classifications = register_sources(
            con,
            files,
            temp_root / "format_staging",
            allow_pickle=allow_pickle,
            return_metadata=True,
        )
        con.execute("SET preserve_insertion_order=false")
        _timings["ingest"] = round(time.perf_counter() - _t_ing0, 3)
        if any(m not in _sys.modules for m in ("xlsxwriter", "openpyxl", "docx", "pptx")):
            _preload_thread = _threading.Thread(target=_preload_heavy_delivery_libs, daemon=True)
            _preload_thread.start()
        _t_clean0 = time.perf_counter()
        clean_tables: dict[str, str] = {}
        raw_tables = dict(registry)
        quality: dict[str, Any] = {}
        sparse_rows_observed_by_table: dict[str, int] = {}
        profiles: dict[str, Any] = {}
        semantic_profiles: dict[str, dict[str, Any]] = {}
        audit_records: list[str] = []
        quarantine_by_table: dict[str, dict[str, Any]] = {}
        returns_audit_frames: dict[str, pd.DataFrame] = {}

        for name, raw_table in registry.items():
            clean_table = f"clean_{name}"
            quality[name] = make_clean_table(
                con,
                raw_table,
                clean_table,
                business_definitions=biz_defs_doc,
            )
            sparse_rows_observed_by_table[name] = int(quality[name].pop("_sparse_rows_observed", 0) or 0)
            clean_tables[name] = clean_table
            # Match cancellations/returns to the sales they reverse BEFORE the reversal rows are quarantined.
            # Tables without reversals return None here and are left completely untouched.
            return_plan = None
            try:
                if quality[name].get("domain") == "retail":
                    return_plan = plan_return_matches(con, clean_table, quality[name]["columns"])
            except Exception as exc:  # analytic enhancement: fall back to the documented exclusion, but say so
                quality[name]["returns_netting"] = {"applied": False, "error": f"{type(exc).__name__}: {exc}"}
            quarantine_result = quarantine_business_rule_rows(
                con, clean_table, name, quality[name]["columns"], domain=quality[name].get("domain"),
                metric_hint=(quality[name].get("metric_definition") or {}).get("metric_name"),
                currency_column=quality[name].get("currency_column"),
            )
            quality[name]["business_rule_metric_impact"] = quarantine_result.get("metric_impact") or {}
            # SCD Type 2 history detection & active/as-of snapshot filtering (prevents double-counting versions).
            from .scd2 import evaluate_scd2_table as _evaluate_scd2_table
            _scd2 = _evaluate_scd2_table(
                con,
                clean_table,
                quality[name]["columns"],
                mode=scd2_mode,
                as_of_date=scd2_as_of,
            )
            quality[name]["scd2"] = _scd2
            if _scd2.get("detected") and _scd2.get("applied") and int(_scd2.get("superseded_rows") or 0) > 0:
                _scd2_where = _scd2.get("filter_sql")
                _scd2_qualify = _scd2.get("qualify_sql")
                con.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS _datapilot_business_quarantine ("
                    "source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
                )
                _scd2_cols = [c["name"] for c in quality[name]["columns"]]
                _json_args_scd2 = ", ".join(f"{ql(str(cn))}, {qi(str(cn))}" for cn in _scd2_cols)
                _scd2_reason = f"SCD Type 2 superseded historical version ({_scd2.get('mode')})"
                _scd2_repl = f"{clean_table}_scd2_active"
                if _scd2_where:
                    con.execute(
                        f"INSERT INTO _datapilot_business_quarantine "
                        f"SELECT ?, CAST({qi('__agent_source_row__')} AS BIGINT), ?, json_object({_json_args_scd2}) "
                        f"FROM {qi(clean_table)} WHERE NOT COALESCE(({_scd2_where}), FALSE)",
                        [name, _scd2_reason],
                    )
                    con.execute(
                        f"CREATE TABLE {qi(_scd2_repl)} AS SELECT * FROM {qi(clean_table)} WHERE COALESCE(({_scd2_where}), FALSE)"
                    )
                elif _scd2_qualify:
                    _json_args_scd2_c = ", ".join(f"{ql(str(cn))}, c.{qi(str(cn))}" for cn in _scd2_cols)
                    con.execute(
                        f"CREATE TABLE {qi(_scd2_repl)} AS SELECT * FROM {qi(clean_table)} QUALIFY {_scd2_qualify}"
                    )
                    con.execute(
                        f"INSERT INTO _datapilot_business_quarantine "
                        f"SELECT ?, CAST(c.{qi('__agent_source_row__')} AS BIGINT), ?, json_object({_json_args_scd2_c}) "
                        f"FROM {qi(clean_table)} c WHERE NOT EXISTS ("
                        f"SELECT 1 FROM {qi(_scd2_repl)} a WHERE a.{qi('__agent_source_row__')} = c.{qi('__agent_source_row__')})",
                        [name, _scd2_reason],
                    )
                con.execute(f"DROP TABLE {qi(clean_table)}")
                con.execute(f"ALTER TABLE {qi(_scd2_repl)} RENAME TO {qi(clean_table)}")
                quarantine_result["rows"] = int(quarantine_result.get("rows") or 0) + int(_scd2["superseded_rows"])
                quarantine_result["rules"] = list(quarantine_result.get("rules") or []) + [
                    {"rule": _scd2["description"], "rows": int(_scd2["superseded_rows"])}
                ]
                audit_records.append(f"{name}: {_scd2['description']}")
            if return_plan is not None:
                try:
                    netting, netting_audit = apply_return_netting(con, clean_table, name, quality[name]["columns"], return_plan)
                except Exception as exc:
                    netting, netting_audit = {"applied": False, "error": f"{type(exc).__name__}: {exc}"}, pd.DataFrame()
                quality[name]["returns_netting"] = netting
                if netting.get("applied"):
                    returns_audit_frames[name] = netting_audit
                    if netting.get("rows_removed"):
                        quarantine_result["rows"] = int(quarantine_result["rows"]) + int(netting["rows_removed"])
                        quarantine_result["rules"] = list(quarantine_result["rules"]) + [
                            {"rule": "Sale fully reversed by a matched cancellation/return (netted to zero)", "rows": int(netting["rows_removed"])}]
                quarantine_result["returns_netting"] = {k: v for k, v in netting.items() if k != "columns"}
            # Non-merchandise charge lines (postage, manual, fees) leave the merchandise fact table but stay auditable.
            try:
                charges = segregate_non_merchandise_charges(con, clean_table, name, quality[name]["columns"])
            except Exception as exc:
                charges = {"applied": False, "rows": 0, "value": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            quality[name]["non_merchandise_charges"] = charges
            if charges.get("rows"):
                quarantine_result["rows"] = int(quarantine_result["rows"]) + int(charges["rows"])
                quarantine_result["rules"] = list(quarantine_result["rules"]) + [
                    {"rule": charges["rule"], "rows": int(charges["rows"])}]
            quarantine_by_table[name] = quarantine_result
            quality[name]["business_rule_quarantined"] = int(quarantine_result["rows"])
            quality[name]["business_rule_quarantine_rules"] = quarantine_result["rules"]
            quality[name]["source_metadata"] = source_metadata.get(name, {})
            if quarantine_result["rows"]:
                quality[name]["cleaned_rows"] = int(
                    con.execute(f"SELECT COUNT(*) FROM {qi(clean_table)}").fetchone()[0]
                )
                quality[name]["retention"] = (
                    quality[name]["cleaned_rows"] / max(quality[name]["raw_rows"], 1)
                )
                names = quality[name]["data_columns"]
                null_expr = ", ".join(
                    f"COUNT(*) FILTER (WHERE {qi(column)} IS NULL)" for column in names
                )
                null_values = con.execute(
                    f"SELECT {null_expr} FROM {qi(clean_table)}"
                ).fetchone()
                quality[name]["after_null_counts"] = {
                    column: int(null_values[index] or 0)
                    for index, column in enumerate(names)
                }
                quality[name]["columns"] = columns_for(con, clean_table)
                rules_text = "; ".join(
                    f"{item['rule']}: {item['rows']} row(s)"
                    for item in quarantine_result["rules"] if item["rows"]
                )
                audit_records.append(
                    f"{name}: quarantined {quarantine_result['rows']} row(s) from analysis; {rules_text}. "
                    "See quarantined_rows.csv for the source row number, reason, and row snapshot."
                )
            _profile_rows, column_profile_stats = _batch_column_profile_stats(
                con, clean_table, quality[name]["columns"]
            )
            profiles[name] = {
                "rows": quality[name]["cleaned_rows"],
                "columns": [
                    column_profile(
                        con, clean_table, column,
                        profile_stats=column_profile_stats[str(column["name"])],
                    )
                    for column in quality[name]["columns"]
                ],
            }
            _sp_t0 = time.perf_counter()
            semantic_frame = con.execute(
                f"SELECT * EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(clean_table)} LIMIT 1500"
            ).fetchdf()
            semantic_profile = profile_dataset(
                semantic_frame,
                source_name=name,
                business_definitions=biz_defs_doc,
            )
            _timings["semantic_profile"] += time.perf_counter() - _sp_t0
            metric_definition = quality[name].get("metric_definition", {})
            metric_name = (
                str(metric_definition.get("metric_name") or "revenue")
                if metric_definition.get("status") in {"proposed", "blocked"}
                else semantic_profile.primary_metric
            )
            metric_profile = next((column for column in semantic_profile.columns if column.name == metric_name), None)
            semantic_document = semantic_profile.to_dict()
            if metric_name and metric_name in {column["name"] for column in quality[name]["columns"]}:
                semantic_document["primary_metric"] = metric_name
                if metric_profile is None and metric_definition.get("status") == "proposed":
                    semantic_document.setdefault("columns", []).append({
                        "name": metric_name, "dtype": "DOUBLE", "role": "metric", "confidence": 1.0,
                        "non_null_count": int(quality[name]["cleaned_rows"]), "null_count": 0,
                        "coverage": 1.0, "distinct_count": None,
                        "numeric_parse_rate": min(metric_definition.get("numeric_parse_rates", {}).values(), default=1.0),
                        "unit": metric_definition.get("result_unit") or "currency",
                        "evidence": ["Derived from the verified formula in metric_definition."],
                    })
                    semantic_document.setdefault("metrics", []).append({
                        "column": metric_name, "kind": "revenue", "unit": metric_definition.get("result_unit") or "currency",
                        "confidence": 1.0, "aggregation": "sum", "evidence": [metric_definition.get("exact_expression")],
                    })
            raw_currency_hints = quality[name].get("raw_currency_hints") or {}
            if raw_currency_hints:
                for col_doc in semantic_document.get("columns", []) or []:
                    col_name = str(col_doc.get("name") or "")
                    hint = raw_currency_hints.get(col_name)
                    if hint:
                        patterns = list(col_doc.get("sample_patterns") or [])
                        if hint.get("mixed"):
                            for code in hint.get("currencies") or []:
                                tag = f"currency:{code}"
                                if tag not in patterns:
                                    patterns.append(tag)
                            col_doc["unit"] = "currency:MIXED"
                        else:
                            for tag in (f"currency:{hint['symbol']}", f"currency:{hint['code']}"):
                                if tag not in patterns:
                                    patterns.append(tag)
                            col_doc["unit"] = f"currency:{hint['symbol']}"
                        col_doc["sample_patterns"] = patterns
                for m_doc in semantic_document.get("metrics", []) or []:
                    col_name = str(m_doc.get("column") or "")
                    hint = raw_currency_hints.get(col_name)
                    if hint:
                        m_doc["unit"] = "currency:MIXED" if hint.get("mixed") else f"currency:{hint['symbol']}"
            semantic_profiles[name] = semantic_document
            metric_verification = None
            metric_exists = metric_name in {column["name"] for column in quality[name]["columns"]} if metric_name else False
            if metric_name and metric_exists:
                metric_total, metric_nulls, metric_rows = con.execute(
                    f"SELECT SUM(TRY_CAST({qi(metric_name)} AS DOUBLE)), "
                    f"COUNT(*) FILTER (WHERE {qi(metric_name)} IS NULL), COUNT(*) FROM {qi(clean_table)}"
                ).fetchone()
                exclusions = {
                    "empty_rows": ExclusionImpact(int(quality[name].get("empty_rows_removed", 0)), reason="Fully blank rows removed during cleaning."),
                    "sparse_rows": ExclusionImpact(int(quality[name].get("sparse_rows_removed", 0)), reason="Near-empty rows removed during cleaning."),
                    "duplicate_records": ExclusionImpact(int(quality[name].get("duplicate_rows_removed", 0)), reason="Exact duplicate rows or exact cross-sheet overlaps removed during cleaning."),
                    "conflicting_duplicate_keys": ExclusionImpact(int(quality[name].get("conflicting_key_rows", 0)), reason="Conflicting duplicate primary-key rows isolated to duplicate_key_conflicts.csv."),
                    "eligibility_quarantine": ExclusionImpact(int(quarantine_result["rows"]), reason="Cancelled, adjustment, or configured invalid rows isolated from metric scope."),
                }
                formula_derived = bool(metric_definition.get("status") == "proposed" and not metric_definition.get("standalone"))
                parse_rate = (
                    min(metric_definition.get("numeric_parse_rates", {}).values(), default=1.0)
                    if metric_definition.get("status") == "proposed"
                    else (metric_profile.numeric_parse_rate or 0.0)
                )
                metric_verification = verify_metric(MetricEvidence(
                    metric_name=str(metric_name),
                    value=None if quality[name].get("mixed_currency_detected") else metric_total,
                    unit=(
                        "currency:MIXED"
                        if quality[name].get("mixed_currency_detected")
                        else (metric_definition.get("result_unit") if metric_definition.get("status") == "proposed" else (metric_profile.unit if metric_profile else None))
                    ),
                    expected_unit=(metric_definition.get("result_unit") or "currency") if metric_definition.get("status") == "proposed" else (metric_profile.unit if metric_profile else None),
                    units_compatible=False if quality[name].get("mixed_currency_detected") else (metric_definition.get("units_compatible") if metric_definition.get("status") == "proposed" else True),
                    formula=metric_definition.get("exact_expression") if formula_derived else None,
                    formula_is_derived=formula_derived,
                    formula_valid=True if formula_derived else None,
                    formula_assumptions=tuple(metric_definition.get("assumptions", [])) if formula_derived else (),
                    expected_numeric=True, numeric_parse_rate=parse_rate,
                    unexpected_null_rows=int(metric_nulls or 0),
                    unexpected_null_rate=(int(metric_nulls or 0) / int(metric_rows)) if metric_rows else 0.0,
                    exclusions=exclusions,
                ))
                quality[name]["metric_verification"] = metric_verification.to_dict()
                if not isinstance(quality[name].get("metric_reconciliation"), dict):
                    quality[name]["metric_reconciliation"] = {
                        "metric": metric_name,
                        "cleaned_total_before_eligibility": None if quality[name].get("mixed_currency_detected") else json_safe(metric_total),
                        "rows_before_eligibility": int(metric_rows),
                        "interpretation": "Explicit source metric; eligibility exclusions are tracked separately.",
                    }
                else:
                    quality[name]["metric_reconciliation"]["cleaned_total_before_eligibility"] = (
                        None if quality[name].get("mixed_currency_detected") else json_safe(metric_total)
                    )
                    quality[name]["metric_reconciliation"]["rows_before_eligibility"] = int(metric_rows)
                quality[name]["metric_reconciliation"]["business_rule_total"] = (quarantine_result.get("metric_impact") or {}).get(metric_name)
                quality[name]["metric_reconciliation"]["business_rule_rows"] = int(quarantine_result["rows"])
            elif metric_definition.get("status") == "blocked":
                parse_rates = metric_definition.get("numeric_parse_rates", {})
                parse_rate = min(parse_rates.values()) if parse_rates else 0.0
                metric_verification = verify_metric(MetricEvidence(
                    metric_name="revenue", value=None, unit=None, expected_unit="currency",
                    units_compatible=metric_definition.get("units_compatible"), formula=metric_definition.get("exact_expression"),
                    formula_is_derived=True, formula_valid=False,
                    expected_numeric=True, numeric_parse_rate=parse_rate,
                    numeric_parse_failure_rows=sum(
                        max(0, round((1.0 - float(rate)) * int(quality[name]["raw_rows"])))
                        for rate in parse_rates.values() if rate is not None
                    ),
                ))
                quality[name]["metric_verification"] = metric_verification.to_dict()
            audit_records.extend(
                [
                    f"{name}: input rows={quality[name]['raw_rows']}",
                    f"{name}: cleaned rows={quality[name]['cleaned_rows']}",
                    f"{name}: blank rows removed="
                    f"{quality[name]['empty_rows_removed']}",
                    f"{name}: near-empty rows removed (<=25% of columns filled)="
                    f"{quality[name]['sparse_rows_removed']}",
                    f"{name}: sparse non-empty rows observed and retained="
                    f"{sparse_rows_observed_by_table[name]}",
                    f"{name}: exact duplicate rows removed="
                    f"{quality[name]['duplicate_rows_removed']}",
                    f"{name}: conflicting duplicate primary-key rows quarantined="
                    f"{quality[name].get('conflicting_key_rows', 0)} "
                    f"(distinct keys={quality[name].get('conflicting_key_distinct_keys', 0)})",
                    f"{name}: text values were trimmed; blank text normalized "
                    "to NULL.",
                    f"{name}: sample source row numbers for fully blank rows="
                    f"{quality[name]['empty_row_number_samples']}",
                ]
            )
            changes = quality[name].get("value_standardizations", [])
            if changes:
                audit_records.append(
                    f"{name}: standardized {len(changes)} inconsistent category value(s) "
                    f"covering {sum(item['rows'] for item in changes)} row(s); every change is listed "
                    "in value_standardization_log.csv."
                )
            for check in quality[name].get("timestamp_checks", []):
                audit_records.append(
                    f"{name}.{check['column']}: {check['action']}; "
                    f"parsed={check['parsed_values']}/{check['nonempty_values']}; invalid={check['invalid_values']}."
                )
            for check in quality[name].get("numeric_cast_checks", []):
                if check.get("attempted"):
                    audit_records.append(
                        f"{name}.{check['column']}: {check['action']}; "
                        f"parsed={check['parsed_values']}/{check['nonempty_values']}; "
                        f"invalid={check['invalid_values']}; "
                        f"parse_rate={check['parse_ratio']:.1%}."
                    )
            for check in quality[name].get("nonfinite_numeric_checks", []):
                audit_records.append(
                    f"{name}.{check['column']}: NaN/Infinity values normalized "
                    f"to NULL in the cleaned copy; count={check['count']}."
                )
            for check in quality[name].get("imputation_checks", []):
                audit_records.append(
                    f"{name}.{check['column']}: filled {check['missing_filled']} missing value(s) "
                    f"with {check['strategy']}={check['value']}; "
                    f"skewness={check.get('skewness')} where applicable."
                )

        quarantine_file = run_dir / "quarantined_rows.csv"
        quarantine_unmasked = protected_output_path(quarantine_file)
        try:
            quarantine_count = int(con.execute(
                "SELECT COUNT(*) FROM _datapilot_business_quarantine"
            ).fetchone()[0])
            con.execute(
                f"COPY (SELECT source_table, source_row_number, quarantine_reason, "
                f"CAST(source_values_json AS VARCHAR) AS source_values_json "
                f"FROM _datapilot_business_quarantine ORDER BY source_table, source_row_number) "
                f"TO {ql(str(quarantine_unmasked))} (HEADER, DELIMITER ',')"
            )
            finalize_sidecar(quarantine_unmasked, quarantine_file, run_name)  # PII masked before it reaches the deliverable name
        except duckdb.CatalogException:
            quarantine_count = 0
            with quarantine_file.open("w", encoding="utf-8-sig", newline="") as handle:
                csv.writer(handle).writerow(
                    ["source_table", "source_row_number", "quarantine_reason", "source_values_json"]
                )
        quarantine_summary = {
            "rows_quarantined": quarantine_count,
            "file": quarantine_file.name,
            "tables": quarantine_by_table,
        }
        conflict_tables = [
            (tbl_name, info["pk_conflict_table"])
            for tbl_name, info in quality.items()
            if info.get("pk_conflict_table") and int(info.get("conflicting_key_rows") or 0) > 0
        ]
        conflict_count = sum(int(info.get("conflicting_key_rows") or 0) for info in quality.values())
        conflict_file = run_dir / "duplicate_key_conflicts.csv"
        if conflict_tables:
            conflict_parts = []
            for _src_tbl, _ctbl in conflict_tables:
                conflict_parts.append(
                    f"SELECT __dp_source_table AS source_table, __dp_source_row_number AS source_row_number, "
                    f"__dp_pk_columns AS pk_columns, __dp_pk_value AS pk_value, "
                    f"__dp_conflict_reason AS conflict_reason, CAST(__dp_source_values_json AS VARCHAR) AS source_values_json "
                    f"FROM {qi(_ctbl)}"
                )
            conflict_unmasked = protected_output_path(conflict_file)
            con.execute(
                f"COPY ({' UNION ALL '.join(conflict_parts)} ORDER BY source_table, source_row_number) "
                f"TO {ql(str(conflict_unmasked))} (HEADER, DELIMITER ',')"
            )
            finalize_sidecar(conflict_unmasked, conflict_file, run_name)
            audit_records.append(
                f"Primary-key conflicts quarantined: {conflict_count} row(s) sharing duplicate primary keys "
                f"with conflicting values exported to {conflict_file.name}."
            )
            for _src_tbl, _ctbl in conflict_tables:
                con.execute(f"DROP TABLE IF EXISTS {qi(_ctbl)}")
        if returns_audit_frames:
            audit_all = pd.concat([f.assign(source_table=n) for n, f in returns_audit_frames.items()], ignore_index=True)
            _returns_final = run_dir / "matched_returns_audit.csv"
            audit_all.to_csv(protected_output_path(_returns_final), index=False, encoding="utf-8")
            finalize_sidecar(protected_output_path(_returns_final), _returns_final, run_name)
        write_value_standardization_log(run_dir / "value_standardization_log.csv", quality)

        schema_validation = validate_schema_profiles(profiles)
        _invalid_final, _future_final = run_dir / "invalid_timestamp_flags.csv", run_dir / "future_date_flags.csv"
        date_validation = write_timestamp_flags(
            con, raw_tables, clean_tables, profiles, quality,
            protected_output_path(_invalid_final), protected_output_path(_future_final),
        )
        finalize_sidecar(protected_output_path(_invalid_final), _invalid_final, run_name)
        finalize_sidecar(protected_output_path(_future_final), _future_final, run_name)
        for _raw_tbl in raw_tables.values():
            con.execute(f"DROP TABLE IF EXISTS {qi(_raw_tbl)}")
        for _clean_tbl in clean_tables.values():
            con.execute(f"DROP TABLE IF EXISTS {qi(f'normalized_{_clean_tbl}')}")
        try:
            con.execute("CHECKPOINT")
        except Exception:
            pass
        date_validation["invalid_file"], date_validation["future_file"] = _invalid_final.name, _future_final.name
        audit_records.extend([
            f"Invalid timestamp values flagged: {date_validation['invalid_timestamp_values']} (see {date_validation['invalid_file']}); no source rows deleted.",
            f"Future date values flagged: {date_validation['future_date_values']} (see {date_validation['future_file']}); no source rows deleted.",
        ])
        _outlier_final = run_dir / "outlier_flags.csv"
        outlier_summary = detect_iqr_outliers(
            con, clean_tables, profiles, protected_output_path(_outlier_final)
        )
        finalize_sidecar(protected_output_path(_outlier_final), _outlier_final, run_name)
        outlier_summary["file"] = _outlier_final.name
        audit_records.append(
            f"Semantic numeric and valid-range checks flagged={outlier_summary['flagged_rows']} values across "
            f"{len(outlier_summary['columns'])} target column(s); no values or rows were removed."
        )
        audit_records.extend(
            f"{check.get('method', 'Numeric check')} {check['table']}.{check['column']}: flagged {check['flagged_rows']} of "
            f"{check['non_null_values']} non-null values ({check['flagged_percent']:.3f}%); "
            "flagged only, not removed."
            for check in outlier_summary.get("columns", [])
        )
        _timings["clean"] = round(max(0.0, time.perf_counter() - _t_clean0 - _timings["semantic_profile"]), 3)
        _t_join0 = time.perf_counter()
        # Multi-table relationship detection runs once in the branch below.

        def export_table(
            con: Any,
            table: str,
            columns: list[str],
            output_path: Path,
            format: str = "both",
            partition_by: list[str] | None = None,
            compression: str = "snappy",
            hash_keys: list[str] | None = None,
        ) -> None:
            """Export a table to CSV and/or Parquet with optional Hive partitioning and Data Vault hash keys."""
            # Build column list with hash keys if specified
            export_columns = list(columns)
            if hash_keys:
                # Generate hash key expressions for Data Vault 2.0
                for hk in hash_keys:
                    if hk not in export_columns:
                        # Create hash key as first column
                        key_cols = [c.strip() for c in hk.split("+")]
                        if all(kc in columns for kc in key_cols):
                            hash_expr = "md5(" + " || '||' || ".join(f'CAST("{kc.replace(chr(34), chr(34)+chr(34))}" AS VARCHAR)' for kc in key_cols) + f") AS {hk}"
                            export_columns = [hash_expr] + export_columns

            # For the actual SELECT, we need the full expressions
            select_expressions = []
            for c in export_columns:
                if c.startswith("md5("):
                    select_expressions.append(c)
                elif c.startswith('f."') or (c.count('"') >= 2 and not c.startswith('"')):
                    # Already a qualified expression - strip the table prefix since export_table uses its own FROM
                    if c.startswith('d') and '.' in c:
                        # Has alias prefix like d0."column" - keep as-is
                        select_expressions.append(c)
                    else:
                        # Has f. prefix - strip it since export_table uses its own FROM clause
                        inner = c[2:]  # strip "f."
                        select_expressions.append(inner)
                else:
                    select_expressions.append('"' + c.replace('"', '""') + '"')
            select_sql = ", ".join(select_expressions)
            has_row_id = any(column["name"] == "__agent_source_row__" for column in columns_for(con, table))
            order_clause = ""
            if has_row_id:
                row_cnt_hint = next(
                    (int(v.get("cleaned_rows") or 0) for k, v in quality.items() if clean_tables.get(k) == table or table == k),
                    0,
                )
                if row_cnt_hint == 0:
                    row_cnt_hint = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0] or 0)
                if row_cnt_hint <= 100_000:
                    order_clause = f" ORDER BY {qi('__agent_source_row__')}"

            # CSV export (default format for cleaned tables to avoid partitioning conflict)
            if format in ("csv", "both"):
                csv_path = output_path.with_suffix(".csv")
                con.execute(
                    f"COPY (SELECT {select_sql} "
                    f"FROM {qi(table)}{order_clause}) TO {ql(csv_path)} "
                    "(HEADER, DELIMITER ',')"
                )

            # Parquet export with optional Hive partitioning
            # Note: Partitioning uses OVERWRITE on the parent directory, which can delete CSV files
            # So when partition_by is used, export CSV first, then Parquet uses a subpath
            if format in ("parquet", "both"):
                parquet_path = output_path.with_suffix(".parquet")
                if partition_by and all(p in columns for p in partition_by):
                    # Quote partition column names for Hive partitioning (handles spaces in column names)
                    partition_sql = ", ".join(f'"{p}"' for p in partition_by)
                    # Export to a separate parquet directory to avoid overwriting CSV
                    parquet_dir = output_path.with_suffix(".parquet")

                    # For date/timestamp columns, extract year/month for partitioning to avoid too many partitions
                    # Build select list with extracted date parts
                    from src.cleaning import is_date_like_column
                    select_with_date_parts = select_sql
                    partition_cols_with_parts = []
                    for p in partition_by:
                        if is_date_like_column(p):
                            # Sanitize column name for alias (replace spaces with underscore)
                            p_clean = p.replace(" ", "_").replace("-", "_")
                            # Add year/month extraction to select. Date-like columns may be
                            # stored as VARCHAR text (e.g. "1/12/2010 17:01"), so cast inside
                            # EXTRACT via TRY_CAST to avoid a date_part(STRING_LITERAL, VARCHAR)
                            # BinderException. TRY_CAST returns NULL for unparseable values.
                            select_with_date_parts += (
                                f", EXTRACT(YEAR FROM TRY_CAST(\"{p}\" AS TIMESTAMP)) AS {p_clean}_year, "
                                f"EXTRACT(MONTH FROM TRY_CAST(\"{p}\" AS TIMESTAMP)) AS {p_clean}_month"
                            )
                            partition_cols_with_parts.append(f"{p_clean}_year")
                            partition_cols_with_parts.append(f"{p_clean}_month")
                        else:
                            partition_cols_with_parts.append(f'"{p}"')

                    if partition_cols_with_parts:
                        partition_sql = ", ".join(partition_cols_with_parts)
                        con.execute(
                            f"COPY (SELECT {select_with_date_parts} "
                            f"FROM {qi(table)}{order_clause}) TO {ql(parquet_dir)} "
                            f"(FORMAT PARQUET, PARTITION_BY ({partition_sql}), COMPRESSION '{compression.upper()}', OVERWRITE true)"
                        )
                    else:
                        con.execute(
                            f"COPY (SELECT {select_sql} "
                            f"FROM {qi(table)}{order_clause}) TO {ql(parquet_dir)} "
                            f"(FORMAT PARQUET, COMPRESSION '{compression.upper()}', OVERWRITE true)"
                        )
                else:
                    con.execute(
                        f"COPY (SELECT {select_sql} "
                        f"FROM {qi(table)}{order_clause}) TO {ql(parquet_path)} "
                        f"(FORMAT PARQUET, COMPRESSION '{compression.upper()}', OVERWRITE true)"
                    )


        # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # SINGLE-CSV GENERIC FALLBACK MODE
        # If only one table is provided, skip join detection, domain plugins, and
        # multi-table star schema logic. Treat the single cleaned table as the
        # fact table and run a simplified analysis directly on it.
        # â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        domain_plugin = detect_domain(clean_tables, profiles)
        domain_analysis = {"detected": False, "kpis": {}, "insights": [], "warnings": [], "charts": [], "chart_insights": []}
        all_join_candidates: list[dict[str, Any]] = []
        is_single_table = len(clean_tables) == 1
        kpis: dict[str, Any] = {}
        candidates: list[dict[str, Any]] = []
        model_relationships: list[dict[str, Any]] = []
        if is_single_table:
            # The only table is both the fact table and the analysis table
            fact_name = next(iter(clean_tables))
            analysis_table = clean_tables[fact_name]
            master_sql = f"SELECT * FROM {qi(analysis_table)}"
            master_select = [
                f'"{col}"' for col in [c["name"] for c in profiles[fact_name]["columns"]]
                if not is_internal_column(str(col))
            ]
            join_sql = []
            applied_relationships = []
            joined_dataset = {}
            if domain_plugin:
                _t_dom0 = time.perf_counter()
                domain_analysis = domain_plugin.analyze(
                    con, clean_tables, profiles, run_dir, quality=quality, outlier_summary=outlier_summary,
                    semantic_profiles=semantic_profiles,
                    metric_verification={name: item.get("metric_verification") for name, item in quality.items()},
                )
                _timings["domain_plugin"] += time.perf_counter() - _t_dom0
                if domain_analysis.get("detected") and getattr(domain_plugin, "owns_final_dataset", False):
                    _tbls = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
                    _pref = domain_plugin.preferred_analysis_table(_tbls) if hasattr(domain_plugin, "preferred_analysis_table") else None
                    if _pref and _pref in _tbls:
                        analysis_table = _pref
        else:
            fact_name = select_fact_table(quality, profiles)
            shared_join_cache: dict[str, Any] = {"col": {}, "overlap": {}}
            all_join_candidates = detect_joins(con, fact_name, clean_tables, profiles, include_blocked=True, _cache=shared_join_cache)
            candidates = [
                item for item in all_join_candidates
                if item.get("join_allowed") or item.get("preaggregation_mode")
            ]
            model_relationships = infer_model_relationships(
                con,
                clean_tables,
                profiles,
                fact_name,
                _join_cache=shared_join_cache,
                _precomputed_joins={fact_name: all_join_candidates},
            )

            if use_ai and not domain_plugin:
                planner_context = _join_planner_context(con, clean_tables, profiles, candidates, fact_name)
                selected_ids = llm_choose(candidates, profiles, planner_context)
            else:
                selected_ids = []

            if not selected_ids:
                selected_ids = [
                    item["id"] for item in candidates
                ]

            candidate_map = {item["id"]: item for item in candidates}
            # The model may rank candidate relationships, but it must not suppress
            # a validated PK/FK join. Try AI-preferred candidates first, then every
            # remaining deterministic candidate; fanout validation below still gates use.
            ordered_ids = list(dict.fromkeys([
                *selected_ids,
                *(item["id"] for item in candidates),
            ]))
            selected = [
                candidate_map[item]
                for item in ordered_ids
                if item in candidate_map
                and (candidate_map[item].get("join_allowed", True) or candidate_map[item].get("preaggregation_mode"))
            ]

            fact_table = clean_tables[fact_name]
            fact_columns = [
                column["name"]
                for column in profiles[fact_name]["columns"]
                if not is_internal_column(str(column["name"]))
            ]
            master_select = [f'f."{name.replace(chr(34), chr(34)*2)}"' for name in fact_columns]
            join_sql: list[str] = []
            applied_relationships: list[dict[str, Any]] = []
            used_dimensions: set[str] = {fact_name}
            joined_aliases: dict[str, str] = {fact_name: "f"}

            def _normalized_join_value(table_alias: str, column_name: str, dtype: str, peer_type: str) -> str:
                value = f"{table_alias}.{qi(column_name)}"
                is_int = any(token in dtype for token in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT"))
                peer_is_string = any(token in peer_type for token in ("VARCHAR", "CHAR", "STRING", "TEXT"))
                if is_int and peer_is_string:
                    return f"TRY_CAST(NULLIF(TRIM(CAST({value} AS VARCHAR)), '') AS HUGEINT)"
                if any(token in dtype for token in ("VARCHAR", "CHAR", "STRING", "TEXT")) and any(token in peer_type for token in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT")):
                    return f"TRY_CAST(NULLIF(TRIM(CAST({value} AS VARCHAR)), '') AS HUGEINT)"
                if _numeric_type(dtype):
                    cast_type = "DOUBLE" if any(token in dtype for token in ("FLOAT", "DOUBLE", "REAL", "DECIMAL")) else "HUGEINT"
                    return f"TRY_CAST({value} AS {cast_type})"
                return f"NULLIF(TRIM(CAST({value} AS VARCHAR)), '')"

            def _attempt_join(left_name: str, left_alias: str, candidate: dict[str, Any], index: int, *, hop: int = 1) -> bool:
                nonlocal master_select
                dim_name = str(candidate["dimension_table"])
                if dim_name in used_dimensions:
                    return False

                alias = f"d{index}"
                dim_table = clean_tables[dim_name]
                left_keys = list(candidate.get("fact_columns") or [candidate["fact_column"]])
                dim_keys = list(candidate.get("dimension_columns") or [candidate["dimension_column"]])
                left_types = {str(column["name"]): str(column.get("type", "")).upper() for column in profiles[left_name]["columns"]}
                dim_types = {str(column["name"]): str(column.get("type", "")).upper() for column in profiles[dim_name]["columns"]}

                join_conditions = [
                    _normalized_join_value(left_alias, fk, left_types.get(fk, ""), dim_types.get(pk, ""))
                    + " = "
                    + _normalized_join_value(alias, pk, dim_types.get(pk, ""), left_types.get(fk, ""))
                    for fk, pk in zip(left_keys, dim_keys)
                ]
                normalized_dimension_keys = [
                    _normalized_join_value("d", pk, dim_types.get(pk, ""), left_types.get(fk, ""))
                    for fk, pk in zip(left_keys, dim_keys)
                ]
                join_source = dim_table
                if candidate.get("preaggregation_mode"):
                    join_source = _materialize_grain_safe_join_source(
                        con, dim_table, f"_join_prepared_{index}", profiles[dim_name]["columns"],
                        dim_keys, normalized_dimension_keys,
                    )
                sensitive_tokens = ("email", "phone", "address", "password", "token", "ssn", "passport")
                dim_cols = [
                    column["name"]
                    for column in profiles[dim_name]["columns"]
                    if column["name"] not in dim_keys
                    and not is_internal_column(str(column["name"]))
                    and not is_pii_column_name(str(column["name"]))
                    and not any(token in column["name"].casefold() for token in sensitive_tokens)
                ][:12]
                if candidate.get("preaggregation_mode"):
                    dim_cols.append("__joined_child_row_count")
                if not dim_cols:
                    return False

                proposed_select = master_select + [
                    f"{alias}.{qi(col)} AS {qi(dim_name + '__' + col)}"
                    for col in dim_cols
                ]

                def proposed_join_sql(source_table: str) -> tuple[str, str]:
                    proposed_join = (
                        f"LEFT JOIN {qi(source_table)} {alias} "
                        f"ON {' AND '.join(join_conditions)}"
                    )
                    proposed_sql = (
                        f"SELECT {', '.join(proposed_select)} "
                        f"FROM {qi(fact_table)} f "
                        + " ".join(join_sql + [proposed_join])
                    )
                    return proposed_join, proposed_sql

                proposed_join, proposed_sql = proposed_join_sql(join_source)

                try:
                    result_rows = int(
                        con.execute(
                            f"SELECT COUNT(*) FROM ({proposed_sql}) joined"
                        ).fetchone()[0]
                    )
                except duckdb.Error as exc:
                    candidate["join_allowed"] = False
                    candidate["block_reason"] = f"DuckDB rejected the validated join expression: {str(exc)[:300]}"
                    log.info("Skipped join %s after DuckDB rejected the candidate SQL: %s", candidate.get("id"), str(exc)[:300])
                    return False

                fact_rows = quality[fact_name]["cleaned_rows"]
                if result_rows > fact_rows * 1.01:
                    log.warning(
                        "Fan-out assertion failed for %s.%s -> %s.%s (%s > 1.01 x %s); retrying normalized-key aggregation.",
                        left_name, left_keys, dim_name, dim_keys, result_rows, fact_rows,
                    )
                    join_source = _materialize_grain_safe_join_source(
                        con, dim_table, f"_join_recovered_{index}", profiles[dim_name]["columns"],
                        dim_keys, normalized_dimension_keys,
                    )
                    proposed_join, proposed_sql = proposed_join_sql(join_source)
                    try:
                        result_rows = int(con.execute(f"SELECT COUNT(*) FROM ({proposed_sql}) joined").fetchone()[0])
                    except duckdb.Error as exc:
                        candidate["join_allowed"] = False
                        candidate["block_reason"] = f"Normalized-key fan-out recovery failed: {str(exc)[:300]}"
                        return False
                if result_rows > fact_rows * 1.01:
                    candidate["join_allowed"] = False
                    candidate["block_reason"] = f"Fan-out assertion failed after recovery: {result_rows:,} > 1.01 × {fact_rows:,}."
                    log.warning("Blocked join %s after normalized-key recovery retained fan-out.", candidate.get("id"))
                    return False
                metric_columns = [
                    str(column["name"]) for column in profiles[fact_name]["columns"]
                    if _numeric_type(str(column.get("type", "")))
                    and classify_column_role(str(column["name"]), dtype=str(column.get("type", ""))) == "metric"
                ]
                pre_totals: dict[str, Any] = {}
                post_totals: dict[str, Any] = {}
                for metric_column in metric_columns:
                    pre = con.execute(f"SELECT SUM(TRY_CAST({qi(metric_column)} AS DOUBLE)) FROM {qi(fact_table)}").fetchone()[0]
                    post = con.execute(f"SELECT SUM(TRY_CAST({qi(metric_column)} AS DOUBLE)) FROM ({proposed_sql}) joined").fetchone()[0]
                    pre_totals[metric_column], post_totals[metric_column] = json_safe(pre), json_safe(post)
                totals_match = all(
                    (pre_totals[key] is None and post_totals[key] is None)
                    or (pre_totals[key] is not None and post_totals[key] is not None
                        and abs(float(pre_totals[key]) - float(post_totals[key])) <= max(1e-6, abs(float(pre_totals[key])) * 1e-9))
                    for key in pre_totals
                )
                candidate["pre_join_rows"] = fact_rows
                candidate["post_join_rows"] = result_rows
                candidate["pre_join_metric_totals"] = pre_totals
                candidate["post_join_metric_totals"] = post_totals
                candidate["reconciliation_passed"] = result_rows == fact_rows and totals_match
                if not candidate["reconciliation_passed"]:
                    candidate["join_allowed"] = False
                    candidate["block_reason"] = "Pre/post join row counts or metric totals failed reconciliation."
                    return False

                candidate["join_allowed"] = True
                candidate.pop("block_reason", None)
                master_select = proposed_select
                join_sql.append(proposed_join)
                used_dimensions.add(dim_name)
                joined_aliases[dim_name] = alias
                applied_relationships.append(
                    {
                        "fromTable": left_name,
                        "fromColumn": left_keys[0],
                        "fromColumns": left_keys,
                        "toTable": dim_name,
                        "toColumn": dim_keys[0],
                        "toColumns": dim_keys,
                        "cardinality": _cardinality_label(candidate.get("cardinality")),
                        "observed_cardinality": candidate.get("cardinality"),
                        "crossFilterDirection": "single",
                        "fkValueCoverage": candidate["fk_value_coverage"],
                        "preaggregationMode": candidate.get("preaggregation_mode"),
                        "hop": hop,
                    }
                )
                return True

            if domain_plugin and getattr(domain_plugin, "owns_final_dataset", False):
                # Plugin owns canonical fact-grain SQL & tables in domain_plugin.analyze();
                # retain validated relationships from model_relationships without redundant join scans.
                applied_relationships = [
                    rel for rel in model_relationships if rel.get("usedInMasterTable")
                ] or list(model_relationships)
            else:
                join_idx = 0
                for candidate in selected:
                    if _attempt_join(fact_name, "f", candidate, join_idx, hop=1):
                        join_idx += 1

                # Multi-hop snowflake BFS: traverse dimensions joined onto other dimensions (e.g. orders -> customers -> segments)
                bfs_queue: list[tuple[str, int]] = [(rel["toTable"], 1) for rel in applied_relationships]
                while bfs_queue:
                    left_name, current_hop = bfs_queue.pop(0)
                    left_alias = joined_aliases.get(left_name)
                    if not left_alias:
                        continue
                    hop_candidates = [
                        item for item in detect_joins(con, left_name, clean_tables, profiles, include_blocked=True, _cache=shared_join_cache)
                        if item["dimension_table"] not in used_dimensions
                        and (item.get("join_allowed") or item.get("preaggregation_mode"))
                        and table_model_role(item["dimension_table"], profiles[item["dimension_table"]]["columns"], fact_name) != "child_line_item"
                    ]
                    for hop_cand in hop_candidates:
                        if hop_cand["dimension_table"] in used_dimensions:
                            continue
                        hop_cand["id"] = f"JH{len(all_join_candidates) + 1:04d}"
                        if _attempt_join(left_name, left_alias, hop_cand, join_idx, hop=current_hop + 1):
                            all_join_candidates.append(hop_cand)
                            bfs_queue.append((str(hop_cand["dimension_table"]), current_hop + 1))
                            join_idx += 1

            # Reclassify every joined FK/PK column as identifier so numeric FKs (e.g. cust_fk, seg_fk)
            # are excluded from downstream correlations, outlier flagging, and additive KPI candidates.
            joined_key_pairs: set[tuple[str, str]] = set()
            for rel in applied_relationships:
                for col in rel.get("fromColumns", []):
                    joined_key_pairs.add((str(rel["fromTable"]), str(col)))
                for col in rel.get("toColumns", []):
                    joined_key_pairs.add((str(rel["toTable"]), str(col)))
            for tbl_name, col_name in joined_key_pairs:
                for prof_col in (profiles.get(tbl_name) or {}).get("columns", []):
                    if str(prof_col.get("name")) == col_name:
                        prof_col["semantic_role"] = "identifier"
                        prof_col["additive"] = False
                for sem_col in (semantic_profiles.get(tbl_name) or {}).get("columns", []):
                    if str(sem_col.get("name")) == col_name:
                        sem_col["role"] = "identifier"
                        sem_col["semantic_role"] = "identifier"
                        sem_col["additive"] = False

            fact_projection = ", ".join('"' + name.replace(chr(34), chr(34)*2) + '"' for name in fact_columns)
            master_sql = (
                f"WITH fact_base AS (SELECT {fact_projection} FROM {qi(fact_table)}) "
                f"SELECT {', '.join(master_select)} FROM fact_base f "
                + " ".join(join_sql)
            )

            # Detect domain plugin for multi-table mode
            analysis_table = "_agent_final_joined"

            if domain_plugin:
                # Run domain-specific analysis
                _t_dom0 = time.perf_counter()
                domain_analysis = domain_plugin.analyze(
                    con, clean_tables, profiles, run_dir, quality=quality, outlier_summary=outlier_summary,
                    semantic_profiles=semantic_profiles,
                    metric_verification={name: item.get("metric_verification") for name, item in quality.items()},
                )
                _timings["domain_plugin"] += time.perf_counter() - _t_dom0
                if domain_analysis.get("detected"):
                    if getattr(domain_plugin, "owns_final_dataset", False):
                        _tbls = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
                        _pref = domain_plugin.preferred_analysis_table(_tbls) if hasattr(domain_plugin, "preferred_analysis_table") else None
                        if _pref and _pref in _tbls:
                            analysis_table = _pref
                        else:
                            con.execute(f"CREATE OR REPLACE TEMP VIEW {qi(analysis_table)} AS {master_sql}")
                    else:
                        con.execute(f"CREATE OR REPLACE TEMP VIEW {qi(analysis_table)} AS {master_sql}")
                else:
                    con.execute(f"CREATE OR REPLACE TEMP VIEW {qi(analysis_table)} AS {master_sql}")
            else:
                con.execute(f"CREATE OR REPLACE TEMP VIEW {qi(analysis_table)} AS {master_sql}")


        # Prepare every canonical master table only after the single-table or
        # relational/domain source has been selected. This shared path keeps
        # single-file uploads and multi-table archives on the same EDA contract.
        master_preparation = prepare_master_analytics_for_eda(con, analysis_table)
        analysis_table = str(master_preparation["table"])
        analysis_statistical_table = str(master_preparation["statistics_table"])
        write_json(run_dir / "analysis_preparation.json", master_preparation["audit"])
        analysis_master_sql = f"SELECT * FROM {qi(analysis_table)}"
        _contract_cols = columns_for(con, analysis_table)
        _fact_semantic_doc = semantic_profiles.get(fact_name, {})
        _fact_pm = str(_fact_semantic_doc.get("primary_metric") or "")
        _contract_col_names = {str(c.get("name") or "") for c in _contract_cols}
        if (
            not _fact_pm
            or _fact_pm not in _contract_col_names
            or (domain_analysis.get("detected") and getattr(domain_plugin, "owns_final_dataset", False))
        ):
            _sp_t0 = time.perf_counter()
            _analysis_sem_df = con.execute(
                f"SELECT * EXCLUDE ({qi('__agent_source_row__')}) FROM {qi(analysis_table)} LIMIT 1500"
                if "__agent_source_row__" in _contract_col_names
                else f"SELECT * FROM {qi(analysis_table)} LIMIT 1500"
            ).fetchdf()
            _analysis_sem_doc = profile_dataset(
                _analysis_sem_df,
                source_name=analysis_table,
                business_definitions=biz_defs_doc,
            ).to_dict()
            _timings["semantic_profile"] += time.perf_counter() - _sp_t0
            if not _analysis_sem_doc.get("domain") or _analysis_sem_doc.get("domain") == "unknown":
                if _fact_semantic_doc.get("domain"):
                    _analysis_sem_doc["domain"] = _fact_semantic_doc["domain"]
            _fact_semantic_doc = _analysis_sem_doc
        if domain_analysis.get("detected") and domain_plugin:
            _contract_domain = str(getattr(domain_plugin, "domain_id", "") or _fact_semantic_doc.get("domain") or "unknown")
        else:
            _contract_domain = str(_fact_semantic_doc.get("domain") or "unknown")
        semantic_contract = resolve_semantic_contract(
            _fact_semantic_doc,
            _contract_cols,
            metric_verification=quality[fact_name].get("metric_verification"),
            domain=_contract_domain,
            business_definitions=biz_defs_doc,
        )
        from .config import Settings, dotenv_disabled, load_settings
        from .semantic_plan import generate_and_execute_semantic_plan, launch_semantic_plan_llm_future
        _pipeline_settings = Settings(_env_file=None) if dotenv_disabled() else load_settings()
        _early_schema = {
            "factTable": fact_name,
            "tables": [
                {
                    "name": t_name,
                    "rows": int(quality.get(t_name, {}).get("cleaned_rows") or 0),
                    "columns": [
                        c for c in profiles[t_name]["columns"]
                        if not is_internal_column(str(c["name"]))
                    ],
                }
                for t_name in profiles
            ],
            "relationships": model_relationships,
            "masterTableRelationships": applied_relationships,
        }
        _plugin_currency = (
            domain_plugin.get_currency_hint()
            if domain_plugin and domain_analysis.get("detected") and hasattr(domain_plugin, "get_currency_hint")
            else None
        )
        _pre_currency = _plugin_currency or {"code": semantic_contract.get("unit"), "symbol": None}
        _early_pii_cols = {
            str(col.get("name") or "")
            for tbl in profiles.values()
            for col in (tbl.get("columns") or [])
            if isinstance(col, dict) and col.get("pii_redacted") and col.get("name")
        }
        _sp_llm_future = launch_semantic_plan_llm_future(
            con,
            analysis_table=analysis_table,
            fact_name=fact_name,
            profiles=profiles,
            model_schema=_early_schema,
            currency=_pre_currency,
            use_ai=bool(use_ai),
            settings=_pipeline_settings,
            pii_columns=_early_pii_cols,
        )

        if domain_analysis.get("detected"):
            joined_dataset = domain_analysis.get("joined_dataset", {})
        else:
            joined_dataset, joined_kpis = _generic_joined_dataset(
                con, analysis_master_sql, fact_name, _contract_cols,
                fact_table=clean_tables[fact_name],
                metric_definition=quality[fact_name].get("metric_definition"),
                fact_quality=quality[fact_name], applied_relationships=applied_relationships,
                preferred_metric=semantic_contract.get("metric"),
                preferred_agg=str(semantic_contract.get("metric_agg") or "sum"),
                clean_tables=clean_tables,
                business_definitions=biz_defs_doc,
            )
            kpis.update(joined_kpis)

        # Preserve the legacy per-table export for multi-table runs and
        # non-comma-delimited single-source files. The canonical single-table
        # output remains master_analytics.csv.
        legacy_single_source_export = (
            is_single_table
            and len(files) == 1
            and files[0].suffix.lower() in {".csv", ".txt"}
            and detect_delimiter(files[0]) != ","
        )
        if not is_single_table or legacy_single_source_export:
            for name, table in clean_tables.items():
                columns = [
                    c["name"] for c in profiles[name]["columns"]
                    if not is_internal_column(str(c["name"]))
                ]
                path = run_dir / f"cleaned_{name}"
                export_table(con, table, columns, path, format="csv")

        # ──────────────────────────────────────────────────────────────────────────────
        # MASTER ANALYTICS EXPORT & SQL DOCUMENTATION
        # ──────────────────────────────────────────────────────────────────────────────
        # Export ONE canonical master CSV (final_analytics_dataset.csv) and internal Parquet
        master_path = run_dir / "master_analytics"
        canonical_csv_path = run_dir / "final_analytics_dataset"
        actual_columns = [
            col["name"] for col in columns_for(con, analysis_table)
            if not is_internal_column(str(col["name"]))
        ]
        # Internal Parquet powers read-only DuckDB/Hive Ask AI queries without duplicating huge CSVs.
        export_table(con, analysis_table, actual_columns, master_path, format="parquet")
        domain_built_final = bool(
            domain_plugin
            and getattr(domain_plugin, "owns_final_dataset", False)
            and domain_analysis.get("detected")
            and canonical_csv_path.with_suffix(".csv").is_file()
        )
        if not domain_built_final:
            export_table(con, analysis_table, actual_columns, canonical_csv_path, format="csv")
        # Remove legacy duplicate master_analytics.csv if present so only final_analytics_dataset.csv exists.
        legacy_master_csv = run_dir / "master_analytics.csv"
        if legacy_master_csv.is_file():
            try:
                legacy_master_csv.unlink()
            except OSError:
                pass
        _gov_master_csv = "eligible_analytics_dataset.csv" if (run_dir / "eligible_analytics_dataset.csv").is_file() else "final_analytics_dataset.csv"
        _protected_join_keys: set[str] = set()
        for _rel in [*(model_relationships or []), *(applied_relationships or [])]:
            for _rk in ("fromColumn", "toColumn", "fact_column", "dimension_column"):
                if _rel.get(_rk):
                    _protected_join_keys.add(str(_rel[_rk]))
            for _rk in ("fact_columns", "dimension_columns"):
                for _c in (_rel.get(_rk) or []):
                    if _c:
                        _protected_join_keys.add(str(_c))
        for _q_info in quality.values():
            for _ek in (_q_info.get("explicit_key_columns") or []):
                _protected_join_keys.add(str(_ek))
        _governance_res: dict[str, Any] = {}
        try:
            # Release DuckDB buffer pool pressure before running secondary governance & Hive connections.
            try:
                con.execute("CHECKPOINT")
                con.execute("SET memory_limit='256MB'")
            except Exception:
                pass
            import gc as _gc_pre_gov
            _gc_pre_gov.collect()
            _governance_res = apply_governance_outputs(
                run_dir,
                run_id=run_name,
                input_files=files,
                master_csv=_gov_master_csv,
                raw_checksums=raw_checksums,
                protected_join_keys=_protected_join_keys,
            ) or {}
        except Exception as exc:
            write_json(run_dir / "governance_error.json", {"status": "FAILED", "error": str(exc)})
            # Fail closed: a PII-masking failure must not ship unmasked exports.
            raise RuntimeError(f"Governance/PII masking failed; refusing to publish unmasked exports: {exc}") from exc
        _semantic_pii_cols = set(_early_pii_cols) | {str(c) for c in (_governance_res.get("pii_columns") or []) if c}
        _free_text_col_keys = {
            str(col.get("name") or "").casefold()
            for tbl in profiles.values()
            for col in (tbl.get("columns") or [])
            if isinstance(col, dict) and str(col.get("semantic_role") or "").casefold() == "free_text"
        }
        _text_mining_blocked_pii = {c for c in _semantic_pii_cols if c.casefold() not in _free_text_col_keys}
        relational_analysis = run_hive_analytics(
            master_path.with_suffix(".parquet"),
            run_dir,
            preferred_metric=semantic_contract.get("metric"),
            preferred_agg=str(semantic_contract.get("metric_agg") or "sum"),
        )
        from .currency import detect_currency
        relational_analysis["currency"] = detect_currency(
            master_path.with_suffix(".parquet"),
            domain_plugin.domain_id if domain_plugin else None,
            semantic_profiles,
            files,
            currency_override=currency_override,
        )
        try:
            from .config import heavy_duckdb_memory_limit as _heavy_duck_limit
            con.execute(f"SET memory_limit='{_heavy_duck_limit(memory_limit)}'")
        except Exception:
            pass
        write_json(run_dir / "relational_analysis.json", relational_analysis)

        # Phase 2: Domain-agnostic LLM-assisted Semantic Plan + Deterministic DuckDB KPIs/Deep Dives
        from .enrichment_analytics import (
            audit_temporal_anomalies,
            compute_geospatial_haversine,
            mine_free_text_columns,
            reconcile_monetary_ledgers,
        )
        _enrichment_state: dict[str, Any] = {"done": False, "error": None}

        def _run_enrichment_analyzers() -> None:
            if _enrichment_state["done"]:
                return
            try:
                _other: dict[str, Any] = {}

                def _run_non_text() -> None:
                    _other["geo"] = compute_geospatial_haversine(con, run_dir, clean_tables, analysis_table)
                    _other["ledger"] = reconcile_monetary_ledgers(con, run_dir, clean_tables)
                    _other["temporal"] = audit_temporal_anomalies(run_dir, analysis_table=analysis_table, con=con)

                _txt = mine_free_text_columns(
                    con,
                    run_dir,
                    clean_tables,
                    analysis_table,
                    use_ai=bool(use_ai),
                    settings=_pipeline_settings,
                    on_llm_pending=_run_non_text,
                    pii_columns=_text_mining_blocked_pii,
                )
                if "geo" not in _other:
                    _run_non_text()
                _enrichment_state["result"] = (_other["geo"], _txt, _other["ledger"], _other["temporal"])
                _enrichment_state["done"] = True
            except Exception as exc:
                _enrichment_state["error"] = exc
                raise

        _raw_currency_warnings: list[dict[str, Any]] = []
        for _t_name, _q_info in quality.items():
            for _col_name, _hint in (_q_info.get("raw_currency_hints") or {}).items():
                if isinstance(_hint, dict) and _hint.get("mixed"):
                    _raw_currency_warnings.append({
                        "table": _t_name,
                        "column": _col_name,
                        "detected_markers": list(_hint.get("currencies") or []),
                        "currency_counts": dict(_hint.get("counts") or {}),
                    })
        _sp_plan_t0 = time.perf_counter()
        semantic_plan = generate_and_execute_semantic_plan(
            con,
            run_dir,
            analysis_table=analysis_table,
            fact_name=fact_name,
            profiles=profiles,
            semantic_profiles=semantic_profiles,
            model_schema=_early_schema,
            clean_tables=clean_tables,
            currency=relational_analysis.get("currency"),
            use_ai=bool(use_ai),
            settings=_pipeline_settings,
            on_llm_pending=_run_enrichment_analyzers,
            llm_future=_sp_llm_future,
            pii_columns=_semantic_pii_cols,
            raw_currency_warnings=_raw_currency_warnings,
        )
        _timings["semantic_profile"] += time.perf_counter() - _sp_plan_t0
        _timings["join_mart"] += max(0.0, time.perf_counter() - _t_join0 - _timings["domain_plugin"] - (time.perf_counter() - _sp_plan_t0))
        if _enrichment_state["error"] is not None:
            raise _enrichment_state["error"]
        if not _enrichment_state["done"]:
            _run_enrichment_analyzers()
        for _ckpi in semantic_plan.get("executed_custom_kpis") or []:
            if isinstance(_ckpi, dict) and _ckpi.get("key") and _ckpi.get("value") is not None:
                kpis.setdefault(str(_ckpi["key"]), _ckpi["value"])
        if semantic_plan.get("executed_custom_kpis"):
            relational_analysis["custom_kpis"] = semantic_plan["executed_custom_kpis"]
            _fact_mdef = (quality.get(fact_name) or {}).get("metric_definition")
            if isinstance(_fact_mdef, dict) and _fact_mdef.get("status") == "not_proposed":
                _first_kpi = semantic_plan["executed_custom_kpis"][0]
                quality[fact_name]["metric_definition"] = {
                    **_fact_mdef,
                    "status": "proposed_via_semantic_plan",
                    "metric_name": _first_kpi.get("name"),
                    "exact_expression": _first_kpi.get("sql"),
                    "result_unit": _first_kpi.get("unit") or "number",
                    "value": _first_kpi.get("value"),
                    "source": "semantic_plan.json",
                }
        _existing_q_titles = {str(q.get("title") or "").casefold() for q in relational_analysis.get("queries", []) if isinstance(q, dict)}
        for _dq in semantic_plan.get("executed_deep_dives") or []:
            if isinstance(_dq, dict) and str(_dq.get("title") or "").casefold() not in _existing_q_titles:
                relational_analysis.setdefault("queries", []).append({
                    "title": _dq["title"],
                    "sql": _dq["sql"],
                    "columns": _dq.get("columns", []),
                    "row_count": _dq.get("row_count", 0),
                    "rows": _dq.get("rows", []),
                    "source": "semantic_plan",
                })
                _existing_q_titles.add(str(_dq["title"]).casefold())
        relational_analysis["query_count"] = len(relational_analysis.get("queries", []))
        for _mwarn in semantic_plan.get("mixed_currency_warnings") or []:
            audit_records.append(
                f"Mixed currency markers detected in {_mwarn.get('column')}: {', '.join(_mwarn.get('detected_markers') or [])}."
            )
        write_json(run_dir / "relational_analysis.json", relational_analysis)

        # Auto-triggered domain-agnostic enrichment analyzers (already overlapped during semantic_plan LLM wait when use_ai=True)
        geo_enrichment, text_mining, ledger_reconciliation, temporal_audit = _enrichment_state["result"]
        enrichment_analytics = {
            "geospatial": geo_enrichment,
            "text_mining": text_mining,
            "ledger_reconciliation": ledger_reconciliation,
            "temporal_audit": temporal_audit,
        }
        enrichment_insights: list[str] = [
            *geo_enrichment.get("insights", []),
            *text_mining.get("insights", []),
            *ledger_reconciliation.get("insights", []),
            *temporal_audit.get("insights", []),
        ]
        if geo_enrichment.get("chart_file"):
            chart_abs = str(run_dir / geo_enrichment["chart_file"])
            if chart_abs not in domain_analysis.setdefault("charts", []):
                domain_analysis["charts"].append(chart_abs)

        # SQL is documented so projections, grain, key checks, and joins are reviewable.
        # When the domain plugin already wrote canonical order-grain master_join_query.sql, preserve it.
        if not (domain_built_final and (run_dir / "master_join_query.sql").is_file()):
            sql_lines = ["-- Load each cleaned source CSV as a named view using explicit projections."]
            for name in clean_tables:
                source_columns = [
                    column["name"] for column in profiles[name]["columns"]
                    if not is_internal_column(str(column["name"]))
                ]
                projection = ", ".join('"' + column.replace('"', '""') + '"' for column in source_columns)
                source_file = "final_analytics_dataset.csv" if is_single_table else f"cleaned_{name}.csv"
                sql_lines.extend([
                    f"-- Source view for cleaned table {name}; explicit schema column list.",
                    f"CREATE OR REPLACE VIEW {qi(name)} AS "
                    f"SELECT {projection} FROM read_csv_auto("
                    f"{ql(source_file)}, header=true, sample_size=-1);",
                    "",
                ])
            sql_lines.extend([
                "-- DuckDB uses hash joins; ART indexes do not accelerate joins/aggregations.",
                "-- Keep projections narrow and inspect actual plans with EXPLAIN ANALYZE.",
                "-- The fact CTE preserves the fact grain; each joined dimension contributes at most 12 non-key, non-sensitive columns.",
                "CREATE OR REPLACE VIEW final_analytics_dataset AS",
            ])
            if is_single_table:
                # Single-table mode: simple SELECT from the cleaned table
                single_table_name = next(iter(clean_tables))
                sql_lines.append(f"SELECT {', '.join(master_select)} FROM {qi(single_table_name)};")
            else:
                # Multi-table mode: fact CTE with LEFT JOINs
                sql_lines.extend([
                    f"WITH fact_base AS (SELECT {fact_projection} FROM {qi(fact_name)})",
                    f"SELECT {', '.join(master_select)}",
                    "FROM fact_base f",
                ])
                for join, relationship in zip(join_sql, applied_relationships):
                    sql_lines.extend([
                        f"-- {relationship['cardinality']} relationship: "
                        f"{relationship['fromTable']}.{relationship['fromColumn']} -> "
                        f"{relationship['toTable']}.{relationship['toColumn']}; "
                        f"FK value coverage={relationship['fkValueCoverage']:.1%}. "
                        "LEFT JOIN preserves unmatched fact rows.",
                        join,
                    ])
                sql_lines[-1] += ";"
                diagnostic_projection = ", ".join('"' + name.replace(chr(34), chr(34)*2) + '"' for name in fact_columns[:8])
                sql_lines.append(
                    "-- To inspect its plan in DuckDB, run: EXPLAIN ANALYZE SELECT "
                    f"{diagnostic_projection} FROM final_analytics_dataset;"
                )
            (run_dir / "master_join_query.sql").write_text(
                "\n".join(sql_lines) + "\n",
                encoding="utf-8",
            )

        # Detect same-named columns whose inferred types disagree.
        type_map: dict[str, dict[str, list[str]]] = {}
        for table_name, info in profiles.items():
            for column in info["columns"]:
                key = re.sub(r"[^a-z0-9]", "", column["name"].lower())
                type_map.setdefault(key, {}).setdefault(
                    column["type"], []
                ).append(table_name)

        drift = []
        for normalized_name, types in type_map.items():
            if len(types) > 1:
                drift.append(
                    {"normalized_column": normalized_name, "types": types}
                )

        # KPI cards and business metrics share the actual exported final join.
        # KPIs already populated above for both single and multi-table modes
        if "fact_table" not in kpis:
            kpis["fact_table"] = fact_name
            kpis["fact_rows"] = quality[fact_name]["cleaned_rows"]

        business_analysis = analyze_joined_business_metrics(
            con,
            analysis_table,
            columns_for(con, analysis_table),
            preferred_metric=semantic_contract.get("metric"),
            preferred_agg=str(semantic_contract.get("metric_agg") or "sum"),
            domain=str(semantic_contract.get("domain") or "unknown"),
            mixed_currency=bool(semantic_plan.get("mixed_currency_warnings") or any(q.get("mixed_currency_detected") for q in quality.values())),
            fiscal_year_start_month=fy_start_month,
            business_definitions=biz_defs_doc,
        )
        kpis.update(business_analysis.get("kpis", {}))
        kpis.update(domain_analysis.get("kpis", {}))
        if enrichment_insights:
            existing_findings = business_analysis.setdefault("findings", [])
            for _ei in enrichment_insights:
                if _ei and _ei not in existing_findings:
                    existing_findings.append(_ei)

        dataset_reconciliation = _dataset_reconciliation(
            con,
            fact_name,
            clean_tables[fact_name],
            quality[fact_name],
            semantic_profiles.get(fact_name, {}),
            metric_override=semantic_contract.get("metric"),
            metric_agg=str(semantic_contract.get("metric_agg") or "sum"),
            analysis_table=analysis_table,
            domain_override=str(semantic_contract.get("domain") or ""),
        )
        if domain_plugin and getattr(domain_plugin, "owns_final_dataset", False) and domain_analysis.get("detected"):
            _tbls_rec = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
            _audit_mart = "_olist_order_analytics" if "_olist_order_analytics" in _tbls_rec else analysis_table
            olist_reconciliation = _olist_grain_reconciliation(con, clean_tables, profiles, _audit_mart)
            dataset_reconciliation.setdefault("row_counts", {}).update(olist_reconciliation.get("row_counts") or {})
            dataset_reconciliation.setdefault("metric_totals", {}).update(olist_reconciliation.get("metric_totals") or {})
            dataset_reconciliation.setdefault("entity_coverage", {}).update(olist_reconciliation.get("entity_coverage") or {})
            try:
                updated_q_count = int(con.execute("SELECT COUNT(*) FROM _datapilot_business_quarantine").fetchone()[0] or 0)
                if updated_q_count > quarantine_count:
                    quarantine_count = updated_q_count
                    quarantine_unmasked = protected_output_path(quarantine_file)
                    con.execute(
                        f"COPY (SELECT source_table, source_row_number, quarantine_reason, "
                        f"CAST(source_values_json AS VARCHAR) AS source_values_json "
                        f"FROM _datapilot_business_quarantine ORDER BY source_table, source_row_number) "
                        f"TO {ql(str(quarantine_unmasked))} (HEADER, DELIMITER ',')"
                    )
                    finalize_sidecar(quarantine_unmasked, quarantine_file, run_name)
                    quarantine_summary["rows_quarantined"] = quarantine_count
                q_grouped = con.execute(
                    "SELECT source_table, quarantine_reason, COUNT(*) FROM _datapilot_business_quarantine GROUP BY 1, 2 ORDER BY 1, 2"
                ).fetchall()
                by_table_reasons: dict[str, list[dict[str, Any]]] = {}
                reason_totals: dict[str, int] = {}
                for src_tbl, q_reason, q_cnt in q_grouped:
                    tbl_name = str(src_tbl)
                    cnt_int = int(q_cnt or 0)
                    if cnt_int <= 0:
                        continue
                    reason_text = str(q_reason or "Business-rule exclusion")
                    by_table_reasons.setdefault(tbl_name, []).append({"rule": reason_text, "rows": cnt_int})
                    reason_totals[reason_text] = reason_totals.get(reason_text, 0) + cnt_int
                orders_tbl = str(olist_reconciliation.get("orders_table") or "")
                excluded_val = (olist_reconciliation.get("metric_totals") or {}).get("excluded_cancelled_sales_value")
                for tbl_name, rules_list in by_table_reasons.items():
                    tbl_total = sum(int(item["rows"]) for item in rules_list)
                    existing_entry = quarantine_by_table.get(tbl_name) or {"rows": 0, "rules": [], "metric_impact": {}}
                    if tbl_total > int(existing_entry.get("rows") or 0):
                        impact_map = dict(existing_entry.get("metric_impact") or {})
                        if tbl_name == orders_tbl and excluded_val is not None:
                            impact_map["gmv"] = {"excluded_value": excluded_val}
                        quarantine_by_table[tbl_name] = {
                            "rows": tbl_total,
                            "rules": rules_list,
                            "metric_impact": impact_map,
                        }
                        if tbl_name in quality and isinstance(quality[tbl_name], dict):
                            raw_tbl_rows = int(quality[tbl_name].get("raw_rows") or 0)
                            clean_tbl_rows = int(quality[tbl_name].get("cleaned_rows") or 0)
                            elig_tbl_rows = max(0, clean_tbl_rows - tbl_total)
                            quality[tbl_name]["ingestion_retention"] = clean_tbl_rows / max(raw_tbl_rows, 1)
                            quality[tbl_name]["eligible_rows"] = elig_tbl_rows
                            quality[tbl_name]["analytical_retention"] = elig_tbl_rows / max(raw_tbl_rows, 1)
                            quality[tbl_name]["retention"] = quality[tbl_name]["analytical_retention"]
                            quality[tbl_name]["business_rule_quarantined"] = tbl_total
                            quality[tbl_name]["business_rule_quarantine_rules"] = rules_list
                            quality[tbl_name]["business_rule_metric_impact"] = impact_map
                if isinstance(domain_analysis.get("eligibility"), dict):
                    domain_analysis["eligibility"]["business_rule_quarantined_source_rows"] = quarantine_count
                    if reason_totals:
                        domain_analysis["eligibility"]["quarantined_by_reason"] = reason_totals
            except duckdb.Error:
                pass
        row_reconciliation = dataset_reconciliation.get("row_counts") or {}
        metric_totals = dataset_reconciliation["metric_totals"]
        non_merchandise_label = str(metric_totals.get("non_merchandise_label") or "Shipping / Non-Merchandise Fees")
        if metric_totals.get("all_eligible_revenue") is not None:
            kpis["all_eligible_revenue"] = metric_totals["all_eligible_revenue"]
        if metric_totals.get("net_merchandise_revenue") is not None:
            kpis["net_merchandise_revenue"] = metric_totals["net_merchandise_revenue"]
            kpis["shipping_fees_manual_adjustments"] = metric_totals["shipping_fees_manual_adjustments"]
            if isinstance(joined_dataset, dict):
                cards = joined_dataset.setdefault("kpi_cards", [])
                cards.extend([
                    {"key": "net_merchandise_revenue", "label": "Net merchandise revenue", "display": _display_number(metric_totals["net_merchandise_revenue"], 2), "note": "Eligible primary metric excluding exact-matched non-merchandise charge codes."},
                    {"key": "shipping_fees_manual_adjustments", "label": non_merchandise_label, "display": _display_number(metric_totals["shipping_fees_manual_adjustments"], 2), "note": "Eligible primary metric for non-merchandise shipping or charge codes."},
                ])

        cohort_rfm_payload: dict[str, Any] = {"module": "cohort_rfm", "status": "skipped", "reason": "Customer, event date, or verified monetary fields were not available."}
        _t_st0 = time.perf_counter()
        rfm_columns = columns_for(con, clean_tables[fact_name])
        rfm_date = _event_date_column(
            rfm_columns,
            accounting_basis=accounting_basis,
            primary_date_column=explicit_primary_date,
        )
        rfm_customer = dataset_reconciliation["customer_column"]
        rfm_order = dataset_reconciliation["order_column"]
        rfm_metric = dataset_reconciliation["metric_column"]
        if rfm_date and rfm_customer and rfm_metric:
            try:
                rfm_profile = dict(semantic_profiles.get(fact_name) or {})
                # The semantic profiler can label a single business date as
                # ambiguous when its meaning is inferred from values alone.
                # The event-field selector has already ranked event timestamps
                # ahead of metadata timestamps, so pass that verified choice
                # through explicitly for downstream RFM.
                rfm_profile["primary_event_timestamp"] = rfm_date
                cohort_rfm_payload = _cohort_rfm_from_duckdb(
                    con,
                    clean_tables[fact_name],
                    rfm_columns,
                    rfm_customer,
                    rfm_date,
                    rfm_metric,
                    rfm_order,
                    rfm_profile,
                    quality[fact_name].get("metric_verification"),
                    quality[fact_name].get("metric_definition"),
                )
                write_json(run_dir / "cohort_rfm.json", cohort_rfm_payload)
            except Exception as exc:
                cohort_rfm_payload = {"module": "cohort_rfm", "status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                audit_records.append(f"Full-table RFM could not be built: {type(exc).__name__}: {exc}")
        dataset_reconciliation["rfm_status"] = cohort_rfm_payload.get("status")

        # Write domain analysis output if detected
        if domain_analysis.get("detected") and domain_plugin:
            domain_output = {
                "domain": domain_plugin.domain_id,
                "domain_name": domain_plugin.domain_name,
                "tables": domain_analysis.get("tables", {}),
                "master_file": domain_analysis.get("master_file"),
                "kpis": domain_analysis.get("kpis", {}),
                "insights": domain_analysis.get("insights", []),
                "warnings": domain_analysis.get("warnings", []),
                "correlations": domain_analysis.get("correlations", []),
                "statistical_tests": domain_analysis.get("statistical_tests", []),
                "feature_importance": domain_analysis.get("feature_importance", []),
                "analysis_warnings": domain_analysis.get("analysis_warnings", []),
                "domain_quality_flagged": domain_analysis.get("domain_quality_flagged", 0),
                "domain_quality_removed": domain_analysis.get("domain_quality_removed", 0),
                "domain_quality_retained": domain_analysis.get("domain_quality_retained", 0),
                "chart_insights": domain_analysis.get("chart_insights", []),
                "chart_files": [Path(item).name for item in domain_analysis.get("charts", [])],
            }
            write_json(run_dir / f"{domain_plugin.domain_id}_analysis.json", domain_output)

        def quote_identifier_safe(name: str) -> str:
            return '"' + name.replace(chr(34), chr(34)*2) + '"'
        correlation_columns = [
            column for column in columns_for(con, analysis_statistical_table)
            if not key_like(str(column.get("name", "")))
            and not _correlation_identifier_column(str(column.get("name", "")))
            and classify_column_role(str(column.get("name", "")), dtype=str(column.get("type", ""))) != "identifier"
        ]
        correlation_analysis = numeric_correlation_analysis(
            con, analysis_statistical_table, correlation_columns, quote_identifier_safe
        )
        metric_definition = (quality.get(fact_name) or {}).get("metric_definition") or {}
        derived_metric = metric_definition.get("metric_name")
        formula_sources = set(str(item) for item in metric_definition.get("source_columns", []) if item)
        if derived_metric and formula_sources and metric_definition.get("exact_expression"):
            correlation_analysis["columns"] = [
                name for name in correlation_analysis.get("columns", [])
                if name != derived_metric
            ]
            correlation_analysis["pairs"] = [
                pair for pair in correlation_analysis.get("pairs", [])
                if derived_metric not in {pair.get("x"), pair.get("y")}
            ]

        domain_correlations = [
            pair for pair in domain_analysis.get("correlations", [])
            if not _correlation_identifier_column(str(pair.get("x", "")))
            and not _correlation_identifier_column(str(pair.get("y", "")))
        ]
        if domain_correlations:
            correlation_analysis["domain_pair"] = domain_correlations[0]
        audit_records.extend(
            f"Correlation warning: {warning}"
            for warning in correlation_analysis.get("warnings", [])
        )
        audit_records.extend(
            f"Business metric warning: {warning}"
            for warning in business_analysis.get("warnings", [])
        )

        retention_gate_exemptions = []
        for table_name, item in quality.items():
            reason = _retention_gate_exemption(table_name, item)
            item["retention_gate_exempt"] = reason is not None
            if reason is not None:
                item["retention_gate_reason"] = reason
                retention_gate_exemptions.append({"table": table_name, "reason": reason})
                audit_records.append(f"{table_name}: retention gate exception applied; {reason}")
            else:
                item["retention_gate_reason"] = None

        quality_warnings: list[str] = []
        if not schema_validation["valid"]:
            schema_errors = schema_validation.get("errors", [])
            if schema_errors:
                quality_warnings.extend(f"Schema check: {error}" for error in schema_errors[:5])
            else:
                quality_warnings.append("Schema validation flagged one or more fields.")
        for table_name, item in quality.items():
            if item["retention"] < min_retention and not item["retention_gate_exempt"]:
                quality_warnings.append(f"{table_name}: retained {item['retention']:.1%}, below the {min_retention:.1%} review threshold.")
        # Retained sparse-row counts are informational and are already recorded in
        # the cleaning audit. Completeness alone is not evidence of a failed run.
        if max_quarantine_rate is None:
            try:
                quarantine_anomaly_threshold = float(os.getenv("DATAPILOT_MAX_QUARANTINE_WARN_RATE", "0.05"))
            except (TypeError, ValueError):
                quarantine_anomaly_threshold = 0.05
        else:
            quarantine_anomaly_threshold = float(max_quarantine_rate)
        quarantine_anomaly_threshold = min(max(quarantine_anomaly_threshold, 0.0), 1.0)
        if quarantine_count:
            table_quarantine_shares = [
                int(item.get("business_rule_quarantined", 0) or 0) / max(int(item.get("raw_rows", 0) or 0), 1)
                for item in quality.values()
                if isinstance(item, dict) and int(item.get("business_rule_quarantined", 0) or 0) > 0
            ]
            quarantine_share = (
                max(table_quarantine_shares)
                if table_quarantine_shares
                else quarantine_count / max(int((quality.get(fact_name) or {}).get("raw_rows", 0) or 0), 1)
            )
            if quarantine_share > quarantine_anomaly_threshold:
                quality_warnings.append(
                    f"{quarantine_count:,} row(s) ({quarantine_share:.2%}) violated configured business rules and were excluded "
                    f"(exceeds {quarantine_anomaly_threshold:.1%} threshold); inspect quarantined_rows.csv."
                )
            else:
                audit_records.append(
                    f"INFO: {quarantine_count:,} row(s) ({quarantine_share:.2%}) excluded by expected business/domain eligibility rules "
                    f"(within {quarantine_anomaly_threshold:.1%} anomaly threshold); inspect quarantined_rows.csv."
                )
        if date_validation.get("invalid_timestamp_values", 0):
            quality_warnings.append(f"Invalid timestamp values flagged: {date_validation['invalid_timestamp_values']}.")
        if date_validation.get("future_date_values", 0):
            quality_warnings.append(f"Future date values flagged: {date_validation['future_date_values']}.")
        if drift:
            quality_warnings.append(f"{len(drift)} possible schema drift warning(s) recorded.")

        # Phase B Enterprise Traps Summary (fail-closed flags & audit visibility).
        enterprise_traps: dict[str, Any] = {
            "ambiguous_dates": [],
            "scd2_tables": [],
            "uncached_excel_formulas": [],
            "excel_subtotals_excluded": [],
            "excel_pivot_sheets": [],
            "unmapped_cryptic_columns": [],
        }
        detected_trap_notices: list[str] = []
        pending_confirmations: list[dict[str, Any]] = []
        for tbl_name, q_info in quality.items():
            for tchk in (q_info.get("timestamp_checks") or []):
                if tchk.get("ambiguous_date_format"):
                    enterprise_traps["ambiguous_dates"].append({
                        "table": tbl_name,
                        "column": tchk["column"],
                        "code": "AMBIGUOUS_DATE_FORMAT",
                    })
                    msg = (
                        f"AMBIGUOUS_DATE_FORMAT: {tbl_name}.{tchk['column']} has no day > 12 to disambiguate DD/MM vs MM/DD; "
                        "set business_definitions.ambiguous_date_order ('DMY' or 'MDY') instead of assuming US MM/DD."
                    )
                    quality_warnings.append(msg)
                    detected_trap_notices.append(msg)
                    pending_confirmations.append({
                        "field": "ambiguous_date_order",
                        "table": tbl_name,
                        "column": tchk["column"],
                        "options": ["DMY", "MDY"],
                        "reason": msg,
                    })
            scd2_tbl = q_info.get("scd2") or {}
            if scd2_tbl.get("detected"):
                enterprise_traps["scd2_tables"].append({
                    "table": tbl_name,
                    "mode": scd2_tbl.get("mode"),
                    "total_rows": scd2_tbl.get("total_rows"),
                    "active_rows": scd2_tbl.get("active_rows"),
                    "superseded_rows": scd2_tbl.get("superseded_rows"),
                    "applied": bool(scd2_tbl.get("applied")),
                })
                if scd2_tbl.get("description"):
                    detected_trap_notices.append(f"{tbl_name}: {scd2_tbl['description']}")
            smeta = q_info.get("source_metadata") or {}
            uncached_cnt = int(smeta.get("uncached_formula_cells") or 0)
            if uncached_cnt > 0:
                enterprise_traps["uncached_excel_formulas"].append({
                    "table": tbl_name,
                    "code": "UNCACHED_EXCEL_FORMULAS",
                    "uncached_formula_cells": uncached_cnt,
                    "columns": smeta.get("uncached_formula_columns") or {},
                    "sample_formulas": smeta.get("uncached_sample_formulas") or {},
                })
                col_desc = ", ".join(f"{k}={v}" for k, v in (smeta.get("uncached_formula_columns") or {}).items())
                msg = (
                    f"UNCACHED_EXCEL_FORMULAS: {tbl_name} contains {uncached_cnt} Excel formula cell(s) without cached values "
                    f"({col_desc or 'formula cells'}); uncached blanks are NOT converted to zero. Open & save in Excel to populate cached formula results."
                )
                quality_warnings.append(msg)
                detected_trap_notices.append(msg)
                audit_records.append(msg)
            sub_cnt = int(smeta.get("subtotal_rows_excluded") or smeta.get("footer_rows_skipped") or 0)
            if sub_cnt > 0:
                enterprise_traps["excel_subtotals_excluded"].append({
                    "table": tbl_name,
                    "rows_excluded": sub_cnt,
                    "samples": smeta.get("subtotal_samples") or [],
                })
                sub_msg = (
                    f"Excluded {sub_cnt} inline subtotal/grand-total row(s) from {tbl_name} "
                    f"({', '.join(smeta.get('subtotal_samples') or []) or 'summary rows'}) to prevent double-counting."
                )
                detected_trap_notices.append(sub_msg)
                audit_records.append(sub_msg)
            if smeta.get("is_pivot_summary_sheet"):
                enterprise_traps["excel_pivot_sheets"].append(tbl_name)
                p_msg = f"Excel Pivot/Summary sheet detected ({tbl_name}); verify source is not pre-aggregated before summing."
                quality_warnings.append(p_msg)
                detected_trap_notices.append(p_msg)
            cryptic_cols = list(q_info.get("cryptic_unmapped_columns") or [])
            if cryptic_cols:
                enterprise_traps["unmapped_cryptic_columns"].append({
                    "table": tbl_name,
                    "code": "UNMAPPED_CRYPTIC_SCHEMA",
                    "columns": cryptic_cols,
                })
                c_msg = (
                    f"UNMAPPED_CRYPTIC_SCHEMA: {tbl_name} contains unmapped cryptic columns ({', '.join(cryptic_cols[:8])}); "
                    "labeled honestly as unclassified_numeric / Requires Data Dictionary without guessing domain or currency labels."
                )
                quality_warnings.append(c_msg)
                detected_trap_notices.append(c_msg)
                pending_confirmations.append({
                    "field": "column_mappings",
                    "table": tbl_name,
                    "columns": cryptic_cols,
                    "suggested_template": {c: {"label": "", "role": "metric|dimension|identifier|timestamp", "unit": "", "aggregation": "sum|avg|snapshot"} for c in cryptic_cols},
                    "reason": c_msg,
                })

        biz_defs_doc["detected_traps"] = list(dict.fromkeys(detected_trap_notices))
        biz_defs_doc["pending_confirmations"] = pending_confirmations
        biz_defs_doc["assumptions_and_definitions_applied"] = assumptions_and_definitions_lines(biz_defs_doc)
        write_json(run_dir / "business_definitions.json", biz_defs_doc)

        quality_warnings = list(dict.fromkeys(quality_warnings))
        quality_check_status = "WARN" if quality_warnings else "PASS"
        analysis_status = "PASS" if quality_check_status == "PASS" else "REVIEW"

        risk_signals: list[str] = []
        risk_signals.extend(quality_warnings[:3])
        _risk_kpis = business_analysis.get("kpis") or {}
        if _risk_kpis.get("profit_margin_pct") is not None and float(_risk_kpis["profit_margin_pct"]) < 0:
            risk_signals.append("The calculated aggregate profit margin is below zero; validate metric definitions, costs, and revenue before decisions.")
        if _risk_kpis.get("yoy_growth_pct") is not None and float(_risk_kpis["yoy_growth_pct"]) < 0:
            risk_signals.append("The selected metric declined between the latest two consecutive available calendar years.")
        if _risk_kpis.get("negative_shipping_lag_rows", 0):
            risk_signals.append(
                f"{_risk_kpis['negative_shipping_lag_rows']:,} rows show shipping before ordering; check timestamps and timezone handling."
            )
        # Concentration risk alert in top business dimension
        b_kpis = business_analysis.get("kpis") or {}
        b_charts = business_analysis.get("chart_data") or {}
        b_fields = business_analysis.get("selected_fields") or {}
        m_tot = None if ((dataset_reconciliation.get("metric_totals") or {}).get("mixed_currency") and not (dataset_reconciliation.get("metric_totals") or {}).get("fx_converted")) else b_kpis.get("joined_metric_total")
        if isinstance(m_tot, (int, float)) and float(m_tot) > 0:
            for c_key, f_key in (("region", "region"), ("category", "category")):
                grp = b_charts.get(c_key) or []
                if grp and isinstance(grp[0].get("value"), (int, float)):
                    top1_sh = float(grp[0]["value"]) / float(m_tot)
                    if top1_sh >= 0.45 and len(risk_signals) < 3:
                        dim_lbl = str(b_fields.get(f_key) or c_key).replace("_", " ").strip()
                        risk_signals.append(
                            f"Heavy concentration in {dim_lbl}: '{grp[0].get('label')}' generates {top1_sh:.1%} of measured value, increasing single-segment dependency."
                        )
                        break

        # Unattributed / missing entity identifier exposure
        cq = (cohort_rfm_payload.get("data_quality") or {}) if isinstance(cohort_rfm_payload, dict) else {}
        if isinstance(cq.get("missing_customer_id_rate"), (int, float)) and float(cq["missing_customer_id_rate"]) >= 0.05 and len(risk_signals) < 3:
            m_rate = float(cq["missing_customer_id_rate"])
            m_rows = int(cq.get("rows_missing_customer_id") or 0)
            m_rev_rate = cq.get("missing_customer_revenue_rate")
            rev_clause = f" ({float(m_rev_rate):.1%} of total value is unattributed)" if isinstance(m_rev_rate, (int, float)) else ""
            risk_signals.append(
                f"Customer attribution gap: {m_rate:.1%} of records ({m_rows:,} rows) lack an entity identifier{rev_clause}."
            )

        for check in sorted(
            outlier_summary.get("columns", []),
            key=lambda item: float(item.get("flagged_percent", 0)),
            reverse=True,
        ):
            if int(check.get("flagged_rows", 0)) > 0 and len(risk_signals) < 3:
                col_nice = str(check["column"]).replace("_", " ").strip()
                risk_signals.append(
                    f"Distribution tail skew in {col_nice}: {check['flagged_rows']:,} unusually extreme values ({check['flagged_percent']:.2f}%) pull averages upward and warrant segmented tracking."
                )
        for relation in sorted(
            applied_relationships,
            key=lambda item: float(item.get("fkValueCoverage", 1.0)),
        ):
            coverage = float(relation.get("fkValueCoverage", 1.0))
            if coverage < 0.99 and len(risk_signals) < 3:
                risk_signals.append(
                    f"Unmatched lookup keys across {relation['fromTable']} -> {relation['toTable']}: {coverage:.1%} match rate leaves {(1.0 - coverage):.1%} of rows unenriched."
                )
        risk_signals = risk_signals[:4]
        if not risk_signals:
            risk_signals = [
                "No material concentration, completeness, or anomaly exposures require immediate remediation."
            ]
        business_recommendations = [
            str(recommendation).strip()
            for recommendation in business_analysis.get("recommendations", [])
            if str(recommendation).strip()
        ]
        selected_fields = business_analysis.get("selected_fields") or {}
        business_kpis = business_analysis.get("kpis") or {}
        chart_data = business_analysis.get("chart_data") or {}
        mixed_unconverted = bool((dataset_reconciliation.get("metric_totals") or {}).get("mixed_currency")) and not bool((dataset_reconciliation.get("metric_totals") or {}).get("fx_converted"))
        metric_total = None if mixed_unconverted else business_kpis.get("joined_metric_total")
        if isinstance(metric_total, (int, float)) and math.isfinite(float(metric_total)) and float(metric_total) > 0:
            for chart_key, field_key in (("category", "category"), ("region", "region")):
                groups = chart_data.get(chart_key) or []
                if not groups:
                    continue
                top = groups[0]
                top_value = top.get("value")
                if not isinstance(top_value, (int, float)) or float(top_value) <= 0:
                    continue
                share = float(top_value) / float(metric_total)
                if share >= 0.5:
                    dimension = str(selected_fields.get(field_key) or "dimension")
                    business_recommendations.append(
                        f"Reduce concentration risk in {dimension}: the leading segment contributes {share:.1%} of the measured total; validate continuity and build a diversification plan."
                    )

        rfm = cohort_rfm_payload.get("rfm", {}) if isinstance(cohort_rfm_payload, dict) else {}
        rfm_summary = rfm.get("summary", {}) if isinstance(rfm, dict) else {}
        rfm_segments = rfm.get("segments", []) if isinstance(rfm, dict) else []
        entity_count = int(rfm_summary.get("customer_count") or 0) if isinstance(rfm_summary, dict) else 0
        if isinstance(rfm_segments, list):
            for segment in rfm_segments:
                if not isinstance(segment, dict):
                    continue
                segment_name = str(segment.get("segment") or "segment")
                revenue_share = segment.get("revenue_share_pct")
                if isinstance(revenue_share, (int, float)) and float(revenue_share) > 50:
                    business_recommendations.append(
                        f"Review entity concentration in the {segment_name} tier: it represents {float(revenue_share):.1f}% of the RFM monetary total; validate retention and continuity plans."
                    )
                if "risk" in segment_name.casefold() and entity_count:
                    count = int(segment.get("customer_count") or 0)
                    if count / entity_count >= 0.1:
                        business_recommendations.append(
                            f"Prioritize a measured retention review for the {count:,} entities in the {segment_name} tier ({count / entity_count:.1%} of identified entities)."
                        )

        cohort_quality = cohort_rfm_payload.get("data_quality", {}) if isinstance(cohort_rfm_payload, dict) else {}
        if isinstance(cohort_quality, dict):
            missing_id_rate = cohort_quality.get("missing_customer_id_rate")
            missing_metric_rate = cohort_quality.get("missing_customer_revenue_rate")
            if isinstance(missing_id_rate, (int, float)) and float(missing_id_rate) > 0.1:
                rate_text = (
                    f"; {float(missing_metric_rate):.1%} of measured value is unattributed"
                    if isinstance(missing_metric_rate, (int, float)) and float(missing_metric_rate) > 0.1 else ""
                )
                business_recommendations.append(
                    f"Improve entity-ID capture: {float(missing_id_rate):.1%} of eligible rows lack an entity identifier{rate_text}; track identifier completeness at ingestion."
                )

        raw_rows = int(row_reconciliation.get("raw_ingested_rows") or 0)
        quarantined_rows = int(row_reconciliation.get("business_rule_quarantined_rows") or quarantine_count or 0)
        if raw_rows and quarantined_rows / raw_rows > 0.1:
            business_recommendations.append(
                f"Review the quarantine rules and upstream data for {quarantined_rows:,} excluded rows ({quarantined_rows / raw_rows:.1%} of raw input) before changing operating policy."
            )
        return_rate = business_kpis.get("return_rate_pct")
        if isinstance(return_rate, (int, float)) and float(return_rate) > 0.1:
            business_recommendations.append(
                f"Investigate the observed return/refund rate of {float(return_rate):.1%} by the available dimensions and validate the source classification."
            )

        outlier_columns = [
            item for item in outlier_summary.get("columns", [])
            if isinstance(item, dict)
            and not is_internal_column(str(item.get("column", "")))
            and isinstance(item.get("flagged_percent"), (int, float))
        ]
        top_outlier = max(outlier_columns, key=lambda item: float(item.get("flagged_percent", 0)), default=None)
        if top_outlier and float(top_outlier["flagged_percent"]) > 10:
            col_lbl = str(top_outlier.get("column") or "key measure").replace("_", " ").strip()
            business_recommendations.append(
                f"Review high-value outliers in {col_lbl}: {float(top_outlier['flagged_percent']):.1f}% of observed values fall outside typical statistical bounds and warrant business-tier separation."
            )

        if outlier_summary.get("flagged_rows", 0):
            if top_outlier and not any("outlier" in item.casefold() for item in business_recommendations):
                col_lbl = str(top_outlier.get("column") or "key measure").replace("_", " ").strip()
                business_recommendations.append(
                    f"Validate the {top_outlier['flagged_rows']:,} extreme values flagged in {col_lbl} against source transactions before adjusting forecasts or averages."
                )
        if date_validation.get("invalid_timestamp_values", 0):
            business_recommendations.append(
                f"Resolve or document the {date_validation['invalid_timestamp_values']:,} invalid timestamp value(s) listed in invalid_timestamp_flags.csv before time-based comparisons."
            )
        for relation in sorted(
            applied_relationships,
            key=lambda item: float(item.get("fkValueCoverage", 1.0)),
        ):
            coverage = float(relation.get("fkValueCoverage", 1.0))
            if coverage < 1.0:
                col_lbl = str(relation.get("fromColumn") or "join key").replace("_", " ").strip()
                business_recommendations.append(
                    f"Reconcile unmatched {col_lbl} records before slicing by dimension attributes; verified join coverage is {coverage:.1%}."
                )
                break
        business_recommendations = list(dict.fromkeys(
            recommendation for recommendation in business_recommendations
            if recommendation and not re.search(
                r"(?<![A-Za-z0-9])_{1,2}[A-Za-z0-9][A-Za-z0-9_]*",
                recommendation,
            )
        ))
        if not business_recommendations:
            total_text = _display_number(metric_total, 2) if isinstance(metric_total, (int, float)) else "the measured total"
            business_recommendations.append(
                f"Establish a repeatable review of the observed dataset mix and data quality; the current run contains {quality[fact_name]['cleaned_rows']:,} eligible fact rows and {total_text} in the selected measure."
            )
        quality_report = {
            "gate_status": analysis_status,
            "quality_check_status": quality_check_status,
            "quality_warnings": quality_warnings,
            "minimum_retention": min_retention,
            "retention_gate_exemptions": retention_gate_exemptions,
            "tables": quality,
            "schema_validation": schema_validation,
            "timestamp_validation": date_validation,
            "outlier_summary": outlier_summary,
            "business_rule_quarantine": quarantine_summary,
            "dataset_reconciliation": dataset_reconciliation,
            "business_analysis": business_analysis,
            "relational_analysis": relational_analysis,
            "analysis_warnings": business_analysis.get("warnings", []),
            "top_risks": risk_signals,
            "recommendations": business_recommendations,
            "schema_drift_warnings": drift,
            "join_candidates": all_join_candidates,
            "blocked_join_candidates": [item for item in all_join_candidates if not item.get("join_allowed")],
            "sheet_classifications": sheet_classifications,
            "metric_verification": {
                name: item.get("metric_verification") for name, item in quality.items()
                if item.get("metric_verification") is not None
            },
            "master_metric_verification": joined_dataset.get("metric_verification"),
            "applied_relationships": applied_relationships,
            "domain_analysis": {
                "detected": domain_analysis.get("detected", False),
                "warnings": domain_analysis.get("warnings", []),
            },
            "business_definitions": biz_defs_doc,
            "enterprise_traps": enterprise_traps,
        }

        profile_json = {
            "tables": profiles,
            "semantic_profiles": semantic_profiles,
            "schema_drift_warnings": drift,
            "schema_validation": schema_validation,
        }
        metric_verification_json = {
            "tables": {
                name: {
                    "definition": item.get("metric_definition"),
                    "reconciliation": item.get("metric_reconciliation"),
                    "verification": item.get("metric_verification"),
                }
                for name, item in quality.items()
            },
            "blocked_joins": [item for item in all_join_candidates if not item.get("join_allowed")],
            "dataset_reconciliation": dataset_reconciliation,
            "cohort_rfm": cohort_rfm_payload,
            "master_metric": joined_dataset.get("metric_verification"),
            "domain_metric_audit": domain_analysis.get("metric_audit"),
            "domain_eligibility": domain_analysis.get("eligibility"),
        }
        exec_currency = extract_currency_symbol(semantic_profiles)
        def _fmt_exec_val(val: Any) -> str:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                return str(val)
            sym = exec_currency or ""
            return f"{sym}{float(val):,.2f}" if abs(float(val)) < 10000 else f"{sym}{float(val):,.0f}"

        _exec_story_insights: list[str] = []
        _dr_counts = (dataset_reconciliation.get("row_counts") or {}) if isinstance(dataset_reconciliation, dict) else {}
        _dr_metrics = (dataset_reconciliation.get("metric_totals") or {}) if isinstance(dataset_reconciliation, dict) else {}
        _mixed_unconverted = bool(_dr_metrics.get("mixed_currency")) and not bool(_dr_metrics.get("fx_converted"))
        _dr_cov = (dataset_reconciliation.get("entity_coverage") or {}) if isinstance(dataset_reconciliation, dict) else {}
        _bk = business_analysis.get("kpis") or {}
        _bc = business_analysis.get("chart_data") or {}
        _bf = business_analysis.get("selected_fields") or {}
        _eligible_n = int(_dr_counts.get("eligible_rows") or quality.get(fact_name, {}).get("cleaned_rows") or 0)
        _tot_m = None if _mixed_unconverted else (
            _dr_metrics.get("primary_revenue_value")
            if _dr_metrics.get("primary_revenue_value") is not None
            else (
                _dr_metrics.get("net_merchandise_revenue")
                if _dr_metrics.get("net_merchandise_revenue") is not None
                else (
                    _bk.get("joined_metric_total")
                    if _bk.get("joined_metric_total") is not None
                    else (relational_analysis.get("kpis") or {}).get("measure_headline_value")
                    or (relational_analysis.get("kpis") or {}).get("measure_total")
                )
            )
        )
        _raw_lbl = str(
            _dr_metrics.get("primary_revenue_label")
            if str(_dr_metrics.get("primary_revenue_label") or "").strip() not in {"", "Primary Metric", "primary metric"}
            else (
                _bf.get("metric")
                or (relational_analysis.get("kpis") or {}).get("primary_measure")
                or semantic_contract.get("metric")
                or "records"
            )
        ).strip()
        _metric_lbl = _raw_lbl.replace("_", " ") if "_" in _raw_lbl else _raw_lbl
        _exec_verb = "averaged" if _bk.get("joined_metric_agg") == "mean" else "delivered"
        _yoy_pct = _bk.get("yoy_growth_pct")
        _yoy_txt = (
            f"; like-for-like performance moved {float(_yoy_pct):+.1%} ({_bk.get('yoy_months') or ''} {_bk.get('yoy_prior_year', '')} vs {_bk.get('yoy_latest_year', '')})"
            if isinstance(_yoy_pct, (int, float)) and math.isfinite(float(_yoy_pct)) else ""
        )
        _ent_txt = f" across {int(_dr_cov['distinct_identified_entities']):,} unique identified entities" if _dr_cov.get("distinct_identified_entities") else ""
        if _eligible_n and isinstance(_tot_m, (int, float)) and math.isfinite(float(_tot_m)):
            _exec_tot = f"{exec_currency or ''}{float(_tot_m):,.2f}"
            _exec_story_insights.append(
                f"Business scale & trajectory: {_eligible_n:,} clean records{_ent_txt} {_exec_verb} {_exec_tot} in {_metric_lbl}{_yoy_txt}."
            )
        elif _eligible_n and _mixed_unconverted:
            _part_summary = "; ".join(
                f"{p.get('currency_code')}: {float(p.get('eligible_total') or 0.0):,.2f} ({int(p.get('eligible_rows') or 0):,} rows)"
                for p in (_dr_metrics.get("currency_partitions") or [])
                if isinstance(p, dict) and p.get("eligible_total") is not None
            )
            _exec_story_insights.append(
                f"Business scale & trajectory (mixed unconverted currencies): {_eligible_n:,} clean records{_ent_txt}; cross-currency sum suppressed"
                + (f" ({_part_summary})." if _part_summary else ".")
            )
        # Concentration risk across top business dimension
        if isinstance(_tot_m, (int, float)) and float(_tot_m) > 0:
            for _ck, _fk in (("region", "region"), ("category", "category")):
                _grp = _bc.get(_ck) or []
                if len(_grp) >= 2 and isinstance(_grp[0].get("value"), (int, float)):
                    _top1_sh = float(_grp[0]["value"]) / float(_tot_m)
                    _top3_sh = sum(float(x.get("value") or 0) for x in _grp[:3] if isinstance(x.get("value"), (int, float))) / float(_tot_m)
                    _dlbl = str(_bf.get(_fk) or _ck).replace("_", " ").strip()
                    _exec_story_insights.append(
                        f"Concentration exposure: '{_grp[0].get('label')}' leads {_dlbl} at {_top1_sh:.1%} of {_metric_lbl} (top 3 segments account for {_top3_sh:.1%})."
                    )
                    break
        # Attribution / completeness & unattributed value
        _cq = (cohort_rfm_payload.get("data_quality") or {}) if isinstance(cohort_rfm_payload, dict) else {}
        if isinstance(_cq.get("missing_customer_id_rate"), (int, float)) and float(_cq["missing_customer_id_rate"]) > 0.01:
            _mr = float(_cq["missing_customer_id_rate"])
            _mrow = int(_cq.get("rows_missing_customer_id") or 0)
            _mval = _cq.get("revenue_missing_customer_id")
            _mv_rate = _cq.get("missing_customer_revenue_rate")
            _val_note = f", leaving {_fmt_exec_val(_mval)} ({float(_mv_rate):.1%}) unattributed" if isinstance(_mval, (int, float)) and isinstance(_mv_rate, (int, float)) else ""
            _exec_story_insights.append(
                f"Customer attribution gap: {_mr:.1%} of records ({_mrow:,} rows) have no entity identifier{_val_note}."
            )
        # Customer / Pareto / Returns leakage
        _rfm = (cohort_rfm_payload.get("rfm") or {}) if isinstance(cohort_rfm_payload, dict) else {}
        _rfm_segs = _rfm.get("segments") if isinstance(_rfm.get("segments"), list) else []
        if _rfm_segs:
            _top_rfm = max(_rfm_segs, key=lambda x: float(x.get("revenue_share_pct") or 0) if isinstance(x, dict) else 0.0)
            if isinstance(_top_rfm, dict) and _top_rfm.get("revenue_share_pct"):
                _exec_story_insights.append(
                    f"Segment Pareto dynamics: '{_top_rfm.get('segment')}' customers ({int(_top_rfm.get('customer_count') or 0):,}) drive {float(_top_rfm['revenue_share_pct']):.1f}% of identified value."
                )
        if _dr_metrics.get("matched_returns_value") and _dr_metrics.get("gross_sales_value"):
            _ret_v = abs(float(_dr_metrics["matched_returns_value"]))
            _gross_v = abs(float(_dr_metrics["gross_sales_value"])) or 1.0
            _exec_story_insights.append(
                f"Returns & reversal leakage: matched cancellations/returns offset {_ret_v / _gross_v:.1%} ({_fmt_exec_val(_ret_v)}) of gross {_metric_lbl}."
            )

        _jargon_block_re = re.compile(r"(fact table selected|validated relationships applied|iqr_1_5x|__agent_|_source_sheet|internal metadata|retention gate exception)", re.IGNORECASE)
        for _extra in [*business_analysis.get("findings", []), *domain_analysis.get("insights", []), *risk_signals]:
            _s = str(_extra or "").strip()
            if not _s or _jargon_block_re.search(_s):
                continue
            if _s not in _exec_story_insights:
                _exec_story_insights.append(_s)

        eda_json = {
            "kpis": kpis,
            "joined_dataset": joined_dataset,
            "table_row_counts": {
                name: item["cleaned_rows"]
                for name, item in quality.items()
            },
            "business_rule_quarantine": quarantine_summary,
            "relationship_count": len(applied_relationships),
            "correlation_analysis": correlation_analysis,
            "relational_analysis": relational_analysis,
            "key_insights": _exec_story_insights[:8],
            "delivery_driver_analysis": {
                "statistical_tests": domain_analysis.get("statistical_tests", []),
                "feature_importance": domain_analysis.get("feature_importance", []),
                "warnings": domain_analysis.get("analysis_warnings", []),
            },
            "domain_analysis": {
                "detected": domain_analysis.get("detected", False),
                "master_file": domain_analysis.get("master_file"),
                "warnings": domain_analysis.get("warnings", []),
            },
            "business_analysis": business_analysis,
            "semantic_plan": semantic_plan,
            "enrichment_analytics": enrichment_analytics,
            "analysis_warnings": business_analysis.get("warnings", []),
            "top_risks": risk_signals,
            "recommendations": business_recommendations,
        }
        write_data_dictionary(
            run_dir / "data_dictionary.md",
            profiles,
            model_relationships,
            semantic_profiles=semantic_profiles,
            quality=quality,
        )
        write_json(run_dir / "profile.json", profile_json)
        write_json(run_dir / "metric_verification.json", metric_verification_json)
        write_json(run_dir / "ingestion_classification.json", _sanitize_ingestion_paths({
            "sources": source_metadata, "excel_sheets": sheet_classifications,
        }))
        write_json(run_dir / "eda.json", eda_json)
        write_json(run_dir / "quality_report.json", _sanitize_ingestion_paths(quality_report))
        try:
            from .governance import finalize_reconciliation_signoff
            finalize_reconciliation_signoff(run_dir, dataset_reconciliation)
        except Exception as exc:  # sign-off is evidence, not control flow, but never fake it
            write_json(run_dir / "signoff_error.json", {"status": "FAILED", "error": str(exc)})

        # Flat Power BI deliverables.
        schema_is_single_table = len(profiles) == 1
        schema_has_relationships = bool(model_relationships)
        if schema_is_single_table:
            schema_name = "Single-Table Analytical Mart (Denormalized Fact)"
            schema_design = "Single denormalized analytical fact table; no separate dimension relationships are claimed."
        elif schema_has_relationships:
            schema_name = "Validated Multi-Table Relational Model"
            schema_design = "Multiple tables with validated many-to-one, single-direction relationships; dimension projections are bounded and fan-out checked."
        else:
            schema_name = "Multi-Table Analytical Model (No Validated Relationships)"
            schema_design = "Multiple analytical tables are exported; no star-schema relationships passed validation."
        model_schema = {
            "modelName": schema_name,
            "factTable": fact_name,
            "cleanedColumnCount": len(actual_columns),
            "tables": [
                {
                    "name": name,
                    "role": table_model_role(name, profiles[name]["columns"], fact_name),
                    "rows": quality[name]["cleaned_rows"],
                    "columns": [
                        column for column in profiles[name]["columns"]
                        if not is_internal_column(str(column["name"]))
                    ],
                    "cleanedFile": "final_analytics_dataset.csv" if is_single_table else f"cleaned_{name}.csv",
                }
                for name in profiles
            ],
            "relationships": model_relationships,
            "masterTableRelationships": applied_relationships,
            "factTables": [name for name in profiles if table_model_role(name, profiles[name]["columns"], fact_name) == "fact"],
            "design": schema_design,
            "powerQueryParameters": {
                "FolderPath": "directory containing canonical analysis CSVs",
                "FileName": "final_analytics_dataset.csv" if is_single_table else "cleaned_<table>.csv",
            },
        }
        # final_analytics_dataset is an aggregate wide reporting view, excluded from the relational model.
        write_json(run_dir / "model_schema.json", model_schema)
        def _power_query_m_type(dtype: str) -> str:
            dtype = str(dtype or "").upper()
            if any(token in dtype for token in ("TIMESTAMP", "DATETIME")):
                return "type datetime"
            elif dtype == "DATE" or dtype.startswith("DATE "):
                return "type date"
            elif any(token in dtype for token in ("INT", "HUGEINT", "SMALLINT", "TINYINT")):
                return "Int64.Type"
            elif any(token in dtype for token in ("DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL")):
                return "type number"
            elif "BOOL" in dtype:
                return "type logical"
            return "type text"

        power_query_schemas: list[tuple[str, list[dict[str, Any]]]] = []
        master_schema = [
            column for column in columns_for(con, analysis_table)
            if str(column.get("name")) in set(actual_columns)
        ]
        power_query_schemas.append(("final_analytics_dataset.csv", master_schema))
        if not is_single_table:
            for source_name, source_table in clean_tables.items():
                source_schema = [
                    column for column in columns_for(con, source_table)
                    if not is_internal_column(str(column.get("name", "")))
                ]
                power_query_schemas.append((f"cleaned_{source_name}.csv", source_schema))
        m_schema_rows = []
        for file_name, schema_columns in power_query_schemas:
            m_types = []
            for column in schema_columns:
                escaped_name = str(column["name"]).replace('"', '""')
                m_types.append(f'{{"{escaped_name}", {_power_query_m_type(str(column.get("type", "")))}}}')
            escaped_file = file_name.replace('"', '""')
            m_schema_rows.append(f'        [File = "{escaped_file}", Columns = {{{", ".join(m_types)}}}]')
        m_schema_rows = [
            row + ("," if index < len(m_schema_rows) - 1 else "")
            for index, row in enumerate(m_schema_rows)
        ]
        power_query_template = [
            "// Define FolderPath and FileName as Text parameters in Power Query.",
            "// FolderPath is a user parameter; no computer-specific path is embedded.",
            "let",
            '    Source = Csv.Document(File.Contents(FolderPath & FileName), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
            '    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
            "    TypeDefinitions = {",
            *m_schema_rows,
            "    },",
            "    SelectedTypes = List.First(List.Select(TypeDefinitions, each [File] = FileName), [Columns = {}]),",
            '    Typed = Table.TransformColumnTypes(Headers, SelectedTypes[Columns], "en-US")',
            "in",
            "    Typed",
        ]
        (run_dir / "power_query_parameters.m").write_text("\n".join(power_query_template) + "\n", encoding="utf-8")
        power_query_guide = [
            "# Power Query refresh parameters", "",
            "1. In Power BI Desktop, create Text parameters named `FolderPath` and `FileName`.",
            "2. Set `FolderPath` to the run-output directory (include the trailing slash).",
            f"3. Set `FileName` to `{ 'final_analytics_dataset.csv' if is_single_table else 'cleaned_<table>.csv' }` for this run.",
            "4. Open Advanced Editor and paste `power_query_parameters.m`; refresh by changing the parameters.",
            "5. Import tables at their documented grain; create only the validated relationships listed in `model_schema.json`.",
            "No machine-specific path is embedded in the generated M template.",
        ]
        (run_dir / "powerbi_setup.md").write_text("\n".join(power_query_guide) + "\n", encoding="utf-8")
        make_model_schema_image(run_dir / "model_schema.png", model_schema)

        analysis_summary = {
            "run_id": run_name,
            "gate_status": analysis_status,
            "quality_check_status": quality_check_status,
            "fact_table": fact_name,
            "table_count": len(profiles),
            "rows_received": sum(int(item.get("raw_rows", 0) or 0) for item in quality.values()),
            "rows_analyzed": int(quality[fact_name]["cleaned_rows"]),
            "cleaned_column_count": len(actual_columns),
            "rows_retained": sum(int(item.get("cleaned_rows", 0) or 0) for item in quality.values()),
            "validated_relationships": len(applied_relationships),
            "relationships": model_relationships,
            "applied_relationships": applied_relationships,
            "kpis": kpis,
            "joined_dataset": joined_dataset,
            "currency": relational_analysis.get("currency"),
            "key_insights": eda_json["key_insights"],
            "business_analysis": business_analysis,
            "domain_analysis": domain_analysis,
            "relational_analysis": relational_analysis,
            "semantic_plan": semantic_plan,
            "enrichment_analytics": enrichment_analytics,
            "recommendations": business_recommendations,
        }
        write_json(run_dir / "analysis_summary.json", _sanitize_ingestion_paths(analysis_summary))

        analyst_package_status: dict[str, Any] = {"status": "skipped", "warnings": []}
        package_qa_context: dict[str, Any] = {}
        _plugin_dax_measures: list[dict[str, Any]] = []
        if domain_analysis.get("detected") and domain_plugin and hasattr(domain_plugin, "get_dax_measures") and con is not None:
            _plugin_dax_measures = list(domain_plugin.get_dax_measures(con, analysis_table))
        try:
            # Close the main DuckDB connection & release buffer memory before Pandas/office exporters run.
            if con is not None:
                try:
                    con.execute("CHECKPOINT")
                except Exception:
                    pass
                con.close()
                con = None
            import gc as _gc
            _gc.collect()
            _materialize_master_analytics_csv(run_dir)
            from .analyst_package import build_analyst_package
            _pkg_csv = "eligible_analytics_dataset.csv" if (run_dir / "eligible_analytics_dataset.csv").is_file() else "final_analytics_dataset.csv"
            _pkg_t0 = time.perf_counter()
            analyst_package_status = build_analyst_package(
                run_dir,
                run_id=run_name,
                input_files=[Path(path).name for path in files],
                quality=quality,
                profiles=profiles,
                fact_table=fact_name,
                analysis_csv=_pkg_csv,
                applied_relationships=applied_relationships or model_relationships,
                outlier_summary=outlier_summary,
                date_validation=date_validation,
                schema_validation=schema_validation,
                drift=drift,
                business_warnings=[*business_analysis.get("warnings", []), *domain_analysis.get("warnings", [])],
                min_retention=min_retention,
                gate_status=analysis_status,
                quality_status=quality_check_status,
                use_ai=use_ai,
                domain=str(getattr(domain_plugin, "domain_name", None) or getattr(domain_plugin, "domain_id", "")).strip() if (domain_analysis.get("detected") and domain_plugin) else str(semantic_plan.get("domain_context") or semantic_contract.get("domain") or ""),
                hints={
                    "metric": semantic_contract.get("metric"),
                    "metric_agg": semantic_contract.get("metric_agg"),
                    "order_date": semantic_contract.get("date_col"),
                    "fiscal_year_start_month": fy_start_month,
                    "business_definitions": biz_defs_doc,
                    "column_labels": {
                        k: v.get("label") for k, v in (biz_defs.get("column_mappings") or {}).items()
                        if isinstance(v, dict) and v.get("label")
                    },
                },
                extra_insights=[str(x).strip() for x in [*business_analysis.get("findings", []), *domain_analysis.get("insights", [])] if str(x or "").strip()],
                strategic_insights=business_analysis.get("strategic_insights", []),
                cohort_rfm=cohort_rfm_payload if 'cohort_rfm_payload' in locals() else {},
                on_core_ready=on_core_ready,
                core_result={
                    "output_dir": str(run_dir),
                    "quality": quality_report,
                    "kpis": kpis,
                    "domain_analysis": {
                        "detected": domain_analysis.get("detected", False),
                        "warnings": domain_analysis.get("warnings", []),
                    },
                },
                defer_qa=True,
                qa_context_holder=package_qa_context,
            )
            _pkg_st = (analyst_package_status.get("stage_timings") or {}) if isinstance(analyst_package_status, dict) else {}
            _timings["stats_ml"] += (time.perf_counter() - _t_st0) - sum(float(_pkg_st.get(k) or 0.0) for k in ("excel", "pptx", "pdf", "docx", "html"))
            for _k in ("excel", "pptx", "pdf", "docx", "html"):
                _timings[_k] += float(_pkg_st.get(_k) or 0.0)
        except Exception as exc:
            from .analyst_package.status_schema import ensure_status_contract
            analyst_package_status = ensure_status_contract(
                {
                    "status": "failed",
                    "run_id": run_name,
                    "warnings": [f"Analyst package could not run: {type(exc).__name__}: {exc}"],
                },
                run_dir=run_dir,
                run_id=run_name,
                elapsed_seconds=time.time() - started,
            )
            write_json(run_dir / "analyst_package_status.json", analyst_package_status)

        # These fact-table fields are used by the DAX measure generator below.
        fact_profile = profiles[fact_name]["columns"]
        metric = next(
            (
                column for column in fact_profile
                if any(
                    term in column["name"].lower()
                    for term in (
                        "revenue", "sales", "gmv", "turnover", "bookings",
                        "amount", "total_value", "payment_value",
                    )
                )
                and not re.search(r"(?:^|[^a-z])(?:unit[ _-]?)?price(?:$|[^a-z])", column["name"].lower())
                and column.get("mean") is not None
            ),
            None,
        )

        dax_measures: list[dict[str, Any]] = []

        def add_dax_measure(name: str, business_logic: str, formula: str, steps: list[str]) -> None:
            dax_measures.append({
                "name": name,
                "business_logic": business_logic,
                "formula": formula,
                "steps": steps,
            })

        dax_table = "'" + fact_name.replace("'", "''") + "'"
        add_dax_measure(
            "Fact Rows",
            f"Counts rows in the selected fact table ({fact_name}) in the current filter context.",
            f"Fact Rows = COUNTROWS({dax_table})",
            ["COUNTROWS evaluates rows after report filters and active model relationships."],
        )
        order_col = next(
            (column["name"] for column in fact_profile
             if "order" in column["name"].lower() and "id" in column["name"].lower()),
            None,
        )
        if metric:
            metric_name = metric["name"]
            dax_column = "[" + metric_name.replace("]", "]]") + "]"
            metric_label = metric_name.replace("_", " ").title()
            total_measure = f"Total {metric_label}"
            add_dax_measure(
                total_measure,
                f"Sums {metric_name} from {fact_name} within the active filter context.",
                f"{total_measure} = SUM({dax_table}{dax_column})",
                [f"SUM adds nonblank {metric_name} values.", "Active report filters and model relationships define the included rows."],
            )
            if order_col:
                order_ref = "[" + order_col.replace("]", "]]") + "]"
                aov_name = "Average Order Value"
                add_dax_measure(
                    aov_name,
                    f"Divides the selected {metric_name} total by distinct {order_col} values.",
                    f"{aov_name} = DIVIDE([{total_measure}], DISTINCTCOUNT({dax_table}{order_ref}))",
                    [f"SUM uses the current filter context for {metric_name}.", f"DISTINCTCOUNT counts {order_col}; DIVIDE returns blank for a zero denominator."],
                )

        # Add common executive measures only when their source fields were
        # actually detected in the exported fact schema. A unit price alone is
        # never treated as revenue.
        visible_fact_columns = [
            item for item in fact_profile if not is_internal_column(str(item.get("name", "")))
        ]
        existing_dax_names = {str(item.get("name", "")).casefold() for item in dax_measures}
        revenue_column = next(
            (item for item in visible_fact_columns
             if re.search(r"revenue|sales|gmv|turnover|bookings", str(item.get("name", "")), re.I)
             and _numeric_type(str(item.get("type", "")))),
            None,
        )
        if revenue_column:
            revenue_ref = f"{dax_table}[{str(revenue_column['name']).replace(']', ']]')}]"
            if "gross revenue" not in existing_dax_names:
                add_dax_measure(
                    "Gross Revenue",
                    f"Sums the detected gross-revenue measure {revenue_column['name']} in the active filter context.",
                    f"Gross Revenue = SUM({revenue_ref})",
                    [f"SUM uses the observed revenue field {revenue_column['name']}.", "Report filters remain active."],
                )
                existing_dax_names.add("gross revenue")
            return_column = next(
                (item for item in visible_fact_columns
                 if re.search(r"return|refund|chargeback|credit_note", str(item.get("name", "")), re.I)
                 and _numeric_type(str(item.get("type", "")))),
                None,
            )
            if return_column and "returns" not in existing_dax_names:
                return_ref = f"{dax_table}[{str(return_column['name']).replace(']', ']]')}]"
                add_dax_measure(
                    "Returns",
                    f"Sums the explicitly detected return/refund field {return_column['name']}; sign is preserved from source data.",
                    f"Returns = SUM({return_ref})",
                    [f"SUM uses the observed return field {return_column['name']} without changing its sign."],
                )
                existing_dax_names.add("returns")
                net_expr = "[Gross Revenue] + [Returns]" if float(return_column.get("min") or 0) < 0 else "[Gross Revenue] - [Returns]"
                if "net revenue" not in existing_dax_names:
                    add_dax_measure(
                        "Net Revenue",
                        "Gross Revenue adjusted by the observed return/refund field using that field's source sign.",
                        f"Net Revenue = {net_expr}",
                        ["Returns retains the source sign; the formula subtracts positive refunds or adds negative credits."],
                    )
                    existing_dax_names.add("net revenue")
            order_ref = f"{dax_table}[{str(order_col).replace(']', ']]')}]" if order_col else None
            entity_column = next(
                (item for item in visible_fact_columns
                 if re.search(r"customer|client|account|subscriber|patient|employee|member|user", str(item.get("name", "")), re.I)
                 and re.search(r"id|key|number|no$", str(item.get("name", "")).lower())),
                None,
            )
            if order_ref and "distinct orders" not in existing_dax_names:
                add_dax_measure(
                    "Distinct Orders", "Counts distinct values in the detected order identifier.",
                    f"Distinct Orders = DISTINCTCOUNT({order_ref})",
                    [f"DISTINCTCOUNT uses {order_col} under the active filter context."],
                )
                existing_dax_names.add("distinct orders")
            if entity_column and "active customers" not in existing_dax_names:
                entity_ref = f"{dax_table}[{str(entity_column['name']).replace(']', ']]')}]"
                add_dax_measure(
                    "Active Customers", "Counts distinct identified entities in the active filter context.",
                    f"Active Customers = DISTINCTCOUNT({entity_ref})",
                    [f"DISTINCTCOUNT uses the detected entity identifier {entity_column['name']}."],
                )
                existing_dax_names.add("active customers")
            if order_ref and "distinct orders" in existing_dax_names and "aov" not in existing_dax_names:
                numerator = "[Net Revenue]" if "net revenue" in existing_dax_names else "[Gross Revenue]"
                add_dax_measure(
                    "AOV", "Divides the detected net or gross revenue measure by distinct orders.",
                    f"AOV = DIVIDE({numerator}, [Distinct Orders])",
                    [f"Numerator is {numerator}.", "DIVIDE returns blank when the order count is zero."],
                )
                existing_dax_names.add("aov")

        # Generic measures target the exported fact-grain master CSV and use
        # only fields detected in that actual final join.
        if not domain_analysis.get("detected"):
            selected_fields = business_analysis.get("selected_fields", {})
            joined_ref = "'master_analytics'"
            joined_columns = {str(column["name"]): column for column in master_schema}
            joined_metric = selected_fields.get("metric")
            joined_profit = selected_fields.get("profit")
            joined_cost = selected_fields.get("cost")
            joined_date = selected_fields.get("order_date")
            joined_ship_date = selected_fields.get("ship_date")
            joined_return = selected_fields.get("return_field")
            if joined_metric in joined_columns:
                metric_ref = f"{joined_ref}[{str(joined_metric).replace(']', ']]')}]"
                joined_total_name = "Joined Total " + str(joined_metric).replace("_", " ").title()
                add_dax_measure(
                    joined_total_name,
                    f"Sums {joined_metric} from the exported fact-grain master analytics dataset.",
                    f"{joined_total_name} = SUM({metric_ref})",
                    ["SUM adds nonblank values in the current filter context.", "The imported master_analytics table preserves the validated fact grain."],
                )
                if joined_profit in joined_columns or joined_cost in joined_columns:
                    if joined_profit in joined_columns:
                        numerator = f"SUM({joined_ref}[{str(joined_profit).replace(']', ']]')}])"
                        logic = f"Sum of {joined_profit} divided by summed {joined_metric}."
                    else:
                        numerator = f"SUM({metric_ref}) - SUM({joined_ref}[{str(joined_cost).replace(']', ']]')}])"
                        logic = f"Summed {joined_metric} less summed {joined_cost}, divided by summed {joined_metric}."
                    add_dax_measure(
                        "Profit Margin %",
                        logic,
                        f"Profit Margin % = DIVIDE({numerator}, SUM({metric_ref}))",
                        ["SUM aggregates the numerator and denominator under the active filters.", "DIVIDE returns blank when total revenue is zero."],
                    )
                if joined_date in joined_columns:
                    date_ref = f"{joined_ref}[{str(joined_date).replace(']', ']]')}]"
                    add_dax_measure(
                        "Prior Year Joined Total",
                        f"Calculates the prior-year value of {joined_total_name} using {joined_date}.",
                        f"Prior Year Joined Total = CALCULATE([{joined_total_name}], DATEADD({date_ref}, -1, YEAR))",
                        ["DATEADD shifts the active date context back one year.", "Use a proper contiguous date dimension for production Power BI models."],
                    )
                    add_dax_measure(
                        "Joined Total YoY Growth %",
                        "Compares the joined total with its prior-year value in the current filter context.",
                        f"Joined Total YoY Growth % = DIVIDE([{joined_total_name}] - [Prior Year Joined Total], [Prior Year Joined Total])",
                        ["The numerator is current-year total minus prior-year total.", "DIVIDE returns blank if the prior-year denominator is missing or zero."],
                    )
                if joined_date in joined_columns and joined_ship_date in joined_columns:
                    date_ref = f"{joined_ref}[{str(joined_date).replace(']', ']]')}]"
                    ship_ref = f"{joined_ref}[{str(joined_ship_date).replace(']', ']]')}]"
                    add_dax_measure(
                        "Average Shipping Lag Days",
                        f"Averages calendar days between {joined_date} and {joined_ship_date} for rows where both values are present.",
                        f"Average Shipping Lag Days = AVERAGEX(FILTER({joined_ref}, NOT ISBLANK({date_ref}) && NOT ISBLANK({ship_ref})), DATEDIFF({date_ref}, {ship_ref}, DAY))",
                        ["FILTER excludes rows without either timestamp.", "DATEDIFF calculates per-row calendar-day lag; AVERAGEX averages those row-level lags."],
                    )
            if joined_return in joined_columns:
                return_ref = f"{joined_ref}[{str(joined_return).replace(']', ']]')}]"
                return_type = str(joined_columns[joined_return].get("type", "")).upper()
                if return_type.startswith(("DATE", "TIMESTAMP")):
                    return_formula = f"Return Rate % = DIVIDE(COUNT({return_ref}), COUNTROWS({joined_ref}))"
                    return_logic = f"Nonblank {joined_return} return timestamps divided by all master rows."
                elif return_type == "BOOLEAN":
                    return_formula = f"Return Rate % = DIVIDE(CALCULATE(COUNTROWS({joined_ref}), {return_ref} = TRUE()), COUNT({return_ref}))"
                    return_logic = f"True {joined_return} flags divided by nonblank flags."
                elif _numeric_type(return_type):
                    return_formula = f"Return Rate % = DIVIDE(CALCULATE(COUNTROWS({joined_ref}), {return_ref} > 0), COUNT({return_ref}))"
                    return_logic = f"Positive {joined_return} flags divided by nonblank flags."
                else:
                    return_formula = f"Return Rate % = DIVIDE(CALCULATE(COUNTROWS({joined_ref}), FILTER({joined_ref}, LOWER(TRIM({return_ref})) IN {{\"true\", \"t\", \"1\", \"yes\", \"y\", \"returned\", \"refunded\", \"return\", \"refund\"}})), COUNT({return_ref}))"
                    return_logic = f"Recognized return/refund values in {joined_return} divided by nonblank status values."
                add_dax_measure(
                    "Return Rate %",
                    return_logic,
                    return_formula,
                    ["The current report context is preserved for numerator and denominator.", "Confirm the source field's return-status meaning before comparing across datasets."],
                )

        if _plugin_dax_measures:
            for _dm in _plugin_dax_measures:
                add_dax_measure(
                    _dm["name"],
                    _dm["business_logic"],
                    _dm["formula"],
                    _dm["steps"],
                )

        dax_blocks = []
        for measure_item in dax_measures:
            dax_blocks.extend([
                f"// Measure Name: {measure_item['name']}",
                f"// Business Logic: {measure_item['business_logic']}",
                "// Formula / DAX Code:",
                measure_item["formula"],
                "// Filter Context & Logic Breakdown:",
                *[f"// Step {index}: {step}" for index, step in enumerate(measure_item["steps"], start=1)],
                "",
            ])
        (run_dir / "measures.dax").write_text("\n".join(dax_blocks).rstrip() + "\n", encoding="utf-8")

        # Formula registry distinguishes computed methods from reference methods that are not run.
        methodology_lines = formula_methodology_lines(
            correlation_analysis,
            {
                "tables": quality,
                "outlier_summary": outlier_summary,
                "relationships": applied_relationships,
                "business_analysis": business_analysis,
            },
        )
        if domain_analysis.get("detected") and domain_plugin:
            methodology_lines.extend(domain_plugin.get_methodology_notes())
        total_reconciliation = dataset_reconciliation.get("metric_totals") or {}
        mixed_unconverted_rec = bool(total_reconciliation.get("mixed_currency")) and not bool(total_reconciliation.get("fx_converted"))
        dataset_reconciliation_lines: list[str] = []
        if row_reconciliation:
            dataset_reconciliation_lines.extend([
                f"Raw rows ingested: {int(row_reconciliation.get('raw_ingested_rows', 0)):,}.",
                f"Duplicate / overlap rows removed: {int(row_reconciliation.get('duplicate_rows_removed', 0)):,} total; "
                f"{int(row_reconciliation.get('cross_sheet_duplicate_rows_removed', 0)):,} cross-sheet + "
                f"{int(row_reconciliation.get('within_sheet_duplicate_rows_removed', 0)):,} explicit-key within-source.",
                f"Conflicting duplicate primary-key rows quarantined: {int(row_reconciliation.get('conflicting_key_rows', 0)):,}.",
                f"Business-rule quarantines: {int(row_reconciliation.get('business_rule_quarantined_rows', 0)):,}.",
                f"Final eligible rows: {int(row_reconciliation.get('eligible_rows', 0)):,}.",
            ])
        if mixed_unconverted_rec:
            dataset_reconciliation_lines.append(
                f"Mixed unconverted currencies ({', '.join(total_reconciliation.get('currencies') or [])}); cross-currency scalar total suppressed."
            )
            for _part in total_reconciliation.get("currency_partitions") or []:
                if isinstance(_part, dict) and _part.get("eligible_total") is not None:
                    dataset_reconciliation_lines.append(
                        f"Currency partition ({_part.get('currency_code') or 'UNSPECIFIED'}): "
                        f"eligible total = {float(_part.get('eligible_total') or 0.0):,.2f}; "
                        f"raw total = {float(_part.get('raw_total') or 0.0):,.2f} "
                        f"({'conserves' if _part.get('conserves', True) else 'mismatch'})."
                    )
        if not mixed_unconverted_rec and total_reconciliation.get("raw_normalized_total") is not None:
            dataset_reconciliation_lines.append(f"Gross source metric before deduplication / eligibility: {_display_number(total_reconciliation['raw_normalized_total'], 2)}.")
        if not mixed_unconverted_rec and total_reconciliation.get("all_eligible_revenue") is not None:
            dataset_reconciliation_lines.append(f"All-eligible revenue: {_display_number(total_reconciliation['all_eligible_revenue'], 2)}.")
        if not mixed_unconverted_rec and total_reconciliation.get("net_merchandise_revenue") is not None:
            dataset_reconciliation_lines.extend([
                f"Net merchandise revenue: {_display_number(total_reconciliation['net_merchandise_revenue'], 2)}.",
                f"{non_merchandise_label}: {_display_number(total_reconciliation.get('shipping_fees_manual_adjustments') or 0, 2)}.",
            ])
        if total_reconciliation.get("recognized_delivered_revenue") is not None:
            rec_rev = total_reconciliation["recognized_delivered_revenue"]
            rec_ord = int(total_reconciliation.get("recognized_delivered_orders") or 0)
            inf_rev = total_reconciliation.get("in_flight_pending_gmv") or 0.0
            inf_ord = int(total_reconciliation.get("in_flight_pending_orders") or 0)
            dataset_reconciliation_lines.append(
                f"Revenue recognition split: Recognized (Delivered) Revenue = {_display_number(rec_rev, 2)} ({rec_ord:,} delivered orders); "
                f"In-Flight / Pending GMV = {_display_number(inf_rev, 2)} ({inf_ord:,} shipped/invoiced/processing/approved/created orders)."
            )
        if total_reconciliation.get("eligible_payment_total") is not None and total_reconciliation.get("product_plus_freight_revenue") is not None:
            ppf = total_reconciliation["product_plus_freight_revenue"]
            pay_tot = total_reconciliation["eligible_payment_total"]
            pay_diff = total_reconciliation.get("price_plus_freight_vs_payment_diff") or (float(pay_tot) - float(ppf))
            dataset_reconciliation_lines.append(
                f"Payment reconciliation: Price + Freight = {_display_number(ppf, 2)} vs SUM(payment_value) = {_display_number(pay_tot, 2)} "
                f"(delta {float(pay_diff):+,.2f})."
            )
        metric_definition = quality[fact_name].get("metric_definition") or {}
        if metric_definition.get("status") == "proposed" and metric_definition.get("exact_expression"):
            dataset_reconciliation_lines.append(
                f"Derived metric formula: {metric_definition.get('metric_name') or 'Primary metric'} = {metric_definition['exact_expression']}; "
                f"sources: {', '.join(metric_definition.get('source_columns') or [])}."
            )
            modifiers = metric_definition.get("modifier_columns_detected") or []
            if modifiers:
                dataset_reconciliation_lines.append("Detected modifiers not applied: " + ", ".join(map(str, modifiers)) + ".")
        for caveat in (cohort_rfm_payload.get("caveats", []) if isinstance(cohort_rfm_payload, dict) else []):
            dataset_reconciliation_lines.append(f"RFM caveat: {caveat}")
        for blocked in [item for item in all_join_candidates if not item.get("join_allowed")]:
            dataset_reconciliation_lines.append(
                f"BLOCKED JOIN — {blocked.get('fact_table')}.{blocked.get('fact_column')} -> "
                f"{blocked.get('dimension_table')}.{blocked.get('dimension_column')}: {blocked.get('block_reason')}"
            )
        methodology_md = [
            "## Assumptions & Definitions Applied",
            "",
            *[f"- {line}" for line in assumptions_and_definitions_lines(biz_defs_doc)],
            "",
        ]
        for line in methodology_lines:
            if line.startswith("### "):
                methodology_md.extend(["", "## " + line[4:], ""])
            elif line.startswith("CODE |"):
                methodology_md.append("    " + line.split("|", 1)[1].strip())
            else:
                methodology_md.append(line)
        (run_dir / "methodology.md").write_text("\n".join(methodology_md).strip() + "\n", encoding="utf-8")

        currency_sym = extract_currency_symbol(semantic_profiles)
        yoy_prefix = (
            "YTD Like-for-Like YoY Growth"
            if kpis.get("yoy_basis") == "like_for_like" and kpis.get("yoy_months")
            else "Full-Year YoY Growth"
        )
        _plugin_kpi_labels = (
            domain_plugin.get_kpi_labels()
            if domain_plugin and hasattr(domain_plugin, "get_kpi_labels")
            else {}
        )
        _kpi_label_overrides = {
            **_plugin_kpi_labels,
            "shipping_fees_manual_adjustments": non_merchandise_label,
            "yoy_growth_pct": f"{yoy_prefix} ({kpis.get('yoy_months') or ''} {kpis.get('yoy_prior_year', '')} vs {kpis.get('yoy_latest_year', '')})".replace("  ", " ").strip(),
        }
        _mixed_suppress_kpi_keys = {
            "metric_total", "total_gmv", "joined_metric_total", "measure_total", "measure_headline_value",
            "all_eligible_revenue", "net_merchandise_revenue", "shipping_fees_manual_adjustments",
            "gross_sales_value", "net_revenue_value", "raw_normalized_total", "after_deduplication_total",
            "avg_order_value", "average_order_value", "avg_per_record", "median", "p90",
            "recognized_delivered_revenue", "in_flight_pending_gmv", "total_revenue", "revenue",
            "total_revenue_or_amount", "measure_average", "measure_median", "measure_minimum", "measure_maximum",
        }
        kpi_lines = [
            f"KPI | {name} | {format_kpi_line(name, value, currency_sym, kpi_labels=_kpi_label_overrides)}"
            for name, value in kpis.items()
            if not (mixed_unconverted_rec and str(name).casefold() in _mixed_suppress_kpi_keys)
        ]
        # Executive KPI callout cards from domain plugin (if detected)
        exec_kpi_lines = []
        if domain_analysis.get("detected") and domain_plugin:
            exec_kpi_lines = domain_plugin.get_executive_kpis(domain_analysis.get("kpis", {}), currency_sym)

        executive_takeaways = []
        if domain_analysis.get("detected") and domain_plugin:
            executive_takeaways = domain_plugin.get_executive_takeaways(domain_analysis.get("kpis", {}), currency_sym)
        if not executive_takeaways:
            executive_takeaways = [str(item) for item in business_analysis.get("findings", [])[:4]]
        executive_takeaways = ["- " + item for item in executive_takeaways[:4]]
        executive_kpi_table = ["| Measure | Value |", "|:--|--:|"]
        canonical_value = None if mixed_unconverted_rec else total_reconciliation.get("primary_revenue_value")
        canonical_label = str(total_reconciliation.get("primary_revenue_label") or "Primary Metric")
        if mixed_unconverted_rec:
            for _part in total_reconciliation.get("currency_partitions") or []:
                if isinstance(_part, dict) and _part.get("eligible_total") is not None:
                    _pcode = str(_part.get("currency_code") or "UNSPECIFIED")
                    executive_kpi_table.append(
                        f"| Currency Partition ({_pcode}) | {_pcode} {_display_number(_part['eligible_total'], 2)} |"
                    )
        elif canonical_value is not None:
            executive_kpi_table.append(
                f"| {canonical_label} | {currency_sym} {_display_number(canonical_value, 2)} |"
            )
        for name, value in kpis.items():
            if is_internal_column(str(name)) or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if str(name).casefold() in {"metric_total", "total_gmv"}:
                continue
            if mixed_unconverted_rec and str(name).casefold() in _mixed_suppress_kpi_keys:
                continue
            if canonical_value is not None and str(name) == "net_merchandise_revenue" and canonical_label.casefold() == "net merchandise revenue":
                continue
            formatted = format_kpi_line(str(name), value, currency_sym, kpi_labels=_kpi_label_overrides)
            label, _, rendered = formatted.partition(": ")
            executive_kpi_table.append(f"| {label} | {rendered} |")

        finding_lines = [
            f"- {line}"
            for line in [
                *business_analysis.get("findings", []),
                *domain_analysis.get("insights", []),
            ]
        ]
        risk_lines = [f"- {item}" for item in risk_signals]
        analysis_warning_lines = [
            f"- Metric availability / analysis warning: {item}"
            for item in business_analysis.get("warnings", [])
        ]
        excluded_partial_period = (business_analysis.get("chart_data") or {}).get("excluded_partial_period")
        if excluded_partial_period:
            analysis_warning_lines.append(
                f"- Monthly trend excludes incomplete trailing period {excluded_partial_period}; it is shown only as a partial-period caveat."
            )
        schema_lines = [
            f"Selected fact table: {fact_name}.",
            f"Tables analysed: {len(profiles)}; validated relationships applied: {len(applied_relationships)}.",
            f"Schema drift warnings: {len(drift)}.",
            "Column types, null rates, ranges, and inferred relationships are listed in data_dictionary.md, profile.json, and model_schema.json.",
            "Cleaning steps use deterministic rules: trim text and map empty strings to NULL; remove fully blank rows, explicit-key duplicates, and exact cross-sheet overlaps while retaining unkeyed repeated events.",
            *[f"- {entry}" for entry in audit_records],
        ]
        sql_dax_lines = [
            "SQL output: master_join_query.sql. It documents each selected many-to-one LEFT JOIN, relationship keys, FK coverage, and fact-table grain.",
            "The exported master query uses explicit projections and a fact CTE; use EXPLAIN ANALYZE in DuckDB to inspect actual costs.",
            "DAX output: measures.dax. Every generated measure includes its business logic, executable formula, and filter-context breakdown.",
            *[
                f"- {measure_item['name']}: {measure_item['business_logic']} Formula: {measure_item['formula']}"
                for measure_item in dax_measures
            ],
        ]
        relational_report_lines = [
            f"DuckDB {relational_analysis['engine']} executed {relational_analysis['query_count']:,} SQL statement(s) against "
            f"{relational_analysis['parquet_files']:,} Hive-partitioned master Parquet file(s).",
            *[f"- {insight}" for insight in relational_analysis.get("insights", [])],
        ]
        for query_result in relational_analysis.get("queries", []):
            relational_report_lines.append(f"### {query_result['title']}")
            if not query_result.get("rows"):
                relational_report_lines.append("- Query returned no rows.")
                continue
            for result_row in query_result["rows"][:10]:
                rendered = "; ".join(
                    f"{column}: {value if not isinstance(value, float) else f'{value:,.4f}'}"
                    for column, value in result_row.items()
                    if value is not None
                )
                relational_report_lines.append(f"- {rendered}")
        recommendations = [f"- {item}" for item in business_recommendations]
        chart_story_lines = [
            f"CHART | {item['file']} | {item['title']} | {item['observation']} | {item['hypothesis']} | {item['recommendation']}"
            for item in domain_analysis.get("chart_insights", [])
        ]
        limitations_lines = [
            "## 7. Methodology & Limitations",
            "- Analytical grain: one row per fact record; child tables are aggregated before joining to prevent fan-out.",
            "- Primary measure is summed (if additive) or averaged (if rate-like); see methodology.md for exact formulas.",
            "- Entity identity uses the detected entity key; fallback to order/transaction ID if unique ID is missing.",
            "- Relationships are descriptive; hypotheses are not causal conclusions.",
            "- Historical values are observed, not predictive forecasts. Cost, margin, returns, campaign spend, and carrier-level event data are excluded where absent from source schema (NOT_APPLICABLE).",
            "- Anomalies are flagged for review and retained. Numeric IQR and domain-specific range exceptions are flagged and retained unless an audit rule documents a removal.",
        ]
        if con is not None:
            con.close()
            con = None
        import gc as _gc_post_charts
        _gc_post_charts.collect()
        core_sections = [
            "## 1. Executive Summary & Key KPIs",
            f"Run {run_name} analysed {len(profiles)} table(s); the selected fact table has {quality[fact_name]['cleaned_rows']:,} cleaned rows.",
            f"CALLOUT | Pipeline status: {analysis_status}; data-quality checks: {quality_check_status}; review threshold={min_retention:.1%}.",
            "### Executive Takeaways",
            *executive_takeaways,
            "### Key Metrics",
            *executive_kpi_table,
            "## Reconciliation & eligibility audit",
            *dataset_reconciliation_lines,
            "## 2. Dataset Schema & Data Cleaning Log",
            *schema_lines,
            "## 3. Exploratory Data Analysis & Insights",
            *finding_lines,
            *analysis_warning_lines,
            "## 4. Automated Relational Analysis (DuckDB)",
            *relational_report_lines,
            "Data-backed risk alerts (maximum three):",
            *risk_lines,
            f"Numeric correlation pairs calculated on the selected fact table: {sum(1 for pair in correlation_analysis.get('pairs', []) if pair.get('pearson_r') is not None)}.",
            *[f"- Pearson {pair['x']} vs {pair['y']}: r={pair['pearson_r']:.3f} across {pair['paired_rows']:,} paired rows." for pair in correlation_analysis.get("pairs", []) if pair.get("pearson_r") is not None][:5],
            *([f"- Domain correlation {correlation_analysis['domain_pair']['x']} vs {correlation_analysis['domain_pair']['y']}: r={correlation_analysis['domain_pair']['pearson_r']:.3f} across {correlation_analysis['domain_pair']['paired_rows']:,} paired rows."] if correlation_analysis.get("domain_pair") else []),
            "Each following chart is paired with an observation, an unverified hypothesis, and a recommended validation/action.",
            *chart_story_lines,
            *methodology_lines,
            "## 5. SQL & DAX Logic Documentation",
            *sql_dax_lines,
            "## 6. Data-backed Recommendations",
            *recommendations,
            *limitations_lines,
        ]

        _img_candidates = [
            run_dir / "chart_data_quality.png",
            run_dir / "chart_distribution.png",
            *[Path(str(c)) for c in domain_analysis.get("charts", [])],
            *sorted(run_dir.glob("chart_segment_*.png")),
            run_dir / "model_schema.png",
            *sorted(run_dir.glob("*.png")),
        ]
        report_images: list[Path] = []
        for _cand_img in _img_candidates:
            if _cand_img.is_file() and _cand_img.stat().st_size > 0 and _cand_img not in report_images:
                report_images.append(_cand_img)
            if len(report_images) >= 4:
                break
        # Executive and quality PDFs are consolidated into executive_insight_report.pdf and quality_report.pdf.

        summary_sections = [
            "## 1. Executive Summary & Key Findings",
            f"Business overview covering {int(((total_reconciliation.get('row_counts') or {}).get('grain_counts') or {}).get('eligible_orders') or quality[fact_name]['cleaned_rows']):,} "
            + ("eligible orders" if ((total_reconciliation.get("row_counts") or {}).get("grain_counts") or {}).get("eligible_orders") is not None else "verified records")
            + (f" ({len(profiles)} integrated tables)." if len(profiles) > 1 else "."),
            "### Executive Takeaways",
            *( [f"- {item}" for item in _exec_story_insights[:5]] if _exec_story_insights else executive_takeaways ),
            "### Key Performance Metrics",
            *executive_kpi_table,
            "## 2. Primary Business Insights",
            *finding_lines,
            *analysis_warning_lines,
            "## 3. Concentration, Completeness & Risk Exposure",
            "Key analytical risks & concentration drivers:",
            *risk_lines,
            *dataset_reconciliation_lines,
            "## 4. Segment & Relational Findings (DuckDB)",
            *relational_report_lines,
            "## 5. Quantified Recommendations",
            *recommendations,
            "## 6. Technical Audit & Governance Reference",
            f"Source coverage: {len(profiles)} table(s); {len(applied_relationships)} joined lookup relation(s); {len(drift)} schema note(s); {len(correlation_analysis.get('pairs', []))} correlation pair(s) evaluated.",
            "Deterministic cleaning trimmed whitespace, standardized nulls, removed blank rows and only explicit-key/cross-sheet duplicate records, retained unkeyed repeated events, and logged quarantined exceptions in quality_report.pdf and cleaning_log.csv.",
            "Complete cleaning methodology, statistical checks, and relationship tests are documented in methodology.md and quality_report.pdf.",
            f"SQL query documentation: master_join_query.sql; semantic DAX definitions ({len(dax_measures)} measures): measures.dax.",
            *limitations_lines,
        ]

        def _write_executive_summary_outputs() -> None:
            md_lines = [
                "# Executive Summary",
                "",
                f"Run: {run_name}",
                "",
                *summary_sections,
                "",
                "Detailed outputs: executive_insight_report.pdf, quality_report.pdf, business_report.docx, data_dictionary.md, methodology.md, master_join_query.sql, and measures.dax.",
            ]
            markdown_lines = []
            for line in md_lines:
                if line.startswith("KPI |"):
                    _, label, value = [part.strip() for part in line.split("|", 2)]
                    markdown_lines.append(f"- **{label}:** {value}")
                elif line.startswith("CALLOUT |"):
                    markdown_lines.append("> " + line.split("|", 1)[1].strip())
                elif line.startswith("CODE |"):
                    markdown_lines.append("    " + line.split("|", 1)[1].strip())
                else:
                    markdown_lines.append(line)
            safe_markdown_lines = [
                str(line) for line in markdown_lines
                if not re.search(r"(?<![A-Za-z0-9])_{1,2}[A-Za-z0-9][A-Za-z0-9_]*", str(line))
            ]
            (run_dir / "executive_summary.md").write_text("\n".join(safe_markdown_lines).strip() + "\n", encoding="utf-8")

        if not (run_dir / "quality_report.pdf").is_file() or (run_dir / "quality_report.pdf").stat().st_size == 0:
            quality_pdf_sections = [
                "## 1. Data Quality & Cleaning Audit",
                "Audit rules applied:",
                *audit_records,
                "Missing values were measured and reported; rows were not dropped just because an arbitrary business field was null.",
                "## 2. Dataset Schema & Profile Summary",
                *[f"{name}: {info['rows']} rows, {len(info['columns'])} columns" for name, info in profiles.items()],
                "## 3. Exploratory Data Analysis Highlights",
                *[f"- {line}" for line in eda_json["key_insights"][:12]],
                f"Schema drift warnings: {len(drift)}.",
            ]
            pdf_report(
                run_dir / "quality_report.pdf",
                "Data Quality, Profile & Audit Report",
                quality_pdf_sections,
                report_images[:2],
            )

        write_cleaning_script(run_dir / "generated_cleaning_steps.py")

        metrics_registry: dict[str, Any] = {}
        registry_path = run_dir / "metrics_registry.json"
        try:
            loaded_registry = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(loaded_registry, dict):
                metrics_registry = loaded_registry
        except (OSError, ValueError, TypeError):
            pass
        if metrics_registry:
            from .currency import money_text
            canonical = metrics_registry.get("canonical_revenue") or {}
            registry_lines = []
            if metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"):
                registry_lines.append(
                    f"Mixed unconverted currencies ({', '.join(metrics_registry.get('currencies') or [])}); cross-currency scalar total suppressed."
                )
                for _p in metrics_registry.get("currency_partitions") or []:
                    if isinstance(_p, dict) and _p.get("eligible_total") is not None:
                        registry_lines.append(
                            f"Currency partition ({_p.get('currency_code') or 'UNSPECIFIED'}): "
                            f"eligible total = {float(_p.get('eligible_total') or 0.0):,.2f} "
                            f"(raw = {float(_p.get('raw_total') or 0.0):,.2f})."
                        )
            elif canonical.get("value") is not None:
                registry_lines.append(
                    f"Canonical headline revenue: {canonical.get('label') or 'Primary Metric'} = "
                    f"{money_text(float(canonical['value']), relational_analysis.get('currency'), decimals=2)}."
                )
            country = metrics_registry.get("geo_shares") or metrics_registry.get("country_shares") or {}
            _reg_geo_lbl = str(country.get("geo_label") or str(country.get("dimension") or "Geographic Segment").replace("_", " ").title())
            _reg_share_lbl = str(
                country.get("share_label")
                or ("Country Share" if str(country.get("geo_level") or "") == "country" else f"{_reg_geo_lbl} Share")
            )
            registry_lines.extend(
                f"{_reg_share_lbl}: {item.get('label')} = {float(item['share_pct']):.2f}% "
                f"of {canonical.get('label') or 'canonical revenue'}."
                for item in (country.get("values") or [])[:10] if item.get("share_pct") is not None
            )
            registry_lines.extend(
                f"{_reg_share_lbl} reconciliation adjustment: {item.get('label')} = "
                f"{money_text(float(item.get('value') or 0), relational_analysis.get('currency'), decimals=2)}."
                for item in (country.get("reconciliation_adjustments") or [])
            )
            periods_meta = metrics_registry.get("periods") or {}
            latest = periods_meta.get("latest_period") or {}
            if latest:
                registry_lines.append(
                    f"Latest complete period: {latest.get('label')} = "
                    f"{money_text(float(latest.get('value') or 0), relational_analysis.get('currency'), decimals=2)}"
                    + (f" (MoM: {float(periods_meta['mom_growth_pct']):+.2f}%)" if periods_meta.get("mom_growth_pct") is not None else "")
                    + (f" (Latest-Complete-Month YoY vs {periods_meta.get('yoy_comparison_period')}: {float(periods_meta['yoy_growth_pct']):+.1f}%)" if periods_meta.get("yoy_growth_pct") is not None else "")
                    + "."
                )
            if periods_meta.get("ytd_lfl_yoy_growth_pct") is not None:
                registry_lines.append(
                    f"YTD Like-for-Like YoY ({periods_meta.get('ytd_lfl_comparison')}): {float(periods_meta['ytd_lfl_yoy_growth_pct']):+.1f}%."
                )
            cohort_reg = metrics_registry.get("cohort_retention") or {}
            if cohort_reg.get("month_1") is not None:
                registry_lines.append(
                    f"Month-1 cohort retention (size-weighted, complete non-sparse cohorts): {float(cohort_reg['month_1']):.2%}."
                )
            ht_reg = metrics_registry.get("hypothesis_tests") or {}
            if ht_reg.get("total_tests"):
                registry_lines.append(
                    f"Hypothesis tests run: {int(ht_reg['total_tests'])} statistical test(s) verified across the package "
                    f"({int(ht_reg.get('package_tests') or 0)} FDR-adjusted package test(s), "
                    f"{int(ht_reg.get('domain_tests') or 0)} domain association test(s))."
                )
            canonical_orders = metrics_registry.get("canonical_orders") or {}
            canonical_customers = metrics_registry.get("canonical_customers") or {}
            if canonical.get("value") is not None:
                headline = f"{money_text(float(canonical['value']), relational_analysis.get('currency'), decimals=2)} {canonical.get('label') or 'Primary Metric'}"
                if canonical_orders.get("value") is not None:
                    headline += f", across {int(canonical_orders['value']):,} eligible orders"
                if canonical_customers.get("value") is not None and int(canonical_customers["value"]) > 0:
                    entity_name = "customers" if "customer" in str(canonical_customers.get("source_column") or "").casefold() else "entities"
                    headline += f", from {int(canonical_customers['value']):,} unique {entity_name}"
                headline += "."
                registry_lines.append(f"Executive headline: {headline}")
            bridge = (metrics_registry.get("revenue_bridge") or {}).get("steps") or []
            registry_lines.extend(
                f"Canonical bridge step: {step.get('label')} = "
                f"{money_text(float(step.get('amount') or 0), relational_analysis.get('currency'), decimals=2)}; running total "
                f"{money_text(float(step.get('running_total') or 0), relational_analysis.get('currency'), decimals=2)}."
                for step in bridge
            )
            summary_sections.extend(["## Canonical metrics registry", *registry_lines])
            headline_line = next((line for line in registry_lines if line.startswith("Executive headline: ")), None)
            if headline_line:
                summary_sections.insert(0, headline_line)
            _write_executive_summary_outputs()

            from .analyst_package.qa_gate import validate_executive_summary_registry
            summary_registry_issues = validate_executive_summary_registry(run_dir, metrics_registry)
            if summary_registry_issues and not package_qa_context:
                qa_path = run_dir / "qa_audit_report.json"
                try:
                    qa_result = json.loads(qa_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    qa_result = {"overall": "FAIL", "checks": {}, "summary": []}
                for check_name in ("reconciliation", "canonical_revenue_consistency"):
                    check = qa_result.setdefault("checks", {}).setdefault(check_name, {"status": "PASS", "details": []})
                    check["status"] = "FAIL"
                    check["details"] = list(dict.fromkeys([*(check.get("details") or []), *summary_registry_issues]))
                qa_result["overall"] = "FAIL"
                qa_result["summary"] = [
                    f"{name}: {item.get('status', 'FAIL')}"
                    for name, item in qa_result.get("checks", {}).items()
                ]
                write_json(qa_path, qa_result)
                from .governance import apply_qa_result
                apply_qa_result(run_dir, qa_result)
                analyst_package_status["status"] = "partial"
                analyst_package_status["delivery_blocked"] = True
                analyst_package_status.setdefault("warnings", []).append(
                    "QA Gate FAILED for the final Executive Summary: " + "; ".join(summary_registry_issues)
                )
                write_json(run_dir / "analyst_package_status.json", analyst_package_status)
        else:
            _write_executive_summary_outputs()

        if package_qa_context:
            _t_qa0 = time.perf_counter()
            try:
                from types import SimpleNamespace
                from .analyst_package.qa_gate import blocking_failures, run_qa_audit, validate_executive_summary_registry
                qa_context = SimpleNamespace(
                    audit=package_qa_context["audit"],
                    metrics_registry=package_qa_context["metrics_registry"],
                    analysis=SimpleNamespace(
                        fields=package_qa_context["analysis_fields"],
                        sampled=bool(package_qa_context.get("sampled", False)),
                    ),
                    reconciliation=package_qa_context["reconciliation"],
                    data_source_path=package_qa_context.get("data_source_path"),
                    domain=package_qa_context.get("domain", ""),
                    source_row_count=package_qa_context.get("source_row_count", 0),
                )
                qa_result = run_qa_audit(run_dir, package_qa_context["frame"], qa_context)
                summary_registry_issues = validate_executive_summary_registry(run_dir, metrics_registry)
                if summary_registry_issues:
                    for check_name in ("reconciliation", "canonical_revenue_consistency"):
                        check = qa_result.setdefault("checks", {}).setdefault(check_name, {"status": "PASS", "details": []})
                        check["status"] = "FAIL"
                        check["details"] = list(dict.fromkeys([*(check.get("details") or []), *summary_registry_issues]))
                    qa_result["overall"] = "FAIL"
                    qa_result["summary"] = [
                        f"{name}: {item.get('status', 'FAIL')}" for name, item in qa_result.get("checks", {}).items()
                    ]
                    write_json(run_dir / "qa_audit_report.json", qa_result)

                from .governance import apply_qa_result
                apply_qa_result(run_dir, qa_result)
                analyst_package_status["qa_audit"] = qa_result
                analyst_package_status["files"] = sorted(set(analyst_package_status.get("files", [])) | {"qa_audit_report.json"})
                analyst_package_status["warnings"] = [
                    warning for warning in analyst_package_status.get("warnings", [])
                    if "QA is pending the pipeline executive summary" not in warning
                ]
                if qa_result.get("overall") == "FAIL":
                    analyst_package_status["warnings"].append("QA Gate FAILED: " + "; ".join(qa_result.get("summary", [])))

                qa_blocked = bool(blocking_failures(qa_result)) and os.getenv("DATAPILOT_QA_BLOCKING", "1").strip().lower() not in {"0", "false", "no"}
                if qa_blocked:
                    analyst_package_status["status"] = "partial"
                    analyst_package_status["delivery_blocked"] = True
                    analyst_package_status["warnings"].append(
                        "Delivery blocked: integrity checks failed (" + ", ".join(blocking_failures(qa_result)) + "). Fix them and re-run."
                    )
                elif analyst_package_status.get("status") != "failed":
                    analyst_package_status["status"] = "completed"
                    analyst_package_status.pop("delivery_blocked", None)
                    analyst_package_status["completion"] = "completed"
            except Exception as exc:
                from .analyst_package.qa_gate import QAAuditError
                if isinstance(exc, QAAuditError):
                    raise
                qa_result = {
                    "overall": "ERROR",
                    "checks": {"reconciliation": {"status": "ERROR", "details": [f"Deferred QA failed: {type(exc).__name__}: {exc}"]}},
                    "summary": ["reconciliation: ERROR"],
                }
                write_json(run_dir / "qa_audit_report.json", qa_result)
                analyst_package_status["qa_audit"] = qa_result
                analyst_package_status["status"] = "partial"
                analyst_package_status["delivery_blocked"] = True
                analyst_package_status.setdefault("files", []).append("qa_audit_report.json")
                analyst_package_status.setdefault("warnings", []).append(
                    f"QA Gate DID NOT RUN (deferred audit failed: {type(exc).__name__}: {exc})."
                )
            finally:
                _timings["qa_gate"] = round(time.perf_counter() - _t_qa0, 3)

        # Reconcile final gate status with pre-delivery QA & reconciliation signoff so no artifact shows split-brain.
        warnings_before = list(quality_warnings)
        final_qa_data: dict[str, Any] = {}
        qa_audit_path = run_dir / "qa_audit_report.json"
        if qa_audit_path.is_file():
            try:
                loaded_qa = json.loads(qa_audit_path.read_text(encoding="utf-8"))
                if isinstance(loaded_qa, dict):
                    final_qa_data = loaded_qa
            except (OSError, ValueError, TypeError):
                final_qa_data = {}
        pkg_qa = (analyst_package_status.get("qa_audit") or {}) if isinstance(analyst_package_status, dict) else {}
        final_qa_overall = str(final_qa_data.get("overall") or pkg_qa.get("overall") or "").strip().upper()
        if final_qa_overall and final_qa_overall != "PASS":
            qa_msg = f"Pre-delivery QA audit status is {final_qa_overall}: {'; '.join(final_qa_data.get('summary') or pkg_qa.get('summary') or []) or 'check qa_audit_report.json'}."
            if qa_msg not in quality_warnings:
                quality_warnings.append(qa_msg)
        signoff_failed = False
        signoff_csv_path = run_dir / "metric_reconciliation_signoff.csv"
        if signoff_csv_path.is_file():
            try:
                import csv as _csv
                with signoff_csv_path.open("r", encoding="utf-8-sig", newline="") as _sf:
                    _first_row = next(_csv.DictReader(_sf), None)
                if _first_row:
                    _rec_st = str(_first_row.get("reconciliation_status") or "").strip().upper()
                    _qa_st = str(_first_row.get("qa_status") or "").strip().upper()
                    if _rec_st in {"FAIL", "ERROR"} or _qa_st in {"FAIL", "ERROR"}:
                        signoff_failed = True
                    if _rec_st and _rec_st != "PASS":
                        _msg = f"Metric reconciliation sign-off status is {_rec_st}."
                        if _msg not in quality_warnings:
                            quality_warnings.append(_msg)
                    elif _qa_st and _qa_st != "PASS":
                        _msg = f"Metric reconciliation sign-off QA status is {_qa_st}."
                        if _msg not in quality_warnings:
                            quality_warnings.append(_msg)
            except (OSError, ValueError):
                pass
        qa_failed = (
            final_qa_overall in {"FAIL", "ERROR"}
            or signoff_failed
            or bool(analyst_package_status.get("delivery_blocked"))
        )
        reconciled_check_status = "FAIL" if qa_failed else ("WARN" if quality_warnings else "PASS")
        reconciled_gate_status = "FAIL" if qa_failed else ("PASS" if reconciled_check_status == "PASS" else "REVIEW")
        if (
            reconciled_check_status != quality_check_status
            or reconciled_gate_status != analysis_status
            or quality_warnings != warnings_before
        ):
            quality_check_status = reconciled_check_status
            analysis_status = reconciled_gate_status
            quality_report["gate_status"] = analysis_status
            quality_report["quality_check_status"] = quality_check_status
            quality_report["quality_warnings"] = quality_warnings
            write_json(run_dir / "quality_report.json", _sanitize_ingestion_paths(quality_report))
            analysis_summary_path = run_dir / "analysis_summary.json"
            if analysis_summary_path.is_file():
                try:
                    existing_summary = json.loads(analysis_summary_path.read_text(encoding="utf-8"))
                    if isinstance(existing_summary, dict):
                        analysis_summary = existing_summary
                except (OSError, ValueError, TypeError):
                    pass
        def _csv_data_rows(csv_path: Path) -> int:
            if not csv_path.is_file():
                return 0
            try:
                import csv as _csv_cnt
                with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as _fh:
                    reader = _csv_cnt.reader(_fh)
                    next(reader, None)
                    return sum(1 for _ in reader)
            except OSError:
                return 0

        reconciled_invalid_ts = max(
            int(date_validation.get("invalid_timestamp_values", 0) or 0),
            _csv_data_rows(run_dir / str(date_validation.get("invalid_file") or "invalid_timestamp_flags.csv")),
        )
        reconciled_future_dates = max(
            int(date_validation.get("future_date_values", 0) or 0),
            _csv_data_rows(run_dir / str(date_validation.get("future_file") or "future_date_flags.csv")),
        )
        reconciled_outliers = max(
            int(outlier_summary.get("flagged_rows", 0) or 0),
            _csv_data_rows(run_dir / str(outlier_summary.get("file") or "outlier_flags.csv")),
        )
        if reconciled_invalid_ts != int(date_validation.get("invalid_timestamp_values", 0) or 0):
            date_validation["invalid_timestamp_values"] = reconciled_invalid_ts
            audit_records = [
                f"Invalid timestamp values flagged: {reconciled_invalid_ts} (see {date_validation.get('invalid_file', 'invalid_timestamp_flags.csv')}); no source rows deleted."
                if str(entry).startswith("Invalid timestamp values flagged:") else entry
                for entry in audit_records
            ]
        if reconciled_future_dates != int(date_validation.get("future_date_values", 0) or 0):
            date_validation["future_date_values"] = reconciled_future_dates
        if reconciled_outliers != int(outlier_summary.get("flagged_rows", 0) or 0):
            outlier_summary["flagged_rows"] = reconciled_outliers

        analysis_summary_path = run_dir / "analysis_summary.json"
        if analysis_summary_path.is_file():
            try:
                existing_summary = json.loads(analysis_summary_path.read_text(encoding="utf-8"))
                if isinstance(existing_summary, dict):
                    analysis_summary = {
                        **(analysis_summary if isinstance(analysis_summary, dict) else {}),
                        **existing_summary,
                    }
            except (OSError, ValueError, TypeError):
                pass
        if isinstance(analysis_summary, dict):
            analysis_summary["date_validation"] = date_validation
            analysis_summary["outlier_summary"] = outlier_summary
            analysis_summary["audit_records"] = audit_records
            if "total_rows" not in analysis_summary and row_reconciliation:
                analysis_summary["total_rows"] = int(row_reconciliation.get("eligible_rows") or 0)
            analysis_summary["gate_status"] = analysis_status
            analysis_summary["quality_check_status"] = quality_check_status
            write_json(analysis_summary_path, _sanitize_ingestion_paths(analysis_summary))

        _dq_overall_summary = ""
        _dq_scorecard_lines: list[str] = []
        try:
            _sc_path = run_dir / "data_quality_scorecard.csv"
            _iss_path = run_dir / "data_issues_register.csv"
            if _sc_path.is_file() and _sc_path.stat().st_size > 0:
                from .analyst_package.quality import overall_score as _calc_overall_dq

                _sc_df = pd.read_csv(_sc_path)
                _iss_df = pd.read_csv(_iss_path) if _iss_path.is_file() and _iss_path.stat().st_size > 0 else pd.DataFrame()
                _blocked = [item for item in all_join_candidates if not item.get("join_allowed", True)]
                _ov = _calc_overall_dq(_sc_df, issues=_iss_df, blocked_joins=_blocked)
                if _ov.get("after") is not None:
                    _dq_overall_summary = (
                        f"Criticality- and severity-weighted DQ score: {float(_ov['before']):.1f} -> "
                        f"{float(_ov['after']):.1f}/100 ({_ov['rag']}); "
                        f"Open High-severity issues: {int(_ov.get('open_high_severity_issues') or 0)}; "
                        f"Blocked 1:N joins: {int(_ov.get('blocked_joins_count') or 0)}"
                    )
                if not _sc_df.empty:
                    _dq_scorecard_lines.append("TABLE_HEADER | Table | Raw Rows | Clean Rows | Duplicates Detected | Duplicates Removed | DQ Before | DQ After | RAG")
                    for _, _sr in _sc_df.head(20).iterrows():
                        _d_det = int(float(_sr.get("exact_duplicates_detected", _sr.get("duplicates_removed", 0)) or 0))
                        _d_rem = int(float(_sr.get("duplicates_removed", 0) or 0))
                        _dq_b = f"{float(_sr['dq_score_before']):.1f}" if pd.notna(_sr.get("dq_score_before")) else ""
                        _dq_a = f"{float(_sr['dq_score_after']):.1f}" if pd.notna(_sr.get("dq_score_after")) else ""
                        _dq_scorecard_lines.append(
                            f"TABLE | {_sr.get('table', '')} | {int(_sr.get('rows_raw') or 0):,} | {int(_sr.get('rows_clean') or 0):,} | "
                            f"{_d_det:,} | {_d_rem:,} | {_dq_b} | {_dq_a} | {_sr.get('rag_after', '')}"
                        )
        except Exception as _dq_exc:
            log.debug("Overall DQ summary in quality_report.pdf skipped: %s", _dq_exc)

        quality_lines = [
            "## 1. Data Quality Gate & Cleaning Audit",
            f"Pipeline completed; data-quality gate status: {analysis_status}",
            f"Data-quality checks: {quality_check_status}",
            *([f"Pre-delivery QA audit: {final_qa_overall}"] if final_qa_overall else []),
            *([_dq_overall_summary] if _dq_overall_summary else []),
            *[f"Review warning: {warning}" for warning in quality_warnings],
            f"Retention review threshold: {min_retention:.1%}",
            f"Pydantic schema contract: {'PASS' if schema_validation['valid'] else 'WARN'}; details={schema_validation['errors']}",
            f"Invalid timestamp values flagged: {reconciled_invalid_ts}",
            f"Future date values flagged: {reconciled_future_dates}",
            f"Numeric/range exception values flagged (not removed): {reconciled_outliers}",
            *(_dq_scorecard_lines if _dq_scorecard_lines else []),
            "## 2. Full-Dataset Reconciliation & Audit Trail",
            *dataset_reconciliation_lines,
            *audit_records[:15],
            "## 3. Per-Table Profile & Null Completeness",
        ]
        for name, item in quality.items():
            _det_dups = max(
                int(item.get("duplicate_rows_removed", 0) or 0),
                int(item.get("exact_duplicate_rows_detected", 0) or 0),
            )
            quality_lines.extend(
                [
                    f"{name}: before={item['raw_rows']}, "
                    f"after={item['cleaned_rows']}, "
                    f"retention={item['retention']:.1%}",
                    f"{name}: blank rows removed="
                    f"{item['empty_rows_removed']}; exact duplicates detected={_det_dups}; "
                    f"duplicates removed={item['duplicate_rows_removed']}",
                    f"{name}: nulls before={{{', '.join(f'{column}: {count}' for column, count in item['before_null_counts'].items() if not is_internal_column(str(column)))}}}",
                    f"{name}: nulls after={{{', '.join(f'{column}: {count}' for column, count in item['after_null_counts'].items() if not is_internal_column(str(column)))}}}",
                ]
            )
        if eda_json.get("key_insights"):
            quality_lines.extend([
                "## 4. Exploratory Data Analysis Highlights",
                *[f"- {line}" for line in eda_json["key_insights"][:10]],
            ])
        pdf_report(
            run_dir / "quality_report.pdf",
            "Quality, Profile & Audit Report",
            quality_lines,
            report_images[:2],
        )

        # Record generated artifacts and execution details. No ZIP is made.
        elapsed = round(time.time() - started, 2)
        _timings["total"] = round(time.perf_counter() - _perf_started, 3)
        _stage_timings_rounded = {k: round(float(v), 3) for k, v in _timings.items()}
        write_json(run_dir / "run_timings.json", {
            "run_id": run_name,
            "use_ai": bool(use_ai),
            "stage_timings": _stage_timings_rounded,
        })
        _timing_summary = ", ".join(f"{k}={v:.2f}s" for k, v in _stage_timings_rounded.items())
        try:
            import psutil
            memory = {
                "process_rss_mb": round(
                    psutil.Process().memory_info().rss / (1024 * 1024), 2
                ),
                "system_memory_percent": psutil.virtual_memory().percent,
            }
        except Exception:
            memory = {"status": "psutil unavailable"}

        log_text = (
            f"Started: {datetime.fromtimestamp(started).isoformat()}\n"
            f"Elapsed seconds: {elapsed}\n"
            f"Stage timings: {_timing_summary}\n"
            f"LLM API calls: {LLM_CALLS}\n"
            f"Memory: {memory}\n"
            f"Analysis status: {analysis_status}\n"
            f"Data-quality checks: {quality_check_status}\n"
            f"Data-quality warnings: {len(quality_warnings)}\n"
            f"Business-rule quarantine rows: {quarantine_count}\n"
            f"Schema validation: {'PASS' if schema_validation['valid'] else 'WARN'}\n"
            f"Outlier values flagged (not removed): {reconciled_outliers}\n"
            f"Invalid timestamps flagged: {reconciled_invalid_ts}\n"
            f"Future dates flagged: {reconciled_future_dates}\n"
            f"Analyst package: {analyst_package_status.get('status', 'unknown')}\n"
            f"Analyst package warnings: {len(analyst_package_status.get('warnings', []))}\n"
        )
        (run_dir / "execution.log").write_text(log_text, encoding="utf-8")

        analyst_deliverables = [
            "metrics_registry.json",
            "dashboard_payload.json",
            "interactive_dashboard.html",
            "executive_insight_report.pdf",
            "executive_insight_report.md",
            "executive_presentation.pptx",
            "analysis_workbook.xlsx",
        ]
        missing_before_recovery = [
            name for name in analyst_deliverables
            if not (run_dir / name).is_file() or (run_dir / name).stat().st_size == 0
        ]
        if missing_before_recovery:
            try:
                from .analyst_package import build_analyst_package as _fallback_pkg
                from .analyst_package.context import PackageContext
                from .analyst_package.dashboard_payload import build_dashboard_payload as _build_dp
                from .analyst_package.dashboard_html import build_dashboard_html as _build_html
                from .analyst_package.report import build_executive_report as _build_rep
                from .analyst_package.workbook import build_workbook as _build_wb
                from .analyst_package import deck as _fallback_deck

                # Re-attempt package build once cleanly if package had failed or skipped completely
                resolved_master_csv = "final_analytics_dataset.csv" if (run_dir / "final_analytics_dataset.csv").is_file() else "master_analytics.csv"
                if analyst_package_status.get("status") in {"failed", "skipped"} and (run_dir / resolved_master_csv).is_file():
                    analyst_package_status = _fallback_pkg(
                        run_dir,
                        run_id=run_name,
                        input_files=[Path(path).name for path in files],
                        quality=quality,
                        profiles=profiles,
                        fact_table=fact_name,
                        analysis_csv=resolved_master_csv,
                        applied_relationships=applied_relationships or model_relationships,
                        outlier_summary=outlier_summary,
                        date_validation=date_validation,
                        schema_validation=schema_validation,
                        drift=drift,
                        min_retention=min_retention,
                        gate_status=analysis_status,
                        quality_status=quality_check_status,
                    )
            except Exception as recover_exc:
                analyst_package_status.setdefault("warnings", []).append(
                    f"Deliverable recovery pass encountered an issue: {recover_exc}"
                )

        # Guarantee structural payload JSON exists even in constrained/minimal datasets
        dp_path = run_dir / "dashboard_payload.json"
        if not dp_path.is_file() or dp_path.stat().st_size == 0:
            try:
                from .analyst_package.dashboard_payload import PAYLOAD_SCHEMA
                from jsonschema import Draft202012Validator
                fallback_dp = {
                    "metadata": {
                        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "dataset_version": str(run_name),
                        "row_count_raw": int(sum(int(item.get("raw_rows", 0) or 0) for item in quality.values())),
                        "row_count_clean": int(quality.get(fact_name, {}).get("cleaned_rows", 0)),
                        "data_source": ", ".join(Path(p).name for p in files) or "Uploaded dataset",
                        "kpi_definitions": [
                            {"key": "records", "label": "Cleaned Records", "definition": "Total cleaned records retained for analysis."}
                        ],
                        "caveats": [str(item) for item in business_analysis.get("warnings", [])[:5]],
                    },
                    "filters": {"date_field": None, "dimensions": []},
                    "kpis": [
                        {
                            "key": "records",
                            "label": "Cleaned Records",
                            "metric_key": None,
                            "aggregation": "count",
                            "value": float(quality.get(fact_name, {}).get("cleaned_rows", 0)),
                            "baseline": None,
                            "variance_pct": None,
                        }
                    ],
                    "charts": [],
                    "records": [],
                }
                Draft202012Validator(PAYLOAD_SCHEMA).validate(fallback_dp)
                dp_path.write_text(json.dumps(fallback_dp, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            except Exception:
                pass

        generated = sorted(
            path.name for path in run_dir.iterdir() if path.is_file()
        )
        missing_analyst_deliverables = [
            name for name in analyst_deliverables
            if not (run_dir / name).is_file() or (run_dir / name).stat().st_size == 0
        ]
        package_files = set(analyst_package_status.get("files", []))
        for name in analyst_deliverables:
            if (run_dir / name).is_file() and (run_dir / name).stat().st_size > 0:
                package_files.add(name)
        for core_file in ("analysis_summary.json", "executive_insight_report.pdf", "quality_report.pdf", "executive_summary.md", "model_schema.json"):
            if (run_dir / core_file).is_file() and (run_dir / core_file).stat().st_size > 0:
                package_files.add(core_file)
        analyst_package_status["files"] = sorted(package_files)
        if missing_analyst_deliverables:
            analyst_package_status["status"] = "partial" if len(missing_analyst_deliverables) < len(analyst_deliverables) else "failed"
            analyst_package_status.setdefault("warnings", []).append(
                "Required analyst deliverables are missing or empty: " + ", ".join(missing_analyst_deliverables)
            )
        deliverables = sorted(
            name for name in analyst_package_status["files"]
            if (run_dir / name).is_file() and (run_dir / name).stat().st_size > 0 and not name.startswith(".")
        )
        from .analyst_package.status_schema import ensure_status_contract, validate_and_write_status
        analyst_package_status = ensure_status_contract(
            analyst_package_status,
            run_dir=run_dir,
            run_id=run_name,
            elapsed_seconds=time.time() - started,
        )
        analyst_package_status = validate_and_write_status(run_dir, analyst_package_status).model_dump()
        run_manifest_path = run_dir / "run_manifest.json"
        if run_manifest_path.is_file():
            run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        else:
            run_manifest = {
                "run_id": run_name,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        run_manifest["gate_status"] = analysis_status
        run_manifest["quality_check_status"] = quality_check_status
        run_manifest["deliverables"] = deliverables
        run_manifest["column_count"] = len(actual_columns)
        run_manifest["cleaned_column_count"] = len(actual_columns)
        run_manifest["analyst_deliverables"] = [
            name for name in analyst_deliverables if (run_dir / name).is_file() and (run_dir / name).stat().st_size > 0
        ]
        privacy_actions = run_manifest.get("privacy_actions") or {}
        retained = run_manifest.get("retained_unmasked_columns") or []
        if retained:
            privacy_actions.update({str(column): "retained_unmasked" for column in retained})
        run_manifest["privacy_actions"] = privacy_actions
        run_manifest["retained_unmasked_columns"] = retained
        write_json(run_manifest_path, _sanitize_ingestion_paths(run_manifest))

        manifest = {
            "run_id": run_name,
            "input_files": [Path(path).name for path in files],
            "input_rows": {
                name: item["raw_rows"] for name, item in quality.items()
            },
            "cleaned_rows": {
                name: item["cleaned_rows"] for name, item in quality.items()
            },
            "column_count": len(actual_columns),
            "cleaned_column_count": len(actual_columns),
            "business_rule_quarantine": quarantine_summary,
            "gate_status": analysis_status,
            "quality_check_status": quality_check_status,
            "quality_warnings": quality_warnings,
            "analyst_package_status": analyst_package_status.get("status", "unknown"),
            "analyst_package_warnings": analyst_package_status.get("warnings", []),
            "llm_calls": LLM_CALLS,
            "generated_files": sorted(set(generated) | {"manifest.json", "run_manifest.json"}),
            "deliverables": deliverables,
        }
        write_json(run_dir / "manifest.json", _sanitize_ingestion_paths(manifest))

        return {
            "output_dir": str(run_dir),
            "files": sorted(path for path in run_dir.iterdir() if path.is_file()),
            "quality": quality_report,
            "kpis": kpis,
            "domain_analysis": {
                "detected": domain_analysis.get("detected", False),
                "warnings": domain_analysis.get("warnings", []),
            },
            "analyst_package": analyst_package_status,
            "metrics_registry": metrics_registry,
        }
    finally:
        _pipeline_label_stack.close()
        if con is not None:
            con.close()
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-dataset analytics agent"
    )
    parser.add_argument("--input-dir", default="./data", help="Input data directory (default: ./data)")
    parser.add_argument("--output-dir", default="outputs", help="Output directory (default: outputs)")
    parser.add_argument("--format", choices=["csv", "parquet", "both"], default="both", help="Output format: csv, parquet, or both (default: both)")
    parser.add_argument("--partition-by", nargs="+", help="Columns to partition Parquet by (e.g., year month)")
    parser.add_argument("--partition-keys", nargs="+", help="Key columns for Data Vault hash keys")
    parser.add_argument("--compression", choices=["snappy", "zstd", "gzip", "none"], default="snappy", help="Parquet compression (default: snappy)")
    parser.add_argument("--memory-limit", default=None)
    parser.add_argument("--min-retention", type=float, default=0.80)
    parser.add_argument("--no-ai", action="store_true")
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="Allow trusted .pkl/.pickle input (loading can execute code).",
    )
    args = parser.parse_args()

    # Validate input directory exists or can be created
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        print("Creating directory with sample data structure...")
        input_dir.mkdir(parents=True, exist_ok=True)

    result = run_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        memory_limit=args.memory_limit,
        min_retention=args.min_retention,
        use_ai=not args.no_ai,
        allow_pickle=args.allow_pickle,
    )
    print(f"Output folder: {result['output_dir']}")
    print(f"Generated files: {len(result['files'])}")
    print("Analysis status:", result["quality"]["gate_status"])
    print("Data-quality checks:", result["quality"]["quality_check_status"])


if __name__ == "__main__":
    main()
