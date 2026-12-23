"""Senior-analyst deliverables package.

`build_analyst_package()` is called by the pipeline after cleaning/joining. It reads the files the
pipeline wrote (cleaned analysis table + the quality/profile structures) and produces the
artifacts an enterprise analyst would hand over with a dataset:

    analysis_workbook.xlsx          multi-tab Excel workbook (summary, KPIs, trend, segments, quality, ...)
    interactive_dashboard.html      self-contained interactive dashboard
    dashboard_payload.json          schema-validated dashboard payload with full rollups and bounded records
    excel_interactive_dashboard.xlsx  filterable Excel dashboard plus category, freight, delivery and cohort tabs
    executive_insight_report.pdf/.md  written business report with findings, charts, recommendations
    analysis_notebook.ipynb         commented, re-runnable Jupyter notebook of the analysis
    executive_presentation.pptx     stakeholder deck (needs python-pptx; skipped with a notice otherwise)
    recommendations.csv / insights.csv / kpi_definitions.csv
    data_quality_scorecard.csv / column_quality.csv / cleaning_log.csv / data_issues_register.csv
    reconciliation_report.csv / data_dictionary.csv / analysis_queries.sql / data_lineage.md
    assumptions_and_limitations.md / analysis_summary.json / chart_*.png
    00_README_deliverables_index.md

Each deliverable is built independently: a failure in one is recorded and reported, never fatal.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import deck as _deck
from .context import PackageContext
from .dashboard_html import build_dashboard_html
from .dashboard_payload import build_dashboard_payload
from .docs import (reconciliation_markdown, analysis_sql, build_assumptions, build_dictionary, deliverables_index, kpi_definitions, lineage_md, make_charts,
                   reconcile)
from .engine import (Analysis, analyze, as_jsonable, detect_fields, entity_label, impact_effort_lines, is_sensitive, label)
from .quality import (
    ISSUE_REGISTER_COLUMNS,
    audit_issues,
    cleaning_log,
    column_quality,
    issues_register,
    overall_score,
    rag,
    table_scorecard,
)
from .excel_dashboard import build_excel_dashboard
from .notebook import build_notebook
from .report import build_executive_report
from .workbook import build_workbook
from .status_schema import VerificationResult, enforce_deterministic_sync, ensure_status_contract, validate_and_write_status
from agent.semantic_profile import is_order_eligibility_applicable, profile_dataset, resolve_semantic_contract
from agent.sql_utils import qi, ql
from src.analytics_guardrails import classify_column_role, is_internal_column
from agent.insights import build_insights as build_strategic_insights
from agent.config import Settings, duckdb_connection_config, live_available_memory_bytes, open_duckdb_connection
from .qa_gate import run_qa_audit
from .presentation import is_high_cardinality

log = logging.getLogger(__name__)
__all__ = ["build_analyst_package", "impact_effort_lines"]

# Deliverables that must succeed for the package to be considered successful.
# If any mandatory deliverable fails, the overall status becomes "failed" (not "partial").
MANDATORY_DELIVERABLES: tuple[str, ...] = (
    "00_README_deliverables_index.md",
    "analyst_package_status.json",
    "assumptions_and_limitations.md",
    "advanced_metrics.csv",
    "category_performance.csv",
    "category_revenue.csv",
    "analysis_queries.sql",
    "analysis_notebook.ipynb",
    "analysis_summary.json",
    "metrics_registry.json",
    "business_report.docx",
    "quality_report.pdf",
    "executive_insight_report.md",
    "executive_insight_report.pdf",
    "executive_presentation.pptx",
    "category_pareto.png",
    "product_pareto.png",
    "chart_correlation.png",
    "chart_data_quality.png",
    "chart_distribution.png",
    "chart_trend.png",
    "interactive_dashboard.html",
    "dashboard_payload.json",
    "analysis_workbook.xlsx",
)

MAX_ANALYSIS_ROWS = 500_000
MAX_ANALYSIS_CELLS = 12_000_000
MAX_ANALYSIS_FRAME_BYTES = 250 * 1024 * 1024
DEFAULT_SAMPLE_FRAME_BYTES = 64 * 1024 * 1024


def _effective_analysis_byte_budget() -> int:
    """Cap in-memory visual/diagnostic Pandas frames to <=64 MB without blocking small test overrides."""
    live_avail = live_available_memory_bytes()
    adaptive_cap = 32 * 1024 * 1024 if (live_avail is not None and live_avail < 2 * 1024**3) else DEFAULT_SAMPLE_FRAME_BYTES
    return max(1, min(int(MAX_ANALYSIS_FRAME_BYTES), adaptive_cap))

_INTERNAL_FIELD_RE = re.compile(r"(?<![A-Za-z0-9])_[A-Za-z0-9][A-Za-z0-9_]*", re.I)


def _public_business_text(text: str) -> str:
    value = str(text)
    return "" if _INTERNAL_FIELD_RE.search(value) else value


def _public_business_value(value: Any) -> Any:
    if isinstance(value, str):
        return _public_business_text(value)
    if isinstance(value, dict):
        return {
            str(key): _public_business_value(item)
            for key, item in value.items()
            if not is_internal_column(str(key))
        }
    if isinstance(value, list):
        return [
            cleaned for item in value
            if (cleaned := _public_business_value(item)) not in ("", None)
        ]
    if isinstance(value, tuple):
        return tuple(
            cleaned for item in value
            if (cleaned := _public_business_value(item)) not in ("", None)
        )
    return value


def _cell_is_public(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        if not hasattr(missing, "__len__") and bool(missing):
            return True
    except Exception:
        pass
    return not bool(_INTERNAL_FIELD_RE.search(str(value)))


def _public_business_frame(frame: pd.DataFrame) -> pd.DataFrame:
    visible_columns = [column for column in frame.columns if not is_internal_column(str(column))]
    public = frame.loc[:, visible_columns].copy()
    for column in public.columns:
        if "column" in str(column).casefold():
            visible_rows = [_cell_is_public(value) for value in public[column].tolist()]
            public = public.loc[visible_rows]
    for column in public.columns:
        public[column] = public[column].map(_public_business_value)
    return public


def _clean_insight_title(text: str, limit: int = 90) -> str:
    """Short, human title: internal column names removed, cut at a word boundary (never mid-word)."""
    cleaned = _public_business_text(text).strip()
    first = re.split(r"(?<=[.!?;])\s", cleaned, maxsplit=1)[0].strip()
    first = first if 12 <= len(first) <= limit * 2 else cleaned
    if len(first) > limit and " (" in first:  # drop a trailing parenthetical before resorting to an ellipsis
        first = first.split(" (", 1)[0].rstrip(" ,;:")
    if len(first) <= limit:
        return first.rstrip(" ;,:-")
    cut = first[:limit].rsplit(" ", 1)[0].rstrip(" ;,:-(")
    return cut + "\u2026"


def _build_strategic_from_analysis(analysis: Analysis) -> list[dict[str, Any]]:
    """Convert engine insights to strategic insights format for reports."""
    strategic = []
    for i, insight in enumerate(analysis.insights[:5]):
        strategic.append({
            "executive_headline": insight.get("title", f"Insight {i+1}"),
            "observation": insight.get("finding", ""),
            "financial_impact": "Quantified in analysis; no incremental assumption made.",
            "actionable_recommendation": insight.get("so_what", "Review with business stakeholders."),
            "statistical_proof": insight.get("evidence", "Deterministic analysis"),
            "data_caveats": [insight.get("category", "")]
        })
    return strategic


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _analysis_frame_profile(frame: pd.DataFrame, table_name: str, source_rows: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build truthful fallback governance metadata for standalone package calls.

    This describes the exact analysis frame. It deliberately does not infer cleaning
    actions or represent sample statistics as full-population statistics.
    """
    row_count = int(len(frame))
    null_counts: dict[str, int] = {}
    column_profiles: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        null_count = int(series.isna().sum())
        null_counts[str(name)] = null_count
        non_null = series.dropna()
        distinct = int(non_null.nunique(dropna=True))
        if pd.api.types.is_datetime64_any_dtype(series):
            profile_type = "TIMESTAMP"
            minimum = non_null.min().isoformat() if not non_null.empty else None
            maximum = non_null.max().isoformat() if not non_null.empty else None
            mean = median = None
        elif pd.api.types.is_numeric_dtype(series):
            profile_type = "DOUBLE" if pd.api.types.is_float_dtype(series) else "BIGINT"
            numeric = pd.to_numeric(non_null, errors="coerce")
            minimum = float(numeric.min()) if numeric.notna().any() else None
            maximum = float(numeric.max()) if numeric.notna().any() else None
            mean = float(numeric.mean()) if numeric.notna().any() else None
            median = float(numeric.median()) if numeric.notna().any() else None
        else:
            profile_type = "VARCHAR"
            minimum = maximum = mean = median = None
        column_profiles.append({
            "name": str(name), "type": profile_type, "rows": row_count,
            "null_count": null_count,
            "null_percent": (null_count / row_count * 100) if row_count else 0.0,
            "distinct_count": distinct, "min": minimum, "max": maximum,
            "mean": mean, "median": median,
        })
    scope = "analysis_frame; upstream cleaning provenance unavailable"
    profile = {
        "rows": row_count, "source_rows_available": int(source_rows),
        "profile_scope": scope, "columns": column_profiles,
    }
    quality = {
        "raw_rows": row_count, "cleaned_rows": row_count,
        "source_rows_available": int(source_rows), "profile_scope": scope,
        "provenance_unavailable": True,
        "data_columns": [str(name) for name in frame.columns],
        "before_null_counts": null_counts, "after_null_counts": null_counts,
    }
    return profile, quality


def _raw_source_status_counts(
    run_dir: Path,
    status_column: str,
    order_key_column: str | None = None,
) -> dict[str, int] | None:
    """Count lifecycle outcomes from the best matching original source table."""
    raw_root = run_dir / "raw"
    if not raw_root.is_dir():
        return None

    import duckdb

    def normalize(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).casefold())

    wanted_status = normalize(status_column)
    wanted_key = normalize(order_key_column or "")
    candidates: list[tuple[int, int, str, dict[str, int]]] = []
    spill_base = run_dir / ".duckdb_tmp"
    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as connection:
        for path in sorted(raw_root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in {".csv", ".parquet"}:
                continue
            reader = (
                f"read_parquet({ql(str(path))})" if path.suffix.casefold() == ".parquet"
                else f"read_csv_auto({ql(str(path))}, header=true, sample_size=20480)"
            )
            try:
                schema = connection.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()
            except duckdb.Error as exc:
                log.debug("Skipping unreadable raw status source %s (%s)", path.name, type(exc).__name__)
                continue
            names = [str(item[0]) for item in schema]
            source_status = next((name for name in names if normalize(name) == wanted_status), None)
            if source_status is None:
                continue
            source_key = next((name for name in names if wanted_key and normalize(name) == wanted_key), None)
            try:
                total, cancelled = connection.execute(
                    f"SELECT COUNT(*), COUNT(*) FILTER (WHERE LOWER(TRIM(CAST({qi(source_status)} AS VARCHAR))) "
                    f"IN ('canceled','cancelled','unavailable')) FROM {reader}"
                ).fetchone()
            except duckdb.Error as exc:
                log.debug("Could not count raw status source %s (%s)", path.name, type(exc).__name__)
                continue
            row_count = int(total or 0)
            result = {"total": row_count, "cancelled_or_unavailable": int(cancelled or 0)}
            candidates.append((int(source_key is not None), row_count, path.as_posix().casefold(), result))
    try:
        spill_base.rmdir()
    except OSError:
        pass

    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1], item[2]))[3]


def _build_audit_context(
    run_dir: Path,
    frame: pd.DataFrame,
    quality: dict[str, Any],
    fact_table: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve Phase 1/2 audit artifacts without guessing a monetary field."""
    profile_doc = _read_json(run_dir / "profile.json")
    semantic_doc = _read_json(run_dir / "semantic_profile.json")
    metric_doc = _read_json(run_dir / "metric_verification.json")
    biz_defs_doc = _read_json(run_dir / "business_definitions.json")
    qreport_doc = _read_json(run_dir / "quality_report.json")

    source_profile = semantic_doc if semantic_doc.get("columns") else {}
    semantic_profiles = profile_doc.get("semantic_profiles") or {}
    if not source_profile and isinstance(semantic_profiles, dict):
        source_profile = semantic_profiles.get(fact_table) or next(iter(semantic_profiles.values()), {})
    # Profile the analysis grain itself to ensure a derived column added by a
    # validated join/formula is visible to downstream selectors.
    semantic = profile_dataset(frame, business_definitions=biz_defs_doc or None).to_dict()
    if source_profile:
        semantic["domain"] = source_profile.get("domain", semantic.get("domain", "unknown"))
        semantic["domain_confidence"] = source_profile.get("domain_confidence", semantic.get("domain_confidence", 0.0))
        semantic["domain_scores"] = source_profile.get("domain_scores", semantic.get("domain_scores", {}))
        semantic["entity_ids"] = list(dict.fromkeys([*source_profile.get("entity_ids", []), *semantic.get("entity_ids", [])]))
        semantic["primary_event_timestamp"] = source_profile.get("primary_event_timestamp") or semantic.get("primary_event_timestamp")

    table_audits = metric_doc.get("tables") or {}
    dataset_reconciliation = metric_doc.get("dataset_reconciliation") or {}
    domain_metric_audit = metric_doc.get("domain_metric_audit") or {}
    table_audit = table_audits.get(fact_table, {}) if isinstance(table_audits, dict) else {}
    if not table_audit and isinstance(table_audits, dict):
        table_audit = next((item for item in table_audits.values() if isinstance(item, dict) and (item.get("definition") or item.get("verification"))), {})
    definition = table_audit.get("definition") or (quality.get(fact_table) or {}).get("metric_definition") or {}

    verification = metric_doc.get("master_metric") or table_audit.get("verification") or (quality.get(fact_table) or {}).get("metric_verification") or {}
    if domain_metric_audit:
        definition = domain_metric_audit
        verification = domain_metric_audit.get("verification") or verification
    # The single-file pipeline stores a mapping from metric name to result.
    if not verification and metric_doc and not ("tables" in metric_doc or "master_metric" in metric_doc):
        preferred = semantic.get("primary_metric")
        verification = metric_doc.get(preferred, {}) if preferred else {}
        if not verification and len(metric_doc) == 1:
            verification = next(iter(metric_doc.values()))
    if isinstance(verification, dict) and "verification" in verification and "reportable" not in verification:
        verification = verification.get("verification") or {}

    metric_name = verification.get("metric_name") or definition.get("metric_name") or semantic.get("primary_metric")
    if metric_name and metric_name not in frame.columns:
        from src.analytics_guardrails import normalized_name as _norm_name
        norm_lookup = {_norm_name(col): str(col) for col in frame.columns}
        resolved = norm_lookup.get(_norm_name(str(metric_name)))
        metric_name = resolved or semantic.get("primary_metric")
    if metric_name:
        semantic["primary_metric"] = metric_name
        if isinstance(verification, dict) and verification.get("metric_name"):
            verification = {**verification, "metric_name": metric_name}

    hard_blocks = [item for item in verification.get("findings", []) if isinstance(item, dict) and item.get("kind") == "hard_block"]
    soft_caveats = [item for item in verification.get("findings", []) if isinstance(item, dict) and item.get("kind") == "soft_caveat"]
    metric_reportable = bool(verification.get("reportable", definition.get("status") != "blocked"))
    if definition.get("status") == "blocked" and not hard_blocks:
        hard_blocks.append({"code": "derived_metric_blocked", "kind": "hard_block", "message": str(definition.get("reason") or "The derived metric failed its verification checks.")})
        metric_reportable = False
    for caveat in definition.get("modifier_caveats", []) or []:
        soft_caveats.append({"code": "unadjusted_modifiers", "kind": "soft_caveat", "message": str(caveat)})
    for caveat in definition.get("soft_caveats", []) or []:
        soft_caveats.append({"code": "domain_metric_caveat", "kind": "soft_caveat", "message": str(caveat)})
    if definition.get("hard_block_reason") and not hard_blocks:
        hard_blocks.append({"code": "domain_metric_blocked", "kind": "hard_block", "message": str(definition["hard_block_reason"])})

    tables: dict[str, Any] = {}
    total_ingested = 0
    total_quarantined = 0
    quarantined_by_reason: dict[str, int] = {}
    for name, item in quality.items():
        if not isinstance(item, dict):
            continue
        raw = int(item.get("raw_rows", 0) or 0)
        clean = int(item.get("cleaned_rows", raw) or 0)
        quarantined = int(item.get("business_rule_quarantined", 0) or 0)
        total_ingested += raw
        total_quarantined += quarantined
        rules = item.get("business_rule_quarantine_rules") or []
        for rule in rules:
            reason = str(rule.get("rule") or rule.get("reason") or "business rule")
            rows = int(rule.get("rows", 0) or 0)
            if rows:
                quarantined_by_reason[reason] = quarantined_by_reason.get(reason, 0) + rows
        if quarantined and not rules:
            quarantined_by_reason["business-rule exclusions"] = quarantined_by_reason.get("business-rule exclusions", 0) + quarantined
        dup = int(item.get("duplicate_rows_removed", 0) or 0)
        emp = int(item.get("empty_rows_removed", 0) or 0)
        spr = int(item.get("sparse_rows_removed", 0) or 0)
        pre_quarantine = max(0, raw - dup - emp - spr)
        eligible = max(0, clean - quarantined) if (quarantined and clean >= pre_quarantine) else clean
        tables[str(name)] = {
            "raw_rows": raw,
            "cleaned_rows": clean,
            "eligible_rows": eligible,
            "quarantined_rows": quarantined,
            "duplicate_rows_removed": dup,
            "empty_rows_removed": emp,
            "sparse_rows_removed": spr,
        }
    if not total_ingested:
        total_ingested = int(len(frame))
    row_reconciliation = dataset_reconciliation.get("row_counts") or {}
    full_eligible_rows = int(getattr(frame, "attrs", {}).get(
        "eligible_row_count", row_reconciliation.get("eligible_rows", getattr(frame, "attrs", {}).get("source_row_count", len(frame)))
    ) or 0)
    eligibility = {
        "total_ingested_rows": total_ingested,
        "eligible_rows_analyzed": full_eligible_rows,
        "analysis_rows_loaded": int(len(frame)),
        "quarantined_rows": total_quarantined,
        "quarantined_by_reason": quarantined_by_reason,
        "tables": tables,
    }
    domain_eligibility = metric_doc.get("domain_eligibility") or {}
    if domain_eligibility:
        eligibility["domain_row_grain"] = domain_eligibility.get("row_grain")
        eligibility["domain_eligible_rows"] = int(domain_eligibility.get("eligible_orders_analyzed", 0) or 0)
        eligibility["domain_cancelled_rows"] = int(domain_eligibility.get("cancelled_or_unavailable_orders", 0) or 0)
        eligibility["domain_quarantined_rows"] = int(domain_eligibility.get("business_rule_quarantined_source_rows", 0) or 0)
        eligibility["domain_quarantined_by_reason"] = domain_eligibility.get("quarantined_by_reason") or {}
    order_grain_suppressions = [
        {"table": str(name), **item["order_grain_suppression"]}
        for name, item in quality.items()
        if isinstance(item, dict) and isinstance(item.get("order_grain_suppression"), dict)
    ]
    audit = {
        "semantic_profile": semantic,
        "metric_definition": definition,
        "metric_verification": verification,
        "metric_name": metric_name,
        "metric_reportable": metric_reportable,
        "has_verified_metric": bool(isinstance(verification, dict) and "reportable" in verification),
        "hard_blocks": hard_blocks,
        "soft_caveats": soft_caveats,
        "eligibility": eligibility,
        "dataset_reconciliation": dataset_reconciliation,
        "order_grain_suppressions": order_grain_suppressions,
        "blocked_joins": metric_doc.get("blocked_joins") or [],
        "business_definitions": biz_defs_doc if isinstance(biz_defs_doc, dict) and biz_defs_doc else None,
        "enterprise_traps": (qreport_doc.get("enterprise_traps") if isinstance(qreport_doc, dict) else None),
    }
    return semantic, audit


def _csv_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralise spreadsheet formula injection in text cells without mangling signed numbers."""
    from src.analytics_guardrails import sanitize_csv_frame

    return sanitize_csv_frame(df)


# Item-key detection must ignore separators: "stock_code", "Stock Code" and "StockCode" are the same column. Missing this
# dropped the product Description column, so every product label silently fell back to its own code.
_ITEM_KEY_RE = re.compile(r"(stockcode|itemcode|sku|productcode|itemid|productid|articleid)")


def _load_frame(path: Path, use_sample: bool = True) -> tuple[pd.DataFrame, bool]:
    """Load a bounded analysis frame, prioritizing useful columns within memory limits.

    Browser drill-downs and workbook detail sheets keep their own smaller caps; this
    frame feeds repeat/cohort analysis. Exact population totals remain DuckDB-side;
    this Pandas frame is marked sampled if its rows or columns are bounded.
    """
    del use_sample
    import duckdb

    run_dir = path.parent
    parquet_path = run_dir / (path.stem + ".parquet")
    if not parquet_path.is_file() and (run_dir / "master_analytics.parquet").is_file():
        parquet_path = run_dir / "master_analytics.parquet"
    source_sql = (
        f"read_parquet({ql(str(parquet_path))})" if parquet_path.is_file()
        else f"read_csv_auto({ql(str(path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
    )
    spill_base = run_dir / ".duckdb_tmp"
    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as conn:
        conn.execute(f"CREATE VIEW _analysis_source AS SELECT * FROM {source_sql}")
        source_rows = int(conn.execute("SELECT COUNT(*) FROM _analysis_source").fetchone()[0])
        described = conn.execute("DESCRIBE SELECT * FROM _analysis_source").fetchall()
        column_names = [str(column[0]) for column in described]
        has_stock_code = any(_ITEM_KEY_RE.search(re.sub(r"[^a-z0-9]", "", name.casefold())) for name in column_names)
        analysis_columns = [
            name for name, metadata in zip(column_names, described)
            if classify_column_role(name, dtype=str(metadata[1])) != "free_text"
            or (has_stock_code and "description" in name.casefold())
        ] or column_names
        row_limit = min(source_rows, MAX_ANALYSIS_ROWS)
        sample_rows = min(max(row_limit, 1), 2048)
        column_metadata = {str(item[0]): str(item[1]).upper() for item in described}
        text_columns = [
            name for name in analysis_columns
            if any(token in column_metadata[name] for token in ("VARCHAR", "CHAR", "STRING", "TEXT"))
        ]
        sample_stats: dict[str, tuple[int, float]] = {}
        if text_columns:
            sample_projection = ", ".join(qi(name) for name in analysis_columns)
            stat_expressions = []
            for name in text_columns:
                ref = qi(name)
                stat_expressions.extend((
                    f"COUNT(DISTINCT CAST({ref} AS VARCHAR))",
                    f"COALESCE(AVG(LENGTH(CAST({ref} AS VARCHAR))), 0)",
                ))
            stats = conn.execute(
                f"SELECT {', '.join(stat_expressions)} FROM "
                f"(SELECT {sample_projection} FROM _analysis_source LIMIT {sample_rows}) AS _frame_sample"
            ).fetchone() or ()
            for index, name in enumerate(text_columns):
                sample_stats[name] = (int(stats[index * 2] or 0), float(stats[index * 2 + 1] or 0.0))

        column_order: dict[str, tuple[int, int]] = {}
        bytes_per_row: dict[str, int] = {}
        date_name_tokens = {"date", "datetime", "timestamp", "time", "epoch", "unix", "ts", "dob", "birth", "birthday"}
        for original_index, name in enumerate(analysis_columns):
            dtype = column_metadata[name]
            normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
            separated_name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()
            words = set(re.findall(r"[a-z0-9]+", separated_name))
            has_datetime_name = bool(words & date_name_tokens) or normalized in {"created", "updated"} or (
                bool(words & {"created", "updated"}) and bool(words & {"at", "on"})
            )
            has_temporal_type = any(token in dtype for token in ("DATE", "TIME", "TIMESTAMP"))
            is_datetime = has_temporal_type or has_datetime_name
            is_numeric = any(token in dtype for token in (
                "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT",
                "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL", "BOOLEAN",
            ))
            role = classify_column_role(name, dtype=dtype)
            is_essential_key_or_status = (
                normalized in {"orderid", "customerid", "customeruniqueid", "orderstatus", "orderstate", "status", "currency", "currencycode", "transactioncurrency"}
                or bool(re.search(r"^(?:order|customer|client|account|subscriber|entity|transaction|invoice).*(?:id|key)$", normalized))
            )
            if is_datetime:
                priority = 0
                if has_temporal_type:
                    bytes_per_row[name] = 8
                elif name in sample_stats:
                    bytes_per_row[name] = max(64, int(48 + sample_stats[name][1] * 4))
                else:
                    bytes_per_row[name] = 128
            elif is_numeric and role != "identifier":
                priority = 1
                bytes_per_row[name] = 8
            elif is_essential_key_or_status:
                priority = 2
                bytes_per_row[name] = 8 if is_numeric else (max(64, int(48 + sample_stats[name][1] * 4)) if name in sample_stats else 64)
            elif name in sample_stats:
                distinct, average_length = sample_stats[name]
                low_cardinality = distinct <= min(100, max(1, sample_rows // 2))
                priority = 3 if low_cardinality else 5
                bytes_per_row[name] = max(64, int(48 + average_length * 4))
            elif role == "identifier":
                priority = 4
                bytes_per_row[name] = 8 if is_numeric else 64
            else:
                priority = 5
                bytes_per_row[name] = 128
            column_order[name] = (priority, original_index)

        ordered_columns = sorted(analysis_columns, key=lambda name: column_order[name])
        estimated_rows = max(row_limit, 1)
        byte_budget = _effective_analysis_byte_budget()
        cell_budget = max(int(MAX_ANALYSIS_CELLS), 1)
        selected_columns: list[str] = []
        estimated_bytes = 0
        estimated_cells = 0
        for name in ordered_columns:
            column_bytes = estimated_rows * bytes_per_row[name]
            column_cells = estimated_rows
            if selected_columns and (
                estimated_bytes + column_bytes > byte_budget
                or estimated_cells + column_cells > cell_budget
            ):
                continue
            if not selected_columns and column_bytes > byte_budget:
                row_limit = max(1, min(row_limit, byte_budget // bytes_per_row[name]))
                estimated_rows = max(row_limit, 1)
                column_bytes = estimated_rows * bytes_per_row[name]
                column_cells = estimated_rows
            selected_columns.append(name)
            estimated_bytes += column_bytes
            estimated_cells += column_cells

        if not selected_columns:
            # The first source column remains available even under unusually small
            # configured budgets; row limiting above keeps its estimated frame bounded.
            name = ordered_columns[0]
            row_limit = max(1, min(row_limit, byte_budget // bytes_per_row[name]))
            selected_columns = [name]

        projection = ", ".join(qi(column) for column in selected_columns)
        sample_clause = (
            f" USING SAMPLE RESERVOIR ({row_limit} ROWS) REPEATABLE (42)"
            if source_rows > row_limit
            else f" LIMIT {row_limit + 1}"
        )
        df = conn.execute(f"SELECT {projection} FROM _analysis_source{sample_clause}").fetchdf()
    try:
        spill_base.rmdir()
    except OSError:
        pass
    row_sampled = source_rows > row_limit
    columns_limited = len(selected_columns) < len(analysis_columns)
    sampled = row_sampled or columns_limited
    if row_sampled:
        df = df.iloc[:row_limit].copy()
    df.attrs["source_row_count"] = source_rows
    df.attrs["sampled"] = sampled
    df.attrs["columns_limited"] = columns_limited
    return df, sampled


def _drop_analysis_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop diagnostic audit/companion columns without mutating accounting base measures."""
    diagnostics = [
        str(column) for column in frame.columns
        if re.search(r"_(?:raw_audit|analysis|missing_flag|outlier_flag)(?:_\d+)?$", str(column), re.IGNORECASE)
    ]
    return frame.drop(columns=diagnostics) if diagnostics else frame


def _use_winsorized_analysis_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Use capped analytical companions for statistics while preserving source exports."""
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(column).casefold()): str(column)
        for column in frame.columns
    }
    replacements: dict[str, str] = {}
    for column in frame.columns:
        companion = str(column)
        key = re.sub(r"[^a-z0-9]", "", companion.casefold())
        if key.endswith("analysis") and key[:-8] in normalized:
            base = normalized[key[:-8]]
            if base != companion:
                replacements[base] = companion
    for base, companion in replacements.items():
        frame[base] = pd.to_numeric(frame[companion], errors="coerce")
    diagnostics = [
        str(column) for column in frame.columns
        if re.search(r"_(?:raw_audit|analysis)(?:_\d+)?$", str(column), re.IGNORECASE)
    ]
    return frame.drop(columns=diagnostics) if diagnostics else frame


def _product_revenue_from_duckdb(
    source_path: Path,
    frame: pd.DataFrame,
    fields: Any,
    *,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return bounded product totals from DuckDB instead of grouping the source in Pandas."""
    from .engine import _semantic_name_tokens
    import duckdb

    columns = list(frame.columns)
    item_terms = {"product", "item", "sku", "article", "service", "offering", "asset", "stock", "inventory", "catalog", "catalogue"}
    name_terms = {"name", "label", "title", "description", "display"}
    id_candidates = []
    for column in columns:
        tokens = _semantic_name_tokens(column)
        normalized = re.sub(r"[^a-z0-9]", "", str(column).casefold())
        role = classify_column_role(str(column), frame[column].dropna().head(50).tolist(), str(frame[column].dtype))
        explicit_product_key = normalized in {"productid", "sku", "itemid", "stockcode", "itemcode", "productcode"}
        likely_product_id = bool(tokens.intersection(item_terms)) and (
            role == "identifier" or bool(tokens.intersection({"id", "key"}))
        )
        if role in {"identifier", "categorical"} and (explicit_product_key or likely_product_id):
            id_candidates.append(column)
    stock_col = id_candidates[0] if id_candidates else None
    description_candidates = []
    for column in columns:
        if column == stock_col:
            continue
        tokens = _semantic_name_tokens(column)
        role = classify_column_role(str(column), frame[column].dropna().head(50).tolist(), str(frame[column].dtype))
        if role in {"free_text", "categorical", "identifier", "business_lever"} and tokens.intersection(name_terms):
            description_candidates.append(column)
    description_col = description_candidates[0] if description_candidates else None
    group_col = stock_col or description_col
    output_columns = ["StockCode", "Description", "Total Revenue", "Units Sold", "Order Count", "Revenue Share %", "Cumulative Pareto %"]
    if group_col is None:
        return pd.DataFrame(columns=output_columns)

    metric_col = getattr(fields, "metric", None)
    if metric_col not in columns:
        metric_col = next((column for column in columns if re.sub(r"[^a-z0-9]", "", str(column).casefold()) in {"revenue", "totalamount", "linetotal", "sales", "gmv", "price"}), None)
    quantity_col = next((column for column in columns if any(token in re.sub(r"[^a-z0-9]", "", str(column).casefold()) for token in ("quantity", "qty", "units"))), None)
    order_col = getattr(fields, "order", None)
    if order_col not in columns:
        order_col = next((column for column in columns if any(token in re.sub(r"[^a-z0-9]", "", str(column).casefold()) for token in ("invoice", "orderid", "ordernumber", "order"))), None)

    parquet_path = source_path.parent / f"{source_path.stem}.parquet"
    if source_path.suffix.casefold() == ".parquet":
        parquet_path = source_path
    source_sql = (
        f"read_parquet({ql(str(parquet_path))})" if parquet_path.is_file()
        else f"read_csv_auto({ql(str(source_path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
    )
    group_q = '"' + str(group_col).replace('"', '""') + '"'
    metric_q = '"' + str(metric_col).replace('"', '""') + '"' if metric_col else None
    desc_q = '"' + str(description_col).replace('"', '""') + '"' if description_col else None
    stock_q = '"' + str(stock_col).replace('"', '""') + '"' if stock_col else None
    quantity_q = '"' + str(quantity_col).replace('"', '""') + '"' if quantity_col else None
    order_q = '"' + str(order_col).replace('"', '""') + '"' if order_col else None
    metric_is_numeric = bool(metric_col and pd.api.types.is_numeric_dtype(frame[metric_col].dtype))
    quantity_is_numeric = bool(quantity_col and pd.api.types.is_numeric_dtype(frame[quantity_col].dtype))
    value_expr = (
        f"COALESCE(CAST({metric_q} AS DOUBLE), 0.0)" if metric_q and metric_is_numeric
        else f"COALESCE(TRY_CAST({metric_q} AS DOUBLE), 0.0)" if metric_q else "1.0"
    )
    quantity_expr = (
        f"COALESCE(CAST({quantity_q} AS DOUBLE), 0.0)" if quantity_q and quantity_is_numeric
        else f"COALESCE(TRY_CAST({quantity_q} AS DOUBLE), 0.0)" if quantity_q else "1.0"
    )
    revenue_class_q = '"__agent_revenue_class"' if "__agent_revenue_class" in columns else None
    charge_terms = r"\b(?:postage|shipping|freight|fee|fees|charge|charges|commission|adjustment|adjustments|discount|manual|sample|samples|carriage)\b"
    filters = []
    if revenue_class_q:
        filters.append(f"COALESCE(CAST({revenue_class_q} AS VARCHAR), '') <> 'non_merchandise_charge'")
    if desc_q:
        filters.append(f"NOT regexp_matches(COALESCE(CAST({desc_q} AS VARCHAR), ''), {ql(charge_terms)}, 'i')")
    filter_sql = " AND ".join(filters) if filters else "TRUE"
    order_select = f"CAST({order_q} AS VARCHAR) AS order_marker" if order_q else "NULL AS order_marker"
    unit_expr = f"SUM({quantity_expr})" if quantity_q else "COUNT(*)"
    desc_select = f", TRIM(CAST({desc_q} AS VARCHAR)) AS label_value" if desc_q else ""
    label_cte = ""
    label_join = ""
    label_expression = "CAST(product_key AS VARCHAR)"
    if stock_q and desc_q:
        label_cte = f""",
        label_counts AS (
            SELECT product_key, label_value,
                   COUNT(*) AS label_rows,
                   ROW_NUMBER() OVER (PARTITION BY product_key ORDER BY COUNT(*) DESC, label_value) AS label_rank
            FROM source WHERE label_value IS NOT NULL AND label_value <> '' GROUP BY product_key, label_value
        )"""
        label_join = " LEFT JOIN label_counts labels ON labels.product_key = top_products.product_key AND labels.label_rank = 1"
        label_expression = "COALESCE(labels.label_value, CAST(top_products.product_key AS VARCHAR))"

    spill_base = source_path.parent / ".duckdb_tmp"
    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as connection:
        description_filter = " AND " + (f"{desc_q} IS NOT NULL" if desc_q else "TRUE")
        excluded_filter = []
        if revenue_class_q:
            excluded_filter.append(f"CAST({revenue_class_q} AS VARCHAR) = 'non_merchandise_charge'")
        if desc_q:
            excluded_filter.append(f"regexp_matches(COALESCE(CAST({desc_q} AS VARCHAR), ''), {ql(charge_terms)}, 'i')")
        excluded_sql = " OR ".join(excluded_filter) if excluded_filter else "FALSE"
        exclusion_count, exclusion_total = connection.execute(
            f"SELECT COUNT(*) FILTER (WHERE {excluded_sql}), SUM({value_expr}) FILTER (WHERE {excluded_sql}) FROM {source_sql}"
        ).fetchone()
        product_query = f"""
            WITH source AS (
                SELECT CAST({group_q} AS VARCHAR) AS product_key{desc_select},
                       {value_expr} AS revenue_value, {quantity_expr} AS quantity_value,
                       {order_select}
                FROM {source_sql}
                WHERE {filter_sql}
            ), grouped AS (
                SELECT product_key, ROUND(SUM(revenue_value), 2) AS total_revenue,
                       AVG(revenue_value) AS measure_average, SUM(quantity_value) AS units_sold,
                       {f'COUNT(DISTINCT order_marker)' if order_q else 'COUNT(*)'} AS order_count
                FROM source GROUP BY product_key
            ), ranked AS (
                SELECT *, SUM(total_revenue) OVER () AS merchandise_total,
                       SUM(total_revenue) OVER (ORDER BY total_revenue DESC, product_key ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_total,
                       ROW_NUMBER() OVER (ORDER BY total_revenue DESC, product_key) AS revenue_rank,
                       COUNT(*) OVER () AS total_skus
                FROM grouped
            ), top_products AS (
                SELECT * FROM ranked WHERE revenue_rank <= {int(top_n)}
            ){label_cte}
            SELECT top_products.product_key, {label_expression} AS description,
                   top_products.total_revenue, top_products.measure_average, top_products.units_sold,
                   top_products.order_count,
                   CASE WHEN top_products.merchandise_total > 0 THEN top_products.total_revenue / top_products.merchandise_total * 100 ELSE 0 END AS revenue_share_pct,
                   CASE WHEN top_products.merchandise_total > 0 THEN top_products.cumulative_total / top_products.merchandise_total * 100 ELSE 0 END AS cumulative_pareto_pct,
                   top_products.merchandise_total, top_products.total_skus
            FROM top_products{label_join}
            ORDER BY top_products.total_revenue DESC, top_products.product_key
        """
        product_rows = connection.execute(product_query).fetchdf()
        full_stats = connection.execute(
            f"WITH source AS (SELECT CAST({group_q} AS VARCHAR) product_key, {value_expr} revenue_value FROM {source_sql} WHERE {filter_sql}), "
            "grouped AS (SELECT product_key, ROUND(SUM(revenue_value),2) total_revenue FROM source GROUP BY product_key), "
            "ranked AS (SELECT total_revenue, SUM(total_revenue) OVER () merchandise_total, "
            "SUM(total_revenue) OVER (ORDER BY total_revenue DESC, product_key ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) cumulative_total, "
            "ROW_NUMBER() OVER (ORDER BY total_revenue DESC, product_key) row_number FROM grouped) "
            "SELECT COUNT(*), COALESCE(SUM(total_revenue),0), MIN(row_number) FILTER "
            "(WHERE merchandise_total > 0 AND cumulative_total / merchandise_total * 100 >= 80) FROM ranked"
        ).fetchone()
    try:
        spill_base.rmdir()
    except OSError:
        pass

    if product_rows.empty:
        return pd.DataFrame(columns=output_columns)
    products = pd.DataFrame({
        "StockCode": product_rows["product_key"].astype("string") if stock_col else product_rows["description"].astype("string"),
        "Description": product_rows["description"].fillna(product_rows["product_key"]).astype(str),
        "Total Revenue": pd.to_numeric(product_rows["total_revenue"], errors="coerce").fillna(0.0).round(2),
        "Units Sold": pd.to_numeric(product_rows["units_sold"], errors="coerce").fillna(0.0),
        "Order Count": pd.to_numeric(product_rows["order_count"], errors="coerce").fillna(0).astype("int64"),
        "Revenue Share %": pd.to_numeric(product_rows["revenue_share_pct"], errors="coerce").fillna(0.0).round(2),
        "Cumulative Pareto %": pd.to_numeric(product_rows["cumulative_pareto_pct"], errors="coerce").fillna(0.0).round(2),
        "Measure Average": pd.to_numeric(product_rows["measure_average"], errors="coerce"),
    })
    products["measure_total"] = products["Total Revenue"]
    products["measure_average"] = products["Measure Average"]
    products["records"] = products["Order Count"]
    products["segment"] = products["StockCode"]
    products["dataset_dimension"] = "product"
    products["metric"] = "Total Revenue"
    products.attrs["non_merchandise_excluded_total"] = round(float(exclusion_total or 0.0), 2)
    products.attrs["non_merchandise_excluded_count"] = int(exclusion_count or 0)
    products.attrs["entity_label_lookups"] = (
        {str(stock_col): {str(row["StockCode"]): str(row["Description"]) for row in products[["StockCode", "Description"]].to_dict("records")}}
        if stock_col else {}
    )
    products.attrs["skus_for_80pct"] = int(full_stats[2] or full_stats[0] or 0)
    products.attrs["total_skus"] = int(full_stats[0] or 0)
    products.attrs["merchandise_revenue_total"] = round(float(full_stats[1] or 0.0), 2)
    return products


def _quality_recommendations(ctx: PackageContext) -> None:
    """Add governance actions that come from the data-quality results (they rank with the business ones)."""
    recs = ctx.analysis.recommendations
    iss = ctx.issues
    if iss is not None and not iss.empty:
        high = iss[iss["severity"] == "High"]
        src = iss[iss["status"].astype(str).str.contains("source fix open|Open", case=False, regex=True)]
        if len(high) or len(src) >= 3:
            cats = ", ".join(sorted(set((high if len(high) else src)["category"]))[:4])
            start = f"starting with the {len(high)} high-severity item(s) ({cats})" if len(high) else f"{len(src)} item(s) still need a source-system fix (mainly {cats})"
            recs.append({"title": "Fix the highest-severity data issues at source" if len(high) else "Fix recurring data defects at source",
                         "action": f"Work through data_issues_register.csv with the data owners, {start}; add validation at capture so the same defects do not recur.",
                         "rationale": f"{len(iss)} issues recorded ({len(high)} high); cleaning mitigates them in this copy but not in the source system.",
                         "impact": "High" if len(high) else "Medium", "effort": "Medium", "owner": "Data engineering / data owners",
                         "kpi_to_track": "Data-quality score; open high-severity issues", "evidence": "Issues_Register", "impact_score": 1.0})
    rank = {"High": 3, "Medium": 2, "Low": 1}
    recs.sort(key=lambda r: (-(rank[r["impact"]] * 2 - rank[r["effort"]]), -float(r.get("impact_score", 0.0)), r["title"]))
    for i, r in enumerate(recs, 1):
        r.pop("impact_score", None)
        r["id"], r["priority"], r["quadrant"] = f"REC-{i:02d}", i, f"{r['impact']} Impact / {r['effort']} Effort"
    o = ctx.overall_dq
    if o.get("after") is not None:
        ctx.analysis.insights.append({
            "id": f"INS-{len(ctx.analysis.insights) + 1:02d}", "category": "Quality", "priority": 64, "confidence": "High",
            "title": f"Data quality score {o['after']:.1f}/100 ({o['rag']}) after cleaning",
            "finding": f"Criticality- and severity-weighted data-quality score moved from {o['before']:.1f} ({o.get('rag_before', rag(o['before']))}) to {o['after']:.1f} ({o['rag']}); {0 if iss.empty else int((iss['severity'] == 'High').sum())} high-severity issue(s) remain in the register.",
            "so_what": "Safe to analyse, but issues that need a source-system fix are listed with owners.", "evidence": "DQ_Scorecard"})


def _advanced_metrics_frame(analysis: Analysis, legacy: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return auditable descriptive, growth, Pareto, RFM, cohort, and anomaly rows."""
    columns = ["analysis_type", "metric", "period", "dimension", "segment", "statistic", "value", "unit", "n", "detail",
               "mean", "median", "q1", "q3", "iqr", "min", "max"]
    rows: list[dict[str, Any]] = []

    def add(kind: str, metric: str, *, value: Any = None, statistic: str = "", period: Any = None,
            dimension: Any = None, segment: Any = None, unit: str = "", n: Any = None, detail: str = "") -> None:
        rows.append({"analysis_type": kind, "metric": metric, "period": period, "dimension": dimension,
                     "segment": segment, "statistic": statistic, "value": value, "unit": unit, "n": n, "detail": detail})

    f = analysis.fields
    dist = analysis.dist
    if f.metric and dist:
        q = dist.get("pct", {})
        q1, q3 = q.get("0.25"), q.get("0.75")
        stats = (("mean", dist.get("mean")), ("median", dist.get("median")), ("q1", q1), ("q3", q3),
                 ("iqr", (q3 - q1) if q1 is not None and q3 is not None else None), ("min", dist.get("min")),
                 ("max", dist.get("max")), ("iqr_outlier_share", dist.get("iqr_outlier_share")))
        for statistic, value in stats:
            add("descriptive", f.metric, value=value, statistic=statistic,
                unit="ratio" if statistic == "iqr_outlier_share" else "measure", n=dist.get("count"),
                detail="Robust descriptive summary of the selected measure.")

    ts = analysis.timeseries
    if ts.get("available"):
        series = ts["series"]
        for period, item in series.iterrows():
            status = str(item.get("period_status", "Complete"))
            add("period_status", f.metric or "records", value=1 if bool(item.get("excluded_from_growth", False)) else 0,
                statistic="cutoff_flag", period=str(period), unit="boolean", n=int(item.get("records", 0) or 0), detail=status)
            for column, statistic in (("mom_pct", "mom_growth"), ("yoy_pct", "yoy_growth")):
                value = item.get(column)
                if pd.notna(value):
                    add("growth", f.metric or "measure", value=float(value), statistic=statistic, period=str(period),
                        unit="ratio", n=int(item.get("records", 0) or 0), detail="Only complete, non-cutoff periods are compared.")
        for anomaly in ts.get("anomalies", []):
            add("anomaly", f.metric or "measure", value=anomaly.get("value"), statistic="robust_z_anomaly",
                period=anomaly.get("period"), unit="measure", detail=f"{anomaly.get('direction', 'deviation')}; robust_z={anomaly.get('robust_z')}")

    for segment_analysis in analysis.segments:
        dimension = segment_analysis.get("dim")
        full = segment_analysis.get("full")
        if full is None or full.empty:
            continue
        for segment, item in full.iterrows():
            add("pareto", f.metric or "records", value=item.get("share"), statistic="contribution_share",
                dimension=dimension, segment=str(segment), unit="ratio", n=int(item.get("records", item.get("rows", 0)) or 0),
                detail=f"cumulative_share={item.get('cum_share')}; value={item.get('value')}")

    customer = analysis.customers
    rfm = customer.get("segments")
    if isinstance(rfm, pd.DataFrame) and not rfm.empty:
        for segment, item in rfm.iterrows():
            for statistic, value, unit in (("customers", item.get("customers"), "count"),
                                           ("revenue", item.get("revenue"), "measure"),
                                           ("revenue_share", item.get("revenue_share"), "ratio")):
                add("rfm", f.metric or "monetary", value=value, statistic=statistic, dimension=f.entity,
                    segment=str(segment), unit=unit, n=int(item.get("customers", 0) or 0),
                    detail="Recency/frequency-based customer segment summary.")
    cohorts = customer.get("cohort_retention")
    if isinstance(cohorts, pd.DataFrame) and not cohorts.empty:
        for cohort, values in cohorts.iterrows():
            for age, value in values.items():
                if pd.notna(value):
                    add("cohort_retention", "customer_retention", value=float(value), statistic="retention_rate",
                        period=str(cohort), dimension=f"month_{age}", segment=str(cohort), unit="ratio",
                        detail="Share of the cohort active in the indexed month after first activity.")

    ht_block = getattr(analysis, "hypothesis_tests", None) or {}
    for ht in (ht_block.get("tests") or []):
        add("hypothesis_test", str(ht.get("metric") or f.metric or "measure"),
            value=ht.get("p_value_adjusted", ht.get("p_value")),
            statistic=str(ht.get("test") or "test"),
            dimension=ht.get("dimension"),
            segment=ht.get("comparison"),
            unit="p_value",
            detail=f"stat={ht.get('statistic')}; effect={ht.get('effect_size_name')}={ht.get('effect_size')}; significant={ht.get('significant')}; {ht.get('interpretation', '')}")

    for kind_label, drv_block in (("feature_importance", getattr(analysis, "feature_importance", None)), ("target_driver", getattr(analysis, "target_drivers", None))):
        if isinstance(drv_block, dict) and drv_block.get("available"):
            val_meta = drv_block.get("validation") or {}
            for item in (drv_block.get("features") or [])[:15]:
                add(kind_label, str(drv_block.get("metric") or f.metric or "target"),
                    value=item.get("importance"),
                    statistic=str(item.get("method") or "permutation_importance"),
                    dimension=item.get("feature"),
                    unit="importance",
                    detail=f"task={drv_block.get('task_type', 'regression')}; validation={val_meta}")

    fc_block = getattr(analysis, "forecast", None) or {}
    if fc_block.get("available") and fc_block.get("forecast"):
        val_fc = fc_block.get("validation") or {}
        for item in fc_block["forecast"]:
            add("forecast", f.metric or "measure",
                value=item.get("value"),
                statistic=str(item.get("method") or fc_block.get("method") or "forecast"),
                period=item.get("period"),
                unit="measure",
                detail=f"ci95=[{item.get('ci_lower')}, {item.get('ci_upper')}]; validation={val_fc}")

    result = pd.DataFrame(rows, columns=columns)
    if legacy is not None and not legacy.empty:
        old = legacy.copy()
        for column in columns:
            if column not in old:
                old[column] = None
        old["analysis_type"] = old["analysis_type"].fillna("domain_descriptive")
        if "mean" in old and "value" in old:
            old["value"] = old["value"].where(old["value"].notna(), old["mean"])
        result = pd.concat([old[columns], result], ignore_index=True)
    if result.empty:
        add("dataset_profile", "rows", value=int(analysis.n_rows), statistic="observed_rows",
            unit="rows", n=int(analysis.n_rows), detail="Observed row count in the cleaned analysis table.")
        result = pd.DataFrame(rows, columns=columns)
    return result


def _write_category_tables(run_dir: Path, ctx: PackageContext) -> list[str]:
    """Preserve domain-specific tables or derive generic aggregations from the loaded data."""
    a, frame = ctx.analysis, ctx.frame
    written: list[str] = []

    # Preserve domain-enriched category product export when it carries translated labels
    # and its documented column contract.
    product_path = run_dir / "product_revenue.csv"
    domain_product_file = False
    if product_path.is_file():
        try:
            existing_columns = set(pd.read_csv(product_path, nrows=0, encoding="utf-8-sig").columns)
            domain_product_file = {
                "product_id", "product_category_name_english", "total_revenue", "units_sold",
                "order_count", "revenue_share_pct", "cumulative_pareto_pct",
            }.issubset(existing_columns)
        except (OSError, pd.errors.ParserError, UnicodeError):
            domain_product_file = False
    if not domain_product_file and hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty:
        prod_path = run_dir / "product_revenue.csv"
        prod_cols = ["StockCode", "Description", "Total Revenue", "Units Sold", "Order Count", "Revenue Share %", "Cumulative Pareto %"]
        prod_data = ctx.product_revenue[[c for c in prod_cols if c in ctx.product_revenue.columns]]
        _csv_safe(prod_data).to_csv(prod_path, index=False, encoding="utf-8")
        written.append("product_revenue.csv")
    if ctx.entity_label_lookups:
        (run_dir / "entity_label_lookups.json").write_text(
            json.dumps(as_jsonable(ctx.entity_label_lookups), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )

    existing_outputs: dict[str, bool] = {}
    for filename in ("category_revenue.csv", "category_performance.csv"):
        path = run_dir / filename
        try:
            existing_outputs[filename] = path.is_file() and path.stat().st_size > 0 and not pd.read_csv(path, nrows=1).empty
        except (OSError, pd.errors.ParserError, UnicodeError):
            existing_outputs[filename] = False

    if all(existing_outputs.values()):
        return list(dict.fromkeys(written + ["category_revenue.csv", "category_performance.csv"]))

    has_product_perf = hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty
    dimension = next((name for name in a.fields.dims if name in frame.columns and name in ctx.safe_columns and not is_high_cardinality(frame[name], str(name))), None)
    metric = a.fields.metric if a.fields.metric in frame.columns else None
    is_geo_dim = bool(dimension and re.search(r"country|nation|state|region|city|geo", str(dimension).lower()))

    if has_product_perf and (is_geo_dim or not dimension or "category" not in str(dimension).lower()):
        # Use product revenue directly; keep minimal columns for clean output
        prod_cols = ["StockCode", "Description", "Total Revenue", "Units Sold", "Order Count", "Revenue Share %", "Cumulative Pareto %"]
        summary = ctx.product_revenue[[c for c in prod_cols if c in ctx.product_revenue.columns]].copy()
        summary["measure_total"] = summary["Total Revenue"]
        summary = summary.sort_values("measure_total", ascending=False, kind="stable").reset_index(drop=True)
    elif dimension:
        group_labels = frame[dimension].astype("string").fillna("(Missing)")
        working = frame.assign(_analysis_segment=group_labels)
        grouped = working.groupby("_analysis_segment", dropna=False, sort=False)
        records = grouped.size().rename("records")
        if metric:
            values = pd.to_numeric(working[metric], errors="coerce")
            aggregated = working.assign(_analysis_value=values).groupby("_analysis_segment", dropna=False, sort=False)["_analysis_value"]
            total = aggregated.sum(min_count=1).fillna(0.0).rename("measure_total")
            average = aggregated.mean().fillna(0.0).rename("measure_average")
            metric_name = metric
        else:
            total = records.astype(float).rename("measure_total")
            average = records.astype(float).rename("measure_average")
            metric_name = "row_count"
        summary = pd.concat([records, total, average], axis=1).reset_index(names="segment")
        denominator = float(summary["measure_total"].sum())
        summary["share"] = summary["measure_total"] / denominator if denominator else 0.0
        summary["dataset_dimension"] = dimension
        summary["metric"] = metric_name
    else:
        row_count = int(a.n_rows)
        if metric:
            values = pd.to_numeric(frame[metric], errors="coerce")
            total_value = float(values.sum()) if a.fields.metric_agg == "sum" else float(values.mean())
            average_value = float(values.mean()) if values.notna().any() else 0.0
            metric_name = metric
        else:
            total_value = average_value = float(row_count)
            metric_name = "row_count"
        summary = pd.DataFrame([{
            "segment": "All records", "records": row_count, "measure_total": total_value,
            "measure_average": average_value, "share": 1.0, "dataset_dimension": "All records", "metric": metric_name,
        }])

    summary = summary.sort_values("measure_total", ascending=False, kind="stable").reset_index(drop=True)
    # Rename internal column names to user-friendly names
    summary = summary.rename(columns={"measure_total": "Total", "measure_average": "Average"})
    for filename in ("category_revenue.csv", "category_performance.csv"):
        if existing_outputs[filename]:
            written.append(filename)
            continue
        _csv_safe(summary).to_csv(run_dir / filename, index=False, encoding="utf-8")
        written.append(filename)
    return written


def _verify_package(run_dir: Path) -> VerificationResult:
    """Verify the required files and their basic format before status is finalized."""
    missing: list[str] = []
    empty: list[str] = []
    invalid: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    for name in MANDATORY_DELIVERABLES:
        # Skip analyst_package_status.json since it's written after this verification
        if name == "analyst_package_status.json":
            continue
        path = run_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        size = os.path.getsize(path)
        file_sizes[name] = size
        if size <= 0:
            empty.append(name)

    if not any(run_dir.glob("chart_segment_*.png")):
        missing.append("chart_segment_*.png")

    try:
        from PIL import Image
    except Exception as exc:
        invalid["png_charts"] = f"Pillow is required to validate generated charts: {type(exc).__name__}: {exc}"
    else:
        for filename in ("category_pareto.png", "product_pareto.png", "chart_correlation.png", "chart_data_quality.png",
                         "chart_distribution.png", "chart_trend.png"):
            path = run_dir / filename
            if path.is_file() and path.stat().st_size:
                try:
                    with Image.open(path) as image:
                        image.verify()
                except Exception as exc:
                    invalid[filename] = f"PNG could not be decoded: {type(exc).__name__}: {exc}"

    for filename in ("advanced_metrics.csv", "category_performance.csv", "category_revenue.csv"):
        path = run_dir / filename
        if path.is_file() and path.stat().st_size:
            try:
                table = pd.read_csv(path)
                if table.empty or table.dropna(how="all").empty:
                    invalid[filename] = "CSV has no populated aggregation rows."
            except Exception as exc:
                invalid[filename] = f"CSV could not be parsed: {type(exc).__name__}: {exc}"
    # Reports only embed up to 4 charts (see report.py build_executive_report)
    max_embedded_charts = min(4, len(list(run_dir.glob("*.png"))))
    docx_path = run_dir / "business_report.docx"
    if docx_path.is_file() and docx_path.stat().st_size:
        try:
            with zipfile.ZipFile(docx_path) as archive:
                embedded_images = sum(name.startswith("word/media/") for name in archive.namelist())
            if embedded_images < max_embedded_charts:
                invalid[docx_path.name] = f"Report embeds {embedded_images} of {max_embedded_charts} expected PNG charts."
        except Exception as exc:
            invalid[docx_path.name] = f"DOCX package could not be inspected: {type(exc).__name__}: {exc}"
    pdf_path = run_dir / "executive_insight_report.pdf"
    if pdf_path.is_file() and pdf_path.stat().st_size:
        try:
            image_objects = pdf_path.read_bytes().count(b"/Subtype /Image")
            if image_objects < max_embedded_charts:
                invalid[pdf_path.name] = f"Report embeds {image_objects} of {max_embedded_charts} expected PNG charts."
        except OSError as exc:
            invalid[pdf_path.name] = f"PDF could not be inspected: {type(exc).__name__}: {exc}"
    notebook_path = run_dir / "analysis_notebook.ipynb"
    if notebook_path.is_file() and notebook_path.stat().st_size:
        try:
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            cells = notebook.get("cells", [])
            if notebook.get("nbformat") != 4 or not cells or not any(
                cell.get("cell_type") == "code" and isinstance(cell.get("execution_count"), int)
                and cell.get("outputs") for cell in cells
            ):
                invalid[notebook_path.name] = "Notebook must be valid nbformat 4 JSON with an executed code cell."
        except Exception as exc:
            invalid[notebook_path.name] = f"Notebook JSON could not be parsed: {type(exc).__name__}: {exc}"
    summary_path = run_dir / "analysis_summary.json"
    if summary_path.is_file() and summary_path.stat().st_size:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(summary, dict) or int(summary.get("rows_analysed", 0)) <= 0:
                invalid[summary_path.name] = "Summary JSON has no positive analysed row count."
        except Exception as exc:
            invalid[summary_path.name] = f"Summary JSON could not be parsed: {type(exc).__name__}: {exc}"
    try:
        sql_path = run_dir / "analysis_queries.sql"
        if sql_path.is_file() and sql_path.stat().st_size:
            with open_duckdb_connection(temp_directory=run_dir / ".duckdb_tmp", preserve_insertion_order=False) as connection:
                parsed = connection.extract_statements(sql_path.read_text(encoding="utf-8"))
                if not parsed:
                    invalid[sql_path.name] = "SQL script contains no executable statements."
    except ImportError:
        invalid["analysis_queries.sql"] = "DuckDB is required to validate the generated analysis SQL."
    except Exception as exc:
        invalid["analysis_queries.sql"] = f"SQL parse failed: {type(exc).__name__}: {exc}"

    return VerificationResult(
        missing=missing,
        empty=empty,
        invalid=invalid,
        file_sizes_bytes=file_sizes
    )


def _write_assumptions(run_dir: Path, ctx: PackageContext) -> Path:
    """Write method caveats together with the canonical metric and bridge policy."""
    totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    lines = ["# Assumptions and limitations", ""]
    lines.append(f"Cleaned analysis table: {len(ctx.frame.columns):,} business columns across {len(ctx.frame):,} cleaned rows.")
    if totals.get("primary_revenue_value") is not None:
        from ..currency import money_text
        label = str(totals.get("primary_revenue_label") or "Primary Metric")
        value = money_text(float(totals["primary_revenue_value"]), ctx.currency, decimals=2)
        lines.extend([
            f"Canonical primary metric: {label} = {value}.",
            "This exact label and amount are the cross-artifact control total used in the reconciliation signoff and executive deliverables.",
        ])
        if totals.get("gross_sales_value") is not None:
            lines.extend([
                f"Gross Merchandise Sales: {money_text(float(totals.get('gross_sales_value') or 0), ctx.currency, decimals=2)}.",
                f"Matched Merchandise Returns: {money_text(float(totals.get('matched_returns_value') or 0), ctx.currency, decimals=2)}.",
                f"Unmatched Merchandise Credits: {money_text(float(totals.get('unmatched_returns_value') or 0), ctx.currency, decimals=2)}.",
                f"{totals.get('non_merchandise_label') or 'Non-Merchandise Fees / Adjustments'} (separate): {money_text(float(totals.get('shipping_fees_manual_adjustments') or 0), ctx.currency, decimals=2)}.",
            ])
    lines.extend(["", *[f"{i}. {item}" for i, item in enumerate(ctx.assumptions, 1)], ""])
    path = run_dir / "assumptions_and_limitations.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_analyst_package(
    run_dir: str | Path,
    *,
    run_id: str,
    input_files: list[str] | None = None,
    quality: dict[str, Any] | None = None,
    profiles: dict[str, Any] | None = None,
    fact_table: str = "",
    analysis_csv: str = "final_analytics_dataset.csv",
    hints: dict[str, Any] | None = None,
    applied_relationships: list[dict[str, Any]] | None = None,
    outlier_summary: dict[str, Any] | None = None,
    date_validation: dict[str, Any] | None = None,
    schema_validation: dict[str, Any] | None = None,
    drift: list[dict[str, Any]] | None = None,
    business_warnings: list[str] | None = None,
    min_retention: float = 0.8,
    gate_status: str = "",
    quality_status: str = "",
    use_ai: bool = True,
    domain: str = "",
    extra_insights: list[str] | None = None,
    strategic_insights: list[dict[str, Any]] | None = None,
    chart_titles: dict[str, Any] | None = None,
    cohort_rfm: dict[str, Any] | None = None,
    on_core_ready: Callable[[dict[str, Any]], None] | None = None,
    core_result: dict[str, Any] | None = None,
    defer_qa: bool = False,
    qa_context_holder: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build every analyst deliverable into ``run_dir``. Never raises; returns a status dict."""
    run_dir = Path(run_dir)
    started = time.time()
    quality, profiles = dict(quality or {}), dict(profiles or {})
    status: dict[str, Any] = {"status": "ok", "files": [], "warnings": [], "failed": {}}

    src = run_dir / analysis_csv
    if not src.exists() and analysis_csv == "final_analytics_dataset.csv" and (run_dir / "master_analytics.csv").is_file():
        src = run_dir / "master_analytics.csv"
    elif not src.exists() and analysis_csv == "master_analytics.csv" and (run_dir / "final_analytics_dataset.csv").is_file():
        src = run_dir / "final_analytics_dataset.csv"
    if not src.exists():
        status.update(status="skipped", run_id=run_id, warnings=[f"{analysis_csv} not found; analyst package skipped."])
        return ensure_status_contract(status, run_dir=run_dir, run_id=run_id, elapsed_seconds=time.time() - started)
    from contextlib import ExitStack
    _pkg_label_stack = ExitStack()
    try:
        # Load sampled data for visualizations; _drop_analysis_diagnostics creates a new frame
        # without mutating in place, so avoid duplicating the raw table in RAM.
        df, sampled = _load_frame(src)
        dashboard_frame = df
        # Keep uncapped accounting columns for totals, AOV, segment sums, and period trends
        # so headline metrics foot deterministically to master_analytics.parquet.
        df = _drop_analysis_diagnostics(df)
        source_row_count = int(df.attrs.get("source_row_count", len(df)))
        if not profiles or not quality:
            profile_name = fact_table or src.stem
            fallback_profile, fallback_quality = _analysis_frame_profile(df, profile_name, source_row_count)
            profiles.setdefault(profile_name, fallback_profile)
            quality.setdefault(profile_name, fallback_quality)
        parquet_path = run_dir / (src.stem + ".parquet")
        if not parquet_path.is_file() and (run_dir / "master_analytics.parquet").is_file():
            parquet_path = run_dir / "master_analytics.parquet"
        resolved_domain = domain
        if not resolved_domain:
            _sem_doc = _read_json(run_dir / "semantic_profile.json")
            if isinstance(_sem_doc, dict) and _sem_doc.get("domain"):
                resolved_domain = str(_sem_doc["domain"])
            else:
                _prof_doc = _read_json(run_dir / "profile.json")
                _sem_map = (_prof_doc.get("semantic_profiles") or {}) if isinstance(_prof_doc, dict) else {}
                _fact_sem = _sem_map.get(fact_table) or (next(iter(_sem_map.values()), {}) if isinstance(_sem_map, dict) else {})
                resolved_domain = str((_fact_sem or {}).get("domain") or "")
        order_status_column = (
            next((
                str(column) for column in df.columns
                if re.sub(r"[^a-z0-9]", "", str(column).casefold()) in {"orderstatus", "orderstate", "status"}
            ), None)
            if is_order_eligibility_applicable(list(df.columns), resolved_domain)
            else None
        )
        raw_status_counts: dict[str, int] = {}
        if order_status_column:
            order_key_column = next((
                str(column) for column in df.columns
                if re.search(r"(?:^|[^a-z0-9])orders?(?:[^a-z0-9]|$)", str(column), re.I)
                and re.search(r"(?:^|[^a-z0-9])(?:id|key|number)(?:$|[^a-z0-9])", str(column), re.I)
            ), None)
            counted = _raw_source_status_counts(run_dir, order_status_column, order_key_column)
            if counted is None:
                population_source = parquet_path if parquet_path.is_file() else src
                import duckdb
                source_sql = (
                    f"read_parquet({ql(str(population_source))})"
                    if population_source.suffix.casefold() == ".parquet"
                    else f"read_csv_auto({ql(str(population_source))}, header=true, sample_size=-1)"
                )
                spill_base = run_dir / ".duckdb_tmp"
                with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as connection:
                    raw_total, cancelled_total = connection.execute(
                        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE LOWER(TRIM(CAST({qi(order_status_column)} AS VARCHAR))) IN ('canceled','cancelled','unavailable')) FROM {source_sql}"
                    ).fetchone()
                    counted = {
                        "total": int(raw_total or 0),
                        "cancelled_or_unavailable": int(cancelled_total or 0),
                    }
                try:
                    spill_base.rmdir()
                except OSError:
                    pass
            raw_status_counts = counted
        if order_status_column:
            eligible_status = ~df[order_status_column].astype("string").str.strip().str.casefold().isin(
                {"canceled", "cancelled", "unavailable"}
            )
            if not bool(eligible_status.all()):
                df = df.loc[eligible_status].copy()
        df.attrs["source_row_count"] = source_row_count
        df.attrs["eligible_row_count"] = int(len(df))
        df.attrs["sampled"] = sampled

        semantic_profile, audit_context = _build_audit_context(run_dir, df, quality, fact_table)
        if not audit_context.get("business_definitions") and isinstance(hints, dict) and isinstance(hints.get("business_definitions"), dict):
            audit_context["business_definitions"] = hints["business_definitions"]
        _biz_defs_inner = ((audit_context.get("business_definitions") or {}).get("definitions") or {}) if isinstance(audit_context.get("business_definitions"), dict) else {}
        _col_label_map: dict[str, str] = {}
        # Preserve raw non-ASCII display headers (e.g. Straße, Umsatz_€, श्रेणी) for human deliverables
        # when no explicit Data Dictionary alias overrides them.
        _raw_header_candidates: list[str] = [
            str(item.get("name"))
            for item in (semantic_profile.get("columns") or [])
            if isinstance(item, dict) and item.get("name")
        ]
        for _qtbl in (quality or {}).values():
            if isinstance(_qtbl, dict):
                for _qcol in (_qtbl.get("columns") or []):
                    if isinstance(_qcol, dict) and _qcol.get("name"):
                        _raw_header_candidates.append(str(_qcol["name"]))
        import unicodedata as _ud
        for _raw_h in _raw_header_candidates:
            if _raw_h.isascii():
                continue
            _disp_h = " ".join(_raw_h.replace("_", " ").split())
            if not _disp_h:
                continue
            _slug_low = re.sub(r"_+", "_", "".join(
                ch if (ch.isalnum() or ch == "_" or _ud.category(ch).startswith(("L", "M", "N"))) else "_"
                for ch in _raw_h.lower()
            )).strip("_")
            _slug_cf = re.sub(r"_+", "_", "".join(
                ch if (ch.isalnum() or ch == "_" or _ud.category(ch).startswith(("L", "M", "N"))) else "_"
                for ch in _raw_h.casefold()
            )).strip("_")
            for _alias_k in (_raw_h, _raw_h.casefold(), _raw_h.lower(), _slug_low, _slug_cf):
                if _alias_k:
                    _col_label_map.setdefault(_alias_k, _disp_h)
        _col_label_map.update({
            k: str(v.get("label"))
            for k, v in (_biz_defs_inner.get("column_mappings") or {}).items()
            if isinstance(v, dict) and v.get("label")
        })
        _col_label_map.update({
            str(k): str(v)
            for k, v in ((hints or {}).get("column_labels") or {}).items()
            if k and v
        })
        from .engine import column_label_scope
        _pkg_label_stack.enter_context(column_label_scope(_col_label_map))
        try:  # currency detected by the pipeline (relational_analysis.json); absent -> currency-neutral units
            _rel = json.loads((Path(run_dir) / "relational_analysis.json").read_text(encoding="utf-8"))
            audit_context["currency"] = _rel.get("currency") if isinstance(_rel, dict) else None
        except (OSError, ValueError):
            audit_context.setdefault("currency", None)
        semantic_for_engine = dict(semantic_profile)
        if not audit_context.get("has_verified_metric"):
            # Standalone package callers may provide no Phase 1/2 verification artifact.
            # Preserve the legacy adaptive fallback only for that unverified compatibility path.
            semantic_for_engine["primary_metric"] = None

        cohort_payload = cohort_rfm or _read_json(run_dir / "cohort_rfm.json")
        cohort_rfm_block = (cohort_payload.get("rfm") or {}) if isinstance(cohort_payload, dict) else {}
        cohort_summary = (cohort_rfm_block.get("summary") or {}) if isinstance(cohort_rfm_block, dict) else {}
        has_enough_entities = (
            "customer_count" not in cohort_summary
            or int(cohort_summary.get("customer_count") or 0) >= 100
        )
        full_rfm_available = (
            isinstance(cohort_payload, dict)
            and cohort_payload.get("status") in {"ok", "partial"}
            and isinstance(cohort_payload.get("rfm"), dict)
            and bool(cohort_payload["rfm"].get("segments"))
            and has_enough_entities
        )
        _stats_t0 = time.perf_counter()
        _analyze_hints = {**(hints or {}), "currency": audit_context.get("currency")}
        analysis: Analysis = analyze(
            df, _analyze_hints, sampled=sampled, semantic_profile=semantic_for_engine,
            metric_verification=audit_context.get("metric_verification"),
            raw_status_counts=raw_status_counts,
            skip_customer_rfm=bool(full_rfm_available),
        )
        _stats_elapsed = time.perf_counter() - _stats_t0
        frame = analysis.analyzed_frame if analysis.analyzed_frame is not None else detect_fields(
            df, hints, semantic_profile=semantic_for_engine,
            metric_verification=audit_context.get("metric_verification"),
        )[1]  # same parsed frame the analysis used
        if not audit_context.get("has_verified_metric") and analysis.fields.metric:
            semantic_profile["primary_metric"] = analysis.fields.metric
            audit_context["semantic_profile"] = semantic_profile
            audit_context["metric_name"] = analysis.fields.metric
        definition = audit_context.get("metric_definition") or {}
        if definition.get("exact_expression") and definition.get("metric_name") == analysis.fields.metric and not definition.get("standalone"):
            for kpi in analysis.kpis:
                if kpi.get("key") in {"metric_total", "total_gmv"}:
                    kpi["formula"] = definition["exact_expression"]
                    kpi["source_columns"] = ", ".join(definition.get("source_columns") or [])
                    kpi["definition"] = f"Verified derived measure; formula: {definition['exact_expression']}."
        if full_rfm_available:
            audit_context.pop("rfm_block", None)
            try:  # one RFM source: engine insights/recommendations must quote the same segment counts as the RFM table
                from .segments import harmonize_customer_segments
                harmonize_customer_segments(analysis, cohort_payload)
            except Exception:
                log.exception("analyst package: RFM harmonisation skipped")
        elif analysis.customers.get("hard_block"):
            audit_context["rfm_block"] = analysis.customers.get("block_reason")
        elif not audit_context.get("metric_reportable", True) and analysis.fields.entity and analysis.fields.date:
            reason = "; ".join(item.get("message", "Metric verification failed.") for item in audit_context.get("hard_blocks", []))
            seg_prefix = "RFM" if not (domain or semantic_profile.get("domain")) or (domain or semantic_profile.get("domain")) in {"retail", "ecommerce"} else "Entity cohort"
            audit_context["rfm_block"] = f"{seg_prefix} monetary analysis was blocked because its primary metric is not reportable. " + (reason or "Resolve the primary metric verification block.")
        elif isinstance(cohort_payload, dict) and cohort_payload.get("status") == "blocked":
            audit_context["rfm_block"] = cohort_payload.get("reason") or cohort_payload.get("metric_block") or "Cohort analysis was blocked by verification."
        rfm_caveats = []
        if isinstance(cohort_payload, dict):
            rfm_caveats.extend(str(item) for item in cohort_payload.get("caveats", []) or [])
            dq = cohort_payload.get("data_quality") or {}
            if dq.get("rows_missing_customer_id") and not cohort_payload.get("caveats"):
                excluded_rows = int(dq.get("rows_missing_customer_id") or 0)
                total_rows = int(dq.get("input_rows") or len(frame))
                row_rate = float(dq.get("missing_customer_id_rate") or 0.0)
                excluded_revenue = float(dq.get("revenue_missing_customer_id") or 0.0)
                revenue_rate = dq.get("missing_customer_revenue_rate")
                revenue_text = f"; excluded revenue was {excluded_revenue:,.2f} source-currency units ({float(revenue_rate):.1%} of total revenue)" if revenue_rate is not None else f"; excluded revenue was {excluded_revenue:,.2f} source-currency units"
                rfm_caveats.append(f"Excluded {excluded_rows:,} of {total_rows:,} rows ({row_rate:.1%}) with missing customer IDs{revenue_text}. RFM includes identified customers only.")
        if not rfm_caveats and analysis.customers.get("missing_entity_rows"):
            missing_rows = int(analysis.customers["missing_entity_rows"])
            missing_rate = float(analysis.customers.get("missing_entity_rate", 0))
            missing_revenue = float(analysis.customers.get("missing_entity_metric") or 0)
            revenue_rate = analysis.customers.get("missing_entity_metric_rate")
            ent_plur = entity_label(analysis.fields.entity).lower() if analysis.fields.entity else "customers"
            metric_word = label(analysis.fields.metric).lower() if analysis.fields.metric else "metric value"
            revenue_text = f"; excluded {metric_word} was {missing_revenue:,.2f} source-currency units ({float(revenue_rate):.1%} of total)" if revenue_rate is not None else f"; excluded {metric_word} was {missing_revenue:,.2f} source-currency units"
            rfm_caveats.append(f"Excluded {missing_rows:,} of {analysis.n_rows:,} rows ({missing_rate:.1%}) with missing {ent_plur[:-1]} IDs{revenue_text}. Segmentation includes identified {ent_plur} only.")
        if rfm_caveats:
            audit_context["rfm_caveats"] = list(dict.fromkeys(rfm_caveats))
    except Exception as exc:  # the analysis itself failed: nothing else can be built
        _pkg_label_stack.close()
        log.exception("analyst package: analysis failed")
        status.update(status="failed", run_id=run_id, warnings=[f"Analysis failed: {type(exc).__name__}: {exc}"])
        normalized_fail = ensure_status_contract(status, run_dir=run_dir, run_id=run_id, elapsed_seconds=time.time() - started)
        try:
            validate_and_write_status(run_dir, normalized_fail)
        except Exception:
            (run_dir / "analyst_package_status.json").write_text(json.dumps(as_jsonable(normalized_fail), indent=2, allow_nan=False), encoding="utf-8")
        return normalized_fail
    if frame is None or frame.empty:
        _pkg_label_stack.close()
        status.update(status="skipped", run_id=run_id, warnings=["Analysis table is empty."])
        return ensure_status_contract(status, run_dir=run_dir, run_id=run_id, elapsed_seconds=time.time() - started)

    _sum_doc = _read_json(run_dir / "analysis_summary.json")
    if isinstance(_sum_doc, dict) and isinstance(_sum_doc.get("domain_analysis"), dict):
        audit_context["domain_analysis"] = _sum_doc["domain_analysis"]
    elif isinstance(core_result, dict) and isinstance(core_result.get("domain_analysis"), dict):
        audit_context["domain_analysis"] = core_result["domain_analysis"]
    ctx = PackageContext(
        run_dir=run_dir, run_id=run_id,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        input_files=list(input_files or []),
        analysis=analysis, frame=frame, safe_columns=[c for c in frame.columns if not is_internal_column(str(c)) and not is_sensitive(c)], gate_status=gate_status or "n/a",
        dashboard_frame=dashboard_frame,
        quality_status=quality_status or "n/a", fact_table=fact_table, domain=domain or str(semantic_profile.get("domain") or ""), relationships=list(applied_relationships or []),
        data_source_path=parquet_path if parquet_path.is_file() else src,
        source_row_count=source_row_count,
        table_rows={t: (int(q.get("raw_rows", 0) or 0), int(q.get("cleaned_rows", 0) or 0)) for t, q in quality.items()},
        strategic_insights=list(strategic_insights or []),
        chart_titles=dict(chart_titles or {}),
        cohort_rfm=dict(cohort_payload or {}),
        audit=audit_context,
        product_revenue=_product_revenue_from_duckdb(parquet_path if parquet_path.is_file() else src, frame, analysis.fields, top_n=20),
    )
    from .metrics_registry import build_metrics_registry, sync_analysis_from_metrics_registry
    ctx.metrics_registry = build_metrics_registry(ctx)
    from .metrics_registry import apply_geo_shares_to_segments
    apply_geo_shares_to_segments(ctx.analysis, ctx.metrics_registry)
    sync_analysis_from_metrics_registry(ctx.analysis, ctx.metrics_registry)
    (run_dir / "metrics_registry.json").write_text(
        json.dumps(as_jsonable(ctx.metrics_registry), indent=2, default=str, allow_nan=False), encoding="utf-8"
    )
    status["files"].append("metrics_registry.json")
    ctx.entity_label_lookups = dict(
        (getattr(ctx.product_revenue, "attrs", {}) or {}).get("entity_label_lookups") or {}
    )

    # Run strategic LLM/insights synthesis in parallel with deterministic governance tables
    _insights_future = None
    _insights_pool = None
    if not ctx.strategic_insights:
        _insights_pool = ThreadPoolExecutor(max_workers=1)
        def _compute_strategic() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            try:
                settings = Settings()
                quality_dict = {
                    "rows": len(frame),
                    "columns": frame.shape[1],
                    "missing_pct": float(frame.isna().mean().mean() * 100) if len(frame) > 0 else 0.0,
                }
                semantic_profile = audit_context.get("semantic_profile", {})
                metric_verification = audit_context.get("metric_verification", {})
                diagnostics = {
                    "trend": analysis.timeseries.get("trend", {}),
                    "pareto_concentration": [
                        {
                            "dimension": s.get("dim"),
                            "top_contributors": [{"group": str(s["table"].index[0]), "share_of_positive_target_pct": float(s.get("top1_share", 0) * 100)}] if s.get("top1_share") else [],
                            "group_count": s.get("n_segments"),
                            "groups_for_80_pct": s.get("n_for_80pct"),
                        }
                        for s in analysis.segments
                        if s.get("top1_share")
                        and not re.search(r"(?:^|_|\b)(?:rating|review_?score|stars?|nps|sentiment|grade)(?:\b|_|$)", str(s.get("dim") or ""), re.I)
                    ],
                    "target_metric": {"column": analysis.fields.metric},
                    "metric_verification": metric_verification,
                    "metric_block": {"reason": analysis.metric_block_reason} if analysis.metric_block_reason else None,
                }
                business_context = f"Domain: {domain or 'General'}. Dataset has {len(frame):,} rows and {frame.shape[1]} columns."
                insights_result = build_strategic_insights(
                    frame=frame,
                    quality=quality_dict,
                    settings=settings,
                    diagnostics=diagnostics,
                    cohort_rfm=cohort_payload,
                    business_context=business_context,
                    semantic_profile=semantic_profile,
                    metric_verification=metric_verification,
                    use_ai=use_ai,
                )
                return insights_result.get("strategic_insights", []), insights_result.get("chart_titles", ctx.chart_titles)
            except Exception as e:
                log.warning("Failed to build strategic insights: %s", e, exc_info=True)
                return _build_strategic_from_analysis(analysis), ctx.chart_titles
        _insights_future = _insights_pool.submit(_compute_strategic)

    if extra_insights:
        _clean_extras = [
            (_clean_insight_title(str(t)), _public_business_text(str(t)))
            for t in extra_insights
        ]
        _valid_extras = [(ttl, fnd) for ttl, fnd in _clean_extras if ttl.strip() and fnd.strip()]
        ctx.extra_insights = [
            {
                "id": f"PIP-{i:02d}",
                "category": "Pipeline",
                "title": ttl,
                "finding": fnd,
                "so_what": "Supporting finding from the domain pipeline; review alongside the analyst insights above and reconcile any figure that differs.",
                "evidence": "business_report",
                "priority": 40,
                "confidence": "Medium",
            }
            for i, (ttl, fnd) in enumerate(_valid_extras[:8], 1)
        ]

    ctx.audit = _public_business_value(ctx.audit)
    ctx.insights[:] = _public_business_value(ctx.insights)
    ctx.extra_insights = [
        row for row in _public_business_value(ctx.extra_insights)
        if isinstance(row, dict) and str(row.get("title") or "").strip() and str(row.get("finding") or "").strip()
    ]
    ctx.recommendations[:] = _public_business_value(ctx.recommendations)

    # Charts, grouped tables, and independent CSV exports use the same immutable
    # analysis context, so prepare them together before generating reports.
    def _verify_revenue_reconciliation() -> None:
        """Assert that report totals match full DuckDB/Parquet totals."""
        try:
            metric_col = analysis.fields.metric
            if metric_col and metric_col in frame.columns:
                report_total = float(ctx.product_revenue["Total Revenue"].sum()) if not ctx.product_revenue.empty else 0.0
                # The product breakdown is a Top-N by SKU, so its sum is only a share of the
                # merchandise total. Compare against the fact-table merchandise total, which
                # is the authoritative full-table figure (non-merchandise charges excluded).
                dataset_recon = (audit_context or {}).get("dataset_reconciliation") or {}
                metric_totals = dataset_recon.get("metric_totals") or {}
                fact_merch = metric_totals.get("net_merchandise_revenue")
                if fact_merch is not None:
                    fact_total = float(fact_merch)
                    share = (report_total / fact_total * 100.0) if fact_total else 0.0
                    if report_total > fact_total + 0.01:
                        from ..currency import money_text
                        status["warnings"].append(
                            f"Product revenue mismatch: report shows {money_text(report_total, ctx.currency)} vs "
                            f"fact-table merchandise total {money_text(fact_total, ctx.currency)} "
                            f"(diff: {money_text(report_total - fact_total, ctx.currency)})"
                        )
                    else:
                        status.setdefault("product_revenue_share", share)
        except Exception as e:
            log.warning("Revenue reconciliation check failed: %s", e)

    # Run reconciliation check before generating deliverables
    _verify_revenue_reconciliation()

    status_lock = threading.RLock()

    def guard(name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            log.exception("analyst package: %s failed", name)
            with status_lock:
                status["failed"][name] = f"{type(exc).__name__}: {exc}"
                status["warnings"].append(f"{name} could not be built ({type(exc).__name__}: {exc}).")
                try:
                    with (run_dir / "analyst_package_errors.log").open("a", encoding="utf-8") as error_log:
                        error_log.write(f"--- {name}\n{traceback.format_exc()}\n")
                except OSError:
                    log.exception("Could not persist analyst-package traceback for %s", name)
            return None

    def write_csv(name: str, data: pd.DataFrame) -> None:
        _csv_safe(data).to_csv(run_dir / name, index=False, encoding="utf-8")
        with status_lock:
            status["files"].append(name)

    # ---- governance tables (sequential on main thread to avoid 4-thread GIL contention) ----
    core_quality = (core_result or {}).get("quality") or {}
    blocked_joins = [
        item for item in (core_quality.get("blocked_join_candidates") or [])
        if isinstance(item, dict) and not item.get("join_allowed", True)
    ]
    domain_dq_rows: list[dict[str, Any]] = []
    domain_dq_path = run_dir / "domain_data_quality_log.csv"
    if domain_dq_path.is_file() and domain_dq_path.stat().st_size > 0:
        try:
            domain_dq_rows = pd.read_csv(domain_dq_path).to_dict(orient="records")
        except Exception:
            domain_dq_rows = []
    ctx.scorecard = guard(
        "DQ scorecard",
        lambda: table_scorecard(
            quality, profiles, date_validation,
            analysis_column_count=len(ctx.frame.columns),
            domain_dq_rows=domain_dq_rows,
        ),
    ) if quality else pd.DataFrame()
    ctx.scorecard = ctx.scorecard if ctx.scorecard is not None else pd.DataFrame()
    ctx.column_quality = (guard("Column quality", lambda: column_quality(quality, profiles)) if profiles else pd.DataFrame())
    ctx.column_quality = ctx.column_quality if ctx.column_quality is not None else pd.DataFrame()
    ctx.cleaning_log = (guard("Cleaning log", lambda: cleaning_log(quality, applied_relationships, outlier_summary, date_validation)) if quality else pd.DataFrame())
    ctx.cleaning_log = ctx.cleaning_log if ctx.cleaning_log is not None else pd.DataFrame()
    ctx.dictionary = (guard(
        "Data dictionary",
        lambda: build_dictionary(profiles, quality, analysis, ctx.audit.get("semantic_profile"), ctx.audit.get("metric_definition")),
    ) if profiles else pd.DataFrame())
    ctx.dictionary = ctx.dictionary if ctx.dictionary is not None else pd.DataFrame()
    ctx.issues = guard("Issues register", lambda: issues_register(
        quality, profiles, min_retention=min_retention, outlier_summary=outlier_summary, date_validation=date_validation, schema_validation=schema_validation,
        applied_relationships=applied_relationships, drift=drift, business_warnings=business_warnings, colq=ctx.column_quality,
        blocked_joins=blocked_joins, domain_dq_rows=domain_dq_rows)) if quality else pd.DataFrame()
    ctx.issues = ctx.issues if ctx.issues is not None else pd.DataFrame()
    audit_issue_rows = audit_issues(ctx.audit, fact_table or "(analysis)")
    if not audit_issue_rows.empty:
        ctx.issues = pd.concat([ctx.issues, audit_issue_rows], ignore_index=True)
        ctx.issues["issue_id"] = [f"DQ-{i:03d}" for i in range(1, len(ctx.issues) + 1)]
    ctx.overall_dq = overall_score(ctx.scorecard, issues=ctx.issues, blocked_joins=blocked_joins) if not ctx.scorecard.empty else {}
    ctx.scorecard = _public_business_frame(ctx.scorecard)
    ctx.column_quality = _public_business_frame(ctx.column_quality)
    ctx.cleaning_log = _public_business_frame(ctx.cleaning_log)
    ctx.issues = _public_business_frame(ctx.issues)
    ctx.dictionary = _public_business_frame(ctx.dictionary)
    ctx.reconciliation = _public_business_value(ctx.reconciliation)
    fact_rows = ctx.table_rows.get(fact_table, (None, None))[1] if fact_table else None
    ctx.reconciliation = guard("Reconciliation", lambda: reconcile(ctx, fact_rows)) or []
    ctx.assumptions = build_assumptions(ctx)
    guard("Quality recommendations", lambda: _quality_recommendations(ctx))

    # Build structured dashboard payload now (after assumptions are populated, using no strategic_insights)
    # while _insights_future finishes concurrently in background.
    _stage_timings: dict[str, float] = {"stats_ml": round(_stats_elapsed, 4), "excel": 0.0, "pptx": 0.0, "pdf": 0.0, "docx": 0.0, "html": 0.0}
    _pl_t0 = time.perf_counter()
    payload_path = guard(
        "Structured dashboard payload",
        lambda: build_dashboard_payload(run_dir / "dashboard_payload.json", ctx),
    )
    _stage_timings["html"] += time.perf_counter() - _pl_t0
    if payload_path is not None:
        status["files"].append("dashboard_payload.json")
        if on_core_ready is not None:
            ready_result = dict(core_result or {})
            ready_result.setdefault("output_dir", str(run_dir))
            ready_result["files"] = sorted(path for path in run_dir.iterdir() if path.is_file())
            on_core_ready(ready_result)

    if qa_context_holder is not None:
        qa_context_holder.update({
            "frame": frame,
            "audit": ctx.audit,
            "metrics_registry": ctx.metrics_registry,
            "analysis_fields": ctx.analysis.fields,
            "reconciliation": ctx.reconciliation,
            "data_source_path": ctx.data_source_path,
            "sampled": bool(ctx.analysis.sampled),
            "source_row_count": int(ctx.source_row_count or len(frame)),
            "domain": ctx.domain,
        })

    # Charts, grouped tables, and independent CSV exports run while strategic insights finish in background.
    cat_res = guard("Category aggregations", lambda: _write_category_tables(run_dir, ctx))
    status["files"].extend(cat_res or [])
    _ch_t0 = time.perf_counter()
    chart_paths = guard("Charts", lambda: make_charts(ctx, run_dir)) or []
    _stage_timings["stats_ml"] = round(_stage_timings["stats_ml"] + (time.perf_counter() - _ch_t0), 4)
    ctx.chart_files = sorted({p.name for p in chart_paths} | {p.name for p in run_dir.glob("*.png") if p.is_file()})
    status["files"].extend(ctx.chart_files)

    def write_advanced_metrics() -> pd.DataFrame:
        legacy_path = run_dir / "advanced_metrics.csv"
        legacy = pd.read_csv(legacy_path) if legacy_path.is_file() else None
        metrics = _advanced_metrics_frame(analysis, legacy)
        write_csv("advanced_metrics.csv", metrics)
        return metrics

    advanced_metrics = guard("Advanced metrics", write_advanced_metrics)
    advanced_metrics = advanced_metrics if isinstance(advanced_metrics, pd.DataFrame) else pd.DataFrame()
    if guard("analysis_queries.sql", lambda: (run_dir / "analysis_queries.sql").write_text(analysis_sql(ctx, src.name), encoding="utf-8")) is not None:
        status["files"].append("analysis_queries.sql")
    guard("reconciliation_report.md", lambda: (run_dir / "reconciliation_report.md").write_text(reconciliation_markdown(ctx), encoding="utf-8"))
    if guard("Assumptions", lambda: _write_assumptions(run_dir, ctx)) is not None:
        status["files"].append("assumptions_and_limitations.md")

    if _insights_future is not None:
        try:
            ctx.strategic_insights, ctx.chart_titles = _insights_future.result()
        finally:
            if _insights_pool is not None:
                _insights_pool.shutdown(wait=False)
    ctx.strategic_insights = _public_business_value(ctx.strategic_insights)
    ctx.chart_titles = _public_business_value(ctx.chart_titles)

    recs = pd.DataFrame(ctx.recommendations)
    rec_columns = ["priority", "id", "title", "action", "rationale", "impact", "effort", "owner", "kpi_to_track", "evidence"]
    ins = pd.DataFrame(ctx.insights + ctx.extra_insights)
    insight_columns = ["id", "category", "title", "finding", "so_what", "evidence", "confidence"]
    kpi_frame = kpi_definitions(ctx)
    csv_outputs: list[tuple[str, pd.DataFrame, list[str]]] = [
        ("recommendations.csv", recs.reindex(columns=rec_columns) if not recs.empty else pd.DataFrame(columns=rec_columns), rec_columns),
        ("insights.csv", ins.reindex(columns=insight_columns) if not ins.empty else pd.DataFrame(columns=insight_columns), insight_columns),
        ("kpi_definitions.csv", kpi_frame, list(kpi_frame.columns)),
        ("data_quality_scorecard.csv", ctx.scorecard, ["table", "rows_raw", "rows_clean", "columns", "analysis_column_count", "dq_score_before", "dq_score_after", "rag_before", "rag_after"]),
        ("column_quality.csv", ctx.column_quality, ["table", "column", "type", "null_count", "null_percent", "distinct_count", "flags"]),
        ("cleaning_log.csv", ctx.cleaning_log, ["step", "stage", "table", "column", "rule", "detail", "rows_or_cells_affected", "rows_before", "rows_after"]),
        ("data_issues_register.csv", ctx.issues, list(ISSUE_REGISTER_COLUMNS)),
        ("data_dictionary.csv", ctx.dictionary, ["table", "column", "data_type", "role", "description"]),
        ("reconciliation_report.csv", pd.DataFrame(ctx.reconciliation), ["check", "expected", "actual", "difference", "status", "note"]),
    ]

    def export_csv(item: tuple[str, pd.DataFrame, list[str]]) -> None:
        name, data, columns = item
        frame_out = data if data is not None else pd.DataFrame()
        if frame_out.empty and not len(frame_out.columns):
            frame_out = pd.DataFrame(columns=columns)
        write_csv(name, frame_out)

    for item in csv_outputs:
        guard(item[0], lambda item=item: export_csv(item))

    # Build interactive dashboard payload/HTML first while ctx.dashboard_frame is still alive,
    # then drop the raw unexcluded frame from RAM before heavy workbook/PDF/PPTX exporters run.
    dashboard_tasks: dict[str, Callable[[], Any]] = {
        "Interactive dashboard": lambda: build_dashboard_html(run_dir / "interactive_dashboard.html", ctx),
    }
    if payload_path is None or not (run_dir / "dashboard_payload.json").is_file():
        dashboard_tasks["Structured dashboard payload"] = lambda: build_dashboard_payload(run_dir / "dashboard_payload.json", ctx)
    def _build_quality_report_pdf() -> str:
        from ..report_styling import pdf_report
        o_before = ctx.overall_dq.get("before")
        o_after = ctx.overall_dq.get("after")
        o_rag = ctx.overall_dq.get("rag", "n/a")
        o_summary = (
            f"criticality- and severity-weighted DQ score: {float(o_before):.1f} -> {float(o_after):.1f}/100 ({o_rag})"
            if o_before is not None and o_after is not None
            else f"overall DQ score improved from {o_before or 'n/a'} to {o_after or 'n/a'}"
        )
        high_open = int(ctx.overall_dq.get("open_high_severity_issues") or 0)
        blocked_cnt = int(ctx.overall_dq.get("blocked_joins_count") or 0)
        q_sections: list[str] = [
            "## 1. Data Quality Scorecard",
            f"Run {run_id} analysed {len(ctx.table_rows) or 1} table(s); {o_summary}. "
            f"Open High-severity issues: {high_open}; Blocked 1:N joins: {blocked_cnt}.",
        ]
        if ctx.scorecard is not None and not ctx.scorecard.empty:
            q_sections.append("TABLE_HEADER | Table | Raw Rows | Clean Rows | Duplicates Detected | DQ Before | DQ After | RAG")
            for _, row in ctx.scorecard.head(20).iterrows():
                dup_det = int(row.get("exact_duplicates_detected", row.get("duplicates_removed", 0)) or 0)
                dq_b = f"{float(row['dq_score_before']):.1f}" if pd.notna(row.get("dq_score_before")) else ""
                dq_a = f"{float(row['dq_score_after']):.1f}" if pd.notna(row.get("dq_score_after")) else ""
                q_sections.append(
                    f"TABLE | {row.get('table', '')} | {row.get('rows_raw', '')} | {row.get('rows_clean', '')} | "
                    f"{dup_det:,} | {dq_b} | {dq_a} | {row.get('rag_after', '')}"
                )
        q_sections.append("## 2. Metric Verification & Reconciliation")
        for line in ctx.audit_lines():
            q_sections.append(f"- {line}")
        for line in ctx.technical_lineage_lines():
            q_sections.append(f"- {line}")
        if ctx.reconciliation:
            q_sections.append("TABLE_HEADER | Check | Expected | Actual | Difference | Status")
            for rec in ctx.reconciliation[:20]:
                def _fmt_rec_cell(v: Any) -> str:
                    if v is None or (isinstance(v, float) and not math.isfinite(v)):
                        return "—"
                    return str(v)
                q_sections.append(
                    f"TABLE | {_fmt_rec_cell(rec.get('check'))} | {_fmt_rec_cell(rec.get('expected'))} | "
                    f"{_fmt_rec_cell(rec.get('actual'))} | {_fmt_rec_cell(rec.get('difference'))} | {_fmt_rec_cell(rec.get('status'))}"
                )
        q_sections.append("## 3. Cleaning Audit & Open Data Issues")
        if ctx.cleaning_log is not None and not ctx.cleaning_log.empty:
            for _, row in ctx.cleaning_log.head(25).iterrows():
                q_sections.append(
                    f"- [{row.get('stage', '')}] {row.get('table', '')}.{row.get('column', '')}: {row.get('rule', '')} — {row.get('detail', '')}"
                )
        if ctx.issues is not None and not ctx.issues.empty:
            for _, row in ctx.issues.head(20).iterrows():
                q_sections.append(
                    f"- {row.get('issue_id', 'ISSUE')} ({row.get('severity', 'Medium')}): {row.get('description', '')}"
                )
        else:
            q_sections.append("- No open blocking data quality issues logged.")
        q_sections.append("## 4. Schema & Profile Summary")
        if ctx.column_quality is not None and not ctx.column_quality.empty:
            q_sections.append("TABLE_HEADER | Table | Column | Type | Nulls | Null % | Distinct")
            for _, row in ctx.column_quality.head(40).iterrows():
                q_sections.append(
                    f"TABLE | {row.get('table', '')} | {row.get('column', '')} | {row.get('type', '')} | "
                    f"{row.get('null_count', '')} | {row.get('null_percent', '')}% | {row.get('distinct_count', '')}"
                )
        _candidate_charts = [
            run_dir / "chart_data_quality.png",
            run_dir / "chart_distribution.png",
            *[run_dir / c for c in (ctx.chart_files or [])],
        ]
        q_charts: list[Path] = []
        for _cp in _candidate_charts:
            if _cp.is_file() and _cp.stat().st_size > 0 and _cp not in q_charts:
                q_charts.append(_cp)
            if len(q_charts) >= 2:
                break
        target = run_dir / "quality_report.pdf"
        pdf_report(target, "Data Quality, Profile & Audit Report", q_sections, q_charts)
        return target.name

    heavy_tasks: dict[str, Callable[[], Any]] = {
        "Excel workbook": lambda: build_workbook(run_dir / "analysis_workbook.xlsx", ctx),
        "Excel interactive dashboard": lambda: build_excel_dashboard(run_dir / "excel_interactive_dashboard.xlsx", ctx),
        "Executive insight report": lambda: build_executive_report(run_dir, ctx),
        "Quality report PDF": _build_quality_report_pdf,
        "Analysis notebook": lambda: build_notebook(run_dir / "analysis_notebook.ipynb", ctx, src.name),
        "Executive presentation": lambda: _deck.build_deck(run_dir / "executive_presentation.pptx", ctx),
    }
    output_name_map = {
        "Excel workbook": "analysis_workbook.xlsx",
        "Interactive dashboard": "interactive_dashboard.html",
        "Structured dashboard payload": "dashboard_payload.json",
        "Excel interactive dashboard": "excel_interactive_dashboard.xlsx",
        "Quality report PDF": "quality_report.pdf",
        "Analysis notebook": "analysis_notebook.ipynb",
        "Executive presentation": "executive_presentation.pptx",
    }
    all_build_tasks: dict[str, Callable[[], Any]] = {
        **dashboard_tasks,
        **heavy_tasks,
    }
    # Run pure-Python deliverables sequentially to avoid CPython GIL contention.
    for name, build in all_build_tasks.items():
        _tk0 = time.perf_counter()
        result = guard(name, build)
        _tk_el = time.perf_counter() - _tk0
        if name in {"Excel workbook", "Excel interactive dashboard"}:
            _stage_timings["excel"] += _tk_el
        elif name == "Executive presentation":
            _stage_timings["pptx"] += _tk_el
        elif name == "Quality report PDF":
            _stage_timings["pdf"] += _tk_el
        elif name in {"Interactive dashboard", "Structured dashboard payload"}:
            _stage_timings["html"] += _tk_el
        elif name == "Executive insight report":
            _rt = (ctx.audit.get("report_timings") or {}) if isinstance(getattr(ctx, "audit", None), dict) else {}
            _stage_timings["pdf"] += float(_rt.get("pdf") or 0.0)
            _stage_timings["docx"] += float(_rt.get("docx") or 0.0)
        if name == "Executive insight report":
            status["files"].extend(result or [])
        else:
            output_name = output_name_map[name]
            if result or ((run_dir / output_name).is_file() and (run_dir / output_name).stat().st_size > 0):
                status["files"].append(output_name)
    for critical_name, critical_fn in (
        ("dashboard_payload.json", lambda: build_dashboard_payload(run_dir / "dashboard_payload.json", ctx)),
        ("interactive_dashboard.html", lambda: build_dashboard_html(run_dir / "interactive_dashboard.html", ctx)),
    ):
        target_p = run_dir / critical_name
        if not target_p.is_file() or target_p.stat().st_size == 0:
            if guard(f"{critical_name} (retry)", critical_fn):
                status["files"].append(critical_name)

    ctx.dashboard_frame = None
    dashboard_frame = None
    gc.collect()
    # Retry any critical deliverable serially if a concurrent task failed (e.g. thread contention)
    target_wb = run_dir / "analysis_workbook.xlsx"
    if not target_wb.is_file() or target_wb.stat().st_size == 0:
        if guard("analysis_workbook.xlsx (retry)", lambda: build_workbook(target_wb, ctx)):
            status["files"].append("analysis_workbook.xlsx")
    if not (run_dir / "executive_insight_report.pdf").is_file() or not (run_dir / "executive_insight_report.md").is_file():
        retry_rep = guard("Executive insight report (retry)", lambda: build_executive_report(run_dir, ctx))
        if retry_rep:
            status["files"].extend(retry_rep)
    if not (run_dir / "quality_report.pdf").is_file() or (run_dir / "quality_report.pdf").stat().st_size == 0:
        if guard("Quality report PDF (retry)", _build_quality_report_pdf):
            status["files"].append("quality_report.pdf")
    presentation_path = run_dir / "executive_presentation.pptx"
    if not presentation_path.is_file() or presentation_path.stat().st_size == 0:
        if guard("executive_presentation.pptx (retry)", lambda: _deck.build_deck(presentation_path, ctx)):
            status["files"].append("executive_presentation.pptx")

    # CSV evidence tables are already written in parallel with the chart phase.
    summary = {
        "run_id": run_id, "generated_at": ctx.generated_at, "rows_analysed": analysis.n_rows,
        "cleaned_column_count": len(ctx.frame.columns),
        "primary_revenue": ctx.metrics_registry.get("canonical_revenue", {}),
        "metrics_registry": ctx.metrics_registry,
        "source_rows": source_row_count, "sampled": sampled,
        "fields": {"metric": analysis.fields.metric, "aggregation": analysis.fields.metric_agg, "date": analysis.fields.date, "dimensions": analysis.fields.dims[:3],
                   "entity": analysis.fields.entity, "order": analysis.fields.order},
        "kpis": [{k: v for k, v in x.items()} for x in analysis.kpis], "insights": analysis.insights, "strategic_insights": ctx.strategic_insights,
        "chart_titles": ctx.chart_titles, "cohort_rfm": ctx.cohort_rfm, "recommendations": analysis.recommendations,
        "data_quality": ctx.overall_dq,
        "hypothesis_tests": getattr(analysis, "hypothesis_tests", None) or {"available": False, "tests": []},
        "feature_importance": getattr(analysis, "feature_importance", None) or {"available": False, "features": []},
        "target_drivers": getattr(analysis, "target_drivers", None) or {},
        "forecast": getattr(analysis, "forecast", None) or {"available": False, "forecast": []},
        "audit": ctx.audit,
        "audit_summary": ctx.audit_lines(),
        "data_health_score": ctx.overall_dq.get("after"),
        "advanced_metrics": {"rows": len(advanced_metrics),
                             "types": advanced_metrics["analysis_type"].value_counts().to_dict() if "analysis_type" in advanced_metrics else {},
                             "statistics": sorted(advanced_metrics["statistic"].dropna().astype(str).unique().tolist()) if "statistic" in advanced_metrics else []},
        "reconciliation": ctx.reconciliation, "issues_by_severity": (ctx.issues["severity"].value_counts().to_dict() if not ctx.issues.empty else {}),
    }
    guard("analysis_summary.json", lambda: (run_dir / "analysis_summary.json").write_text(json.dumps(as_jsonable(summary), indent=2, default=str, allow_nan=False), encoding="utf-8"))
    status["files"].append("analysis_summary.json")
    existing = sorted(p.name for p in run_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    guard("lineage", lambda: (run_dir / "data_lineage.md").write_text(lineage_md(ctx, list(applied_relationships or []), list(input_files or []), existing), encoding="utf-8"))
    status["files"].append("data_lineage.md")
    present = set(status["files"]) | set(existing) | {p.name for p in run_dir.iterdir() if p.is_file() and not p.name.startswith(".")} | {"analyst_package_status.json"}
    (run_dir / "00_README_deliverables_index.md").write_text(deliverables_index(ctx, present), encoding="utf-8")
    status["files"].append("00_README_deliverables_index.md")

    # The multi-table pipeline writes its executive summary after this phase. Defer
    # the unchanged QA checks until that final report exists, while keeping delivery
    # blocked during the interval after core-ready is emitted.
    if defer_qa:
        qa_result = {
            "overall": "PENDING",
            "checks": {},
            "summary": ["QA deferred until the pipeline executive summary is complete"],
        }
        (run_dir / "qa_audit_report.json").write_text(json.dumps(as_jsonable(qa_result), indent=2, allow_nan=False), encoding="utf-8")
        status["files"].append("qa_audit_report.json")
        status["warnings"].append("Package QA is pending the pipeline executive summary.")
    else:
        qa_result = guard("QA Audit", lambda: run_qa_audit(run_dir, frame, ctx))
    ctx.dashboard_frame = None
    ctx.frame = pd.DataFrame()
    frame = pd.DataFrame()
    gc.collect()
    if not defer_qa:
        if qa_result is None and (run_dir / "qa_audit_report.json").is_file():
            try:
                qa_result = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                qa_result = None
        if qa_result:
            status["files"].append("qa_audit_report.json")
            if qa_result.get("overall") == "FAIL":
                status["warnings"].append("QA Gate FAILED: " + "; ".join(qa_result.get("summary", [])))
        else:
            status["warnings"].append("QA Gate DID NOT RUN (the audit crashed); the package is unverified.")
    # A failed or crashed gate blocks delivery: the package is marked "partial", the ZIP download is refused and the
    # e-mail/Drive job is refused (see agent/api.py). Set DATAPILOT_QA_BLOCKING=0 only for local debugging.
    from .qa_gate import blocking_failures
    qa_blocked = defer_qa or (
        bool(blocking_failures(qa_result))
        and os.getenv("DATAPILOT_QA_BLOCKING", "1").strip().lower() not in {"0", "false", "no"}
    )
    if not defer_qa:
        try:
            from ..governance import apply_qa_result
            apply_qa_result(run_dir, qa_result)
        except Exception:  # pragma: no cover - governance sync must never hide the QA outcome itself
            log.exception("could not propagate QA result into the sign-off / manifest")

    # Build final status dict for strict validation
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Ensure analyst_package_status.json is in files list before validation
    files_with_status = sorted(set(status["files"]) | {"analyst_package_status.json"})
    final_status = {
        "status": "completed",  # Use "completed" to match schema enum
        "run_id": run_id,
        "files": files_with_status,
        "warnings": status["warnings"],
        "failed": status["failed"],
        "impact_effort_lines": impact_effort_lines(ctx.recommendations),
        "insights": [i["finding"] for i in ctx.insights[:10]],
        "data_quality": ctx.overall_dq,
        "reconciliation_failures": [r for r in ctx.reconciliation if r["status"] == "FAIL"],
        "seconds": round(time.time() - started, 2),
        "stage_timings": {k: round(float(v), 3) for k, v in _stage_timings.items()},
        "generated_at": generated_at,
        "recommendations": ctx.recommendations,  # Add recommendations for test_recommendations_are_data_driven_not_boilerplate
        "qa_audit": qa_result,
    }

    if qa_blocked:
        final_status["status"] = "partial"
        final_status["delivery_blocked"] = True
        if defer_qa:
            final_status["warnings"].append("Delivery blocked: package QA is pending the pipeline executive summary.")
        else:
            final_status["warnings"].append("Delivery blocked: integrity checks failed (" + ", ".join(blocking_failures(qa_result)) + "). Fix them and re-run.")

    # Run existing verification
    verification = _verify_package(run_dir)
    final_status["verification"] = verification.model_dump()

    if verification.missing or verification.empty or verification.invalid:
        final_status["status"] = "failed"
        final_status["warnings"].append(
            "Deliverable verification failed: "
            f"missing={verification.missing}; empty={verification.empty}; invalid={verification.invalid}"
        )
    elif final_status["failed"]:
        final_status["status"] = "partial"
    elif not qa_blocked:
        final_status["completion"] = "completed"

    # Enforce strict pydantic schema + deterministic sync check
    try:
        validated = enforce_deterministic_sync(run_dir, final_status, generated_at=generated_at)
        _pkg_label_stack.close()
        return validated.model_dump()
    except ValueError as exc:
        _pkg_label_stack.close()
        # Schema or sync validation failed - log with stack trace and return failed status
        log.exception("analyst package: strict validation or sync check failed: %s", exc)
        failed_status = {**final_status, "status": "failed", "warnings": final_status["warnings"] + [f"Strict validation failed: {exc}"]}
        try:
            # Write failed status with minimal schema
            validate_and_write_status(run_dir, failed_status, generated_at=generated_at)
        except Exception:
            log.exception("Could not persist failed analyst-package status after strict validation error")
        return failed_status
    except Exception as exc:  # pragma: no cover
        _pkg_label_stack.close()
        failed_status = {**final_status, "status": "failed", "warnings": final_status["warnings"] + [f"Final package status could not be persisted ({type(exc).__name__}: {exc})."]}
        try:
            validate_and_write_status(run_dir, failed_status, generated_at=generated_at)
        except Exception:
            log.exception("Could not persist failed analyst-package status after final verification error")
        return failed_status
