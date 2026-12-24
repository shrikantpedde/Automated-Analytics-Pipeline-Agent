"""Canonical, full-population metric values shared by every deliverable."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .engine import entity_label, fmt_pct, label
from agent.config import duckdb_connection_config, open_duckdb_connection
from agent.semantic_profile import is_order_eligibility_applicable
from agent.sql_utils import qi, ql
from src.analytics_guardrails import detect_boundary_cutoffs


def _duckdb_source(ctx: Any) -> str | None:
    source = getattr(ctx, "data_source_path", None)
    if not source:
        return None
    path = Path(source)
    if not path.is_file():
        return None
    if path.suffix.casefold() == ".parquet":
        return f"read_parquet({ql(str(path))})"
    return f"read_csv_auto({ql(str(path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"


def _full_metric_expression(ctx: Any, metric: str) -> str:
    column = qi(metric)
    if metric in ctx.frame.columns and pd.api.types.is_numeric_dtype(ctx.frame[metric].dtype):
        return f"CAST({column} AS DOUBLE)"
    return f"TRY_CAST({column} AS DOUBLE)"


def _eligibility_filter(columns: list[str], *, alias: str = "", domain: str = "") -> str:
    """Exclude canceled/unavailable records only when domain/schema represents order records."""
    if not is_order_eligibility_applicable(columns, domain):
        return ""
    status_column = next((
        name for name in columns if _normalized_name(name) in {"orderstatus", "orderstate", "status"}
    ), None)
    if not status_column:
        return ""
    qualifier = f"{alias}." if alias else ""
    status = f"COALESCE(NULLIF(UPPER(TRIM(CAST({qualifier}{qi(status_column)} AS VARCHAR))), ''), 'UNKNOWN')"
    return f"{status} NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE')"


def _cents(value: Any) -> float | None:
    try:
        return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    except (ValueError, TypeError, ArithmeticError):
        return None


def _ctx_spill_base(ctx: Any) -> Path | None:
    run_dir = getattr(ctx, "run_dir", None)
    return (Path(run_dir) / ".duckdb_tmp") if run_dir else None


def _source_columns(ctx: Any, connection: Any, source: str) -> list[str]:
    """Return full schema columns from DuckDB source (even if ctx.frame was column-bounded)."""
    try:
        rows = connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        cols = [str(r[0]) for r in rows if r and r[0] is not None]
        if cols:
            return cols
    except Exception:
        pass
    return [str(column) for column in ctx.frame.columns]


def _full_population_row_count(ctx: Any) -> int | None:
    """Count 100% of eligible rows directly in DuckDB without relying on bounded frames."""
    source = _duckdb_source(ctx)
    if not source:
        return None
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
        cols = _source_columns(ctx, connection, source)
        eligibility = _eligibility_filter(cols, domain=domain)
        where = f" WHERE {eligibility}" if eligibility else ""
        row = connection.execute(f"SELECT COUNT(*) FROM {source}{where}").fetchone()
    return int(row[0] or 0) if row else None


def _full_population_metric_value(ctx: Any, metric: str, aggregation: str) -> Any:
    """Recompute the canonical metric from its complete source when one is available."""
    source = _duckdb_source(ctx)
    if not source or not metric:
        return None
    aggregate = str(aggregation or "sum").casefold()
    expression = _full_metric_expression(ctx, metric)
    if aggregate in {"sum", "total"}:
        select_expression = f"SUM({expression})"
    elif aggregate in {"mean", "avg", "average"}:
        select_expression = f"AVG({expression})"
    elif aggregate in {"min", "minimum"}:
        select_expression = f"MIN({expression})"
    elif aggregate in {"max", "maximum"}:
        select_expression = f"MAX({expression})"
    elif aggregate in {"count", "count_non_null"}:
        select_expression = f"COUNT({expression})"
    elif aggregate in {"nunique", "count_distinct"}:
        select_expression = f"COUNT(DISTINCT {expression})"
    else:
        return None

    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
        cols = _source_columns(ctx, connection, source)
        if metric not in cols:
            return None
        eligibility = _eligibility_filter(cols, domain=domain)
        where = f" WHERE {eligibility}" if eligibility else ""
        return connection.execute(f"SELECT {select_expression} FROM {source}{where}").fetchone()[0]


def _full_population_metric_stats(ctx: Any, metric: str) -> dict[str, Any] | None:
    """Compute exact full-population summary statistics via DuckDB for sampled runs."""
    source = _duckdb_source(ctx)
    if not source or not metric:
        return None

    expression = _full_metric_expression(ctx, metric)
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
        cols = _source_columns(ctx, connection, source)
        if metric not in cols:
            return None
        eligibility = _eligibility_filter(cols, domain=domain)
        where = f" WHERE {eligibility}" if eligibility else ""
        row = connection.execute(
            f"SELECT SUM({expression}), AVG({expression}), MEDIAN({expression}), quantile_cont({expression}, 0.9), "
            f"COUNT(*) FILTER (WHERE {expression} IS NULL) * 1.0 / NULLIF(COUNT(*), 0), COUNT(*) "
            f"FROM {source}{where}"
        ).fetchone()
    if not row or row[0] is None:
        return None
    return {
        "sum": float(row[0]),
        "mean": float(row[1]) if row[1] is not None else None,
        "median": float(row[2]) if row[2] is not None else None,
        "p90": float(row[3]) if row[3] is not None else None,
        "missing_share": float(row[4] or 0.0),
        "count": int(row[5] or 0),
    }


def _raw_analysis_metric_value(ctx: Any, metric: str, aggregation: str) -> float | None:
    """Resolve an uncapped total from the canonical master when audit totals are absent."""
    frame = getattr(ctx, "dashboard_frame", None)
    if not isinstance(frame, pd.DataFrame) or metric not in frame.columns:
        return None
    values = pd.to_numeric(frame[metric], errors="coerce")
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    if is_order_eligibility_applicable([str(column) for column in frame.columns], domain):
        status_column = next((
            str(column) for column in frame.columns
            if _normalized_name(column) in {"orderstatus", "orderstate", "status"}
        ), None)
        if status_column:
            eligible = ~frame[status_column].astype("string").str.strip().str.casefold().isin(
                {"canceled", "cancelled", "unavailable"}
            )
            values = values.loc[eligible]
    values = values.loc[values.map(lambda value: pd.notna(value) and math.isfinite(float(value)))]
    if values.empty:
        return 0.0
    if str(aggregation or "sum").casefold() in {"mean", "avg", "average"}:
        return float(values.mean())
    if str(aggregation or "sum").casefold() in {"sum", "total"}:
        return float(values.sum())
    return None


def _full_population_order_count(ctx: Any) -> dict[str, Any] | None:
    """Register the distinct eligible order/event key denominator matching analysis.fields.order."""
    source = _duckdb_source(ctx)
    if not source:
        return None
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
        candidates = _source_columns(ctx, connection, source)
        fields_order = getattr(getattr(ctx.analysis, "fields", None), "order", None)
        if fields_order and fields_order in candidates:
            column = fields_order
        else:
            order_columns = [
                col for col in candidates
                if re.search(r"order", _normalized_name(col))
                and re.search(r"(?:id|key|number)$", _normalized_name(col))
            ]
            if not order_columns:
                return None
            column = next((name for name in order_columns if _normalized_name(name) == "orderid"), order_columns[0])
        elig_applicable = is_order_eligibility_applicable(candidates, domain)
        status_column = (
            next((name for name in candidates if _normalized_name(name) in {"orderstatus", "orderstate", "status"}), None)
            if elig_applicable else None
        )
        eligibility = _eligibility_filter(candidates, domain=domain)
        where = f" WHERE {eligibility}" if eligibility else ""
        value = connection.execute(
            f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(column)} AS VARCHAR)), '')) "
            f"FROM {source}{where}"
        ).fetchone()[0]
    if value is None:
        return None
    col_label = entity_label(column) if _normalized_name(column) != "orderid" else "Orders"
    return {
        "label": f"Eligible {col_label}" if status_column else f"Distinct {col_label}",
        "value": int(value),
        "source_column": column,
        "aggregation": "count_distinct",
        "eligibility_column": status_column,
        "excluded_statuses": ["canceled", "cancelled", "unavailable"] if status_column else [],
    }


def _full_population_customer_count(ctx: Any) -> dict[str, Any] | None:
    """Resolve common customer/entity aliases, including hashed PII key columns."""
    source = _duckdb_source(ctx)
    if not source:
        return None
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
        candidates = _source_columns(ctx, connection, source)
        aliases = (
            "customeruniqueid", "hashedcustomeruniqueid", "customeruniqueidhash",
            "customerid", "hashedcustomerid", "customeridhash", "userid", "hasheduserid",
            "userid_hash", "accountid", "hashedaccountid", "accountidhash", "clientid",
            "hashedclientid", "clientidhash",
        )
        by_name = {_normalized_name(col): col for col in candidates}
        column = next((by_name[name] for name in aliases if name in by_name), None)
        if column is None:
            column = next((
                name for name in candidates
                if re.search(r"(?:customer|client|user|account|member|subscriber)(?:unique)?(?:id|key)$", _normalized_name(name))
            ), None)
        if not column:
            return None
        eligibility = _eligibility_filter(candidates, domain=domain)
        where = f" WHERE {eligibility}" if eligibility else ""
        value = connection.execute(
            f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(column)} AS VARCHAR)), '')) FROM {source}{where}"
        ).fetchone()[0]
    return {
        "label": "Unique Customers" if "customer" in _normalized_name(column) else "Unique Entities",
        "value": int(value or 0),
        "source_column": column,
        "aggregation": "count_distinct",
    }


def _normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _geo_column(frame: pd.DataFrame, dimensions: list[str]) -> str | None:
    candidates = [*dimensions, *[str(column) for column in frame.columns]]
    unique_candidates = [col for col in dict.fromkeys(candidates) if col in frame.columns]
    for column in unique_candidates:
        normalized = _normalized_name(column)
        if normalized in {"country", "countryname", "countrycode"}:
            return column
    for column in unique_candidates:
        normalized = _normalized_name(column)
        if re.search(r"(?:^|_)(?:customerstate|state|province|region|territory|market)$", normalized) or (
            normalized.endswith(("state", "region", "province"))
            and "seller" not in normalized
            and not pd.api.types.is_numeric_dtype(frame[column])
            and 2 <= int(frame[column].nunique(dropna=True)) <= 100
        ):
            return column
    return None


_country_column = _geo_column


def _resolve_geo_metadata(ctx: Any, dimension: str | None) -> dict[str, str]:
    """Resolve true geographic hierarchy level and human-readable share label."""
    if not dimension:
        return {"geo_level": "none", "geo_label": "Geographic Segment", "share_label": "Geographic Share"}
    try:
        sp_path = Path(getattr(ctx, "run_dir", "")) / "semantic_plan.json"
        if sp_path.is_file():
            sp = json.loads(sp_path.read_text(encoding="utf-8"))
            geo_raw = sp.get("geographic_columns")
            geo_items = (
                list(geo_raw.values())
                if isinstance(geo_raw, dict)
                else (geo_raw if isinstance(geo_raw, list) else [])
            )
            for item in geo_items:
                if isinstance(item, dict) and str(item.get("column") or "").casefold() == str(dimension).casefold():
                    lvl = str(item.get("level") or "region")
                    lbl = str(item.get("label") or str(dimension).replace("_", " ").title())
                    sh_lbl = str(item.get("share_label") or f"{lbl} Share")
                    return {"geo_level": lvl, "geo_label": lbl, "share_label": sh_lbl}
    except (OSError, ValueError, TypeError):
        pass
    try:
        from ..semantic_plan import classify_geo_column
        samples = (
            ctx.frame[dimension].dropna().astype(str).head(15).tolist()
            if getattr(ctx, "frame", None) is not None and dimension in ctx.frame.columns
            else []
        )
        classified = classify_geo_column(dimension, samples)
        if classified:
            return {
                "geo_level": classified["level"],
                "geo_label": classified["label"],
                "share_label": classified["share_label"],
            }
    except Exception:
        pass
    human = re.sub(r"[_\-]+", " ", str(dimension)).strip().title() or "Geographic Segment"
    lvl = "country" if _normalized_name(dimension) in {"country", "countryname", "countrycode"} else "region"
    return {"geo_level": lvl, "geo_label": human, "share_label": f"{human} Share"}


def _is_mixed_unconverted(ctx: Any) -> bool:
    totals = ((getattr(ctx, "audit", {}) or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    currency = getattr(ctx, "currency", None) or {}
    is_mixed = bool(totals.get("mixed_currency") or currency.get("mixed") or str(currency.get("code") or "").upper() == "MIXED")
    return is_mixed and not bool(totals.get("fx_converted", False))


def _has_nonempty_artifact(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return not pd.read_csv(path, nrows=3).dropna(how="all").empty
    except Exception:
        return False


def _geo_shares(ctx: Any, canonical_value: float | None) -> dict[str, Any]:
    frame = ctx.frame
    fields = ctx.analysis.fields
    metric = getattr(fields, "metric", None)
    dimension = _geo_column(frame, list(getattr(fields, "dims", []) or []))
    geo_meta = _resolve_geo_metadata(ctx, dimension)
    if _is_mixed_unconverted(ctx) and str(getattr(fields, "metric_agg", "sum") or "sum").casefold() == "sum":
        return {
            "dimension": dimension,
            "geo_level": geo_meta["geo_level"],
            "geo_label": geo_meta["geo_label"],
            "share_label": geo_meta["share_label"],
            "denominator": None,
            "grouped_total": None,
            "reconciliation_adjustments": [],
            "reconciled_total": None,
            "reconciles": None,
            "values": [],
            "mixed_currency_suppressed": True,
        }
    metric_ok_in_frame = bool(metric and metric in frame.columns)
    source = _duckdb_source(ctx)
    if (not metric or (not metric_ok_in_frame and not source)) or not dimension:
        return {
            "dimension": dimension,
            "geo_level": geo_meta["geo_level"],
            "geo_label": geo_meta["geo_label"],
            "share_label": geo_meta["share_label"],
            "denominator": canonical_value,
            "values": [],
            "reconciles": None,
        }
    aggregation = str(getattr(fields, "metric_agg", "sum") or "sum").casefold()
    if aggregation != "sum":
        # Country contribution shares only reconcile for additive measures. A
        # mean, rate, or score cannot be reconciled to its sum-by-country values.
        return {
            "dimension": dimension,
            "geo_level": geo_meta["geo_level"],
            "geo_label": geo_meta["geo_label"],
            "share_label": geo_meta["share_label"],
            "denominator": canonical_value,
            "grouped_total": None,
            "reconciliation_adjustments": [],
            "reconciled_total": None,
            "reconciles": None,
            "values": [],
        }

    records: list[dict[str, Any]] = []
    if source:
        metric_expr = _full_metric_expression(ctx, metric)
        dimension_expr = f"COALESCE(NULLIF(TRIM(CAST({qi(dimension)} AS VARCHAR)), ''), '(missing)')"
        domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
        with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
            source_cols = _source_columns(ctx, connection, source)
            if metric not in source_cols or dimension not in source_cols:
                return {
                    "dimension": dimension,
                    "geo_level": geo_meta["geo_level"],
                    "geo_label": geo_meta["geo_label"],
                    "share_label": geo_meta["share_label"],
                    "denominator": canonical_value,
                    "values": [],
                    "reconciles": None,
                }
            elig = _eligibility_filter(source_cols, domain=domain) or "TRUE"
            grouped_rows = connection.execute(
                f"SELECT {dimension_expr} AS label, COUNT(*) AS records, "
                f"SUM({metric_expr}) FILTER (WHERE {metric_expr} IS NOT NULL AND isfinite({metric_expr})) AS value "
                f"FROM {source} WHERE ({elig}) "
                f"GROUP BY 1 HAVING value IS NOT NULL ORDER BY ABS(value) DESC, label"
            ).fetchall()
        grouped_total_source = sum(float(value) for _name, _records, value in grouped_rows if value is not None)
        for country_label, row_count, raw_value in grouped_rows:
            amount = _cents(raw_value)
            share = round((amount / canonical_value * 100), 2) if amount is not None and canonical_value not in (None, 0) else None
            records.append({"label": str(country_label), "value": amount, "share_pct": share, "records": int(row_count or 0)})
    else:
        values = pd.to_numeric(frame[metric], errors="coerce").replace(
            [float("inf"), float("-inf")], pd.NA
        )
        labels = frame[dimension].astype("string").fillna("(missing)").replace("", "(missing)")
        grouped = values.groupby(labels, dropna=False).sum(min_count=1).dropna()
        record_counts = labels.value_counts(dropna=False)
        grouped_total_source = float(grouped.sum()) if not grouped.empty else 0.0
        for country_label, raw_value in grouped.items():
            amount = _cents(raw_value)
            share = round((amount / canonical_value * 100), 2) if amount is not None and canonical_value not in (None, 0) else None
            records.append({
                "label": str(country_label), "value": amount, "share_pct": share,
                "records": int(record_counts.get(country_label, 0)),
            })
    denominator = canonical_value if canonical_value is not None else _cents(grouped_total_source)
    if canonical_value is None:
        for item in records:
            item["share_pct"] = round(item["value"] / denominator * 100, 2) if item["value"] is not None and denominator not in (None, 0) else None
    records.sort(key=lambda item: (item["value"] is not None, abs(item["value"] or 0)), reverse=True)
    grouped_total = _cents(sum(item["value"] or 0.0 for item in records))
    reconciliation = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    adjustment = _cents((denominator or 0.0) - (grouped_total or 0.0)) if denominator is not None else None
    unmatched = _cents(reconciliation.get("unmatched_returns_value"))
    before_credits = _cents(reconciliation.get("net_revenue_value"))
    adjustment_is_explained = (
        adjustment is not None
        and unmatched is not None
        and before_credits is not None
        and abs((grouped_total or 0.0) - before_credits) <= 0.01
        and abs(adjustment + unmatched) <= 0.01
    )
    adj_unit_name = geo_meta["geo_label"].lower() if geo_meta["geo_level"] != "none" else "geographic segment"
    adjustments = ([{
        "label": f"Unmatched merchandise credits (not attributed to a {adj_unit_name})",
        "value": adjustment,
        "reason": f"The bridge deducts unmatched credits from canonical revenue; the source evidence does not support assigning those credits to a {adj_unit_name}.",
    }] if adjustment_is_explained and adjustment not in (None, 0) else [])
    reconciled_total = _cents((grouped_total or 0.0) + sum(item["value"] or 0.0 for item in adjustments))
    rounding_tol = max(0.01, len(records) * 0.005) if records else 0.01
    reconciles = (abs(reconciled_total - denominator) <= rounding_tol) if denominator is not None else None
    return {
        "dimension": dimension,
        "geo_level": geo_meta["geo_level"],
        "geo_label": geo_meta["geo_label"],
        "share_label": geo_meta["share_label"],
        "denominator": denominator,
        "grouped_total": grouped_total,
        "reconciliation_adjustments": adjustments,
        "reconciled_total": reconciled_total,
        "reconciles": reconciles,
        "values": records,
    }


def _periods(ctx: Any) -> dict[str, Any]:
    from ..yoy import (
        fiscal_month_index,
        fiscal_quarter_label,
        fiscal_year_label,
        fiscal_year_number,
        month_span_label,
    )
    from ..business_definitions import fiscal_calendar_description

    candidate = getattr(ctx.analysis, "timeseries", {})
    timeseries = candidate if isinstance(candidate, dict) else {}
    series = timeseries.get("series")
    rows: list[dict[str, Any]] = []
    source = _duckdb_source(ctx)
    date = getattr(ctx.analysis.fields, "date", None)
    metric = getattr(ctx.analysis.fields, "metric", None)
    grain = str(timeseries.get("grain") or "M")
    aggregation = str(getattr(ctx.analysis.fields, "metric_agg", "sum") or "sum").casefold()
    biz_defs = ((getattr(ctx, "audit", {}) or {}).get("business_definitions") or {}).get("definitions") or {}
    fiscal_start_month = int(biz_defs.get("fiscal_year_start_month") or 1)
    if fiscal_start_month == 1 and isinstance(getattr(ctx.analysis, "hints", None), dict):
        fiscal_start_month = int((ctx.analysis.hints or {}).get("fiscal_year_start_month") or 1)
    if fiscal_start_month == 1 and getattr(ctx, "run_dir", None):
        bd_path = Path(ctx.run_dir) / "business_definitions.json"
        if bd_path.is_file():
            try:
                bd_doc = json.loads(bd_path.read_text(encoding="utf-8"))
                fiscal_start_month = int(((bd_doc.get("definitions") or bd_doc) if isinstance(bd_doc, dict) else {}).get("fiscal_year_start_month") or 1)
            except (OSError, ValueError, TypeError):
                pass
    fiscal_start_month = max(1, min(12, int(fiscal_start_month or 1)))
    fiscal_calendar = fiscal_calendar_description(fiscal_start_month)
    if _is_mixed_unconverted(ctx) and aggregation == "sum":
        obs_start = None
        obs_end = None
        if source and date and date in ctx.frame.columns:
            import duckdb
            date_col = qi(date)
            d_expr = f"CAST({date_col} AS TIMESTAMP)" if pd.api.types.is_datetime64_any_dtype(ctx.frame[date].dtype) else f"TRY_CAST({date_col} AS TIMESTAMP)"
            domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
            elig = _eligibility_filter([str(c) for c in ctx.frame.columns], domain=domain) or "TRUE"
            with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as conn:
                mn, mx = conn.execute(f"SELECT MIN({d_expr}), MAX({d_expr}) FROM {source} WHERE {d_expr} IS NOT NULL AND ({elig})").fetchone()
                obs_start = mn.isoformat() if hasattr(mn, "isoformat") else (str(mn) if mn is not None else None)
                obs_end = mx.isoformat() if hasattr(mx, "isoformat") else (str(mx) if mx is not None else None)
        return {
            "grain": str(timeseries.get("grain_name") or timeseries.get("grain") or ""),
            "fiscal_year_start_month": fiscal_start_month,
            "fiscal_calendar": fiscal_calendar,
            "values": [],
            "latest_period": None,
            "latest_period_label": None,
            "latest_observed_period": None,
            "incomplete_trailing_periods": [],
            "observation_start": obs_start,
            "observation_end": obs_end,
            "mixed_currency": True,
        }
    if source and date:
        date_column = qi(date)
        if date in ctx.frame.columns and pd.api.types.is_datetime64_any_dtype(ctx.frame[date].dtype):
            date_expr = f"CAST({date_column} AS TIMESTAMP)"
        else:
            date_expr = f"TRY_CAST({date_column} AS TIMESTAMP)"
        grain_units = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}
        unit = grain_units.get(grain.upper(), "month")
        period_expr = f"DATE_TRUNC('{unit}', {date_expr})"
        domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
        undated_value: float | None = 0.0
        undated_records = 0
        period_rows: list[Any] = []
        with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as connection:
            source_cols = _source_columns(ctx, connection, source)
            if date not in source_cols:
                source_cols = []
            eligible_rows = _eligibility_filter(source_cols, domain=domain) or "TRUE"
            if metric and metric in source_cols:
                metric_expr = _full_metric_expression(ctx, metric)
                finite = f"{metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE))"
                aggregate_fn = "AVG" if aggregation == "mean" else "SUM"
                aggregate_value = f"{aggregate_fn}({metric_expr}) FILTER (WHERE ({eligible_rows}) AND ({finite}))"
                aggregate = aggregate_value if aggregation in {"mean", "avg", "average"} else (
                    f"CASE WHEN COUNT(*) FILTER (WHERE {eligible_rows}) = 0 THEN 0.0 "
                    f"ELSE {aggregate_value} END"
                )
            else:
                aggregate = f"COUNT(*) FILTER (WHERE {eligible_rows})"
            if source_cols:
                period_rows = connection.execute(
                    f"SELECT {period_expr} AS period_start, {aggregate} AS value, "
                    f"COUNT(*) FILTER (WHERE {eligible_rows}) AS records, COUNT(*) AS source_records, "
                    f"MIN({date_expr}) AS observed_start, MAX({date_expr}) AS observed_end, "
                    f"MAX(EXTRACT(DAY FROM {date_expr})) AS max_day, "
                    f"COUNT(DISTINCT CAST({date_expr} AS DATE)) FILTER (WHERE {eligible_rows}) AS active_days "
                    f"FROM {source} WHERE {date_expr} IS NOT NULL GROUP BY 1 ORDER BY 1"
                ).fetchall()
                undated_row = connection.execute(
                    f"SELECT {aggregate}, COUNT(*) FILTER (WHERE {eligible_rows}) "
                    f"FROM {source} WHERE {date_expr} IS NULL"
                ).fetchone()
                if undated_row:
                    undated_value = _cents(undated_row[0]) if undated_row[0] is not None else 0.0
                    undated_records = int(undated_row[1] or 0)
        raw_periods: list[dict[str, Any]] = []
        for period_start, raw_value, record_count, source_record_count, observed_start, observed_end, max_day, active_days in period_rows:
            period_text = str(pd.Period(pd.Timestamp(period_start), freq=grain))
            raw_periods.append({
                "period": period_text,
                "value": _cents(raw_value),
                "records": int(record_count or 0),
                "source_records": int(source_record_count or 0),
                "observed_start": pd.Timestamp(observed_start).isoformat() if observed_start is not None else None,
                "observed_end": pd.Timestamp(observed_end).isoformat() if observed_end is not None else None,
                "max_day": int(max_day) if max_day is not None else None,
                "active_days": int(active_days or 0),
                "status": "complete",
            })
        sparse_periods: set[str] = set()
        if raw_periods:
            indexed = {item["period"]: item for item in raw_periods}
            dense_periods = pd.period_range(raw_periods[0]["period"], raw_periods[-1]["period"], freq=grain)
            raw_periods = [indexed.get(str(period), {
                "period": str(period), "value": 0.0 if aggregation in {"sum", "count"} else None,
                "records": 0, "source_records": 0, "observed_start": None,
                "observed_end": None, "max_day": None, "active_days": 0, "status": "complete",
            }) for period in dense_periods]
            low_volume_flags, _reasons = detect_boundary_cutoffs(
                [item["period"] for item in raw_periods], [item["records"] for item in raw_periods],
                threshold=0.15, baseline_periods=6, baseline_median=True, trailing_only=False,
                active_days=[item["active_days"] for item in raw_periods],
                detect_interior_sparse=(grain.upper() == "M"),
            )
            calendar_cutoffs: list[bool] = []
            for index, item in enumerate(raw_periods):
                period = pd.Period(item["period"], freq=grain)
                calendar_cutoff = (
                    (index == 0 and item.get("observed_start") is not None and pd.Timestamp(item["observed_start"]).day > 3)
                    or (index == len(raw_periods) - 1 and item.get("observed_end") is not None
                        and pd.Timestamp(item["observed_end"]).day < period.days_in_month - 2)
                ) if grain.upper() == "M" else False
                calendar_cutoffs.append(calendar_cutoff)
            # A partial final calendar month makes a contiguous low-volume tail
            # unreliable too. Extend the cutoff only across the tail flagged by
            # the boundary detector; sparse ramp-up at the beginning remains sparse.
            trailing_cutoffs: set[int] = set()
            if calendar_cutoffs and calendar_cutoffs[-1]:
                cursor = len(raw_periods) - 1
                while cursor >= 0 and (calendar_cutoffs[cursor] or low_volume_flags[cursor]):
                    trailing_cutoffs.add(cursor)
                    cursor -= 1
            for index, item in enumerate(raw_periods):
                calendar_cutoff = index in trailing_cutoffs or calendar_cutoffs[index]
                if calendar_cutoff:
                    item["status"] = "incomplete"
                elif low_volume_flags[index]:
                    item["status"] = "sparse"
                    sparse_periods.add(item["period"])
                elif item["records"] == 0:
                    item["status"] = "no_observations"
        for item in raw_periods:
            item["excluded_from_growth"] = item["status"] != "complete"
            status_label = {
                "sparse": "Sparse / Cutoff Period",
                "incomplete": "Incomplete / Cutoff Period",
                "no_observations": "No observations",
                "complete": "Complete",
            }[item["status"]]
            item["period_status"] = status_label
            item["label"] = f"{item['period']} ({status_label.casefold()})"
            rows.append(item)
        for index, item in enumerate(rows):
            if item["status"] != "complete":
                item["mom_growth_pct"] = None
                item["yoy_growth_pct"] = None
                continue
            period = pd.Period(item["period"], freq=grain)
            if grain.upper() in {"M", "Q"}:
                p_month = period.month if grain.upper() == "M" else ((period.quarter - 1) * 3 + 1)
                item["fiscal_year"] = fiscal_year_label(period.year, p_month, fiscal_start_month, short=True)
                item["fiscal_quarter"] = fiscal_quarter_label(period.year, p_month, fiscal_start_month)
            previous = next((row for row in rows if row["period"] == str(period - 1) and row["status"] == "complete"), None)
            year_ago = next((row for row in rows if row["period"] == str(period - {"M": 12, "W": 52, "D": 365, "Q": 4, "Y": 1, "A": 1}.get(grain.upper(), 0)) and row["status"] == "complete"), None)
            item["mom_growth_pct"] = round((item["value"] / previous["value"] - 1) * 100, 4) if previous and previous.get("value") not in (None, 0) and item.get("value") is not None else None
            item["yoy_growth_pct"] = round((item["value"] / year_ago["value"] - 1) * 100, 4) if year_ago and year_ago.get("value") not in (None, 0) and item.get("value") is not None else None
        for item in rows:
            if "fiscal_year" not in item and grain.upper() in {"M", "Q"}:
                try:
                    period = pd.Period(item["period"], freq=grain)
                    p_month = period.month if grain.upper() == "M" else ((period.quarter - 1) * 3 + 1)
                    item["fiscal_year"] = fiscal_year_label(period.year, p_month, fiscal_start_month, short=True)
                    item["fiscal_quarter"] = fiscal_quarter_label(period.year, p_month, fiscal_start_month)
                except Exception:
                    pass
        latest_observed = rows[-1] if rows else None
        latest = next((item for item in reversed(rows) if item["status"] == "complete"), None)
        mom = None
        mom_period = None
        if latest is not None:
            prior_period = str(pd.Period(latest["period"], freq=grain) - 1)
            prior = next((item for item in rows if item["period"] == prior_period and item["status"] == "complete"), None)
            if prior is not None and prior.get("value") not in (None, 0) and latest.get("value") is not None:
                mom = latest["value"] / prior["value"] - 1
                mom_period = prior_period
        yoy = None
        yoy_period = None
        if latest is not None:
            shift = {"M": 12, "W": 52, "D": 365, "Q": 4, "Y": 1, "A": 1}.get(grain.upper())
            if shift:
                prior_period = str(pd.Period(latest["period"], freq=grain) - shift)
                prior = next((item for item in rows if item["period"] == prior_period and item["status"] == "complete"), None)
                if prior is not None and prior.get("value") not in (None, 0) and latest.get("value") is not None:
                    yoy = latest["value"] / prior["value"] - 1
                    yoy_period = prior_period
        ytd_lfl_yoy = None
        ytd_lfl_label = None
        if grain.upper() == "M":
            complete_fy_ym: dict[tuple[int, int], tuple[int, float]] = {}
            for item in rows:
                if item.get("status") == "complete" and item.get("value") is not None:
                    per = pd.Period(item["period"], freq="M")
                    fy_num = fiscal_year_number(per.year, per.month, fiscal_start_month)
                    fm_idx = fiscal_month_index(per.month, fiscal_start_month)
                    complete_fy_ym[(fy_num, fm_idx)] = (per.month, float(item["value"]))
            fyears_available = sorted({fy for fy, _ in complete_fy_ym})
            if len(fyears_available) >= 2 and fyears_available[-1] - fyears_available[-2] == 1:
                ly, py = fyears_available[-1], fyears_available[-2]
                common_fms = sorted({fm for (fy, fm) in complete_fy_ym if fy == ly} & {fm for (fy, fm) in complete_fy_ym if fy == py})
                if common_fms:
                    common_cal_months = [complete_fy_ym[(ly, fm)][0] for fm in common_fms]
                    ly_tot = sum(complete_fy_ym[(ly, fm)][1] for fm in common_fms)
                    py_tot = sum(complete_fy_ym[(py, fm)][1] for fm in common_fms)
                    if py_tot:
                        ytd_lfl_yoy = round((ly_tot / py_tot - 1) * 100, 4)
                        span_txt = month_span_label(common_cal_months, fiscal_start_month)
                        py_lbl = fiscal_year_label(py, None, fiscal_start_month, short=True) if fiscal_start_month != 1 else str(py)
                        ly_lbl = fiscal_year_label(ly, None, fiscal_start_month, short=True) if fiscal_start_month != 1 else str(ly)
                        ytd_lfl_label = f"{span_txt} {py_lbl} vs {span_txt} {ly_lbl}"
        fiscal_buckets: dict[str, dict[str, Any]] = {}
        for item in rows:
            fy_lbl = item.get("fiscal_year")
            if fy_lbl and item.get("status") == "complete":
                bkt = fiscal_buckets.setdefault(fy_lbl, {"fiscal_year": fy_lbl, "value": 0.0, "records": 0, "months": 0})
                if item.get("value") is not None:
                    bkt["value"] = round(float(bkt["value"]) + float(item["value"]), 2)
                bkt["records"] += int(item.get("records") or 0)
                bkt["months"] += 1
        fiscal_summary = list(fiscal_buckets.values())
        return {
            "grain": str(timeseries.get("grain_name") or timeseries.get("grain") or ""),
            "fiscal_year_start_month": fiscal_start_month,
            "fiscal_calendar": fiscal_calendar,
            "fiscal_summary": fiscal_summary,
            "values": rows,
            "latest_period": latest,
            "latest_period_label": latest["label"] if latest else None,
            "latest_observed_period": latest_observed,
            "incomplete_trailing_periods": sorted(sparse_periods | {item["period"] for item in rows if item["status"] == "incomplete"}),
            "observation_start": next((item["observed_start"] for item in rows if item.get("observed_start")), None),
            "observation_end": next((item["observed_end"] for item in reversed(rows) if item.get("observed_end")), None),
            "mom_growth_pct": round(mom * 100, 4) if mom is not None else None,
            "mom_comparison_period": mom_period,
            "yoy_growth_pct": round(yoy * 100, 4) if yoy is not None else None,
            "yoy_comparison_period": yoy_period,
            "yoy_definition": (
                f"Latest-Complete-Month YoY ({latest['period']} vs {yoy_period})"
                + (f" [{latest.get('fiscal_year')}]" if fiscal_start_month != 1 and latest.get("fiscal_year") else "")
                if yoy is not None and latest else None
            ),
            "ytd_lfl_yoy_growth_pct": ytd_lfl_yoy,
            "ytd_lfl_comparison": ytd_lfl_label,
            "ytd_lfl_definition": (
                f"FY YTD Like-for-Like YoY ({ytd_lfl_label})"
                if fiscal_start_month != 1 and ytd_lfl_label
                else (f"YTD Like-for-Like YoY ({ytd_lfl_label})" if ytd_lfl_label else None)
            ),
            "undated_value": undated_value,
            "undated_records": undated_records,
        }
    if isinstance(series, pd.DataFrame) and not series.empty and "value" in series.columns:
        for period, row in series.iterrows():
            partial = bool(row.get("partial", row.get("excluded_from_growth", False)))
            period_text = str(period)
            rows.append({
                "period": period_text,
                "value": _cents(row.get("value")),
                "status": "incomplete" if partial else "complete",
                "period_status": "Incomplete / Cutoff Period" if partial else "Complete",
                "excluded_from_growth": partial,
                "label": f"{period_text} ({'incomplete' if partial else 'complete'})",
            })
    latest_observed = rows[-1] if rows else None
    latest = next((item for item in reversed(rows) if item["status"] == "complete"), None)
    return {
        "grain": str(timeseries.get("grain_name") or timeseries.get("grain") or ""),
        "values": rows,
        "latest_period": latest,
        "latest_period_label": latest["label"] if latest else None,
        "latest_observed_period": latest_observed,
        "incomplete_trailing_periods": [item["period"] for item in rows if item["status"] == "incomplete"],
    }


def _bridge(ctx: Any) -> dict[str, Any]:
    totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    source = totals.get("revenue_bridge") or []
    steps = []
    for item in source:
        if not isinstance(item, dict):
            continue
        steps.append({
            **item,
            "amount": _cents(item.get("amount")),
            "running_total": _cents(item.get("running_total")),
        })
    return {
        "steps": steps,
        "foots": bool(totals.get("revenue_bridge_foots", False)),
        "difference": _cents(totals.get("revenue_bridge_difference")),
    }


def _apply_canonical_count_kpis(ctx: Any, registry: dict[str, Any]) -> None:
    """Make package KPI consumers display the registry's order and entity denominators."""
    kpis = getattr(ctx.analysis, "kpis", None)
    if not isinstance(kpis, list):
        return
    for registry_key, aliases, grain in (
        ("canonical_orders", {"orders", "totalorders", "uniqueorders", "ordercount", "distinctorders", "eligibleorders", "records"}, "order"),
        ("canonical_customers", {"customers", "uniquecustomers", "totalcustomers", "customercount", "distinctcustomers", "uniqueentities"}, "entity"),
    ):
        canonical = registry.get(registry_key) or {}
        value = canonical.get("value")
        if value is None or (registry_key == "canonical_customers" and int(value) == 0):
            continue
        matching = [
            item for item in kpis
            if re.sub(r"[^a-z0-9]", "", str(item.get("key") or "").casefold()) in aliases
            or re.sub(r"[^a-z0-9]", "", str(item.get("name") or "").casefold()) in aliases
        ]
        if not matching:
            matching = [{"key": registry_key, "name": canonical.get("label") or "Count", "source_columns": ""}]
            kpis.append(matching[0])
        for item in matching:
            key_norm = re.sub(r"[^a-z0-9]", "", str(item.get("key") or "").casefold())
            keep_records_label = (key_norm == "records" and str(item.get("name") or "").startswith("Total "))
            item.update({
                "name": str(item.get("name")) if keep_records_label else str(canonical.get("label") or item.get("name") or "Count"),
                "value": int(value),
                "display": f"{int(value):,}",
                "unit": "count",
                "grain": grain,
                "formula": f"COUNT(DISTINCT {canonical.get('source_column')})",
                "source_columns": canonical.get("source_column", ""),
                "definition": (
                    "Distinct non-cancelled and non-unavailable orders from the full source population."
                    if registry_key == "canonical_orders" and canonical.get("eligibility_column")
                    else "Distinct eligible keys from the full source population."
                    if registry_key == "canonical_orders"
                    else "Distinct identified customer/entity keys from the full source population."
                ),
            })
    canonical_rows_count = (registry.get("canonical_rows") or {}).get("value")
    if canonical_rows_count is not None:
        for item in kpis:
            if str(item.get("key") or "").casefold() == "total_rows":
                item["value"] = int(canonical_rows_count)
                item["display"] = f"{int(canonical_rows_count):,}"
                item["definition"] = "Total eligible rows in the full source population."
    if not (registry.get("canonical_orders") or {}).get("value") and getattr(ctx.analysis, "sampled", False):
        source_rows = int(canonical_rows_count or getattr(ctx, "source_row_count", 0) or 0)
        if source_rows > len(ctx.frame):
            for item in kpis:
                if str(item.get("key") or "").casefold() == "records":
                    item["value"] = source_rows
                    item["display"] = f"{source_rows:,}"
                    item["definition"] = "Total eligible rows in the full source population (detailed diagnostics sampled)."


def _apply_canonical_revenue_kpis(ctx: Any, registry: dict[str, Any]) -> None:
    """Keep sampled headline metric total and distribution KPIs aligned with full DuckDB results."""
    kpis = getattr(ctx.analysis, "kpis", None)
    canonical = registry.get("canonical_revenue") or {}
    canonical_value = canonical.get("value")
    if not isinstance(kpis, list) or canonical_value is None:
        return
    source_row_count = int(getattr(ctx, "source_row_count", len(ctx.frame)) or 0)
    if not (getattr(ctx.analysis, "sampled", False) or source_row_count > len(ctx.frame)):
        return
    from .engine import fmt_num, fmt_pct

    canonical_float = float(canonical_value)
    fields = getattr(ctx.analysis, "fields", None)
    metric = getattr(fields, "metric", None)
    stats = _full_population_metric_stats(ctx, metric) if metric else None
    canonical_orders = (registry.get("canonical_orders") or {}).get("value")
    profit_col = getattr(fields, "profit", None)
    cost_col = getattr(fields, "cost", None)
    full_margin: float | None = None
    source = _duckdb_source(ctx)
    if source and metric and (profit_col or cost_col):
        domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
        m_expr = _full_metric_expression(ctx, metric)
        with open_duckdb_connection(temp_directory=_ctx_spill_base(ctx), preserve_insertion_order=False) as conn:
            source_cols = _source_columns(ctx, conn, source)
            elig = _eligibility_filter(source_cols, domain=domain)
            where = f" WHERE {elig}" if elig else ""
            if profit_col and profit_col in source_cols and profit_col != metric:
                p_expr = _full_metric_expression(ctx, profit_col)
                row = conn.execute(f"SELECT SUM({p_expr}) / NULLIF(SUM({m_expr}), 0) FROM {source}{where}").fetchone()
                if row and row[0] is not None and math.isfinite(float(row[0])):
                    full_margin = float(row[0])
            elif cost_col and cost_col in source_cols and cost_col != metric:
                c_expr = _full_metric_expression(ctx, cost_col)
                row = conn.execute(f"SELECT (SUM({m_expr}) - SUM({c_expr})) / NULLIF(SUM({m_expr}), 0) FROM {source}{where}").fetchone()
                if row and row[0] is not None and math.isfinite(float(row[0])):
                    full_margin = float(row[0])
    for item in kpis:
        key = item.get("key")
        if key in {"metric_total", "total_gmv"}:
            item["value"] = canonical_float
            item["display"] = fmt_num(canonical_float)
        elif key == "avg_order_value" and stats and stats.get("sum") is not None:
            denom = int(canonical_orders) if canonical_orders else int(stats.get("count") or 0)
            if denom > 0:
                aov = float(stats["sum"]) / denom
                item["value"] = aov
                item["display"] = fmt_num(aov)
        elif key == "avg_per_record" and stats and stats.get("mean") is not None:
            item["value"] = stats["mean"]
            item["display"] = fmt_num(stats["mean"])
        elif key == "median" and stats and stats.get("median") is not None:
            item["value"] = stats["median"]
            item["display"] = fmt_num(stats["median"])
        elif key == "p90" and stats and stats.get("p90") is not None:
            item["value"] = stats["p90"]
            item["display"] = fmt_num(stats["p90"])
        elif key == "metric_missing" and stats is not None:
            item["value"] = stats["missing_share"]
            item["display"] = fmt_pct(stats["missing_share"])
        elif key == "margin" and full_margin is not None:
            item["value"] = full_margin
            item["display"] = fmt_pct(full_margin)


def _apply_canonical_period_kpis(ctx: Any, registry: dict[str, Any]) -> None:
    """Keep headline growth KPIs aligned with the full-population period registry."""
    periods = registry.get("periods") or {}
    timeseries = getattr(ctx.analysis, "timeseries", None)
    if isinstance(timeseries, dict):
        period_rows = periods.get("values") or []
        if period_rows:
            grain = str(timeseries.get("grain") or "M")
            index = pd.PeriodIndex([str(item["period"]) for item in period_rows], freq=grain)
            values = pd.Series([item.get("value") for item in period_rows], index=index, dtype="float64")
            records = pd.Series([item.get("records", 0) for item in period_rows], index=index, dtype="float64")
            excluded = pd.Series([bool(item.get("excluded_from_growth")) for item in period_rows], index=index, dtype=bool)
            canonical_series = pd.DataFrame({
                "value": values,
                "records": records,
                "avg_per_record": values.div(records.replace(0, pd.NA)),
                "partial": excluded,
                "cutoff_reason": [item.get("period_status", "") for item in period_rows],
                "period_status": [item.get("period_status", "Complete") for item in period_rows],
                "excluded_from_growth": excluded,
                "excluded_from_anomaly": excluded,
                "mom_pct": [float(item["mom_growth_pct"]) / 100.0 if item.get("mom_growth_pct") is not None else None for item in period_rows],
                "yoy_pct": [float(item["yoy_growth_pct"]) / 100.0 if item.get("yoy_growth_pct") is not None else None for item in period_rows],
            }, index=index)
            canonical_series["ma3"] = canonical_series["value"].where(~excluded).rolling(3, min_periods=3).mean()
            timeseries["series"] = canonical_series
            timeseries["n_periods"] = len(canonical_series)
            timeseries["n_complete"] = int((~excluded).sum())
        latest = periods.get("latest_period") or {}
        if latest.get("period"):
            timeseries["latest_period"] = latest["period"]
            timeseries["latest_value"] = latest.get("value")
        for metric, registry_key in (("mom", "mom_growth_pct"), ("yoy", "yoy_growth_pct")):
            value = periods.get(registry_key)
            if value is not None:
                timeseries[metric] = float(value) / 100.0
        if periods.get("yoy_comparison_period"):
            timeseries["yoy_comparison_period"] = periods["yoy_comparison_period"]
    from agent.unit_semantics import period_change_metadata

    for metric, registry_key, metric_key in (
        ("mom", "mom_growth_pct", "mom"),
        ("yoy", "yoy_growth_pct", "yoy"),
    ):
        value = periods.get(registry_key)
        if value is None:
            continue
        kpi = next((item for item in getattr(ctx.analysis, "kpis", []) if item.get("key") == metric_key), None)
        if kpi is not None:
            kpi["value"] = float(value) / 100.0
            kpi["display"] = fmt_pct(float(value) / 100.0, signed=True)
            kpi["unit"] = "percent"
            if metric == "mom":
                _p_name, _p_tag, _p_def = period_change_metadata(
                    periods.get("grain") or "Month",
                    (periods.get("latest_period") or {}).get("period"),
                    periods.get("mom_comparison_period"),
                )
                kpi["name"] = _p_name
                kpi["definition"] = _p_def
            else:
                kpi["definition"] = (
                    f"Latest complete period versus the same period one year earlier ({periods.get('yoy_comparison_period')}); this is single-period YoY."
                )


def build_metrics_registry(ctx: Any) -> dict[str, Any]:
    """Create the one run-level source for headline, country, period, and bridge metrics."""
    reconciliation = (ctx.audit or {}).get("dataset_reconciliation") or {}
    totals = reconciliation.get("metric_totals") or {}
    metric = ctx.analysis.fields.metric
    aggregation = str(getattr(ctx.analysis.fields, "metric_agg", "sum") or "sum")
    currency = ctx.currency or {}
    mixed_currency = bool(
        totals.get("mixed_currency")
        or currency.get("mixed")
        or str(currency.get("code") or "").upper() == "MIXED"
    )
    fx_converted = bool(totals.get("fx_converted", False))
    mixed_unconverted = mixed_currency and not fx_converted
    if mixed_unconverted and aggregation.casefold() in {"sum", "total"}:
        canonical_value = None
    else:
        raw_value = totals.get("primary_revenue_value")
        if raw_value is None:
            raw_value = _full_population_metric_value(ctx, metric, aggregation) if metric else None
        if raw_value is None:
            raw_value = _raw_analysis_metric_value(ctx, metric, aggregation)
        if raw_value is None:
            raw_value = next(
                (item.get("value") for item in ctx.analysis.kpis if item.get("key") in {"metric_total", "total_gmv"}),
                None,
            )
        source_row_count = int(getattr(ctx, "source_row_count", len(ctx.frame)) or 0)
        sampled_frame = bool(getattr(ctx.analysis, "sampled", False)) or source_row_count > len(ctx.frame)
        full_value = _full_population_metric_value(ctx, metric, aggregation) if metric and sampled_frame else None
        if full_value is not None:
            raw_value = full_value
        canonical_value = _cents(raw_value)
    raw_label = str(totals.get("primary_revenue_label") or "").strip()
    if raw_label in {"", "Primary Metric", "primary metric"}:
        resolved_label = label(metric) if metric else "Primary Metric"
    else:
        resolved_label = raw_label
    geo_shares = _geo_shares(ctx, canonical_value)
    def _currency_tokens(raw_val: Any) -> list[str]:
        if isinstance(raw_val, str):
            return [tok.strip().upper() for tok in raw_val.split(",") if tok.strip()]
        if isinstance(raw_val, (list, tuple, set)):
            out: list[str] = []
            for item in raw_val:
                if isinstance(item, str):
                    out.extend(tok.strip().upper() for tok in item.split(",") if tok.strip())
                elif item:
                    out.append(str(item).strip().upper())
            return out
        return []

    currencies = list(dict.fromkeys([
        *_currency_tokens(totals.get("currencies")),
        *_currency_tokens(currency.get("currencies")),
    ]))
    currency_partitions = list(totals.get("currency_partitions") or [])
    mixed_currency_warnings = (
        [
            f"Mixed unconverted currencies ({', '.join(currencies) or 'multiple'}) detected; "
            "cross-currency headline sum suppressed and partitioned strictly by currency."
        ]
        if mixed_unconverted
        else []
    )
    registry = {
        "version": 1,
        "mixed_currency": mixed_currency,
        "fx_converted": fx_converted,
        "currencies": currencies,
        "currency_partitions": currency_partitions,
        "mixed_currency_warnings": mixed_currency_warnings,
        "canonical_revenue": {
            "label": resolved_label,
            "value": canonical_value,
            "source_column": totals.get("metric_column") or metric,
            "aggregation": aggregation,
            "currency_code": None if mixed_unconverted else currency.get("code"),
            "currency_symbol": None if mixed_unconverted else currency.get("symbol"),
            "mixed_currency_partitioned": mixed_unconverted,
        },
        "geo_shares": geo_shares,
        # Backward-compatible schema alias for downstream consumers expecting country_shares
        "country_shares": geo_shares,
        "periods": _periods(ctx),
        "revenue_bridge": _bridge(ctx),
    }
    canonical_orders = _full_population_order_count(ctx)
    if canonical_orders is not None:
        registry["canonical_orders"] = canonical_orders
    full_row_count = _full_population_row_count(ctx)
    if full_row_count is not None:
        registry["canonical_rows"] = {
            "label": "Total Eligible Rows",
            "value": int(full_row_count),
            "source_column": "*",
            "aggregation": "count",
        }
    canonical_customers = _full_population_customer_count(ctx)
    if canonical_customers is not None:
        registry["canonical_customers"] = canonical_customers
    _apply_canonical_count_kpis(ctx, registry)
    _apply_canonical_revenue_kpis(ctx, registry)
    _apply_canonical_period_kpis(ctx, registry)
    kpis_list = getattr(ctx.analysis, "kpis", None) or []
    margin_kpi = next((item for item in kpis_list if item.get("key") == "margin"), None)
    freight_ratio_kpi = next((item for item in kpis_list if item.get("key") == "freight_to_revenue"), None)
    registry["profit_margin"] = (
        {
            "available": True,
            "value": round(float(margin_kpi["value"]) * 100, 4) if margin_kpi.get("value") is not None else None,
            "ratio": float(margin_kpi["value"]) if margin_kpi.get("value") is not None else None,
            "source_columns": margin_kpi.get("source_columns"),
        }
        if margin_kpi is not None
        else None
    )
    if freight_ratio_kpi is not None and freight_ratio_kpi.get("value") is not None:
        registry["freight_to_revenue_ratio"] = {
            "label": freight_ratio_kpi.get("name") or "Freight-to-Revenue Ratio",
            "ratio": round(float(freight_ratio_kpi["value"]), 6),
            "pct": round(float(freight_ratio_kpi["value"]) * 100, 4),
            "source_columns": freight_ratio_kpi.get("source_columns"),
        }
    domain_analysis = dict((ctx.audit or {}).get("domain_analysis") or {})
    if not domain_analysis and getattr(ctx, "run_dir", None):
        _sum_path = Path(ctx.run_dir) / "analysis_summary.json"
        if _sum_path.is_file():
            try:
                _sum_doc = json.loads(_sum_path.read_text(encoding="utf-8"))
                if isinstance(_sum_doc, dict) and isinstance(_sum_doc.get("domain_analysis"), dict):
                    domain_analysis = dict(_sum_doc["domain_analysis"])
            except (OSError, ValueError, TypeError):
                pass
    from ..domains.legacy_olist_adapter import legacy_domain_registry_kpis
    domain_kpis = legacy_domain_registry_kpis(domain_analysis.get("kpis") or {})
    domain_tests = list(domain_analysis.get("statistical_tests") or [])
    if not domain_tests and getattr(ctx, "run_dir", None):
        _drv_path = Path(ctx.run_dir) / "delivery_driver_analysis.json"
        if _drv_path.is_file():
            try:
                _drv_doc = json.loads(_drv_path.read_text(encoding="utf-8"))
                if isinstance(_drv_doc, dict) and isinstance(_drv_doc.get("statistical_tests"), list):
                    domain_tests = list(_drv_doc["statistical_tests"])
            except (OSError, ValueError, TypeError):
                pass

    m1_rate = domain_kpis.get("month_1_cohort_retention")
    if m1_rate is None:
        cu = getattr(ctx.analysis, "customers", None) or {}
        if isinstance(cu, dict):
            m1_rate = cu.get("month_1_retention")
    if m1_rate is not None:
        registry["cohort_retention"] = {
            "month_1": round(float(m1_rate), 6),
            "month_1_pct": round(float(m1_rate) * 100, 4),
            "method": "cohort-size-weighted average excluding sparse/cutoff cohorts",
        }

    repeat_val = domain_kpis.get("repeat_customer_rate")
    if repeat_val is None:
        cu = getattr(ctx.analysis, "customers", None) or {}
        if isinstance(cu, dict):
            repeat_val = cu.get("repeat_rate")
    if repeat_val is not None and isinstance(repeat_val, (int, float)):
        _rr = float(repeat_val)
        registry["repeat_customer_rate"] = {
            "label": "Repeat Customer Rate",
            "ratio": round(_rr, 6),
            "pct": round(_rr * 100, 2),
            "display": f"{_rr * 100:.2f}%",
        }

    _cancelled = domain_kpis.get("cancelled_order_count")
    if _cancelled is not None:
        registry["cancelled_order_count"] = int(_cancelled)

    _late_rate = domain_kpis.get("delivery_sla_breach_rate")
    _late_cnt = domain_kpis.get("late_delivery_count")
    _deliv_cnt = domain_kpis.get("sla_eligible_delivered_orders")
    _reviewed_cnt = domain_kpis.get("reviewed_delivery_order_count")
    if _late_rate is not None or _late_cnt is not None:
        registry["delivery_sla"] = {
            "late_delivery_rate_pct": round(float(_late_rate) * 100, 2) if _late_rate is not None else None,
            "late_delivery_count": int(_late_cnt) if _late_cnt is not None else None,
            "delivered_orders": int(_deliv_cnt) if _deliv_cnt is not None else None,
            "on_estimated_date_orders": int(domain_kpis["on_estimated_date_orders"]) if domain_kpis.get("on_estimated_date_orders") is not None else None,
            "reviewed_orders": int(_reviewed_cnt) if _reviewed_cnt is not None else None,
            "comparison_granularity": str(domain_kpis.get("sla_comparison_granularity") or "calendar_date"),
        }

    _item_hf = domain_kpis.get("high_freight_item_share")
    _order_hf = domain_kpis.get("high_freight_order_share")
    if _item_hf is not None or _order_hf is not None:
        registry["freight_to_price"] = {
            "high_freight_item_share_pct": round(float(_item_hf) * 100, 1) if _item_hf is not None else None,
            "high_freight_item_grain": "item-level",
            "high_freight_order_share_pct": round(float(_order_hf) * 100, 1) if _order_hf is not None else None,
            "high_freight_order_grain": "order-level",
            "freight_to_price_ratio_pct": round(float(domain_kpis["freight_to_price_ratio"]) * 100, 1) if domain_kpis.get("freight_to_price_ratio") is not None else None,
        }

    pkg_tests = list((getattr(ctx.analysis, "hypothesis_tests", None) or {}).get("tests") or [])
    non_negligible_pkg = [
        t for t in pkg_tests
        if not (
            str(t.get("effect_size_name") or "").lower() in {"eta_squared", "epsilon_squared"}
            and isinstance(t.get("effect_size"), (int, float))
            and float(t["effect_size"]) < 0.01
        )
    ]
    registry["hypothesis_tests"] = {
        "total_tests": len(pkg_tests) + len(domain_tests),
        "actionable_tests": len(non_negligible_pkg) + len(domain_tests),
        "package_tests": len(pkg_tests),
        "domain_tests": len(domain_tests),
        "filtered_negligible_effect_count": len(pkg_tests) - len(non_negligible_pkg),
    }
    if totals.get("recognized_delivered_revenue") is not None:
        registry["revenue_recognition"] = {
            "recognized_delivered_revenue": round(float(totals["recognized_delivered_revenue"]), 2),
            "recognized_delivered_orders": int(totals.get("recognized_delivered_orders") or 0),
            "in_flight_pending_gmv": round(float(totals.get("in_flight_pending_gmv") or 0.0), 2),
            "in_flight_pending_orders": int(totals.get("in_flight_pending_orders") or 0),
            "product_plus_freight_revenue": round(float(totals.get("product_plus_freight_revenue") or 0.0), 2)
            if totals.get("product_plus_freight_revenue") is not None else None,
            "eligible_payment_total": round(float(totals.get("eligible_payment_total") or 0.0), 2)
            if totals.get("eligible_payment_total") is not None else None,
            "price_plus_freight_vs_payment_diff": round(float(totals.get("price_plus_freight_vs_payment_diff") or 0.0), 2)
            if totals.get("price_plus_freight_vs_payment_diff") is not None else None,
        }
    pay_csv = Path(getattr(ctx, "run_dir", "")) / "payment_method_breakdown.csv"
    if pay_csv.is_file():
        try:
            _pay_df = pd.read_csv(pay_csv, encoding="utf-8-sig")
            if not _pay_df.empty and {"payment_type", "payment_value"}.issubset(_pay_df.columns):
                _tot_pay = float(pd.to_numeric(_pay_df["payment_value"], errors="coerce").fillna(0.0).sum())
                registry["payment_breakdown"] = {
                    "attribution_basis": "atomic payment_type summing SUM(payment_value) across eligible orders",
                    "total_payment_value": round(_tot_pay, 2),
                    "methods": [
                        {
                            "payment_type": str(r["payment_type"]),
                            "orders": int(r["orders"]) if pd.notna(r.get("orders")) else None,
                            "payment_value": round(float(r["payment_value"]), 2) if pd.notna(r.get("payment_value")) else 0.0,
                            "share_pct": round(float(r["payment_value"]) / _tot_pay * 100, 2) if _tot_pay > 0 else None,
                        }
                        for _, r in _pay_df.iterrows()
                    ],
                }
        except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
            pass
    try:
        sp_path = Path(getattr(ctx, "run_dir", "")) / "semantic_plan.json"
        if sp_path.is_file():
            sp = json.loads(sp_path.read_text(encoding="utf-8"))
            if isinstance(sp, dict):
                if sp.get("domain_context"):
                    registry["semantic_domain"] = str(sp["domain_context"])
                if sp.get("executed_custom_kpis"):
                    from .engine import label as _col_label
                    from agent.unit_semantics import canonical_unit_for_column as _canon_u
                    _canon_rev_sp = registry.get("canonical_revenue") or {}
                    _canon_cust_sp = registry.get("canonical_customers") or {}
                    _canon_agg_sp = str(_canon_rev_sp.get("aggregation") or "sum").casefold()
                    _canon_val_sp = _canon_rev_sp.get("value")
                    _iso_set_sp = {str(c).upper() for c in (registry.get("currencies") or []) if c}
                    cleaned_ckpis = []
                    for _ck in sp["executed_custom_kpis"]:
                        if isinstance(_ck, dict):
                            _ck_copy = dict(_ck)
                            _k = str(_ck_copy.get("key") or "")
                            _k_cf = _k.casefold()
                            if _k.startswith("avg_"):
                                _raw_col = _k[4:].strip("_")
                                _disp_col = _col_label(_raw_col)
                                if _disp_col:
                                    _ck_copy["name"] = f"Average {_disp_col}"
                            if mixed_unconverted:
                                _u_cf = str(_ck_copy.get("unit") or "").casefold()
                                _name_up = str(_ck_copy.get("name") or "").upper()
                                _has_iso = _u_cf.startswith("currency:") or any(
                                    re.search(rf"\b{re.escape(code)}\b", _name_up) for code in _iso_set_sp
                                )
                                _col_probe = _k[4:].strip("_") if _k_cf.startswith("avg_") else _k
                                _inferred_u = _canon_u(_col_probe) or ""
                                _is_mon_ck = (
                                    _u_cf in {"currency", "monetary_unspecified"}
                                    or _inferred_u in {"currency", "monetary_unspecified"}
                                    or _inferred_u.startswith("currency:")
                                    or bool(re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight|spend|budget)", f"{_k} {_ck_copy.get('name', '')}", re.I))
                                )
                                if _is_mon_ck and not _has_iso:
                                    continue
                            elif _k_cf == "total_primary_metric":
                                if _canon_agg_sp in {"mean", "avg", "average", "median"}:
                                    continue
                                if _canon_val_sp is not None:
                                    _ck_copy["value"] = round(float(_canon_val_sp), 2)
                            elif _k_cf == "distinct_primary_entities" and _canon_cust_sp.get("value") is not None and int(_canon_cust_sp["value"]) > 0:
                                _ck_copy["value"] = int(_canon_cust_sp["value"])
                            cleaned_ckpis.append(_ck_copy)
                    registry["custom_kpis"] = cleaned_ckpis
    except (OSError, ValueError, TypeError):
        pass
    col_norms = {_normalized_name(c) for c in getattr(ctx.frame, "columns", [])}
    run_dir_path = Path(getattr(ctx, "run_dir", "")) if getattr(ctx, "run_dir", None) else None
    has_prod_csv = bool(run_dir_path and any(_has_nonempty_artifact(run_dir_path / n) for n in ("product_revenue.csv", "pareto_analysis.csv")))
    has_cohort_csv = bool(run_dir_path and any(_has_nonempty_artifact(run_dir_path / n) for n in ("cohort_retention.csv", "cohort_rfm_segments.csv")))
    has_prod_cols = has_prod_csv or any(t in col_norms for t in ("productid", "sku", "stockcode", "itemid", "productname", "description"))
    has_cohort_cols = has_cohort_csv or bool(getattr(ctx.analysis.fields, "entity", None) and getattr(ctx.analysis.fields, "date", None))
    registry["metric_applicability"] = {
        "returns_credit_table": {
            "status": "APPLIED" if totals.get("returns_netted") is True else "NOT_APPLICABLE",
            "missing_columns": [] if totals.get("returns_data_present") else ["return_table", "credit_note_table"],
        },
        "profit_margin": {
            "status": "APPLIED" if registry.get("profit_margin") is not None else "NOT_APPLICABLE",
            "missing_columns": [] if registry.get("profit_margin") is not None else ["cost", "cogs", "profit"],
        },
        "product_pareto": {
            "status": "APPLIED" if has_prod_cols else "NOT_APPLICABLE",
            "missing_columns": [] if has_prod_cols else ["product_id", "sku", "description"],
        },
        "cohort_retention": {
            "status": "APPLIED" if has_cohort_cols else "NOT_APPLICABLE",
            "missing_columns": [
                m for m, ok in (
                    ("entity_id", bool(getattr(ctx.analysis.fields, "entity", None) or has_cohort_csv)),
                    ("event_date", bool(getattr(ctx.analysis.fields, "date", None) or has_cohort_csv)),
                ) if not ok
            ],
        },
    }
    _normalize_analysis_kpi_units(ctx, registry)
    return registry


def _normalize_analysis_kpi_units(ctx: Any, registry: dict[str, Any]) -> None:
    """Ensure every KPI in ctx.analysis.kpis uses canonical verified units."""
    from agent.unit_semantics import canonical_unit_for_column

    mixed_unconverted = bool(registry.get("mixed_currency")) and not bool(registry.get("fx_converted"))
    if mixed_unconverted:
        reg_currency: dict[str, Any] = {"mixed": True}
    else:
        canon = registry.get("canonical_revenue") or {}
        _raw_cur = getattr(ctx, "currency", None)
        if isinstance(_raw_cur, dict):
            ctx_cur = dict(_raw_cur)
        elif isinstance(_raw_cur, str) and _raw_cur.strip():
            _s_cur = _raw_cur.strip()
            ctx_cur = {"code": _s_cur.upper()} if (_s_cur.isalpha() and len(_s_cur) == 3) else {"symbol": _s_cur}
        else:
            ctx_cur = {}
        if not ctx_cur.get("code") and canon.get("currency_code"):
            ctx_cur["code"] = canon.get("currency_code")
        if not ctx_cur.get("symbol") and canon.get("currency_symbol"):
            ctx_cur["symbol"] = canon.get("currency_symbol")
        reg_currency = ctx_cur

    for item in getattr(ctx.analysis, "kpis", []) or []:
        if not isinstance(item, dict):
            continue
        cur_u = str(item.get("unit") or "").strip().casefold()
        if cur_u in {"amount", "number", "ratio", ""}:
            resolved_u = canonical_unit_for_column(
                item.get("source_columns") or item.get("name") or item.get("key") or "",
                currency=reg_currency,
                display=item.get("display") or "",
                kpi_key=item.get("key") or "",
            )
            if resolved_u:
                item["unit"] = resolved_u


def metrics_registry_for(ctx: Any) -> dict[str, Any]:
    registry = getattr(ctx, "metrics_registry", None)
    if not isinstance(registry, dict) or not registry:
        registry = build_metrics_registry(ctx)
        ctx.metrics_registry = registry
    else:
        _normalize_analysis_kpi_units(ctx, registry)
    return registry


def apply_geo_shares_to_segments(analysis: Any, registry: dict[str, Any]) -> None:
    """Use registered geographic segment numerators and denominator in every segment renderer."""
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(registry)
    dimension = country.get("dimension")
    values = country.get("values") or []
    if not dimension or not values:
        return
    for segment in getattr(analysis, "segments", []) or []:
        if segment.get("dim") != dimension or not isinstance(segment.get("full"), pd.DataFrame):
            continue
        full = segment["full"].copy()
        if not values:
            continue
        prior_records = full["records"].to_dict() if "records" in full.columns else {}
        registered = [item for item in values if item.get("label") is not None]
        labels = [str(item["label"]) for item in registered]
        full.index = full.index.map(str)
        full = full.reindex(labels).copy()
        if "records" not in full.columns:
            full["records"] = 0
        full["records"] = [
            int(item.get("records")) if item.get("records") is not None
            else int(prior_records.get(item["label"], 0) or 0)
            for item in registered
        ]
        full["value"] = [float(item.get("value") or 0.0) for item in registered]
        full["share"] = [float(item.get("share_pct") or 0.0) / 100 for item in registered]
        full["cum_share"] = full["share"].cumsum()
        full["avg_per_record"] = full["value"] / full["records"].replace(0, pd.NA)
        segment["full"] = full
        segment["table"] = full.head(10).copy()
        shares = full["share"].dropna()
        segment["top1_share"] = float(shares.iloc[0]) if len(shares) else None
        segment["top3_share"] = float(shares.head(3).sum()) if len(shares) else None
        segment["hhi"] = float((shares ** 2).sum()) if len(shares) else None
        reached = full.index[full["cum_share"] >= 0.8]
        segment["n_for_80pct"] = int(full.index.get_loc(reached[0]) + 1) if len(reached) else len(full)
        segment["n_segments"] = len(full)


_country_shares = _geo_shares
apply_country_shares_to_segments = apply_geo_shares_to_segments


def sync_analysis_from_metrics_registry(analysis: Any, registry: dict[str, Any]) -> None:
    """Sync observation window and canonical totals on ``analysis`` from ``metrics_registry``."""
    from .engine import build_insights

    if not isinstance(registry, dict) or not analysis:
        return
    periods = registry.get("periods") or {}
    ts = getattr(analysis, "timeseries", None)
    if isinstance(ts, dict) and ts.get("available"):
        obs_start = periods.get("observation_start")
        obs_end = periods.get("observation_end")
        if obs_start:
            ts["first"] = pd.Timestamp(obs_start)
        if obs_end:
            ts["last"] = pd.Timestamp(obs_end)
        if ts.get("first") is not None and ts.get("last") is not None:
            for item in getattr(analysis, "kpis", []) or []:
                if isinstance(item, dict) and item.get("key") == "period":
                    item["value"] = f"{ts['first'].date()} to {ts['last'].date()}"
                    item["display"] = f"{ts['first']:%b %Y} - {ts['last']:%b %Y}"
    totals = getattr(analysis, "totals", None)
    if isinstance(totals, dict):
        canonical_orders = registry.get("canonical_orders") or {}
        if canonical_orders.get("value") is not None:
            totals["distinct_orders"] = int(canonical_orders["value"])
        canonical_rows = registry.get("canonical_rows") or {}
        if canonical_rows.get("value") is not None:
            totals["records"] = int(canonical_rows["value"])
        canonical_rev = registry.get("canonical_revenue") or {}
        if registry.get("mixed_currency") and not registry.get("fx_converted"):
            totals["metric_total"] = None
            scalar_keys = {"metric_total", "total_gmv", "avg_order_value", "avg_per_record", "median", "p90", "top_category_gmv", "bottom_category_gmv", "quarterly_baseline"}
            if isinstance(getattr(analysis, "kpis", None), list):
                analysis.kpis[:] = [k for k in analysis.kpis if isinstance(k, dict) and k.get("key") not in scalar_keys]
                for part in registry.get("currency_partitions") or []:
                    if not isinstance(part, dict) or part.get("eligible_total") is None:
                        continue
                    code = str(part.get("currency_code") or "UNSPECIFIED")
                    val = float(part["eligible_total"])
                    analysis.kpis.insert(0, {
                        "key": f"partition_total_{code.lower()}",
                        "name": f"Total Revenue ({code})",
                        "value": val,
                        "display": f"{code} {val:,.2f}",
                        "unit": f"currency:{code}",
                        "definition": f"Verified eligible total partitioned strictly for currency {code} (not combined across currencies).",
                        "formula": f"SUM({canonical_rev.get('source_column') or 'amount'}) FILTER (WHERE currency = '{code}')",
                        "source_columns": str(canonical_rev.get("source_column") or ""),
                        "grain": f"currency={code}",
                    })
            if isinstance(ts, dict):
                ts["latest_value"] = None
                ts["mom"] = None
                ts["yoy"] = None
                ts["t12m"] = None
                ts["t12m_growth"] = None
            if isinstance(getattr(analysis, "segments", None), list) and str((canonical_rev or {}).get("aggregation") or "sum").casefold() == "sum":
                analysis.segments[:] = []
            analysis.mixed_currency = True
        elif canonical_rev.get("value") is not None and totals.get("metric_total") is not None:
            totals["metric_total"] = float(canonical_rev["value"])
    repeat_reg = registry.get("repeat_customer_rate") or {}
    if isinstance(repeat_reg, dict) and repeat_reg.get("ratio") is not None:
        cu = getattr(analysis, "customers", None)
        if isinstance(cu, dict) and cu.get("available"):
            cu["repeat_rate"] = float(repeat_reg["ratio"])
        for item in getattr(analysis, "kpis", []) or []:
            if isinstance(item, dict) and item.get("key") == "repeat_rate":
                item["value"] = float(repeat_reg["ratio"])
                item["display"] = str(repeat_reg.get("display") or f"{float(repeat_reg['ratio']) * 100:.2f}%")
    analysis.insights = build_insights(analysis)
