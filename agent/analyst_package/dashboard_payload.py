"""Build and validate the portable, three-tier dashboard payload."""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import duckdb
from jsonschema import Draft202012Validator

from .context import PackageContext
from .engine import label
from src.analytics_guardrails import classify_column_role


PAYLOAD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["metadata", "filters", "kpis", "charts", "records"],
    "additionalProperties": False,
    "properties": {
        "metadata": {
            "type": "object",
            "required": ["generated_at", "dataset_version", "row_count_raw", "row_count_clean", "data_source", "kpi_definitions", "caveats"],
            "additionalProperties": False,
            "properties": {
                "generated_at": {"type": "string", "format": "date-time"},
                "dataset_version": {"type": "string"},
                "row_count_raw": {"type": "integer", "minimum": 0},
                "row_count_clean": {"type": "integer", "minimum": 0},
                "data_source": {"type": "string"},
                "kpi_definitions": {"type": "array", "items": {"$ref": "#/$defs/kpi_definition"}},
                "caveats": {"type": "array", "items": {"type": "string"}},
            },
        },
        "filters": {
            "type": "object",
            "required": ["date_field", "dimensions"],
            "additionalProperties": False,
            "properties": {
                "date_field": {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9_]*$"},
                "dimensions": {"type": "array", "items": {"$ref": "#/$defs/filter_dimension"}},
                "years": {"type": "array", "items": {"type": "string"}},
            },
        },
        "kpis": {"type": "array", "items": {"$ref": "#/$defs/kpi"}},
        "charts": {"type": "array", "items": {"$ref": "#/$defs/chart"}},
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "propertyNames": {"pattern": "^[a-z][a-z0-9_]*$"},
                "additionalProperties": {"type": ["string", "number", "boolean", "null"]},
            },
        },
    },
    "$defs": {
        "kpi_definition": {
            "type": "object",
            "required": ["key", "label", "definition"],
            "additionalProperties": False,
            "properties": {
                "key": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "label": {"type": "string"},
                "definition": {"type": "string"},
            },
        },
        "filter_dimension": {
            "type": "object",
            "required": ["key", "label", "values"],
            "additionalProperties": False,
            "properties": {
                "key": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "label": {"type": "string"},
                "values": {"type": "array", "items": {"type": "string"}},
            },
        },
        "kpi": {
            "type": "object",
            "required": ["key", "label", "metric_key", "aggregation", "value", "baseline", "variance_pct"],
            "additionalProperties": False,
            "properties": {
                "key": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "label": {"type": "string"},
                "metric_key": {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9_]*$"},
                "aggregation": {"type": "string", "enum": ["sum", "mean", "count"]},
                "value": {"type": ["number", "null"]},
                "baseline": {"type": ["number", "null"]},
                "variance_pct": {"type": ["number", "null"]},
            },
        },
        "chart": {
            "type": "object",
            "required": ["key", "title", "dimension", "labels", "values", "total_value"],
            "additionalProperties": False,
            "properties": {
                "key": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                "title": {"type": "string"},
                "dimension": {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9_]*$"},
                "labels": {"type": "array", "items": {"type": "string"}},
                "values": {"type": "array", "items": {"type": "number"}},
                "total_value": {"type": "number"},
                "kind": {"type": "string", "enum": ["trend", "breakdown", "performers", "distribution", "correlation"]},
                "metric_key": {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9_]*$"},
                "period_grain": {"type": "string", "enum": ["D", "W", "M", "Q", "Y"]},
                "series": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["key", "label", "values"],
                        "additionalProperties": False,
                        "properties": {
                            "key": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                            "label": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "number"}},
                        },
                    },
                },
                "stats": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "min": {"type": ["number", "null"]},
                        "p25": {"type": ["number", "null"]},
                        "median": {"type": ["number", "null"]},
                        "p75": {"type": ["number", "null"]},
                        "max": {"type": ["number", "null"]},
                        "count": {"type": "number"},
                    },
                },
                "matrix_columns": {"type": "array", "items": {"type": "string"}},
                "matrix_pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["x", "y", "value"],
                        "additionalProperties": False,
                        "properties": {
                            "x": {"type": "string"},
                            "y": {"type": "string"},
                            "value": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
}


def _snake_case(value: Any) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value))
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    if not text or not text[0].isalpha():
        text = f"field_{text}" if text else "field"
    return text


def _primitive(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(timezone.utc)
        return stamp.isoformat().replace("+00:00", "Z")
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return str(value)


def _utc_timestamp(value: str) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(timezone.utc)
    return stamp.tz_convert(timezone.utc).isoformat().replace("+00:00", "Z")


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) else None


def _quoted_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def create_dashboard_payload(ctx: PackageContext) -> dict[str, Any]:
    """Create the exact five-key payload after validating its complete schema."""
    frame = ctx.frame
    fields = ctx.analysis.fields
    source_columns = [
        column for column in ctx.safe_columns
        if column in frame.columns and not str(column).casefold().lstrip("_").startswith("agent_")
    ]
    key_map: dict[str, str] = {}
    used: set[str] = set()
    for column in source_columns:
        base = _snake_case(column)
        key = base
        suffix = 2
        while key in used:
            key = f"{base}_{suffix}"
            suffix += 1
        key_map[column] = key
        used.add(key)

    sample_count = min(len(frame), 5_000)
    sample_indices = np.linspace(0, len(frame) - 1, num=sample_count, dtype=int) if sample_count else []
    record_sample = frame[source_columns].iloc[sample_indices]
    records = [{key_map[column]: _primitive(value) for column, value in row.items()}
               for row in record_sample.to_dict(orient="records")]
    metric_key = key_map.get(fields.metric) if fields.metric else None
    agg = fields.metric_agg if fields.metric else "count"
    agg = agg if agg in {"sum", "mean", "count"} else "sum"
    con = duckdb.connect(database=":memory:")
    con.register("_dashboard_source", frame)
    metric_sql = _quoted_identifier(fields.metric) if fields.metric and fields.metric in frame else None
    metric_expr = f"TRY_CAST({metric_sql} AS DOUBLE)" if metric_sql else None
    if not metric_expr:
        aggregate_expr = "COUNT(*)"
    elif agg == "sum":
        aggregate_expr = f"SUM({metric_expr})"
    elif agg == "mean":
        aggregate_expr = f"AVG({metric_expr})"
    else:
        aggregate_expr = f"COUNT({metric_expr})"
    current = _number(con.execute(f"SELECT {aggregate_expr} FROM _dashboard_source").fetchone()[0])

    baseline: float | None = None
    latest_value: float | None = None
    latest_baseline: float | None = None
    date_key = key_map.get(fields.date) if fields.date else None
    latest_period: str | None = None
    if fields.date and fields.date in frame:
        date_sql = _quoted_identifier(fields.date)
        grain = str(ctx.analysis.timeseries.get("grain", "M")).upper()
        grain_sql = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}.get(grain, "month")
        timeline_aggregate = aggregate_expr if agg != "count" else "COUNT(*)"
        timeline = con.execute(
            f"SELECT CAST(date_trunc('{grain_sql}', TRY_CAST({date_sql} AS TIMESTAMP)) AS VARCHAR) AS period, "
            f"{timeline_aggregate} AS value FROM _dashboard_source "
            f"WHERE TRY_CAST({date_sql} AS TIMESTAMP) IS NOT NULL GROUP BY 1 ORDER BY 1"
        ).fetchall()
        if len(timeline) > 1:
            latest_period, latest_value = str(timeline[-1][0]), _number(timeline[-1][1])
            latest_baseline = _number(timeline[-2][1])
    metric_label = label(fields.metric) if fields.metric else "Records"
    definition_text = f"{agg.title()} of {fields.metric}" if fields.metric else "Count of cleaned records"
    definitions = [{"key": "primary_metric", "label": metric_label, "definition": definition_text}]
    kpis = [{
        "key": "primary_metric",
        "label": metric_label,
        "metric_key": metric_key,
        "aggregation": agg,
        "value": current,
        "baseline": baseline,
        "variance_pct": None,
    }]
    if latest_period is not None:
        latest_variance = ((latest_value / latest_baseline) - 1) if latest_value is not None and latest_baseline not in (None, 0) else None
        definitions.append({
            "key": "latest_period",
            "label": f"Latest period {metric_label}",
            "definition": f"{agg.title()} of {fields.metric} in {latest_period}, compared with the immediately preceding period.",
        })
        kpis.append({
            "key": "latest_period",
            "label": f"Latest period {metric_label}",
            "metric_key": metric_key,
            "aggregation": agg,
            "value": latest_value,
            "baseline": latest_baseline,
            "variance_pct": latest_variance,
        })

    candidate_dims = [
        source for source in fields.dims
        if source in key_map and not str(source).casefold().lstrip("_").startswith("agent_")
    ]
    preferred_filter_dims = [
        source for term in ("region", "category", "segment")
        for source in candidate_dims
        if term in re.sub(r"[^a-z0-9]", "", str(source).casefold())
        and not (term == "category" and "subcategory" in re.sub(r"[^a-z0-9]", "", str(source).casefold()))
    ]
    filter_candidates = list(dict.fromkeys(preferred_filter_dims or candidate_dims[:3]))[:4]
    filter_dims: list[dict[str, Any]] = []
    for source in filter_candidates:
        if source not in key_map or str(source).casefold().lstrip("_").startswith("agent_"):
            continue
        series = frame[source]
        role = classify_column_role(source, series.dropna().head(100).tolist(), str(series.dtype))
        if role in {"free_text", "lifecycle_status"}:
            continue
        source_sql = _quoted_identifier(source)
        value_rows = con.execute(
            f"SELECT CAST({source_sql} AS VARCHAR), COUNT(*) FROM _dashboard_source "
            f"WHERE {source_sql} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 100"
        ).fetchall()
        values = [str(value) for value, _ in value_rows]
        has_missing = bool(con.execute(f"SELECT COUNT(*) FROM _dashboard_source WHERE {source_sql} IS NULL").fetchone()[0])
        if has_missing:
            values.append("(missing)")
        filter_dims.append({"key": key_map[source], "label": label(source), "values": values})

    charts: list[dict[str, Any]] = []
    available_dims = [
        source for source in candidate_dims
        if classify_column_role(source, frame[source].dropna().head(100).tolist(), str(frame[source].dtype))
        not in {"free_text", "lifecycle_status"}
    ]
    preferred_dim = next(
        (source for source in available_dims if re.search(r"category|region|segment", str(source), re.I)),
        available_dims[0] if available_dims else None,
    )
    group_aggregate = f"COUNT(*)" if not metric_expr else (
        f"COUNT({metric_expr})" if agg == "count" else
        f"{'AVG' if agg == 'mean' else 'SUM'}({metric_expr})"
    )
    category_dims = [
        source for term in ("category", "region", "segment")
        for source in available_dims
        if term in re.sub(r"[^a-z0-9]", "", str(source).casefold())
        and not (term == "category" and "subcategory" in re.sub(r"[^a-z0-9]", "", str(source).casefold()))
    ]
    category_dims = list(dict.fromkeys(category_dims)) or ([preferred_dim] if preferred_dim else [])
    for index, dimension in enumerate(category_dims[:4]):
        dim_sql = _quoted_identifier(dimension)
        group_rows = con.execute(
            f"SELECT COALESCE(CAST({dim_sql} AS VARCHAR), '(missing)') AS category, "
            f"{group_aggregate} AS value FROM _dashboard_source GROUP BY 1 ORDER BY 2 DESC LIMIT 12"
        ).fetchall()
        total_value = _number(con.execute(f"SELECT {aggregate_expr} FROM _dashboard_source").fetchone()[0]) or 0.0
        category_labels = [str(row[0]) for row in group_rows]
        category_values = [_number(row[1]) or 0.0 for row in group_rows]
        lead_share = category_values[0] / total_value * 100 if category_values and total_value > 0 and agg == "sum" else None
        charts.append({
            "key": "top_category_breakdown" if index == 0 else f"breakdown_{key_map[dimension]}",
            "title": (f"{category_labels[0]} contributes {lead_share:.1f}% of {metric_label} by {label(dimension)}"
                      if category_labels and lead_share is not None else f"{metric_label} by {label(dimension)}"),
            "dimension": key_map[dimension],
            "labels": category_labels,
            "values": category_values,
            "total_value": total_value,
            "kind": "breakdown",
            "metric_key": metric_key,
        })
    if not category_dims:
        charts.append({"key": "top_category_breakdown", "title": f"{metric_label} by category",
                       "dimension": None, "labels": [], "values": [], "total_value": 0.0, "kind": "breakdown",
                       "metric_key": metric_key})

    performer_dim = next(
        (source for term in (r"sub.?categor", r"state", r"product", r"region", r"category")
         for source in available_dims if re.search(term, str(source), re.I)),
        preferred_dim,
    )
    if performer_dim:
        performer_sql = _quoted_identifier(performer_dim)
        performer_rows = con.execute(
            f"SELECT COALESCE(CAST({performer_sql} AS VARCHAR), '(missing)') AS category, "
            f"{group_aggregate} AS value FROM _dashboard_source GROUP BY 1"
        ).fetchall()
        ranked = sorted(
            ((str(name), _number(value) or 0.0) for name, value in performer_rows),
            key=lambda item: (-item[1], item[0].casefold()),
        )
        top = ranked[:5]
        bottom = sorted(ranked, key=lambda item: (item[1], item[0].casefold()))[:5]
        performers = top + [item for item in bottom if item[0] not in {name for name, _ in top}]
        charts.append({
            "key": "top_bottom_performers",
            "title": f"Top and bottom {label(performer_dim)} by {metric_label}",
            "dimension": key_map[performer_dim],
            "labels": [name for name, _ in performers],
            "values": [value for _, value in performers],
            "total_value": _number(con.execute(f"SELECT {aggregate_expr} FROM _dashboard_source").fetchone()[0]) or 0.0,
            "kind": "performers",
            "metric_key": metric_key,
        })

    trend_rows = []
    trend_series: list[dict[str, Any]] = []
    if fields.date and fields.date in frame:
        date_sql = _quoted_identifier(fields.date)
        trend_metrics = list(dict.fromkeys([column for column in (fields.metric, fields.profit) if column and column in key_map]))
        trend_expressions = []
        for index, source in enumerate(trend_metrics):
            source_expr = f"TRY_CAST({_quoted_identifier(source)} AS DOUBLE)"
            source_agg = aggregate_expr if source == fields.metric else (
                f"AVG({source_expr})" if agg == "mean" and source == fields.metric else f"SUM({source_expr})"
            )
            trend_expressions.append(f"{source_agg} AS value_{index}")
        if trend_expressions:
            trend_rows = con.execute(
                f"SELECT CAST(date_trunc('{grain_sql}', TRY_CAST({date_sql} AS TIMESTAMP)) AS VARCHAR) AS period, "
                f"{', '.join(trend_expressions)} FROM _dashboard_source "
                f"WHERE TRY_CAST({date_sql} AS TIMESTAMP) IS NOT NULL GROUP BY 1 ORDER BY 1"
            ).fetchall()
            trend_series = [{
                "key": key_map[source],
                "label": label(source),
                "values": [_number(row[index + 1]) or 0.0 for row in trend_rows],
            } for index, source in enumerate(trend_metrics)]
    trend_insight = f"Track {metric_label} over time"
    trend_summary = ctx.analysis.timeseries.get("trend") or {}
    if trend_summary.get("direction") and ctx.analysis.timeseries.get("mom") is not None:
        trend_insight = (
            f"{metric_label} trends {trend_summary['direction']} "
            f"({float(ctx.analysis.timeseries['mom']) * 100:+.1f}% latest complete period)"
        )
    charts.append({
        "key": "metric_trend",
        "title": trend_insight,
        "dimension": date_key,
        "labels": [str(row[0]) for row in trend_rows],
        "values": trend_series[0]["values"] if trend_series else [],
        "total_value": sum(trend_series[0]["values"]) if trend_series else 0.0,
        "kind": "trend",
        "metric_key": metric_key,
        "period_grain": str(ctx.analysis.timeseries.get("grain", "M")).upper(),
        "series": trend_series,
    })

    numeric_columns = [
        column for column in source_columns
        if pd.api.types.is_numeric_dtype(frame[column]) and column in key_map and column in fields.measures
    ][:8]
    distribution_source = fields.metric if fields.metric in numeric_columns else (numeric_columns[0] if numeric_columns else None)
    histogram_labels: list[str] = []
    histogram_values: list[float] = []
    histogram_total = 0.0
    distribution_stats: dict[str, Any] = {}
    if distribution_source:
        value_sql = f"TRY_CAST({_quoted_identifier(distribution_source)} AS DOUBLE)"
        low, high, count = con.execute(
            f"SELECT MIN({value_sql}), MAX({value_sql}), COUNT({value_sql}) FROM _dashboard_source"
        ).fetchone()
        histogram_total = float(count or 0)
        quantiles = con.execute(
            f"SELECT quantile_cont({value_sql}, 0.25), quantile_cont({value_sql}, 0.5), "
            f"quantile_cont({value_sql}, 0.75) FROM _dashboard_source WHERE {value_sql} IS NOT NULL"
        ).fetchone()
        distribution_stats = {
            "min": _number(low),
            "p25": _number(quantiles[0]) if quantiles else None,
            "median": _number(quantiles[1]) if quantiles else None,
            "p75": _number(quantiles[2]) if quantiles else None,
            "max": _number(high),
            "count": histogram_total,
        }
        if low is not None and high is not None and count:
            low, high = float(low), float(high)
            bins = 20
            width = (high - low) / bins if high > low else 1.0
            bucket_rows = con.execute(
                f"SELECT LEAST({bins - 1}, GREATEST(0, CAST(FLOOR(({value_sql} - ?) / ?) AS INTEGER))) AS bucket, "
                f"COUNT(*) FROM _dashboard_source WHERE {value_sql} IS NOT NULL GROUP BY 1 ORDER BY 1",
                [low, width],
            ).fetchall()
            counts_by_bucket = {int(bucket): int(n) for bucket, n in bucket_rows}
            for bucket in range(bins):
                start, end = low + bucket * width, low + (bucket + 1) * width
                histogram_labels.append(f"{start:.3g}–{end:.3g}")
                histogram_values.append(float(counts_by_bucket.get(bucket, 0)))
    charts.append({
        "key": "numeric_distribution",
        "title": f"Distribution of {label(distribution_source) if distribution_source else metric_label}",
        "dimension": key_map.get(distribution_source) if distribution_source else None,
        "labels": histogram_labels,
        "values": histogram_values,
        "total_value": histogram_total,
        "kind": "distribution",
        "metric_key": key_map.get(distribution_source) if distribution_source else None,
        "stats": distribution_stats,
    })

    correlation_labels: list[str] = []
    correlation_values: list[float] = []
    correlation_pairs: list[dict[str, Any]] = []
    if len(numeric_columns) > 1:
        pairs = [(left, right) for index, left in enumerate(numeric_columns) for right in numeric_columns[index + 1:]]
        expressions = [
            f"corr(TRY_CAST({_quoted_identifier(left)} AS DOUBLE), TRY_CAST({_quoted_identifier(right)} AS DOUBLE))"
            for left, right in pairs
        ]
        correlations = con.execute(
            f"SELECT {', '.join(expressions)} FROM _dashboard_source"
        ).fetchone()
        for (left, right), value in zip(pairs, correlations or []):
            number = _number(value)
            if number is not None:
                correlation_labels.append(f"{label(left)} × {label(right)}")
                correlation_values.append(number)
                correlation_pairs.append({"x": key_map[left], "y": key_map[right], "value": number})
    charts.append({
        "key": "correlation_matrix",
        "title": "Numeric correlation matrix",
        "dimension": None,
        "labels": correlation_labels,
        "values": correlation_values,
        "total_value": sum(correlation_values),
        "kind": "correlation",
        "matrix_columns": [key_map[column] for column in numeric_columns],
        "matrix_pairs": correlation_pairs,
    })
    years = (
        [str(row[0]) for row in con.execute(
            f"SELECT DISTINCT CAST(date_part('year', TRY_CAST({_quoted_identifier(fields.date)} AS TIMESTAMP)) AS INTEGER) "
            f"FROM _dashboard_source WHERE TRY_CAST({_quoted_identifier(fields.date)} AS TIMESTAMP) IS NOT NULL "
            "ORDER BY 1"
        ).fetchall()]
        if fields.date and fields.date in frame else []
    )
    con.close()

    caveats = list(dict.fromkeys([*ctx.audit_lines(), *ctx.assumptions]))
    if ctx.analysis.sampled:
        caveats.append("Dashboard records represent the repeatable analysis sample, not the full source population.")
    if sample_count < len(frame):
        caveats.append(
            "Filtered drill-down calculations use a deterministic sample of up to 5,000 records; "
            "unfiltered KPIs and chart aggregates are calculated from the full analysis frame."
        )
    source_name = ", ".join(Path(name).name for name in ctx.input_files) or "Uploaded dataset"
    payload = {
        "metadata": {
            "generated_at": _utc_timestamp(ctx.generated_at),
            "dataset_version": str(ctx.run_id),
            "row_count_raw": int(ctx.source_row_count or len(frame)),
            "row_count_clean": int(len(frame)),
            "data_source": source_name,
            "kpi_definitions": definitions,
            "caveats": caveats,
        },
        "filters": {
            "date_field": date_key,
            "dimensions": filter_dims,
            "years": years,
        },
        "kpis": kpis,
        "charts": charts,
        "records": records,
    }

    errors = sorted(Draft202012Validator(PAYLOAD_SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).iter_errors(payload),
                    key=lambda error: list(map(str, error.absolute_path)))
    if errors:
        details = "; ".join(f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}" for error in errors[:10])
        raise ValueError(f"dashboard_payload.json failed schema validation: {details}")

    return payload


def build_dashboard_payload(path: Path, ctx: PackageContext) -> Path:
    """Write the schema-validated dashboard payload using UTF-8."""
    payload = create_dashboard_payload(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return path
