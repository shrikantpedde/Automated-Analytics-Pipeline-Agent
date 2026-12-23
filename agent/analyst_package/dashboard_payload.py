"""Build and validate the portable, three-tier dashboard payload."""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from ..date_parsing import parse_dates
from .context import PackageContext
from .engine import as_jsonable, label
from .presentation import presentation_columns


PAYLOAD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["metadata", "filters", "kpis", "charts", "records", "metrics_registry"],
    "additionalProperties": False,
    "properties": {
        "metadata": {
            "type": "object",
            "required": ["generated_at", "dataset_version", "row_count_raw", "row_count_clean", "cleaned_column_count", "data_source", "currency_code", "currency_symbol", "primary_revenue_label", "primary_revenue_value", "kpi_definitions", "caveats"],
            "additionalProperties": False,
            "properties": {
                "generated_at": {"type": "string", "format": "date-time"},
                "dataset_version": {"type": "string"},
                "row_count_raw": {"type": "integer", "minimum": 0},
                "row_count_clean": {"type": "integer", "minimum": 0},
                "cleaned_column_count": {"type": "integer", "minimum": 0},
                "data_source": {"type": "string"},
                "currency_code": {"type": "string", "pattern": "^(?:[A-Z]{3})?$"},
                "currency_symbol": {"type": "string"},
                "primary_revenue_label": {"type": "string"},
                "primary_revenue_value": {"type": ["number", "null"]},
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
        "rollup": {"$ref": "#/$defs/dashboard_cube"},
        "metrics_registry": {"type": "object"},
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
                "values": {"type": "array", "items": {"type": ["number", "null"]}},
                "total_value": {"type": "number"},
            },
        },
        "dashboard_cube": {
            "type": "object",
            "required": ["periods", "period_labels", "partial", "dims", "rows", "undated_rows", "missing_date_rows", "all_time_value", "all_time_rows", "order_unique", "grain", "has_time"],
            "additionalProperties": False,
            "properties": {
                "periods": {"type": "array", "items": {"type": "string"}},
                "period_labels": {"type": "array", "items": {"type": "string"}},
                "fiscal_years": {"type": "array", "items": {"type": "string"}},
                "fiscal_calendar": {"type": ["string", "null"]},
                "fiscal_year_start_month": {"type": "integer", "minimum": 1, "maximum": 12},
                "partial": {"type": "array", "items": {"type": "boolean"}},
                "dims": {"type": "array", "items": {"type": "object", "required": ["key", "label", "values"], "additionalProperties": False,
                    "properties": {"key": {"type": "string"}, "label": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}}}}},
                "rows": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "undated_rows": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "missing_date_rows": {"type": "integer", "minimum": 0},
                "all_time_value": {"type": ["number", "null"]},
                "all_time_rows": {"type": "integer", "minimum": 0},
                "order_unique": {"type": "boolean"},
                "grain": {"type": "string"},
                "has_time": {"type": "boolean"},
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


def _bounded_records(
    frame: pd.DataFrame,
    columns: list[str],
    key_map: dict[str, str],
    *,
    max_records: int,
    max_bytes: int,
) -> list[dict[str, Any]]:
    """Return a deterministic preview bounded by row count and encoded JSON bytes."""
    if frame.empty or not columns:
        return []
    row_limit = max(1, int(max_records))
    byte_limit = max(1, int(max_bytes))
    step = max(1, int(np.ceil(len(frame) / row_limit)))
    preview = frame.iloc[::step][columns]
    out_keys = [key_map[column] for column in columns]
    # Pre-convert columns once instead of calling pd.isna() per cell in an inner Python loop.
    col_lists: list[list[Any]] = []
    for column in columns:
        s = preview[column]
        if pd.api.types.is_datetime64_any_dtype(s):
            stamps = s.dt.tz_localize(timezone.utc) if getattr(s.dt, "tz", None) is None else s.dt.tz_convert(timezone.utc)
            col_lists.append([None if pd.isna(v) else v.isoformat().replace("+00:00", "Z") for v in stamps])
        elif pd.api.types.is_bool_dtype(s):
            col_lists.append([None if pd.isna(v) else bool(v) for v in s.tolist()])
        elif pd.api.types.is_integer_dtype(s):
            col_lists.append([None if pd.isna(v) else int(v) for v in s.tolist()])
        elif pd.api.types.is_float_dtype(s):
            vals = s.to_numpy(dtype="float64", na_value=float("nan"))
            col_lists.append([float(v) if math.isfinite(v) else None for v in vals.tolist()])
        else:
            col_lists.append([None if pd.isna(v) else (bool(v) if isinstance(v, (np.bool_, bool)) else str(v)) for v in s.tolist()])

    dumps = json.dumps
    records: list[dict[str, Any]] = []
    used_bytes = 2  # JSON array brackets []
    total_rows = len(col_lists[0]) if col_lists else 0
    batch_size = 400
    for start in range(0, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = [
            dict(zip(out_keys, row_vals))
            for row_vals in zip(*(col[start:end] for col in col_lists))
        ]
        # Serialize batch object elements cleanly without leading/trailing []
        batch_json = dumps(batch, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        inner_bytes = max(0, len(batch_json) - 2)
        sep = 1 if records and inner_bytes else 0
        if used_bytes + sep + inner_bytes <= byte_limit:
            records.extend(batch)
            used_bytes += sep + inner_bytes
            continue
        # Binary-search exact boundary prefix inside this single batch.
        lo, hi = 0, len(batch)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            sub_json = dumps(batch[:mid], ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            sub_inner = max(0, len(sub_json) - 2)
            sub_sep = 1 if records and sub_inner else 0
            if used_bytes + sub_sep + sub_inner <= byte_limit:
                lo = mid
            else:
                hi = mid - 1
        if lo > 0:
            records.extend(batch[:lo])
        break
    return records


def create_dashboard_payload(ctx: PackageContext) -> dict[str, Any]:
    """Create the schema-validated payload with full rollups and bounded row samples."""
    # Reuse the cached payload once assumptions/reconciliation are ready so
    # dashboard_payload.json and interactive_dashboard.html avoid repeated full-table cube scans.
    if getattr(ctx, "dashboard_payload", None) is not None:
        return ctx.dashboard_payload
    # Interactive filters and drill-down records must describe the same source
    # population as the full-source cube, before statistical-only exclusions or
    # winsorization are applied to the analyst frame.
    dashboard_frame = getattr(ctx, "dashboard_frame", None)
    frame = dashboard_frame if dashboard_frame is not None else ctx.frame
    # The portable payload carries the same full-data aggregate cube as the HTML
    # dashboard. Bounded records remain only a drill-down preview.
    from .dashboard_html import build_cube
    full_rollup = build_cube(ctx)
    cube_dimensions = full_rollup.get("dims") or []
    fields = ctx.analysis.fields
    from .metrics_registry import metrics_registry_for
    metrics_registry = metrics_registry_for(ctx)
    canonical_revenue = metrics_registry.get("canonical_revenue") or {}
    country_shares = metrics_registry.get("geo_shares") or metrics_registry.get("country_shares") or {}
    registered_periods = (metrics_registry.get("periods") or {}).get("values") or []
    source_columns = presentation_columns(frame, ctx.safe_columns, fields)
    required_columns = [dimension["key"] for dimension in cube_dimensions]
    required_columns.extend([fields.metric, fields.date])
    source_columns = list(dict.fromkeys(
        [name for name in required_columns if name and name in frame.columns and name in ctx.safe_columns]
        + source_columns
    ))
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

    # Row-level drill-down must stay bounded: embedding every row of a 1M-row table makes the payload (and the
    # HTML dashboard that inlines it) hundreds of MB. KPIs/charts are computed from the FULL frame below; only
    # the drill-down table uses an evenly spaced, deterministic sample, and the caveats say so.
    max_records = max(1, int(os.environ.get("DATAPILOT_DASHBOARD_MAX_RECORDS", "25000") or 25000))
    records = _bounded_records(
        frame,
        source_columns,
        key_map,
        max_records=max_records,
        max_bytes=1_300_000,
    )
    records_sampled = len(frame) > len(records) or len(source_columns) < len(ctx.safe_columns)
    metric_key = key_map.get(fields.metric) if fields.metric else None
    metric_values = (pd.to_numeric(frame[fields.metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
                     if fields.metric else pd.Series(1.0, index=frame.index))
    agg = fields.metric_agg if fields.metric else "count"
    agg = agg if agg in {"sum", "mean", "count"} else "sum"
    current: float | None
    if not fields.metric:
        current = float(len(frame))
    elif agg == "sum":
        value = metric_values.sum(min_count=1)
        current = _number(value)
    else:
        current = _number(metric_values.mean())
    if canonical_revenue.get("value") is not None:
        current = _number(canonical_revenue.get("value"))
    elif metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"):
        current = None

    baseline: float | None = None
    latest_value: float | None = None
    latest_baseline: float | None = None
    date_key = key_map.get(fields.date) if fields.date else None
    latest_period: str | None = None
    complete_periods = [
        period for period in registered_periods
        if str(period.get("status") or "complete").casefold() not in {"partial", "incomplete", "sparse", "no_observations"}
    ]
    if complete_periods:
        latest = complete_periods[-1]
        latest_period = str(latest.get("period") or latest.get("label") or "")
        latest_value = _number(latest.get("value"))
        latest_baseline = _number(complete_periods[-2].get("value")) if len(complete_periods) > 1 else None
    elif fields.date and fields.date in frame and frame[fields.date].notna().any():
        dates = parse_dates(frame[fields.date], utc=True)
        dated = pd.DataFrame({"date": dates, "value": metric_values})
        dated = dated.dropna(subset=["date"])
        if not dated.empty:
            frequency = ctx.analysis.timeseries.get("grain", "M")
            periods = dated["date"].dt.tz_localize(None).dt.to_period(frequency)
            grouped = dated.assign(period=periods).groupby("period")["value"].agg(agg).dropna()
            if len(grouped) > 1:
                latest_period = str(grouped.index[-1])
                latest_value = _number(grouped.iloc[-1])
                latest_baseline = _number(grouped.iloc[-2])
    metric_label = str(canonical_revenue.get("label") or (label(fields.metric) if fields.metric else "Records"))
    definition_text = f"Canonical full-population value from metrics_registry.json; source column: {fields.metric}." if fields.metric else "Count of cleaned records"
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
    if metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"):
        for part in metrics_registry.get("currency_partitions") or []:
            if not isinstance(part, dict) or part.get("eligible_total") is None:
                continue
            code = str(part.get("currency_code") or "UNSPECIFIED")
            pkey = f"partition_total_{re.sub(r'[^a-z0-9]+', '_', code.lower()).strip('_') or 'unspecified'}"
            plabel = f"{metric_label} ({code})"
            definitions.append({
                "key": pkey,
                "label": plabel,
                "definition": f"Verified eligible total for currency {code} (not summed across unconverted currencies).",
            })
            kpis.append({
                "key": pkey,
                "label": plabel,
                "metric_key": metric_key,
                "aggregation": "sum",
                "value": _number(part.get("eligible_total")),
                "baseline": _number(part.get("raw_total")),
                "variance_pct": None,
            })
    if latest_period is not None:
        latest_variance = ((latest_value / latest_baseline) - 1) if latest_value is not None and latest_baseline not in (None, 0) else None
        definitions.append({
            "key": "latest_period",
            "label": f"Latest complete period {metric_label}",
            "definition": f"{agg.title()} of {fields.metric} in {latest_period}, compared with the previous complete period.",
        })
        kpis.append({
            "key": "latest_period",
            "label": f"Latest complete period {metric_label}",
            "metric_key": metric_key,
            "aggregation": agg,
            "value": latest_value,
            "baseline": latest_baseline,
            "variance_pct": latest_variance,
        })

    canonical_orders = metrics_registry.get("canonical_orders") or {}
    if canonical_orders.get("value") is not None:
        definitions.append({
            "key": "canonical_orders",
            "label": str(canonical_orders.get("label") or "Eligible Orders"),
            "definition": "Distinct eligible order keys from the full source population.",
        })
        kpis.append({
            "key": "canonical_orders",
            "label": str(canonical_orders.get("label") or "Eligible Orders"),
            "metric_key": None,
            "aggregation": "count",
            "value": int(canonical_orders["value"]),
            "baseline": None,
            "variance_pct": None,
        })

    eligible_row_count = int(canonical_orders.get("value") if canonical_orders.get("value") is not None else len(frame))
    canonical_customers = metrics_registry.get("canonical_customers") or {}
    if canonical_customers.get("value"):
        definitions.append({
            "key": "canonical_customers",
            "label": str(canonical_customers.get("label") or "Unique Customers"),
            "definition": "Distinct identified customer/entity keys from the full source population.",
        })
        kpis.append({
            "key": "canonical_customers",
            "label": str(canonical_customers.get("label") or "Unique Customers"),
            "metric_key": None,
            "aggregation": "count",
            "value": int(canonical_customers["value"]),
            "baseline": None,
            "variance_pct": None,
        })

    filter_dims: list[dict[str, Any]] = []
    for cube_dimension in cube_dimensions:
        source = str(cube_dimension.get("key") or "")
        if source not in key_map:
            continue
        values = [str(value) for value in cube_dimension.get("values") or []]
        if len(values) < 2:
            continue
        filter_dims.append({
            "key": key_map[source],
            "label": str(cube_dimension.get("label") or label(source)),
            "values": values,
        })

    charts: list[dict[str, Any]] = []
    for dimension in filter_dims:
        source = next((name for name, key in key_map.items() if key == dimension["key"]), None)
        if source is None:
            continue
        dimension_index = next((i for i, item in enumerate(cube_dimensions) if item.get("key") == source), None)
        if dimension_index is None:
            continue
        value_index = 1 + len(cube_dimensions)
        non_null_index = value_index + 2
        if metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted") and agg == "sum":
            continue
        groups_by_index = [0.0] * len(cube_dimensions[dimension_index].get("values") or [])
        counts_by_index = [0] * len(groups_by_index)
        for row in full_rollup.get("rows") or []:
            group_index = int(row[1 + dimension_index])
            groups_by_index[group_index] += float(row[value_index])
            counts_by_index[group_index] += int(row[value_index + 1])
        for row in full_rollup.get("undated_rows") or []:
            group_index = int(row[dimension_index])
            groups_by_index[group_index] += float(row[len(cube_dimensions)])
            counts_by_index[group_index] += int(row[len(cube_dimensions) + 1])
        if agg == "mean":
            non_null_by_index = [0] * len(groups_by_index)
            for row in full_rollup.get("rows") or []:
                non_null_by_index[int(row[1 + dimension_index])] += int(row[non_null_index])
            for row in full_rollup.get("undated_rows") or []:
                non_null_by_index[int(row[dimension_index])] += int(row[len(cube_dimensions) + 2])
            groups_by_index = [value / non_null_by_index[i] if non_null_by_index[i] else 0.0 for i, value in enumerate(groups_by_index)]
        groups = sorted(
            ((str(cube_dimensions[dimension_index]["values"][i]), value)
             for i, value in enumerate(groups_by_index) if counts_by_index[i] > 0),
            key=lambda item: (-item[1], item[0]),
        )
        if len(groups) < 2:
            continue
        display_groups = groups[:10]
        labels = [value for value, _ in display_groups]
        values = [_number(value) or 0.0 for _, value in display_groups]
        total_value = (
            (_number(canonical_revenue.get("value")) if canonical_revenue.get("value") is not None else _number(current))
            if agg == "mean"
            else (_number(sum(value for _, value in groups)) or 0.0)
        )
        if total_value is None:
            total_value = _number(sum(value for _, value in groups)) or 0.0
        if country_shares.get("dimension") == source and country_shares.get("values") and agg != "mean":
            registered = country_shares["values"][:10]
            labels = [str(item["label"]) for item in registered]
            values = [_number(item.get("value")) or 0.0 for item in registered]
            total_value = _number(country_shares.get("denominator")) or total_value
        if len(labels) < 2 or (all(abs(v) < 1e-12 for v in values)):
            continue
        lead_share = (
            _number(country_shares["values"][0].get("share_pct"))
            if country_shares.get("dimension") == source and country_shares.get("values")
            else values[0] / total_value * 100 if values and total_value > 0 and agg == "sum" else None
        )
        title = (f"{labels[0]} contributes {lead_share:.2f}% of {metric_label}"
                 if labels and lead_share is not None else f"Review {metric_label} by {dimension['label']}")
        charts.append({
            "key": f"{dimension['key']}_breakdown",
            "title": title,
            "dimension": dimension["key"],
            "labels": labels,
            "values": values,
            "total_value": total_value,
        })
    if filter_dims:
        single_dim = filter_dims[0]
        source = next((name for name, key in key_map.items() if key == single_dim["key"]), None)
        if source is not None:
            valid_mask = frame[source].notna() & (frame[source].astype("string").str.strip() != "")
            order_col = fields.order if getattr(fields, "order", None) and fields.order in frame.columns else None
            if valid_mask.any():
                seg_series = frame.loc[valid_mask, source].astype("string")
                if order_col:
                    vol_groups = (
                        frame.loc[valid_mask, [order_col, source]]
                        .drop_duplicates(subset=[order_col, source])[source]
                        .astype("string")
                        .value_counts()
                    )
                    vol_label = "Order Volume"
                else:
                    vol_groups = seg_series.value_counts().sort_values(ascending=False)
                    vol_label = "Record Volume"
                if len(vol_groups) >= 2:
                    vol_total = _number(vol_groups.sum()) or 0.0
                    disp_vol = vol_groups.head(10)
                    charts.append({
                        "key": f"{single_dim['key']}_volume_breakdown",
                        "title": f"Top {single_dim['label']} by {vol_label}",
                        "dimension": single_dim["key"],
                        "labels": [str(v) for v in disp_vol.index],
                        "values": [_number(v) or 0.0 for v in disp_vol.to_list()],
                        "total_value": vol_total,
                    })
    if date_key and metric_values is not None and not (metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted") and agg == "sum"):
        if registered_periods:
            charts.append({
                "key": "metric_trend",
                "title": f"Track {metric_label} over time",
                "dimension": date_key,
                "labels": [str(item.get("label") or item.get("period")) for item in registered_periods],
                "values": [_number(item.get("value")) for item in registered_periods],
                "total_value": _number(canonical_revenue.get("value")) or 0.0,
            })
        else:
            dates = frame[fields.date] if pd.api.types.is_datetime64_any_dtype(frame[fields.date]) else parse_dates(frame[fields.date])
            timeline = pd.DataFrame({"date": dates, "value": metric_values}).dropna(subset=["date", "value"])
            if not timeline.empty:
                timeline["period"] = timeline["date"].dt.to_period(ctx.analysis.timeseries.get("grain", "M")).astype(str)
                grouped = timeline.groupby("period")["value"].agg(agg).dropna()
                if not grouped.empty:
                    charts.append({
                        "key": "metric_trend",
                        "title": f"Track {metric_label} over time",
                        "dimension": date_key,
                        "labels": grouped.index.tolist(),
                        "values": [_number(value) or 0.0 for value in grouped.to_list()],
                        "total_value": _number(grouped.sum()) or 0.0,
                    })

    if not charts and metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"):
        parts = [p for p in (metrics_registry.get("currency_partitions") or []) if isinstance(p, dict) and p.get("currency_code")]
        if parts:
            charts.append({
                "key": "currency_volume_breakdown",
                "title": "Eligible Records by Currency Partition (Mixed Unconverted Currencies)",
                "dimension": "currency",
                "labels": [str(p["currency_code"]) for p in parts],
                "values": [_number(p.get("eligible_rows") or 0) or 0.0 for p in parts],
                "total_value": float(sum(int(p.get("eligible_rows") or 0) for p in parts)),
            })
    caveats = [*ctx.audit_lines(), *ctx.assumptions]
    ts_series = (ctx.analysis.timeseries or {}).get("series") if isinstance(ctx.analysis.timeseries, dict) else None
    if isinstance(ts_series, pd.DataFrame) and not ts_series.empty and "partial" in ts_series.columns and fields.date in frame.columns:
        partial_periods = [str(period) for period, is_partial in ts_series["partial"].items() if bool(is_partial)]
        if partial_periods:
            latest_partial = partial_periods[-1]
            date_series = frame[fields.date]
            observed_dates = (
                date_series.dt.tz_localize(timezone.utc) if pd.api.types.is_datetime64_any_dtype(date_series) and getattr(date_series.dt, "tz", None) is None
                else date_series if pd.api.types.is_datetime64_any_dtype(date_series)
                else parse_dates(date_series, utc=True)
            ).dropna()
            if not observed_dates.empty:
                last_observed = observed_dates.max()
                observed_period = str(last_observed.tz_localize(None).to_period(ctx.analysis.timeseries.get("grain", "M")))
                if observed_period == latest_partial:
                    caveats.append(
                        f"Partial-period coverage: {latest_partial} has observations through {last_observed.strftime('%Y-%m-%d')}; "
                        "do not compare its raw total with a complete month without adjustment."
                    )
    if ctx.analysis.sampled:
        caveats.append("Preview Sample: exploratory findings use a bounded analysis sample; canonical metrics and dashboard rollups use full-population DuckDB aggregates.")
    if records_sampled:
        caveats.append(f"The drill-down table shows {len(records):,} bounded preview rows from {int(ctx.source_row_count or len(frame)):,} cleaned rows; "
                       "canonical metrics and dashboard rollups use the full cleaned table.")
    for adjustment in country_shares.get("reconciliation_adjustments") or []:
        geo_lbl = str(country_shares.get("geo_label") or "geographic segment").casefold()
        caveats.append(
            f"{str(country_shares.get('share_label') or 'Segment share')} attribution: {adjustment.get('label')} = "
            f"{_number(adjustment.get('value')) or 0.0:.2f}; the source does not support assigning this bridge adjustment to a {geo_lbl}."
        )
    caveats = list(dict.fromkeys(" ".join(str(item).split()) for item in caveats if str(item).strip()))
    source_name = ", ".join(Path(name).name for name in ctx.input_files) or "Uploaded dataset"
    metric_totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    primary_revenue_label = str(canonical_revenue.get("label") or metric_totals.get("primary_revenue_label") or (f"Primary Metric: {fields.metric}" if fields.metric else "Primary Metric"))
    primary_revenue_value = _number(canonical_revenue.get("value"))
    payload = {
        "metadata": as_jsonable({
            "generated_at": _utc_timestamp(ctx.generated_at),
            "dataset_version": str(ctx.run_id),
            "row_count_raw": int(ctx.source_row_count or len(frame)),
            "row_count_clean": eligible_row_count,
            "cleaned_column_count": int(len(frame.columns)),
            "data_source": source_name,
            "currency_code": str((ctx.currency or {}).get("code") or ""),
            "currency_symbol": str((ctx.currency or {}).get("symbol") or ""),
            "primary_revenue_label": primary_revenue_label,
            "primary_revenue_value": primary_revenue_value,
            "kpi_definitions": definitions,
            "caveats": caveats,
        }),
        "metrics_registry": as_jsonable(metrics_registry),
        "filters": as_jsonable({"date_field": date_key, "dimensions": filter_dims}),
        "kpis": as_jsonable(kpis),
        "charts": as_jsonable(charts),
        "records": records,
        "rollup": full_rollup,
    }

    rollup_obj = payload["rollup"]
    cube_rows_valid = (
        isinstance(rollup_obj, dict)
        and isinstance(rollup_obj.get("rows"), list)
        and isinstance(rollup_obj.get("undated_rows"), list)
        and all(
            isinstance(r, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in r)
            for key_name in ("rows", "undated_rows")
            for r in rollup_obj.get(key_name, [])
        )
    )
    validator = globals().get("_COMPILED_PAYLOAD_VALIDATOR")
    if validator is None:
        validator = Draft202012Validator(PAYLOAD_SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER)
        globals()["_COMPILED_PAYLOAD_VALIDATOR"] = validator
    payload_to_validate = (
        {
            **payload,
            "rollup": {
                **rollup_obj,
                "rows": rollup_obj["rows"][:2],
                "undated_rows": rollup_obj["undated_rows"][:2],
            },
        }
        if cube_rows_valid
        else payload
    )
    errors = sorted(validator.iter_errors(payload_to_validate), key=lambda error: list(map(str, error.absolute_path)))
    if errors:
        details = "; ".join(f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}" for error in errors[:10])
        raise ValueError(f"dashboard_payload.json failed schema validation: {details}")

    if hasattr(ctx, "dashboard_payload_lock"):
        with ctx.dashboard_payload_lock:
            if ctx.dashboard_payload is None:
                ctx.dashboard_payload = payload
    return payload


def build_dashboard_payload(path: Path, ctx: PackageContext) -> Path:
    """Write the schema-validated dashboard payload using UTF-8."""
    payload = create_dashboard_payload(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return path
