"""Assemble the data model consumed by the React executive dashboard.

The model reuses what the pipeline already produced so the React UI, the standalone HTML dashboard and the
Excel dashboard all quote the same numbers:

* ``interactive_dashboard.html``  -> ``dp-data`` JSON (pre-aggregated cube: period x up to 3 dimensions)
* ``dashboard_payload.json``      -> governance metadata, KPI definitions, caveats, (sampled) drill-down records
* ``relational_analysis.json``    -> currency metadata (optional)
* ``metric_reconciliation_signoff.csv`` -> reconciliation status (optional)

Nothing here recomputes business logic; it only reshapes, bounds and sanitises.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

MAX_RECORDS_DEFAULT = 50_000
MAX_PAYLOAD_MB_DEFAULT = 250
_DP_DATA = re.compile(r"<script[^>]*\bid=['\"]dp-data['\"][^>]*>(.*?)</script>", re.S | re.I)

DASHBOARD_MODEL_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": [
        "available", "run_id", "reason", "meta", "cube", "period_bounds", "dim_keys",
        "date_key", "currency", "currency_code", "currency_symbol", "kpi_definitions", "records", "governance",
        "metrics_registry",
    ],
    "additionalProperties": False,
    "properties": {
        "available": {"type": "boolean"},
        "run_id": {"type": "string"},
        "reason": {"type": ["string", "null"]},
        "meta": {
            "type": "object",
            "required": ["metric", "agg"],
            "additionalProperties": False,
            "properties": {
                "title": {"type": "string"},
                "metric": {"type": "string"},
                "agg": {"enum": ["sum", "mean", "count"]},
                "all_time_value": {"type": ["number", "null"]},
                "all_time_rows": {"type": "integer", "minimum": 0},
                "analysis_rows": {"type": "integer", "minimum": 0},
                "sampled": {"type": "boolean"},
                "rows_label": {"type": "string"},
                "row_unit": {"type": "string"},
                "distinct_orders": {"type": ["integer", "null"], "minimum": 0},
                "order_label": {"type": "string"},
                "source_rows": {"type": "integer", "minimum": 0},
                "mixed_currency": {"type": "boolean"},
                "fiscal_calendar": {"type": ["string", "null"]},
                "fiscal_year_start_month": {"type": "integer", "minimum": 1, "maximum": 12},
                "fiscal_summary": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            },
        },
        "cube": {
            "type": "object",
            "required": [
                "periods", "period_labels", "partial", "dims", "rows", "undated_rows", "missing_date_rows",
                "all_time_value", "all_time_rows", "order_unique", "grain", "has_time",
            ],
            "additionalProperties": False,
            "properties": {
                "periods": {"type": "array", "items": {"type": "string"}},
                "period_labels": {"type": "array", "items": {"type": "string"}},
                "fiscal_years": {"type": "array", "items": {"type": "string"}},
                "fiscal_calendar": {"type": ["string", "null"]},
                "fiscal_year_start_month": {"type": "integer", "minimum": 1, "maximum": 12},
                "partial": {"type": "array", "items": {"type": "boolean"}},
                "dims": {
                    "type": "array",
                    "items": {
                        "type": "object", "required": ["key", "label", "values"],
                        "additionalProperties": False,
                        "properties": {
                            "key": {"type": "string"}, "label": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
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
        "period_bounds": {
            "type": "array",
            "items": {
                "oneOf": [
                    {"type": "null"},
                    {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                ],
            },
        },
        "dim_keys": {"type": "object", "additionalProperties": {"type": ["string", "null"]}},
        "date_key": {"type": ["string", "null"]},
        "metrics_registry": {"type": ["object", "null"]},
        "currency_code": {"type": "string", "pattern": "^(?:[A-Z]{3})?$"},
        "currency_symbol": {"type": "string"},
        "currency": {
            "oneOf": [
                {"type": "null"},
                {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "code": {"type": "string"}, "locale": {"type": "string"},
                        "source": {"type": "string"}, "symbol": {"type": "string"},
                        "confidence": {"enum": ["high", "low", "none"]},
                    },
                },
            ],
        },
        "kpi_definitions": {
            "type": "array",
            "items": {
                "type": "object", "required": ["key", "label", "definition"],
                "additionalProperties": False,
                "properties": {
                    "key": {"type": "string"}, "label": {"type": "string"},
                    "definition": {"type": "string"},
                },
            },
        },
        "records": {
            "type": "object",
            "required": ["columns", "rows", "held", "truncated", "total_clean_rows", "unavailable_reason"],
            "additionalProperties": False,
            "properties": {
                "columns": {"type": "array", "items": {"type": "string"}},
                "rows": {"type": "array", "items": {"type": "array", "items": {"type": ["string", "number", "boolean", "null"]}}},
                "held": {"type": "integer", "minimum": 0},
                "truncated": {"type": "boolean"},
                "total_clean_rows": {"type": ["integer", "null"], "minimum": 0},
                "unavailable_reason": {"type": ["string", "null"]},
            },
        },
        "governance": {
            "type": "object",
            "required": [
                "generated_at", "dataset_version", "data_source", "row_count_raw", "row_count_clean",
                "caveats", "reconciliation",
            ],
            "additionalProperties": False,
            "properties": {
                "generated_at": {"type": ["string", "null"]},
                "dataset_version": {"type": ["string", "null"]},
                "data_source": {"type": ["string", "null"]},
                "row_count_raw": {"type": ["integer", "null"], "minimum": 0},
                "row_count_clean": {"type": ["integer", "null"], "minimum": 0},
                "caveats": {"type": "array", "items": {"type": "string"}},
                "reconciliation": {
                    "oneOf": [
                        {"type": "null"},
                        {"type": "object", "additionalProperties": {"type": ["string", "null"]}},
                    ],
                },
            },
        },
    },
}


def validate_dashboard_model(model: dict[str, Any]) -> dict[str, Any]:
    """Validate the API response shape and the cube's dynamic row widths."""
    errors = sorted(
        Draft202012Validator(DASHBOARD_MODEL_SCHEMA).iter_errors(model),
        key=lambda error: list(map(str, error.absolute_path)),
    )
    if errors:
        detail = "; ".join(
            f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
            for error in errors[:10]
        )
        raise ValueError(f"dashboard-model response failed schema validation: {detail}")

    cube = model["cube"]
    dims = len(cube["dims"])
    if len(cube["periods"]) != len(cube["period_labels"]) or len(cube["periods"]) != len(cube["partial"]) or len(cube["periods"]) != len(model["period_bounds"]):
        raise ValueError("dashboard-model period arrays have inconsistent lengths")
    if any(len(row) != dims + 4 for row in cube["rows"]):
        raise ValueError("dashboard-model dated cube row width does not match its dimensions")
    if any(len(row) != dims + 3 for row in cube["undated_rows"]):
        raise ValueError("dashboard-model undated cube row width does not match its dimensions")
    if any(len(row) != len(model["records"]["columns"]) for row in model["records"]["rows"]):
        raise ValueError("dashboard-model drill-down row width does not match its columns")
    if model["records"]["held"] != len(model["records"]["rows"]):
        raise ValueError("dashboard-model held record count does not match its rows")
    return model


def _unavailable_model(run_id: str, reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "run_id": run_id,
        "reason": reason,
        "meta": {"metric": "Records", "agg": "count"},
        "cube": {
            "periods": [], "period_labels": [], "partial": [], "dims": [], "rows": [], "undated_rows": [],
            "missing_date_rows": 0, "all_time_value": None, "all_time_rows": 0,
            "order_unique": False, "grain": "Period", "has_time": False,
        },
        "period_bounds": [],
        "dim_keys": {},
        "date_key": None,
        "metrics_registry": None,
        "currency": None,
        "currency_code": "",
        "currency_symbol": "",
        "kpi_definitions": [],
        "records": {
            "columns": [], "rows": [], "held": 0, "truncated": False,
            "total_clean_rows": None, "unavailable_reason": reason,
        },
        "governance": {
            "generated_at": None, "dataset_version": None, "data_source": None,
            "row_count_raw": None, "row_count_clean": None, "caveats": [],
            "reconciliation": None,
        },
    }


def _snake_case(value: Any) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value))
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    if not text or not text[0].isalpha():
        text = f"field_{text}" if text else "field"
    return text


def _sanitize(value: Any) -> Any:
    """Recursively replace NaN/Inf with None so the response is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _extract_cube(html_path: Path) -> dict[str, Any] | None:
    try:
        text = html_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = _DP_DATA.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("cube"), dict) else None


def _period_bounds(labels: list[str]) -> list[list[str] | None]:
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        return [None for _ in labels]
    out: list[list[str] | None] = []
    for label in labels:
        try:
            period = pd.Period(label)
            out.append([period.start_time.strftime("%Y-%m-%d"), period.end_time.strftime("%Y-%m-%d")])
        except (ValueError, TypeError):
            out.append(None)
    return out


def _records(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    rows = payload.get("records") or []
    columns: list[str] = []
    for row in rows[:200]:
        for key in row:
            if key not in columns:
                columns.append(key)
    total = len(rows)
    truncated = total > limit
    if truncated:
        step = math.ceil(total / limit)
        rows = rows[::step]
    return {
        "columns": columns,
        "rows": [[row.get(column) for column in columns] for row in rows],
        "held": len(rows),
        "truncated": truncated,
    }


def _cube_from_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Rebuild a bounded cube from the portable dashboard payload when HTML is missing."""
    rollup = payload.get("rollup")
    metrics_registry = payload.get("metrics_registry") if isinstance(payload.get("metrics_registry"), dict) else {}
    if isinstance(rollup, dict) and isinstance(rollup.get("rows"), list) and isinstance(rollup.get("undated_rows"), list):
        cube = dict(rollup)
        cube.setdefault("period_labels", list(cube.get("periods") or []))
        cube.setdefault("partial", [False] * len(cube.get("periods") or []))
        metadata = payload.get("metadata") or {}
        primary = next((item for item in (payload.get("kpis") or [])
                        if isinstance(item, dict) and item.get("key") == "primary_metric"), {})
        total_rows = int(rollup.get("all_time_rows") or metadata.get("row_count_clean") or 0)
        canonical = metrics_registry.get("canonical_revenue") or {}
        metric_value = canonical.get("value", rollup.get("all_time_value"))
        if metric_value is None:
            metric_value = primary.get("value")
        agg = primary.get("aggregation") if primary.get("aggregation") in {"sum", "mean", "count"} else "count"
        metric_label = str(canonical.get("label") or primary.get("label") or ("Records" if agg == "count" else "Measure"))
        meta = {
            "metric": metric_label,
            "agg": agg,
            "all_time_value": metric_value,
            "all_time_rows": total_rows,
            "analysis_rows": total_rows,
            "sampled": False,
            "rows_label": "Rows",
            "row_unit": "row",
            "source_rows": int(metadata.get("row_count_raw") or total_rows),
        }
        return {"cube": cube, "meta": meta}

    records = payload.get("records")
    filters = payload.get("filters")
    if not isinstance(records, list) or not isinstance(filters, dict):
        return None

    import pandas as pd

    dimensions = [
        item for item in filters.get("dimensions", [])
        if isinstance(item, dict) and item.get("key")
    ][:3]
    date_key = filters.get("date_field")
    metrics = payload.get("kpis") or []
    primary = next(
        (item for item in metrics if isinstance(item, dict) and item.get("metric_key")),
        {},
    )
    metric_key = primary.get("metric_key")
    agg = primary.get("aggregation") if primary.get("aggregation") in {"sum", "mean", "count"} else "count"
    metric_label = str(primary.get("label") or ("Records" if agg == "count" else metric_key))
    kpi_value = primary.get("value")
    canonical = metrics_registry.get("canonical_revenue") or {}
    if canonical.get("value") is not None:
        kpi_value = canonical.get("value")
    if canonical.get("label"):
        metric_label = str(canonical.get("label"))

    dim_values: list[list[str]] = []
    for dim in dimensions:
        values = dim.get("values") or []
        dim_values.append([str(value) for value in values])

    periods: list[str] = []
    period_labels: list[str] = []
    registry_periods = (metrics_registry.get("periods") or {}).get("values") or []
    period_by_record: list[str | None] = []
    if date_key:
        grain = str((metrics_registry.get("periods") or {}).get("grain") or "Month").casefold()
        period_frequency = next((freq for name, freq in (
            ("day", "D"), ("week", "W"), ("month", "M"), ("quarter", "Q"), ("year", "Y")
        ) if name in grain), "M")
        for record in records:
            raw = record.get(date_key) if isinstance(record, dict) else None
            stamp = pd.to_datetime(raw, errors="coerce", utc=True)
            period_by_record.append(None if pd.isna(stamp) else str(stamp.tz_convert(None).to_period(period_frequency)))
        periods = [str(item.get("period")) for item in registry_periods if item.get("period")] or sorted({value for value in period_by_record if value is not None})
        period_labels = [str(item.get("label") or item.get("period")) for item in registry_periods if item.get("period")]
        if len(period_labels) != len(periods):
            period_labels = periods[:]
    else:
        period_by_record = [None] * len(records)
    period_index = {value: index for index, value in enumerate(periods)}
    dim_indices = [{value: index for index, value in enumerate(values)} for values in dim_values]

    def add(target: dict[tuple[Any, ...], list[float]], key: tuple[Any, ...], record: dict[str, Any]) -> None:
        value = record.get(metric_key) if metric_key else 1
        try:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError
            non_null = 1.0
        except (TypeError, ValueError, OverflowError):
            number, non_null = 0.0, 0.0
        item = target.setdefault(key, [0.0, 0.0, 0.0])
        item[0] += number if agg != "count" else 1.0
        item[1] += 1.0
        item[2] += non_null

    dated: dict[tuple[Any, ...], list[float]] = {}
    undated: dict[tuple[Any, ...], list[float]] = {}
    missing_date = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        bucket: list[int] = []
        for dim_index, dim in enumerate(dimensions):
            value = record.get(str(dim["key"]))
            value_text = str(value) if value is not None else "(missing)"
            if value_text not in dim_indices[dim_index]:
                dim_indices[dim_index][value_text] = len(dim_values[dim_index])
                dim_values[dim_index].append(value_text)
            bucket.append(dim_indices[dim_index][value_text])
        period = period_by_record[index] if index < len(period_by_record) else None
        if period is None or period not in period_index:
            missing_date += 1
            add(undated, tuple(bucket), record)
        else:
            add(dated, (period_index[period], *bucket), record)

    cube = {
        "periods": periods,
        "period_labels": period_labels or periods[:],
        "partial": [item.get("status") == "partial" for item in registry_periods] if len(registry_periods) == len(periods) else [False] * len(periods),
        "dims": [
            {"key": str(dim["key"]), "label": str(dim.get("label") or dim["key"]), "values": values}
            for dim, values in zip(dimensions, dim_values)
        ],
        "rows": [[*key, *values] for key, values in sorted(dated.items())],
        "undated_rows": [[*key, *values] for key, values in sorted(undated.items())],
        "missing_date_rows": missing_date,
        "all_time_value": _sanitize(kpi_value if isinstance(kpi_value, (int, float)) else None),
        "all_time_rows": int((payload.get("metadata") or {}).get("row_count_clean") or len(records)),
        "order_unique": False,
        "grain": "Month" if date_key else "Dataset",
        "has_time": bool(date_key and periods),
    }
    return {"cube": cube, "meta": {
        "title": metric_label,
        "metric": metric_label,
        "agg": agg,
        "all_time_value": cube["all_time_value"],
        "all_time_rows": cube["all_time_rows"],
        "analysis_rows": len(records),
        "sampled": cube["all_time_rows"] > len(records),
        "rows_label": "records",
        "source_rows": int((payload.get("metadata") or {}).get("row_count_raw") or len(records)),
    }}


def _signoff(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "metric_reconciliation_signoff.csv"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle), None)
    except (OSError, csv.Error):
        return None
    return dict(row) if row else None


def load_dashboard_model(
    run_dir: Path, *, max_records: int | None = None, exports_status: str | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    max_records = max_records or int(os.environ.get("DATAPILOT_DASHBOARD_API_MAX_RECORDS", MAX_RECORDS_DEFAULT))
    max_payload_bytes = int(float(os.environ.get("DATAPILOT_DASHBOARD_MAX_PAYLOAD_MB", MAX_PAYLOAD_MB_DEFAULT)) * 1024 * 1024)

    payload_path = run_dir / "dashboard_payload.json"
    payload: dict[str, Any] = {}
    records_reason = None
    if payload_path.is_file():
        if payload_path.stat().st_size > max_payload_bytes:
            records_reason = "dashboard_payload.json is too large to load; the drill-down table is unavailable."
        else:
            payload = _read_json(payload_path) or {}
    else:
        records_reason = "dashboard_payload.json was not found; the drill-down table is unavailable."

    packed = _extract_cube(run_dir / "interactive_dashboard.html")
    if packed is None and payload:
        packed = _cube_from_payload(payload)
        if packed is not None:
            records_reason = "The interactive HTML cube was unavailable; charts use the bounded dashboard payload."
    if packed is None:
        if exports_status is None:
            package_status = _read_json(run_dir / "analyst_package_status.json") or {}
            package_state = str(package_status.get("status") or "").casefold()
            if package_state == "failed":
                exports_status = "failed"
            elif package_state in {"completed", "partial", "ok"}:
                exports_status = "completed"
            elif all((run_dir / name).is_file() for name in ("interactive_dashboard.html", "dashboard_payload.json")):
                exports_status = "completed"
            else:
                exports_status = "pending"
        if exports_status in {"pending", "running", "building"}:
            reason = "Exports are still being generated. The interactive dashboard will be available when export generation finishes."
        else:
            reason = "Neither an embedded dashboard cube nor a usable dashboard payload was found for this run."
        return validate_dashboard_model(_unavailable_model(run_dir.name, reason))

    cube = packed["cube"]
    meta = dict(packed.get("meta") or {})
    gov_meta = payload.get("metadata") or {}
    filters = payload.get("filters") or {}
    payload_keys = {item.get("key") for item in (filters.get("dimensions") or []) if isinstance(item, dict)}
    record_columns = set((payload.get("records") or [{}])[0].keys()) if payload.get("records") else set()

    dim_keys: dict[str, str | None] = {}
    for dim in cube.get("dims") or []:
        candidate = _snake_case(dim.get("key"))
        dim_keys[str(dim.get("key"))] = candidate if (candidate in record_columns or candidate in payload_keys) else None

    relational = _read_json(run_dir / "relational_analysis.json") or {}
    found_currency = {
        "code": gov_meta.get("currency_code"),
        "symbol": gov_meta.get("currency_symbol"),
    }
    if not found_currency.get("code") and isinstance(relational, dict):
        found_currency = relational.get("currency") or {}
    from .currency import CODE_SYMBOLS, KNOWN_CODES, dashboard_currency
    currency = dashboard_currency(found_currency if isinstance(found_currency, dict) else None)
    # A run's persisted currency is authoritative if the server environment changed
    # after that run was generated.
    stored_code = str(found_currency.get("code") or "").upper() if isinstance(found_currency, dict) else ""
    if stored_code in KNOWN_CODES:
        currency["code"] = stored_code
        currency["locale"] = KNOWN_CODES[stored_code]
        currency["symbol"] = str((found_currency or {}).get("symbol") or CODE_SYMBOLS.get(stored_code, stored_code))

    records = _records(payload, max_records) if payload.get("records") is not None else {"columns": [], "rows": [], "held": 0, "truncated": False}
    model = {
        "available": True,
        "run_id": run_dir.name,
        "reason": None,
        "meta": meta,
        "cube": cube,
        "period_bounds": _period_bounds([str(p) for p in cube.get("periods") or []]),
        "dim_keys": dim_keys,
        "date_key": filters.get("date_field"),
        "metrics_registry": payload.get("metrics_registry") if isinstance(payload.get("metrics_registry"), dict) else None,
        "currency": currency,
        "currency_code": currency["code"],
        "currency_symbol": currency["symbol"],
        "kpi_definitions": gov_meta.get("kpi_definitions") or [],
        "records": {**records, "total_clean_rows": gov_meta.get("row_count_clean"), "unavailable_reason": records_reason},
        "governance": {
            "generated_at": gov_meta.get("generated_at"),
            "dataset_version": gov_meta.get("dataset_version"),
            "data_source": gov_meta.get("data_source"),
            "row_count_raw": gov_meta.get("row_count_raw"),
            "row_count_clean": gov_meta.get("row_count_clean"),
            "caveats": gov_meta.get("caveats") or [],
            "reconciliation": _signoff(run_dir),
        },
    }
    return validate_dashboard_model(_sanitize(model))
