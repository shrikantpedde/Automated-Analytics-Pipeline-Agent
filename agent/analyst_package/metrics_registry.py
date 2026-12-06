"""Canonical, full-population metric values shared by every deliverable."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .engine import label
from agent.config import duckdb_connection_config
from agent.sql_utils import qi, ql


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


def _cents(value: Any) -> float | None:
    try:
        return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    except (ValueError, TypeError, ArithmeticError):
        return None


def _full_population_metric_value(ctx: Any, metric: str, aggregation: str) -> Any:
    """Recompute the canonical metric from its complete source when one is available."""
    source = _duckdb_source(ctx)
    if not source or metric not in ctx.frame.columns:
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

    import duckdb

    connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        return connection.execute(f"SELECT {select_expression} FROM {source}").fetchone()[0]
    finally:
        connection.close()


def _full_population_order_count(ctx: Any) -> dict[str, Any] | None:
    """Register a distinct order total only when a complete source and order key exist."""
    source = _duckdb_source(ctx)
    if not source:
        return None
    candidates = [str(column) for column in ctx.frame.columns]
    order_columns = [
        column for column in candidates
        if re.search(r"order", _normalized_name(column))
        and re.search(r"(?:id|key|number)$", _normalized_name(column))
    ]
    if not order_columns:
        return None
    column = next((name for name in order_columns if _normalized_name(name) == "orderid"), order_columns[0])
    import duckdb

    connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        value = connection.execute(
            f"SELECT COUNT(DISTINCT CAST({qi(column)} AS VARCHAR)) FROM {source}"
        ).fetchone()[0]
    finally:
        connection.close()
    if value is None:
        return None
    return {
        "label": "Distinct Orders",
        "value": int(value),
        "source_column": column,
        "aggregation": "count_distinct",
    }


def _normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _country_column(frame: pd.DataFrame, dimensions: list[str]) -> str | None:
    candidates = [*dimensions, *[str(column) for column in frame.columns]]
    for column in dict.fromkeys(candidates):
        if column not in frame.columns:
            continue
        normalized = _normalized_name(column)
        if normalized in {"country", "countryname", "countrycode"}:
            return column
    return None


def _country_shares(ctx: Any, canonical_value: float | None) -> dict[str, Any]:
    frame = ctx.frame
    fields = ctx.analysis.fields
    metric = getattr(fields, "metric", None)
    dimension = _country_column(frame, list(getattr(fields, "dims", []) or []))
    if not metric or metric not in frame.columns or not dimension:
        return {"dimension": dimension, "denominator": canonical_value, "values": [], "reconciles": None}
    aggregation = str(getattr(fields, "metric_agg", "sum") or "sum").casefold()
    if aggregation != "sum":
        # Country contribution shares only reconcile for additive measures. A
        # mean, rate, or score cannot be reconciled to its sum-by-country values.
        return {
            "dimension": dimension,
            "denominator": canonical_value,
            "grouped_total": None,
            "reconciliation_adjustments": [],
            "reconciled_total": None,
            "reconciles": None,
            "values": [],
        }

    records: list[dict[str, Any]] = []
    source = _duckdb_source(ctx)
    if source:
        import duckdb
        metric_expr = _full_metric_expression(ctx, metric)
        dimension_expr = f"COALESCE(NULLIF(TRIM(CAST({qi(dimension)} AS VARCHAR)), ''), '(missing)')"
        connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
        try:
            grouped_rows = connection.execute(
                f"SELECT {dimension_expr} AS label, COUNT(*) AS records, "
                f"SUM({metric_expr}) FILTER (WHERE {metric_expr} IS NOT NULL AND isfinite({metric_expr})) AS value "
                f"FROM {source} GROUP BY 1 HAVING value IS NOT NULL ORDER BY ABS(value) DESC, label"
            ).fetchall()
        finally:
            connection.close()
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
    adjustments = ([{
        "label": "Unmatched merchandise credits (not attributed to a country)",
        "value": adjustment,
        "reason": "The bridge deducts unmatched credits from canonical revenue; the source evidence does not support assigning those credits to a country.",
    }] if adjustment_is_explained and adjustment not in (None, 0) else [])
    reconciled_total = _cents((grouped_total or 0.0) + sum(item["value"] or 0.0 for item in adjustments))
    reconciles = (abs(reconciled_total - denominator) <= 0.01) if denominator is not None else None
    return {
        "dimension": dimension,
        "denominator": denominator,
        "grouped_total": grouped_total,
        "reconciliation_adjustments": adjustments,
        "reconciled_total": reconciled_total,
        "reconciles": reconciles,
        "values": records,
    }


def _periods(ctx: Any) -> dict[str, Any]:
    candidate = getattr(ctx.analysis, "timeseries", {})
    timeseries = candidate if isinstance(candidate, dict) else {}
    series = timeseries.get("series")
    rows: list[dict[str, Any]] = []
    source = _duckdb_source(ctx)
    date = getattr(ctx.analysis.fields, "date", None)
    metric = getattr(ctx.analysis.fields, "metric", None)
    grain = str(timeseries.get("grain") or "M")
    if source and date and date in ctx.frame.columns:
        import duckdb
        date_column = qi(date)
        if pd.api.types.is_datetime64_any_dtype(ctx.frame[date].dtype):
            date_expr = f"CAST({date_column} AS TIMESTAMP)"
        else:
            date_expr = f"TRY_CAST({date_column} AS TIMESTAMP)"
        grain_units = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}
        unit = grain_units.get(grain.upper(), "month")
        period_expr = f"DATE_TRUNC('{unit}', {date_expr})"
        if metric and metric in ctx.frame.columns:
            metric_expr = _full_metric_expression(ctx, metric)
            aggregation = str(getattr(ctx.analysis.fields, "metric_agg", "sum") or "sum").casefold()
            finite = f"{metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE))"
            aggregate = f"AVG({metric_expr}) FILTER (WHERE {finite})" if aggregation == "mean" else f"SUM({metric_expr}) FILTER (WHERE {finite})"
        else:
            aggregate = "COUNT(*)"
        connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
        try:
            period_rows = connection.execute(
                f"SELECT {period_expr} AS period_start, {aggregate} AS value "
                f"FROM {source} WHERE {date_expr} IS NOT NULL GROUP BY 1 ORDER BY 1"
            ).fetchall()
        finally:
            connection.close()
        partial_by_period = {}
        if isinstance(series, pd.DataFrame) and not series.empty:
            for period, record in series.iterrows():
                partial_by_period[str(period)] = bool(record.get("partial", record.get("excluded_from_growth", False)))
        for period_start, raw_value in period_rows:
            period_text = str(pd.Period(pd.Timestamp(period_start), freq=grain))
            partial = partial_by_period.get(period_text, False)
            rows.append({
                "period": period_text,
                "value": _cents(raw_value),
                "status": "partial" if partial else "complete",
                "label": f"{period_text} ({'partial' if partial else 'complete'})",
            })
        latest = rows[-1] if rows else None
        return {
            "grain": str(timeseries.get("grain_name") or timeseries.get("grain") or ""),
            "values": rows,
            "latest_period": latest,
            "latest_period_label": latest["label"] if latest else None,
        }
    if isinstance(series, pd.DataFrame) and not series.empty and "value" in series.columns:
        for period, row in series.iterrows():
            partial = bool(row.get("partial", row.get("excluded_from_growth", False)))
            period_text = str(period)
            rows.append({
                "period": period_text,
                "value": _cents(row.get("value")),
                "status": "partial" if partial else "complete",
                "label": f"{period_text} (partial)" if partial else period_text,
            })
    latest = rows[-1] if rows else None
    if latest:
        latest["label"] = f"{latest['period']} ({latest['status']})"
    return {
        "grain": str(timeseries.get("grain_name") or timeseries.get("grain") or ""),
        "values": rows,
        "latest_period": latest,
        "latest_period_label": latest["label"] if latest else None,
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


def build_metrics_registry(ctx: Any) -> dict[str, Any]:
    """Create the one run-level source for headline, country, period, and bridge metrics."""
    reconciliation = (ctx.audit or {}).get("dataset_reconciliation") or {}
    totals = reconciliation.get("metric_totals") or {}
    metric = ctx.analysis.fields.metric
    aggregation = str(getattr(ctx.analysis.fields, "metric_agg", "sum") or "sum")
    raw_value = totals.get("primary_revenue_value")
    if raw_value is None:
        raw_value = next(
            (item.get("value") for item in ctx.analysis.kpis if item.get("key") in {"metric_total", "total_gmv"}),
            None,
        )
    source_row_count = int(getattr(ctx, "source_row_count", len(ctx.frame)) or 0)
    sampled_frame = source_row_count > len(ctx.frame)
    full_value = _full_population_metric_value(ctx, metric, aggregation) if metric and sampled_frame else None
    if full_value is not None:
        raw_value = full_value
    canonical_value = _cents(raw_value)
    currency = ctx.currency or {}
    registry = {
        "version": 1,
        "canonical_revenue": {
            "label": str(totals.get("primary_revenue_label") or (label(metric) if metric else "Primary Metric")),
            "value": canonical_value,
            "source_column": totals.get("metric_column") or metric,
            "aggregation": aggregation,
            "currency_code": currency.get("code"),
            "currency_symbol": currency.get("symbol"),
        },
        "country_shares": _country_shares(ctx, canonical_value),
        "periods": _periods(ctx),
        "revenue_bridge": _bridge(ctx),
    }
    canonical_orders = _full_population_order_count(ctx)
    if canonical_orders is not None:
        registry["canonical_orders"] = canonical_orders
    return registry


def metrics_registry_for(ctx: Any) -> dict[str, Any]:
    registry = getattr(ctx, "metrics_registry", None)
    if not isinstance(registry, dict) or not registry:
        registry = build_metrics_registry(ctx)
        ctx.metrics_registry = registry
    return registry


def apply_country_shares_to_segments(analysis: Any, registry: dict[str, Any]) -> None:
    """Use registered country numerators and denominator in every segment renderer."""
    country = registry.get("country_shares") or {}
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
