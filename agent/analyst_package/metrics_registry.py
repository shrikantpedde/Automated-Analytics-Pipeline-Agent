"""Canonical, full-population metric values shared by every deliverable."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import re
from typing import Any

import pandas as pd

from .engine import label


def _cents(value: Any) -> float | None:
    try:
        return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    except (ValueError, TypeError, ArithmeticError):
        return None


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

    values = pd.to_numeric(frame[metric], errors="coerce").replace(
        [float("inf"), float("-inf")], pd.NA
    )
    labels = frame[dimension].astype("string").fillna("(missing)").replace("", "(missing)")
    grouped = values.groupby(labels, dropna=False).sum(min_count=1).dropna()
    denominator = canonical_value if canonical_value is not None else _cents(grouped.sum())
    records: list[dict[str, Any]] = []
    for label, raw_value in grouped.items():
        amount = _cents(raw_value)
        share = round((amount / denominator * 100), 2) if amount is not None and denominator not in (None, 0) else None
        records.append({"label": str(label), "value": amount, "share_pct": share})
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
    raw_value = totals.get("primary_revenue_value")
    if raw_value is None:
        raw_value = next(
            (item.get("value") for item in ctx.analysis.kpis if item.get("key") in {"metric_total", "total_gmv"}),
            None,
        )
    canonical_value = _cents(raw_value)
    currency = ctx.currency or {}
    return {
        "version": 1,
        "canonical_revenue": {
            "label": str(totals.get("primary_revenue_label") or (label(metric) if metric else "Primary Metric")),
            "value": canonical_value,
            "source_column": totals.get("metric_column") or metric,
            "aggregation": str(getattr(ctx.analysis.fields, "metric_agg", "sum") or "sum"),
            "currency_code": currency.get("code"),
            "currency_symbol": currency.get("symbol"),
        },
        "country_shares": _country_shares(ctx, canonical_value),
        "periods": _periods(ctx),
        "revenue_bridge": _bridge(ctx),
    }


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
        registered = [item for item in values if item.get("label") in full.index]
        if not registered:
            continue
        labels = [item["label"] for item in registered]
        full = full.loc[labels].copy()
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
