"""Shared semantic and time-series guardrails for DataPilot analytics."""
from __future__ import annotations

import re
import statistics
from typing import Any, Iterable


_FREE_TEXT = ("message", "comment", "description", "title", "reviewtext", "freeform", "remark", "notes")
_MEASUREMENT_TOKENS = {
    "amount", "balance", "baud", "bit", "bpm", "cm", "dl", "flow", "frame",
    "glucose", "hash", "heart", "kg", "mg", "mm", "ms", "pulse", "rate",
    "respiratory", "sample", "sampling", "score", "temp", "temperature",
}
_LIFECYCLE = {
    "delivered", "canceled", "cancelled", "pending", "processing", "shipped", "invoiced",
    "approved", "unavailable", "created", "returned", "refunded", "active", "inactive",
    "completed", "failed", "rejected", "open", "closed", "fulfilled",
}


def normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def is_internal_column(name: str) -> bool:
    """Return whether a field is pipeline metadata rather than business data."""
    return str(name).startswith("_")


def verified_primary_metric(
    semantic_profile: dict[str, Any] | None,
    metric_verification: dict[str, Any] | None,
    *,
    available_columns: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Resolve the primary metric and its reportability from shared audit metadata.

    The result is metric-scoped: a hard block carries a reason for suppressing
    dependent calculations while leaving unrelated row counts and dimensions usable.
    """
    profile = semantic_profile or {}
    verification = metric_verification or {}
    if hasattr(profile, "to_dict"):
        profile = profile.to_dict()
    if hasattr(verification, "to_dict"):
        verification = verification.to_dict()
    preferred = profile.get("primary_metric") if isinstance(profile, dict) else None
    if isinstance(verification, dict) and "reportable" not in verification and "metric_name" not in verification:
        candidate = verification.get(preferred) if preferred else None
        if isinstance(candidate, dict) and "reportable" in candidate:
            verification = candidate
    if isinstance(verification, dict) and "verification" in verification and "reportable" not in verification:
        verification = verification.get("verification") or {}
    metric = (verification.get("metric_name") if isinstance(verification, dict) else None) or profile.get("primary_metric")
    blocks = [item for item in (verification.get("findings", []) if isinstance(verification, dict) else [])
              if isinstance(item, dict) and item.get("kind") == "hard_block"]
    reportable = bool(verification.get("reportable", True)) if isinstance(verification, dict) else True
    columns = None if available_columns is None else [str(column) for column in available_columns]
    if metric and columns is not None and str(metric) not in columns:
        norm_lookup = {normalized_name(col): col for col in columns}
        aliased = norm_lookup.get(normalized_name(str(metric)))
        if aliased:
            metric = aliased
        else:
            reportable = False
            blocks = [*blocks, {"code": "metric_column_missing", "kind": "hard_block",
                                "message": f"The verified primary metric {metric!r} is not present in the analysis table."}]
    reasons = [str(item.get("message")) for item in blocks if item.get("message")]
    return {
        "metric_name": str(metric) if metric else None,
        "reportable": reportable,
        "hard_blocks": blocks,
        "block_reason": "; ".join(reasons) if reasons else None,
        "verification": verification,
    }


def classify_column_role(name: str, values: Iterable[Any] | None = None, dtype: str | None = None) -> str:
    """Classify a column by meaning before applying numeric or segment statistics."""
    if is_internal_column(name):
        return "internal_metadata"
    normalized = normalized_name(name)
    if any(token in normalized for token in _FREE_TEXT):
        return "free_text"
    split_name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    name_tokens = set(re.findall(r"[a-z0-9]+", split_name.casefold()))
    dtype_upper = str(dtype or "").upper()
    if name_tokens.intersection({"date", "datetime", "time", "timestamp"}) or any(
        tok in dtype_upper for tok in ("DATE", "TIME", "TIMESTAMP")
    ):
        return "datetime"
    if name_tokens.intersection({"lat", "latitude", "lng", "lon", "longitude"}):
        return "geolocation_coordinate"
    if any(token in normalized for token in ("zip", "postalcode", "postcode")):
        return "geographic_identifier"
    if "rating" in normalized or "score" in normalized or normalized.endswith("stars"):
        return "bounded_ordinal"
    if (
        any(token in name_tokens for token in ("port", "protocol"))
        or (
            any(token in name_tokens for token in ("status", "state"))
            and any(token in dtype_upper for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT"))
        )
    ):
        return "categorical"

    dim_attr_tokens = {"state", "country", "region", "province", "category", "status", "type", "method", "tier"}
    explicit_key_suffix = (
        normalized.endswith(("id", "fk", "pk", "uuid", "guid"))
        or bool(name_tokens.intersection({"id", "fk", "pk", "uuid", "guid"}))
    )
    has_dim_attr = bool(name_tokens & dim_attr_tokens) or normalized.endswith(tuple(dim_attr_tokens))
    if has_dim_attr and not explicit_key_suffix:
        sample_vals = [] if values is None else [str(v).strip().casefold() for v in values if v is not None]
        if "status" in name_tokens or normalized.endswith("status"):
            return "lifecycle_status"
        if name_tokens.intersection({"state", "country", "region", "province"}) or normalized.endswith(("state", "country", "region", "province")):
            return "geography"
        if "category" in name_tokens or normalized.endswith("category"):
            return "business_lever"
        if sample_vals and any(v in _LIFECYCLE for v in sample_vals):
            return "lifecycle_status"
        return "categorical"

    if (
        any(token in normalized for token in ("uuid", "guid", "hash", "code", "index", "idx", "rownum", "surrogate"))
        or normalized.endswith(("id", "fk", "pk"))
        or bool(name_tokens.intersection({"fk", "pk"}))
        or (normalized.startswith("id") and len(normalized) <= 4)
        or normalized in {"id", "fk", "pk", "key", "index", "code", "hash"}
        or (
            bool(name_tokens.intersection({"invoice", "sku", "number", "reference", "ref"}))
            and not name_tokens.intersection({"amount", "count", "date", "price", "revenue", "sales", "time", "total", "value"})
        )
    ):
        return "identifier"

    measurement_name = bool(name_tokens & _MEASUREMENT_TOKENS) or bool(re.search(
        r"(?:mgdl|bpm|kg|cm|mm|ms|celsius|fahrenheit)$", normalized
    ))
    is_floating_column = any(token in dtype_upper for token in ("DOUBLE", "FLOAT", "REAL"))

    # Dynamic uniqueness ratio & integer sequence detection (no hardcoded domain names)
    if values is not None:
        raw_vals = [v for v in values if v is not None and str(v).strip() != ""]
        if len(raw_vals) >= 15:
            uniqueness_ratio = len(set(raw_vals)) / len(raw_vals)
            has_fractional_values = False
            if not is_floating_column and not measurement_name:
                try:
                    has_fractional_values = any(
                        float(value) % 1 != 0 for value in raw_vals
                        if isinstance(value, (int, float)) or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", str(value).strip())
                    )
                except (TypeError, ValueError, OverflowError):
                    has_fractional_values = False
            if uniqueness_ratio >= 0.95 and not is_floating_column and not measurement_name and not has_fractional_values:
                try:
                    int_vals = [int(float(v)) for v in raw_vals]
                    if len(int_vals) == len(raw_vals):
                        min_v, max_v = min(int_vals), max(int_vals)
                        span = max_v - min_v + 1
                        # Near-consecutive integers or strictly monotonic sequence = identifier
                        if span > 0 and span <= len(int_vals) * 1.25:
                            return "identifier"
                        if all(int_vals[i] < int_vals[i + 1] for i in range(min(len(int_vals) - 1, 100))):
                            return "identifier"
                except (ValueError, TypeError, OverflowError):
                    pass

                # High uniqueness non-numeric string identifier
                metric_tokens = ("revenue", "amount", "price", "cost", "total", "spend", "sales", "gmv", "val", "count", "qty", "margin")
                if not any(t in normalized for t in metric_tokens) and uniqueness_ratio >= 0.98:
                    return "identifier"

    sample = [] if values is None else [str(v).strip().casefold() for v in values if v is not None]
    lifecycle_share = sum(v in _LIFECYCLE for v in sample) / len(sample) if sample else 0.0
    if "status" in normalized or "state" in normalized:
        if lifecycle_share >= 0.2 or ("status" in normalized and not sample):
            return "lifecycle_status"
        if "state" in normalized:
            return "geography"
        return "business_segment"
    if sample and len(set(sample)) <= 5 and all(re.fullmatch(r"[1-5](?:\.0)?", v) for v in sample):
        return "bounded_ordinal"
    if any(token in normalized for token in ("category", "payment", "seller", "product", "freight", "shipping", "delivery", "sla")):
        return "business_lever"
    if dtype and any(token in dtype.upper() for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")):
        return "numeric_measure"
    return "categorical"


def is_free_text_column(name: str) -> bool:
    return classify_column_role(name) == "free_text"


def is_geography_or_lifecycle(name: str, values: Iterable[Any] | None = None) -> bool:
    return classify_column_role(name, values) in {"geography", "geographic_identifier", "geolocation_coordinate", "lifecycle_status"}


def is_derived_pair(left: str, right: str, correlation: float | None = None) -> tuple[bool, str | None]:
    """Flag common deterministic derivations and accounting-identity numeric measures."""
    a, b = normalized_name(left), normalized_name(right)
    pair = {a, b}
    known = (
        {"deliverydelaydays", "deliverydays"},
        {"deliverydelaydays", "estimateddeliverydays"},
        {"deliverydelaydays", "deliverydaysestimated"},
        {"deliverydelaydays", "estimateddays"},
        {"shippinglagdays", "shippingdays"},
        {"averageordervalue", "gmv"},
        {"averageordervalue", "orders"},
        {"freighttopriceratio", "freightvalue"},
        {"freighttopriceratio", "price"},
        {"gmv", "paymentvalue"},
        {"gmv", "unitprice"},
        {"gmv", "price"},
        {"gmv", "itemprice"},
        {"gmv", "freightvalue"},
        {"gmv", "subtotal"},
        {"gmv", "total"},
        {"gmv", "ordertotal"},
        {"revenue", "paymentvalue"},
        {"revenue", "unitprice"},
        {"revenue", "price"},
        {"revenue", "itemprice"},
        {"revenue", "freightvalue"},
        {"revenue", "subtotal"},
        {"revenue", "total"},
        {"sales", "unitprice"},
        {"sales", "price"},
        {"sales", "subtotal"},
        {"sales", "total"},
        {"paymentvalue", "unitprice"},
        {"paymentvalue", "price"},
        {"paymentvalue", "itemprice"},
        {"paymentvalue", "freightvalue"},
        {"paymentvalue", "subtotal"},
        {"paymentvalue", "total"},
        {"unitprice", "total"},
        {"price", "total"},
        {"subtotal", "total"},
    )
    if pair in known:
        return True, "deterministic accounting identity or component derivation"
    accounting_components = {
        "gmv", "revenue", "sales", "totalsales", "grosssales", "netsales",
        "paymentvalue", "ordertotal", "subtotal", "total", "unitprice", "price",
        "itemprice", "linetotal", "freightvalue", "freight", "shipping", "tax",
    }
    if a in accounting_components and b in accounting_components and correlation is not None and abs(float(correlation)) >= 0.85:
        return True, "deterministic accounting-identity component collinearity"
    if correlation is not None and abs(float(correlation)) >= 0.98:
        return True, "near-perfect collinearity (|r| >= 0.98)"
    return False, None


def detect_boundary_cutoffs(
    periods: Iterable[Any],
    volumes: Iterable[Any],
    *,
    threshold: float = 0.20,
    baseline_periods: int = 3,
    baseline_median: bool = False,
    trailing_only: bool = False,
) -> tuple[list[bool], list[str]]:
    """Mark low-volume leading/trailing periods against adjacent three-period baselines.

    If a cutoff starts several periods before the final partial period, walk inward from
    the edge until the count recovers. Interior seasonality is not used to label periods.
    """
    labels, counts = list(periods), []
    for value in volumes:
        try:
            counts.append(max(0.0, float(value)))
        except (TypeError, ValueError):
            counts.append(0.0)
    n = min(len(labels), len(counts))
    flags, reasons = [False] * n, [""] * n
    if n < baseline_periods + 1:
        return flags, reasons

    def below_boundary_baseline(index: int, baseline_indices) -> tuple[bool, float] | None:
        base_ids = list(baseline_indices(index))
        if len(base_ids) != baseline_periods or any(j < 0 or j >= n for j in base_ids):
            return None
        baseline_values = [counts[j] for j in base_ids]
        baseline = (
            float(statistics.median(baseline_values)) if baseline_median
            else sum(baseline_values) / baseline_periods
        )
        return baseline > 0 and counts[index] < threshold * baseline, baseline

    def walk(
        indices: Iterable[int],
        baseline_indices,
        *,
        continue_through_one_recovery: bool = False,
    ) -> None:
        for index in indices:
            score = below_boundary_baseline(index, baseline_indices)
            if score is None:
                break
            sparse, baseline = score
            if not sparse:
                next_is_sparse = (
                    continue_through_one_recovery
                    and index + 1 < n
                    and (next_score := below_boundary_baseline(index + 1, baseline_indices)) is not None
                    and next_score[0]
                )
                if next_is_sparse:
                    continue
                break
            flags[index] = True
            baseline_label = "median" if baseline_median else "average"
            reasons[index] = f"Volume {counts[index]:.0f} is below {threshold:.0%} of adjacent {baseline_periods}-period {baseline_label} ({baseline:.1f})."

    if not trailing_only:
        walk(
            range(n), lambda i: range(i + 1, i + 1 + baseline_periods),
            continue_through_one_recovery=True,
        )
    walk(range(n - 1, -1, -1), lambda i: range(i - baseline_periods, i))
    return flags, reasons

