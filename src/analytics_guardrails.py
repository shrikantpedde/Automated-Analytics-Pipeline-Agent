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
        raw_vals = [v for v in values if v is not None and not isinstance(v, (list, tuple, dict, set)) and not hasattr(v, "__array__") and str(v).strip() != ""]
        if len(raw_vals) >= 15:
            try:
                uniqueness_ratio = len(set(raw_vals)) / len(raw_vals)
            except TypeError:
                uniqueness_ratio = len({str(v) for v in raw_vals}) / len(raw_vals)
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
                metric_tokens = (
                    "revenue", "amount", "price", "cost", "total", "spend", "sales", "gmv", "val", "count", "qty", "margin",
                    "precio", "importe", "monto", "ventas", "ingresos", "umsatz", "betrag", "preis",
                    "montant", "prix", "ventes", "receita", "faturamento", "valor",
                )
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
    active_days: Iterable[Any] | None = None,
    detect_interior_sparse: bool = False,
    median_volume_threshold: float = 0.10,
    min_active_days: int = 20,
) -> tuple[list[bool], list[str]]:
    """Mark partial/sparse periods at boundaries and (when enabled) interior gaps/ramp-ups."""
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

    if detect_interior_sparse and n > 0:
        day_counts: list[int] | None = None
        if active_days is not None:
            parsed_days = []
            for value in list(active_days)[:n]:
                try:
                    parsed_days.append(max(0, int(value or 0)))
                except (TypeError, ValueError):
                    parsed_days.append(0)
            if len(parsed_days) == n:
                day_counts = parsed_days
        has_daily_cadence = False
        if day_counts is not None:
            nonzero_days = [day_counts[i] for i in range(n) if counts[i] > 0]
            if nonzero_days and statistics.median(nonzero_days) >= min_active_days:
                has_daily_cadence = True

        positive_counts = [c for c in counts if c > 0]
        dataset_median = float(statistics.median(positive_counts)) if positive_counts else 0.0

        for index in range(n):
            extras: list[str] = []
            if has_daily_cadence and day_counts is not None and day_counts[index] < min_active_days:
                extras.append(f"Only {day_counts[index]} active day(s) (< {min_active_days} days)")
            if dataset_median > 0 and counts[index] < median_volume_threshold * dataset_median:
                extras.append(
                    f"Volume {counts[index]:.0f} is below {median_volume_threshold:.0%} of dataset median monthly volume ({dataset_median:.1f})."
                )
            if index + 1 < n and counts[index] > 0 and counts[index + 1] <= 0:
                extras.append("Followed by a zero-volume gap period.")
            if extras:
                flags[index] = True
                if not reasons[index]:
                    reasons[index] = "; ".join(extras)
                else:
                    reasons[index] = f"{reasons[index]}; {'; '.join(extras)}"
    return flags, reasons


def compute_weighted_cohort_retention(
    cohort_long: Any = None,
    *,
    cohort_sizes: Any = None,
    retention_matrix: Any = None,
    month_index: int = 1,
    min_cohort_size: int = 30,
    sparse_periods: Iterable[str] | None = None,
    last_complete_period: Any = None,
) -> tuple[float | None, dict[str, Any]]:
    """Compute cohort-size-weighted Month-N retention excluding sparse/incomplete cohorts.

    Returns ``(weighted_rate, metadata)`` where ``weighted_rate`` equals
    ``sum(retained_users) / sum(cohort_size)`` across complete, non-sparse cohorts.
    """
    import pandas as pd

    sparse_set = {str(item) for item in (sparse_periods or ()) if item is not None}
    last_period: pd.Period | None = None
    if last_complete_period is not None:
        try:
            last_period = (
                last_complete_period
                if isinstance(last_complete_period, pd.Period)
                else pd.Period(str(last_complete_period), freq="M")
            )
        except Exception:
            last_period = None

    sizes_map: dict[str, int] = {}
    retained_map: dict[str, float] = {}

    if cohort_long is not None and isinstance(cohort_long, pd.DataFrame) and not cohort_long.empty:
        req = {"cohort_month", "month_index", "cohort_size"}
        if req.issubset(cohort_long.columns):
            m0 = cohort_long.loc[pd.to_numeric(cohort_long["month_index"], errors="coerce") == 0]
            base_rows = m0 if not m0.empty else cohort_long.drop_duplicates("cohort_month")
            for _, row in base_rows.iterrows():
                cm = str(row["cohort_month"])
                sizes_map[cm] = int(pd.to_numeric(row["cohort_size"], errors="coerce") or 0)
            target_rows = cohort_long.loc[pd.to_numeric(cohort_long["month_index"], errors="coerce") == int(month_index)]
            for _, row in target_rows.iterrows():
                cm = str(row["cohort_month"])
                if "active_customers" in row and pd.notna(row["active_customers"]):
                    retained_map[cm] = float(row["active_customers"])
                elif "retention_rate" in row and pd.notna(row["retention_rate"]) and cm in sizes_map:
                    retained_map[cm] = float(row["retention_rate"]) * sizes_map[cm]
    elif retention_matrix is not None and isinstance(retention_matrix, pd.DataFrame) and not retention_matrix.empty:
        col_key: Any = month_index if month_index in retention_matrix.columns else (
            f"month_{month_index}" if f"month_{month_index}" in retention_matrix.columns else None
        )
        if cohort_sizes is not None and hasattr(cohort_sizes, "items"):
            for cm, sz in cohort_sizes.items():
                sizes_map[str(cm)] = int(sz or 0)
        if col_key is not None:
            for cm, val in retention_matrix[col_key].items():
                cm_str = str(cm)
                if pd.notna(val) and cm_str in sizes_map:
                    retained_map[cm_str] = float(val) * sizes_map[cm_str]

    if not sizes_map:
        return None, {"eligible_cohorts": 0, "total_cohort_size": 0, "total_retained": 0}

    max_size = max(sizes_map.values()) if sizes_map else 0
    size_floor = min_cohort_size if max_size >= min_cohort_size else 1

    # Infer last complete month from all cohort months if caller didn't supply one
    if last_period is None:
        parsed_periods = []
        for cm in sizes_map:
            try:
                parsed_periods.append(pd.Period(cm, freq="M"))
            except Exception:
                pass
        if parsed_periods:
            # Exclude cohorts whose target period isn't observed in retention data
            max_cohort = max(parsed_periods)
            # If retention_matrix was supplied, non-NaN tells us observed follow-up
            last_period = max_cohort

    total_size = 0
    total_retained = 0.0
    eligible_cohorts = 0
    for cm, size in sorted(sizes_map.items()):
        if size <= 0 or size < size_floor or cm in sparse_set:
            continue
        if last_period is not None:
            try:
                if pd.Period(cm, freq="M") + int(month_index) > last_period:
                    continue
            except Exception:
                pass
        elif cm not in retained_map:
            continue
        # If matrix was passed and the cell is explicitly NaN (right-censored), skip
        if retention_matrix is not None and isinstance(retention_matrix, pd.DataFrame) and not retention_matrix.empty:
            col_key = month_index if month_index in retention_matrix.columns else (
                f"month_{month_index}" if f"month_{month_index}" in retention_matrix.columns else None
            )
            if col_key is not None and cm in retention_matrix.index and pd.isna(retention_matrix.loc[cm, col_key]):
                continue
        total_size += size
        total_retained += float(retained_map.get(cm, 0.0))
        eligible_cohorts += 1

    if total_size <= 0 or eligible_cohorts == 0:
        return None, {"eligible_cohorts": 0, "total_cohort_size": 0, "total_retained": 0}
    return float(total_retained / total_size), {
        "eligible_cohorts": eligible_cohorts,
        "total_cohort_size": int(total_size),
        "total_retained": int(round(total_retained)),
        "min_cohort_size_applied": size_floor,
    }


def is_midnight_truncated_timestamp(
    con: Any,
    table_sql: str,
    column_sql: str,
    *,
    threshold: float = 0.95,
) -> bool:
    """Return True when >95% of non-null timestamps in column_sql fall at 00:00:00."""
    try:
        ts_expr = f"TRY_CAST({column_sql} AS TIMESTAMP)"
        row = con.execute(
            f"SELECT COUNT(*), COUNT(*) FILTER ("
            f"WHERE EXTRACT(HOUR FROM {ts_expr}) = 0 "
            f"AND EXTRACT(MINUTE FROM {ts_expr}) = 0 "
            f"AND EXTRACT(SECOND FROM {ts_expr}) = 0"
            f") FROM {table_sql} WHERE {ts_expr} IS NOT NULL"
        ).fetchone()
    except Exception:
        return False
    total = int((row[0] if row else 0) or 0)
    midnight = int((row[1] if row else 0) or 0)
    return bool(total > 0 and (midnight / total) > threshold)


def sql_deadline_breach_expr(
    delivered_expr: str,
    estimated_expr: str,
    *,
    midnight_truncated: bool = False,
) -> str:
    """Compare actual vs estimated timestamps at calendar-date granularity if midnight-truncated."""
    if midnight_truncated:
        return f"CAST({delivered_expr} AS DATE) > CAST({estimated_expr} AS DATE)"
    return f"{delivered_expr} > {estimated_expr}"


_COUNTRY_GEO_BOXES: tuple[dict[str, Any], ...] = (
    {"country": "Brazil", "codes": {"br", "bra", "brazil", "brasil"}, "lat_min": -34.0, "lat_max": 5.5, "lng_min": -74.0, "lng_max": -34.0, "max_distance_km": 4500.0},
    {"country": "United States", "codes": {"us", "usa", "united states"}, "lat_min": 18.5, "lat_max": 71.5, "lng_min": -179.0, "lng_max": -66.5, "max_distance_km": 8500.0},
    {"country": "United Kingdom", "codes": {"uk", "gb", "gbr", "united kingdom"}, "lat_min": 49.8, "lat_max": 60.9, "lng_min": -8.7, "lng_max": 1.8, "max_distance_km": 1200.0},
    {"country": "India", "codes": {"in", "ind", "india"}, "lat_min": 6.5, "lat_max": 37.5, "lng_min": 68.0, "lng_max": 97.5, "max_distance_km": 3500.0},
    {"country": "Canada", "codes": {"ca", "can", "canada"}, "lat_min": 41.5, "lat_max": 83.2, "lng_min": -141.0, "lng_max": -52.5, "max_distance_km": 6000.0},
    {"country": "Australia", "codes": {"au", "aus", "australia"}, "lat_min": -44.0, "lat_max": -10.0, "lng_min": 112.5, "lng_max": 154.0, "max_distance_km": 4200.0},
    {"country": "Germany", "codes": {"de", "deu", "germany"}, "lat_min": 47.2, "lat_max": 55.1, "lng_min": 5.8, "lng_max": 15.1, "max_distance_km": 1000.0},
    {"country": "France", "codes": {"fr", "fra", "france"}, "lat_min": 41.3, "lat_max": 51.2, "lng_min": -5.2, "lng_max": 9.7, "max_distance_km": 1200.0},
    {"country": "Mexico", "codes": {"mx", "mex", "mexico"}, "lat_min": 14.5, "lat_max": 32.8, "lng_min": -118.5, "lng_max": -86.5, "max_distance_km": 3400.0},
    {"country": "Japan", "codes": {"jp", "jpn", "japan"}, "lat_min": 24.0, "lat_max": 45.6, "lng_min": 122.9, "lng_max": 146.0, "max_distance_km": 3000.0},
)


def infer_geo_bounding_box(
    con: Any,
    table_sql: str,
    lat_sql: str,
    lng_sql: str,
    *,
    country_hint: str | None = None,
) -> dict[str, Any]:
    """Infer domestic geographic bounds and physically plausible max intra-country distance."""
    hint_norm = str(country_hint or "").strip().casefold()
    if hint_norm:
        for box in _COUNTRY_GEO_BOXES:
            if hint_norm in box["codes"]:
                return {**box, "detection_method": "country_hint"}

    default_box = {
        "country": "Global",
        "lat_min": -90.0,
        "lat_max": 90.0,
        "lng_min": -180.0,
        "lng_max": 180.0,
        "max_distance_km": 20004.0,
        "detection_method": "global_default",
    }
    try:
        row = con.execute(
            f"SELECT COUNT(*), "
            f"MEDIAN(TRY_CAST({lat_sql} AS DOUBLE)), "
            f"MEDIAN(TRY_CAST({lng_sql} AS DOUBLE)), "
            f"QUANTILE_CONT(TRY_CAST({lat_sql} AS DOUBLE), 0.02), "
            f"QUANTILE_CONT(TRY_CAST({lat_sql} AS DOUBLE), 0.98), "
            f"QUANTILE_CONT(TRY_CAST({lng_sql} AS DOUBLE), 0.02), "
            f"QUANTILE_CONT(TRY_CAST({lng_sql} AS DOUBLE), 0.98) "
            f"FROM {table_sql} "
            f"WHERE TRY_CAST({lat_sql} AS DOUBLE) BETWEEN -90 AND 90 "
            f"AND TRY_CAST({lng_sql} AS DOUBLE) BETWEEN -180 AND 180"
        ).fetchone()
    except Exception:
        return default_box

    total = int((row[0] if row else 0) or 0)
    if total == 0 or row[1] is None or row[2] is None:
        return default_box
    med_lat, med_lng = float(row[1]), float(row[2])
    lat_q02, lat_q98 = float(row[3]), float(row[4])
    lng_q02, lng_q98 = float(row[5]), float(row[6])

    for box in _COUNTRY_GEO_BOXES:
        if (
            box["lat_min"] <= med_lat <= box["lat_max"]
            and box["lng_min"] <= med_lng <= box["lng_max"]
        ):
            in_box = con.execute(
                f"SELECT COUNT(*) FROM {table_sql} "
                f"WHERE TRY_CAST({lat_sql} AS DOUBLE) BETWEEN {box['lat_min']} AND {box['lat_max']} "
                f"AND TRY_CAST({lng_sql} AS DOUBLE) BETWEEN {box['lng_min']} AND {box['lng_max']}"
            ).fetchone()[0]
            if int(in_box or 0) / max(1, total) >= 0.85:
                return {**box, "detection_method": "centroid_majority"}

    # Fallback when not matching a listed country box: if 96% of coordinates lie within a
    # single regional cluster (<= 45 deg span), exclude gross GPS sign-flip/hemisphere corruption.
    if (lat_q98 - lat_q02) <= 45.0 and (lng_q98 - lng_q02) <= 45.0:
        return {
            "country": "Detected Region",
            "lat_min": max(-90.0, round(lat_q02 - 3.0, 4)),
            "lat_max": min(90.0, round(lat_q98 + 3.0, 4)),
            "lng_min": max(-180.0, round(lng_q02 - 3.0, 4)),
            "lng_max": min(180.0, round(lng_q98 + 3.0, 4)),
            "max_distance_km": 6000.0,
            "detection_method": "robust_quantile_fence",
        }
    return default_box


_SIGNED_NUMERIC_TEXT_RE = re.compile(
    r"^[+-]\s*(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:\s*%)?$"
)


def sanitize_spreadsheet_cell(value: Any) -> Any:
    """Neutralize CSV/Excel formula injection in untrusted text without mangling signed numbers."""
    if value is None or isinstance(value, bool):
        return value
    if not isinstance(value, str):
        return value
    text = value
    stripped = text.lstrip()
    if not stripped:
        return text
    first = stripped[0]
    if first in ("=", "@", "\t", "\r", "\n") or (len(text) > 0 and text[0] in ("\t", "\r", "\n")):
        return "'" + text
    if first in ("+", "-"):
        if _SIGNED_NUMERIC_TEXT_RE.fullmatch(stripped):
            return text
        return "'" + text
    return text


def sanitize_csv_header(name: Any) -> str:
    """Neutralize spreadsheet formula triggers on exported CSV headers without altering normal/Unicode names."""
    text = str(name)
    stripped = text.lstrip()
    if stripped and (text[0] in ("\t", "\r", "\n") or stripped[0] in ("=", "+", "-", "@")):
        return "'" + text
    return text


def sanitize_csv_frame(df: Any) -> Any:
    """Return a copy of DataFrame with formula-injection neutralization on text columns only."""
    import pandas as pd

    out = df.copy()
    for col in out.columns:
        series = out[col]
        if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series) and not pd.api.types.is_bool_dtype(series):
            out[col] = series.map(sanitize_spreadsheet_cell)
    return out




