"""Schema-aware statistical diagnostics for cleaned tabular datasets."""
from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .semantic_profile import profile_dataset
from .verification import MetricEvidence, verify_metric
from src.analytics_guardrails import verified_primary_metric

logger = logging.getLogger(__name__)

ALPHA = 0.05
ROLLING_Z_THRESHOLD = 2.5
ROLLING_WINDOW = 7
MAX_ANOMALIES = 500
MAX_CATEGORICAL_LEVELS_FOR_TESTS = 50

_ID_TOKENS = {"id", "key", "uuid", "guid", "identifier", "index", "code"}
_SENSITIVE_TOKENS = {
    "email", "phone", "address", "ssn", "passport", "token", "password",
    "dob", "birthdate", "firstname", "lastname", "fullname", "customername",
    "personname", "contactname",
}
_TARGET_PRIORITY = (
    (120, {"profit"}),
    (110, {"revenue", "turnover"}),
    (105, {"sales"}),
    (100, {"monetary", "order total", "total sales", "total revenue"}),
    (90, {"amount", "total amount", "transaction value"}),
    (75, {"price", "value"}),
)

# --- Schema-adaptive module gating helpers ---

_SUBTOTAL_PATTERNS = re.compile(r"^(total|subtotal|grand total|summary|all|overall)$", re.IGNORECASE)


def _has_rfm_requirements(frame: pd.DataFrame, schema: dict[str, Any], date_values: dict[Any, pd.Series]) -> tuple[bool, str]:
    """Check if dataset has required columns for RFM analysis."""
    # Need: customer/user entity ID, transaction timestamp, monetary column
    identifier_cols = schema.get("identifier_columns", [])
    datetime_cols = schema.get("datetime_columns", [])
    numerical_cols = schema.get("numerical_columns", [])
    continuous_cols = schema.get("continuous_columns", [])

    # Look for customer entity (not just any ID)
    customer_id = None
    for col in identifier_cols:
        col_lower = str(col).casefold()
        if any(tok in col_lower for tok in ("customer", "user", "client", "buyer", "account")):
            customer_id = col
            break

    if not customer_id and identifier_cols:
        # Fall back to first identifier if it looks like customer
        customer_id = identifier_cols[0]

    if not customer_id:
        return False, "No customer/user identifier column detected"

    if not datetime_cols:
        return False, "No datetime column detected for recency calculation"

    # Need a monetary column (continuous numeric that could be revenue/amount)
    monetary_col = None
    for col in continuous_cols + numerical_cols:
        col_lower = str(col).casefold()
        if any(tok in col_lower for tok in ("revenue", "sales", "amount", "price", "value", "gmv", "monetary", "total", "spend")):
            monetary_col = col
            break

    if not monetary_col and continuous_cols:
        monetary_col = continuous_cols[0]

    if not monetary_col:
        return False, "No monetary column detected for frequency/monetary calculation"

    return True, f"RFM requirements met: customer_id={customer_id}, datetime={datetime_cols[0]}, monetary={monetary_col}"


def _detect_skewed_distributions(frame: pd.DataFrame, numerical_columns: list[Any], continuous_columns: list[Any]) -> dict[str, Any]:
    """Detect skewed numeric columns and compute median/P90 for KPI summaries."""
    skewed: dict[str, Any] = {}
    for col in continuous_columns:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(values) < 10:
            continue
        # Compute skewness
        mean = float(values.mean())
        std = float(values.std())
        if std <= 0:
            continue
        # Fisher-Pearson coefficient of skewness
        skew = float(((values - mean) ** 3).mean() / (std ** 3))
        if abs(skew) > 1.0:
            median = float(values.median())
            p90 = float(values.quantile(0.9))
            skewed[str(col)] = {
                "skewness": round(skew, 3),
                "mean": round(mean, 3),
                "median": round(median, 3),
                "p90": round(p90, 3),
                "recommendation": "Use median and P90 alongside mean for KPI summaries due to skewed distribution" if skew > 0
                                else "Left-skewed: median may exceed mean; consider both"
            }
    return skewed


def _detect_subtotal_rows(frame: pd.DataFrame, schema: dict[str, Any]) -> dict[str, Any]:
    """Detect subtotal/summary rows that could inflate sums."""
    categorical_cols = schema.get("categorical_columns", [])
    identifier_cols = schema.get("identifier_columns", [])

    # Check categorical and identifier columns for "Total", "Subtotal", "Grand Total" values
    suspicious_rows: dict[str, list[int]] = {}
    for col in categorical_cols + identifier_cols:
        if col not in frame.columns:
            continue
        values = frame[col].astype(str).str.strip()
        matches = values.apply(lambda x: bool(_SUBTOTAL_PATTERNS.match(x)))
        if matches.any():
            suspicious_rows[str(col)] = matches[matches].index.tolist()

    return {
        "detected": bool(suspicious_rows),
        "columns_with_subtotals": list(suspicious_rows.keys()),
        "row_indices_by_column": suspicious_rows,
        "warning": "Subtotal/summary rows detected - these may inflate sums if not excluded" if suspicious_rows else None
    }


def _compute_median_p90_for_kpis(frame: pd.DataFrame, numerical_columns: list[Any], continuous_columns: list[Any]) -> dict[str, Any]:
    """Compute median and P90 for all continuous numerical columns for KPI summaries."""
    stats = {}
    for col in continuous_columns:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(values) < 3:
            continue
        stats[str(col)] = {
            "mean": round(float(values.mean()), 3),
            "median": round(float(values.median()), 3),
            "p90": round(float(values.quantile(0.9)), 3),
            "std": round(float(values.std()), 3),
            "min": round(float(values.min()), 3),
            "max": round(float(values.max()), 3),
        }
    return stats


def _tokens(column: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(column).casefold()))


def _is_sensitive(column: Any) -> bool:
    tokens = _tokens(column)
    return bool(tokens & _SENSITIVE_TOKENS) or (
        "name" in tokens and bool(tokens & {"customer", "person", "contact", "first", "last"})
    )


def _is_identifier(series: pd.Series, column: Any) -> bool:
    tokens = _tokens(column)
    if tokens & _ID_TOKENS:
        return True
    if not len(series):
        return False
    non_null = series.dropna()
    if len(non_null) < 10:
        return False
    unique_ratio = non_null.nunique(dropna=True) / len(non_null)
    if unique_ratio >= 0.995:
        if pd.api.types.is_numeric_dtype(series.dtype):
            sequence_name = bool(tokens & {"row", "record", "sequence", "seq", "index", "unnamed", "serial"})
            return sequence_name and bool(non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)
        return False
    return False


def _parse_datetime(values: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values, errors="coerce", utc=True)


def _infer_datetime_columns(frame: pd.DataFrame, identifiers: set[Any]) -> dict[Any, pd.Series]:
    parsed: dict[Any, pd.Series] = {}
    date_tokens = {"date", "datetime", "timestamp", "time", "created", "updated", "purchase"}
    for column in frame.columns:
        series = frame[column]
        if column in identifiers or pd.api.types.is_numeric_dtype(series.dtype):
            continue
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            dates = _parse_datetime(series)
            if dates.notna().any():
                parsed[column] = dates
            continue
        if not (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ):
            continue
        sample = series.dropna()
        if sample.empty:
            continue
        if len(sample) > 3000:
            sample = sample.sample(3000, random_state=0)
        sample_dates = _parse_datetime(sample)
        parse_rate = float(sample_dates.notna().mean())
        semantic_hint = bool(_tokens(column) & date_tokens)
        threshold = 0.80 if semantic_hint else 0.95
        if parse_rate >= threshold and sample_dates.nunique(dropna=True) > 1:
            dates = _parse_datetime(series)
            if dates.notna().any():
                parsed[column] = dates
    return parsed


def _schema(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[Any, pd.Series]]:
    numeric_all = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c].dtype)]
    identifiers = {c for c in frame.columns if _is_identifier(frame[c], c)}
    date_values = _infer_datetime_columns(frame, identifiers)
    numerical = [c for c in numeric_all if c not in identifiers and not _is_sensitive(c)]
    continuous: list[Any] = []
    discrete: list[Any] = []
    for column in numerical:
        values = frame[column].dropna()
        if values.nunique() > max(20, int(len(values) * 0.05)):
            continuous.append(column)
        else:
            discrete.append(column)

    categorical = [
        c for c in frame.columns
        if c not in date_values
        and c not in identifiers
        and not _is_sensitive(c)
        and (
            pd.api.types.is_object_dtype(frame[c].dtype)
            or pd.api.types.is_string_dtype(frame[c].dtype)
            or isinstance(frame[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(frame[c].dtype)
        )
    ]
    categorical_for_tests = categorical + [c for c in discrete if c not in categorical]
    pareto_dimensions = list(categorical)
    pareto_dimensions.extend(c for c in discrete if c not in pareto_dimensions)
    for column in identifiers:
        series = frame[column].dropna()
        if len(series) and 1 < series.nunique() < len(series):
            pareto_dimensions.append(column)

    result = {
        "datetime_columns": [str(c) for c in date_values],
        "numerical_columns": [str(c) for c in numerical],
        "continuous_columns": [str(c) for c in continuous],
        "discrete_numerical_columns": [str(c) for c in discrete],
        "categorical_columns": [str(c) for c in categorical],
        "identifier_columns": [str(c) for c in frame.columns if c in identifiers],
        "driver_test_columns": [str(c) for c in categorical_for_tests],
        "concentration_dimensions": [str(c) for c in dict.fromkeys(pareto_dimensions)],
    }
    return result, date_values


def _target_metric(
    frame: pd.DataFrame,
    numerical: list[Any],
    continuous: list[Any],
) -> tuple[Any | None, str | None]:
    candidates = [c for c in numerical if frame[c].notna().sum() >= 3 and frame[c].nunique(dropna=True) > 1]
    if not candidates:
        return None, None
    for priority, phrases in _TARGET_PRIORITY:
        matches = []
        for column in candidates:
            name = " ".join(re.findall(r"[a-z0-9]+", str(column).casefold()))
            if any(phrase in name for phrase in phrases):
                matches.append(column)
        if matches:
            best = max(matches, key=lambda c: float(pd.to_numeric(frame[c], errors="coerce").var()))
            return best, f"semantic_match_priority_{priority}"
    continuous_candidates = [c for c in candidates if c in continuous]
    if continuous_candidates:
        best = max(continuous_candidates, key=lambda c: float(pd.to_numeric(frame[c], errors="coerce").var()))
        return best, "highest_variance_continuous_numeric_column"
    best = max(candidates, key=lambda c: float(pd.to_numeric(frame[c], errors="coerce").var()))
    return best, "highest_variance_numeric_column_no_continuous_candidate"


def _number(value: Any, digits: int = 6) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def _stats_module():
    try:
        from scipy import stats
        return stats
    except ImportError:
        logger.warning("SciPy is unavailable; diagnostics will omit inferential p-values.")
        return None


def _correlations(
    frame: pd.DataFrame,
    target: Any,
    numerical: list[Any],
    alpha: float,
) -> list[dict[str, Any]]:
    stats = _stats_module()
    if stats is None:
        return []
    target_values = pd.to_numeric(frame[target], errors="coerce")
    results = []
    for column in numerical:
        if column == target:
            continue
        pair = pd.DataFrame({
            "target": target_values,
            "feature": pd.to_numeric(frame[column], errors="coerce"),
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 3 or pair["target"].nunique() < 2 or pair["feature"].nunique() < 2:
            continue
        try:
            pearson = stats.pearsonr(pair["target"], pair["feature"])
            spearman = stats.spearmanr(pair["target"], pair["feature"])
            pearson_r, pearson_p = float(pearson.statistic), float(pearson.pvalue)
            spearman_r, spearman_p = float(spearman.statistic), float(spearman.pvalue)
        except (ValueError, FloatingPointError) as exc:
            logger.debug("Correlation skipped for %s: %s", column, exc)
            continue
        pvalues = [p for p in (pearson_p, spearman_p) if math.isfinite(p)]
        results.append({
            "feature": str(column),
            "n": int(len(pair)),
            "pearson_r": _number(pearson_r),
            "pearson_p_value": _number(pearson_p),
            "spearman_rho": _number(spearman_r),
            "spearman_p_value": _number(spearman_p),
            "significant": bool(any(p < alpha for p in pvalues)),
            "alpha": alpha,
        })
    return sorted(results, key=lambda item: (not item["significant"], -max(abs(item["pearson_r"] or 0), abs(item["spearman_rho"] or 0))))


def _categorical_tests(
    frame: pd.DataFrame,
    target: Any,
    columns: list[Any],
    alpha: float,
) -> list[dict[str, Any]]:
    stats = _stats_module()
    if stats is None:
        return []
    target_values = pd.to_numeric(frame[target], errors="coerce")
    results = []
    for column in columns:
        if column == target or _is_sensitive(column):
            continue
        try:
            values = frame[column]
            valid = pd.DataFrame({"group": values, "target": target_values}).replace([np.inf, -np.inf], np.nan).dropna()
            level_count = int(valid["group"].nunique())
            if level_count < 2 or level_count > MAX_CATEGORICAL_LEVELS_FOR_TESTS:
                continue
            groups = [
                group["target"].to_numpy(dtype=float)
                for _, group in valid.groupby("group", observed=True, sort=False)
                if len(group) >= 2
            ]
            if len(groups) < 2:
                continue
            n = sum(len(group) for group in groups)
            if n < 5:
                continue
            anova = stats.f_oneway(*groups)
            kruskal = stats.kruskal(*groups)
            p_anova, p_kruskal = float(anova.pvalue), float(kruskal.pvalue)
            combined = np.concatenate(groups)
            grand_mean = float(combined.mean())
            ss_total = float(((combined - grand_mean) ** 2).sum())
            ss_between = sum(len(group) * (float(group.mean()) - grand_mean) ** 2 for group in groups)
            eta_squared = ss_between / ss_total if ss_total > 0 else None
            k = len(groups)
            epsilon_squared = max(0.0, (float(kruskal.statistic) - k + 1) / (n - k)) if n > k else None
            results.append({
                "feature": str(column),
                "n": int(n),
                "group_count_tested": int(k),
                "anova_f": _number(anova.statistic),
                "anova_p_value": _number(p_anova),
                "anova_eta_squared": _number(eta_squared),
                "kruskal_h": _number(kruskal.statistic),
                "kruskal_p_value": _number(p_kruskal),
                "kruskal_epsilon_squared": _number(epsilon_squared),
                "significant": bool(p_anova < alpha or p_kruskal < alpha),
                "alpha": alpha,
            })
        except (ValueError, TypeError, FloatingPointError) as exc:
            logger.debug("Categorical driver test skipped for %s: %s", column, exc)
    return sorted(results, key=lambda item: (not item["significant"], min(item["anova_p_value"] or 1, item["kruskal_p_value"] or 1)))


def _time_series_anomalies(
    frame: pd.DataFrame,
    date_values: dict[Any, pd.Series],
    numerical: list[Any],
    target: Any,
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for date_column, dates in date_values.items():
        for metric in numerical:
            values = pd.to_numeric(frame[metric], errors="coerce")
            observations = pd.DataFrame({"period": dates, "value": values}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(observations) < 4:
                continue
            observations["period"] = observations["period"].dt.floor("D")
            aggregation = "sum" if metric == target else "mean"
            series = observations.groupby("period", sort=True)["value"].agg(aggregation).dropna()
            if len(series) < 4:
                continue
            q1, median, q3 = (float(series.quantile(q)) for q in (0.25, 0.5, 0.75))
            iqr = q3 - q1
            lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            baseline_mean = series.shift(1).rolling(ROLLING_WINDOW, min_periods=3).mean()
            baseline_std = series.shift(1).rolling(ROLLING_WINDOW, min_periods=3).std(ddof=1)
            for period, actual_value in series.items():
                actual = float(actual_value)
                mean = baseline_mean.loc[period]
                std = baseline_std.loc[period]
                z_score = (actual - float(mean)) / float(std) if pd.notna(mean) and pd.notna(std) and float(std) > 0 else None
                methods = []
                if z_score is not None and abs(z_score) > ROLLING_Z_THRESHOLD:
                    methods.append("rolling_zscore")
                if actual < lower_fence or actual > upper_fence:
                    methods.append("iqr")
                if not methods:
                    continue
                expected = float(mean) if "rolling_zscore" in methods and pd.notna(mean) else median
                deviation_pct = (actual - expected) / abs(expected) * 100 if expected != 0 else None
                anomalies.append({
                    "metric": str(metric),
                    "date_column": str(date_column),
                    "period": period.isoformat(),
                    "actual_value": _number(actual),
                    "expected_value": _number(expected),
                    "deviation_pct": _number(deviation_pct, 2),
                    "methods": methods,
                    "rolling_zscore": _number(z_score),
                    "iqr_lower_fence": _number(lower_fence),
                    "iqr_upper_fence": _number(upper_fence),
                    "aggregation": aggregation,
                    "observed_periods": int(len(series)),
                })
    anomalies.sort(key=lambda row: abs(row["deviation_pct"] or 0), reverse=True)
    return anomalies


def _safe_group_label(value: Any, column: Any, rank: int, identifier_columns: set[str]) -> str:
    if str(column) in identifier_columns:
        return f"entity_{rank}"
    if pd.isna(value):
        return "(missing)"
    return str(value)[:100]


def _pareto(
    frame: pd.DataFrame,
    target: Any,
    dimensions: list[Any],
    identifier_columns: set[str],
) -> list[dict[str, Any]]:
    target_values = pd.to_numeric(frame[target], errors="coerce")
    output = []
    for column in dimensions:
        if _is_sensitive(column):
            continue
        try:
            values = frame[column]
            grouped = pd.DataFrame({"dimension": values, "target": target_values}).replace([np.inf, -np.inf], np.nan)
            totals = grouped.groupby("dimension", dropna=False, observed=True)["target"].sum(min_count=1).dropna()
            if len(totals) < 2:
                continue
            positive = totals[totals > 0].sort_values(ascending=False)
            positive_total = float(positive.sum())
            if positive.empty or positive_total <= 0:
                output.append({
                    "dimension": str(column),
                    "group_count": int(len(totals)),
                    "contribution_basis": "positive_group_target_sum",
                    "groups_for_80_pct": None,
                    "groups_for_80_pct_of_total": None,
                    "positive_target_coverage_pct": None,
                    "reason": "No positive grouped target contributions are available.",
                    "top_contributors": [],
                })
                continue
            cumulative_share = positive.cumsum() / positive_total
            count_for_80 = int(np.searchsorted(cumulative_share.to_numpy(), 0.80, side="left") + 1)
            top = []
            cumulative = 0.0
            for rank, (label, amount) in enumerate(positive.head(5).items(), start=1):
                share = float(amount) / positive_total
                cumulative += share
                top.append({
                    "group": _safe_group_label(label, column, rank, identifier_columns),
                    "target_contribution": _number(amount),
                    "share_of_positive_target_pct": _number(share * 100, 2),
                    "cumulative_share_pct": _number(cumulative * 100, 2),
                })
            output.append({
                "dimension": str(column),
                "group_count": int(len(totals)),
                "positive_contributor_count": int(len(positive)),
                "positive_target_total": _number(positive_total),
                "contribution_basis": "positive_group_target_sum",
                "groups_for_80_pct": count_for_80,
                "groups_for_80_pct_of_total": _number(count_for_80 / len(totals) * 100, 2),
                "positive_target_coverage_pct": _number(float(cumulative_share.iloc[count_for_80 - 1]) * 100, 2),
                "nonpositive_group_count": int(len(totals) - len(positive)),
                "top_contributors": top,
            })
        except (ValueError, TypeError) as exc:
            logger.debug("Pareto analysis skipped for %s: %s", column, exc)
    return sorted(output, key=lambda row: (row["groups_for_80_pct_of_total"] is None, -(row["groups_for_80_pct_of_total"] or 0)))


def _trend_summary(
    frame: pd.DataFrame,
    date_values: dict[Any, pd.Series],
    target: Any,
) -> dict[str, Any]:
    """Direction and magnitude of the target metric across the two most recent periods."""
    if not date_values or target is None:
        return {}
    for _date_column, dates in date_values.items():
        values = pd.to_numeric(frame[target], errors="coerce")
        observations = pd.DataFrame({"period": dates, "value": values}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(observations) < 4:
            continue
        observations["period"] = observations["period"].dt.floor("D")
        series = observations.groupby("period", sort=True)["value"].agg("sum" if target else "sum").dropna()
        if len(series) < 2:
            continue
        recent = series.iloc[-1]
        previous = series.iloc[-2]
        if previous == 0:
            continue
        magnitude = (recent - previous) / abs(previous) * 100
        direction = "up" if recent > previous else ("down" if recent < previous else "flat")
        return {
            "direction": direction,
            "magnitude_pct": _number(magnitude, 2),
            "recent_value": _number(recent),
            "previous_value": _number(previous),
            "periods_observed": int(len(series)),
        }
    return {}


def _concentration_summary(
    frame: pd.DataFrame,
    target: Any,
    dimensions: list[Any],
    identifier_columns: set[str],
) -> dict[str, Any]:
    """Share of the target held by the single leading group, across all dimensions."""
    if target is None or not dimensions:
        return {}
    best: dict[str, Any] | None = None
    for column in dimensions:
        if _is_sensitive(column):
            continue
        try:
            target_values = pd.to_numeric(frame[target], errors="coerce")
            totals = pd.DataFrame({"dimension": frame[column], "target": target_values}).replace([np.inf, -np.inf], np.nan)
            grouped = totals.groupby("dimension", dropna=False, observed=True)["target"].sum(min_count=1).dropna()
            positive = grouped[grouped > 0]
            if len(positive) < 2 or float(positive.sum()) <= 0:
                continue
            top_share = float(positive.max()) / float(positive.sum())
            if best is None or top_share > best["top_share"]:
                best = {"dimension": str(column), "top_share": _number(top_share, 4), "group_count": int(len(grouped))}
        except (ValueError, TypeError):
            continue
    return best or {}


def _dimension_summaries(
    frame: pd.DataFrame,
    target: Any,
    dimensions: list[Any],
    identifier_columns: set[str],
) -> dict[str, dict[str, Any]]:
    """Per-dimension share of the target, keyed by the dimension's real column name."""
    if target is None or not dimensions:
        return {}
    output: dict[str, dict[str, Any]] = {}
    for column in dimensions:
        if _is_sensitive(column):
            continue
        try:
            target_values = pd.to_numeric(frame[target], errors="coerce")
            totals = pd.DataFrame({"dimension": frame[column], "target": target_values}).replace([np.inf, -np.inf], np.nan)
            grouped = totals.groupby("dimension", dropna=False, observed=True)["target"].sum(min_count=1).dropna()
            positive = grouped[grouped > 0]
            if len(positive) < 2 or float(positive.sum()) <= 0:
                continue
            top_share = float(positive.max()) / float(positive.sum())
            output[str(column)] = {"share": _number(top_share, 4), "group_count": int(len(grouped))}
        except (ValueError, TypeError):
            continue
    return output


def _role_column(numerical: list[Any], include: tuple[str, ...], exclude: tuple[str, ...] = ()) -> Any | None:
    matches = []
    for column in numerical:
        tokens = _tokens(column)
        if any(term in tokens for term in include) and not any(term in tokens for term in exclude):
            matches.append(column)
    if not matches:
        return None
    return max(matches, key=lambda column: (len(_tokens(column) & set(include)), -len(str(column))))


def _negative_margin_traps(
    frame: pd.DataFrame,
    numerical: list[Any],
    categories: list[Any],
    identifier_columns: set[str],
    alpha: float,
) -> dict[str, Any]:
    profit_column = _role_column(numerical, ("profit",), ("margin",))
    margin_column = _role_column(numerical, ("margin", "markup"))
    revenue_column = _role_column(numerical, ("revenue", "sales", "amount", "turnover"))
    cost_column = _role_column(numerical, ("cost", "cogs", "expense"))
    discount_column = _role_column(numerical, ("discount", "rebate", "markdown"))

    if profit_column is not None:
        measure = pd.to_numeric(frame[profit_column], errors="coerce")
        measure_column = profit_column
        measure_kind = "profit"
    elif margin_column is not None:
        measure = pd.to_numeric(frame[margin_column], errors="coerce")
        measure_column = margin_column
        measure_kind = "margin_rate"
    elif revenue_column is not None and cost_column is not None:
        measure = pd.to_numeric(frame[revenue_column], errors="coerce") - pd.to_numeric(frame[cost_column], errors="coerce")
        measure_column = None
        measure_kind = "derived_profit_revenue_minus_cost"
    else:
        return {
            "available": False,
            "reason": "No profit, margin, or revenue-and-cost combination was detected.",
            "negative_rows": 0,
            "negative_row_rate_pct": None,
            "loss_amount": None,
            "loss_metric_kind": None,
            "unprofitable_groups": [],
            "pressure_drivers": [],
        }

    measure = pd.to_numeric(measure, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = measure.notna()
    negative = measure[valid] < 0
    row_count = int(valid.sum())
    negative_count = int(negative.sum())
    revenue = pd.to_numeric(frame[revenue_column], errors="coerce") if revenue_column is not None else None
    if measure_kind == "margin_rate":
        loss_amount = None
        net_measure = float(measure[valid].mean()) if row_count else None
    else:
        loss_amount = float(measure[negative].sum()) if negative_count else 0.0
        net_measure = float(measure[valid].sum()) if row_count else None

    unprofitable_groups = []
    aggregation = "mean" if measure_kind == "margin_rate" else "sum"
    for column in categories:
        if column in numerical or _is_sensitive(column) or _is_identifier(frame[column], column):
            continue
        try:
            values = pd.DataFrame({"group": frame[column], "measure": measure})
            if revenue is not None:
                values["revenue"] = revenue
            values = values.dropna(subset=["group", "measure"])
            if values["group"].nunique() > MAX_CATEGORICAL_LEVELS_FOR_TESTS:
                continue
            grouped = values.groupby("group", observed=True, sort=False).agg(
                measure_value=("measure", aggregation),
                rows=("measure", "size"),
                **({"revenue_value": ("revenue", "sum")} if revenue is not None else {}),
            )
            for rank, (label, row) in enumerate(grouped[grouped["measure_value"] < 0].sort_values("measure_value").head(10).iterrows(), start=1):
                revenue_value = float(row["revenue_value"]) if revenue is not None else None
                unprofitable_groups.append({
                    "dimension": str(column),
                    "group": _safe_group_label(label, column, rank, identifier_columns),
                    "rows": int(row["rows"]),
                    "negative_measure_value": _number(row["measure_value"]),
                    "revenue": _number(revenue_value),
                    "margin_pct": _number(float(row["measure_value"]) / abs(revenue_value) * 100, 2) if revenue_value not in (None, 0) and measure_kind != "margin_rate" else _number(float(row["measure_value"]) * 100, 2) if measure_kind == "margin_rate" else None,
                })
        except (ValueError, TypeError, KeyError) as exc:
            logger.debug("Negative-margin group analysis skipped for %s: %s", column, exc)

    pressure_drivers = []
    stats = _stats_module()
    for column in dict.fromkeys(c for c in (cost_column, discount_column) if c is not None):
        pressure = pd.to_numeric(frame[column], errors="coerce")
        pair = pd.DataFrame({"pressure": pressure, "measure": measure}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 5 or pair["pressure"].nunique() < 2:
            continue
        low_cut, high_cut = pair["pressure"].quantile([0.20, 0.80])
        low, high = pair[pair["pressure"] <= low_cut], pair[pair["pressure"] >= high_cut]
        if low.empty or high.empty:
            continue
        rho = p_value = None
        if stats is not None and pair["measure"].nunique() > 1:
            try:
                correlation = stats.spearmanr(pair["pressure"], pair["measure"])
                rho, p_value = float(correlation.statistic), float(correlation.pvalue)
            except (ValueError, FloatingPointError):
                pass
        low_negative = float((low["measure"] < 0).mean() * 100)
        high_negative = float((high["measure"] < 0).mean() * 100)
        low_mean, high_mean = float(low["measure"].mean()), float(high["measure"].mean())
        worsens = high_mean < low_mean or high_negative > low_negative
        pressure_drivers.append({
            "feature": str(column),
            "measure_column": str(measure_column) if measure_column is not None else "revenue_minus_cost",
            "measure_kind": measure_kind,
            "spearman_rho": _number(rho),
            "spearman_p_value": _number(p_value),
            "statistically_significant": bool(p_value is not None and math.isfinite(p_value) and p_value < alpha),
            "low_pressure_mean_measure": _number(low_mean),
            "high_pressure_mean_measure": _number(high_mean),
            "low_pressure_negative_rate_pct": _number(low_negative, 2),
            "high_pressure_negative_rate_pct": _number(high_negative, 2),
            "high_pressure_worsens_margin_or_profit": bool(worsens),
            "interpretation": "Association only; this comparison does not establish causation.",
        })

    return {
        "available": True,
        "measure_column": str(measure_column) if measure_column is not None else None,
        "measure_kind": measure_kind,
        "revenue_column": str(revenue_column) if revenue_column is not None else None,
        "cost_column": str(cost_column) if cost_column is not None else None,
        "negative_rows": negative_count,
        "valid_rows": row_count,
        "negative_row_rate_pct": _number(negative_count / row_count * 100, 2) if row_count else None,
        "net_measure": _number(net_measure),
        "loss_amount": _number(loss_amount),
        "unprofitable_groups": unprofitable_groups[:20],
        "pressure_drivers": pressure_drivers,
        "alpha": alpha,
    }


def run_diagnostics(
    frame: pd.DataFrame,
    *,
    analysis_scope: str = "full_dataset",
    alpha: float = ALPHA,
    semantic_profile: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return JSON-serializable anomaly, driver, margin, and concentration facts.

    The function is read-only and catches analysis-level failures so diagnostics
    cannot interrupt cleaning or downstream exports.
    """
    if not isinstance(frame, pd.DataFrame):
        return {"module": "diagnostics", "status": "error", "errors": ["Expected a pandas DataFrame."], "warnings": []}
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    row_count, column_count = frame.shape
    missing_pct = float(frame.isna().to_numpy().mean() * 100) if row_count and column_count else 0.0
    payload: dict[str, Any] = {
        "module": "diagnostics",
        "schema_version": 1,
        "status": "ok",
        "analysis_scope": analysis_scope,
        "data_quality": {
            "rows": int(row_count),
            "columns": int(column_count),
            "missing_cells_pct": _number(missing_pct, 2),
        },
        "schema": {},
        "target_metric": None,
        "metric_verification": None,
        "metric_block": None,
        "anomalies": {"method_thresholds": {"rolling_zscore_abs_gt": ROLLING_Z_THRESHOLD, "iqr_multiplier": 1.5}, "items": [], "truncated_count": 0},
        "numeric_drivers": [],
        "categorical_drivers": [],
        "negative_margin_traps": {"available": False, "reason": "No target metric was selected."},
        "pareto_concentration": [],
        "warnings": [],
        "errors": [],
    }
    try:
        schema, date_values = _schema(frame)
        payload["schema"] = schema
        numerical = [c for c in frame.columns if str(c) in schema["numerical_columns"]]
        categorical_tests = [c for c in frame.columns if str(c) in schema["driver_test_columns"]]
        dimensions = [c for c in frame.columns if str(c) in schema["concentration_dimensions"]]
        identifiers = set(schema["identifier_columns"])
        continuous = [c for c in frame.columns if str(c) in schema["continuous_columns"]]
        profile = semantic_profile or profile_dataset(frame).to_dict()
        profile = profile.to_dict() if hasattr(profile, "to_dict") else profile
        metric_selection = verified_primary_metric(profile, metric_verification, available_columns=frame.columns)
        preferred_metric = metric_selection.get("metric_name")
        if preferred_metric:
            if preferred_metric in numerical and frame[preferred_metric].notna().sum() >= 3 and frame[preferred_metric].nunique(dropna=True) > 1:
                target, selection_reason = preferred_metric, "semantic_profile_primary_metric"
            else:
                target, selection_reason = None, "verified_primary_metric_unavailable"
        else:
            target, selection_reason = _target_metric(frame, numerical, continuous)
        verification = metric_selection.get("verification") or {}
        if isinstance(verification, dict) and "verification" in verification and "reportable" not in verification:
            verification = verification.get("verification") or {}
        if target is not None and not verification:
            profiled_column = next((item for item in profile.get("columns", []) if item.get("name") == target), {}) if isinstance(profile, dict) else {}
            target_values_for_check = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
            verification = verify_metric(MetricEvidence(
                metric_name=str(target), value=float(target_values_for_check.sum()) if target_values_for_check.notna().any() else None,
                unit=profiled_column.get("unit"), expected_numeric=True,
                numeric_parse_rate=profiled_column.get("numeric_parse_rate"),
                unexpected_null_rows=int(target_values_for_check.isna().sum()),
                unexpected_null_rate=float(target_values_for_check.isna().mean()) if len(target_values_for_check) else 0.0,
            )).to_dict()
        payload["metric_verification"] = verification or None
        if preferred_metric and metric_selection.get("reportable") is False:
            reason = metric_selection.get("block_reason") or f"The verified primary metric {preferred_metric!r} is unavailable in the analysis frame."
            payload["metric_block"] = {"column": str(preferred_metric), "reason": reason}
            target = None
        elif target is not None and isinstance(verification, dict) and verification.get("reportable") is False:
            blocks = [item.get("message", "Metric verification failed.") for item in verification.get("findings", [])
                      if isinstance(item, dict) and item.get("kind") == "hard_block"]
            reason = "; ".join(blocks) or "The selected metric is hard-blocked by verification."
            payload["metric_block"] = {"column": str(target), "reason": reason}
            payload["warnings"].append(f"Metric-dependent diagnostics were suppressed: {reason}")
            target = None
        if target is None:
            payload["status"] = "partial"
            if not payload["metric_block"]:
                payload["warnings"].append("No numeric target with at least three valid observations and nonzero variance was detected.")
        else:
            target_values = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
            target_variance = target_values.var()
            payload["target_metric"] = {
                "column": str(target),
                "selection_reason": selection_reason,
                "non_null_rows": int(target_values.notna().sum()),
                "missing_pct": _number(target_values.isna().mean() * 100, 2),
                "variance": _number(target_variance),
            }

            for label, operation in (
                ("anomalies", lambda: _time_series_anomalies(frame, date_values, numerical, target)),
                ("numeric_drivers", lambda: _correlations(frame, target, numerical, alpha)),
                ("categorical_drivers", lambda: _categorical_tests(frame, target, categorical_tests, alpha)),
                ("pareto_concentration", lambda: _pareto(frame, target, dimensions, identifiers)),
                ("negative_margin_traps", lambda: _negative_margin_traps(frame, numerical, categorical_tests, identifiers, alpha)),
            ):
                try:
                    result = operation()
                    if label == "anomalies":
                        payload[label]["truncated_count"] = max(0, len(result) - MAX_ANOMALIES)
                        payload[label]["items"] = result[:MAX_ANOMALIES]
                    else:
                        payload[label] = result
                except Exception as exc:
                    logger.exception("Diagnostics component %s failed", label)
                    payload["warnings"].append(f"{label} analysis failed: {type(exc).__name__}.")
                    payload["status"] = "partial"

        if not date_values:
            payload["warnings"].append("No datetime column was detected; time-series anomaly checks were skipped.")

        # --- trend + concentration: derived facts consumed by report_builder titles
        if target is not None:
            payload["trend"] = _trend_summary(frame, date_values, target)
            payload["concentration"] = _concentration_summary(frame, target, dimensions, identifiers)
            payload["dimensions"] = _dimension_summaries(frame, target, dimensions, identifiers)
        else:
            payload["trend"] = {"available": False, "reason": payload.get("metric_block", {}).get("reason", "No verified metric was selected.")}
            payload["concentration"] = {"available": False, "reason": "No verified metric was selected."}
            payload["dimensions"] = {}

        # --- Schema-adaptive module gating ---
        # 1. RFM requirements check
        rfm_eligible, rfm_reason = _has_rfm_requirements(frame, schema, date_values)
        payload["rfm_eligible"] = rfm_eligible
        payload["rfm_eligibility_reason"] = rfm_reason
        if not rfm_eligible:
            payload["warnings"].append(f"RFM module skipped: {rfm_reason}")

        # 2. Skewed distribution detection for median/P90 KPI pairing
        skewed_stats = _detect_skewed_distributions(frame, numerical, continuous)
        payload["skewed_distributions"] = skewed_stats
        if skewed_stats:
            payload["warnings"].append(f"Skewed distributions detected in {len(skewed_stats)} column(s); KPI summaries should include median and P90 alongside mean.")

        # 3. Subtotal row detection
        subtotal_detection = _detect_subtotal_rows(frame, schema)
        payload["subtotal_detection"] = subtotal_detection
        if subtotal_detection.get("detected"):
            payload["warnings"].append(f"Subtotal/summary rows detected in column(s): {', '.join(subtotal_detection['columns_with_subtotals'])}; these may inflate sums if not excluded.")

        # 4. Median/P90 stats for all continuous columns (for KPI summaries)
        median_p90_stats = _compute_median_p90_for_kpis(frame, numerical, continuous)
        payload["median_p90_stats"] = median_p90_stats

        if target is not None and not payload["numeric_drivers"] and len(numerical) > 1:
            payload["warnings"].append("Numerical driver tests were unavailable or had insufficient nonconstant pairs.")
        if target is not None and not payload["categorical_drivers"] and categorical_tests:
            payload["warnings"].append("Categorical driver tests had insufficient groups or sample sizes.")
        if payload["negative_margin_traps"].get("available") is False:
            payload["warnings"].append(payload["negative_margin_traps"].get("reason", "Negative-margin analysis was unavailable."))
    except Exception as exc:
        logger.exception("Diagnostics failed for the cleaned dataset")
        payload["status"] = "error"
        payload["errors"].append(f"{type(exc).__name__}: {exc}")
    return payload
