"""Customer RFM (Recency, Frequency, Monetary) Analysis Data Mart."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from agent.semantic_profile import profile_dataset, _parse_number
from agent.verification import MetricEvidence, verify_metric
from src.analytics_guardrails import verified_primary_metric
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RFMScore:
    """RFM scores for a single customer."""
    customer_id: Any
    recency: int
    frequency: int
    monetary: float
    r_score: int
    f_score: int
    m_score: int
    rfm_segment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "recency": self.recency,
            "frequency": self.frequency,
            "monetary": self.monetary,
            "r_score": self.r_score,
            "f_score": self.f_score,
            "m_score": self.m_score,
            "rfm_segment": self.rfm_segment,
        }


class RFMMart:
    """
    Builds Customer RFM Analysis data mart.

    RFM Analysis is a customer segmentation technique based on:
    - Recency: How recently did the customer purchase?
    - Frequency: How often do they purchase?
    - Monetary: How much do they spend?

    Provides:
    - RFM scoring and segmentation
    - Customer lifetime value analysis
    - Cohort analysis
    - Top customer identification
    """

    def __init__(self, output_dir: str | Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Default scoring quantiles
        self.r_quantiles = 5  # R uses reverse scoring (more recent = higher score)
        self.f_quantiles = 5  # F uses standard scoring (more frequent = higher score)
        self.m_quantiles = 5  # M uses standard scoring (higher = higher score)

    @staticmethod
    def _column_tokens(column: Any) -> set[str]:
        name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column))
        return set(re.findall(r"[a-z0-9]+", name.casefold()))

    @staticmethod
    def _parse_dates(values: pd.Series) -> pd.Series:
        try:
            return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(values, errors="coerce", utc=True)

    @staticmethod
    def _quantile_score(values: pd.Series, *, higher_is_better: bool) -> pd.Series:
        """Assign stable 1-5 quantile scores without splitting tied values."""
        numeric = pd.to_numeric(values, errors="coerce")
        scores = pd.Series(3, index=values.index, dtype="int64")
        valid = numeric.notna()
        if valid.any() and numeric.loc[valid].nunique() > 1:
            buckets = np.ceil(numeric.loc[valid].rank(method="average", pct=True) * 5).clip(1, 5).astype("int64")
            scores.loc[valid] = buckets if higher_is_better else 6 - buckets
        return scores

    def _infer_customer_column(self, frame: pd.DataFrame) -> Any | None:
        entity_priority = {"customer": 120, "user": 115, "client": 105, "buyer": 100, "member": 90, "account": 85}
        id_tokens = {"id", "uid", "uuid", "guid", "key", "identifier", "unique", "number"}
        sensitive = {"email", "phone", "address", "password", "token", "ssn", "passport", "name"}
        candidates = []
        for column in frame.columns:
            tokens = self._column_tokens(column)
            if tokens & sensitive or not (tokens & id_tokens):
                continue
            entity = next((token for token in entity_priority if token in tokens), None)
            if entity is None:
                continue
            non_null = frame[column].dropna()
            if non_null.empty:
                continue
            score = entity_priority[entity] + (20 if "unique" in tokens else 0) + (5 if tokens & {"uuid", "guid"} else 0)
            score += 5 if "id" in tokens or "uid" in tokens else 0
            score += float(non_null.nunique(dropna=True) / len(non_null))
            candidates.append((score, column))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def _infer_date_column(self, frame: pd.DataFrame) -> tuple[Any | None, pd.Series | None]:
        semantic = {"date", "datetime", "timestamp", "time", "purchase", "order", "transaction", "sale", "created"}
        candidates = []
        for column in frame.columns:
            series = frame[column]
            if pd.api.types.is_numeric_dtype(series.dtype):
                continue
            if not (
                pd.api.types.is_datetime64_any_dtype(series.dtype)
                or pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                continue
            sample = series.dropna()
            if sample.empty:
                continue
            if len(sample) > 3000:
                sample = sample.sample(3000, random_state=0)
            parsed_sample = self._parse_dates(sample)
            parse_rate = float(parsed_sample.notna().mean())
            tokens = self._column_tokens(column)
            has_date_semantics = bool(tokens & semantic)
            if parse_rate < (0.80 if has_date_semantics else 0.95):
                continue
            parsed = self._parse_dates(series)
            if parsed.notna().sum() == 0:
                continue
            score = 10 * len(tokens & {"purchase", "order", "transaction", "sale"})
            score += 5 * len(tokens & {"date", "datetime", "timestamp", "time"})
            score += parse_rate + float(parsed.notna().mean())
            candidates.append((score, column, parsed))
        if not candidates:
            return None, None
        _, column, parsed = max(candidates, key=lambda item: item[0])
        return column, parsed

    def _infer_monetary_column(self, frame: pd.DataFrame, date_column: Any | None, customer_column: Any | None) -> tuple[Any | None, pd.Series | None]:
        priorities = {
            "revenue": 130, "sales": 125, "monetary": 120, "amount": 115,
            "spend": 105, "payment": 95, "price": 85, "value": 75, "total": 60,
        }
        excluded = {"cost", "cogs", "profit", "margin", "discount", "freight", "shipping", "tax", "quantity", "qty", "rate", "percent", "weight"}
        candidates = []
        for column in frame.columns:
            if column in {date_column, customer_column}:
                continue
            tokens = self._column_tokens(column)
            if tokens & excluded:
                continue
            role_tokens = tokens & priorities.keys()
            if not role_tokens:
                continue
            numeric = pd.to_numeric(frame[column], errors="coerce")
            source_non_null = frame[column].notna()
            if not source_non_null.any() or numeric.notna().sum() < 2:
                continue
            parse_rate = float(numeric.loc[source_non_null].notna().mean())
            if parse_rate < 0.80 or numeric.nunique(dropna=True) < 2:
                continue
            score = max(priorities[token] for token in role_tokens)
            if "order" in tokens and "total" in tokens:
                score += 12
            candidates.append((score + float(numeric.notna().mean()), column, numeric))
        if not candidates:
            return None, None
        _, column, numeric = max(candidates, key=lambda item: item[0])
        return column, numeric

    def _infer_transaction_column(self, frame: pd.DataFrame, customer_column: Any, date_column: Any) -> Any | None:
        entity_tokens = {"order", "transaction", "invoice", "receipt", "purchase", "sale", "txn"}
        identifier_tokens = {"id", "uid", "uuid", "guid", "key", "number", "no", "ref", "reference"}
        candidates = []
        for column in frame.columns:
            if column in {customer_column, date_column}:
                continue
            tokens = self._column_tokens(column)
            # "Invoice" and "Transaction" are complete business identifier
            # names in many line-item datasets even when they omit an `_id`
            # suffix. Their repeat count still identifies transaction grain.
            if not (tokens & entity_tokens) or not ((tokens & identifier_tokens) or (tokens & {"invoice", "transaction", "receipt", "txn"})):
                continue
            non_null = frame[column].dropna()
            if non_null.empty or non_null.nunique(dropna=True) < 2:
                continue
            score = 20 * len(tokens & {"order", "transaction", "invoice", "receipt"})
            score += 5 * len(tokens & identifier_tokens)
            candidates.append((score, column))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def build_from_orders(
        self,
        orders_df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
        amount_column: str = "amount",
        reference_date: datetime | None = None,
    ) -> pd.DataFrame:
        """
        Build RFM analysis from order transaction data.

        Args:
            orders_df: DataFrame with order transactions
            date_column: Column name for order date
            customer_column: Column name for customer ID
            amount_column: Column name for order amount
            reference_date: Reference date for recency calculation (default: today)

        Returns:
            DataFrame with RFM scores for each customer
        """
        df = orders_df.copy()
        df[date_column] = self._parse_dates(df[date_column])

        if reference_date is None:
            reference_date = pd.Timestamp.now(tz="UTC")
        else:
            reference_date = pd.Timestamp(reference_date)
            reference_date = reference_date.tz_localize("UTC") if reference_date.tzinfo is None else reference_date.tz_convert("UTC")

        # Calculate RFM metrics per customer
        rfm = df.groupby(customer_column).agg(
            recency=(date_column, lambda x: (reference_date - x.max()).days),
            frequency=(date_column, "count"),
            monetary=(amount_column, "sum"),
        ).reset_index()

        # Stable percentile ranks for R and M; explicit domain-aware thresholds for skewed F.
        rfm["r_score"] = self._quantile_score(rfm["recency"], higher_is_better=False)
        freq_vals = pd.to_numeric(rfm["frequency"], errors="coerce").fillna(0)
        rfm["f_score"] = np.select(
            [freq_vals >= 4, freq_vals == 3, freq_vals == 2],
            [5, 4, 3],
            default=1,
        ).astype("int64")
        rfm["m_score"] = self._quantile_score(rfm["monetary"], higher_is_better=True)

        # Calculate RFM segment
        rfm["rfm_segment"] = rfm.apply(self._assign_segment, axis=1)

        # Calculate RFM score (sum)
        rfm["rfm_total"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

        # Rename columns for consistency
        rfm = rfm.rename(columns={
            customer_column: "customer_id",
        })

        return rfm

    def _assign_segment(self, row: pd.Series) -> str:
        """Assign customer segment based on RFM scores; 1-time buyers cannot be Champions or Loyal."""
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        freq = float(row.get("frequency", 0) or 0)

        if freq > 1 and r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif freq > 1 and r >= 4 and f >= 3 and m >= 3:
            return "Loyal Customers"
        elif freq > 1 and r >= 3 and f >= 3 and m >= 2:
            return "Potential Loyalists"
        elif r >= 4 and m >= 3:
            return "Promising" if freq <= 1 else "Recent Customers"
        elif r >= 4:
            return "New Customers"
        elif r >= 3:
            return "Promising"
        elif r < 3 and (freq > 1 or m >= 3):
            return "At Risk"
        else:
            return "Hibernating"

    def get_top_customers(self, rfm_df: pd.DataFrame, top_n: int = 100) -> list[RFMScore]:
        """Get top N customers by RFM score."""
        top = rfm_df.nlargest(top_n, "rfm_total")

        return [
            RFMScore(
                customer_id=row["customer_id"],
                recency=int(row["recency"]),
                frequency=int(row["frequency"]),
                monetary=float(row["monetary"]),
                r_score=int(row["r_score"]),
                f_score=int(row["f_score"]),
                m_score=int(row["m_score"]),
                rfm_segment=row["rfm_segment"],
            )
            for _, row in top.iterrows()
        ]

    def get_segment_summary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """Get summary statistics by RFM segment."""
        segment_summary = rfm_df.groupby("rfm_segment").agg({
            "customer_id": "count",
            "recency": "mean",
            "frequency": "mean",
            "monetary": "mean",
            "rfm_total": "mean",
        }).reset_index()

        segment_summary.columns = [
            "segment", "customer_count", "avg_recency_days",
            "avg_frequency", "avg_monetary", "avg_rfm_score"
        ]
        segment_summary = segment_summary.sort_values("avg_rfm_score", ascending=False)

        return segment_summary

    def calculate_cohort_analysis(
        self,
        orders_df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
    ) -> pd.DataFrame:
        """
        Calculate cohort analysis for customer retention.

        Args:
            orders_df: DataFrame with order data
            date_column: Column name for order date
            customer_column: Column name for customer ID

        Returns:
            Cohort analysis DataFrame
        """
        df = orders_df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        # Get first purchase month for each customer
        df["order_month"] = df[date_column].dt.to_period("M")
        first_purchase = df.groupby(customer_column)["order_month"].min().reset_index()
        first_purchase.columns = [customer_column, "cohort"]

        # Merge to get cohort for each order
        df = df.merge(first_purchase, on=customer_column)

        # Calculate cohort index (months since first purchase)
        df["cohort_index"] = (df["order_month"] - df["cohort"]).apply(lambda x: x.n)

        # Count unique customers per cohort and index
        cohort_data = df.groupby(["cohort", "cohort_index"])[customer_column].nunique().reset_index()
        cohort_data.columns = ["cohort", "cohort_index", "customers"]

        # Pivot to create cohort table
        cohort_table = cohort_data.pivot(index="cohort", columns="cohort_index", values="customers")

        return cohort_table

    @staticmethod
    def _month_ordinal(period: pd.Period) -> int:
        return period.year * 12 + period.month - 1

    @classmethod
    def _retention_payload(cls, customer_dates: pd.DataFrame) -> dict[str, Any]:
        activity = customer_dates.dropna(subset=["customer", "date"]).copy()
        activity["activity_month"] = activity["date"].dt.tz_localize(None).dt.to_period("M")
        activity = activity[["customer", "activity_month"]].drop_duplicates()
        if activity.empty:
            return {
                "method": "unique customers active by calendar month from first observed purchase",
                "month_columns": [f"M{month}" for month in range(13)],
                "cohorts": [],
                "benchmarks": {"month_1": None, "month_1_excluding_opening_cohort": None, "month_3": None},
                "left_censored_opening_cohort": None,
            }

        first_month = activity.groupby("customer", sort=False)["activity_month"].min()
        activity["cohort_month"] = activity["customer"].map(first_month)
        activity["month_index"] = (
            (activity["activity_month"].dt.year - activity["cohort_month"].dt.year) * 12
            + activity["activity_month"].dt.month
            - activity["cohort_month"].dt.month
        ).astype("int64")
        activity = activity.loc[activity["month_index"].between(0, 12)]
        latest_month = activity["activity_month"].max()
        latest_ordinal = cls._month_ordinal(latest_month)
        cohort_sizes = first_month.value_counts(sort=False).to_dict()
        observed = activity.groupby(["cohort_month", "month_index"], observed=True)["customer"].nunique()

        cohorts = []
        active_by_cohort: dict[pd.Period, dict[int, int]] = {}
        for cohort_month in sorted(cohort_sizes):
            cohort_ordinal = cls._month_ordinal(cohort_month)
            cohort_size = int(cohort_sizes[cohort_month])
            available_age = min(12, max(0, latest_ordinal - cohort_ordinal))
            counts: dict[str, int | None] = {}
            retention: dict[str, float | None] = {}
            index_counts: dict[int, int] = {}
            for month_index in range(13):
                label = f"M{month_index}"
                if month_index > available_age:
                    counts[label] = None
                    retention[label] = None
                    continue
                active_count = int(observed.get((cohort_month, month_index), 0))
                index_counts[month_index] = active_count
                counts[label] = active_count
                retention[label] = round(active_count / cohort_size * 100, 2) if cohort_size else None
            active_by_cohort[cohort_month] = index_counts
            cohorts.append({
                "cohort_month": str(cohort_month),
                "cohort_size": cohort_size,
                "active_customers": counts,
                "retention_pct": retention,
            })

        opening_cohort = min(cohort_sizes) if cohort_sizes else None

        def benchmark(month_index: int, *, exclude_opening: bool = False) -> dict[str, Any]:
            eligible = [
                cohort for cohort in cohort_sizes
                if cls._month_ordinal(cohort) + month_index <= latest_ordinal
                and not (exclude_opening and cohort == opening_cohort)
            ]
            denominator = sum(int(cohort_sizes[cohort]) for cohort in eligible)
            numerator = sum(active_by_cohort.get(cohort, {}).get(month_index, 0) for cohort in eligible)
            return {
                "retention_pct": round(numerator / denominator * 100, 2) if denominator else None,
                "active_customers": int(numerator),
                "eligible_customers": int(denominator),
                "eligible_cohort_count": int(len(eligible)),
                "reason": None if denominator else f"No cohort has complete {month_index}-month follow-up.",
            }

        adjusted_month_one = benchmark(1, exclude_opening=True)
        if not adjusted_month_one["eligible_customers"]:
            adjusted_month_one["reason"] = "No non-opening cohort has complete one-month follow-up."

        return {
            "method": "unique customers active by calendar month from first observed purchase",
            "month_columns": [f"M{month}" for month in range(13)],
            "cohorts": cohorts,
            "benchmarks": {
                "month_1": benchmark(1),
                "month_1_excluding_opening_cohort": adjusted_month_one,
                "month_3": benchmark(3),
            },
            "left_censored_opening_cohort": str(opening_cohort) if opening_cohort is not None else None,
            "latest_observed_month": str(latest_month),
        }

    def build_customer_cohort_payload(
        self,
        orders_df: pd.DataFrame,
        *,
        semantic_profile: dict[str, Any] | None = None,
        metric_verification: dict[str, Any] | None = None,
        metric_definition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Infer customer, date, amount, and optional order fields and return RFM/cohort JSON facts.

        RFM customer metrics are built through ``build_from_orders`` after
        normalizing the detected columns and collapsing line items to distinct
        orders. Customer identifiers are not emitted in the aggregate payload.
        """
        result: dict[str, Any] = {
            "module": "cohort_rfm",
            "schema_version": 1,
            "status": "skipped",
            "reason": None,
            "columns": {"customer_id": None, "date": None, "monetary": None, "transaction_id": None},
            "data_quality": {"input_rows": int(len(orders_df)) if isinstance(orders_df, pd.DataFrame) else 0},
            "verification": None,
            "rfm": None,
            "retention": None,
        }
        if not isinstance(orders_df, pd.DataFrame):
            result["reason"] = "Expected a pandas DataFrame."
            return result
        if orders_df.empty:
            result["reason"] = "The cleaned dataset contains no rows."
            return result

        try:
            profile = semantic_profile or profile_dataset(orders_df).to_dict()
            profile = profile.to_dict() if hasattr(profile, "to_dict") else profile
            metric_definition = metric_definition or {}
            metric_audit = metric_verification or {}
            if isinstance(metric_audit, dict) and "reportable" not in metric_audit and "metric_name" not in metric_audit:
                candidate_audit = metric_audit.get(profile.get("primary_metric"))
                if isinstance(candidate_audit, dict) and "reportable" in candidate_audit:
                    metric_audit = candidate_audit
            selection = verified_primary_metric(profile, metric_audit, available_columns=orders_df.columns)
            profile_columns = {item.get("name"): item for item in profile.get("columns", []) if isinstance(item, dict)}
            profile_metrics = {item.get("column"): item for item in profile.get("metrics", []) if isinstance(item, dict)}

            customer_candidates = [column for column in profile.get("entity_ids", []) if column in orders_df.columns]
            entity_tokens = ("customer", "client", "account", "member", "patient", "subscriber", "user", "employee")
            customer_column = next((column for column in customer_candidates if any(token in str(column).casefold() for token in entity_tokens)), None)
            date_column = profile.get("primary_event_timestamp")
            if date_column not in orders_df.columns:
                event_candidates = [item for item in profile.get("timestamps", []) if item.get("kind") == "event" and item.get("column") in orders_df.columns]
                date_column = max(event_candidates, key=lambda item: float(item.get("rank", 0)), default={}).get("column")
            date_values = self._parse_dates(orders_df[date_column]) if date_column in orders_df.columns else None
            monetary_column = selection.get("metric_name")
            metric_metadata = profile_columns.get(monetary_column, {})
            metric_candidate = profile_metrics.get(monetary_column, {})
            monetary_values = (
                orders_df[monetary_column].map(_parse_number).astype("float64")
                if monetary_column in orders_df.columns else None
            )
            unit = metric_metadata.get("unit") or metric_candidate.get("unit") or metric_definition.get("result_unit")
            currency_verified = bool(
                (unit in {"currency", "monetary_unspecified"} or str(unit or "").startswith("currency:"))
                and str(unit or "") != "currency:MIXED"
            )
            if selection.get("reportable") is False:
                result["status"] = "blocked"
                result["reason"] = selection.get("block_reason") or "The verified primary metric is hard-blocked."
                result["metric_block"] = result["reason"]
                result["verification"] = metric_audit
                return result
            if not currency_verified:
                result["status"] = "blocked"
                result["reason"] = f"RFM monetary analysis is blocked: verified primary metric {monetary_column!r} has unverified currency units ({unit or 'unknown'})."
                result["metric_block"] = result["reason"]
                result["verification"] = verify_metric(MetricEvidence(
                    metric_name=str(monetary_column or "RFM monetary metric"), value=None, unit=str(unit or "unknown"),
                    expected_unit="currency", units_compatible=False,
                )).to_dict()
                return result

            parse_rate = float(monetary_values.notna().sum() / max(1, orders_df[monetary_column].notna().sum())) if monetary_column and monetary_values is not None else 0.0
            metric_total = float(monetary_values.sum()) if monetary_values is not None and monetary_values.notna().any() else None
            if not metric_audit:
                metric_audit = verify_metric(MetricEvidence(
                    metric_name=str(monetary_column), value=metric_total, unit=str(unit), expected_unit="currency",
                    units_compatible=True, formula=metric_definition.get("exact_expression"),
                    formula_is_derived=bool(metric_definition.get("exact_expression")),
                    formula_valid=True if metric_definition.get("exact_expression") else None,
                    formula_assumptions=tuple(metric_definition.get("assumptions", []) or []),
                    expected_numeric=True, numeric_parse_rate=parse_rate,
                )).to_dict()
            result["verification"] = metric_audit
            if isinstance(metric_audit, dict) and metric_audit.get("reportable") is False:
                reasons = [item.get("message") for item in metric_audit.get("findings", [])
                           if isinstance(item, dict) and item.get("kind") == "hard_block" and item.get("message")]
                result["status"] = "blocked"
                result["reason"] = "; ".join(reasons) or "RFM is blocked by metric verification."
                result["metric_block"] = result["reason"]
                return result
            transaction_column = self._infer_transaction_column(orders_df, customer_column, date_column) if customer_column is not None and date_column is not None else None
            result["columns"] = {
                "customer_id": str(customer_column) if customer_column is not None else None,
                "date": str(date_column) if date_column is not None else None,
                "monetary": str(monetary_column) if monetary_column is not None else None,
                "transaction_id": str(transaction_column) if transaction_column is not None else None,
            }
            missing_roles = [role for role, column in (("customer/user ID", customer_column), ("date/timestamp", date_column), ("monetary/sales", monetary_column)) if column is None]
            if missing_roles:
                result["reason"] = "Required fields were not inferred: " + ", ".join(missing_roles) + "."
                return result

            assert date_values is not None and monetary_values is not None
            customer_values = orders_df[customer_column]
            missing_customer_rows = int(customer_values.isna().sum())
            missing_customer_rate = missing_customer_rows / max(1, len(orders_df))
            identified_customers = int(customer_values.nunique(dropna=True))
            missing_customer_revenue_raw = monetary_values.loc[customer_values.isna()].sum(min_count=1) if monetary_values is not None else None
            total_revenue_raw = monetary_values.sum(min_count=1) if monetary_values is not None else None
            missing_customer_revenue = float(missing_customer_revenue_raw) if missing_customer_revenue_raw is not None and np.isfinite(missing_customer_revenue_raw) else None
            total_revenue = float(total_revenue_raw) if total_revenue_raw is not None and np.isfinite(total_revenue_raw) else None
            missing_customer_revenue_rate = (
                float(missing_customer_revenue / total_revenue)
                if missing_customer_revenue is not None and total_revenue not in (None, 0.0) else None
            )
            result["data_quality"].update({
                "rows_missing_customer_id": missing_customer_rows,
                "missing_customer_id_rate": round(missing_customer_rate, 6),
                "distinct_identified_customers": identified_customers,
                "revenue_missing_customer_id": missing_customer_revenue,
                "missing_customer_revenue_rate": round(missing_customer_revenue_rate, 6) if missing_customer_revenue_rate is not None else None,
                "total_revenue": total_revenue,
                "monetary_unit": unit,
                "metric_formula": metric_definition.get("exact_expression"),
            })
            if identified_customers < 100:
                result["status"] = "blocked"
                result["reason"] = f"RFM is blocked because only {identified_customers:,} distinct non-null customer IDs are available; at least 100 are required for stable segmentation."
                result["metric_block"] = result["reason"]
                return result
            valid_customer_date = customer_values.notna() & date_values.notna()
            valid_rows = int(valid_customer_date.sum())
            monetary_valid = monetary_values.notna() & np.isfinite(monetary_values)
            if valid_rows == 0 or not (valid_customer_date & monetary_valid).any():
                result["reason"] = "No rows have valid customer, date, and monetary values."
                result["data_quality"].update({
                    "valid_customer_date_rows": valid_rows,
                    "valid_monetary_rows": int((valid_customer_date & monetary_valid).sum()),
                })
                return result

            positions = np.flatnonzero(valid_customer_date.to_numpy())
            transaction_rows = pd.DataFrame({
                "_customer": customer_values.iloc[positions].reset_index(drop=True),
                "_date": date_values.iloc[positions].reset_index(drop=True),
                "_amount": monetary_values.iloc[positions].reset_index(drop=True),
            })
            transaction_rows["_amount"] = transaction_rows["_amount"].where(np.isfinite(transaction_rows["_amount"]))
            if transaction_column is not None:
                tx_values = orders_df[transaction_column].iloc[positions].reset_index(drop=True).astype("string")
                missing_tx = tx_values.isna()
                tx_values = tx_values.astype(object)
                tx_values.loc[missing_tx] = [f"__row_{position}" for position in positions[missing_tx.to_numpy()]]
                transaction_rows["_transaction"] = tx_values.to_numpy()
                order_rows = transaction_rows.groupby(
                    ["_customer", "_transaction"], dropna=False, observed=True, sort=False
                ).agg(
                    _date=("_date", "max"),
                    _amount=("_amount", lambda values: values.sum(min_count=1)),
                ).reset_index()
                frequency_basis = f"distinct values in {transaction_column}; rows with missing transaction IDs counted individually"
            else:
                order_rows = transaction_rows
                frequency_basis = "valid customer/date rows because no transaction ID was inferred"

            customers_with_monetary = order_rows.loc[order_rows["_amount"].notna(), "_customer"].drop_duplicates()
            rfm_input = order_rows.loc[order_rows["_customer"].isin(customers_with_monetary)].copy()
            rfm_input["_amount"] = rfm_input["_amount"].fillna(0.0)
            latest_date = pd.Timestamp(rfm_input["_date"].max()).normalize() + pd.Timedelta(days=1)
            rfm = self.build_from_orders(
                rfm_input,
                date_column="_date",
                customer_column="_customer",
                amount_column="_amount",
                reference_date=latest_date,
            )
            rfm = rfm.loc[rfm["customer_id"].isin(customers_with_monetary)].copy()
            if rfm.empty:
                result["reason"] = "No customers remained after RFM eligibility checks."
                return result

            r, f, m = rfm["r_score"], rfm["f_score"], rfm["m_score"]
            freq = rfm["frequency"]
            conditions = [
                (freq > 1) & (r >= 4) & (f >= 4) & (m >= 4),
                (freq > 1) & (r >= 3) & (f >= 4) & (m >= 3),
                (r <= 2) & ((freq > 1) | (m >= 4)),
                (r <= 2) & (freq <= 1) & (m <= 3),
                (r >= 4) & (f >= 2) & (m >= 2),
            ]
            segments = ["Champions", "Loyal", "At Risk", "Hibernating", "New/Promising"]
            rfm["segment"] = np.select(conditions, segments, default="New/Promising")

            total_monetary = float(rfm["monetary"].sum())
            total_orders = int(rfm["frequency"].sum())
            segment_rows = []
            for segment in ("Champions", "Loyal", "At Risk", "Hibernating", "New/Promising"):
                subset = rfm.loc[rfm["segment"] == segment]
                segment_customers = int(len(subset))
                segment_monetary = float(subset["monetary"].sum())
                segment_orders = int(subset["frequency"].sum())
                segment_rows.append({
                    "segment": segment,
                    "customer_count": segment_customers,
                    "customer_share_pct": round(segment_customers / len(rfm) * 100, 2) if len(rfm) else None,
                    "orders": segment_orders,
                    "monetary_total": round(segment_monetary, 2),
                    "revenue_share_pct": round(segment_monetary / total_monetary * 100, 2) if total_monetary != 0 else None,
                    "average_order_value": round(segment_monetary / segment_orders, 2) if segment_orders else None,
                    "average_recency_days": round(float(subset["recency"].mean()), 2) if segment_customers else None,
                    "average_frequency_orders": round(float(subset["frequency"].mean()), 2) if segment_customers else None,
                    "average_monetary_per_customer": round(float(subset["monetary"].mean()), 2) if segment_customers else None,
                    "average_r_score": round(float(subset["r_score"].mean()), 2) if segment_customers else None,
                    "average_f_score": round(float(subset["f_score"].mean()), 2) if segment_customers else None,
                    "average_m_score": round(float(subset["m_score"].mean()), 2) if segment_customers else None,
                })

            cohort_dates = pd.DataFrame({
                "customer": customer_values.loc[valid_customer_date].reset_index(drop=True),
                "date": date_values.loc[valid_customer_date].reset_index(drop=True),
            })
            retention = self._retention_payload(cohort_dates)
            rfm_total = len(rfm)
            cohort_customers = int(cohort_dates["customer"].nunique())
            valid_monetary_rows = int((valid_customer_date & monetary_valid).sum())
            result.update({
                "status": "ok",
                "reason": None,
                "frequency_basis": frequency_basis,
                "data_quality": {
                    "input_rows": int(len(orders_df)),
                    "valid_customer_date_rows": valid_rows,
                    "valid_monetary_rows": valid_monetary_rows,
                    "rows_missing_customer_id": int(customer_values.isna().sum()),
                    "missing_customer_id_rate": round(missing_customer_rate, 6),
                    "distinct_identified_customers": identified_customers,
                    "revenue_missing_customer_id": missing_customer_revenue,
                    "missing_customer_revenue_rate": round(missing_customer_revenue_rate, 6) if missing_customer_revenue_rate is not None else None,
                    "total_revenue": total_revenue,
                    "rows_with_invalid_date_for_customer": int((customer_values.notna() & date_values.isna()).sum()),
                    "rows_with_missing_or_invalid_monetary_value": int((valid_customer_date & ~monetary_valid).sum()),
                    "rfm_customers": int(rfm_total),
                    "cohort_customers": cohort_customers,
                },
                "rfm": {
                    "score_scale": {"minimum": 1, "maximum": 5, "recency": "5 is most recent", "frequency": "5 is most frequent", "monetary": "5 is highest monetary value"},
                    "segmentation_rules": {
                        "Champions": "R >= 4, F >= 4, M >= 4",
                        "Loyal": "R >= 3, F >= 4, M >= 3 after Champions",
                        "At Risk": "R <= 2 and more than one distinct order or M >= 4",
                        "Hibernating": "R <= 2, at most one distinct order, and M <= 3",
                        "New/Promising": "All remaining customers not assigned to Champions, Loyal, At Risk, or Hibernating",
                    },
                    "recency_reference_date": latest_date.isoformat(),
                    "summary": {
                        "customer_count": int(rfm_total),
                        "order_count": total_orders,
                        "monetary_total": round(total_monetary, 2),
                        "average_order_value": round(total_monetary / total_orders, 2) if total_orders else None,
                        "segment_counts": {row["segment"]: row["customer_count"] for row in segment_rows},
                        "score_distribution": {
                            "recency": {str(score): int((rfm["r_score"] == score).sum()) for score in range(1, 6)},
                            "frequency": {str(score): int((rfm["f_score"] == score).sum()) for score in range(1, 6)},
                            "monetary": {str(score): int((rfm["m_score"] == score).sum()) for score in range(1, 6)},
                        },
                    },
                    "segments": segment_rows,
                },
                "retention": retention,
            })
            if valid_rows < len(orders_df) or valid_monetary_rows < valid_rows:
                result["status"] = "partial"
                caveats = []
                if missing_customer_rows:
                    revenue_note = (
                        f"; excluded revenue was {missing_customer_revenue:,.2f} source-currency units "
                        f"({missing_customer_revenue_rate:.1%} of total revenue)"
                        if missing_customer_revenue_rate is not None else
                        f"; excluded revenue was {missing_customer_revenue:,.2f} source-currency units"
                        if missing_customer_revenue is not None else "; excluded revenue amount is unavailable because no finite metric values were observed"
                    )
                    caveats.append(
                        f"Excluded {missing_customer_rows:,} of {len(orders_df):,} rows ({missing_customer_rate:.1%}) "
                        f"with missing customer IDs{revenue_note}. RFM includes all {identified_customers:,} "
                        "distinct identified customers."
                    )
                invalid_dates = int((customer_values.notna() & date_values.isna()).sum())
                invalid_metrics = int((valid_customer_date & ~monetary_valid).sum())
                if invalid_dates:
                    caveats.append(f"Excluded {invalid_dates:,} rows with invalid event dates for identified entities.")
                if invalid_metrics:
                    caveats.append(f"Excluded {invalid_metrics:,} rows with missing or invalid primary metric values.")
                result["caveats"] = caveats
                result["reason"] = (
                    "Partial cohort coverage: " + (caveats[0] if caveats else
                    "some rows lacked a usable entity, timestamp, or primary metric value.")
                )
            logger.info(
                "Customer/cohort analysis completed: %s RFM customers, %s cohorts, Month-1 retention %s",
                rfm_total,
                len(retention["cohorts"]),
                retention["benchmarks"]["month_1"]["retention_pct"],
            )
            return result
        except Exception as exc:
            logger.exception("Customer/cohort analysis failed")
            result["status"] = "error"
            result["reason"] = f"{type(exc).__name__}: {exc}"
            return result

    def export_mart(self, rfm_df: pd.DataFrame, mart_name: str = "customer_rfm") -> Path:
        """Export RFM mart to Parquet."""
        output_path = self.output_dir / f"{mart_name}.parquet"

        rfm_df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        logger.info(f"Exported {mart_name} to {output_path}")
        return output_path

    def generate_summary_report(self, rfm_df: pd.DataFrame) -> dict[str, Any]:
        """Generate RFM summary report."""
        segment_summary = self.get_segment_summary(rfm_df)

        total_customers = len(rfm_df)
        total_revenue = rfm_df["monetary"].sum()
        avg_rfm_score = rfm_df["rfm_total"].mean()

        top_customers = self.get_top_customers(rfm_df, top_n=10)

        return {
            "total_customers": total_customers,
            "total_revenue": float(total_revenue),
            "average_rfm_score": float(avg_rfm_score),
            "best_customer_avg_rfm": float(top_customers[0].r_score + top_customers[0].f_score + top_customers[0].m_score) if top_customers else 0,
            "segment_distribution": {
                row["segment"]: int(row["customer_count"])
                for _, row in segment_summary.iterrows()
            },
            "generated_at": datetime.utcnow().isoformat(),
        }
