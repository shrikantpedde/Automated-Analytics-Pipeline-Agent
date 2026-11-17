"""Foundation tests use broad, non-trivial schemas rather than tiny row toys."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.semantic_profile import profile_dataset, profile_tables
from agent.verification import ExclusionImpact, MetricEvidence, verify_metric


def _column(profile, name):
    return next(column for column in profile.columns if column.name == name)


def _retail_frame(rows: int = 128) -> pd.DataFrame:
    return pd.DataFrame({
        "order_id": [f"ORD-{index:06d}" for index in range(rows)],
        "customer_id": [f"C-{index % 37:04d}" for index in range(rows)],
        "product_sku": [f"000{index % 23:02d}" for index in range(rows)],
        "quantity": [(index % 5) + 1 for index in range(rows)],
        "unit_price": [round(8.5 + (index % 19) * 1.75, 2) for index in range(rows)],
        "order_date": pd.date_range("2024-01-01", periods=rows, freq="D"),
        "created_at": pd.date_range("2023-12-20", periods=rows, freq="D"),
        "updated_at": pd.date_range("2024-01-02", periods=rows, freq="D"),
        "region": ["North", "South", "West", "East"] * (rows // 4),
    })


def _saas_frame(rows: int = 120) -> pd.DataFrame:
    return pd.DataFrame({
        "subscription_id": [f"SUB-{index:06d}" for index in range(rows)],
        "account_id": [f"A-{index % 31:04d}" for index in range(rows)],
        "mrr": [float(49 + index % 13 * 10) for index in range(rows)],
        "arr": [float(588 + index % 13 * 120) for index in range(rows)],
        "plan_name": ["starter", "growth", "enterprise"] * (rows // 3),
        "churn_status": ["active", "active", "churned", "active"] * (rows // 4),
        "renewal_date": pd.date_range("2024-02-01", periods=rows, freq="D"),
    })


def _finance_frame(rows: int = 128) -> pd.DataFrame:
    return pd.DataFrame({
        "ledger_entry_id": [f"LE-{index:07d}" for index in range(rows)],
        "account_number": [f"000{index % 41:04d}" for index in range(rows)],
        "debit": [float(index % 11 * 17) for index in range(rows)],
        "credit": [float(index % 7 * 23) for index in range(rows)],
        "balance": [float(1000 + index * 3.5) for index in range(rows)],
        "posted_at": pd.date_range("2024-03-01", periods=rows, freq="h"),
        "currency": ["USD", "EUR"] * (rows // 2),
    })


def test_clean_retail_profile_infers_roles_and_event_time_without_fixed_schema():
    profile = profile_dataset(_retail_frame())

    assert profile.domain == "retail"
    assert profile.primary_metric in {"quantity", "unit_price"}
    assert profile.primary_event_timestamp == "order_date"
    assert next(item for item in profile.timestamps if item.column == "created_at").kind == "metadata"
    assert next(item for item in profile.timestamps if item.column == "updated_at").kind == "metadata"
    assert {"order_id", "customer_id", "product_sku"}.issubset(profile.entity_ids)
    assert _column(profile, "product_sku").role == "identifier"
    assert _column(profile, "unit_price").role == "metric"
    assert _column(profile, "region").role == "dimension"


def test_saas_and_finance_schemas_are_classified_from_broad_signals():
    saas = profile_dataset(_saas_frame())
    finance = profile_dataset(_finance_frame())

    assert saas.domain == "saas"
    assert saas.primary_event_timestamp == "renewal_date"
    assert "mrr" in {metric.column for metric in saas.metrics}
    assert finance.domain == "finance"
    assert finance.primary_event_timestamp == "posted_at"
    assert _column(finance, "account_number").role == "identifier"


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (pd.DataFrame({"patient_id": [f"P-{i:05}" for i in range(96)], "diagnosis_code": [f"D{i % 8}" for i in range(96)], "encounter_date": pd.date_range("2024-01-01", periods=96)}), "healthcare"),
        (pd.DataFrame({"campaign_id": [f"C-{i:05}" for i in range(96)], "impressions": [100 + i for i in range(96)], "clicks": [i % 17 for i in range(96)], "conversion_rate": [i / 1000 for i in range(96)]}), "marketing"),
        (pd.DataFrame({"asset_id": [f"AS-{i:05}" for i in range(96)], "incident_type": [f"fault-{i % 5}" for i in range(96)], "downtime_minutes": [i % 70 for i in range(96)], "work_order_status": ["open", "closed"] * 48}), "operations"),
    ],
)
def test_other_domain_profiles(frame, expected):
    assert profile_dataset(frame).domain == expected


def test_dirty_excel_headers_accounting_negatives_and_mixed_dates_are_signaled_safely():
    rows = 120
    revenue_values = ["$1,200.50", "($450.00)", "$15.00", "1,050.25"] * 30
    # Keep invalid text below the parse threshold while still verifying it is counted.
    revenue_values[-1] = "not-a-number"
    frame = pd.DataFrame({
        " Net Revenue ($) ": revenue_values,
        "Postal Code": [f"0{index % 90:04d}" for index in range(rows)],
        " Date / Event ": ["2024-01-02", "03/04/2024", "March 5, 2024"] * 40,
        "Conversion Rate": ["15%", "8.5%", "0%"] * 40,
        "Unnamed: 3": [None] * rows,
    })
    profile = profile_dataset(frame)

    revenue = _column(profile, " Net Revenue ($) ")
    postal = _column(profile, "Postal Code")
    event_time = _column(profile, " Date / Event ")
    conversion = _column(profile, "Conversion Rate")
    assert revenue.role == "metric"
    assert revenue.unit == "currency"
    assert revenue.numeric_parse_rate == pytest.approx(0.9917, abs=0.001)
    assert "accounting_negative" in revenue.sample_patterns
    assert "numeric_grouping_separator" in revenue.sample_patterns
    assert postal.role == "identifier"
    assert "leading_zero_numeric_string" in postal.sample_patterns
    assert event_time.role == "timestamp"
    assert "mixed_date_formats" in event_time.sample_patterns
    assert profile.primary_event_timestamp == " Date / Event "
    assert conversion.unit == "percent"
    assert conversion.numeric_parse_rate == 1.0
    assert "Unnamed: 3" in profile.dimensions or _column(profile, "Unnamed: 3").role == "unknown"
    serialized = json.dumps(profile.to_dict())
    assert "$1,200.50" not in serialized
    assert "not-a-number" not in serialized

    duplicate_headers = pd.concat([frame.iloc[:, [0]], frame.iloc[:, [0]]], axis=1)
    duplicate_headers.columns = ["Amount", "Amount"]
    duplicate_profile = profile_dataset(duplicate_headers)
    assert [column.name for column in duplicate_profile.columns] == ["Amount", "Amount"]
    assert any("Duplicate column labels" in warning for warning in duplicate_profile.warnings)


def test_profile_tables_keeps_table_boundaries_and_json_metadata():
    result = profile_tables({"sales_history": _retail_frame(), "subscription_metrics": _saas_frame()})

    assert set(result) == {"sales_history", "subscription_metrics"}
    assert result["sales_history"].domain == "retail"
    assert result["subscription_metrics"].domain == "saas"
    assert result["sales_history"].to_dict()["version"]


def test_clean_metric_passes_without_findings():
    result = verify_metric(MetricEvidence(metric_name="net_amount", value=250.0, unit="USD", expected_unit="USD", units_compatible=True, expected_numeric=True, numeric_parse_rate=1.0, expected_total=250.0, actual_total=250.0))

    assert result.status == "passed"
    assert result.reportable is True
    assert not result.caveats
    assert not result.hard_blocks


@pytest.mark.parametrize(
    "evidence",
    [
        MetricEvidence(metric_name="amount", value=10.0, join_cardinality="N:M"),
        MetricEvidence(metric_name="amount", value=10.0, units_compatible=False, unit="items", expected_unit="USD"),
        MetricEvidence(metric_name="amount", value=10.0, expected_numeric=True, numeric_parse_rate=0.72, numeric_parse_failure_rows=28),
        MetricEvidence(metric_name="amount", value=10.0, formula="left * right", formula_is_derived=True, units_compatible=None),
        MetricEvidence(metric_name="amount", value=10.0, expected_total=100.0, actual_total=112.0),
        MetricEvidence(metric_name="amount", value=10.0, expected_numeric=True),
        MetricEvidence(metric_name="amount", value=None),
        MetricEvidence(metric_name="amount", value=10.0, join_used=True),
        MetricEvidence(metric_name="amount", value=10.0, reconciliation_required=True),
    ],
)
def test_hard_blocks_suppress_only_the_invalid_metric(evidence):
    result = verify_metric(evidence)

    assert result.status == "blocked"
    assert result.reportable is False
    assert result.hard_blocks


def test_missing_entities_exclusions_nulls_and_formula_assumptions_are_soft_caveats():
    result = verify_metric(MetricEvidence(
        metric_name="customer_spend", value=8_500.0, unit="USD",
        formula="sum(net_amount)", formula_assumptions=("Refund status was unavailable.",),
        unexpected_null_rows=720, unexpected_null_rate=0.06,
        missing_entity_rows=2_880, missing_entity_rate=0.24, entity_dependent=True,
        exclusions={
            "cancelled transactions": ExclusionImpact(rows=1_420, metric_impact=12_500.0, reason="status=cancelled"),
            "adjustment rows": ExclusionImpact(rows=24, reason="non-product adjustment classification"),
        },
    ))

    assert result.status == "caveat"
    assert result.reportable is True
    assert not result.hard_blocks
    assert {item.code for item in result.caveats} == {
        "unexpected_null_increase", "missing_entity_ids", "eligible_row_exclusion", "formula_assumptions",
    }
    exclusions = [item for item in result.caveats if item.code == "eligible_row_exclusion"]
    assert [item.details["rows"] for item in exclusions] == [1_420, 24]
    assert exclusions[0].details["metric_impact"] == 12_500.0
    assert "remains reportable" in exclusions[0].message


def test_missing_customer_ids_do_not_block_a_non_entity_total():
    result = verify_metric(MetricEvidence(
        metric_name="net_amount", value=100.0, missing_entity_rows=20,
        missing_entity_rate=0.20, entity_dependent=False,
    ))

    assert result.reportable is True
    assert result.status == "passed"


def test_join_fanout_blocks_even_when_cardinality_is_not_explicitly_nm():
    result = verify_metric(MetricEvidence(metric_name="net_amount", value=100.0, join_cardinality="1:N", join_fanout=True))

    assert result.status == "blocked"
    assert result.hard_blocks[0].code == "join_fanout"


def test_invalid_proportions_are_rejected_as_bad_verification_inputs():
    with pytest.raises(ValueError, match="between 0 and 1"):
        verify_metric(MetricEvidence(metric_name="metric", unexpected_null_rate=1.2))
