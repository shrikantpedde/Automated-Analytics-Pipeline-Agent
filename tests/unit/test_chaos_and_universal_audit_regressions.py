"""Chaos, edge-case, and universal dataset regression tests for DataPilot AI."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from agent.analyst_package.engine import analyze, detect_fields, feature_importance
from agent.chat_context import _plan_multitable_category_revenue
from agent.governance import apply_governance_outputs, detect_pii_columns, enforce_iso_formats
from agent.multi_pipeline import run_pipeline
from agent.revenue_bridge import build_revenue_bridge
from agent.semantic_profile import profile_dataset
from src.analytics_guardrails import verified_primary_metric


def test_hex_uuid_customer_ids_never_collide_into_phone_last4_masking(tmp_path: Path):
    run_dir = tmp_path / "run_uuid"
    run_dir.mkdir()
    frame = pd.DataFrame({
        "customer_unique_id": [
            "8d50f5eadf123456789012cedfb95525",
            "abcdef0123456789abcdef1234565525",
            "00112233445566778899aabbccdd1234",
        ],
        "phone": ["+1 555-123-4567", "+1 555-987-6543", "+1 555-222-3333"],
        "seller_city": ["sao paulo", "campinas", "curitiba"],
        "order_delivered_customer_date": [
            "2024-01-05 14:35:10",
            "2024-01-06 09:12:44",
            "2024-01-07 22:01:00",
        ],
        "gmv": [100.0, 200.0, 300.0],
    })
    frame.to_csv(run_dir / "master_analytics.csv", index=False)

    result = apply_governance_outputs(run_dir, run_id="uuid-collision-check", input_files=[])
    exported = pd.read_csv(run_dir / "master_analytics.csv")

    assert "seller_city" not in result["pii_columns"]
    assert exported["seller_city"].tolist() == ["sao paulo", "campinas", "curitiba"]
    preserved_ids = exported["customer_unique_id"].tolist()
    assert len(set(preserved_ids)) == 3
    assert preserved_ids == [
        "8d50f5eadf123456789012cedfb95525",
        "abcdef0123456789abcdef1234565525",
        "00112233445566778899aabbccdd1234",
    ]
    assert all(val.startswith("***") for val in exported["phone"].tolist())
    assert exported["order_delivered_customer_date"].tolist() == [
        "2024-01-05T14:35:10Z",
        "2024-01-06T09:12:44Z",
        "2024-01-07T22:01:00Z",
    ]


def test_verified_primary_metric_resolves_case_and_snake_case_aliases():
    profile = {"primary_metric": "TotalCharges"}
    verification = {"metric_name": "TotalCharges", "reportable": True, "findings": []}
    selection = verified_primary_metric(
        profile,
        verification,
        available_columns=["customer_id", "tenure", "monthly_charges", "total_charges"],
    )
    assert selection["reportable"] is True
    assert selection["metric_name"] == "total_charges"


def test_cost_columns_are_ranked_below_revenue_and_never_produce_zero_margin_self_subtraction():
    mixed_df = pd.DataFrame({
        "shipment_id": [f"S{i}" for i in range(40)],
        "carrier": ["FedEx", "UPS", "DHL", "USPS"] * 10,
        "freight_cost_usd": [15.0 + (i % 5) for i in range(40)],
        "order_revenue_usd": [120.0 + (i % 10) * 5 for i in range(40)],
    })
    profile_mixed = profile_dataset(mixed_df)
    assert profile_mixed.primary_metric == "order_revenue_usd"

    cost_only_df = pd.DataFrame({
        "shipment_id": [f"S{i}" for i in range(40)],
        "carrier": ["FedEx", "UPS", "DHL", "USPS"] * 10,
        "freight_cost_usd": [15.0 + (i % 5) * 3.0 for i in range(40)],
    })
    analysis = analyze(cost_only_df)
    assert analysis.fields.metric == "freight_cost_usd"
    assert analysis.fields.cost is None
    assert not any(kpi.get("key") == "margin" for kpi in analysis.kpis)


def test_tautological_tier_and_period_columns_excluded_from_driver_dims_and_feature_importance():
    df = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(80)],
        "order_date": pd.date_range("2024-01-01", periods=80, freq="D").astype(str),
        "order_period": pd.date_range("2024-01-01", periods=80, freq="D").strftime("%Y-%m"),
        "category": ["Tech", "Office", "Furniture", "Supplies"] * 20,
        "entity_value_tier": ["Tier 1 (highest)", "Tier 2", "Tier 3", "Tier 4"] * 20,
        "quantity": [1, 2, 3, 4] * 20,
        "unit_price": [25.0, 30.0, 15.0, 40.0] * 20,
        "gmv": [25.0 * ((i % 4) + 1) + i * 0.5 for i in range(80)],
        "gmv_raw_audit": [25.0 * ((i % 4) + 1) + i * 0.5 for i in range(80)],
    })
    fields, parsed = detect_fields(df)
    assert "entity_value_tier" not in fields.dims
    assert "order_period" not in fields.dims
    assert "category" in fields.dims

    fi = feature_importance(parsed, fields)
    if fi.get("available"):
        returned = {item["feature"] for item in fi.get("features", [])}
        assert "entity_value_tier" not in returned
        assert "gmv_raw_audit" not in returned


def test_binary_target_emits_churn_rate_and_revenue_bridge_handles_cancelled_exclusions():
    churn_df = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(60)],
        "contract": (["Month-to-month", "One year", "Two year"] * 20),
        "tenure": [(i % 36) + 1 for i in range(60)],
        "MonthlyCharges": [50.0 + (i % 7) * 8.0 for i in range(60)],
        "Churn": ["Yes" if i % 4 == 0 else "No" for i in range(60)],
    })
    analysis = analyze(churn_df)
    target_kpi = next((k for k in analysis.kpis if k.get("key") == "target_event_rate"), None)
    assert target_kpi is not None
    assert target_kpi["value"] == pytest.approx(0.25)

    bridge = build_revenue_bridge({
        "gross_sales_value": 1000.0,
        "excluded_cancelled_sales_value": 120.0,
        "matched_returns_value": 0.0,
        "net_revenue_value": 880.0,
        "primary_revenue_label": "Net Merchandise Revenue",
    })
    assert bridge["foots"] is True
    assert any(step["key"] == "excluded_cancelled" for step in bridge["steps"])


def test_multitable_ask_ai_excludes_cancelled_by_default_unless_gross_requested():
    query_schema = {
        "tables": [
            {
                "name": "olist_order_items_dataset",
                "columns": [{"name": "order_id"}, {"name": "product_id"}, {"name": "price"}],
            },
            {
                "name": "olist_products_dataset",
                "columns": [{"name": "product_id"}, {"name": "product_category_name"}],
            },
            {
                "name": "olist_orders_dataset",
                "columns": [{"name": "order_id"}, {"name": "order_status"}],
            },
        ],
        "relationships": [
            {
                "fromTable": "olist_order_items_dataset",
                "fromColumn": "product_id",
                "toTable": "olist_products_dataset",
                "toColumn": "product_id",
                "cardinality": "many-to-one",
                "join_allowed": True,
            }
        ],
    }
    net_plan = _plan_multitable_category_revenue("Which product category earns the most revenue?", query_schema)
    assert net_plan is not None
    assert "NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE')" in net_plan["sql"]

    gross_plan = _plan_multitable_category_revenue(
        "Which product category earns the most gross revenue including canceled orders?",
        query_schema,
    )
    assert gross_plan is not None
    assert "NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE')" not in gross_plan["sql"]


@pytest.mark.parametrize("case_name", ["latin1_semicolon_chaos", "pure_categorical", "no_date_numeric"])
def test_chaos_datasets_run_end_to_end_without_crash(tmp_path: Path, case_name: str):
    in_dir = tmp_path / f"in_{case_name}"
    out_dir = tmp_path / f"out_{case_name}"
    in_dir.mkdir()
    out_dir.mkdir()

    if case_name == "latin1_semicolon_chaos":
        lines = [
            "Order Id;Customer Ref;Region;Revenue Amount;Order Date;All Null Col;Constant Col",
            'O-001;Cust-A;Café Norte;"1250.50";2024-01-10;;FIXED',
            'O-002;Cust-B;Süd;"850.25";2024-01-15;;FIXED',
            'O-003;Cust-C;Café Norte;"1420.00";2024-02-04;;FIXED',
            'O-004;Cust-D;West;"990.75";2024-02-19;;FIXED',
            'O-005;Cust-E;Süd;"1105.00";2024-03-08;;FIXED',
            'O-006;Cust-F;Café Norte;"1330.10";2024-03-21;;FIXED',
        ]
        (in_dir / "chaos_sales.csv").write_text("\n".join(lines), encoding="latin-1")
    elif case_name == "pure_categorical":
        pd.DataFrame({
            "respondent_id": [f"R{i:03d}" for i in range(1, 31)],
            "plan_tier": (["Starter", "Pro", "Enterprise"] * 10),
            "channel": (["Organic", "Referral", "Paid"] * 10),
            "satisfaction": (["High", "Medium", "Low"] * 10),
        }).to_csv(in_dir / "survey.csv", index=False)
    else:
        pd.DataFrame({
            "ticket_id": [f"T{i:03d}" for i in range(1, 31)],
            "department": (["Billing", "Technical", "Shipping"] * 10),
            "TotalCharges": [round(45.0 + (i % 9) * 12.5, 2) for i in range(1, 31)],
            "empty_notes": [None] * 30,
            "constant_flag": ["Y"] * 30,
        }).to_csv(in_dir / "no_date_ops.csv", index=False)

    res = run_pipeline(in_dir, out_dir, use_ai=False)
    run_dir = Path(res["output_dir"])
    assert (run_dir / "analysis_summary.json").is_file()
    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    assert len(summary["kpis"]) >= 1
    if case_name == "no_date_numeric":
        keys = {k.get("key") for k in summary["kpis"]}
        assert "metric_total" in keys
        metric_kpi = next(k for k in summary["kpis"] if k.get("key") == "metric_total")
        assert metric_kpi["value"] == pytest.approx(sum(round(45.0 + (i % 9) * 12.5, 2) for i in range(1, 31)))
    if case_name == "latin1_semicolon_chaos":
        qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
        assert qa["overall"] == "PASS"
