from __future__ import annotations

import pandas as pd
import pytest
import duckdb
from pathlib import Path

from agent.domains.olist_plugin import OlistPlugin, _top20_category_gmv_share


def test_top20_category_share_uses_category_rows_only():
    pareto = pd.DataFrame(
        {
            "dimension": ["category", "category", "category", "product"],
            "gmv": [60.0, 30.0, 10.0, 10_000.0],
            "top_20_percent_flag": [True, False, False, True],
        }
    )

    assert _top20_category_gmv_share(pareto) == pytest.approx(0.60)


def test_top20_category_share_returns_none_without_valid_category_gmv():
    assert _top20_category_gmv_share(pd.DataFrame()) is None
    assert _top20_category_gmv_share(
        pd.DataFrame(
            {
                "dimension": ["product"],
                "gmv": [100.0],
                "top_20_percent_flag": [True],
            }
        )
    ) is None
    assert _top20_category_gmv_share(
        pd.DataFrame(
            {
                "dimension": ["category"],
                "gmv": [0.0],
                "top_20_percent_flag": [True],
            }
        )
    ) is None


def test_domain_kpi_cards_have_dataset_values_and_clear_units():
    from agent.domains.olist_plugin import _domain_kpi_cards

    cards = _domain_kpi_cards(
        {
            "olist_total_orders": 99_441,
            "olist_eligible_orders": 98_207,
            "olist_gross_merchandise_value": 13_494_400.74,
            "olist_average_order_value": 137.42,
            "olist_delivery_sla_breach_rate": 0.081,
            "olist_average_delivery_days": 12.497,
            "olist_top_20pct_category_gmv_share": 0.763,
        }
    )

    by_key = {card["key"]: card for card in cards}
    assert by_key["olist_eligible_orders"]["display"] == "98,207"
    assert by_key["olist_gross_merchandise_value"]["display"] == "13,494,400.74"
    assert by_key["olist_delivery_sla_breach_rate"]["display"] == "8.1%"
    assert by_key["olist_average_delivery_days"]["display"] == "12.5 days"
    assert by_key["olist_top_20pct_category_gmv_share"]["display"] == "76.3%"


def test_olist_monthly_sparse_ramp_up_and_missing_freight_are_safe(tmp_path: Path):
    import csv

    volumes = [2, 290, 0, 1, 787, 1718, 2617, 2377, 4000, 5000, 4500, 5200, 4700, 5600, 6200, 7000]
    months = [pd.Period("2016-09", "M") + index for index in range(len(volumes))]
    orders, items, customers = [], [], []
    order_number = 0
    for month, count in zip(months, volumes):
        for _ in range(count):
            order_number += 1
            order_id = f"o{order_number}"
            customer_id = f"c{order_number}"
            orders.append({
                "order_id": order_id,
                "customer_id": customer_id,
                "order_status": "delivered",
                "order_purchase_timestamp": month.start_time + pd.Timedelta(days=9),
                "order_delivered_customer_date": month.start_time + pd.Timedelta(days=14),
                "order_estimated_delivery_date": month.start_time + pd.Timedelta(days=14),
            })
            # A missing optional freight column must not make otherwise valid item data fail.
            items.append({"order_id": order_id, "price": 10.90, "product_id": "p1"})
            customers.append({"customer_id": customer_id, "customer_unique_id": customer_id})

    connection = duckdb.connect(":memory:")
    try:
        for table_name, records in (("orders", orders), ("items", items), ("customers", customers)):
            connection.register("incoming_frame", pd.DataFrame(records))
            connection.execute(f"CREATE TABLE {table_name} AS SELECT * FROM incoming_frame")
            connection.unregister("incoming_frame")
        clean_tables = {
            "olist_orders_dataset": "orders",
            "olist_order_items_dataset": "items",
            "olist_customers_dataset": "customers",
        }
        profiles = {
            logical_name: {"columns": [{"name": row[0], "type": row[1]} for row in connection.execute(f"DESCRIBE {table_name}").fetchall()]}
            for logical_name, table_name in clean_tables.items()
        }
        semantic_profiles = {"olist_order_items_dataset": {"columns": [
            {"name": "price", "unit": "currency:BRL", "numeric_parse_rate": 1.0},
        ]}}

        result = OlistPlugin().analyze(
            connection, clean_tables, profiles, tmp_path, semantic_profiles=semantic_profiles,
        )
    finally:
        connection.close()

    assert result["detected"] is True
    with (tmp_path / "monthly_revenue.csv").open(encoding="utf-8-sig", newline="") as handle:
        monthly = {row["revenue_month"]: row for row in csv.DictReader(handle)}
    assert monthly["2016-11"]["period_status"] == "Sparse / Cutoff Period"
    assert monthly["2016-12"]["period_status"] == "Sparse / Cutoff Period"
    assert monthly["2016-12"]["excluded_from_growth"] == "True"
    assert monthly["2017-01"]["mom_growth_pct"] == ""
    assert monthly["2017-12"]["yoy_growth_pct"] == ""
