from __future__ import annotations

import pandas as pd
import pytest

from agent.domains.olist_plugin import _top20_category_gmv_share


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
