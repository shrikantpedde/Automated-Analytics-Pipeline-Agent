from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.returns_matching import reversal_summary, reversed_quantity  # noqa: E402


def _df():
    return pd.DataFrame({
        "Invoice": ["581483", "C581484", "100", "C101", "102", "C103"],
        "Customer ID": [16446, 16446, 1, 1, 2, 2],
        "StockCode": ["23843", "23843", "A", "A", "B", "B"],
        "Quantity": [80995, -80995, 10, -4, 5, -9],
        "Price": [2.08, 2.08, 3.0, 3.0, 1.0, 1.0],
        "InvoiceDate": ["2011-12-09 09:15", "2011-12-09 09:27", "2011-01-01", "2011-01-05", "2011-02-01", "2011-02-03"],
    })


def test_fully_cancelled_order_is_identified_and_netted_to_zero():
    df = _df()
    rev = reversed_quantity(df, customer="Customer ID", sku="StockCode", quantity="Quantity", date="InvoiceDate", invoice="Invoice")
    assert rev.iloc[0] == 80995          # the '80,995-unit top product' is fully reversed
    assert rev.iloc[2] == 4              # partial return of 4 of 10
    assert rev.iloc[4] == 5              # over-return only reverses what was sold (never invents sales)
    s = reversal_summary(df, rev, quantity="Quantity", price="Price")
    assert round(s["net_sales_value"], 2) == round(6 * 3.0, 2) + 0.0 and s["fully_reversed_sale_rows"] == 2


def test_missing_customer_or_sku_is_not_matched():
    df = _df()
    df.loc[0, "Customer ID"] = None
    rev = reversed_quantity(df, customer="Customer ID", sku="StockCode", quantity="Quantity", date="InvoiceDate", invoice="Invoice")
    assert rev.iloc[0] == 0
