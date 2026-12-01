"""Workbook audit fixes: numeric KPIs, cached formula values, strict basket filter, deterministic sample."""
from __future__ import annotations

import openpyxl
import pandas as pd
import pytest

from agent.analyst_package.engine import Fields, basket_pairs, basket_support_floor, _same_item_family
from agent.analyst_package.xlsx_cache import add_cached_values, register_cached, registry_for


def test_cached_values_are_written_into_formula_cells(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "T"
    ws["A1"], ws["A2"] = 2, 3
    ws["B1"] = "=A1+A2"
    ws["B1"].data_type = "f"
    register_cached(ws, "B1", 5.0)
    ws["C1"] = '=IF(B1>4,"PASS","FAIL")'
    ws["C1"].data_type = "f"
    register_cached(ws, "C1", "PASS")
    path = tmp_path / "w.xlsx"
    wb.save(path)
    report = add_cached_values(path, registry_for(wb))
    assert report["cached"] == 2 and report["unresolved"] == 0
    values = openpyxl.load_workbook(path, data_only=True)["T"]
    assert values["B1"].value == 5.0 and values["C1"].value == "PASS"
    assert openpyxl.load_workbook(path)["T"]["B1"].value == "=A1+A2"       # formula is still live


def test_basket_floor_and_variant_filter():
    assert basket_support_floor(1_000) == 30 and basket_support_floor(100_000) == 100
    assert _same_item_family("22879 — PINK RETRO TEA SET", "22880 — GREEN RETRO TEA SET")      # adjacent colourways
    assert _same_item_family("85123A — WHITE HEART", "85123B — RED HEART")                      # suffix variant
    assert not _same_item_family("10001 — MUG", "20555 — CANDLE HOLDER SMALL")


def test_basket_excludes_noise_pairs_and_charge_lines():
    rows = []
    for i in range(400):                                   # a real, frequent pair: 40 baskets
        items = ["P1 ", "P2 "] if i < 40 else ["P1 "] if i < 50 else ["P2 "] if i < 60 else ["Z9 "]
        for item in items:
            rows.append((f"I{i}", f"c{i % 50}", pd.Timestamp("2024-01-01") + pd.Timedelta(days=i % 60), item.strip(), f"PRODUCT {item.strip()}"))
    for i in range(400, 410):                              # 10 baskets pairing a rare item with postage: must be dropped
        rows += [(f"I{i}", "c1", pd.Timestamp("2024-03-01"), "RARE", "RARE THING"), (f"I{i}", "c1", pd.Timestamp("2024-03-01"), "DOT", "DOTCOM POSTAGE")]
    df = pd.DataFrame(rows, columns=["Invoice", "Customer ID", "InvoiceDate", "StockCode", "Description"])
    fields = Fields(entity="Customer ID", date="InvoiceDate", order="Invoice")
    pairs = basket_pairs(df, fields)
    assert not pairs.empty
    assert (pairs["cooccurrence_count"] >= 30).all()
    assert not pairs.astype(str).apply(lambda col: col.str.contains("DOT|RARE")).any().any()
