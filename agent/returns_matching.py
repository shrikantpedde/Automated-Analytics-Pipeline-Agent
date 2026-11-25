"""Match cancellations/returns to the original sale lines they reverse.

Why this exists: dropping cancellation rows (negative quantity, ``C``-prefixed invoices) while KEEPING the
original sale overstates revenue by the full value of every cancelled order. In Online Retail II this
leaves e.g. an 80,995-unit, single-order "top product" in the revenue ranking even though the order was
reversed. This module identifies, per original sale row, how much was later reversed, so callers can
NET the reversal. The pipeline wiring lives in ``agent/returns_netting.py``.

Pure pandas. Only keys that actually have a reversal are processed, so cost scales with the number of
returns, not with table size.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .date_parsing import parse_dates


def _as_when(series: pd.Series) -> pd.Series:
    # Mixed date formats would silently become NaT under pandas' first-value format inference.
    return series if pd.api.types.is_datetime64_any_dtype(series) else parse_dates(series)


def reversed_quantity(
    df: pd.DataFrame,
    *,
    customer: str,
    sku: str,
    quantity: str,
    date: str,
    invoice: str | None = None,
    cancel_prefix: str = "C",
    price: str | None = None,
    match_anonymous: bool = False,
    require_priced_or_prefixed: bool = False,
) -> pd.Series:
    """Return, for every row of ``df`` (same index), the quantity of that SALE that a later reversal cancels.

    A reversal is a row with negative quantity (or an invoice starting with ``cancel_prefix``). It is matched to
    the most recent earlier sale of the same customer+SKU with remaining quantity (LIFO), splitting across sales
    when needed. Reversal quantity beyond what was sold is never invented against anything.

    ``match_anonymous`` additionally matches reversals that have no customer id to earlier anonymous sales of the
    same SKU at the same unit price with exactly the same quantity (conservative: no splitting) - needs ``price``.
    ``require_priced_or_prefixed`` ignores negative-quantity rows that are neither ``C``-prefixed nor priced
    (zero-price stock write-offs are not customer returns).
    """
    qty = pd.to_numeric(df[quantity], errors="coerce")
    when = _as_when(df[date])
    prefixed = pd.Series(False, index=df.index)
    if invoice is not None and invoice in df.columns:
        prefixed = df[invoice].astype("string").str.strip().str.upper().str.startswith(cancel_prefix.upper(), na=False)
    is_reversal = (qty < 0) | prefixed
    if require_priced_or_prefixed and price is not None:
        unit = pd.to_numeric(df[price], errors="coerce")
        is_reversal &= prefixed | (unit > 0)
    sku_ok = df[sku].notna()
    named = df[customer].notna() & sku_ok if customer in df.columns else pd.Series(False, index=df.index)

    out = pd.Series(0.0, index=df.index)
    rev_named = df.index[is_reversal & named & when.notna() & (qty != 0)]
    if len(rev_named):
        mi = pd.MultiIndex.from_arrays([df[customer], df[sku]])
        rev_keys = pd.MultiIndex.from_arrays([df.loc[rev_named, customer], df.loc[rev_named, sku]])
        sale_sel = (~is_reversal) & named & (qty > 0) & when.notna() & mi.isin(rev_keys)
        sales_by_key: dict[tuple, list[list]] = defaultdict(list)  # key -> [[when, index, remaining_qty], ...]
        for idx, c, s, w, q in zip(df.index[sale_sel], df.loc[sale_sel, customer], df.loc[sale_sel, sku],
                                   when[sale_sel], qty[sale_sel]):
            sales_by_key[(c, s)].append([w, idx, float(q)])
        for lst in sales_by_key.values():
            lst.sort(key=lambda item: item[0])
        for idx in sorted(rev_named, key=lambda i: when[i]):
            need = abs(float(qty[idx]))
            lst = sales_by_key.get((df.at[idx, customer], df.at[idx, sku]), [])
            for item in reversed(lst):  # most recent prior sale first
                if need <= 0:
                    break
                if item[0] > when[idx] or item[2] <= 0:
                    continue
                take = min(need, item[2])
                item[2] -= take
                out.at[item[1]] += take
                need -= take

    if match_anonymous and price is not None:
        unit = pd.to_numeric(df[price], errors="coerce")
        anon = ~df[customer].notna() & sku_ok & unit.notna() if customer in df.columns else sku_ok & unit.notna()
        rev_anon = df.index[is_reversal & anon & when.notna() & (qty != 0)]
        if len(rev_anon):
            amask = (~is_reversal) & anon & (qty > 0) & when.notna()
            rkeys = pd.MultiIndex.from_arrays([df.loc[rev_anon, sku], unit[rev_anon]])
            skeys = pd.MultiIndex.from_arrays([df.loc[amask, sku], unit[amask]])
            cand = df.index[amask][skeys.isin(rkeys)]
            pool: dict[tuple, list[list]] = defaultdict(list)
            for idx in cand:
                pool[(df.at[idx, sku], float(unit[idx]), float(qty[idx]))].append([when[idx], idx, True])
            for lst in pool.values():
                lst.sort(key=lambda item: item[0])
            for idx in sorted(rev_anon, key=lambda i: when[i]):
                lst = pool.get((df.at[idx, sku], float(unit[idx]), abs(float(qty[idx]))), [])
                for item in reversed(lst):
                    if item[2] and item[0] <= when[idx]:
                        item[2] = False
                        out.at[item[1]] += abs(float(qty[idx]))
                        break
    return out


def reversal_summary(df: pd.DataFrame, reversed_qty: pd.Series, *, quantity: str, price: str) -> dict[str, float]:
    """Value of sales reversed later (what a 'net of returns' KPI must remove from gross sales)."""
    qty = pd.to_numeric(df[quantity], errors="coerce").clip(lower=0)
    unit = pd.to_numeric(df[price], errors="coerce")
    sold_value = float((qty * unit).sum(skipna=True))
    reversed_value = float((reversed_qty.clip(upper=qty) * unit).sum(skipna=True))
    fully = int(((reversed_qty >= qty) & (qty > 0)).sum())
    return {
        "gross_sales_value": sold_value,
        "reversed_sales_value": reversed_value,
        "net_sales_value": sold_value - reversed_value,
        "reversed_pct_of_gross": (reversed_value / sold_value * 100.0) if sold_value else float("nan"),
        "fully_reversed_sale_rows": fully,
    }
