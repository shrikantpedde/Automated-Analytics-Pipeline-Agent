"""Pipeline integration of cancellation/return matching (DuckDB side).

Flow (called from ``multi_pipeline.run_pipeline`` for each cleaned fact-like table):

1. ``plan_return_matches``  - BEFORE business-rule quarantine. Detects a transactional table that carries reversals
   (negative quantities / ``C``-prefixed invoices) and matches each reversal to the earlier sale it cancels.
   Returns ``None`` for tables without reversals, which are then left completely untouched.
2. quarantine runs as before (reversal rows leave the analysis table, listed in quarantined_rows.csv).
3. ``apply_return_netting`` - AFTER quarantine. Sale rows that were fully reversed are quarantined too (reason:
   "Sale fully reversed by a matched cancellation/return"); partially reversed sales are reduced pro rata in
   quantity and revenue. Unmatched credits are represented by one aggregate adjustment row so the canonical
   master total agrees with the reconciliation bridge.

Revenue bridge reported everywhere:
    Gross Eligible Sales - Matched Returns/Credits - Unmatched Credit Notes = Net Merchandise Revenue
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .returns_matching import reversed_quantity
from .sql_utils import qi, ql

_NUMERIC = ("INT", "DOUBLE", "DECIMAL", "FLOAT", "REAL", "NUMERIC", "HUGEINT")
_ENTITY = ("customer", "client", "account", "member", "patient", "subscriber", "user")
_ROW_ID = "__agent_source_row__"
FULL_REVERSAL_RULE = "Sale fully reversed by a matched cancellation/return (netted to zero)"


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def _class_column(con: Any, table: str) -> str | None:
    """Name of the internal revenue-class column (merchandise vs non_merchandise_charge), if the table has one."""
    names = [str(row[0]) for row in con.execute(f"DESCRIBE {qi(table)}").fetchall()]
    return next((name for name in names if _norm(name) == "agentrevenueclass"), None)


NON_MERCHANDISE = "non_merchandise_charge"


def _is_numeric(col: dict[str, Any]) -> bool:
    return any(t in str(col.get("type", "")).upper() for t in _NUMERIC)


def detect_columns(columns: list[dict[str, Any]]) -> dict[str, str | None]:
    names = [str(c["name"]) for c in columns]
    by_norm = {_norm(n): n for n in names}
    numeric = {str(c["name"]) for c in columns if _is_numeric(c)}
    qty = next((by_norm[k] for k in ("quantity", "qty", "units", "unitssold", "orderquantity") if k in by_norm and by_norm[k] in numeric), None)
    price = next((n for n in names if n in numeric and _norm(n) in {"price", "unitprice", "itemprice", "priceperunit", "unitrate"}), None)
    sku = next((by_norm[k] for k in ("stockcode", "sku", "productid", "itemid", "itemcode", "productcode", "stock", "product") if k in by_norm), None)
    customer = next((n for n in names if any(t in _norm(n) for t in _ENTITY) and _norm(n).endswith("id")), None)
    invoice = next((n for n in names if ("invoice" in _norm(n) or _norm(n) in {"orderid", "transactionid", "purchaseid"})
                    and not any(t in _norm(n) for t in ("date", "time", "amount", "total"))), None)
    date = None
    best = (9, "")
    for n in names:
        k = _norm(n)
        if not any(t in k for t in ("date", "datetime", "timestamp", "time")):
            continue
        pr = 3 if any(t in k for t in ("updated", "modified", "loaded", "created", "ingested")) else (0 if any(t in k for t in ("order", "invoice", "purchase", "transaction", "event", "sale")) else 2)
        if (pr, n.casefold()) < best or best[0] == 9:
            best, date = (pr, n.casefold()), n
    revenue = next((n for n in names if _norm(n) == "revenue"), None)
    return {"qty": qty, "price": price, "sku": sku, "customer": customer, "invoice": invoice, "date": date, "revenue": revenue}


def plan_return_matches(con: Any, table: str, columns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Detect reversals and compute which sale rows they cancel. ``None`` = table has no reversals (untouched)."""
    cols = detect_columns(columns)
    if not cols["qty"]:
        return None
    qty = qi(cols["qty"])
    prefixed = f"left(UPPER(TRIM(CAST({qi(cols['invoice'])} AS VARCHAR))), 1) = 'C'" if cols["invoice"] else "FALSE"
    price_ok = f"TRY_CAST({qi(cols['price'])} AS DOUBLE) > 0" if cols["price"] else "FALSE"
    reversal_sql = f"(({qty} < 0 OR {prefixed}) AND ({prefixed} OR {price_ok}))"
    n_rev, n_sale = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {reversal_sql}), COUNT(*) FILTER (WHERE NOT {reversal_sql} AND {qty} > 0) FROM {qi(table)}"
    ).fetchall()[0]
    n_rev, n_sale = int(n_rev or 0), int(n_sale or 0)
    if n_rev == 0 or n_sale == 0:
        return None
    missing = [k for k in ("sku", "date", "customer") if not cols[k]]
    base: dict[str, Any] = {"columns": cols, "reversal_rows": n_rev, "sale_rows": n_sale, "matches": None}
    if missing:
        return {**base, "skipped": f"Reversals exist but cannot be matched without: {', '.join(missing)}."}
    select = ", ".join([f"{qi(_ROW_ID)} AS rid"] + [f"{qi(cols[k])} AS {k}" for k in ("customer", "sku", "qty", "date")]
                       + ([f"{qi(cols['price'])} AS price"] if cols["price"] else [])
                       + ([f"{qi(cols['invoice'])} AS invoice"] if cols["invoice"] else []))
    df = con.execute(f"SELECT {select} FROM {qi(table)}").df()
    reversed_q = reversed_quantity(
        df, customer="customer", sku="sku", quantity="qty", date="date",
        invoice="invoice" if cols["invoice"] else None, price="price" if cols["price"] else None,
        match_anonymous=bool(cols["price"]), require_priced_or_prefixed=bool(cols["price"]),
    )
    hit = reversed_q > 0
    matches = pd.DataFrame({"rid": df.loc[hit, "rid"].astype("int64"), "reversed_qty": reversed_q[hit].astype(float)})
    # Reversal totals (what the cancellations are worth) for the unmatched-credits line.
    value_expr = f"-TRY_CAST({qi(cols['revenue'])} AS DOUBLE)" if cols["revenue"] else (f"ABS({qty}) * TRY_CAST({qi(cols['price'])} AS DOUBLE)" if cols["price"] else "0")
    class_col = _class_column(con, table)
    nm_sql = f"{qi(class_col)} = '{NON_MERCHANDISE}'" if class_col else "FALSE"
    rev_value, rev_units, rev_value_nm = con.execute(
        f"SELECT COALESCE(SUM({value_expr}) FILTER (WHERE {reversal_sql}), 0), COALESCE(SUM(ABS({qty})) FILTER (WHERE {reversal_sql}), 0), "
        f"COALESCE(SUM({value_expr}) FILTER (WHERE {reversal_sql} AND {nm_sql}), 0) FROM {qi(table)}"
    ).fetchall()[0]
    total_value = abs(float(rev_value or 0.0))
    nm_value = abs(float(rev_value_nm or 0.0))
    return {**base, "matches": matches, "reversal_value": total_value, "reversal_units": float(rev_units or 0.0),
            "reversal_value_non_merchandise": nm_value, "reversal_value_merchandise": max(0.0, total_value - nm_value)}


def apply_return_netting(
    con: Any, table: str, table_name: str, columns: list[dict[str, Any]], plan: dict[str, Any],
    quarantine_table: str = "_datapilot_business_quarantine",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Net matched reversals out of ``table`` (post-quarantine). Returns (JSON-safe summary, audit rows)."""
    cols = plan["columns"]
    summary: dict[str, Any] = {
        "applied": False, "table": table_name, "columns": cols, "reversal_rows": plan["reversal_rows"],
        "rows_removed": 0, "skipped": plan.get("skipped"),
    }
    rev_col = cols["revenue"]
    matches: pd.DataFrame | None = plan.get("matches")
    if matches is None:
        return summary, pd.DataFrame()
    qty_ref, rid_ref = qi(cols["qty"]), qi(_ROW_ID)
    rev_ref = qi(rev_col) if rev_col else None
    revenue_class = _class_column(con, table)
    merchandise_filter = f" FILTER (WHERE {qi(revenue_class)} = 'merchandise')" if revenue_class else ""
    charge_filter = f" FILTER (WHERE {qi(revenue_class)} = '{NON_MERCHANDISE}')" if revenue_class else " FILTER (WHERE FALSE)"

    def class_totals() -> tuple[float | None, float]:
        if not rev_ref:
            return None, 0.0
        merch, charge = con.execute(
            f"SELECT COALESCE(SUM(TRY_CAST({rev_ref} AS DOUBLE)){merchandise_filter}, 0), "
            f"COALESCE(SUM(TRY_CAST({rev_ref} AS DOUBLE)){charge_filter}, 0) FROM {qi(table)}"
        ).fetchone()
        return float(merch or 0.0), float(charge or 0.0)

    gross, gross_charges = class_totals()
    gross_units = float(con.execute(f"SELECT COALESCE(SUM({qty_ref}), 0) FROM {qi(table)}").fetchall()[0][0] or 0)
    rv_merch = float(plan.get("reversal_value_merchandise", plan["reversal_value"]) or 0.0)
    rv_charge = float(plan.get("reversal_value_non_merchandise", 0.0) or 0.0)

    def credit_split(matched_merch: float, matched_charge: float) -> dict[str, float]:
        """Per-class unmatched credits. ``matched_price_drift`` = netted value above credit value (sale vs credit price)."""
        return {
            "unmatched_merchandise": max(0.0, rv_merch - matched_merch),
            "unmatched_non_merchandise": max(0.0, rv_charge - matched_charge),
            "matched_price_drift": max(0.0, matched_merch - rv_merch),
        }

    policy_note = ("Fact table holds real rows only (no plug row). Unmatched merchandise credits are deducted in the bridge; "
                   "credits on non-merchandise codes stay with the separately reported fees.")

    con.register("_dp_matches_df", matches)
    con.execute("CREATE OR REPLACE TEMP TABLE _dp_matches AS SELECT * FROM _dp_matches_df")
    con.unregister("_dp_matches_df")
    price_sel = f"TRY_CAST(t.{qi(cols['price'])} AS DOUBLE)" if cols["price"] else "NULL"
    inv_sel = f"CAST(t.{qi(cols['invoice'])} AS VARCHAR)" if cols["invoice"] else "NULL"
    audit = con.execute(
        f"SELECT CAST(t.{rid_ref} AS BIGINT) AS source_row_number, {inv_sel} AS invoice, CAST(t.{qi(cols['sku'])} AS VARCHAR) AS sku, "
        f"t.{qty_ref} AS sale_quantity, m.reversed_qty AS reversed_quantity, {price_sel} AS unit_price, "
        f"{'TRY_CAST(t.' + rev_ref + ' AS DOUBLE)' if rev_ref else 'NULL'} AS sale_value, "
        f"(m.reversed_qty >= t.{qty_ref} - 1e-9) AS fully_reversed "
        f"FROM {qi(table)} t JOIN _dp_matches m ON CAST(t.{rid_ref} AS BIGINT) = m.rid"
    ).df()
    if audit.empty:
        split = credit_split(0.0, 0.0)
        final_net, _ = class_totals()
        summary.update({
            "applied": True, "gross_sales": gross, "matched_returns": 0.0,
            "matched_net_revenue": gross, "net_revenue": final_net, "sale_rows_fully_reversed": 0,
            "sale_rows_partially_reversed": 0, "matched_reversal_units": 0.0,
            "reversal_value": plan["reversal_value"],
            "reversal_value_merchandise": rv_merch, "reversal_value_non_merchandise": rv_charge,
            "matched_non_merchandise_returns": 0.0, "non_merchandise_gross": gross_charges,
            "unmatched_returns": split["unmatched_merchandise"],
            "unmatched_non_merchandise_credits": split["unmatched_non_merchandise"],
            "matched_price_drift": split["matched_price_drift"],
            "unmatched_adjustment_rows": 0, "unmatched_credit_policy": policy_note,
            "net_after_all_credits": (final_net - split["unmatched_merchandise"]) if final_net is not None else None,
            "largest_reversals": [],
        })
        return summary, audit

    json_args = ", ".join(f"{ql(str(c['name']))}, t.{qi(str(c['name']))}" for c in columns)
    con.execute(
        f"CREATE TEMP TABLE IF NOT EXISTS {qi(quarantine_table)} (source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
    )
    full_ids = pd.DataFrame({"rid": audit.loc[audit["fully_reversed"], "source_row_number"].astype("int64")})
    full_rows = int(len(full_ids))
    if full_rows:
        con.register("_dp_full_df", full_ids)
        con.execute("CREATE OR REPLACE TEMP TABLE _dp_full AS SELECT * FROM _dp_full_df")
        con.unregister("_dp_full_df")
        con.execute(
            f"INSERT INTO {qi(quarantine_table)} SELECT ?, CAST(t.{rid_ref} AS BIGINT), {ql(FULL_REVERSAL_RULE)}, json_object({json_args}) "
            f"FROM {qi(table)} t JOIN _dp_full f ON CAST(t.{rid_ref} AS BIGINT) = f.rid",
            [table_name],
        )
        con.execute(f"DELETE FROM {qi(table)} WHERE CAST({rid_ref} AS BIGINT) IN (SELECT rid FROM _dp_full)")
        con.execute("DROP TABLE IF EXISTS _dp_full")
    # Partially reversed sales: reduce quantity and revenue pro rata (all right-hand sides see the pre-update row).
    sets = [f"{qty_ref} = {qty_ref} - m.reversed_qty"]
    if rev_ref:
        sets.append(f"{rev_ref} = CASE WHEN {qty_ref} > 0 THEN {rev_ref} * (({qty_ref} - m.reversed_qty) / {qty_ref}) ELSE {rev_ref} END")
    con.execute(f"UPDATE {qi(table)} SET {', '.join(sets)} FROM _dp_matches m WHERE CAST({rid_ref} AS BIGINT) = m.rid")
    net, net_charges = class_totals()
    matched_value = (gross - net) if gross is not None and net is not None else 0.0
    matched_charges = max(0.0, gross_charges - net_charges)
    matched_units = float(audit["reversed_quantity"].sum())
    split = credit_split(matched_value, matched_charges)
    audit["reversed_value"] = audit["reversed_quantity"] * audit["unit_price"].fillna(0.0)
    top = audit.sort_values("reversed_value", ascending=False).head(5)
    summary.update({
        "applied": True, "match_rule": "customer + SKU, latest prior sale first (anonymous: SKU + price + exact quantity)",
        "gross_sales": gross, "gross_units": gross_units, "matched_returns": matched_value,
        "matched_net_revenue": net, "net_revenue": net,
        "reversal_value": plan["reversal_value"],
        "reversal_value_merchandise": rv_merch, "reversal_value_non_merchandise": rv_charge,
        "matched_non_merchandise_returns": matched_charges, "non_merchandise_gross": gross_charges,
        "unmatched_returns": split["unmatched_merchandise"],
        "unmatched_non_merchandise_credits": split["unmatched_non_merchandise"],
        "matched_price_drift": split["matched_price_drift"],
        "unmatched_adjustment_rows": 0, "unmatched_credit_policy": policy_note,
        "net_after_all_credits": (net - split["unmatched_merchandise"]) if net is not None else None,
        "matched_reversal_units": matched_units, "reversal_units": plan["reversal_units"],
        "sale_rows_fully_reversed": full_rows, "sale_rows_partially_reversed": int(len(audit) - full_rows), "rows_removed": full_rows,
        "largest_reversals": [
            {"invoice": (None if pd.isna(r.invoice) else str(r.invoice)), "sku": str(r.sku), "units": float(r.reversed_quantity),
             "value": float(r.reversed_value), "fully_reversed": bool(r.fully_reversed)} for r in top.itertuples()
        ],
    })
    con.execute("DROP TABLE IF EXISTS _dp_matches")
    return summary, audit


def returns_excluded_not_netted(quarantine_rules: list[dict[str, Any]], netting: dict[str, Any] | None) -> bool:
    """True when cancellation/negative-quantity rows were removed but NOT netted against sales (headline is gross)."""
    if netting and netting.get("applied"):
        return False
    return any(int(r.get("rows") or 0) > 0 and re.search(r"cancel|negative quantity", str(r.get("rule", "")), re.I) for r in quarantine_rules or [])
