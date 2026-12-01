"""Segregate non-merchandise charge lines (shipping, manual lines, fees, bad-debt adjustments) from the fact table.

Why: a merchandise analytics table that also carries ``DOT`` (postage), ``M`` (manual), ``AMAZONFEE`` ... rows
makes every ranking, share and average dirty (a "top product" that is postage) and creates a second, competing
"total revenue". These rows are real money, so they are NOT discarded: each one is written to the business
quarantine table (``quarantined_rows.csv``) under an explicit rule, and its net value is reported as its own bridge
line (``shipping_fees_manual_adjustments``). Row-count identities therefore keep tying out
(raw - duplicates - quarantined = eligible) and ``SUM(revenue)`` over the analysis table equals Net Merchandise
Revenue.

Only tables that carry the retail ``__agent_revenue_class`` column are touched; every other domain is a no-op.
"""
from __future__ import annotations

import re
from typing import Any

from .sql_utils import qi, ql

NON_MERCHANDISE = "non_merchandise_charge"
RULE = "Non-merchandise charge line (shipping / manual / fee); reported separately, not merchandise revenue"
_ROW_ID = "__agent_source_row__"


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def segregate_non_merchandise_charges(
    con: Any, table: str, table_name: str, columns: list[dict[str, Any]],
    quarantine_table: str = "_datapilot_business_quarantine",
) -> dict[str, Any]:
    names = [str(row[0]) for row in con.execute(f"DESCRIBE {qi(table)}").fetchall()]
    class_col = next((n for n in names if _norm(n) == "agentrevenueclass"), None)
    result: dict[str, Any] = {"applied": False, "rows": 0, "value": 0.0, "rule": RULE}
    if not class_col or _ROW_ID not in names:
        return result
    revenue_col = next((n for n in names if _norm(n) == "revenue"), None)
    cls = qi(class_col)
    rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)} WHERE {cls} = '{NON_MERCHANDISE}'").fetchone()[0] or 0)
    if not rows:
        return result
    value = 0.0
    if revenue_col:
        value = float(con.execute(
            f"SELECT COALESCE(SUM(TRY_CAST({qi(revenue_col)} AS DOUBLE)), 0) FROM {qi(table)} WHERE {cls} = '{NON_MERCHANDISE}'"
        ).fetchone()[0] or 0.0)
    json_args = ", ".join(f"{ql(str(c['name']))}, t.{qi(str(c['name']))}" for c in columns)
    con.execute(
        f"CREATE TEMP TABLE IF NOT EXISTS {qi(quarantine_table)} "
        "(source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
    )
    con.execute(
        f"INSERT INTO {qi(quarantine_table)} SELECT ?, CAST(t.{qi(_ROW_ID)} AS BIGINT), {ql(RULE)}, json_object({json_args}) "
        f"FROM {qi(table)} t WHERE t.{cls} = '{NON_MERCHANDISE}'",
        [table_name],
    )
    con.execute(f"DELETE FROM {qi(table)} WHERE {cls} = '{NON_MERCHANDISE}'")
    result.update({"applied": True, "rows": rows, "value": value})
    return result
