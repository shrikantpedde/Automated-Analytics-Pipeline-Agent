"""One footed revenue bridge, built once and rendered everywhere (UI, deck, PDF, DOCX, workbook).

Every step carries its signed amount and the running total. ``foots`` is True only when the running total after the
"gross merchandise sales" step equals the independently measured gross and the final line equals the canonical net.
Renderers must print these steps; they must not re-derive their own bridge from loose fields.
"""
from __future__ import annotations

from typing import Any

TOL = 0.005


def _f(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def build_revenue_bridge(totals: dict[str, Any]) -> dict[str, Any]:
    raw, dedup = _f(totals.get("raw_normalized_total")), _f(totals.get("after_deduplication_total"))
    quarantined = _f(totals.get("quarantined_metric_value"))        # signed sum of the quarantined rows
    nm_gross = _f(totals.get("non_merchandise_gross_value"))
    gross = _f(totals.get("gross_sales_value"))
    excluded_cancelled = _f(totals.get("excluded_cancelled_sales_value")) or 0.0
    matched = _f(totals.get("matched_returns_value"))
    unmatched = _f(totals.get("unmatched_returns_value")) or 0.0
    net = _f(totals.get("net_after_all_credits_value", totals.get("net_revenue_value")))
    label = str(totals.get("primary_revenue_label") or "Net Revenue")
    if None in (gross, matched, net):
        return {"steps": [], "foots": False, "difference": None, "complete": False}

    steps: list[dict[str, Any]] = []
    running = 0.0

    def add(key: str, name: str, amount: float, kind: str, note: str = "") -> None:
        nonlocal running
        amount = 0.0 if abs(amount) < 0.005 else amount          # never print "-0.00"
        running = amount if kind == "total" else running + amount
        steps.append({"key": key, "label": name, "amount": round(amount, 2) + 0.0, "running_total": round(running, 2) + 0.0,
                      "kind": kind, "note": note})

    complete = None not in (raw, dedup, quarantined, nm_gross)
    if complete:
        add("raw", "Raw source total", raw, "total", "Quantity x price over every ingested row")
        add("duplicates", "Explicit-key / cross-sheet overlap rows removed", dedup - raw, "delta",
            "Only explicit row-key duplicates and exact cross-sheet overlaps are removed; repeated rows within one source are retained")
        add("ineligible", "Ineligible rows removed", -quarantined, "delta",
            "Cancellations/credits, zero or negative price, non-product lines (their signed value is taken out)")
        add("charges", "Freight & standalone adjustments (reported separately)", -nm_gross, "delta",
            "Freight, shipping, and standalone fee adjustments, gross of reversals")
        gross_step_total = running
    else:
        gross_step_total = gross
        add("gross", "Gross Merchandise Sales", gross, "total", "Sale lines before exclusions and returns")
        if abs(excluded_cancelled) >= TOL:
            add("excluded_cancelled", "Cancelled / unavailable orders excluded", -excluded_cancelled, "delta",
                "Orders marked canceled or unavailable excluded from eligible sales")
    add("matched", "Matched returns / cancellations", -matched, "delta", "Reversals traced to an earlier sale")
    add("unmatched", "Unmatched merchandise credits", -unmatched, "delta", "Merchandise reversals with no sale in the data")
    add("net", label, net, "total", "Canonical revenue used in every deliverable")

    difference = round(gross_step_total - gross, 2) if complete else 0.0
    net_expected = gross - (0.0 if complete else excluded_cancelled) - matched - unmatched
    net_difference = round(net_expected - net, 2)
    foots = abs(difference) <= TOL and abs(net_difference) <= TOL
    return {"steps": steps, "foots": foots, "difference": difference, "net_difference": net_difference, "complete": complete}
