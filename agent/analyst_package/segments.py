"""Single source of truth for RFM segment counts.

The analyst engine scores RFM on the analysis frame (quintiles); the relational engine scores it on the full table in SQL.
When both exist they disagree (e.g. At Risk = 827 customers / 9% vs 1,235 / 11.20%), and different report sections quoted
different ones. This module replaces the engine's segment table with the full-table segments and regenerates the engine's
insights and recommendations, so every section, the workbook, the deck and the dashboard quote the same numbers.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

_ORDER = ["Champions", "Loyal", "New / Promising", "Needs Attention", "At Risk", "Hibernating / Lost"]


def _first(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return default


def full_rfm_segment_frame(rfm: dict[str, Any]) -> pd.DataFrame | None:
    segs = (rfm or {}).get("segments") or []
    if not segs:
        return None
    rows = []
    for s in segs:
        name = _first(s, "segment", "name")
        if name is None:
            continue
        cust = float(_first(s, "customer_count", "customers", default=0) or 0)
        rev = float(_first(s, "monetary_total", "revenue", default=0) or 0)
        cshare = _first(s, "customer_share_pct", "customer_share")
        rshare = _first(s, "revenue_share_pct", "revenue_share")
        rows.append({
            "segment": str(name), "customers": cust, "revenue": rev,
            "avg_recency_days": float(_first(s, "average_recency_days", "avg_recency_days", default=float("nan")) or float("nan")),
            "avg_orders": float(_first(s, "average_frequency_orders", "avg_orders", default=float("nan")) or float("nan")),
            "avg_value": float(_first(s, "average_monetary_per_customer", "avg_value", default=(rev / cust if cust else float("nan"))) or float("nan")),
            "_cshare": cshare, "_rshare": rshare,
        })
    if not rows:
        return None
    frame = pd.DataFrame(rows).set_index("segment")
    total_c, total_r = frame["customers"].sum(), frame["revenue"].sum()
    # *_pct values are on a 0-100 scale in the relational output; engine tables use fractions.
    frame["customer_share"] = [(v / 100.0 if v is not None and v > 1.0 else v) if v is not None else (c / total_c if total_c else float("nan"))
                               for v, c in zip(frame["_cshare"], frame["customers"])]
    frame["revenue_share"] = [(v / 100.0 if v is not None and v > 1.0 else v) if v is not None else (r / total_r if total_r else float("nan"))
                              for v, r in zip(frame["_rshare"], frame["revenue"])]
    frame = frame.drop(columns=["_cshare", "_rshare"])
    order = [s for s in _ORDER if s in frame.index] + [s for s in frame.index if s not in _ORDER]
    return frame.reindex(order)


def harmonize_customer_segments(analysis: Any, cohort_payload: dict[str, Any] | None) -> bool:
    """Make ``analysis`` quote the full-table RFM segments; returns True when it did."""
    from .engine import build_insights, build_recommendations

    frame = full_rfm_segment_frame((cohort_payload or {}).get("rfm") or {})
    if frame is None or not isinstance(getattr(analysis, "customers", None), dict) or not analysis.customers.get("available", True):
        return False
    analysis.customers["segments"] = frame
    analysis.customers["rfm_source"] = "full-table RFM"
    analysis.insights = build_insights(analysis)
    analysis.recommendations = build_recommendations(analysis)
    return True
