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

    rfm = (cohort_payload or {}).get("rfm") or {}
    frame = full_rfm_segment_frame(rfm)
    if frame is None or not isinstance(getattr(analysis, "customers", None), dict):
        return False
    if analysis.customers.get("available") is False:
        return False
    if not analysis.customers.get("available"):
        # Backfill summary fields from full-table cohort_rfm when in-memory RFM was skipped
        summary = rfm.get("summary") or {}
        dq = (cohort_payload or {}).get("data_quality") or {}
        cust_cnt = int(summary.get("customer_count") or frame["customers"].sum() or 0)
        ord_cnt = int(summary.get("order_count") or sum(int(s.get("orders") or 0) for s in (rfm.get("segments") or []) if isinstance(s, dict)) or 0)
        mon_total = float(summary.get("monetary_total") or frame["revenue"].sum() or 0.0)
        freq_dist = (summary.get("score_distribution") or {}).get("frequency") or {}
        f1_cnt = int(freq_dist.get("1") or freq_dist.get(1) or 0)
        repeat_rate = max(0.0, (cust_cnt - f1_cnt) / cust_cnt) if cust_cnt else 0.0
        ref_raw = str(rfm.get("recency_reference_date") or "")[:10] or "n/a"
        analysis.customers.update({
            "available": True,
            "customers": cust_cnt,
            "snapshot": ref_raw,
            "frequency_scoring": "explicit domain thresholds (1->1, 2->3, 3->4, 4+->5)",
            "repeat_rate": repeat_rate,
            "avg_orders_per_customer": (ord_cnt / cust_cnt) if cust_cnt else 0.0,
            "avg_value_per_customer": (mon_total / cust_cnt) if cust_cnt else 0.0,
            "total_metric": mon_total,
            "missing_entity_rows": int(dq.get("rows_missing_customer_id") or 0),
            "missing_entity_rate": float(dq.get("missing_customer_id_rate") or 0.0),
            "identified_entities": int(dq.get("distinct_identified_customers") or cust_cnt),
            "missing_entity_metric": dq.get("revenue_missing_customer_id"),
            "missing_entity_metric_rate": dq.get("missing_customer_revenue_rate"),
            "cohort_retention": None,
            "cohort_sizes": None,
        })
    analysis.customers["segments"] = frame
    analysis.customers["rfm_source"] = "full-table RFM"
    analysis.insights = build_insights(analysis)
    analysis.recommendations = build_recommendations(analysis)
    return True
