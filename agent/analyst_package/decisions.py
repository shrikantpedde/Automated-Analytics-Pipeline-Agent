"""Single source for the 'Top 3 Executive Decisions' used by the report (md/pdf/docx) and the HTML dashboard.

Always returns exactly ``n`` ranked decisions when ``n`` can be formed from the material available:
  1. strategic insights (prescriptive findings with proof),
  2. analyst recommendations (already ranked by priority),
  3. analyst insights (finding + 'so what'),
  4. guaranteed governance decisions (resolve the top open data issue, assign owners / review cadence, validate before scaling).
Duplicates are removed on normalised text so three different decisions are returned, never the same one repeated.
"""
from __future__ import annotations

import re
from typing import Any

_NEXT_VALIDATE = "Validate with a randomized holdout test before scaling; agree owner, success metric and review date."


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()


_THEMES = (
    ("retention", r"at[- ]risk|re-?engag|churn|reactivat|lapsed|win-?back|retention"),
    ("geography", r"countr|region|geograph|market group|leading .* group"),
    ("seasonality", r"season|peak|trough|month-of-year|holiday"),
    ("product", r"product|sku|categor|assortment"),
    ("data", r"data issue|data-quality|data quality|missing|null|reconcil"),
    ("trend", r"trend|decline|growth|year-over-year|yoy"),
    ("pricing", r"pric|discount|margin"),
)


def _theme(text: str) -> str:
    """Coarse subject of a decision, so 'target at-risk customers' and 'win back at-risk accounts' count as one."""
    t = str(text).casefold()
    for name, pattern in _THEMES:
        if re.search(pattern, t):
            return name
    return " ".join(_norm(t).split()[:4])


def _confidence(proof: Any) -> str:
    p = str(proof or "").lower()
    return "High" if ("p=" in p or "p<" in p or "ci" in p.split()) else "Medium"


def build_executive_decisions(ctx: Any, n: int = 3) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    themes: set[str] = set()

    def push(decision: str, rationale: str, confidence: str, next_step: str) -> None:
        key = _norm(decision)
        theme = _theme(decision)
        if not key or key in seen or theme in themes or len(out) >= n:
            return
        seen.add(key)
        themes.add(theme)
        out.append({"rank": len(out) + 1, "decision": decision.strip(), "rationale": rationale.strip(),
                    "confidence": confidence, "next_step": next_step})

    for ins in getattr(ctx, "strategic_insights", None) or []:
        headline = ins.get("executive_headline", "Executive finding")
        action = ins.get("actionable_recommendation") or ins.get("prescriptive_action") or f"Act on: {headline}"
        proof = ins.get("statistical_proof", "Deterministic metric")
        push(action, f"{ins.get('observation', ins.get('finding', headline))} | Financial Impact: {ins.get('financial_impact', 'not quantified')} | Evidence: {proof}",
             _confidence(proof), _NEXT_VALIDATE)

    for rec in sorted(getattr(ctx, "recommendations", None) or [], key=lambda r: (r.get("priority") is None, r.get("priority", 99))):
        action = rec.get("action") or rec.get("title")
        if not action:
            continue
        push(str(action), f"{rec.get('rationale', '')} | Impact: {rec.get('impact', 'n/a')} | Effort: {rec.get('effort', 'n/a')} | Evidence: {rec.get('evidence', 'analysis')}",
             "Medium", f"Owner: {rec.get('owner', 'to be assigned')}; track {rec.get('kpi_to_track', 'the related KPI')}; review in 30 days.")

    for ins in getattr(ctx, "insights", None) or []:
        title, so_what = ins.get("title"), ins.get("so_what")
        if title and so_what:
            push(f"Act on: {title}", f"{ins.get('finding', title)} | So what: {so_what}", str(ins.get("confidence") or "Medium"), _NEXT_VALIDATE)

    issues = getattr(ctx, "issues", None)
    metric = getattr(getattr(getattr(ctx, "analysis", None), "fields", None), "metric", None) or "the primary metric"
    top_issue = None
    try:
        if issues is not None and len(issues):
            order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
            top_issue = sorted(issues.to_dict("records"), key=lambda r: order.get(str(r.get("severity")), 9))[0]
    except Exception:  # decisions must never break report generation
        top_issue = None
    if top_issue:
        push(f"Close the highest-severity open data issue before scaling decisions: {str(top_issue.get('description', 'see data_issues_register.csv'))[:140]}",
             f"Severity {top_issue.get('severity')}; residual risk: {top_issue.get('residual_risk', 'see register')}.", "High",
             f"Owner: {top_issue.get('recommended_follow_up') and 'data owner' or 'data owner'}; confirm the fix and re-run the pipeline.")
    push(f"Agree an owner, a target and a monthly review for {metric}", "Targets and ownership turn a descriptive pack into a managed KPI; none are defined in the source data.",
         "Medium", "Set the target in the dashboard KPI cards and review monthly with the metric owner.")
    push("Validate any change with a controlled test before rolling it out", "All relationships in this pack are associative; observational data cannot prove cause and effect.",
         "High", _NEXT_VALIDATE)
    push("Re-run this analysis on the next data refresh and compare against this baseline", "A single snapshot cannot show whether a change persisted.",
         "Medium", "Schedule the refresh and keep this run as the baseline.")
    return out
