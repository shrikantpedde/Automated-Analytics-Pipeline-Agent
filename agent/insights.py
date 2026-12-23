from __future__ import annotations

import re
import logging
from typing import Any
import pandas as pd
import numpy as np
from scipy import stats

from .config import Settings
from .llm import summarize_facts

logger = logging.getLogger(__name__)

SENSITIVE = ("name", "email", "phone", "address", "ssn", "passport", "token", "password", "birth", "dob")


_INSIGHT_ACRONYMS = {
    "id", "gmv", "sku", "zip", "sql", "url", "api", "dax", "csv", "pdf",
    "kpi", "rfm", "sla", "pii", "iqr", "aov", "roas", "ctr", "cvr", "ltv", "cac", "yoy", "mom",
}


def _humanize_label(name: Any) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    if "__" in text:
        text = text.split("__", 1)[1]
    parts = [p for p in re.split(r"[_\-\s]+", text) if p]
    return " ".join(p.upper() if p.casefold() in _INSIGHT_ACRONYMS else p.capitalize() for p in parts)


def _humanize_phrase(name: Any) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    if "__" in text:
        text = text.split("__", 1)[1]
    parts = [p for p in re.split(r"[_\-\s]+", text) if p]
    return " ".join(p.upper() if p.casefold() in _INSIGHT_ACRONYMS else p.lower() for p in parts)


def action_chart_titles(
    diagnostics: dict[str, Any] | None = None,
    cohort_rfm: dict[str, Any] | None = None,
    metric_column: str = "",
) -> dict[str, str]:
    """Build grounded, data-backed section titles for the embedded visual analytics.

    report_builder.py renders one Heading per chart. Rather than repeating the
    same generic caption, this derives the title from the actual diagnostics
    (top segment share, trend direction) so every heading is traceable to a
    computed number.

    Returns a dict with the keys report_builder consumes:
    ``dimensions`` (per-dimension titles), ``trend``, ``concentration``,
    ``retention``. Missing inputs degrade gracefully to ``{}``.
    """
    diag = diagnostics or {}
    cohort = cohort_rfm or {}
    metric = str(metric_column or "").strip()

    titles: dict[str, str] = {}

    m_title = _humanize_label(metric) if metric else "Primary metric"
    m_phrase = _humanize_phrase(metric) if metric else "the primary metric"
    # --- trend: direction + magnitude of the latest period-over-period move
    trend = diag.get("trend") or {}
    if isinstance(trend, dict):
        direction = str(trend.get("direction") or "").strip().lower()
        magnitude = trend.get("magnitude_pct")
        if direction in {"up", "down", "flat"} and magnitude is not None:
            sign = "+" if direction == "up" else ("-" if direction == "down" else "")
            titles["trend"] = (
                f"{m_title} trend {direction}s {sign}{abs(float(magnitude)):.2f}% "
                f"period-over-period on {m_phrase}."
            )

    # --- concentration: share held by the leading dimension
    concentration = diag.get("concentration")
    if isinstance(concentration, dict):
        top_share = concentration.get("top_share")
        if top_share is not None:
            titles["concentration"] = (
                f"Concentration check: the leading segment captures "
                f"{float(top_share) * 100:.1f}% of {m_phrase}."
            )

    # --- per-dimension titles, keyed by the actual dimension name
    dimensions = diag.get("dimensions")
    if isinstance(dimensions, dict):
        per_dim: dict[str, str] = {}
        for name, payload in dimensions.items():
            if not isinstance(payload, dict):
                continue
            share = payload.get("share")
            if share is not None:
                per_dim[str(name)] = (
                    f"{_humanize_label(name)} has a leading-segment share of "
                    f"{float(share) * 100:.1f}% of {m_phrase}."
                )
        if per_dim:
            titles["dimensions"] = per_dim

    # --- retention / cohort: repeat-purchase health
    retention = cohort.get("retention")
    if isinstance(retention, dict):
        rate = retention.get("repeat_rate")
        if rate is not None:
            titles["retention"] = (
                f"Customer retention: {float(rate) * 100:.1f}% repeat purchase rate "
                f"across the cohort."
            )

    return titles


def strategic_memo_fields(insight: dict[str, Any]) -> list[tuple[str, str]]:
    """
    Extract standardized fields from a strategic insight for memo/report rendering.

    Returns ordered (label, value) pairs for consistent display across PDF, DOCX,
    HTML dashboard, Excel workbook, and PPTX deck.
    """
    fields = []
    mapping = [
        ("Executive Headline", "executive_headline"),
        ("Observation", "observation"),
        ("Financial Impact", "financial_impact"),
        ("Actionable Recommendation", "actionable_recommendation"),
        ("Statistical Proof", "statistical_proof"),
    ]
    for label, key in mapping:
        value = insight.get(key)
        if value:
            fields.append((label, str(value)))
    caveats = insight.get("data_caveats")
    if caveats:
        fields.append(("Data Caveats", "; ".join(caveats) if isinstance(caveats, list) else str(caveats)))
    return fields


def _round_val(value: Any, decimals: int = 2) -> float | None:
    try:
        number = float(value)
        return round(number, decimals) if np.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def calculate_statistical_proofs(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute mathematical statistical significance and confidence intervals using scipy.stats."""
    proofs = {}

    # 1. Delivery delay vs Review Score correlation & p-value
    delay_cols = [c for c in frame.columns if "delay" in str(c).lower()]
    review_cols = [c for c in frame.columns if "review" in str(c).lower() or "rating" in str(c).lower()]

    if delay_cols and review_cols:
        d_val = pd.to_numeric(frame[delay_cols[0]], errors="coerce")
        r_val = pd.to_numeric(frame[review_cols[0]], errors="coerce")
        valid = d_val.notna() & r_val.notna()
        if valid.sum() >= 10:
            spearman_rho, spearman_p = stats.spearmanr(d_val[valid], r_val[valid])
            pearson_r, pearson_p = stats.pearsonr(d_val[valid], r_val[valid])

            # 95% Confidence Interval for Pearson R via Fisher z-transformation
            z_r = np.arctanh(pearson_r)
            se_z = 1.0 / np.sqrt(valid.sum() - 3)
            z_crit = stats.norm.ppf(0.975)
            ci_low = np.tanh(z_r - z_crit * se_z)
            ci_high = np.tanh(z_r + z_crit * se_z)

            proofs["delivery_review_impact"] = {
                "n": int(valid.sum()),
                "pearson_r": _round_val(pearson_r, 4),
                "pearson_p_value": float(pearson_p),
                "spearman_rho": _round_val(spearman_rho, 4),
                "spearman_p_value": float(spearman_p),
                "ci_95_pearson": [_round_val(ci_low, 4), _round_val(ci_high, 4)],
                "formatted_proof": f"Spearman ρ={spearman_rho:.3f} (p={spearman_p:.4e}), Pearson r={pearson_r:.3f} (95% CI: [{ci_low:.3f}, {ci_high:.3f}])"
            }

    # 2. On-Time vs Late Delivery Review Score T-Test
    if delay_cols and review_cols:
        d_val = pd.to_numeric(frame[delay_cols[0]], errors="coerce")
        r_val = pd.to_numeric(frame[review_cols[0]], errors="coerce")
        valid = d_val.notna() & r_val.notna()
        if valid.sum() >= 10:
            late_reviews = r_val[valid & (d_val > 0)]
            ontime_reviews = r_val[valid & (d_val <= 0)]
            if len(late_reviews) >= 5 and len(ontime_reviews) >= 5:
                t_stat, p_val = stats.ttest_ind(ontime_reviews, late_reviews, equal_var=False)
                mean_ontime = ontime_reviews.mean()
                mean_late = late_reviews.mean()
                diff = mean_ontime - mean_late

                # Standard error of Welch's t-test
                se_diff = np.sqrt(ontime_reviews.var() / len(ontime_reviews) + late_reviews.var() / len(late_reviews))
                ci_low = diff - 1.96 * se_diff
                ci_high = diff + 1.96 * se_diff

                proofs["welch_ttest_delivery"] = {
                    "mean_ontime": _round_val(mean_ontime, 2),
                    "mean_late": _round_val(mean_late, 2),
                    "mean_difference": _round_val(diff, 2),
                    "t_statistic": _round_val(t_stat, 4),
                    "p_value": float(p_val),
                    "ci_95_difference": [_round_val(ci_low, 2), _round_val(ci_high, 2)],
                    "formatted_proof": f"Welch's t={t_stat:.2f}, p={p_val:.4e}, Mean Gap={diff:.2f} (95% CI: [{ci_low:.2f}, {ci_high:.2f}])"
                }

    return proofs


def _impact_scenarios(facts: dict[str, Any]) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    cohort = facts.get("cohort_rfm") or {}
    rfm = cohort.get("rfm") or {}
    rfm_summary = rfm.get("summary") or {}
    segments = rfm.get("segments") or []
    at_risk = next((segment for segment in segments if segment.get("segment") in ("At Risk", "At-Risk")), None)

    if at_risk:
        base = _round_val(at_risk.get("monetary_total"))
        cust_cnt = int(at_risk.get("customer_count", 0))
        if base is not None and base > 0 and cust_cnt > 0:
            scenarios.append({
                "scenario_id": "at_risk_recovery_1pct",
                "opportunity": "at_risk_recovery",
                "base_amount": base,
                "rate_pct": 1.0,
                "estimated_amount": round(base * 0.01, 2),
                "segment": "At Risk",
                "customer_count": cust_cnt,
                "revenue_share_pct": _round_val(at_risk.get("revenue_share_pct")),
                "average_order_value": _round_val(at_risk.get("average_order_value")),
                "average_recency_days": _round_val(at_risk.get("average_recency_days")),
                "average_frequency_orders": _round_val(at_risk.get("average_frequency_orders")),
            })

    retention = cohort.get("retention") or {}
    benchmarks = retention.get("benchmarks") or {}
    month_1 = benchmarks.get("month_1") or {}
    eligible_customers = int(month_1.get("eligible_customers") or 0)
    overall_aov = _round_val(rfm_summary.get("average_order_value"))
    if eligible_customers > 0 and overall_aov is not None and overall_aov > 0:
        scenarios.append({
            "scenario_id": "month_1_retention_plus_1pp",
            "opportunity": "retention_lift",
            "baseline_month_1_retention_pct": _round_val(month_1.get("retention_pct")),
            "month_1_active_customers": int(month_1.get("active_customers") or 0),
            "month_1_eligible_customers": eligible_customers,
            "rate_pct": 1.0,
            "average_order_value": overall_aov,
            "estimated_incremental_customers": round(eligible_customers * 0.01, 2),
            "estimated_amount": round(eligible_customers * 0.01 * overall_aov, 2),
        })

    return scenarios[:5]


def _get_currency_symbol(semantic_profile: dict[str, Any] | None) -> str:
    """Extract currency symbol from semantic profile metrics."""
    import os
    from .currency import CODE_SYMBOLS, KNOWN_CODES

    configured_code = os.environ.get("DATAPILOT_CURRENCY", "").strip().upper()
    if configured_code in KNOWN_CODES:
        return CODE_SYMBOLS.get(configured_code, configured_code)
    metrics = (semantic_profile or {}).get("metrics", [])
    for metric in metrics:
        if isinstance(metric, dict):
            unit = metric.get("unit") or ""  # unit is None for unitless metrics (e.g. churn flags, scores)
            currency_code = ""
            if isinstance(unit, str) and unit.startswith("currency:"):
                currency_code = currency_code or unit.split(":", 1)[1].strip().upper()
            if currency_code in KNOWN_CODES:
                return CODE_SYMBOLS.get(currency_code, currency_code)
    return ""


def _build_deterministic_insights(facts: dict[str, Any], proofs: dict[str, Any]) -> list[dict[str, Any]]:
    cohort = facts.get("cohort_rfm") or {}
    rfm = cohort.get("rfm") or {}
    segments = rfm.get("segments") or []
    scenarios = {item["scenario_id"]: item for item in facts.get("strategic_impact_scenarios", [])}
    semantic_profile = facts.get("semantic_profile") or {}
    results: list[dict[str, Any]] = []

    currency_sym = _get_currency_symbol(semantic_profile)

    at_risk = next((s for s in segments if s.get("segment") in ("At Risk", "At-Risk")), None)
    at_risk_scenario = scenarios.get("at_risk_recovery_1pct")

    identified_accounts = sum(
        int(segment.get("customer_count", segment.get("customers", 0)) or 0)
        for segment in segments if isinstance(segment, dict)
    )

    if at_risk and at_risk_scenario:
        recency = _round_val(at_risk.get("average_recency_days"))
        freq = _round_val(at_risk.get("average_frequency_orders"))
        cust_cnt = int(at_risk.get("customer_count", 0))
        monetary = at_risk.get("monetary_total", 0)
        est_amount = at_risk_scenario.get("estimated_amount", 0)
        base_amount = at_risk_scenario.get("base_amount", 0)
        results.append({
            "executive_headline": f"At-Risk customer segment accounts for {at_risk['revenue_share_pct']:.2f}% of total monetary value across {cust_cnt:,} accounts.",
            "observation": f"The segment contains {cust_cnt:,} identified accounts with {currency_sym} {monetary:,.2f} in observed historical value; average recency is {recency:,.1f} days and frequency is {freq:,.1f} orders.",
            "financial_impact": f"At-risk revenue exposure: {currency_sym} {base_amount:,.2f}. Illustrative 1% reactivation upside: {currency_sym} {est_amount:,.2f}; this is a scenario, not a realized loss.",
            "actionable_recommendation": "Deploy targeted re-engagement offers exclusively to high-monetary At-Risk accounts with randomized holdout groups.",
            "statistical_proof": f"RFM quantile segmentation across {identified_accounts:,} identified accounts.",
            "data_caveats": [f"At-risk segment size: {cust_cnt:,} accounts. The 1% reactivation rate is an illustrative sensitivity assumption."],
        })

    return results[:5]


def _diagnostic_driver_insights(diagnostics: dict[str, Any], metric: str) -> list[dict[str, Any]]:
    """Turn measured trend and Pareto contributors into grounded segment findings."""
    if diagnostics.get("metric_block") or not metric:
        return []
    results: list[dict[str, Any]] = []
    for item in diagnostics.get("pareto_concentration", []) or []:
        if not isinstance(item, dict):
            continue
        leaders = item.get("top_contributors") or []
        if not leaders:
            continue
        top = leaders[0]
        group = str(top.get("group", "leading segment"))
        share = top.get("share_of_positive_target_pct")
        if share is None:
            continue
        dimension = str(item.get("dimension", "dimension"))
        if re.search(r"(?:^|_|\b)(?:rating|review_?score|stars?|nps|sentiment|grade)(?:\b|_|$)", dimension, re.I):
            continue
        m_phrase = _humanize_phrase(metric) or "target metric"
        d_phrase = _humanize_phrase(dimension) or "dimension"
        coverage = item.get("positive_target_coverage_pct")
        findings = [f"{group} contributes {float(share):.2f}% of positive {m_phrase} within {d_phrase}."]
        if coverage is not None and item.get("groups_for_80_pct") is not None:
            findings.append(f"{int(item['groups_for_80_pct']):,} of {int(item.get('group_count', 0)):,} groups cover {float(coverage):.2f}% of positive {m_phrase}.")
        results.append({
            "executive_headline": findings[0],
            "observation": "; ".join(findings),
            "financial_impact": "This is a measured contribution share; no incremental impact has been assumed.",
            "actionable_recommendation": f"Review the leading {d_phrase} group and compare its volume, pricing, and eligibility mix with the remaining groups.",
            "statistical_proof": f"Deterministic Pareto totals from {m_phrase} by {d_phrase}.",
            "data_caveats": ["Contributions are calculated over eligible rows and are not causal effects."],
        })
        if len(results) >= 3:
            break
    trend = diagnostics.get("trend") or {}
    if trend.get("direction") and trend.get("magnitude_pct") is not None:
        results.append({
            "executive_headline": f"{metric} moved {trend['direction']} {abs(float(trend['magnitude_pct'])):.2f}% in the latest observed period.",
            "observation": f"Latest value: {trend.get('recent_value')}; previous value: {trend.get('previous_value')}; {int(trend.get('periods_observed', 0)):,} periods observed.",
            "financial_impact": "Observed period change; the analysis does not attribute causation.",
            "actionable_recommendation": "Inspect contributing segments and validate the movement against source-system events.",
            "statistical_proof": "Deterministic time-series comparison of the two latest observed periods.",
            "data_caveats": ["The most recent periods may be incomplete; check the time-series completeness notes."],
        })
    return results[:4]


def build_insights(
    frame: pd.DataFrame,
    quality: dict[str, Any],
    settings: Settings,
    diagnostics: dict[str, Any] | None = None,
    cohort_rfm: dict[str, Any] | None = None,
    business_context: str = "",
    semantic_profile: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
    use_ai: bool = True,
) -> dict[str, Any]:
    proofs = calculate_statistical_proofs(frame)
    semantic_profile = semantic_profile or {}
    diagnostics = diagnostics or {}
    verification = metric_verification or diagnostics.get("metric_verification") or {}
    if isinstance(verification, dict) and "verification" in verification and "reportable" not in verification:
        verification = verification.get("verification") or {}
    primary_metric = semantic_profile.get("primary_metric")
    metric_blocked = verification.get("reportable") is False or bool(diagnostics.get("metric_block"))
    if metric_blocked:
        primary_metric = None
    facts: dict[str, Any] = {
        "run_quality": {
            "rows": int(quality.get("rows", len(frame))),
            "columns": int(quality.get("columns", frame.shape[1])),
            "missing_pct": _round_val(quality.get("missing_pct")),
        },
        "diagnostics": diagnostics,
        "cohort_rfm": cohort_rfm or {},
        "statistical_proofs": proofs,
        "semantic_profile": semantic_profile,
        "metric_verification": verification,
    }
    facts["strategic_impact_scenarios"] = _impact_scenarios(facts)
    fallback_insights = _build_deterministic_insights(facts, proofs)

    if metric_blocked:
        # Do not ask a narrative model to reinterpret a hard-blocked metric.
        summary_provider, summary_status = "rules", "metric_blocked"
        structured = []
    elif not use_ai:
        # Honor the pipeline's explicit AI opt-out for every narrative stage.
        # Deterministic findings remain available without opening provider connections.
        summary_provider, summary_status = "rules", "disabled"
        structured = fallback_insights
    else:
        result = summarize_facts(facts, settings, fallback_insights, business_context)
        structured = list(result.structured_insights)
        summary_provider, summary_status = result.provider, result.status
        # Preserve the deterministic interpretation of a modeled sensitivity scenario
        # even when an LLM paraphrases the surrounding narrative.
        verified_risk = next((item for item in fallback_insights if "RFM quantile segmentation" in item.get("statistical_proof", "")), None)
        if verified_risk:
            for item in structured:
                if "at-risk" in str(item.get("executive_headline", "")).casefold():
                    item["financial_impact"] = verified_risk["financial_impact"]
                    item["statistical_proof"] = verified_risk["statistical_proof"]
    target = (diagnostics.get("target_metric") or {}).get("column") or primary_metric
    structured.extend(_diagnostic_driver_insights(diagnostics, str(target or "")))
    if metric_blocked:
        reasons = [item.get("message", "Metric verification failed.") for item in verification.get("findings", [])
                   if isinstance(item, dict) and item.get("kind") == "hard_block"]
        if diagnostics.get("metric_block", {}).get("reason"):
            reasons.insert(0, diagnostics["metric_block"]["reason"])
        structured.append({
            "executive_headline": "Metric-dependent findings were withheld by verification.",
            "observation": "; ".join(reasons) or "The selected primary metric is hard-blocked.",
            "financial_impact": "No metric-dependent impact was calculated.",
            "actionable_recommendation": "Resolve the listed verification finding before relying on this metric.",
            "statistical_proof": "Phase 1/2 metric verification audit.",
            "data_caveats": reasons,
        })

    # Build chart_titles for downstream consumers
    chart_titles: dict[str, Any] = {}
    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    chart_metric = target if target in numeric_cols and not metric_blocked else None
    if chart_metric:
        chart_titles["target_metric"] = chart_metric
        chart_titles["distribution"] = f"Review {_humanize_phrase(chart_metric)} dispersion."
    elif metric_blocked:
        chart_titles["metric_block"] = "; ".join(
            item.get("message", "Metric verification failed.") for item in verification.get("findings", [])
            if isinstance(item, dict) and item.get("kind") == "hard_block"
        ) or "The primary metric was blocked by verification."
    text_cols = [c for c in frame.columns if frame[c].dtype == "object" or str(frame[c].dtype).startswith("string")]
    dim_titles = {}
    for col in text_cols[:3]:
        nunique = frame[col].nunique(dropna=True)
        if 1 < nunique <= max(20, int(len(frame) * 0.05)):
            top = str(frame[col].value_counts(dropna=True).index[0]) if not frame[col].value_counts(dropna=True).empty else ""
            share = float(frame[col].value_counts(dropna=True).iloc[0] / len(frame) * 100) if len(frame) > 0 else 0.0
            dim_titles[col] = f"Review {_humanize_phrase(col)} mix: {top} accounts for {share:.2f}% of rows."
    if dim_titles:
        chart_titles["dimensions"] = dim_titles

    return {
        "findings": [item["executive_headline"] for item in structured],
        "executive_summary": structured[0]["executive_headline"] if structured else "No strategic insights generated.",
        "strategic_insights": structured,
        "summary_provider": summary_provider,
        "summary_status": summary_status,
        "statistical_proofs": proofs,
        "diagnostics": diagnostics,
        "cohort_rfm": cohort_rfm,
        "chart_titles": chart_titles,
    }
