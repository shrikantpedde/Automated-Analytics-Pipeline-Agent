from __future__ import annotations

import html
import logging
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .context import PackageContext
from .engine import entity_label, fmt_num, fmt_p, label
from .presentation_format import source_currency_text
from ..report_styling import build_executive_presentation, clean_display, protect_headings, register_pdf_unicode_fonts

log = logging.getLogger(__name__)
_RAW_HASH_PROSE_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")


def _clean_prose(text: Any) -> str:
    return _RAW_HASH_PROSE_RE.sub("[redacted-id]", str(text or "")).strip()


def _bluf_structure_sections(ctx: PackageContext) -> dict[str, list[str]]:
    """Separate Observed Facts, Hypotheses / Possible Drivers, Data Gaps, and Assumptions."""
    a = ctx.analysis
    ts = getattr(a, "timeseries", None) or {}
    from .metrics_registry import metrics_registry_for
    reg = metrics_registry_for(ctx)
    reg_periods = reg.get("periods") or {}

    observed: list[str] = []
    vb = ts.get("variance_bridge")
    if isinstance(vb, dict):
        delta_v = float(vb.get("total_delta") or 0.0)
        if abs(delta_v) <= 1e-9:
            observed.append(
                f"Observed Variance Bridge ({vb.get('prior_period')} -> {vb.get('latest_period')}): "
                f"flat at {fmt_num(vb.get('latest_value'))} (net change 0; steady volume "
                f"{int(vb.get('latest_records') or 0):,} rows and unchanged rate/mix)."
            )
        else:
            observed.append(
                f"Observed Variance Bridge ({vb.get('prior_period')} -> {vb.get('latest_period')}): "
                f"net change {fmt_num(delta_v)} decomposed deterministically into "
                f"Volume Effect = {fmt_num(vb.get('volume_effect'))} "
                f"({vb.get('prior_records'):,} -> {vb.get('latest_records'):,} records) and "
                f"Price/Rate/Mix Effect = {fmt_num(vb.get('rate_mix_effect'))}."
            )
    if reg_periods.get("fiscal_calendar") and int(reg_periods.get("fiscal_year_start_month") or 1) != 1:
        fy_bits = [f"{item.get('fiscal_year')}: {fmt_num(item.get('value'))} ({int(item.get('records') or 0):,} rows)" for item in (reg_periods.get("fiscal_summary") or [])[:4]]
        observed.append(
            f"Observed Fiscal Period Performance ({reg_periods['fiscal_calendar']}): "
            + ("; ".join(fy_bits) if fy_bits else str(reg_periods.get("ytd_lfl_definition") or "FY aligned."))
        )
    for ins in (getattr(a, "insights", None) or [])[:3]:
        if ins.get("category") != "Data caveat" and ins.get("finding"):
            observed.append(_clean_prose(ins["finding"]))

    hypotheses: list[str] = []
    drv_block = getattr(a, "target_drivers", None) or getattr(a, "feature_importance", None) or {}
    if isinstance(drv_block, dict) and drv_block.get("available") and not drv_block.get("suppressed"):
        feats = [f"{f_.get('feature')} ({float(f_.get('importance') or 0):.3f})" for f_ in (drv_block.get("features") or [])[:4]]
        if feats:
            hypotheses.append(
                f"Hypothesis / Predictive Association (non-causal until A/B tested; subject to confounding and sample mix): "
                f"top model predictors for {label(str(drv_block.get('metric') or a.fields.metric or 'target'))} are {', '.join(feats)}."
            )
    corr_pairs = (getattr(a, "corr", None) or {}).get("pairs") or []
    for p in corr_pairs[:2]:
        if isinstance(p, dict) and p.get("eligible_for_test"):
            hypotheses.append(
                f"Hypothesis / Observational Correlation (n={int(p.get('n') or len(ctx.frame)):,}, confounding not controlled): "
                f"{label(str(p.get('x')))} vs {label(str(p.get('y')))} shows r={float(p.get('pearson') or 0):+.2f} — requires segment holdout validation before causal attribution."
            )
    for ins in (ctx.strategic_insights or [])[:2]:
        obs_txt = ins.get("observation") or ins.get("executive_headline")
        if obs_txt:
            hypotheses.append(f"Hypothesis / Operational Lever: {_clean_prose(obs_txt)} (validate confounding factors with segment owners).")
    if not hypotheses:
        hypotheses.append(
            "Hypothesis / Driver Status: No cross-sectional driver or correlation tests qualified in current run (single-segment or uniform baseline)."
        )

    data_gaps: list[str] = []
    traps = (ctx.audit or {}).get("enterprise_traps") or {}
    if traps.get("ambiguous_dates"):
        data_gaps.append("Data Gap [AMBIGUOUS_DATE_FORMAT]: Ambiguous DD/MM vs MM/DD dates detected without values > 12; supply DMY/MDY override to confirm.")
    if traps.get("uncached_excel_formulas"):
        data_gaps.append("Data Gap [UNCACHED_EXCEL_FORMULAS]: Workbook contains formula cells with None cached values (not coerced to zero); recalculate in Excel.")
    if traps.get("unmapped_cryptic_columns"):
        data_gaps.append("Data Gap [UNMAPPED_CRYPTIC_SCHEMA]: Unmapped cryptic columns classified conservatively as unclassified_numeric / Requires Data Dictionary.")
    for item in (ctx.audit_lines() or [])[:3]:
        if any(tok in item.casefold() for tok in ("excluded", "missing", "quarantined", "scd type 2")):
            data_gaps.append(_clean_prose(item))
    if not data_gaps:
        data_gaps.append("No critical unresolved structural traps detected; monitor ongoing completeness at source refresh.")

    from ..business_definitions import assumptions_and_definitions_lines
    assumptions_defs = assumptions_and_definitions_lines((ctx.audit or {}).get("business_definitions"))
    return {
        "observed_facts": observed[:5],
        "hypotheses_and_drivers": hypotheses[:4],
        "data_gaps": list(dict.fromkeys(data_gaps))[:5],
        "assumptions_and_definitions": assumptions_defs,
    }


def _unique_insights(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate insights by normalized finding text."""
    seen = set()
    unique = []
    for row in rows:
        finding = str(row.get("finding", "")).strip().casefold()
        # Normalize: remove trailing punctuation and extra whitespace
        normalized = re.sub(r"[.!?]+$", "", finding)
        if normalized not in seen:
            seen.add(normalized)
            unique.append(row)
    return unique


def _headline(ctx: PackageContext) -> str:
    """Generate dynamic executive narrative based on computed KPIs and insights."""
    a = ctx.analysis
    f = a.fields
    from .metrics_registry import metrics_registry_for
    metrics_registry = metrics_registry_for(ctx)
    canonical_revenue = metrics_registry.get("canonical_revenue") or {}

    # Get authoritative totals from the full-table reconciliation context when available
    dataset_recon = (ctx.audit or {}).get("dataset_reconciliation") or {}
    metric_totals = dataset_recon.get("metric_totals") or {}
    row_counts = dataset_recon.get("row_counts") or {}
    entity_coverage = dataset_recon.get("entity_coverage") or {}

    primary_revenue = canonical_revenue.get("value", metric_totals.get("primary_revenue_value"))
    full_revenue = primary_revenue if primary_revenue is not None else metric_totals.get("all_eligible_revenue")
    primary_label = str(canonical_revenue.get("label") or metric_totals.get("primary_revenue_label") or (f"Primary Metric: {f.metric}" if f.metric else "Primary Metric"))
    canonical_orders = metrics_registry.get("canonical_orders") or {}
    canonical_customers = metrics_registry.get("canonical_customers") or {}
    full_orders = canonical_orders.get("value", entity_coverage.get("eligible_orders"))
    full_customers = canonical_customers.get("value", entity_coverage.get("distinct_identified_entities"))
    full_rows = canonical_orders.get("value", row_counts.get("eligible_rows", ctx.source_row_count))

    # Fallback to in-memory KPIs if full-table audit is missing
    if full_revenue is None:
        for k in a.kpis:
            if k.get("key") in ("metric_total", "total_gmv", "Total Revenue"):
                full_revenue = k.get("value")
                break
    if full_orders is None:
        for k in a.kpis:
            if k.get("key") in ("orders", "total_orders", "Total Orders"):
                full_orders = k.get("value")
                break
    if full_customers is None:
        full_customers = a.customers.get("total_unique") if isinstance(a.customers, dict) else None

    from ..currency import money_text
    from ..semantic_profile import is_cryptic_column_name
    metric_col = getattr(f, "metric", None)
    effective_metric_col = metric_col or canonical_revenue.get("source_column") or (
        canonical_revenue.get("label")
        if canonical_revenue.get("label") not in {None, "", "Primary Metric", "primary metric"}
        else None
    )
    order_col = getattr(f, "order", None)
    entity_col = getattr(f, "entity", None)
    metric_name_lower = str(effective_metric_col or "").lower()
    sem_cols: dict[str, dict[str, Any]] = {}
    for c in ((ctx.audit or {}).get("semantic_profile") or {}).get("columns", []):
        if isinstance(c, dict) and c.get("name"):
            cname = str(c["name"])
            sem_cols[cname] = c
            sem_cols.setdefault(cname.casefold(), c)
    _metric_sem = (
        sem_cols.get(str(effective_metric_col))
        or (sem_cols.get(str(effective_metric_col).casefold()) if effective_metric_col else None)
        or {}
    )
    _dict_label = _metric_sem.get("dictionary_label") or _metric_sem.get("display_label")
    _has_dict_label = bool(_dict_label)
    is_cryptic_metric = bool(
        effective_metric_col
        and not _has_dict_label
        and (_metric_sem.get("requires_data_dictionary") or is_cryptic_column_name(str(effective_metric_col)))
    )
    is_commerce_metric = bool(
        effective_metric_col and not is_cryptic_metric
        and any(tok in metric_name_lower for tok in ("revenue", "sales", "gmv", "turnover"))
    )
    if _has_dict_label:
        metric_phrase = str(_dict_label)
    elif is_cryptic_metric:
        metric_phrase = f"unclassified numeric measure ({effective_metric_col}; Requires Data Dictionary)"
    elif not effective_metric_col:
        metric_phrase = "records"
    elif canonical_revenue.get("value") is not None:
        raw_lbl = str(canonical_revenue.get("label") or (label(effective_metric_col) if effective_metric_col else "Primary Metric"))
        metric_phrase = label(effective_metric_col) if (raw_lbl in {"Primary Metric", "primary metric"} and effective_metric_col) else raw_lbl
    elif is_commerce_metric:
        metric_phrase = "revenue"
    else:
        metric_phrase = label(effective_metric_col).lower()
    order_phrase = str(canonical_orders.get("label") or (entity_label(order_col) if order_col else "records")).lower()
    entity_phrase = "customers" if "customer" in str(canonical_customers.get("source_column") or "").casefold() else (
        entity_label(entity_col).lower() if entity_col else "entities"
    )
    parts = []
    is_mixed_unconverted = bool(metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"))
    if is_mixed_unconverted:
        part_summaries = [
            f"{str(p.get('currency_code') or 'UNSPECIFIED')} {float(p.get('eligible_total') or 0.0):,.2f}"
            for p in (metrics_registry.get("currency_partitions") or [])
            if isinstance(p, dict) and p.get("eligible_total") is not None
        ]
        parts.append(
            f"Currency-partitioned {metric_phrase} ({'; '.join(part_summaries) or 'unconverted multi-currency'}; never summed cross-currency)"
        )
    elif full_revenue is not None:
        val = full_revenue
        if isinstance(val, (int, float)):
            # "net" is only truthful when returns are netted; otherwise say exactly what the figure is.
            shown = money_text(float(val), ctx.currency)
            if metric_totals.get("returns_netted") and metric_totals.get("gross_sales_value") is not None:
                parts.append(f"{shown} {metric_phrase} (gross merchandise sales {money_text(float(metric_totals['gross_sales_value']), ctx.currency)} "
                             f"less matched returns {money_text(float(metric_totals.get('matched_returns_value') or 0), ctx.currency)} "
                             f"and unmatched credits {money_text(float(metric_totals.get('unmatched_returns_value') or 0), ctx.currency)})")
            elif metric_totals.get("returns_note"):
                parts.append(f"{shown} {metric_phrase} (eligible rows; returns and cancellations excluded, not netted)")
            else:
                parts.append(f"{shown} {metric_phrase}")
        else:
            parts.append(f"{val} {metric_phrase}")

    if full_orders is not None:
        parts.append(f"across {int(full_orders):,} {order_phrase}")

    if full_customers is not None and int(full_customers) > 0:
        parts.append(f"from {int(full_customers):,} unique {entity_phrase}")

    # Data Quality Context
    dq = ctx.overall_dq
    dq_score = dq.get("after", 0.0)
    # Never call a score "excellent": the score is completeness-weighted and does not
    # capture business-rule exclusions or missing identifiers (see the Issues Register).
    dq_text = f"a data-quality score of {dq_score:.1f}/100 (see Issues Register for open items)"

    # Coverage Context
    if a.sampled:
        coverage = f"analyzed via a deterministic sample of {a.n_rows:,} rows from {full_rows:,} eligible records"
    else:
        coverage = f"analyzed over {full_rows:,} eligible records"

    headline = ", ".join(parts) if parts else "Dataset analysis complete"
    result = f"{headline} with {dq_text}, {coverage}."
    timeseries = getattr(a, "timeseries", None) or {}
    series = timeseries.get("series")
    if timeseries.get("available") and series is not None and not series.empty:
        if "partial" in series and bool(series["partial"].iloc[-1]):
            result += f" The incomplete trailing period ({series.index[-1]}) is excluded from the main trend."
    return result


def _impact_field_label(ctx: PackageContext) -> str:
    """Use domain-appropriate impact label instead of forcing Financial Impact on clinical/survey data."""
    domain_text = str(getattr(ctx, "domain", "") or "").casefold()
    metric_text = str(getattr(getattr(ctx.analysis, "fields", None), "metric", "") or "").casefold()
    finance_tokens = ("revenue", "sales", "gmv", "mrr", "arr", "profit", "margin", "cost", "price", "salary", "income", "spend", "budget", "payment", "amount", "fee")
    if ctx.currency or any(tok in domain_text or tok in metric_text for tok in finance_tokens) or domain_text in {"ecommerce", "retail", "commerce", "marketplace", "saas", "finance", "supply_chain"}:
        return "Financial Impact"
    return "Operational Impact"


def _executive_decisions(ctx: PackageContext) -> list[dict[str, Any]]:
    """Top-3 Executive Decisions (always three ranked, de-duplicated decisions)."""
    from .decisions import build_executive_decisions
    return build_executive_decisions(ctx, 3)


def _causal_guardrails() -> list[str]:
    """
    Return standard causal guardrails language for correlational findings.
    """
    return [
        "All relationships reported are associative, not causal. Observational data cannot establish causality without controlled experimentation.",
        "Confounding variables (seasonality, operational shifts, mix changes, segment shifts) may influence observed patterns.",
        "Recommended experiment design: A/B test with randomized holdout groups (minimum 10% holdout, 95% power, 4-week minimum run).",
        "Pre-register primary metric, segment definitions, and stopping rules before launch to avoid p-hacking.",
        "Monitor guardrail metrics (secondary quality, volume, and cost metrics) alongside primary KPI to detect adverse effects early.",
    ]


def _cohort_section_lines(ctx: PackageContext) -> list[str]:
    cohort = ctx.cohort_rfm if isinstance(ctx.cohort_rfm, dict) else {}
    rfm = cohort.get("rfm") if isinstance(cohort.get("rfm"), dict) else {}
    summary = rfm.get("summary") if isinstance(rfm.get("summary"), dict) else {}
    segments = rfm.get("segments") if isinstance(rfm.get("segments"), list) else []
    if not segments and not summary:
        return []
    lines = ["Cohort and RFM analysis"]
    for label_, key in (
        ("Identified entities", "customer_count"),
        ("Observed transactions", "order_count"),
        ("Verified metric total", "monetary_total"),
        ("Average transaction value", "average_order_value"),
    ):
        value = summary.get(key)
        if value is not None:
            lines.append(f"{label_}: {fmt_num(value)}.")
    for item in segments[:8]:
        if not isinstance(item, dict):
            continue
        parts = [f"{item.get('segment', 'Segment')}: {int(item.get('customer_count') or 0):,} entities"]
        if item.get("customer_share_pct") is not None:
            parts.append(f"{float(item['customer_share_pct']):.1f}% of entities")
        if item.get("revenue_share_pct") is not None:
            parts.append(f"{float(item['revenue_share_pct']):.1f}% of verified metric")
        lines.append(" · ".join(parts) + ".")
    retention = cohort.get("retention") if isinstance(cohort.get("retention"), dict) else {}
    benchmark = (retention.get("benchmarks") or {}).get("month_1") if isinstance(retention.get("benchmarks"), dict) else None
    reg_cohort = (getattr(ctx, "metrics_registry", {}) or {}).get("cohort_retention") or {}
    if isinstance(benchmark, dict) and benchmark.get("retention_pct") is not None:
        lines.append(f"Raw Month-1 cohort retention: {float(benchmark['retention_pct']):.2f}% (opening cohort included).")
    elif reg_cohort.get("month_1_pct") is not None:
        lines.append(f"Canonical Month-1 cohort retention: {float(reg_cohort['month_1_pct']):.2f}% ({reg_cohort.get('method') or 'weighted'}).")
    adjusted = (retention.get("benchmarks") or {}).get("month_1_excluding_opening_cohort") if isinstance(retention.get("benchmarks"), dict) else None
    if isinstance(adjusted, dict) and adjusted.get("retention_pct") is not None:
        lines.append(f"Opening-cohort-adjusted Month-1 retention: {float(adjusted['retention_pct']):.1f}% (left-censored opening cohort excluded).")
    opening = retention.get("left_censored_opening_cohort")
    if opening:
        lines.append(f"The opening cohort ({opening}) is left-censored; earlier activity may predate the source window.")
    caveats = cohort.get("caveats") if isinstance(cohort.get("caveats"), list) else []
    lines.extend(f"Caveat: {str(item)}" for item in caveats[:4])
    if cohort.get("reason"):
        lines.append(f"Cohort limitation: {cohort['reason']}")
    return lines


def _pdf(path: Path, ctx: PackageContext, charts: list[str], run_dir: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from .metrics_registry import metrics_registry_for

    metrics_registry = metrics_registry_for(ctx)
    a, o = ctx.analysis, ctx.overall_dq
    navy, blue, slate = colors.HexColor("#1B365D"), colors.HexColor("#2A78D6"), colors.HexColor("#4A5568")
    ss = getSampleStyleSheet()
    bluf_sections = _bluf_structure_sections(ctx)
    sample_corpus = " ".join([
        _headline(ctx),
        *(str(k.get("name", "")) for k in a.kpis[:10]),
        *ctx.frame.columns.astype(str).tolist(),
        *bluf_sections["observed_facts"],
        *bluf_sections["assumptions_and_definitions"],
    ])
    pdf_base_font, pdf_bold_font = register_pdf_unicode_fonts(sample_corpus)

    # Page break protection via keepWithNext=True
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontName=pdf_bold_font, fontSize=20, leading=24, textColor=navy, alignment=0, spaceAfter=8, keepWithNext=True)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName=pdf_bold_font, fontSize=13, leading=16, textColor=navy, spaceBefore=14, spaceAfter=6, keepWithNext=True)
    H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName=pdf_bold_font, fontSize=10.5, leading=13, textColor=colors.HexColor("#1A202C"), spaceBefore=8, spaceAfter=4, keepWithNext=True)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontName=pdf_base_font, fontSize=9, leading=12, spaceAfter=4)
    SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=slate, leading=10)
    CELL = ParagraphStyle("CELL", parent=B, fontSize=8, leading=10, spaceAfter=0)
    CELLB = ParagraphStyle("CELLB", parent=CELL, fontName=pdf_bold_font, textColor=colors.white)

    esc = lambda t: html.escape(clean_display(source_currency_text(_clean_prose(t))))

    def table(rows: list[list[str]], widths: list[float]) -> Table:
        data = [[Paragraph(esc(c), CELLB if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), blue),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9DEE5")),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3)
        ]))
        return t

    W = A4[0] - 4 * cm
    story: list[Any] = [
        Paragraph("Executive Insight Report", H1),
        Paragraph(esc(f"Run {ctx.run_id} - generated {ctx.generated_at} - {a.n_rows:,} rows analysed"), SM),
        Spacer(1, 8),
    ]

    callout = Table([[Paragraph("<b>Executive Answer in Brief:</b> " + esc(_headline(ctx)), B)]], colWidths=[W])
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ("BOX", (0, 0), (-1, -1), 0.8, blue),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(callout)
    story.append(Spacer(1, 8))

    # BLUF Evidence Separation & Assumptions Block
    story.append(Paragraph("Analytical Evidence Summary (BLUF: Facts vs. Hypotheses vs. Data Gaps)", H2))
    for item in bluf_sections["observed_facts"]:
        story.append(Paragraph(f"<b>• Observed Fact:</b> {esc(item)}", B))
    for item in bluf_sections["hypotheses_and_drivers"]:
        story.append(Paragraph(f"<b>• {esc(item)}</b>" if item.startswith("Hypothesis") else f"<b>• Hypothesis / Driver:</b> {esc(item)}", B))
    for item in bluf_sections["data_gaps"]:
        story.append(Paragraph(f"<b>• Data Gap / Risk:</b> {esc(item)}", SM))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Assumptions & Definitions Applied", H2))
    for ad_line in bluf_sections["assumptions_and_definitions"]:
        story.append(Paragraph(f"• {esc(ad_line)}", SM))
    story.append(Spacer(1, 6))

    impact_label = _impact_field_label(ctx)
    # Grounded Strategic Insights Section with Bulleted Bold Lead-Ins
    if ctx.strategic_insights:
        story.append(Paragraph("Key Strategic Insights & Recommendations", H2))
        for insight in ctx.strategic_insights:
            headline = esc(str(insight.get("executive_headline") or "Executive Finding"))
            obs = esc(str(insight.get("observation") or insight.get("finding") or ""))
            impact = esc(str(insight.get("financial_impact") or ""))
            action = esc(str(insight.get("actionable_recommendation") or insight.get("prescriptive_action") or ""))
            proof = esc(str(insight.get("statistical_proof") or "Deterministic metric"))

            fields = [
                Paragraph(f"<b>• Headline:</b> {headline}", B),
                Paragraph(f"<b>• Observation:</b> {obs}", B),
                Paragraph(f"<b>• {impact_label}:</b> {impact}", B),
                Paragraph(f"<b>• Actionable Recommendation:</b> {action}", B),
                Paragraph(f"<b>• Statistical Proof:</b> {proof}", SM),
                Spacer(1, 6)
            ]
            story.append(KeepTogether(fields))

    # Top-3 Executive Decision Synthesizer
    decisions = _executive_decisions(ctx)
    if decisions:
        story.append(Paragraph(f"Top {len(decisions)} Executive Decision{'s' if len(decisions) != 1 else ''}", H2))
        for d in decisions:
            decision_text = esc(f"Decision #{d['rank']}: {d['decision']}")
            rationale_text = esc(f"Rationale: {d['rationale']}")
            confidence_text = esc(f"Confidence: {d['confidence']}")
            next_step_text = esc(f"Next Step: {d['next_step']}")

            fields = [
                Paragraph(f"<b>{decision_text}</b>", B),
                Paragraph(rationale_text, SM),
                Paragraph(confidence_text, SM),
                Paragraph(next_step_text, SM),
                Spacer(1, 6)
            ]
            story.append(KeepTogether(fields))

        # Causal Guardrails & Experiment Design
        story.append(Paragraph("Causal Guardrails & Experiment Design", H2))
        for guardrail in _causal_guardrails():
            story.append(Paragraph(f"• {esc(guardrail)}", SM))
        story.append(Spacer(1, 6))

    story.append(Paragraph("Core Performance Metrics", H2))

    if metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"):
        part_rows = [
            [
                str(p.get("currency_code") or "UNSPECIFIED"),
                f"{float(p.get('eligible_total') or 0.0):,.2f}",
                f"{float(p.get('raw_total') or 0.0):,.2f}",
                "Conserved" if p.get("conserves", True) else "FAIL",
            ]
            for p in (metrics_registry.get("currency_partitions") or [])
            if isinstance(p, dict) and p.get("eligible_total") is not None
        ]
        if part_rows:
            story.append(Paragraph("Mixed-Currency Partitions (No Cross-Currency Sum)", H2))
            story.append(table([["Currency", "Eligible Total", "Raw Total", "Status"], *part_rows], [W * 0.20, W * 0.30, W * 0.30, W * 0.20]))
            story.append(Spacer(1, 6))

    audit_lines = ctx.audit_lines()
    if audit_lines:
        story.append(Paragraph("Metric verification & row eligibility", H2))
        for line in audit_lines:
            story.append(Paragraph(esc(line), SM))

    def _unique_kpis(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_sig: set[tuple[str, str]] = set()
        out_kpis: list[dict[str, Any]] = []
        for item in items:
            sig = (str(item.get("name") or ""), str(item.get("display") or ""))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            out_kpis.append(item)
        return out_kpis

    krows = [["Measure", "Value", "Definition"]] + [[k["name"], k["display"], k["definition"]] for k in _unique_kpis(a.kpis)]
    if not (metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted")):
        for _sec_col in (getattr(a.fields, "secondary", None) or [])[:3]:
            if _sec_col in ctx.frame.columns:
                _s_vals = pd.to_numeric(ctx.frame[_sec_col], errors="coerce").dropna()
                if not _s_vals.empty:
                    krows.append([f"Average {label(_sec_col)}", fmt_num(float(_s_vals.mean())), f"Mean of {_sec_col} across analysed rows."])
    if o.get("after") is not None:
        krows.append(["Data Quality Score", f"{o['after']:.1f}/100 ({o['rag']})", f"Was {o['before']:.1f} prior to cleaning."])
    story.append(table(krows, [W * 0.28, W * 0.18, W * 0.54]))

    cohort_lines = _cohort_section_lines(ctx)
    if cohort_lines:
        story.append(Paragraph(cohort_lines[0], H2))
        for line in cohort_lines[1:]:
            story.append(Paragraph(esc(line), B))

    segments = getattr(a, "segments", []) or []
    for segment in segments[:2]:
        top_segments = segment["table"].head(10)
        if not top_segments.empty:
            from ..domains.legacy_olist_adapter import geo_shares_from_registry
            _geo_reg = geo_shares_from_registry(ctx.metrics_registry)
            registry_country = _geo_reg.get("dimension") == segment.get("dim")
            share_digits = 2 if registry_country else 1
            dim_title = label(segment["dim"])
            metric_col_title = label(a.fields.metric) if a.fields.metric else "Records"
            story.append(Paragraph(f"Top segments by {esc(dim_title)}", H2))
            prows = [[
                dim_title, metric_col_title,
                "Share", "Cumulative share",
            ]]
            for value, row in top_segments.iterrows():
                prows.append([
                    str(value), fmt_num(row.get("value")),
                    f"{float(row.get('share', 0) or 0) * 100:.{share_digits}f}%",
                    f"{float(row.get('cum_share', 0) or 0) * 100:.{share_digits}f}%",
                ])
            story.append(table(prows, [W * 0.43, W * 0.22, W * 0.16, W * 0.19]))
            story.append(Spacer(1, 6))

    def _filtered_ht_items() -> list[dict[str, Any]]:
        raw_ht = list((getattr(a, "hypothesis_tests", None) or {}).get("tests") or [])
        filtered: list[dict[str, Any]] = []
        for ht in raw_ht:
            es_name = str(ht.get("effect_size_name") or "").lower()
            es_val = ht.get("effect_size")
            if es_name in {"eta_squared", "epsilon_squared"} and isinstance(es_val, (int, float)) and float(es_val) < 0.01:
                continue
            filtered.append(ht)
        drv_json = Path(ctx.run_dir) / "delivery_driver_analysis.json"
        if drv_json.is_file():
            try:
                import json as _json_ht
                _ddoc = _json_ht.loads(drv_json.read_text(encoding="utf-8"))
                for dt in (_ddoc.get("statistical_tests") or []) if isinstance(_ddoc, dict) else []:
                    if not isinstance(dt, dict):
                        continue
                    driver = str(dt.get("driver") or "")
                    if "review" not in driver.casefold() and dt.get("test") not in {"welch_t_test", "mann_whitney_u"}:
                        continue
                    eta = dt.get("eta_squared")
                    if isinstance(eta, (int, float)) and float(eta) < 0.01:
                        continue
                    es_v = dt.get("cohens_d") if dt.get("cohens_d") is not None else dt.get("rank_biserial")
                    es_n = "Cohen's d" if dt.get("cohens_d") is not None else ("rank-biserial r" if dt.get("rank_biserial") is not None else "")
                    filtered.append({
                        "dimension": driver or "sla_breach",
                        "metric": str(dt.get("target") or "sla_breach"),
                        "test": str(dt.get("test") or ""),
                        "statistic": dt.get("statistic"),
                        "p_value": dt.get("p_value"),
                        "p_value_adjusted": dt.get("p_value"),
                        "effect_size": es_v,
                        "effect_size_name": es_n,
                    })
            except (OSError, ValueError, TypeError):
                pass
        return filtered

    ht_items = _filtered_ht_items()
    if ht_items:
        story.append(Paragraph("Statistical Hypothesis Tests (FDR-Adjusted, eta² >= 0.01)", H2))
        hrows = [["Dimension", "Test", "Adj p (FDR)", "Effect Size"]]
        for ht in ht_items[:10]:
            es_txt = f"{float(ht['effect_size']):.3f} ({ht.get('effect_size_name', '')})" if isinstance(ht.get("effect_size"), (int, float)) else "n/a"
            hrows.append([str(ht.get("dimension") or ""), str(ht.get("test") or ""), fmt_p(ht.get("p_value_adjusted", ht.get("p_value"))), es_txt])
        story.append(table(hrows, [W * 0.25, W * 0.30, W * 0.17, W * 0.28]))
        story.append(Spacer(1, 6))

    for drv_title, drv in (("Outcome Drivers (Feature Importance)", getattr(a, "target_drivers", None)),
                           ("Primary Metric Drivers (Feature Importance)", getattr(a, "feature_importance", None))):
        if not isinstance(drv, dict):
            continue
        val_m = drv.get("validation") or {}
        low_signal = bool(drv.get("suppressed")) or (
            str(drv.get("model_quality_tag") or "").lower() == "low_explanatory_power"
        ) or (
            val_m.get("r2") is not None and float(val_m["r2"]) < 0.15
        ) or (
            val_m.get("roc_auc") is not None and float(val_m["roc_auc"]) < 0.60
        )
        if low_signal and drv.get("reason"):
            story.append(Paragraph(f"{esc(drv_title)}: {esc(label(str(drv.get('metric') or '')))}", H2))
            story.append(Paragraph(esc(str(drv["reason"])), B))
            story.append(Spacer(1, 6))
        elif not low_signal and drv.get("available") and drv.get("features"):
            story.append(Paragraph(f"{esc(drv_title)}: {esc(label(str(drv.get('metric') or '')))}", H2))
            drows = [["Feature", "Importance", "Method"]] + [
                [str(feat.get("feature") or ""), f"{float(feat.get('importance') or 0):.4f}", str(feat.get("method") or "")]
                for feat in (drv.get("features") or [])[:6]
            ]
            story.append(table(drows, [W * 0.42, W * 0.20, W * 0.38]))
            story.append(Spacer(1, 6))

    fc_block = getattr(a, "forecast", None) or {}
    _fc_pts = fc_block.get("forecast") or []
    _fc_wide = any(
        (float(pt.get("ci_upper") or 0.0) - float(pt.get("ci_lower") or 0.0)) > max(abs(float(pt.get("value") or 0.0)), 1e-9)
        for pt in _fc_pts
        if isinstance(pt, dict)
    )
    if fc_block.get("available") and _fc_pts and not fc_block.get("suppressed") and not _fc_wide:
        story.append(Paragraph("Short-Horizon Time-Series Forecast", H2))
        frows = [["Period", "Forecast", "95% CI Lower", "95% CI Upper"]] + [
            [str(pt["period"]), fmt_num(pt["value"]), fmt_num(pt["ci_lower"]), fmt_num(pt["ci_upper"])]
            for pt in _fc_pts
        ]
        story.append(table(frows, [W * 0.25, W * 0.25, W * 0.25, W * 0.25]))
        story.append(Spacer(1, 6))

    shown = [c for c in charts if c in set(ctx.chart_files) and (run_dir / c).is_file()]
    if shown:
        story.append(Paragraph("Visual Analytics", H2))
        from PIL import Image as PILImage
        for c in shown[:4]:
            with PILImage.open(run_dir / c) as im:
                w, h = im.size
            width = min(W, 14.5 * cm)
            story.append(KeepTogether([
                Paragraph(esc(Path(c).stem.replace("_", " ").title()), H3),
                Image(str(run_dir / c), width=width, height=width * h / w),
                Spacer(1, 6)
            ]))

    story.append(Paragraph("Actionable Recommendations", H2))
    rrows = [["#", "Action (Owner / Impact / Effort / KPI)", "Impact", "Effort", "KPI to Track"]] + [
        [str(r["priority"]), _clean_prose(f"{r['title']}: {r['action']} [Owner: {r.get('owner', 'Data/Ops Owner')}]"), r["impact"], r["effort"], r["kpi_to_track"]]
        for r in ctx.recommendations[:6]
    ]
    story.append(table(rrows, [W * 0.06, W * 0.48, W * 0.14, W * 0.14, W * 0.18]))

    tech_rows = ctx.technical_lineage_rows() if hasattr(ctx, "technical_lineage_rows") else []
    if tech_rows:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Technical Lineage & Join Governance Appendix", H2))
        trows = [["Source Join Key", "Target Join Key", "Governance Action / Reason"]] + [
            [tr["source"], tr["target"], tr["reason"]]
            for tr in tech_rows[:12]
        ]
        story.append(table(trows, [W * 0.27, W * 0.27, W * 0.46]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(pdf_base_font, 7.5)
        canvas.setFillColor(slate)
        canvas.drawString(2 * cm, 1.1 * cm, f"DataPilot AI - Production Report | Run: {ctx.run_id}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Executive Insight Report",
        author="DataPilot AI",
    ).build(protect_headings(story), onFirstPage=footer, onLaterPages=footer)


def build_executive_report(run_dir: Path, ctx: PackageContext) -> list[str]:
    a = ctx.analysis
    segments = getattr(a, "segments", []) or []
    charts = list(ctx.chart_files)
    written = []

    md = run_dir / "executive_insight_report.md"
    # Build comprehensive markdown with expected sections
    _section_no = iter(range(1, 100))

    def _sec(title: str) -> str:
        return f"## {next(_section_no)}. {title}"

    _ts = getattr(a, "timeseries", None) or {}
    _period_registry = ((getattr(ctx, "metrics_registry", {}) or {}).get("periods") or {})
    _period_start = _period_registry.get("observation_start")
    _period_end = _period_registry.get("observation_end")
    _period = (
        f"{str(_period_start)[:10]} - {str(_period_end)[:10]}"
        if _period_start and _period_end
        else f"{_ts['first']:%d %b %Y} - {_ts['last']:%d %b %Y}"
        if _ts.get("available") and _ts.get("first") is not None and _ts.get("last") is not None
        else "period not determinable (no usable date column)"
    )
    _rc = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("row_counts") or {}
    _src_rows = int(_rc.get("raw_ingested_rows") or ctx.source_row_count or a.n_rows)
    bluf_md = _bluf_structure_sections(ctx)
    lines = [
        "# Executive Insight Report\n",
        _sec("Executive Summary"),
        f"{_clean_prose(_headline(ctx))}\n",
        "### Evidence Separation (Observed Fact vs. Hypothesis vs. Data Gap)",
        *[f"- **Observed Fact:** {x}" for x in bluf_md["observed_facts"]],
        *[f"- **{x}**" if x.startswith("Hypothesis") else f"- **Hypothesis / Possible Driver:** {x}" for x in bluf_md["hypotheses_and_drivers"]],
        *[f"- **Data Gap:** {x}" for x in bluf_md["data_gaps"]],
        "",
        "### Assumptions & Definitions Applied",
        *[f"- {x}" for x in bluf_md["assumptions_and_definitions"]],
        "",
        _sec("Scope, period and coverage"),
        f"Period: {_period}. Source rows ingested: {_src_rows:,}. Rows analysed: {int(a.n_rows):,}. "
        "Growth reports compare complete periods only; single-period YoY is the latest complete period versus the same period one year earlier. "
        "Row-level tie-out (duplicates, quarantines, eligible rows) is in the metric verification section below and in reconciliation_report.csv; final metric signoff is in metric_reconciliation_signoff.csv.\n",
        _sec("Core Performance Metrics"),
    ]
    audit_lines = ctx.audit_lines()
    if ctx.metrics_registry.get("mixed_currency") and not ctx.metrics_registry.get("fx_converted"):
        md_parts = [
            p for p in (ctx.metrics_registry.get("currency_partitions") or [])
            if isinstance(p, dict) and p.get("eligible_total") is not None
        ]
        if md_parts:
            lines.extend([
                "", "## Mixed-Currency Partitions (No Cross-Currency Sum)",
                "| Currency | Eligible Total | Raw Total | Status |",
                "| --- | ---: | ---: | --- |",
                *[
                    f"| {p.get('currency_code', 'UNSPECIFIED')} | {float(p['eligible_total']):,.2f} | {float(p.get('raw_total') or 0.0):,.2f} | {'Conserved' if p.get('conserves', True) else 'FAIL'} |"
                    for p in md_parts
                ],
                "",
            ])
    if audit_lines:
        lines.extend(["", "## Metric verification & row eligibility", *[f"- {line}" for line in audit_lines], ""])
    seen_kpi_sig: set[tuple[str, str]] = set()
    for kpi in a.kpis:
        sig = (str(kpi.get("name") or ""), str(kpi.get("display") or ""))
        if sig in seen_kpi_sig:
            continue
        seen_kpi_sig.add(sig)
        metric_line = f"- **{kpi['name']}**: {kpi['display']} — {kpi['definition']}"
        if not lines or lines[-1] != metric_line:
            lines.append(metric_line)
    if ctx.overall_dq.get("after") is not None:
        o = ctx.overall_dq
        lines.append(f"- **Data Quality Score**: {o['after']:.1f}/100 ({o['rag']}) — Was {o['before']:.1f} prior to cleaning.")
    lines.append("")

    cohort_lines = _cohort_section_lines(ctx)
    if cohort_lines:
        lines.extend([_sec(cohort_lines[0]), *[f"- {line}" for line in cohort_lines[1:]], ""])

    for segment in segments[:2]:
        from ..domains.legacy_olist_adapter import geo_shares_from_registry
        dim_title = label(segment["dim"])
        _geo_reg = geo_shares_from_registry(ctx.metrics_registry)
        registry_country = _geo_reg.get("dimension") == segment.get("dim")
        share_digits = 2 if registry_country else 1
        metric_col_title = label(a.fields.metric) if a.fields.metric else "Records"
        lines.extend([
            f"## Top segments by {dim_title}",
            f"| {dim_title} | {metric_col_title} | Share | Cumulative share |",
            "| --- | ---: | ---: | ---: |",
        ])
        for value, row in segment["table"].head(15).iterrows():
            lines.append(
                f"| {value} | {fmt_num(row.get('value'))} | "
                f"{float(row.get('share', 0) or 0) * 100:.{share_digits}f}% | "
                f"{float(row.get('cum_share', 0) or 0) * 100:.{share_digits}f}% |"
            )
        lines.append("")
    if _ts.get("regime_note"):
        lines.extend([
            "### Trend Regime Shift Analysis",
            str(_ts["regime_note"]),
            "",
        ])

    pay_csv_md = run_dir / "payment_method_breakdown.csv"
    if pay_csv_md.is_file():
        try:
            _pdf_pay = pd.read_csv(pay_csv_md, encoding="utf-8-sig")
            if not _pdf_pay.empty and {"payment_type", "payment_value"}.issubset(_pdf_pay.columns):
                _tot_pay_md = float(pd.to_numeric(_pdf_pay["payment_value"], errors="coerce").fillna(0.0).sum())
                lines.extend([
                    "## Payment Method Attribution (Atomic `payment_type` / `payment_value`)",
                    "| Payment Type | Eligible Orders | Total Payment Value | Payment Share |",
                    "| --- | ---: | ---: | ---: |",
                ])
                for _, _pr in _pdf_pay.iterrows():
                    _pv = float(pd.to_numeric(_pr.get("payment_value"), errors="coerce") or 0.0)
                    _po = int(pd.to_numeric(_pr.get("orders"), errors="coerce") or 0) if "orders" in _pdf_pay.columns else 0
                    _sh = (_pv / _tot_pay_md * 100) if _tot_pay_md > 0 else 0.0
                    lines.append(f"| {_pr.get('payment_type', '')} | {_po:,} | {fmt_num(_pv)} | {_sh:.1f}% |")
                lines.append("")
        except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
            pass

    impact_label = _impact_field_label(ctx)
    lines.append(_sec("What we found"))
    for insight in ctx.strategic_insights:
        lines.extend([
            f"### {insight.get('executive_headline') or 'Executive Finding'}",
            f"**Observation:** {insight.get('observation') or ''}",
            f"**{impact_label}:** {insight.get('financial_impact') or ''}",
            f"**Actionable Recommendation:** {insight.get('actionable_recommendation') or ''}",
            f"**Statistical Proof:** {insight.get('statistical_proof') or 'Deterministic metric'}",
            "",
        ])

    ht_items = []
    for ht in (getattr(a, "hypothesis_tests", None) or {}).get("tests") or []:
        es_name = str(ht.get("effect_size_name") or "").lower()
        es_val = ht.get("effect_size")
        if es_name in {"eta_squared", "epsilon_squared"} and isinstance(es_val, (int, float)) and float(es_val) < 0.01:
            continue
        ht_items.append(ht)
    drv_json_md = run_dir / "delivery_driver_analysis.json"
    if drv_json_md.is_file():
        try:
            import json as _json_md_ht
            _ddoc_md = _json_md_ht.loads(drv_json_md.read_text(encoding="utf-8"))
            for dt in (_ddoc_md.get("statistical_tests") or []) if isinstance(_ddoc_md, dict) else []:
                if not isinstance(dt, dict):
                    continue
                driver = str(dt.get("driver") or "")
                if "review" not in driver.casefold() and dt.get("test") not in {"welch_t_test", "mann_whitney_u"}:
                    continue
                eta = dt.get("eta_squared")
                if isinstance(eta, (int, float)) and float(eta) < 0.01:
                    continue
                es_v = dt.get("cohens_d") if dt.get("cohens_d") is not None else dt.get("rank_biserial")
                es_n = "Cohen's d" if dt.get("cohens_d") is not None else ("rank-biserial r" if dt.get("rank_biserial") is not None else "")
                ht_items.append({
                    "dimension": driver or "sla_breach",
                    "metric": str(dt.get("target") or "sla_breach"),
                    "test": str(dt.get("test") or ""),
                    "statistic": dt.get("statistic"),
                    "p_value": dt.get("p_value"),
                    "p_value_adjusted": dt.get("p_value"),
                    "effect_size": es_v,
                    "effect_size_name": es_n,
                })
        except (OSError, ValueError, TypeError):
            pass
    if ht_items:
        lines.extend([
            "### Statistical Hypothesis Tests (FDR-Adjusted, eta² >= 0.01)",
            "| Dimension | Target | Test | Statistic | Raw p | Adj p (FDR) | Effect Size |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ])
        for ht in ht_items[:12]:
            es_val = f"{float(ht['effect_size']):.3f} ({ht.get('effect_size_name', '')})" if isinstance(ht.get("effect_size"), (int, float)) else "n/a"
            adj_p = ht.get("p_value_adjusted", ht.get("p_value"))
            lines.append(
                f"| {ht.get('dimension', '')} | {ht.get('metric', '')} | {ht.get('test', '')} | "
                f"{float(ht.get('statistic') or 0):.2f} | {fmt_p(ht.get('p_value'))} | {fmt_p(adj_p)} | {es_val} |"
            )
        lines.append("")

    for heading, drv in (("Outcome Drivers (ML Permutation Importance)", getattr(a, "target_drivers", None)),
                         ("Primary Metric Drivers (ML Permutation Importance)", getattr(a, "feature_importance", None))):
        if not isinstance(drv, dict):
            continue
        val_m = drv.get("validation") or {}
        low_signal = bool(drv.get("suppressed")) or (
            str(drv.get("model_quality_tag") or "").lower() == "low_explanatory_power"
        ) or (
            val_m.get("r2") is not None and float(val_m["r2"]) < 0.15
        ) or (
            val_m.get("roc_auc") is not None and float(val_m["roc_auc"]) < 0.60
        )
        if low_signal and drv.get("reason"):
            lines.append(f"### {heading}: {label(str(drv.get('metric') or ''))}")
            lines.append(str(drv["reason"]))
            lines.append("")
        elif not low_signal and drv.get("available") and drv.get("features"):
            metrics_str = ", ".join(f"{k}={v}" for k, v in val_m.items() if v is not None)
            lines.append(f"### {heading}: {label(str(drv.get('metric') or ''))}")
            if metrics_str:
                lines.append(f"Validation ({drv.get('task_type', 'model')}): {metrics_str}.")
            lines.extend(["| Feature | Importance | Method |", "| --- | ---: | --- |"])
            for feat in (drv.get("features") or [])[:8]:
                lines.append(f"| {feat.get('feature', '')} | {float(feat.get('importance') or 0):.4f} | {feat.get('method', '')} |")
            lines.append("")

    fc = getattr(a, "forecast", None) or {}
    _fc_pts_md = fc.get("forecast") or []
    _fc_wide_md = any(
        (float(pt.get("ci_upper") or 0.0) - float(pt.get("ci_lower") or 0.0)) > max(abs(float(pt.get("value") or 0.0)), 1e-9)
        for pt in _fc_pts_md
        if isinstance(pt, dict)
    )
    if fc.get("available") and _fc_pts_md and not fc.get("suppressed") and not _fc_wide_md:
        lines.append("### Short-Horizon Time-Series Forecast")
        val_fc = fc.get("validation") or {}
        if val_fc:
            mape_str = f"{val_fc['mape'] * 100:.1f}%" if isinstance(val_fc.get("mape"), (int, float)) else "n/a"
            lines.append(f"Method: {fc.get('method', 'Time-series')} | Holdout ({val_fc.get('holdout_periods', 0)} periods) RMSE={val_fc.get('rmse')}, MAPE={mape_str}.")
        lines.extend(["| Period | Forecast | 95% CI Lower | 95% CI Upper |", "| --- | ---: | ---: | ---: |"])
        for pt in _fc_pts_md:
            lines.append(f"| {pt['period']} | {fmt_num(pt['value'])} | {fmt_num(pt['ci_lower'])} | {fmt_num(pt['ci_upper'])} |")
        lines.append("")

    # Top-3 Executive Decision Synthesizer
    decisions = _executive_decisions(ctx)
    if decisions:
        lines.append(_sec(f"Top {len(decisions)} Executive Decision{'s' if len(decisions) != 1 else ''}"))
        for d in decisions:
            lines.extend([
                f"### Decision #{d['rank']}: {d['decision']}",
                f"**Rationale:** {d['rationale']}",
                f"**Confidence:** {d['confidence']}",
                f"**Next Step:** {d['next_step']}",
                "",
            ])

        # Causal Guardrails & Experiment Design
        lines.append(_sec("Causal Guardrails & Experiment Design"))
        for guardrail in _causal_guardrails():
            lines.append(f"- {guardrail}")
        lines.append("")
    else:
        lines.append(_sec("Visual Analytics"))
    for c in charts[:4]:
        lines.append(f"![{Path(c).stem.replace('_', ' ').title()}]({c})")
    lines.append("")
    custom_kpis = (ctx.metrics_registry or {}).get("custom_kpis") or []
    if custom_kpis:
        lines.extend([_sec("Domain-Specific KPIs (DuckDB Executed)"), "| KPI | Value | Unit | Grain |", "| --- | ---: | --- | --- |"])
        for ckpi in custom_kpis[:8]:
            if isinstance(ckpi, dict) and ckpi.get("value") is not None:
                lines.append(f"| {ckpi.get('name', ckpi.get('key', ''))} | {fmt_num(ckpi['value'])} | {ckpi.get('unit', '')} | {ckpi.get('grain', '')} |")
        lines.append("")
    lines.append(_sec("Recommendations"))
    for r in ctx.recommendations[:6]:
        owner_str = str(r.get("owner") or "Data & Operations Lead")
        lines.append(
            _clean_prose(
                f"{r['priority']}. **{r['title']}** — Owner: {owner_str} | Action: {r['action']} "
                f"| Impact: {r['impact']} | Effort: {r['effort']} | Success Metric: {r['kpi_to_track']}"
            )
        )
    lines.append("")
    lines.append(_sec("How much to trust these numbers"))
    lines.append("Metrics are computed deterministically from the cleaned dataset (SQL/pandas); no LLM-generated figures or confidence scores are used. "
                 "Tests reported in this pack (trend OLS, Kruskal-Wallis, Pearson/Spearman) show their statistic, p-value and effect size where they appear; "
                 "anything not shown with a statistic should be read as descriptive only. Row exclusions and their effect on totals are listed in the metric verification section.")
    tech_rows = ctx.technical_lineage_rows() if hasattr(ctx, "technical_lineage_rows") else []
    if tech_rows:
        lines.extend([
            "",
            _sec("Technical Lineage & Join Governance Appendix"),
            "| Source Join Key | Target Join Key | Governance Action / Reason |",
            "| --- | --- | --- |",
            *[f"| {tr['source']} | {tr['target']} | {tr['reason']} |" for tr in tech_rows[:12]],
        ])
    lines.append("")
    _t_md0 = time.perf_counter()
    md.write_text(source_currency_text("\n".join(lines)), encoding="utf-8")
    written.append(md.name)
    _t_md = time.perf_counter() - _t_md0

    pdf_path = run_dir / "executive_insight_report.pdf"
    _t_pdf0 = time.perf_counter()
    try:
        _pdf(pdf_path, ctx, charts, run_dir)
        written.append(pdf_path.name)
    except Exception as exc:
        log.exception("Could not build executive insight PDF")
        ctx.audit.setdefault("artifact_warnings", []).append(
            f"executive_insight_report.pdf could not be built ({type(exc).__name__}: {exc})."
        )
    _t_pdf = time.perf_counter() - _t_pdf0

    from ..report_styling import docx_report
    _t_docx0 = time.perf_counter()
    bluf_docx = _bluf_structure_sections(ctx)
    docx_lines = [
        "## Executive Summary",
        _clean_prose(_headline(ctx)),
        "### Observed Facts, Hypotheses & Data Gaps",
        *[f"- **Observed Fact:** {x}" for x in bluf_docx["observed_facts"]],
        *[f"- {x}" for x in bluf_docx["hypotheses_and_drivers"]],
        *[f"- **Data Gap:** {x}" for x in bluf_docx["data_gaps"]],
        "",
        "## Assumptions & Definitions Applied",
        *[f"- {x}" for x in bluf_docx["assumptions_and_definitions"]],
        "",
    ]
    audit_lines = ctx.audit_lines()
    if audit_lines:
        docx_lines.extend(["", "## Metric verification & row eligibility", *[f"- {line}" for line in audit_lines], ""])
    metric_totals = (((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {})
    if metric_totals:
        docx_lines.extend(["", "## Reconciliation Bridge", "TABLE_HEADER | Component | Value | Treatment"])
        bridge_rows = [
            ("Gross Merchandise Sales", metric_totals.get("gross_sales_value"), "Starting merchandise sales"),
            ("Matched Merchandise Returns", metric_totals.get("matched_returns_value"), "Deduct from gross merchandise sales"),
            ("Unmatched Merchandise Credits", metric_totals.get("unmatched_returns_value"), "Deduct separately; no matched original sale"),
            ("Net Merchandise Revenue", metric_totals.get("net_after_all_credits_value", metric_totals.get("net_merchandise_revenue")), "Canonical reconciled merchandise amount"),
            ("Recognized (Delivered) Revenue", metric_totals.get("recognized_delivered_revenue"), "Delivered eligible order merchandise only"),
            ("In-Flight / Pending GMV", metric_totals.get("in_flight_pending_gmv"), "Shipped / invoiced / processing / approved / created eligible orders"),
            ("Price + Freight Revenue", metric_totals.get("product_plus_freight_revenue"), "Merchandise price plus customer freight"),
            ("Eligible Payment Total", metric_totals.get("eligible_payment_total"), "SUM(payment_value) across eligible orders"),
            (str(metric_totals.get("non_merchandise_label") or "Shipping / Non-Merchandise Fees"), metric_totals.get("shipping_fees_manual_adjustments"), "Reported separately; not merchandise revenue"),
        ]
        for component, value, treatment in bridge_rows:
            if value is not None:
                docx_lines.append(f"TABLE | {component} | {float(value):,.2f} | {treatment}")
    if ctx.analysis.kpis:
        docx_lines.extend(["", "## KPI Summary", "TABLE_HEADER | KPI | Value | Definition"])
        _seen_kpis: set[tuple[str, str]] = set()
        for item in ctx.analysis.kpis:
            _key = (str(item.get("name", "")), str(item.get("display", "")))
            if _key in _seen_kpis:                 # the same KPI can be registered under two keys; list it once
                continue
            _seen_kpis.add(_key)
            if len(_seen_kpis) > 10:
                break
            docx_lines.append(f"TABLE | {item.get('name', '')} | {item.get('display', '')} | {item.get('definition', '')}")
        _docx_reg = ctx.metrics_registry or {}
        _docx_cur = getattr(ctx, "currency", None) or {}
        _docx_mixed = (
            bool(_docx_reg.get("mixed_currency") and not _docx_reg.get("fx_converted"))
            or bool(_docx_cur.get("mixed"))
            or str(_docx_cur.get("code") or "").upper() == "MIXED"
        )
        if not _docx_mixed:
            for _sec_col in (getattr(ctx.analysis.fields, "secondary", None) or [])[:3]:
                if _sec_col in ctx.frame.columns:
                    _s_vals = pd.to_numeric(ctx.frame[_sec_col], errors="coerce").dropna()
                    if not _s_vals.empty:
                        _sec_title = f"Average {label(_sec_col)}"
                        _sec_disp = fmt_num(float(_s_vals.mean()))
                        if (_sec_title, _sec_disp) not in _seen_kpis:
                            _seen_kpis.add((_sec_title, _sec_disp))
                            docx_lines.append(f"TABLE | {_sec_title} | {_sec_disp} | Mean of {_sec_col} across analysed rows.")
    retention_data = (ctx.cohort_rfm or {}).get("retention") if isinstance(ctx.cohort_rfm, dict) else None
    if isinstance(retention_data, dict) and retention_data.get("cohorts"):
        docx_lines.extend(["", "## Cohort Retention", "TABLE_HEADER | Cohort | Size | Month 1 active | Month 1 retention"])
        for item in retention_data["cohorts"]:
            active = item.get("active_customers") or {}
            retained = item.get("retention_pct") or {}
            _m1_active, _m1_pct = active.get("M1"), retained.get("M1")
            _m1_pct_text = f"{float(_m1_pct):.2f}%" if isinstance(_m1_pct, (int, float)) and _m1_pct == _m1_pct else "—"
            docx_lines.append(f"TABLE | {item.get('cohort_month', '')} | {item.get('cohort_size', '')} | {_m1_active if _m1_active is not None else '—'} | {_m1_pct_text}")
    else:
        _cohort_csv = Path(ctx.run_dir) / "cohort_retention.csv"
        if _cohort_csv.is_file():
            try:
                _cdf = pd.read_csv(_cohort_csv, encoding="utf-8-sig")
                _m_cols = [c for c in _cdf.columns if re.fullmatch(r"(?:month_|m)\d+", str(c), re.I)]
                if not _cdf.empty and "cohort_month" in _cdf.columns and _m_cols:
                    _num_vals = pd.concat([pd.to_numeric(_cdf[c], errors="coerce") for c in _m_cols], ignore_index=True).dropna()
                    _scale = 100.0 if (not _num_vals.empty and float(_num_vals.max()) <= 1.05) else 1.0
                    docx_lines.extend(["", "## Cohort Retention", "TABLE_HEADER | Cohort | M1 retention | M2 retention | M3 retention"])
                    for _, _crow in _cdf.iterrows():
                        def _fmt_c(col_name: str) -> str:
                            val = pd.to_numeric(_crow.get(col_name), errors="coerce")
                            return f"{float(val) * _scale:.2f}%" if pd.notna(val) else "—"
                        docx_lines.append(
                            f"TABLE | {_crow.get('cohort_month', '')} | {_fmt_c('month_1')} | {_fmt_c('month_2')} | {_fmt_c('month_3')}"
                        )
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                pass
    products = getattr(ctx, "product_revenue", None)
    if products is None or products.empty:
        _pr_csv = Path(ctx.run_dir) / "product_revenue.csv"
        if _pr_csv.is_file():
            try:
                _cand = pd.read_csv(_pr_csv, encoding="utf-8-sig")
                if {"product_id", "total_revenue"}.issubset(_cand.columns):
                    _desc_col = "product_category_name_english" if "product_category_name_english" in _cand.columns else "product_id"
                    products = pd.DataFrame({
                        "StockCode": _cand["product_id"].astype("string"),
                        "Description": _cand[_desc_col].astype("string"),
                        "Total Revenue": pd.to_numeric(_cand["total_revenue"], errors="coerce"),
                        "Cumulative Pareto %": pd.to_numeric(_cand.get("cumulative_pareto_pct"), errors="coerce"),
                    }).dropna(subset=["Total Revenue"])
                elif {"Description", "Total Revenue"}.issubset(_cand.columns):
                    products = _cand
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                products = pd.DataFrame()
        if (products is None or products.empty) and (Path(ctx.run_dir) / "pareto_analysis.csv").is_file():
            try:
                _par = pd.read_csv(Path(ctx.run_dir) / "pareto_analysis.csv", encoding="utf-8-sig")
                _pr_rows = _par.loc[_par["dimension"].astype("string").str.casefold().eq("product")] if "dimension" in _par.columns else _par
                if _pr_rows.empty and "dimension" in _par.columns:
                    _pr_rows = _par.loc[_par["dimension"].astype("string").str.casefold().eq("category")]
                if not _pr_rows.empty and {"entity", "gmv"}.issubset(_pr_rows.columns):
                    products = pd.DataFrame({
                        "StockCode": _pr_rows["entity"].astype("string"),
                        "Description": _pr_rows["entity"].astype("string"),
                        "Total Revenue": pd.to_numeric(_pr_rows["gmv"], errors="coerce"),
                        "Cumulative Pareto %": pd.to_numeric(_pr_rows.get("cumulative_revenue_share_pct"), errors="coerce"),
                    }).dropna(subset=["Total Revenue"])
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                products = pd.DataFrame()
    if products is not None and not products.empty:
        docx_lines.extend(["", "## Product Pareto", "TABLE_HEADER | SKU | Product | Merchandise Revenue | Cumulative Pareto"])
        for _, item in products.head(10).iterrows():
            _rev = pd.to_numeric(item.get("Total Revenue"), errors="coerce")
            _cum = pd.to_numeric(item.get("Cumulative Pareto %"), errors="coerce")
            _rev_str = f"{float(_rev):,.2f}" if pd.notna(_rev) else "—"
            _cum_str = f"{float(_cum):.1f}%" if pd.notna(_cum) else "—"
            docx_lines.append(f"TABLE | {item.get('StockCode', '')} | {item.get('Description', '')} | {_rev_str} | {_cum_str}")
    for insight in ctx.strategic_insights:
        docx_lines.extend([
            f"### {insight.get('executive_headline') or 'Executive Finding'}",
            f"**Observation:** {insight.get('observation') or ''}",
            f"**{impact_label}:** {insight.get('financial_impact') or ''}",
            f"**Actionable Recommendation:** {insight.get('actionable_recommendation') or ''}",
            f"**Statistical Proof:** {insight.get('statistical_proof') or 'Deterministic metric'}",
        ])

    decisions = _executive_decisions(ctx)
    if decisions:
        docx_lines.append(f"## Top {len(decisions)} Executive Decision{'s' if len(decisions) != 1 else ''}")
        for d in decisions:
            docx_lines.extend([
                f"### Decision #{d['rank']}: {d['decision']}",
                f"**Rationale:** {d['rationale']}",
                f"**Confidence:** {d['confidence']}",
                f"**Next Step:** {d['next_step']}",
                "",
            ])
        docx_lines.append("## Causal Guardrails & Experiment Design")
        for guardrail in _causal_guardrails():
            docx_lines.append(f"- {guardrail}")
        docx_lines.append("")

    for segment in segments[:2]:
        docx_lines.append(f"## Top segments by {label(segment['dim'])}")
        for value, row in segment["table"].head(10).iterrows():
            docx_lines.append(
                f"- **{value}**: {fmt_num(row.get('value'))} "
                f"({float(row.get('share', 0) or 0) * 100:.1f}% share)"
            )
        docx_lines.append("")

    schema_diagram = run_dir / "model_schema.png"
    if schema_diagram.is_file():
        docx_lines.extend(["", "## Data Model", "CHART | model_schema.png | Data model | Detected tables and their validated relationships | Schema view | Validate the relationship design before operational use"])
    tech_rows_docx = ctx.technical_lineage_rows() if hasattr(ctx, "technical_lineage_rows") else []
    if tech_rows_docx:
        docx_lines.extend([
            "", "## Technical Lineage & Join Governance Appendix",
            "TABLE_HEADER | Source Join Key | Target Join Key | Governance Action / Reason",
            *[f"TABLE | {tr['source']} | {tr['target']} | {tr['reason']}" for tr in tech_rows_docx[:12]],
        ])
    docx_report(
        run_dir / "business_report.docx",
        "Executive Business Report",
        docx_lines,
        [*([schema_diagram] if schema_diagram.is_file() else []), *[run_dir / c for c in charts if (run_dir / c).is_file()]],
    )
    written.append("business_report.docx")
    _t_docx = time.perf_counter() - _t_docx0
    if isinstance(getattr(ctx, "audit", None), dict):
        ctx.audit["report_timings"] = {
            "md": round(_t_md, 4),
            "pdf": round(_t_pdf, 4),
            "docx": round(_t_docx, 4),
        }

    return written
