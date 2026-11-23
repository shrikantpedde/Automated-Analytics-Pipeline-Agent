from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from .context import PackageContext
from .presentation_format import source_currency_text
from ..report_styling import build_executive_presentation

_INTERNAL_AGENT_LABEL = re.compile(r"_{1,2}agent_[a-z0-9_]+", re.IGNORECASE)


def _public_strategic_insights(ctx: PackageContext) -> list[dict[str, Any]]:
    """Keep pipeline-internal column labels out of executive-facing deliverables."""
    def contains_internal(value: Any) -> bool:
        if isinstance(value, dict):
            return any(
                (isinstance(key, str) and _INTERNAL_AGENT_LABEL.search(key)) or contains_internal(item)
                for key, item in value.items()
            )
        if isinstance(value, (list, tuple)):
            return any(contains_internal(item) for item in value)
        return isinstance(value, str) and bool(_INTERNAL_AGENT_LABEL.search(value))

    return [
        insight for insight in ctx.strategic_insights
        if not contains_internal(insight)
    ]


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

    # Get authoritative totals from the full-table reconciliation context when available
    dataset_recon = (ctx.audit or {}).get("dataset_reconciliation") or {}
    metric_totals = dataset_recon.get("metric_totals") or {}
    row_counts = dataset_recon.get("row_counts") or {}
    entity_coverage = dataset_recon.get("entity_coverage") or {}

    full_revenue = metric_totals.get("all_eligible_revenue")
    full_orders = entity_coverage.get("eligible_orders")
    full_customers = entity_coverage.get("distinct_identified_entities")
    full_rows = row_counts.get("eligible_rows", ctx.source_row_count)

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

    parts = []
    if full_revenue is not None:
        val = full_revenue
        if isinstance(val, (int, float)):
            parts.append(f"{val:,.2f} net revenue")
        else:
            parts.append(f"{val} net revenue")

    if full_orders is not None:
        parts.append(f"across {int(full_orders):,} orders")

    if full_customers is not None:
        parts.append(f"from {int(full_customers):,} unique customers")

    # Data Quality Context
    dq = ctx.overall_dq
    dq_score = dq.get("after", 0.0)
    dq_text = f"excellent data quality ({dq_score:.1f}/100)" if dq_score >= 90 else f"verified data quality ({dq_score:.1f}/100)"

    # Coverage Context
    if a.sampled:
        coverage = f"analyzed via a deterministic sample of {a.n_rows:,} rows from {full_rows:,} eligible records"
    else:
        coverage = f"analyzed over {full_rows:,} eligible records"

    headline = ", ".join(parts) if parts else "Dataset analysis complete"
    return f"{headline} with {dq_text}, {coverage}."


def _executive_decisions(ctx: PackageContext) -> list[dict[str, Any]]:
    """
    Synthesize Top-3 Executive Decisions from strategic insights.
    Each decision includes: Decision, Rationale (with financial_impact), Confidence Level, and Next Step.
    """
    strategic_insights = _public_strategic_insights(ctx)
    if not strategic_insights:
        return []

    decisions = []
    for i, insight in enumerate(strategic_insights[:3]):
        headline = insight.get("executive_headline", "Executive Finding")
        financial_impact = insight.get("financial_impact", "")
        actionable = insight.get("actionable_recommendation", insight.get("prescriptive_action", ""))
        obs = insight.get("observation", insight.get("finding", ""))
        proof = insight.get("statistical_proof", "Deterministic metric")

        # Determine confidence based on proof quality
        confidence = "High" if "p=" in str(proof).lower() or "ci" in str(proof).lower() else "Medium"

        decision = {
            "rank": i + 1,
            "decision": actionable or f"Act on: {headline}",
            "rationale": f"{obs} | Financial Impact: {financial_impact} | Evidence: {proof}",
            "confidence": confidence,
            "next_step": f"Validate with holdout test; implement pilot for {headline.lower()}",
        }
        decisions.append(decision)

    return decisions


def _causal_guardrails() -> list[str]:
    """
    Return standard causal guardrails language for correlational findings.
    """
    return [
        "All relationships reported are associative, not causal. Observational data cannot establish causality without controlled experimentation.",
        "Confounding variables (seasonality, marketing spend, pricing changes, customer segment shifts) may influence observed patterns.",
        "Recommended experiment design: A/B test with randomized holdout groups (minimum 10% holdout, 95% power, 4-week minimum run).",
        "Pre-register primary metric, segment definitions, and stopping rules before launch to avoid p-hacking.",
        "Monitor guardrail metrics (churn, support tickets, refund rate) alongside primary KPI to detect adverse effects early.",
    ]


def _pdf(path: Path, ctx: PackageContext, charts: list[str], run_dir: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    a, o = ctx.analysis, ctx.overall_dq
    navy, blue, slate = colors.HexColor("#1B365D"), colors.HexColor("#2A78D6"), colors.HexColor("#4A5568")
    ss = getSampleStyleSheet()

    # Page break protection via keepWithNext=True
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=navy, alignment=0, spaceAfter=8, keepWithNext=True)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=navy, spaceBefore=14, spaceAfter=6, keepWithNext=True)
    H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=colors.HexColor("#1A202C"), spaceBefore=8, spaceAfter=4, keepWithNext=True)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12, spaceAfter=4)
    SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=slate, leading=10)
    CELL = ParagraphStyle("CELL", parent=B, fontSize=8, leading=10, spaceAfter=0)
    CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)

    esc = lambda t: html.escape(source_currency_text(t))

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
        Spacer(1, 8)
    ]

    # Grounded Strategic Insights Section with Bulleted Bold Lead-Ins
    strategic_insights = _public_strategic_insights(ctx)
    if strategic_insights:
        story.append(Paragraph("Key Strategic Insights & Recommendations", H2))
        for insight in strategic_insights:
            headline = esc(str(insight.get("executive_headline") or "Executive Finding"))
            obs = esc(str(insight.get("observation") or insight.get("finding") or ""))
            impact = esc(str(insight.get("financial_impact") or ""))
            action = esc(str(insight.get("actionable_recommendation") or insight.get("prescriptive_action") or ""))
            proof = esc(str(insight.get("statistical_proof") or "Deterministic metric"))

            fields = [
                Paragraph(f"<b>• Headline:</b> {headline}", B),
                Paragraph(f"<b>• Observation:</b> {obs}", B),
                Paragraph(f"<b>• Financial Impact:</b> {impact}", B),
                Paragraph(f"<b>• Actionable Recommendation:</b> {action}", B),
                Paragraph(f"<b>• Statistical Proof:</b> {proof}", SM),
                Spacer(1, 6)
            ]
            story.append(KeepTogether(fields))

    # Top-3 Executive Decision Synthesizer
    decisions = _executive_decisions(ctx)
    if decisions:
        story.append(Paragraph("Top 3 Executive Decisions", H2))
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

    callout = Table([[Paragraph("<b>Executive Answer in Brief:</b> " + esc(_headline(ctx)), B)]], colWidths=[W])
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ("BOX", (0, 0), (-1, -1), 0.8, blue),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
    ]))
    story += [callout, Paragraph("Core Performance Metrics", H2)]

    audit_lines = ctx.audit_lines()
    if audit_lines:
        story.append(Paragraph("Metric verification & row eligibility", H2))
        for line in audit_lines:
            story.append(Paragraph(esc(line), SM))

    krows = [["Measure", "Value", "Definition"]] + [[k["name"], k["display"], k["definition"]] for k in a.kpis[:8]]
    if o.get("after") is not None:
        krows.append(["Data Quality Score", f"{o['after']:.1f}/100 ({o['rag']})", f"Was {o['before']:.1f} prior to cleaning."])
    story.append(table(krows, [W * 0.28, W * 0.18, W * 0.54]))

    if hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty:
        story.append(Paragraph("Top Revenue-Generating Products", H2))
        top_prods = ctx.product_revenue.head(10)
        prows = [["SKU", "Description", "Revenue", "Units", "Orders", "Share %", "Pareto %"]]
        for _, pr in top_prods.iterrows():
            desc_val = str(pr.get("Description", ""))[:32]
            rev_val = f"{float(pr.get('Total Revenue', 0)):,.2f}"
            units_val = f"{int(pr.get('Units Sold', 0)):,}"
            orders_val = f"{int(pr.get('Order Count', 0)):,}"
            share_val = f"{float(pr.get('Revenue Share %', 0)):.2f}%"
            pareto_val = f"{float(pr.get('Cumulative Pareto %', 0)):.2f}%"
            prows.append([str(pr.get("StockCode", "")), desc_val, rev_val, units_val, orders_val, share_val, pareto_val])
        story.append(table(prows, [W * 0.12, W * 0.38, W * 0.14, W * 0.10, W * 0.08, W * 0.09, W * 0.09]))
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
    rrows = [["#", "Action", "Impact", "Effort", "KPI to Track"]] + [
        [str(r["priority"]), f"{r['title']}: {r['action']}", r["impact"], r["effort"], r["kpi_to_track"]]
        for r in ctx.recommendations[:6]
    ]
    story.append(table(rrows, [W * 0.06, W * 0.48, W * 0.14, W * 0.14, W * 0.18]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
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
    ).build(story, onFirstPage=footer, onLaterPages=footer)


def build_executive_report(run_dir: Path, ctx: PackageContext) -> list[str]:
    a = ctx.analysis
    charts = list(ctx.chart_files)
    strategic_insights = _public_strategic_insights(ctx)
    written = []

    md = run_dir / "executive_insight_report.md"
    # Build comprehensive markdown with expected sections
    lines = [
        "# Executive Insight Report\n",
        "## 1. Executive Summary",
        f"{_headline(ctx)}\n",
        "## 2. The answer in brief",
        f"{_headline(ctx)}\n",
        "## 3. Core Performance Metrics",
    ]
    audit_lines = ctx.audit_lines()
    if audit_lines:
        lines.extend(["", "## Metric verification & row eligibility", *[f"- {line}" for line in audit_lines], ""])
    for kpi in a.kpis[:8]:
        metric_line = f"- **{kpi['name']}**: {kpi['display']} — {kpi['definition']}"
        if not lines or lines[-1] != metric_line:
            lines.append(metric_line)
    if ctx.overall_dq.get("after") is not None:
        o = ctx.overall_dq
        lines.append(f"- **Data Quality Score**: {o['after']:.1f}/100 ({o['rag']}) — Was {o['before']:.1f} prior to cleaning.")
    lines.append("")

    if hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty:
        lines.append("## Top Revenue-Generating Products")
        lines.append("| StockCode | Description | Total Revenue | Units Sold | Order Count | Revenue Share % | Cumulative Pareto % |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for _, pr in ctx.product_revenue.head(15).iterrows():
            lines.append(f"| {pr.get('StockCode', '')} | {pr.get('Description', '')} | {float(pr.get('Total Revenue', 0)):,.2f} | {int(pr.get('Units Sold', 0)):,} | {int(pr.get('Order Count', 0)):,} | {float(pr.get('Revenue Share %', 0)):.2f}% | {float(pr.get('Cumulative Pareto %', 0)):.2f}% |")
        lines.append("")

    lines.append("## 4. What we found")
    for insight in strategic_insights:
        lines.extend([
            f"### {insight.get('executive_headline', 'Executive Finding')}",
            f"**Observation:** {insight.get('observation', '')}",
            f"**Financial Impact:** {insight.get('financial_impact', '')}",
            f"**Actionable Recommendation:** {insight.get('actionable_recommendation', '')}",
            f"**Statistical Proof:** {insight.get('statistical_proof', 'Deterministic metric')}",
            "",
        ])

    # Top-3 Executive Decision Synthesizer
    decisions = _executive_decisions(ctx)
    if decisions:
        lines.append("## 5. Top 3 Executive Decisions")
        for d in decisions:
            lines.extend([
                f"### Decision #{d['rank']}: {d['decision']}",
                f"**Rationale:** {d['rationale']}",
                f"**Confidence:** {d['confidence']}",
                f"**Next Step:** {d['next_step']}",
                "",
            ])

        # Causal Guardrails & Experiment Design
        lines.append("## 6. Causal Guardrails & Experiment Design")
        for guardrail in _causal_guardrails():
            lines.append(f"- {guardrail}")
        lines.append("")
    else:
        lines.append("## 5. Visual Analytics")
    for c in charts[:4]:
        lines.append(f"![{Path(c).stem.replace('_', ' ').title()}]({c})")
    lines.append("")
    lines.append("## 6. Recommendations")
    for r in ctx.recommendations[:6]:
        lines.append(f"{r['priority']}. **{r['title']}**: {r['action']} — Impact: {r['impact']}, Effort: {r['effort']}, KPI: {r['kpi_to_track']}")
    lines.append("")
    lines.append("## 7. How much to trust these numbers")
    lines.append("All metrics are derived from deterministic SQL queries executed against the cleaned dataset. Statistical significance is computed via scipy.stats (Spearman, Pearson, Welch's t-test with 95% CIs). No LLM-generated confidence scores are used.")
    lines.append("")
    md.write_text(source_currency_text("\n".join(lines)), encoding="utf-8")
    written.append(md.name)

    try:
        pdf_path = run_dir / "executive_insight_report.pdf"
        _pdf(pdf_path, ctx, charts, run_dir)
        written.append(pdf_path.name)

        business_pdf = run_dir / "business_report.pdf"
        business_pdf.write_bytes(pdf_path.read_bytes())
        written.append(business_pdf.name)
    except Exception as exc:
        print(f"PDF build warning: {exc}")

    try:
        from ..report_styling import docx_report
        docx_lines = ["## Executive Summary", _headline(ctx)]
        for insight in strategic_insights:
            docx_lines.extend([
                f"### {insight.get('executive_headline')}",
                f"**Observation:** {insight.get('observation')}",
                f"**Financial Impact:** {insight.get('financial_impact')}",
                f"**Actionable Recommendation:** {insight.get('actionable_recommendation')}",
                f"**Statistical Proof:** {insight.get('statistical_proof')}",
            ])

        # Top-3 Executive Decisions
        decisions = _executive_decisions(ctx)
        if decisions:
            docx_lines.append("## Top 3 Executive Decisions")
            for d in decisions:
                docx_lines.extend([
                    f"### Decision #{d['rank']}: {d['decision']}",
                    f"**Rationale:** {d['rationale']}",
                    f"**Confidence:** {d['confidence']}",
                    f"**Next Step:** {d['next_step']}",
                    "",
                ])

            # Causal Guardrails
            docx_lines.append("## Causal Guardrails & Experiment Design")
            for guardrail in _causal_guardrails():
                docx_lines.append(f"- {guardrail}")
            docx_lines.append("")

        if hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty:
            docx_lines.append("## Top Revenue-Generating Products")
            for _, pr in ctx.product_revenue.head(10).iterrows():
                docx_lines.append(f"- **{pr.get('StockCode', '')} - {pr.get('Description', '')}**: {float(pr.get('Total Revenue', 0)):,.2f} ({float(pr.get('Revenue Share %', 0)):.2f}% share, {int(pr.get('Units Sold', 0)):,} units across {int(pr.get('Order Count', 0)):,} orders)")
            docx_lines.append("")

        docx_report(
            run_dir / "business_report.docx",
            "Executive Business Report",
            docx_lines,
            [run_dir / c for c in charts if (run_dir / c).is_file()],
        )
        written.append("business_report.docx")
    except Exception as exc:
        print(f"DOCX build warning: {exc}")

    # Build Executive Presentation (PPTX)
    try:
        pptx_path = run_dir / "executive_presentation.pptx"
        chart_paths = [run_dir / c for c in charts if (run_dir / c).is_file()]
        build_executive_presentation(pptx_path, "Executive Insight Presentation", ctx, chart_paths)
        written.append(pptx_path.name)
    except Exception as exc:
        print(f"PPTX build warning: {exc}")

    return written
