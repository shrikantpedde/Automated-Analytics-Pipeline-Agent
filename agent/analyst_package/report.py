"""Executive insight report - the written, business-facing deliverable (Markdown + PDF).

Structure a stakeholder expects: purpose and scope, answer first (headline), key numbers, findings with evidence,
charts, recommendations ranked by impact/effort, data-quality confidence, caveats and next steps.
All text is generated from the analysis - nothing is dataset-specific.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .context import PackageContext
from .engine import label


def _headline(ctx: PackageContext) -> str:
    a, f = ctx.analysis, ctx.analysis.fields
    parts = []
    ml = label(f.metric).lower() if f.metric else ""
    k = next((x for x in a.kpis if ml and ml in x['name'].lower()), a.kpis[0] if a.kpis else None)
    if k:
        parts.append(f"{k['name']} is {k['display']}")
    ts = a.timeseries
    if ts.get("available") and ts.get("mom") is not None:
        parts.append(f"the latest complete {ts['grain_name'].lower()} ({ts['latest_period']}) moved {ts['mom'] * 100:+.1f}% vs the one before")
    top = ctx.insights[0] if ctx.insights else None
    text = "; ".join(parts) or "The dataset has been cleaned, profiled and analysed"
    if top:
        text += f". Most important finding: {top['title']} - {top['finding']}"
    return text.rstrip(".") + "."


def _md(ctx: PackageContext, charts: list[str]) -> str:
    a = ctx.analysis
    o = ctx.overall_dq
    L: list[str] = [f"# Executive Insight Report", "", f"*Run `{ctx.run_id}` - generated {ctx.generated_at} - {a.n_rows:,} rows analysed*", ""]
    L += ["## 1. Purpose and scope", "",
          "This report answers three questions: what happened in the data, why it matters, and what to do next. "
          f"It is based on {len(ctx.input_files)} input file(s) that were cleaned, validated and joined by DataPilot AI before analysis.", ""]
    L += ["## 2. The answer in brief", "", _headline(ctx), ""]
    L += ["## 3. Key numbers", "", "| Measure | Value | How it is defined |", "|---|---|---|"]
    for k in a.kpis[:8]:
        L.append(f"| {k['name']} | **{k['display']}** | {k['definition']} |")
    if o.get("after") is not None:
        L.append(f"| Data quality score | **{o['after']:.1f}/100 ({o['rag']})** | Completeness, validity, uniqueness, consistency; was {o['before']:.1f} before cleaning. |")
    L.append("")
    L += ["## 4. What we found", ""]
    for i, ins in enumerate((ctx.insights + ctx.extra_insights)[:6], 1):
        L += [f"### {i}. {ins['title']}", "", f"**Finding.** {ins['finding']}", "", f"**Why it matters.** {ins['so_what']}", "",
              f"*Evidence: {ins.get('evidence', 'analysis workbook')} - confidence: {ins.get('confidence', 'n/a')}*", ""]
    shown = [c for c in charts if c in set(ctx.chart_files)]
    if shown:
        L += ["## 5. Charts", ""]
        for c in shown:
            L += [f"![{c}]({c})", ""]
    L += ["## 6. Recommendations", "", "| # | Action | Impact | Effort | Owner | KPI to track |", "|---|---|---|---|---|---|"]
    for r in ctx.recommendations[:8]:
        L.append(f"| {r['priority']} | **{r['title']}** - {r['action']} | {r['impact']} | {r['effort']} | {r['owner']} | {r['kpi_to_track']} |")
    L.append("")
    L += ["## 7. How much to trust these numbers", ""]
    fails = [r for r in ctx.reconciliation if r.get("status") == "FAIL"]
    L.append(f"- Reconciliation: {'all control totals tie out' if not fails else str(len(fails)) + ' check(s) FAIL - see reconciliation_report.csv'}.")
    if not ctx.issues.empty:
        sev = ctx.issues["severity"].value_counts().to_dict()
        L.append(f"- Open data issues: {sev.get('High', 0)} high, {sev.get('Medium', 0)} medium, {sev.get('Low', 0)} low (data_issues_register.csv).")
    for n in a.notes[:4]:
        L.append(f"- {n}")
    L += ["", "## 8. Caveats and next steps", ""]
    for t in ctx.assumptions[:6]:
        L.append(f"- {t}")
    L += ["- Full method, assumptions and limits: `assumptions_and_limitations.md`. Numbers behind every statement: `analysis_workbook.xlsx`.", ""]
    return "\n".join(L)


def _pdf(path: Path, ctx: PackageContext, charts: list[str], run_dir: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    a, o = ctx.analysis, ctx.overall_dq
    navy, blue, slate = colors.HexColor("#1B365D"), colors.HexColor("#2A78D6"), colors.HexColor("#4A5568")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=navy, alignment=0, spaceAfter=4)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, textColor=navy, spaceBefore=12, spaceAfter=4)
    H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, textColor=colors.HexColor("#1A202C"), spaceBefore=6, spaceAfter=2)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5)
    SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=slate, leading=11)
    CELL = ParagraphStyle("CELL", parent=B, fontSize=8.2, leading=10.5)
    CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
    esc = lambda t: html.escape(str(t))  # noqa: E731

    def table(rows: list[list[str]], widths: list[float]) -> Table:
        data = [[Paragraph(esc(c), CELLB if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), blue), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9DEE5")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return t

    W = A4[0] - 4 * cm
    story: list[Any] = [Paragraph("Executive Insight Report", H1),
                        Paragraph(esc(f"Run {ctx.run_id} - generated {ctx.generated_at} - {a.n_rows:,} rows analysed"), SM), Spacer(1, 8)]
    callout = Table([[Paragraph("<b>The answer in brief.</b> " + esc(_headline(ctx)), B)]], colWidths=[W])
    callout.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")), ("BOX", (0, 0), (-1, -1), 0.8, blue),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [callout, Paragraph("Key numbers", H2)]
    krows = [["Measure", "Value", "Definition"]] + [[k["name"], k["display"], k["definition"]] for k in a.kpis[:8]]
    if o.get("after") is not None:
        krows.append(["Data quality score", f"{o['after']:.1f}/100 ({o['rag']})", f"Was {o['before']:.1f} before cleaning."])
    story.append(table(krows, [W * 0.26, W * 0.18, W * 0.56]))
    story.append(Paragraph("What we found", H2))
    for i, ins in enumerate((ctx.insights + ctx.extra_insights)[:6], 1):
        story.append(KeepTogether([Paragraph(esc(f"{i}. {ins['title']}"), H3), Paragraph("<b>Finding.</b> " + esc(ins["finding"]), B),
                                   Paragraph("<b>Why it matters.</b> " + esc(ins["so_what"]), B),
                                   Paragraph(esc(f"Evidence: {ins.get('evidence', 'analysis workbook')} | confidence: {ins.get('confidence', 'n/a')}"), SM)]))
    shown = [c for c in charts if c in set(ctx.chart_files) and (run_dir / c).is_file()][:4]
    if shown:
        story.append(Paragraph("Charts", H2))
        from PIL import Image as PILImage
        for c in shown:
            with PILImage.open(run_dir / c) as im:
                w, h = im.size
            width = min(W, 15.5 * cm)
            story += [Image(str(run_dir / c), width=width, height=width * h / w), Spacer(1, 6)]
    story.append(Paragraph("Recommendations (ranked)", H2))
    rrows = [["#", "Action", "Impact", "Effort", "Owner", "KPI to track"]] + [
        [str(r["priority"]), f"{r['title']}: {r['action']}", r["impact"], r["effort"], r["owner"], r["kpi_to_track"]] for r in ctx.recommendations[:8]]
    story.append(table(rrows, [W * 0.05, W * 0.45, W * 0.09, W * 0.09, W * 0.14, W * 0.18]))
    story.append(Paragraph("How much to trust these numbers", H2))
    fails = [r for r in ctx.reconciliation if r.get("status") == "FAIL"]
    trust = [f"Reconciliation: {'all control totals tie out' if not fails else str(len(fails)) + ' check(s) FAIL - see reconciliation_report.csv'}."]
    if not ctx.issues.empty:
        sev = ctx.issues["severity"].value_counts().to_dict()
        trust.append(f"Open data issues: {sev.get('High', 0)} high, {sev.get('Medium', 0)} medium, {sev.get('Low', 0)} low (data_issues_register.csv).")
    trust += list(a.notes[:4])
    for t in trust:
        story.append(Paragraph("- " + esc(t), B))
    story.append(Paragraph("Caveats and next steps", H2))
    for t in ctx.assumptions[:6]:
        story.append(Paragraph("- " + esc(t), B))
    story.append(Paragraph("Full method and limits: assumptions_and_limitations.md. Numbers behind every statement: analysis_workbook.xlsx.", SM))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(slate)
        canvas.drawString(2 * cm, 1.1 * cm, f"DataPilot AI - Executive Insight Report - {ctx.run_id}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Executive Insight Report", author="DataPilot AI").build(story, onFirstPage=footer, onLaterPages=footer)


def build_executive_report(run_dir: Path, ctx: PackageContext) -> list[str]:
    """Write executive_insight_report.md and .pdf (PDF only if reportlab is available). Returns file names written."""
    charts = list(ctx.chart_files)
    written = []
    md = run_dir / "executive_insight_report.md"
    md.write_text(_md(ctx, charts), encoding="utf-8")
    written.append(md.name)
    try:
        _pdf(run_dir / "executive_insight_report.pdf", ctx, charts, run_dir)
        written.append("executive_insight_report.pdf")
    except ImportError:
        pass
    return written
