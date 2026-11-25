"""Stakeholder deck (.pptx) with native, editable charts. Optional: needs python-pptx."""
from __future__ import annotations

from pathlib import Path

from .context import PackageContext
from .engine import fmt_num, fmt_pct, label
from .presentation_format import presentation_kpi_display, source_currency_text


def available() -> bool:
    try:
        import pptx  # noqa: F401
        return True
    except Exception:
        return False


NAVY, BLUE, ORANGE, INK, MUTED = (0x1B, 0x36, 0x5D), (0x2A, 0x78, 0xD6), (0xEB, 0x68, 0x34), (0x1A, 0x20, 0x2C), (0x71, 0x80, 0x96)


def title_case_metric(text: str) -> str:
    """Title-case metric names properly, keeping acronyms uppercase."""
    words = text.split()
    result = []
    for w in words:
        if w.isupper() and len(w) > 1:
            result.append(w)
        else:
            result.append(w.capitalize())
    return " ".join(result)


def build_deck(path: Path, ctx: PackageContext) -> Path:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.util import Emu, Inches, Pt

    rgb = lambda t: RGBColor(*t)  # noqa: E731
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    a, f = ctx.analysis, ctx.analysis.fields
    ml = label(f.metric) if f.metric else "Records"
    monetary_metric = any(k.get("key") == "metric_total" and k.get("unit") == "amount" for k in a.kpis)

    def tb(slide, x, y, w, h, text, size=14, bold=False, color=INK, align=None, anchor=None):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        if anchor:
            tf.vertical_anchor = anchor
        lines = text if isinstance(text, list) else [text]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = source_currency_text(line)
            p.font.size, p.font.bold, p.font.color.rgb, p.font.name = Pt(size), bold, rgb(color), "Calibri"
            if align:
                p.alignment = align
            p.space_after = Pt(6)
        return box

    def slide(title: str, kicker: str = ""):
        s = prs.slides.add_slide(blank)
        tb(s, 0.6, 0.35, 12.1, 1.0, title, size=26, bold=True, color=NAVY)
        if kicker:
            tb(s, 0.6, 1.25, 12.1, 0.5, kicker, size=14, color=MUTED)
        ln = s.shapes.add_shape(1, Inches(0.6), Inches(1.2), Inches(1.2), Emu(38100))
        ln.fill.solid()
        ln.fill.fore_color.rgb = rgb(BLUE)
        ln.line.fill.background()
        tb(s, 0.6, 7.0, 9, 0.3, f"DataPilot AI · run {ctx.run_id}", size=10, color=MUTED)
        return s

    def style_chart(ch, legend=False):
        ch.has_legend = legend
        if legend:
            ch.legend.position = XL_LEGEND_POSITION.BOTTOM
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(11)
        ch.font.size = Pt(11)
        ch.font.name = "Calibri"

    # 1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb(NAVY)
    bg.line.fill.background()
    tb(s, 0.9, 2.3, 11.5, 1.4, f"{ml} analysis", size=44, bold=True, color=(255, 255, 255))
    ts = a.timeseries
    span = f"{ts['first']:%b %Y} – {ts['last']:%b %Y} · " if ts.get("available") else ""
    tb(s, 0.9, 3.8, 11.5, 1.0, f"{span}{a.n_rows:,} records · prepared {ctx.generated_at}", size=18, color=(200, 214, 235))
    tb(s, 0.9, 6.6, 11.5, 0.5, f"Run {ctx.run_id}", size=12, color=(160, 180, 210))

    # 2 executive summary
    s = slide("Executive summary", "What the data says, in order of importance")
    top = [i for i in ctx.insights if i["category"] not in ("Data caveat",)][:4]
    y = 1.9
    for ins in top:
        tb(s, 0.6, y, 0.3, 0.5, "■", size=14, color=BLUE)
        tb(s, 1.0, y - 0.05, 11.6, 1.1, [ins["title"], ins["so_what"]], size=15)
        s.shapes[-1].text_frame.paragraphs[0].font.bold = True
        s.shapes[-1].text_frame.paragraphs[1].font.size = Pt(13)
        s.shapes[-1].text_frame.paragraphs[1].font.color.rgb = rgb(MUTED)
        y += 1.25

    audit_lines = ctx.audit_lines()
    if audit_lines:
        s = slide("Metric & data eligibility audit", "Formula, verification findings and row-level scope")
        tb(s, 0.8, 1.9, 11.8, 4.9, [f"• {line}" for line in audit_lines], size=12)

    # 3 KPI tiles
    s = slide("Headline numbers", "Definitions are in kpi_definitions.csv")
    tiles = [k for k in a.kpis if k["key"] in ("metric_total", "records", "avg_per_record", "mom", "yoy", "t12m", "margin", "repeat_rate", "customers", "top_share")][:8]
    for i, k in enumerate(tiles):
        x, yy = 0.6 + (i % 4) * 3.1, 2.0 + (i // 4) * 2.3
        box = s.shapes.add_shape(1, Inches(x), Inches(yy), Inches(2.9), Inches(2.0))
        box.fill.solid()
        box.fill.fore_color.rgb = rgb((0xEF, 0xF6, 0xFF))
        box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
        tb(s, x + 0.15, yy + 0.2, 2.6, 0.5, k["name"], size=12, color=MUTED)
        tb(s, x + 0.15, yy + 0.8, 2.6, 0.9, presentation_kpi_display(k), size=30, bold=True, color=NAVY)

    # 3b revenue bridge (only when cancellations/returns were matched and netted)
    _mt = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    if _mt.get("returns_netted") and _mt.get("gross_sales_value") is not None:
        from ..currency import money_text, unit_statement
        s = slide("Net revenue after matched cancellations and returns", "Gross sales less the sales that customers later reversed; unmatched credits are shown separately")
        bridge = [
            ("Gross Sales", _mt.get("gross_sales_value")), ("Matched cancellations / returns", -float(_mt.get("matched_returns_value") or 0)),
            ("Unmatched credit notes", -float(_mt.get("unmatched_returns_value") or 0)),
            ("Net Merchandise Revenue", _mt.get("net_after_all_credits_value") or _mt.get("net_revenue_value")),
        ]
        for i, (name, val) in enumerate(bridge):
            x = 0.6 + i * 3.1
            box = s.shapes.add_shape(1, Inches(x), Inches(2.0), Inches(2.9), Inches(2.0))
            box.fill.solid()
            box.fill.fore_color.rgb = rgb((0xEF, 0xF6, 0xFF) if name == "Net Revenue" else (0xF7, 0xF8, 0xFA))
            box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
            tb(s, x + 0.15, 2.2, 2.6, 0.5, name, size=12, color=MUTED)
            tb(s, x + 0.15, 2.8, 2.6, 0.9, money_text(float(val or 0), ctx.currency, decimals=0), size=24, bold=True, color=NAVY)
        note = [f"\u2022 {unit_statement(ctx.currency)}"]
        for item in (_mt.get("largest_reversals") or [])[:3]:
            note.append(f"\u2022 Reversed: {item.get('sku')} (invoice {item.get('invoice') or 'n/a'}) \u2013 {float(item.get('units') or 0):,.0f} units, {money_text(float(item.get('value') or 0), ctx.currency, decimals=0)}")
        tb(s, 0.8, 4.4, 11.8, 2.4, note, size=13)

    # 4 trend
    if ts.get("available"):
        ser = ts["series"]
        tr = ts.get("trend")
        headline = f"{title_case_metric(ml)} " + (f"is trending {tr['direction']}" if tr and tr["significant"] else "shows no reliable trend")
        s = slide(headline, ("Partial periods excluded from growth maths; " if ser["partial"].any() else "") + f"{ts['n_complete']} complete {title_case_metric(ts['grain_name'].lower())}s")
        cd = CategoryChartData()
        cd.categories = [str(p) for p in ser.index]
        cd.add_series(ml, [float(v) if v == v else None for v in ser["value"]])
        cd.add_series("3-period average", [float(v) if v == v else None for v in ser["ma3"]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.6), Inches(1.9), Inches(8.6), Inches(4.9), cd)
        ch = gf.chart
        style_chart(ch, True)
        ch.series[0].format.line.color.rgb = rgb(BLUE)
        ch.series[0].format.line.width = Pt(2.5)
        ch.series[0].smooth = False
        ch.series[1].format.line.color.rgb = rgb(ORANGE)
        ch.series[1].format.line.width = Pt(1.75)
        ch.series[1].smooth = False
        ch.value_axis.tick_labels.font.size = Pt(10)
        monetary_metric = any(k.get("key") == "metric_total" and k.get("unit") == "amount" for k in a.kpis)
        ch.value_axis.tick_labels.number_format = '#,##0.00' if monetary_metric else '#,##0'
        ch.value_axis.tick_labels.number_format_is_linked = False
        ch.value_axis.has_major_gridlines = True
        ch.value_axis.major_gridlines.format.line.color.rgb = rgb((0xE1, 0xE0, 0xD9))
        ch.category_axis.tick_labels.font.size = Pt(9)
        bullets = []
        if ts.get("mom") is not None:
            latest_value = fmt_num(ts["latest_value"], 2) if monetary_metric else fmt_num(ts["latest_value"])
            bullets.append(f"Latest complete {ts['grain_name'].lower()} ({ts['latest_period']}): {latest_value}, {fmt_pct(ts['mom'], signed=True)} vs prior")
        if ts.get("yoy") is not None:
            bullets.append(f"Year over year: {fmt_pct(ts['yoy'], signed=True)}")
        if ts.get("t12m_growth") is not None:
            bullets.append(f"Trailing 12 months: {fmt_pct(ts['t12m_growth'], signed=True)}")
        se = ts.get("seasonality")
        if se:
            m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            bullets.append(f"Seasonal peak {m[se['peak_month'] - 1]} ({se['peak_index']:.2f}x), trough {m[se['trough_month'] - 1]} ({se['trough_index']:.2f}x)")
        if ts.get("anomalies"):
            bullets.append("Unusual periods: " + ", ".join(x["period"] for x in ts["anomalies"][:3]))
        tb(s, 9.5, 2.1, 3.4, 4.5, bullets or [""], size=14)

    # 5 segments
    if a.segments:
        sg = a.segments[0]
        t = sg["table"].iloc[:8]
        lead = str(t.index[0])
        s = slide(f"{lead} leads {label(sg['dim'])}" + (f" with {fmt_pct(sg['top1_share'], 0)} of {title_case_metric(ml).lower()}" if sg.get("top1_share") is not None else ""),
                  f"{title_case_metric(ml)} by {label(sg['dim'])}, top {len(t)} of {sg['n_segments']}")
        cd = CategoryChartData()
        cd.categories = [str(i) for i in t.index][::-1]
        cd.add_series(ml, [float(v) for v in t["value"]][::-1])
        gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.0), Inches(4.9), cd)
        ch = gf.chart
        style_chart(ch)
        ch.has_title = False
        pl = ch.plots[0]
        pl.gap_width = 60
        pl.has_data_labels = True
        pl.data_labels.font.size = Pt(10)
        pl.data_labels.number_format = '#,##0.00' if monetary_metric else '#,##0'
        pl.data_labels.number_format_is_linked = False
        ch.series[0].format.fill.solid()
        ch.series[0].format.fill.fore_color.rgb = rgb(BLUE)
        ch.value_axis.has_major_gridlines = False
        ch.value_axis.visible = False
        bullets = []
        if sg.get("top3_share") is not None and sg["n_segments"] > 3:
            bullets.append(f"Top 3 = {fmt_pct(sg['top3_share'], 0)} of {ml.lower()}; {sg['n_for_80pct']} segment(s) reach 80%")
        te = sg.get("test")
        if te:
            bullets.append(f"Differences between segments: {te['effect']} effect (ε²={te['effect_size_epsilon2']:.2f}), p {'<0.0001' if te['p_value'] < 1e-4 else '= ' + format(te['p_value'], '.3f')}")
        full = sg["full"]
        under = full[(full["record_share"] >= 0.02) & (full["index_vs_avg"] < 0.8)].head(2)
        for n_, r in under.iterrows():
            bullets.append(f"{n_}: value per record {r.index_vs_avg:.2f}x average")
        tb(s, 8.9, 2.1, 4.1, 4.5, bullets or [""], size=14)

    cohort_payload = ctx.cohort_rfm if isinstance(ctx.cohort_rfm, dict) else {}
    cohort_rfm = cohort_payload.get("rfm") if isinstance(cohort_payload.get("rfm"), dict) else {}
    cohort_segments = cohort_rfm.get("segments") if isinstance(cohort_rfm.get("segments"), list) else []
    if cohort_segments:
        cohort_summary = cohort_rfm.get("summary") if isinstance(cohort_rfm.get("summary"), dict) else {}
        usable_segments = [item for item in cohort_segments if isinstance(item, dict)]
        s = slide(
            "Cohort and RFM overview",
            f"{int(cohort_summary.get('customer_count') or 0):,} identified entities · {len(usable_segments)} segments",
        )
        cd = CategoryChartData()
        cd.categories = [str(item.get("segment") or "Segment") for item in usable_segments[:8]]
        cd.add_series("% of entities", [float(item.get("customer_share_pct") or 0) / 100 for item in usable_segments[:8]])
        cd.add_series("% of metric", [float(item.get("revenue_share_pct") or 0) / 100 for item in usable_segments[:8]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.6), Inches(4.9), cd)
        style_chart(gf.chart, True)
        gf.chart.value_axis.tick_labels.number_format = "0%"
        gf.chart.value_axis.tick_labels.number_format_is_linked = False
        caveats = cohort_payload.get("caveats") if isinstance(cohort_payload.get("caveats"), list) else []
        summary_lines = [
            f"Observed transactions: {int(cohort_summary.get('order_count') or 0):,}",
            f"Verified metric total: {fmt_num(cohort_summary.get('monetary_total'))}",
            f"Average transaction value: {fmt_num(cohort_summary.get('average_order_value'))}",
        ]
        retention = cohort_payload.get("retention") if isinstance(cohort_payload.get("retention"), dict) else {}
        month_one = (retention.get("benchmarks") or {}).get("month_1") if isinstance(retention.get("benchmarks"), dict) else None
        if isinstance(month_one, dict) and month_one.get("retention_pct") is not None:
            summary_lines.append(f"Month-1 retention: {float(month_one['retention_pct']):.1f}%")
        summary_lines.extend(f"Caveat: {str(item)}" for item in caveats[:3])
        tb(s, 9.5, 2.1, 3.4, 4.5, summary_lines, size=13)

    # 5b generic segment concentration
    if a.segments:
        segment = a.segments[0]
        segment_table = segment["table"].head(8)
        if not segment_table.empty:
            dimension = str(segment["dim"])
            leading_value = str(segment_table.index[0])
            leading_share = float(segment_table.iloc[0].get("share", 0) or 0) * 100
            metric_label = "Primary metric" if a.fields.metric else "Records"
            s = slide(
                f"Top {dimension} segment: {leading_value[:30]} ({leading_share:.1f}% share)",
                f"Segment concentration across {len(segment_table)} leading groups",
            )
            headers = [dimension, metric_label, "Share", "Cumulative share"]
            gt = s.shapes.add_table(
                len(segment_table) + 1, len(headers), Inches(0.6), Inches(1.9),
                Inches(8.2), Inches(0.5 * (len(segment_table) + 1)),
            ).table
            widths = (3.4, 1.8, 1.4, 1.6)
            for j, (header, width) in enumerate(zip(headers, widths)):
                gt.columns[j].width = Inches(width)
                cell = gt.cell(0, j)
                cell.text = header
                cell.text_frame.paragraphs[0].font.size = Pt(11)
                cell.text_frame.paragraphs[0].font.bold = True
            for i, (value, row) in enumerate(segment_table.iterrows(), start=1):
                vals = [
                    str(value),
                    fmt_num(row.get("value")),
                    f"{float(row.get('share', 0) or 0) * 100:.1f}%",
                    f"{float(row.get('cum_share', 0) or 0) * 100:.1f}%",
                ]
                for j, val in enumerate(vals):
                    cell = gt.cell(i, j)
                    cell.text = source_currency_text(val)
                    cell.text_frame.paragraphs[0].font.size = Pt(10)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            top_share = float(segment_table["share"].fillna(0).sum()) * 100
            tb(s, 9.0, 2.1, 3.8, 4.5, [
                f"Highest-contribution segment: {leading_value} ({leading_share:.1f}% share).",
                f"Top {len(segment_table)} segments account for {top_share:.1f}% of the observed total.",
                "Shares describe the analyzed dataset and do not establish causal effects.",
            ], size=13)

    # 6 customers or distribution
    cu = a.customers
    if cu.get("available"):
        seg = cu["segments"]
        s = slide(f"Repeat rate is {fmt_pct(cu['repeat_rate'])}; {seg['revenue_share'].idxmax()} hold the most value",
                  f"{cu['customers']:,} customers · RFM segmentation (snapshot {cu['snapshot']})")
        cd = CategoryChartData()
        cd.categories = list(seg.index)
        cd.add_series("% of customers", [float(v) for v in seg["customer_share"]])
        cd.add_series("% of value", [float(v) for v in seg["revenue_share"]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.6), Inches(4.9), cd)
        ch = gf.chart
        style_chart(ch, True)
        ch.series[0].format.fill.solid()
        ch.series[0].format.fill.fore_color.rgb = rgb((0xB7, 0xC9, 0xE2))
        ch.series[1].format.fill.solid()
        ch.series[1].format.fill.fore_color.rgb = rgb(BLUE)
        ch.value_axis.tick_labels.number_format = "0%"
        ch.value_axis.tick_labels.number_format_is_linked = False
        ch.value_axis.major_gridlines.format.line.color.rgb = rgb((0xE1, 0xE0, 0xD9))
        tb(s, 9.5, 2.1, 3.4, 4.5, [f"Avg orders per customer: {cu['avg_orders_per_customer']:.2f}",
                                   f"Top 10% of customers = {fmt_pct(cu['top10pct_revenue_share'], 0) if cu.get('top10pct_revenue_share') is not None else 'n/a'} of value"], size=14)
    elif a.dist:
        d = a.dist
        s = slide(f"{ml} is {'highly ' if d.get('skew') and abs(d['skew']) >= 2 else ''}skewed: median {fmt_num(d['median'])} vs mean {fmt_num(d['mean'])}", "Row-level distribution")
        h = d["hist"]
        cd = CategoryChartData()
        cd.categories = [f"{fmt_num(h['edges'][i])}" for i in range(len(h["counts"]))]
        cd.add_series("Rows", [int(c) for c in h["counts"]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.9), Inches(8.6), Inches(4.9), cd)
        style_chart(gf.chart)
        gf.chart.has_title = False
        gf.chart.plots[0].gap_width = 10
        gf.chart.series[0].format.fill.solid()
        gf.chart.series[0].format.fill.fore_color.rgb = rgb(BLUE)
        tb(s, 9.5, 2.1, 3.4, 4.5, [f"Outliers (IQR): {d['iqr_outliers_high'] + d['iqr_outliers_low']:,} rows ({fmt_pct(d['iqr_outlier_share'])})",
                                   "Outliers are flagged, not removed."], size=14)

    # 7 data quality
    sc = ctx.scorecard
    o = ctx.overall_dq
    if not sc.empty and o.get("after") is not None:
        s = slide(f"Data quality: {o['before']:.1f} \u2192 {o['after']:.1f} / 100 ({o['rag']})", "Score = completeness 35% \u00b7 validity 25% \u00b7 uniqueness 20% \u00b7 consistency 20% (before \u2192 after cleaning)")
        t = sc.head(8)
        hdr = ["Table", "Complete", "Valid", "Unique", "Consistent", "Score"]
        gt = s.shapes.add_table(len(t) + 1, len(hdr), Inches(0.6), Inches(1.9), Inches(7.6), Inches(0.45 * (len(t) + 1))).table
        for j, (h, w) in enumerate(zip(hdr, (2.0, 1.1, 1.0, 1.0, 1.2, 1.3))):
            gt.columns[j].width = Inches(w)
            c = gt.cell(0, j)
            c.text = h
            c.text_frame.paragraphs[0].font.size, c.text_frame.paragraphs[0].font.bold = Pt(11), True
        pc = lambda b, a_: f"{b * 100:.1f} \u2192 {a_ * 100:.1f}"  # noqa: E731
        for i, r in enumerate(t.itertuples(), start=1):
            vals = [str(r.table), pc(r.completeness_before, r.completeness_after), pc(r.validity_before, r.validity_after),
                    pc(r.uniqueness_before, r.uniqueness_after), pc(r.consistency_before, r.consistency_after),
                    f"{r.dq_score_before:.1f} \u2192 {r.dq_score_after:.1f}"]
            for j, v in enumerate(vals):
                c = gt.cell(i, j)
                c.text = v
                c.text_frame.paragraphs[0].font.size = Pt(10)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
        iss = ctx.issues
        lines = []
        if not iss.empty:
            lines.append(f"{int((iss['severity'] == 'High').sum())} high / {int((iss['severity'] == 'Medium').sum())} medium / {int((iss['severity'] == 'Low').sum())} low open issues")
            lines += [f"• {r.category}: {r.description[:110]}" for r in iss.head(4).itertuples()]
        tb(s, 8.3, 2.1, 4.6, 4.7, lines or ["No issues detected."], size=13)

    # 8 recommendations
    s = slide("Recommended actions", "Prioritised by impact vs effort; owners and KPIs in the Recommendations tab")
    recs = ctx.recommendations[:6]
    rows, cols = len(recs) + 1, 4
    gt = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.9), Inches(12.1), Inches(0.5 * rows)).table
    for j, (h, w) in enumerate((("#", 0.5), ("Action", 7.6), ("Impact / effort", 1.9), ("Owner", 2.1))):
        gt.columns[j].width = Inches(w)
        c = gt.cell(0, j)
        c.text = h
        c.text_frame.paragraphs[0].font.size, c.text_frame.paragraphs[0].font.bold = Pt(12), True
    for i, r in enumerate(recs, start=1):
        vals = [str(r["priority"]), f"{r['title']}: {r['action']}", f"{r['impact']} / {r['effort']}", r["owner"]]
        for j, v in enumerate(vals):
            c = gt.cell(i, j)
            c.text = v
            c.text_frame.paragraphs[0].font.size = Pt(11)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE

    # 9 caveats
    s = slide("Caveats and next steps", "What to keep in mind when using these numbers")
    cav = [i["finding"] for i in ctx.insights if i["category"] == "Data caveat"][:3]
    cav += [x for x in ctx.assumptions[:3]]
    tb(s, 0.6, 1.9, 6.0, 4.8, ["Caveats"] + [f"• {c}" for c in cav[:5]], size=13)
    s.shapes[-1].text_frame.paragraphs[0].font.bold = True
    nxt = ["Next steps", "• Validate KPI definitions with Finance", "• Confirm owners and timelines for the top 3 actions",
           "• Fix the high-severity data issues at source", "• Schedule a monthly refresh of this analysis"]
    tb(s, 7.0, 1.9, 5.7, 4.8, nxt, size=14)
    s.shapes[-1].text_frame.paragraphs[0].font.bold = True

    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(path)
    return path
