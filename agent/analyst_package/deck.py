"""Stakeholder deck (.pptx) with native, editable charts. Optional: needs python-pptx."""
from __future__ import annotations

import re

from pathlib import Path

from .context import PackageContext
from .engine import fmt_num, fmt_p, fmt_pct, label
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


def _slide_text(value) -> str:
    """Use stable thousands separators and two decimals without rewriting ISO dates."""
    text = source_currency_text(value)
    protected: dict[str, str] = {}

    def protect_date(match: re.Match[str]) -> str:
        token = f"__DATE_{len(protected)}__"
        protected[token] = match.group(0)
        return token

    text = re.sub(r"\b(?:19|20)\d{2}(?:-\d{2}){1,2}\b", protect_date, text)

    def format_decimal(match: re.Match[str]) -> str:
        try:
            return f"{float(match.group(0).replace(',', '')):,.2f}"
        except (ValueError, OverflowError):
            return match.group(0)

    text = re.sub(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*\.\d{3,}(?![A-Za-z0-9])", format_decimal, text)
    for token, date in protected.items():
        text = text.replace(token, date)
    return text


_NOTE_QUESTIONS = (
    ("bridge", "Does the bridge foot? Every step carries a running total and the last line equals the canonical figure; any difference is flagged in the reconciliation report, not hidden."),
    ("headline", "How is revenue defined? One canonical figure: gross merchandise sales less matched merchandise returns and unmatched merchandise credits; shipping, manual and fee lines are reported separately."),
    ("summary", "Where does each number come from? kpi_definitions.csv and the Reconciliation tab give the formula, source columns and tie-out for every figure on this page."),
    ("caveat", "Which caveat could change the decision? Name the one that touches the number you are quoting; the full register is in data_issues_register.csv."),
    ("trend", "Is the latest month comparable? Partial trailing periods are excluded from growth, so only complete months drive the percentage change."),
    ("pareto", "Are postage or manual lines in this ranking? No: non-merchandise lines are quarantined and reported separately, so every bar is a real product."),
    ("cohort", "Is retention flattered? The opening cohort is left-censored, so quote the opening-cohort-adjusted Month-1 figure when comparing periods."),
    ("recommend", "Who owns each action and how do we know it worked? Owners, KPIs and review dates are in the Recommendations tab."),
    ("next", "What is the single decision needed today? Pick the first action, agree an owner and a date, and treat the rest as the backlog."),
)


def _write_speaker_notes(prs, ctx) -> None:
    """Slide-specific talking points: message, what to say, numbers to quote, and the likely question with its answer."""
    footer = "DataPilot AI"
    for number, slide_obj in enumerate(prs.slides, start=1):
        title, lines = "", []
        for shape in slide_obj.shapes:
            if getattr(shape, "has_text_frame", False):
                text = shape.text_frame.text.strip()
                if not text or text.startswith(footer):
                    continue
                if not title:
                    title = text.split("\n")[0]
                    continue
                lines.extend(part.strip() for part in text.split("\n") if part.strip())
            elif getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        if not title:
            title = f"Slide {number}"
        numbers = []
        for line in lines:
            # Strip run IDs, ISO dates/datetimes (YYYY-MM-DDTHH:MM:SSZ), YYYY-MM periods, and standalone timestamps.
            note_numbers = re.sub(r"\brun_[0-9A-Za-z_]+\b", "", line, flags=re.I)
            note_numbers = re.sub(
                r"\b\d{4}-\d{2}-\d{2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![0-9])",
                "",
                note_numbers,
            )
            note_numbers = re.sub(r"\b(?:19|20)\d{2}-\d{2}\b", "", note_numbers)
            note_numbers = re.sub(
                r"\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?(?![0-9A-Za-z_])",
                "",
                note_numbers,
            )
            numbers.extend(re.findall(r"[£$€]?-?\d[\d,]*(?:\.\d+)?%?", note_numbers))
        numbers = [token for token in dict.fromkeys(numbers) if len(re.sub(r"\D", "", token)) >= 2][:5]
        say = [line[:150] + ("…" if len(line) > 150 else "") for line in lines[:4]]
        question = next((q for key, q in _NOTE_QUESTIONS if key in title.casefold()), "What would change this conclusion? Point to the caveat that bounds the figure and to the reconciliation file that proves it.")
        parts = [f"Slide {number} — {title}.", "Say: " + (" • ".join(say) if say else "Introduce the topic and the question the data was asked."),]
        if number == 1:
            _cs = (getattr(ctx, "metrics_registry", None) or {}).get("country_shares") or {}
            _geo_lbl = str(_cs.get("geo_label") or str(_cs.get("dimension") or "Geographic Segment").replace("_", " ").title())
            _share_prefix = str(
                _cs.get("share_label")
                or ("Country Share" if str(_cs.get("geo_level") or "") == "country" else f"{_geo_lbl} Share")
            )
            registry_lines = [
                line for line in ctx.audit_lines()
                if line.startswith(("Canonical headline revenue:", f"{_share_prefix}:",
                                    f"{_share_prefix} reconciliation adjustment:", "Latest complete period:",
                                    "Canonical bridge step:"))
            ]
            if registry_lines:
                parts.append("Canonical metrics registry: " + " ".join(registry_lines))
        if numbers:
            parts.append("Numbers to quote: " + ", ".join(numbers) + ".")
        parts.append("If asked: " + question)
        try:
            slide_obj.notes_slide.notes_text_frame.text = "\n".join(parts)
        except (AttributeError, ValueError):
            pass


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
    from .metrics_registry import metrics_registry_for
    metrics_registry = metrics_registry_for(ctx)
    canonical_revenue = metrics_registry.get("canonical_revenue") or {}
    ml = str(canonical_revenue.get("label") or (label(f.metric) if f.metric else "Records"))
    monetary_metric = any(k.get("key") == "metric_total" and k.get("unit") == "amount" for k in a.kpis)

    def tb(slide, x, y, w, h, text, size=14, bold=False, color=INK, align=None, anchor=None, wrap=True):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = wrap
        if anchor:
            tf.vertical_anchor = anchor
        lines = text if isinstance(text, list) else [text]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = _slide_text(line)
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
        if getattr(ch, "has_value_axis", False):
            ch.value_axis.tick_labels.number_format = "#,##0.##"
            ch.value_axis.tick_labels.number_format_is_linked = False

    # 1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb(NAVY)
    bg.line.fill.background()
    tb(s, 0.9, 2.3, 11.5, 1.4, f"{ml} analysis", size=44, bold=True, color=(255, 255, 255))
    ts = a.timeseries
    period_registry = metrics_registry.get("periods") or {}
    observed_start = period_registry.get("observation_start")
    observed_end = period_registry.get("observation_end")
    span = (
        f"{str(observed_start)[:10]} – {str(observed_end)[:10]} · "
        if observed_start and observed_end
        else f"{ts['first']:%b %Y} – {ts['last']:%b %Y} · " if ts.get("available") else ""
    )
    canonical_orders = metrics_registry.get("canonical_orders") or {}
    order_count = canonical_orders.get("value")
    ord_name = str(canonical_orders.get("label") or "eligible records").lower()
    population = f"{int(order_count):,} {ord_name}" if order_count is not None else f"{a.n_rows:,} records"
    tb(s, 0.9, 3.8, 11.5, 1.0, f"{span}{population} · prepared {ctx.generated_at}", size=18, color=(200, 214, 235))
    latest_complete = (metrics_registry.get("periods") or {}).get("latest_period") or {}
    if latest_complete.get("label") and latest_complete.get("value") is not None:
        from ..currency import money_text
        latest_text = (
            f"Latest complete period: {latest_complete['label']} = "
            f"{money_text(float(latest_complete['value']), ctx.currency, decimals=2)}"
        )
        tb(s, 0.9, 4.75, 11.5, 0.65, latest_text, size=16, color=(255, 255, 255))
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
    caveats = [str(item.get("finding") or "") for item in ctx.insights
               if item.get("category") == "Data caveat" and item.get("finding")]
    caveats.extend(str(item) for item in ctx.assumptions if item)
    caveats = list(dict.fromkeys(caveats))
    if caveats or audit_lines:
        s = slide("Key caveats and metric eligibility", "Five concise caveats; full verification detail is in the workbook and reconciliation files")
        caveat_lines = caveats[:5] or audit_lines[:5]
        audit_bullets = [f"• {line[:180]}{'…' if len(line) > 180 else ''}" for line in caveat_lines]
        tb(s, 0.8, 1.9, 11.8, 4.6, audit_bullets, size=13)
        extra_count = max(0, len(caveats or audit_lines) - len(caveat_lines))
        if extra_count:
            tb(s, 0.8, 6.55, 11.8, 0.3, f"{extra_count} additional details are recorded in the workbook and reconciliation files.", size=9, color=MUTED)

    # 3 KPI tiles
    s = slide("Headline numbers", "Definitions are in kpi_definitions.csv")
    tiles = [k for k in a.kpis if k["key"] in ("metric_total", "records", "avg_per_record", "mom", "yoy", "t12m", "margin", "freight_to_revenue", "repeat_rate", "customers", "top_share")][:8]
    canonical_totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    if canonical_revenue.get("value") is not None:
        from ..currency import money_text
        canonical_label = str(canonical_revenue.get("label") or "Primary Metric")
        tiles = [item for item in tiles if item.get("key") not in {"metric_total", "total_gmv"}
                 and str(item.get("name", "")).casefold() != canonical_label.casefold()]
        tiles.insert(0, {
            "key": "metric_total", "name": canonical_label,
            "value": float(canonical_revenue["value"]),
            "display": money_text(float(canonical_revenue["value"]), ctx.currency, decimals=2),
            "definition": "Canonical full-dataset reconciliation control total.", "unit": "amount",
        })
        tiles = tiles[:8]
    for i, k in enumerate(tiles):
        x, yy = 0.6 + (i % 4) * 3.1, 2.0 + (i // 4) * 2.3
        box = s.shapes.add_shape(1, Inches(x), Inches(yy), Inches(2.9), Inches(2.0))
        box.fill.solid()
        box.fill.fore_color.rgb = rgb((0xEF, 0xF6, 0xFF))
        box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
        tb(s, x + 0.15, yy + 0.2, 2.6, 0.5, k["name"], size=12, color=MUTED)
        value_text = presentation_kpi_display(k)
        value_size = 26 if len(value_text) <= 11 else 20 if len(value_text) <= 15 else 15 if len(value_text) <= 20 else 12
        tb(s, x + 0.08, yy + 0.8, 2.74, 0.9, value_text, size=value_size, bold=True, color=NAVY, wrap=False)

    # 3b revenue bridge (only when cancellations/returns were matched and netted)
    _mt = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    if _mt.get("returns_netted") and _mt.get("gross_sales_value") is not None:
        from ..currency import money_text, unit_statement
        _steps = list((metrics_registry.get("revenue_bridge") or {}).get("steps") or [])
        s = slide("Canonical revenue bridge", "Raw total → duplicates → ineligible rows → non-merchandise lines → gross → returns → net" if _steps else "Gross → matched returns → unmatched credits → net revenue")
        quarantine_value = _mt.get("quarantined_metric_value")
        primary_value = canonical_revenue.get("value", _mt.get("primary_revenue_value", _mt.get("net_after_all_credits_value", _mt.get("net_revenue_value"))))
        if _steps:
            # Footed bridge built once in revenue_bridge.py; every step is signed and carries a running total.
            bridge = [(str(step["label"]), step["amount"]) for step in _steps]
        else:
            bridge = [
                ("Gross", _mt.get("gross_sales_value")),
                ("Matched Returns", -abs(float(_mt.get("matched_returns_value") or 0))),
                ("Unmatched Credits", -abs(float(_mt.get("unmatched_returns_value") or 0))),
                (str(_mt.get("primary_revenue_label") or "Net Revenue"), primary_value),
            ]
        bridge = [(name, val) for name, val in bridge if val is not None]
        for i, (name, val) in enumerate(bridge):
            x = 0.45 + i * (12.45 / max(len(bridge), 1))
            width = 12.0 / max(len(bridge), 1)
            box = s.shapes.add_shape(1, Inches(x), Inches(2.0), Inches(width - 0.12), Inches(2.0))
            box.fill.solid()
            box.fill.fore_color.rgb = rgb((0xE8, 0xF2, 0xFF) if i == len(bridge) - 1 else (0xF7, 0xF8, 0xFA))
            box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
            tb(s, x + 0.08, 2.2, width - 0.28, 0.6, name, size=10, bold=True, color=MUTED)
            amount_text = money_text(float(val), ctx.currency, decimals=2).replace(" -", " \u2212").replace(" ", "\u00a0")   # no wrap between code and number
            amount_size = (19 if len(amount_text) <= 12 else 15 if len(amount_text) <= 17 else 12) if len(bridge) <= 5 else (13 if len(amount_text) <= 12 else 10 if len(amount_text) > 16 else 11)
            tb(s, x + 0.08, 2.9, width - 0.28, 0.8, amount_text, size=amount_size, bold=True, color=NAVY)
        note = [f"\u2022 {unit_statement(ctx.currency)}"]
        if _steps:
            registry_bridge = metrics_registry.get("revenue_bridge") or {}
            note.append("\u2022 Bridge foots to the cent." if registry_bridge.get("foots") else f"\u2022 WARNING: bridge does not foot (difference {registry_bridge.get('difference')}).")
        fees = _mt.get("shipping_fees_manual_adjustments")
        if fees is not None:
            nm_label = str(_mt.get("non_merchandise_label") or "Non-merchandise fees / adjustments")
            note.append(f"\u2022 {nm_label} (separate): {money_text(float(fees), ctx.currency, decimals=2)}")
        for item in (_mt.get("largest_reversals") or [])[:3]:
            note.append(f"\u2022 Reversed: {item.get('sku')} (invoice {item.get('invoice') or 'n/a'}) \u2013 {float(item.get('units') or 0):,.0f} units, {money_text(float(item.get('value') or 0), ctx.currency, decimals=0)}")
        tb(s, 0.8, 4.4, 11.8, 2.4, note, size=13)

    # 4 trend
    if ts.get("available"):
        ser = ts["series"]
        if "partial" in ser.columns:
            ser = ser.loc[~ser["partial"].astype(bool)]
        tr = ts.get("trend")
        headline = f"{title_case_metric(ml)} " + (f"is trending {tr['direction']}" if tr and tr["significant"] else "shows no reliable trend")
        if ser.empty:
            s = slide("Trend unavailable", "No complete periods are available for a comparable trend chart.")
            tb(s, 0.8, 2.0, 11.8, 1.0, "The trailing period is partial, so it is excluded from this chart.", size=18, color=MUTED)
        else:
            s = slide(headline, ("Partial periods excluded; " if ts["series"]["partial"].any() else "") + f"{len(ser)} complete {title_case_metric(ts['grain_name'].lower())}s")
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
                prior_period = ts.get("yoy_comparison_period")
                bullets.append(
                    f"Single-period YoY ({ts.get('latest_period')} vs {prior_period}): {fmt_pct(ts['yoy'], signed=True)}"
                    if prior_period else f"Single-period YoY: {fmt_pct(ts['yoy'], signed=True)}"
                )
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
        canonical_country = (metrics_registry.get("country_shares") or {}).get("dimension") == sg.get("dim")
        share_digits = 2 if canonical_country else 0
        s = slide(f"{lead} leads {label(sg['dim'])}" + (f" with {fmt_pct(sg['top1_share'], share_digits)} of {title_case_metric(ml).lower()}" if sg.get("top1_share") is not None else ""),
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
            bullets.append(f"Top 3 = {fmt_pct(sg['top3_share'], share_digits)} of {ml.lower()}; {sg['n_for_80pct']} segment(s) reach 80%")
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

    # 8 cohort / product Pareto visual
    s = slide("Product Pareto", "The products driving verified merchandise value (charge and bookkeeping lines excluded)")
    products = getattr(ctx, "product_revenue", None)
    if products is not None and not products.empty and {"Description", "Total Revenue"}.issubset(products.columns):
        prod = products.head(8)
        cd = CategoryChartData()
        cd.categories = [str(value)[:48] for value in prod["Description"].iloc[::-1]]
        cd.add_series("Merchandise revenue", [float(value or 0) for value in prod["Total Revenue"].iloc[::-1]])
        graph = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.9), Inches(12.1), Inches(4.5), cd)
        style_chart(graph.chart)
        graph.chart.has_title = False
        graph.chart.value_axis.tick_labels.number_format = "#,##0.00"
        graph.chart.value_axis.tick_labels.number_format_is_linked = False
        graph.chart.value_axis.visible = False
        graph.chart.series[0].format.fill.solid()
        graph.chart.series[0].format.fill.fore_color.rgb = rgb(BLUE)
        attrs = getattr(products, "attrs", {}) or {}
        sku_80 = attrs.get("skus_for_80pct")
        sku_total = attrs.get("total_skus")
        pareto_note = f"{int(sku_80):,} of {int(sku_total or 0):,} SKUs drive at least 80% of merchandise revenue." if sku_80 is not None else "Pareto is calculated on the full product table."
        tb(s, 0.7, 6.45, 11.8, 0.35, pareto_note, size=11, color=MUTED)
    else:
        tb(s, 0.7, 2.0, 5.7, 0.8, "No verified product-level revenue breakdown is available for this run.", size=15, color=MUTED)

    # 8b cohort retention: every cohort, two side-by-side blocks so nothing is truncated
    retention = (cohort_payload.get("retention") or {}) if isinstance(cohort_payload, dict) else {}
    cohort_rows = retention.get("cohorts") if isinstance(retention.get("cohorts"), list) else []
    if cohort_rows:
        opening = retention.get("left_censored_opening_cohort")
        s = slide(f"Cohort retention — all {len(cohort_rows)} cohorts",
                  "Share of each first-purchase cohort active in later months; the opening cohort is left-censored")
        ages = (0, 1, 2, 3, 6, 12)
        headers = ["Cohort", "Size"] + [f"M{age}" for age in ages]
        half = (len(cohort_rows) + 1) // 2
        blocks = [cohort_rows[:half], cohort_rows[half:]]
        for block_index, block in enumerate(blocks):
            if not block:
                continue
            left = 0.6 + block_index * 6.15
            row_h = 0.3
            table = s.shapes.add_table(len(block) + 1, len(headers), Inches(left), Inches(1.9), Inches(5.95), Inches(row_h * (len(block) + 1))).table
            for j, header in enumerate(headers):
                table.cell(0, j).text = header
                table.cell(0, j).text_frame.paragraphs[0].font.size = Pt(9)
                table.cell(0, j).text_frame.paragraphs[0].font.bold = True
            for i, item in enumerate(block, start=1):
                month = str(item.get("cohort_month") or "")
                table.cell(i, 0).text = month + (" *" if opening and month == str(opening) else "")
                table.cell(i, 1).text = f"{int(item.get('cohort_size') or 0):,}"
                rates = item.get("retention_pct") or {}
                for j, age in enumerate(ages, start=2):
                    value = rates.get(f"M{age}")
                    table.cell(i, j).text = "—" if value is None else f"{float(value):.1f}%"
                table.rows[i].height = Inches(row_h)
                for cell in table.rows[i].cells:
                    cell.text_frame.paragraphs[0].font.size = Pt(8)
                    cell.margin_top = cell.margin_bottom = Inches(0.02)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        footnote = f"* {opening} is the opening cohort and is left-censored: its customers may have bought before the data starts. " if opening else ""
        benchmarks = retention.get("benchmarks") or {}
        adjusted = (benchmarks.get("month_1_excluding_opening_cohort") or {}).get("retention_pct") if isinstance(benchmarks, dict) else None
        raw_m1 = (benchmarks.get("month_1") or {}).get("retention_pct") if isinstance(benchmarks, dict) else None
        if adjusted is not None and raw_m1 is not None:
            footnote += f"Month-1 retention: {float(raw_m1):.1f}% raw, {float(adjusted):.1f}% excluding the opening cohort. "
        footnote += "— = not yet observed."
        tb(s, 0.6, 6.3, 12.1, 0.6, footnote, size=10, color=MUTED)
    else:
        s = slide("Cohort retention", "Observed cohort retention by first-activity month")
        tb(s, 0.9, 2.0, 11.5, 0.8, "Cohort retention was unavailable because the required entity and date evidence was not detected.", size=14, color=MUTED)

    ht_items = (getattr(a, "hypothesis_tests", None) or {}).get("tests") or []
    drv_block = getattr(a, "target_drivers", None) if isinstance(getattr(a, "target_drivers", None), dict) and (getattr(a, "target_drivers", None) or {}).get("available") else getattr(a, "feature_importance", None)
    fc_block = getattr(a, "forecast", None) or {}
    if ht_items or (isinstance(drv_block, dict) and (drv_block.get("available") or drv_block.get("suppressed"))) or fc_block.get("available"):
        s = slide("Statistical tests, drivers & forecast", "Deterministic scipy / scikit-learn / statsmodels validation summaries")
        stat_bullets: list[str] = []
        for ht in ht_items[:3]:
            stat_bullets.append(f"• {ht.get('test')} ({ht.get('dimension')}): adj p={fmt_p(ht.get('p_value_adjusted', ht.get('p_value')))}, {ht.get('effect_size_name', 'effect')}={float(ht['effect_size']):.3f}" if isinstance(ht.get("effect_size"), (int, float)) else f"• {ht.get('test')} ({ht.get('dimension')}): p={fmt_p(ht.get('p_value'))}")
        if isinstance(drv_block, dict) and drv_block.get("suppressed") and drv_block.get("reason"):
            stat_bullets.append(f"• {drv_block['reason']}")
        elif isinstance(drv_block, dict) and drv_block.get("available") and drv_block.get("features"):
            val_m = drv_block.get("validation") or {}
            low_sig = (val_m.get("r2") is not None and float(val_m["r2"]) <= 0.05) or (
                val_m.get("roc_auc") is not None and float(val_m["roc_auc"]) <= 0.55
            )
            if not low_sig:
                top_feats = ", ".join(f"{x['feature']} ({float(x['importance']):.3f})" for x in drv_block["features"][:4])
                stat_bullets.append(f"• Top predictors of {drv_block.get('metric')}: {top_feats}")
        if fc_block.get("available") and fc_block.get("forecast"):
            last_fc = fc_block["forecast"][-1]
            stat_bullets.append(f"• Forecast ({fc_block.get('method')}): {last_fc['period']} = {fmt_num(last_fc['value'])} (95% CI {fmt_num(last_fc['ci_lower'])}–{fmt_num(last_fc['ci_upper'])})")
        tb(s, 0.8, 1.9, 11.8, 4.6, stat_bullets, size=14)

    # 9 recommendations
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

    # 10 caveats
    s = slide("Caveats and next steps", "What to keep in mind when using these numbers")
    cav = [str(i["finding"]) for i in ctx.insights if i["category"] == "Data caveat"]
    cav += [str(x) for x in ctx.assumptions]
    cav = [text[:165] + ("…" if len(text) > 165 else "") for text in cav[:5]]
    tb(s, 0.6, 1.9, 5.9, 0.4, "Top caveats", size=15, bold=True, color=NAVY)
    for i, caveat in enumerate(cav):
        tb(s, 0.75, 2.4 + i * 0.8, 5.7, 0.68, f"• {caveat}", size=11)
    tb(s, 7.0, 1.9, 5.7, 0.4, "Next steps", size=15, bold=True, color=NAVY)
    next_steps = ["Validate KPI definitions with owners", "Confirm owners and timelines for priority actions",
                  "Resolve high-severity source issues", "Schedule a repeatable refresh"]
    for i, step in enumerate(next_steps):
        tb(s, 7.1, 2.4 + i * 0.9, 5.5, 0.72, f"• {step}", size=13)

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_speaker_notes(prs, ctx)
    prs.save(path)
    return path
