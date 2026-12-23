"""Stakeholder deck (.pptx) with native, editable charts. Optional: needs python-pptx."""
from __future__ import annotations

import re

from pathlib import Path
from typing import Any

import pandas as pd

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

    def _protect(match: re.Match[str]) -> str:
        token = f"__PROTECTED_{len(protected)}__"
        protected[token] = match.group(0)
        return token

    # Normalize extreme small p-values to p < 0.001 before decimal rounding (never "p < 0.00").
    text = re.sub(r"\bp\s*<\s*0\.0{2,}1?\b", "p < 0.001", text, flags=re.I)
    text = re.sub(r"\b(?:19|20)\d{2}(?:-\d{2}){1,2}\b", _protect, text)
    text = re.sub(r"(?:p\s*[<=≈]\s*|<\s*|ε²\s*=\s*|η²\s*=\s*)?0\.\d{2,}(?![A-Za-z0-9])", _protect, text)

    def format_decimal(match: re.Match[str]) -> str:
        try:
            return f"{float(match.group(0).replace(',', '')):,.2f}"
        except (ValueError, OverflowError):
            return match.group(0)

    text = re.sub(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*\.\d{3,}(?![A-Za-z0-9])", format_decimal, text)
    for token, original in protected.items():
        text = text.replace(token, original)
    return text


_NOTE_QUESTIONS = (
    ("bridge", "Does the bridge foot? Every step carries a running total and the last line equals the canonical figure; any difference is flagged in the reconciliation report, not hidden."),
    ("headline", "How is revenue defined? One canonical figure: gross merchandise sales less matched merchandise returns and unmatched credits; shipping, freight, and standalone fee adjustments are reported separately."),
    ("summary", "Where does each number come from? kpi_definitions.csv and the Reconciliation tab give the formula, source columns and tie-out for every figure on this page."),
    ("caveat", "Which caveat could change the decision? Name the one that touches the number you are quoting; the full register is in data_issues_register.csv."),
    ("trend", "Is the latest month comparable? Partial trailing periods are excluded from growth and regime shifts/plateaus are highlighted separately from early ramp-up."),
    ("pareto", "Are standalone shipping or adjustment entries in this ranking? No: non-merchandise charges are excluded from merchandise rankings, so every bar is a real product or category."),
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
            from ..domains.legacy_olist_adapter import geo_shares_from_registry
            _cs = geo_shares_from_registry(getattr(ctx, "metrics_registry", None))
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
    monetary_metric = any(
        k.get("key") == "metric_total"
        and (str(k.get("unit") or "").casefold() in {"amount", "currency", "monetary_unspecified"} or str(k.get("unit") or "").casefold().startswith("currency:"))
        for k in a.kpis
    )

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
        tb(s, 0.6, 0.28, 12.1, 0.72, title, size=24, bold=True, color=NAVY)
        ln = s.shapes.add_shape(1, Inches(0.6), Inches(1.04), Inches(1.2), Emu(38100))
        ln.fill.solid()
        ln.fill.fore_color.rgb = rgb(BLUE)
        ln.line.fill.background()
        if kicker:
            tb(s, 0.6, 1.14, 12.1, 0.44, kicker, size=13, color=MUTED)
        tb(s, 0.6, 7.05, 9, 0.3, f"DataPilot AI · run {ctx.run_id}", size=10, color=MUTED)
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
        else f"{ts['first']:%b %Y} – {ts['last']:%b %Y} · " if ts.get("available") and ts.get("first") is not None and ts.get("last") is not None else ""
    )
    canonical_orders = metrics_registry.get("canonical_orders") or {}
    order_count = canonical_orders.get("value")
    ord_name = str(canonical_orders.get("label") or "eligible records").lower()
    population = f"{int(order_count):,} {ord_name}" if order_count is not None else f"{a.n_rows:,} records"
    tb(s, 0.9, 3.8, 11.5, 0.90, f"{span}{population} · prepared {ctx.generated_at}", size=18, color=(200, 214, 235))
    latest_complete = (metrics_registry.get("periods") or {}).get("latest_period") or {}
    if latest_complete.get("label") and latest_complete.get("value") is not None:
        from ..currency import money_text
        latest_text = (
            f"Latest complete period: {latest_complete['label']} = "
            f"{money_text(float(latest_complete['value']), ctx.currency, decimals=2)}"
        )
        tb(s, 0.9, 4.82, 11.5, 0.65, latest_text, size=16, color=(255, 255, 255))
    tb(s, 0.9, 6.6, 11.5, 0.5, f"Run {ctx.run_id}", size=12, color=(160, 180, 210))

    # 2 executive summary
    s = slide("Executive summary", "BLUF headline answer, key drivers, and operational implications")
    top = [i for i in ctx.insights if i["category"] not in ("Data caveat",)][:4]
    y = 1.78
    for ins in top:
        tb(s, 0.6, y, 0.3, 0.45, "■", size=14, color=BLUE)
        tb(s, 1.0, y, 11.6, 1.05, [ins["title"][:120], ins["so_what"][:190]], size=14)
        s.shapes[-1].text_frame.paragraphs[0].font.bold = True
        s.shapes[-1].text_frame.paragraphs[1].font.size = Pt(12)
        s.shapes[-1].text_frame.paragraphs[1].font.color.rgb = rgb(MUTED)
        y += 1.22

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
    canonical_totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    reg_parts = list((metrics_registry.get("currency_partitions") or canonical_totals.get("currency_partitions") or []))
    is_mixed_unconverted = bool(
        (metrics_registry.get("mixed_currency") or canonical_totals.get("mixed_currency"))
        and not (metrics_registry.get("fx_converted") or canonical_totals.get("fx_converted"))
    )
    _ctx_cur_code = (
        ctx.currency.get("code")
        if isinstance(ctx.currency, dict)
        else (ctx.currency if isinstance(ctx.currency, str) else "")
    )
    _single_cur_code = str(
        (canonical_revenue.get("currency_code") or _ctx_cur_code or "")
    ).strip().upper()
    _hl_subtitle = "Definitions are in kpi_definitions.csv" + (
        f" · Amounts in {_single_cur_code}" if (_single_cur_code and not is_mixed_unconverted) else ""
    )
    s = slide("Headline numbers", _hl_subtitle)
    tiles = [k for k in a.kpis if k["key"] in ("metric_total", "records", "avg_per_record", "mom", "yoy", "t12m", "margin", "freight_to_revenue", "repeat_rate", "customers", "top_share")][:8]
    mixed_currency_lines: list[str] = []
    if is_mixed_unconverted:
        cur_codes = (
            metrics_registry.get("currencies")
            or canonical_totals.get("currencies")
            or [str(p.get("currency_code") or "") for p in reg_parts if isinstance(p, dict) and p.get("currency_code")]
        )
        mixed_currency_lines.append(
            f"Mixed currencies detected ({', '.join(cur_codes)}); "
            "all monetary metrics are partitioned by currency without cross-currency aggregation."
        )
        for part in reg_parts:
            if isinstance(part, dict) and part.get("eligible_total") is not None:
                code = str(part.get("currency_code") or "UNSPECIFIED")
                mixed_currency_lines.append(
                    f"Currency partition {code}: eligible={float(part['eligible_total']):,.2f} "
                    f"(raw={float(part.get('raw_total') or 0.0):,.2f}, "
                    f"exact_dup_removed={float(part.get('exact_duplicate_removed') or 0.0):,.2f}, "
                    f"conflict_quarantined={float(part.get('conflict_quarantined') or 0.0):,.2f}, "
                    f"business_rule_removed={float(part.get('business_rule_removed') or 0.0):,.2f})."
                )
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
        if len(tiles) < 8 and not is_mixed_unconverted:
            for _sec_col in (getattr(f, "secondary", None) or [])[:3]:
                if len(tiles) >= 8:
                    break
                if _sec_col in ctx.frame.columns:
                    _s_vals = pd.to_numeric(ctx.frame[_sec_col], errors="coerce").dropna()
                    if not _s_vals.empty:
                        tiles.append({
                            "key": f"secondary_{_sec_col}",
                            "name": f"Average {label(_sec_col)}",
                            "value": float(_s_vals.mean()),
                            "display": fmt_num(float(_s_vals.mean())),
                            "definition": f"Mean of {_sec_col}.",
                            "unit": "number",
                        })
        tiles = tiles[:8]
    elif is_mixed_unconverted:
        tiles = [k for k in a.kpis if str(k.get("key") or "").startswith("partition_total_") or k.get("key") in ("records", "customers", "repeat_rate")][:8]
    for i, k in enumerate(tiles):
        x, yy = 0.6 + (i % 4) * 3.1, 1.84 + (i // 4) * 2.08
        box = s.shapes.add_shape(1, Inches(x), Inches(yy), Inches(2.9), Inches(1.90))
        box.fill.solid()
        box.fill.fore_color.rgb = rgb((0xEF, 0xF6, 0xFF))
        box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
        tb(s, x + 0.15, yy + 0.16, 2.6, 0.45, k["name"], size=11.5, color=MUTED)
        value_text = presentation_kpi_display(k)
        value_size = 24 if len(value_text) <= 11 else 19 if len(value_text) <= 15 else 14 if len(value_text) <= 20 else 11.5
        tb(s, x + 0.08, yy + 0.70, 2.74, 0.90, value_text, size=value_size, bold=True, color=NAVY, wrap=False)
    if mixed_currency_lines:
        tb(s, 0.6, 6.04, 12.1, 0.84, "\n".join(mixed_currency_lines[:4]), size=8.5, color=MUTED)
    _rec_rev = canonical_totals.get("recognized_delivered_revenue")
    _inf_gmv = canonical_totals.get("in_flight_pending_gmv")
    _ppf_rev = canonical_totals.get("product_plus_freight_revenue")
    _pay_tot = canonical_totals.get("eligible_payment_total")
    if _rec_rev is not None and _inf_gmv is not None and not mixed_currency_lines:
        from ..currency import money_text
        _rec_ord = int(canonical_totals.get("recognized_delivered_orders") or 0)
        _inf_ord = int(canonical_totals.get("in_flight_pending_orders") or 0)
        _rec_note = (
            f"Revenue recognition split: Delivered = {money_text(float(_rec_rev), ctx.currency, decimals=2)} "
            f"({_rec_ord:,} orders) · In-Flight/Pending GMV = {money_text(float(_inf_gmv), ctx.currency, decimals=2)} ({_inf_ord:,} orders)."
        )
        if _ppf_rev is not None and _pay_tot is not None:
            _diff = float(canonical_totals.get("price_plus_freight_vs_payment_diff") or (float(_pay_tot) - float(_ppf_rev)))
            _rec_note += f" Price + Freight = {money_text(float(_ppf_rev), ctx.currency, decimals=2)} vs SUM(payment_value) = {money_text(float(_pay_tot), ctx.currency, decimals=2)} ({_diff:+,.2f})."
        tb(s, 0.6, 6.12, 12.1, 0.72, _rec_note, size=9.5, color=MUTED)

    # 3b revenue bridge (only when cancellations/returns were matched or revenue split exists)
    _mt = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    if _mt.get("gross_sales_value") is not None and (_mt.get("returns_netted") or _mt.get("recognized_delivered_revenue") is not None):
        from ..currency import money_text, unit_statement
        _steps = list((metrics_registry.get("revenue_bridge") or {}).get("steps") or [])
        s = slide(
            "Canonical revenue bridge",
            "Raw total → duplicates → ineligible rows → standalone adjustments → gross → net"
            if _steps else "Gross eligible merchandise → recognized delivered revenue vs in-flight/pending GMV",
        )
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
            box = s.shapes.add_shape(1, Inches(x), Inches(1.88), Inches(width - 0.12), Inches(1.95))
            box.fill.solid()
            box.fill.fore_color.rgb = rgb((0xE8, 0xF2, 0xFF) if i == len(bridge) - 1 else (0xF7, 0xF8, 0xFA))
            box.line.color.rgb = rgb((0xD9, 0xDE, 0xE5))
            tb(s, x + 0.08, 2.02, width - 0.28, 0.55, name, size=10, bold=True, color=MUTED)
            amount_text = money_text(float(val), ctx.currency, decimals=2).replace(" -", " \u2212").replace(" ", "\u00a0")   # no wrap between code and number
            amount_size = (19 if len(amount_text) <= 12 else 15 if len(amount_text) <= 17 else 12) if len(bridge) <= 5 else (13 if len(amount_text) <= 12 else 10 if len(amount_text) > 16 else 11)
            tb(s, x + 0.08, 2.72, width - 0.28, 0.80, amount_text, size=amount_size, bold=True, color=NAVY)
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
        tb(s, 0.8, 4.05, 11.8, 2.70, note, size=12.5)

    # 4 trend (skip completely when no complete periods exist — never render empty "Trend unavailable" slides)
    if ts.get("available") and not (metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted")):
        ser = ts["series"]
        if "partial" in ser.columns:
            ser = ser.loc[~ser["partial"].astype(bool)]
        tr = ts.get("trend")
        if not ser.empty:
            headline = f"{title_case_metric(ml)} " + (f"is trending {tr['direction']}" if tr and tr["significant"] else "shows no reliable trend")
            if ts.get("regime_headline"):
                headline = str(ts["regime_headline"])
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
            if ts.get("regime_note"):
                bullets.append(str(ts["regime_note"]))
            vb = ts.get("variance_bridge")
            if isinstance(vb, dict):
                bullets.append(
                    f"Drivers ({vb.get('prior_period')} -> {vb.get('latest_period')}): "
                    f"Volume={fmt_num(vb.get('volume_effect'))}, Rate/Mix={fmt_num(vb.get('rate_mix_effect'))}"
                )
            reg_per = metrics_registry.get("periods") or {}
            if int(reg_per.get("fiscal_year_start_month") or 1) != 1 and reg_per.get("ytd_lfl_definition"):
                bullets.append(str(reg_per["ytd_lfl_definition"]))
            tb(s, 9.5, 2.0, 3.4, 4.6, bullets[:6] or [""], size=12.5)

    # 5 segments
    if a.segments:
        from ..domains.legacy_olist_adapter import geo_shares_from_registry
        sg = a.segments[0]
        t = sg["table"].iloc[:8]
        lead = str(t.index[0])
        canonical_country = geo_shares_from_registry(metrics_registry).get("dimension") == sg.get("dim")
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
            eps2 = float(te.get("effect_size_epsilon2") or 0.0)
            p_raw = float(te.get("p_value") or 1.0)
            p_str = "< 0.001" if p_raw < 1e-3 else f"= {p_raw:.3f}"
            bullets.append(f"Differences between segments: {te['effect']} effect (ε²={eps2:.3f}), p {p_str}")
        full = sg["full"]
        under = full[(full["record_share"] >= 0.02) & (full["index_vs_avg"] < 0.8)].head(2)
        for n_, r in under.iterrows():
            bullets.append(f"{n_}: value per record {r.index_vs_avg:.2f}x average")
        if len(a.segments) >= 2 and len(bullets) < 4:
            s2 = a.segments[1]
            t2 = s2["table"]
            if not t2.empty:
                s2_lead = str(t2.index[0])
                bullets.append(
                    f"Secondary ({label(s2['dim'])}): {s2_lead} leads ({fmt_pct(s2.get('top1_share'), 1)} of {ml.lower()})"
                )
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
        def _word_trim(txt: Any, limit: int = 220) -> str:
            s_txt = " ".join(str(txt or "").split())
            if len(s_txt) <= limit:
                return s_txt
            cut = s_txt[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-(")
            return (cut if len(cut) >= limit // 2 else s_txt[:limit].rstrip()) + "\u2026"
        if not iss.empty:
            lines.append(f"{int((iss['severity'] == 'High').sum())} high / {int((iss['severity'] == 'Medium').sum())} medium / {int((iss['severity'] == 'Low').sum())} low open issues")
            lines += [f"• {r.category}: {_word_trim(r.description, 220)}" for r in iss.head(4).itertuples()]
        tb(s, 8.3, 2.0, 4.6, 4.8, lines or ["Zero open data-quality issues logged."], size=11)

    def _fit_picture(slide_obj, img_path: Path, x: float, y: float, max_w: float, max_h: float):
        from PIL import Image

        with Image.open(img_path) as im:
            iw, ih = im.size
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / iw, max_h / ih)
        w_in, h_in = iw * scale, ih * scale
        dx = x + (max_w - w_in) / 2.0
        dy = y + (max_h - h_in) / 2.0
        return slide_obj.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(w_in), height=Inches(h_in))

    # 8 cohort / product Pareto visual
    run_dir_path = Path(ctx.run_dir)
    _opaque_id_re = re.compile(r"^(?:[0-9a-fA-F]{12,}|[0-9a-fA-F-]{16,})$")

    def _normalize_pareto_products(raw_df: Any) -> pd.DataFrame:
        """Normalize product Pareto inputs into clean display labels while preserving StockCode/product_id."""
        if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            return pd.DataFrame()
        df_in = raw_df.copy()
        if {"Description", "Total Revenue"}.issubset(df_in.columns):
            df_in["Total Revenue"] = pd.to_numeric(df_in["Total Revenue"], errors="coerce")
            df_in = df_in.dropna(subset=["Total Revenue"]).sort_values("Total Revenue", ascending=False).reset_index(drop=True)
            if "StockCode" not in df_in.columns:
                df_in["StockCode"] = ""
            if "Category" not in df_in.columns:
                _cat_col = "product_category_name_english" if "product_category_name_english" in df_in.columns else None
                df_in["Category"] = df_in[_cat_col].astype("string") if _cat_col else "—"
            return df_in
        if {"product_id", "total_revenue"}.issubset(df_in.columns):
            df_in["_rev_num"] = pd.to_numeric(df_in["total_revenue"], errors="coerce")
            df_in = df_in.dropna(subset=["_rev_num"]).sort_values("_rev_num", ascending=False).reset_index(drop=True)
            _cat_col = (
                "product_category_name_english"
                if "product_category_name_english" in df_in.columns
                else ("category" if "category" in df_in.columns else None)
            )
            _cats = df_in[_cat_col] if _cat_col else pd.Series([""] * len(df_in), index=df_in.index)
            _desc_vals: list[str] = []
            _cat_vals: list[str] = []
            _code_vals: list[str] = []
            for idx_sku, (c_raw, p_raw) in enumerate(zip(_cats, df_in["product_id"]), start=1):
                c_str = "" if pd.isna(c_raw) else str(c_raw).strip()
                if c_str.casefold() in {"nan", "none", "null"}:
                    c_str = ""
                p_str = "" if pd.isna(p_raw) else str(p_raw).strip()
                if p_str.casefold() in {"nan", "none", "null"}:
                    p_str = ""
                _code_vals.append(p_str)
                _cat_vals.append(c_str or "—")
                if c_str:
                    if p_str and not _opaque_id_re.fullmatch(p_str):
                        _desc_vals.append(f"{c_str} ({p_str})")
                    else:
                        _desc_vals.append(f"{c_str} · Top SKU #{idx_sku}")
                elif p_str and _opaque_id_re.fullmatch(p_str):
                    _desc_vals.append(f"Top SKU #{idx_sku}")
                else:
                    _desc_vals.append(p_str or f"Top SKU #{idx_sku}")
            return pd.DataFrame({
                "StockCode": pd.Series(_code_vals, index=df_in.index, dtype="string"),
                "Category": pd.Series(_cat_vals, index=df_in.index, dtype="string"),
                "Description": pd.Series(_desc_vals, index=df_in.index, dtype="string"),
                "Total Revenue": df_in["_rev_num"],
                "Cumulative Pareto %": pd.to_numeric(df_in.get("cumulative_pareto_pct"), errors="coerce"),
            })
        return pd.DataFrame()

    products = _normalize_pareto_products(getattr(ctx, "product_revenue", None))

    if products.empty:
        _pr_csv = run_dir_path / "product_revenue.csv"
        if _pr_csv.is_file():
            try:
                _cand = pd.read_csv(_pr_csv, encoding="utf-8-sig")
                products = _normalize_pareto_products(_cand)
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                products = pd.DataFrame()

    _pareto_df = pd.DataFrame()
    _cat_pareto = pd.DataFrame()
    _pareto_csv = run_dir_path / "pareto_analysis.csv"
    if _pareto_csv.is_file():
        try:
            _pareto_df = pd.read_csv(_pareto_csv, encoding="utf-8-sig")
            if "dimension" in _pareto_df.columns and {"entity", "gmv"}.issubset(_pareto_df.columns):
                _cat_pareto = _pareto_df.loc[
                    _pareto_df["dimension"].astype("string").str.casefold().eq("category")
                ].copy()
                if products.empty:
                    _prod_rows = _pareto_df.loc[
                        _pareto_df["dimension"].astype("string").str.casefold().eq("product")
                    ].copy()
                    _src = _prod_rows if not _prod_rows.empty else _cat_pareto
                    if not _src.empty:
                        _src["gmv"] = pd.to_numeric(_src["gmv"], errors="coerce")
                        _src = _src.dropna(subset=["gmv"]).sort_values("gmv", ascending=False)
                        products = pd.DataFrame({
                            "StockCode": _src["entity"].astype("string"),
                            "Description": _src["entity"].astype("string"),
                            "Total Revenue": _src["gmv"],
                            "Cumulative Pareto %": pd.to_numeric(_src.get("cumulative_revenue_share_pct"), errors="coerce"),
                        })
        except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
            _pareto_df = pd.DataFrame()

    _prod_png = run_dir_path / "product_pareto.png"
    _cat_png = run_dir_path / "category_pareto.png"
    _has_prod_png = _prod_png.is_file() and _prod_png.stat().st_size > 0
    _has_cat_png = _cat_png.is_file() and _cat_png.stat().st_size > 0

    _sku_ref_rows: list[tuple[str, str, str, str]] = []
    if not products.empty and {"Description", "StockCode", "Total Revenue"}.issubset(products.columns):
        for _, _srow in products.head(3).iterrows():
            _pid = "" if pd.isna(_srow.get("StockCode")) else str(_srow.get("StockCode")).strip()
            _dlbl = str(_srow.get("Description") or "").strip()
            if _pid and _pid.casefold() not in {"nan", "none", "<na>"} and _pid != _dlbl:
                _cat_txt = "" if pd.isna(_srow.get("Category")) else str(_srow.get("Category")).strip()
                if not _cat_txt or _cat_txt.casefold() in {"nan", "none", "<na>"}:
                    _cat_txt = "—"
                _sku_ref_rows.append((_dlbl[:48], _cat_txt[:28], _pid, fmt_num(_srow["Total Revenue"])))

    def _add_sku_ref_table(slide_obj: Any, rows_data: list[tuple[str, str, str, str]], *, y: float = 5.82) -> None:
        """Render a compact 3-row SKU reference table mapping readable Top SKU labels back to exact product_id."""
        if not rows_data:
            return
        n_rows = len(rows_data) + 1
        tbl_shape = slide_obj.shapes.add_table(
            n_rows, 4, Inches(0.55), Inches(y), Inches(12.23), Inches(0.26 * n_rows)
        ).table
        headers = (("SKU Reference", 2.95), ("Category", 2.25), ("Product ID (product_id)", 5.18), (f"{ml}", 1.85))
        for _j, (_h_lbl, _w) in enumerate(headers):
            tbl_shape.columns[_j].width = Inches(_w)
            _hc = tbl_shape.cell(0, _j)
            _hc.fill.solid()
            _hc.fill.fore_color.rgb = rgb((0xEF, 0xF6, 0xFF))
            _hc.text = _h_lbl
            _hc.vertical_anchor = MSO_ANCHOR.MIDDLE
            _hp = _hc.text_frame.paragraphs[0]
            _hp.font.size, _hp.font.bold, _hp.font.color.rgb, _hp.font.name = Pt(8.5), True, rgb(NAVY), "Calibri"
        for _i, (_lbl, _cat, _pid, _rev) in enumerate(rows_data, start=1):
            for _j, _val in enumerate((_lbl, _cat, _pid, _rev)):
                _dc = tbl_shape.cell(_i, _j)
                _dc.text = _val
                _dc.vertical_anchor = MSO_ANCHOR.MIDDLE
                _dp = _dc.text_frame.paragraphs[0]
                _dp.font.size, _dp.font.color.rgb, _dp.font.name = Pt(8.5), rgb(INK), "Calibri"
                if _j == 3:
                    _dp.alignment = PP_ALIGN.RIGHT

    if not products.empty or not _cat_pareto.empty:
        s = slide("Product Pareto", "Top merchandise products and categories driving verified revenue (from pareto_analysis / product_revenue)")
        pareto_notes: list[str] = []
        if not products.empty and {"Description", "Total Revenue"}.issubset(products.columns):
            _top3_prod = ", ".join(
                f"{str(r['Description'])[:48].strip()} ({fmt_num(r['Total Revenue'])})"
                for _, r in products.head(3).iterrows()
            )
            pareto_notes.append(f"Top products: {_top3_prod}.")
        if not _cat_pareto.empty and {"entity", "gmv"}.issubset(_cat_pareto.columns):
            _cat_sorted = _cat_pareto.assign(gmv_num=pd.to_numeric(_cat_pareto["gmv"], errors="coerce")).dropna(subset=["gmv_num"]).sort_values("gmv_num", ascending=False)
            if "top_20_percent_flag" in _cat_sorted.columns and "revenue_share_pct" in _cat_sorted.columns:
                _top20 = _cat_sorted.loc[_cat_sorted["top_20_percent_flag"].astype(str).str.lower().isin({"true", "1", "yes"})]
                _top20_share = float(pd.to_numeric(_top20["revenue_share_pct"], errors="coerce").fillna(0).sum())
                pareto_notes.append(f"Top 20% categories ({len(_top20)} of {len(_cat_sorted)}) generate {_top20_share:.1f}% of category GMV.")
            elif not _cat_sorted.empty:
                pareto_notes.append(f"Top category: {str(_cat_sorted.iloc[0]['entity'])} ({fmt_num(_cat_sorted.iloc[0]['gmv_num'])}).")
        attrs = getattr(products, "attrs", {}) or {}
        if attrs.get("skus_for_80pct") is not None and not pareto_notes:
            pareto_notes.append(f"{int(attrs['skus_for_80pct']):,} of {int(attrs.get('total_skus') or 0):,} SKUs drive at least 80% of merchandise revenue.")

        _note_line = " ".join(pareto_notes) if pareto_notes else "Calculated directly from product_revenue.csv and pareto_analysis.csv."
        if _has_prod_png and _has_cat_png:
            if _sku_ref_rows:
                _fit_picture(s, _prod_png, 0.55, 1.74, 6.0, 3.58)
                _fit_picture(s, _cat_png, 6.78, 1.74, 6.0, 3.58)
                tb(s, 0.55, 5.38, 12.23, 0.40, _note_line, size=9, color=MUTED)
                _add_sku_ref_table(s, _sku_ref_rows, y=5.82)
            else:
                _fit_picture(s, _prod_png, 0.55, 1.82, 6.0, 4.35)
                _fit_picture(s, _cat_png, 6.78, 1.82, 6.0, 4.35)
                tb(s, 0.65, 6.22, 12.0, 0.65, pareto_notes or ["Calculated directly from product_revenue.csv and pareto_analysis.csv."], size=10.5, color=MUTED)
        elif _has_prod_png or _has_cat_png:
            _chosen_png = _prod_png if _has_prod_png else _cat_png
            _chart_h = 3.58 if _sku_ref_rows else 4.55
            _fit_picture(s, _chosen_png, 0.55, 1.76 if _sku_ref_rows else 1.82, 7.6, _chart_h)
            if not products.empty and {"Description", "Total Revenue"}.issubset(products.columns):
                _top_p = products.head(6 if _sku_ref_rows else 8)
                _ptbl = s.shapes.add_table(len(_top_p) + 1, 2, Inches(8.35), Inches(1.80 if _sku_ref_rows else 1.88), Inches(4.4), Inches(0.36 * (len(_top_p) + 1))).table
                _ptbl.columns[0].width, _ptbl.columns[1].width = Inches(2.85), Inches(1.55)
                for _j, _h in enumerate(("Product / Category", ml)):
                    _ptbl.cell(0, _j).text = _h
                    _ptbl.cell(0, _j).text_frame.paragraphs[0].font.size = Pt(9)
                    _ptbl.cell(0, _j).text_frame.paragraphs[0].font.bold = True
                for _i, (_, _row) in enumerate(_top_p.iterrows(), start=1):
                    _ptbl.cell(_i, 0).text = str(_row["Description"])[:32]
                    _ptbl.cell(_i, 1).text = fmt_num(_row["Total Revenue"])
                    for _cell in _ptbl.rows[_i].cells:
                        _cell.text_frame.paragraphs[0].font.size = Pt(8.5)
                        _cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if _sku_ref_rows:
                tb(s, 0.55, 5.38, 12.23, 0.40, _note_line, size=9, color=MUTED)
                _add_sku_ref_table(s, _sku_ref_rows, y=5.82)
            else:
                tb(s, 0.65, 6.45, 12.0, 0.4, pareto_notes or ["Calculated directly from pareto_analysis.csv / product_revenue.csv."], size=10.5, color=MUTED)
        elif not products.empty and {"Description", "Total Revenue"}.issubset(products.columns):
            prod = products.head(8)
            cd = CategoryChartData()
            cd.categories = [str(value)[:48] for value in prod["Description"].iloc[::-1]]
            cd.add_series("Merchandise revenue", [float(value or 0) for value in prod["Total Revenue"].iloc[::-1]])
            _bar_h = 3.50 if _sku_ref_rows else 4.5
            graph = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.78 if _sku_ref_rows else 1.9), Inches(12.1), Inches(_bar_h), cd)
            style_chart(graph.chart)
            graph.chart.has_title = False
            graph.chart.value_axis.tick_labels.number_format = "#,##0.00"
            graph.chart.value_axis.tick_labels.number_format_is_linked = False
            graph.chart.value_axis.visible = False
            graph.chart.series[0].format.fill.solid()
            graph.chart.series[0].format.fill.fore_color.rgb = rgb(BLUE)
            if _sku_ref_rows:
                tb(s, 0.55, 5.38, 12.23, 0.40, _note_line, size=9, color=MUTED)
                _add_sku_ref_table(s, _sku_ref_rows, y=5.82)
            else:
                tb(s, 0.7, 6.45, 11.8, 0.35, pareto_notes or ["Pareto is calculated on the full product table."], size=11, color=MUTED)

    # 8b cohort retention: read from cohort_payload or cohort_retention.csv and embed cohort_retention.png
    retention = (cohort_payload.get("retention") or {}) if isinstance(cohort_payload, dict) else {}
    cohort_rows = retention.get("cohorts") if isinstance(retention.get("cohorts"), list) else []
    _cohort_csv = run_dir_path / "cohort_retention.csv"
    if not cohort_rows and _cohort_csv.is_file():
        try:
            _cdf = pd.read_csv(_cohort_csv, encoding="utf-8-sig")
            _m_cols = [c for c in _cdf.columns if re.fullmatch(r"(?:month_|m)\d+", str(c), re.I)]
            if not _cdf.empty and "cohort_month" in _cdf.columns and _m_cols:
                _numeric_vals = pd.concat([pd.to_numeric(_cdf[c], errors="coerce") for c in _m_cols], ignore_index=True).dropna()
                _scale = 100.0 if (not _numeric_vals.empty and float(_numeric_vals.max()) <= 1.05) else 1.0
                cohort_rows = []
                for _, _crow in _cdf.iterrows():
                    _rates: dict[str, float] = {}
                    for _mc in _m_cols:
                        _m_idx = re.sub(r"[^0-9]", "", str(_mc))
                        _v = pd.to_numeric(_crow.get(_mc), errors="coerce")
                        if pd.notna(_v):
                            _rates[f"M{_m_idx}"] = float(_v) * _scale
                    cohort_rows.append({
                        "cohort_month": str(_crow.get("cohort_month") or ""),
                        "cohort_size": int(pd.to_numeric(_crow.get("cohort_size"), errors="coerce") or 0) if "cohort_size" in _cdf.columns else None,
                        "retention_pct": _rates,
                    })
        except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
            cohort_rows = []

    _cohort_png = run_dir_path / "cohort_retention.png"
    _has_cohort_png = _cohort_png.is_file() and _cohort_png.stat().st_size > 0
    if cohort_rows or _has_cohort_png:
        opening = retention.get("left_censored_opening_cohort") if isinstance(retention, dict) else None
        s = slide(
            f"Cohort retention — all {len(cohort_rows)} cohorts" if cohort_rows else "Cohort retention",
            "Share of each first-purchase cohort active in later months (from cohort_retention.csv)",
        )
        ages = (0, 1, 2, 3, 6, 12)
        if _has_cohort_png:
            _fit_picture(s, _cohort_png, 0.55, 1.82, 6.95, 4.55)
            if cohort_rows:
                _show_cohorts = cohort_rows[:12]
                _has_size = any(item.get("cohort_size") for item in _show_cohorts)
                _sub_ages = (1, 2, 3, 6)
                _headers = (["Cohort", "Size"] if _has_size else ["Cohort", "M0"]) + [f"M{age}" for age in _sub_ages]
                _row_h = min(0.32, 4.1 / max(len(_show_cohorts) + 1, 2))
                _ctbl = s.shapes.add_table(
                    len(_show_cohorts) + 1, len(_headers),
                    Inches(7.65), Inches(1.85), Inches(5.1), Inches(_row_h * (len(_show_cohorts) + 1))
                ).table
                for _j, _h in enumerate(_headers):
                    _ctbl.cell(0, _j).text = _h
                    _ctbl.cell(0, _j).text_frame.paragraphs[0].font.size = Pt(8.5)
                    _ctbl.cell(0, _j).text_frame.paragraphs[0].font.bold = True
                for _i, _item in enumerate(_show_cohorts, start=1):
                    _month = str(_item.get("cohort_month") or "")
                    _ctbl.cell(_i, 0).text = _month + (" *" if opening and _month == str(opening) else "")
                    _rates = _item.get("retention_pct") or {}
                    if _has_size:
                        _sz = _item.get("cohort_size")
                        _ctbl.cell(_i, 1).text = f"{int(_sz):,}" if _sz else "—"
                    else:
                        _m0 = _rates.get("M0")
                        _ctbl.cell(_i, 1).text = "—" if _m0 is None else f"{float(_m0):.0f}%"
                    for _j, _age in enumerate(_sub_ages, start=2):
                        _val = _rates.get(f"M{_age}")
                        _ctbl.cell(_i, _j).text = "—" if _val is None else f"{float(_val):.2f}%"
                    _ctbl.rows[_i].height = Inches(_row_h)
                    for _cell in _ctbl.rows[_i].cells:
                        _cell.text_frame.paragraphs[0].font.size = Pt(8)
                        _cell.margin_top = _cell.margin_bottom = Inches(0.02)
                        _cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        elif cohort_rows:
            headers = ["Cohort", "Size"] + [f"M{age}" for age in ages]
            capped_rows = cohort_rows[:24]
            half = (len(capped_rows) + 1) // 2
            blocks = [capped_rows[:half], capped_rows[half:]]
            for block_index, block in enumerate(blocks):
                if not block:
                    continue
                left = 0.6 + block_index * 6.15
                row_h = min(0.30, 4.20 / max(len(block) + 1, 2))
                table = s.shapes.add_table(len(block) + 1, len(headers), Inches(left), Inches(1.86), Inches(5.95), Inches(row_h * (len(block) + 1))).table
                for j, header in enumerate(headers):
                    table.cell(0, j).text = header
                    table.cell(0, j).text_frame.paragraphs[0].font.size = Pt(9)
                    table.cell(0, j).text_frame.paragraphs[0].font.bold = True
                for i, item in enumerate(block, start=1):
                    month = str(item.get("cohort_month") or "")
                    table.cell(i, 0).text = month + (" *" if opening and month == str(opening) else "")
                    _sz = item.get("cohort_size")
                    table.cell(i, 1).text = f"{int(_sz):,}" if _sz is not None else "—"
                    rates = item.get("retention_pct") or {}
                    for j, age in enumerate(ages, start=2):
                        value = rates.get(f"M{age}")
                        table.cell(i, j).text = "—" if value is None else f"{float(value):.2f}%"
                    table.rows[i].height = Inches(row_h)
                    for cell in table.rows[i].cells:
                        cell.text_frame.paragraphs[0].font.size = Pt(8)
                        cell.margin_top = cell.margin_bottom = Inches(0.02)
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        footnote = f"* {opening} is the opening cohort and is left-censored: its customers may have bought before the data starts. " if opening else ""
        benchmarks = retention.get("benchmarks") or {} if isinstance(retention, dict) else {}
        adjusted = (benchmarks.get("month_1_excluding_opening_cohort") or {}).get("retention_pct") if isinstance(benchmarks, dict) else None
        raw_m1 = (benchmarks.get("month_1") or {}).get("retention_pct") if isinstance(benchmarks, dict) else None
        reg_cohort = metrics_registry.get("cohort_retention") or {}
        reg_repeat = (metrics_registry.get("repeat_customer_rate") or {}).get("pct")
        repeat_clause = f" Any-later-month repeat rate: {float(reg_repeat):.2f}%." if reg_repeat is not None else ""
        if adjusted is not None and raw_m1 is not None:
            footnote += f"Month-1 retention: {float(raw_m1):.2f}% raw, {float(adjusted):.2f}% excluding the opening cohort.{repeat_clause} "
        elif reg_cohort.get("month_1_pct") is not None:
            footnote += f"Canonical Month-1 cohort retention ({reg_cohort.get('method') or 'cohort-size-weighted'}): {float(reg_cohort['month_1_pct']):.2f}%.{repeat_clause} "
        else:
            _sized_m1 = [
                (int(r.get("cohort_size") or 0), float((r.get("retention_pct") or {})["M1"]))
                for r in cohort_rows
                if isinstance((r.get("retention_pct") or {}).get("M1"), (int, float)) and int(r.get("cohort_size") or 0) > 0
            ]
            if _sized_m1:
                _sizes = sorted(sz for sz, _ in _sized_m1)
                _med_sz = _sizes[len(_sizes) // 2]
                _floor = max(5, int(round(0.05 * _med_sz))) if _med_sz >= 20 else 1
                _kept = [(sz, pct) for sz, pct in _sized_m1 if sz >= _floor] or _sized_m1
                _w_m1 = sum(sz * pct for sz, pct in _kept) / max(1, sum(sz for sz, _ in _kept))
                footnote += f"Canonical Month-1 cohort retention (cohort-size-weighted across {len(_kept)} cohorts): {_w_m1:.2f}%.{repeat_clause} "
        footnote += "— = not yet observed."
        tb(s, 0.6, 6.42, 12.1, 0.5, footnote, size=10, color=MUTED)

    ht_items = [
        ht for ht in ((getattr(a, "hypothesis_tests", None) or {}).get("tests") or [])
        if not (
            str(ht.get("effect_size_name") or "").lower() in {"eta_squared", "epsilon_squared"}
            and isinstance(ht.get("effect_size"), (int, float))
            and float(ht["effect_size"]) < 0.01
        )
    ]
    drv_block = getattr(a, "target_drivers", None) if isinstance(getattr(a, "target_drivers", None), dict) and (getattr(a, "target_drivers", None) or {}).get("available") else getattr(a, "feature_importance", None)
    fc_block = getattr(a, "forecast", None) or {}
    stat_bullets: list[str] = []
    for ht in ht_items[:4]:
        eff = ht.get("effect_size")
        eff_name = ht.get("effect_size_name", "effect")
        p_disp = fmt_p(ht.get("p_value_adjusted", ht.get("p_value")))
        if isinstance(eff, (int, float)):
            stat_bullets.append(f"• {ht.get('test')} ({ht.get('dimension')}): p {p_disp if str(p_disp).startswith('<') else '= ' + str(p_disp)}, {eff_name}={float(eff):.3f}")
        else:
            stat_bullets.append(f"• {ht.get('test')} ({ht.get('dimension')}): p {p_disp if str(p_disp).startswith('<') else '= ' + str(p_disp)}")
    if isinstance(drv_block, dict) and drv_block.get("available") and drv_block.get("features"):
        val_m = drv_block.get("validation") or {}
        low_sig = bool(drv_block.get("suppressed")) or (
            str(drv_block.get("model_quality_tag") or "").lower() == "low_explanatory_power"
        ) or (val_m.get("r2") is not None and float(val_m["r2"]) < 0.15) or (
            val_m.get("roc_auc") is not None and float(val_m["roc_auc"]) < 0.60
        )
        if not low_sig:
            top_feats = ", ".join(f"{x['feature']} ({float(x['importance']):.3f})" for x in drv_block["features"][:4])
            stat_bullets.append(f"• Top predictors of {drv_block.get('metric')}: {top_feats}")
    if fc_block.get("available") and fc_block.get("forecast") and not fc_block.get("suppressed"):
        last_fc = fc_block["forecast"][-1]
        est_v = float(last_fc.get("value") or 0.0)
        ci_w = float(last_fc.get("ci_upper") or 0.0) - float(last_fc.get("ci_lower") or 0.0)
        if ci_w <= max(abs(est_v), 1e-9):
            stat_bullets.append(f"• Forecast ({fc_block.get('method')}): {last_fc['period']} = {fmt_num(last_fc['value'])} (95% CI {fmt_num(last_fc['ci_lower'])}–{fmt_num(last_fc['ci_upper'])})")
    if stat_bullets:
        s = slide("Statistical tests & predictive drivers", "Deterministic scipy / scikit-learn / statsmodels validation (negligible η² < 0.01 & wide-CI forecasts excluded)")
        tb(s, 0.8, 1.9, 11.8, 4.6, stat_bullets, size=14)

    # 9 recommendations (skip if empty)
    recs = ctx.recommendations[:6]
    if recs:
        s = slide("Recommended actions", "Prioritised by impact vs effort; owners and KPIs in the Recommendations tab")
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

    # 10 Assumptions & Definitions Applied
    from ..business_definitions import assumptions_and_definitions_lines
    bd_lines = assumptions_and_definitions_lines((ctx.audit or {}).get("business_definitions"))
    s_bd = slide("Assumptions & Definitions Applied", "Governance contract, fiscal calendar, and evidence classification")
    tb(s_bd, 0.6, 1.80, 6.2, 0.40, "Business definitions & applied defaults", size=14, bold=True, color=NAVY)
    y_bd = 2.24
    for bdl in bd_lines[:5]:
        txt_clean = str(bdl)[:155] + ("…" if len(str(bdl)) > 155 else "")
        tb(s_bd, 0.65, y_bd, 6.1, 0.80, f"• {txt_clean}", size=10.5)
        y_bd += 0.86
    tb(s_bd, 7.0, 1.80, 5.7, 0.40, "Fact vs. Hypothesis vs. Data Gap", size=14, bold=True, color=NAVY)
    reg_p = metrics_registry.get("periods") or {}
    fy_note = f"Fiscal Calendar: {reg_p.get('fiscal_calendar') or 'Jan-Dec Calendar Year'}"
    ev_lines = [
        f"• Observed Fact: All KPIs computed deterministically in DuckDB SQL; {fy_note}.",
        "• Hypothesis / Driver: Correlations & feature drivers require controlled holdouts (observational confounders apply).",
        "• Data Gap Guardrail: Ambiguous DD/MM vs MM/DD dates, uncached Excel formulas, and cryptic ERP fields fail closed rather than guessing.",
    ]
    y_ev = 2.24
    for evl in ev_lines:
        tb(s_bd, 7.05, y_ev, 5.6, 1.25, evl, size=11)
        y_ev += 1.38

    # 11 caveats
    s = slide("Caveats and next steps", "What to keep in mind when using these numbers")
    cav = [str(i["finding"]) for i in ctx.insights if i["category"] == "Data caveat"]
    cav += [str(x) for x in ctx.assumptions]
    cav = [text[:165] + ("…" if len(text) > 165 else "") for text in cav[:5]]
    tb(s, 0.6, 1.82, 5.9, 0.4, "Top caveats", size=15, bold=True, color=NAVY)
    for i, caveat in enumerate(cav):
        tb(s, 0.75, 2.30 + i * 0.85, 5.7, 0.72, f"• {caveat}", size=11)
    tb(s, 7.0, 1.82, 5.7, 0.4, "Next steps", size=15, bold=True, color=NAVY)
    next_steps = ["Validate KPI definitions with owners", "Confirm owners and timelines for priority actions",
                  "Resolve high-severity source issues", "Schedule a repeatable refresh"]
    for i, step in enumerate(next_steps):
        tb(s, 7.1, 2.30 + i * 0.90, 5.5, 0.72, f"• {step}", size=13)

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_speaker_notes(prs, ctx)
    prs.save(path)
    return path


def check_pptx_geometry(pptx_path: str | Path) -> dict[str, Any]:
    """Programmatically verify every PPTX slide for overlaps, out-of-bounds clips, and internal text overflow."""
    import math
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    p = Path(pptx_path)
    if not p.is_file():
        return {"passed": False, "slides_checked": 0, "overlaps": [], "out_of_bounds": ["PPTX file missing"], "text_overflows": []}
    prs = Presentation(p)
    sw = prs.slide_width / 914400.0
    sh = prs.slide_height / 914400.0
    tol = 0.02
    overlaps: list[dict[str, Any]] = []
    out_of_bounds: list[dict[str, Any]] = []
    text_overflows: list[dict[str, Any]] = []

    def _box(shape) -> tuple[float, float, float, float]:
        x1 = shape.left / 914400.0
        y1 = shape.top / 914400.0
        x2 = x1 + shape.width / 914400.0
        y2 = y1 + shape.height / 914400.0
        return (x1, y1, x2, y2)

    def _estimate_text_overflow(shape, box: tuple[float, float, float, float]) -> dict[str, Any] | None:
        if not getattr(shape, "has_text_frame", False):
            return None
        tf = shape.text_frame
        raw_txt = tf.text or ""
        if not raw_txt.strip():
            return None
        box_w = max(0.25, box[2] - box[0])
        box_h = max(0.15, box[3] - box[1])
        ml = (tf.margin_left or 0) / 914400.0 if getattr(tf, "margin_left", None) is not None else 0.08
        mr = (tf.margin_right or 0) / 914400.0 if getattr(tf, "margin_right", None) is not None else 0.08
        mt = (tf.margin_top or 0) / 914400.0 if getattr(tf, "margin_top", None) is not None else 0.04
        mb = (tf.margin_bottom or 0) / 914400.0 if getattr(tf, "margin_bottom", None) is not None else 0.04
        inner_w = max(0.20, box_w - ml - mr)
        est_h = mt + mb
        for para in tf.paragraphs:
            pt = 12.0
            if getattr(para.font, "size", None) is not None:
                pt = para.font.size.pt
            else:
                for r in para.runs:
                    if getattr(r.font, "size", None) is not None:
                        pt = r.font.size.pt
                        break
            pt = max(6.0, float(pt))
            # Slightly conservative proportional glyph width factor for Calibri/Segoe/Nirmala.
            chars_per_line = max(4, int(math.floor((inner_w * 72.0) / (pt * 0.52))))
            p_text = para.text or ""
            if not p_text.strip():
                est_h += (pt * 1.15) / 72.0
                continue
            wrapped_lines = 0
            for hard_ln in p_text.splitlines():
                wrapped_lines += max(1, math.ceil(len(hard_ln) / chars_per_line))
            line_h = (pt * 1.22) / 72.0
            sa = (para.space_after.pt / 72.0) if getattr(para, "space_after", None) is not None else 0.02
            est_h += wrapped_lines * line_h + sa
        # Flag genuine overflow beyond single-line rounding tolerance.
        if est_h > box_h * 1.15 + 0.18:
            return {
                "estimated_height_in": round(est_h, 3),
                "box_height_in": round(box_h, 3),
                "overflow_in": round(est_h - box_h, 3),
                "preview": " ".join(raw_txt.split())[:80],
            }
        return None

    def _is_bg(box: tuple[float, float, float, float], shape) -> bool:
        x1, y1, x2, y2 = box
        txt = shape.text_frame.text.strip() if getattr(shape, "has_text_frame", False) else ""
        return (
            not txt
            and shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE
            and abs(x1) < 0.05 and abs(y1) < 0.05
            and abs(x2 - sw) < 0.05 and abs(y2 - sh) < 0.05
        )

    def _is_empty_container(shape) -> bool:
        if shape.shape_type != MSO_SHAPE_TYPE.AUTO_SHAPE:
            return False
        if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
            return False
        return not (getattr(shape, "has_chart", False) or getattr(shape, "has_table", False))

    for idx, slide_obj in enumerate(prs.slides, start=1):
        items: list[tuple[int, str, tuple[float, float, float, float], bool]] = []
        for si, shp in enumerate(slide_obj.shapes):
            box = _box(shp)
            if _is_bg(box, shp):
                continue
            x1, y1, x2, y2 = box
            sname = str(getattr(shp, "name", f"shape_{si}"))
            if x1 < -tol or y1 < -tol or x2 > sw + tol or y2 > sh + tol:
                out_of_bounds.append({"slide": idx, "shape": sname, "box": [round(v, 3) for v in box], "canvas": [round(sw, 3), round(sh, 3)]})
            ov = _estimate_text_overflow(shp, box)
            if ov is not None:
                text_overflows.append({"slide": idx, "shape": sname, **ov})
            items.append((si, sname, box, _is_empty_container(shp)))

        for a_i in range(len(items)):
            _, name_a, box_a, cont_a = items[a_i]
            for b_i in range(a_i + 1, len(items)):
                _, name_b, box_b, cont_b = items[b_i]
                # Decorative container card behind child textboxes inside that card is intentional;
                # still prohibit card-vs-card overlaps and non-child overlaps outside card bounds.
                ax1, ay1, ax2, ay2 = box_a
                bx1, by1, bx2, by2 = box_b
                ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
                iy = max(0.0, min(ay2, by2) - max(ay1, by1))
                if ix <= 0.03 or iy <= 0.03:
                    continue
                if cont_a and not cont_b and (ax1 - 0.02 <= bx1 and ay1 - 0.02 <= by1 and ax2 + 0.02 >= bx2 and ay2 + 0.02 >= by2):
                    continue
                if cont_b and not cont_a and (bx1 - 0.02 <= ax1 and by1 - 0.02 <= ay1 and bx2 + 0.02 >= ax2 and by2 + 0.02 >= ay2):
                    continue
                overlaps.append({
                    "slide": idx,
                    "shape_a": name_a,
                    "shape_b": name_b,
                    "intersection_inches": [round(ix, 3), round(iy, 3)],
                })

    return {
        "passed": (not overlaps and not out_of_bounds and not text_overflows),
        "slides_checked": len(prs.slides),
        "overlaps": overlaps,
        "out_of_bounds": out_of_bounds,
        "text_overflows": text_overflows,
    }
