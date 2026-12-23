from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
if TYPE_CHECKING:
    from .analyst_package.context import PackageContext
from xml.sax.saxutils import escape

# C-Suite Executive Color Palette
NAVY = "#1B365D"         # Primary: Deep Navy - titles, headers, axis labels
SLATE = "#4A5568"        # Secondary: Slate Gray - body text, grid lines, borders
ACCENT_CORAL = "#E53E3E" # Accent: Coral - primary bars, highlights, alerts
ACCENT_EMERALD = "#2F855A" # Accent: Emerald - positive trends, success metrics
BLUE = "#3182CE"         # Supporting: Blue - secondary charts, links
CHARCOAL = "#1F2937"     # Dark: Charcoal - body text
DARK_GRAY = "#4A5568"    # Dark Gray - sub-headers
SOFT_GRAY = "#F2F2F2"    # Light: Soft Gray - table striping, backgrounds
CALLOUT_BG = "#EFF6FF"   # Callout background
ZEBRA_LIGHT = "#F7FAFC"  # Zebra striping - even rows
ZEBRA_WHITE = "#FFFFFF"  # Zebra striping - odd rows
HEADER_BG = "#1B365D"    # Table header background
HEADER_TEXT = "#FFFFFF"  # Table header text


_EMPTY_TOKENS = {"none", "nan", "nat", "null", "<na>", "none%", "nan%", "n/a%"}
_RAW_FLOAT = re.compile(r"(?<![\w.])-?\d{4,}\.\d{3,}(?![\d%])")


def clean_display(text: Any) -> str:
    """Make machine values presentable: no "None"/"nan" cells, no 15-digit raw floats.

    * a cell that is exactly None / nan / NaT / null (optionally with a trailing %) becomes ``N/A``;
    * inline ``None%`` / ``nan%`` tokens become ``N/A``;
    * raw floats with 4+ integer digits and 3+ decimals (``-1494127.198997125``) are shown as ``-1,494,127.20``.
    """
    value = str(text)
    if value.strip().casefold() in _EMPTY_TOKENS:
        return "N/A"
    value = re.sub(r"(?<![\w])(?:None|nan|NaN)%", "N/A", value)
    return _RAW_FLOAT.sub(lambda match: f"{float(match.group(0)):,.2f}", value)


def protect_headings(story: list, min_height_mm: float = 55.0) -> list:
    """Never leave a heading stranded at the bottom of a page.

    * heading followed by a table or image: the two are wrapped in ``KeepTogether`` so the heading travels with its
      table (a long table still splits normally once it starts on a fresh page);
    * heading followed by text: a ``CondPageBreak`` moves the heading to the next page when less than
      ``min_height_mm`` remains, so at least a few lines of body text sit under it.
    """
    from reportlab.lib.units import mm
    from reportlab.platypus import CondPageBreak, Image, KeepTogether, Paragraph, Spacer, Table

    protected: list = []
    skip_until = -1
    for index, flowable in enumerate(story):
        if index <= skip_until:
            continue
        style = getattr(flowable, "style", None)
        is_heading = index and isinstance(flowable, Paragraph) and style is not None and getattr(style, "keepWithNext", 0)
        if is_heading:
            j = index + 1
            while j < len(story) and isinstance(story[j], Spacer):          # heading, spacer(s), table
                j += 1
            if j < len(story) and isinstance(story[j], (Table, Image, KeepTogether)):
                protected.append(KeepTogether(list(story[index:j + 1])))
                skip_until = j
                continue
            protected.append(CondPageBreak(min_height_mm * mm))
        protected.append(flowable)
    return protected


def sanitize_for_pdf(text: str) -> str:
    """Escape HTML/XML entities for ReportLab Paragraph to prevent parser exceptions.

    Converts <, >, &, and quotes to their entity equivalents.
    Preserves intentional ReportLab tags like <b>, <i> by escaping the content.
    """
    return escape(str(text))


def sanitize_for_docx(text: str) -> str:
    """Strip all HTML/XML tags from text for python-docx.

    Removes any <tag> patterns entirely, returning plain text.
    This prevents ValueError: saw </para> instead of expected </b> parser exceptions.
    """
    text = str(text)
    # Remove any HTML/XML tags entirely
    return re.sub(r'<[^>]+>', '', text)


_INLINE_MARKDOWN = re.compile(r"(\*\*[^*]+\*\*|(?<!\*)\*[^*]+\*|`[^`]+`)")


def _markdown_pdf(text: str) -> str:
    """Render a small safe subset of Markdown as ReportLab inline markup."""
    parts = []
    for token in _INLINE_MARKDOWN.split(clean_display(text)):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            parts.append(f"<b>{escape(token[2:-2])}</b>")
        elif token.startswith("*") and token.endswith("*"):
            parts.append(f"<i>{escape(token[1:-1])}</i>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(f'<font name="Courier">{escape(token[1:-1])}</font>')
        else:
            parts.append(escape(token))
    return "".join(parts)


def _markdown_docx(paragraph, text: str) -> None:
    """Add sanitized plain and inline Markdown runs to a python-docx paragraph."""
    for token in _INLINE_MARKDOWN.split(sanitize_for_docx(clean_display(text))):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            paragraph.add_run(token[2:-2]).bold = True
        elif token.startswith("*") and token.endswith("*"):
            paragraph.add_run(token[1:-1]).italic = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
        else:
            paragraph.add_run(token)


def sanitize_text(text: str, target: str = "both") -> str:
    """Unified sanitization for report generation.

    Args:
        text: The text to sanitize
        target: "pdf", "docx", or "both"

    Returns:
        Sanitized text safe for the target format(s)
    """
    text = str(text)
    if target in ("pdf", "both"):
        text = sanitize_for_pdf(text)
    if target in ("docx", "both"):
        text = sanitize_for_docx(text)
    return text


_UNICODE_PDF_FONT_CACHE: dict[str, tuple[str, str]] = {}
_INDIC_CHAR_RANGE_RE = re.compile(r"[\u0900-\u0dff]")


def has_indic_text(text: Any) -> bool:
    return bool(_INDIC_CHAR_RANGE_RE.search(str(text or "")))


def _find_indic_font_files() -> list[tuple[Path, Path | None, int, int]]:
    """Return candidate ``(regular_path, bold_path, reg_subidx, bold_subidx)`` for Indic scripts."""
    out: list[tuple[Path, Path | None, int, int]] = []
    nirmala_ttc = Path(r"C:\Windows\Fonts\Nirmala.ttc")
    if nirmala_ttc.is_file():
        out.append((nirmala_ttc, nirmala_ttc, 0, 1))
    linux_candidates = (
        (Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"), Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf")),
        (Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.otf"), Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.otf")),
        (Path("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf"), None),
        (Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"), Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf")),
        (Path("/System/Library/Fonts/Kohinoor.ttc"), Path("/System/Library/Fonts/Kohinoor.ttc")),
    )
    for reg_p, bold_p in linux_candidates:
        if reg_p.is_file():
            out.append((reg_p, bold_p if (bold_p and bold_p.is_file()) else None, 0, 0))
    if not out:
        for base in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
            if not base.is_dir():
                continue
            for pattern in ("*Devanagari*.ttf", "*NotoSansDevanagari*.ttf", "*Lohit-Deva*.ttf", "*FreeSans*.ttf"):
                for match in sorted(base.rglob(pattern)):
                    if match.is_file():
                        out.append((match, None, 0, 0))
                        break
                if out:
                    break
            if out:
                break
    return out


def preferred_indic_mpl_font_properties():
    """Return a matplotlib FontProperties with Devanagari/Indic glyphs if available."""
    try:
        from matplotlib import font_manager

        for reg_p, _, _, _ in _find_indic_font_files():
            if reg_p.suffix.lower() == ".ttf":
                return font_manager.FontProperties(fname=str(reg_p))
        for family in ("Nirmala UI", "Lohit Devanagari", "Noto Sans Devanagari", "FreeSans"):
            try:
                found = font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
                if found:
                    return font_manager.FontProperties(fname=found)
            except Exception:
                continue
    except Exception:
        pass
    return None


def preferred_mpl_sans_fonts(has_indic: bool = False) -> list[str]:
    """Return matplotlib font.sans-serif order, prioritizing an installed Indic font when needed."""
    base = ["DejaVu Sans", "Nirmala UI", "Arial"]
    if not has_indic:
        return base
    installed_indic: list[str] = []
    try:
        from matplotlib import font_manager

        for reg_p, _, _, _ in _find_indic_font_files():
            if reg_p.suffix.lower() == ".ttf":
                try:
                    font_manager.fontManager.addfont(str(reg_p))
                    prop_name = font_manager.FontProperties(fname=str(reg_p)).get_name()
                    if prop_name and prop_name not in installed_indic:
                        installed_indic.append(prop_name)
                except Exception:
                    pass
        for family in ("Nirmala UI", "Lohit Devanagari", "Noto Sans Devanagari", "FreeSans"):
            if family in installed_indic:
                continue
            try:
                if font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False):
                    installed_indic.append(family)
            except Exception:
                continue
    except Exception:
        pass
    return [*installed_indic, *[f for f in base if f not in installed_indic]]


def register_pdf_unicode_fonts(sample_text: str = "") -> tuple[str, str]:
    """Register Unicode TrueType fonts for ReportLab PDF generation (Indic/Latin-Extended safe)."""
    needs_indic = has_indic_text(sample_text)
    cache_key = "indic" if needs_indic else "latin_ext"
    if cache_key in _UNICODE_PDF_FONT_CACHE:
        return _UNICODE_PDF_FONT_CACHE[cache_key]

    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import os
    except Exception:
        return ("Helvetica", "Helvetica-Bold")

    if needs_indic:
        for idx, (reg_p, bold_p, reg_sub, bold_sub) in enumerate(_find_indic_font_files()):
            reg_name = f"DPIndic_{idx}"
            bold_name = f"DPIndicBold_{idx}"
            try:
                if reg_name not in pdfmetrics.getRegisteredFontNames():
                    kw = {"subfontIndex": reg_sub} if reg_p.suffix.lower() == ".ttc" else {}
                    pdfmetrics.registerFont(TTFont(reg_name, str(reg_p), **kw))
                if bold_name not in pdfmetrics.getRegisteredFontNames():
                    target_bold = bold_p or reg_p
                    try:
                        bkw = {"subfontIndex": bold_sub} if target_bold.suffix.lower() == ".ttc" else {}
                        pdfmetrics.registerFont(TTFont(bold_name, str(target_bold), **bkw))
                    except Exception:
                        pdfmetrics.registerFont(TTFont(bold_name, str(reg_p), **({"subfontIndex": reg_sub} if reg_p.suffix.lower() == ".ttc" else {})))
                pair = (reg_name, bold_name)
                _UNICODE_PDF_FONT_CACHE[cache_key] = pair
                return pair
            except Exception:
                continue

    try:
        import matplotlib
        ttf_dir = Path(os.path.dirname(matplotlib.__file__)) / "mpl-data" / "fonts" / "ttf"
        reg_ttf = ttf_dir / "DejaVuSans.ttf"
        bold_ttf = ttf_dir / "DejaVuSans-Bold.ttf"
        if reg_ttf.is_file() and bold_ttf.is_file():
            if "DPDejaVu" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DPDejaVu", str(reg_ttf)))
            if "DPDejaVuBold" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DPDejaVuBold", str(bold_ttf)))
            pair = ("DPDejaVu", "DPDejaVuBold")
            _UNICODE_PDF_FONT_CACHE[cache_key] = pair
            return pair
    except Exception:
        pass

    return ("Helvetica", "Helvetica-Bold")


def _kpi_parts(line: str) -> tuple[str, str] | None:
    if not line.startswith("KPI |"):
        return None
    parts = [part.strip() for part in line.split("|", 2)]
    return (parts[1], parts[2]) if len(parts) == 3 else None


def _executive_kpi_parts(line: str) -> tuple[str, str, str] | None:
    """Parse executive KPI callout: EXEC_KPI | Key | Value | Note"""
    if not line.startswith("EXEC_KPI |"):
        return None
    parts = [part.strip() for part in line.split("|", 3)]
    if len(parts) == 4:
        return (parts[1], parts[2], parts[3])
    return None


def _table_parts(line: str) -> list[str] | None:
    """Parse table row: TABLE | Col1 | Col2 | Col3 ..."""
    if not line.startswith("TABLE |"):
        return None
    return [part.strip() for part in line.split("|")[1:]]


def _table_header(line: str) -> list[str] | None:
    """Parse table header: TABLE_HEADER | Col1 | Col2 | Col3 ..."""
    if not line.startswith("TABLE_HEADER |"):
        return None
    return [part.strip() for part in line.split("|")[1:]]


def pdf_report(path: str | Path, title: str, lines: Iterable[str], images: Iterable[str | Path] = ()) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    navy = colors.HexColor(NAVY)
    slate = colors.HexColor(SLATE)
    soft_gray = colors.HexColor(SOFT_GRAY)
    coral = colors.HexColor(ACCENT_CORAL)
    emerald = colors.HexColor(ACCENT_EMERALD)
    callout_bg = colors.HexColor(CALLOUT_BG)
    charcoal = colors.HexColor(CHARCOAL)
    zebra_light = colors.HexColor(ZEBRA_LIGHT)
    header_bg = colors.HexColor(HEADER_BG)
    header_text = colors.HexColor(HEADER_TEXT)

    line_list = list(lines)
    base_font, bold_font = register_pdf_unicode_fonts("\n".join([str(title), *(str(x) for x in line_list[:80])]))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="DPTitle", parent=styles["Title"], fontName=bold_font,
        fontSize=24, leading=32, textColor=navy, alignment=TA_LEFT, spaceAfter=20))
    styles.add(ParagraphStyle(name="DPH1", parent=styles["Heading1"], fontName=bold_font,
        fontSize=18, leading=25, textColor=navy, spaceBefore=18, spaceAfter=10, keepWithNext=True))
    styles.add(ParagraphStyle(name="DPH2", parent=styles["Heading2"], fontName=bold_font,
        fontSize=14, leading=20, textColor=slate, spaceBefore=12, spaceAfter=8, keepWithNext=True))
    styles.add(ParagraphStyle(name="DPBody", parent=styles["BodyText"], fontName=base_font,
        fontSize=11, leading=15, textColor=charcoal, spaceAfter=6))
    styles.add(ParagraphStyle(name="DPSmall", parent=styles["BodyText"], fontName=base_font, fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="DPCode", parent=styles["BodyText"], fontName="Courier", fontSize=9,
        leading=12, leftIndent=8, rightIndent=8, backColor=soft_gray, borderPadding=6, spaceBefore=3, spaceAfter=6))
    styles.add(ParagraphStyle(name="DPBullet", parent=styles["BodyText"], fontName=base_font,
        fontSize=11, leading=15, textColor=charcoal, leftIndent=20, bulletIndent=10, spaceAfter=4))

    image_paths = [Path(item) for item in images]
    image_lookup = {item.name: item for item in image_paths}
    embedded_charts: set[str] = set()

    story = [Paragraph(_markdown_pdf(title), styles["DPTitle"])]
    exec_kpis: list[tuple[str, str, str]] = []  # key, value, note for executive cards
    regular_kpis: list[tuple[str, str]] = []  # for table
    table_rows: list[list[str]] = []
    table_headers: list[str] = []

    def flush_executive_kpis() -> None:
        """Add styled KPI callout cards at the top of Executive Summary."""
        if not exec_kpis:
            return
        for key, value, note in exec_kpis:
            card = Table([[Paragraph("<b>" + _markdown_pdf(key) + "</b>", styles["DPSmall"]),
                           Paragraph(_markdown_pdf(value), styles["DPBody"])]],
                          colWidths=[80 * mm, 75 * mm])
            card.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), callout_bg),
                ("GRID", (0, 0), (-1, -1), 0.5, slate),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LINEBELOW", (0, 0), (-1, -1), 2, coral),
            ]))
            story.append(KeepTogether([card, Spacer(1, 5)]))
        story.append(Spacer(1, 12))

    def flush_kpis() -> None:
        if not regular_kpis:
            return
        rows = [[Paragraph("<b>Metric</b>", styles["DPSmall"]), Paragraph("<b>Value</b>", styles["DPSmall"])]]
        rows.extend([[Paragraph(_markdown_pdf(a), styles["DPSmall"]), Paragraph(_markdown_pdf(b), styles["DPSmall"])] for a, b in regular_kpis])
        table = Table(rows, colWidths=[105 * mm, 65 * mm], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), header_bg), ("TEXTCOLOR", (0, 0), (-1, 0), header_text),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            # Zebra striping
            *[("BACKGROUND", (0, i), (-1, i), zebra_light) for i in range(1, len(rows), 2)],
        ]))
        story.append(KeepTogether([table, Spacer(1, 10)]))
        regular_kpis.clear()

    def flush_table() -> None:
        if not table_rows:
            return
        # Build table with headers
        if table_headers:
            rows = [[Paragraph("<b>" + _markdown_pdf(h) + "</b>", styles["DPSmall"]) for h in table_headers]]
        else:
            rows = []
        rows.extend([[Paragraph(_markdown_pdf(cell), styles["DPSmall"]) for cell in row] for row in table_rows])

        # Calculate column widths
        num_cols = len(rows[0]) if rows else 1
        col_width = 160 * mm / max(num_cols, 1)

        table = Table(rows, colWidths=[col_width] * num_cols, repeatRows=1 if table_headers else 0, hAlign="LEFT")

        style_cmds = [
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        if table_headers:
            style_cmds.extend([
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), header_text),
            ])
        # Zebra striping for data rows
        data_start = 1 if table_headers else 0
        for i in range(data_start, len(rows), 2):
            style_cmds.append(("BACKGROUND", (0, i), (-1, i), zebra_light))

        table.setStyle(TableStyle(style_cmds))
        story.append(KeepTogether([table, Spacer(1, 10)]))
        table_rows.clear()
        table_headers.clear()

    for raw in line_list:
        line = str(raw).rstrip()

        if line.startswith("CHART |"):
            flush_table()
            flush_kpis()
            flush_executive_kpis()
            parts = [part.strip() for part in line.split("|", 5)]
            if len(parts) == 6:
                _, filename, chart_title, observation, hypothesis, recommendation = parts
                story.append(Paragraph(_markdown_pdf(chart_title), styles["DPH2"]))
                image = image_lookup.get(Path(filename).name)
                if image and image.is_file():
                    story.append(Image(str(image), width=170 * mm, height=115 * mm, kind="proportional"))
                    embedded_charts.add(image.name)
                for label, value in (("Observation", observation), ("Hypothesis", hypothesis), ("Recommendation", recommendation)):
                    story.append(Paragraph("<b>" + label + ":</b> " + _markdown_pdf(value), styles["DPBody"]))
                story.append(Spacer(1, 8))
            continue

        # Check for executive KPI
        exec_pair = _executive_kpi_parts(line)
        if exec_pair:
            exec_kpis.append(exec_pair)
            continue

        # Check for regular KPI
        pair = _kpi_parts(line)
        if pair:
            regular_kpis.append(pair)
            continue

        # Check for table header
        header = _table_header(line)
        if header:
            flush_table()
            table_headers = header
            continue

        # Check for table row
        row = _table_parts(line)
        if row:
            if not table_headers and row:
                # First row becomes header if no explicit header
                table_headers = row
            else:
                table_rows.append(row)
            continue

        # Flush any pending tables/KPIs
        flush_table()
        flush_kpis()
        flush_executive_kpis()
        exec_kpis.clear()

        if not line:
            story.append(Spacer(1, 4))
        elif line.startswith("CALLOUT |"):
            box = Table([[Paragraph(_markdown_pdf(line.split("|", 1)[1].strip()), styles["DPBody"])]], colWidths=[170 * mm])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), callout_bg),
                ("LINEBEFORE", (0, 0), (0, -1), 4, coral),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]))
            story.extend([box, Spacer(1, 10)])
        elif line.startswith("### "):
            story.append(Paragraph(_markdown_pdf(line[4:]), styles["DPH2"]))
        elif line.startswith("## "):
            story.append(Paragraph(_markdown_pdf(line[3:]), styles["DPH1"]))
        elif line.startswith("CODE |"):
            story.append(Paragraph(_markdown_pdf(line.split("|", 1)[1].strip()), styles["DPCode"]))
        elif line.startswith("- ") or line.startswith("* "):
            story.append(Paragraph("&#8226; " + _markdown_pdf(line[2:]), styles["DPBullet"]))
        else:
            story.append(Paragraph(_markdown_pdf(line).replace("$", ""), styles["DPBody"]))

    flush_table()
    flush_kpis()
    flush_executive_kpis()

    for image in image_paths:
        if image.is_file() and image.name not in embedded_charts:
            story.extend([Spacer(1, 10), Image(str(image), width=170 * mm, height=115 * mm, kind="proportional")])

    def page(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont(base_font, 9)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.drawString(15 * mm, 10 * mm, "DataPilot AI | Analytics")
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, rightMargin=25 * mm, leftMargin=25 * mm,
        topMargin=25 * mm, bottomMargin=25 * mm, title=title, author="DataPilot AI").build(
        protect_headings(story), onFirstPage=page, onLaterPages=page)


def docx_report(path: str | Path, title: str, lines: Iterable[str], images: Iterable[str | Path] = ()) -> None:
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    # Set default font
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(CHARCOAL.lstrip("#"))
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)

    # Configure heading styles
    for name, size, color in (("Title", 24, NAVY), ("Heading 1", 18, NAVY), ("Heading 2", 14, DARK_GRAY)):
        style = document.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
        if name == "Title":
            style.paragraph_format.space_after = Pt(20)
        elif name == "Heading 1":
            style.paragraph_format.space_before = Pt(18)
            style.paragraph_format.space_after = Pt(10)
            style.paragraph_format.keep_with_next = True
        elif name == "Heading 2":
            style.paragraph_format.space_before = Pt(12)
            style.paragraph_format.space_after = Pt(8)
            style.paragraph_format.keep_with_next = True

    document.add_heading(sanitize_for_docx(title), 0)
    image_paths = [Path(item) for item in images]
    image_lookup = {item.name: item for item in image_paths}
    embedded_charts: set[str] = set()
    kpis: list[tuple[str, str]] = []
    exec_kpis: list[tuple[str, str, str]] = []  # key, value, note
    table_rows: list[list[str]] = []
    table_headers: list[str] = []

    def shade(cell, fill: str) -> None:
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), fill.lstrip("#"))
        cell._tc.get_or_add_tcPr().append(shd)

    def set_cell_borders(cell, **kwargs):
        """Set cell borders."""
        borders = OxmlElement("w:tcBorders")
        for edge, attrs in kwargs.items():
            element = OxmlElement(f"w:{edge}")
            for k, v in attrs.items():
                element.set(qn(f"w:{k}"), str(v))
            borders.append(element)
        cell._tc.get_or_add_tcPr().append(borders)

    def set_markdown_cell(cell, text: str) -> None:
        paragraph = cell.paragraphs[0]
        for run in list(paragraph.runs):
            run._element.getparent().remove(run._element)
        _markdown_docx(paragraph, text)

    def add_kpi_card(label: str, value: str, note: str = "") -> None:
        """Add an executive KPI callout card."""
        table = document.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        hdr_cells = table.rows[0].cells
        set_markdown_cell(hdr_cells[0], label)
        set_markdown_cell(hdr_cells[1], value)
        for cell in hdr_cells:
            shade(cell, SOFT_GRAY)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
            for run in cell.paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))
                run.font.size = Pt(10)
        # Set column widths
        hdr_cells[0].width = Inches(2.5)
        hdr_cells[1].width = Inches(3.5)

        # Add border accent
        set_cell_borders(hdr_cells[0], left={"val": "single", "sz": "12", "color": ACCENT_CORAL.lstrip("#")})
        set_cell_borders(hdr_cells[1], right={"val": "single", "sz": "12", "color": ACCENT_CORAL.lstrip("#")})

        if note:
            note_para = document.add_paragraph(sanitize_for_docx(note))
            note_para.runs[0].font.size = Pt(9)
            note_para.runs[0].font.color.rgb = RGBColor.from_string(SLATE.lstrip("#"))
            note_para.runs[0].italic = True

        document.add_paragraph()  # spacing

    def flush_exec_kpis() -> None:
        if not exec_kpis:
            return
        for key, value, note in exec_kpis:
            add_kpi_card(key, value, note)
        exec_kpis.clear()

    def flush_kpis() -> None:
        if not kpis:
            return
        table = document.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        head = table.rows[0].cells
        head[0].text, head[1].text = "Metric", "Value"
        for cell in head:
            shade(cell, DARK_GRAY)
            for run in cell.paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))
                run.font.size = Pt(9)
        for i, (label, value) in enumerate(kpis):
            cells = table.add_row().cells
            set_markdown_cell(cells[0], label)
            set_markdown_cell(cells[1], value)
            for cell in cells:
                shade(cell, SOFT_GRAY if i % 2 == 0 else ZEBRA_WHITE)
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)
        kpis.clear()

    def flush_table() -> None:
        if not table_rows:
            return

        num_cols = len(table_headers) if table_headers else (len(table_rows[0]) if table_rows else 1)
        table = document.add_table(rows=1, cols=num_cols)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.LEFT

        # Add header row
        if table_headers:
            head = table.rows[0].cells
            for i, h in enumerate(table_headers):
                set_markdown_cell(head[i], h)
                shade(head[i], HEADER_BG)
                for run in head[i].paragraphs[0].runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor.from_string(HEADER_TEXT.lstrip("#"))
                    run.font.size = Pt(9)
                # Center align header
                head[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            # Remove the empty first row
            tbl = table._tbl
            tr = table.rows[0]._tr
            tbl.remove(tr)

        # Add data rows
        for i, row_data in enumerate(table_rows):
            cells = table.add_row().cells
            for j, cell_data in enumerate(row_data):
                if j < num_cols:
                    set_markdown_cell(cells[j], cell_data)
                    shade(cells[j], ZEBRA_LIGHT if i % 2 == 0 else ZEBRA_WHITE)
                    for run in cells[j].paragraphs[0].runs:
                        run.font.size = Pt(9)

        # Set column widths
        for row in table.rows:
            for j, cell in enumerate(row.cells):
                cell.width = Inches(6.5 / num_cols)

        document.add_paragraph()  # spacing
        table_rows.clear()
        table_headers.clear()

    for raw in lines:
        line = str(raw).rstrip()

        if line.startswith("CHART |"):
            flush_table()
            flush_kpis()
            flush_exec_kpis()
            parts = [part.strip() for part in line.split("|", 5)]
            if len(parts) == 6:
                _, filename, chart_title, observation, hypothesis, recommendation = parts
                heading = document.add_heading(level=2)
                _markdown_docx(heading, chart_title)
                image = image_lookup.get(Path(filename).name)
                if image and image.is_file():
                    document.add_picture(str(image), width=Inches(6.25))
                    embedded_charts.add(image.name)
                for label, value in (("Observation", observation), ("Hypothesis", hypothesis), ("Recommendation", recommendation)):
                    paragraph = document.add_paragraph()
                    paragraph.add_run(label + ": ").bold = True
                    _markdown_docx(paragraph, value)
            continue

        # Check for executive KPI
        exec_pair = _executive_kpi_parts(line)
        if exec_pair:
            exec_kpis.append(exec_pair)
            continue

        # Check for regular KPI
        pair = _kpi_parts(line)
        if pair:
            kpis.append(pair)
            continue

        # Check for table header
        header = _table_header(line)
        if header:
            flush_table()
            table_headers = header
            continue

        # Check for table row
        row = _table_parts(line)
        if row:
            if not table_headers and row:
                table_headers = row
            else:
                table_rows.append(row)
            continue

        # Flush any pending tables/KPIs
        flush_table()
        flush_kpis()
        flush_exec_kpis()

        if not line:
            continue
        if line.startswith("CALLOUT |"):
            cell = document.add_table(rows=1, cols=1).cell(0, 0)
            _markdown_docx(cell.paragraphs[0], line.split("|", 1)[1].strip())
            shade(cell, CALLOUT_BG)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.line_spacing = 1.5
            borders = OxmlElement("w:tcBorders")
            left = OxmlElement("w:left")
            left.set(qn("w:val"), "single")
            left.set(qn("w:sz"), "18")
            left.set(qn("w:color"), ACCENT_CORAL.lstrip("#"))
            borders.append(left)
            cell._tc.get_or_add_tcPr().append(borders)
        elif line.startswith("## "):
            heading = document.add_heading(level=1)
            _markdown_docx(heading, line[3:])
        elif line.startswith("### "):
            heading = document.add_heading(level=2)
            _markdown_docx(heading, line[4:])
        elif line.startswith("- ") or line.startswith("* "):
            p = document.add_paragraph(style="List Bullet")
            _markdown_docx(p, line[2:])
            p.paragraph_format.line_spacing = 1.15
        elif line.startswith("CODE |"):
            paragraph = document.add_paragraph()
            _markdown_docx(paragraph, line.split("|", 1)[1].strip())
            run = paragraph.runs[-1] if paragraph.runs else paragraph.add_run("")
            run.font.name, run.font.size = "Consolas", Pt(9)
        else:
            paragraph = document.add_paragraph()
            _markdown_docx(paragraph, line.replace("$", ""))

    flush_table()
    flush_kpis()
    flush_exec_kpis()

    for image in image_paths:
        if image.is_file() and image.name not in embedded_charts:
            document.add_picture(str(image), width=Inches(6.25))
    document.save(path)


def _build_executive_narrative(ctx) -> str:
    """Build dynamic executive narrative from KPIs when strategic insights are not available."""
    a = ctx.analysis
    if a.sampled:
        source_rows = ctx.source_row_count
        analyzed_rows = a.n_rows
        row_context = f"from a deterministic sample of {analyzed_rows:,} rows from {source_rows:,} total"
    else:
        analyzed_rows = a.n_rows
        row_context = f"from {analyzed_rows:,} rows"

    # Build narrative from available KPIs
    kpi_parts = []

    # Get total revenue if available
    metric_total = None
    for k in a.kpis:
        if k.get("key") in ("metric_total", "total_gmv", "Total Revenue"):
            metric_total = k
            break

    if metric_total and isinstance(metric_total.get("value"), (int, float)):
        kpi_parts.append(f"{metric_total['value']:,.2f} net revenue generated")

    # Get total orders
    total_orders = None
    for k in a.kpis:
        if "order" in k.get("key", "").lower():
            total_orders = k.get("value")
            break

    if total_orders:
        kpi_parts.append(f"across {int(total_orders):,} orders")

    # Get unique customers for retention context
    n_customers = a.customers.get("total_unique", None) if isinstance(a.customers, dict) else None
    if n_customers:
        kpi_parts.append(f"from {int(n_customers):,} unique customers")

    # Check for data quality
    dq = ctx.overall_dq
    if dq.get("after"):
        dq_score = f"{dq['after']:.0f}/100"
        if dq_score.startswith("9"):
            kpi_parts.append(f"with excellent data quality ({dq_score})")
    else:
        kpi_parts.append("data cleaned and validated")

    # Generate narrative string
    if kpi_parts:
        narrative = ". ".join(kpi_parts)
        if row_context and "sample" not in row_context.lower():
            narrative += f" across {analyzed_rows:,} rows"
        elif row_context:
            narrative += f" ({row_context})"
        return narrative + "."

    return f"Dataset profiled and analyzed {row_context}. Key metrics extracted and validated."


# =============================================================================
# PPTX Executive Presentation Generator
# =============================================================================

def build_executive_presentation(
    path: str | Path,
    title: str,
    ctx: PackageContext,
    images: list[str | Path] = None,
) -> None:
    """
    Build executive presentation (PPTX) with:
    - Title slide
    - Executive Summary with KPI callouts
    - Top-3 Executive Decisions
    - Causal Guardrails & Experiment Design
    - Visual Analytics (charts)
    - Key Insights & Recommendations
    """
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.shapes import MSO_SHAPE
    import re
    from .analyst_package.presentation_format import presentation_kpi_display, source_currency_text

    images = images or []
    image_paths = [Path(item) for item in images]
    image_lookup = {item.name: item for item in image_paths}

    # Color palette (matching report_styling.py)
    NAVY = RGBColor.from_string("1B365D")
    SLATE = RGBColor.from_string("4A5568")
    CORAL = RGBColor.from_string("E53E3E")
    EMERALD = RGBColor.from_string("2F855A")
    BLUE = RGBColor.from_string("3182CE")
    CHARCOAL = RGBColor.from_string("1F2937")
    SOFT_GRAY = RGBColor.from_string("F2F2F2")
    CALLOUT_BG = RGBColor.from_string("EFF6FF")
    WHITE = RGBColor.from_string("FFFFFF")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def add_background(slide, color: RGBColor):
        """Set slide background color."""
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_shape(slide, left, top, width, height, fill_color: RGBColor, line_color=None):
        """Add a rectangle shape."""
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
        if line_color:
            shape.line.color.rgb = line_color
        else:
            shape.line.fill.background()
        return shape

    def add_text_box(slide, left, top, width, height, text: str, font_size=14, bold=False, color=CHARCOAL, alignment=PP_ALIGN.LEFT, font_name="Calibri"):
        """Add a text box with formatted text."""
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = source_currency_text(text)
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = font_name
        p.alignment = alignment
        return txBox

    def add_rich_text_box(slide, left, top, width, height, runs: list[dict]):
        """Add a text box with multiple formatted runs."""
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        for run_data in runs:
            run = p.add_run()
            run.text = source_currency_text(run_data.get("text", ""))
            run.font.size = Pt(run_data.get("size", 14))
            run.font.bold = run_data.get("bold", False)
            run.font.italic = run_data.get("italic", False)
            run.font.color.rgb = run_data.get("color", CHARCOAL)
            run.font.name = run_data.get("font", "Calibri")
        p.alignment = run_data.get("alignment", PP_ALIGN.LEFT)
        return txBox

    def add_callout_box(slide, left, top, width, height, title: str, value: str, note: str = ""):
        """Add a KPI callout card."""
        # Background card
        card = add_shape(slide, left, top, width, height, CALLOUT_BG)
        card.line.color.rgb = CORAL
        card.line.width = Pt(2)

        # Title
        add_text_box(slide, left + Inches(0.2), top + Inches(0.1), width - Inches(0.4), Inches(0.4),
                     title, font_size=11, bold=True, color=NAVY)

        # Value
        add_text_box(slide, left + Inches(0.2), top + Inches(0.5), width - Inches(0.4), Inches(0.6),
                     value, font_size=24, bold=True, color=CHARCOAL)

        # Note
        if note:
            add_text_box(slide, left + Inches(0.2), top + Inches(1.1), width - Inches(0.4), Inches(0.4),
                         note, font_size=10, color=SLATE)

    # ===========================================================================
    # SLIDE 1: Title Slide
    # ===========================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    add_background(slide, NAVY)

    # Accent bar
    add_shape(slide, Inches(0), Inches(0), Inches(0.15), Inches(7.5), CORAL)

    # Title
    add_text_box(slide, Inches(1.0), Inches(1.5), Inches(11), Inches(1.5),
                 title, font_size=44, bold=True, color=WHITE)

    # Subtitle
    add_text_box(slide, Inches(1.0), Inches(3.2), Inches(11), Inches(0.8),
                 f"Run ID: {ctx.run_id}  •  Generated: {ctx.generated_at}",
                 font_size=18, color=RGBColor.from_string("94A3B8"))

    # Data scope
    scope_text = f"{ctx.analysis.n_rows:,} rows analysed"
    if ctx.analysis.sampled:
        scope_text = f"Repeatable sample of {ctx.analysis.n_rows:,} from {ctx.source_row_count:,} source rows"
    add_text_box(slide, Inches(1.0), Inches(4.2), Inches(11), Inches(0.5),
                 scope_text, font_size=16, color=RGBColor.from_string("CBD5E1"))

    # ===========================================================================
    # SLIDE 2: Executive Summary with KPI Callouts
    # ===========================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, WHITE)

    # Header bar
    add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
    add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                 "Executive Summary", font_size=32, bold=True, color=WHITE)

    # Executive Answer in Brief - dynamically generated from KPIs
    headline = _build_executive_narrative(ctx)
    if not headline:
        headline = "Strategic insight available."

    add_text_box(slide, Inches(0.6), Inches(1.4), Inches(12), Inches(0.5),
                 "Executive Answer in Brief", font_size=16, bold=True, color=CORAL)
    add_text_box(slide, Inches(0.6), Inches(1.9), Inches(12), Inches(1.0),
                 headline, font_size=16, color=CHARCOAL)

    # KPI Callouts row
    kpi_y = Inches(3.2)
    kpi_width = Inches(2.8)
    kpi_height = Inches(1.6)
    kpi_gap = Inches(0.3)

    for i, kpi in enumerate(ctx.analysis.kpis[:4]):
        x = Inches(0.6) + i * (kpi_width + kpi_gap)
        add_callout_box(slide, x, kpi_y, kpi_width, kpi_height,
                        kpi["name"], presentation_kpi_display(kpi), source_currency_text(kpi["definition"]))

    # Data Quality Score
    if ctx.overall_dq.get("after") is not None:
        o = ctx.overall_dq
        x = Inches(0.6) + 4 * (kpi_width + kpi_gap)
        rag_color = EMERALD if o["after"] >= 95 else RGBColor.from_string("F59E0B") if o["after"] >= 85 else CORAL
        add_callout_box(slide, x, kpi_y, kpi_width, kpi_height,
                        "Data Quality", f"{o['after']:.1f}/100", f"({o['rag']}) — Was {o['before']:.1f}")

    # ===========================================================================
    # SLIDE 3: Top-3 Executive Decisions
    # ===========================================================================
    decisions = _get_executive_decisions(ctx)
    if decisions:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_background(slide, WHITE)

        # Header
        add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
        add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                     "Top 3 Executive Decisions", font_size=32, bold=True, color=WHITE)

        for i, d in enumerate(decisions):
            y = Inches(1.4) + i * Inches(1.9)
            # Decision number badge
            badge = add_shape(slide, Inches(0.6), y, Inches(0.6), Inches(0.6), CORAL)
            tf = badge.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = str(d["rank"])
            p.font.size = Pt(24)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.CENTER
            tf.paragraphs[0].space_before = Pt(0)
            tf.paragraphs[0].space_after = Pt(0)
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE

            # Decision text
            add_text_box(slide, Inches(1.4), y, Inches(11), Inches(0.5),
                         f"Decision #{d['rank']}: {d['decision']}", font_size=18, bold=True, color=CHARCOAL)

            # Rationale
            add_text_box(slide, Inches(1.4), y + Inches(0.55), Inches(11), Inches(0.5),
                         f"Rationale: {d['rationale']}", font_size=12, color=SLATE)

            # Confidence & Next Step
            conf_color = EMERALD if d["confidence"] == "High" else RGBColor.from_string("F59E0B")
            add_rich_text_box(slide, Inches(1.4), y + Inches(1.05), Inches(11), Inches(0.5), [
                {"text": f"Confidence: ", "size": 12, "bold": True, "color": CHARCOAL},
                {"text": d["confidence"], "size": 12, "bold": True, "color": conf_color},
                {"text": f"  |  Next Step: {d['next_step']}", "size": 12, "color": SLATE},
            ])

    # ===========================================================================
    # SLIDE 4: Causal Guardrails & Experiment Design
    # ===========================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, WHITE)

    # Header
    add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
    add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                 "Causal Guardrails & Experiment Design", font_size=32, bold=True, color=WHITE)

    guardrails = [
        "All relationships reported are associative, not causal. Observational data cannot establish causality without controlled experimentation.",
        "Confounding variables (seasonality, marketing spend, pricing changes, customer segment shifts) may influence observed patterns.",
        "Recommended experiment design: A/B test with randomized holdout groups (minimum 10% holdout, 95% power, 4-week minimum run).",
        "Pre-register primary metric, segment definitions, and stopping rules before launch to avoid p-hacking.",
        "Monitor guardrail metrics (churn, support tickets, refund rate) alongside primary KPI to detect adverse effects early.",
    ]

    for i, g in enumerate(guardrails):
        y = Inches(1.4) + i * Inches(1.1)
        # Bullet
        add_text_box(slide, Inches(0.6), y, Inches(0.4), Inches(0.8),
                     "▸", font_size=20, bold=True, color=CORAL)
        # Text
        add_text_box(slide, Inches(1.1), y, Inches(11.5), Inches(0.9),
                     g, font_size=14, color=CHARCOAL)

    # ===========================================================================
    # SLIDE: Top Revenue-Generating Products
    # ===========================================================================
    if hasattr(ctx, "product_revenue") and ctx.product_revenue is not None and not ctx.product_revenue.empty:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_background(slide, WHITE)

        add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
        add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                     "Top Revenue-Generating Products (SKU Pareto Analysis)", font_size=32, bold=True, color=WHITE)

        pr_df = ctx.product_revenue.head(8)
        top_sku = str(pr_df.iloc[0]["Description"])
        top_rev = float(pr_df.iloc[0]["Total Revenue"])
        top_share = float(pr_df.iloc[0]["Revenue Share %"])
        top20_share = float(ctx.product_revenue["Revenue Share %"].sum())

        hdr = ["SKU", "Description", "Revenue", "Units", "Share %", "Pareto %"]
        rows = len(pr_df) + 1
        cols = len(hdr)
        table_shape = slide.shapes.add_table(rows, cols, Inches(0.6), Inches(1.5), Inches(8.2), Inches(0.55 * rows))
        t = table_shape.table
        col_widths = [Inches(1.1), Inches(3.1), Inches(1.3), Inches(0.9), Inches(0.9), Inches(0.9)]
        for j, w in enumerate(col_widths):
            t.columns[j].width = w

        for j, h in enumerate(hdr):
            cell = t.cell(0, j)
            cell.text = h
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(11)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.font.name = "Calibri"
            p.alignment = PP_ALIGN.CENTER if j not in (0, 1) else PP_ALIGN.LEFT

        for i, (_, row) in enumerate(pr_df.iterrows(), start=1):
            vals = [
                str(row.get("StockCode", "")),
                str(row.get("Description", ""))[:28],
                f"{float(row.get('Total Revenue', 0)):,.2f}",
                f"{int(row.get('Units Sold', 0)):,}",
                f"{float(row.get('Revenue Share %', 0)):.2f}%",
                f"{float(row.get('Cumulative Pareto %', 0)):.2f}%"
            ]
            for j, v in enumerate(vals):
                cell = t.cell(i, j)
                cell.text = source_currency_text(v)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string("F7FAFC") if i % 2 == 0 else WHITE
                p = cell.text_frame.paragraphs[0]
                p.font.size = Pt(10)
                p.font.name = "Calibri"
                p.font.color.rgb = CHARCOAL
                if j in (2, 3, 4, 5):
                    p.alignment = PP_ALIGN.RIGHT
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE

        bullets = [
            f"• Leader: {top_sku} generates {top_rev:,.2f} ({top_share:.2f}% of sales).",
            f"• SKU Pareto: Top 20 products account for {top20_share:.1f}% of catalog revenue.",
            f"• Order Velocity: {int(pr_df.iloc[0]['Order Count']):,} distinct transactions for top SKU alone.",
            "• Inventory Strategy: Implement Tier 1 automated safety stock reordering to prevent stockouts on top 20 hero SKUs."
        ]
        add_text_box(slide, Inches(9.1), Inches(1.5), Inches(3.8), Inches(0.4),
                     "Product Portfolio Insights", font_size=18, bold=True, color=CORAL)
        y_b = Inches(2.1)
        for b in bullets:
            add_text_box(slide, Inches(9.1), y_b, Inches(3.8), Inches(1.1),
                         b, font_size=13, color=CHARCOAL)
            y_b += Inches(1.1)

    # ===========================================================================
    # SLIDES 5+: Visual Analytics (charts)
    # ===========================================================================
    chart_files = [f for f in ctx.chart_files if (Path(ctx.run_dir) / f).is_file()]
    for idx, chart_file in enumerate(chart_files[:6]):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_background(slide, WHITE)

        image_path = Path(ctx.run_dir) / chart_file
        if image_path.is_file():
            # Chart title
            chart_title = Path(chart_file).stem.replace("_", " ").title()
            add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
            add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                         chart_title, font_size=32, bold=True, color=WHITE)

            # Add image
            try:
                slide.shapes.add_picture(str(image_path), Inches(0.5), Inches(1.3),
                                         width=Inches(12.3), height=Inches(5.8))
            except Exception:
                add_text_box(slide, Inches(0.6), Inches(3.0), Inches(12), Inches(1.0),
                             f"Could not load chart: {chart_file}", font_size=16, color=CORAL)

    # ===========================================================================
    # FINAL SLIDE: Key Insights & Recommendations
    # ===========================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, WHITE)

    add_shape(slide, Inches(0), Inches(0), Inches(13.333), Inches(1.1), NAVY)
    add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                 "Key Insights & Recommendations", font_size=32, bold=True, color=WHITE)

    # Insights
    y = Inches(1.4)
    if ctx.strategic_insights:
        for insight in ctx.strategic_insights[:3]:
            if y > Inches(5.5):
                break
            headline = insight.get("executive_headline", "Executive Finding")
            action = insight.get("actionable_recommendation", insight.get("prescriptive_action", ""))

            add_text_box(slide, Inches(0.6), y, Inches(12), Inches(0.4),
                         f"▸ {headline}", font_size=16, bold=True, color=CHARCOAL)
            y += Inches(0.4)
            if action:
                add_text_box(slide, Inches(1.2), y, Inches(11.5), Inches(0.6),
                             f"→ {action}", font_size=13, color=SLATE)
            y += Inches(0.7)

    # Recommendations
    y += Inches(0.3)
    add_text_box(slide, Inches(0.6), y, Inches(12), Inches(0.4),
                 "Recommended Actions:", font_size=18, bold=True, color=CORAL)
    y += Inches(0.5)

    for rec in ctx.recommendations[:4]:
        if y > Inches(6.5):
            break
        add_text_box(slide, Inches(0.6), y, Inches(12), Inches(0.5),
                     f"{rec['priority']}. {rec['title']}: {rec['action']}  (Impact: {rec['impact']}, Effort: {rec['effort']})",
                     font_size=13, color=CHARCOAL)
        y += Inches(0.55)

    # Save
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(path))


def _get_executive_decisions(ctx: PackageContext) -> list[dict[str, Any]]:
    """Synthesize Top-3 Executive Decisions from strategic insights."""
    if not ctx.strategic_insights:
        return []

    decisions = []
    for i, insight in enumerate(ctx.strategic_insights[:3]):
        headline = insight.get("executive_headline", "Executive Finding")
        financial_impact = insight.get("financial_impact", "")
        actionable = insight.get("actionable_recommendation", insight.get("prescriptive_action", ""))
        obs = insight.get("observation", insight.get("finding", ""))
        proof = insight.get("statistical_proof", "Deterministic metric")

        confidence = "High" if "p=" in str(proof).lower() or "ci" in str(proof).lower() else "Medium"

        decision = {
            "rank": i + 1,
            "decision": actionable or f"Act on: {headline}",
            "rationale": f"{obs} | Financial Impact: {financial_impact} | Evidence: {proof}",
            "confidence": confidence,
            "next_step": "Validate with a randomized holdout test before scaling; agree owner, success metric and review date.",
        }
        decisions.append(decision)

    return decisions
