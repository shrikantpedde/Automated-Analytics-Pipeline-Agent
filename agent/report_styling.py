from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable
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

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="DPTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=24, leading=32, textColor=navy, alignment=TA_LEFT, spaceAfter=20))
    styles.add(ParagraphStyle(name="DPH1", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=18, leading=25, textColor=navy, spaceBefore=18, spaceAfter=10, keepWithNext=True))
    styles.add(ParagraphStyle(name="DPH2", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=14, leading=20, textColor=slate, spaceBefore=12, spaceAfter=8, keepWithNext=True))
    styles.add(ParagraphStyle(name="DPBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=11, leading=15, textColor=charcoal, spaceAfter=6))
    styles.add(ParagraphStyle(name="DPSmall", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="DPCode", parent=styles["BodyText"], fontName="Courier", fontSize=9,
        leading=12, leftIndent=8, rightIndent=8, backColor=soft_gray, borderPadding=6, spaceBefore=3, spaceAfter=6))
    styles.add(ParagraphStyle(name="DPBullet", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=11, leading=15, textColor=charcoal, leftIndent=20, bulletIndent=10, spaceAfter=4))

    story = [Paragraph(sanitize_for_pdf(title), styles["DPTitle"])]
    exec_kpis: list[tuple[str, str, str]] = []  # key, value, note for executive cards
    regular_kpis: list[tuple[str, str]] = []  # for table
    table_rows: list[list[str]] = []
    table_headers: list[str] = []

    def flush_executive_kpis() -> None:
        """Add styled KPI callout cards at the top of Executive Summary."""
        if not exec_kpis:
            return
        for key, value, note in exec_kpis:
            card = Table([[Paragraph("<b>" + sanitize_for_pdf(key) + "</b>", styles["DPSmall"]),
                           Paragraph(sanitize_for_pdf(value), styles["DPBody"])]],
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
        rows.extend([[Paragraph(sanitize_for_pdf(a), styles["DPSmall"]), Paragraph(sanitize_for_pdf(b), styles["DPSmall"])] for a, b in regular_kpis])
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
            rows = [[Paragraph("<b>" + sanitize_for_pdf(h) + "</b>", styles["DPSmall"]) for h in table_headers]]
        else:
            rows = []
        rows.extend([[Paragraph(sanitize_for_pdf(cell), styles["DPSmall"]) for cell in row] for row in table_rows])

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

    for raw in lines:
        line = str(raw).rstrip()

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
            box = Table([[Paragraph(sanitize_for_pdf(line.split("|", 1)[1].strip()), styles["DPBody"])]], colWidths=[170 * mm])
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
            story.append(Paragraph(sanitize_for_pdf(line[4:]), styles["DPH2"]))
        elif line.startswith("## "):
            story.append(Paragraph(sanitize_for_pdf(line[3:]), styles["DPH1"]))
        elif line.startswith("CODE |"):
            story.append(Paragraph(sanitize_for_pdf(line.split("|", 1)[1].strip()), styles["DPCode"]))
        elif line.startswith("- ") or line.startswith("* "):
            story.append(Paragraph("&#8226; " + sanitize_for_pdf(line[2:]), styles["DPBullet"]))
        else:
            story.append(Paragraph(sanitize_for_pdf(line).replace("$", ""), styles["DPBody"]))

    flush_table()
    flush_kpis()
    flush_executive_kpis()

    for image_path in images:
        image = Path(image_path)
        if image.is_file():
            story.extend([Spacer(1, 10), Image(str(image), width=170 * mm, height=115 * mm, kind="proportional")])

    def page(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.drawString(15 * mm, 10 * mm, "DataPilot AI | Analytics")
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, rightMargin=25 * mm, leftMargin=25 * mm,
        topMargin=25 * mm, bottomMargin=25 * mm, title=title, author="DataPilot AI").build(
        story, onFirstPage=page, onLaterPages=page)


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
        elif name == "Heading 2":
            style.paragraph_format.space_before = Pt(12)
            style.paragraph_format.space_after = Pt(8)

    document.add_heading(sanitize_for_docx(title), 0)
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

    def add_kpi_card(label: str, value: str, note: str = "") -> None:
        """Add an executive KPI callout card."""
        table = document.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = sanitize_for_docx(label)
        hdr_cells[1].text = sanitize_for_docx(value)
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
            cells[0].text, cells[1].text = sanitize_for_docx(label), sanitize_for_docx(value)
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
                head[i].text = sanitize_for_docx(h)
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
                    cells[j].text = sanitize_for_docx(cell_data)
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
            cell.text = sanitize_for_docx(line.split("|", 1)[1].strip())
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
            document.add_heading(sanitize_for_docx(line[3:]), level=1)
        elif line.startswith("### "):
            document.add_heading(sanitize_for_docx(line[4:]), level=2)
        elif line.startswith("- ") or line.startswith("* "):
            p = document.add_paragraph(sanitize_for_docx(line[2:]), style="List Bullet")
            p.paragraph_format.line_spacing = 1.15
        elif line.startswith("CODE |"):
            run = document.add_paragraph().add_run(sanitize_for_docx(line.split("|", 1)[1].strip()))
            run.font.name, run.font.size = "Consolas", Pt(9)
        else:
            document.add_paragraph(sanitize_for_docx(line.replace("$", "")))

    flush_table()
    flush_kpis()
    flush_exec_kpis()

    for image_path in images:
        image = Path(image_path)
        if image.is_file():
            document.add_picture(str(image), width=Inches(6.25))
    document.save(path)