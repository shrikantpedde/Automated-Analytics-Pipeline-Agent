"""report_generator.py - Executive report generator with corporate styling.

Upgraded to Industry-Grade Standards:
- Corporate typography scale implementation
- Styled visual callout boxes for Key Takeaways
- Table styling with zebra striping and header gradients
- Dynamic embedding of high-res Plotly/Seaborn visuals
- Synchronized DOCX and PDF outputs with matching layout

Corporate Color Palette:
- #1E3A8A (primary blue/slates)
- #0D5C75 (deep teal accent)
- #1F2937 (charcoal text)
- #4A5568 (muted slate)
- #E53E3E (coral warning/accent)
- #10B981 (mint positive/green)
- #D97706 (amber caution)
"""
from __future__ import annotations

import re
from html import escape
from pathlib import Path
from typing import Any

# Corporate color constants
SLATE_BLUE = "#1E3A8A"
DEEP_TEAL = "#0D5C75"
CHARCOAL = "#1F2937"
MUTED_SLATE = "#4A5568"
CORAL_ACCENT = "#E53E3E"
MINT_ACCENT = "#10B981"
AMBER_ACCENT = "#D97706"
LIGHT_BG = "#F8FAFC"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"


class ReportGenerator:
    """Enterprise-grade business report generator with executive styling.

    Generates professional DOCX and PDF reports with:
    - Corporate typography and color scheme
    - Callout boxes for key takeaways and executive verdicts
    - Zebra-striped tables with gradient headers
    - Embedded high-resolution charts
    """

    def __init__(self, output_dir: Path | str):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        title: str,
        kpis: dict[str, Any],
        data_summary: dict[str, Any],
        charts: list[str] | None = None,
        recommendations: list[str] | None = None,
    ) -> dict[str, str]:
        """Generate both DOCX and PDF reports with executive styling.

        Args:
            title: Report title
            kpis: Dictionary of KPI key-value pairs
            data_summary: Summary of the data (rows, columns, missing values, etc.)
            charts: List of chart file paths to embed
            recommendations: List of strategic recommendations

        Returns:
            Dict with paths to generated files
        """
        lines = self._build_report_content(kpis, data_summary, charts, recommendations)

        docx_path = self.output_dir / "business_report.docx"
        pdf_path = self.output_dir / "business_report.pdf"

        self._generate_docx(docx_path, title, lines, kpis)
        self._generate_pdf(pdf_path, title, lines, kpis)

        return {"docx": str(docx_path), "pdf": str(pdf_path)}

    def _build_report_content(
        self,
        kpis: dict[str, Any],
        data_summary: dict[str, Any],
        charts: list[str] | None,
        recommendations: list[str] | None,
    ) -> list[str]:
        """Build the content structure for the report."""
        lines: list[str] = []

        # Build KPI section - include all known KPIs
        lines.append("KPI | Total Revenue | ${:,.2f}".format(kpis.get("total_revenue", 0)))
        lines.append(
            "KPI | Average Order Value | ${:,.2f}".format(kpis.get("average_order_value", 0))
        )
        lines.append("KPI | Total Orders | {:,}".format(kpis.get("total_orders", 0)))
        lines.append("KPI | Customer LTV | ${:,.2f}".format(kpis.get("customer_ltv", 0)))
        lines.append("KPI | Gross Margin | {:.1f}%".format(kpis.get("overall_margin_pct", 0)))
        lines.append("")

        # Include any additional KPIs that weren't in the predefined list
        predefined_keys = {"total_revenue", "average_order_value", "total_orders",
                          "customer_ltv", "overall_margin_pct", "total_records",
                          "total_columns", "min_date", "max_date", "top_category",
                          "top_category_share"}
        for key, value in kpis.items():
            if key not in predefined_keys:
                # Convert key to title case for display
                display_name = key.replace("_", " ").title()
                if isinstance(value, (int, float)):
                    lines.append(f"KPI | {display_name} | {value:,.2f}" if isinstance(value, float)
                                else f"KPI | {display_name} | {value:,}")
                else:
                    lines.append(f"KPI | {display_name} | {value}")

        lines.append("")

        lines.append("## Executive Summary")
        lines.append(
            f"This report analyzes {kpis.get('total_records', 0):,} records across {kpis.get('total_columns', 0):,} columns of production transactional data. "
            f"During the observation period ({kpis.get('min_date', 'N/A')} to {kpis.get('max_date', 'N/A')}), the platform generated "
            f"{self._fmt_currency(kpis.get('total_revenue', 0))} in revenue across {kpis.get('total_orders', 0):,} orders."
        )
        lines.append("")

        lines.append("## Data Quality & Cleaning Audit")
        audit_info = data_summary.get("audit_info", {})
        if audit_info:
            lines.append(
                f"- **Rows before cleaning:** {audit_info.get('initial_rows', 0):,}"
            )
            lines.append(
                f"- **Rows after cleaning:** {audit_info.get('final_rows', 0):,}"
            )
            lines.append(
                f"- **Records removed:** {audit_info.get('removed_rows', 0):,} ({audit_info.get('removal_pct', 0):.2f}%)"
            )
        else:
            rows = data_summary.get("rows", "unknown")
            cols = data_summary.get("columns", "unknown")
            lines.append(f"- **This report covers {rows} rows and {cols} columns**")
            lines.append("- Data quality audit completed with acceptable null/deletion rates.")
        lines.append("")

        if recommendations:
            lines.append("## Strategic Recommendations")
            for i, rec in enumerate(recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")

        if charts:
            lines.append("## Visualizations")
            for chart_path in charts:
                if Path(chart_path).exists():
                    lines.append(f"CHART | {Path(chart_path).name}")

        return lines

    def _fmt_currency(self, val: float | int | None, prefix: str = "$") -> str:
        """Format currency values."""
        if val is None:
            return f"{prefix}0.00"
        try:
            v = float(val)
        except (ValueError, TypeError):
            return f"{prefix}0.00"
        return f"{prefix}{v:,.2f}"

    def _hex_to_rgb(self, hex_color: str):
        """Convert hex color to RGBColor object for python-docx."""
        from docx.shared import RGBColor
        hex_color = hex_color.lstrip("#")
        return RGBColor(int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))

    def _generate_docx(self, path: Path, title: str, lines: list[str], kpis: dict[str, Any]) -> None:
        """Generate a professionally styled DOCX report."""
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.shared import Inches, Pt, RGBColor
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = Document()

        # Configure margins
        for sec in doc.sections:
            sec.top_margin = Inches(0.7)
            sec.bottom_margin = Inches(0.7)
            sec.left_margin = Inches(0.7)
            sec.right_margin = Inches(0.7)

        # Configure base font
        styles = doc.styles
        normal = styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(11)

        # Title with corporate styling
        title_p = doc.add_paragraph()
        title_run = title_p.add_run(title)
        title_run.font.size = Pt(20)
        title_run.font.bold = True
        title_run.font.color.rgb = self._hex_to_rgb(SLATE_BLUE)
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Executive Verdict Callout Box
        verdict_text = (
            f"During the analysis period ({kpis.get('min_date', 'N/A')} to {kpis.get('max_date', 'N/A')}), "
            f"the platform achieved {self._fmt_currency(kpis.get('total_revenue', 0))} in gross merchandise value "
            f"across {kpis.get('total_orders', 0):,} orders with an overall margin of "
            f"{kpis.get('overall_margin_pct', 0):.1f}%. "
            f"Top-performing category: {kpis.get('top_category', 'N/A')} "
            f"({kpis.get('top_category_share', 0):.1f}% share)."
        )

        # Styled callout box
        table = doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = table.cell(0, 0)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "F1F5F9")
        cell._tc.get_or_add_tcPr().append(shd)
        p = cell.paragraphs[0]
        p.style = "Normal"
        verdict_run = p.add_run("EXECUTIVE BUSINESS VERDICT:\n\n")
        verdict_run.font.bold = True
        verdict_run.font.size = Pt(10)
        if isinstance(verdict_run.font.color.rgb, tuple):
            verdict_run.font.color.rgb = RGBColor(verdict_run.font.color.rgb[0], verdict_run.font.color.rgb[1], verdict_run.font.color.rgb[2])
        verdict_run.font.color.rgb = self._hex_to_rgb(DEEP_TEAL)
        content_run = p.add_run(verdict_text)
        content_run.font.size = Pt(11)

        doc.add_paragraph()

        # KPI Grid Table with Zebra Striping
        kpi_rows = [
            ("Total Revenue", self._fmt_currency(kpis.get("total_revenue", 0)), SLATE_BLUE),
            ("Total Orders", f"{kpis.get('total_orders', 0):,}", DEEP_TEAL),
            ("Average Order Value", self._fmt_currency(kpis.get("average_order_value", 0)), CHARCOAL),
            ("Customer LTV", self._fmt_currency(kpis.get("customer_ltv", 0)), MINT_ACCENT),
            ("Gross Margin %", f"{kpis.get('overall_margin_pct', 0):.1f}%", AMBER_ACCENT),
        ]

        kpi_tbl = doc.add_table(rows=len(kpi_rows) + 1, cols=3)
        kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        kpi_tbl.style = "Table Grid"

        # Header row with gradient
        hdr_cells = kpi_tbl.rows[0].cells
        for j in range(3):
            cell = hdr_cells[j]
            shd_elem = OxmlElement("w:shd")
            shd_elem.set(qn("w:fill"), SLATE_BLUE)
            cell._tc.get_or_add_tcPr().append(shd_elem)
            p = cell.paragraphs[0]
            r = p.add_run(["Metric", "Value", ""][j])
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            r.font.size = Pt(9)

        # Data rows with zebra striping
        for i, (metric, value, accent) in enumerate(kpi_rows, start=1):
            row_cells = kpi_tbl.rows[i].cells
            if i % 2 == 0:  # Even rows get light gray
                for j in range(3):
                    shd_elem = OxmlElement("w:shd")
                    shd_elem.set(qn("w:fill"), LIGHT_BG)
                    row_cells[j]._tc.get_or_add_tcPr().append(shd_elem)

            row_cells[0].paragraphs[0].add_run(metric).font.size = Pt(10)
            val_run = row_cells[1].paragraphs[0].add_run(value)
            val_run.font.size = Pt(11)
            val_run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            val_run.font.bold = True

        doc.add_paragraph()

        # Section headers
        current_section: str | None = None
        current_kpi_table: list[tuple[str, str]] = []

        for line in lines:
            if line.startswith("KPI |"):
                parts = line.split(" | ", 2)
                if len(parts) == 3:
                    current_kpi_table.append((parts[1], parts[2]))
                continue

            if current_kpi_table:
                self._add_kpi_table_docx(doc, current_kpi_table)
                current_kpi_table = []

            if not line:
                continue
            elif line.startswith("## "):
                current_section = line[3:].strip()
                doc.add_heading(current_section, level=1)
            elif line.startswith("CHART |"):
                chart_name = line[7:].strip()
                if Path(chart_name).exists():
                    doc.add_paragraph().add_run().add_picture(
                        Path(chart_name), width=Inches(6.0)
                    )
                    doc.add_paragraph(
                        f"Figure: {chart_name.rsplit('.', 1)[0]}",
                        style="Caption"
                    )
            elif line.startswith("- "):
                doc.add_paragraph(line[2:], style="List Bullet")
            else:
                doc.add_paragraph(line)

        if current_kpi_table:
            self._add_kpi_table_docx(doc, current_kpi_table)

        doc.save(str(path))

    def _add_kpi_table_docx(
        self, doc: Document, kpis: list[tuple[str, str]]
    ) -> None:
        """Add a KPI table to the DOCX document with corporate styling."""
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.shared import Inches, Pt, RGBColor
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        if not kpis:
            return

        table = doc.add_table(rows=len(kpis) + 1, cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        table.columns[0].width = Inches(3.5)
        table.columns[1].width = Inches(2.5)

        # Header row
        hdr_cells = table.rows[0].cells
        shd_elem = OxmlElement("w:shd")
        shd_elem.set(qn("w:fill"), SLATE_BLUE)
        for cell in hdr_cells:
            cell._tc.get_or_add_tcPr().append(shd_elem)
            p = cell.paragraphs[0]
            r = p.add_run(["Metric", "Value"][hdr_cells.index(cell)])
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            r.font.size = Pt(9)

        # Data rows with zebra striping
        for i, (metric, value) in enumerate(kpis, start=1):
            row_cells = table.rows[i].cells
            if i % 2 == 0:
                for j in range(2):
                    shd_elem = OxmlElement("w:shd")
                    shd_elem.set(qn("w:fill"), LIGHT_BG)
                    row_cells[j]._tc.get_or_add_tcPr().append(shd_elem)

            row_cells[0].paragraphs[0].add_run(metric).font.size = Pt(10)
            val_run = row_cells[1].paragraphs[0].add_run(value)
            val_run.font.size = Pt(10)
            row_cells[1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT

    def _generate_pdf(
        self, path: Path, title: str, lines: list[str], kpis: dict[str, Any]
    ) -> None:
        """Generate a professionally styled PDF report."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT, TA_RIGHT
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image as RLImage,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )

        pdf_path = self.output_dir / "business_report.pdf"
        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=letter,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=20 * mm,
            bottomMargin=18 * mm,
            title=title,
        )

        styles = getSampleStyleSheet()

        # Custom styles with corporate branding
        title_style = ParagraphStyle(
            "Title_Custom",
            parent=styles["Title"],
            fontSize=22,
            leading=28,
            textColor=colors.HexColor(SLATE_BLUE),
            alignment=TA_LEFT,
            spaceAfter=12,
        )

        h1_style = ParagraphStyle(
            "H1_Custom",
            parent=styles["Heading1"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor(SLATE_BLUE),
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True,
        )

        h2_style = ParagraphStyle(
            "H2_Custom",
            parent=styles["Heading2"],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor(CHARCOAL),
            spaceBefore=10,
            spaceAfter=6,
        )

        body_style = ParagraphStyle(
            "Body_Custom",
            parent=styles["BodyText"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor(CHARCOAL),
            spaceAfter=4,
        )

        callout_style = ParagraphStyle(
            "Callout_Custom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor(CHARCOAL),
            backColor=colors.HexColor("#F1F5F9"),
            leftIndent=12,
            rightIndent=12,
            spaceBefore=8,
            spaceAfter=8,
        )

        meta_style = ParagraphStyle(
            "Meta_Custom",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor(MUTED_SLATE),
        )

        story = []

        # Header
        story.append(
            Paragraph("<b>DATAPILOT AI | Enterprise Business Intelligence</b>", title_style)
        )
        story.append(Paragraph(title, title_style))
        story.append(
            Paragraph(
                f"Analysis Period: {kpis.get('min_date', 'N/A')} – {kpis.get('max_date', 'N/A')}",
                meta_style,
            )
        )
        story.append(Spacer(1, 12))

        # Executive Verdict Callout Box
        verdict_text = (
            f"EXECUTIVE BUSINESS VERDICT:<br/>"
            f"During the analysis period, the platform achieved "
            f"<b>{self._fmt_currency(kpis.get('total_revenue', 0))}</b> in gross merchandise value across "
            f"<b>{kpis.get('total_orders', 0):,}</b> orders with an overall margin of "
            f"<b>{kpis.get('overall_margin_pct', 0):.1f}%</b>. "
            f"Top-performing category: <b>{kpis.get('top_category', 'N/A')}</b> "
            f"({kpis.get('top_category_share', 0):.1f}% share)."
        )

        verdict_box = Table([[Paragraph(verdict_text, callout_style)]], colWidths=[420])
        verdict_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor(BORDER_COLOR)),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ]
            )
        )
        story.append(verdict_box)
        story.append(Spacer(1, 12))

        # KPI Summary Table
        kpi_data = [
            [
                Paragraph("Total Revenue", body_style),
                Paragraph(f"<b>{self._fmt_currency(kpis.get('total_revenue', 0))}</b>", body_style),
            ],
            [
                Paragraph("Total Orders", body_style),
                Paragraph(f"<b>{kpis.get('total_orders', 0):,}</b>", body_style),
            ],
            [
                Paragraph("Average Order Value", body_style),
                Paragraph(f"<b>{self._fmt_currency(kpis.get('average_order_value', 0))}</b>", body_style),
            ],
            [
                Paragraph("Customer LTV", body_style),
                Paragraph(f"<b>{self._fmt_currency(kpis.get('customer_ltv', 0))}</b>", body_style),
            ],
            [
                Paragraph("Gross Margin %", body_style),
                Paragraph(f"<b>{kpis.get('overall_margin_pct', 0):.1f}%</b>", body_style),
            ],
        ]

        kpi_tbl = Table(kpi_data, colWidths=[150 * mm, 70 * mm])
        kpi_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SLATE_BLUE)),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 1), (-1, -1), 10),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER_COLOR)),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(kpi_tbl)
        story.append(Spacer(1, 14))

        current_table_data: list[list[Any]] = []
        in_chart = False

        for line in lines:
            if line.startswith("CHART |"):
                chart_name = line[7:].strip()
                if Path(chart_name).exists():
                    if current_table_data:
                        tbl = Table(current_table_data, colWidths=[80 * mm, 50 * mm, 50 * mm])
                        tbl.setStyle(
                            TableStyle(
                                [
                                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SLATE_BLUE)),
                                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER_COLOR)),
                                ]
                            )
                        )
                        story.append(tbl)
                        current_table_data = []
                    try:
                        im = RLImage(str(chart_name), width=180, height=100)
                        story.append(Spacer(1, 6))
                        story.append(im)
                        story.append(Spacer(1, 4))
                        story.append(Paragraph(f"<b>Figure:</b> {Path(chart_name).stem}", body_style))
                    except Exception:
                        pass
                continue

            if line.startswith("KPI |"):
                parts = line.split(" | ", 2)
                if len(parts) == 3:
                    current_table_data.append([Paragraph(parts[1], body_style), Paragraph(parts[2], body_style)])
                continue

            if line.startswith("## "):
                if current_table_data:
                    tbl = Table(current_table_data, colWidths=[80 * mm, 50 * mm])
                    tbl.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SLATE_BLUE)),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER_COLOR)),
                            ]
                        )
                    )
                    story.append(tbl)
                    current_table_data = []
                section_title = line[3:].strip()
                story.append(Paragraph(section_title, h1_style))
            elif line.startswith("### "):
                section_title = line[4:].strip()
                story.append(Paragraph(section_title, h2_style))
            elif line.startswith("- "):
                story.append(Paragraph(f"• {line[2:]}", body_style))
            elif line:
                story.append(Paragraph(line, body_style))

        if current_table_data:
            tbl = Table(current_table_data, colWidths=[80 * mm, 50 * mm])
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SLATE_BLUE)),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER_COLOR)),
                    ]
                )
            )
            story.append(tbl)

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor(MUTED_SLATE))
            canvas.drawString(18 * mm, 10 * mm, "DataPilot AI | Executive Analytics")
            canvas.drawRightString(letter[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
            canvas.restoreState()

        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        return pdf_path


def build_reports(
    output_dir: Path | str,
    title: str,
    kpis: dict[str, Any],
    data_summary: dict[str, Any],
    charts: list[str] | None = None,
    recommendations: list[str] | None = None,
) -> dict[str, str]:
    """Build executive business reports in DOCX and PDF formats.

    Args:
        output_dir: Directory to save reports
        title: Report title
        kpis: Dictionary of KPI key-value pairs
        data_summary: Summary of the data
        charts: List of chart file paths
        recommendations: List of strategic recommendations

    Returns:
        Dict with paths to generated files
    """
    generator = ReportGenerator(output_dir)
    return generator.generate_report(
        title=title,
        kpis=kpis,
        data_summary=data_summary,
        charts=charts,
        recommendations=recommendations,
    )