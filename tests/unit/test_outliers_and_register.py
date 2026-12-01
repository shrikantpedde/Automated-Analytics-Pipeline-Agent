"""Skew-aware outliers, readable contract errors and PDF text hygiene."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from agent.report_styling import clean_display, protect_headings
from src.cleaning import detect_iqr_outliers, validate_schema_profiles


def _run(tmp_path: Path, values: np.ndarray, column: str = "amount") -> dict:
    con = duckdb.connect()
    frame = pd.DataFrame({"__agent_source_row__": np.arange(1, len(values) + 1), column: values})
    con.register("f", frame)
    con.execute("CREATE TABLE t AS SELECT * FROM f")
    profiles = {"t": {"columns": [{"name": column, "type": "DOUBLE", "semantic_role": "metric"}]}}
    return detect_iqr_outliers(con, {"t": "t"}, profiles, tmp_path / "o.csv")


def test_right_skewed_positive_measure_does_not_flag_normal_large_orders(tmp_path):
    rng = np.random.default_rng(7)
    values = np.round(rng.lognormal(mean=2.0, sigma=1.1, size=20_000), 2) + 0.01   # typical B2B order sizes
    raw_iqr = ((values < np.percentile(values, 25) - 1.5 * np.subtract(*np.percentile(values, [75, 25])))
               | (values > np.percentile(values, 75) + 1.5 * np.subtract(*np.percentile(values, [75, 25])))).sum()
    result = _run(tmp_path, values)
    col = result["columns"][0]
    assert "log-scale" in col["method"]
    assert col["flagged_rows"] < raw_iqr * 0.35                     # a large reduction in false positives
    assert col["flagged_percent"] < 3.0


def test_symmetric_measure_keeps_plain_iqr(tmp_path):
    rng = np.random.default_rng(3)
    result = _run(tmp_path, rng.normal(100, 10, 5_000))
    assert result["columns"][0]["method"] == "IQR 1.5x"


def test_skewed_measure_with_negatives_uses_mad(tmp_path):
    rng = np.random.default_rng(5)
    values = np.concatenate([rng.normal(0, 1, 5_000), rng.exponential(40, 500) + 10])
    result = _run(tmp_path, values)
    assert result["columns"][0]["method"].startswith("MAD 3.5")


def test_contract_error_text_is_readable_and_additive_is_allowed():
    ok = validate_schema_profiles({"t": {"rows": 1, "columns": [{"name": "a", "type": "INT", "rows": 1, "null_count": 0, "null_percent": 0.0, "distinct_count": 1, "additive": True}]}})
    assert ok["valid"], ok
    bad = validate_schema_profiles({"t": {"rows": 1, "columns": [{"name": "a", "type": "INT", "rows": 1, "null_count": 0, "null_percent": 0.0, "distinct_count": 1, "surprise": 1}]}})
    text = " ".join(bad["errors"])
    assert "extra_forbidden" not in text and "{" not in text and "surprise" in text


@pytest.mark.parametrize("raw,expected", [("None", "N/A"), ("None%", "N/A"), ("nan", "N/A"),
                                          ("Month-1 retention: None% of cohort", "Month-1 retention: N/A of cohort"),
                                          ("impact -1494127.198997125 total", "impact -1,494,127.20 total"),
                                          ("p-value 0.0004 and 12.5%", "p-value 0.0004 and 12.5%"),
                                          ("None of the rows", "None of the rows")])
def test_clean_display(raw, expected):
    assert clean_display(raw) == expected


def test_headings_get_a_page_break_guard():
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import CondPageBreak, Paragraph
    heading = ParagraphStyle("H", keepWithNext=True)
    story = [Paragraph("Title", heading), Paragraph("body", ParagraphStyle("B")), Paragraph("KPI Summary", heading)]
    guarded = protect_headings(story)
    assert isinstance(guarded[-2], CondPageBreak) and guarded[-1] is story[-1]
    assert not isinstance(guarded[0], CondPageBreak)


def test_pdf_heading_never_strands_before_its_table(tmp_path):
    """Build a real PDF in which a heading lands near a page bottom, followed by a spacer and a table."""
    import pdfplumber
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table

    body, heading = getSampleStyleSheet()["BodyText"], ParagraphStyle("H", fontSize=14, keepWithNext=True)
    story = []
    for pad in range(0, 44):                                  # sweep the filler length so some run hits the page bottom
        story = [Paragraph(f"filler {i}", body) for i in range(pad)]
        story += [Paragraph("Cohort Retention", heading), KeepTogether([Table([[f"r{i}", i] for i in range(30)]), Spacer(1, 10)])]   # same shape pdf_report emits
        path = tmp_path / f"p{pad}.pdf"
        SimpleDocTemplate(str(path), pagesize=A4).build(protect_headings(story))
        with pdfplumber.open(path) as pdf:
            pages = [(page.extract_text() or "") for page in pdf.pages]
        heading_page = next(i for i, text in enumerate(pages) if "Cohort Retention" in text)
        assert "r0" in pages[heading_page], f"heading stranded away from its table with {pad} filler lines"
