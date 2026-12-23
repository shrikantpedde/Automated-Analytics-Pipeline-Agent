from __future__ import annotations

import json
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from pptx import Presentation
from pypdf import PdfReader

from agent import api as api_mod
from agent.analyst_package.deck import check_pptx_geometry
from agent.business_definitions import (
    assumptions_and_definitions_lines,
    load_business_definitions,
    lookup_column_mapping,
)
from agent.format_ingest import _excel_xlsx_to_csv
from agent.governance import snake_case
from agent.multi_pipeline import run_pipeline
from agent.report_styling import register_pdf_unicode_fonts
from agent.scd2 import evaluate_scd2_table
from agent.yoy import (
    fiscal_quarter_label,
    fiscal_year_duckdb_sql,
    fiscal_year_label,
    fiscal_year_number,
    like_for_like_from_duckdb,
)


def _read_xlsx_corpus(path: Path) -> str:
    wb = load_workbook(path, data_only=False)
    return "\n".join(
        str(v) for ws in wb.worksheets for row in ws.iter_rows(values_only=True) for v in row if v is not None
    )


def _read_pptx_corpus(path: Path) -> str:
    prs = Presentation(path)
    return "\n".join(
        sh.text for sl in prs.slides for sh in sl.shapes if getattr(sh, "has_text_frame", False)
    )


def _read_pdf_corpus(path: Path) -> str:
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)


def _read_docx_corpus(path: Path) -> str:
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            parts.extend(c.text for c in row.cells)
    return "\n".join(parts)


def test_business_definitions_defaults_and_csv_dictionary_loading(tmp_path: Path):
    (tmp_path / "data_dictionary.csv").write_text(
        "column,label,role,unit,aggregation\n"
        "Z_AMT_04,Net Invoice Revenue,metric,currency:INR,sum\n"
        "KUNNR,Customer Account,identifier,,\n",
        encoding="utf-8",
    )
    loaded = load_business_definitions(
        tmp_path,
        explicit={"fiscal_year_start_month": "Apr", "accounting_basis": "accrual"},
        data_dictionary=tmp_path / "data_dictionary.csv",
    )
    defs = loaded["definitions"]
    assert defs["fiscal_year_start_month"] == 4
    assert defs["accounting_basis"] == "accrual"
    assert defs["ambiguous_date_order"] == "fail_closed"
    mapped = lookup_column_mapping(loaded, "z_amt_04")
    assert mapped is not None and mapped["label"] == "Net Invoice Revenue"
    lines = assumptions_and_definitions_lines(loaded)
    assert any("Apr" in ln and "user-defined" in ln for ln in lines)
    assert any("2 custom column definition(s) applied (Z_AMT_04, KUNNR)" in ln for ln in lines)


def test_fiscal_year_apr_yoy_sql_and_like_for_like():
    assert fiscal_year_number(2025, 3, 4) == 2024
    assert fiscal_year_number(2025, 4, 4) == 2025
    assert fiscal_year_label(2025, 3, 4) == "FY2024-25"
    assert fiscal_year_label(2025, 4, 4) == "FY2025-26"
    assert fiscal_quarter_label(2025, 4, 4) == "FY2025-26 Q1"
    assert fiscal_quarter_label(2026, 3, 4) == "FY2025-26 Q4"

    con = duckdb.connect()
    rows = []
    for yr, months, base in ((2024, range(4, 13), 100.0), (2025, range(1, 4), 100.0),
                             (2025, range(4, 13), 125.0), (2026, range(1, 4), 125.0)):
        for m in months:
            rows.append((f"{yr:04d}-{m:02d}-15", base))
    con.execute("CREATE TABLE fy_tbl AS SELECT CAST(d AS TIMESTAMP) AS dt, val FROM (VALUES "
                + ",".join(f"('{d}', {v})" for d, v in rows) + ") t(d, val)")
    fy_vals = con.execute(
        f"SELECT {fiscal_year_duckdb_sql('dt', 4)} AS fy, SUM(val) FROM fy_tbl GROUP BY 1 ORDER BY 1"
    ).fetchall()
    assert fy_vals == [("FY2024-25", 1200.0), ("FY2025-26", 1500.0)]

    lfl = like_for_like_from_duckdb(con, "fy_tbl", "dt", "val", fiscal_year_start_month=4)
    assert lfl is not None
    assert lfl["fiscal_year_start_month"] == 4
    assert lfl["latest_fy_label"] == "FY2025-26"
    assert lfl["prior_fy_label"] == "FY2024-25"
    assert pytest.approx(lfl["growth"], abs=1e-6) == 0.25


def test_scd2_evaluation_filters_superseded_and_supports_as_of_date():
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE scd_emp (entity_id VARCHAR, salary DOUBLE, effective_from DATE, effective_to DATE, is_current INT)"
    )
    con.executemany(
        "INSERT INTO scd_emp VALUES (?, ?, ?, ?, ?)",
        [
            ("E1", 1000.0, "2024-01-01", "2024-06-30", 0),
            ("E1", 1500.0, "2024-07-01", "9999-12-31", 1),
            ("E2", 2000.0, "2024-01-01", "9999-12-31", 1),
        ],
    )
    scd_cols = ["entity_id", "salary", "effective_from", "effective_to", "is_current"]
    cur = evaluate_scd2_table(con, "scd_emp", scd_cols, mode="current_only")
    assert cur["detected"] and cur["applied"]
    assert cur["active_rows"] == 2 and cur["superseded_rows"] == 1
    active_sum = con.execute(f"SELECT SUM(salary) FROM scd_emp WHERE {cur['filter_sql']}").fetchone()[0]
    assert pytest.approx(active_sum, abs=1e-6) == 3500.0

    as_of = evaluate_scd2_table(con, "scd_emp", scd_cols, mode="as_of_date", as_of_date="2024-05-15")
    as_of_sum = con.execute(f"SELECT SUM(salary) FROM scd_emp WHERE {as_of['filter_sql']}").fetchone()[0]
    assert pytest.approx(as_of_sum, abs=1e-6) == 3000.0


def test_hostile_excel_uncached_formulas_subtotals_and_legitimate_labels(tmp_path: Path):
    xlsx_path = tmp_path / "hostile_ledger.xlsx"
    staging = tmp_path / "staging"
    staging.mkdir()
    wb = Workbook()
    ws = wb.active
    ws.title = "Regional_Ledger"
    ws.merge_cells("A1:D1")
    ws["A1"] = "Q1 Corporate Ledger"
    ws.merge_cells("A2:B2")
    ws["A2"] = "Meta"
    ws.merge_cells("C2:D2")
    ws["C2"] = "Measures"
    ws.append(["Category Label", "Region", "Units", "Revenue"])
    ws.append(["Total Cholesterol", "North", 2, "=C4*50"])
    ws.append(["Total Assets", "North", 3, "=C5*50"])
    ws.append(["Subtotal - North", None, 5, 250])
    ws.append(["Widgets", "EMEA", 5, 500])
    ws.append(["Grand Total", None, 10, 750])
    wb.save(xlsx_path)

    converted = _excel_xlsx_to_csv(xlsx_path, staging, include_metadata=True)
    assert len(converted) == 1
    _tname, csv_path, meta = converted[0]
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert len(df) == 3
    assert "Total Cholesterol" in df.iloc[:, 0].tolist()
    assert "Total Assets" in df.iloc[:, 0].tolist()
    assert meta["uncached_formula_cells"] == 2
    assert meta["subtotal_rows_excluded"] == 1
    assert meta["footer_rows_skipped"] == 2


def test_unicode_snake_case_and_pdf_font_registration():
    assert snake_case("श्रेणी") == "श्रेणी"
    assert snake_case("कुल_राशि") == "कुल_राशि"
    assert snake_case("Größe EUR") == "grösse_eur"
    reg, bold = register_pdf_unicode_fonts("श्रेणी कुल_राशि")
    assert reg and bold


def test_ambiguous_dates_and_scd2_end_to_end(tmp_path: Path):
    # 1. Ambiguous DD/MM vs MM/DD dates without any day > 12
    ambig_in = tmp_path / "ambig_in"
    ambig_in.mkdir()
    (ambig_in / "tx.csv").write_text(
        "order_id,order_date,region,revenue\n"
        + "\n".join(f"O{i},0{(i % 9) + 1}/0{((i + 2) % 9) + 1}/2026,North,{100 + i}" for i in range(1, 21))
        + "\n",
        encoding="utf-8",
    )
    res_fail = run_pipeline(ambig_in, tmp_path / "ambig_default_out", use_ai=False)
    rdir = Path(res_fail["output_dir"])
    qr = json.loads((rdir / "quality_report.json").read_text(encoding="utf-8"))
    assert qr["enterprise_traps"]["ambiguous_dates"]
    assert "AMBIGUOUS_DATE_FORMAT" in (rdir / "data_issues_register.csv").read_text(encoding="utf-8")

    res_mdy = run_pipeline(
        ambig_in, tmp_path / "ambig_mdy_out", use_ai=False,
        business_definitions={"ambiguous_date_order": "MDY"},
    )
    rdir_mdy = Path(res_mdy["output_dir"])
    qr_mdy = json.loads((rdir_mdy / "quality_report.json").read_text(encoding="utf-8"))
    assert qr_mdy["enterprise_traps"]["ambiguous_dates"] == []
    df_mdy = pd.read_csv(rdir_mdy / "final_analytics_dataset.csv")
    assert str(df_mdy["order_date"].iloc[0])[:10] == "2026-02-04"

    # 2. SCD2 history double-counting prevention
    scd_in = tmp_path / "scd_in"
    scd_in.mkdir()
    (scd_in / "contracts.csv").write_text(
        "contract_id,segment,contract_revenue,valid_from,valid_to,is_current\n"
        "C1,Enterprise,1000.0,2024-01-01,2024-06-30,0\n"
        "C1,Enterprise,1200.0,2024-07-01,2025-03-31,0\n"
        "C1,Enterprise,1500.0,2025-04-01,9999-12-31,1\n"
        "C2,MidMarket,2000.0,2024-01-01,2025-03-31,0\n"
        "C2,MidMarket,2500.0,2025-04-01,9999-12-31,1\n"
        "C3,Enterprise,3000.0,2025-01-01,9999-12-31,1\n"
        "C4,Enterprise,3500.0,2025-02-01,9999-12-31,1\n"
        "C5,SMB,1500.0,2025-03-01,9999-12-31,1\n",
        encoding="utf-8",
    )
    res_scd = run_pipeline(scd_in, tmp_path / "scd_out", use_ai=False)
    r_scd = Path(res_scd["output_dir"])
    reg_scd = json.loads((r_scd / "metrics_registry.json").read_text(encoding="utf-8"))
    qr_scd = json.loads((r_scd / "quality_report.json").read_text(encoding="utf-8"))
    assert pytest.approx(float(reg_scd["canonical_revenue"]["value"]), abs=0.01) == 12000.0
    assert qr_scd["enterprise_traps"]["scd2_tables"][0]["superseded_rows"] == 3


def test_cryptic_erp_fail_closed_and_fy_apr_all_formats_end_to_end(tmp_path: Path):
    erp_in = tmp_path / "erp_in"
    erp_in.mkdir()
    (erp_in / "erp_extract.csv").write_text(
        "BELNR,KUNNR,BUKRS,Z_DT_01,Z_AMT_04,fld_k9\n"
        + "\n".join(f"900{i},K00{(i % 5) + 1},1000,2025-0{(i % 6) + 1}-15,{500.0 + i * 10},A{i % 3}" for i in range(1, 21))
        + "\n",
        encoding="utf-8",
    )
    res_raw = run_pipeline(erp_in, tmp_path / "erp_raw", use_ai=False)
    r_raw = Path(res_raw["output_dir"])
    dd_raw = (r_raw / "data_dictionary.csv").read_text(encoding="utf-8")
    md_raw = (r_raw / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "Requires Data Dictionary" in dd_raw and "unclassified_numeric" in dd_raw
    assert "Requires Data Dictionary" in md_raw and "Revenue" not in md_raw.split("## 2.", 1)[0]

    res_mapped = run_pipeline(
        erp_in, tmp_path / "erp_mapped", use_ai=False,
        business_definitions={
            "currency_override": "INR",
            "column_mappings": {
                "Z_AMT_04": {"label": "Net Invoice Revenue", "role": "metric", "unit": "currency:INR", "aggregation": "sum"},
                "KUNNR": {"label": "Customer Account", "role": "identifier"},
                "BUKRS": {"label": "Company Code", "role": "dimension"},
                "Z_DT_01": {"label": "Posting Date", "role": "timestamp"},
            },
        },
    )
    r_map = Path(res_mapped["output_dir"])
    reg_map = json.loads((r_map / "metrics_registry.json").read_text(encoding="utf-8"))
    assert reg_map["canonical_revenue"]["label"] == "Net Invoice Revenue"
    assert reg_map["canonical_revenue"]["currency_code"] == "INR"
    assert pytest.approx(float(reg_map["canonical_revenue"]["value"]), abs=0.01) == 12100.0

    # Fiscal Year Apr + PPTX geometry + BLUF Evidence Separation + Assumptions block across all formats
    fy_in = tmp_path / "fy_in"
    fy_in.mkdir()
    fy_rows = ["order_id,order_date,region,revenue"]
    oid = 1
    for year, months, base in ((2024, range(4, 13), 1000.0), (2025, range(1, 4), 1000.0),
                               (2025, range(4, 13), 1200.0), (2026, range(1, 4), 1200.0)):
        for m in months:
            for day in (5, 15, 25):
                fy_rows.append(f"ORD{oid:04d},{year:04d}-{m:02d}-{day:02d},West,{base}")
                oid += 1
    (fy_in / "fy_sales.csv").write_text("\n".join(fy_rows) + "\n", encoding="utf-8")
    res_fy = run_pipeline(
        fy_in, tmp_path / "fy_out", use_ai=False,
        business_definitions={"fiscal_year_start_month": 4, "currency_override": "INR"},
    )
    r_fy = Path(res_fy["output_dir"])
    for corpus in (
        (r_fy / "analysis_queries.sql").read_text(encoding="utf-8"),
        _read_xlsx_corpus(r_fy / "analysis_workbook.xlsx"),
        _read_xlsx_corpus(r_fy / "excel_interactive_dashboard.xlsx"),
        _read_pptx_corpus(r_fy / "executive_presentation.pptx"),
        _read_pdf_corpus(r_fy / "executive_insight_report.pdf"),
        _read_docx_corpus(r_fy / "business_report.docx"),
        (r_fy / "interactive_dashboard.html").read_text(encoding="utf-8"),
    ):
        assert "FY2025-26" in corpus or "FY2024-25" in corpus
    for exec_doc in (
        _read_pdf_corpus(r_fy / "executive_insight_report.pdf"),
        _read_pptx_corpus(r_fy / "executive_presentation.pptx"),
        _read_docx_corpus(r_fy / "business_report.docx"),
        _read_xlsx_corpus(r_fy / "analysis_workbook.xlsx"),
        _read_xlsx_corpus(r_fy / "excel_interactive_dashboard.xlsx"),
    ):
        assert "Assumptions & Definitions Applied" in exec_doc
    md_fy = (r_fy / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "Observed Fact" in md_fy
    geom = check_pptx_geometry(r_fy / "executive_presentation.pptx")
    assert geom["passed"] and geom["overlaps"] == [] and geom["out_of_bounds"] == []


def test_api_runs_accepts_and_validates_business_definitions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil

    captured: list[tuple] = []

    class DummyThread:
        def __init__(self, target=None, args=(), kwargs=None, daemon=None, name=None):
            captured.append(args)

        def start(self):
            return None

    monkeypatch.setattr(api_mod.threading, "Thread", DummyThread)
    monkeypatch.setattr(api_mod, "_persist_job_locked", lambda job_id: None)
    monkeypatch.setattr(api_mod, "_active_job_id", None)

    client = TestClient(api_mod.app)
    bad = client.post(
        "/api/runs",
        files={"files": ("data.csv", b"id,amt\n1,10\n", "text/csv")},
        data={"business_definitions": "{bad json"},
    )
    assert bad.status_code == 422

    ok = client.post(
        "/api/runs",
        files=[
            ("files", ("data.csv", b"Z_AMT_04,order_date\n100,2026-01-15\n", "text/csv")),
            ("data_dictionary", ("dict.csv", b"column,label,role,unit,aggregation\nZ_AMT_04,Net Rev,metric,currency:INR,sum\n", "text/csv")),
        ],
        data={"business_definitions": json.dumps({"fiscal_year_start_month": 4, "ambiguous_date_order": "DMY"})},
    )
    assert ok.status_code == 202
    assert captured, "Pipeline worker thread should receive parsed business_definitions and dictionary path"
    worker_args = captured[-1]
    try:
        assert worker_args[5]["fiscal_year_start_month"] == 4
        assert worker_args[6] is not None and Path(worker_args[6]).is_file()
    finally:
        with api_mod._jobs_lock:
            api_mod._jobs.pop(worker_args[0], None)
        shutil.rmtree(Path(worker_args[1]), ignore_errors=True)
