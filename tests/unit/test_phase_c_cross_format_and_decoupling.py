from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pptx.util import Inches
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from agent.analyst_package.deck import check_pptx_geometry
from agent.analyst_package.engine import Fields
from agent.analyst_package.qa_gate import QAAuditError, run_qa_audit
from agent.domains.legacy_olist_adapter import (
    geo_shares_from_registry,
    legacy_domain_currency,
    legacy_domain_registry_kpis,
)
from agent.multi_pipeline import run_pipeline


def test_phase_c_mixed_currency_raw_pandas_oracle_and_6_format_negative_qa(tmp_path: Path) -> None:
    raw_dir = tmp_path / "finance_mixed_in"
    out_root = tmp_path / "finance_mixed_out"
    raw_dir.mkdir()

    # Standalone mixed-currency finance fixture with exact duplicates + conflicting PK duplicates
    rows = [
        {"tx_id": "TX001", "posting_date": "2025-01-05", "cost_center": "Mumbai", "currency": "INR", "amount": 1000.0},
        {"tx_id": "TX001", "posting_date": "2025-01-05", "cost_center": "Mumbai", "currency": "INR", "amount": 1000.0},  # exact dup
        {"tx_id": "TX002", "posting_date": "2025-01-08", "cost_center": "Delhi", "currency": "INR", "amount": 2500.0},
        {"tx_id": "TX003", "posting_date": "2025-02-04", "cost_center": "Berlin", "currency": "EUR", "amount": 400.0},
        {"tx_id": "TX004", "posting_date": "2025-02-12", "cost_center": "Paris", "currency": "EUR", "amount": 600.0},
        {"tx_id": "TX005", "posting_date": "2025-02-18", "cost_center": "NY", "currency": "USD", "amount": 800.0},
        {"tx_id": "TX006", "posting_date": "2025-03-02", "cost_center": "Mumbai", "currency": "INR", "amount": 500.0},  # conflict A
        {"tx_id": "TX006", "posting_date": "2025-03-02", "cost_center": "Mumbai", "currency": "INR", "amount": 900.0},  # conflict B
    ]
    raw_df = pd.DataFrame(rows)
    # Pad >= 12 rows per month/distribution stability using clean unique rows
    extra_rows = [
        {"tx_id": f"TX1{i:02d}", "posting_date": f"2025-0{(i % 3) + 1}-{(i % 20) + 1:02d}",
         "cost_center": ["Mumbai", "Berlin", "NY"][i % 3],
         "currency": ["INR", "EUR", "USD"][i % 3],
         "amount": 100.0 + float(i * 10)}
        for i in range(1, 16)
    ]
    full_df = pd.concat([raw_df, pd.DataFrame(extra_rows)], ignore_index=True)
    full_df.to_csv(raw_dir / "gl_postings.csv", index=False)

    # Raw pandas oracle reconstruction
    raw_by_ccy = full_df.groupby("currency")["amount"].sum().to_dict()
    dedup_exact = full_df.drop_duplicates()
    conflict_ids = {
        tx for tx, grp in dedup_exact.groupby("tx_id") if len(grp) > 1
    }
    assert conflict_ids == {"TX006"}
    eligible_oracle = dedup_exact[~dedup_exact["tx_id"].isin(conflict_ids)]
    oracle_eligible_by_ccy = eligible_oracle.groupby("currency")["amount"].sum().to_dict()

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    seed_dir = Path(res["output_dir"])
    assert json.loads((seed_dir / "qa_audit_report.json").read_text(encoding="utf-8"))["overall"] == "PASS"

    reg = json.loads((seed_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((seed_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    assert reg["mixed_currency"] is True and not reg.get("fx_converted")
    assert reg["canonical_revenue"]["value"] is None  # ZERO cross-currency sum

    parts_by_ccy = {
        str(p["currency_code"]).upper(): p
        for p in (reg.get("currency_partitions") or [])
    }
    assert set(parts_by_ccy) == {"INR", "EUR", "USD"}
    for ccy, oracle_val in oracle_eligible_by_ccy.items():
        part = parts_by_ccy[ccy]
        assert abs(float(part["eligible_total"]) - float(oracle_val)) < 0.01
        assert abs(float(part["raw_total"]) - float(raw_by_ccy[ccy])) < 0.01
        assert abs(float(part.get("conservation_diff") or 0.0)) < 0.01

    # Conflict quarantine exact check on TX006 (500 + 900 = 1400 quarantined under INR)
    assert abs(float(parts_by_ccy["INR"]["conflict_quarantined"]) - 1400.0) < 0.01

    # 6-format negative QA matrix: drop/strip INR from .pptx, .pdf, .docx, .md, .html, .xlsx -> EVERY format MUST FAIL
    fact_df = pd.read_parquet(seed_dir / "master_analytics.parquet")
    ctx_fields = Fields(metric="amount", metric_agg="sum", date="posting_date", dims=["cost_center"], entity=None, order="tx_id")

    def _run_neg(fmt_key: str, mutate_fn) -> str:
        case_dir = tmp_path / f"neg_{fmt_key}"
        shutil.copytree(seed_dir, case_dir)
        ctx = SimpleNamespace(
            metrics_registry=json.loads(json.dumps(reg)),
            audit=json.loads(json.dumps(summary.get("audit") or {})),
            analysis=SimpleNamespace(fields=ctx_fields, sampled=False, kpis=summary.get("kpis") or []),
            reconciliation=summary.get("reconciliation") or [],
            data_source_path=case_dir / "master_analytics.parquet",
            domain="finance",
        )
        mutate_fn(case_dir)
        try:
            audit = run_qa_audit(case_dir, fact_df, ctx)
        except QAAuditError:
            audit = json.loads((case_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
        return str(audit["overall"])

    def _strip_inr_pptx(d: Path) -> None:
        p = d / "executive_presentation.pptx"
        prs = Presentation(str(p))
        for sl in prs.slides:
            for shp in sl.shapes:
                if getattr(shp, "has_text_frame", False):
                    for para in shp.text_frame.paragraphs:
                        for run in para.runs:
                            run.text = run.text.replace("INR", "CCC")
                        if not para.runs and "INR" in para.text:
                            para.text = para.text.replace("INR", "CCC")
                if getattr(shp, "has_table", False):
                    for row in shp.table.rows:
                        for cell in row.cells:
                            for para in cell.text_frame.paragraphs:
                                for run in para.runs:
                                    run.text = run.text.replace("INR", "CCC")
                                if not para.runs and "INR" in para.text:
                                    para.text = para.text.replace("INR", "CCC")
        prs.save(str(p))

    def _strip_inr_pdf(d: Path) -> None:
        c = canvas.Canvas(str(d / "executive_insight_report.pdf"), pagesize=letter)
        c.drawString(72, 720, "Executive Summary: EUR only report, domestic currency omitted.")
        c.showPage()
        c.save()

    def _strip_inr_docx(d: Path) -> None:
        p = d / "business_report.docx"
        doc = Document(str(p))
        for para in doc.paragraphs:
            for run in para.runs:
                run.text = run.text.replace("INR", "CCC")
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.text = run.text.replace("INR", "CCC")
        doc.save(str(p))

    def _strip_inr_md(d: Path) -> None:
        p = d / "executive_insight_report.md"
        p.write_text(p.read_text(encoding="utf-8").replace("INR", "CCC"), encoding="utf-8")

    def _strip_inr_html(d: Path) -> None:
        p = d / "interactive_dashboard.html"
        p.write_text(p.read_text(encoding="utf-8").replace("INR", "CCC"), encoding="utf-8")

    def _strip_inr_xlsx(d: Path) -> None:
        p = d / "analysis_workbook.xlsx"
        wb = load_workbook(str(p))
        if "Metrics_Registry" in wb.sheetnames:
            ws = wb["Metrics_Registry"]
            for row in ws.iter_rows():
                for cell in row:
                    if cell.value is not None and "INR" in str(cell.value):
                        cell.value = str(cell.value).replace("INR", "CCC")
        wb.save(str(p))
        wb.close()

    neg_results = {
        fmt: _run_neg(fmt, fn)
        for fmt, fn in (
            ("pptx", _strip_inr_pptx),
            ("pdf", _strip_inr_pdf),
            ("docx", _strip_inr_docx),
            ("md", _strip_inr_md),
            ("html", _strip_inr_html),
            ("xlsx", _strip_inr_xlsx),
        )
    }
    assert all(v == "FAIL" for v in neg_results.values()), f"Expected FAIL on every format when INR stripped: {neg_results}"


def test_phase_c_cross_format_kpi_unit_drift_fails_qa(tmp_path: Path) -> None:
    raw_dir = tmp_path / "kpi_drift_in"
    raw_dir.mkdir()
    pd.DataFrame({
        "order_id": [f"ORD{i:03d}" for i in range(1, 21)],
        "order_date": [f"2025-0{(i % 4) + 1}-{(i % 20) + 1:02d}" for i in range(1, 21)],
        "region": ["North", "South"][0:1] * 10 + ["South"] * 10,
        "revenue_inr": [100.0 + i for i in range(1, 21)],
    }).to_csv(raw_dir / "sales.csv", index=False)

    res = run_pipeline(raw_dir, tmp_path / "kpi_drift_out", use_ai=False, business_definitions={"currency_override": "INR"})
    seed_dir = Path(res["output_dir"])
    reg = json.loads((seed_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((seed_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    fact_df = pd.read_parquet(seed_dir / "master_analytics.parquet")
    ctx_fields = Fields(metric="revenue_inr", metric_agg="sum", date="order_date", dims=["region"], entity=None, order="order_id")

    # Mutate custom_kpis currency unit from INR -> USD to verify unit_semantics fails closed
    bad_reg = json.loads(json.dumps(reg))
    for item in bad_reg.get("custom_kpis") or []:
        if item.get("key") in {"metric_total", "total_gmv"}:
            item["unit"] = "currency:USD"
            break
    else:
        bad_reg.setdefault("custom_kpis", []).append({"key": "metric_total", "name": "Total Revenue", "value": 9999.0, "unit": "currency:USD"})
    (seed_dir / "metrics_registry.json").write_text(json.dumps(bad_reg), encoding="utf-8")

    ctx = SimpleNamespace(
        metrics_registry=bad_reg,
        audit=json.loads(json.dumps(summary.get("audit") or {})),
        analysis=SimpleNamespace(fields=ctx_fields, sampled=False, kpis=summary.get("kpis") or []),
        reconciliation=summary.get("reconciliation") or [],
        data_source_path=seed_dir / "master_analytics.parquet",
        domain="generic",
    )
    try:
        audit = run_qa_audit(seed_dir, fact_df, ctx)
    except QAAuditError:
        audit = json.loads((seed_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert audit["overall"] == "FAIL"
    assert audit["checks"]["unit_semantics"]["status"] == "FAIL"


def test_pptx_internal_text_overflow_detection(tmp_path: Path) -> None:
    pptx_path = tmp_path / "overflow.pptx"
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shp = s.shapes.add_textbox(Inches(1.0), Inches(1.0), Inches(3.0), Inches(0.45))
    shp.text_frame.word_wrap = True
    shp.text_frame.text = "\n".join(f"Long bullet line {i}: extensive explanation exceeding height." for i in range(18))
    prs.save(str(pptx_path))

    geom = check_pptx_geometry(pptx_path)
    assert geom["passed"] is False
    assert len(geom["text_overflows"]) == 1


def test_decoupled_legacy_olist_adapter_contracts() -> None:
    assert geo_shares_from_registry({"geo_shares": {"dimension": "state"}, "country_shares": {"dimension": "old"}})["dimension"] == "state"
    assert geo_shares_from_registry({"country_shares": {"dimension": "customer_state"}})["dimension"] == "customer_state"
    assert (legacy_domain_currency("olist") or {}).get("code") == "BRL"
    mapped = legacy_domain_registry_kpis({"olist_repeat_customer_rate": 0.03, "olist_late_deliveries": 42})
    assert mapped["repeat_customer_rate"] == 0.03
    assert mapped["late_delivery_count"] == 42


def test_phase_c_unicode_and_cp1252_all_5_formats_readback(tmp_path: Path) -> None:
    from pypdf import PdfReader

    hi_dir = tmp_path / "hi_in"
    hi_dir.mkdir()
    hi_cats = ["इलेक्ट्रॉनिक्स", "पुस्तकें", "कपड़े"]
    hi_regions = ["भारत उत्तर", "भारत दक्षिण", "भारत पश्चिम"]
    hi_rows = ["order_id,श्रेणी,देश,कुल_राशि,तारीख"]
    for i in range(1, 21):
        hi_rows.append(f"H{i},{hi_cats[i % 3]},{hi_regions[i % 3]},{1500.0 + i * 25},2025-0{(i % 5) + 1}-{(i % 20) + 1:02d}")
    (hi_dir / "india_utf8.csv").write_text("\n".join(hi_rows) + "\n", encoding="utf-8-sig")
    r_hi = Path(run_pipeline(hi_dir, tmp_path / "hi_out", use_ai=False)["output_dir"])

    cp_dir = tmp_path / "cp_in"
    cp_dir.mkdir()
    streets = ["Hauptstraße", "Königstraße", "Bahnhofstraße"]
    countries = ["España", "México", "Österreich"]
    cp_rows = ["order_id,Straße,País,Precio,Umsatz_€,fecha"]
    for i in range(1, 21):
        cp_rows.append(f"E{i},{streets[i % 3]},{countries[i % 3]},{20.0 + i},{200.0 + i * 15},2025-0{(i % 5) + 1}-{(i % 20) + 1:02d}")
    (cp_dir / "europe_cp1252.csv").write_bytes(("\n".join(cp_rows) + "\n").encode("cp1252"))
    r_cp = Path(run_pipeline(cp_dir, tmp_path / "cp_out", use_ai=False)["output_dir"])

    def _extract_5(rdir: Path) -> dict[str, str]:
        wb = load_workbook(rdir / "analysis_workbook.xlsx", data_only=False)
        xlsx_txt = "\n".join(str(v) for ws in wb.worksheets for row in ws.iter_rows(values_only=True) for v in row if v is not None)
        wb.close()
        prs = Presentation(str(rdir / "executive_presentation.pptx"))
        pptx_txt = "\n".join(
            [shp.text_frame.text for sl in prs.slides for shp in sl.shapes if getattr(shp, "has_text_frame", False)]
            + [c.text for sl in prs.slides for shp in sl.shapes if getattr(shp, "has_table", False) for row in shp.table.rows for c in row.cells]
        )
        pdf_txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(rdir / "executive_insight_report.pdf")).pages)
        doc = Document(str(rdir / "business_report.docx"))
        docx_txt = "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for row in t.rows for c in row.cells])
        html_txt = (rdir / "interactive_dashboard.html").read_text(encoding="utf-8")
        return {"xlsx": xlsx_txt, "pptx": pptx_txt, "pdf": pdf_txt, "docx": docx_txt, "html": html_txt}

    for fmt, txt in _extract_5(r_hi).items():
        assert all(bad not in txt for bad in ("Ã", "à¤", "\ufffd")), f"Mojibake in HI {fmt}"
        for tok in ("श्रेणी", "देश", "कुल"):
            assert tok in txt, f"Missing Hindi token {tok!r} in {fmt}"
        assert any(c in txt for c in hi_cats) and any(r in txt for r in hi_regions), f"Missing Hindi segment values in {fmt}"

    for fmt, txt in _extract_5(r_cp).items():
        assert all(bad not in txt for bad in ("Ã", "à¤", "\ufffd")), f"Mojibake in CP1252 {fmt}"
        for tok in ("Straße", "País", "Precio", "Umsatz"):
            assert tok in txt, f"Missing CP1252 token {tok!r} in {fmt}"
        if fmt in {"xlsx", "docx", "html"}:
            # PPTX & PDF intentionally strip bare currency symbols via source_currency_text()
            assert "€" in txt, f"Missing CP1252 token '€' in {fmt}"
        assert any(c in txt for c in countries), f"Missing CP1252 country values in {fmt}"
        assert any(s in txt for s in streets), f"Missing CP1252 ß street values in {fmt}"

