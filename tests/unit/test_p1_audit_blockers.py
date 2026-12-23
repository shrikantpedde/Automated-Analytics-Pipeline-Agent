from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from agent.analyst_package.engine import Fields
from agent.analyst_package.qa_gate import QAAuditError, run_qa_audit
from agent.multi_pipeline import run_pipeline


def _isolated_env(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setenv("DATAPILOT_OUTPUT_ROOT", str(root / "outputs"))
    monkeypatch.setenv("DATAPILOT_JOB_STATE_ROOT", str(root / "job_state"))
    monkeypatch.setenv("DATAPILOT_UPLOAD_ROOT", str(root / "uploads"))
    monkeypatch.setenv("DATAPILOT_STAGED_UPLOAD_ROOT", str(root / "staged"))


def test_p1_order_grain_duplicate_and_conflict_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "corp_in"
    out_root = tmp_path / "corp_out"
    raw_dir.mkdir()

    # Exact oracle = 26,455.25; pipeline bug summed Q008 conflict (9,000.00) + Q013 dup (1,403.75) = 36,859.00 (+10,403.75)
    rows: list[dict[str, object]] = [
        {"order_id": "Q001", "order_date": "2025-01-03", "customer_id": "C01", "region": "North", "amount": 2500.00},
        {"order_id": "Q002", "order_date": "2025-01-06", "customer_id": "C02", "region": "South", "amount": 1800.50},
        {"order_id": "Q003", "order_date": "2025-01-09", "customer_id": "C03", "region": "East", "amount": 3200.00},
        {"order_id": "Q004", "order_date": "2025-01-12", "customer_id": "C04", "region": "West", "amount": 1450.25},
        {"order_id": "Q005", "order_date": "2025-01-15", "customer_id": "C05", "region": "North", "amount": 2100.75},
        {"order_id": "Q006", "order_date": "2025-01-18", "customer_id": "C06", "region": "South", "amount": 1900.00},
        {"order_id": "Q007", "order_date": "2025-01-21", "customer_id": "C07", "region": "East", "amount": 1750.00},
        # Q008: conflicting amounts on the same order_id without any line-item discriminator
        {"order_id": "Q008", "order_date": "2025-01-24", "customer_id": "C08", "region": "West", "amount": 4000.00},
        {"order_id": "Q008", "order_date": "2025-01-24", "customer_id": "C08", "region": "West", "amount": 5000.00},
        {"order_id": "Q009", "order_date": "2025-02-02", "customer_id": "C09", "region": "North", "amount": 1600.00},
        {"order_id": "Q010", "order_date": "2025-02-05", "customer_id": "C10", "region": "South", "amount": 1350.00},
        {"order_id": "Q011", "order_date": "2025-02-08", "customer_id": "C11", "region": "East", "amount": 1200.00},
        {"order_id": "Q012", "order_date": "2025-02-11", "customer_id": "C12", "region": "West", "amount": 1100.00},
        # Q013: exact duplicate order row
        {"order_id": "Q013", "order_date": "2025-02-14", "customer_id": "C13", "region": "North", "amount": 1403.75},
        {"order_id": "Q013", "order_date": "2025-02-14", "customer_id": "C13", "region": "North", "amount": 1403.75},
        {"order_id": "Q014", "order_date": "2025-02-17", "customer_id": "C14", "region": "South", "amount": 1050.00},
        {"order_id": "Q015", "order_date": "2025-02-20", "customer_id": "C15", "region": "East", "amount": 1150.00},
        {"order_id": "Q016", "order_date": "2025-03-01", "customer_id": "C16", "region": "West", "amount": 1300.00},
        {"order_id": "Q017", "order_date": "2025-03-04", "customer_id": "C17", "region": "North", "amount": 1600.00},
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "corporate_orders.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert qa["overall"] == "PASS", f"Expected QA PASS: {qa}"

    reg = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    assert float(reg["canonical_revenue"]["value"]) == pytest.approx(26455.25, abs=0.01)

    conflict_csv = run_dir / "duplicate_key_conflicts.csv"
    assert conflict_csv.is_file(), "Conflicting order ID Q008 must be quarantined to duplicate_key_conflicts.csv"
    cdf = pd.read_csv(conflict_csv)
    assert cdf["pk_value"].astype(str).tolist().count("Q008") == 2

    issues_df = pd.read_csv(run_dir / "data_issues_register.csv")
    assert any(issues_df["category"].astype(str).str.contains("Primary key conflict", case=False))

    signoff = pd.read_csv(run_dir / "metric_reconciliation_signoff.csv").iloc[0].to_dict()
    assert int(signoff["conflicting_key_rows"]) == 2
    assert int(signoff["duplicate_rows"]) == 1
    assert str(signoff["reconciliation_status"]).upper() == "PASS"


def test_p1_multiline_orders_preserved_when_discriminator_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "multiline_in"
    out_root = tmp_path / "multiline_out"
    raw_dir.mkdir()

    rows: list[dict[str, object]] = []
    for i in range(1, 16):
        oid = f"ORD-{i:03d}"
        rows.append({
            "order_id": oid, "order_item_id": 1, "product_id": f"SKU-{i:02d}A",
            "order_date": f"2025-01-{(i % 28) + 1:02d}", "region": "North", "amount": 100.0,
        })
        rows.append({
            "order_id": oid, "order_item_id": 2, "product_id": f"SKU-{i:02d}B",
            "order_date": f"2025-01-{(i % 28) + 1:02d}", "region": "North", "amount": 50.0,
        })
    pd.DataFrame(rows).to_csv(raw_dir / "order_lines.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    reg = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    assert float(reg["canonical_revenue"]["value"]) == pytest.approx(2250.0, abs=0.01)
    assert not (run_dir / "duplicate_key_conflicts.csv").is_file()


def test_p1_legitimate_na_in_source_memo_does_not_fail_qa_while_placeholders_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "memo_in"
    out_root = tmp_path / "memo_out"
    raw_dir.mkdir()

    memos = ["N/A", "Approved", "Expedited", "Standard"]
    rows = [
        {
            "order_id": f"M-{i:03d}",
            "order_date": f"2025-01-{(i % 28) + 1:02d}",
            "region": ["North", "South", "East"][i % 3],
            "memo": memos[i % len(memos)],
            "amount": 100.0 + float(i * 5),
        }
        for i in range(1, 25)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "orders_with_memo.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    seed_dir = Path(res["output_dir"])
    reg = json.loads((seed_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((seed_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    fact_df = pd.read_parquet(seed_dir / "master_analytics.parquet")
    ctx_fields = Fields(metric="amount", metric_agg="sum", date="order_date", dims=["region"], entity=None, order="order_id")

    def _run_qa(case_dir: Path) -> dict:
        ctx = SimpleNamespace(
            metrics_registry=json.loads(json.dumps(reg)),
            audit=json.loads(json.dumps(summary.get("audit") or {})),
            analysis=SimpleNamespace(fields=ctx_fields, sampled=False, kpis=summary.get("kpis") or []),
            reconciliation=summary.get("reconciliation") or [],
            data_source_path=case_dir / "master_analytics.parquet",
            domain="generic",
        )
        return run_qa_audit(case_dir, fact_df, ctx)

    # Legitimate source-data "N/A" inside memo / segment breakdown / quoted string must PASS without QAAuditError
    legit_dir = tmp_path / "legit_na"
    shutil.copytree(seed_dir, legit_dir)
    es_path = legit_dir / "executive_summary.md"
    es_path.write_text(
        es_path.read_text(encoding="utf-8")
        + '\n- segment: N/A; total: 960.0000; records: 6\n- memo: N/A (quoted source note "N/A")\n',
        encoding="utf-8",
    )
    legit_audit = _run_qa(legit_dir)
    assert legit_audit["overall"] == "PASS", f"Legitimate memo N/A triggered QA failure: {legit_audit}"

    # Real unfilled placeholders (TBD, TODO, INSERT_, raw N/A KPI value slot) MUST still FAIL QA
    for label, bad_line in (
        ("tbd", "\n- Next steps: TBD\n"),
        ("todo", "\n- Owner note: TODO finalize forecast\n"),
        ("insert", "\n- Headline: INSERT_REVENUE_HERE\n"),
        ("kpi_na", "\n- **Total Revenue**: N/A\n"),
    ):
        bad_dir = tmp_path / f"bad_{label}"
        shutil.copytree(seed_dir, bad_dir)
        bad_es = bad_dir / "executive_summary.md"
        bad_es.write_text(bad_es.read_text(encoding="utf-8") + bad_line, encoding="utf-8")
        try:
            bad_audit = _run_qa(bad_dir)
        except QAAuditError:
            bad_audit = json.loads((bad_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
        assert bad_audit["overall"] == "FAIL", f"Expected FAIL for placeholder {label}: {bad_audit}"


def test_p1_single_currency_stripping_fails_all_6_formats_and_notes_cannot_mask_pptx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "inr_in"
    out_root = tmp_path / "inr_out"
    raw_dir.mkdir()

    pd.DataFrame({
        "order_id": [f"ORD{i:03d}" for i in range(1, 21)],
        "order_date": [f"2025-0{(i % 4) + 1}-{(i % 20) + 1:02d}" for i in range(1, 21)],
        "region": ["North", "South"][0:1] * 10 + ["South"] * 10,
        "revenue_inr": [100.0 + i * 10 for i in range(1, 21)],
    }).to_csv(raw_dir / "sales_inr.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False, business_definitions={"currency_override": "INR"})
    seed_dir = Path(res["output_dir"])
    assert json.loads((seed_dir / "qa_audit_report.json").read_text(encoding="utf-8"))["overall"] == "PASS"

    reg = json.loads((seed_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((seed_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    assert reg["canonical_revenue"]["currency_code"] == "INR"
    fact_df = pd.read_parquet(seed_dir / "master_analytics.parquet")
    ctx_fields = Fields(metric="revenue_inr", metric_agg="sum", date="order_date", dims=["region"], entity=None, order="order_id")

    def _run_neg(fmt_key: str, mutate_fn) -> tuple[str, list[str]]:
        case_dir = tmp_path / f"single_neg_{fmt_key}"
        shutil.copytree(seed_dir, case_dir)
        ctx = SimpleNamespace(
            metrics_registry=json.loads(json.dumps(reg)),
            audit=json.loads(json.dumps(summary.get("audit") or {})),
            analysis=SimpleNamespace(fields=ctx_fields, sampled=False, kpis=summary.get("kpis") or []),
            reconciliation=summary.get("reconciliation") or [],
            data_source_path=case_dir / "master_analytics.parquet",
            domain="generic",
        )
        mutate_fn(case_dir)
        try:
            audit = run_qa_audit(case_dir, fact_df, ctx)
        except QAAuditError:
            audit = json.loads((case_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
        details = list((audit.get("checks") or {}).get("canonical_revenue_consistency", {}).get("details") or [])
        return str(audit["overall"]), details

    def _strip_inr_pptx_visible_only(d: Path) -> None:
        p = d / "executive_presentation.pptx"
        prs = Presentation(str(p))
        for sl in prs.slides:
            for shp in sl.shapes:
                if getattr(shp, "has_text_frame", False):
                    for para in shp.text_frame.paragraphs:
                        for run in para.runs:
                            run.text = run.text.replace("INR", "")
                        if not para.runs and "INR" in para.text:
                            para.text = para.text.replace("INR", "")
                if getattr(shp, "has_table", False):
                    for row in shp.table.rows:
                        for cell in row.cells:
                            for para in cell.text_frame.paragraphs:
                                for run in para.runs:
                                    run.text = run.text.replace("INR", "")
                                if not para.runs and "INR" in para.text:
                                    para.text = para.text.replace("INR", "")
            # Explicitly retain INR in speaker notes to prove notes cannot mask missing visible PPTX currency
            if not sl.has_notes_slide:
                sl.notes_slide.notes_text_frame.text = "Speaker note retains INR"
            elif "INR" not in sl.notes_slide.notes_text_frame.text:
                sl.notes_slide.notes_text_frame.text += "\nSpeaker note retains INR"
        prs.save(str(p))

    def _strip_inr_pdf(d: Path) -> None:
        from pypdf import PdfReader
        orig_text = "\n".join((p.extract_text() or "") for p in PdfReader(str(d / "executive_insight_report.pdf")).pages)
        c = canvas.Canvas(str(d / "executive_insight_report.pdf"), pagesize=letter)
        y = 760
        for line in orig_text.replace("INR", "").splitlines():
            if y < 40:
                c.showPage()
                y = 760
            c.drawString(40, y, line[:110])
            y -= 12
        c.showPage()
        c.save()

    def _strip_inr_docx(d: Path) -> None:
        p = d / "business_report.docx"
        doc = Document(str(p))
        for para in doc.paragraphs:
            for run in para.runs:
                run.text = run.text.replace("INR", "")
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.text = run.text.replace("INR", "")
        doc.save(str(p))

    def _strip_inr_md(d: Path) -> None:
        for md_name in ("executive_insight_report.md", "executive_summary.md"):
            p = d / md_name
            if p.is_file():
                p.write_text(p.read_text(encoding="utf-8").replace("INR", ""), encoding="utf-8")

    def _strip_inr_html(d: Path) -> None:
        p = d / "interactive_dashboard.html"
        p.write_text(p.read_text(encoding="utf-8").replace("INR", ""), encoding="utf-8")

    def _strip_inr_xlsx(d: Path) -> None:
        p = d / "analysis_workbook.xlsx"
        wb = load_workbook(str(p))
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    if cell.value is not None and "INR" in str(cell.value):
                        cell.value = str(cell.value).replace("INR", "")
        wb.save(str(p))
        wb.close()

    neg_outcomes = {
        fmt: _run_neg(fmt, fn)
        for fmt, fn in (
            ("pptx", _strip_inr_pptx_visible_only),
            ("pdf", _strip_inr_pdf),
            ("docx", _strip_inr_docx),
            ("md", _strip_inr_md),
            ("html", _strip_inr_html),
            ("xlsx", _strip_inr_xlsx),
        )
    }
    neg_results = {fmt: status for fmt, (status, _) in neg_outcomes.items()}
    assert neg_results == {
        "pptx": "FAIL",
        "pdf": "FAIL",
        "docx": "FAIL",
        "md": "FAIL",
        "html": "FAIL",
        "xlsx": "FAIL",
    }, f"Expected FAIL on all 6 single-currency formats when INR stripped: {neg_results}"
    for fmt, (_status, details) in neg_outcomes.items():
        assert any("INR" in msg for msg in details), f"Expected INR currency failure detail on {fmt}: {details}"


def test_p1_canonical_csv_export_escapes_formula_injection_keeps_negatives_numeric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "csv_inj_in"
    out_root = tmp_path / "csv_inj_out"
    raw_dir.mkdir()

    payloads = ["=CMD|x", "+1+1", "@SUM", "-cmd_neg", "\t=1", "\r=1", "Normal memo"]
    rows = [
        {
            "order_id": f"F-{i:03d}",
            "order_date": f"2025-02-{(i % 28) + 1:02d}",
            "region": "North" if i % 2 == 0 else "South",
            "memo": payloads[i - 1] if i <= len(payloads) else f"Standard {i}",
            "amount": -12.50 if i == 1 else (100.0 + float(i * 10)),
        }
        for i in range(1, 20)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "formula_test.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    final_csv = run_dir / "final_analytics_dataset.csv"
    assert final_csv.is_file()

    with final_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))

    by_id = {r["order_id"]: r for r in csv_rows}
    assert by_id["F-001"]["memo"] == "'=CMD|x"
    assert by_id["F-002"]["memo"] == "'+1+1"
    assert by_id["F-003"]["memo"] == "'@SUM"
    assert by_id["F-004"]["memo"] == "'-cmd_neg"
    assert by_id["F-005"]["memo"].startswith("'")
    assert by_id["F-006"]["memo"].startswith("'")
    assert by_id["F-007"]["memo"] == "Normal memo"
    # Numeric negative values MUST remain unescaped numbers (no leading ')
    assert not by_id["F-001"]["amount"].startswith("'")
    assert float(by_id["F-001"]["amount"]) == pytest.approx(-12.50, abs=0.001)
    # Internal Parquet must retain raw unescaped strings for analytics/Ask AI
    pq_df = pd.read_parquet(run_dir / "master_analytics.parquet")
    pq_by_id = pq_df.set_index("order_id")["memo"].to_dict()
    assert pq_by_id["F-001"] == "=CMD|x"


def test_p1_sidecar_and_timestamp_csv_formula_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent import governance

    _isolated_env(monkeypatch, tmp_path / "env")
    payloads = ["=CMD|x", "  =CMD|x", "+1+1", "@SUM", "-cmd", "\t=1", "\r=1"]

    # 1. Direct governance.protect_sidecar_csv must escape all 7 payloads while keeping numeric -12.5 raw
    sidecar_src = tmp_path / "sidecar.csv.unmasked.tmp"
    sidecar_dest = tmp_path / "sidecar.csv"
    pd.DataFrame({
        "column_name": ["memo"] * 8,
        "invalid_value": [*payloads, "-12.5"],
        "numeric_val": [-12.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }).to_csv(sidecar_src, index=False)
    governance.protect_sidecar_csv(sidecar_src, sidecar_dest, "run_sidecar_test")
    with sidecar_dest.open("r", encoding="utf-8", newline="") as fh:
        sc_rows = list(csv.DictReader(fh))
    assert [r["invalid_value"] for r in sc_rows] == [
        "'=CMD|x", "'  =CMD|x", "'+1+1", "'@SUM", "'-cmd", "'\t=1", "'\r=1", "-12.5"
    ]
    assert sc_rows[0]["numeric_val"] == "-12.5"

    # 2. End-to-end invalid_timestamp_flags.csv must escape =CMD|x in raw_value
    raw_dir = tmp_path / "ts_inj_in"
    out_root = tmp_path / "ts_inj_out"
    raw_dir.mkdir()
    rows = [
        {
            "order_id": f"T-{i:03d}",
            "order_date": "=CMD|x" if i == 1 else f"2025-02-{(i % 20) + 1:02d}",
            "region": "North" if i % 2 == 0 else "South",
            "amount": -12.50 if i == 1 else (100.0 + float(i * 10)),
        }
        for i in range(1, 20)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "ts_formula.csv", index=False)
    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    ts_csv = run_dir / "invalid_timestamp_flags.csv"
    assert ts_csv.is_file()
    with ts_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        ts_rows = list(csv.DictReader(fh))
    assert ts_rows and ts_rows[0]["raw_value"] == "'=CMD|x"


def test_p1_formula_trigger_csv_headers_sanitized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb
    from agent import cleaner, governance

    _isolated_env(monkeypatch, tmp_path / "env")

    # 1. cleaner.clean_large_asset must neutralize formula-trigger headers while preserving normal/Unicode headers
    src_csv = tmp_path / "large_hdr.csv"
    pd.DataFrame({
        "order_id": ["A-1", "A-2"],
        "=CMD|x": ["x1", "x2"],
        "+1+1": [10.0, 20.0],
        "Umsatz_€": [100.0, 200.0],
    }).to_csv(src_csv, index=False)
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE source_data AS SELECT * FROM read_csv_auto('{src_csv.as_posix()}', header=true)")
    asset = SimpleNamespace(large=True, connection=con, relation_name="source_data")
    cln_out = tmp_path / "cleaned_large_hdr.csv"
    cleaner.clean_large_asset(asset, cln_out)
    con.close()
    with cln_out.open("r", encoding="utf-8", newline="") as fh:
        cln_hdr = next(csv.reader(fh))
    assert cln_hdr == ["order_id", "'=CMD|x", "'+1+1", "Umsatz_€"]

    # 2. governance._protect_single_export on cleaned_*.csv (even with no PII and no date cols) must neutralize =CMD|x header
    gov_dir = tmp_path / "gov_hdr_dir"
    gov_dir.mkdir()
    raw_in = tmp_path / "raw_hdr_src.csv"
    df_hdr = pd.DataFrame({
        "order_id": ["G-1", "G-2"],
        "=CMD|x": ["ok", "ok2"],
        "Umsatz_€": [50.0, 75.0],
    })
    df_hdr.to_csv(raw_in, index=False)
    df_hdr.to_csv(gov_dir / "final_analytics_dataset.csv", index=False)
    df_hdr.to_csv(gov_dir / "cleaned_orders.csv", index=False)
    governance.apply_governance_outputs(gov_dir, run_id="gov_hdr_test", input_files=[raw_in])
    with (gov_dir / "cleaned_orders.csv").open("r", encoding="utf-8", newline="") as fh:
        sec_hdr = next(csv.reader(fh))
    assert sec_hdr == ["order_id", "'=CMD|x", "Umsatz_€"]


def test_p1_grain_suppression_caveat_documented_without_breaking_multiline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "sku_grain_in"
    out_root = tmp_path / "sku_grain_out"
    raw_dir.mkdir()

    rows = [
        {
            "order_id": "Q008" if i in (8, 9) else f"Q{i:03d}",
            "sku": f"SKU-{i:03d}",
            "product_id": f"P-{i:03d}",
            "order_date": f"2025-01-{(i % 25) + 1:02d}",
            "region": "North" if i % 2 == 0 else "South",
            "amount": 4000.0 + float(i * 100),
        }
        for i in range(1, 20)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "flat_with_sku.csv", index=False)
    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    assert not (run_dir / "duplicate_key_conflicts.csv").is_file()

    assump_txt = (run_dir / "assumptions_and_limitations.md").read_text(encoding="utf-8")
    recon_txt = (run_dir / "reconciliation_report.md").read_text(encoding="utf-8")
    for text_doc in (assump_txt, recon_txt):
        assert "order_id" in text_doc
        assert "sku" in text_doc
        assert "suppress" in text_doc.lower()
        assert "1 row per order" in text_doc.lower()


def test_p1_pptx_and_html_kpi_tile_na_fails_even_with_source_memo_na(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "na_tile_in"
    out_root = tmp_path / "na_tile_out"
    raw_dir.mkdir()

    memos = ["N/A", "Approved", "Expedited", "Standard"]
    rows = [
        {
            "order_id": f"N-{i:03d}",
            "order_date": f"2025-01-{(i % 25) + 1:02d}",
            "region": ["North", "South", "East"][i % 3],
            "memo": memos[i % len(memos)],
            "amount": 100.0 + float(i * 10),
        }
        for i in range(1, 22)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "memo_na.csv", index=False)
    res = run_pipeline(raw_dir, out_root, use_ai=False)
    seed_dir = Path(res["output_dir"])
    assert json.loads((seed_dir / "qa_audit_report.json").read_text(encoding="utf-8"))["overall"] == "PASS"

    reg = json.loads((seed_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((seed_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    fact_df = pd.read_parquet(seed_dir / "master_analytics.parquet")
    assert (fact_df["memo"].astype(str).str.strip() == "N/A").any()
    ctx_fields = Fields(metric="amount", metric_agg="sum", date="order_date", dims=["region"], entity=None, order="order_id")

    def _run_case(case_dir: Path) -> dict:
        ctx = SimpleNamespace(
            metrics_registry=json.loads(json.dumps(reg)),
            audit=json.loads(json.dumps(summary.get("audit") or {})),
            analysis=SimpleNamespace(fields=ctx_fields, sampled=False, kpis=summary.get("kpis") or []),
            reconciliation=summary.get("reconciliation") or [],
            data_source_path=case_dir / "master_analytics.parquet",
            domain="generic",
        )
        try:
            return run_qa_audit(case_dir, fact_df, ctx)
        except QAAuditError:
            return json.loads((case_dir / "qa_audit_report.json").read_text(encoding="utf-8"))

    # PPTX standalone KPI tile value = "N/A" must FAIL even when memo="N/A" is in fact_df
    pptx_dir = tmp_path / "pptx_tile_na"
    shutil.copytree(seed_dir, pptx_dir)
    prs = Presentation(str(pptx_dir / "executive_presentation.pptx"))
    hl_slide = next(
        sl for sl in prs.slides
        if any(getattr(sh, "has_text_frame", False) and "Headline numbers" in sh.text_frame.text for sh in sl.shapes)
    )
    canon_val = f"{float(reg['canonical_revenue']['value']):,.2f}"
    replaced = False
    for sh in hl_slide.shapes:
        if getattr(sh, "has_text_frame", False) and canon_val in sh.text_frame.text:
            sh.text_frame.text = "N/A"
            replaced = True
            break
    assert replaced, f"Could not locate canonical KPI value {canon_val!r} on Headline numbers slide"
    prs.save(str(pptx_dir / "executive_presentation.pptx"))
    pptx_audit = _run_case(pptx_dir)
    assert pptx_audit["overall"] == "FAIL", f"Expected PPTX KPI tile N/A to FAIL: {pptx_audit}"

    # HTML KPI tile <div class='tile'><div class='k'>Total Revenue</div><div class='v'>N/A</div></div> must FAIL
    html_dir = tmp_path / "html_tile_na"
    shutil.copytree(seed_dir, html_dir)
    html_p = html_dir / "interactive_dashboard.html"
    html_p.write_text(
        html_p.read_text(encoding="utf-8").replace(
            "</body>", "<div class='tile'><div class='k'>Total Revenue</div><div class='v'>N/A</div></div></body>"
        ),
        encoding="utf-8",
    )
    html_audit = _run_case(html_dir)
    assert html_audit["overall"] == "FAIL", f"Expected HTML KPI tile N/A to FAIL: {html_audit}"

