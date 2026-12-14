"""Universal Multi-Domain, Determinism, Cross-Deliverable Reconciliation & Ask AI Hardening Tests."""
from __future__ import annotations

import base64
import json
import re
import zlib
from pathlib import Path

import duckdb
import numpy as np
import openpyxl
import pandas as pd
import pytest
from pptx import Presentation

from agent.analyst_package import build_analyst_package
from agent.analyst_package.engine import detect_fields
from agent.analyst_package.schema_profiler import discover_schema
from agent.chat_context import execute_read_only_analytical_query, plan_deterministic_analytical_sql
from agent.multi_pipeline import run_pipeline
from agent.semantic_profile import profile_dataset


def _pdf_page_count(pdf_path: Path) -> int:
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b", raw))


def _pdf_text(pdf_path: Path) -> str:
    raw = pdf_path.read_bytes()
    parts = [raw.decode("latin-1", errors="ignore")]
    for m in re.finditer(rb"stream[\r\n]+(.*?)endstream", raw, flags=re.S):
        payload = m.group(1).strip()
        try:
            parts.append(zlib.decompress(payload).decode("latin-1", errors="ignore"))
            continue
        except Exception:
            pass
        try:
            raw_a85 = payload.split(b"~>")[0]
            decoded = base64.a85decode(raw_a85, adobe=False, ignorechars=b" \t\r\n")
            parts.append(zlib.decompress(decoded).decode("latin-1", errors="ignore"))
        except Exception:
            pass
    return "\n".join(parts)


def _domain_archetypes() -> dict[str, tuple[pd.DataFrame, str]]:
    rng = np.random.default_rng(77)
    n = 150
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    healthcare = pd.DataFrame({
        "patient_id": [f"PAT{i % 75:04d}" for i in range(n)],
        "encounter_id": [f"ENC{i:05d}" for i in range(n)],
        "admission_date": dates.strftime("%Y-%m-%d"),
        "department": rng.choice(["Cardiology", "Oncology", "Neurology", "ICU"], size=n),
        "diagnosis_code": rng.choice(["I21.9", "C34.9", "I63.9", "J18.9"], size=n),
        "billing_amount": np.round(rng.uniform(1200, 18000, size=n), 2),
        "readmitted_30d": rng.choice([0, 1], size=n, p=[0.85, 0.15]),
        "all_null_col": [None] * n,
        "constant_col": [42] * n,
        "single_cat_col": ["Active"] * n,
    })

    banking = pd.DataFrame({
        "loan_id": [f"LN{i:05d}" for i in range(n)],
        "borrower_id": [f"BR{i % 90:04d}" for i in range(n)],
        "origination_date": dates.strftime("%Y-%m-%d"),
        "loan_grade": rng.choice(["A", "B", "C", "D"], size=n),
        "branch": rng.choice(["Mumbai", "Delhi", "Bengaluru"], size=n),
        "loan_amount": np.round(rng.uniform(5000, 75000, size=n), 2),
        "interest_rate": np.round(rng.uniform(5.5, 19.5, size=n), 2),
        "default_flag": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
    })

    supply_chain = pd.DataFrame({
        "shipment_id": [f"SHP{i:05d}" for i in range(n)],
        "supplier_id": [f"SUP{i % 30:03d}" for i in range(n)],
        "ship_date": dates.strftime("%Y-%m-%d"),
        "carrier": rng.choice(["BlueDart", "FedEx", "DHL", "Delhivery"], size=n),
        "warehouse": rng.choice(["WH-North", "WH-South", "WH-West"], size=n),
        "freight_cost": np.round(rng.uniform(40, 800, size=n), 2),
        "lead_time_days": np.round(rng.uniform(1, 14, size=n), 1),
    })

    hr = pd.DataFrame({
        "employee_id": [f"EMP{i:04d}" for i in range(n)],
        "hire_date": pd.date_range("2020-01-01", periods=n, freq="W").strftime("%Y-%m-%d"),
        "department": rng.choice(["Engineering", "Sales", "Finance", "Operations"], size=n),
        "location": rng.choice(["Remote", "NYC", "London", "Pune"], size=n),
        "salary": np.round(rng.uniform(55000, 190000, size=n), 2),
        "attrition": rng.choice(["Yes", "No"], size=n, p=[0.18, 0.82]),
    })

    marketing = pd.DataFrame({
        "campaign_id": [f"CMP{i % 20:03d}" for i in range(n)],
        "date": dates.strftime("%Y-%m-%d"),
        "channel": rng.choice(["Search", "Social", "Email", "Display"], size=n),
        "audience_segment": rng.choice(["Enterprise", "SMB", "Startup"], size=n),
        "spend": np.round(rng.uniform(200, 5000, size=n), 2),
        "conversions": rng.integers(1, 120, size=n),
        "roas": np.round(rng.uniform(1.1, 6.5, size=n), 2),
    })

    return {
        "healthcare": (healthcare, "healthcare"),
        "banking": (banking, "banking"),
        "supply_chain": (supply_chain, "supply_chain"),
        "hr": (hr, "hr"),
        "marketing": (marketing, "marketing"),
    }


def test_semantic_profile_and_deliverables_have_zero_retail_leakage(tmp_path):
    """Non-retail domains detect correctly and omit retail-only terminology and edge-case NaNs."""
    archetypes = _domain_archetypes()
    retail_leak_terms = ("aov", "sku", "gmv", "rfm", "cart", "merchandise")

    for name, (df, expected_domain) in archetypes.items():
        prof = profile_dataset(df).to_dict()
        assert prof["domain"] == expected_domain

        # Healthcare run gets edge-case degenerate columns checked end-to-end
        if name == "healthcare":
            run_dir = tmp_path / "healthcare_run"
            run_dir.mkdir(parents=True)
            df.to_csv(run_dir / "master_analytics.csv", index=False)
            status = build_analyst_package(
                run_dir,
                run_id="hc-01",
                input_files=["healthcare.csv"],
                fact_table="encounters",
            )
            assert status["status"] == "completed"
            md_text = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8").lower()
            for term in retail_leak_terms:
                assert term not in md_text, f"Retail term '{term}' leaked into healthcare report"
            assert "__agent_" not in md_text
            assert "nan" not in md_text.split()
            assert "undefined" not in md_text

            payload = json.loads((run_dir / "dashboard_payload.json").read_text(encoding="utf-8"))
            assert payload["kpis"][0]["value"] == pytest.approx(float(df["billing_amount"].sum()), abs=0.05)


def test_messy_excel_subtotals_and_footnotes_do_not_double_count(tmp_path):
    """Messy Excel with Grand Total, Subtotal, footnote rows, and mixed dates reconciles cleanly."""
    src = tmp_path / "in"
    out = tmp_path / "out"
    src.mkdir()

    sheet1 = pd.DataFrame({
        "transaction_id": ["T001", "T002", "T003", None, None, None],
        "transaction_date": ["2024-01-15", "16/01/2024", "2024/01/17", None, None, None],
        "department": ["Sales", "Engineering", "Marketing", "Grand Total", "Subtotal", "Note: Preliminary figures"],
        "region": ["North", "South", "East", None, None, None],
        "amount": [1000.0, 2000.0, 1500.0, 4500.0, 4500.0, None],
    })

    wb_path = src / "messy_finance.xlsx"
    with pd.ExcelWriter(wb_path) as writer:
        sheet1.to_excel(writer, sheet_name="Finance_Ledger", index=False)

    res = run_pipeline(src, out, use_ai=False)
    run_dir = Path(res["output_dir"])
    master = pd.read_csv(run_dir / "final_analytics_dataset.csv")
    # Valid transactions sum to 1000+2000+1500 = 4,500 (Grand Total, Subtotal & footnote excluded!)
    assert float(master["amount"].sum()) == pytest.approx(4500.0, abs=0.01)
    assert len(master) == 3
    assert not master["department"].astype(str).str.contains("Total|Subtotal|Note:", case=False, na=False).any()


def test_run_to_run_determinism_and_cross_deliverable_reconciliation(tmp_path):
    """Two consecutive runs produce identical structure & reconciled KPIs across all 5 deliverable formats."""
    rng = np.random.default_rng(123)
    n = 120
    df = pd.DataFrame({
        "shipment_id": [f"SHP{i:04d}" for i in range(n)],
        "carrier": rng.choice(["Carrier_A", "Carrier_B", "Carrier_C"], size=n),
        "warehouse": rng.choice(["WH_1", "WH_2"], size=n),
        "ship_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "freight_cost": np.round(rng.uniform(100.0, 900.0, size=n), 2),
    })
    expected_total = float(df["freight_cost"].sum())

    run_outputs = []
    for idx in (1, 2):
        run_dir = tmp_path / f"run_{idx}"
        run_dir.mkdir()
        df.to_csv(run_dir / "master_analytics.csv", index=False)
        status = build_analyst_package(
            run_dir,
            run_id=f"det-{idx}",
            input_files=["shipments.csv"],
            fact_table="shipments",
        )
        assert status["status"] == "completed"
        run_outputs.append(run_dir)

    r1, r2 = run_outputs

    # 1. Identical file lists, PDF page count, PPTX slide count, chart count
    files1 = sorted(p.name for p in r1.iterdir() if p.is_file())
    files2 = sorted(p.name for p in r2.iterdir() if p.is_file())
    assert files1 == files2

    pdf1_pages = _pdf_page_count(r1 / "executive_insight_report.pdf")
    pdf2_pages = _pdf_page_count(r2 / "executive_insight_report.pdf")
    assert pdf1_pages == pdf2_pages and pdf1_pages >= 1

    pptx1_slides = len(Presentation(r1 / "executive_presentation.pptx").slides)
    pptx2_slides = len(Presentation(r2 / "executive_presentation.pptx").slides)
    assert pptx1_slides == pptx2_slides and pptx1_slides >= 5

    charts1 = sorted(p.name for p in r1.glob("*.png"))
    charts2 = sorted(p.name for p in r2.glob("*.png"))
    assert charts1 == charts2 and len(charts1) >= 4

    # 2. Cross-deliverable reconciliation on Run 1
    summary = json.loads((r1 / "analysis_summary.json").read_text(encoding="utf-8"))
    summary_total = next(k["value"] for k in summary["kpis"] if k["key"] == "metric_total")
    assert summary_total == pytest.approx(expected_total, abs=0.05)

    payload = json.loads((r1 / "dashboard_payload.json").read_text(encoding="utf-8"))
    payload_total = next(k["value"] for k in payload["kpis"] if k["key"] == "primary_metric")
    assert payload_total == pytest.approx(expected_total, abs=0.05)

    formatted_2dp = f"{expected_total:,.2f}"
    wb = openpyxl.load_workbook(r1 / "analysis_workbook.xlsx", data_only=True)
    wb_text = " ".join(
        str(v) for ws in wb.worksheets for row in ws.iter_rows(values_only=True) for v in row if v is not None
    )
    assert str(n) in wb_text
    assert formatted_2dp in wb_text or f"{expected_total:.0f}" in wb_text

    pptx_text = "\n".join(
        sh.text_frame.text for s in Presentation(r1 / "executive_presentation.pptx").slides for sh in s.shapes if sh.has_text_frame
    )
    assert formatted_2dp in pptx_text

    pdf_text = _pdf_text(r1 / "executive_insight_report.pdf")
    assert formatted_2dp in pdf_text or f"{expected_total / 1000:.1f}K" in pdf_text

    md_text = (r1 / "executive_insight_report.md").read_text(encoding="utf-8")
    assert formatted_2dp in md_text or f"{expected_total / 1000:.1f}K" in md_text

    html_text = (r1 / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert f'"{expected_total:.2f}"' in html_text or str(round(expected_total, 2)) in html_text


def test_ask_ai_comparative_trend_and_highest_rate_queries(tmp_path):
    """Ask AI deterministic SQL planner accurately answers comparative, trend, and rate queries across domains."""
    hr_path = tmp_path / "hr.parquet"
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("""CREATE TABLE hr AS SELECT * FROM (VALUES
            ('Engineering', '2024-01-15', 140000.0, 'No'),
            ('Engineering', '2024-02-15', 160000.0, 'No'),
            ('Sales', '2024-01-15', 80000.0, 'Yes'),
            ('Sales', '2024-02-15', 90000.0, 'Yes'),
            ('Operations', '2024-03-15', 70000.0, 'No')
        ) AS t(department, hire_date, salary, attrition)""")
        con.execute(f"COPY hr TO '{hr_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    cols = [
        {"name": "department", "type": "VARCHAR"},
        {"name": "hire_date", "type": "VARCHAR"},
        {"name": "salary", "type": "DOUBLE"},
        {"name": "attrition", "type": "VARCHAR"},
    ]

    # 1. Comparative average across dimension
    plan_cmp = plan_deterministic_analytical_sql("Compare average salary across department", cols)
    assert plan_cmp is not None
    res_cmp = execute_read_only_analytical_query(hr_path, plan_cmp["sql"], columns=cols)
    assert res_cmp["rows"][0]["Department"] == "Engineering"
    assert res_cmp["rows"][0]["Avg Salary"] == 150000.0

    # 2. Time trend
    plan_trend = plan_deterministic_analytical_sql("What is the trend of salary over time?", cols)
    assert plan_trend is not None and plan_trend["intent"] == "time_trend"
    res_trend = execute_read_only_analytical_query(hr_path, plan_trend["sql"], columns=cols)
    assert len(res_trend["rows"]) == 3

    # 3. Highest rate by dimension
    plan_rate = plan_deterministic_analytical_sql("Which department has the highest attrition?", cols)
    assert plan_rate is not None
    res_rate = execute_read_only_analytical_query(hr_path, plan_rate["sql"], columns=cols)
    assert res_rate["rows"][0]["Department"] == "Sales"
    assert res_rate["rows"][0]["Attrition Rate (%)"] == 100.0
