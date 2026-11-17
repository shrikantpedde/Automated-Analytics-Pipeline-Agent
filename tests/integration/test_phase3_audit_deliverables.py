from __future__ import annotations

import json
from pathlib import Path

import openpyxl
import pandas as pd

from agent.analyst_package import build_analyst_package
from agent.multi_pipeline import run_pipeline
from agent.semantic_profile import profile_dataset
from agent.verification import MetricEvidence, verify_metric
from src.marts.rfm_analysis import RFMMart


def _retail_sheet(start: int, rows: int, *, cancelled: int = 0, missing_customers: int = 0) -> pd.DataFrame:
    data = []
    for index in range(rows):
        data.append({
            "Invoice": f"I{start + index:07d}",
            "Stock Code": f"SKU-{index % 31:04d}",
            "Description": "Grand Total" if index == rows - 1 else f"Product family {index % 7}",
            "Invoice Date": (pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)).strftime("%d/%m/%Y %H:%M"),
            "Quantity": 1 + index % 5,
            "Unit Price": f"${12.50 + index / 7:,.2f}" if index % 13 else f"({12.50 + index / 7:.2f})",
            "Discount": 0.05 if index % 8 == 0 else 0.0,
            "Tax": 0.08 if index % 9 == 0 else 0.0,
            "Status": "Cancelled" if index < cancelled else "Completed",
            "Customer ID": None if index < missing_customers else f"C{(index % 48):05d}",
        })
    return pd.DataFrame(data)


def test_messy_multisheet_run_surfaces_formula_exclusions_and_caveats(tmp_path: Path):
    source_dir, output_dir = tmp_path / "input", tmp_path / "outputs"
    source_dir.mkdir()
    workbook = source_dir / "retail_actuals_budget.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        _retail_sheet(0, 160, cancelled=8, missing_customers=18).to_excel(writer, sheet_name="Actuals", index=False)
        _retail_sheet(10_000, 150, cancelled=0, missing_customers=9).to_excel(writer, sheet_name="Budget", index=False)

    result = run_pipeline(source_dir, output_dir, use_ai=False)
    run_dir = Path(result["output_dir"])
    classification = json.loads((run_dir / "ingestion_classification.json").read_text(encoding="utf-8"))
    assert classification["excel_sheets"][0]["action"] == "separate"
    assert "distinct scenario" in classification["excel_sheets"][0]["reason"]

    metric_audit = json.loads((run_dir / "metric_verification.json").read_text(encoding="utf-8"))
    derived_tables = [item for item in metric_audit["tables"].values() if (item.get("definition") or {}).get("status") == "proposed"]
    assert derived_tables, "At least one sheet should have a verified derived monetary metric."
    definition = derived_tables[0]["definition"]
    assert definition["exact_expression"] == "SUM(Quantity * Unit Price)"
    assert "Discount" in definition["modifier_columns_detected"]
    assert "Tax" in definition["modifier_columns_detected"]
    assert derived_tables[0]["verification"]["reportable"] is True

    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    audit_lines = "\n".join(summary["audit_summary"])
    assert "SUM(Quantity * Unit Price)" in audit_lines
    assert "Formula source columns: Quantity, Unit Price" in audit_lines
    assert "unadjusted modifier" in audit_lines.casefold() or "Detected modifiers not applied" in audit_lines
    assert "source rows ingested" in audit_lines
    assert "rows quarantined" in audit_lines
    assert "HARD BLOCK — RFM section suppressed" in audit_lines

    dashboard = (run_dir / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert "Metric verification &amp; row eligibility" in dashboard
    assert "SUM(Quantity * Unit Price)" in dashboard
    report = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "Metric verification & row eligibility" in report
    assert "Quantity, Unit Price" in report

    workbook = openpyxl.load_workbook(run_dir / "analysis_workbook.xlsx", data_only=True, read_only=True)
    summary_values = [str(cell.value) for row in workbook["Executive_Summary"].iter_rows() for cell in row if cell.value is not None]
    assert any("SUM(Quantity * Unit Price)" in value for value in summary_values)
    assert any("rows quarantined" in value for value in summary_values)
    interactive = openpyxl.load_workbook(run_dir / "excel_interactive_dashboard.xlsx", data_only=True, read_only=True)
    dashboard_values = [str(cell.value) for row in interactive["Dashboard"].iter_rows() for cell in row if cell.value is not None]
    assert any("SUM(Quantity * Unit Price)" in value for value in dashboard_values)
    workbook.close()
    interactive.close()


def test_hard_block_suppresses_only_metric_widgets_and_keeps_exact_reason(tmp_path: Path):
    rows = 140
    frame = pd.DataFrame({
        "Order ID": [f"O{index:06d}" for index in range(rows)],
        "Customer ID": [f"C{index % 40:05d}" for index in range(rows)],
        "Order Date": pd.date_range("2024-01-01", periods=rows, freq="D"),
        "Net Amount": [20.0 + (index % 19) for index in range(rows)],
        "Region": [f"Region {index % 5}" for index in range(rows)],
    })
    semantic = profile_dataset(frame).to_dict()
    metric = semantic["primary_metric"]
    exact_reason = "The metric is blocked because its source units are incompatible."
    verification = verify_metric(MetricEvidence(
        metric_name=metric, value=float(frame[metric].sum()), unit="count", expected_unit="currency",
        units_compatible=False, expected_numeric=True, numeric_parse_rate=1.0,
    )).to_dict()
    assert verification["reportable"] is False
    run_dir = tmp_path / "hard_block_run"
    run_dir.mkdir()
    frame.to_csv(run_dir / "master_analytics.csv", index=False)
    (run_dir / "semantic_profile.json").write_text(json.dumps(semantic), encoding="utf-8")
    (run_dir / "metric_verification.json").write_text(json.dumps({metric: verification}), encoding="utf-8")

    status = build_analyst_package(run_dir, run_id="phase3-hard-block", input_files=["source.csv"], analysis_csv="master_analytics.csv")
    assert status["status"] in {"completed", "partial"}
    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    assert summary["fields"]["metric"] is None
    assert not any(kpi["key"] == "metric_total" for kpi in summary["kpis"])
    assert any(kpi["key"] == "records" for kpi in summary["kpis"])
    dashboard = (run_dir / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert exact_reason in dashboard
    xlsx = openpyxl.load_workbook(run_dir / "analysis_workbook.xlsx", data_only=True, read_only=True)
    values = [str(cell.value) for row in xlsx["Executive_Summary"].iter_rows() for cell in row if cell.value is not None]
    assert any(exact_reason in value for value in values)
    xlsx.close()


def test_rfm_entity_coverage_over_five_percent_hard_blocks_with_count():
    rows = 120
    frame = pd.DataFrame({
        "Customer ID": [None if index < 9 else f"C{index % 38:05d}" for index in range(rows)],
        "Order ID": [f"O{index:06d}" for index in range(rows)],
        "Order Date": pd.date_range("2024-02-01", periods=rows, freq="D"),
        "Net Revenue": [50.0 + (index % 23) for index in range(rows)],
    })
    result = RFMMart().build_customer_cohort_payload(frame)
    assert result["status"] == "blocked"
    assert result["data_quality"]["rows_missing_customer_id"] == 9
    assert "9 of 120 rows (7.5%)" in result["reason"]
