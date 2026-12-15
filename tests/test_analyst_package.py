"""Tests for the senior-analyst deliverables package.

These tests do not need DuckDB: they emulate the files and structures the pipeline writes
(cleaned analysis CSV, `quality`, `profiles`) from a deliberately dirty synthetic upload, run
`build_analyst_package`, and check that every deliverable exists, opens, and reconciles to an
independently computed ground truth.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent.analyst_package import build_analyst_package, impact_effort_lines
from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_html import build_cube, build_dashboard_html
from agent.analyst_package.engine import analyze, detect_fields
import agent.analyst_package.report as report_builder


# ----------------------------------------------------------------------------------------------
# Synthetic dirty retail upload with known, planted patterns
# ----------------------------------------------------------------------------------------------
def make_clean(n: int = 12000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-10-20")      # last month deliberately partial
    dates = pd.date_range(start, end)
    month = dates.month.values
    w = np.where(month >= 11, 1.8, np.where(month <= 2, 0.8, 1.0)) * (1 + np.arange(len(dates)) / len(dates) * 0.8)
    od = rng.choice(dates, size=n, p=w / w.sum())
    cat = rng.choice(["Electronics", "Home", "Fashion", "Toys", "Books", "Sports"], size=n, p=[.30, .25, .20, .10, .08, .07])
    base = pd.Series(cat).map({"Electronics": 220, "Home": 90, "Fashion": 70, "Toys": 40, "Books": 25, "Sports": 60}).to_numpy()
    qty = rng.integers(1, 5, size=n)
    rev = qty * base * rng.lognormal(0, 0.35, size=n)
    rev[rng.choice(n, size=int(n * 0.004), replace=False)] *= 15
    cust = rng.integers(1, 2501, size=n)
    return pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(n)], "order_date": pd.to_datetime(od).strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": [f"C{c:05d}" for c in cust], "region": rng.choice(["North", "South", "East", "West", "Central"], size=n, p=[.35, .25, .2, .12, .08]),
        "category": cat, "channel": rng.choice(["Web", "Store", "App"], size=n, p=[.5, .3, .2]), "quantity": qty,
        "revenue": rev.round(2), "cost": (rev * rng.uniform(0.55, 0.8, size=n)).round(2), "rating": rng.integers(1, 6, size=n),
        "customer_email": [f"u{c}@example.com" for c in cust],
    })


def emulate_run(run_dir: Path) -> dict:
    """Write master_analytics.csv and build quality/profiles shaped exactly like the pipeline's."""
    clean = make_clean()
    raw_rows = len(clean) + 240                      # pretend 240 junk rows were removed
    quality_nulls = {c: 0 for c in clean.columns}
    clean.loc[clean.sample(frac=0.03, random_state=1).index, "region"] = None
    clean.to_csv(run_dir / "master_analytics.csv", index=False)
    cols = []
    for c in clean.columns:
        s = clean[c]
        num = pd.api.types.is_numeric_dtype(s)
        cols.append({"name": c, "type": "DOUBLE" if num and s.dtype.kind == "f" else "BIGINT" if num else "VARCHAR", "rows": len(clean),
                     "null_count": int(s.isna().sum()), "null_percent": float(round(s.isna().mean() * 100, 2)), "distinct_count": int(s.nunique()),
                     "min": s.min() if num else None, "max": s.max() if num else None, "mean": float(s.mean()) if num else None, "median": float(s.median()) if num else None})
    quality = {"orders": {
        "raw_rows": raw_rows, "cleaned_rows": len(clean), "empty_rows_removed": 40, "sparse_rows_removed": 20, "duplicate_rows_removed": 180,
        "retention": len(clean) / raw_rows, "data_columns": list(clean.columns),
        "before_null_counts": {c: int(clean[c].isna().sum()) + 5 for c in clean.columns}, "after_null_counts": {c: int(clean[c].isna().sum()) for c in clean.columns},
        "value_standardizations": [{"column": "category", "from": "electronics ", "to": "Electronics", "rows": 120, "rule": "case, spacing or stray symbol"},
                                   {"column": "quantity", "from": "negative values", "to": "absolute value", "rows": 9, "rule": "sign error: this quantity cannot be negative"}],
        "timestamp_checks": [{"column": "order_date", "attempted": True, "converted": True, "nonempty_values": raw_rows, "parsed_values": raw_rows - 60, "invalid_values": 60,
                              "parse_ratio": 0.99, "action": "parsed to TIMESTAMP using %Y-%m-%d; unparseable values become NULL", "formats": ["%Y-%m-%d"], "parse_sql": "x"}],
        "numeric_cast_checks": [{"column": "revenue", "attempted": True, "converted": True, "nonempty_values": raw_rows, "parsed_values": raw_rows - 15, "invalid_values": 15,
                                 "parse_ratio": 0.999, "action": "currency/numeric text converted to DOUBLE"}],
        "nonfinite_numeric_checks": [], "imputation_checks": [{"column": "cost", "type": "DOUBLE", "strategy": "median", "value": 120.5, "missing_filled": 30, "skewness": 3.1}],
    }}
    profiles = {"orders": {"rows": len(clean), "columns": cols}}
    return {"quality": quality, "profiles": profiles, "clean": clean}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("run")
    emu = emulate_run(run_dir)
    pd.DataFrame({"category": ["Electronics", "Home"], "order_items": [25, 18], "order_volume": [20, 15],
                  "gmv": [5200.0, 2700.0], "shipping_revenue": [300.0, 260.0], "average_review_score": [4.4, 3.9],
                  "top10_gmv": [True, True], "bottom10_gmv": [False, False]}).to_csv(run_dir / "category_performance.csv", index=False)
    pd.DataFrame({"customer_state": ["SP", "RJ"], "orders": [100, 50], "product_revenue": [9000.0, 4000.0],
                  "shipping_revenue": [900.0, 640.0], "freight_to_price_ratio": [0.10, 0.16]}).to_csv(run_dir / "freight_economics_by_state.csv", index=False)
    pd.DataFrame({"delivery_status": ["On Time", "Late Delivery"], "orders": [80, 20],
                  "average_review_score": [4.5, 2.8]}).to_csv(run_dir / "delivery_review_impact.csv", index=False)
    pd.DataFrame({"cohort_month": ["2024-01", "2024-02"], "month_0": [1.0, 1.0],
                  "month_1": [0.35, 0.2], "month_2": [0.18, None]}).to_csv(run_dir / "cohort_retention.csv", index=False)
    status = build_analyst_package(
        run_dir, run_id="test-run", input_files=["orders.csv"], quality=emu["quality"], profiles=emu["profiles"], fact_table="orders",
        outlier_summary={"columns": [{"table": "orders", "column": "revenue", "flagged_rows": 250, "non_null_values": 12000, "flagged_percent": 2.08}]},
        date_validation={"future_date_values": 0, "future_date_by_column": {}}, schema_validation={"valid": True, "errors": []})
    return run_dir, status, emu


EXPECTED = ["analysis_workbook.xlsx", "excel_interactive_dashboard.xlsx", "executive_insight_report.md", "executive_insight_report.pdf", "analysis_notebook.ipynb", "interactive_dashboard.html", "recommendations.csv", "insights.csv", "kpi_definitions.csv", "data_quality_scorecard.csv",
            "column_quality.csv", "cleaning_log.csv", "data_issues_register.csv", "data_dictionary.csv", "reconciliation_report.csv", "analysis_queries.sql",
            "assumptions_and_limitations.md", "analysis_summary.json", "data_lineage.md", "00_README_deliverables_index.md", "chart_trend.png"]


def test_all_deliverables_written(built):
    run_dir, status, _ = built
    assert status["status"] in ("ok", "completed", "partial"), status
    persisted = json.loads((run_dir / "analyst_package_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "completed"
    assert not persisted["verification"]["missing"]
    assert not persisted["verification"]["empty"]
    assert not persisted["verification"]["invalid"]
    # analyst_package_status.json is written after verification runs, so not in file_sizes_bytes
    assert (run_dir / "analyst_package_status.json").stat().st_size > 0
    for name in ("category_revenue.csv", "category_performance.csv", "advanced_metrics.csv"):
        assert not pd.read_csv(run_dir / name).empty
    chart_count = len(list(run_dir.glob("*.png")))
    with zipfile.ZipFile(run_dir / "business_report.docx") as archive:
        assert sum(name.startswith("word/media/") for name in archive.namelist()) >= chart_count
    assert (run_dir / "executive_insight_report.pdf").read_bytes().count(b"/Subtype /Image") >= chart_count
    assert (run_dir / "quality_report.pdf").is_file() and (run_dir / "quality_report.pdf").stat().st_size > 0
    for name in EXPECTED:
        assert (run_dir / name).exists() and (run_dir / name).stat().st_size > 0, name
    assert not status["failed"]
    score = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))["data_health_score"]
    scorecard = pd.read_csv(run_dir / "data_quality_scorecard.csv")
    assert score is not None and 0 <= score <= 100
    assert scorecard["dq_score_after"].between(0, 100).all()


def test_executive_presentation_uses_source_currency_units(built):
    pytest.importorskip("pptx")
    from pptx import Presentation

    run_dir, _, _ = built
    presentation = Presentation(run_dir / "executive_presentation.pptx")
    slide_text = "\n".join(
        shape.text
        for slide in presentation.slides
        for shape in slide.shapes
        if shape.has_text_frame
    )
    assert not re.search(r"R\$|[$€£¥₹₩₽₺₫₴₦₱₪₡₲₵₸₭₮]", slide_text)

    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    total = next(kpi["value"] for kpi in summary["kpis"] if kpi["key"] == "metric_total")
    assert f"{total:,.2f}" in slide_text


def test_executive_insight_report_uses_source_currency_units(built):
    run_dir, _, _ = built
    report = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    total = next(kpi["value"] for kpi in summary["kpis"] if kpi["key"] == "metric_total")

    assert not re.search(r"R\$|[$€£¥₹₩₽₺₫₴₦₱₪₡₲₵₸₭₮]", report)
    assert f"{total:,.2f}" in report


def test_executive_insight_report_deduplicates_consecutive_metric_bullets(tmp_path, monkeypatch):
    kpi = {
        "key": "metric_total",
        "name": "Total Revenue",
        "display": "20.35M",
        "definition": "Total revenue",
        "value": 20_350_000,
    }
    analysis = SimpleNamespace(
        fields=SimpleNamespace(metric="revenue", metric_agg="sum"),
        kpis=[kpi, dict(kpi)],
        customers={},
        sampled=False,
        n_rows=2,
        recommendations=[],
    )
    ctx = PackageContext(
        run_dir=tmp_path,
        run_id="report-dedup-test",
        generated_at="",
        input_files=[],
        analysis=analysis,
        frame=pd.DataFrame(),
        safe_columns=[],
    )
    monkeypatch.setattr(report_builder, "_pdf", lambda *args: (_ for _ in ()).throw(RuntimeError("skip PDF")))
    monkeypatch.setattr(report_builder, "build_executive_presentation", lambda *args: None)
    monkeypatch.setattr("agent.report_styling.docx_report", lambda *args: None)

    report_builder.build_executive_report(tmp_path, ctx)

    report = (tmp_path / "executive_insight_report.md").read_text(encoding="utf-8")
    assert report.count("- **Total Revenue**: 20.35M — Total revenue") == 1


def test_engine_recovers_planted_patterns(built):
    _, _, emu = built
    a = analyze(emu["clean"])
    f = a.fields
    assert (f.metric, f.metric_agg, f.date, f.order, f.entity) == ("revenue", "sum", "order_date", "order_id", "customer_id")
    assert "customer_email" not in f.dims and "order_id" not in f.dims
    ts = a.timeseries
    assert ts["series"]["partial"].iloc[-1], "Oct-2025 ends on the 20th so it must be flagged partial"
    assert ts["seasonality"]["peak_month"] in (11, 12)
    assert a.segments[0]["table"].iloc[0]["value"] > 0
    cat = next(s for s in a.segments if s["dim"] == "category")
    assert str(cat["table"].index[0]) == "Electronics"
    assert cat["test"]["p_value"] < 0.001 and cat["test"]["effect"] in ("moderate", "large")
    assert a.timeseries["anomalies"] == [], "a normal Q4 peak must not be reported as an anomaly"


def test_totals_reconcile_with_ground_truth(built):
    run_dir, _, emu = built
    truth = float(emu["clean"]["revenue"].sum())
    summary = json.loads((run_dir / "analysis_summary.json").read_text())
    kpi = next(k for k in summary["kpis"] if k["key"] == "metric_total")
    assert kpi["value"] == pytest.approx(truth, rel=1e-9)
    rec = pd.read_csv(run_dir / "reconciliation_report.csv")
    assert not (rec["status"] == "FAIL").any(), rec
    assert (rec["status"] == "PASS").sum() >= 4


def test_excel_workbook_opens_and_has_core_tabs(built):
    from openpyxl import load_workbook
    run_dir, _, emu = built
    wb = load_workbook(run_dir / "analysis_workbook.xlsx")
    for tab in ["Cover", "Executive_Summary", "KPI_Summary", "Trend", "Insights", "Recommendations", "DQ_Scorecard", "Cleaning_Log", "Issues_Register",
                "Data_Dictionary", "Reconciliation", "Assumptions", "Clean_Data_Sample"]:
        assert tab in wb.sheetnames, tab
    assert wb.sheetnames[0] == "Cover"
    assert any(n.startswith("Seg_") for n in wb.sheetnames)
    assert len(wb["Trend"]._charts) >= 1
    header = [c.value for c in next(wb["Clean_Data_Sample"].iter_rows(min_row=4, max_row=4))]
    assert "customer_email" not in header, "PII must not appear in the workbook sample"
    # Workbook-authored formulas are limited to verified KPI, cohort and
    # reconciliation cells; user-provided values must remain literal text.
    formula_cells = [(ws.title, cell.coordinate, cell.value) for ws in wb.worksheets
                     for row in ws.iter_rows() for cell in row if cell.data_type == "f"]
    assert formula_cells
    assert any(sheet == "Reconciliation" and str(formula).startswith("=IF(ABS(")
               for sheet, _, formula in formula_cells)
    assert not any("HYPERLINK" in str(formula).upper() or "HTTP://" in str(formula).upper()
                   for _, _, formula in formula_cells)


def test_dashboard_is_self_contained_and_safe(built):
    run_dir, _, _ = built
    html = (run_dir / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=['\"]https?://", html), "dashboard must not load external resources"
    assert "R$ " not in html, "HTML dashboard values must use source-currency units without a currency glyph"
    assert "innerHTML" not in html
    assert "const neighbor=complete.reduce" in html, "partial-period markers must connect to the nearest complete period"
    assert "const lastC=complete[complete.length-1]" not in html, "leading partial months must not bridge across the full chart"
    assert "pts.slice(0,i).reverse().find(q=>!q.partial&&q.v!=null)" in html
    assert "const prev=pts[i-1]" not in html, "tooltip deltas must skip partial periods"
    assert "All-Time Total " in html and "Latest Complete Period " in html
    assert "Filters · KPIs &amp; Core Trends" in html
    assert "Full-Dataset Deep Dives (Unfiltered)" in html
    for section in ("Protect category value: Electronics contributes", "Unit economics: price and freight",
                    "Delivery delay and customer review impact", "Improve repeat purchasing: cohort retention"):
        assert section in html
    payload = re.search(r"<script type='application/json' id='dp-data'>(.*?)</script>", html, re.S).group(1)
    data = json.loads(payload)
    assert data["cube"]["rows"] and data["meta"]["metric"] == "Revenue"
    assert sum(r[len(data["cube"]["dims"]) + 1] for r in data["cube"]["rows"]) == pytest.approx(
        pd.read_csv(run_dir / "master_analytics.csv")["revenue"].sum(), rel=1e-6), "cube must hold the full total"


def test_enterprise_dashboard_payload_excel_and_html_contracts(built):
    import os
    from jsonschema import Draft202012Validator
    from openpyxl import load_workbook
    from agent.analyst_package.dashboard_payload import PAYLOAD_SCHEMA

    run_dir, _, _ = built
    payload = json.loads((run_dir / "dashboard_payload.json").read_text(encoding="utf-8"))
    assert set(payload) == {"metadata", "metrics_registry", "filters", "kpis", "charts", "records", "rollup"}
    Draft202012Validator(PAYLOAD_SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    assert payload["metadata"]["row_count_clean"] == len(pd.read_csv(run_dir / "master_analytics.csv"))
    assert payload["metadata"]["generated_at"].endswith("Z")
    assert payload["kpis"][0]["value"] == pytest.approx(float(pd.read_csv(run_dir / "master_analytics.csv")["revenue"].sum()))
    assert {"metric_trend", "channel_breakdown", "region_breakdown", "category_breakdown"} <= {
        chart["key"] for chart in payload["charts"]
    }
    record_cap = max(1, int(os.environ.get("DATAPILOT_DASHBOARD_MAX_RECORDS", "25000") or 25000))
    assert len(payload["records"]) <= record_cap
    assert all(isinstance(value, (str, int, float, bool, type(None))) for row in payload["records"] for value in row.values())

    workbook = load_workbook(run_dir / "excel_interactive_dashboard.xlsx", data_only=False)
    assert {"Executive_Dashboard", "KPI_Engine", "Clean_Data", "Data_Dictionary_Audit"} <= set(workbook.sheetnames)
    assert "tbl_CleanData" in workbook["Clean_Data"].tables
    assert workbook["Clean_Data"].max_row <= payload["metadata"]["row_count_clean"] + 1
    executive = workbook["Executive_Dashboard"]
    assert executive.sheet_view.showGridLines is False
    assert executive.protection.sheet
    assert executive["C4"].protection.locked is False
    assert executive["C5"].protection.locked is False
    assert executive["L4"].protection.locked is False
    assert workbook["KPI_Engine"]["G3"].value == "Reset All Filters"
    formulas = [str(cell.value).upper() for sheet in workbook.worksheets for row in sheet.iter_rows()
                for cell in row if cell.data_type == "f"]
    assert not any(token in formula for formula in formulas for token in ("INDIRECT(", "OFFSET(", "NA()"))
    assert all(token in " ".join(formulas) for token in ("SUMIFS(", "IFERROR("))
    cached = load_workbook(run_dir / "excel_interactive_dashboard.xlsx", data_only=True)
    assert not [(sheet.title, cell.coordinate, cell.value) for sheet in cached.worksheets for row in sheet.iter_rows()
                for cell in row if cell.data_type == "e"]

    html = (run_dir / "interactive_dashboard.html").read_text(encoding="utf-8")
    for marker in ("escapeHtml", "Reset All Filters", "cross", "downloadCsv", "exportPng", "drill-pager",
                   "Last refresh (UTC)", "KPI definitions", "Known caveats", "No data available for selected filters"):
        assert marker in html


def test_dashboard_keeps_missing_date_rows_in_all_time_totals(tmp_path):
    import openpyxl

    frame = make_clean(n=2000)
    frame.loc[frame.index[:3], "order_date"] = None
    analysis = analyze(frame)
    parsed_frame = detect_fields(frame)[1]
    assert analysis.fields.date == "order_date"

    context = PackageContext(
        run_dir=tmp_path,
        run_id="missing-date-check",
        generated_at="2026-11-14 00:00",
        input_files=["orders.csv"],
        analysis=analysis,
        frame=parsed_frame,
        safe_columns=list(parsed_frame.columns),
        source_row_count=len(parsed_frame),
    )
    cube = build_cube(context)
    dimension_count = len(cube["dims"])
    expected = float(pd.to_numeric(parsed_frame[analysis.fields.metric], errors="coerce").sum())
    dated_total = sum(row[1 + dimension_count] for row in cube["rows"])
    undated_total = sum(row[dimension_count] for row in cube["undated_rows"])
    assert cube["missing_date_rows"] == 3
    assert sum(row[2 + dimension_count] for row in cube["rows"]) == len(parsed_frame) - 3
    assert sum(row[dimension_count + 1] for row in cube["undated_rows"]) == 3
    assert dated_total + undated_total == pytest.approx(expected, rel=1e-6)
    assert cube["all_time_value"] == pytest.approx(expected, rel=1e-6)

    output = tmp_path / "interactive_dashboard.html"
    build_dashboard_html(output, context)
    html = output.read_text(encoding="utf-8")
    assert "3 rows excluded from time-series due to missing/invalid dates" in html
    assert "included in the all-time total" in html
    payload = re.search(r"<script type='application/json' id='dp-data'>(.*?)</script>", html, re.S).group(1)
    data = json.loads(payload)
    assert data["meta"]["all_time_value"] == pytest.approx(expected, rel=1e-6)
    assert data["cube"]["missing_date_rows"] == 3
    from agent.analyst_package.excel_dashboard import build_excel_dashboard

    excel_path = build_excel_dashboard(tmp_path / "excel_interactive_dashboard.xlsx", context)
    workbook = openpyxl.load_workbook(excel_path, data_only=True)
    assert workbook["Dashboard"]["B10"].value == pytest.approx(expected, rel=1e-6)
    executive_values = [cell.value for row in workbook["Executive_Dashboard"].iter_rows(min_col=2, max_col=2)
                        for cell in row if isinstance(cell.value, (int, float))]
    assert any(value == pytest.approx(expected, rel=1e-6) for value in executive_values)


def test_large_dashboard_exports_are_capped_and_kpi_cache_uses_full_frame(tmp_path):
    from openpyxl import load_workbook
    from agent.analyst_package.excel_dashboard import build_excel_dashboard
    from agent.analyst_package.workbook import build_workbook

    frame = make_clean(n=6_200)
    analysis = analyze(frame)
    parsed_frame = detect_fields(frame)[1]
    context = PackageContext(
        run_dir=tmp_path,
        run_id="large-sample-check",
        generated_at="2026-11-14T00:00:00Z",
        input_files=["orders.csv"],
        analysis=analysis,
        frame=parsed_frame,
        safe_columns=list(parsed_frame.columns),
        source_row_count=len(parsed_frame),
    )
    expected_total = float(pd.to_numeric(parsed_frame[analysis.fields.metric], errors="coerce").sum())

    dashboard_path = build_excel_dashboard(tmp_path / "large_dashboard.xlsx", context)
    dashboard = load_workbook(dashboard_path, data_only=True)
    assert dashboard["Clean_Data"].max_row == 6_201
    assert dashboard["KPI_Engine"]["B2"].value == pytest.approx(expected_total, rel=1e-9)
    assert dashboard["KPI_Engine"]["E2"].value == len(parsed_frame)
    formulas = load_workbook(dashboard_path, data_only=False)
    assert "tbl_CleanData[revenue]" in formulas["KPI_Engine"]["B2"].value
    assert "Data!" not in formulas["KPI_Engine"]["B2"].value

    workbook_path = build_workbook(tmp_path / "large_analysis.xlsx", context)
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    assert workbook["Clean_Data_Sample"].max_row <= 5_004


def test_truncated_excel_preview_discloses_rows_and_keeps_full_default_metrics(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from agent.analyst_package import excel_dashboard
    from agent.analyst_package.excel_dashboard import build_excel_dashboard

    monkeypatch.setattr(excel_dashboard, "MAX_EXCEL_DATA_ROWS", 10)
    frame = make_clean(n=200)
    analysis = analyze(frame)
    parsed_frame = detect_fields(frame)[1]
    context = PackageContext(
        run_dir=tmp_path,
        run_id="truncated-preview-check",
        generated_at="2026-11-14T00:00:00Z",
        input_files=["events.csv"],
        analysis=analysis,
        frame=parsed_frame,
        safe_columns=list(parsed_frame.columns),
        source_row_count=len(parsed_frame),
    )
    expected_total = float(pd.to_numeric(parsed_frame[analysis.fields.metric], errors="coerce").sum())

    dashboard_path = build_excel_dashboard(tmp_path / "truncated_dashboard.xlsx", context)
    cached = load_workbook(dashboard_path, data_only=True)
    formulas = load_workbook(dashboard_path, data_only=False)

    assert cached["Clean_Data"].max_row == 11
    assert f"first 10 of {len(parsed_frame):,}" in cached["Executive_Dashboard"]["B2"].value
    assert cached["KPI_Engine"]["B2"].value == pytest.approx(expected_total, rel=1e-9)
    assert cached["KPI_Engine"]["E2"].value == len(parsed_frame)
    assert formulas["KPI_Engine"]["B2"].value.startswith("=IF(OR(")


def test_internal_agent_columns_are_not_used_in_executive_findings():
    from types import SimpleNamespace
    import duckdb
    from agent.multi_pipeline import analyze_joined_business_metrics

    public = {"executive_headline": "Revenue is stable", "actionable_recommendation": "Review category mix"}
    decisions = report_builder._executive_decisions(SimpleNamespace(strategic_insights=[public]))
    assert decisions[0]["decision"] == "Review category mix"

    connection = duckdb.connect(database=":memory:")
    connection.execute("""
        CREATE TABLE internal_dimension AS
        SELECT 'merchandise' AS _agent_revenue_class, 'Books' AS category, 10.0 AS revenue
        UNION ALL SELECT 'service', 'Home', 20.0
    """)
    result = analyze_joined_business_metrics(connection, "internal_dimension", [
        {"name": "_agent_revenue_class", "type": "VARCHAR"},
        {"name": "category", "type": "VARCHAR"},
        {"name": "revenue", "type": "DOUBLE"},
    ])
    connection.close()
    assert {item["label"] for item in result["chart_data"]["category"]} == {"Books", "Home"}
    assert not any("_agent_" in finding for finding in result["findings"])


def test_dashboard_escapes_hostile_values(tmp_path):
    emu = emulate_run(tmp_path)
    df = emu["clean"]
    df.loc[df.index[:200], "region"] = "</script><img src=x onerror=alert(1)>"
    df.loc[df.index[200:400], "category"] = "=HYPERLINK(\"http://evil\",\"x\")"
    df.to_csv(tmp_path / "master_analytics.csv", index=False)
    st = build_analyst_package(tmp_path, run_id="evil", quality=emu["quality"], profiles=emu["profiles"], fact_table="orders")
    assert st["status"] in ("ok", "completed", "partial")
    html = (tmp_path / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert "</script><img" not in html and "<img src=x" not in html
    from openpyxl import load_workbook
    wb = load_workbook(tmp_path / "analysis_workbook.xlsx")
    formulas = [str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.data_type == "f"]
    assert formulas
    assert not any("HYPERLINK" in formula.upper() or "HTTP://EVIL" in formula.upper() for formula in formulas)


def test_quality_scorecard_improves_and_is_bounded(built):
    run_dir, _, _ = built
    sc = pd.read_csv(run_dir / "data_quality_scorecard.csv")
    assert len(sc) == 1
    r = sc.iloc[0]
    assert 0 <= r.dq_score_before <= 100 and 0 <= r.dq_score_after <= 100
    assert r.dq_score_after > r.dq_score_before
    assert r.completeness_after_native <= r.completeness_after + 1e-9, "imputed cells must not count as native data"


def test_cleaning_log_and_issues_register_cover_every_step(built):
    run_dir, _, _ = built
    log = pd.read_csv(run_dir / "cleaning_log.csv")
    rules = " | ".join(log["rule"].astype(str))
    for needle in ("duplicate", "near-empty", "blank", "Parse text to TIMESTAMP", "Fill NULL with median", "sign error", "Retention"):
        assert needle.lower() in rules.lower(), needle
    iss = pd.read_csv(run_dir / "data_issues_register.csv")
    assert {"issue_id", "severity", "owner", "recommended_follow_up", "status"} <= set(iss.columns)
    assert iss["issue_id"].is_unique
    assert iss["severity"].isin(["High", "Medium", "Low"]).all()


def test_recommendations_are_data_driven_not_boilerplate(built):
    run_dir, status, _ = built
    recs = pd.read_csv(run_dir / "recommendations.csv")
    assert recs["priority"].tolist() == list(range(1, len(recs) + 1))
    assert recs["impact"].isin(["High", "Medium", "Low"]).all() and recs["effort"].isin(["High", "Medium", "Low"]).all()
    text = " ".join(recs["title"] + recs["action"] + recs["rationale"]).lower()
    assert "sao paulo" not in text and "são paulo" not in text and "olist" not in text
    lines = impact_effort_lines(status["recommendations"])
    assert any(l.startswith("### ") for l in lines) and any(l.startswith("- ") for l in lines)


def test_pii_columns_never_reach_shareable_outputs(built):
    run_dir, _, _ = built
    html = (run_dir / "interactive_dashboard.html").read_text(encoding="utf-8")
    assert "@example.com" not in html
    sql = (run_dir / "analysis_queries.sql").read_text()
    assert "customer_email" not in sql


def test_missing_input_is_reported_not_raised(tmp_path):
    st = build_analyst_package(tmp_path, run_id="x")
    assert st["status"] == "skipped"


def test_full_builder_generates_dashboard_deliverables_for_superstore_utf8(tmp_path):
    rows = 60
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    superstore = pd.DataFrame({
        "Row ID": np.arange(1, rows + 1),
        "Order ID": [f"CA-{i // 2:05d}" for i in range(rows)],
        "Order Date": dates,
        "Ship Date": dates + pd.to_timedelta(3, unit="D"),
        "Ship Mode": np.resize(["Standard Class", "Second Class", "First Class"], rows),
        "Customer ID": [f"CU-{i % 12:04d}" for i in range(rows)],
        "Segment": np.resize(["Consumer", "Corporate", "Home Office"], rows),
        "Country": "United States",
        "City": np.resize(["Seattle", "San Francisco", "Los Angeles"], rows),
        "State": np.resize(["Washington", "California", "California"], rows),
        "Postal Code": np.resize([98101, 94103, 90001], rows),
        "Region": np.resize(["West", "West", "Central"], rows),
        "Product ID": [f"FUR-{i % 8:04d}" for i in range(rows)],
        "Category": np.resize(["Furniture", "Office Supplies", "Technology"], rows),
        "Sub-Category": np.resize(["Chairs", "Binders", "Phones"], rows),
        "Product Name": np.resize(["Desk — “Executive” model”", "Paper", "Phone"], rows),
        "Sales": np.linspace(20.0, 500.0, rows),
        "Quantity": np.resize([1, 2, 3], rows),
        "Discount": np.resize([0.0, 0.1, 0.2], rows),
        "Profit": np.linspace(-5.0, 80.0, rows),
    })
    superstore.to_csv(tmp_path / "master_analytics.csv", index=False, encoding="utf-8")

    status = build_analyst_package(
        tmp_path,
        run_id="superstore-utf8-test",
        input_files=["superstore.csv"],
        fact_table="orders",
    )

    expected = (
        "excel_interactive_dashboard.xlsx",
        "interactive_dashboard.html",
        "analysis_workbook.xlsx",
        "executive_presentation.pptx",
        "dashboard_payload.json",
    )
    assert status["status"] == "completed", status
    assert not status["failed"], status["failed"]
    for filename in expected:
        assert filename in status["files"], filename
        assert (tmp_path / filename).is_file() and (tmp_path / filename).stat().st_size > 0, filename


def test_no_date_no_metric_dataset_still_builds(tmp_path):
    df = pd.DataFrame({"city": np.random.default_rng(1).choice(["A", "B", "C"], 500), "flag": np.random.default_rng(2).choice(["y", "n"], 500)})
    df.to_csv(tmp_path / "master_analytics.csv", index=False)
    st = build_analyst_package(tmp_path, run_id="bare")
    assert st["status"] in ("ok", "completed", "partial") and (tmp_path / "analysis_workbook.xlsx").exists(), st
    assert (tmp_path / "interactive_dashboard.html").exists()
    assert (tmp_path / "category_pareto.png").is_file()
    assert any(tmp_path.glob("chart_segment_*.png"))


def test_olist_style_text_not_hardcoded():
    import agent.analyst_package.engine as eng
    import inspect
    assert "paulo" not in inspect.getsource(eng).lower()


def test_excel_interactive_dashboard_is_dropdown_driven_and_ties_out(built):
    import openpyxl
    run_dir, _, emu = built
    truth = float(emu["clean"]["revenue"].sum())
    wb = openpyxl.load_workbook(run_dir / "excel_interactive_dashboard.xlsx")          # formulas
    assert wb.sheetnames[0] == "Dashboard" and {"Data", "Lists"} <= set(wb.sheetnames)
    ws = wb["Dashboard"]
    assert ws.data_validations.dataValidation, "period/segment drop-downs are missing"
    assert str(ws["B10"].value).startswith("=SUMIFS"), "headline KPI must be a live formula"
    assert {"startNo", "endNo", "crit1", "crit4", "d_val", "d_d3", "d_d4"} <= set(wb.defined_names)
    cached = openpyxl.load_workbook(run_dir / "excel_interactive_dashboard.xlsx", data_only=True)["Dashboard"]
    assert cached["B10"].value == pytest.approx(truth, rel=1e-9), "cached default view must equal the dataset total"
    data = pd.DataFrame(list(wb["Data"].values)[1:], columns=[c.value for c in wb["Data"][1]])
    assert data.iloc[:, 4].sum() == pytest.approx(truth, rel=1e-9)


def test_excel_dashboard_includes_ecommerce_sheets_and_domain_charts(built):
    from openpyxl import load_workbook

    run_dir, _, _ = built
    wb = load_workbook(run_dir / "excel_interactive_dashboard.xlsx")
    assert {"Categories", "Freight", "Delivery SLA", "Cohort retention"} <= set(wb.sheetnames)
    assert len(wb["Dashboard"]._charts) >= 3
    assert len(wb["Cohort retention"].conditional_formatting) > 0


def test_executive_report_and_notebook(built):
    run_dir, _, _ = built
    md = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    for h in ("## 1. Executive Summary", "## 4. What we found", "## 7. Recommendations", "## 8. How much to trust these numbers"):
        assert h in md
    assert "Olist" not in md and "nan" not in md.lower().split()
    assert (run_dir / "executive_insight_report.pdf").read_bytes()[:5] == b"%PDF-"
    nb = json.loads((run_dir / "analysis_notebook.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and any(c["cell_type"] == "code" for c in nb["cells"])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]).replace("display(", "print("), "cell", "exec")


def test_advanced_metrics_sql_and_executable_notebook(built):
    import duckdb

    run_dir, _, _ = built
    metrics = pd.read_csv(run_dir / "advanced_metrics.csv")
    assert {"descriptive", "pareto"} <= set(metrics["analysis_type"].dropna())
    assert {"median", "iqr", "contribution_share"} <= set(metrics["statistic"].dropna())
    sql = (run_dir / "analysis_queries.sql").read_text(encoding="utf-8")
    assert "Incomplete / Cutoff Period" in sql
    assert "mom_growth" in sql and "robust_z" in sql and "cumulative_share" in sql
    absolute_csv = str((run_dir / "master_analytics.csv").resolve()).replace("'", "''")
    sql = sql.replace("read_csv_auto('master_analytics.csv'", f"read_csv_auto('{absolute_csv}'")
    con = duckdb.connect()
    try:
        con.execute(sql)
    finally:
        con.close()


def test_notebook_is_executable_and_each_code_cell_is_explained(built):
    import nbformat

    run_dir, _, _ = built
    notebook = nbformat.read(run_dir / "analysis_notebook.ipynb", as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            assert index > 0 and notebook.cells[index - 1].cell_type == "markdown"
            assert "Why this step" in notebook.cells[index - 1].source
    namespace = {"display": lambda value: value, "__name__": "__main__"}
    # The notebook contract says the cleaned CSV sits beside the notebook, just
    # as it does in the generated deliverables folder. Execute in that context.
    import os
    previous_cwd = Path.cwd()
    try:
        os.chdir(run_dir)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source, "analysis_notebook.ipynb", "exec"), namespace)
    finally:
        os.chdir(previous_cwd)


def test_excel_formulas_use_only_compatible_functions(built):
    """Verify both Excel workbooks use only universally compatible classic functions.

    Modern dynamic array functions (FILTER, XLOOKUP, UNIQUE, LET, SORT, SEQUENCE,
    SINGLE, XMATCH, TOROW, TOCOL, VSTACK, HSTACK, CHOOSEROWS, CHOOSECOLS,
    EXPAND, WRAPROWS, WRAPCOLS, TAKE, DROP) cause #NAME? errors in Google Sheets
    and older Excel versions. This test ensures only classic functions are used:
    SUMIFS, COUNTIFS, AVERAGEIFS, IFERROR, INDEX, MATCH, VLOOKUP, HLOOKUP,
    IF, AND, OR, NOT, ISNUMBER, ISTEXT, ISBLANK, TEXT, DATE, YEAR, MONTH, DAY,
    EOMONTH, TODAY, NOW, MAX, MIN, AVERAGE, SUM, COUNT, COUNTA, ROUND, etc.
    """
    from openpyxl import load_workbook

    run_dir, _, _ = built

    # Modern functions that cause #NAME? in Google Sheets / older Excel
    MODERN_FUNCTIONS = frozenset({
        "FILTER", "XLOOKUP", "UNIQUE", "LET", "SORT", "SEQUENCE",
        "SINGLE", "XMATCH", "TOROW", "TOCOL", "VSTACK", "HSTACK",
        "CHOOSEROWS", "CHOOSECOLS", "EXPAND", "WRAPROWS", "WRAPCOLS",
        "TAKE", "DROP", "CHOOSEROWS", "CHOOSECOLS", "RANDARRAY",
        "RANDARRAY", "RANDARRAY", "ANCHORARRAY", "MAKEARRAY", "MAP",
        "REDUCE", "SCAN", "BYROW", "BYCOL", "LAMBDA", "ISOMITTED",
        "LET", "LAMBDA", "MAKEARRAY", "MAP", "REDUCE", "SCAN"
    })

    # Also check for partial matches like "XLOOKUP(" in formula strings
    MODERN_PATTERNS = [f"{fn}(" for fn in MODERN_FUNCTIONS]

    for workbook_name in ("analysis_workbook.xlsx", "excel_interactive_dashboard.xlsx"):
        wb_path = run_dir / workbook_name
        assert wb_path.exists(), f"{workbook_name} not found at {wb_path}"

        wb = load_workbook(wb_path)
        violations: list[tuple[str, str, str]] = []  # (sheet, cell, formula)

        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    if cell.value is not None and isinstance(cell.value, str) and cell.value.startswith("="):
                        formula = cell.value.upper()
                        for pattern in MODERN_PATTERNS:
                            if pattern in formula:
                                violations.append((ws.title, cell.coordinate, cell.value))
                                break

        assert not violations, (
            f"{workbook_name} contains modern Excel functions that cause #NAME? errors in Google Sheets/older Excel:\n"
            + "\n".join(f"  {sheet} {coord}: {formula}" for sheet, coord, formula in violations)
        )
