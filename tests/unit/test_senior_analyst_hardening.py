from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from agent import api
from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_payload import create_dashboard_payload
from agent.analyst_package.docs import reconcile
from agent.analyst_package.engine import (
    Analysis,
    Fields,
    analyze,
    basket_pairs,
    build_insights,
    build_recommendations,
    compute_product_revenue,
    correlations,
    whale_core_split,
)
from agent.analyst_package.qa_gate import run_qa_audit
from agent.analyst_package.quality import ISSUE_REGISTER_COLUMNS, issues_register
from agent.analyst_package.workbook import _reference_sheets, _sample, _senior_analysis_sheets, _top_products
from agent.analyst_package.quality import cleaning_log
from agent.chat_context import MAX_CONTEXT_CHARS, build_compact_dataset_context
from agent.currency import dashboard_currency
from agent.insights import _build_deterministic_insights


def _base_frame(rows: int = 80) -> pd.DataFrame:
    return pd.DataFrame({
        "account_id": [f"A-{i % 20:03d}" for i in range(rows)],
        "event_date": pd.date_range("2024-01-01", periods=rows, freq="D"),
        "revenue": np.linspace(10.0, 25.0, rows),
        "region": ["north", "south", "east", "west"] * (rows // 4) + ["north"] * (rows % 4),
    })


def _context(tmp_path: Path, frame: pd.DataFrame, *, audit: dict | None = None) -> PackageContext:
    analysis = analyze(frame, hints={"metric": "revenue"})
    return PackageContext(
        run_dir=tmp_path, run_id="hardening-test", generated_at="2026-11-26T00:00:00Z",
        input_files=["fixture.csv"], analysis=analysis, frame=frame,
        safe_columns=list(frame.columns), source_row_count=len(frame), audit=audit or {},
    )


def test_reconciliation_bridge_passes_and_qa_audit_records_failures(tmp_path: Path):
    frame = _base_frame()
    totals = {
        "all_eligible_revenue": 970.0,
        "net_merchandise_revenue": 920.0,
        "shipping_fees_manual_adjustments": 20.0,
        "unmatched_returns_value": 30.0,
        "returns_netted": True,
        "gross_sales_value": 1_000.0,
        "matched_returns_value": 100.0,
        "net_revenue_value": 900.0,
        "net_after_all_credits_value": 870.0,
    }
    ctx = _context(tmp_path, frame, audit={"dataset_reconciliation": {"metric_totals": totals}})
    checks = reconcile(ctx, len(frame))
    bridge = next(row for row in checks if "unmatched credits" in row["check"])
    assert bridge["status"] == "PASS"
    assert bridge["difference"] == 0.00

    ctx.reconciliation = [{**bridge, "status": "FAIL", "difference": 0.01}]
    (tmp_path / "analysis_summary.json").write_text(json.dumps({"kpis": [
        {"key": "total_freight", "name": "Total Freight Value", "value": 67.0,
         "definition": "Total shipping and logistics fees.", "source_columns": "freight_value"},
    ]}), encoding="utf-8")
    audit = run_qa_audit(tmp_path, frame, ctx)
    assert audit["checks"]["reconciliation"]["status"] == "FAIL"
    assert not any("total_freight" in detail for detail in audit["checks"]["reconciliation"]["details"])
    report = json.loads((tmp_path / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert "Reconciliation check failed" in " ".join(report["checks"]["reconciliation"]["details"])


def test_empty_optional_recommendation_and_issue_outputs_keep_valid_schemas(tmp_path: Path):
    from PIL import Image

    from agent.analyst_package.qa_gate import _check_visuals_tables

    empty_issues = issues_register({}, {})
    assert empty_issues.empty
    assert tuple(empty_issues.columns) == ISSUE_REGISTER_COLUMNS

    for chart in (
        "category_pareto.png", "product_pareto.png", "chart_correlation.png",
        "chart_data_quality.png", "chart_distribution.png", "chart_trend.png",
        "chart_segment_revenue.png",
    ):
        Image.new("RGB", (2, 2), color="white").save(tmp_path / chart)

    required_csvs = (
        "category_revenue.csv", "category_performance.csv", "recommendations.csv",
        "insights.csv", "kpi_definitions.csv", "data_quality_scorecard.csv",
        "column_quality.csv", "cleaning_log.csv", "data_issues_register.csv",
        "data_dictionary.csv", "reconciliation_report.csv", "advanced_metrics.csv",
    )
    empty_optional_schemas = {
        "recommendations.csv": [
            "priority", "id", "title", "action", "rationale", "impact", "effort", "owner", "kpi_to_track", "evidence",
        ],
        "insights.csv": ["id", "category", "title", "finding", "so_what", "evidence", "confidence"],
    }
    for name in required_csvs:
        if name == "data_issues_register.csv":
            empty_issues.to_csv(tmp_path / name, index=False)
        elif name in empty_optional_schemas:
            pd.DataFrame(columns=empty_optional_schemas[name]).to_csv(tmp_path / name, index=False)
        else:
            pd.DataFrame({"value": [1]}).to_csv(tmp_path / name, index=False)

    assert _check_visuals_tables(tmp_path) == []

    pd.DataFrame(columns=["issue_id", "severity"]).to_csv(
        tmp_path / "data_issues_register.csv", index=False,
    )
    issues = _check_visuals_tables(tmp_path)
    assert "Empty CSV table: data_issues_register.csv" in issues


def test_workbook_assumptions_carry_canonical_metric_and_bridge(tmp_path: Path):
    frame = _base_frame(12)
    totals = {
        "primary_revenue_label": "Net Merchandise Revenue", "primary_revenue_value": 92.5,
        "gross_sales_value": 120.0, "matched_returns_value": 10.0,
        "unmatched_returns_value": 17.5, "shipping_fees_manual_adjustments": 4.0,
    }
    ctx = _context(tmp_path, frame, audit={
        "currency": {"code": "GBP", "symbol": "£"},
        "dataset_reconciliation": {"metric_totals": totals},
    })
    book = Workbook()
    book.remove(book.active)
    _reference_sheets(book, ctx)
    assumption_text = " ".join(str(cell.value) for row in book["Assumptions"].iter_rows() for cell in row if cell.value)

    assert "Canonical primary metric: Net Merchandise Revenue = GBP 92.50" in assumption_text
    assert "Gross Merchandise Sales: GBP 120.00" in assumption_text
    assert "Unmatched Merchandise Credits: GBP 17.50" in assumption_text
    assert "Non-Merchandise Fees / Adjustments (separate): GBP 4.00" in assumption_text


def test_pascal_case_id_lookup_reaches_top_products_category_csv_and_ask_rows(tmp_path: Path):
    frame = pd.DataFrame({
        "ProductID": ["P-1", "P-1", "P-2", "P-2", "P-3"],
        "ProductName": ["Cedar Desk", "Cedar Desk", "Linen Lamp", "Linen Lamp", "Wool Throw"],
        "OrderID": ["O-1", "O-2", "O-1", "O-3", "O-4"],
        "Quantity": [1, 2, 1, 1, 3],
        "Revenue": [80.0, 160.0, 45.0, 45.0, 75.0],
        "Region": ["north", "south", "north", "east", "west"],
    })
    products = compute_product_revenue(frame, SimpleNamespace(metric="Revenue", order="OrderID"))
    assert products.iloc[0]["Description"] == "Cedar Desk"
    assert products.attrs["entity_label_lookups"]["ProductID"]["P-1"] == "Cedar Desk"

    book = Workbook()
    book.remove(book.active)
    assert _top_products(book, SimpleNamespace(product_revenue=products)) == "Top_Products"
    top_sheet_values = [cell.value for row in book["Top_Products"].iter_rows() for cell in row]
    assert "Cedar Desk" in top_sheet_values

    analysis = analyze(frame, hints={"metric": "Revenue"})
    ctx = PackageContext(
        run_dir=tmp_path, run_id="lookup-test", generated_at="2026-11-26T00:00:00Z",
        input_files=["products.csv"], analysis=analysis, frame=frame,
        safe_columns=list(frame.columns), product_revenue=products,
    )
    ctx.entity_label_lookups = products.attrs["entity_label_lookups"]
    from agent.analyst_package import _write_category_tables

    _write_category_tables(tmp_path, ctx)
    category = pd.read_csv(tmp_path / "category_revenue.csv")
    assert "Cedar Desk" in set(category["Description"].astype(str))

    lookup_path = tmp_path / "entity_label_lookups.json"
    lookup_path.write_text(json.dumps(ctx.entity_label_lookups), encoding="utf-8")
    enriched = api._enrich_entity_labels(tmp_path, {"rows": [{"ProductID": "P-1", "Revenue": 240.0}]})
    assert enriched["rows"][0]["ProductID_label"] == "Cedar Desk"


@pytest.mark.parametrize(("code", "symbol"), [("GBP", "£"), ("EUR", "€"), ("USD", "$")])
def test_currency_is_propagated_to_dashboard_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, symbol: str):
    monkeypatch.setenv("DATAPILOT_CURRENCY", code)
    assert dashboard_currency()["code"] == code
    assert dashboard_currency()["symbol"] == symbol
    ctx = _context(tmp_path, _base_frame())
    payload = create_dashboard_payload(ctx)
    assert payload["metadata"]["currency_code"] == code
    assert payload["metadata"]["currency_symbol"] == symbol
    run_id = "run_20261126_120000"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "dashboard_payload.json").write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "analysis_summary.json").write_text(json.dumps({"kpis": []}), encoding="utf-8")
    (run_dir / "relational_analysis.json").write_text(
        json.dumps({"currency": {"code": code, "symbol": symbol}}), encoding="utf-8"
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    dashboard_data = api.get_dashboard_data(run_id=run_id)
    dashboard_model = json.loads(api.get_dashboard_model(run_id).body)
    assert (dashboard_data["currency_code"], dashboard_data["currency_symbol"]) == (code, symbol)
    assert (dashboard_model["currency_code"], dashboard_model["currency_symbol"]) == (code, symbol)


def test_dashboard_payload_keeps_full_data_rollup_beyond_bounded_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    frame = _base_frame(400)
    monkeypatch.setenv("DATAPILOT_DASHBOARD_MAX_RECORDS", "50")
    monkeypatch.setenv("DATAPILOT_CURRENCY", "GBP")
    payload = create_dashboard_payload(_context(tmp_path, frame))

    assert payload["metadata"]["currency_code"] == "GBP"
    assert payload["metadata"]["currency_symbol"] == "£"
    assert payload["metadata"]["row_count_clean"] == len(frame)
    assert payload["metadata"]["cleaned_column_count"] == len(frame.columns)
    assert len(payload["records"]) == 50
    rollup = payload["rollup"]
    rolled_metric = sum(row[-3] for row in rollup["rows"]) + sum(row[-3] for row in rollup["undated_rows"])
    assert rollup["all_time_rows"] == len(frame)
    assert rolled_metric == pytest.approx(float(frame["revenue"].sum()), abs=0.01)
    assert rollup["all_time_value"] == pytest.approx(float(frame["revenue"].sum()), abs=0.01)


def test_filtered_dashboard_summary_and_volume_share_one_cube_slice():
    source = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "dashboard")
    engine = (source / "engine.ts").read_text(encoding="utf-8")
    component = (source / "ExecutiveDashboard.tsx").read_text(encoding="utf-8")
    app = (source.parent / "App.tsx").read_text(encoding="utf-8")
    assert "aggregateCube(m, f)" in engine
    assert "const a = aggregateCube(m, f);" in engine
    assert 'derived.cards.find((c) => c.key === "volume")?.value' in component
    assert "buildKpis(model, filters, targets, money, currencySymbol)" in component
    assert "bottomLine(model, filters, money, currencySymbol)" in component
    assert "const jobPollTimerRef = useRef<number | null>(null);" in app
    assert "const delay = jobPollDelayRef.current;" in app
    assert "jobPollDelayRef.current = 3000;" in app
    assert "}, delay);" in app
    assert "if (jobPollTimerRef.current !== null) window.clearTimeout(jobPollTimerRef.current);" in app
    assert 'const coreReady = job.status === "core_ready" || job.phase === "core_ready";' in app
    assert 'job.status === "completed" && exportsPending' in app
    assert "if (!job.result)" in app
    assert "jobPollTimersRef.current" not in app
    assert 'run.files.some((file) => file.name === "dashboard_payload.json")' in app
    assert 'status === "pending" || status === "running" || status === "building"' in app
    assert "Generating interactive dashboard, visual charts, and office deliverables in background..." in app
    assert 'job.phase === "exports_failed" || job.exports_status === "failed"' in app
    assert 'const completedExportState = exportState === "ready"' in app
    assert "exportsArePending(run.exports_status)" in app
    assert 'run.exports_status || "complete"' in app
    assert '"$"' not in (source / "types.ts").read_text(encoding="utf-8")
    assert "const rows = selected.length ? allRows.filter((row) => selected.includes(row.idx)) : allRows" in engine
    assert "n = ${fmtInt(total)} of ${fmtInt(gov.row_count_clean)} cleaned rows" in component
    assert "Download filtered CSV (n = ${fmtInt(total)} of ${fmtInt(gov.row_count_clean)} cleaned rows" in component
    assert '"Correlation matrix"' in app and 'alt="Pearson correlation matrix"' in app
    assert '"Sum of" : agg === "mean" ? "Average of"' in engine


def test_ingestion_metadata_paths_are_sanitized_and_retail_rules_are_scoped():
    from agent.multi_pipeline import _business_rule_plan, _sanitize_ingestion_paths

    cleaned = _sanitize_ingestion_paths({
        "source_path": r"D:\fixtures\source.csv",
        "nested": {"local_path": "/fixtures/source.xlsx"},
    })
    assert cleaned == {"source_path": "source.csv", "nested": {"local_path": "source.xlsx"}}

    columns = [
        {"name": "InvoiceNumber", "type": "VARCHAR"},
        {"name": "UnitPrice", "type": "DOUBLE"},
        {"name": "Amount", "type": "DOUBLE"},
    ]
    retail = _business_rule_plan(columns, domain="retail")
    finance = _business_rule_plan(columns, domain="banking")
    assert any("cancellation prefix" in rule["rule"] for rule in retail)
    assert any("greater than zero" in rule["rule"] for rule in retail)
    assert not any("cancellation prefix" in rule["rule"] or "greater than zero" in rule["rule"] for rule in finance)


def test_canonical_revenue_qa_gate_fails_on_structured_artifact_mismatch(tmp_path: Path):
    from agent.analyst_package.qa_gate import _check_canonical_revenue_consistency

    run_dir = tmp_path / "run_20261128_000001"
    run_dir.mkdir()
    (run_dir / "metric_reconciliation_signoff.csv").write_text(
        "primary_revenue_label,primary_revenue_value\nNet Merchandise Revenue,120.00\n", encoding="utf-8"
    )
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "primary_revenue": {"label": "Net Merchandise Revenue", "value": 119.99}
    }), encoding="utf-8")
    ctx = SimpleNamespace(audit={"dataset_reconciliation": {"metric_totals": {
        "primary_revenue_label": "Net Merchandise Revenue", "primary_revenue_value": 120.0,
    }}})

    issues = _check_canonical_revenue_consistency(run_dir, ctx)

    assert any("analysis_summary.json" in issue and "expected Net Merchandise Revenue=120.00" in issue for issue in issues)


def test_insights_are_complete_and_at_risk_proof_and_upside_are_honest(monkeypatch: pytest.MonkeyPatch):
    frame = _base_frame(100)
    frame.loc[:39, "account_id"] = None
    analysis = analyze(frame, hints={"metric": "revenue"})
    findings = [str(item["finding"]).strip() for item in analysis.insights]
    assert findings
    assert all(len(finding) >= 35 for finding in findings)
    assert all(not __import__("re").search(r"\([^()]*\d+(?:\.\d+)?%\)\.?$", finding) for finding in findings)
    missing = next(finding for finding in findings if "Column account_id has" in finding)
    assert "rows); analyses that require this field use" in missing

    facts = {
        "cohort_rfm": {"rfm": {"segments": [
            {"segment": "At Risk", "customer_count": 120, "revenue_share_pct": 18.0,
             "monetary_total": 50_000.0, "average_recency_days": 100, "average_frequency_orders": 2.0},
            {"segment": "Loyal", "customer_count": 80},
        ]}},
        "strategic_impact_scenarios": [{"scenario_id": "at_risk_recovery_1pct", "base_amount": 50_000.0, "estimated_amount": 500.0}],
        "semantic_profile": {"metrics": [{"unit": "currency:GBP"}]},
    }
    risk = _build_deterministic_insights(facts, {})[0]
    assert "At-risk revenue exposure" in risk["financial_impact"]
    assert "Illustrative 1% reactivation upside" in risk["financial_impact"]
    assert "£ 50,000.00" in risk["financial_impact"] and "£ 500.00" in risk["financial_impact"]
    assert "loss exposure" not in risk["financial_impact"].casefold()
    assert "RFM quantile segmentation across 200 identified accounts." == risk["statistical_proof"]


def test_correlation_proof_reports_deterministic_sample_size():
    n = 200_025
    frame = pd.DataFrame({"measure_a": np.arange(n, dtype=float), "measure_b": np.arange(n, dtype=float) * 3 + 2})
    fields = Fields(metric="measure_a", measures=["measure_a", "measure_b"])
    corr = correlations(frame, fields)
    assert corr["sampled"] is True
    assert corr["source_rows"] == n
    assert corr["sample_rows"] == 200_000
    analysis = Analysis(
        fields=fields, n_rows=n, n_cols=2, sampled=False, kpis=[], timeseries={}, segments=[], cross=None,
        dist={}, corr=corr, customers={}, missing=pd.DataFrame(columns=["column", "missing", "missing_pct"]),
        insights=[], recommendations=[], notes=[], totals={},
    )
    correlation_findings = [item["finding"] for item in build_insights(analysis) if item["category"] == "Correlation"]
    assert correlation_findings
    assert "deterministic 200,000-row sample" in correlation_findings[0]
    assert "paired observations" in correlation_findings[0]


def test_seasonal_recommendation_includes_observed_peak_month_yoy_and_t12m_growth():
    dates = pd.date_range("2021-01-31", periods=36, freq="ME")
    revenue = [
        (50.0 + 10.0 * (date.year - 2021)) if date.month == 12 else 10.0 + (date.year - 2021)
        for date in dates
    ]
    analysis = analyze(pd.DataFrame({"event_date": dates, "revenue": revenue}), hints={"metric": "revenue", "date": "event_date"})

    recommendation = next(item for item in build_recommendations(analysis) if "peak" in item["title"])

    assert "YoY" in recommendation["rationale"]
    assert "2023-12 vs 2022-12" in recommendation["rationale"]
    assert "trailing-12-month growth was" in recommendation["rationale"]


def _commerce_frame() -> tuple[pd.DataFrame, dict]:
    rows = []
    item_sets = [("SKU-A", "SKU-B")] * 30 + [("SKU-A",)] * 20 + [("SKU-B",)] * 20 + [("SKU-C",)] * 30
    labels = {"SKU-A": "Amber Tea", "SKU-B": "Birch Coffee", "SKU-C": "Cedar Cocoa"}
    for account in range(100):
        cohort = account % 3
        for offset in range(3 - cohort):
            period = pd.Timestamp("2024-01-05") + pd.DateOffset(months=cohort + offset)
            transaction = f"TX-{account:03d}-{offset:02d}"
            for item in item_sets[account]:
                rows.append({
                    "account_id": f"A-{account:03d}", "transaction_id": transaction, "event_date": period,
                    "item_id": item, "item_name": labels[item],
                    "revenue": 1_000.0 if account == 0 else 10.0 + (account % 4),
                })
    profile = {
        "domain": "retail", "primary_event_timestamp": "event_date", "entity_ids": ["account_id"],
        "columns": [{"name": "revenue", "role": "metric", "unit": "currency"}],
        "metrics": [{"column": "revenue", "aggregation": "sum"}],
    }
    return pd.DataFrame(rows), profile


def test_whale_cohort_basket_modules_and_workbook_tabs_are_routed():
    frame, profile = _commerce_frame()
    analysis = analyze(frame, hints={"metric": "revenue"}, semantic_profile=profile)
    assert {"Top 1%", "Top 5% (inclusive)", "Remaining 95%"} <= set(analysis.whale_vs_core["cohort"])
    assert not analysis.customers["cohort_retention"].empty
    assert not analysis.basket_analysis.empty
    pair = analysis.basket_analysis.iloc[0]
    assert "Amber Tea" in pair["item_a"] or "Amber Tea" in pair["item_b"]
    assert float(pair["lift"]) > 1.0
    book = Workbook()
    book.remove(book.active)
    ctx = SimpleNamespace(analysis=analysis)
    names = _senior_analysis_sheets(book, ctx)
    assert {"Whale_vs_Core_Split", "Cohort_Retention", "Basket_Analysis"} <= set(names)


def test_non_retail_target_analysis_and_saas_bridge_are_semantically_routed():
    n = 400
    score = np.linspace(0.01, 0.99, n)
    frame = pd.DataFrame({
        "patient_id": [f"P-{i:04d}" for i in range(n)],
        "department": ["A" if i < 100 else "B" if i < 200 else "C" if i < 300 else "D" for i in range(n)],
        "risk_score": score,
        "outcome": np.where(score > 0.75, "positive", "negative"),
        "revenue": 1.0 + score,
    })
    profile = {
        "domain": "healthcare", "entity_ids": ["patient_id"],
        "columns": [{"name": "outcome", "role": "target"}, {"name": "revenue", "role": "metric"}],
        "metrics": [{"column": "revenue", "aggregation": "sum"}],
    }
    analysis = analyze(frame, hints={"metric": "revenue"}, semantic_profile=profile)
    assert analysis.classification_target == "outcome"
    assert not analysis.classification_segments.empty
    assert not analysis.association_ranking.empty
    assert not analysis.risk_decile_lift.empty
    assert set(analysis.risk_decile_lift["decile"]) == set(range(1, 11))
    book = Workbook()
    book.remove(book.active)
    names = _senior_analysis_sheets(book, SimpleNamespace(analysis=analysis))
    assert {"Target_Event_Rates", "Cramers_V_Associations", "Risk_Decile_Lift"} <= set(names)

    saas = pd.DataFrame({
        "account_id": ["A", "B", "A", "B", "A", "C"],
        "event_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01", "2024-03-01"]),
        "mrr": [100.0, 50.0, 150.0, 50.0, 0.0, 60.0],
    })
    subscription = analyze(
        saas, hints={"metric": "mrr"}, semantic_profile={
            "domain": "SaaS / Subscription", "entity_ids": ["account_id"],
            "primary_event_timestamp": "event_date", "columns": [{"name": "mrr", "role": "metric", "unit": "currency"}],
            "metrics": [{"column": "mrr", "aggregation": "sum"}],
        },
    )
    assert not subscription.recurring_revenue_bridge.empty
    assert {"new_mrr", "expansion_mrr", "contraction_mrr", "churned_mrr", "logo_retention", "net_revenue_retention"} <= set(subscription.recurring_revenue_bridge.columns)


def test_product_measure_average_is_mean_and_non_merchandise_rows_are_excluded(tmp_path: Path):
    frame = pd.DataFrame({
        "ProductID": ["P1", "P1", "P2", "P2", "FEE"],
        "ProductName": ["Oak table", "Oak table", "Blue lamp", "Blue lamp", "Service fee"],
        "OrderID": ["O1", "O2", "O1", "O3", "O4"],
        "Quantity": [1, 2, 1, 1, 1],
        "Revenue": [10.0, 30.0, 20.0, 40.0, 7.0],
        "__agent_revenue_class": ["merchandise"] * 4 + ["non_merchandise_charge"],
    })
    products = compute_product_revenue(frame, SimpleNamespace(metric="Revenue", order="OrderID"))
    oak = products.loc[products["StockCode"] == "P1"].iloc[0]
    assert oak["Description"] == "Oak table"
    assert oak["Total Revenue"] == pytest.approx(40.0)
    assert oak["Measure Average"] == pytest.approx(20.0)
    assert oak["measure_average"] == pytest.approx(20.0)
    assert "FEE" not in set(products["StockCode"])
    assert products.attrs["total_skus"] == 2
    assert products.attrs["skus_for_80pct"] == 2
    from agent.analyst_package.docs import make_charts
    chart_context = _context(tmp_path, _base_frame(100))
    chart_context.product_revenue = products
    output_dir = tmp_path / "charts"
    output_dir.mkdir()
    chart_paths = make_charts(chart_context, output_dir)
    assert any(path.name == "product_pareto.png" for path in chart_paths)


def test_summary_kpi_and_reconciliation_workbook_cells_use_live_formulas(tmp_path: Path):
    from agent.analyst_package.workbook import _exec_summary, _kpis

    ctx = _context(tmp_path, _base_frame(100), audit={"dataset_reconciliation": {"metric_totals": {
        "primary_revenue_label": "Primary Revenue", "primary_revenue_value": 1234.5,
    }}})
    ctx.reconciliation = [{
        "check": "Metric tie-out", "expected": 1234.5, "actual": 1234.5,
        "difference": 0.0, "status": "PASS", "note": "Verified control totals",
    }]
    book = Workbook()
    book.remove(book.active)

    _exec_summary(book, ctx)
    _kpis(book, ctx)
    _reference_sheets(book, ctx)

    summary_formulas = [cell.value for row in book["Executive_Summary"].iter_rows() for cell in row
                        if cell.data_type == "f"]
    kpi_formulas = [cell.value for row in book["KPI_Summary"].iter_rows() for cell in row
                    if cell.data_type == "f"]
    reconciliation = book["Reconciliation"]
    reconciliation_formulas = [cell.value for row in reconciliation.iter_rows() for cell in row
                               if cell.data_type == "f"]
    assert any(formula.startswith("=SUM(") for formula in summary_formulas)
    assert any(formula.startswith("=SUM(") for formula in kpi_formulas)
    assert any(formula.startswith("=C") and "-B" in formula for formula in reconciliation_formulas)
    assert any(formula.startswith("=IF(ABS(") for formula in reconciliation_formulas)


def test_basket_support_floor_and_same_base_variant_filter():
    # Floor = max(30, 0.1% of baskets): a pair seen in a single basket is noise, a pair seen in 40 of 400 baskets is real.
    rows = []
    for index in range(400):
        items = ["Tea", "Mug"] if index < 40 else ["Tea"] if index < 50 else ["Mug"] if index < 60 else [f"Solo-{index}"]
        if index == 399:
            items = ["Rare", "Solo-399"]          # a one-off pair must be excluded
        for item in items:
            rows.append({"CustomerID": f"C{index}", "EventDate": pd.Timestamp("2024-01-01"),
                         "OrderID": f"O{index}", "SKU": item, "Revenue": 1.0})
    f = Fields(entity="CustomerID", date="EventDate", order="OrderID", metric="Revenue")
    supported = basket_pairs(pd.DataFrame(rows), f)
    assert len(supported) == 1
    assert supported.iloc[0]["support"] == pytest.approx(0.10)
    assert supported.iloc[0]["cooccurrence_count"] >= 30

    variant_rows = []
    for index in range(20):
        items = ["72751A", "72751B"] if index < 10 else [f"OTHER{index}"]
        for item in items:
            variant_rows.append({"CustomerID": f"C{index}", "EventDate": pd.Timestamp("2024-01-01"),
                                 "OrderID": f"O{index}", "SKU": item, "Revenue": 1.0})
    variants = basket_pairs(pd.DataFrame(variant_rows), f)
    assert variants.empty


def test_basket_pair_enumeration_is_bounded_by_vocabulary_and_basket_size(monkeypatch: pytest.MonkeyPatch):
    import agent.analyst_package.engine as engine

    monkeypatch.setattr(engine, "MAX_BASKET_VOCABULARY", 3, raising=False)
    monkeypatch.setattr(engine, "MAX_ITEMS_PER_BASKET", 2, raising=False)
    rows = [
        {"CustomerID": "C1", "EventDate": pd.Timestamp("2024-01-01"), "OrderID": "O1", "SKU": f"SKU{i:04d}"}
        for i in range(1000)
    ] + [
        {"CustomerID": "C2", "EventDate": pd.Timestamp("2024-01-01"), "OrderID": "O2", "SKU": f"SKU{i:04d}"}
        for i in range(1000)
    ]
    seen_sizes: list[int] = []
    original_combinations = engine.combinations

    def bounded_combinations(items, count):
        values = list(items)
        seen_sizes.append(len(values))
        assert len(values) <= 2
        return original_combinations(values, count)

    monkeypatch.setattr(engine, "combinations", bounded_combinations)
    frame = pd.DataFrame(rows)
    fields = Fields(entity="CustomerID", date="EventDate", order="OrderID", metric=None)
    basket_pairs(frame, fields)
    assert seen_sizes and max(seen_sizes) <= 2


def test_analysis_frame_respects_estimated_byte_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import agent.analyst_package as package

    source = tmp_path / "wide.csv"
    pd.DataFrame({f"measure_{index}": range(100) for index in range(10)}).to_csv(source, index=False)
    monkeypatch.setattr(package, "MAX_ANALYSIS_FRAME_BYTES", 8 * 100 * 3, raising=False)

    frame, sampled = package._load_frame(source)
    assert frame.shape[0] == 100
    assert frame.shape[1] == 3
    assert sampled is True
    assert frame.attrs["source_row_count"] == 100
    assert frame.attrs["columns_limited"] is True


def test_analysis_frame_estimates_text_timestamp_columns_as_strings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import agent.analyst_package as package

    source = tmp_path / "timestamp_columns.csv"
    pd.DataFrame({
        f"timestamp_text_{index}": [f"unparsed-timestamp-{row:08d}" for row in range(100)]
        for index in range(10)
    }).to_csv(source, index=False)
    monkeypatch.setattr(package, "MAX_ANALYSIS_FRAME_BYTES", 4 * 1024, raising=False)

    frame, sampled = package._load_frame(source)
    assert frame.shape[0] < 100
    assert frame.shape[1] == 1
    assert sampled is True


def test_run_id_suffix_is_unique_within_one_timestamp():
    from datetime import datetime

    from agent.multi_pipeline import _new_run_name

    timestamp = datetime(2026, 12, 9, 12, 30, 45)
    first = _new_run_name(timestamp)
    second = _new_run_name(timestamp)
    assert first != second
    assert first.startswith("run_20261209_123045_")


def test_api_resolves_collision_safe_run_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from datetime import datetime

    from agent.multi_pipeline import _new_run_name

    run_id = _new_run_name(datetime(2026, 12, 9, 12, 30, 45))
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    assert api._run_directory(run_id) == run_dir.resolve()


def test_completed_core_job_with_running_exports_blocks_new_run():
    assert api._job_blocks_new_run({"status": "completed", "exports_status": "running"})
    assert api._job_blocks_new_run({"status": "running", "exports_status": "pending"})
    assert not api._job_blocks_new_run({"status": "completed", "exports_status": "completed"})


def test_physical_rate_unit_names_are_not_percentages():
    from agent.chat_context import _column_unit_class

    for name in ("heart_rate", "flow_rate", "sampling_rate", "frame_rate", "pulse_rate"):
        assert _column_unit_class(name, "DOUBLE") == "number"
    for name in ("heart_rate_pct", "conversion_rate", "churn_rate", "retention_rate"):
        assert _column_unit_class(name, "DOUBLE") == "percent"


def test_full_rfm_cohorts_and_workbook_retention_formulas(tmp_path: Path):
    frame = _base_frame(100)
    ctx = _context(tmp_path, frame)
    cohort_rows = []
    for index, period in enumerate(pd.period_range("2020-01", periods=25, freq="M")):
        cohort_rows.append({
            "cohort_month": str(period), "cohort_size": 100,
            "active_customers": {"M0": 100, "M1": 21 if index else 40, "M2": None},
            "retention_pct": {"M0": 100.0, "M1": 21.0 if index else 40.0, "M2": None},
        })
    ctx.cohort_rfm = {"status": "ok", "retention": {
        "cohorts": cohort_rows,
        "left_censored_opening_cohort": "2020-01",
        "benchmarks": {
            "month_1": {"retention_pct": 21.8, "eligible_customers": 2400},
            "month_1_excluding_opening_cohort": {"retention_pct": 21.0, "eligible_customers": 2400},
        },
    }}
    book = Workbook()
    book.remove(book.active)
    created = _senior_analysis_sheets(book, ctx)
    assert "Cohort_Retention" in created
    sheet = book["Cohort_Retention"]
    cohort_values = [str(row[0].value) for row in sheet.iter_rows() if str(row[0].value).startswith(("2020-", "2021-", "2022-"))]
    assert cohort_values == [str(period) for period in pd.period_range("2020-01", periods=25, freq="M")]
    assert any(cell.data_type == "f" and "IFERROR" in str(cell.value)
               for row in sheet.iter_rows() for cell in row)
    text = " ".join(str(cell.value) for row in sheet.iter_rows() for cell in row if cell.value)
    assert "Left-censored" in text
    assert "Raw Month-1 retention" in text and "Opening-cohort-adjusted Month-1 retention" in text


def test_cleaning_log_rows_are_sequential_and_duplicates_are_exact_rows():
    log = cleaning_log({"fact": {
        "raw_rows": 100, "empty_rows_removed": 2, "sparse_rows_removed": 3,
        "duplicate_rows_removed": 10, "cleaned_rows": 80,
        "business_rule_quarantined": 5,
        "returns_netting": {"rows_removed": 2},
    }})
    transitions = log.loc[log["rows_before"].notna() & log["rows_after"].notna(), ["rule", "rows_before", "rows_after"]]
    duplicate = log.loc[log["rule"].str.contains("exact duplicate", case=False)].iloc[0]
    assert duplicate["rows_after"] == 85
    assert "no line-item sequence key" in duplicate["detail"]
    final_rows = log.loc[log["rule"].isin(["Quarantine and non-product removal", "Remove fully reversed rows"])]
    assert list(final_rows["rows_before"].astype(int)) == [85, 82]
    assert list(final_rows["rows_after"].astype(int)) == [82, 80]


def test_scorecard_carries_the_canonical_cleaned_analysis_column_count():
    from agent.analyst_package.quality import table_scorecard

    quality = {"fact": {"raw_rows": 10, "cleaned_rows": 10, "data_columns": ["a", "b"]}}
    profiles = {"fact": {"rows": 10, "columns": [
        {"name": "a", "type": "VARCHAR", "null_count": 0, "distinct_count": 3, "null_percent": 0},
        {"name": "b", "type": "DOUBLE", "null_count": 0, "distinct_count": 10, "null_percent": 0},
    ]}}
    scorecard = table_scorecard(quality, profiles, analysis_column_count=4)

    assert scorecard.iloc[0]["columns"] == 2
    assert scorecard.iloc[0]["analysis_column_count"] == 4


def test_clean_sample_is_deterministic_and_keeps_paired_product_description(tmp_path: Path):
    frame = pd.DataFrame({
        "ProductID": [f"P{i}" for i in range(1500)],
        "Description": [f"Product {i}" for i in range(1500)],
        "Customer ID": [f"C{i}" for i in range(1500)],
        "revenue": np.arange(1500, dtype=float),
    })
    ctx = _context(tmp_path, frame)
    ctx.safe_columns = ["ProductID", "Customer ID", "revenue"]
    first_book = Workbook(); first_book.remove(first_book.active)
    _sample(first_book, ctx)
    first_values = [[cell.value for cell in row] for row in first_book["Clean_Data_Sample"].iter_rows(min_row=4)]
    second_book = Workbook(); second_book.remove(second_book.active)
    _sample(second_book, ctx)
    second_values = [[cell.value for cell in row] for row in second_book["Clean_Data_Sample"].iter_rows(min_row=4)]
    assert first_values == second_values
    headers = first_values[0]
    assert "Description" in headers and "Customer ID" in headers
    sampled_ids = [row[headers.index("ProductID")] for row in first_values[1:]]
    assert set(sampled_ids) != {f"P{i}" for i in range(1000)}


def test_column_profile_marks_additivity_and_high_cardinality_identifier():
    from agent.multi_pipeline import column_profile

    connection = duckdb.connect()
    connection.execute("CREATE TABLE fact AS SELECT 'INV-' || CAST(i AS VARCHAR) AS Invoice, CAST(i AS DOUBLE) AS Price, 1 AS Quantity, CAST(i * 2 AS DOUBLE) AS Revenue FROM range(1200) t(i)")
    profiles = {
        name: column_profile(connection, "fact", {"name": name, "type": typ})
        for name, typ in (("Invoice", "VARCHAR"), ("Price", "DOUBLE"), ("Quantity", "INTEGER"), ("Revenue", "DOUBLE"))
    }
    assert profiles["Invoice"]["semantic_role"] == "identifier"
    assert profiles["Price"]["additive"] is False
    assert profiles["Quantity"]["additive"] is True
    assert profiles["Revenue"]["additive"] is True
    connection.close()


def test_rfm_retention_includes_all_cohorts_and_partial_status_has_reason(tmp_path: Path):
    from src.marts.rfm_analysis import RFMMart

    activity = pd.DataFrame([
        {"customer": f"C{month}", "date": pd.Timestamp(str(period))}
        for month, period in enumerate(pd.period_range("2020-01", periods=25, freq="M"))
    ] + [
        {"customer": f"C{month}", "date": pd.Timestamp(str(period + 1))}
        for month, period in enumerate(pd.period_range("2020-01", periods=24, freq="M"))
    ])
    retention = RFMMart._retention_payload(activity)
    assert len(retention["cohorts"]) == 25
    assert retention["left_censored_opening_cohort"] == "2020-01"
    assert "month_1_excluding_opening_cohort" in retention["benchmarks"]

    frame = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(120)] + [None],
        "event_date": pd.date_range("2024-01-01", periods=121, freq="D"),
        "revenue": np.linspace(1.0, 121.0, 121),
    })
    result = RFMMart(tmp_path).build_customer_cohort_payload(
        frame,
        semantic_profile={
            "domain": "retail", "primary_metric": "revenue", "primary_event_timestamp": "event_date",
            "entity_ids": ["customer_id"],
            "columns": [
                {"name": "customer_id", "role": "identifier"},
                {"name": "event_date", "role": "datetime"},
                {"name": "revenue", "role": "metric", "unit": "currency"},
            ],
            "metrics": [{"column": "revenue", "aggregation": "sum", "unit": "currency"}],
        },
        metric_verification={"reportable": True, "metric_name": "revenue", "unit": "currency"},
        metric_definition={"metric_name": "revenue", "result_unit": "currency", "exact_expression": "SUM(revenue)"},
    )
    assert result["status"] == "partial"
    assert result["reason"] and result["reason"].strip()


def test_deck_trend_chart_excludes_partial_period_and_has_notes(tmp_path: Path):
    from zipfile import ZipFile
    from pptx import Presentation
    from agent.analyst_package.deck import build_deck

    frame = _base_frame(100)
    ctx = _context(tmp_path, frame)
    periods = pd.Index(["2024-01", "2024-02", "2024-03", "2024-04"])
    ctx.analysis.timeseries = {
        "available": True, "series": pd.DataFrame({
            "value": [10.0, 12.0, 11.0, 15.0], "ma3": [10.0, 11.0, 11.0, 12.0],
            "partial": [False, False, False, True],
        }, index=periods),
        "first": pd.Timestamp("2024-01-01"), "last": pd.Timestamp("2024-04-04"),
        "grain_name": "Month", "n_complete": 3, "trend": None, "mom": 0.1,
        "yoy": None, "t12m_growth": None, "latest_period": "2024-03", "latest_value": 11.0,
        "seasonality": None, "anomalies": [],
    }
    path = build_deck(tmp_path / "deck.pptx", ctx)
    with ZipFile(path) as archive:
        chart_xml = archive.read("ppt/charts/chart1.xml").decode("utf-8")
    assert "2024-04" not in chart_xml
    presentation = Presentation(path)
    assert presentation.slides
    assert all(slide.notes_slide.notes_text_frame.text.strip() for slide in presentation.slides)


def test_chat_context_is_bounded_without_raw_rows_and_ollama_checks_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"account_id": [f"A-{i}" for i in range(250)], "amount": np.arange(250), "secret_description": ["raw-row-marker"] * 250}).to_csv(csv_path, index=False)
    context = build_compact_dataset_context(csv_path, summary={"kpis": [{"name": "Amount", "value": 31}]})
    encoded = json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    assert len(encoded) <= MAX_CONTEXT_CHARS
    assert context["sample_rows"] == 0
    assert "raw-row-marker" not in encoded

    import agent.llm_router as router
    from agent.config import Settings

    seen_contexts: list[str] = []

    async def accept_compacted(_question, context_json, _settings, *, model=None):
        seen_contexts.append(context_json)
        return "The evidence is available.", model or "test-model"

    monkeypatch.setattr(router, "_groq_answer", accept_compacted)
    large_context = json.dumps({
        "schema": [["amount", "DOUBLE", 0]],
        "sample_rows": [{"amount": "untrusted-raw-value-" + ("x" * 500)} for _ in range(30)],
        "summary": {"verified_total": 42},
    })
    routed = asyncio.run(router.route_dataset_chat(
        "Summarize the active dataset", large_context,
        Settings(groq_api_key="configured"), allow_ollama=False,
    ))
    assert routed["provider"] == "groq"
    assert len(seen_contexts[0]) <= MAX_CONTEXT_CHARS
    assert "untrusted-raw-value" not in seen_contexts[0]

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": []}

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            return FakeResponse()

        async def post(self, *_args, **_kwargs):
            pytest.fail("Ollama /api/chat must not be called when no model is installed")

    monkeypatch.setattr(router.httpx, "AsyncClient", FakeClient)
    with pytest.raises(router.OllamaUnavailable):
        asyncio.run(router._ollama_answer("How much?", "{}", SimpleNamespace(
            ollama_chat_model="missing-model", ollama_chat_base_url="http://localhost:11434",
        )))


def test_api_rejects_unverified_numeric_llm_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run_id = "run_20261126_000001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("CREATE TABLE fact AS SELECT 'A' AS account_id, 5.0 AS revenue")
        con.execute(f"COPY fact TO '{(run_dir / 'master_analytics.parquet').as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()
    (run_dir / "analysis_summary.json").write_text(json.dumps({"kpis": [{"name": "Revenue", "value": 5.0}]}), encoding="utf-8")
    (run_dir / "relational_analysis.json").write_text("{}", encoding="utf-8")
    (run_dir / "model_schema.json").write_text("{}", encoding="utf-8")
    (run_dir / "profile.json").write_text(json.dumps({"tables": {}}), encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: SimpleNamespace(groq_api_key="configured"))

    async def unverified(_question, _context, _settings):
        return {"answer": "Revenue is 999999 [E1].", "provider": "test-llm", "model": "test"}

    monkeypatch.setattr(api, "route_dataset_chat", unverified)
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()
    response = TestClient(api.app).post(
        "/api/chat", json={"run_id": run_id, "question": "What is revenue?"}
    )
    assert response.status_code == 502
    body = response.json()
    assert "999999" not in body["answer"]
    assert body["answer"] == ""
    assert body["error"]["code"] == "numeric_verification_failed"


def test_numeric_claim_verifier_allows_only_display_precision_rounding():
    from agent.llm import verify_numeric_claims

    facts = {"revenue_total": 100.0}
    assert verify_numeric_claims("Revenue was 100.00.", facts)
    assert not verify_numeric_claims("Revenue was 101.00.", facts)

    rounded_facts = {"revenue_total": 13_494_400.740012063}
    assert verify_numeric_claims("Revenue was $13.5M.", rounded_facts)
    assert not verify_numeric_claims(
        "Revenue was $50.0M.", {"revenue": 13_494_400.740012063, "cost": 50_000_000.0}
    )
    assert not verify_numeric_claims(
        "$50.0M", {"revenue": 13_494_400.740012063, "cost": 50_000_000.0}
    )


def test_gauntlet_discovered_unit_parquet_stock_and_ratio_contracts():
    from agent.analyst_package.engine import detect_fields
    from agent.analyst_package.quality import table_scorecard
    from agent.governance import _is_preserved_string_code
    from agent.semantic_plan import _deterministic_heuristic_plan
    from agent.semantic_profile import profile_dataset
    from agent.unit_semantics import canonical_unit_for_column, derive_kpi_owner

    # 1. Word-boundary lag guard: boolean flag ending in _flag must not match "lag" -> "duration"
    assert canonical_unit_for_column("readmitted_flag") != "duration"
    assert canonical_unit_for_column("delivery_lag_days") == "days"

    # 2. Domain owner mappings for Human Resources and Manufacturing
    assert derive_kpi_owner("Human Resources", "avg_salary", "Average Salary", "salary") == "People Operations"
    assert derive_kpi_owner("manufacturing", "avg_cycle_duration_seconds", "Average Cycle Duration Seconds", "cycle_duration_seconds") == "Production / Industrial Engineering"
    assert derive_kpi_owner("manufacturing", "total_defects", "Total Defects", "defect_count") == "Quality / Operations"

    # 3. Governance string-code guard must not stringify numeric monetary/stock measures containing "account"
    assert _is_preserved_string_code("account_balance") is False
    assert _is_preserved_string_code("account_id") is True
    assert _is_preserved_string_code("account_number") is True

    # 4. Longitudinal stock panel with low-cardinality balance (2 values) keeps mean aggregation
    panel_df = pd.DataFrame({
        "account_id": [f"A{i}" for _m in range(3) for i in range(1, 21)],
        "statement_date": [d for d in ("2025-01-31", "2025-02-28", "2025-03-31") for _ in range(20)],
        "segment": ["Wealth" if i <= 5 else "Retail" for _ in range(3) for i in range(1, 21)],
        "account_balance": [10000.0 if i <= 5 else 2000.0 for _ in range(3) for i in range(1, 21)],
    })
    sp = profile_dataset(panel_df, source_name="account_balances")
    assert sp.primary_metric == "account_balance"
    assert any(m.column == "account_balance" and m.aggregation == "mean" for m in sp.metrics)
    f, _ = detect_fields(panel_df, hints={"metric": "account_balance", "metric_agg": "sum"}, semantic_profile=sp.to_dict())
    assert f.metric == "account_balance"
    assert f.metric_agg == "mean"

    # 5. Semantic plan mixed-currency branch must not hit UnboundLocalError on recommended_aggregation / _is_long
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE t AS "
            "SELECT 'USD' AS currency, 100.0 AS amount, '2025-01-01'::DATE AS txn_date "
            "UNION ALL SELECT 'EUR' AS currency, 200.0 AS amount, '2025-01-02'::DATE AS txn_date"
        )
        plan = _deterministic_heuristic_plan(
            con, "t", "t",
            {"t": {"columns": [
                {"name": "currency", "type": "VARCHAR"},
                {"name": "amount", "type": "DOUBLE"},
                {"name": "txn_date", "type": "DATE"},
            ]}},
            {}, {}, raw_currency_warnings=[{"column": "currency", "detected_markers": ["USD", "EUR"]}],
        )
        assert plan["mixed_currency"] is True
    finally:
        con.close()

    # 6. Composite child table (order_id + payment_sequential) must not degrade uniqueness_after < uniqueness_before
    sc = table_scorecard(
        quality={"order_payments": {
            "raw_rows": 132, "cleaned_rows": 132, "duplicate_rows_removed": 0,
            "exact_duplicate_rows_detected": 0, "columns": [
                {"name": "order_id"}, {"name": "payment_sequential"}, {"name": "payment_value"},
            ],
        }},
        profiles={"order_payments": {
            "rows": 132,
            "columns": [
                {"name": "order_id", "distinct_count": 131, "null_count": 0},
                {"name": "payment_sequential", "distinct_count": 2, "null_count": 0},
                {"name": "payment_value", "distinct_count": 100, "null_count": 0},
            ],
        }},
    )
    assert float(sc.iloc[0]["dq_score_after"]) >= float(sc.iloc[0]["dq_score_before"])

