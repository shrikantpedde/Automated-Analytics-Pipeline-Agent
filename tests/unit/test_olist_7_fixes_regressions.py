from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest
from pptx import Presentation
from pptx.util import Inches
from pypdf import PdfReader

from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_html import build_dashboard_html
from agent.analyst_package.dashboard_payload import create_dashboard_payload
from agent.analyst_package.deck import _write_speaker_notes
from agent.analyst_package.docs import make_charts
from agent.analyst_package.engine import analyze
from agent.analyst_package.metrics_registry import build_metrics_registry
from agent.analyst_package.quality import audit_issues
from agent.multi_pipeline import format_kpi_line, make_charts_pdf, run_pipeline
from agent.semantic_profile import is_non_cogs_charge_column, is_true_cost_column
from agent.verification import ExclusionImpact, MetricEvidence, verify_metric


def _write_clean_order_csv(path: Path, total_rows: int, canceled_rows: int) -> None:
    statuses = ["canceled"] * canceled_rows + ["delivered"] * (total_rows - canceled_rows)
    dates = pd.date_range("2025-01-01", periods=total_rows, freq="D").strftime("%Y-%m-%d").tolist()
    df = pd.DataFrame({
        "order_id": [f"ORD-{idx:04d}" for idx in range(total_rows)],
        "customer_id": [f"CUST-{idx % 25:03d}" for idx in range(total_rows)],
        "order_status": statuses,
        "order_date": dates,
        "category": ["Hardware", "Services", "Accessories"] * (total_rows // 3) + ["Hardware"] * (total_rows % 3),
        "revenue": [100.0 + (idx % 5) * 10.0 for idx in range(total_rows)],
        "freight_value": [12.5 for _ in range(total_rows)],
    })
    df.to_csv(path, index=False)


# ---- Fix 1: Split-brain Quality status threshold (<= 5% INFO/PASS vs > 5% WARN/REVIEW) ----
def test_quarantine_threshold_pass_within_five_percent_and_warn_above(tmp_path: Path) -> None:
    in_pass = tmp_path / "in_pass"
    out_pass = tmp_path / "out_pass"
    in_pass.mkdir()
    _write_clean_order_csv(in_pass / "orders.csv", total_rows=50, canceled_rows=1)  # 2.0% <= 5.0%

    res_pass = run_pipeline(in_pass, out_pass, use_ai=False, max_quarantine_rate=0.05)
    run_pass = Path(res_pass["output_dir"])
    qr_pass = json.loads((run_pass / "quality_report.json").read_text(encoding="utf-8"))
    mf_pass = json.loads((run_pass / "manifest.json").read_text(encoding="utf-8"))
    exec_pass = (run_pass / "execution.log").read_text(encoding="utf-8")
    qpdf_pass = "\n".join(page.extract_text() or "" for page in PdfReader(str(run_pass / "quality_report.pdf")).pages)

    assert qr_pass["gate_status"] == "PASS"
    assert qr_pass["quality_check_status"] == "PASS"
    assert mf_pass["gate_status"] == "PASS"
    assert "Analysis status: PASS" in exec_pass
    assert "Data-quality checks: PASS" in exec_pass
    assert "data-quality gate status: PASS" in qpdf_pass
    assert mf_pass["business_rule_quarantine"]["rows_quarantined"] == 1
    assert mf_pass["business_rule_quarantine"]["tables"]["orders"]["rows"] == 1

    in_warn = tmp_path / "in_warn"
    out_warn = tmp_path / "out_warn"
    in_warn.mkdir()
    _write_clean_order_csv(in_warn / "orders.csv", total_rows=50, canceled_rows=5)  # 10.0% > 5.0%

    res_warn = run_pipeline(in_warn, out_warn, use_ai=False, max_quarantine_rate=0.05)
    run_warn = Path(res_warn["output_dir"])
    qr_warn = json.loads((run_warn / "quality_report.json").read_text(encoding="utf-8"))
    exec_warn = (run_warn / "execution.log").read_text(encoding="utf-8")
    assert qr_warn["gate_status"] == "REVIEW"
    assert qr_warn["quality_check_status"] == "WARN"
    assert "Analysis status: REVIEW" in exec_warn


# ---- Fix 2: Eliminate fake Profit Margin from freight/shipping/tax/fee/discount ----
def test_non_cogs_charges_never_compute_fake_profit_margin(tmp_path: Path) -> None:
    for col in ("freight_value", "shipping_cost", "delivery_fee", "tax_amount", "platform_fee", "discount_amount", "cost_center"):
        assert is_non_cogs_charge_column(col) is True
        assert is_true_cost_column(col) is False
    for col in ("cogs", "unit_cost", "product_cost"):
        assert is_true_cost_column(col) is True

    df_no_cogs = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(20)],
        "customer_id": [f"C{i % 5}" for i in range(20)],
        "order_date": pd.date_range("2025-01-01", periods=20, freq="D"),
        "region": ["North", "South"] * 10,
        "revenue": [80.0 + i * 2.0 for i in range(20)],
        "freight_value": [16.6 * ((80.0 + i * 2.0) / 99.0) for i in range(20)],
        "shipping_cost": [5.0 + i * 0.1 for i in range(20)],
        "tax_amount": [8.0 + i * 0.2 for i in range(20)],
        "platform_fee": [3.0 + i * 0.05 for i in range(20)],
        "discount": [2.0 + i * 0.05 for i in range(20)],
    })
    analysis_no_cogs = analyze(df_no_cogs, hints={"metric": "revenue"})
    assert analysis_no_cogs.fields.cost is None
    keys_no_cogs = {item["key"]: item for item in analysis_no_cogs.kpis}
    assert "margin" not in keys_no_cogs
    assert "freight_to_revenue" in keys_no_cogs
    expected_freight_ratio = float(df_no_cogs["freight_value"].sum() / df_no_cogs["revenue"].sum())
    assert keys_no_cogs["freight_to_revenue"]["value"] == pytest.approx(expected_freight_ratio, rel=1e-4)

    ctx_no_cogs = PackageContext(
        run_dir=tmp_path,
        run_id="no-cogs",
        generated_at="2026-12-10T00:00:00Z",
        input_files=["orders.csv"],
        analysis=analysis_no_cogs,
        frame=df_no_cogs,
        safe_columns=list(df_no_cogs.columns),
        source_row_count=len(df_no_cogs),
        audit={},
    )
    reg_no_cogs = build_metrics_registry(ctx_no_cogs)
    assert reg_no_cogs["profit_margin"] is None
    assert reg_no_cogs["freight_to_revenue_ratio"]["pct"] == pytest.approx(expected_freight_ratio * 100.0, rel=1e-3)

    df_with_cogs = df_no_cogs.copy()
    df_with_cogs["cogs"] = df_with_cogs["revenue"] * 0.60
    analysis_with_cogs = analyze(df_with_cogs, hints={"metric": "revenue"})
    assert analysis_with_cogs.fields.cost == "cogs"
    keys_with_cogs = {item["key"]: item for item in analysis_with_cogs.kpis}
    assert "margin" in keys_with_cogs
    assert keys_with_cogs["margin"]["value"] == pytest.approx(0.40, rel=1e-4)


# ---- Fix 3: KPI formatting & label drift ----
def test_kpi_formatting_percentages_and_shipping_label() -> None:
    retention_line = format_kpi_line("olist_month_1_cohort_retention", 0.052)
    assert "5.2%" in retention_line
    assert "0.05" not in retention_line

    freight_line = format_kpi_line("olist_freight_to_price_ratio", 0.1661)
    assert "16.6%" in freight_line

    ship_line = format_kpi_line(
        "shipping_fees_manual_adjustments",
        2241126.29,
        "R$",
        kpi_labels={"shipping_fees_manual_adjustments": "Shipping / Freight Revenue"},
    )
    assert ship_line == "Shipping / Freight Revenue: R$ 2,241,126.29"


# ---- Fix 4: Uncapped metrics in visualizations.pdf & clean chart rendering ----
def test_uncapped_charts_and_clean_pareto_and_correlation_rendering(tmp_path: Path) -> None:
    con = duckdb.connect(":memory:")
    try:
        rows = []
        for idx in range(18):
            month = f"2024-{idx % 12 + 1:02d}" if idx < 12 else f"2025-{idx - 11:02d}"
            rows.append((f"SKU_{idx:03d}", month, 1000.0 + idx * 100.0, 200.0))
        df_pdf = pd.DataFrame(rows, columns=["product_name", "order_month", "gmv", "gmv_analysis"])
        con.register("fact_tbl", df_pdf)
        out_pdf = tmp_path / "visualizations.pdf"
        profiles = {
            "fact_tbl": {
                "rows": len(df_pdf),
                "columns": [
                    {"name": "product_name", "type": "VARCHAR"},
                    {"name": "order_month", "type": "VARCHAR"},
                    {"name": "gmv", "type": "DOUBLE"},
                    {"name": "gmv_analysis", "type": "DOUBLE"},
                ],
            }
        }
        make_charts_pdf(
            con,
            out_pdf,
            profiles,
            {"fact_tbl": "fact_tbl"},
            "fact_tbl",
            business_analysis={"selected_fields": {"date": "order_month", "metric": "gmv", "category": "product_name"}, "chart_data": {}},
        )
        assert out_pdf.is_file() and out_pdf.stat().st_size > 1000
    finally:
        con.close()

    # docs.make_charts with long MD5-like product hashes & 6 numeric cols for correlation chart
    rng = np.random.default_rng(7)
    n_rows = 40
    hashes = [f"{i:032x}" for i in range(1, 21)]
    df_docs = pd.DataFrame({
        "order_id": [f"ORD-{i}" for i in range(n_rows)],
        "order_date": pd.date_range("2024-01-01", periods=n_rows, freq="W"),
        "category": [f"cat_{i % 5}" for i in range(n_rows)],
        "revenue": np.linspace(100.0, 500.0, n_rows),
        "freight_value": rng.uniform(10.0, 40.0, n_rows),
        "payment_value": np.linspace(110.0, 540.0, n_rows),
        "delivery_days": rng.uniform(2.0, 15.0, n_rows),
        "review_score": rng.uniform(1.0, 5.0, n_rows),
        "item_count": rng.integers(1, 5, n_rows).astype(float),
    })
    pd.DataFrame({
        "product_id": hashes,
        "product_category_name_english": ["bed_bath_table" if i % 2 == 0 else "health_beauty" for i in range(20)],
        "total_revenue": [float((20 - i) * 1000) for i in range(20)],
        "cumulative_pareto_pct": [min(100.0, (i + 1) * 5.0) for i in range(20)],
    }).to_csv(tmp_path / "product_revenue.csv", index=False, encoding="utf-8-sig")

    ctx_docs = PackageContext(
        run_dir=tmp_path,
        run_id="chart-test",
        generated_at="2026-12-10T00:00:00Z",
        input_files=["docs.csv"],
        analysis=analyze(df_docs, hints={"metric": "revenue"}),
        frame=df_docs,
        safe_columns=list(df_docs.columns),
        source_row_count=len(df_docs),
        audit={},
    )
    rendered = make_charts(ctx_docs, tmp_path)
    names = {path.name for path in rendered}
    assert {"product_pareto.png", "chart_correlation.png", "chart_trend.png"}.issubset(names)


# ---- Fix 5: Slide 1 speaker notes exclude ISO dates & timestamps ----
def test_speaker_notes_strip_iso_dates_and_timestamps(tmp_path: Path) -> None:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(8.0), Inches(1.0))
    title_box.text_frame.text = "Executive Headline"
    body_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(8.0), Inches(2.0))
    body_box.text_frame.text = (
        "98,207 eligible orders · 94,990 unique customers · Run run_20261210_161635_1952dcc63cac · "
        "2016-09-04 to 2018-10-17 · prepared 2026-12-10T09:40:39Z · 14:22:05 · 2018-10"
    )
    ctx = SimpleNamespace(audit_lines=lambda: [])
    _write_speaker_notes(prs, ctx)
    notes_text = slide.notes_slide.notes_text_frame.text
    quote_line = next(line for line in notes_text.splitlines() if line.startswith("Numbers to quote:"))
    assert "98,207" in quote_line
    assert "94,990" in quote_line
    for bad in ("-10", "-09", "09", "40", "39", "14", "22", "05", "20261210", "161635", "1952"):
        assert bad not in quote_line


# ---- Fix 6: Quantified metric impact in DQ-011 / audit_issues ----
def test_exclusion_impact_populates_quantified_display_impact() -> None:
    evidence = MetricEvidence(
        metric_name="gmv",
        value=13494400.74,
        exclusions={
            "cancelled_or_unavailable_orders": ExclusionImpact(
                rows=1234,
                metric_impact=-97242.96,
                reason="Excluded by explicit order-status eligibility rule",
                display_impact="BRL -97,242.96",
            )
        },
    )
    verification = verify_metric(evidence).to_dict()
    soft_caveats = [item for item in verification.get("findings", []) if item.get("kind") == "soft_caveat"]
    df_issues = audit_issues({"metric_name": verification["metric_name"], "soft_caveats": soft_caveats}, table="olist_orders_dataset")
    assert len(df_issues) == 1
    desc = str(df_issues.loc[0, "description"])
    assert "BRL -97,242.96" in desc
    assert "Metric impact was not quantified" not in desc


# ---- Fix 7: HTML governance caveats collapsed in <details> & payload cached ----
def test_html_caveats_collapsed_and_dashboard_payload_cached(tmp_path: Path) -> None:
    df = pd.DataFrame({
        "order_id": [f"ORD-{i}" for i in range(15)],
        "order_date": pd.date_range("2025-01-01", periods=15, freq="D"),
        "region": ["North", "South", "East"] * 5,
        "revenue": np.linspace(50.0, 190.0, 15),
    })
    ctx = PackageContext(
        run_dir=tmp_path,
        run_id="html-test",
        generated_at="2026-12-10T00:00:00Z",
        input_files=["sales.csv"],
        analysis=analyze(df, hints={"metric": "revenue"}),
        frame=df,
        safe_columns=list(df.columns),
        source_row_count=len(df),
        audit={"soft_caveats": [{"message": f"Caveat number {i}"} for i in range(1, 10)]},
        assumptions=[f"Assumption {i}" for i in range(1, 12)],
    )
    payload_first = create_dashboard_payload(ctx)
    assert ctx.dashboard_payload is payload_first

    html_path = tmp_path / "interactive_dashboard.html"
    build_dashboard_html(html_path, ctx)
    html_text = html_path.read_text(encoding="utf-8")
    assert "<details class='caveats-accordion'>" in html_text
    assert "<details class='caveats-accordion' open" not in html_text
