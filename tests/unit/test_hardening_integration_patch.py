"""Focused unit regressions for the final surgical integration & hardening patch."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pptx import Presentation

from agent.analyst_package.context import PackageContext
from agent.analyst_package.deck import build_deck
from agent.analyst_package.engine import Fields, analyze, distribution, feature_importance
from agent.analyst_package.qa_gate import QAAuditError, run_qa_audit
from agent.api import _extract_suggested_questions
from agent.governance import apply_governance_outputs, is_pii_column_name
from agent.llm import unverified_numeric_claims
from agent.multi_pipeline import derive_revenue_column
from src.analytics_guardrails import is_midnight_truncated_timestamp, sql_deadline_breach_expr
from src.cleaning import detect_iqr_outliers
from src.features import analyze_delivery_drivers


def test_midnight_truncated_sla_compares_at_calendar_date_granularity() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute("""
            CREATE TABLE orders AS SELECT * FROM (VALUES
                ('same_day_late_ts', TIMESTAMP '2018-05-10 18:30:00', TIMESTAMP '2018-05-10 00:00:00'),
                ('next_day_late',    TIMESTAMP '2018-05-11 08:00:00', TIMESTAMP '2018-05-10 00:00:00'),
                ('early_day',        TIMESTAMP '2018-05-09 23:00:00', TIMESTAMP '2018-05-10 00:00:00')
            ) AS t(order_id, delivered, estimated)
        """)
        assert is_midnight_truncated_timestamp(con, "orders", "estimated") is True
        expr = sql_deadline_breach_expr("delivered", "estimated", midnight_truncated=True)
        rows = dict(con.execute(f"SELECT order_id, {expr} FROM orders").fetchall())
        assert rows == {"same_day_late_ts": 0, "next_day_late": 1, "early_day": 0}
    finally:
        con.close()


def test_pptx_slides_9_10_read_csvs_embed_pngs_and_qa_fails_on_fallback_phrases(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_pptx"
    run_dir.mkdir()
    frame = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(40)],
        "customer_unique_id": [f"C{i % 25}" for i in range(40)],
        "order_purchase_timestamp": pd.date_range("2024-01-01", periods=40, freq="15D"),
        "category": ["bed_bath" if i % 2 else "watches" for i in range(40)],
        "gmv": [100.0 + i for i in range(40)],
    })
    analysis = analyze(frame, hints={"metric": "gmv"})
    ctx = PackageContext(
        run_dir=run_dir,
        run_id="test_slides_9_10",
        generated_at="2026-12-16T00:00:00Z",
        input_files=["orders.csv"],
        analysis=analysis,
        frame=frame,
        safe_columns=list(frame.columns),
        source_row_count=len(frame),
        audit={},
    )
    pd.DataFrame({
        "dimension": ["category", "category", "product"],
        "entity": ["Bed Bath", "Watches", "sku_001"],
        "gmv": [4200.0, 2900.0, 1800.0],
        "revenue_share_pct": [59.15, 40.85, 100.0],
        "cumulative_revenue_share_pct": [59.15, 100.0, 100.0],
        "top_20_percent_flag": [True, False, True],
    }).to_csv(run_dir / "pareto_analysis.csv", index=False)
    pd.DataFrame({
        "product_id": [
            "bb50f2e236e5eea0100680137654686c",
            "6cdd53843498f92890544667809f1595",
            "d6160fb7873f184099d9bc95e30376af",
        ],
        "product_category_name_english": ["health_beauty", "health_beauty", "computers"],
        "total_revenue": [63885.0, 54730.2, 48899.34],
        "cumulative_pareto_pct": [0.48, 0.89, 1.25],
    }).to_csv(run_dir / "product_revenue.csv", index=False)
    pd.DataFrame({
        "cohort_month": ["2024-01", "2024-02"],
        "month_0": [1.0, 1.0],
        "month_1": [0.032, 0.041],
    }).to_csv(run_dir / "cohort_retention.csv", index=False)

    for png in (
        "category_pareto.png", "product_pareto.png", "cohort_retention.png",
        "chart_correlation.png", "chart_data_quality.png", "chart_distribution.png",
        "chart_trend.png", "chart_segment_category.png",
    ):
        Image.new("RGB", (64, 48), color="navy").save(run_dir / png)

    pptx_path = run_dir / "executive_presentation.pptx"
    build_deck(pptx_path, ctx)
    prs = Presentation(str(pptx_path))
    slide_texts = [
        "\n".join(
            (sh.text_frame.text if getattr(sh, "has_text_frame", False) else "")
            + ("\n".join(" | ".join(c.text for c in r.cells) for r in sh.table.rows) if getattr(sh, "has_table", False) else "")
            for sh in sl.shapes
        )
        for sl in prs.slides
    ]
    all_text = "\n".join(slide_texts)
    assert any("Product Pareto" in t for t in slide_texts)
    pareto_slide = next(t for t in slide_texts if "Product Pareto" in t)
    assert "health_beauty · Top SKU #1" in pareto_slide
    assert "health_beauty · Top SKU #2" in pareto_slide
    assert "computers · Top SKU #3" in pareto_slide
    # Headline/bullet stays human-readable without raw hex hashes; full product_id lives in the reference table
    top_products_line = next(line for line in pareto_slide.splitlines() if line.startswith("Top products:"))
    assert "bb50f2e236e5eea0100680137654686c" not in top_products_line
    assert "bb50f2e236e5eea0100680137654686c" in pareto_slide
    assert "6cdd53843498f92890544667809f1595" in pareto_slide
    assert "d6160fb7873f184099d9bc95e30376af" in pareto_slide
    assert any("Cohort retention" in t for t in slide_texts)
    assert "No verified" not in all_text
    assert "was unavailable" not in all_text
    assert "not detected" not in all_text

    # Now inject a broken slide phrase while backing CSV/PNG exist and ensure QA fails & raises QAAuditError
    bad_prs = Presentation()
    s = bad_prs.slides.add_slide(bad_prs.slide_layouts[6])
    s.shapes.add_textbox(0, 0, 1000000, 500000).text_frame.text = "No verified product-level revenue breakdown is available."
    bad_prs.save(str(pptx_path))

    for req_csv in (
        "category_revenue.csv", "category_performance.csv", "recommendations.csv",
        "insights.csv", "kpi_definitions.csv", "data_quality_scorecard.csv",
        "column_quality.csv", "cleaning_log.csv", "data_issues_register.csv",
        "data_dictionary.csv", "reconciliation_report.csv", "advanced_metrics.csv",
    ):
        pd.DataFrame({"value": [1]}).to_csv(run_dir / req_csv, index=False)
    (run_dir / "dashboard_payload.json").write_text(json.dumps({"charts": [{"title": "Trend"}]}), encoding="utf-8")

    with pytest.raises(QAAuditError):
        run_qa_audit(run_dir, frame, ctx)
    qa_doc = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert qa_doc["overall"] == "FAIL"
    assert qa_doc["checks"]["visuals_tables"]["status"] == "FAIL"


def test_weak_model_suppression_r2_below_0_15_and_roc_auc_below_0_60() -> None:
    rng = np.random.default_rng(123)
    n = 200
    df = pd.DataFrame({
        "item_count": rng.integers(1, 5, n),
        "category": rng.choice(["A", "B", "C"], n),
        "gmv": rng.normal(100.0, 25.0, n),
    })
    res = feature_importance(df, Fields(metric="gmv"), target_col="gmv")
    assert res["suppressed"] is True
    assert res["available"] is False
    assert res["model_quality_tag"] == "low_explanatory_power"

    driver_df = pd.DataFrame({
        "sla_breach": rng.integers(0, 2, n),
        "freight_value": rng.uniform(5.0, 40.0, n),
        "gmv": rng.uniform(20.0, 200.0, n),
        "customer_state": rng.choice(["SP", "RJ", "MG"], n),
    })
    dres = analyze_delivery_drivers(driver_df)
    if (dres.get("validation_auc") or 0) < 0.60:
        assert dres["model_suppressed"] is True
        assert dres["model_quality_tag"] == "low_explanatory_power"


def test_skewed_monetary_outliers_use_upper_tail_only_zero_lower_flags() -> None:
    con = duckdb.connect(":memory:")
    try:
        vals = [5.85, 6.50, 9.90, 12.00] + [45.0 + (i % 50) * 3.0 for i in range(250)] + [3999.0, 6500.0]
        df = pd.DataFrame({"__agent_source_row__": range(len(vals)), "price": vals})
        con.register("df_view", df)
        con.execute("CREATE TABLE items AS SELECT * FROM df_view")
        cols = [{"name": "price", "type": "DOUBLE"}]
        out_path = Path(__file__).parent / "_tmp_outliers.csv"
        try:
            summary = detect_iqr_outliers(con, {"items": "items"}, {"items": {"columns": cols}}, out_path)
            flagged = pd.read_csv(out_path)
            assert not (flagged["value"] <= 6.50).any(), "Valid low-priced items must not be flagged"
            assert int(summary["flagged_rows"]) < 15
            assert len(flagged) < 15
        finally:
            out_path.unlink(missing_ok=True)
    finally:
        con.close()

    dist = distribution(pd.DataFrame({"price": vals}), Fields(metric="price", measures=["price"]))
    assert dist["iqr_outliers_low"] == 0


def test_standalone_currency_profiler_proposes_price_and_mrr_without_quantity() -> None:
    con = duckdb.connect(":memory:")
    try:
        df = pd.DataFrame({
            "__agent_source_row__": range(50),
            "order_id": [f"ORD-{i:03d}" for i in range(50)],
            "price": [19.9 + i * 2.5 for i in range(50)],
            "freight_value": [5.0 + (i % 4) for i in range(50)],
        })
        con.register("oi_view", df)
        con.execute("CREATE TABLE olist_order_items_dataset AS SELECT * FROM oi_view")
        cols = [{"name": "order_id", "type": "VARCHAR"}, {"name": "price", "type": "DOUBLE"}, {"name": "freight_value", "type": "DOUBLE"}]
        expr, mname, meta = derive_revenue_column(con, cols, table="olist_order_items_dataset", return_metadata=True)
        assert meta["status"] == "proposed"
        assert mname == "price"
        assert meta["standalone"] is True
        assert meta["exact_expression"] == "SUM(price)"
    finally:
        con.close()


def test_prompt_chip_sanitization_and_strict_registry_sql_lock(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_chip"
    run_dir.mkdir()
    pd.DataFrame([
        {"category": "Customers", "title": "Repeat customer rate is 3.09%7", "finding": "Low repeat."},
    ]).to_csv(run_dir / "insights.csv", index=False)
    prompts = _extract_suggested_questions(
        run_dir,
        {"metrics_registry": {"canonical_revenue": {"label": "Net Merchandise Revenue"}, "repeat_customer_rate": {"display": "3.04%"}}},
    )
    assert any("3.04%" in p for p in prompts)
    assert not any("3.09%7" in p for p in prompts)

    locked_facts = {
        "_strict_registry_sql_lock": True,
        "currency": {"code": "BRL", "symbol": "R$"},
        "evidence": [
            {"id": "E1", "label": "Stored analysis summary KPIs", "facts": {"sample_repeat": 3.09, "total_bogus": 99441}},
            {"id": "E2", "label": "Live DuckDB analytical query result", "facts": {"rows": [{"eligible_orders": 98207, "late_rate_pct": 6.77}]}},
        ],
    }
    assert unverified_numeric_claims("There were 98,207 eligible orders with 6.77% late rate.", locked_facts) == []
    assert "99,441" in unverified_numeric_claims("There were 99,441 orders.", locked_facts)


def test_join_key_allowlist_preserves_keys_and_masks_contact_pii(tmp_path: Path) -> None:
    for col in ("customer_id", "customer_unique_id", "order_id", "seller_id", "product_id"):
        assert is_pii_column_name(col) is False
    assert is_pii_column_name("customer_email") is True

    run_dir = tmp_path / "run_pii"
    run_dir.mkdir()
    pd.DataFrame({
        "customer_id": ["c1", "c2"],
        "customer_unique_id": ["cu1", "cu2"],
        "order_id": ["o1", "o2"],
        "seller_id": ["s1", "s2"],
        "product_id": ["p1", "p2"],
        "email": ["a@b.com", "c@d.com"],
        "revenue": [10.0, 20.0],
    }).to_csv(run_dir / "eligible_analytics_dataset.csv", index=False)
    apply_governance_outputs(run_dir, run_id="run_pii", input_files=[], master_csv="eligible_analytics_dataset.csv")
    out = pd.read_csv(run_dir / "eligible_analytics_dataset.csv")
    assert out["customer_id"].tolist() == ["c1", "c2"]
    assert out["customer_unique_id"].tolist() == ["cu1", "cu2"]
    assert out["order_id"].tolist() == ["o1", "o2"]
    assert "a@b.com" not in out["email"].tolist()
