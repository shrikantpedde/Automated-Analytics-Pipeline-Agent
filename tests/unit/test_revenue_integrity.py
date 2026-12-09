"""Regression tests for the CFO-grade audit findings: no plug rows, merchandise-only credit netting, footed bridge,
blocking QA gate, and no retail rule contamination of non-retail data."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agent.charge_segregation import segregate_non_merchandise_charges
from agent.governance import apply_qa_result
from agent.returns_netting import apply_return_netting, plan_return_matches
from agent.revenue_bridge import build_revenue_bridge


def test_chart_and_model_previews_are_available_during_exports(tmp_path: Path, monkeypatch):
    from agent import api as api_module

    run_id = "run_20261209_042946_abcdef012345"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "analyst_package_status.json").write_text(json.dumps({
        "status": "partial",
        "run_id": run_id,
        "warnings": ["Pipeline started; analyst-package verification is pending."],
        "delivery_blocked": False,
    }), encoding="utf-8")
    (run_dir / "chart_trend.png").write_bytes(b"png-preview")
    (run_dir / "model_schema.png").write_bytes(b"model-preview")
    monkeypatch.setattr(api_module, "OUTPUT_ROOT", tmp_path)
    client = TestClient(api_module.app)

    chart = client.get(f"/api/runs/{run_id}/images/chart_trend.png")
    diagram = client.get(f"/api/runs/{run_id}/model-diagram")
    pending = client.get(f"/api/runs/{run_id}/images/chart_later.png")

    assert chart.status_code == 200 and chart.content == b"png-preview"
    assert diagram.status_code == 200 and diagram.content == b"model-preview"
    assert pending.status_code == 202 and pending.headers["retry-after"] == "1"

    (run_dir / "analyst_package_status.json").write_text(json.dumps({
        "status": "partial",
        "delivery_blocked": True,
        "qa_audit": {"overall": "FAIL", "checks": {"reconciliation": {"status": "FAIL"}}},
    }), encoding="utf-8")
    blocked = client.get(f"/api/runs/{run_id}/images/chart_trend.png")
    assert blocked.status_code == 409

COLUMNS = [{"name": n, "type": t} for n, t in [
    ("__agent_source_row__", "BIGINT"), ("Invoice", "VARCHAR"), ("StockCode", "VARCHAR"), ("Description", "VARCHAR"),
    ("Quantity", "BIGINT"), ("InvoiceDate", "TIMESTAMP"), ("Price", "DOUBLE"), ("Customer ID", "BIGINT"),
    ("Country", "VARCHAR"), ("revenue", "DOUBLE"), ("__agent_revenue_class", "VARCHAR")]]

ROWS = [  # rid, invoice, code, desc, qty, date, price, cust, country, class
    (1, "500001", "A1", "WIDGET", 10, "2010-01-05", 2.0, 1, "UK", "merchandise"),          # sale 20.00
    (2, "500002", "A2", "GADGET", 5, "2010-01-06", 10.0, 2, "UK", "merchandise"),          # sale 50.00
    (3, "500003", "M", "Manual", 2, "2010-01-07", 100.0, 3, "UK", "non_merchandise_charge"),  # fee sale 200.00
    (4, "C500004", "A1", "WIDGET", -4, "2010-02-01", 2.0, 1, "UK", "merchandise"),         # matched return 8.00
    (5, "C500005", "M", "Manual", -1, "2010-02-02", 100.0, 3, "UK", "non_merchandise_charge"),  # matched fee credit 100.00
    (6, "C500006", "AMAZONFEE", "AMAZON FEE", -1, "2010-02-03", 50.0, None, "UK", "non_merchandise_charge"),  # unmatched fee credit 50.00
]


@pytest.fixture()
def con():
    c = duckdb.connect()
    c.execute('CREATE TABLE t ("__agent_source_row__" BIGINT, "Invoice" VARCHAR, "StockCode" VARCHAR, "Description" VARCHAR, '
              '"Quantity" BIGINT, "InvoiceDate" TIMESTAMP, "Price" DOUBLE, "Customer ID" BIGINT, "Country" VARCHAR, '
              '"revenue" DOUBLE, "__agent_revenue_class" VARCHAR)')
    for rid, inv, code, desc, qty, date, price, cust, country, klass in ROWS:
        c.execute("INSERT INTO t VALUES (?,?,?,?,?,?,?,?,?,?,?)", [rid, inv, code, desc, qty, date, price, cust, country, qty * price, klass])
    return c


def _run(con):
    plan = plan_return_matches(con, "t", COLUMNS)
    assert plan is not None
    con.execute("DELETE FROM t WHERE \"Quantity\" < 0")          # what business-rule quarantine does to reversal rows
    summary, _ = apply_return_netting(con, "t", "t", COLUMNS, plan)
    return plan, summary


def test_no_plug_row_and_credits_split_by_class(con):
    plan, s = _run(con)
    assert plan["reversal_value_merchandise"] == pytest.approx(8.0)
    assert plan["reversal_value_non_merchandise"] == pytest.approx(150.0)
    assert s["unmatched_adjustment_rows"] == 0
    # no row with a NULL business key was inserted
    assert con.execute('SELECT COUNT(*) FROM t WHERE "Invoice" IS NULL').fetchone()[0] == 0
    assert s["matched_returns"] == pytest.approx(8.0)                       # merchandise netted 20 -> 12
    assert s["matched_non_merchandise_returns"] == pytest.approx(100.0)     # fee sale netted 200 -> 100
    assert s["unmatched_returns"] == pytest.approx(0.0)                     # nothing merchandise is unmatched
    assert s["unmatched_non_merchandise_credits"] == pytest.approx(50.0)    # the 100 already netted is NOT counted twice
    assert s["net_after_all_credits"] == pytest.approx(62.0)                # 12 + 50, fee credits never deducted from it


def test_charge_segregation_keeps_rows_auditable_and_totals_tie(con):
    _run(con)
    before = con.execute("SELECT SUM(revenue) FROM t").fetchone()[0]
    out = segregate_non_merchandise_charges(con, "t", "t", COLUMNS)
    assert out["applied"] and out["rows"] == 1 and out["value"] == pytest.approx(100.0)
    after = con.execute("SELECT SUM(revenue) FROM t").fetchone()[0]
    assert before - after == pytest.approx(100.0)
    assert after == pytest.approx(62.0)                                      # merchandise only: 12 + 50
    assert con.execute("SELECT COUNT(*) FROM _datapilot_business_quarantine").fetchone()[0] == 1


def test_bridge_foots_and_flags_when_it_does_not():
    totals = {"raw_normalized_total": 1000.0, "after_deduplication_total": 900.0, "quarantined_metric_value": -300.0,
              "non_merchandise_gross_value": 100.0, "gross_sales_value": 1100.0, "matched_returns_value": 80.0,
              "unmatched_returns_value": 20.0, "net_after_all_credits_value": 1000.0, "primary_revenue_label": "Net Merchandise Revenue"}
    bridge = build_revenue_bridge(totals)
    assert bridge["foots"] and [s["label"] for s in bridge["steps"]][-1] == "Net Merchandise Revenue"
    totals["net_after_all_credits_value"] = 990.0
    assert not build_revenue_bridge(totals)["foots"]


def test_qa_failure_is_written_to_signoff_and_manifest(tmp_path: Path):
    pd.DataFrame([{"reconciliation_status": "PASS", "status_reason": "Row counts tie out."}]).to_csv(tmp_path / "metric_reconciliation_signoff.csv", index=False)
    (tmp_path / "run_manifest.json").write_text(json.dumps({"reconciliation_status": "PASS"}))
    apply_qa_result(tmp_path, {"overall": "FAIL", "checks": {"reconciliation": {"status": "FAIL"}, "narrative": {"status": "PASS"}}})
    row = pd.read_csv(tmp_path / "metric_reconciliation_signoff.csv").iloc[0]
    assert row["reconciliation_status"] == "FAIL" and row["qa_status"] == "FAIL"
    assert json.loads((tmp_path / "run_manifest.json").read_text())["reconciliation_status"] == "FAIL"
    apply_qa_result(tmp_path, None)                                  # a crashed gate must read as FAIL, never as verified
    assert pd.read_csv(tmp_path / "metric_reconciliation_signoff.csv").iloc[0]["qa_status"] == "FAIL"


def test_delivery_gate_blocks_failed_qa(tmp_path: Path, monkeypatch):
    from agent.api import _delivery_gate
    monkeypatch.setenv("DATAPILOT_ALLOW_UNVERIFIED_DELIVERY", "true")
    (tmp_path / "analyst_package_status.json").write_text(json.dumps(
        {"status": "partial", "delivery_blocked": True, "qa_audit": {"overall": "FAIL", "checks": {"reconciliation": {"status": "FAIL"}}}}))
    assert "blocked" in (_delivery_gate(tmp_path) or "").lower()
    (tmp_path / "analyst_package_status.json").write_text(json.dumps({"status": "completed", "qa_audit": {"overall": "PASS", "checks": {"reconciliation": {"status": "PASS"}}}}))
    assert _delivery_gate(tmp_path) is None
    # a cosmetic failure (empty optional chart) warns but must not block delivery
    (tmp_path / "analyst_package_status.json").write_text(json.dumps({"status": "completed", "qa_audit": {"overall": "FAIL", "checks": {"reconciliation": {"status": "PASS"}, "visuals_tables": {"status": "FAIL"}}}}))
    assert _delivery_gate(tmp_path) is None


def test_ledger_data_with_negative_amounts_is_untouched():
    """A general-ledger style table has no revenue-class column and no quantity/invoice semantics: retail rules must not fire."""
    c = duckdb.connect()
    c.execute('CREATE TABLE gl ("__agent_source_row__" BIGINT, "account" VARCHAR, "amount" DOUBLE, "posted" DATE)')
    c.execute("INSERT INTO gl VALUES (1,'4000',-500.0,'2024-01-01'),(2,'6000',500.0,'2024-01-01'),(3,'4000',-250.0,'2024-01-02')")
    cols = [{"name": "__agent_source_row__", "type": "BIGINT"}, {"name": "account", "type": "VARCHAR"},
            {"name": "amount", "type": "DOUBLE"}, {"name": "posted", "type": "DATE"}]
    assert plan_return_matches(c, "gl", cols) is None
    assert segregate_non_merchandise_charges(c, "gl", "gl", cols)["applied"] is False
    assert c.execute("SELECT COUNT(*), SUM(amount) FROM gl").fetchone() == (3, -250.0)


def test_canonical_check_is_not_applicable_without_a_primary_metric(tmp_path: Path):
    """No monetary metric (HR / ops / survey data) -> nothing to cross-check; must not block delivery."""
    from types import SimpleNamespace
    from agent.analyst_package.qa_gate import _check_canonical_revenue_consistency
    assert _check_canonical_revenue_consistency(tmp_path, SimpleNamespace(audit={})) == []
    ctx = SimpleNamespace(audit={"dataset_reconciliation": {"metric_column": "revenue", "metric_totals": {"primary_revenue_label": "Net Revenue"}}})
    assert _check_canonical_revenue_consistency(tmp_path, ctx)        # metric exists but canonical value missing -> FAIL


@pytest.mark.parametrize("key", ["StockCode", "stock_code", "Stock Code", "sku", "product_id"])
def test_product_description_survives_any_item_key_spelling(tmp_path: Path, key: str):
    """Regression: 'stock_code' did not match 'stockcode', so Description was dropped and labels fell back to codes."""
    from agent.analyst_package import _load_frame
    csv = tmp_path / "master_analytics.csv"
    pd.DataFrame({key: ["A1", "A2", "A1"], "description": ["WIDGET", "GADGET", "WIDGET"], "revenue": [1.0, 2.0, 3.0]}).to_csv(csv, index=False)
    frame, _ = _load_frame(csv)
    assert "description" in frame.columns
