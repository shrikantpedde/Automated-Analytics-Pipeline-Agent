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
    build_insights,
    compute_product_revenue,
    correlations,
    whale_core_split,
)
from agent.analyst_package.qa_gate import run_qa_audit
from agent.analyst_package.workbook import _senior_analysis_sheets, _top_products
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


def test_filtered_dashboard_summary_and_volume_share_one_cube_slice():
    source = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "dashboard")
    engine = (source / "engine.ts").read_text(encoding="utf-8")
    component = (source / "ExecutiveDashboard.tsx").read_text(encoding="utf-8")
    app = (source.parent / "App.tsx").read_text(encoding="utf-8")
    assert "aggregateCube(m, f)" in engine
    assert "const a = aggregateCube(m, f);" in engine
    assert 'derived.cards.find((c) => c.key === "volume")?.value' in component
    assert "buildKpis(model, filters, targets, money)" in component
    assert "bottomLine(model, filters, money)" in component
    assert "}, 1500);" in app
    assert "job.status === \"completed\" && job.result" in app
    assert "jobPollTimersRef.current.forEach((timer) => window.clearTimeout(timer))" in app
    assert 'run.files.some((file) => file.name === "dashboard_payload.json")' in app
    assert '"$"' not in (source / "types.ts").read_text(encoding="utf-8")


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
    assert response.status_code == 200
    body = response.json()
    assert "999999" not in body["answer"]
    assert body["provider"] != "test-llm"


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
