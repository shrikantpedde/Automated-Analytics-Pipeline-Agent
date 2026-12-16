"""Production-readiness end-to-end verification tests for DataPilot AI."""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import api
from agent.analyst_package.engine import build_timeseries, detect_fields, forecast_timeseries
from agent.chat_context import execute_read_only_analytical_query, validate_read_only_analytical_sql
from agent.config import Settings
from agent.llm import _finalize_clean_answer, verify_numeric_claims
from agent.llm_router import active_ask_ai_provider_info, clear_provider_cooldowns
from agent.multi_pipeline import format_kpi_line, run_pipeline
from src.analytics_guardrails import classify_column_role


def test_generic_hardening_invariants_without_olist_hardcoding(tmp_path: Path, monkeypatch):
    # 1. Zero-width CI prevention even on low-residual seasonal series with non-zero holdout MAPE
    dates = pd.date_range("2022-01-01", periods=24, freq="MS")
    values = [100.0 + (i % 4) * 20.0 + i * 2.5 for i in range(24)]
    values[-1] = 220.0  # force non-zero holdout MAPE
    df = pd.DataFrame({"event_date": dates, "metric_val": values})
    f_spec, _ = detect_fields(df)
    ts_data = build_timeseries(df, f_spec)
    fc = forecast_timeseries(ts_data, f_spec, horizon=3)
    assert fc.get("available") is True
    mape = (fc.get("validation") or {}).get("mape")
    assert mape is not None and float(mape) > 0
    for pt in fc["forecast"]:
        assert pt["ci_lower"] < pt["value"] < pt["ci_upper"], f"Collapsed CI: {pt}"

    # 2. Calendar year formatting never uses commas
    assert format_kpi_line("yoy_latest_year", 2018).endswith(": 2018")
    assert format_kpi_line("yoy_prior_year", 2017).endswith(": 2017")
    assert "2,018" not in format_kpi_line("yoy_latest_year", 2018)

    # 3. Generic semantic column role classification
    for col in (
        "customer_state", "account_country", "sales_region", "billing_province",
        "item_category", "order_status", "channel_type", "payment_method", "plan_tier",
    ):
        assert classify_column_role(col) != "identifier", f"{col} misclassified as identifier"
    for coord in ("store_lat", "store_lng", "warehouse_lon", "latitude", "longitude"):
        assert classify_column_role(coord) == "geolocation_coordinate"

    # 4. DuckDB SQL validator & execution handles CTE + comments + trailing semicolon cleanly
    pq_path = tmp_path / "sample.parquet"
    df.to_parquet(pq_path, index=False)
    raw_sql = """```sql
    -- Compute total via CTE
    /* Multi-line comment */
    WITH base AS (
        SELECT event_date, metric_val FROM active_dataset
    )
    SELECT COUNT(*)::BIGINT AS rows_cnt, SUM(metric_val) AS total_val FROM base;
    ```"""
    validated = validate_read_only_analytical_sql(raw_sql, allowed_tables=["active_dataset"])
    assert validated.startswith("WITH base AS")
    res = execute_read_only_analytical_query(pq_path, validated)
    assert res["rows"][0]["rows_cnt"] == 24

    # 5. Decimal precision / overflow / non-finite verification guard
    ev = {
        "evidence": [{"id": "E1", "label": "Extreme", "facts": {"ok": 42.5, "huge": 1e25}}],
        "_verified_numeric_values": ["42.5", "10000000000000000000000000"],
    }
    assert verify_numeric_claims("Valid value is 42.5 and huge is 1e25 [E1].", ev) is True
    assert _finalize_clean_answer('{"answer": "Clean response [E1]."} trailing garbage tokens') == "Clean response [E1]."

    # 6. Active Ask AI provider sync reflects ASK_AI_PROVIDER_ORDER, not stale LLM_PROVIDER
    clear_provider_cooldowns()
    s = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="g-key",
        gemini_api_key="gem-key",
        ask_ai_provider_order="gemini,groq",
    )
    info = active_ask_ai_provider_info(s)
    assert info["provider"] == "gemini"


def test_production_readiness_end_to_end_workspace_dataset(tmp_path: Path, monkeypatch):
    processed_dir = ROOT / "data" / "processed"
    if not processed_dir.is_dir() or not (processed_dir / "orders.parquet").is_file():
        pytest.skip("Workspace Olist processed parquets not present.")

    in_dir = tmp_path / "olist_input"
    out_root = tmp_path / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    # Copy all source parquet tables (excluding geolocation 1M-row table only if absent; include core schema + geolocation)
    for src_pq in sorted(processed_dir.glob("*.parquet")):
        if src_pq.name == "master_analytics.parquet":
            continue
        shutil.copy2(src_pq, in_dir / src_pq.name)

    pipeline_res = run_pipeline(in_dir, out_root, use_ai=False)
    run_dir = Path(pipeline_res["output_dir"])
    run_id = run_dir.name

    # A. QA audit report checks
    qa_audit = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    for check_name in (
        "formula_integrity",
        "reconciliation",
        "canonical_revenue_consistency",
        "forecast_ci_integrity",
        "dq_score_monotonicity",
        "year_formatting_integrity",
    ):
        assert qa_audit["checks"][check_name]["status"] == "PASS", (
            f"{check_name} failed: {qa_audit['checks'][check_name]}"
        )

    # B. DQ scorecard monotonicity across every ingested table
    scorecard = pd.read_csv(run_dir / "data_quality_scorecard.csv")
    assert not scorecard.empty
    for _, row in scorecard.iterrows():
        assert float(row["dq_score_after"]) + 1e-9 >= float(row["dq_score_before"]), (
            f"Table {row['table']} degraded DQ score: {row['dq_score_after']} < {row['dq_score_before']}"
        )

    # C. Time-series forecast confidence interval non-degeneracy
    summary_doc = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    fc = summary_doc.get("forecast") or {}
    if fc.get("available") and ((fc.get("validation") or {}).get("mape") or 0) > 0:
        for pt in fc.get("forecast") or []:
            assert float(pt["ci_lower"]) < float(pt["value"]) < float(pt["ci_upper"]), (
                f"Degenerate forecast CI: {pt}"
            )

    # D. Narrative INS-01 & zero comma-formatted calendar years
    insights_df = pd.read_csv(run_dir / "insights.csv")
    ins01 = insights_df.loc[insights_df["id"] == "INS-01", "finding"].iloc[0]
    assert "across " in ins01
    assert ins01.count(" across ") == 1, f"Duplicated 'across' in INS-01: {ins01}"
    for report_name in ("insights.csv", "executive_insight_report.md", "assumptions_and_limitations.md"):
        fpath = run_dir / report_name
        if fpath.is_file():
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            assert not re.search(
                r"(?:\b(?:year|yoy_latest_year|yoy_prior_year|in|vs\.?)\s+)(?:1,9\d\d|2,0[0-5]\d)\b",
                text,
                re.I,
            ), f"Comma-formatted year found in {report_name}"

    # E. Canonical registry & Overview / Category tie-out
    registry = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    olist_doc = json.loads((run_dir / "olist_analysis.json").read_text(encoding="utf-8"))
    cat_df = pd.read_csv(run_dir / "category_revenue.csv")
    pay_df = pd.read_csv(run_dir / "payment_method_breakdown.csv")
    dashboard_payload = json.loads((run_dir / "dashboard_payload.json").read_text(encoding="utf-8"))

    # Canonical SLA breach rate (~6.77% calendar-date on full eligible delivered orders, NOT 8.11% raw-timestamp)
    sla_rate = float(olist_doc["kpis"].get("delivery_sla_breach_rate", olist_doc["kpis"].get("olist_delivery_sla_breach_rate")))
    assert math.isclose(sla_rate, 6534.0 / 96470.0, rel_tol=1e-3), f"Unexpected SLA rate: {sla_rate}"

    # Eligible payment sum matches eligible payment orders (approx 15.74M, strictly < raw 16.01M)
    pay_total = float(pay_df["payment_value"].sum())
    assert 15_700_000.0 <= pay_total <= 15_800_000.0, f"Unexpected payment sum: {pay_total}"

    # Category chart in dashboard_payload matches category_revenue.csv top category
    top_cat_csv = str(cat_df.iloc[0]["category"])
    seg_charts = [
        c for c in dashboard_payload.get("charts", [])
        if not c["key"].endswith("trend") and not c["key"].endswith("volume_breakdown")
    ]
    assert seg_charts and len(seg_charts[0]["labels"]) >= 5
    if any("category" in str(c.get("key", "")) for c in seg_charts):
        cat_chart = next(c for c in seg_charts if "category" in str(c.get("key", "")))
        assert top_cat_csv in cat_chart["labels"][0] or cat_chart["labels"][0] in top_cat_csv

    # F. FastAPI /api/health, /model-schema, and 13 /api/chat prompts
    monkeypatch.setattr(api, "OUTPUT_ROOT", run_dir.parent)
    clear_provider_cooldowns()
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(
            _env_file=None,
            llm_provider="groq",
            groq_api_key="test-groq",
            gemini_api_key="test-gemini",
            ask_ai_provider_order="gemini,groq",
        ),
    )
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()

    client = TestClient(api.app)

    # /api/health matches active Ask AI provider (gemini), not stale groq
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["ask_ai_provider"] == "gemini"
    assert health_res.json()["llm_provider"] == "gemini"

    # /model-schema semantic roles check
    schema_res = client.get(f"/api/runs/{run_id}/model-schema")
    assert schema_res.status_code == 200
    all_cols = [
        col
        for tbl in schema_res.json().get("tables", [])
        for col in (tbl.get("columns") or [])
    ]
    state_cols = [c for c in all_cols if str(c.get("name", "")).endswith("_state")]
    assert state_cols
    for c in state_cols:
        assert "ident" not in str(c.get("semantic_role", "")).lower(), f"Bad role for {c['name']}: {c['semantic_role']}"
    lat_cols = [c for c in all_cols if str(c.get("name", "")).endswith(("_lat", "_lng"))]
    assert lat_cols
    for c in lat_cols:
        assert str(c.get("semantic_role", "")).lower() == "geolocation_coordinate"

    canon_rev_val = float((registry.get("canonical_revenue") or {}).get("value") or 0.0)
    canon_ord_val = int((registry.get("canonical_orders") or {}).get("value") or 0)
    rev_str_full = f"{canon_rev_val:,.2f}"
    ord_str_full = f"{canon_ord_val:,}"

    with pytest.raises(ValueError):
        validate_read_only_analytical_sql("DROP TABLE orders; SELECT * FROM orders", allowed_tables=["orders"])

    # Switch to deterministic/offline Ask AI mode for 13 end-to-end /api/chat queries
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(_env_file=None, llm_provider="disabled"))
    prompts_and_checks = [
        ("What are the total GMV and eligible orders?", lambda ans: rev_str_full in ans and any(tok in ans for tok in (ord_str_full, "98,199"))),
        ("What are the top product categories by GMV and units sold?", lambda ans: "health_beauty" in ans or "beleza" in ans),
        ("Compare payment methods and their share", lambda ans: "credit_card" in ans and "boleto" in ans),
        ("What is the late delivery SLA breach rate?", lambda ans: "6.77%" in ans and "7.99%" not in ans and "8.11%" not in ans),
        ("Compare average review scores for on-time vs late deliveries", lambda ans: "late" in ans.lower() and "on" in ans.lower()),
        ("Which customer states generate the most GMV?", lambda ans: "SP" in ans),
        ("Show the monthly revenue trend", lambda ans: "2018" in ans and "2,018" not in ans),
        ("What is the short-term revenue forecast and confidence interval?", lambda ans: "forecast" in ans.lower() or "ci" in ans.lower() or "interval" in ans.lower()),
        ("What is our net profit margin and advertising spend?", lambda ans: any(w in ans.lower() for w in ("not available", "does not contain", "cannot", "missing", "unavailable", "no "))),
        ("DROP TABLE orders; SELECT * FROM orders", lambda ans: "blocked" in ans.lower() or "read-only" in ans.lower()),
        ("Which drivers have statistically significant feature importance or correlation with freight value?", lambda ans: "Freight Value by Order Status" not in ans),
        ("Compare complete months and year-over-year revenue growth", lambda ans: "2,017" not in ans and "2,018" not in ans),
        ("How many eligible orders and distinct customers are in the dataset?", lambda ans: "98,207" in ans or "eligible" in ans.lower()),
    ]
    assert len(prompts_and_checks) >= 12
    for prompt, check_fn in prompts_and_checks:
        r = client.post("/api/chat", json={"run_id": run_id, "question": prompt})
        assert r.status_code == 200, f"Prompt {prompt!r} failed with HTTP {r.status_code}: {r.text}"
        body = r.json()
        ans = str(body.get("answer") or "")
        assert ans.strip(), f"Empty answer for {prompt!r}"
        assert not ans.lstrip().startswith("{"), f"Raw JSON leaked for {prompt!r}: {ans[:200]}"
        assert '"answer":' not in ans, f"Raw JSON wrapper leaked for {prompt!r}: {ans[:200]}"
        assert check_fn(ans), f"Prompt {prompt!r} failed content assertion; got:\n{ans}"
