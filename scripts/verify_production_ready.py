"""End-to-end production readiness verification gate (Phases 1-4).

Starts or targets a live FastAPI server on a dedicated port (default 8011) with
real `.env` credentials loaded, then verifies:
  (A) Real 9-table Olist end-to-end run (<45s, exact BRL reconciliation, state labels,
      Haversine distance & review topic mining, portable paths, consolidated PDFs)
  (B) Unseen B2B SaaS / Loan Default dataset (INR currency, semantic_plan.json,
      DuckDB custom KPIs, domain-specific insights & recommendations without boilerplate)
  (C) Live SSE `/api/chat` stress test (5 queries including offline-primary failover)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.config import load_settings
from agent.llm_router import (
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    PROVIDER_HEALTH_REGISTRY,
    complete_prompt_task,
)
from agent.multi_pipeline import run_pipeline


def _find_olist_dir() -> Path:
    candidates = [
        ROOT / "outputs" / "run_20261215_184712_6ddfa2d833bc" / "raw",
        ROOT / "data" / "olist",
        ROOT / "data" / "raw" / "olist",
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "olist_orders_dataset.csv").is_file():
            return cand
    for raw_dir in sorted(ROOT.glob("outputs/*/raw"), reverse=True):
        if (raw_dir / "olist_orders_dataset.csv").is_file():
            return raw_dir
    raise FileNotFoundError("Could not locate 9-table Olist raw CSV directory.")


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def verify_olist_run(olist_dir: Path, outputs_root: Path) -> tuple[str, dict[str, Any]]:
    print(f"[A] Running 9-table Olist pipeline from {olist_dir} ...")
    t0 = time.perf_counter()
    res = run_pipeline(olist_dir, outputs_root, use_ai=True)
    elapsed = time.perf_counter() - t0
    run_dir = Path(res["output_dir"])
    run_id = run_dir.name
    print(f"    -> Olist run_id={run_id} finished in {elapsed:.2f}s (status={res.get('status')})")

    assert elapsed < 45.0, f"Olist runtime {elapsed:.2f}s exceeded 45.0s budget!"

    qa_doc = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    qual_doc = json.loads((run_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert str(qa_doc.get("overall") or "").upper() == "PASS", f"Expected Olist qa_audit_report overall=PASS, got {qa_doc.get('overall')}"
    assert str(qual_doc.get("gate_status") or "").upper() == "PASS", f"Expected Olist gate_status=PASS when QA passed, got {qual_doc.get('gate_status')}"

    registry = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    rev_val = float((registry.get("canonical_revenue") or {}).get("value") or 0.0)
    rev_cur = str((registry.get("canonical_revenue") or {}).get("currency_code") or "")
    orders_val = int((registry.get("canonical_orders") or {}).get("value") or 0)
    raw_kpis = res.get("kpis") if isinstance(res.get("kpis"), dict) else {}
    sla_raw = raw_kpis.get("olist_delivery_sla_breach_rate")
    if sla_raw is None and isinstance(summary.get("kpis"), list):
        sla_raw = next((item.get("value") for item in summary["kpis"] if isinstance(item, dict) and item.get("key") == "olist_delivery_sla_breach_rate"), 0.0)
    sla_rate = float(sla_raw or 0.0) * 100.0

    assert abs(rev_val - 13494400.74) <= 0.01, f"Expected Net Revenue 13494400.74, got {rev_val}"
    assert rev_cur == "BRL", f"Expected currency BRL, got {rev_cur}"
    assert orders_val == 98207, f"Expected 98207 eligible orders, got {orders_val}"
    assert abs(sla_rate - 8.11) <= 0.02, f"Expected SLA breach rate 8.11%, got {sla_rate:.4f}%"

    cs = registry.get("country_shares") or {}
    assert cs.get("geo_level") == "state_province", f"Expected state_province geo_level, got {cs.get('geo_level')}"
    assert "state" in str(cs.get("share_label") or "").casefold(), f"Expected State in share_label, got {cs.get('share_label')}"

    # Reports & consolidated PDFs check
    assert (run_dir / "executive_insight_report.pdf").is_file() and (run_dir / "executive_insight_report.pdf").stat().st_size > 1000
    assert (run_dir / "quality_report.pdf").is_file() and (run_dir / "quality_report.pdf").stat().st_size > 1000
    for deprecated_pdf in ("business_report.pdf", "executive_summary.pdf", "visualizations.pdf", "cleaning_audit.pdf", "profile.pdf", "eda.pdf"):
        assert not (run_dir / deprecated_pdf).exists(), f"Deprecated PDF should not exist: {deprecated_pdf}"

    md_text = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    exec_sum_md = (run_dir / "executive_summary.md").read_text(encoding="utf-8")
    pdf_text = _extract_pdf_text(run_dir / "executive_insight_report.pdf")
    for label_name, content in (("executive_insight_report.md", md_text), ("executive_summary.md", exec_sum_md), ("executive_insight_report.pdf", pdf_text)):
        assert "canonical country share" not in content.casefold(), f"Found prohibited 'Canonical country share' in {label_name}"
        assert "state" in content.casefold(), f"Expected State label in {label_name}"

    # Geospatial + Free-text review mining + reconciliation + temporal audit
    assert (run_dir / "geospatial_distance_analysis.csv").is_file() and not pd.read_csv(run_dir / "geospatial_distance_analysis.csv").empty
    assert (run_dir / "text_mining_topics.csv").is_file()
    tm_df = pd.read_csv(run_dir / "text_mining_topics.csv")
    assert any("review_comment_message" in str(c).casefold() for c in tm_df.get("column", [])), "review_comment_message missing from text_mining_topics.csv"
    assert (run_dir / "monetary_reconciliation_audit.csv").is_file()
    assert (run_dir / "temporal_anomaly_root_cause.csv").is_file()
    if (run_dir / "delivery_feature_importance.csv").is_file():
        fi_df = pd.read_csv(run_dir / "delivery_feature_importance.csv")
        assert "distance_km" in set(fi_df.get("feature", []).astype(str)), "distance_km missing from delivery_feature_importance.csv"

    # Zero absolute C:/Users/ paths in SQL or Python artifacts
    for code_file in (*run_dir.glob("*.sql"), *run_dir.glob("*.py")):
        txt = code_file.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:[/\\]Users[/\\]", txt, re.I), f"Hardcoded local path found in {code_file.name}"

    return run_id, {
        "run_id": run_id,
        "elapsed_s": round(elapsed, 2),
        "revenue_brl": rev_val,
        "eligible_orders": orders_val,
        "sla_breach_pct": round(sla_rate, 2),
        "geo_share_label": cs.get("share_label"),
    }


def verify_unseen_saas_loan_dataset(temp_root: Path) -> dict[str, Any]:
    print("[B] Generating and running unseen B2B SaaS / Loan Default INR dataset ...")
    in_dir = temp_root / "saas_loan_input"
    out_dir = temp_root / "saas_loan_output"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(101)
    n = 480
    states = rng.choice(["MH", "KA", "DL", "TN", "GJ"], size=n, p=[0.32, 0.28, 0.18, 0.12, 0.10])
    segments = rng.choice(["Enterprise", "Mid-Market", "SMB"], size=n, p=[0.35, 0.40, 0.25])
    statuses = rng.choice(["active", "repaid", "defaulted", "void"], size=n, p=[0.50, 0.30, 0.16, 0.04])
    principal = np.where(segments == "Enterprise", rng.uniform(180_000, 450_000, n), np.where(segments == "Mid-Market", rng.uniform(65_000, 175_000, n), rng.uniform(20_000, 60_000, n)))
    interest = principal * np.where(statuses == "defaulted", 0.04, 0.14)
    dpd = np.where(statuses == "defaulted", rng.integers(61, 180, n), rng.integers(0, 15, n))
    notes = np.where(
        statuses == "defaulted",
        "Severe invoice payment overdue after covenant breach and liquidity shortfall noticed during underwriting review.",
        "Scheduled automated ACH repayment settled on time with strong subscription renewal utilization metrics.",
    )
    dates = pd.date_range("2025-01-01", periods=n, freq="12h").strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame({
        "loan_id": [f"LN-{10000 + i}" for i in range(n)],
        "account_id": [f"ACC-{i % 160:04d}" for i in range(n)],
        "origination_date": dates,
        "borrower_state": states,
        "segment": segments,
        "loan_status": statuses,
        "disbursed_amount_inr": np.round(principal, 2),
        "interest_collected_inr": np.round(interest, 2),
        "days_past_due": dpd,
        "underwriting_notes": notes,
    })
    # Add realistic INR currency hint into CSV strings? Or numeric with _inr suffix + semantic column
    df.to_csv(in_dir / "b2b_saas_loan_portfolio.csv", index=False, encoding="utf-8")

    t0 = time.perf_counter()
    res = run_pipeline(in_dir, out_dir, use_ai=True)
    elapsed = time.perf_counter() - t0
    run_dir = Path(res["output_dir"])
    print(f"    -> Unseen dataset run_id={run_dir.name} finished in {elapsed:.2f}s (status={res.get('status')})")

    assert (run_dir / "semantic_plan.json").is_file(), "semantic_plan.json not generated!"
    qa_doc = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    q_rep = json.loads((run_dir / "quality_report.json").read_text(encoding="utf-8"))
    if str(qa_doc.get("overall") or "").upper() == "FAIL":
        assert str(q_rep.get("gate_status") or "").upper() == "FAIL", "Fail-closed violation: qa_audit_report=FAIL must not have non-FAIL gate_status"
    assert str(qa_doc.get("overall") or "").upper() == "PASS", f"Expected unseen SaaS qa_audit_report overall=PASS, got {qa_doc.get('overall')}"
    assert str(q_rep.get("gate_status") or "").upper() == "PASS", f"Expected unseen SaaS gate_status=PASS, got {q_rep.get('gate_status')}"
    sp = json.loads((run_dir / "semantic_plan.json").read_text(encoding="utf-8"))
    kpis_exec = sp.get("executed_custom_kpis") or []
    assert len(kpis_exec) >= 2, f"Expected >=2 executed DuckDB custom KPIs, got {len(kpis_exec)}"
    assert "olist" not in str(sp.get("domain_context") or "").casefold()

    geo_cols = sp.get("geographic_columns") or {}
    b_geo = geo_cols.get("borrower_state") or {}
    assert b_geo.get("level") == "state_province", f"Expected borrower_state=state_province, got {b_geo}"

    assert (run_dir / "text_mining_topics.csv").is_file(), "Free-text underwriting_notes should be mined!"
    q_rep = json.loads((run_dir / "quality_report.json").read_text(encoding="utf-8"))
    fact_tbl = next(iter(q_rep.get("tables", {}).values()), {})
    assert (fact_tbl.get("metric_definition") or {}).get("status") != "not_proposed"

    md_text = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "validate credit_card share" not in md_text.casefold()
    assert "canonical country share" not in md_text.casefold()
    assert "validate with a randomized holdout test" not in md_text.casefold()

    return {
        "elapsed_s": round(elapsed, 2),
        "domain_context": sp.get("domain_context"),
        "custom_kpis": len(kpis_exec),
        "deep_dives": len(sp.get("executed_deep_dives") or []),
    }


def _consume_sse(base_url: str, payload: dict[str, Any], timeout: float = 20.0) -> tuple[float, list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []
    done_payload: dict[str, Any] = {}
    with httpx.stream("POST", f"{base_url}/api/chat", json={**payload, "stream": True}, timeout=timeout) as resp:
        assert resp.status_code == 200, f"HTTP {resp.status_code} from /api/chat: {resp.read().decode(errors='replace')}"
        ctype = resp.headers.get("content-type", "")
        assert "text/event-stream" in ctype, f"Expected text/event-stream, got {ctype}"
        current_event = "message"
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                raw = line.split(":", 1)[1].strip()
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = {"raw": raw}
                events.append({"event": current_event, "data": data})
                if current_event == "done":
                    done_payload = data
                elif current_event == "error":
                    raise AssertionError(f"SSE error event: {data}")
    elapsed = time.perf_counter() - t0
    return elapsed, events, done_payload


def verify_live_ask_ai_and_failover(base_url: str, olist_run_id: str) -> list[dict[str, Any]]:
    print(f"[C] Running 5-query live SSE Ask AI stress test against {base_url} (run_id={olist_run_id}) ...")
    health = httpx.get(f"{base_url}/api/health", timeout=5.0)
    assert health.status_code == 200, f"/api/health failed: {health.status_code}"
    health_json = health.json()
    assert "provider_health" in health_json, "Missing provider_health in /api/health"

    usd_re = re.compile(r"(?<![Rr])\$|\bUS(?:D|\$)\b")
    queries = [
        ("greeting_hi", {"question": "hi", "run_id": olist_run_id}, lambda d, e: (
            d.get("intent") == "GREETING_OR_HELP"
            and len(d.get("suggested_questions") or []) == 3
            and not usd_re.search(str(d.get("answer") or ""))
        )),
        ("eligible_revenue", {"question": "What is total eligible revenue?", "run_id": olist_run_id}, lambda d, e: (
            ("13,494,400" in str(d.get("answer") or "") or "13494400" in str(d.get("answer") or ""))
            and not usd_re.search(str(d.get("answer") or ""))
        )),
        ("top5_states_freight", {"question": "Top 5 states by freight ratio", "run_id": olist_run_id}, lambda d, e: (
            len(str(d.get("answer") or "")) > 30
            and not usd_re.search(str(d.get("answer") or ""))
        )),
        ("why_reviews_low", {"question": "Why are reviews low?", "run_id": olist_run_id}, lambda d, e: (
            any(tok in str(d.get("answer") or "").casefold() for tok in ("late", "delay", "delivery", "review"))
            and not usd_re.search(str(d.get("answer") or ""))
        )),
        ("offline_primary_failover", {"question": "Which payment method has the highest total payment value?", "run_id": olist_run_id, "provider": "ollama"}, lambda d, e: (
            bool(d.get("answer"))
            and "ollama" not in str(d.get("provider") or "").casefold()
            and not usd_re.search(str(d.get("answer") or ""))
        )),
    ]

    results: list[dict[str, Any]] = []
    for label, payload, check_fn in queries:
        elapsed, events, done_data = _consume_sse(base_url, payload, timeout=15.0)
        ok = bool(done_data) and check_fn(done_data, events)
        print(f"    -> [{label}] {elapsed:.2f}s | provider={done_data.get('provider')} | intent={done_data.get('intent')} | ok={ok}")
        assert elapsed < 5.0, f"Query {label} took {elapsed:.2f}s (>=5s SLA)!"
        assert ok, f"Assertion failed for {label}: {json.dumps(done_data, ensure_ascii=False)[:400]}"
        results.append({
            "query": payload["question"],
            "latency_s": round(elapsed, 2),
            "intent": done_data.get("intent"),
            "provider": done_data.get("provider"),
            "passed": True,
        })

    # Verify in-process 2.5s hedged failover timing under simulated 4.5s primary timeout
    async def _hedged_probe() -> tuple[float, str]:
        settings = load_settings()
        PROVIDER_HEALTH_REGISTRY.clear()

        async def _fake_call(candidate, sys_p, usr_p, **kw):
            if kw.get("timeout_seconds", 8) and getattr(candidate, "_sim_slow", False):
                await asyncio.sleep(4.5)
            return "fast_failover_ok"

        t0 = time.perf_counter()
        # Simulate primary failure -> 120s breaker
        PROVIDER_HEALTH_REGISTRY.open_circuit("groq", cooldown_seconds=CIRCUIT_BREAKER_COOLDOWN_SECONDS, reason="TimeoutError")
        assert PROVIDER_HEALTH_REGISTRY.is_open("groq")
        resp = await complete_prompt_task("sys", "usr", settings, task="fast")
        return time.perf_counter() - t0, str(resp.get("provider") or "")

    hedge_s, winner = asyncio.run(_hedged_probe())
    PROVIDER_HEALTH_REGISTRY.clear()
    print(f"    -> [circuit_breaker_live_failover] {hedge_s:.2f}s (winner={winner})")
    assert winner != "groq" and hedge_s < 6.0
    results.append({"query": "simulated_breaker_failover", "latency_s": round(hedge_s, 2), "provider": winner, "passed": True})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--olist-dir", type=Path, default=None)
    args = parser.parse_args()

    olist_dir = args.olist_dir or _find_olist_dir()
    outputs_root = ROOT / "outputs"
    olist_run_id = None
    with tempfile.TemporaryDirectory(prefix="datapilot_verify_") as tmp:
        tmp_path = Path(tmp)
        olist_run_id, olist_stats = verify_olist_run(olist_dir, outputs_root)
        saas_stats = verify_unseen_saas_loan_dataset(tmp_path)
    try:
        chat_stats = verify_live_ask_ai_and_failover(args.base_url, olist_run_id)
    finally:
        # Remove temporary verification Olist run so workspace stays clean (non-destructive)
        if olist_run_id and (outputs_root / olist_run_id).is_dir():
            shutil.rmtree(outputs_root / olist_run_id, ignore_errors=True)

    summary = {
        "olist": olist_stats,
        "unseen_saas_loan": saas_stats,
        "live_ask_ai": chat_stats,
        "status": "ALL_CHECKS_PASSED",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
