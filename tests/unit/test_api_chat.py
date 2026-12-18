from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent import api
from agent.config import Settings


def _write_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    parquet_path = run_dir / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        "CREATE TABLE fact AS SELECT * FROM (VALUES "
        "('o-1', 25.5, 'card'), ('o-2', 44.5, 'wallet')) "
        "AS data(order_id, payment_value, payment_type)"
    )
    connection.execute(f"COPY fact TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    connection.close()
    (run_dir / "analysis_summary.json").write_text(
        json.dumps({"run_id": run_dir.name, "rows_analyzed": 2, "key_insights": []}), encoding="utf-8"
    )
    (run_dir / "relational_analysis.json").write_text("{}", encoding="utf-8")
    (run_dir / "model_schema.json").write_text(
        json.dumps({"modelName": "Test Model", "factTable": "fact", "tables": [], "relationships": []}), encoding="utf-8"
    )
    (run_dir / "profile.json").write_text(json.dumps({"tables": {}}), encoding="utf-8")


@pytest.fixture
def chat_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    run_id = "run_20261116_123456"
    run_dir = tmp_path / run_id
    _write_run(run_dir)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(groq_api_key="configured"))
    for variable in (
        "GROQ_API_KEYS", "GROQ_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY",
        "OPENROUTER_API_KEYS", "OPENROUTER_API_KEY", "OPENAI_API_KEYS", "OPENAI_API_KEY",
        "ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_MODELS",
        "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "CLOUDFLARE_API_KEYS", "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID", "FREELLMAPI_API_KEYS", "FREELLMAPI_API_KEY",
        "FREELLMAPI_MODELS", "FREELLMAPI_MODEL", "FREELLMAPI_BASE_URL",
        "ASK_AI_PROVIDER_ORDER", "LLM_PROVIDER_ORDER",
    ):
        monkeypatch.setenv(variable, "")
    monkeypatch.setenv("FREELLMAPI_ENABLED", "0")
    api.CHAT_RESPONSE_CACHE.clear()
    api._cached_ask_run_context.cache_clear()
    api._cached_ask_dataset_context.cache_clear()
    api._cached_question_evidence.cache_clear()
    return run_id


def test_chat_route_returns_array_defaults_and_uses_active_run(chat_run: str, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    async def answer(question, _context, _settings):
        calls.append(question)
        return {"answer": "The dataset contains 2 rows [E1].", "provider": "test", "model": "test-model"}

    monkeypatch.setattr(api, "route_dataset_chat", answer)
    client = TestClient(api.app)
    response = client.post("/api/chat", json={"session_id": chat_run, "question": "How many rows are there?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The dataset contains 2 rows [E1]."
    assert body["session_id"] == chat_run
    assert body["charts"] == []
    assert body["insights"] == []
    assert calls == ["How many rows are there?"]


@pytest.mark.parametrize(
    ("wrapped", "expected"),
    [
        ('{"answer":"The active run is ready."}', "The active run is ready."),
        (r'{"answer":"First line\\nSecond line"}', "First line\nSecond line"),
    ],
)
def test_chat_unwraps_json_answer_strings(chat_run: str, monkeypatch: pytest.MonkeyPatch, wrapped: str, expected: str):
    async def answer(*_args):
        return {"answer": wrapped, "provider": "test", "model": "test-model"}

    monkeypatch.setattr(api, "route_dataset_chat", answer)
    client = TestClient(api.app)
    response = client.post("/api/chat", json={"run_id": chat_run, "question": "Please respond with a greeting."})

    assert response.status_code == 200
    actual = response.json()["answer"]
    assert actual.startswith(expected)
    assert actual.endswith("[E1]")
    assert not actual.startswith("{")


def test_run_summary_reports_export_readiness(chat_run: str, tmp_path: Path):
    run_dir = tmp_path / chat_run
    assert api._summary(run_dir)["exports_status"] == "pending"

    (run_dir / "analyst_package_status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    assert api._summary(run_dir)["exports_status"] == "completed"

    (run_dir / "analyst_package_status.json").write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    assert api._summary(run_dir)["exports_status"] == "failed"


def test_chat_response_cache_uses_normalized_question(chat_run: str, monkeypatch: pytest.MonkeyPatch):
    calls = 0

    async def answer(_question, _context, _settings):
        nonlocal calls
        calls += 1
        return {"answer": "There are 2 rows [E1].", "provider": "test", "model": "test-model"}

    monkeypatch.setattr(api, "route_dataset_chat", answer)
    client = TestClient(api.app)
    first = client.post("/api/chat", json={"run_id": chat_run, "question": "How many rows are there?"})
    second = client.post("/api/chat", json={"run_id": chat_run, "question": "  HOW MANY   ROWS ARE THERE?  "})

    assert first.status_code == second.status_code == 200
    assert first.json()["answer"] == second.json()["answer"]
    assert calls == 1


def test_chat_refuses_silent_fallback_when_configured_providers_fail(chat_run: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import agent.llm_router as router

    run_dir = tmp_path / chat_run
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "run_id": chat_run,
        "kpis": [{"name": "Customer lifetime value", "value": 9.5, "unit": "BRL"}],
    }), encoding="utf-8")

    async def provider_failure(*_args, **_kwargs):
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(router, "_groq_answer", provider_failure)
    monkeypatch.setattr(router, "_ollama_answer", provider_failure)
    api.CHAT_RESPONSE_CACHE.clear()
    client = TestClient(api.app)
    response = client.post("/api/chat", json={
        "session_id": chat_run,
        "question": "What is the customer lifetime value?",
    })

    assert response.status_code == 502
    body = response.json()
    assert body["answer"] == ""
    assert body["error"]["code"] == "llm_provider_error"


def test_chat_escalates_sql_and_answer_across_providers_on_errors_and_verification_failures(
    chat_run: str,
    monkeypatch: pytest.MonkeyPatch,
):
    import agent.llm_router as router

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-2.5-flash")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda *_args, **_kwargs: Settings(_env_file=None, llm_provider="disabled"),
    )

    sql_calls: list[tuple[str, str | None]] = []
    answer_calls: list[tuple[str, str]] = []

    async def fake_groq_sql(_question, _context, _settings, *, model, repair_error=None, **_kwargs):
        sql_calls.append(("groq", repair_error))
        # Initial attempt and 2-step self-repair return invalid column name to force escalation to Gemini SQL tier.
        return router._SQLGenerationOutput("SELECT missing_col FROM active_dataset", model, {})

    async def fake_gemini_sql(_question, _context_json, candidate, *, repair_error=None, **_kwargs):
        sql_calls.append((candidate.provider, repair_error))
        return router._SQLGenerationOutput("SELECT COUNT(*) AS order_count FROM active_dataset", candidate.model, {})

    async def fake_gemini_answer(_question, _context_json, candidate, **_kwargs):
        answer_calls.append((candidate.provider, candidate.model))
        # Fail numeric verification on both initial attempt and 1 self-repair retry.
        return "There are 999999 orders in the dataset [E1].", candidate.model

    async def fake_groq_answer(_question, _context_json, _settings, model=None, **_kwargs):
        answer_calls.append(("groq", str(model)))
        raise RuntimeError("Groq 503 overloaded")

    async def fake_openai_answer(provider, _question, context_json, candidate, **_kwargs):
        answer_calls.append((provider, candidate.model))
        ctx = json.loads(context_json)
        live = next(
            item for item in ctx["question_evidence"]
            if item["label"] == "Live DuckDB analytical query result"
        )
        assert live["facts"]["rows"] == [{"order_count": 2}]
        return f"There are 2 orders in the dataset [{live['id']}].", candidate.model

    monkeypatch.setattr(router, "_gemini_sql", fake_gemini_sql)
    monkeypatch.setattr(router, "_groq_sql", fake_groq_sql)
    monkeypatch.setattr(router, "_gemini_answer", fake_gemini_answer)
    monkeypatch.setattr(router, "_groq_answer", fake_groq_answer)
    monkeypatch.setattr(router, "_openai_compatible_answer", fake_openai_answer)
    monkeypatch.setattr(router, "_ollama_candidate_available", lambda _settings: __import__("asyncio").sleep(0, result=False))

    api.CHAT_RESPONSE_CACHE.clear()
    client = TestClient(api.app)
    response = client.post("/api/chat", json={
        "run_id": chat_run,
        "question": "How many orders are recorded in the dataset?",
    })

    assert response.status_code == 200, response.text
    body = response.json()
    # SQL Tier: Groq initial -> Groq 2-step self-repair -> escalated to Gemini
    assert sql_calls[0] == ("groq", None)
    assert sql_calls[1][0] == "groq" and sql_calls[1][1] is not None and "Repair step 1/2" in sql_calls[1][1]
    assert sql_calls[2][0] == "groq" and sql_calls[2][1] is not None and "Repair step 2/2" in sql_calls[2][1]
    assert sql_calls[3] == ("gemini", None)
    # Answer: Gemini initial -> Gemini 1 self-repair -> Groq 503 -> OpenAI succeeds
    assert answer_calls == [
        ("gemini", "gemini-2.5-flash"),
        ("gemini", "gemini-2.5-flash"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openai", "gpt-4o-mini"),
    ]
    assert body["provider"] == "openai"
    assert body["model"] == "gpt-4o-mini"
    assert body["active_provider_model"] == "openai:gpt-4o-mini"
    assert "2 orders" in body["answer"]


def test_cached_question_evidence_avoids_repeating_duckdb_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = 0

    def build(_path: Path, question: str):
        nonlocal calls
        calls += 1
        return {"question": question, "evidence": []}

    monkeypatch.setattr(api, "build_question_evidence", build)
    api._cached_question_evidence.cache_clear()
    first = api._cached_question_evidence("run_20261116_123456", str(tmp_path), "fp", "how many rows")
    second = api._cached_question_evidence("run_20261116_123456", str(tmp_path), "fp", "how many rows")

    assert first == second
    assert calls == 1


def test_compact_run_context_is_cached(chat_run: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    run_dir = tmp_path / chat_run
    original_builder = api.build_compact_dataset_context
    calls = 0

    def build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(api, "build_compact_dataset_context", build)
    api._cached_ask_dataset_context.cache_clear()
    args = (
        str(run_dir.parent),
        chat_run,
        str(run_dir),
        str(run_dir / "master_analytics.parquet"),
        api._parquet_fingerprint(run_dir / "master_analytics.parquet"),
        api._metadata_fingerprint(run_dir),
    )
    first = api._cached_ask_dataset_context(*args)
    second = api._cached_ask_dataset_context(*args)

    assert first == second
    assert first["estimated_tokens"] <= 2500
    assert first["sample_rows"] <= 15
    assert calls == 1


def test_unknown_api_endpoint_returns_json_not_spa_html():
    response = TestClient(api.app).get("/api/endpoint-that-does-not-exist")

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "not_found"


def test_global_exception_handler_returns_json():
    app = FastAPI()
    app.add_exception_handler(Exception, api.json_unhandled_exception)

    @app.get("/api/test")
    async def raise_error():
        raise RuntimeError("unexpected test failure")

    response = TestClient(app, raise_server_exceptions=False).get("/api/test")

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "internal_server_error"
    assert response.json()["detail"] == "An unexpected server error occurred."
    assert "RuntimeError" not in response.text


def test_top_n_result_excludes_unnamed_bucket_and_reports_exact_count_and_share():
    result = {
        "status": "ok",
        "plan": {"intent": "top_n", "top_n": 5, "dimension": "country", "title": "Top 5 Country by Revenue"},
        "rows": [
            {"country": "(null)", "Total Revenue": 999.0, "Share (%)": 99.0},
            *[
                {"country": name, "Total Revenue": float(value), "Share (%)": 10.0}
                for name, value in (("France", 50), ("Australia", 40), ("Switzerland", 30), ("Germany", 20), ("Spain", 10))
            ],
            {"country": "Italy", "Total Revenue": 5.0, "Share (%)": 1.0},
        ],
    }

    prepared = api._prepare_top_n_query_result("What are the top 5 countries with most revenue?", result)

    assert [row["country"] for row in prepared["rows"]] == ["France", "Australia", "Switzerland", "Germany", "Spain"]
    assert prepared["top_n_summary"] == {
        "requested_count": 5, "returned_count": 5, "combined_share_pct": 50.0,
    }
    answer = api._ask_result_fallback(prepared, "E1")
    assert "France" in answer and "Spain" in answer and "Italy" not in answer
    assert "50.00% combined share" in answer


def test_period_question_formats_iso_dates_and_avoids_generic_top_n_title():
    answer = "Top 10 Country by Revenue\n2011-12-09T00:00:00"
    formatted = api._format_ask_period_response(answer, "Compare monthly revenue and explain the drop")

    assert "Period comparison" in formatted
    assert "2011-12" in formatted
    assert "Top 10 Country by Revenue" not in formatted


def test_partial_period_notes_are_available_as_explicit_coverage_facts(tmp_path: Path):
    run_dir = tmp_path / "run_20261128_120000"
    run_dir.mkdir()
    (run_dir / "dashboard_payload.json").write_text(json.dumps({
        "metadata": {"caveats": [
            "Partial-period coverage: 2026-11 has observations through 2026-11-19; do not compare it with a complete month."
        ]}
    }), encoding="utf-8")

    assert api._partial_period_notes(run_dir) == [
        "Partial-period coverage: 2026-11 has observations through 2026-11-19; do not compare it with a complete month."
    ]


def test_partial_period_note_is_surfaced_for_matching_month_drop_question():
    notes = ["Partial-period coverage: 2011-12 has observations through 2011-12-09; do not compare it with a complete month."]
    evidence = {"evidence": [{"id": "E7", "label": "Observed partial-period coverage"}]}

    answer = api._surface_partial_period_note(
        "Revenue fell sharply in 2011-12 [E1].",
        "Why did revenue drop in 2011-12?",
        notes,
        evidence,
    )

    assert "2011-12 ends" not in answer
    assert "observations through 2011-12-09" in answer
    assert "[E7]" in answer


def test_partial_period_note_does_not_add_unmatched_month_caveat():
    notes = ["Partial-period coverage: 2011-12 has observations through 2011-12-09; do not compare it with a complete month."]
    answer = api._surface_partial_period_note(
        "Revenue fell in 2011-11 [E1].", "Why did revenue fall in 2011-11?", notes, {"evidence": []}
    )
    assert answer == "Revenue fell in 2011-11 [E1]."


def test_integer_identifier_formats_without_currency_or_grouping():
    from agent.chat_context import _fmt_cell

    assert _fmt_cell(17516.0, "Customer ID") == "17516"
    assert _fmt_cell(17516, "Customer ID") == "17516"


def test_verify_numeric_claims_handles_extreme_magnitudes_steps_and_non_finite():
    from decimal import Decimal
    from agent.llm import _safe_quantize_equals, verify_numeric_claims

    evidence = {
        "evidence": [{
            "id": "E1",
            "label": "Numeric edge cases",
            "facts": {
                "tiny": 0.000001,
                "huge_supported": 1e25,
                "normal": 1234.56,
            },
        }],
        "_verified_numeric_values": ["1234.56", "0.000001", "10000000000000000000000000"],
    }
    assert verify_numeric_claims("Normal total is 1,234.56 [E1].", evidence) is True
    assert verify_numeric_claims("Tiny step is 0.000001 [E1].", evidence) is True
    assert verify_numeric_claims("Huge number is 1e25 [E1].", evidence) is True
    assert _safe_quantize_equals(Decimal("1e25"), Decimal("1e25"), Decimal("1e-6")) is False
    assert _safe_quantize_equals(Decimal("NaN"), Decimal("10"), Decimal("0.01")) is False
    assert _safe_quantize_equals(Decimal("Infinity"), Decimal("10"), Decimal("0.01")) is False
    assert _safe_quantize_equals(Decimal("10.0"), Decimal("10.0"), Decimal("0")) is False


def test_llm_json_parsing_strips_fences_and_trailing_tokens():
    from agent.llm import _finalize_clean_answer, _parse_chat_json_payload

    dirty = '```json\n{"answer": "Revenue grew 12.5% cleanly [E1].", "citations": ["E1"]}\n``` trailing garbage tokens ```'
    parsed = _parse_chat_json_payload(dirty)
    assert parsed["answer"] == "Revenue grew 12.5% cleanly [E1]."
    assert _finalize_clean_answer(dirty) == "Revenue grew 12.5% cleanly [E1]."

    truncated_json = '{"answer": "Escaped \\"quoted\\" text from truncated payload [E1].", "citations": ['
    assert _finalize_clean_answer(truncated_json) == 'Escaped "quoted" text from truncated payload [E1].'


def test_validate_sql_allows_cte_comments_fences_and_trailing_semicolons():
    from agent.chat_context import validate_read_only_analytical_sql

    raw = """```sql
    -- Leading comment
    /* Block comment */
    WITH monthly AS (
        SELECT order_id, price FROM active_dataset
    )
    SELECT COUNT(*) AS cnt, SUM(price) AS total FROM monthly;
    ```"""
    validated = validate_read_only_analytical_sql(raw, allowed_tables=["active_dataset"])
    assert validated.startswith("WITH monthly AS")
    assert not validated.endswith(";")


def test_statistical_driver_question_does_not_fallback_to_unrelated_rollup():
    from agent.chat_context import plan_deterministic_analytical_sql

    columns = [
        {"name": "order_id", "type": "VARCHAR", "semantic_role": "identifier"},
        {"name": "order_status", "type": "VARCHAR", "semantic_role": "lifecycle_status"},
        {"name": "freight_value", "type": "DOUBLE", "semantic_role": "numeric_measure"},
    ]
    plan = plan_deterministic_analytical_sql(
        "Which drivers have statistically significant feature importance on freight value?",
        columns,
    )
    assert plan is None or plan.get("intent") in {
        "feature_importance_summary", "hypothesis_summary", "correlation_summary", "statistical_unavailable"
    }
    assert not (plan and plan.get("intent") == "top_n" and plan.get("dimension") == "order_status")


def test_chat_accepts_short_greeting_hi_without_running_duckdb_and_returns_3_suggestions(
    chat_run: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    import agent.chat_context as chat_ctx

    run_dir = tmp_path / chat_run
    (run_dir / "insights.csv").write_text(
        "id,category,title,finding,so_what,evidence,confidence\n"
        "INS-01,Overview,Revenue totals 70.00,Revenue sums to 70 across 2 orders,Baseline,KPI,High\n"
        "INS-02,Segment,Card dominates payments,Card share is 63.6%,Focus checkout,Seg,High\n"
        "INS-03,Trend,Peak month velocity,Strongest month,Plan promo,Trend,High\n",
        encoding="utf-8",
    )
    (run_dir / "metrics_registry.json").write_text(
        json.dumps({
            "canonical_revenue": {"label": "Net Revenue", "value": 70.0, "currency_code": "BRL", "currency_symbol": "R$"},
            "canonical_orders": {"value": 2},
            "country_shares": {"dimension": "payment_type", "values": []},
        }),
        encoding="utf-8",
    )

    def fail_if_duckdb_called(*_args, **_kwargs):
        raise AssertionError("DuckDB SQL must not execute on GREETING_OR_HELP ('hi')")

    async def fast_greeting(question, _ctx, _settings, **_kwargs):
        return {
            "answer": "Hello! Your BRL dataset covers 2 records [E1]. Pick a question to explore!",
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
        }

    monkeypatch.setattr(chat_ctx, "execute_read_only_analytical_query", fail_if_duckdb_called)
    monkeypatch.setattr(api, "route_dataset_chat", fast_greeting)
    api.CHAT_RESPONSE_CACHE.clear()

    client = TestClient(api.app)
    resp = client.post("/api/chat", json={"run_id": chat_run, "question": "hi"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["intent"] == "GREETING_OR_HELP"
    assert len(body["suggested_questions"]) == 3
    assert "BRL" in body["answer"]


def test_chat_sse_streaming_emits_stages_tokens_and_done(
    chat_run: str,
    monkeypatch: pytest.MonkeyPatch,
):
    async def mock_answer(_question, _ctx, _settings, **_kwargs):
        return {
            "answer": "Total payment value across 2 rows is 70.00 [E1].",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
        }

    monkeypatch.setattr(api, "route_dataset_chat", mock_answer)
    api.CHAT_RESPONSE_CACHE.clear()
    client = TestClient(api.app)
    with client.stream(
        "POST",
        "/api/chat",
        json={"run_id": chat_run, "question": "Total payment value?", "stream": True},
        headers={"Accept": "text/event-stream"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        raw = "".join(resp.iter_text())
    assert "event: stage" in raw
    assert "event: token" in raw
    assert "event: done" in raw
    assert "70.00" in raw


def test_currency_lock_rejects_usd_hallucination_on_brl_and_accepts_duckdb_plus_registry():
    from agent.llm import unverified_numeric_claims, verify_numeric_claims

    facts = {
        "currency": {"code": "BRL", "symbol": "R$"},
        "metrics_registry": {
            "canonical_revenue": {"label": "Net Revenue", "value": 13494400.74, "currency_code": "BRL", "currency_symbol": "R$"},
        },
        "query_result": {"rows": [{"state_total": 5163867.22, "customer_state": "SP"}]},
        "_verified_numeric_values": ["13494400.74", "5163867.22"],
    }
    assert verify_numeric_claims("Top state SP generated R$ 5,163,867.22 of R$ 13,494,400.74.", facts) is True
    assert verify_numeric_claims("Top state SP generated $5,163,867.22 USD.", facts) is False
    rejected = unverified_numeric_claims("Total was $10,038,614.14.", facts)
    assert rejected


def test_chat_intercepts_describe_show_without_failing_provider(
    chat_run: str,
    monkeypatch: pytest.MonkeyPatch,
):
    import agent.llm_router as router

    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setattr(api, "load_settings", lambda *_args, **_kwargs: Settings(_env_file=None, llm_provider="disabled"))

    async def describe_sql(_q, _ctx, _s, *, model, **_kwargs):
        return router._validated_sql_output({"sql": "```sql\nDESCRIBE active_dataset;\n```"}, model)

    async def synth(_question, context_json, _s, model=None, **_kwargs):
        ctx = json.loads(context_json)
        live = next(item for item in ctx["question_evidence"] if item["label"] == "Live DuckDB analytical query result")
        cols = [row["column_name"] for row in live["facts"]["rows"]]
        assert "order_id" in cols and "payment_value" in cols
        return f"The dataset contains columns {', '.join(cols)} [{live['id']}].", model or "llama-3.3-70b-versatile"

    monkeypatch.setattr(router, "_groq_sql", describe_sql)
    monkeypatch.setattr(router, "_groq_answer", synth)
    monkeypatch.setattr(router, "_ollama_candidate_available", lambda _s: __import__("asyncio").sleep(0, result=False))
    api.CHAT_RESPONSE_CACHE.clear()

    client = TestClient(api.app)
    resp = client.post("/api/chat", json={"run_id": chat_run, "question": "What columns exist by breakdown of active_dataset?"})
    assert resp.status_code == 200, resp.text
    assert "payment_value" in resp.json()["answer"]
