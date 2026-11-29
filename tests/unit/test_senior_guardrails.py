from __future__ import annotations

import json
import logging
from types import SimpleNamespace
import warnings

import duckdb
import pandas as pd

import agent.analyst_package as analyst_package
from agent import llm
from agent.llm import summarize_facts, verify_numeric_claims
from agent.analyst_package.report import _unique_insights
from agent.report_styling import _markdown_pdf, docx_report
from agent.multi_pipeline import detect_joins, quarantine_business_rule_rows
from agent.config import Settings


def test_gpt_oss_pipeline_uses_low_reasoning_and_retries_if_parameter_is_unsupported():
    for provider_name in ("groq", "openai-compatible"):
        for model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
            calls = []

            def create_completion(**request):
                calls.append(request)
                if len(calls) == 1:
                    raise TypeError("unexpected keyword argument 'reasoning_effort'")
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"insights":[]}'))])

            provider = object.__new__(llm.OpenAICompatibleProvider)
            provider.name = provider_name
            provider.is_groq = provider_name == "groq"
            provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_completion)))

            response = provider.generate("system", "user", model)

            assert response == '{"insights":[]}'
            assert calls[0]["reasoning_effort"] == "low"
            assert calls[0]["max_completion_tokens"] == 2048
            assert "reasoning_effort" not in calls[1]
            assert calls[1]["max_completion_tokens"] == 2048


def test_pipeline_narrative_removes_reasoning_blocks():
    assert llm._strip_think_blocks('<think>private reasoning 123</think>{"insights":[]}') == '{"insights":[]}'
    assert llm._strip_think_blocks('<think>unfinished private reasoning') == ""


def test_excel_detail_preview_is_bounded_but_reports_full_count(monkeypatch):
    from agent.analyst_package import excel_dashboard

    monkeypatch.setattr(excel_dashboard, "MAX_EXCEL_DATA_ROWS", 3)
    frame = pd.DataFrame({"value": range(8)})
    preview, total = excel_dashboard._excel_detail_preview(frame)

    assert preview["value"].tolist() == [0, 1, 2]
    assert total == 8


def test_relationship_discovery_requires_a_unique_dimension_key():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders (customer_id VARCHAR)")
    con.execute("INSERT INTO orders VALUES ('c1'), ('c1'), ('c2')")
    con.execute("CREATE TABLE customers (customer_id VARCHAR)")
    con.execute("INSERT INTO customers VALUES ('c1'), ('c1'), ('c2')")
    tables = {"orders": "orders", "customers": "customers"}
    profiles = {
        "orders": {"columns": [{"name": "customer_id", "type": "VARCHAR"}]},
        "customers": {"columns": [{"name": "customer_id", "type": "VARCHAR"}]},
    }
    assert detect_joins(con, "orders", tables, profiles) == []
    con.close()


def test_valid_many_to_one_key_is_discovered():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE orders (customer_id VARCHAR)")
    con.execute("INSERT INTO orders VALUES ('c1'), ('c1'), ('missing')")
    con.execute("CREATE TABLE customers (customer_id VARCHAR)")
    con.execute("INSERT INTO customers VALUES ('c1'), ('c2')")
    tables = {"orders": "orders", "customers": "customers"}
    profiles = {
        "orders": {"columns": [{"name": "customer_id", "type": "VARCHAR"}]},
        "customers": {"columns": [{"name": "customer_id", "type": "VARCHAR"}]},
    }
    found = detect_joins(con, "orders", tables, profiles)
    assert len(found) == 1
    assert found[0]["pk_unique_non_null"] is True
    assert found[0]["fk_value_coverage"] == 0.5
    con.close()


def test_business_rule_rows_are_logged_and_removed_from_analysis():
    con = duckdb.connect(":memory:")
    con.execute("""CREATE TABLE clean_orders (
        __agent_source_row__ BIGINT, order_id VARCHAR, order_date TIMESTAMP,
        delivery_date TIMESTAMP, price DOUBLE
    )""")
    con.executemany("INSERT INTO clean_orders VALUES (?, ?, ?, ?, ?)", [
        (10, "o1", "2024-01-01", "2024-01-03", 20.0),
        (11, "o2", "2024-01-04", "2024-01-03", 30.0),
        (12, "o3", "2024-01-05", "2024-01-07", 0.0),
    ])
    columns = [
        {"name": "order_id", "type": "VARCHAR"},
        {"name": "order_date", "type": "TIMESTAMP"},
        {"name": "delivery_date", "type": "TIMESTAMP"},
        {"name": "price", "type": "DOUBLE"},
    ]
    result = quarantine_business_rule_rows(con, "clean_orders", "orders", columns, domain="retail")
    remaining = con.execute("SELECT order_id FROM clean_orders ORDER BY order_id").fetchall()
    quarantined = con.execute(
        "SELECT source_row_number, quarantine_reason, CAST(source_values_json AS VARCHAR) "
        "FROM _datapilot_business_quarantine ORDER BY source_row_number"
    ).fetchall()
    assert result["rows"] == 2
    assert remaining == [("o1",)]
    assert [item[0] for item in quarantined] == [11, 12]
    assert "earlier than" in quarantined[0][1]
    assert "greater than zero" in quarantined[1][1]
    assert '"order_id":"o2"' in quarantined[0][2]
    con.close()


def test_llm_numeric_claims_must_exist_exactly_in_computed_facts():
    facts = {"revenue_growth_pct": 18.4, "orders": 1000, "ratio": 0.184}
    assert verify_numeric_claims("Revenue growth was 18.4%; orders: 1K.", facts)
    assert verify_numeric_claims("The conversion ratio is 18.4%.", facts)
    assert not verify_numeric_claims("Revenue fell by 19.4%.", facts)


def test_pipeline_prompt_compacts_nonfinite_and_large_priority_metrics_without_value_error_or_warning(caplog):
    facts = {
        "verified_kpis": {
            "total_revenue": 19_454_747.92,
            "row_count": 999_589,
            "invalid_rate": float("nan"),
            "unbounded_share": float("inf"),
        },
        "metrics": [
            {"name": f"conversion_rate_{index}", "value": index / 1000, "unit": "percent"}
            for index in range(2_000)
        ],
    }

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        with caplog.at_level("WARNING", logger="agent.llm"):
            system_prompt, user_prompt = llm.build_strategic_prompts(facts)

    assert llm.estimate_prompt_tokens(system_prompt, user_prompt) <= llm.PIPELINE_MAX_INPUT_TOKENS
    assert "19454747.92" in user_prompt
    assert "999589" in user_prompt
    assert "Pipeline prompt could not preserve verified metrics" not in caplog.text
    assert "ValueError" not in caplog.text
    assert not caught_warnings


def test_pipeline_numeric_verifier_accepts_thresholds_present_in_bounded_business_context():
    facts = {"verified_kpis": {"active_accounts": 1250}}
    _system_prompt, user_prompt = llm.build_strategic_prompts(
        facts,
        "Retention gate threshold: 80%. Observed retention: 93.6%.",
    )
    verification_facts = llm._pipeline_numeric_verification_facts(facts, user_prompt)

    assert llm.unverified_numeric_claims(
        "The retention gate is 80% and observed retention is 93.6%.",
        verification_facts,
    ) == []
    assert llm.unverified_numeric_claims(
        "The retention gate is 80%, and retention was 77.7%.",
        verification_facts,
    ) == ["77.7%"]


def test_llm_does_not_accept_unrelated_numeric_value_as_acquisition_cost_evidence():
    facts = {"revenue_growth_pct": 12.0, "orders": 1000}
    assert not verify_numeric_claims("Customer acquisition costs decreased by 12%.", facts)
    assert verify_numeric_claims(
        "Customer acquisition cost decreased by 12%.",
        {"customer_acquisition_cost_change_pct": 12.0},
    )


def test_inline_markdown_is_rendered_instead_of_leaking_delimiters(tmp_path):
    target = tmp_path / "report.docx"
    docx_report(target, "Report", ["**Revenue:** 12.3%", "*Note* and `field_name`"])
    from docx import Document

    paragraphs = Document(target).paragraphs
    assert paragraphs[1].text == "Revenue: 12.3%"
    assert paragraphs[1].runs[0].bold
    assert paragraphs[2].text == "Note and field_name"
    assert paragraphs[2].runs[0].italic
    assert "**" not in _markdown_pdf("**Revenue:** 12.3%")


def test_report_insights_are_deduplicated_by_finding():
    rows = [
        {"title": "Revenue grew", "finding": "Sales rose by 12% on the latest day."},
        {"title": "Repeated insight", "finding": "Sales rose by 12% on the latest day!"},
        {"title": "Orders", "finding": "Orders were 200."},
    ]
    assert [item["title"] for item in _unique_insights(rows)] == ["Revenue grew", "Orders"]


def test_llm_summary_falls_back_if_a_numeric_claim_is_unverified(monkeypatch):
    monkeypatch.setattr("agent.llm._generate", lambda _client, _system, _user, _model: "Revenue grew by 91.7%.")
    result = summarize_facts(
        {"revenue_growth_pct": 18.4},
        Settings(llm_provider="openai-compatible", llm_model="test"),
        "Computed revenue growth is 18.4%.",
    )
    assert result.status == "fallback"
    assert result.provider == "rules"
    assert result.error_code == "numeric_claim_unverified"
    assert result.text == "Computed revenue growth is 18.4%."


def test_pipeline_verifies_prompted_ratio_percentages_and_list_ordinals_but_rejects_fabrication(monkeypatch):
    class FakeProvider:
        name = "openai-compatible"

    facts = {
        "verified_kpis": {"group_a_ratio": 0.6908, "group_b_ratio": 0.2149, "group_c_ratio": 0.8557},
        "summary": {"unmatched_count": 0},
    }
    grounded = json.dumps({"insights": [{
        "executive_headline": "1. Group A represents 69.08% of the verified share.",
        "observation": "3. Group B measures 21.49%, while Group C measures 85.57%.",
        "financial_impact": "The verified unmatched count is 0 records.",
        "actionable_recommendation": "Review the identified groups using their verified shares.",
        "statistical_proof": "Deterministic descriptive metrics from the supplied run facts.",
        "data_caveats": ["The shares are descriptive ratios from this run."],
    }]})
    fabricated = json.dumps({"insights": [{
        "executive_headline": "1. Group A represents 69.08% of the verified share.",
        "observation": "3. Group B measures 21.49%, while Group C measures 85.57%; a fourth is 42.5%.",
        "financial_impact": "The verified unmatched count is 0 records.",
        "actionable_recommendation": "Review the identified groups using their verified shares.",
        "statistical_proof": "Deterministic descriptive metrics from the supplied run facts.",
        "data_caveats": ["The shares are descriptive ratios from this run."],
    }]})
    responses = iter((grounded, fabricated))
    monkeypatch.setattr(llm, "_provider", lambda _settings: FakeProvider())
    monkeypatch.setattr(llm, "_generate", lambda *_args: next(responses))
    settings = Settings(llm_provider="openai-compatible", llm_model="test")

    accepted = summarize_facts(facts, settings, "Verified deterministic fallback.")
    rejected = summarize_facts(facts, settings, "Verified deterministic fallback.")

    assert accepted.status == "ok"
    assert "69.08%" in accepted.text and "21.49%" in accepted.text and "85.57%" in accepted.text
    assert rejected.status == "fallback"
    assert rejected.error_code == "numeric_claim_unverified"
    assert rejected.text == "Verified deterministic fallback."


def test_pipeline_summary_falls_back_on_gemini_service_unavailable(monkeypatch):
    class GeminiUnavailable(Exception):
        code = 503
        status = "UNAVAILABLE"
        message = "Service temporarily unavailable."

    class FakeGemini:
        name = "gemini"

        def generate(self, *_args):
            raise GeminiUnavailable(self.message)

    monkeypatch.setattr("agent.llm._provider", lambda _settings: FakeGemini())
    result = summarize_facts(
        {"revenue_total": 42.0},
        Settings(llm_provider="gemini", llm_model="gemini-3.8-flash", gemini_api_key="configured"),
        "Verified revenue total: 42.00.",
    )

    assert result.status == "fallback"
    assert result.provider == "rules"
    assert result.text == "Verified revenue total: 42.00."


def test_pipeline_deterministic_fallback_is_logged_at_info_not_warning(monkeypatch, caplog):
    from agent import llm_router

    candidate = llm_router.ProviderModelCandidate(
        provider="groq", api_key="test-key", model="openai/gpt-oss-20b",
    )

    class BrokenProvider:
        name = "groq"

        def generate(self, *_args):
            raise RuntimeError("simulated provider outage")

    monkeypatch.setattr(llm_router, "provider_model_candidates", lambda _settings: [candidate])
    monkeypatch.setattr(llm_router, "provider_model_cooling", lambda _candidate: False)
    monkeypatch.setattr(llm_router, "cool_provider_candidate", lambda *_args: 0)
    monkeypatch.setattr(llm, "_provider", lambda _settings: BrokenProvider())
    caplog.set_level(logging.INFO, logger="agent.llm")

    result = summarize_facts(
        {"verified_kpis": {"revenue_total": 42}},
        Settings(llm_provider="groq", groq_api_key="configured"),
        "Verified revenue total is 42.",
    )

    fallback_message = "All configured pipeline LLM provider candidates failed or were cooling down; using deterministic insights."
    assert result.status == "fallback"
    assert any(record.message == fallback_message and record.levelno == logging.INFO for record in caplog.records)
    assert not any(record.message == fallback_message and record.levelno >= logging.WARNING for record in caplog.records)


def test_large_analysis_csv_is_sampled_with_exact_source_count(tmp_path, monkeypatch):
    source = tmp_path / "events.csv"
    pd.DataFrame({
        "event_id": range(40), "amount": range(40),
        "review_comment_message": ["A long free text comment" * 100] * 40,
    }).to_csv(source, index=False)
    monkeypatch.setattr(analyst_package, "MAX_ANALYSIS_ROWS", 10)
    frame, sampled = analyst_package._load_frame(source)
    repeat, repeat_sampled = analyst_package._load_frame(source)
    assert sampled and repeat_sampled
    assert len(frame) == len(repeat) == 10
    assert frame.attrs["source_row_count"] == 40
    assert "review_comment_message" not in frame.columns
    pd.testing.assert_frame_equal(frame, repeat)
