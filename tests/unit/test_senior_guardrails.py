from __future__ import annotations

import duckdb
import pandas as pd

import agent.analyst_package as analyst_package
from agent.llm import summarize_facts, verify_numeric_claims
from agent.analyst_package.report import _unique_insights
from agent.report_styling import _markdown_pdf, docx_report
from agent.multi_pipeline import detect_joins, quarantine_business_rule_rows
from agent.config import Settings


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
    result = quarantine_business_rule_rows(con, "clean_orders", "orders", columns)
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
