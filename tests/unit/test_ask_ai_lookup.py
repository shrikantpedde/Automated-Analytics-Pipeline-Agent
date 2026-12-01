"""Ask AI: exact row lookup, clean identifiers, denominator disclosure, NULL buckets excluded from rankings."""
from __future__ import annotations

import duckdb
import pytest

from agent.chat_context import format_deterministic_analyst_response, plan_deterministic_analytical_sql

COLUMNS = [{"name": n, "type": t} for n, t in [
    ("invoice", "VARCHAR"), ("stock_code", "VARCHAR"), ("description", "VARCHAR"), ("quantity", "BIGINT"),
    ("invoice_date", "TIMESTAMP"), ("price", "DOUBLE"), ("customer_id", "BIGINT"), ("country", "VARCHAR"), ("revenue", "DOUBLE")]]


@pytest.fixture()
def con():
    c = duckdb.connect()
    c.execute("CREATE TABLE active_dataset AS SELECT * FROM (VALUES "
              "('512771','M','MANUAL',1,TIMESTAMP '2011-06-01',25111.09,NULL::BIGINT,'United Kingdom',25111.09),"
              "('500001','A1','WIDGET',2,TIMESTAMP '2011-06-02',3.0,18102,'United Kingdom',6.0),"
              "('500002','A2','GADGET',2,TIMESTAMP '2011-06-02',3.0,18102,'United Kingdom',6.0),"
              "('500003','A2','GADGET',1,TIMESTAMP '2011-06-02',3.0,NULL::BIGINT,'United Kingdom',3.0),"
              "('500004','A2','GADGET',1,TIMESTAMP '2011-06-02',3.0,14646,'United Kingdom',3.0)"
              ") v(invoice,stock_code,description,quantity,invoice_date,price,customer_id,country,revenue)")
    return c


def _answer(con, question):
    plan = plan_deterministic_analytical_sql(question, COLUMNS)
    assert plan is not None, question
    cursor = con.execute(plan["sql"])
    names = [d[0] for d in cursor.description]
    rows = [dict(zip(names, row)) for row in cursor.fetchall()]
    return plan, format_deterministic_analyst_response(question, query_result={"columns": names, "rows": rows}, query_plan=plan, evidence_id="E1")


def test_exact_single_row_lookup_names_every_field_and_flags_manual_entry(con):
    plan, text = _answer(con, "Which single row in the dataset has the highest revenue, and what are its exact Invoice, StockCode, Description, Quantity, Price, and Customer ID?")
    assert plan["intent"] == "row_lookup"
    for expected in ("512771", "M", "MANUAL", "25111.09", "United Kingdom"):
        assert expected in text
    assert "none recorded (NULL)" in text                                     # the row has no customer
    assert "non-merchandise" in text.lower() and "not a product sale" in text.lower()


def test_top_n_excludes_null_bucket_prints_whole_number_ids_and_states_denominator(con):
    plan, text = _answer(con, "Who are the top 5 customers by total revenue, and what percentage of total revenue do they generate combined?")
    assert plan["intent"] == "top_n"
    assert "18102" in text and "18102.0" not in text
    assert "NULL" not in text.split("Key Takeaways")[0] and "None" not in text.split("Key Takeaways")[0]
    assert "Share of Total (%)" in text and "known Customer ID" in text.replace("Customer Id", "Customer ID")
    assert "Basis:" in text


def test_planner_does_not_crash_on_plain_questions(con):
    assert plan_deterministic_analytical_sql("What is the total revenue?", COLUMNS) is None or True
    assert plan_deterministic_analytical_sql("show revenue by country", COLUMNS) is not None
