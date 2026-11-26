"""Regression tests for Data Model roles, Overview cardinality, Ask AI fuzzy/year/variation formatting, and non-merchandise SKU exclusion."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_payload import create_dashboard_payload
from agent.analyst_package.engine import analyze, compute_product_revenue
from agent.chat_context import (
    build_variation_summary_sql,
    format_deterministic_analyst_response,
    plan_deterministic_analytical_sql,
)
from agent.llm_router import deterministic_local_answer
from agent.web_dashboard import _prepare_dashboard_data
from src.analytics_guardrails import classify_column_role


def test_classify_column_role_camelcase_datetime_and_numeric_measure():
    assert classify_column_role("InvoiceDate", dtype="TIMESTAMP") == "datetime"
    assert classify_column_role("Quantity", dtype="BIGINT") == "numeric_measure"
    assert classify_column_role("Price", dtype="DOUBLE") == "numeric_measure"
    assert classify_column_role("revenue", dtype="DOUBLE") == "numeric_measure"
    assert classify_column_role("Description", dtype="VARCHAR") == "free_text"


def test_compute_product_revenue_excludes_non_merchandise_codes():
    frame = pd.DataFrame({
        "StockCode": ["22423", "DOT", "M", "POST", "BANK CHARGES", "AMAZONFEE", "CRUK", "S", "85123A"],
        "Description": [
            "REGENCY CAKESTAND 3 TIER",
            "DOTCOM POSTAGE",
            "Manual",
            "POSTAGE",
            "Bank Charges",
            "AMAZON FEE",
            "CRUK Commission",
            "SAMPLES",
            "WHITE HANGING HEART",
        ],
        "Quantity": [10, 1, 5, 2, 1, 1, 1, 1, 20],
        "Invoice": ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9"],
        "revenue": [300.0, 250.0, 200.0, 150.0, 100.0, 80.0, 50.0, 40.0, 180.0],
    })
    out = compute_product_revenue(frame, top_n=20)
    codes = set(out["StockCode"].astype(str))
    assert codes == {"22423", "85123A"}
    assert out.attrs["non_merchandise_excluded_count"] == 7
    assert out.attrs["non_merchandise_excluded_total"] == 870.0


def test_overview_and_payload_exclude_high_cardinality_text_and_add_volume_chart(tmp_path: Path):
    rows = []
    countries = ["United Kingdom", "Germany", "France", "Netherlands"]
    for i in range(120):
        rows.append({
            "Invoice": f"INV-{i // 2:04d}",
            "InvoiceDate": pd.Timestamp("2011-01-01") + pd.Timedelta(days=i % 90),
            "Country": countries[i % len(countries)],
            "Description": f"Item Variant {i}",
            "revenue": float((i % 7 + 1) * 10),
        })
    df = pd.DataFrame(rows)

    web_data = _prepare_dashboard_data(df, {"total_revenue": float(df["revenue"].sum())})
    assert "Description" not in web_data["meta"]["dimension_columns"]
    assert "Country" in web_data["meta"]["dimension_columns"]

    analysis = analyze(df)
    ctx = PackageContext(
        run_dir=tmp_path,
        run_id="run_single_dim_test",
        generated_at="2026-11-26T00:00:00Z",
        input_files=["retail.csv"],
        analysis=analysis,
        frame=df,
        safe_columns=list(df.columns),
        source_row_count=len(df),
    )
    payload = create_dashboard_payload(ctx)
    dims = [c["dimension"] for c in payload["charts"]]
    assert "description" not in dims
    assert "country" in dims
    assert any(c["key"] == "country_volume_breakdown" for c in payload["charts"])


def test_ask_ai_fuzzy_country_least_revenue_in_year_2011(tmp_path: Path):
    parquet_path = tmp_path / "retail.parquet"
    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT * FROM (VALUES
                ('United Kingdom', TIMESTAMP '2011-05-01 10:00:00', 500.0, 'ITEM A'),
                ('Germany', TIMESTAMP '2011-06-01 10:00:00', 120.0, 'ITEM B'),
                ('Malta', TIMESTAMP '2011-07-01 10:00:00', 15.0, 'ITEM C'),
                ('Spain', TIMESTAMP '2010-08-01 10:00:00', 5.0, 'ITEM D')
            ) AS t(Country, InvoiceDate, revenue, Description)
        ) TO '{parquet_path.as_posix()}' (FORMAT PARQUET)
    """)

    cols = [
        {"name": "Country", "type": "VARCHAR"},
        {"name": "InvoiceDate", "type": "TIMESTAMP"},
        {"name": "revenue", "type": "DOUBLE"},
        {"name": "Description", "type": "VARCHAR"},
    ]
    plan = plan_deterministic_analytical_sql(
        "which counties have produced least revenue in the year 2011",
        cols,
    )
    assert plan is not None
    assert plan["intent"] == "bottom_n"
    assert plan["dimension"] == "Country"
    assert "2011" in plan["sql"]

    con.execute(f"CREATE VIEW active_dataset AS SELECT * FROM read_parquet('{parquet_path.as_posix()}')")
    cur = con.execute(plan["sql"])
    result_cols = [d[0] for d in cur.description]
    rows = [dict(zip(result_cols, r)) for r in cur.fetchall()]
    assert [r["Country"] for r in rows] == ["Malta", "Germany", "United Kingdom"]

    formatted = format_deterministic_analyst_response(
        "which counties have produced least revenue in the year 2011",
        query_result={"columns": result_cols, "rows": rows},
        query_plan=plan,
        evidence_id="E1",
    )
    assert formatted is not None
    assert "Malta" in formatted
    assert "Spain" not in formatted


def test_ask_ai_variation_by_description_renders_clean_table_and_human_headers():
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE active_dataset AS
        SELECT * FROM (VALUES
            ('22423', 'REGENCY CAKESTAND', 300.0),
            ('85123A', 'HEART HOLDER', 220.0),
            ('POST', 'POSTAGE', 450.0),
            ('DOT', 'DOTCOM POSTAGE', 310.0),
            ('M', 'Manual', 200.0)
        ) AS t(StockCode, Description, revenue)
    """)
    cols = [
        {"name": "StockCode", "type": "VARCHAR"},
        {"name": "Description", "type": "VARCHAR"},
        {"name": "revenue", "type": "DOUBLE"},
    ]
    sql = build_variation_summary_sql("How does revenue vary by Description?", cols)
    assert sql is not None
    cur = con.execute(sql)
    rcols = [d[0] for d in cur.description]
    row = dict(zip(rcols, cur.fetchone()))
    assert row["entity_count"] == 5
    assert row["excluded_non_merchandise_count"] == 3
    assert row["excluded_non_merchandise_total"] == 960.0

    ctx = json.dumps({
        "question_evidence": [{
            "id": "E1",
            "label": "Live DuckDB analytical query result",
            "facts": {"rows": [row]},
        }]
    })
    answer = deterministic_local_answer("How does revenue vary by Description?", ctx)
    assert answer is not None
    assert "| Description | Records | Total Revenue | Average Revenue | Share (%) |" in answer
    assert "REGENCY CAKESTAND" in answer
    assert "| POSTAGE |" not in answer
    assert "Reconciliation Note" in answer

    single_row_formatted = format_deterministic_analyst_response(
        "What is total and average revenue?",
        query_result={
            "columns": ["total_revenue", "average_revenue"],
            "rows": [{"total_revenue": 19454747.92, "average_revenue": 19.46}],
        },
        evidence_id="E2",
    )
    assert single_row_formatted is not None
    assert "total_revenue:" not in single_row_formatted
    assert "Total Revenue" in single_row_formatted
    assert "Average Revenue" in single_row_formatted
