import json

import duckdb

from agent.llm import verify_numeric_claims
from agent.relational_analytics import build_question_evidence, infer_currency_metadata, run_hive_analytics
from agent.multi_pipeline import analyze_joined_business_metrics


def test_hive_analytics_reads_partitioned_parquet_and_measures_late_delivery(tmp_path):
    parquet_dir = tmp_path / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        """CREATE TABLE fact AS SELECT * FROM (VALUES
            ('2025-01-04'::DATE, '2025-01-03'::DATE, 1.0, 120.0, 'books', 2025),
            ('2025-01-02'::DATE, '2025-01-03'::DATE, 5.0, 80.0, 'home', 2025),
            ('2025-02-08'::DATE, '2025-02-05'::DATE, 2.0, 100.0, 'books', 2025)
        ) AS t(order_delivered_customer_date, order_estimated_delivery_date, average_review_score, gmv, category, year)"""
    )
    connection.execute(
        f"COPY fact TO '{str(parquet_dir).replace(chr(39), chr(39) * 2)}' "
        "(FORMAT PARQUET, PARTITION_BY (year), OVERWRITE true)"
    )
    connection.close()

    result = run_hive_analytics(parquet_dir, tmp_path / "run")

    assert result["executed"] is True
    assert result["kpis"]["fact_rows"] == 3
    assert result["kpis"]["delivery_late_orders"] == 2
    assert result["kpis"]["delivery_orders_with_dates"] == 3
    assert result["kpis"]["delivery_late_rate"] == 2 / 3
    assert {query["id"] for query in result["queries"]} >= {
        "fact_summary", "measure_summary", "monthly_trend", "segment_breakdown", "delivery_performance"
    }
    persisted = json.loads((tmp_path / "run" / "relational_analysis.json").read_text(encoding="utf-8"))
    assert persisted["kpis"]["fact_rows"] == 3
    assert (tmp_path / "run" / "relational_analysis.sql").is_file()


def test_hive_analytics_excludes_numeric_identifiers_from_correlation(tmp_path):
    parquet_file = tmp_path / "dataset.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        "CREATE TABLE fact AS SELECT * FROM (VALUES (1, 10, 1.0, 10.0), (2, 20, 2.0, 20.0), (3, 30, 3.0, 30.0)) "
        "AS t(order_item_id, amount, units, revenue)"
    )
    connection.execute(f"COPY fact TO '{parquet_file.as_posix()}' (FORMAT PARQUET)")
    connection.close()

    result = run_hive_analytics(parquet_file, tmp_path / "run")
    correlation = next(query for query in result["queries"] if query["id"] == "measure_correlations")
    pairs = {(row["x"], row["y"]) for row in correlation["rows"]}
    assert all("order_item_id" not in pair for pair in pairs)


def test_question_evidence_uses_dataset_aggregates_and_currency_metadata(tmp_path):
    parquet_file = tmp_path / "master_analytics.parquet"
    connection = duckdb.connect(database=":memory:")
    connection.execute(
        "CREATE TABLE fact AS SELECT * FROM (VALUES "
        "('o1', 'books', 10.0, 'BRL'), ('o1', 'books', 20.0, 'BRL'), ('o2', 'home', 50.0, 'BRL')) "
        "AS t(order_id, product_category, revenue, currency_code)"
    )
    connection.execute(f"COPY fact TO '{parquet_file.as_posix()}' (FORMAT PARQUET)")
    connection.close()

    result = build_question_evidence(parquet_file, "What is total revenue by product category?")
    summary = next(item for item in result["evidence"] if item["label"] == "Aggregate summary for revenue")
    breakdown = next(item for item in result["evidence"] if item["label"].startswith("Top aggregate groups by"))
    currency = infer_currency_metadata(parquet_file)

    assert result["row_count"] == 3
    assert summary["facts"]["total"] == 80.0
    assert result["evidence"][0]["facts"]["distinct_orders"] == 2
    assert breakdown["facts"]["dimension"] == "product_category"
    assert breakdown["facts"]["groups"][0] == {"segment": "home", "aggregate_value": 50.0, "records": 1}
    assert currency == {"code": "BRL", "locale": "pt-BR", "source": "currency_code values"}


def test_currency_and_grouped_rounding_are_validated_against_computed_evidence():
    facts = {"evidence": [{"id": "E2", "facts": {"total": 13_494_400.740012063, "orders": 96_478}}]}

    assert verify_numeric_claims("R$ 13,494,400.74 across 96,478 orders", facts, allow_rounding=True)
    assert verify_numeric_claims("R$ 13.5M", facts, allow_rounding=True)
    assert not verify_numeric_claims("R$ 13,494,400.74", facts)


def test_profit_metrics_distinguish_missing_columns_from_real_zero():
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE without_cost AS SELECT 100.0 AS revenue")
        columns = [{"name": row[0], "type": row[1]} for row in connection.execute("DESCRIBE without_cost").fetchall()]
        missing = analyze_joined_business_metrics(connection, "without_cost", columns)
        assert missing["metric_availability"]["profit"]["available"] is False
        assert missing["metric_availability"]["profit_margin_pct"]["available"] is False
        assert "profit_margin_pct" not in missing["kpis"]

        connection.execute("CREATE TABLE with_zero_profit AS SELECT 100.0 AS revenue, 0.0 AS profit")
        zero_columns = [{"name": row[0], "type": row[1]} for row in connection.execute("DESCRIBE with_zero_profit").fetchall()]
        actual_zero = analyze_joined_business_metrics(connection, "with_zero_profit", zero_columns)
        assert actual_zero["metric_availability"]["profit"]["available"] is True
        assert actual_zero["metric_availability"]["profit_margin_pct"]["available"] is True
        assert actual_zero["kpis"]["profit_margin_pct"] == 0.0
    finally:
        connection.close()
