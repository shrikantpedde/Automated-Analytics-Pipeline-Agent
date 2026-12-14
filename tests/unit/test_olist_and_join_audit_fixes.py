"""Focused regressions for full-population reporting, Olist QA, joins, and Ask AI."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd

from agent.analyst_package import MAX_ANALYSIS_ROWS, _load_frame
from agent.analyst_package.metrics_registry import _periods, build_metrics_registry
from agent.analyst_package.status_schema import enforce_deterministic_sync
from agent.chat_context import validate_read_only_analytical_sql
from agent.governance import _write_signoff, apply_qa_result
from agent.llm import verify_numeric_claims
from agent.multi_pipeline import (
    _materialize_grain_safe_join_source,
    _materialize_master_analytics_csv,
    register_sources,
    run_pipeline,
)


def test_run_pipeline_completes_with_utc_metadata(tmp_path: Path):
    source = tmp_path / "input"
    output = tmp_path / "outputs"
    source.mkdir()
    pd.DataFrame({
        "order_id": [f"o{i}" for i in range(1, 7)],
        "order_date": pd.date_range("2024-01-01", periods=6, freq="D").astype(str),
        "amount": [10.0, 12.5, 9.0, 15.0, 11.0, 13.0],
        "region": ["north", "south", "north", "west", "south", "west"],
    }).to_csv(source / "orders.csv", index=False)

    result = run_pipeline(source, output, use_ai=False)

    run_dir = Path(result["output_dir"])
    assert run_dir.is_dir()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "final_analytics_dataset.csv").is_file()


def test_enforce_deterministic_sync_reads_parquet_from_sibling_work_dir(tmp_path: Path):
    run_dir = tmp_path / "outputs" / "run_sync"
    work_dir = tmp_path / "work" / "run_sync"
    run_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)
    source = pd.DataFrame({"amount": [10.0, 20.0, 30.0]})
    parquet_path = work_dir / "master_analytics.parquet"
    source.to_parquet(parquet_path, index=False)
    (run_dir / "analysis_queries.sql").write_text(
        "SELECT SUM(amount) AS amount_sum FROM "
        "read_csv_auto('master_analytics.csv', header = true, sample_size = -1);",
        encoding="utf-8",
    )
    status = {
        "status": "completed",
        "run_id": "run_sync",
        "files": ["analyst_package_status.json"],
        "seconds": 0.0,
        "verification": {},
    }

    validated = enforce_deterministic_sync(run_dir, status)

    assert validated.sync_verification is not None
    assert validated.sync_verification["passed"] is True
    assert parquet_path.is_file()


def test_pipeline_materializes_master_analytics_from_work_parquet(tmp_path: Path):
    run_dir = tmp_path / "outputs" / "run_materialize"
    work_dir = tmp_path / "work" / "run_materialize"
    run_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)
    pd.DataFrame({"order_id": ["a", "b"], "amount": [5.0, 8.0]}).to_parquet(
        work_dir / "master_analytics.parquet", index=False,
    )

    materialized = _materialize_master_analytics_csv(run_dir)

    assert materialized == run_dir / "final_analytics_dataset.csv"
    assert pd.read_csv(materialized).to_dict("records") == [
        {"order_id": "a", "amount": 5.0},
        {"order_id": "b", "amount": 8.0},
    ]


def test_analysis_loads_more_than_31250_rows_without_sampling(tmp_path: Path):
    source = tmp_path / "orders.csv"
    pd.DataFrame({"order_id": range(31_251), "amount": range(31_251)}).to_csv(source, index=False)

    frame, sampled = _load_frame(source)

    assert MAX_ANALYSIS_ROWS >= 500_000
    assert len(frame) == 31_251
    assert sampled is False


def test_registry_resolves_hashed_customer_alias_and_eligible_order_count(tmp_path: Path):
    source = tmp_path / "master_analytics.csv"
    frame = pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "order_status": ["delivered", "shipped", "canceled"],
        "hashed_customer_id": ["c1", "c1", "c2"],
        "revenue": [10.0, 20.0, 30.0],
    })
    frame.to_csv(source, index=False)
    analysis = SimpleNamespace(
        fields=SimpleNamespace(metric="revenue", metric_agg="sum", dims=[], date=None),
        timeseries={},
        kpis=[],
    )
    context = SimpleNamespace(
        analysis=analysis,
        frame=frame,
        source_row_count=len(frame),
        data_source_path=source,
        audit={},
        currency=None,
    )

    registry = build_metrics_registry(context)

    assert registry["canonical_orders"]["value"] == 2
    assert registry["canonical_customers"]["value"] == 1
    assert registry["canonical_customers"]["source_column"] == "hashed_customer_id"


def test_grain_aware_signoff_compares_orders_and_items_separately(tmp_path: Path):
    eligible_revenue = 13_494_400.74
    reconciliation = {
        "row_counts": {
            "raw_ingested_rows": 112_650,
            "eligible_rows": 98_207,
            "duplicate_rows_removed": 0,
            "blank_rows_removed": 0,
            "sparse_rows_removed": 0,
            "business_rule_quarantined_rows": 1_234,
            "grain_counts": {
            "total_source_orders": 99_441,
            "eligible_orders": 98_207,
            "order_mart_rows": 99_441,
            "eligible_item_rows": 112_650,
            "eligible_source_items": 112_650,
            "grain_counts_status": "PASS",
            },
        },
        "metric_totals": {
            "gross_sales_value": 13_600_000.00,
            "matched_returns_value": 0.0,
            "excluded_cancelled_sales_value": 105_599.26,
            "net_revenue_value": eligible_revenue,
            "primary_revenue_value": eligible_revenue,
            "shipping_fees_manual_adjustments": 2_000_000.0,
            "returns_netted": False,
            "returns_note": "No source returns table was available.",
        },
    }

    signoff = _write_signoff(
        tmp_path, run_id="run_test", utc_timestamp="2026-12-07T00:00:00Z",
        master_rows=99_441, reconciliation=reconciliation,
    )

    assert signoff["reconciliation_status"] == "PASS"
    assert signoff["eligible_rows"] == 98_207
    assert signoff["gross_sales"] == 13_600_000.00
    assert signoff["matched_returns"] == 0.0
    assert signoff["net_revenue"] == eligible_revenue
    assert signoff["primary_revenue_value"] == eligible_revenue
    assert signoff["non_merchandise_shipping_fees"] == 2_000_000.0

    failed_reconciliation = {**reconciliation, "row_counts": {
        **reconciliation["row_counts"],
        "grain_counts": {
            **reconciliation["row_counts"]["grain_counts"], "total_source_orders": 99_440,
        },
    }}
    _write_signoff(
        tmp_path, run_id="run_test", utc_timestamp="2026-12-07T00:00:00Z",
        master_rows=99_441, reconciliation=failed_reconciliation,
    )
    qa = apply_qa_result(tmp_path, {"overall": "PASS", "checks": {"reconciliation": {"status": "PASS"}}})
    assert qa["qa_status"] == "FAIL"
    assert qa["reconciliation_status"] == "FAIL"

    incomplete_reconciliation = {**reconciliation, "row_counts": {
        **reconciliation["row_counts"],
        "grain_counts": {
            **reconciliation["row_counts"]["grain_counts"],
            "total_source_orders": None,
            "grain_counts_status": "MISSING_SOURCE_TABLES",
        },
    }}
    signoff = _write_signoff(
        tmp_path, run_id="run_test", utc_timestamp="2026-12-07T00:00:00Z",
        master_rows=99_441, reconciliation=incomplete_reconciliation,
    )
    assert signoff["reconciliation_status"] == "FAIL"
    assert "total_source_orders" in signoff["status_reason"]


def test_trailing_partial_and_low_volume_periods_are_not_latest_complete(tmp_path: Path):
    source = tmp_path / "orders.csv"
    rows = []
    for month in range(1, 9):
        rows.extend({"purchase_date": f"2018-{month:02d}-28", "revenue": 10.0, "order_status": "delivered"} for _ in range(10))
    rows.extend([
        {"purchase_date": "2018-09-02", "revenue": 145.0, "order_status": "delivered"},
        {"purchase_date": "2018-10-01", "revenue": 0.0, "order_status": "canceled"},
    ])
    frame = pd.DataFrame(rows)
    frame.to_csv(source, index=False)
    context = SimpleNamespace(
        data_source_path=source,
        frame=frame,
        analysis=SimpleNamespace(
            fields=SimpleNamespace(date="purchase_date", metric="revenue", metric_agg="sum"),
            timeseries={"grain": "M", "grain_name": "month"},
        ),
    )

    periods = _periods(context)

    status = {row["period"]: row["status"] for row in periods["values"]}
    assert status["2018-09"] == "incomplete"
    assert status["2018-10"] == "incomplete"
    october = next(row for row in periods["values"] if row["period"] == "2018-10")
    assert october["value"] == 0.0
    assert october["records"] == 0 and october["source_records"] == 1
    assert periods["latest_period"]["period"] == "2018-08"
    assert periods["latest_period"]["label"] == "2018-08 (complete)"


def test_failed_package_qa_updates_reconciliation_reports(tmp_path: Path):
    pd.DataFrame([{
        "reconciliation_status": "PASS",
        "primary_revenue_label": "Net Merchandise Revenue",
        "primary_revenue_value": 125.0,
        "status_reason": "Row counts tie out.",
    }]).to_csv(tmp_path / "metric_reconciliation_signoff.csv", index=False)
    (tmp_path / "reconciliation_report.md").write_text(
        "# Reconciliation report\n\n**Status:** ALL CHECKS PASS (4 pass, 0 fail).\n",
        encoding="utf-8",
    )
    (tmp_path / "00_README_deliverables_index.md").write_text(
        "- **Reconciliation:** ALL CHECKS PASS\n", encoding="utf-8",
    )

    result = apply_qa_result(tmp_path, {
        "overall": "FAIL",
        "checks": {"canonical_revenue_consistency": {"status": "FAIL"}},
    })

    report = (tmp_path / "reconciliation_report.md").read_text(encoding="utf-8")
    index = (tmp_path / "00_README_deliverables_index.md").read_text(encoding="utf-8")
    signoff = pd.read_csv(tmp_path / "metric_reconciliation_signoff.csv").iloc[0]
    assert result["qa_status"] == "FAIL"
    assert signoff["reconciliation_status"] == "FAIL"
    assert "ALL CHECKS PASS" not in report
    assert "signoff status: FAIL" in report
    assert "CHECKS FAIL" in index


def test_child_preaggregation_and_geolocation_deduplication_preserve_fact_grain():
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE fact_orders(order_id INTEGER, zip_code_prefix INTEGER)")
        con.execute("INSERT INTO fact_orders VALUES (1, 100), (2, 200)")
        con.execute("CREATE TABLE order_items(order_id INTEGER, item_price DOUBLE, review_score DOUBLE)")
        con.execute("INSERT INTO order_items VALUES (1, 10, 3), (1, 5, 5), (2, 8, 4)")
        _materialize_grain_safe_join_source(
            con, "order_items", "order_items_by_order",
            [
                {"name": "order_id", "type": "INTEGER"},
                {"name": "item_price", "type": "DOUBLE"},
                {"name": "review_score", "type": "DOUBLE"},
            ], ["order_id"], ['CAST(d."order_id" AS VARCHAR)'],
        )
        item_rows = con.execute(
            "SELECT COUNT(*), SUM(item_price) FILTER (WHERE order_id=1), "
            "AVG(review_score) FILTER (WHERE order_id=1) FROM order_items_by_order"
        ).fetchone()
        item_join_rows = con.execute(
            "SELECT COUNT(*) FROM fact_orders f LEFT JOIN order_items_by_order d USING(order_id)"
        ).fetchone()[0]

        con.execute("CREATE TABLE geolocation(zip_code_prefix INTEGER, latitude DOUBLE, longitude DOUBLE, city VARCHAR)")
        con.execute("INSERT INTO geolocation VALUES (100, -23.5, -46.6, 'Sao Paulo'), (100, -23.6, -46.7, 'Sao Paulo'), (200, -22.9, -43.2, 'Rio')")
        _materialize_grain_safe_join_source(
            con, "geolocation", "geolocation_by_zip",
            [
                {"name": "zip_code_prefix", "type": "INTEGER"},
                {"name": "latitude", "type": "DOUBLE"},
                {"name": "longitude", "type": "DOUBLE"},
                {"name": "city", "type": "VARCHAR"},
            ], ["zip_code_prefix"], ['CAST(d."zip_code_prefix" AS VARCHAR)'],
        )
        geo_rows = con.execute("SELECT COUNT(*) FROM geolocation_by_zip").fetchone()[0]
        geo_join_rows = con.execute(
            "SELECT COUNT(*) FROM fact_orders f LEFT JOIN geolocation_by_zip d USING(zip_code_prefix)"
        ).fetchone()[0]
    finally:
        con.close()

    assert item_rows == (2, 15.0, 4.0)
    assert item_join_rows == 2
    assert geo_rows == 2
    assert geo_join_rows == 2


def test_adjacent_temporal_csv_partitions_are_unioned(tmp_path: Path):
    first = tmp_path / "Year_2020_2021.csv"
    second = tmp_path / "Year_2021_2022.csv"
    pd.DataFrame({"invoice_id": ["a", "b"], "invoice_date": ["2020-12-01", "2021-01-02"], "amount": [10, 11]}).to_csv(first, index=False)
    pd.DataFrame({"invoice_id": ["c", "d"], "invoice_date": ["2021-12-01", "2022-01-02"], "amount": [12, 13]}).to_csv(second, index=False)
    con = duckdb.connect()
    try:
        registry, metadata, _ = register_sources(
            con, [first, second], tmp_path / "staging", return_metadata=True,
        )
        assert len(registry) == 1
        table = next(iter(registry.values()))
        assert con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 4
        combined = metadata[next(iter(registry))]
        assert combined["source_kind"] == "temporal_partition_union"
        assert combined["classification"]["action"] == "union"
    finally:
        con.close()


def test_duckdb_function_from_syntax_does_not_look_like_a_relation():
    sql = (
        "SELECT EXTRACT(YEAR FROM purchase_date) AS purchase_year, "
        "SUBSTRING(order_id FROM 1 FOR 2) AS order_prefix, "
        "TRIM(BOTH 'x' FROM order_id) AS trimmed FROM active_dataset"
    )

    assert validate_read_only_analytical_sql(sql) == sql


def test_ask_ai_accepts_rounded_derived_percentage_from_verified_values():
    facts = {"_verified_numeric_values": [100, 0.02]}

    assert verify_numeric_claims("Completion was 99.98%.", facts, allow_rounding=True)
