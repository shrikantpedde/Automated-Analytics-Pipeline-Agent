"""Regression coverage for the universal dataset audit defects."""
from __future__ import annotations

import json
import time
import zipfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest


def test_zero_byte_csv_is_actionable_and_header_only_csv_is_valid(tmp_path: Path):
    from agent.ingest import _read_csv

    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        _read_csv(empty)

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("sensor_id,reading\n", encoding="utf-8")
    frame, metadata = _read_csv(header_only)
    assert frame.empty
    assert list(frame.columns) == ["sensor_id", "reading"]
    assert metadata["encoding"]


def test_numeric_only_package_writes_category_tables_and_passes_qa(tmp_path: Path):
    from agent.analyst_package import build_analyst_package
    from agent.semantic_profile import profile_dataset

    frame = pd.DataFrame({
        "observed_at": pd.date_range("2021-01-01", periods=80, freq="D"),
        "temperature_c": np.linspace(19.25, 28.75, 80),
        "voltage_v": np.linspace(3.0, 3.8, 80),
    })
    frame.to_csv(tmp_path / "master_analytics.csv", index=False)
    profile = profile_dataset(frame, source_name="sensors").to_dict()
    quality = {
        "sensors": {
            "raw_rows": len(frame), "cleaned_rows": len(frame), "data_columns": list(frame.columns),
            "before_null_counts": {column: 0 for column in frame.columns},
            "after_null_counts": {column: 0 for column in frame.columns},
            "retention": 1.0, "timestamp_checks": [], "numeric_cast_checks": [],
            "nonfinite_numeric_checks": [], "value_standardizations": [],
        }
    }

    status = build_analyst_package(
        tmp_path,
        run_id="numeric-sensors",
        input_files=["sensors.csv"],
        quality=quality,
        profiles={"sensors": profile},
        fact_table="sensors",
        hints={"date": "observed_at", "metric": "temperature_c"},
        business_warnings=[
            "Sensor calibration bounds are not present in the source schema.",
            "Sensor location metadata is not present in the source schema.",
            "Sensor maintenance metadata is not present in the source schema.",
        ],
    )

    qa = json.loads((tmp_path / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert status["status"] in {"ok", "completed", "partial"}
    assert qa["overall"] == "PASS"
    for filename in ("category_revenue.csv", "category_performance.csv"):
        result = pd.read_csv(tmp_path / filename)
        assert list(result.columns) == ["segment", "records", "Total", "Average", "share", "dataset_dimension", "metric"]
        assert result.loc[0, "records"] == 80


def test_csv_encoding_detection_finds_late_cp1252_bytes(tmp_path: Path):
    from agent.ingest import _read_csv

    source = tmp_path / "late_cp1252.csv"
    source.write_bytes(b"id,value\n1," + (b"a" * 70_000) + b"\xe9\n")
    frame, metadata = _read_csv(source)

    assert frame.loc[0, "value"].endswith("\u00e9")
    assert metadata["encoding"] in {"cp1252", "latin-1", "iso8859-1"}


def test_clinical_measurements_do_not_imply_currency_percent_or_identifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from agent.currency import currency_from_dominant_country, dashboard_currency
    from agent.semantic_profile import profile_dataset
    from src.analytics_guardrails import classify_column_role

    source = tmp_path / "clinical.parquet"
    clinical = pd.DataFrame({
        "country": ["US"] * 60,
        "heart_rate": np.linspace(55.1, 114.8, 60),
        "glucose_mg_dl": np.linspace(70.25, 129.75, 60),
    })
    clinical.to_parquet(source, index=False)
    profile = profile_dataset(clinical)
    heart = next(column for column in profile.columns if column.name == "heart_rate")
    glucose = next(column for column in profile.columns if column.name == "glucose_mg_dl")

    assert currency_from_dominant_country(source) is None
    monkeypatch.delenv("DATAPILOT_CURRENCY", raising=False)
    assert dashboard_currency(None)["code"] == ""
    assert heart.unit != "percent"
    assert heart.semantic_role != "measure_ratio_or_rate"
    assert glucose.role == "metric"
    assert glucose.semantic_role != "identifier"
    assert classify_column_role("glucose_mg_dl", clinical["glucose_mg_dl"].tolist(), "DOUBLE") == "numeric_measure"


def test_foreign_key_to_id_join_normalizes_trimmed_numeric_text_safely():
    from agent.multi_pipeline import detect_joins

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sales (customer_id VARCHAR, amount DOUBLE)")
        con.executemany("INSERT INTO sales VALUES (?, ?)", [(" 001 ", 5.0), ("002", 7.0), ("002", 9.0), ("999", 2.0)])
        con.execute("CREATE TABLE customers (id BIGINT, name VARCHAR)")
        con.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Ada"), (2, "Lin"), (3, "Grace")])
        tables = {"sales": "sales", "customers": "customers"}
        profiles = {
            "sales": {"columns": [{"name": "customer_id", "type": "VARCHAR"}, {"name": "amount", "type": "DOUBLE"}]},
            "customers": {"columns": [{"name": "id", "type": "BIGINT"}, {"name": "name", "type": "VARCHAR"}]},
        }
        found = detect_joins(con, "sales", tables, profiles)
        assert len(found) == 1
        assert found[0]["fact_column"] == "customer_id"
        assert found[0]["dimension_column"] == "id"
        assert found[0]["join_allowed"] is True
        assert found[0]["fk_value_coverage"] == pytest.approx(2 / 3, abs=0.0005)
    finally:
        con.close()


def test_composite_key_is_discovered_when_each_component_is_non_unique():
    from agent.multi_pipeline import detect_joins

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sales (tenant_id INTEGER, customer_id VARCHAR, amount DOUBLE)")
        con.executemany("INSERT INTO sales VALUES (?, ?, ?)", [(1, "01", 5.0), (1, "02", 7.0), (2, "01", 9.0)])
        con.execute("CREATE TABLE customers (tenant_id INTEGER, id INTEGER, name VARCHAR)")
        con.executemany("INSERT INTO customers VALUES (?, ?, ?)", [(1, 1, "Ada"), (1, 2, "Lin"), (2, 1, "Grace")])
        tables = {"sales": "sales", "customers": "customers"}
        profiles = {
            "sales": {"columns": [{"name": "tenant_id", "type": "INTEGER"}, {"name": "customer_id", "type": "VARCHAR"}, {"name": "amount", "type": "DOUBLE"}]},
            "customers": {"columns": [{"name": "tenant_id", "type": "INTEGER"}, {"name": "id", "type": "INTEGER"}, {"name": "name", "type": "VARCHAR"}]},
        }
        found = detect_joins(con, "sales", tables, profiles)
        composite = next(item for item in found if len(item.get("fact_columns", [])) == 2)
        assert composite["fact_columns"] == ["tenant_id", "customer_id"]
        assert composite["dimension_columns"] == ["tenant_id", "id"]
        assert composite["join_allowed"] is True
        assert composite["fk_value_coverage"] == 1.0
    finally:
        con.close()


def test_nested_zip_extracts_inner_csv_and_ignores_os_metadata(tmp_path: Path):
    from agent.api import _extract_zip_tree

    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w") as archive:
        archive.writestr("data/readings.csv", "id,value\n1,4\n")
        archive.writestr("__MACOSX/._readings.csv", "junk")
        archive.writestr("data/.DS_Store", "junk")
        archive.writestr("data/Thumbs.db", "junk")
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.write(inner, "nested/inner.zip")
        archive.writestr("__MACOSX/._outer.csv", "junk")

    output = tmp_path / "extracted"
    output.mkdir()
    paths = _extract_zip_tree(outer, output, "outer", max_depth=2)

    assert len(paths) == 1
    assert paths[0].read_text(encoding="utf-8") == "id,value\n1,4\n"
    assert not list(output.rglob(".DS_Store"))
    assert not list(output.rglob("Thumbs.db"))
    assert not list(output.rglob("._*"))


def test_numeric_unix_epoch_is_parsed_and_audit_counts_are_measured():
    from agent.multi_pipeline import make_clean_table

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE raw (__agent_source_row__ BIGINT, event_date DOUBLE, reading DOUBLE)")
        con.executemany("INSERT INTO raw VALUES (?, ?, ?)", [(1, 1733412000, 60.0), (2, 1733412000, 61.0), (3, 1e20, 62.0)])
        quality = make_clean_table(con, "raw", "clean")
        parsed, invalid = con.execute("SELECT COUNT(event_date), COUNT(*) FILTER (WHERE event_date IS NULL) FROM clean").fetchone()
        audit = next(item for item in quality["timestamp_checks"] if item["column"] == "event_date")
        value = con.execute("SELECT CAST(event_date AS DATE) FROM clean ORDER BY __agent_source_row__ LIMIT 1").fetchone()[0]

        assert value.isoformat() == "2024-12-05"
        assert parsed == 2 and invalid == 1
        assert audit["nonempty_values"] == 3
        assert audit["parsed_values"] == 2
        assert audit["invalid_values"] == 1
        assert audit["parse_ratio"] == pytest.approx(2 / 3, abs=0.00001)
    finally:
        con.close()


def test_ask_catalog_exposes_secondary_table_schema_and_queries_it(tmp_path: Path):
    from agent.api import _ask_dataset_sources
    from agent.chat_context import build_compact_dataset_context, execute_read_only_analytical_query

    primary = pd.DataFrame({"order_id": [1, 2], "amount": [5.0, 7.0]})
    customers = pd.DataFrame({"id": [10, 11], "segment": ["A", "B"]})
    primary.to_parquet(tmp_path / "master_analytics.parquet", index=False)
    customers.to_csv(tmp_path / "cleaned_customers.csv", index=False)
    sources = _ask_dataset_sources(tmp_path)
    assert "customers" in sources

    context = build_compact_dataset_context(sources)
    table_names = {table["name"] for table in context["query_schema"]["tables"]}
    assert {"active_dataset", "customers"}.issubset(table_names)
    result = execute_read_only_analytical_query(
        sources,
        "SELECT COUNT(*) AS customer_rows FROM customers",
        columns=context["query_schema"]["columns"],
        table_schemas=context["query_schema"]["tables"],
    )
    assert result["rows"] == [{"customer_rows": 2}]


def test_dashboard_json_and_api_responses_sanitize_nonfinite_numbers(tmp_path: Path):
    from agent import api
    from agent.analyst_package.dashboard_html import _safe_json
    from agent.analyst_package.engine import as_jsonable

    payload = {
        "nan": float("nan"), "positive": float("inf"), "negative": -float("inf"),
        "numpy_nan": np.float32("nan"), "nested": [np.float64("inf")],
        "array": np.array([np.nan, np.inf]), "pandas_na": pd.NA, "pandas_nat": pd.NaT,
        "decimal_nan": Decimal("NaN"),
    }
    encoded = _safe_json(payload)
    expected = {
        "nan": None, "positive": None, "negative": None, "numpy_nan": None, "nested": [None],
        "array": [None, None], "pandas_na": None, "pandas_nat": None, "decimal_nan": None,
    }
    assert json.loads(encoded) == expected
    response = api.JSONResponse(payload)
    assert json.loads(response.body) == expected
    assert b"NaN" not in response.body and b"Infinity" not in response.body
    assert json.dumps(as_jsonable(payload), allow_nan=False)


def test_wide_presentation_skips_high_cardinality_and_caps_record_bytes():
    from agent.analyst_package.dashboard_payload import _bounded_records
    from agent.analyst_package.presentation import presentation_columns

    rows = 1_200
    data = {
        "amount": np.linspace(1.0, 1_200.0, rows),
        "event_time": pd.date_range("2025-01-01", periods=rows, freq="min"),
        "channel": ["web", "store", "partner"] * (rows // 3),
        "request_url": [f"https://example.test/path/{index}" for index in range(rows)],
    }
    data.update({f"feature_{index:02d}": np.arange(rows, dtype=np.float64) + 0.25 for index in range(40)})
    frame = pd.DataFrame(data)
    fields = SimpleNamespace(
        metric="amount", date="event_time", dims=["channel", "request_url"],
        entity=None, order=None, measures=["amount"], secondary=[],
    )
    columns = presentation_columns(frame, list(frame.columns), fields)
    assert len(columns) == 30
    assert {"amount", "event_time", "channel"}.issubset(columns)
    assert "request_url" not in columns

    key_map = {column: column for column in columns}
    records = _bounded_records(frame, columns, key_map, max_records=rows, max_bytes=2_000)
    encoded = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assert len(encoded) <= 2_000
    assert len(records) < rows


def test_ask_timeout_covers_schema_and_session_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from agent import chat_context

    source = tmp_path / "source.parquet"
    pd.DataFrame({"value": [1]}).to_parquet(source, index=False)
    state = {"interrupted": False}

    class SlowConnection:
        def execute(self, sql: str):
            if sql.startswith("DESCRIBE"):
                time.sleep(0.04)
                return self
            if state["interrupted"]:
                raise duckdb.InterruptException("interrupted")
            return self

        def fetchall(self):
            return [("value", "BIGINT")]

        def interrupt(self):
            state["interrupted"] = True

        def close(self):
            return None

    monkeypatch.setattr(chat_context.duckdb, "connect", lambda **_kwargs: SlowConnection())
    with pytest.raises(TimeoutError, match="deadline"):
        chat_context.execute_read_only_analytical_query(
            source,
            "SELECT COUNT(*) FROM active_dataset",
            timeout_seconds=0.01,
        )
    assert state["interrupted"] is True


def test_constrained_container_caps_duckdb_and_configures_disk_spill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from agent import config

    monkeypatch.setattr(config, "available_memory_bytes", lambda: 512 * 1024 * 1024)

    assert config.is_constrained_container()
    assert config.default_duckdb_memory_limit() == "256MB"
    assert config.effective_duckdb_memory_limit("2GB") == "256MB"
    assert config.effective_duckdb_memory_limit("160MB") == "160MB"
    duckdb_config = config.duckdb_connection_config("2GB", temp_directory=tmp_path / "spill")
    assert duckdb_config == {
        "memory_limit": "256MB",
        "temp_directory": str((tmp_path / "spill").resolve()),
    }


def test_constrained_row_preflight_counts_multiline_csv_and_returns_actionable_413(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi import HTTPException
    from agent import api

    source = tmp_path / "reviews.csv"
    source.write_text('review_id,review\n1,"first line\nsecond line"\n2,"another review"\n', encoding="utf-8")
    monkeypatch.setattr(api, "is_constrained_container", lambda: True)
    monkeypatch.setattr(api, "CONSTRAINED_MAX_DATASET_ROWS", 1)

    assert api._count_dataset_rows(source, 10) == 2
    with pytest.raises(HTTPException) as failure:
        api._validate_constrained_dataset(tmp_path)

    assert failure.value.status_code == 413
    assert "100,000 data rows" in failure.value.detail
    assert "Split the dataset or deploy on a larger-memory container" in failure.value.detail


def test_informational_sample_count_difference_does_not_fail_reconciliation(tmp_path: Path):
    from agent.analyst_package.docs import reconcile
    from agent.analyst_package.qa_gate import _check_reconciliation

    frame = pd.DataFrame({"category": ["a", "b", "c"]})
    context = SimpleNamespace(
        analysis=SimpleNamespace(
            fields=SimpleNamespace(metric=None, dims=[]), sampled=True,
            timeseries={}, segments=[], kpis=[], customers={},
        ),
        frame=frame,
        audit={"eligibility": {
            "analysis_rows_loaded": 3,
            "eligible_rows_analyzed": 100,
            "total_ingested_rows": 100,
            "quarantined_rows": 0,
        }},
        cohort_rfm={},
        table_rows={},
        fact_table="source",
    )
    context.reconciliation = reconcile(context, fact_clean_rows=100)
    sample_check = next(row for row in context.reconciliation if row["check"] == "Rows in analysis sample vs pipeline source")

    assert sample_check["difference"] == -97
    assert sample_check["status"] == "INFO"

    (tmp_path / "analysis_summary.json").write_text(json.dumps({"kpis": []}), encoding="utf-8")
    pd.DataFrame(context.reconciliation).to_csv(tmp_path / "reconciliation_report.csv", index=False)
    assert _check_reconciliation(tmp_path, frame, context) == []


def test_country_share_registry_omits_non_additive_measure_shares():
    from agent.analyst_package.metrics_registry import build_metrics_registry

    context = SimpleNamespace(
        frame=pd.DataFrame({"country": ["US", "US", "CA"], "heart_rate": [60.0, 80.0, 70.0]}),
        analysis=SimpleNamespace(
            fields=SimpleNamespace(metric="heart_rate", dims=["country"], metric_agg="mean"),
            kpis=[], timeseries={},
        ),
        audit={"dataset_reconciliation": {"metric_totals": {
            "primary_revenue_label": "Average heart rate",
            "primary_revenue_value": 70.0,
            "metric_column": "heart_rate",
        }}},
        currency=None,
    )

    country_shares = build_metrics_registry(context)["country_shares"]

    assert country_shares["dimension"] == "country"
    assert country_shares["values"] == []
    assert country_shares["reconciles"] is None


def test_dashboard_trend_preserves_missing_registry_period_values(tmp_path: Path):
    from agent.analyst_package.context import PackageContext
    from agent.analyst_package.dashboard_payload import create_dashboard_payload
    from agent.analyst_package.engine import analyze
    from agent.analyst_package.qa_gate import _check_dashboard_registry_artifacts

    frame = pd.DataFrame({
        "observed_at": pd.to_datetime(["2024-01-15", "2024-02-15"]),
        "reading": [12.5, np.nan],
    })
    analysis = analyze(frame, hints={"metric": "reading"})
    analysis.fields.date = "observed_at"
    analysis.fields.metric = "reading"
    analysis.fields.metric_agg = "sum"
    periods = pd.PeriodIndex(["2024-01", "2024-02"], freq="M")
    analysis.timeseries = {
        "available": True, "grain": "M", "grain_name": "Month",
        "series": pd.DataFrame({"value": [12.5, np.nan], "partial": [False, False]}, index=periods),
    }
    context = PackageContext(
        run_dir=tmp_path, run_id="missing-period-value", generated_at="2026-12-06T00:00:00Z",
        input_files=["sensor.csv"], analysis=analysis,
        frame=frame, safe_columns=list(frame.columns), source_row_count=len(frame),
    )
    context.metrics_registry = {
        "version": 1,
        "canonical_revenue": {"label": "Reading", "value": 12.5, "aggregation": "sum"},
        "country_shares": {"dimension": None, "denominator": 12.5, "values": [], "reconciles": None},
        "periods": {"grain": "Month", "values": [
            {"period": "2024-01", "label": "2024-01", "value": 12.5, "status": "complete"},
            {"period": "2024-02", "label": "2024-02", "value": None, "status": "complete"},
        ]},
        "revenue_bridge": {"steps": [], "foots": False, "difference": None},
    }

    payload = create_dashboard_payload(context)
    trend = next(chart for chart in payload["charts"] if chart["key"] == "metric_trend")
    issues: list[str] = []
    _check_dashboard_registry_artifacts(payload, context.metrics_registry, issues)

    assert trend["values"] == [12.5, None]
    assert issues == []
    assert json.dumps(payload, allow_nan=False)


def test_sampled_country_segment_uses_full_registry_population():
    from agent.analyst_package.docs import reconcile
    from agent.analyst_package.metrics_registry import apply_country_shares_to_segments

    frame = pd.DataFrame({"country": ["United States", "United States"], "revenue": [10.0, 10.0]})
    full_segment = pd.DataFrame(
        {"records": [2], "value": [20.0], "share": [1.0], "cum_share": [1.0], "avg_per_record": [10.0]},
        index=pd.Index(["United States"], name="country"),
    )
    analysis = SimpleNamespace(
        fields=SimpleNamespace(metric="revenue", metric_agg="sum", date=None),
        timeseries={"available": False}, segments=[{"dim": "country", "full": full_segment}],
        kpis=[], customers={"available": False},
    )
    registry = {
        "canonical_revenue": {"value": 100.0},
        "country_shares": {
            "dimension": "country", "denominator": 100.0, "grouped_total": 100.0,
            "reconciled_total": 100.0, "reconciliation_adjustments": [], "reconciles": True,
            "values": [
                {"label": "United States", "value": 20.0, "share_pct": 20.0, "records": 2},
                {"label": "Canada", "value": 30.0, "share_pct": 30.0, "records": 3},
                {"label": "United Kingdom", "value": 50.0, "share_pct": 50.0, "records": 5},
            ],
        },
    }
    context = SimpleNamespace(
        analysis=analysis, frame=frame, audit={}, cohort_rfm={}, metrics_registry=registry,
        table_rows={}, fact_table="sales", domain="",
    )

    apply_country_shares_to_segments(analysis, registry)
    checks = reconcile(context, fact_clean_rows=None)
    country_check = next(row for row in checks if row["check"] == "Segments by country sum to full-population country total")

    assert set(analysis.segments[0]["full"].index) == {"United States", "Canada", "United Kingdom"}
    assert analysis.segments[0]["full"]["records"].sum() == 10
    assert country_check["expected"] == 100.0
    assert country_check["actual"] == 100.0
    assert country_check["status"] == "PASS"


def test_product_revenue_reconciles_against_canonical_full_population(tmp_path: Path):
    from agent.analyst_package.qa_gate import _check_reconciliation

    (tmp_path / "analysis_summary.json").write_text(json.dumps({"kpis": [
        {"key": "total_gmv", "name": "Total GMV", "value": 20.0, "definition": "sum of revenue", "source_columns": ["revenue"]}
    ]}), encoding="utf-8")
    pd.DataFrame({"Total Revenue": [60.0]}).to_csv(tmp_path / "product_revenue.csv", index=False)
    context = SimpleNamespace(
        reconciliation=[], metrics_registry={"canonical_revenue": {"value": 100.0}},
        analysis=SimpleNamespace(fields=SimpleNamespace(metric="revenue", metric_agg="sum", order=None)),
    )

    assert _check_reconciliation(tmp_path, pd.DataFrame({"revenue": [20.0]}), context) == []

    pd.DataFrame({"Total Revenue": [102.0]}).to_csv(tmp_path / "product_revenue.csv", index=False)
    issues = _check_reconciliation(tmp_path, pd.DataFrame({"revenue": [20.0]}), context)
    assert any("exceeds canonical revenue 100.00" in issue for issue in issues)


def test_ledger_account_codes_keep_leading_zeroes_and_epoch_dates(tmp_path: Path):
    from agent.format_ingest import csv_identifier_type_overrides
    from agent.multi_pipeline import make_clean_table

    source = tmp_path / "ledger.csv"
    source.write_text(
        "account_code,amount,event_timestamp\n00001,10.5,1700000000\n00007,12.5,1700000060\n",
        encoding="utf-8",
    )
    overrides = csv_identifier_type_overrides(source, ",")
    type_sql = "{" + ", ".join(f"'{name}': '{dtype}'" for name, dtype in overrides.items()) + "}"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE raw_ledger AS SELECT row_number() OVER () AS __agent_source_row__, * "
            f"FROM read_csv_auto('{source.as_posix()}', header=true, sample_size=-1, types={type_sql})"
        )
        make_clean_table(con, "raw_ledger", "clean_ledger")
        types = {str(row[0]): str(row[1]).upper() for row in con.execute("DESCRIBE clean_ledger").fetchall()}
        values = [row[0] for row in con.execute("SELECT account_code FROM clean_ledger ORDER BY __agent_source_row__").fetchall()]
        timestamps = [row[0] for row in con.execute("SELECT event_timestamp FROM clean_ledger ORDER BY __agent_source_row__").fetchall()]
    finally:
        con.close()

    assert "VARCHAR" in types["account_code"]
    assert values == ["00001", "00007"]
    assert "TIMESTAMP" in types["event_timestamp"]
    assert timestamps[0].year == 2023 and timestamps[0].month == 11


def test_deterministic_sync_does_not_change_process_working_directory(tmp_path: Path):
    import os

    from agent.analyst_package.status_schema import run_deterministic_sync_check

    (tmp_path / "master_analytics.csv").write_text("revenue\n10.5\n20.5\n", encoding="utf-8")
    (tmp_path / "analysis_queries.sql").write_text(
        "CREATE OR REPLACE VIEW analysis AS SELECT * FROM read_csv_auto('master_analytics.csv', header=true);\n"
        "SELECT SUM(revenue) AS total FROM analysis;\n",
        encoding="utf-8",
    )
    original_cwd = Path.cwd()
    try:
        result = run_deterministic_sync_check(tmp_path, status=None)
        assert result["passed"] is True
        assert Path.cwd() == original_cwd
    finally:
        os.chdir(original_cwd)
