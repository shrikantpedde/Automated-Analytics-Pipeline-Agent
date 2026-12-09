from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook

from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_payload import create_dashboard_payload
from agent.analyst_package.engine import analyze
from agent.analyst_package.metrics_registry import _periods, build_metrics_registry
from agent.analyst_package.qa_gate import _compare_registry_sections
from agent.analyst_package.workbook import build_workbook
from agent.format_ingest import _excel_xlsx_to_csv
from agent.sql_utils import qi, ql
from agent.multi_pipeline import (
    _correlation_identifier_column,
    _full_population_quantiles,
    _reservoir_numeric_sample,
    make_clean_table,
    register_sources,
)


def test_excel_ingest_finds_bannered_header_and_uses_observed_width(tmp_path: Path):
    source = tmp_path / "bannered.xlsx"
    staging = tmp_path / "staging"
    staging.mkdir()

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Orders"
    sheet.merge_cells("A1:E1")
    sheet["A1"] = "Quarterly Sales Report"
    sheet.merge_cells("A3:B3")
    sheet["A3"] = "Order Details"
    sheet.merge_cells("C3:E3")
    sheet["C3"] = "Customer and Measures"
    sheet.append([])
    for column, value in enumerate(("Invoice Code", "Order Date", "ZIP Code", "Quantity", "Revenue"), start=1):
        sheet.cell(row=4, column=column, value=value)
    sheet.append(["0000123", "2026-01-01", "00123", 2, "=D5*4.5"])
    sheet.append(["0000124", "2026-01-02", "00007", 1, 4.5])
    sheet.append(["Grand Total", None, None, 3, 13.5])
    workbook.save(source)

    # Simulate spreadsheets whose stored read-only dimension tag understates the real sheet.
    rewritten = tmp_path / "wrong-dimension.xlsx"
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(rewritten, "w", zipfile.ZIP_DEFLATED) as output:
        for item in original.infolist():
            content = original.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                content = re.sub(
                    rb'(<dimension ref=")[^"]+("/>)', rb"\g<1>A1:A1\g<2>", content, count=1
                )
            output.writestr(item, content)

    converted = _excel_xlsx_to_csv(rewritten, staging, include_metadata=True)
    assert len(converted) == 1
    _table_name, csv_path, metadata = converted[0]
    result = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    assert list(result.columns) == [
        "Order Details / Invoice Code", "Order Details / Order Date",
        "Customer and Measures / ZIP Code", "Customer and Measures / Quantity",
        "Customer and Measures / Revenue",
    ]
    assert len(result) == 2
    assert result.iloc[0, 0] == "0000123"
    assert result.iloc[0, 2] == "00123"
    assert result.iloc[1, 2] == "00007"
    assert metadata["footer_rows_skipped"] == 1
    assert metadata["uncached_formula_cells"] == 1


def test_csv_ingest_handles_quoted_newlines_and_ragged_rows(tmp_path: Path):
    parallel_csv = tmp_path / "parallel_multiline.csv"
    parallel_csv.write_text(
        'zip,review_comment_message,amount\n'
        '00123,"line 1\nline 2",12.5\n'
        '00007,"one line",8\n',
        encoding="utf-8",
    )
    parallel_staging = tmp_path / "parallel_staging"
    parallel_staging.mkdir()
    parallel_connection = duckdb.connect()
    try:
        parallel_registry = register_sources(parallel_connection, [parallel_csv], parallel_staging)
        parallel_table = parallel_registry["parallel_multiline"]
        parallel_types = {
            row[0]: row[1]
            for row in parallel_connection.execute(f"DESCRIBE SELECT * FROM {qi(parallel_table)}").fetchall()
        }
        loaded = parallel_connection.execute(
            f"SELECT {qi('zip')}, {qi('review_comment_message')}, {qi('amount')} "
            f"FROM {qi(parallel_table)} ORDER BY {qi('__agent_source_row__')}"
        ).fetchall()
        assert parallel_types["zip"].upper().startswith("VARCHAR")
        assert any(token in parallel_types["amount"].upper() for token in ("DOUBLE", "DECIMAL", "INT"))
        assert [(zip_code, comment.replace("\r\n", "\n"), amount) for zip_code, comment, amount in loaded] == [
            ("00123", "line 1\nline 2", 12.5), ("00007", "one line", 8.0)
        ]
    finally:
        parallel_connection.close()

    ragged_csv = tmp_path / "ragged_multiline.csv"
    ragged_csv.write_text(
        'zip,review_comment_message,amount\n'
        '00012,"line 1\nline 2",10.5\n'
        '00013,"short row"\n',
        encoding="utf-8",
    )
    ragged_staging = tmp_path / "ragged_staging"
    ragged_staging.mkdir()
    ragged_connection = duckdb.connect()
    try:
        ragged_registry = register_sources(ragged_connection, [ragged_csv], ragged_staging)
        ragged_table = ragged_registry["ragged_multiline"]
        loaded = ragged_connection.execute(
            f"SELECT {qi('zip')}, {qi('review_comment_message')}, {qi('amount')} "
            f"FROM {qi(ragged_table)} ORDER BY {qi('__agent_source_row__')}"
        ).fetchall()
        assert [(zip_code, comment.replace("\r\n", "\n"), amount) for zip_code, comment, amount in loaded] == [
            ("00012", "line 1\nline 2", 10.5), ("00013", "short row", None)
        ]
        fallback_scan = (
            f"read_csv_auto({ql(str(ragged_csv))}, header=true, parallel=false, null_padding=true, "
            f"sample_size=20480, types={{{ql('zip')}: {ql('VARCHAR')}}})"
        )
        fallback_rows = ragged_connection.execute(
            f"SELECT {qi('zip')}, {qi('review_comment_message')}, {qi('amount')} "
            f"FROM {fallback_scan} ORDER BY 1"
        ).fetchall()
        assert [(zip_code, comment.replace("\r\n", "\n"), amount) for zip_code, comment, amount in fallback_rows] == [
            ("00012", "line 1\nline 2", 10.5), ("00013", "short row", None)
        ]
    finally:
        ragged_connection.close()


def test_html_dashboard_reuses_cube_embedded_in_structured_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from agent.analyst_package import dashboard_html

    frame = pd.DataFrame({
        "event_date": pd.date_range("2024-01-01", periods=6, freq="D"),
        "team": ["A", "B"] * 3,
        "revenue": [10.0, 20.0, 12.0, 22.0, 14.0, 24.0],
    })
    analysis = analyze(frame, hints={"metric": "revenue", "date": "event_date"})
    context = PackageContext(
        run_dir=tmp_path, run_id="cube-reuse", generated_at="2026-12-07T00:00:00Z",
        input_files=["events.csv"], analysis=analysis, frame=frame,
        safe_columns=list(frame.columns), source_row_count=len(frame),
    )
    original = dashboard_html.build_cube
    calls = 0

    def counted(current_context):
        nonlocal calls
        calls += 1
        return original(current_context)

    monkeypatch.setattr(dashboard_html, "build_cube", counted)
    dashboard_html.build_dashboard_html(tmp_path / "dashboard.html", context)

    assert calls == 1


def _clean(con: duckdb.DuckDBPyConnection, raw: str = "raw") -> dict:
    return make_clean_table(con, raw, "clean")


def test_deduplication_preserves_unkeyed_events_and_only_removes_supported_overlap():
    con = duckdb.connect()
    try:
        con.execute('CREATE TABLE raw ("__agent_source_row__" BIGINT, event_type VARCHAR, reading DOUBLE)')
        con.execute("INSERT INTO raw VALUES (1, 'scan', 7), (2, 'scan', 7), (3, 'scan', 7)")
        result = _clean(con)
        assert result["duplicate_rows_removed"] == 0
        assert result["cleaned_rows"] == 3

        con.execute("DROP TABLE clean")
        con.execute("DROP TABLE normalized_clean")
        con.execute("DROP TABLE raw")
        con.execute('CREATE TABLE raw ("__agent_source_row__" BIGINT, event_type VARCHAR, reading DOUBLE, _source_sheet VARCHAR)')
        con.execute("INSERT INTO raw VALUES (1, 'scan', 7, 'A'), (2, 'scan', 7, 'A'), (3, 'scan', 7, 'B'), (4, 'scan', 7, 'B')")
        result = _clean(con)
        assert result["cross_sheet_duplicate_rows_removed"] == 2
        assert result["cleaned_rows"] == 2

        con.execute("DROP TABLE clean")
        con.execute("DROP TABLE normalized_clean")
        con.execute("DROP TABLE raw")
        con.execute('CREATE TABLE raw ("__agent_source_row__" BIGINT, record_id VARCHAR, event_type VARCHAR)')
        con.execute("INSERT INTO raw VALUES (1, 'R1', 'scan'), (2, 'R1', 'scan'), (3, NULL, 'scan'), (4, NULL, 'scan')")
        result = _clean(con)
        assert result["duplicate_rows_removed"] == 1
        assert result["cleaned_rows"] == 3
        assert con.execute('SELECT COUNT(*) FROM clean WHERE record_id IS NULL').fetchone()[0] == 2
    finally:
        con.close()


def test_quantiles_use_full_population_and_plot_sample_is_bounded():
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE population AS SELECT i::DOUBLE AS amount FROM range(10000) t(i) UNION ALL SELECT 1000000.0")
        q25, median, q75 = _full_population_quantiles(con, "population", "amount")
        assert (q25, median, q75) == pytest.approx((2500.0, 5000.0, 7500.0))
        sample = _reservoir_numeric_sample(con, "population", "amount", sample_rows=1000)
        assert len(sample) == 1000
    finally:
        con.close()


def test_correlation_identifier_detection_excludes_keys_but_keeps_measures():
    for column in ("Invoice", "CustomerID", "Order Key", "AccountNumber"):
        assert _correlation_identifier_column(column)
    for column in ("Quantity", "Revenue", "Conversion Rate", "Nameplate Capacity"):
        assert not _correlation_identifier_column(column)


def _metrics_context(tmp_path: Path) -> PackageContext:
    frame = pd.DataFrame({
        "event_date": pd.to_datetime([
            "2024-01-05", "2024-01-15", "2024-02-12", "2024-02-28", "2024-03-31", "2024-04-02",
        ]),
        "country": ["UK", "UK", "FR", "UK", "FR", "UK"],
        "revenue": [50.10, 20.00, 13.35, 10.00, 20.00, 10.00],
    })
    analysis = analyze(frame, hints={"metric": "revenue", "date": "event_date"})
    return PackageContext(
        run_dir=tmp_path,
        run_id="canonical-registry-test",
        generated_at="2026-12-05T00:00:00Z",
        input_files=["fixture.csv"],
        analysis=analysis,
        frame=frame,
        safe_columns=list(frame.columns),
        source_row_count=len(frame),
        audit={
            "currency": {"code": "GBP", "symbol": "£"},
            "dataset_reconciliation": {
                "metric_totals": {
                    "primary_revenue_label": "Net Merchandise Revenue",
                    "primary_revenue_value": 123.45,
                    "metric_column": "revenue",
                },
            },
        },
    )


def test_canonical_revenue_matches_dashboard_and_workbook_registry(tmp_path: Path):
    ctx = _metrics_context(tmp_path)
    registry = build_metrics_registry(ctx)
    ctx.metrics_registry = registry
    payload = create_dashboard_payload(ctx)

    primary = registry["canonical_revenue"]
    assert primary["value"] == 123.45
    assert payload["metadata"]["primary_revenue_value"] == 123.45
    assert next(item for item in payload["kpis"] if item["key"] == "primary_metric")["value"] == 123.45
    country_chart = next(item for item in payload["charts"] if item["dimension"] == "country")
    assert country_chart["total_value"] == 123.45
    assert country_chart["values"][0] == 90.10
    trend = next(item for item in payload["charts"] if item["key"] == "metric_trend")
    assert trend["labels"] == [item["label"] for item in registry["periods"]["values"]]
    assert "(incomplete)" in trend["labels"][-1]

    path = build_workbook(tmp_path / "analysis_workbook.xlsx", ctx)
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        sheet = workbook["Metrics_Registry"]
        rows = list(sheet.iter_rows(values_only=True))
        header = next(row for row in rows if row and row[0] == "Metric")
        metric_index, label_index, value_index = header.index("Metric"), header.index("Label / period"), header.index("Value")
        row = next(row for row in rows if row and row[metric_index] == "Canonical revenue")
        assert row[label_index] == primary["label"]
        assert row[value_index] == 123.45
    finally:
        workbook.close()

    altered = json.loads(json.dumps(registry))
    altered["canonical_revenue"]["value"] = 999.99
    issues: list[str] = []
    _compare_registry_sections("dashboard_payload.json", registry, altered, issues)
    assert any("canonical revenue disagrees" in issue for issue in issues)


def test_period_registry_uses_winsorized_companion_and_keeps_raw_canonical_total(tmp_path: Path):
    ctx = _metrics_context(tmp_path)
    source_frame = ctx.frame.copy()
    source_frame["revenue_analysis"] = [20.0, 20.0, 13.35, 10.0, 20.0, 8.0]
    source_path = tmp_path / "master_analytics.csv"
    source_frame.to_csv(source_path, index=False)
    ctx.data_source_path = source_path
    ctx.dashboard_frame = source_frame
    ctx.frame = source_frame.drop(columns=["revenue_analysis"]).copy()
    ctx.frame["revenue"] = source_frame["revenue_analysis"]
    ctx.analysis = analyze(ctx.frame, hints={"metric": "revenue", "date": "event_date"})
    ctx.audit["dataset_reconciliation"]["metric_totals"].pop("primary_revenue_value")

    registry = build_metrics_registry(ctx)

    assert registry["canonical_revenue"]["value"] == 123.45
    assert sum(item["value"] for item in registry["periods"]["values"]) == pytest.approx(91.35)
    assert sum(item["value"] for item in registry["periods"]["values"]) != pytest.approx(
        float(source_frame["revenue"].sum())
    )


def test_dashboard_payload_uses_pre_exclusion_source_rows_for_drilldown(tmp_path: Path):
    ctx = _metrics_context(tmp_path)
    source_frame = ctx.frame.assign(order_status=["paid", "paid", "paid", "paid", "paid", "canceled"])
    ctx.dashboard_frame = source_frame
    ctx.frame = source_frame.loc[source_frame["order_status"] != "canceled"].copy()
    ctx.safe_columns = list(source_frame.columns)
    ctx.source_row_count = len(source_frame)
    ctx.analysis = analyze(ctx.frame, hints={"metric": "revenue", "date": "event_date"})

    payload = create_dashboard_payload(ctx)

    assert len(payload["records"]) == len(source_frame)
    assert any(record["order_status"] == "canceled" for record in payload["records"])
    assert payload["rollup"]["all_time_rows"] == len(source_frame)
