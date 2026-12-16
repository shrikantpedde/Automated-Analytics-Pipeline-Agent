from __future__ import annotations

import csv
import io
import json
import sqlite3
import zipfile
from types import SimpleNamespace
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.config import Settings
from agent.format_ingest import preflight_csv
from agent.ingest import detect_file_encoding, load_dataset
from agent.multi_pipeline import column_profile, discover_inputs, register_sources
from agent.methodology import numeric_correlation_analysis
from agent.analyst_package.dashboard_html import _build_cube_duckdb
from agent.analyst_package.qa_gate import _check_formula_integrity
from agent.governance import detect_pii_columns, enforce_iso_formats, is_pii_column_name, pii_column_report
from agent.analyst_package.engine import is_sensitive
from agent.chat_context import build_pipeline_audit_evidence, execute_read_only_analytical_query, plan_deterministic_analytical_sql, validate_read_only_analytical_sql
from agent.llm_router import _answer_text, _extract_sql_json
from agent.analyst_package import _raw_source_status_counts
from src.analytics_guardrails import detect_boundary_cutoffs


def _strict_constant(value: str) -> None:
    raise AssertionError(f"Non-standard JSON constant leaked: {value}")


def test_bomless_cp1252_with_semicolon_is_not_misdetected_as_utf16(tmp_path: Path) -> None:
    source = tmp_path / "ledger.csv"
    source.write_bytes(b"id;note\r\n001040;caf\xe9\r\n")

    frame = load_dataset(source).frame

    assert detect_file_encoding(source) in {"cp1252", "latin-1"}
    assert frame.columns.tolist() == ["id", "note"]
    assert frame.to_dict("records") == [{"id": 1040, "note": "café"}]


def test_utf16le_bom_is_authoritative(tmp_path: Path) -> None:
    source = tmp_path / "utf16.csv"
    source.write_text("id;note\r\n1;café\r\n", encoding="utf-16")

    frame = load_dataset(source).frame

    assert detect_file_encoding(source) == "utf-16"
    assert frame.to_dict("records") == [{"id": 1, "note": "café"}]


@pytest.mark.parametrize("delimiter", [";", "|", "\t"])
def test_preflight_preserves_multiline_and_ragged_csv_values(tmp_path: Path, delimiter: str) -> None:
    source = tmp_path / ("table.tsv" if delimiter == "\t" else "table.csv")
    source.write_text(
        delimiter.join(["record_id", "description", "amount"]) + "\r\n"
        + delimiter.join(["001040", '"first line\r\nsecond line"', "10"]) + "\r\n"
        + delimiter.join(["001041", '"plain"', "11", "extra"]) + "\r\n",
        encoding="utf-8",
        newline="",
    )

    prepared, report = preflight_csv(source, tmp_path / "staging")

    with prepared.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    assert rows[1][0] == "001040"
    assert rows[1][1] == "first line\r\nsecond line"
    assert rows[2] == ["001041", "plain", "11", "extra"]
    assert rows[0][-1] == "column_4"
    assert report["data_rows"] == 2
    assert report["ragged_rows_normalized"] is True


def test_preflight_pads_missing_trailing_columns_without_extra_width(tmp_path: Path) -> None:
    source = tmp_path / "short_rows.csv"
    source.write_text("id,name,amount\n1,Ada,10\n2,Lin\n", encoding="utf-8", newline="")

    prepared, report = preflight_csv(source, tmp_path / "staging")

    assert prepared != source
    with prepared.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [["id", "name", "amount"], ["1", "Ada", "10"], ["2", "Lin", ""]]
    assert report["ragged_rows_normalized"] is True

    connection = duckdb.connect(":memory:")
    try:
        registry = register_sources(connection, [source], tmp_path / "duckdb_staging")
        table = registry["short_rows"]
        ingested = connection.execute(
            f'SELECT "id", "name", "amount" FROM "{table}" ORDER BY "id"'
        ).fetchall()
    finally:
        connection.close()
    assert ingested == [("1", "Ada", 10), ("2", "Lin", None)]


def test_account_codes_with_leading_zeroes_stay_text_in_duckdb(tmp_path: Path) -> None:
    source = tmp_path / "ledger.csv"
    source.write_text("account_code,debit,credit,net_balance\n001040,0,10,-10\n001041,20,30,-10\n", encoding="utf-8", newline="")
    connection = duckdb.connect(":memory:")
    try:
        registry = register_sources(connection, [source], tmp_path / "staging")
        table = registry["ledger"]
        account_code_type = next(
            row[1] for row in connection.execute(f'DESCRIBE SELECT * FROM "{table}"').fetchall()
            if row[0] == "account_code"
        )
        codes = connection.execute(f'SELECT "account_code" FROM "{table}" ORDER BY "account_code"').fetchall()
        balances = connection.execute(f'SELECT "net_balance" FROM "{table}" ORDER BY "account_code"').fetchall()
    finally:
        connection.close()
    assert account_code_type == "VARCHAR"
    assert codes == [("001040",), ("001041",)]
    assert balances == [(-10,), (-10,)]


def test_duplicate_reserved_unicode_and_punctuation_headers_are_kept_distinct(tmp_path: Path) -> None:
    source = tmp_path / "headers.csv"
    source.write_text(
        'id,id,amount,amount,"",   ,select,from,where,group,order,table,null,true,日本語,売上(¥),user.id,a/b,val[0],col-name\n'
        '1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20\n',
        encoding="utf-8",
        newline="",
    )
    connection = duckdb.connect(":memory:")
    try:
        registry = register_sources(connection, [source], tmp_path / "staging")
        table = registry["headers"]
        names = [
            row[0]
            for row in connection.execute(
                f'DESCRIBE SELECT * EXCLUDE ("__agent_source_row__") FROM "{table}"'
            ).fetchall()
        ]
        count = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    finally:
        connection.close()

    assert len(names) == 20
    assert len({name.casefold() for name in names}) == 20
    assert count == 1


def test_server_log_codes_are_not_additive_metrics_or_correlations() -> None:
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            "CREATE TABLE logs (http_status INTEGER, port INTEGER, duration_ms DOUBLE, request_bytes BIGINT)"
        )
        connection.executemany(
            "INSERT INTO logs VALUES (?, ?, ?, ?)",
            [(200, 80, 10.0, 140), (404, 443, 15.0, 200), (500, 443, 21.0, 450)],
        )
        columns = [{"name": name, "type": dtype} for name, dtype in (
            ("http_status", "INTEGER"), ("port", "INTEGER"),
            ("duration_ms", "DOUBLE"), ("request_bytes", "BIGINT"),
        )]
        profiles = {item["name"]: column_profile(connection, "logs", item) for item in columns}
        correlations = numeric_correlation_analysis(connection, "logs", columns, lambda name: f'"{name}"')
    finally:
        connection.close()

    assert profiles["http_status"]["semantic_role"] == "categorical"
    assert profiles["http_status"]["additive"] is False
    assert profiles["port"]["semantic_role"] == "categorical"
    assert profiles["port"]["additive"] is False
    assert all("http_status" not in (pair["x"], pair["y"]) for pair in correlations["pairs"])
    assert all("port" not in (pair["x"], pair["y"]) for pair in correlations["pairs"])


def test_csv_preflight_doubles_internal_quotes_and_preserves_rows(tmp_path: Path) -> None:
    source = tmp_path / "quotes.csv"
    source.write_text(
        'id;note\r\n1;"quote "inside" value"\r\n2;"plain"\r\n',
        encoding="utf-8",
        newline="",
    )

    prepared, report = preflight_csv(source, tmp_path / "staging")

    with prepared.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=";"))
    assert rows == [["id", "note"], ["1", 'quote "inside" value'], ["2", "plain"]]
    assert report["data_rows"] == 2
    assert report["repaired_quotes"] == 2


def test_register_sources_uses_repaired_csv_without_dropping_rows(tmp_path: Path) -> None:
    source = tmp_path / "quotes.csv"
    source.write_text(
        'id;note\r\n1;"quote "inside" value"\r\n2;"plain"\r\n',
        encoding="utf-8",
        newline="",
    )
    connection = duckdb.connect(":memory:")
    try:
        registry = register_sources(connection, [source], tmp_path / "staging")
        table = registry["quotes"]
        rows = connection.execute(f'SELECT "id", "note" FROM "{table}" ORDER BY "id"').fetchall()
    finally:
        connection.close()

    assert rows == [("1", 'quote "inside" value'), ("2", "plain")]


def test_direct_pipeline_discovers_nested_zip_tables_and_ignores_os_metadata(tmp_path: Path) -> None:
    database = tmp_path / "archive.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE shipments (shipment_id TEXT, units INTEGER)")
        connection.executemany("INSERT INTO shipments VALUES (?, ?)", [("S1", 2), ("S2", 3)])

    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("events/events.jsonl", '{"event":"start"}\n{"event":"stop"}\n')
        archive.writestr("events/.DS_Store", "metadata")

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    bundle = input_dir / "bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("tables/ledger.csv", "account_code,net_balance\n001040,-10\n")
        archive.write(database, "tables/archive.sqlite")
        archive.writestr("nested.zip", nested.getvalue())
        archive.writestr("__MACOSX/._junk.csv", "junk,bytes\n")
        archive.writestr(".DS_Store", "metadata")

    discovered = discover_inputs(input_dir)
    assert discovered == [bundle]
    connection = duckdb.connect(":memory:")
    try:
        registry = register_sources(connection, discovered, tmp_path / "staging")
        assert set(registry) == {"ledger", "archive_shipments", "events"}
        assert connection.execute(
            f'SELECT "account_code", "net_balance" FROM "{registry["ledger"]}"'
        ).fetchall() == [
            ("001040", -10)
        ]
        assert connection.execute(f'SELECT COUNT(*) FROM "{registry["archive_shipments"]}"').fetchone()[0] == 2
        assert connection.execute(f'SELECT COUNT(*) FROM "{registry["events"]}"').fetchone()[0] == 2
    finally:
        connection.close()


def test_direct_zip_rejects_path_traversal_without_writing_outside_staging(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    bundle = input_dir / "unsafe.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("../escaped.csv", "id,value\n1,unsafe\n")

    connection = duckdb.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="unsafe extraction path"):
            register_sources(connection, discover_inputs(input_dir), tmp_path / "staging")
    finally:
        connection.close()

    assert not (tmp_path / "escaped.csv").exists()


def test_unrecoverable_csv_reports_logical_line(tmp_path: Path) -> None:
    source = tmp_path / "corrupt.csv"
    source.write_text('id,note\n1,"never closed\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"line 2.*unclosed quoted field"):
        preflight_csv(source, tmp_path / "staging")


def test_upload_rejects_malformed_csv_before_returning_queued_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(api, "STAGED_UPLOAD_ROOT", tmp_path / "uploads" / "staged")
    client = TestClient(api.app)

    response = client.post(
        "/api/runs",
        files={"files": ("broken.csv", b'id,note\n1,"unclosed\n', "text/csv")},
        data={"use_ai": "false"},
    )

    assert response.status_code == 422
    assert "line 2" in response.json()["detail"]
    assert "unclosed quoted field" in response.json()["detail"]


def test_zero_byte_csv_is_rejected_directly_and_before_api_job_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_dir = tmp_path / "empty_input"
    source_dir.mkdir()
    (source_dir / "empty.csv").write_bytes(b"")
    with pytest.raises(ValueError, match=r"empty.*line 1: no header row"):
        from agent.multi_pipeline import run_pipeline

        run_pipeline(source_dir, tmp_path / "direct_output", use_ai=False)

    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(api, "STAGED_UPLOAD_ROOT", tmp_path / "uploads" / "staged")
    client = TestClient(api.app)
    response = client.post(
        "/api/runs",
        files={"files": ("empty.csv", b"", "text/csv")},
        data={"use_ai": "false"},
    )

    assert response.status_code == 422
    assert "empty" in response.json()["detail"]
    assert "line 1" in response.json()["detail"]


def test_disabled_dotenv_prevents_repository_env_file_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.config as config

    calls: list[dict[str, object]] = []

    def capture_settings(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return kwargs

    monkeypatch.setattr(config, "Settings", capture_settings)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    repository_env = Path(config.__file__).resolve().parent.parent / ".env"
    config.load_settings(repository_env)

    assert calls == [{"_env_file": None}]


def test_pipeline_respects_disabled_dotenv_before_input_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.multi_pipeline import run_pipeline

    def reject_dotenv(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("load_dotenv must not run when PYTHON_DOTENV_DISABLED=1")

    monkeypatch.setattr("dotenv.load_dotenv", reject_dotenv)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    empty_input = tmp_path / "empty"
    empty_input.mkdir()

    with pytest.raises(ValueError, match="No supported data files"):
        run_pipeline(empty_input, tmp_path / "output", use_ai=False)


def test_strict_json_constant_guard_rejects_nonfinite_output() -> None:
    with pytest.raises(AssertionError, match="Non-standard JSON constant"):
        json.loads('{"value": NaN}', parse_constant=_strict_constant)


def test_read_only_validator_accepts_fenced_cte_and_rejects_mutations() -> None:
    statement = validate_read_only_analytical_sql(
        "```sql\n-- a harmless preface\nWITH base AS (SELECT 2 AS n FROM active_dataset) SELECT n FROM base;\n```",
        allowed_tables={"active_dataset"},
    )
    assert statement.strip().casefold().startswith("with base")
    assert not statement.rstrip().endswith(";")

    for unsafe in (
        "SELECT 1; DROP TABLE active_dataset",
        "WITH base AS (SELECT 1) DELETE FROM active_dataset",
        "SELECT 1; -- second statement\nUPDATE active_dataset SET x=1",
    ):
        with pytest.raises(ValueError):
            validate_read_only_analytical_sql(unsafe, allowed_tables={"active_dataset"})


def test_provider_json_wrappers_preserve_valid_answer_and_plain_sql() -> None:
    assert _answer_text('{"content":"Grounded response [E1]."}') == "Grounded response [E1]."
    assert _answer_text("A normal text response [E1].") == "A normal text response [E1]."
    assert _extract_sql_json("WITH base AS (SELECT 1 AS n) SELECT n FROM base") == {
        "sql": "WITH base AS (SELECT 1 AS n) SELECT n FROM base",
    }


def test_monthly_artifact_audit_evidence_initializes_before_optional_facts(tmp_path: Path) -> None:
    (tmp_path / "monthly_revenue.csv").write_text(
        "revenue_month,gmv,orders,period_status,excluded_from_growth\n"
        "2024-01,10,1,Complete,False\n",
        encoding="utf-8",
    )

    evidence = build_pipeline_audit_evidence(tmp_path)

    assert any(item["label"] == "Verified monthly revenue with complete-period peak and cutoff flags" for item in evidence)


def test_ollama_env_aliases_and_openai_compatible_base_url() -> None:
    settings = Settings(
        _env_file=None,
        OLLAMA_BASE_URL="http://127.0.0.1:11435",
        OLLAMA_MODEL="qwen2.5-coder:7b",
    )

    assert settings.ollama_chat_base_url == "http://127.0.0.1:11435"
    assert settings.ollama_chat_model == "qwen2.5-coder:7b"

    from agent.llm import OpenAICompatibleProvider

    provider = OpenAICompatibleProvider(settings.model_copy(update={"llm_provider": "ollama"}))
    assert str(provider.client.base_url).rstrip("/") == "http://127.0.0.1:11435/v1"


def test_raw_cancel_rate_counts_original_status_population(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "events.csv").write_text(
        "order_id,order_status\n001,canceled\n002,delivered\n003,unavailable\n",
        encoding="utf-8",
        newline="",
    )
    (raw / "status_without_key.csv").write_text(
        "order_status,amount\ncanceled,1\ndelivered,2\nunavailable,3\n",
        encoding="utf-8",
        newline="",
    )

    counts = _raw_source_status_counts(tmp_path, "order_status", "order_id")

    assert counts == {"total": 3, "cancelled_or_unavailable": 2}


def test_privacy_classifies_customer_identifiers_but_keeps_join_keys_and_geography() -> None:
    frame = pd.DataFrame({
        "order_id": ["order-a"],
        "seller_id": ["seller-a"],
        "product_id": ["prod-a"],
        "customer_id": ["customer-a"],
        "customer_unique_id": ["customer-b"],
        "customer_email": ["alice@example.com"],
        "customer_city": ["Recife"],
        "geolocation_city": ["Recife"],
    })

    found = {item["column"] for item in pii_column_report(frame)}

    assert not is_pii_column_name("customer_id")
    assert not is_pii_column_name("customer_unique_id")
    assert not is_pii_column_name("order_id")
    assert not is_pii_column_name("seller_id")
    assert not is_pii_column_name("product_id")
    assert is_pii_column_name("customer_email")
    assert not is_pii_column_name("customer_city")
    assert not is_pii_column_name("geolocation_city")
    assert found == {"customer_email"}


def test_sparse_ramp_up_flags_low_months_after_a_single_recovery_month() -> None:
    periods = [f"2016-{month:02d}" for month in range(9, 13)] + [f"2017-{month:02d}" for month in range(1, 7)]
    volumes = [2, 290, 0, 1, 787, 1718, 2617, 2377, 4000, 5000]

    flags, reasons = detect_boundary_cutoffs(
        periods, volumes, threshold=0.15, baseline_periods=6,
        baseline_median=True, trailing_only=False,
    )

    assert flags[:4] == [True, False, True, True]
    assert "Volume 0" in reasons[2]
    assert "Volume 1" in reasons[3]


def test_multitable_category_plan_normalizes_keys_and_prevents_lookup_fanout(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sources = {
        "active_dataset": run_dir / "master_analytics.parquet",
        "master_analytics": run_dir / "master_analytics.parquet",
        "olist_order_items_dataset": run_dir / "cleaned_olist_order_items_dataset.parquet",
        "olist_products_dataset": run_dir / "cleaned_olist_products_dataset.parquet",
        "product_category_name_translation": run_dir / "cleaned_product_category_name_translation.parquet",
    }
    connection = duckdb.connect()
    try:
        connection.execute(
            "CREATE TABLE items (product_id INTEGER, price DOUBLE, order_item_id INTEGER, order_id VARCHAR)"
        )
        connection.execute("INSERT INTO items VALUES (123,10,1,'o1'),(123,15,2,'o2'),(456,8,1,'o3')")
        connection.execute(
            "CREATE TABLE products (product_id VARCHAR, product_category_name VARCHAR, product_photos_qty INTEGER)"
        )
        connection.execute("INSERT INTO products VALUES ('00123','cat-a',1),('123','cat-a',2),('00456','cat-b',1)")
        connection.execute(
            "CREATE TABLE translations (product_category_name VARCHAR, product_category_name_english VARCHAR)"
        )
        connection.execute(
            "INSERT INTO translations VALUES ('cat-a','Category A'),('cat-a','Category A duplicate'),('cat-b','Category B')"
        )
        for table, path in (("items", sources["active_dataset"]), ("items", sources["olist_order_items_dataset"]),
                            ("products", sources["olist_products_dataset"]), ("translations", sources["product_category_name_translation"])):
            connection.execute(f"COPY {table} TO '{path.as_posix()}' (FORMAT PARQUET)")
        connection.execute("CREATE TABLE master AS SELECT product_id, price AS gmv FROM items")
        connection.execute(f"COPY master TO '{sources['master_analytics'].as_posix()}' (FORMAT PARQUET)")
    finally:
        connection.close()

    tables = [
        {"name": "active_dataset", "columns": [{"name": "gmv", "type": "DOUBLE"}]},
        {"name": "olist_order_items_dataset", "role": "fact", "grain": "order item", "columns": [
            {"name": "product_id", "type": "INTEGER"}, {"name": "price", "type": "DOUBLE"},
            {"name": "order_item_id", "type": "INTEGER"}, {"name": "order_id", "type": "VARCHAR"},
        ]},
        {"name": "olist_products_dataset", "role": "dimension", "columns": [
            {"name": "product_id", "type": "VARCHAR"}, {"name": "product_category_name", "type": "VARCHAR"},
            {"name": "product_photos_qty", "type": "INTEGER"},
        ]},
        {"name": "product_category_name_translation", "role": "dimension", "columns": [
            {"name": "product_category_name", "type": "VARCHAR"},
            {"name": "product_category_name_english", "type": "VARCHAR"},
        ]},
    ]
    relationships = [
        {"fromTable": "olist_order_items_dataset", "fromColumn": "product_id", "toTable": "olist_products_dataset", "toColumn": "product_id", "cardinality": "many-to-one", "preaggregationMode": "deduplicate", "join_allowed": True},
        {"fromTable": "olist_products_dataset", "fromColumn": "product_category_name", "toTable": "product_category_name_translation", "toColumn": "product_category_name", "cardinality": "many-to-one", "preaggregationMode": "deduplicate", "join_allowed": True},
    ]
    compact = {"query_schema": {"tables": tables, "relationships": relationships}}
    plan = plan_deterministic_analytical_sql(
        "What are the top 10 product categories in English by total item revenue and units sold?",
        [column | {"table": table["name"]} for table in tables for column in table["columns"]],
        compact_context=compact,
    )

    assert plan is not None and plan["intent"] == "top_n"
    assert 'FROM "olist_order_items_dataset" f' in plan["sql"]
    assert 'f."price"' in plan["sql"]
    assert 'f."product_photos_qty"' not in plan["sql"]
    validated = validate_read_only_analytical_sql(plan["sql"], allowed_tables=set(sources))
    result = execute_read_only_analytical_query(sources, validated, table_schemas=tables)
    assert result["rows"][0]["Total Item Revenue"] == 25.0
    assert result["rows"][0]["Units Sold"] == 2
    assert result["rows"][0]["Product Category Name English"] == "Category A"


def test_dashboard_cube_period_arrays_ignore_registry_dates_absent_from_source(tmp_path: Path) -> None:
    source = tmp_path / "undated.csv"
    source.write_text("amount,team\n10,A\n20,B\n", encoding="utf-8")
    frame = pd.DataFrame({"amount": [10, 20], "team": ["A", "B"]})
    fields = SimpleNamespace(date=None, metric="amount", dims=["team"], order=None, metric_agg="sum")
    analysis = SimpleNamespace(fields=fields, timeseries={"available": False})
    context = SimpleNamespace(data_source_path=source, analysis=analysis, frame=frame)
    metrics = {"periods": {"values": [
        {"period": "2024-01", "label": "Jan 2024", "status": "complete"},
        {"period": "2024-02", "label": "Feb 2024", "status": "complete"},
    ]}}

    cube = _build_cube_duckdb(context, metrics)

    assert cube is not None
    assert cube["periods"] == []
    assert cube["period_labels"] == []
    assert cube["partial"] == []


def test_dashboard_cube_includes_registered_incomplete_period_when_timeseries_is_sparse(tmp_path: Path) -> None:
    source = tmp_path / "single_period.csv"
    source.write_text(
        "amount,team,event_date\n10,A,2024-01-01\n20,B,2024-01-02\n",
        encoding="utf-8",
    )
    frame = pd.DataFrame({
        "amount": [10, 20], "team": ["A", "B"],
        "event_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
    })
    fields = SimpleNamespace(date="event_date", metric="amount", dims=["team"], order=None, metric_agg="sum")
    analysis = SimpleNamespace(fields=fields, timeseries={"available": False, "grain": "M"})
    context = SimpleNamespace(data_source_path=source, analysis=analysis, frame=frame)
    metrics = {"periods": {"values": [{
        "period": "2024-01", "label": "2024-01 (incomplete / cutoff period)",
        "status": "incomplete", "excluded_from_growth": True, "value": 30.0,
    }]}, "canonical_revenue": {"value": 30.0}}

    cube = _build_cube_duckdb(context, metrics)

    assert cube is not None
    assert cube["periods"] == ["2024-01"]
    assert cube["partial"] == [True]
    assert cube["period_labels"] == ["2024-01 (incomplete / cutoff period)"]


def test_formula_gate_ignores_source_error_values_but_detects_generated_formula_errors(tmp_path: Path) -> None:
    from openpyxl import Workbook

    source = Workbook()
    source.active["A1"] = "#REF! is a source value"
    source.save(tmp_path / "hostile_source.xlsx")

    output = Workbook()
    sheet = output.active
    sheet["A1"] = "Imported value #N/A"
    output.save(tmp_path / "analysis_workbook.xlsx")
    assert _check_formula_integrity(tmp_path) == []

    sheet["A2"] = "=#REF!"
    output.save(tmp_path / "analysis_workbook.xlsx")
    issues = _check_formula_integrity(tmp_path)
    assert len(issues) == 1
    assert "analysis_workbook.xlsx/Sheet/A2" in issues[0]
    assert "#REF!" in issues[0]


def test_temporal_normalization_handles_mixed_epochs_and_keeps_ambiguous_dates() -> None:
    source = pd.DataFrame({"event_timestamp": [
        1733412000, 1733412000000, "1899-12-30", "2099-12-31",
        "31/12/2024", "12/31/2024", "01/02/2025",
    ]})

    result = enforce_iso_formats(source)

    assert result["event_timestamp"].iloc[0] == pd.to_datetime(1733412000, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert result["event_timestamp"].iloc[1] == pd.to_datetime(1733412000000, unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert result["event_timestamp"].iloc[2:6].tolist() == [
        "1899-12-30T00:00:00Z", "2099-12-31T00:00:00Z",
        "2024-12-31T00:00:00Z", "2024-12-31T00:00:00Z",
    ]
    assert result["event_timestamp"].iloc[6] == "01/02/2025"


def test_presentation_rounds_metrics_and_does_not_extract_iso_date_fragments() -> None:
    from pptx import Presentation
    from agent.analyst_package.deck import _slide_text, _write_speaker_notes

    assert _slide_text("Revenue 121689.5067 (2018-08)") == "Revenue 121,689.51 (2018-08)"

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, 100, 100).text = "Trend 2018-08"
    slide.shapes.add_textbox(0, 100, 100, 100).text = "2018-08 revenue was 121,689.51; through 2026-12-07."
    _write_speaker_notes(presentation, SimpleNamespace(audit_lines=lambda: []))

    notes = slide.notes_slide.notes_text_frame.text
    quoted = notes.split("Numbers to quote: ", 1)[-1].split(".\n", 1)[0]
    assert "2018" not in quoted and "2026" not in quoted
    assert "-08" not in quoted and "-12" not in quoted
    assert "121,689.51" in quoted
