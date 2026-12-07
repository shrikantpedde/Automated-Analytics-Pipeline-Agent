from __future__ import annotations

import csv
import json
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
from agent.multi_pipeline import column_profile, register_sources
from agent.methodology import numeric_correlation_analysis
from agent.analyst_package.dashboard_html import _build_cube_duckdb
from agent.analyst_package.qa_gate import _check_formula_integrity
from agent.governance import enforce_iso_formats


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


def test_strict_json_constant_guard_rejects_nonfinite_output() -> None:
    with pytest.raises(AssertionError, match="Non-standard JSON constant"):
        json.loads('{"value": NaN}', parse_constant=_strict_constant)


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
