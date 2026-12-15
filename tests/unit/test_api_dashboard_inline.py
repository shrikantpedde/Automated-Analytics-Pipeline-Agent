from __future__ import annotations

from pathlib import Path
from io import BytesIO
import json
import zipfile

import pytest

pytest.importorskip("fastapi")
from agent import api
from fastapi.testclient import TestClient


def _write_approved_package(run_dir: Path) -> None:
    (run_dir / "analyst_package_status.json").write_text(json.dumps({
        "status": "completed",
        "qa_audit": {"overall": "PASS", "checks": {"reconciliation": {"status": "PASS"}}},
    }), encoding="utf-8")
    (run_dir / "quality_report.pdf").write_bytes(b"%PDF-quality")


def test_html_dashboard_can_be_embedded_inline(tmp_path: Path, monkeypatch):
    run_id = "run_20261112_174713"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    dashboard = run_dir / "interactive_dashboard.html"
    dashboard.write_text("<!doctype html><title>Dashboard</title>", encoding="utf-8")
    _write_approved_package(run_dir)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    response = api.download_file(run_id, dashboard.name, inline=True)

    assert response.media_type == "text/html; charset=utf-8"
    assert response.headers["content-disposition"].startswith("inline")


def test_inline_pdf_allows_same_origin_framing(tmp_path: Path, monkeypatch):
    run_id = "run_20261112_174714"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    report = run_dir / "executive_insight_report.pdf"
    report.write_bytes(b"%PDF-test")
    _write_approved_package(run_dir)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    response = TestClient(api.app).get(f"/api/runs/{run_id}/files/{report.name}?inline=true")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
    assert response.headers["content-security-policy"] == "frame-ancestors 'self'"


def test_dashboard_data_reads_summary_and_advanced_metrics(tmp_path: Path, monkeypatch):
    run_id = "run_20261112_174713"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "rows_analysed": 120, "source_rows": 125, "kpis": [{"name": "Sales", "value": 42}],
    }), encoding="utf-8")
    (run_dir / "quality_report.json").write_text(json.dumps({
        "tables": {"orders": {"imputation_checks": [{"missing_filled": 3}]}}
    }), encoding="utf-8")
    (run_dir / "relational_analysis.json").write_text(json.dumps({
        "executed": True,
        "engine": "DuckDB test",
        "source": "Hive-partitioned master Parquet export",
        "query_count": 1,
        "kpis": {"fact_rows": 120},
        "insights": ["DuckDB scanned 120 fact rows."],
        "queries": [{"id": "fact_summary", "title": "Fact row count", "sql": "SELECT COUNT(*) FROM _hive_fact", "columns": ["fact_rows"], "rows": [{"fact_rows": 120}]}],
    }), encoding="utf-8")
    (run_dir / "advanced_metrics.csv").write_text(
        "analysis_type,metric,period,dimension,segment,statistic,value,unit,n\n"
        "growth,revenue,2026-10,month,,mom_growth,0.125,ratio,80\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    payload = api.get_dashboard_data(run_id)

    assert payload["available"] is True
    assert payload["run_id"] == run_id
    assert payload["summary"]["rows_analysed"] == 120
    assert payload["missing_values_handled"] == 3
    assert payload["metrics"]["columns"][:3] == ["analysis_type", "metric", "period"]
    assert payload["metrics"]["rows"][0]["value"] == 0.125
    assert payload["metrics"]["total_rows"] == 1
    assert payload["relational_analysis"]["kpis"]["fact_rows"] == 120


def test_dashboard_data_returns_empty_state_without_runs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    payload = api.get_dashboard_data()

    assert payload == {
        "available": False,
        "run_id": None,
        "summary": None,
        "missing_values_handled": 0,
        "relational_analysis": None,
        "metrics": {"columns": [], "rows": [], "total_rows": 0, "truncated": False},
    }


def test_dashboard_data_defaults_to_latest_run(tmp_path: Path, monkeypatch):
    for run_id, rows in (("run_20261112_174713", 12), ("run_20261113_090000", 24)):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "analysis_summary.json").write_text(json.dumps({"rows_analysed": rows}), encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    payload = api.get_dashboard_data()

    assert payload["run_id"] == "run_20261113_090000"
    assert payload["summary"]["rows_analysed"] == 24


def test_download_archive_includes_nested_reports_and_regenerates(tmp_path: Path, monkeypatch):
    run_id = "run_20261112_174713"
    run_dir = tmp_path / run_id
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True)
    (run_dir / "analysis_summary.json").write_text("{}", encoding="utf-8")
    (reports_dir / "executive_report.pdf").write_bytes(b"%PDF-test")
    (reports_dir / "executive_report.docx").write_bytes(b"PK-test")
    _write_approved_package(run_dir)
    (run_dir / ".private-token").write_text("must not ship", encoding="utf-8")
    (run_dir / "stale.zip").write_bytes(b"do not nest the previous archive")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    client = TestClient(api.app)
    response = client.get(f"/api/runs/{run_id}/archive")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/zip")
    assert "attachment" in response.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "analysis_summary.json" in names
        assert "reports/executive_report.pdf" in names
        assert "reports/executive_report.docx" in names
        assert ".private-token" not in names
        assert "stale.zip" not in names
        assert archive.testzip() is None

    (run_dir / "advanced_metrics.csv").write_text("analysis_type\n", encoding="utf-8")
    refreshed = client.get(f"/api/runs/{run_id}/archive")
    assert refreshed.status_code == 200
    with zipfile.ZipFile(BytesIO(refreshed.content)) as archive:
        assert "advanced_metrics.csv" in archive.namelist()


def test_download_archive_is_cached_until_run_artifacts_change(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_020202"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    report = run_dir / "executive_insight_report.pdf"
    report.write_bytes(b"report-one")
    _write_approved_package(run_dir)
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    client = TestClient(api.app)

    first = client.get(f"/api/runs/{run_id}/archive")
    assert first.status_code == 200
    cache_paths = list(run_dir.glob(".datapilot-deliverables-*.zip"))
    assert len(cache_paths) == 1
    cache_path = cache_paths[0]
    first_cache_mtime = cache_path.stat().st_mtime_ns

    repeated = client.get(f"/api/runs/{run_id}/archive")
    assert repeated.status_code == 200
    assert repeated.content == first.content
    assert cache_path.stat().st_mtime_ns == first_cache_mtime

    report.write_bytes(b"report-two-updated")
    refreshed = client.get(f"/api/runs/{run_id}/archive")
    assert refreshed.status_code == 200
    refreshed_caches = list(run_dir.glob(".datapilot-deliverables-*.zip"))
    assert len(refreshed_caches) == 1
    assert refreshed_caches[0] != cache_path
    assert refreshed_caches[0].stat().st_mtime_ns >= first_cache_mtime
    with zipfile.ZipFile(BytesIO(refreshed.content)) as archive:
        assert archive.read("executive_insight_report.pdf") == b"report-two-updated"


def test_file_download_refuses_unverified_partial_run_even_with_override(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_020203"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    report = run_dir / "executive_insight_report.pdf"
    report.write_bytes(b"report")
    (run_dir / "analyst_package_status.json").write_text(json.dumps({
        "status": "partial",
        "qa_audit": {"overall": "PASS", "checks": {"reconciliation": {"status": "PASS"}}},
    }), encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("DATAPILOT_ALLOW_UNVERIFIED_DELIVERY", "1")

    response = TestClient(api.app).get(f"/api/runs/{run_id}/files/{report.name}")

    assert response.status_code == 409
    assert "not completed" in response.json()["detail"]


def test_download_archive_refuses_a_failed_verified_package(tmp_path: Path, monkeypatch):
    run_id = "run_20261116_030303"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "executive_insight_report.pdf").write_bytes(b"report")
    (run_dir / "quality_report.pdf").write_bytes(b"quality")
    (run_dir / "analyst_package_status.json").write_text(json.dumps({
        "status": "failed",
        "verification": {"missing": ["analysis_workbook.xlsx"], "empty": [], "invalid": {}},
    }), encoding="utf-8")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)

    response = TestClient(api.app).get(f"/api/runs/{run_id}/archive")

    assert response.status_code == 409
    assert response.headers["content-type"].startswith("application/json")
    assert "completeness checks" in response.json()["detail"]


def test_email_run_returns_actionable_error_when_smtp_is_missing(tmp_path: Path, monkeypatch):
    run_id = "run_20261112_174713"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "executive_insight_report.pdf").write_bytes(b"report")
    (run_dir / "quality_report.pdf").write_bytes(b"quality")
    monkeypatch.setattr(api, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setenv("SMTP_USER", "")
    monkeypatch.setenv("SMTP_PASS", "")

    response = TestClient(api.app).post(
        f"/api/runs/{run_id}/email",
        json={"recipients": "analyst@example.com"},
    )

    assert response.status_code == 503
    payload = response.json()
    assert "SMTP_USER" in payload["detail"]
    assert "restart the backend" in payload["detail"]
