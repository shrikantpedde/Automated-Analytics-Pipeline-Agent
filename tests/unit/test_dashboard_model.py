"""End-to-end: real analyst package -> dashboard model -> API route."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.analyst_package import build_analyst_package  # noqa: E402
from agent.dashboard_model import load_dashboard_model  # noqa: E402


def _make_run(tmp_path: Path, rows: int = 600) -> Path:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frame = pd.DataFrame({
        "order_id": [f"O{i:05d}" for i in range(rows)],
        "order_date": dates.strftime("%Y-%m-%d"),
        "country": rng.choice(["UK", "DE", "FR", "ES"], rows, p=[.6, .2, .1, .1]),
        "category": rng.choice(["A", "B", "C"], rows),
        "order_status": rng.choice(["delivered", "shipped", "processing"], rows),
        "quantity": rng.integers(1, 9, rows),
        "unit_price": np.round(rng.uniform(2, 40, rows), 2),
    })
    frame["revenue"] = (frame["quantity"] * frame["unit_price"]).round(2)
    run_dir = tmp_path / "run_20260101_000000"
    run_dir.mkdir()
    frame.to_csv(run_dir / "master_analytics.csv", index=False)
    build_analyst_package(run_dir, run_id="run_20260101_000000", input_files=["sales.csv"], analysis_csv="master_analytics.csv")
    return run_dir


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return _make_run(tmp_path_factory.mktemp("dash"))


def test_model_has_cube_governance_and_bounded_records(run_dir):
    model = load_dashboard_model(run_dir, max_records=100)
    assert model["available"] is True
    cube = model["cube"]
    assert cube["periods"] and cube["rows"] and cube["dims"]
    assert len(model["period_bounds"]) == len(cube["periods"])
    assert all(b is None or (len(b) == 2 and b[0] <= b[1]) for b in model["period_bounds"])
    gov = model["governance"]
    assert gov["generated_at"].endswith("Z") and gov["data_source"] and gov["row_count_clean"] == 600
    assert model["records"]["held"] <= 100 and model["records"]["truncated"] is True
    assert model["records"]["columns"] and all(len(r) == len(model["records"]["columns"]) for r in model["records"]["rows"])


def test_cube_totals_tie_to_source(run_dir):
    model = load_dashboard_model(run_dir)
    cube = model["cube"]
    total = sum(row[-3] for row in cube["rows"]) + sum(row[-3] for row in cube["undated_rows"])
    source = pd.read_csv(run_dir / "master_analytics.csv")["revenue"].sum()
    assert total == pytest.approx(source, rel=1e-6)


def test_dimension_keys_map_to_record_columns(run_dir):
    model = load_dashboard_model(run_dir)
    cols = set(model["records"]["columns"])
    mapped = [v for v in model["dim_keys"].values() if v]
    assert mapped and all(v in cols for v in mapped)
    assert "order_status" in {dimension["key"] for dimension in model["cube"]["dims"]}


def test_missing_dashboard_returns_unavailable_not_error(tmp_path):
    empty = tmp_path / "run_20260101_000001"
    empty.mkdir()
    model = load_dashboard_model(empty)
    assert model["available"] is False and model["reason"]


def test_missing_dashboard_during_exports_reports_progress_instead_of_missing_payload(tmp_path):
    run_dir = tmp_path / "run_20260101_000004"
    run_dir.mkdir()

    model = load_dashboard_model(run_dir, exports_status="running")

    assert model["available"] is False
    assert "still being generated" in model["reason"]
    assert "Neither an embedded dashboard cube" not in model["reason"]


def test_payload_rebuilds_dashboard_cube_when_html_cube_is_missing(tmp_path):
    run_dir = tmp_path / "run_20260101_000002"
    run_dir.mkdir()
    (run_dir / "dashboard_payload.json").write_text(
        json.dumps({
            "metadata": {
                "generated_at": "2026-01-01T00:00:00Z",
                "dataset_version": "v1",
                "row_count_raw": 2,
                "row_count_clean": 2,
                "data_source": "test",
                "kpi_definitions": [],
                "caveats": [],
            },
            "filters": {
                "date_field": "event_date",
                "dimensions": [{"key": "group_name", "label": "Group", "values": ["A", "B"]}],
            },
            "kpis": [{"key": "total_value", "label": "Total value", "metric_key": "amount", "aggregation": "sum", "value": 30, "baseline": None, "variance_pct": None}],
            "charts": [],
            "records": [
                {"event_date": "2024-01-03", "group_name": "A", "amount": 10},
                {"event_date": "2024-02-04", "group_name": "B", "amount": 20},
            ],
        }),
        encoding="utf-8",
    )

    model = load_dashboard_model(run_dir)

    assert model["available"] is True
    assert model["cube"]["periods"] == ["2024-01", "2024-02"]
    assert model["cube"]["dims"][0]["values"] == ["A", "B"]
    assert sum(row[-3] for row in model["cube"]["rows"]) == 30
    assert model["records"]["held"] == 2
    assert "bounded dashboard payload" in model["records"]["unavailable_reason"]


def test_payload_rollup_fallback_uses_full_aggregates_and_currency(tmp_path):
    run_dir = tmp_path / "run_20260101_000003"
    run_dir.mkdir()
    (run_dir / "dashboard_payload.json").write_text(json.dumps({
        "metadata": {
            "generated_at": "2026-01-01T00:00:00Z", "dataset_version": "v2",
            "row_count_raw": 3, "row_count_clean": 3, "data_source": "test",
            "currency_code": "EUR", "currency_symbol": "€", "kpi_definitions": [], "caveats": [],
        },
        "filters": {"date_field": "event_date", "dimensions": [{"key": "region", "label": "Region", "values": ["A", "B"]}]},
        "kpis": [{"key": "primary_metric", "label": "Revenue", "metric_key": "revenue", "aggregation": "sum", "value": 120.0, "baseline": None, "variance_pct": None}],
        "charts": [],
        "records": [{"event_date": "2026-01-01", "region": "A", "revenue": 20.0}],
        "rollup": {
            "periods": ["2026-01"], "partial": [False],
            "dims": [{"key": "region", "label": "Region", "values": ["A", "B"]}],
            "rows": [[0, 0, 70.0, 2, 2], [0, 1, 50.0, 1, 1]], "undated_rows": [],
            "missing_date_rows": 0, "all_time_value": 120.0, "all_time_rows": 3,
            "order_unique": False, "grain": "Month", "has_time": True,
        },
    }), encoding="utf-8")

    model = load_dashboard_model(run_dir)
    assert model["available"] is True
    assert model["currency_code"] == "EUR" and model["currency_symbol"] == "€"
    assert model["cube"]["all_time_rows"] == 3
    assert sum(row[-3] for row in model["cube"]["rows"]) == 120.0
    assert model["meta"]["all_time_value"] == 120.0
    assert model["records"]["held"] == 1


def test_api_route_serves_model(run_dir, monkeypatch):
    stub = types.ModuleType("agent.emailer")
    stub.parse_recipients = lambda *a, **k: []
    stub.submit_email = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "agent.emailer", stub)
    from fastapi.testclient import TestClient
    import agent.api as api
    import agent.dashboard_model as dashboard_model
    monkeypatch.setattr(api, "OUTPUT_ROOT", run_dir.parent)
    original_loader = dashboard_model.load_dashboard_model
    calls = []

    def counted_loader(*args, **kwargs):
        calls.append(1)
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(dashboard_model, "load_dashboard_model", counted_loader)
    client = TestClient(api.app)
    ok = client.get(f"/api/runs/{run_dir.name}/dashboard-model")
    assert ok.status_code == 200 and ok.json()["available"] is True
    assert ok.headers["cache-control"].startswith("private, max-age=")
    assert ok.headers.get("etag")
    again = client.get(f"/api/runs/{run_dir.name}/dashboard-model")
    assert again.status_code == 200 and again.json() == ok.json()
    assert len(calls) == 1
    payload = run_dir / "dashboard_payload.json"
    payload.write_text(payload.read_text(encoding="utf-8") + " ", encoding="utf-8")
    changed = client.get(f"/api/runs/{run_dir.name}/dashboard-model")
    assert changed.status_code == 200
    assert len(calls) == 2
    assert client.get("/api/runs/not_a_run/dashboard-model").status_code == 404
