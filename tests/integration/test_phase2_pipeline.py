from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

import agent.multi_pipeline as multi_pipeline
import main
from agent.verification import ExclusionImpact, MetricEvidence


def _partition_frame(start: int, count: int, first_date: str) -> pd.DataFrame:
    dates = pd.date_range(first_date, periods=count, freq="D")
    return pd.DataFrame({
        "Transaction ID": [f"T{index:06d}" for index in range(start, start + count)],
        "Event Date": dates,
        "Region": ["North" if index % 2 else "South" for index in range(count)],
        "Units": [1 + index % 5 for index in range(count)],
    })


def test_excel_sheets_union_only_with_temporal_partition_evidence(tmp_path: Path):
    source = tmp_path / "activity.xlsx"
    with pd.ExcelWriter(source, engine="openpyxl") as writer:
        _partition_frame(0, 40, "2020-01-01").to_excel(writer, sheet_name="Year 2020-2021", index=False)
        _partition_frame(40, 40, "2021-01-01").to_excel(writer, sheet_name="Year 2021-2022", index=False)

    con = duckdb.connect(":memory:")
    registry, metadata, decisions = multi_pipeline.register_sources(
        con, [source], tmp_path / "staging", return_metadata=True,
    )
    try:
        assert len(registry) == 1
        assert next(iter(metadata.values()))["source_kind"] == "excel_union"
        assert decisions[0]["action"] == "union"
        assert decisions[0]["partition_kind"] == "temporal"
        table = next(iter(registry.values()))
        assert con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 80
    finally:
        con.close()


def test_actuals_and_budget_sheets_remain_separate(tmp_path: Path):
    source = tmp_path / "plan.xlsx"
    rows = pd.DataFrame({
        "Record ID": [f"R{index:05d}" for index in range(60)],
        "Posting Date": pd.date_range("2024-01-01", periods=60, freq="D"),
        "Amount": [100.0 + index for index in range(60)],
    })
    with pd.ExcelWriter(source, engine="openpyxl") as writer:
        rows.to_excel(writer, sheet_name="Actuals", index=False)
        rows.to_excel(writer, sheet_name="Budget", index=False)

    con = duckdb.connect(":memory:")
    registry, metadata, decisions = multi_pipeline.register_sources(
        con, [source], tmp_path / "staging", return_metadata=True,
    )
    try:
        assert len(registry) == 2
        assert all(item["source_kind"] == "excel" for item in metadata.values())
        assert decisions[0]["action"] == "separate"
        assert "distinct scenario" in decisions[0]["reason"]
    finally:
        con.close()


def test_many_to_many_join_is_reported_and_blocked():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE fact_events (account_id VARCHAR, amount DOUBLE)")
    con.executemany("INSERT INTO fact_events VALUES (?, ?)", [("a1", 10.0), ("a1", 12.0), ("a2", 8.0)])
    con.execute("CREATE TABLE account_tags (account_id VARCHAR, tag VARCHAR)")
    con.executemany("INSERT INTO account_tags VALUES (?, ?)", [("a1", "x"), ("a1", "y"), ("a2", "z")])
    tables = {"fact_events": "fact_events", "account_tags": "account_tags"}
    profiles = {
        "fact_events": {"columns": [{"name": "account_id", "type": "VARCHAR"}, {"name": "amount", "type": "DOUBLE"}]},
        "account_tags": {"columns": [{"name": "account_id", "type": "VARCHAR"}, {"name": "tag", "type": "VARCHAR"}]},
    }
    try:
        assert multi_pipeline.detect_joins(con, "fact_events", tables, profiles) == []
        candidates = multi_pipeline.detect_joins(con, "fact_events", tables, profiles, include_blocked=True)
        assert len(candidates) == 1
        assert candidates[0]["cardinality"] == "N:M"
        assert candidates[0]["join_allowed"] is False
        assert "blocked" in candidates[0]["block_reason"]
    finally:
        con.close()


def test_derived_revenue_is_verified_with_cancellation_and_modifier_caveats(tmp_path: Path):
    rows = []
    for index in range(120):
        cancelled = index < 4
        rows.append({
            "Invoice": f"{'C' if cancelled else 'I'}{index:06d}",
            "Stock Code": f"SKU-{index:05d}",
            "Description": "Standard product",
            "Invoice Date": (pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)).strftime("%d/%m/%Y %H:%M"),
            "Quantity": 1 + index % 4,
            "Price": f"${2.5 + index / 10:,.2f}",
            "Discount": 0.0,
            "Status": "Cancelled" if cancelled else "Completed",
        })
    source = tmp_path / "retail_lines.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    con = duckdb.connect(":memory:")
    registry = multi_pipeline.register_sources(con, [source], tmp_path / "staging")
    try:
        raw = registry["retail_lines"]
        quality = multi_pipeline.make_clean_table(con, raw, "clean_retail_lines")
        assert quality["metric_definition"]["status"] == "proposed"
        assert quality["metric_definition"]["formula"] == "Quantity * Price"
        assert "Discount" in quality["metric_definition"]["modifier_columns_detected"]
        quarantine = multi_pipeline.quarantine_business_rule_rows(
            con, "clean_retail_lines", "retail_lines", quality["columns"],
        )
        assert quarantine["rows"] == 4
        assert sum(item["rows"] for item in quarantine["rules"] if "cancel" in item["rule"].lower()) >= 4
        profile_frame = con.execute('SELECT * EXCLUDE ("__agent_source_row__") FROM "clean_retail_lines"').fetchdf()
        from agent.semantic_profile import profile_dataset
        semantic = profile_dataset(profile_frame, source_name="retail_lines")
        value = con.execute('SELECT SUM("revenue") FROM "clean_retail_lines"').fetchone()[0]
        result = multi_pipeline.verify_metric(MetricEvidence(
            metric_name="revenue", value=value, unit="currency", expected_unit="currency",
            units_compatible=True, formula=quality["metric_definition"]["exact_expression"],
            formula_is_derived=True, formula_valid=True,
            formula_assumptions=tuple(quality["metric_definition"]["assumptions"]),
            expected_numeric=True,
            numeric_parse_rate=min(quality["metric_definition"]["numeric_parse_rates"].values()),
            exclusions={"cancelled_transactions": ExclusionImpact(quarantine["rows"], reason="Cancellation signals excluded from eligible revenue scope.")},
        ))
        assert any(column.name == "revenue" and column.role == "metric" for column in semantic.columns)
        assert result.reportable is True
        codes = {item.code for item in result.findings}
        assert "eligible_row_exclusion" in codes
        assert "formula_assumptions" in codes
        assert value > 0
    finally:
        con.close()


def test_default_cli_routes_through_generic_pipeline(tmp_path: Path, monkeypatch, capsys):
    calls = {}

    def generic_runner(**kwargs):
        calls.update(kwargs)
        return {
            "output_dir": str(tmp_path / "out" / "run_generic"),
            "files": [], "kpis": {"total_revenue_or_amount": 123.0},
            "quality": {"gate_status": "PASS"}, "domain_analysis": {},
            "analyst_package": {},
        }

    monkeypatch.setattr(multi_pipeline, "run_pipeline", generic_runner)
    code = main.main(["--input-dir", str(tmp_path / "input"), "--output-dir", str(tmp_path / "out"), "--no-package"])
    assert code == 0
    assert calls["use_ai"] is False
    output = capsys.readouterr().out
    assert "Analysis complete" in output
    assert "total_revenue_or_amount" in output
    assert "GMV" not in output


def test_default_cli_executes_generic_pipeline_on_retail_schema(tmp_path: Path, capsys):
    input_dir = tmp_path / "realistic_input"
    input_dir.mkdir()
    rows = pd.DataFrame({
        "Invoice": [f"{'C' if index < 3 else 'I'}{index:06d}" for index in range(100)],
        "Stock Code": [f"SKU-{index % 20:04d}" for index in range(100)],
        "Description": ["Product category A" if index % 2 else "Product category B" for index in range(100)],
        "Invoice Date": pd.date_range("2024-01-01", periods=100, freq="D").strftime("%d/%m/%Y %H:%M"),
        "Quantity": [1 + index % 4 for index in range(100)],
        "Price": [2.25 + index / 20 for index in range(100)],
        "Discount": [0.05 if index % 10 == 0 else 0.0 for index in range(100)],
        "Status": ["Cancelled" if index < 3 else "Completed" for index in range(100)],
    })
    rows.to_csv(input_dir / "retail_orders.csv", index=False)
    output_dir = tmp_path / "output"

    assert main.main([
        "--input-dir", str(input_dir), "--output-dir", str(output_dir), "--no-package",
    ]) == 0
    output = capsys.readouterr().out
    assert "Analysis complete" in output
    run_dir = next(output_dir.glob("run_*"))
    import json
    audit = json.loads((run_dir / "metric_verification.json").read_text(encoding="utf-8"))
    definition = audit["tables"]["retail_orders"]["definition"]
    assert definition["status"] == "proposed"
    assert definition["formula"] == "Quantity * Price"
    assert "Discount" in definition["modifier_columns_detected"]
    assert audit["master_metric"]["reportable"] is True
    findings = audit["master_metric"]["findings"]
    assert any(item["code"] == "eligible_row_exclusion" for item in findings)
