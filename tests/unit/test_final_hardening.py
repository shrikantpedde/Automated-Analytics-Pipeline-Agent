"""Unit tests for the final hardening pass: date parsing, returns netting, like-for-like YoY, currency, decisions, sidecar masking."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.analyst_package.decisions import build_executive_decisions  # noqa: E402
from agent.currency import currency_from_column_names, detect_symbol_currency, money_text, unit_statement  # noqa: E402
from agent.date_parsing import parse_dates, parse_dates_report  # noqa: E402
from agent.governance import finalize_sidecar, protected_output_path, redact_profile_stats  # noqa: E402
from agent.returns_netting import apply_return_netting, plan_return_matches  # noqa: E402
from agent.yoy import compute_like_for_like, month_span_label  # noqa: E402


# ------------------------------------------------------------------ date parsing
@pytest.mark.parametrize("values,expected,fmt", [
    (["12/1/2010 8:26", "12/31/2010 9:02", "1/5/2011 10:00", "2/28/2011 14:30"], ["2010-12-01", "2010-12-31", "2011-01-05", "2011-02-28"], "%m/%d/%Y %H:%M"),
    (["01/12/2010 08:26", "31/12/2010 09:02", "05/01/2011 10:00", "28/02/2011 14:30"], ["2010-12-01", "2010-12-31", "2011-01-05", "2011-02-28"], "%d/%m/%Y %H:%M"),
    (["12/31/2011", "01/05/2011", "02/28/2011"], ["2011-12-31", "2011-01-05", "2011-02-28"], "%m/%d/%Y"),
    (["31/12/2011", "05/01/2011", "28/02/2011"], ["2011-12-31", "2011-01-05", "2011-02-28"], "%d/%m/%Y"),
    (["2011-12-09 09:15:00", "2011-12-10 10:00:00"], ["2011-12-09", "2011-12-10"], "ISO8601"),
])
def test_consistent_regional_columns_parse_fully_and_correctly(values, expected, fmt):
    out, rep = parse_dates_report(pd.Series(values))
    assert [d.date().isoformat() for d in out] == expected
    assert rep["formats"][0] == fmt and rep["parsed"] == len(values)


def test_mixed_format_column_never_collapses_to_nat_and_ambiguity_is_reported():
    mixed = pd.Series(["2011-12-09 09:15:00", "31/01/2011 09:15", "12/31/2011 10:00:15", "5 May 2024", "March 3, 2024", None, "garbage"])
    out = parse_dates(mixed)
    assert out.notna().sum() == 5 and out.isna().tolist()[-2:] == [True, True]
    _, rep = parse_dates_report(pd.Series(["03/04/2024", "05/06/2024"]))
    assert rep["ambiguous_day_month"] is True and rep["formats"][0] == "%d/%m/%Y"   # tie -> day-first, flagged


def test_parse_dates_handles_empty_native_and_timezone_inputs():
    assert parse_dates(pd.Series([None, "", " "])).isna().all()
    native = pd.Series(pd.to_datetime(["2024-01-02"]))
    assert parse_dates(native).iloc[0] == native.iloc[0]
    assert str(parse_dates(pd.Series(["2024-03-01T10:00:00Z"]), utc=True).iloc[0].tz) == "UTC"


def test_duckdb_date_plan_flags_native_and_regional_ties(monkeypatch: pytest.MonkeyPatch):
    import agent.multi_pipeline as multi_pipeline

    monkeypatch.setattr(multi_pipeline, "_DATE_FORMATS", ("%d/%m/%Y", "%m/%d/%Y"))

    class CountTie:
        def execute(self, _query: str):
            return self

        def fetchone(self):
            return (2, 2, 2, 0)  # native, D/M, M/D, Excel serial

    expression, formats, ambiguous = multi_pipeline._date_parse_plan(CountTie(), "dates", '"date_text"')
    assert ambiguous is True
    assert formats[0] == "%d/%m/%Y"
    assert expression.index("try_strptime") < expression.index("TRY_CAST")


def test_epoch_timestamp_names_are_recognized_without_broad_ts_substrings():
    from agent.multi_pipeline import _is_excel_date_name

    for name in ("ts", "unix_time", "unix_ts", "epoch", "epoch_time", "timestamp_s", "timestamp_ms"):
        assert _is_excel_date_name(name)
    assert not _is_excel_date_name("products")


def test_compact_postal_and_government_identifiers_are_kept_as_text(tmp_path: Path):
    from agent.format_ingest import csv_identifier_type_overrides

    source = tmp_path / "identifiers.csv"
    headers = ("zipcode", "postalcode", "pincode", "zip", "ssn", "ein", "iban", "sku", "upc")
    source.write_text(",".join(headers) + "\n" + ",".join(["02108"] * len(headers)) + "\n", encoding="utf-8")
    overrides = csv_identifier_type_overrides(source, ",")
    assert set(overrides) == set(headers)
    assert set(overrides.values()) == {"VARCHAR"}


def test_excel_total_prefix_is_not_a_footer_and_hidden_sheets_are_skipped(tmp_path: Path, caplog):
    from openpyxl import Workbook

    from agent.format_ingest import _excel_xlsx_to_csv

    source = tmp_path / "clinical.xlsx"
    staging = tmp_path / "staging"
    staging.mkdir()
    workbook = Workbook()
    visible = workbook.active
    visible.title = "Vitals"
    visible.append(["Category", "Value"])
    visible.append(["Total Cholesterol", 218])
    visible.append(["Grand Total", 218])
    hidden = workbook.create_sheet("Lookup")
    hidden.sheet_state = "veryHidden"
    hidden.append(["Helper", "Value"])
    hidden.append(["Total Assets", 99])
    workbook.save(source)

    with caplog.at_level("WARNING"):
        converted = _excel_xlsx_to_csv(source, staging, include_metadata=True)
    assert len(converted) == 1
    frame = pd.read_csv(converted[0][1], dtype=str, keep_default_na=False)
    assert frame["Category"].tolist() == ["Total Cholesterol"]
    assert converted[0][2]["footer_rows_skipped"] == 1
    assert "hidden worksheet" in caplog.text.casefold()


def test_cleaner_retains_sparse_nonempty_sensor_event_and_reports_observation():
    from agent.multi_pipeline import make_clean_table

    rows = [{
        "__agent_source_row__": index,
        "SensorID": f"S{index:03d}",
        "Reading": float(index),
        "Status": "normal",
        "Note": "routine",
    } for index in range(1, 101)]
    rows.append({"__agent_source_row__": 101, "SensorID": None, "Reading": 999.0, "Status": None, "Note": None})
    con = duckdb.connect()
    try:
        con.register("input_rows", pd.DataFrame(rows))
        con.execute("CREATE TABLE raw_sensor AS SELECT * FROM input_rows")
        quality = make_clean_table(con, "raw_sensor", "clean_sensor")
        assert quality["sparse_rows_removed"] == 0
        assert quality["_sparse_rows_observed"] == 1
        assert con.execute("SELECT COUNT(*) FROM clean_sensor").fetchone()[0] == 101
        assert con.execute("SELECT COUNT(*) FROM clean_sensor WHERE Reading = 999").fetchone()[0] == 1
    finally:
        con.close()


def test_generic_headline_uses_derived_quantity_times_unit_price():
    from agent.multi_pipeline import _generic_joined_dataset, make_clean_table

    con = duckdb.connect()
    try:
        con.register("input_rows", pd.DataFrame({
            "__agent_source_row__": [1, 2],
            "TransactionID": ["T1", "T2"],
            "Quantity": [3, 1],
            "UnitPrice": [10.0, 12.0],
        }))
        con.execute("CREATE TABLE raw_lines AS SELECT * FROM input_rows")
        quality = make_clean_table(con, "raw_lines", "clean_lines")
        assert quality["metric_definition"]["status"] == "proposed"
        _, kpis = _generic_joined_dataset(
            con, "SELECT * FROM clean_lines", "raw_lines", quality["columns"],
            fact_table="clean_lines", metric_definition=quality["metric_definition"],
            fact_quality=quality, applied_relationships=[],
        )
        assert kpis["total_revenue_or_amount"] == pytest.approx(42.0)
    finally:
        con.close()


def test_generic_headline_does_not_sum_unit_price_when_derivation_is_blocked():
    from agent.multi_pipeline import _generic_joined_dataset

    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE lines (Quantity BIGINT, UnitPrice DOUBLE)")
        con.execute("INSERT INTO lines VALUES (3, 10), (1, 12)")
        columns = [{"name": row[0], "type": row[1]} for row in con.execute("DESCRIBE lines").fetchall()]
        _, kpis = _generic_joined_dataset(
            con, "SELECT * FROM lines", "lines", columns,
            fact_table="lines", metric_definition={"status": "blocked"},
            fact_quality={}, applied_relationships=[],
        )
        assert "total_revenue_or_amount" not in kpis
    finally:
        con.close()


def test_generic_headline_prefers_explicit_line_total_over_unit_price():
    from agent.multi_pipeline import _generic_joined_dataset

    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE lines (Quantity BIGINT, UnitPrice DOUBLE, LineTotal DOUBLE)")
        con.execute("INSERT INTO lines VALUES (3, 10, 30), (1, 12, 12)")
        columns = [{"name": row[0], "type": row[1]} for row in con.execute("DESCRIBE lines").fetchall()]
        _, kpis = _generic_joined_dataset(
            con, "SELECT * FROM lines", "lines", columns,
            fact_table="lines", metric_definition={"status": "not_proposed"},
            fact_quality={}, applied_relationships=[],
        )
        assert kpis["total_revenue_or_amount"] == pytest.approx(42.0)
    finally:
        con.close()


# ------------------------------------------------------------------ returns netting (DuckDB)
def _table(rows):
    df = pd.DataFrame(rows, columns=["__agent_source_row__", "Invoice", "StockCode", "Quantity", "Price", "InvoiceDate", "Customer ID"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["revenue"] = df["Quantity"] * df["Price"]
    con = duckdb.connect()
    con.register("d", df)
    con.execute("CREATE TABLE clean AS SELECT * FROM d")
    cols = [{"name": r[0], "type": r[1]} for r in con.execute("DESCRIBE clean").fetchall()]
    return con, cols


def test_tables_without_reversals_are_left_completely_untouched():
    con, cols = _table([(1, "A1", "X", 2, 3.0, "2024-01-01", 1), (2, "A2", "Y", 1, 9.5, "2024-01-02", 2)])
    assert plan_return_matches(con, "clean", cols) is None
    assert con.execute("SELECT SUM(revenue) FROM clean").fetchall()[0][0] == pytest.approx(15.5)


def test_netting_bridge_ties_and_handles_full_partial_and_unmatched():
    con, cols = _table([
        (1, "581483", "MEGA", 80995, 2.08, "2011-12-09 09:15:00", 16446), (2, "C581484", "MEGA", -80995, 2.08, "2011-12-09 09:27:00", 16446),
        (3, "100", "A", 10, 3.0, "2011-01-01 00:00:00", 1), (4, "C101", "A", -4, 3.0, "2011-01-05 00:00:00", 1),
        (5, "C104", "Z", -2, 9.0, "2011-03-01 00:00:00", 3), (6, "105", "Q", 7, 2.0, "2011-03-02 00:00:00", None)])
    plan = plan_return_matches(con, "clean", cols)
    con.execute("DELETE FROM clean WHERE Quantity < 0")                        # what business-rule quarantine does
    summary, audit = apply_return_netting(con, "clean", "fact", cols, plan)
    assert summary["applied"] and summary["sale_rows_fully_reversed"] == 1 and summary["sale_rows_partially_reversed"] == 1
    assert summary["gross_sales"] - summary["matched_returns"] == pytest.approx(summary["net_revenue"])
    assert summary["net_revenue"] == pytest.approx(6 * 3.0 + 7 * 2.0)
    assert summary["unmatched_returns"] == pytest.approx(2 * 9.0)              # C104 has no original sale
    assert summary["net_after_all_credits"] == pytest.approx(summary["net_revenue"] - 18.0)
    assert con.execute("SELECT COUNT(*) FROM clean WHERE StockCode = 'MEGA'").fetchall()[0][0] == 0
    assert summary["largest_reversals"][0]["units"] == 80995 and not audit.empty


def test_null_safe_quarantine_never_deletes_rows_whose_predicate_is_unknown():
    from agent.multi_pipeline import quarantine_business_rule_rows
    con = duckdb.connect()
    df = pd.DataFrame({"__agent_source_row__": [1, 2, 3, 4], "Description": ["WIDGET", None, "POSTAGE", None], "Price": [2.0, 3.0, 4.0, 5.0], "Quantity": [1, 1, 1, 1]})
    con.register("d", df)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    cols = [{"name": r[0], "type": r[1]} for r in con.execute("DESCRIBE t").fetchall()]
    # This fixture tests retail-specific postage exclusion and must opt into
    # the retail archetype; generic finance/HR tables retain the same text.
    result = quarantine_business_rule_rows(con, "t", "t", cols, domain="retail")
    assert result["rows"] == 1                                                 # only POSTAGE is a violation
    assert con.execute("SELECT COUNT(*) FROM t").fetchall()[0][0] == 3         # NULL descriptions are kept, not silently dropped


# ------------------------------------------------------------------ like-for-like YoY
def test_like_for_like_compares_overlapping_complete_months_and_flags_partial_year():
    monthly = {}
    for y, jan_nov, dec in ((2010, 8966272.97, 816007.73), (2011, 9111826.15, 635010.04)):
        for m in range(1, 12):
            monthly[(y, m)] = jan_nov / 11
        monthly[(y, 12)] = dec
    r = compute_like_for_like(monthly, date(2011, 12, 9))
    assert r["basis"] == "like_for_like" and r["months_label"] == "Jan\u2013Nov" and r["dropped_partial_month"] == "Dec 2011"
    assert r["growth"] == pytest.approx(0.0162, abs=2e-4)                      # +1.6%, not the naive -0.4%
    assert 9746836.19 / 9783280.70 - 1 == pytest.approx(-0.0037, abs=1e-4)


def test_like_for_like_uses_full_years_when_both_complete_and_rejects_gaps():
    full = {(y, m): 100.0 * (1.1 if y == 2024 else 1.0) for y in (2023, 2024) for m in range(1, 13)}
    r = compute_like_for_like(full, date(2024, 12, 31))
    assert r["basis"] == "full_year" and r["growth"] == pytest.approx(0.10)
    assert compute_like_for_like({(2020, 1): 1.0, (2022, 1): 2.0}, date(2022, 1, 31))["status"] == "non_consecutive"
    assert compute_like_for_like({(2024, 1): 1.0}, date(2024, 1, 31)) is None
    assert month_span_label([1, 2, 3, 5, 6, 11]) == "Jan\u2013Mar, May\u2013Jun, Nov"


# ------------------------------------------------------------------ currency
def test_currency_detection_is_whole_token_and_never_guesses():
    assert currency_from_column_names(["audience", "fraud_flag", "winrate", "Quantity", "decade"]) is None
    assert currency_from_column_names(["Price_GBP"]) == "GBP" and currency_from_column_names(["AmountEUR"]) == "EUR"
    assert currency_from_column_names(["Sales (USD)"]) == "USD"
    assert detect_symbol_currency("\u00a3")["code"] == "GBP" and detect_symbol_currency("\u00a3")["confidence"] == "high"
    assert detect_symbol_currency("$")["confidence"] == "low" and detect_symbol_currency("?") is None
    assert money_text(20349660.9, "GBP") == "GBP 20,349,660.90" and money_text(20349660.9, None) == "20,349,660.90"
    assert "not specified" in unit_statement(None) and "GBP" in unit_statement({"code": "GBP", "source": "x"})


def test_declared_currency_override(monkeypatch):
    from agent.currency import detect_currency
    monkeypatch.setenv("DATAPILOT_CURRENCY", "gbp")
    found = detect_currency(None, None, {}, [])
    assert found and found["code"] == "GBP" and "declared" in found["source"]


# ------------------------------------------------------------------ decisions
def test_decisions_are_always_three_distinct_and_deduplicated_by_theme():
    ctx = SimpleNamespace(
        strategic_insights=[{"executive_headline": "h", "actionable_recommendation": "Deploy re-engagement offers to At-Risk accounts", "observation": "o"}],
        recommendations=[{"action": "Target the 46 at-risk customers with an offer", "priority": 1}, {"action": "Plan around the Nov peak seasonal index", "priority": 2}],
        insights=[], issues=None, analysis=None)
    out = build_executive_decisions(ctx, 3)
    assert [d["rank"] for d in out] == [1, 2, 3] and len({d["decision"] for d in out}) == 3
    assert sum("risk" in d["decision"].lower() for d in out) == 1               # one retention decision, not two rewordings
    empty = SimpleNamespace(strategic_insights=[], recommendations=[], insights=[], issues=None, analysis=None)
    assert len(build_executive_decisions(empty, 3)) == 3


# ------------------------------------------------------------------ sidecar masking + profile redaction
def test_quarantine_snapshots_and_outlier_flags_are_masked_fail_closed(tmp_path):
    raw = protected_output_path(tmp_path / "quarantined_rows.csv")
    pd.DataFrame({"source_table": ["t"], "source_row_number": [1], "quarantine_reason": ["cancel"],
                  "source_values_json": [json.dumps({"Customer Name": "Asha Rao", "email_id": "asha@example.com", "Phone No": 9876543210,
                                                     "Comments": "mail me at x@y.com or 99999 88888", "Quantity": -3})]}).to_csv(raw, index=False)
    stats = finalize_sidecar(raw, tmp_path / "quarantined_rows.csv", "run_x")
    text = (tmp_path / "quarantined_rows.csv").read_text(encoding="utf-8")
    assert stats["masked_cells"] >= 1 and not raw.exists()
    for leaked in ("Asha Rao", "asha@example.com", "9876543210", "x@y.com", "99999 88888"):
        assert leaked not in text
    assert '""Quantity""' in text or "Quantity" in text                       # non-PII fields survive
    flags = protected_output_path(tmp_path / "outlier_flags.csv")
    pd.DataFrame({"source_table": ["t"], "source_row": [1], "column_name": ["phone_no"], "value": ["9876543210"], "q1": ["1"], "q3": ["2"], "iqr": ["1"],
                  "lower_bound": ["0"], "upper_bound": ["3"]}).to_csv(flags, index=False)
    finalize_sidecar(flags, tmp_path / "outlier_flags.csv", "run_x")
    assert "9876543210" not in (tmp_path / "outlier_flags.csv").read_text(encoding="utf-8")


def test_sidecar_masking_failure_is_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_GOVERNANCE_FAIL_OPEN", "1")
    raw = protected_output_path(tmp_path / "quarantined_rows.csv")
    raw.write_text("source_values_json\n{not json but has a@b.com}\n", encoding="utf-8")
    import agent.governance as gov
    monkeypatch.setattr(gov, "_protect_snapshot", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        finalize_sidecar(raw, tmp_path / "quarantined_rows.csv", "run_x")
    assert not (tmp_path / "quarantined_rows.csv").exists() and not raw.exists()   # nothing unmasked survives a failure


def test_profile_redaction_hides_min_max_of_pii_but_not_of_normal_columns():
    assert redact_profile_stats("email_id", "VARCHAR", "a@x.com", "z@x.com")[:2] == ("[redacted: PII]", "[redacted: PII]")
    assert redact_profile_stats("Phone No", "BIGINT", 7000000000, 9999999999)[4] is True
    assert redact_profile_stats("Price", "DOUBLE", 0.5, 99.0, 12.0, 10.0) == (0.5, 99.0, 12.0, 10.0, False)
    assert redact_profile_stats("Comments", "VARCHAR", "ok", "see a@b.com", sample_values=["ok", "see a@b.com"])[4] is True
