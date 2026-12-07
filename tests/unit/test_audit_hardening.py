"""Regression tests for the audit hardening pass (governance, sign-off, reports, workbook)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.governance import (  # noqa: E402
    _luhn_ok, finalize_reconciliation_signoff, pii_column_report, detect_pii_columns, _write_signoff,
)
from agent.analyst_package import _clean_insight_title  # noqa: E402


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "email_id": ["a@x.com", "b@y.org"],
        "Customer Name": ["Claire Gute", "Darren Powers"],
        "contact": ["+91 98765 43210", "+91 91234 56789"],
        "phone_no": [9876543210, 9123456780],
        "order_id": [1234567890123, 1234567890124],
        "address_type": ["Home", "Office"],
        "Description": ["WHITE HANGING HEART", "RED RETROSPOT BAG"],
        "ref": ["ABCDE1234F", "PQRST5678K"],
        "Country": ["United Kingdom", "EIRE"],
        "Customer ID": [12346, 12347],
        "note": ["see a@b.com please", "call me"],
        "Price": [2.5, 3.0],
    })


def test_pii_detection_catches_email_id_names_numeric_phones_and_value_patterns():
    found = set(detect_pii_columns(_frame()))
    assert {"email_id", "Customer Name", "phone_no", "contact", "ref", "note"} <= found


def test_pii_detection_has_no_false_positives_on_ids_categories_and_money():
    found = set(detect_pii_columns(_frame()))
    assert not ({"order_id", "address_type", "Description", "Country", "Price"} & found)
    assert "Customer ID" in found


def test_luhn_never_raises_on_non_digit_input():
    assert _luhn_ok("4111111111111111") is True
    assert _luhn_ok("+91 98765 43210") is False
    assert _luhn_ok("") is False


def test_signoff_is_not_a_hardcoded_pass(tmp_path):
    row = _write_signoff(tmp_path, run_id="r", utc_timestamp="t", master_rows=10, reconciliation=None)
    assert row["reconciliation_status"] == "NOT_VERIFIED"
    recon = {"row_counts": {"raw_ingested_rows": 100, "duplicate_rows_removed": 10, "blank_rows_removed": 0,
                            "sparse_rows_removed": 0, "business_rule_quarantined_rows": 5, "eligible_rows": 85},
             "metric_totals": {"raw_normalized_total": 1000.0, "after_deduplication_total": 900.0, "all_eligible_revenue": 950.0}}
    ok = _write_signoff(tmp_path, run_id="r", utc_timestamp="t", master_rows=85, reconciliation=recon)
    assert ok["reconciliation_status"] == "PASS" and ok["duplicate_rows"] == 10 and ok["quarantined_rows"] == 5
    assert ok["returns_netted"] == "NO" and ok["eligible_minus_raw_net"] == 50.0
    recon["row_counts"]["eligible_rows"] = 80
    assert _write_signoff(tmp_path, run_id="r", utc_timestamp="t", master_rows=85, reconciliation=recon)["reconciliation_status"] == "FAIL"


def test_finalize_signoff_updates_manifest(tmp_path):
    (tmp_path / "run_manifest.json").write_text('{"run_id":"run_1","utc_timestamp":"2026-01-01T00:00:00Z","row_count":85}')
    recon = {"row_counts": {"raw_ingested_rows": 100, "duplicate_rows_removed": 10, "business_rule_quarantined_rows": 5, "eligible_rows": 85}, "metric_totals": {}}
    out = finalize_reconciliation_signoff(tmp_path, recon)
    assert out["reconciliation_status"] == "PASS"
    assert pd.read_csv(tmp_path / "metric_reconciliation_signoff.csv").loc[0, "raw_rows"] == 100
    assert '"raw_row_count": 100' in (tmp_path / "run_manifest.json").read_text()


@pytest.mark.parametrize("text", [
    "The strongest month-of-year total is month 11 at 2,949,532.79; this groups all observed years by calendar month.",
    "Top __agent_revenue_class by revenue is merchandise (19,645,843.81).",
    "Regional revenue ranges from Nigeria (140.39) to United Kingdom (17,399,219.31); relative spread is large.",
])
def test_insight_titles_are_never_cut_mid_word_and_hide_internal_names(text):
    title = _clean_insight_title(text)
    assert "__agent" not in title
    assert len(title) <= 92
    assert not title.endswith((" ", ",", ";"))
    if title.endswith("\u2026"):
        assert text.startswith(title[:-1].rstrip())


def test_apply_governance_masks_email_id_and_numeric_phone_and_discloses_pseudonymous_ids(tmp_path):
    from agent.governance import apply_governance_outputs
    run_dir = tmp_path / "run_20260101_000000"
    run_dir.mkdir()
    src = tmp_path / "source.csv"
    src.write_text("x\n1\n")
    pd.DataFrame({
        "Email ID": ["jane@corp.com", "raj@corp.in"], "phone_no": [9876543210, 9123456780], "Customer ID": [101, 102],
        "Country": ["UK", "IN"], "revenue": [10.5, 20.0],
    }).to_csv(run_dir / "master_analytics.csv", index=False)
    apply_governance_outputs(run_dir, run_id="run_20260101_000000", input_files=[src])
    masked = pd.read_csv(run_dir / "master_analytics.csv")
    assert "@corp" not in " ".join(masked["email_id"].astype(str))
    assert not masked["phone_no"].astype(str).str.contains("987654").any()
    assert masked["revenue"].tolist() == [10.5, 20.0] and masked["country"].tolist() == ["UK", "IN"]
    audit = pd.read_csv(run_dir / "Privacy_&_PII_Audit.csv")
    assert {"email_id", "phone_no"} <= set(audit["column"]) and list(audit.columns) == ["column", "detection", "kind", "action", "business_rule"]
    assert audit.loc[audit["column"] == "customer_id", "action"].iloc[0] == "masked_or_hashed"
    assert masked["customer_id"].astype(str).tolist() != ["101", "102"]
    signoff = pd.read_csv(run_dir / "metric_reconciliation_signoff.csv")
    assert signoff.loc[0, "reconciliation_status"] == "NOT_VERIFIED"   # never a fabricated PASS
    assert not list(run_dir.glob("*.tmp"))                               # atomic write left no temp file
