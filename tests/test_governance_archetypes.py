from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from agent.governance import apply_governance_outputs, preserve_raw_baseline


def _frame_for(name: str) -> pd.DataFrame:
    if name == "retail":
        return pd.DataFrame({
            "Order ID": ["O-2", "O-1", "O-1"],
            "Order Date": ["2024-02-01", "2024-01-15", "2024-01-15"],
            "Revenue": ["100.00", "50.00", "50.00"],
            "Country": [" US ", "UK", "UK"],
        })
    if name == "churn":
        return pd.DataFrame({
            "Customer ID": ["C1", "C2", "C3"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "Churn": [True, False, False],
            "Monthly Charges": [99.5, 60.0, 45.0],
        })
    return pd.DataFrame({
        "Full Name": ["Jane Doe", "John Roe"],
        " Email Address ": ["jane@example.com", "john@example.com"],
        "Phone": ["+1 555-123-4567", "+1 555-987-6543"],
        "Customer ID": ["CUST-100", "CUST-200"],
        "Messy   Header": ["  alpha  ", "beta"],
        "Duplicate": [1, 1],
    })


def test_governance_applies_across_three_archetypes(tmp_path: Path):
    for name in ("retail", "churn", "pii"):
        source_dir = tmp_path / name
        source_dir.mkdir()
        source = source_dir / f"{name}_messy.csv"
        raw = _frame_for(name)
        raw.to_csv(source, index=False, encoding="utf-8")
        original_sha = hashlib.sha256(source.read_bytes()).hexdigest()

        run_dir = tmp_path / f"run_{name}"
        run_dir.mkdir()
        checksums = preserve_raw_baseline([source], run_dir)
        assert checksums[source.name] == original_sha

        raw.to_csv(run_dir / "master_analytics.csv", index=False, encoding="utf-8")
        result = apply_governance_outputs(
            run_dir,
            run_id=f"verify-{name}",
            input_files=[source],
            master_csv="master_analytics.csv",
        )

        assert (run_dir / "raw" / source.name).read_bytes() == source.read_bytes()
        assert (run_dir / "run_manifest.json").exists()
        assert (run_dir / "Privacy_&_PII_Audit.csv").exists()
        assert (run_dir / "privacy_pii_audit.md").exists()
        assert (run_dir / "metric_reconciliation_signoff.csv").exists()

        exported = pd.read_csv(run_dir / "master_analytics.csv", encoding="utf-8")
        assert all(str(column).islower() or "_" in str(column) for column in exported.columns)
        assert all(" " not in str(column) for column in exported.columns)

        if name == "pii":
            assert {"full_name", "email_address", "phone"} & set(result["pii_columns"])
            text = (run_dir / "master_analytics.csv").read_text(encoding="utf-8")
            assert "jane@example.com" not in text
            assert "Jane Doe" not in text
