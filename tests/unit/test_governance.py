from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd

from agent.governance import apply_governance_outputs, detect_pii_columns


def test_governance_masks_contact_text_but_preserves_numeric_measures(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    frame = pd.DataFrame({
        "Revenue": [12.60, 99.04],
        "Price": [12.60, 99.04],
        "Quantity": [1, 2],
        "Email": ["jane@example.com", "john@example.com"],
        "Phone": ["+1 555-123-4567", "+1 555-987-6543"],
    })
    frame.to_csv(run_dir / "master_analytics.csv", index=False)

    result = apply_governance_outputs(
        run_dir,
        run_id="pii-regression-test",
        input_files=[],
    )

    assert set(result["pii_columns"]) == {"email", "phone"}
    exported = pd.read_csv(run_dir / "master_analytics.csv")
    for column in ("revenue", "price", "quantity"):
        assert exported[column].tolist() == frame[column.title()].tolist()
    assert exported["email"].tolist() != frame["Email"].tolist()
    assert exported["phone"].tolist() != frame["Phone"].tolist()
    assert all(value.endswith("4567") or value.endswith("6543") for value in exported["phone"])


def test_pii_detection_requires_explicit_identity_name_or_at_sign():
    frame = pd.DataFrame({
        "email_address": ["not an email"],
        "telephone": ["555-123-4567"],
        "reference": ["identifier@placeholder"],
        "revenue": ["sha256:should-stay"],
        "amount": [Decimal("12.50")],
        "customer_id": ["C-001"],
        "invoice": ["INV-001"],
        "stock_code": ["SKU-001"],
        "event_date": [pd.Timestamp("2026-11-20")],
        "enabled": [True],
        "age": [42],
    })

    assert detect_pii_columns(frame) == ["email_address", "telephone", "customer_id"]
