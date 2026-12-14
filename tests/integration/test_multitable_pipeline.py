from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agent.multi_pipeline import run_pipeline


def test_dirty_multitable_run_joins_without_fanout_and_audits_quarantine(tmp_path: Path):
    source = tmp_path / "input"
    output = tmp_path / "outputs"
    source.mkdir()
    pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "customer_id": ["c1", "c2", "c2"],
        "order_date": ["2024-01-01", "2024-01-04", "2024-01-06"],
        "delivery_date": ["2024-01-03", "2024-01-03", "2024-01-08"],
        "price": [100.0, 30.0, 0.0],
        "payment_type": ["card", "cash", "card"],
        "customer_state": ["SP", "RJ", "RJ"],
    }).to_csv(source / "orders.csv", index=False)
    pd.DataFrame({
        "customer_id": ["c1", "c2"],
        "customer_segment": ["repeat", "new"],
    }).to_csv(source / "customers.csv", index=False)

    result = run_pipeline(source, output, use_ai=False)
    run_dir = Path(result["output_dir"])
    master = pd.read_csv(run_dir / "final_analytics_dataset.csv")
    quarantine = pd.read_csv(run_dir / "quarantined_rows.csv")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert len(master) == 1
    assert len(quarantine) == 2
    assert set(quarantine["source_row_number"]) == {2, 3}
    assert manifest["business_rule_quarantine"]["rows_quarantined"] == 2
    assert result["quality"]["business_rule_quarantine"]["rows_quarantined"] == 2
    assert any(
        relationship["cardinality"] == "many-to-one"
        and relationship["fromTable"] == "orders"
        and relationship["toTable"] == "customers"
        for relationship in result["quality"]["applied_relationships"]
    )

    # The analyst-facing PDFs should carry actual chart image objects, not only
    # text describing figures that the reviewer cannot see.
    for report_name in ("executive_summary.pdf", "cleaning_audit.pdf", "quality_report.pdf", "profile.pdf", "eda.pdf"):
        report_bytes = (run_dir / report_name).read_bytes()
        assert b"/Subtype /Image" in report_bytes, f"{report_name} did not embed any chart images"

    eda = json.loads((run_dir / "eda.json").read_text(encoding="utf-8"))
    assert not any("see quality_report.pdf" in insight for insight in eda["key_insights"])
