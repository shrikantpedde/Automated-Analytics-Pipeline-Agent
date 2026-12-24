from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from agent.analyst_package.qa_gate import run_qa_audit, validate_executive_summary_registry
from agent.multi_pipeline import run_pipeline
from agent.semantic_profile import profile_dataset


def _isolated_env(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setenv("DATAPILOT_OUTPUT_ROOT", str(root / "outputs"))
    monkeypatch.setenv("DATAPILOT_JOB_STATE_ROOT", str(root / "job_state"))
    monkeypatch.setenv("DATAPILOT_UPLOAD_ROOT", str(root / "uploads"))
    monkeypatch.setenv("DATAPILOT_STAGED_UPLOAD_ROOT", str(root / "staged"))


def test_p0_1_flat_order_sku_no_doubled_primary_metric_and_qa_catches_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "sku_in"
    out_root = tmp_path / "sku_out"
    raw_dir.mkdir()

    # Flat order_id + sku table (order-grain quarantine suppressed because sku is a line discriminator).
    # Total across 30 lines = 3,435.00.
    rows = []
    # 15 orders x 2 skus = 30 lines; sum = 15 * (129 + 100) = 3,435.00
    for i in range(1, 16):
        oid = f"ORD-{i:03d}"
        dt = f"2025-01-{(i % 28) + 1:02d}"
        cid = f"CUST-{(i % 7) + 1:02d}"
        rows.append({
            "order_id": oid,
            "sku": f"SKU-{i:02d}-A",
            "order_date": dt,
            "customer_id": cid,
            "region": "North" if i % 2 == 0 else "South",
            "amount": 129.00,
        })
        rows.append({
            "order_id": oid,
            "sku": f"SKU-{i:02d}-B",
            "order_date": dt,
            "customer_id": cid,
            "region": "North" if i % 2 == 0 else "South",
            "amount": 100.00,
        })
    pd.DataFrame(rows).to_csv(raw_dir / "flat_order_sku.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    reg = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    canon_val = float(reg["canonical_revenue"]["value"])
    assert canon_val == pytest.approx(3435.00, abs=0.01)

    es_text = (run_dir / "executive_summary.md").read_text(encoding="utf-8")
    assert "6,870" not in es_text
    assert "| Total Primary Metric |" not in es_text or "| Total Primary Metric | 3,435.00 |" in es_text

    # Negative test: inject a contradicting "| Total Primary Metric | 6,870.00 |" into executive_summary.md
    # and assert QA gate FAILS reconciliation.
    tampered_dir = tmp_path / "tampered_sku"
    shutil.copytree(run_dir, tampered_dir)
    tampered_es = tampered_dir / "executive_summary.md"
    tampered_es.write_text(
        tampered_es.read_text(encoding="utf-8").replace(
            "| Amount |", "| Total Primary Metric | 6,870.00 |\n| Amount |"
        )
        if "| Amount |" in tampered_es.read_text(encoding="utf-8")
        else tampered_es.read_text(encoding="utf-8") + "\n| Total Primary Metric | 6,870.00 |\n",
        encoding="utf-8",
    )
    reg_issues = validate_executive_summary_registry(tampered_dir, reg)
    assert reg_issues, "QA must FAIL when executive_summary.md prints a primary metric total diverging from canonical_revenue"


def test_p0_2_saas_event_labels_aggregation_and_distinct_entities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "saas_in"
    out_root = tmp_path / "saas_out"
    raw_dir.mkdir()

    # 480-event SaaS table across 74 unique accounts, mean(mrr_change) = 100.75
    rows = []
    # Construct 480 events with exact mean 100.75 (sum = 48360.0) across 74 unique account_ids.
    event_types = ["expansion", "renewal", "contraction", "upgrade"]
    mrr_deltas = [80.75, 120.75, 90.75, 110.75]  # exact mean = 100.75
    for idx in range(480):
        acct = f"ACCT-{(idx % 74) + 1:03d}"
        mrr_val = mrr_deltas[idx % len(mrr_deltas)]
        rows.append({
            "event_id": f"EVT-{idx + 1:04d}",
            "account_id": acct,
            "event_date": f"2025-{(idx % 12) + 1:02d}-{(idx % 28) + 1:02d}",
            "event_type": event_types[idx % len(event_types)],
            "plan_tier": "Enterprise" if idx % 3 == 0 else "Growth",
            "currency": "USD",
            "mrr_change": mrr_val,
        })
    pd.DataFrame(rows).to_csv(raw_dir / "saas_events.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert qa["overall"] == "PASS", f"Expected QA PASS on SaaS dataset: {qa}"

    es_text = (run_dir / "executive_summary.md").read_text(encoding="utf-8")
    assert "Total Revenue Or Amount" not in es_text
    assert "eligible orders" not in es_text.lower()
    assert "| Distinct Primary Entities | 480.00 |" not in es_text
    assert "| Distinct Primary Entities | 480 |" not in es_text
    assert "74" in es_text

    # Negative QA check: tampered executive_summary with Total Revenue Or Amount for mean or 480.00 entities must FAIL
    reg = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    bad_dir = tmp_path / "tampered_saas"
    shutil.copytree(run_dir, bad_dir)
    (bad_dir / "executive_summary.md").write_text(
        es_text + "\n| Total Revenue Or Amount | 100.75 |\n| Distinct Primary Entities | 480.00 |\n",
        encoding="utf-8",
    )
    issues = validate_executive_summary_registry(bad_dir, reg)
    assert any("Total Revenue" in msg or "mean" in msg or "non-sum" in msg.lower() for msg in issues), issues
    assert any("Distinct Primary Entities" in msg or "480" in msg for msg in issues), issues


def test_p1_3_manufacturing_mixed_currency_reconciles_and_blocks_cross_currency_secondary_avg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "mfg_in"
    out_root = tmp_path / "mfg_out"
    raw_dir.mkdir()

    currencies = ["USD", "EUR", "INR"]
    plants = ["Plant-A", "Plant-B", "Plant-C"]
    rows = []
    for i in range(480):
        ccy = currencies[i % 3]
        unit_cost = 10.0 + (i % 7) * 2.0 + (5.0 if ccy == "INR" else 0.0)
        qty = 10 + (i % 5)
        rows.append({
            "batch_id": f"BATCH-{i + 1:04d}",
            "plant_id": plants[i % 3],
            "supplier_id": f"SUP-{(i % 12) + 1:02d}",
            "production_date": f"2025-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}",
            "currency": ccy,
            "production_cost": round(unit_cost * qty, 2),
            "unit_cost": unit_cost,
            "units_produced": qty,
            "scrap_units": i % 4,
            "rework_units": i % 3,
            "supplier_delay_days": float(i % 6),
        })
    pd.DataFrame(rows).to_csv(raw_dir / "manufacturing_ops.csv", index=False)

    res = run_pipeline(raw_dir, out_root, use_ai=False)
    run_dir = Path(res["output_dir"])
    qa = json.loads((run_dir / "qa_audit_report.json").read_text(encoding="utf-8"))
    assert qa["overall"] == "PASS", f"Manufacturing QA failed: {qa}"

    # Secondary monetary KPI (Avg Unit Cost) must NOT appear as a single unconverted cross-currency scalar average
    es_text = (run_dir / "executive_summary.md").read_text(encoding="utf-8")
    md_text = (run_dir / "executive_insight_report.md").read_text(encoding="utf-8")
    reg = json.loads((run_dir / "metrics_registry.json").read_text(encoding="utf-8"))
    custom_kpi_names = [str(k.get("name") or "") for k in (reg.get("custom_kpis") or [])]
    assert not any("unit cost" in name.casefold() and not any(c in name.upper() for c in ("USD", "EUR", "INR")) for name in custom_kpi_names), custom_kpi_names
    assert "| Average Unit Cost |" not in es_text
    assert "| Avg Unit Cost |" not in es_text
    assert "Average Unit Cost" not in md_text or "mixed" in md_text.lower()


def _assert_nested_and_scalar_parquet(
    df_nested: pd.DataFrame,
    work_dir: Path,
    source_prefix: str,
    pipeline_rows: int = 300,
) -> None:
    profile_nested = profile_dataset(df_nested, source_name=f"{source_prefix}_nested")
    assert profile_nested.columns
    assert profile_nested.columns[0].non_null_count + profile_nested.columns[0].null_count == len(df_nested)
    assert any(c.name == "product_ids" for c in profile_nested.columns)

    in_nested = work_dir / "in_nested"
    out_nested = work_dir / "out_nested"
    in_nested.mkdir(parents=True, exist_ok=True)
    df_nested.head(pipeline_rows).to_parquet(in_nested / f"{source_prefix}_nested.parquet", index=False)
    res_nested = run_pipeline(in_nested, out_nested, use_ai=False)
    assert Path(res_nested["output_dir"]).is_dir()

    scalar_cols = [c for c in df_nested.columns if c not in {"product_ids", "seller_ids", "payment_types"}]
    in_scalar = work_dir / "in_scalar"
    out_scalar = work_dir / "out_scalar"
    in_scalar.mkdir(parents=True, exist_ok=True)
    scalar_path = in_scalar / f"{source_prefix}_scalar.parquet"
    df_nested[scalar_cols].head(pipeline_rows).to_parquet(scalar_path, index=False)
    df_scalar = pd.read_parquet(scalar_path)
    profile_scalar = profile_dataset(df_scalar, source_name=f"{source_prefix}_scalar")
    assert profile_scalar.columns[0].non_null_count + profile_scalar.columns[0].null_count == len(df_scalar)
    res_scalar = run_pipeline(in_scalar, out_scalar, use_ai=False)
    assert Path(res_scalar["output_dir"]).is_dir()


def test_p1_4_semantic_profile_parquet_nested_array_columns_and_scalar_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _isolated_env(monkeypatch, tmp_path / "env")

    categories = ["Electronics", "Home", "Books", "Apparel"]
    n_rows = 60
    synth_table = pa.table(
        {
            "order_id": pa.array([f"ORD-{i + 1:04d}" for i in range(n_rows)], type=pa.string()),
            "customer_id": pa.array([f"CUST-{(i % 15) + 1:02d}" for i in range(n_rows)], type=pa.string()),
            "order_date": pa.array(
                [f"2025-{(i % 2) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_rows)],
                type=pa.string(),
            ),
            "category": pa.array([categories[i % len(categories)] for i in range(n_rows)], type=pa.string()),
            "amount": pa.array([round(25.0 + (i % 7) * 15.5, 2) for i in range(n_rows)], type=pa.float64()),
            "product_ids": pa.array(
                [
                    None
                    if i % 5 == 0
                    else ([f"PROD-{i:03d}-A", f"PROD-{i:03d}-B"] if i % 3 == 0 else [f"PROD-{i:03d}-A"])
                    for i in range(n_rows)
                ],
                type=pa.list_(pa.string()),
            ),
            "seller_ids": pa.array(
                [
                    None if i % 6 == 0 else [f"SELL-{(i % 4) + 1:02d}", f"SELL-{(i % 3) + 5:02d}"]
                    for i in range(n_rows)
                ],
                type=pa.list_(pa.string()),
            ),
            "payment_types": pa.array(
                [
                    None if i % 7 == 0 else (["credit_card", "voucher"] if i % 2 == 0 else ["debit_card"])
                    for i in range(n_rows)
                ],
                type=pa.list_(pa.string()),
            ),
        }
    )
    synth_parquet_path = tmp_path / "synthetic_nested.parquet"
    pq.write_table(synth_table, synth_parquet_path)

    df_synth = pd.read_parquet(synth_parquet_path)
    _assert_nested_and_scalar_parquet(df_synth, tmp_path / "synth", "synthetic_master")

    parquet_path = Path("data/processed/master_analytics.parquet")
    if parquet_path.is_file():
        df_local = pd.read_parquet(parquet_path).head(1500)
        _assert_nested_and_scalar_parquet(df_local, tmp_path / "local", "master_analytics")


def test_p1_5_header_only_csv_fails_fast_without_broken_partial_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated_env(monkeypatch, tmp_path / "env")
    raw_dir = tmp_path / "empty_in"
    out_root = tmp_path / "empty_out"
    raw_dir.mkdir()
    (raw_dir / "header_only.csv").write_text("order_id,customer_id,order_date,amount\n", encoding="utf-8")

    with pytest.raises(ValueError, match="EMPTY_INPUT_NO_DATA_ROWS"):
        run_pipeline(raw_dir, out_root, use_ai=False)

    # Must not leave behind a broken partial/failed analyst_package_status.json directory
    status_files = list(out_root.rglob("analyst_package_status.json"))
    assert status_files == [], f"Unexpected partial run directories left behind: {status_files}"
