"""Unit tests for Phase 2 domain-agnostic Semantic Plan and Auto-Enrichment Analytics."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from agent.enrichment_analytics import (
    audit_temporal_anomalies,
    compute_geospatial_haversine,
    mine_free_text_columns,
    reconcile_monetary_ledgers,
)
from agent.semantic_plan import classify_geo_column, generate_and_execute_semantic_plan


def test_classify_geo_column_distinguishes_state_and_country() -> None:
    st = classify_geo_column("customer_state", ["SP", "RJ", "MG"])
    assert st is not None
    assert st["level"] == "state_province"
    assert st["share_label"] == "Customer State Share"

    ct = classify_geo_column("country", ["Brazil", "Germany", "United Kingdom"])
    assert ct is not None
    assert ct["level"] == "country"
    assert ct["share_label"] == "Country Share"


def test_generate_and_execute_semantic_plan_executes_valid_duckdb_kpis(tmp_path: Path, monkeypatch) -> None:
    con = duckdb.connect(":memory:")
    try:
        df = pd.DataFrame({
            "account_id": [f"ACC-{i % 12}" for i in range(60)],
            "plan_tier": ["Enterprise" if i % 3 == 0 else "Pro" for i in range(60)],
            "status": ["churned" if i % 6 == 0 else "active" for i in range(60)],
            "mrr_inr": [12000.0 if i % 3 == 0 else 3500.0 for i in range(60)],
            "customer_state": ["MH" if i % 2 == 0 else "KA" for i in range(60)],
            "signup_date": pd.date_range("2025-01-01", periods=60, freq="D").astype(str),
        })
        con.register("final_analytics_dataset", df)

        fake_llm_plan = json.dumps({
            "domain_context": "B2B SaaS Subscription",
            "primary_entity_grain": "account_id",
            "fact_table": "saas_accounts",
            "currency_or_unit": "INR",
            "lifecycle_exclusions": ["churned"],
            "geographic_columns": [
                {"column": "customer_state", "level": "state_province", "label": "Customer State", "share_label": "Customer State Share"}
            ],
            "custom_kpi_formulas": [
                {
                    "key": "active_arr",
                    "name": "Active Annual Recurring Revenue",
                    "sql": "SELECT SUM(mrr_inr * 12) FROM final_analytics_dataset WHERE LOWER(status) = 'active'",
                    "unit": "INR",
                    "grain": "account_id",
                },
                {
                    "key": "churn_rate_pct",
                    "name": "Account Churn Rate (%)",
                    "sql": "SELECT 100.0 * COUNT(*) FILTER (WHERE LOWER(status) = 'churned') / NULLIF(COUNT(*), 0) FROM final_analytics_dataset",
                    "unit": "percent",
                    "grain": "account_id",
                },
            ],
            "deep_dive_queries": [
                {
                    "title": "MRR and Churn by Plan Tier",
                    "category": "segment",
                    "sql": "SELECT plan_tier, COUNT(*) AS rows, SUM(mrr_inr) AS total_mrr FROM final_analytics_dataset GROUP BY 1 ORDER BY total_mrr DESC",
                },
                {
                    "title": "Blocked Non-SELECT Statement",
                    "category": "unsafe",
                    "sql": "DROP TABLE final_analytics_dataset",
                },
            ],
        })

        monkeypatch.setattr(
            "agent.semantic_plan.complete_prompt_task_sync",
            lambda *_a, **_kw: {"text": fake_llm_plan, "provider": "gemini", "model": "gemini-2.5-flash"},
        )
        profiles = {
            "saas_accounts": {
                "rows": len(df),
                "columns": [
                    {"name": c, "type": "DOUBLE" if "mrr" in c else "VARCHAR", "null_percent": 0.0, "distinct_count": int(df[c].nunique())}
                    for c in df.columns
                ],
            }
        }
        plan = generate_and_execute_semantic_plan(
            con,
            tmp_path,
            analysis_table="final_analytics_dataset",
            fact_name="saas_accounts",
            profiles=profiles,
            semantic_profiles={"saas_accounts": {"domain": "saas"}},
            model_schema={"factTable": "saas_accounts", "tables": []},
            currency={"code": "INR", "symbol": "₹"},
            use_ai=True,
        )
        assert (tmp_path / "semantic_plan.json").is_file()
        assert plan["domain_context"] == "B2B SaaS Subscription"
        kpi_map = {item["key"]: item["value"] for item in plan["executed_custom_kpis"]}
        assert abs(kpi_map["churn_rate_pct"] - (100.0 * 10 / 60)) < 0.01
        assert abs(kpi_map["active_arr"] - (50 * ((10 * 12000 + 40 * 3500) / 50) * 12)) < 1.0
        titles = [q["title"] for q in plan["executed_deep_dives"]]
        assert "MRR and Churn by Plan Tier" in titles
        assert "Blocked Non-SELECT Statement" not in titles
    finally:
        con.close()


def test_enrichment_analytics_geospatial_text_ledger_temporal(tmp_path: Path) -> None:
    con = duckdb.connect(":memory:")
    rng = np.random.default_rng(7)
    try:
        n = 120
        master_df = pd.DataFrame({
            "order_id": [f"O-{i:04d}" for i in range(n)],
            "origin_lat": np.where(np.arange(n) < 60, -23.55, -22.90),
            "origin_lng": np.where(np.arange(n) < 60, -46.63, -43.17),
            "dest_lat": rng.uniform(-25.0, -3.0, size=n),
            "dest_lng": rng.uniform(-50.0, -35.0, size=n),
            "freight_value": rng.uniform(12.0, 90.0, size=n),
            "delivery_days": rng.uniform(2.0, 22.0, size=n),
            "sla_breach": [1 if i % 4 == 0 else 0 for i in range(n)],
        })
        con.register("final_analytics_dataset", master_df)

        items_df = pd.DataFrame({
            "order_id": [f"O-{i:04d}" for i in range(n)],
            "price": [100.0 if i < 115 else 200.0 for i in range(n)],
            "freight_value": [10.0] * n,
        })
        payments_df = pd.DataFrame({
            "order_id": [f"O-{i:04d}" for i in range(n - 2)] + ["O-ORPHAN-1", "O-ORPHAN-2"],
            "payment_value": [110.0] * (n - 2) + [50.0, 50.0],
        })
        reviews_df = pd.DataFrame({
            "order_id": [f"O-{i:04d}" for i in range(n)],
            "review_score": [1 if i < 35 else 5 if i < 75 else 4 for i in range(n)],
            "review_comment_message": (
                ["Delivery was very late and packaging damaged completely upon arrival."] * 35
                + ["Great fast shipping product quality excellent recommended seller!"] * 40
                + [None] * (n - 75)  # Mixed null free text should still be mined!
            ),
        })
        con.register("clean_items", items_df)
        con.register("clean_payments", payments_df)
        con.register("clean_reviews", reviews_df)
        clean_tables = {"items": "clean_items", "payments": "clean_payments", "reviews": "clean_reviews"}

        geo_res = compute_geospatial_haversine(con, tmp_path, clean_tables, "final_analytics_dataset")
        assert geo_res["available"] is True
        assert geo_res["rows_computed"] == n
        assert (tmp_path / "geospatial_distance_analysis.csv").is_file()
        assert (tmp_path / "geospatial_distance_impact.png").is_file()
        assert isinstance(geo_res.get("feature_importance"), list)

        text_res = mine_free_text_columns(con, tmp_path, clean_tables, "final_analytics_dataset", use_ai=False)
        assert text_res["available"] is True
        assert (tmp_path / "text_mining_topics.csv").is_file()
        assert any("review_comment_message" in ins for ins in text_res["insights"])

        ledger_res = reconcile_monetary_ledgers(con, tmp_path, clean_tables)
        assert ledger_res["available"] is True
        assert (tmp_path / "monetary_reconciliation_audit.csv").is_file()
        comp = ledger_res["comparisons"][0]
        assert comp["variance_keys"] >= 3
        assert "variance_keys_gt_1e_6" in comp
        assert comp["variance_keys_gt_1e_6"] >= comp["variance_keys"]
        assert "raw_float_variance_keys" not in comp
        assert "ABS(left - right) > 1e-6" in comp["tolerance_basis"]
        assert "ROUND(ABS(left - right), 2) > 0.01" in comp["tolerance_basis"]
        assert "ROUND(ABS(left - right), 2) > 0.05" in comp["tolerance_basis"]
        audit_csv = pd.read_csv(tmp_path / "monetary_reconciliation_audit.csv")
        assert "variance_keys_gt_1e_6" in audit_csv.columns
        assert "raw_float_variance_keys" not in audit_csv.columns
        assert comp["left_only_orphans"] == 2
        assert comp["right_only_orphans"] == 2

        with (tmp_path / "invalid_timestamp_flags.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["source_table", "source_row", "column_name", "raw_value"])
            w.writerow(["orders", "10", "order_approved_at <= order_delivered_carrier_date", '{"approved": "2025-02-05T10:00:00", "carrier": "2025-02-04T08:00:00"}'])
            w.writerow(["orders", "11", "order_approved_at <= order_delivered_carrier_date", '{"approved": "2025-02-06T12:00:00", "carrier": "2025-02-05T06:00:00"}'])
        temp_res = audit_temporal_anomalies(tmp_path)
        assert temp_res["available"] is True
        assert (tmp_path / "temporal_anomaly_root_cause.csv").is_file()
        assert temp_res["failing_pairs"][0]["flagged_rows"] == 2
    finally:
        con.close()
