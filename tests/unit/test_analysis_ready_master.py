from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from agent.analyst_package import _use_winsorized_analysis_columns
from agent.analyst_package.presentation import dashboard_dimensions
from agent.analysis_ready import prepare_master_analytics_for_eda


def _analytics_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "order_id": [f"O{i}" for i in range(7)],
        "customer_id": ["C1", "C1", "C2", "C3", "C3", "C3", "C4"],
        "order_status": ["delivered", "shipped", "canceled", "processing", "delivered", "delivered", "invoiced"],
        "order_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02", "2024-03-01", "2024-03-02", "2024-03-03"]),
        "delivered_customer_date": pd.to_datetime(["2024-01-05", None, None, None, None, "2024-03-05", None]),
        "estimated_delivery_date": pd.to_datetime(["2024-01-04", "2024-01-08", "2024-02-05", "2024-02-09", "2024-03-08", "2024-03-06", "2024-03-10"]),
        "product_category": ["A", "", "B", None, "C", "A", "B"],
        "city": [None, "Leeds", "Leeds", "", "London", "London", "Leeds"],
        "segment": ["Retail", None, "SMB", "SMB", "Retail", "SMB", "Retail"],
        "quantity": [2, 1, 3, 2, 0, 4, 2],
        "sales": [100.01, 100.00, 75.15, 20.00, 0.00, 4000.00, 10.02],
        "freight_value": [10.00, 12.25, 8.50, 4.20, 0.0, 99.97, None],
        "payment_value": ["100.01", "100.00", "75.15", "20.00", "0.00", "4000.00", ""],
        "heart_rate": [60.0, 61.0, 59.0, 62.0, 58.0, 500.0, None],
        "mrr_change": [29.0, 29.0, -29.0, 99.0, 29.0, -29.0, 12000.0],
        "all_missing_measure": [None] * 7,
    })


def test_master_eda_preparation_cleans_dimensions_and_adds_lifecycle_and_numeric_audit():
    con = duckdb.connect()
    try:
        source = _analytics_frame()
        con.register("source_frame", source)
        con.execute("CREATE TABLE master_source AS SELECT * FROM source_frame")

        prepared = prepare_master_analytics_for_eda(con, "master_source")
        audit = prepared["audit"]
        result = con.execute(f'SELECT * FROM "{prepared["table"]}" ORDER BY order_id').fetchdf()

        assert result["product_category"].tolist() == ["A", "Uncategorized", "B", "Uncategorized", "C", "A", "B"]
        assert result["city"].tolist() == ["Unknown", "Leeds", "Leeds", "Unknown", "London", "London", "Leeds"]
        assert result["segment"].tolist()[1] == "Unknown"
        assert result.loc[1, "delivered_customer_date"] is pd.NaT or pd.isna(result.loc[1, "delivered_customer_date"])
        assert "is_delivered" in result and "delivery_status_flag" in result
        assert result.loc[0, "is_delivered"] == "True"
        assert result.loc[1, "delivery_status_flag"] == "in_progress"
        assert result.loc[2, "delivery_status_flag"] == "not_applicable"
        assert result.loc[3, "delivery_status_flag"] == "in_progress"
        assert result.loc[4, "delivery_status_flag"] == "delivered_date_missing"
        assert result.loc[6, "is_delivered"] == "Unknown"
        assert result.loc[6, "delivery_status_flag"] == "unknown"
        assert result.loc[0, "delivery_duration_days"] == pytest.approx(4)
        assert result.loc[0, "delivery_delay_days"] == pytest.approx(1)
        assert result.loc[0, "unit_price"] == pytest.approx(50.005)
        assert pd.isna(result.loc[4, "unit_price"])
        assert result["order_period"].tolist() == ["2024-01", "2024-01", "2024-02", "2024-02", "2024-03", "2024-03", "2024-03"]
        assert result["heart_rate_missing_flag"].tolist() == [False, False, False, False, False, False, True]
        assert result["heart_rate_outlier_flag"].tolist()[-2] is True
        assert result.loc[5, "heart_rate"] == 500.0
        assert result.loc[5, "heart_rate_analysis"] < 500.0
        assert result.loc[6, "heart_rate"] == pytest.approx(60.5)
        assert result.loc[5, "heart_rate_raw_audit"] == pytest.approx(500.0)
        assert result["mrr_change"].sum() == pytest.approx(source["mrr_change"].sum())
        assert (result["mrr_change"] < 0).sum() == (source["mrr_change"] < 0).sum()
        assert result["mrr_change_analysis"].max() < result["mrr_change"].max()
        assert result["all_missing_measure_missing_flag"].all()
        assert result["all_missing_measure"].isna().all()
        assert result["sales"].sum() == pytest.approx(source["sales"].sum(), abs=0.001)
        assert result["sales_outlier_flag"].any()
        assert result["sales_analysis"].max() < result["sales"].max()
        assert result["sales_raw_audit"].sum() == pytest.approx(source["sales"].sum(), abs=0.001)
        assert result["payment_value"].dtype.kind == "f"
        assert result["payment_value"].isna().sum() == 1
        assert sum(float(value) for value in result["payment_value_raw_audit"] if value) == pytest.approx(
            sum(float(value) for value in source["payment_value"] if value), abs=0.001
        )
        statistical_frame = _use_winsorized_analysis_columns(result.copy())
        assert statistical_frame["sales"].max() == pytest.approx(result["sales_analysis"].max())
        assert statistical_frame["heart_rate"].max() == pytest.approx(result["heart_rate_analysis"].max())
        assert statistical_frame["mrr_change"].max() == pytest.approx(result["mrr_change_analysis"].max())
        assert "sales_analysis" not in statistical_frame
        assert "sales_raw_audit" not in statistical_frame
        stats_table = prepared["statistics_table"]
        assert con.execute(f'SELECT MAX(sales) FROM "{stats_table}"').fetchone()[0] == pytest.approx(
            result["sales_analysis"].max()
        )
        assert "sales_analysis" not in {
            row[0] for row in con.execute(f'DESCRIBE SELECT * FROM "{stats_table}"').fetchall()
        }
        assert result["freight_value"].dtype.kind == "f"
        assert "freight_value" not in {item["column"] for item in audit["categorical_columns"]}
        assert pd.isna(result.loc[6, "freight_value"])
        assert "entity_value_tier" in result
        assert audit["row_count"] == len(source)
        assert {"heart_rate", "sales", "mrr_change"}.issubset({item["column"] for item in audit["outlier_columns"]})
    finally:
        con.close()


def test_master_eda_preparation_handles_empty_tables_without_inventing_values():
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE empty_master (category VARCHAR, measure DOUBLE)")
        prepared = prepare_master_analytics_for_eda(con, "empty_master")
        audit = prepared["audit"]
        assert audit["row_count"] == 0
        assert con.execute(f'SELECT COUNT(*) FROM "{prepared["table"]}"').fetchone()[0] == 0
        assert con.execute(f"SELECT COUNT(*) FROM pragma_table_info('{prepared['table']}')").fetchone()[0] == 2
    finally:
        con.close()


def test_numeric_lifecycle_durations_keep_semantic_nulls_and_missing_flags():
    con = duckdb.connect()
    try:
        con.register("duration_frame", pd.DataFrame({
            "delivery_days": [2.0, 3.0, 4.0, None, 6.0, 7.0, 8.0],
            "delivery_delay_days": [-1.0, 0.0, 1.0, None, 2.0, 3.0, 4.0],
        }))
        con.execute("CREATE TABLE durations AS SELECT * FROM duration_frame")
        prepared = prepare_master_analytics_for_eda(con, "durations")
        frame = con.execute(f'SELECT * FROM "{prepared["table"]}"').fetchdf()
        assert frame["delivery_days_missing_flag"].tolist() == [False, False, False, True, False, False, False]
        assert frame["delivery_delay_days_missing_flag"].tolist() == [False, False, False, True, False, False, False]
        assert frame["delivery_days"].isna().sum() == 1
        assert frame["delivery_delay_days"].isna().sum() == 1
        assert prepared["audit"]["imputation_checks"] == []
    finally:
        con.close()


def test_dashboard_dimension_priority_keeps_business_filters_ahead_of_derived_flags():
    frame = pd.DataFrame({
        "delivery_status_flag": ["delivered", "in_progress", "delivered", "not_applicable"],
        "entity_value_tier": ["Tier 1", "Tier 2", "Tier 1", "Tier 3"],
        "order_status": ["delivered", "shipped", "canceled", "delivered"],
        "customer_state": ["CA", "NY", "CA", "WA"],
        "product_categories": ["Books", "Garden", "Books", "Toys"],
        "seller_states": ["TX", "CA", "NY", "WA"],
        "payment_methods": ["Card", "Cash", "Card", "Wire"],
    })

    assert dashboard_dimensions(frame, ["delivery_status_flag", "entity_value_tier", "order_status"]) == [
        "product_categories", "customer_state", "payment_methods", "order_status", "entity_value_tier",
    ]


def test_dashboard_payment_filter_prefers_methods_and_rejects_numeric_measures():
    frame = pd.DataFrame({
        "payment_value": [float(index) for index in range(100)],
        "payment_installments": [1, 2, 3, 4, 5] * 20,
        "payment_method": ["Card", "Cash", "Wire", "Card"] * 25,
        "category": ["A", "B"] * 50,
    })

    dimensions = dashboard_dimensions(
        frame, ["payment_value", "payment_installments", "payment_method", "category"]
    )
    assert dimensions[0] == "category"
    assert "payment_method" in dimensions
    assert "payment_value" not in dimensions
