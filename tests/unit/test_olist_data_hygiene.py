from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pandas as pd

from agent.domains.olist_plugin import normalize_olist_source_tables
from agent.governance import apply_governance_outputs


def _register_tables(connection: duckdb.DuckDBPyConnection, tables: dict[str, pd.DataFrame]):
    clean_tables: dict[str, str] = {}
    profiles: dict[str, dict[str, object]] = {}
    for index, (name, frame) in enumerate(tables.items()):
        physical = f"source_{index}"
        connection.register("incoming_frame", frame)
        connection.execute(f'CREATE TABLE "{physical}" AS SELECT * FROM incoming_frame')
        connection.unregister("incoming_frame")
        clean_tables[name] = physical
        profiles[name] = {
            "rows": len(frame),
            "columns": [
                {"name": row[0], "type": row[1]}
                for row in connection.execute(f'DESCRIBE "{physical}"').fetchall()
            ],
        }
    return clean_tables, profiles


def test_olist_source_tables_are_cleaned_without_losing_useful_rows(tmp_path: Path):
    duplicate_geo = {
        "__agent_source_row__": 1,
        "geolocation_zip_code_prefix": "1151",
        "geolocation_lat": -23.5,
        "geolocation_lng": -46.6,
        "geolocation_city": "* São Paulo",
        "geolocation_state": "SP",
    }
    tables = {
        "olist_geolocation_dataset": pd.DataFrame([
            duplicate_geo,
            {**duplicate_geo, "__agent_source_row__": 2},
            {**duplicate_geo, "__agent_source_row__": 3, "geolocation_zip_code_prefix": "22222", "geolocation_lat": 12.0},
        ]),
        "olist_sellers_dataset": pd.DataFrame([
            {"seller_id": "s1", "seller_zip_code_prefix": "1151", "seller_city": "Lages - SC", "seller_state": "SC"},
            {"seller_id": "s2", "seller_zip_code_prefix": "04482255", "seller_city": "04482255", "seller_state": "SP"},
        ]),
        "olist_products_dataset": pd.DataFrame([
            {"product_id": "p1", "product_category_name": "pc_gamer", "product_weight_g": 0, "product_length_cm": 10, "product_height_cm": 5, "product_width_cm": 5, "product_name_lenght": 20, "product_description_lenght": 30},
            {"product_id": "p2", "product_category_name": "pc_gamer", "product_weight_g": 400, "product_length_cm": 20, "product_height_cm": 10, "product_width_cm": 10, "product_name_lenght": 22, "product_description_lenght": 32},
            {"product_id": "p3", "product_category_name": None, "product_weight_g": None, "product_length_cm": None, "product_height_cm": None, "product_width_cm": None, "product_name_lenght": 24, "product_description_lenght": 34},
        ]),
        "product_category_name_translation": pd.DataFrame([
            {"product_category_name": "pc_gamer", "product_category_name_english": None},
            {"product_category_name": "portateis_cozinha_e_preparadores_de_alimentos", "product_category_name_english": None},
            {"product_category_name": "conforto_da_casa", "product_category_name_english": "home_confort"},
            {"product_category_name": "ferramentas_jardim", "product_category_name_english": "costruction_tools_garden"},
            {"product_category_name": "roupas_femininas", "product_category_name_english": "fashio_female_clothing"},
        ]),
        "olist_orders_dataset": pd.DataFrame([
            {"order_id": "o1", "order_status": "delivered", "order_purchase_timestamp": "2020-01-01 00:00:00", "order_approved_at": "2020-01-02 00:00:00", "order_delivered_carrier_date": "2020-01-01 00:00:00", "order_delivered_customer_date": "2020-01-03 00:00:00", "order_estimated_delivery_date": "2020-01-04 00:00:00"},
            {"order_id": "o2", "order_status": "canceled", "order_purchase_timestamp": "2020-01-01 00:00:00", "order_approved_at": None, "order_delivered_carrier_date": "2020-01-02 00:00:00", "order_delivered_customer_date": "2020-01-03 00:00:00", "order_estimated_delivery_date": "2020-01-04 00:00:00"},
        ]),
        "olist_order_payments_dataset": pd.DataFrame([
            {"order_id": "o1", "payment_value": 0.0, "payment_installments": 0, "payment_type": " NOT_DEFINED "},
            {"order_id": "o2", "payment_value": -2.0, "payment_installments": 1, "payment_type": "credit_card"},
        ]),
        "olist_order_reviews_dataset": pd.DataFrame([
            {"review_id": "r1", "order_id": "o1", "review_score": 5, "review_comment_title": "Great\nproduct", "review_comment_message": "Works\r\nwell"},
            {"review_id": "r1", "order_id": "o1", "review_score": 5, "review_comment_title": "Great\nproduct", "review_comment_message": "Works\r\nwell"},
        ]),
        "olist_customers_dataset": pd.DataFrame([
            {"customer_id": "c1", "customer_unique_id": "u1", "customer_zip_code_prefix": "1151", "customer_city": "São Paulo", "customer_state": "SP"},
        ]),
    }
    connection = duckdb.connect(":memory:")
    try:
        clean_tables, profiles = _register_tables(connection, tables)
        normalize_olist_source_tables(connection, clean_tables, profiles)
        for profile in profiles.values():
            assert all(
                {"null_count", "null_percent", "min", "max", "mean", "median"}.issubset(column)
                for column in profile["columns"]
            )

        geo = connection.execute(
            f'SELECT * FROM "{clean_tables["olist_geolocation_dataset"]}" ORDER BY geolocation_zip_code_prefix'
        ).fetchdf()
        assert len(geo) == 2
        assert geo.loc[geo.geolocation_city.eq("sao paulo"), "geolocation_zip_code_prefix"].iloc[0] == "01151"
        assert geo.geolocation_lat.dropna().between(-34.0, 5.5).all()
        assert geo.geolocation_lng.dropna().between(-74.0, -34.0).all()
        assert geo.loc[geo.geolocation_zip_code_prefix.eq("22222"), "geolocation_lat"].isna().all()

        sellers = connection.execute(f'SELECT * FROM "{clean_tables["olist_sellers_dataset"]}" ORDER BY seller_id').fetchdf()
        assert sellers.loc[0, "seller_city"] == "lages"
        assert pd.isna(sellers.loc[1, "seller_city"])
        assert sellers.loc[0, "seller_zip_code_prefix"] == "01151"

        products = connection.execute(f'SELECT * FROM "{clean_tables["olist_products_dataset"]}" ORDER BY product_id').fetchdf()
        assert "product_name_length" in products.columns and "product_name_lenght" not in products.columns
        assert "product_description_length" in products.columns and "product_description_lenght" not in products.columns
        assert products.loc[0, "product_weight_g"] == 400
        assert products.loc[0, "is_dimension_imputed"] == 1
        assert products.loc[2, "product_category_name"] == "uncategorized"

        translations = connection.execute(
            f'SELECT * FROM "{clean_tables["product_category_name_translation"]}"'
        ).fetchdf().set_index("product_category_name")["product_category_name_english"]
        assert translations["pc_gamer"] == "pc_gamer"
        assert translations["portateis_cozinha_e_preparadores_de_alimentos"] == "small_appliances_kitchen_food_prep"
        assert translations["conforto_da_casa"] == "home_comfort"
        assert translations["ferramentas_jardim"] == "construction_tools_garden"
        assert translations["roupas_femininas"] == "fashion_female_clothing"

        orders = connection.execute(f'SELECT * FROM "{clean_tables["olist_orders_dataset"]}" ORDER BY order_id').fetchdf()
        assert orders.loc[0, "has_invalid_delivery_timestamps"] == 1
        assert pd.isna(orders.loc[0, "order_delivered_carrier_date"])
        assert pd.isna(orders.loc[0, "order_delivered_customer_date"])
        assert orders.loc[1, "has_invalid_delivery_timestamps"] == 1
        assert pd.isna(orders.loc[1, "order_delivered_customer_date"])

        payments = connection.execute(f'SELECT * FROM "{clean_tables["olist_order_payments_dataset"]}" ORDER BY order_id').fetchdf()
        assert payments.loc[0, "has_payment_anomaly"] == 1
        assert pd.isna(payments.loc[0, "payment_value"])
        assert pd.isna(payments.loc[0, "payment_installments"])
        assert payments.loc[0, "payment_type"] == "not_defined"
        assert payments.loc[1, "has_payment_anomaly"] == 1
        assert pd.isna(payments.loc[1, "payment_value"])

        reviews = connection.execute(f'SELECT * FROM "{clean_tables["olist_order_reviews_dataset"]}"').fetchdf()
        assert len(reviews) == 1
        assert reviews.loc[0, "review_comment_title"] == "Great product"
        assert reviews.loc[0, "review_comment_message"] == "Works well"

        customer = connection.execute(f'SELECT * FROM "{clean_tables["olist_customers_dataset"]}"').fetchdf()
        assert customer.loc[0, "customer_zip_code_prefix"] == "01151"
    finally:
        connection.close()


def test_governance_keeps_olist_exports_schema_types_and_identity_hashes_aligned(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ids = ["customer-1"]
    frame = pd.DataFrame({
        "order_id": ["order-1"],
        "customer_id": ids,
        "customer_unique_id": ["unique-1"],
        "order_status": ["delivered"],
        "order_purchase_timestamp": ["2020-01-02T03:04:05Z"],
        "order_approved_at": ["2020-01-02T04:05:06Z"],
        "order_delivered_carrier_date": ["2020-01-03 05:06:07"],
        "order_delivered_customer_date": ["2020-01-04 06:07:08"],
        "order_estimated_delivery_date": ["2020-01-05 07:08:09"],
        "customer_zip_code_prefix": ["1151"],
        "item_count": [2.0], "review_count": [0.0],
        "delivery_days": [2.0], "delivery_delay_days": [-1.0], "sla_breach": [0.0],
        "is_eligible_order": [1.0], "is_delivered": [1.0], "has_review": [0.0],
        "gmv": [53.010000000000005], "freight_value": [8.5], "payment_value": [61.510000000000005],
        "product_categories": ["uncategorized"], "seller_states": ["SP"], "review_count_unused": [None],
    })
    frame.to_csv(run_dir / "master_analytics.csv", index=False)
    frame.to_csv(run_dir / "final_analytics_dataset.csv", index=False)
    frame.assign(is_eligible_order=1).to_csv(run_dir / "master_orders_all.csv", index=False)
    pd.DataFrame({"customer_id": ids, "customer_unique_id": ["unique-1"], "customer_zip_code_prefix": ["1151"]}).to_csv(
        run_dir / "cleaned_olist_customers_dataset.csv", index=False
    )
    pd.DataFrame({"seller_id": ["seller-1"], "seller_city": ["sao paulo"]}).to_csv(
        run_dir / "cleaned_olist_sellers_dataset.csv", index=False
    )
    pd.DataFrame({"customer_key": ["unique-1"], "historical_clv_proxy": [2849.8999999999996]}).to_csv(
        run_dir / "customer_rfm.csv", index=False
    )

    apply_governance_outputs(run_dir, run_id="olist-export-test", input_files=[])

    master = pd.read_csv(run_dir / "master_analytics.csv", dtype={"customer_zip_code_prefix": "string"})
    final = pd.read_csv(run_dir / "final_analytics_dataset.csv", dtype={"customer_zip_code_prefix": "string"})
    assert list(master.columns) == list(final.columns)
    for column in ("customer_id", "customer_unique_id"):
        assert master.loc[0, column] == final.loc[0, column]
        assert master.loc[0, column].startswith("sha256:")
    assert master.loc[0, "customer_zip_code_prefix"] == "01151"
    assert master.loc[0, "gmv"] == 53.01
    assert master.loc[0, "payment_value"] == 61.51
    assert master.loc[0, "review_count"] == 0
    assert master.loc[0, "delivery_days"] == 2

    for name in ("master_analytics.csv", "final_analytics_dataset.csv"):
        with (run_dir / name).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows[0]["order_purchase_timestamp"] == "2020-01-02 03:04:05"
        assert rows[0]["order_delivered_carrier_date"] == "2020-01-03 05:06:07"
        assert rows[0]["item_count"] == "2"
        assert rows[0]["review_count"] == "0"
        assert rows[0]["sla_breach"] == "0"

    cleaned_customers = pd.read_csv(
        run_dir / "cleaned_olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": "string"}
    )
    assert cleaned_customers.loc[0, "customer_id"] == master.loc[0, "customer_id"]
    assert cleaned_customers.loc[0, "customer_unique_id"] == master.loc[0, "customer_unique_id"]
    assert cleaned_customers.loc[0, "customer_zip_code_prefix"] == "01151"
    rfm = pd.read_csv(run_dir / "customer_rfm.csv")
    assert rfm.loc[0, "customer_key"] == master.loc[0, "customer_unique_id"]
    assert rfm.loc[0, "historical_clv_proxy"] == 2849.90

    audit = pd.read_csv(run_dir / "Privacy_&_PII_Audit.csv")
    seller_geo = audit.loc[audit["column"].eq("seller_city")]
    assert seller_geo.iloc[0]["action"] == "retained_general_geography"
    assert "not hashed or masked" in seller_geo.iloc[0]["business_rule"]
