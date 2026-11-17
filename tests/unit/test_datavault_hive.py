"""Data Vault metadata and Hive path regression tests."""

from pathlib import Path

import pandas as pd

from src.gold.hive_partitioner import write_hive_partitioned_parquet, write_hive_partitioned_parquet_duckdb
from src.silver.data_vault_transformer import DataVaultTransformer


def test_data_vault_hubs_links_and_satellites_have_hashes_and_lineage(tmp_path):
    tables = {
        "customers": pd.DataFrame({"customer_id": ["c1", "c2"], "name": ["Ada", "Lin"]}),
        "orders": pd.DataFrame({"order_id": ["o1", "o2", "o3"], "customer_id": ["c1", "c1", "c2"], "amount": [10, 20, 30]}),
    }
    transformer = DataVaultTransformer(tmp_path / "silver.db", tmp_path / "vault.db", {"record_source": "test-fixture"})
    hubs = transformer.build_hubs(tables)
    links = transformer.build_links(tables, hubs)
    satellites = transformer.build_satellites(tables, hubs)

    assert {"customers", "orders"} <= set(hubs)
    for hub_name, hub in hubs.items():
        assert hub[f"HK_{hub_name.upper()}"].str.fullmatch(r"HK_[A-Z_]+_[0-9A-F]{32}").all()
        assert hub["LOAD_DATE"].notna().all()
        assert set(hub["RECORD_SOURCE"]) == {"test-fixture"}
    assert "customers_orders" in links
    link = links["customers_orders"]
    assert link[f"HK_LINK_CUSTOMERS_ORDERS"].str.fullmatch(r"HK_LINK_[A-Z_]+_[0-9A-F]{32}").all()
    assert len(link) == 3
    assert link["LOAD_DATE"].notna().all()
    assert set(link["RECORD_SOURCE"]) == {"test-fixture"}
    assert "customers_details" in satellites
    sat = satellites["customers_details"]
    assert sat["HASHDIFF_CUSTOMERS_DETAILS"].str.fullmatch(r"HD_[A-Z_]+_[0-9A-F]{32}").all()
    assert sat["LOAD_DATE"].notna().all()
    assert set(sat["RECORD_SOURCE"]) == {"test-fixture"}


def test_hive_date_partitions_use_year_month_folders(tmp_path):
    frame = pd.DataFrame({"order_date": pd.to_datetime(["2024-01-03", "2024-02-10"]), "sales": [12, 25]})
    for name, writer in (("arrow", write_hive_partitioned_parquet), ("duckdb", write_hive_partitioned_parquet_duckdb)):
        output = tmp_path / name
        result = writer(frame, output, ["order_date"])

        assert result["status"] == "success"
        assert result["partitioned"]
        paths = [Path(item).relative_to(output).as_posix() for item in result["files"]]
        assert any(path.startswith("year=2024/month=01/") for path in paths)
        assert any(path.startswith("year=2024/month=02/") for path in paths)
