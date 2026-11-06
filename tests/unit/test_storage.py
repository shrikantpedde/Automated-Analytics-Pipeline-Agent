"""Unit tests for storage module."""
import pytest
import pandas as pd
from pathlib import Path


def test_storage_module_imports():
    from src.etl.load import write_parquet, build_star_schema
    from sql.ddl import generate_ddl
    from sql.dml import build_transformation_sql
    assert callable(write_parquet)
    assert callable(build_star_schema)
    assert callable(generate_ddl)
    assert callable(build_transformation_sql)


def test_write_parquet_partitioned(tmp_path):
    from src.etl.load import write_parquet
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02"]),
        "value": [10, 20, 30, 40]
    })
    result_path = write_parquet(df, tmp_path / "output.parquet", partition_by=["date"])
    # Partitioned writes create a directory with Hive partitioning
    # pyarrow.dataset can read it as a dataset
    import pyarrow.dataset as ds
    dataset = ds.dataset(str(Path(result_path)), format="parquet")
    table = dataset.to_table()
    assert table.num_rows == 4


def test_generate_ddl_star_schema():
    from sql.ddl import generate_ddl
    tables = {
        "fact_sales": pd.DataFrame({"id": [1], "date_id": [1], "store_id": [1], "amount": [100.0]}),
        "dim_date": pd.DataFrame({"date_id": [1], "date": ["2024-01-01"], "month": [1], "year": [2024]}),
        "dim_store": pd.DataFrame({"store_id": [1], "name": ["Store A"], "region": ["North"]}),
    }
    relationships = [
        {"from_table": "fact_sales", "from_column": "date_id", "to_table": "dim_date", "to_column": "date_id"},
        {"from_table": "fact_sales", "from_column": "store_id", "to_table": "dim_store", "to_column": "store_id"},
    ]
    ddl = generate_ddl(tables, relationships)
    assert "CREATE TABLE" in ddl


def test_build_star_schema(tmp_path):
    from src.etl.load import build_star_schema
    fact = pd.DataFrame({
        "order_id": [1, 2, 3],
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "store": ["A", "B", "A"],
        "amount": [100, 200, 150]
    })
    result = build_star_schema(fact, "sales", tmp_path)
    assert "fact_sales" in result["tables"]


def test_build_transformation_sql():
    from sql.dml import build_transformation_sql
    sql = build_transformation_sql(
        source_table="raw_sales",
        target_table="clean_sales",
        columns=[{"name": "order_id", "type": "INTEGER"}, {"name": "amount", "type": "DOUBLE"}],
        transformations=[{"column": "amount", "expression": "ABS(amount)"}]
    )
    assert "CREATE TABLE" in sql
    assert "clean_sales" in sql


def test_write_parquet_no_partition(tmp_path):
    from src.etl.load import write_parquet
    df = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
    path = write_parquet(df, tmp_path / "simple.parquet")
    import pyarrow.parquet as pq
    table = pq.read_table(str(tmp_path / "simple.parquet"))
    assert table.num_rows == 2
    assert len(df.columns) == table.num_columns