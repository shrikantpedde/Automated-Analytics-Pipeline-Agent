"""Parquet Exporter for Gold Layer - Export Silver and Data Vault tables to Hive-partitioned Parquet."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

from src.gold.hive_partitioner import (
    HivePartitioner,
    detect_partition_columns,
    write_hive_partitioned_parquet,
)

logger = logging.getLogger(__name__)


class ParquetExporter:
    """
    Export Silver layer and Data Vault tables to Gold layer as Hive-partitioned Parquet.

    Features:
    - Snappy compression (configurable)
    - Dynamic Hive partitioning based on date/time or categorical columns
    - Exports both Silver tables and Data Vault (Hub/Link/Satellite) tables
    - Maintains schema consistency
    """

    def __init__(
        self,
        silver_db: Path | str,
        vault_db: Path | str,
        gold_path: Path | str,
        compression: str = "snappy",
        config: Optional[dict] = None
    ):
        self.silver_db = Path(silver_db)
        self.vault_db = Path(vault_db)
        self.gold_path = Path(gold_path)
        self.compression = compression
        self.config = config or {}

        # Initialize Hive partitioner
        self.partitioner = HivePartitioner({
            "compression": compression,
            "max_partitions": self.config.get("max_partitions", 10000),
            "use_duckdb": self.config.get("use_duckdb", True),
            "partition_by": self.config.get("partition_by", {}),
        })

        # Create gold directory
        self.gold_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"ParquetExporter initialized: gold_path={self.gold_path}, compression={compression}")

    def _get_silver_tables(self) -> list[str]:
        """Get list of tables in Silver schema."""
        conn = duckdb.connect(str(self.silver_db))
        try:
            db_name = self.silver_db.stem
            result = conn.execute(f"""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'silver' AND table_catalog = '{db_name}'
            """).fetchall()
            return [row[0] for row in result]
        finally:
            conn.close()

    def _get_vault_tables(self) -> dict[str, list[str]]:
        """Get list of tables in Data Vault schemas (hub, link, sat)."""
        conn = duckdb.connect(str(self.vault_db))
        try:
            db_name = self.vault_db.stem
            result = {}
            for schema in ["hub", "link", "sat"]:
                try:
                    tables = conn.execute(f"""
                        SELECT table_name FROM information_schema.tables
                        WHERE table_schema = '{schema}' AND table_catalog = '{db_name}'
                    """).fetchall()
                    result[schema] = [row[0] for row in tables]
                except Exception:
                    result[schema] = []
            return result
        finally:
            conn.close()

    def _read_table(self, db_path: Path, schema: str, table_name: str) -> pd.DataFrame:
        """Read a table from DuckDB."""
        conn = duckdb.connect(str(db_path))
        try:
            db_name = db_path.stem
            df = conn.execute(f'SELECT * FROM {db_name}.{schema}."{table_name}"').df()
            return df
        finally:
            conn.close()

    def export_silver_table(
        self,
        table_name: str,
        partition_cols: Optional[list[str]] = None
    ) -> dict[str, Any]:
        """
        Export a single Silver table to Gold layer.

        Args:
            table_name: Name of the Silver table
            partition_cols: Optional explicit partition columns

        Returns:
            Export statistics
        """
        logger.info(f"Exporting Silver table: {table_name}")

        # Read from Silver
        df = self._read_table(self.silver_db, "silver", table_name)

        if df.empty:
            logger.warning(f"Silver table {table_name} is empty, skipping")
            return {"status": "skipped", "reason": "empty_table", "table": table_name}

        # Detect partition columns if not provided
        if partition_cols is None:
            partition_cols = detect_partition_columns(df, self.config)

        # Export to Gold
        result = self.partitioner.partition_and_write(
            df, self.gold_path, f"silver_{table_name}", partition_cols
        )

        result["table"] = table_name
        result["layer"] = "silver"

        return result

    def export_vault_table(
        self,
        schema: str,
        table_name: str,
        partition_cols: Optional[list[str]] = None
    ) -> dict[str, Any]:
        """
        Export a single Data Vault table to Gold layer.

        Args:
            schema: Vault schema (hub, link, sat)
            table_name: Name of the table
            partition_cols: Optional explicit partition columns

        Returns:
            Export statistics
        """
        logger.info(f"Exporting Vault table: {schema}.{table_name}")

        # Read from Vault
        df = self._read_table(self.vault_db, schema, table_name)

        if df.empty:
            logger.warning(f"Vault table {schema}.{table_name} is empty, skipping")
            return {"status": "skipped", "reason": "empty_table", "table": f"{schema}.{table_name}"}

        # Vault tables typically don't need partitioning (they're already normalized)
        # But we can partition satellites by LOAD_DATE if desired
        if partition_cols is None and schema == "sat":
            # Check for LOAD_DATE column
            if "LOAD_DATE" in df.columns:
                partition_cols = ["LOAD_DATE"]

        # Export to Gold
        result = self.partitioner.partition_and_write(
            df, self.gold_path, f"vault_{schema}_{table_name}", partition_cols
        )

        result["table"] = f"{schema}.{table_name}"
        result["layer"] = "vault"
        result["vault_schema"] = schema

        return result

    def export_all_silver_tables(
        self,
        partition_config: Optional[dict[str, list[str]]] = None
    ) -> dict[str, Any]:
        """
        Export all Silver tables to Gold layer.

        Args:
            partition_config: Optional dict mapping table_name -> partition columns

        Returns:
            Combined export statistics
        """
        logger.info("=" * 60)
        logger.info("Exporting ALL Silver tables to Gold layer")
        logger.info("=" * 60)

        silver_tables = self._get_silver_tables()

        if not silver_tables:
            logger.warning("No Silver tables found")
            return {"status": "no_tables", "exported": [], "failed": []}

        results = {
            "exported": [],
            "failed": [],
            "skipped": [],
            "total_files": 0,
            "total_rows": 0
        }

        for table_name in silver_tables:
            try:
                partition_cols = None
                if partition_config and table_name in partition_config:
                    partition_cols = partition_config[table_name]

                result = self.export_silver_table(table_name, partition_cols)

                if result["status"] == "success":
                    results["exported"].append(result)
                    results["total_files"] += len(result.get("files", []))
                    results["total_rows"] += result.get("rows", 0)
                elif result["status"] == "skipped":
                    results["skipped"].append(result)
                else:
                    results["failed"].append(result)

            except Exception as e:
                logger.error(f"Failed to export Silver table {table_name}: {e}")
                results["failed"].append({
                    "table": table_name,
                    "error": str(e),
                    "status": "error"
                })

        logger.info(f"Silver export complete: {len(results['exported'])} exported, {len(results['failed'])} failed")
        return results

    def export_data_vault_to_gold(
        self,
        partition_config: Optional[dict[str, list[str]]] = None
    ) -> dict[str, Any]:
        """
        Export all Data Vault tables (Hub, Link, Satellite) to Gold layer.

        Args:
            partition_config: Optional dict mapping "schema.table" -> partition columns

        Returns:
            Combined export statistics
        """
        logger.info("=" * 60)
        logger.info("Exporting Data Vault to Gold layer")
        logger.info("=" * 60)

        if not self.vault_db.exists():
            logger.warning("Vault database does not exist, skipping Data Vault export")
            return {"status": "no_vault", "exported": [], "failed": []}

        vault_tables = self._get_vault_tables()

        results = {
            "exported": [],
            "failed": [],
            "skipped": [],
            "total_files": 0,
            "total_rows": 0,
            "by_schema": {"hub": 0, "link": 0, "sat": 0}
        }

        for schema in ["hub", "link", "sat"]:
            for table_name in vault_tables.get(schema, []):
                try:
                    partition_cols = None
                    if partition_config:
                        key = f"{schema}.{table_name}"
                        if key in partition_config:
                            partition_cols = partition_config[key]

                    result = self.export_vault_table(schema, table_name, partition_cols)

                    if result["status"] == "success":
                        results["exported"].append(result)
                        results["total_files"] += len(result.get("files", []))
                        results["total_rows"] += result.get("rows", 0)
                        results["by_schema"][schema] += 1
                    elif result["status"] == "skipped":
                        results["skipped"].append(result)
                    else:
                        results["failed"].append(result)

                except Exception as e:
                    logger.error(f"Failed to export Vault table {schema}.{table_name}: {e}")
                    results["failed"].append({
                        "table": f"{schema}.{table_name}",
                        "error": str(e),
                        "status": "error"
                    })

        logger.info(
            f"Data Vault export complete: "
            f"Hubs={results['by_schema']['hub']}, "
            f"Links={results['by_schema']['link']}, "
            f"Satellites={results['by_schema']['sat']}"
        )

        return results

    def export_all(
        self,
        silver_partition_config: Optional[dict[str, list[str]]] = None,
        vault_partition_config: Optional[dict[str, list[str]]] = None
    ) -> dict[str, Any]:
        """
        Export everything (Silver + Data Vault) to Gold layer.

        Args:
            silver_partition_config: Partition config for Silver tables
            vault_partition_config: Partition config for Vault tables

        Returns:
            Complete export statistics
        """
        start_time = datetime.now(timezone.utc)

        results = {
            "start_time": start_time.isoformat(),
            "silver": None,
            "vault": None,
            "status": "in_progress"
        }

        try:
            # Export Silver
            results["silver"] = self.export_all_silver_tables(silver_partition_config)

            # Export Data Vault
            results["vault"] = self.export_data_vault_to_gold(vault_partition_config)

            results["status"] = "success"

        except Exception as e:
            logger.error(f"Gold export failed: {e}", exc_info=True)
            results["status"] = "failed"
            results["error"] = str(e)

        end_time = datetime.now(timezone.utc)
        results["end_time"] = end_time.isoformat()
        results["duration_seconds"] = (end_time - start_time).total_seconds()

        total_files = (
            results["silver"].get("total_files", 0) +
            results["vault"].get("total_files", 0)
        )
        total_rows = (
            results["silver"].get("total_rows", 0) +
            results["vault"].get("total_rows", 0)
        )

        logger.info("=" * 60)
        logger.info(f"Gold Export Complete: {results['status']} in {results['duration_seconds']:.2f}s")
        logger.info(f"  Total files: {total_files}")
        logger.info(f"  Total rows: {total_rows:,}")
        logger.info("=" * 60)

        return results

    def get_gold_summary(self) -> dict[str, Any]:
        """Get summary of Gold layer Parquet files."""
        import pyarrow.parquet as pq

        summary = {
            "gold_path": str(self.gold_path),
            "datasets": [],
            "total_files": 0,
            "total_size_mb": 0
        }

        for parquet_dir in self.gold_path.iterdir():
            if parquet_dir.is_dir():
                try:
                    dataset = pq.ParquetDataset(str(parquet_dir))
                    files = dataset.files
                    total_size = sum(Path(f).stat().st_size for f in files)

                    summary["datasets"].append({
                        "name": parquet_dir.name,
                        "path": str(parquet_dir),
                        "num_files": len(files),
                        "size_mb": round(total_size / (1024 * 1024), 2),
                        "partitioned": dataset.partitioning is not None,
                        "partition_columns": (
                            dataset.partitioning.schema.names if dataset.partitioning else []
                        )
                    })

                    summary["total_files"] += len(files)
                    summary["total_size_mb"] += total_size / (1024 * 1024)

                except Exception as e:
                    logger.warning(f"Could not read {parquet_dir}: {e}")

        summary["total_size_mb"] = round(summary["total_size_mb"], 2)
        return summary

    def export_star_schema_for_powerbi(
        self,
        table_mappings: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """
        Export tables in star-schema naming convention for Power BI.

        Creates files with semantic names:
        - fact_sales.parquet (fact table)
        - dim_customers.parquet (dimension)
        - dim_products.parquet (dimension)
        - dim_date.parquet (dimension)

        Args:
            table_mappings: Dict mapping logical_name -> file_name
                           e.g., {"sales": "fact_sales", "customers": "dim_customers"}

        Returns:
            Dict with export summary
        """
        import pyarrow.parquet as pq
        import pyarrow as pa

        if table_mappings is None:
            table_mappings = {
                "sales": "fact_sales",
                "orders": "fact_orders",
                "customers": "dim_customers",
                "products": "dim_products",
                "stores": "dim_stores",
                "date": "dim_date",
            }

        results = {
            "exported": [],
            "failed": [],
            "total_size_mb": 0,
        }

        star_schema_path = self.gold_path / "star_schema"
        star_schema_path.mkdir(parents=True, exist_ok=True)

        conn = duckdb.connect(str(self.silver_db))
        db_name = self.silver_db.stem

        try:
            for logical_name, file_name in table_mappings.items():
                try:
                    df = conn.execute(f'SELECT * FROM {db_name}.silver."{logical_name}"').df()

                    if df.empty:
                        logger.warning(f"Table {logical_name} is empty, skipping")
                        continue

                    out_path = star_schema_path / f"{file_name}.parquet"

                    df.to_parquet(
                        out_path,
                        index=False,
                        engine="pyarrow",
                        compression=self.compression
                    )

                    file_size = out_path.stat().st_size
                    results["exported"].append({
                        "logical_name": logical_name,
                        "parquet_file": f"{file_name}.parquet",
                        "path": str(out_path),
                        "rows": len(df),
                        "columns": len(df.columns),
                        "size_mb": round(file_size / (1024 * 1024), 2),
                    })
                    results["total_size_mb"] += file_size / (1024 * 1024)

                    logger.info(f"Exported star schema: {file_name} ({len(df)} rows)")

                except Exception as e:
                    logger.error(f"Failed to export star schema for {logical_name}: {e}")
                    results["failed"].append({
                        "table": logical_name,
                        "error": str(e),
                    })

        finally:
            conn.close()

        results["total_size_mb"] = round(results["total_size_mb"], 2)
        results["star_schema_path"] = str(star_schema_path)

        return results


def export_to_gold(
    silver_db: Path | str,
    vault_db: Path | str,
    gold_path: Path | str,
    compression: str = "snappy",
    config: Optional[dict] = None
) -> dict[str, Any]:
    """Convenience function to run Gold export."""
    exporter = ParquetExporter(silver_db, vault_db, gold_path, compression, config)
    return exporter.export_all()


if __name__ == "__main__":
    # Quick test
    import tempfile
    import pandas as pd
    from datetime import datetime, timedelta

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        silver_db = tmpdir / "silver.db"
        vault_db = tmpdir / "vault.db"
        gold_path = tmpdir / "gold"

        # Create sample silver data
        conn = duckdb.connect(str(silver_db))
        conn.execute("CREATE SCHEMA IF NOT EXISTS silver")

        dates = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(50)]
        df = pd.DataFrame({
            "order_id": range(50),
            "order_date": dates,
            "category": ["Electronics", "Clothing", "Books"] * 16 + ["Electronics", "Clothing"],
            "region": ["US", "EU"] * 25,
            "amount": [100 + i for i in range(50)]
        })
        df.to_sql("orders", conn, schema="silver", if_exists="replace", index=False)

        cust_df = pd.DataFrame({
            "customer_id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "email": ["a@test.com", "b@test.com", "c@test.com"],
            "region": ["US", "EU", "APAC"]
        })
        cust_df.to_sql("customers", conn, schema="silver", if_exists="replace", index=False)
        conn.close()

        # Create sample vault data
        conn = duckdb.connect(str(vault_db))
        conn.execute("CREATE SCHEMA IF NOT EXISTS hub")
        conn.execute("CREATE SCHEMA IF NOT EXISTS sat")

        hub_cust = pd.DataFrame({
            "HK_CUSTOMER": ["HK_CUSTOMER_AAA", "HK_CUSTOMER_BBB", "HK_CUSTOMER_CCC"],
            "customer_id": [1, 2, 3],
            "LOAD_DATE": ["2024-01-01"] * 3,
            "RECORD_SOURCE": ["DATAPILOT"] * 3
        })
        hub_cust.to_sql("customer", conn, schema="hub", if_exists="replace", index=False)

        sat_cust = pd.DataFrame({
            "HK_CUSTOMER": ["HK_CUSTOMER_AAA", "HK_CUSTOMER_BBB", "HK_CUSTOMER_CCC"],
            "HASHDIFF_CUSTOMER_DETAILS": ["HD1", "HD2", "HD3"],
            "name": ["Alice", "Bob", "Charlie"],
            "email": ["a@test.com", "b@test.com", "c@test.com"],
            "region": ["US", "EU", "APAC"],
            "LOAD_DATE": ["2024-01-01"] * 3,
            "RECORD_SOURCE": ["DATAPILOT"] * 3
        })
        sat_cust.to_sql("customer_details", conn, schema="sat", if_exists="replace", index=False)
        conn.close()

        # Run export
        print("Testing Parquet Exporter...")
        results = export_to_gold(silver_db, vault_db, gold_path)

        print(f"Status: {results['status']}")
        print(f"Silver exported: {len(results['silver']['exported'])} tables")
        print(f"Vault exported: {len(results['vault']['exported'])} tables")
        print(f"Total files: {results['silver']['total_files'] + results['vault']['total_files']}")

        # Summary
        exporter = ParquetExporter(silver_db, vault_db, gold_path)
        summary = exporter.get_gold_summary()
        print(f"\nGold Summary: {summary}")

        print("Test passed!")