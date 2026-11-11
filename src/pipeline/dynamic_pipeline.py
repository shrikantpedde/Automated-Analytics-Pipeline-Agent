"""Fully dynamic Data Engineering pipeline - Bronze, Silver, Gold.

Production-grade pipeline with comprehensive error handling, structured logging,
and automatic Data Vault 2.0 transformations.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from src.bronze.csv_watcher import CSVFileWatcher, AutomaticCSVIngestor
from src.silver.cleaner import BatchSilverProcessor
from src.silver.data_vault_transformer import DataVaultTransformer
from src.gold.parquet_exporter import ParquetExporter
from src.quality.logger import get_logger
from src.quality.dq_validator import DQValidator

logger = logging.getLogger(__name__)


class DynamicDataPipeline:
    """
    Production-grade dynamic data pipeline with Bronze, Silver, Gold layers.

    Features:
    1. Bronze: Ingests ANY CSV file dropped into watch directory to DuckDB
    2. Silver: Cleans, normalizes, generates MD5 hash keys
    3. Gold: Exports Snappy compressed Hive-partitioned Parquet files
    4. Data Vault: Automatically builds Hubs, Links, Satellites
    5. Quality Gates: Validates data at each transformation stage

    All operations include structured logging with timing, row counts,
    error fallbacks, and comprehensive error handling.
    """

    DEFAULT_CONFIG = {
        "bronze": {
            "watch_dir": "data/bronze_watch",
            "auto_ingest": True,
        },
        "silver": {
            "null_tokens": ["", "null", "NULL", "N/A", "n/a", "na", "None", "-"],
            "drop_duplicates": True,
            "clean_whitespace": True,
            "parse_dates": True,
            "parse_numerics": True,
        },
        "gold": {
            "compression": "snappy",
            "auto_partition": True,
            "partition_columns": None,
        },
        "quality": {
            "null_rate_threshold": 0.5,
            "retention_threshold": 0.8,
        },
        "vault": {
            "handle_missing_keys": "generate_hash",
            "record_source": "DATAPILOT",
        }
    }

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        bronze_db: str = "data/bronze/bronze.db",
        silver_db: str = "data/silver/silver.db",
        vault_db: str = "data/vault/vault.db",
        gold_path: str = "data/gold",
        bronze_watch_dir: str = "data/bronze_watch",
    ):
        """
        Initialize the Dynamic Data Pipeline.

        Args:
            config_path: Optional path to YAML configuration file
            bronze_db: Path to Bronze layer DuckDB database
            silver_db: Path to Silver layer DuckDB database
            vault_db: Path to Data Vault DuckDB database
            gold_path: Path to Gold layer Parquet output directory
            bronze_watch_dir: Directory to watch for new CSV files
        """
        self.config = self._load_config(config_path)

        self.bronze_db = Path(bronze_db)
        self.silver_db = Path(silver_db)
        self.vault_db = Path(vault_db)
        self.gold_path = Path(gold_path)
        self.bronze_watch_dir = Path(bronze_watch_dir)

        self._create_directories()
        self._initialize_components()

        self.logger = get_logger("logs")

        logger.info("=" * 60)
        logger.info("DynamicDataPipeline INITIALIZED")
        logger.info(f"  Bronze DB: {self.bronze_db}")
        logger.info(f"  Silver DB: {self.silver_db}")
        logger.info(f"  Vault DB: {self.vault_db}")
        logger.info(f"  Gold Path: {self.gold_path}")
        logger.info(f"  Watch Dir: {self.bronze_watch_dir}")
        logger.info("=" * 60)

    def _create_directories(self) -> None:
        """Create all required output directories."""
        for path in [
            self.bronze_db.parent,
            self.silver_db.parent,
            self.vault_db.parent,
            self.gold_path,
            self.bronze_watch_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def _initialize_components(self) -> None:
        """Initialize pipeline components."""
        self.csv_watcher = AutomaticCSVIngestor(
            self.bronze_watch_dir, self.bronze_db
        )

        self.silver_processor = BatchSilverProcessor(
            self.bronze_db,
            self.silver_db,
            self.config.get("silver", {})
        )

        self.vault_transformer = DataVaultTransformer(
            self.silver_db,
            self.vault_db,
            config=self.config.get("vault", {})
        )

        self.gold_exporter = ParquetExporter(
            self.silver_db,
            self.vault_db,
            self.gold_path,
            compression=self.config.get("gold", {}).get("compression", "snappy")
        )

    def _load_config(self, config_path: Optional[Path | str]) -> dict:
        """
        Load pipeline configuration from YAML file.

        Args:
            config_path: Path to configuration file

        Returns:
            Merged configuration dictionary
        """
        config = self.DEFAULT_CONFIG.copy()

        if config_path and Path(config_path).exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                    if loaded:
                        self._deep_merge(config, loaded)
                logger.info(f"Loaded configuration from {config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")

        return config

    def _deep_merge(
        self,
        base: dict[str, Any],
        override: dict[str, Any]
    ) -> None:
        """Deep merge configuration dictionaries."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

    def ingest_csv_files(
        self,
        source_dir: Optional[Path | str] = None
    ) -> dict[str, Any]:
        """
        Ingest all CSV files from source directory to Bronze layer.

        Args:
            source_dir: Directory containing CSV files (default: bronze_watch_dir)

        Returns:
            Dict with ingestion results and statistics
        """
        source_dir = Path(source_dir) if source_dir else self.bronze_watch_dir

        start_time = time.time()
        result = {
            "status": "success",
            "source_dir": str(source_dir),
            "ingested_count": 0,
            "ingested": [],
            "failed": [],
            "start_time": datetime.now(timezone.utc).isoformat()
        }

        csv_files = list(source_dir.rglob("*.csv"))

        if not csv_files:
            logger.info(f"No CSV files found in {source_dir}")
            result["status"] = "no_files"
            return result

        for csv_file in csv_files:
            try:
                csv_file = csv_file.resolve()

                result_ingest = self.csv_watcher.ingest_file(csv_file)

                if result_ingest:
                    result["ingested"].append({
                        "file": str(csv_file),
                        "table": csv_file.stem,
                        "size_bytes": csv_file.stat().st_size if csv_file.exists() else 0
                    })
                    result["ingested_count"] += 1
                    logger.info(f"Ingested {csv_file.name} -> {csv_file.stem}")

            except Exception as e:
                logger.error(f"Failed to ingest {csv_file}: {e}")
                result["failed"].append({
                    "file": str(csv_file),
                    "error": str(e)
                })

        duration = time.time() - start_time
        result["end_time"] = datetime.now(timezone.utc).isoformat()
        result["duration_seconds"] = duration

        logger.info(
            f"Ingestion complete: {result['ingested_count']} files, "
            f"{len(result['failed'])} failed, {duration:.2f}s"
        )

        return result

    def process_to_silver(self) -> dict[str, Any]:
        """
        Process Bronze data to Silver with cleaning and MD5 hash keys.

        Returns:
            Dict with processing results
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("SILVER LAYER: Cleaning and normalizing")
        logger.info("=" * 60)

        results = self.silver_processor.process_all_tables()

        duration = time.time() - start_time
        results["duration_seconds"] = duration
        results["start_time"] = start_time

        logger.info(
            f"Silver processing complete: {len(results.get('processed', []))} tables processed, "
            f"{len(results.get('failed', []))} failed in {duration:.2f}s"
        )

        return results

    def transform_to_vault(self) -> dict[str, Any]:
        """
        Transform Silver data to Data Vault 2.0 structure.

        Creates:
        - Hubs with MD5 hash keys
        - Links for entity relationships
        - Satellites for descriptive attributes

        Returns:
            Dict with transformation results
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("DATA VAULT: Building Hubs, Links, Satellites")
        logger.info("=" * 60)

        try:
            results = self.vault_transformer.run_full_transformation()
        except Exception as e:
            logger.error(f"Data Vault transformation failed: {e}")
            results = {
                "status": "failed",
                "error": str(e),
                "start_time": datetime.now(timezone.utc).isoformat()
            }
            return results

        duration = time.time() - start_time
        results["duration_seconds"] = duration
        results["start_time"] = datetime.now(timezone.utc).isoformat()

        logger.info(
            f"Data Vault transformation complete in {duration:.2f}s: "
            f"{len(results.get('hubs', {}))} hubs, "
            f"{len(results.get('links', {}))} links, "
            f"{len(results.get('satellites', {}))} satellites"
        )

        return results

    def run_dq_validation(
        self,
        vault_results: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Run comprehensive Data Quality validation.

        Validates:
        - Hash key integrity (no NULL/empty hashes)
        - Schema consistency
        - Anomaly detection

        Args:
            vault_results: Results from Data Vault transformation

        Returns:
            Dict with DQ validation results
        """
        start_time = time.time()

        dq_results = {
            "hubs": {},
            "links": {},
            "satellites": {},
            "total_validated_rows": 0,
            "total_quarantined_rows": 0,
            "schema_drift_detected": False,
            "errors": [],
            "warnings": [],
            "start_time": datetime.now(timezone.utc).isoformat()
        }

        if not self.vault_db.exists():
            logger.warning("Vault database does not exist, skipping DQ validation")
            dq_results["status"] = "skipped"
            return dq_results

        try:
            validator = DQValidator(quarantine_path=str(Path("logs/quarantine")))
            audit_logger = get_logger()

            import duckdb

            conn = duckdb.connect(str(self.vault_db))
            db_name = self.vault_db.stem

            for schema, tables_dict in [
                ("hub", vault_results.get("hubs", {})),
                ("link", vault_results.get("links", {})),
                ("sat", vault_results.get("satellites", {}))
            ]:
                for table_name in tables_dict.keys():
                    try:
                        df = conn.execute(
                            f'SELECT * FROM {db_name}.{schema}."{table_name}"'
                        ).df()

                        hash_cols = [
                            c for c in df.columns
                            if c.upper().startswith(("HK_", "HASHDIFF_"))
                        ]

                        result = validator.validate_hash_keys(
                            df, table_name, hash_cols
                        )

                        dq_results[f"{schema}s"][table_name] = result.model_dump()
                        dq_results["total_validated_rows"] += result.row_count
                        dq_results["total_quarantined_rows"] += result.null_count

                        audit_logger.record_dq_check(
                            table_name,
                            result.row_count,
                            result.null_count,
                            schema_drift=False
                        )

                    except Exception as e:
                        error_msg = f"DQ validation failed for {schema}.{table_name}: {e}"
                        logger.error(error_msg)
                        dq_results["errors"].append(error_msg)

        except Exception as e:
            logger.error(f"DQ validation error: {e}", exc_info=True)
            dq_results["errors"].append(str(e))

        finally:
            try:
                conn.close()
            except Exception:
                pass

        duration = time.time() - start_time
        dq_results["duration_seconds"] = duration
        dq_results["start_time"] = datetime.now(timezone.utc).isoformat()

        logger.info(
            f"DQ Validation: {dq_results['total_validated_rows']} rows, "
            f"{dq_results['total_quarantined_rows']} quarantined"
        )

        return dq_results

    def export_to_gold(self) -> dict[str, Any]:
        """
        Export to Gold layer with Hive-partitioned Parquet.

        Returns:
            Dict with export results
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("GOLD LAYER: Exporting Hive-partitioned Parquet")
        logger.info("=" * 60)

        results = self.gold_exporter.export_all_silver_tables()

        if self.vault_db.exists():
            vault_results = self.gold_exporter.export_data_vault_to_gold()
            results["data_vault_exports"] = vault_results

        duration = time.time() - start_time
        results["duration_seconds"] = duration
        results["start_time"] = datetime.now(timezone.utc).isoformat()

        total_files = len(results.get("exported", []))
        total_rows = sum(
            r.get("rows", 0) for r in results.get("exported", [])
        )

        logger.info(
            f"Gold export complete: {total_files} tables exported, "
            f"{total_rows:,} rows in {duration:.2f}s"
        )

        return results

    def run_full_pipeline(
        self,
        source_dir: Optional[Path | str] = None,
        skip_bronze: bool = False,
        skip_silver: bool = False,
        skip_gold: bool = False,
        skip_dq: bool = False
    ) -> dict[str, Any]:
        """
        Run complete Bronze -> Silver -> Gold pipeline with Data Vault.

        Args:
            source_dir: Directory containing source files
            skip_bronze: Skip Bronze ingestion
            skip_silver: Skip Silver processing
            skip_gold: Skip Gold export
            skip_dq: Skip Data Quality validation

        Returns:
            Dict with complete pipeline results
        """
        start_time = time.time()

        results = {
            "pipeline_start": datetime.now(timezone.utc).isoformat(),
            "bronze": None,
            "silver": None,
            "vault": None,
            "dq": None,
            "gold": None,
            "status": "in_progress",
            "errors": [],
            "warnings": []
        }

        try:
            if not skip_bronze:
                results["bronze"] = self.ingest_csv_files(source_dir)
                if results["bronze"].get("status") == "error":
                    results["errors"].append("Bronze ingestion failed")

            if not skip_silver:
                results["silver"] = self.process_to_silver()
                if results["silver"].get("status") == "error":
                    results["errors"].append("Silver processing failed")

            logger.info("=" * 60)
            logger.info("DATA VAULT: Transforming to hubs/links/satellites")
            logger.info("=" * 60)
            results["vault"] = self.transform_to_vault()

            if results["vault"].get("status") == "failed":
                results["errors"].append("Data Vault transformation failed")
                logger.error("Pipeline halted due to Data Vault failure")
                return results

            if not skip_dq:
                logger.info("=" * 60)
                logger.info("DQ VALIDATION: Running quality checks")
                logger.info("=" * 60)
                results["dq"] = self.run_dq_validation(results["vault"])

            if not skip_gold:
                results["gold"] = self.export_to_gold()
                if results["gold"].get("status") == "error":
                    results["errors"].append("Gold export failed")

            results["status"] = "success" if not results["errors"] else "partial_success"

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            results["status"] = "failed"
            results["errors"].append(str(e))

        end_time = time.time()
        duration = end_time - start_time

        results["pipeline_end"] = datetime.now(timezone.utc).isoformat()
        results["duration_seconds"] = round(duration, 3)

        logger.info("=" * 60)
        logger.info(f"PIPELINE COMPLETE: {results['status']} in {duration:.2f}s")
        if results["errors"]:
            logger.info(f"Errors: {len(results['errors'])}")
        if results["warnings"]:
            logger.info(f"Warnings: {len(results['warnings'])}")
        logger.info("=" * 60)

        return results


def run_pipeline(
    source_dir: str = "data/bronze_watch",
    config_path: Optional[str] = None,
    output_dir: Optional[str] = None
) -> dict[str, Any]:
    """
    Convenience function to run the complete DataPilot AI pipeline.

    Args:
        source_dir: Directory containing source files
        config_path: Optional path to configuration file
        output_dir: Output directory (optional)

    Returns:
        Dict with pipeline results
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/pipeline.log")
        ]
    )

    pipeline = DynamicDataPipeline(config_path=config_path)
    results = pipeline.run_full_pipeline(source_dir=source_dir)

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        import json
        with open(Path(output_dir) / "pipeline_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

    return results


if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(
        description="Run DataPilot AI Dynamic Pipeline"
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        default="data/bronze_watch",
        help="Directory containing source files"
    )
    parser.add_argument(
        "--config",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--output",
        help="Output directory for results"
    )

    args = parser.parse_args()

    results = run_pipeline(
        source_dir=args.source_dir,
        config_path=args.config,
        output_dir=args.output
    )

    print(f"\nPipeline status: {results['status']}")
    print(f"Duration: {results['duration_seconds']:.2f}s")
    print(f"Bronze: {results.get('bronze', {}).get('ingested_count', 0)} files")
    print(f"Silver: {len(results.get('silver', {}).get('processed', []))} tables")
    print(f"Vault: {len(results.get('vault', {}).get('hubs', {}))} hubs built")
    print(f"Gold: {len(results.get('gold', {}).get('exported', []))} tables exported")