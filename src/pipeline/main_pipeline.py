"""Main pipeline orchestrator with DQ validation and Power BI integration."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.pipeline.dynamic_pipeline import DynamicDataPipeline
from src.quality.dq_validator import DQValidator, create_default_hash_constraints, create_common_numeric_constraints
from src.quality.logger import ExecutionAuditLogger, get_logger, reset_logger
from src.powerbi.powerbi_connector import PowerBIConnector

logger = logging.getLogger(__name__)


class MainPipeline:
    """
    Main pipeline orchestrator with Data Quality validation and Power BI integration.

    Steps:
    1. Bronze: Ingest CSV files
    2. Silver: Clean and normalize
    3. Data Vault: Transform to Hubs, Links, Satellites
    4. [NEW] DQ Validation: Run quality checks after Vault transformation
    5. Gold: Export Parquet with star-schema structure
    6. [NEW] Power BI: Generate semantic layer connectors
    """

    def __init__(
        self,
        bronze_db: str = "data/bronze/bronze.db",
        silver_db: str = "data/silver/silver.db",
        vault_db: str = "data/vault/vault.db",
        gold_path: str = "data/gold",
        bronze_watch_dir: str = "data/bronze_watch",
        powerbi_output_dir: str = "outputs/powerbi",
        log_dir: str = "logs",
    ):
        self.bronze_db = Path(bronze_db)
        self.silver_db = Path(silver_db)
        self.vault_db = Path(vault_db)
        self.gold_path = Path(gold_path)
        self.bronze_watch_dir = Path(bronze_watch_dir)
        self.powerbi_output_dir = Path(powerbi_output_dir)
        self.log_dir = Path(log_dir)

        # Create directories
        for path in [
            self.bronze_db.parent, self.silver_db.parent,
            self.vault_db.parent, self.gold_path,
            self.bronze_watch_dir, self.powerbi_output_dir,
            self.log_dir
        ]:
            path.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.pipeline = DynamicDataPipeline(
            bronze_db=str(self.bronze_db),
            silver_db=str(self.silver_db),
            vault_db=str(self.vault_db),
            gold_path=str(self.gold_path),
            bronze_watch_dir=str(self.bronze_watch_dir),
        )
        self.dq_validator = DQValidator(quarantine_path=str(self.log_dir / "quarantine"))
        self.audit_logger = ExecutionAuditLogger(log_dir=str(self.log_dir))

        logger.info("MainPipeline initialized")

    def run_full_pipeline(
        self,
        source_dir: str = "data/bronze_watch",
        dq_config: Optional[dict[str, Any]] = None,
        export_star_schema: bool = True,
    ) -> dict[str, Any]:
        """
        Run complete Bronze -> Silver -> Gold pipeline with DQ validation.

        Args:
            source_dir: Directory containing source CSV files
            dq_config: Data quality configuration
            export_star_schema: Whether to export star-schema for Power BI

        Returns:
            Pipeline execution results
        """
        self.audit_logger.start_pipeline("full_pipeline")
        start_time = datetime.now(timezone.utc)

        results = {
            "pipeline_start": start_time.isoformat(),
            "dq_results": {},
            "gold_exports": None,
            "powerbi_outputs": None,
            "status": "in_progress",
        }

        try:
            # 1. Bronze - Ingest CSV files
            logger.info("=" * 60)
            logger.info("BRONZE LAYER: Ingesting CSV files")
            logger.info("=" * 60)
            bronze_results = self.pipeline.ingest_csv_files(source_dir)
            self.audit_logger.record_stage("bronze", bronze_results)

            # 2. Silver - Clean and normalize
            logger.info("=" * 60)
            logger.info("SILVER LAYER: Cleaning and normalizing")
            logger.info("=" * 60)
            silver_results = self.pipeline.process_to_silver()
            self.audit_logger.record_stage("silver", silver_results)

            # 3. Data Vault transformation
            logger.info("=" * 60)
            logger.info("DATA VAULT: Transforming to hubs/links/sellites")
            logger.info("=" * 60)
            vault_results = self.pipeline.transform_to_vault()
            self.audit_logger.record_stage("vault", vault_results)

            # 4. [NEW] Data Quality Validation
            logger.info("=" * 60)
            logger.info("DQ VALIDATION: Running quality checks")
            logger.info("=" * 60)
            dq_results = self._run_dq_validation(vault_results, dq_config)
            results["dq_results"] = dq_results

            # 5. Gold - Export Parquet
            logger.info("=" * 60)
            logger.info("GOLD LAYER: Exporting to Parquet")
            logger.info("=" * 60)
            gold_results = self.pipeline.export_to_gold()
            self.audit_logger.record_stage("gold", gold_results)
            results["gold_exports"] = gold_results

            # 6. [NEW] Power BI Semantic Layer Export
            if export_star_schema:
                logger.info("=" * 60)
                logger.info("POWER BI: Generating semantic layer")
                logger.info("=" * 60)
                powerbi_results = self._export_powerbi_semantic_layer(gold_results)
                results["powerbi_outputs"] = powerbi_results

            results["status"] = "success"

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            self.audit_logger.add_error("pipeline", str(e))
            results["status"] = "failed"
            results["error"] = str(e)

        finally:
            end_time = datetime.now(timezone.utc)
            duration = (end_time - start_time).total_seconds()

            results["pipeline_end"] = end_time.isoformat()
            results["duration_seconds"] = duration

            self.audit_logger.end_pipeline(results["status"])

            logger.info("=" * 60)
            logger.info(f"PIPELINE COMPLETE: {results['status']} in {duration:.2f}s")
            logger.info("=" * 60)

        return results

    def _run_dq_validation(
        self,
        vault_results: dict[str, Any],
        dq_config: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Run Data Quality validation on vault tables."""
        dq_config = dq_config or {}

        dq_results = {
            "hubs": {},
            "links": {},
            "satellites": {},
            "total_validated_rows": 0,
            "total_quarantined_rows": 0,
            "schema_drift_detected": False,
        }

        import duckdb

        # Get vault tables
        hub_tables = vault_results.get("hubs", {})
        link_tables = vault_results.get("links", {})
        satellite_tables = vault_results.get("satellites", {})

        conn = duckdb.connect(str(self.vault_db))

        try:
            db_name = self.vault_db.stem

            # Validate Hubs
            for hub_name, hub_info in hub_tables.items():
                try:
                    df = conn.execute(f'SELECT * FROM {db_name}.hub."{hub_name}"').df()

                    hash_cols = [c for c in df.columns if c.upper().startswith("HK_")]
                    result = self.dq_validator.validate_hash_keys(
                        df, hub_name, hash_cols
                    )

                    dq_results["hubs"][hub_name] = result.model_dump()
                    dq_results["total_validated_rows"] += result.row_count
                    dq_results["total_quarantined_rows"] += result.null_count

                    self.audit_logger.record_dq_check(
                        hub_name, result.row_count, result.null_count,
                        schema_drift=False
                    )

                except Exception as e:
                    logger.error(f"DQ validation failed for hub {hub_name}: {e}")

            # Validate Links
            for link_name, link_info in link_tables.items():
                try:
                    df = conn.execute(f'SELECT * FROM {db_name}.link."{link_name}"').df()

                    hash_cols = [c for c in df.columns if c.upper().startswith(("HK_", "HK_LINK_"))]
                    result = self.dq_validator.validate_hash_keys(
                        df, link_name, hash_cols
                    )

                    dq_results["links"][link_name] = result.model_dump()

                except Exception as e:
                    logger.error(f"DQ validation failed for link {link_name}: {e}")

            # Validate Satellites
            for sat_name, sat_info in satellite_tables.items():
                try:
                    df = conn.execute(f'SELECT * FROM {db_name}.sat."{sat_name}"').df()

                    hash_cols = [c for c in df.columns if c.upper().startswith("HK_")]
                    result = self.dq_validator.validate_hash_keys(
                        df, sat_name, hash_cols
                    )

                    dq_results["satellites"][sat_name] = result.model_dump()
                    dq_results["total_validated_rows"] += result.row_count

                except Exception as e:
                    logger.error(f"DQ validation failed for satellite {sat_name}: {e}")

        finally:
            conn.close()

        logger.info(f"DQ Validation complete: {dq_results['total_validated_rows']} rows validated, {dq_results['total_quarantined_rows']} quarantined")

        return dq_results

    def _export_powerbi_semantic_layer(
        self,
        gold_results: dict[str, Any]
    ) -> dict[str, Any]:
        """Export star-schema for Power BI consumption."""
        import duckdb

        connector = PowerBIConnector(
            gold_path=str(self.gold_path),
            output_dir=str(self.powerbi_output_dir)
        )

        conn = duckdb.connect(str(self.silver_db))
        db_name = self.silver_db.stem

        tables = {}
        try:
            # Get Silver tables and export cleanly
            silver_table_names = conn.execute(f"""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'silver' AND table_catalog = '{db_name}'
            """).fetchall()

            for (table_name,) in silver_table_names:
                try:
                    df = conn.execute(f'SELECT * FROM {db_name}.silver."{table_name}"').df()
                    tables[table_name] = df
                except Exception as e:
                    logger.warning(f"Could not load silver table {table_name}: {e}")

        finally:
            conn.close()

        relationships = gold_results.get("relationships", [])

        powerbi_results = connector.write_all_outputs(tables, relationships)

        logger.info(f"Power BI outputs written to: {self.powerbi_output_dir}")

        return powerbi_results


def run_pipeline(
    source_dir: str = "data/bronze_watch",
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Run the enhanced pipeline with DQ validation and Power BI integration.

    This is the main entry point for running the full pipeline.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    reset_logger()
    get_logger()

    pipeline = MainPipeline()
    results = pipeline.run_full_pipeline(
        source_dir=source_dir,
        dq_config=config.get("dq", None) if config else None,
        export_star_schema=True,
    )

    return results


if __name__ == "__main__":
    import sys

    source_dir = sys.argv[1] if len(sys.argv) > 1 else "data/bronze_watch"
    results = run_pipeline(source_dir=source_dir)

    print(f"\nPipeline status: {results['status']}")
    print(f"Duration: {results['duration_seconds']:.2f}s")
    if results.get("dq_results"):
        dq = results["dq_results"]
        print(f"DQ Validated: {dq.get('total_validated_rows', 0)} rows")
        print(f"Quarantined: {dq.get('total_quarantined_rows', 0)} rows")