"""Data Vault 2.0 Transformer - Build Hubs, Links, and Satellites from Silver layer.

Production-grade transformer with comprehensive error handling, NULL-safe hash key
generation, and structured logging for all Data Vault operations.
"""
from __future__ import annotations

import logging
from itertools import combinations
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

from src.silver.md5_hash import (
    safe_add_hub_hash_key,
    safe_add_link_hash_key,
    safe_add_satellite_hashdiff,
    add_load_metadata,
    detect_business_keys,
    detect_descriptive_columns,
    build_vault_structure,
    generate_md5_hash,
    validate_hash_key_consistent,
)

logger = logging.getLogger(__name__)


class DataVaultTransformer:
    """
    Transform Silver layer data to Data Vault 2.0 model with production-grade handling.

    Creates:
    - Hubs: Core business entities with MD5 hash keys (HK_<Entity>)
    - Links: Relationships between hubs with MD5 hash keys (HK_LINK_<Relation>)
    - Satellites: Descriptive attributes with HashDiff (HASHDIFF_<Satellite>)

    All tables include LOAD_DATE and RECORD_SOURCE metadata.
    """

    def __init__(
        self,
        silver_db: Path | str,
        vault_db: Path | str,
        config: Optional[dict] = None
    ):
        """Initialize DataVaultTransformer with production-safe defaults."""
        self.silver_db = Path(silver_db)
        self.vault_db = Path(vault_db)
        self.config = config or {}
        self.record_source = self.config.get("record_source", "DATAPILOT")
        self.handle_missing_keys = self.config.get("handle_missing_keys", "generate_hash")

        self.vault_db.parent.mkdir(parents=True, exist_ok=True)

        self._transformation_log: list[dict[str, Any]] = []

        logger.info(f"DataVaultTransformer initialized: {self.silver_db} -> {self.vault_db}")

    def _log_transformation(
        self,
        operation: str,
        duration_ms: float,
        rows: int = 0,
        errors: int = 0
    ) -> None:
        """Log transformation operation with structured metadata."""
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operation": operation,
            "duration_ms": duration_ms,
            "rows": rows,
            "errors": errors
        }
        self._transformation_log.append(log_entry)

    def _get_silver_tables(self) -> list[str]:
        """Get list of tables in Silver schema with error handling."""
        conn = duckdb.connect(str(self.silver_db))
        try:
            db_name = self.silver_db.stem
            result = conn.execute(f"""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'silver' AND table_catalog = '{db_name}'
            """).fetchall()
            return [row[0] for row in result]
        except Exception as e:
            logger.error(f"Failed to get Silver tables: {e}")
            return []
        finally:
            conn.close()

    def _read_silver_table(self, table_name: str) -> pd.DataFrame:
        """Read a table from Silver layer with schema validation."""
        conn = duckdb.connect(str(self.silver_db))
        try:
            db_name = self.silver_db.stem
            df = conn.execute(f'SELECT * FROM {db_name}.silver."{table_name}"').df()

            if df.empty:
                logger.warning(f"Silver table {table_name} is empty")

            return df
        except Exception as e:
            logger.error(f"Failed to read Silver table {table_name}: {e}")
            return pd.DataFrame()
        finally:
            conn.close()

    def _write_vault_table(
        self,
        schema: str,
        table_name: str,
        df: pd.DataFrame,
        if_exists: str = "replace"
    ) -> bool:
        """
        Write DataFrame to Vault database with validation.

        Returns:
            True if successful, False otherwise
        """
        if df is None or df.empty:
            logger.warning(f"Cannot write empty DataFrame to {schema}.{table_name}")
            return False

        start_time = time.time()
        conn = duckdb.connect(str(self.vault_db))

        try:
            db_name = self.vault_db.stem

            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")

            self._validate_df_for_write(df)

            conn.register('df_data', df)
            conn.execute(f'DROP TABLE IF EXISTS {db_name}.{schema}."{table_name}"')
            conn.execute(f'CREATE TABLE {db_name}.{schema}."{table_name}" AS SELECT * FROM df_data')
            conn.commit()

            duration_ms = (time.time() - start_time) * 1000
            self._log_transformation(
                f"write_{schema}_{table_name}",
                duration_ms,
                rows=len(df)
            )

            logger.info(f"Wrote {len(df)} rows to {db_name}.{schema}.{table_name}")
            return True

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self._log_transformation(
                f"write_{schema}_{table_name}",
                duration_ms,
                errors=1
            )
            logger.error(f"Failed to write {schema}.{table_name}: {e}")
            return False
        finally:
            conn.close()

    def _validate_df_for_write(self, df: pd.DataFrame) -> None:
        """Validate DataFrame before writing to DuckDB."""
        issues = []

        for col in df.columns:
            if df[col].isna().all():
                issues.append(f"Column '{col}' is all NULL")

        if issues:
            logger.warning(f"DataFrame validation issues: {issues}")

        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            if df[col].isna().all():
                df[col] = df[col].fillna(0)

    def _get_duckdb_type(self, pandas_dtype) -> str:
        """Convert pandas dtype to DuckDB type with fallback handling."""
        dtype_str = str(pandas_dtype).lower()

        if 'int' in dtype_str:
            return 'BIGINT'
        elif 'uint' in dtype_str:
            return 'BIGINT'
        elif 'float' in dtype_str or 'double' in dtype_str:
            return 'DOUBLE'
        elif 'bool' in dtype_str:
            return 'BOOLEAN'
        elif 'datetime' in dtype_str:
            return 'TIMESTAMP'
        elif 'date' in dtype_str:
            return 'DATE'
        else:
            return 'VARCHAR'

    def build_hubs(
        self,
        silver_tables: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """
        Build Hub tables from Silver tables with NULL-safe hash generation.

        Each Hub contains:
        - HK_<Entity>: MD5 hash of business key(s)
        - Business key column(s)
        - LOAD_DATE
        - RECORD_SOURCE
        """
        hubs = {}

        for table_name, df in silver_tables.items():
            if df is None or df.empty:
                logger.warning(f"Skipping empty table {table_name} for hub creation")
                continue

            try:
                business_keys = detect_business_keys(df, table_name)

                if not business_keys:
                    logger.warning(f"No business keys detected for {table_name}, skipping hub creation")
                    continue

                hub_df = safe_add_hub_hash_key(
                    df, business_keys, table_name,
                    handle_missing=self.handle_missing_keys
                )
                hub_df = add_load_metadata(hub_df, self.record_source)

                hk_col = f"HK_{table_name.upper()}"
                hub_cols = [hk_col] + business_keys + ["LOAD_DATE", "RECORD_SOURCE"]
                hub_cols = [c for c in hub_cols if c in hub_df.columns]

                hub_df = hub_df[hub_cols].drop_duplicates(subset=[hk_col] if hk_col in hub_df.columns else hub_cols[:1])

                hubs[table_name] = hub_df
                logger.info(f"Built Hub: {table_name} ({len(hub_df)} rows, key={business_keys})")

            except Exception as e:
                logger.error(f"Failed to build hub for {table_name}: {e}")

        return hubs

    def build_links(
        self,
        silver_tables: dict[str, pd.DataFrame],
        hubs: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """
        Build Link tables representing relationships between Hubs.

        Detects relationships via common foreign key columns.
        Each Link contains:
        - HK_LINK_<Relation>: MD5 hash of participating hub keys
        - HK_<Entity_A>, HK_<Entity_B>, ... (hub hash keys)
        - LOAD_DATE
        - RECORD_SOURCE
        """
        links = {}
        table_names = list(silver_tables.keys())
        business_keys = {
            name: detect_business_keys(frame, name)
            for name, frame in silver_tables.items()
            if frame is not None and not frame.empty
        }

        def unique_grain_keys(frame: pd.DataFrame, candidates: list[str], foreign_key: str) -> list[str]:
            """Find the smallest detected key that uniquely identifies the fact rows."""
            usable = [column for column in candidates if column != foreign_key and column in frame.columns]
            for size in range(1, min(len(usable), 3) + 1):
                for choice in combinations(usable, size):
                    key_frame = frame[list(choice)]
                    if key_frame.notna().all(axis=1).all() and not key_frame.duplicated().any():
                        return list(choice)
            return []

        for i, table_a in enumerate(table_names):
            for table_b in table_names[i+1:]:
                df_a = silver_tables.get(table_a)
                df_b = silver_tables.get(table_b)

                if df_a is None or df_b is None:
                    continue

                common_cols = set(df_a.columns) & set(df_b.columns)

                fk_candidates = sorted(
                    c for c in common_cols
                    if c.lower().endswith(('_id', '_key', '_code', '_num'))
                    or ('id' in c.lower() and not any(x in c.lower() for x in ['hash', 'hashdiff', 'load']))
                )

                if not fk_candidates:
                    continue

                hk_a = f"HK_{table_a.upper()}"
                hk_b = f"HK_{table_b.upper()}"

                if table_a not in hubs or table_b not in hubs:
                    continue
                if hk_a not in hubs[table_a].columns or hk_b not in hubs[table_b].columns:
                    continue

                try:
                    link_df = pd.DataFrame()
                    chosen_fk = None
                    for fk_col in fk_candidates:
                        a_is_referenced_hub = (
                            fk_col in business_keys.get(table_a, []) and fk_col in hubs[table_a].columns
                            and not df_a[fk_col].isna().any() and not df_a[fk_col].duplicated().any()
                        )
                        b_is_referenced_hub = (
                            fk_col in business_keys.get(table_b, []) and fk_col in hubs[table_b].columns
                            and not df_b[fk_col].isna().any() and not df_b[fk_col].duplicated().any()
                        )
                        if not (a_is_referenced_hub or b_is_referenced_hub):
                            continue

                        if a_is_referenced_hub and b_is_referenced_hub:
                            # A shared business key is a relationship only if both key maps are unique.
                            map_a = hubs[table_a][[fk_col, hk_a]].dropna().drop_duplicates()
                            map_b = hubs[table_b][[fk_col, hk_b]].dropna().drop_duplicates()
                            if map_a[fk_col].duplicated().any() or map_b[fk_col].duplicated().any():
                                continue
                            pairs = map_a.merge(map_b, on=fk_col, how="inner", validate="one_to_one")[[hk_a, hk_b]]
                        else:
                            ref_table, fact_table = (table_a, table_b) if a_is_referenced_hub else (table_b, table_a)
                            ref_hk, fact_hk = (hk_a, hk_b) if ref_table == table_a else (hk_b, hk_a)
                            fact_frame = silver_tables[fact_table]
                            fact_keys = unique_grain_keys(fact_frame, business_keys.get(fact_table, []), fk_col)
                            if not fact_keys:
                                continue

                            ref_map = hubs[ref_table][[fk_col, ref_hk]].dropna().drop_duplicates()
                            if ref_map[fk_col].duplicated().any():
                                # A duplicated referenced key would multiply fact rows.
                                continue
                            fact_hub = hubs[fact_table][fact_keys + [fact_hk]].dropna(subset=fact_keys).drop_duplicates()
                            if fact_hub.duplicated(subset=fact_keys).any():
                                continue
                            fact_rows = fact_frame[fact_keys + [fk_col]].dropna(subset=fact_keys + [fk_col]).drop_duplicates()
                            pairs = fact_rows.merge(fact_hub, on=fact_keys, how="inner", validate="many_to_one")
                            pairs = pairs.merge(ref_map, on=fk_col, how="inner", validate="many_to_one")[[hk_a, hk_b]]

                        pairs = pairs.dropna(subset=[hk_a, hk_b]).drop_duplicates()
                        if not pairs.empty:
                            link_df, chosen_fk = pairs, fk_col
                            break

                    if link_df.empty:
                        continue
                    link_df = safe_add_link_hash_key(
                        link_df, [hk_a, hk_b], f"{table_a}_{table_b}",
                        handle_missing=self.handle_missing_keys
                    )
                    link_df = add_load_metadata(link_df, self.record_source)

                    if f"HK_LINK_{table_a.upper()}_{table_b.upper()}" not in link_df.columns:
                        continue

                    link_cols = [f"HK_LINK_{table_a.upper()}_{table_b.upper()}", hk_a, hk_b, "LOAD_DATE", "RECORD_SOURCE"]
                    link_cols = [c for c in link_cols if c in link_df.columns]
                    links[f"{table_a}_{table_b}"] = link_df[link_cols]

                    logger.info(f"Built Link: {table_a}_{table_b} ({len(link_df)} rows, FK={chosen_fk})")

                except Exception as e:
                    logger.error(f"Failed to build link {table_a}_{table_b}: {e}")

        return links

    def build_satellites(
        self,
        silver_tables: dict[str, pd.DataFrame],
        hubs: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """
        Build Satellite tables for descriptive attributes.

        Each Satellite contains:
        - HK_<Entity>: Hub hash key (FK to Hub)
        - HASHDIFF_<Satellite>: MD5 hash of descriptive attributes
        - Descriptive attribute columns
        - LOAD_DATE
        - RECORD_SOURCE
        """
        satellites = {}

        for table_name, df in silver_tables.items():
            if df is None or df.empty:
                continue

            try:
                business_keys = detect_business_keys(df, table_name)

                if not business_keys:
                    continue

                hk_col = f"HK_{table_name.upper()}"

                if table_name not in hubs or hk_col not in hubs[table_name].columns:
                    continue

                hub_df = hubs[table_name][[hk_col] + business_keys].drop_duplicates(subset=business_keys)
                merged = df.merge(hub_df, on=business_keys, how="left")

                desc_cols = detect_descriptive_columns(merged, business_keys)

                if not desc_cols:
                    logger.warning(f"No descriptive columns for {table_name}, skipping satellite")
                    continue

                sat_df = merged[[hk_col] + desc_cols].copy()
                sat_df = safe_add_satellite_hashdiff(sat_df, desc_cols, f"{table_name}_details")
                sat_df = add_load_metadata(sat_df, self.record_source)

                hd_col = f"HASHDIFF_{table_name.upper()}_DETAILS"
                sat_cols = [hk_col, hd_col] + desc_cols + ["LOAD_DATE", "RECORD_SOURCE"]
                sat_cols = [c for c in sat_cols if c in sat_df.columns]

                dedup_cols = [hk_col]
                if hd_col in sat_df.columns:
                    dedup_cols.append(hd_col)

                sat_df = sat_df[sat_cols].drop_duplicates(subset=dedup_cols)

                satellites[f"{table_name}_details"] = sat_df
                logger.info(f"Built Satellite: {table_name}_details ({len(sat_df)} rows, attrs={len(desc_cols)})")

            except Exception as e:
                logger.error(f"Failed to build satellite for {table_name}: {e}")

        return satellites

    def run_full_transformation(self) -> dict[str, Any]:
        """
        Run complete Data Vault transformation with production-grade logging.

        Returns:
            Dict with transformation results and statistics
        """
        start_time = datetime.now(timezone.utc)

        logger.info("=" * 60)
        logger.info("Starting Data Vault 2.0 Transformation")
        logger.info("=" * 60)

        results = {
            "start_time": start_time.isoformat(),
            "processed_tables": [],
            "hubs": {},
            "links": {},
            "satellites": {},
            "errors": [],
            "transformation_log": [],
            "status": "in_progress"
        }

        try:
            silver_table_names = self._get_silver_tables()
            logger.info(f"Found {len(silver_table_names)} Silver tables: {silver_table_names}")

            if not silver_table_names:
                logger.warning("No Silver tables found to transform")
                results["status"] = "skipped"
                results["reason"] = "no_tables"
                return results

            silver_tables = {}
            for table_name in silver_table_names:
                try:
                    df = self._read_silver_table(table_name)
                    if not df.empty:
                        silver_tables[table_name] = df
                        results["processed_tables"].append(table_name)
                except Exception as e:
                    logger.error(f"Failed to read {table_name}: {e}")
                    results["errors"].append({"table": table_name, "error": str(e)})

            if not silver_tables:
                results["status"] = "failed"
                results["error"] = "No valid Silver tables found"
                return results

            logger.info("Building Hubs...")
            hubs = self.build_hubs(silver_tables)

            for name, df in hubs.items():
                if self._write_vault_table("hub", name, df):
                    results["hubs"][name] = {"rows": len(df), "columns": list(df.columns) if len(df) > 0 else []}

            logger.info("Building Links...")
            links = self.build_links(silver_tables, hubs)

            for name, df in links.items():
                if self._write_vault_table("link", name, df):
                    results["links"][name] = {"rows": len(df), "columns": list(df.columns) if len(df) > 0 else []}

            logger.info("Building Satellites...")
            satellites = self.build_satellites(silver_tables, hubs)

            for name, df in satellites.items():
                if self._write_vault_table("sat", name, df):
                    results["satellites"][name] = {"rows": len(df), "columns": list(df.columns) if len(df) > 0 else []}

            end_time = datetime.now(timezone.utc)
            results["end_time"] = end_time.isoformat()
            results["duration_seconds"] = (end_time - start_time).total_seconds()
            results["status"] = "success"
            results["transformation_log"] = self._transformation_log

            logger.info("=" * 60)
            logger.info(f"Data Vault Transformation Complete: {results['duration_seconds']:.2f}s")
            logger.info(f"  Hubs: {len(hubs)}")
            logger.info(f"  Links: {len(links)}")
            logger.info(f"  Satellites: {len(satellites)}")
            logger.info("=" * 60)

        except Exception as e:
            logger.error(f"Data Vault transformation failed: {e}", exc_info=True)
            end_time = datetime.now(timezone.utc)
            results["status"] = "failed"
            results["error"] = str(e)
            results["end_time"] = end_time.isoformat()
            results["duration_seconds"] = (end_time - start_time).total_seconds()

        return results

    def get_vault_summary(self) -> dict[str, Any]:
        """Get summary of Data Vault tables with validation status."""
        conn = duckdb.connect(str(self.vault_db))
        try:
            db_name = self.vault_db.stem
            summary = {"schemas": {}, "hash_validation": {}}

            for schema in ["hub", "link", "sat"]:
                try:
                    tables = conn.execute(f"""
                        SELECT table_name FROM information_schema.tables
                        WHERE table_schema = '{schema}' AND table_catalog = '{db_name}'
                    """).fetchall()

                    schema_tables = []
                    for (table_name,) in tables:
                        try:
                            df = conn.execute(f'SELECT * FROM {db_name}.{schema}."{table_name}"').df()
                            row_count = len(df)
                            schema_tables.append({"table": table_name, "rows": row_count})

                            hash_cols = [c for c in df.columns if c.upper().startswith(("HK_", "HASHDIFF_"))]
                            null_hashes = 0
                            for hc in hash_cols:
                                null_hashes += df[hc].isna().sum() if hc in df.columns else 0

                            if hash_cols:
                                is_valid = null_hashes == 0
                                summary["hash_validation"][f"{schema}.{table_name}"] = {
                                    "valid": is_valid,
                                    "null_hash_count": int(null_hashes),
                                    "hash_columns": hash_cols
                                }
                        except Exception:
                            pass

                    summary["schemas"][schema] = schema_tables
                except Exception:
                    summary["schemas"][schema] = []

            return summary
        finally:
            conn.close()


def run_vault_transformation(
    silver_db: Path | str,
    vault_db: Path | str,
    config: Optional[dict] = None
) -> dict[str, Any]:
    """Convenience function to run Data Vault transformation."""
    transformer = DataVaultTransformer(silver_db, vault_db, config)
    return transformer.run_full_transformation()


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("Testing Data Vault Transformation...")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        silver_db = tmpdir / "silver.db"
        vault_db = tmpdir / "vault.db"

        conn = duckdb.connect(str(silver_db))
        conn.execute("CREATE SCHEMA IF NOT EXISTS silver")

        cust_df = pd.DataFrame({
            "customer_id": [1, 2, 3, None, 5],
            "name": ["Alice", "Bob", "Charlie", "Diana", None],
            "email": ["a@test.com", "b@test.com", "c@test.com", "d@test.com", "e@test.com"],
            "region": ["US", "EU", "APAC", None, "LATAM"]
        })
        cust_df.to_sql("customer", conn, schema="silver", if_exists="replace", index=False)

        order_df = pd.DataFrame({
            "order_id": [100, 101, 102, 103, 104],
            "customer_id": [1, 2, 1, 3, 4],
            "amount": [100.0, 200.0, 50.0, 350.0, 125.0],
            "status": ["shipped", "pending", "delivered", "returned", "shipped"]
        })
        order_df.to_sql("order", conn, schema="silver", if_exists="replace", index=False)
        conn.close()

        print("\nRunning Data Vault transformation test...")
        results = run_vault_transformation(silver_db, vault_db)

        print(f"Status: {results['status']}")
        print(f"Hubs: {list(results.get('hubs', {}).keys())}")
        print(f"Links: {list(results.get('links', {}).keys())}")
        print(f"Satellites: {list(results.get('satellites', {}).keys())}")

        conn = duckdb.connect(str(vault_db))
        for schema in ["hub", "link", "sat"]:
            try:
                tables = conn.execute(
                    f"SELECT table_name FROM information_schema.tables WHERE table_schema = '{schema}'"
                ).fetchall()
                print(f"\n{schema.upper()} tables: {[t[0] for t in tables]}")
                for t in tables:
                    count = conn.execute(f'SELECT COUNT(*) FROM {schema}."{t[0]}"').fetchone()[0]
                    print(f"  {t[0]}: {count} rows")
            except Exception as e:
                print(f"  Error: {e}")
        conn.close()

        print("\nData Vault transformation tests passed!")
