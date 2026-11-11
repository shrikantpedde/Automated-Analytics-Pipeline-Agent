"""Dynamic CSV file watcher for Bronze layer ingestion."""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class CSVFileWatcher:
    """Watch a directory for new CSV files and ingest them to Bronze layer."""

    def __init__(
        self,
        watch_dir: Path | str,
        bronze_db: Path | str,
        processed_dir: Optional[Path | str] = None,
        poll_interval: float = 5.0,
    ):
        self.watch_dir = Path(watch_dir).resolve()
        self.bronze_db = Path(bronze_db).resolve()
        self.processed_dir = Path(processed_dir).resolve() if processed_dir else self.watch_dir / "_processed"
        self.poll_interval = poll_interval
        self._processed_tables = set()
        self._stop_event = False

        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.bronze_db.parent.mkdir(parents=True, exist_ok=True)

    def _get_csv_files(self) -> list[Path]:
        """Find all CSV files in watch directory."""
        return sorted([
            p for p in self.watch_dir.rglob("*.csv")
            if p.is_file() and not any(part.startswith("_") for part in p.relative_to(self.watch_dir).parts)
        ])

    def _table_name_from_path(self, file_path: Path) -> str:
        """Generate Bronze table name from file path."""
        rel_path = file_path.relative_to(self.watch_dir)
        table_name = str(rel_path).replace("\\", "_").replace("/", "_").replace(".csv", "")
        table_name = "".join(c if c.isalnum() or c == "_" else "_" for c in table_name)
        table_name = table_name[:127]
        return table_name.lower()

    def _ingest_file(self, file_path: Path, table_name: str) -> bool:
        """Ingest single CSV file to Bronze DuckDB table."""
        try:
            import duckdb

            df = pd.read_csv(file_path, dtype=str, keep_default_na=False)

            conn = duckdb.connect(str(self.bronze_db))

            try:
                # Get database name for explicit catalog qualification
                db_name = self.bronze_db.stem

                # Create schema - DuckDB handles this in default catalog
                conn.execute('CREATE SCHEMA IF NOT EXISTS bronze')

                # Build column definitions
                col_defs = ", ".join([f'"{col}" VARCHAR' for col in df.columns])

                # Drop existing table if exists - use explicit catalog
                conn.execute(f'DROP TABLE IF EXISTS {db_name}.bronze.{table_name}')

                # Create new table - use explicit catalog
                conn.execute(f'CREATE TABLE {db_name}.bronze.{table_name} ({col_defs})')

                # Register DataFrame and insert
                conn.register('df_data', df)
                conn.execute(f"INSERT INTO {db_name}.bronze.{table_name} SELECT * FROM df_data")

                # Add metadata columns for tracking (one per statement - DuckDB limitation)
                conn.execute(f'''
                    ALTER TABLE {db_name}.bronze.{table_name}
                    ADD COLUMN IF NOT EXISTS _ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ''')
                conn.execute(f'''
                    ALTER TABLE {db_name}.bronze.{table_name}
                    ADD COLUMN IF NOT EXISTS _source_file VARCHAR
                ''')
                conn.execute(f'''
                    ALTER TABLE {db_name}.bronze.{table_name}
                    ADD COLUMN IF NOT EXISTS _file_size_bytes BIGINT
                ''')

                file_size = file_path.stat().st_size
                conn.execute(f'''
                    UPDATE {db_name}.bronze.{table_name}
                    SET _source_file = '{file_path.name}',
                        _file_size_bytes = {file_size}
                ''')

                conn.commit()
                conn.close()

                logger.info(f"Bronze ingested: {table_name} ({len(df)} rows) from {file_path.name}")
                return True

            except Exception as e:
                conn.close()
                raise e

        except Exception as e:
            logger.error(f"Failed to ingest {file_path}: {e}")
            return False

    def ingest_new_files(self) -> dict[str, list[str]]:
        """Ingest all new CSV files found in watch directory."""
        discovered = self._get_csv_files()
        ingested = []
        skipped = []

        for file_path in discovered:
            table_name = self._table_name_from_path(file_path)

            if table_name in self._processed_tables:
                skipped.append(str(file_path))
                continue

            success = self._ingest_file(file_path, table_name)

            if success:
                self._processed_tables.add(table_name)
                ingested.append(table_name)

                try:
                    dest_path = self.processed_dir / file_path.name
                    if dest_path.exists():
                        dest_path = self.processed_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file_path.name}"
                    file_path.rename(dest_path)
                except Exception as e:
                    logger.warning(f"Could not move processed file {file_path}: {e}")
            else:
                skipped.append(str(file_path))

        return {"ingested": ingested, "skipped": skipped}

    def start_watching(self, callback: Optional[Callable[[dict], None]] = None):
        """Start watching directory in polling mode."""
        logger.info(f"Starting CSV watcher on {self.watch_dir} (polling every {self.poll_interval}s)")

        self.ingest_new_files()

        while not self._stop_event:
            time.sleep(self.poll_interval)
            result = self.ingest_new_files()

            if result["ingested"] or callback:
                if callback:
                    callback(result)
                elif result["ingested"]:
                    logger.info(f"New tables ingested: {result['ingested']}")

    def stop(self):
        """Stop the watcher."""
        self._stop_event = True

    def get_bronze_tables(self) -> list[str]:
        """List all tables in Bronze schema."""
        try:
            import duckdb
            db_name = self.bronze_db.stem
            conn = duckdb.connect(str(self.bronze_db))
            result = conn.execute(
                f"SELECT table_name FROM information_schema.tables WHERE table_schema = 'bronze' AND table_catalog = '{db_name}'"
            ).fetchall()
            conn.close()
            return [row[0] for row in result]
        except Exception:
            return []


class AutomaticCSVIngestor:
    """Simplified automatic CSV ingestor without continuous watching."""

    def __init__(self, watch_dir: Path | str, bronze_db: Path | str):
        self.watcher = CSVFileWatcher(watch_dir, bronze_db)

    def ingest_all(self) -> dict[str, list[str]]:
        """Ingest all CSV files in directory once."""
        return self.watcher.ingest_new_files()

    def ingest_file(self, file_path: Path | str) -> bool:
        """Ingest a single file."""
        file_path = Path(file_path).resolve()
        table_name = self.watcher._table_name_from_path(file_path)
        return self.watcher._ingest_file(file_path, table_name)