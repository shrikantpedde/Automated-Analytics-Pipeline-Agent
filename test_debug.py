#!/usr/bin/env python
"""Debug script to trace the analyst package build issue."""
import tempfile
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path.cwd()))

from main import make_synthetic_olist
from src.etl.legacy_pipeline import DataPipeline

def test_parquet_read():
    with tempfile.TemporaryDirectory(prefix='debug_test_') as tmp:
        tmp_path = Path(tmp)
        make_synthetic_olist(tmp_path / 'in')
        out = Path(tmp_path) / 'out'
        out.mkdir(parents=True, exist_ok=True)

        result = DataPipeline(tmp_path / 'in', out).run()
        quality_dict = {row['table']: row for row in result.quality}

        # Test the master csv creation directly
        import duckdb
        import pandas as pd
        from agent.analyst_package.engine import detect_fields

        fact_root = out / 'parquet' / 'hive' / 'fact_order_items'
        # Properly escape for DuckDB
        parquet_glob = str(fact_root / '**' / '*.parquet').replace('\\', '/').replace("'", "''")
        master_path = out / 'master_analytics.csv'
        master_sql_path = str(master_path).replace('\\', '/').replace("'", "''")

        print('Parquet glob:', parquet_glob)
        print('Master SQL path:', master_sql_path)

        con = duckdb.connect(':memory:')
        try:
            # Get column names from the parquet
            schema_query = f"DESCRIBE SELECT * FROM read_parquet('{parquet_glob}', hive_partitioning=true) LIMIT 1"
            print('Schema query:', schema_query[:150])
            schema = con.execute(schema_query).fetchall()
            columns = [row[0] for row in schema]
            print('Columns:', columns)

            # Build projection with all columns
            projection = ', '.join(f'"{col}"' for col in columns)
            query = f"SELECT {projection} FROM read_parquet('{parquet_glob}', hive_partitioning=true)"
            print('Query:', query[:200])

            row_count = int(con.execute(f"SELECT COUNT(*) FROM ({query})").fetchone()[0])
            print('Row count:', row_count)

            if row_count > 0:
                con.execute(f"COPY ({query}) TO '{master_sql_path}' (FORMAT CSV, HEADER true, DELIMITER ',')")
                print('Master CSV created successfully')

                # Verify it exists
                if master_path.is_file():
                    print('Master CSV exists:', master_path.stat().st_size, 'bytes')
                    frame = pd.read_csv(master_path, nrows=10, low_memory=False)
                    print('Sample rows:', len(frame), frame.columns.tolist()[:5])
                else:
                    print('ERROR: Master CSV not created')
            else:
                print('ERROR: No rows in fact table')

        except Exception as e:
            print('ERROR:', e)
            traceback.print_exc()
        finally:
            con.close()

if __name__ == '__main__':
    test_parquet_read()