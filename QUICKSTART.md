# Quick Start - Dynamic Data Pipeline

## 1. Setup

```bash
cd ai_data_analytics_agent

# Install dependencies
pip install -r requirements.txt
```

## 2. Create Directories

```bash
mkdir -p data/bronze_watch data/bronze data/silver data/vault data/gold
```

## 3. Drop CSV Files

Place any CSV files in the watch directory:
```bash
cp /path/to/your/data/*.csv data/bronze_watch/
```

## 4. Run Pipeline

### Option A: Python Script
```bash
python scripts/run_dynamic_pipeline.py
```

### Option B: Direct Import
```python
from src.pipeline.dynamic_pipeline import run_pipeline

results = run_pipeline(source_dir="data/bronze_watch")
print(f"Processed {results['status']}")
```

### Option C: Pipeline Class
```python
from src.pipeline.dynamic_pipeline import DynamicDataPipeline

pipeline = DynamicDataPipeline(
    bronze_db="data/bronze/bronze.db",
    silver_db="data/silver/silver.db",
    vault_db="data/vault/vault.db",
    gold_path="data/gold",
    bronze_watch_dir="data/bronze_watch",
)

results = pipeline.run_full_pipeline()
```

## 5. Check Results

### Bronze Layer
```python
import duckdb
conn = duckdb.connect("data/bronze/bronze.db")
tables = conn.execute("SELECT * FROM information_schema.tables WHERE table_schema='bronze'").fetchall()
print(tables)
```

### Silver Layer
```python
conn = duckdb.connect("data/silver/silver.db")
df = conn.execute("SELECT * FROM silver.sales LIMIT 10").df()
print(df)
```

### Gold Layer
```bash
ls -la data/gold/
# Check partitioned Parquet files
```

## 6. Automatic Processing

Drop new CSV files anytime - they will be automatically processed:

```bash
# New file
cp new_data.csv data/bronze_watch/

# Run pipeline again
python scripts/run_dynamic_pipeline.py
```

## Example Workflow

```bash
# 1. Drop files
$ cp sales.csv customers.csv products.csv data/bronze_watch/

# 2. Run pipeline
$ python scripts/run_dynamic_pipeline.py
============================================================
DYNAMIC DATA ENGINEERING PIPELINE
Bronze -> Silver -> Gold with Data Vault 2.0
============================================================

📥 BRONZE LAYER
Watch directory: data/bronze_watch
Database: data/bronze/bronze.db

Found 3 CSV files to ingest:
  - sales.csv
  - customers.csv
  - products.csv

🚀 Running pipeline...
============================================================
BRONZE LAYER: Ingesting CSV files
============================================================
Bronze ingested: sales (10000 rows) from sales.csv
Bronze ingested: customers (5000 rows) from customers.csv
Bronze ingested: products (1000 rows) from products.csv

============================================================
SILVER LAYER: Cleaning and normalizing
============================================================
Silver processed: sales (10000 -> 9500 rows)
Silver processed: customers (5000 -> 4800 rows)
Silver processed: products (1000 -> 1000 rows)

============================================================
DATA VAULT: Transforming to hubs/links/satellites
============================================================

============================================================
GOLD LAYER: Exporting Hive-partitioned Parquet
============================================================
Gold export: sales -> data/gold/sales (9500 rows, 12 files)
Gold export: customers -> data/gold/customers (4800 rows, 6 files)

============================================================
PIPELINE SUMMARY
============================================================
Status: success
Duration: 15.23 seconds
Bronze: 3 files ingested
Silver: 3 tables processed
Gold: 3 tables exported
      15300 rows written
      18 Parquet files

✅ Pipeline complete!
```

## Configuration

Edit `config/dynamic_pipeline.yaml` to customize:
- File watching interval
- Cleaning rules
- Partition strategies
- Compression settings

## Features

✅ **Automatic CSV ingestion** from watch directory  
✅ **Dynamic schema detection** - works with any CSV  
✅ **Data cleaning** with null normalization, whitespace trimming, date parsing  
✅ **MD5 hash keys** for Data Vault 2.0  
✅ **Hive-partitioned Parquet** with Snappy compression  
✅ **Zero configuration** for basic usage  
✅ **Fully automated** - drop files and run

## Troubleshooting

### No CSV files found
```bash
ls data/bronze_watch/
# Ensure CSV files exist in watch directory
```

### Database errors
```bash
rm data/bronze/bronze.db data/silver/silver.db
# Restart pipeline to recreate databases
```

### Memory issues
For large files, adjust config:
```yaml
bronze:
  file_size_threshold_mb: 128
```

## Next Steps

- View DATA_ARCHITECTURE.md for detailed design
- Check config/dynamic_pipeline.yaml for customization
- Explore src/ for module details
