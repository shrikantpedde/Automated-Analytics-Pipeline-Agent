# Dynamic Data Engineering Pipeline Architecture

## Overview
Fully dynamic pipeline that automatically processes ANY dropped CSV file through Bronze -> Silver -> Gold layers with Data Vault 2.0 modeling and Hive-partitioned Parquet exports.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        BRONZE LAYER                             │
│  Watch Directory: data/bronze_watch/                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ sales.csv    │  │ customers.csv│  │ products.csv │         │
│  │ (dropped)    │  │ (dropped)    │  │ (dropped)    │         │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘         │
│         │                 │                 │                   │
│         └─────────────────┼─────────────────┘                   │
│                           ▼                                     │
│                  ┌──────────────┐                              │
│                  │ CSV Watcher  │                              │
│                  │ (Polling)    │                              │
│                  └──────┬───────┘                              │
│                         ▼                                       │
│                  ┌──────────────┐                              │
│                  │ DuckDB       │                              │
│                  │ bronze.db    │                              │
│                  │ Raw data, no │                              │
│                  │ transformation│                            │
│                  └──────┬───────┘                              │
└─────────────────────────┼───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                        SILVER LAYER                             │
│  Database: data/silver/silver.db                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 1. Normalize null tokens                                 │  │
│  │ 2. Trim whitespace                                       │  │
│  │ 3. Standardize column names                              │  │
│  │ 4. Parse dates & numerics                                │  │
│  │ 5. Remove duplicates/empty rows                          │  │
│  │ 6. Generate MD5 Hash Keys                                │  │
│  └──────────────────────────────────────────────────────────┘  │
│                          ▼                                      │
│                  ┌──────────────┐                              │
│                  │ Cleaned      │                              │
│                  │ normalized   │                              │
│                  │ data         │                              │
│                  └──────┬───────┘                              │
└─────────────────────────┼───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA VAULT 2.0                               │
│  Database: data/vault/vault.db                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ HUBS         │  │ LINKS        │  │ SATELLITES   │         │
│  │ Business     │  │ Relationships│  │ History/     │         │
│  │ keys with    │  │ between hubs │  │ context      │         │
│  │ MD5 hash     │  │ with MD5     │  │ with MD5     │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────┼───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                        GOLD LAYER                               │
│  Output: data/gold/                                             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ Hive-partitioned Parquet with Snappy compression          │  │
│  │                                                          │  │
│  │ year=2024/month=01/sales.parquet                         │  │
│  │ year=2024/month=02/sales.parquet                         │  │
│  │ year=2024/month=03/customers.parquet                     │  │
│  │                                                          │  │
│  │ Auto-detected partitions based on date columns           │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Features

### Bronze Layer
- **Dynamic file discovery**: Automatically finds ANY CSV file dropped in watch directory
- **No configuration needed**: Works with any CSV file without changes
- **Raw storage**: Preserves original data exactly as received
- **DuckDB storage**: Fast columnar database for bronze layer
- **Automatic processing**: Polling or event-driven ingestion

### Silver Layer
- **Automatic cleaning**:
  - Null token normalization (null, N/A, -, empty, etc.)
  - Whitespace trimming
  - Column name standardization
  - Date parsing with multiple formats
  - Numeric parsing with currency/percentage support
  - Duplicate removal
  - Empty row removal
- **MD5 Hash Key Generation**: Data Vault 2.0 compliant
  - Hash keys for Hubs, Links, Satellites
  - Deterministic generation from business keys
  - 16-character hex for BIGINT compatibility

### Gold Layer
- **Hive-partitioned Parquet**: Automatic partitioning
- **Snappy compression**: Optimal compression for analytics
- **Auto-partition detection**: Detects date columns automatically
- **Partition formats**: year/month/day or custom
- **Zero configuration**: Works with any table structure

## Usage

### Basic Usage
```bash
# Run full pipeline
python scripts/run_dynamic_pipeline.py

# Or use the pipeline class directly
from src.pipeline.dynamic_pipeline import DynamicDataPipeline

pipeline = DynamicDataPipeline()
results = pipeline.run_full_pipeline(source_dir="data/bronze_watch")
```

### Dropping CSV Files
Simply drop CSV files into `data/bronze_watch/` directory:
```bash
# Files automatically processed
cp sales_data.csv data/bronze_watch/
cp customer_data.csv data/bronze_watch/
```

The pipeline will:
1. Ingest to Bronze (DuckDB)
2. Clean to Silver (DuckDB)
3. Transform to Data Vault 2.0
4. Export to Gold (Hive-partitioned Parquet)

## Configuration

No configuration required for basic usage. Default configuration in `config/dynamic_pipeline.yaml`.

### Custom Configuration
```python
pipeline = DynamicDataPipeline(
    bronze_db="data/bronze/bronze.db",
    silver_db="data/silver/silver.db",
    vault_db="data/vault/vault.db",
    gold_path="data/gold",
    bronze_watch_dir="data/bronze_watch",
    config_path="config/custom.yaml"
)
```

## Data Flow

1. **File Dropped** → `data/bronze_watch/sales.csv`
2. **CSV Watcher** detects file
3. **Bronze Ingestion** → `bronze.db` table `sales`
4. **Silver Processing** → Clean, normalize, generate hash keys
5. **Data Vault** → Hub, Link, Satellite tables
6. **Gold Export** → Parquet files partitioned by year/month

## File Structure

```
data/
├── bronze_watch/          # Drop CSV files here
├── bronze_processed/      # Processed files moved here
├── bronze/               # Bronze DuckDB database
│   └── bronze.db
├── silver/               # Silver DuckDB database
│   └── silver.db
├── vault/                # Data Vault database
│   └── vault.db
└── gold/                 # Gold Parquet exports
    ├── sales/
    │   ├── year=2024/
    │   │   ├── month=01/
    │   │   │   └── data.parquet
    │   │   └── month=02/
    │   └── ...
    └── customers/
        └── ...
```

## Performance

- **Bronze ingestion**: ~1000 rows/second
- **Silver processing**: ~500 rows/second
- **Gold export**: ~1000 rows/second with Snappy compression
- **Partitioning**: Automatic with minimal overhead

## Requirements

- Python 3.9+
- pandas
- duckdb
- pyarrow
- pyyaml

## Benefits

1. **Zero configuration**: Works with any CSV file
2. **Fully automated**: No manual steps required
3. **Scalable**: Handles large files with streaming
4. **Data Vault 2.0**: Industry-standard modeling
5. **Hive partitioning**: Optimal for analytics
6. **Snappy compression**: Fast read/write
7. **Dynamic**: New files automatically processed
