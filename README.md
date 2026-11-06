# DataPilot AI Data Engineering Pipeline

Production-grade, modular data pipeline with deterministic cleaning, automated quality gates, and partitioned Parquet storage.

## Pipeline Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Sources    │────▶│  Ingestion   │────▶│  Cleaning   │────▶│  Quality     │
│  (20+ fmt)  │     │  (multi-fmt) │     │  (deterministic) │  (assertions)  │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                                                              │
                                                              ▼
┌─────────────┐     ┌──────────────┐     ┌──────────────┐  ┌──────────────┐
│  Config     │────▶│  Transformation │────▶│   Storage    │────▶│  Outputs     │
│  (YAML)     │     │  (audit trail)   │     │  (Parquet)   │  │  (Hive-part) │
└─────────────┘     └──────────────┘     └──────────────┘  └──────────────┘
```

## Entity-Relationship Diagram (Star Schema)

```mermaid
erDiagram
    FACT_SALES {
        BIGINT order_id PK
        TIMESTAMP order_date
        BIGINT customer_id FK
        BIGINT product_id FK
        BIGINT store_id FK
        DOUBLE amount
        INT quantity
        DOUBLE discount
    }

    DIM_CUSTOMER {
        BIGINT customer_id PK
        VARCHAR name
        VARCHAR email
        VARCHAR segment
        VARCHAR region
    }

    DIM_PRODUCT {
        BIGINT product_id PK
        VARCHAR name
        VARCHAR category
        VARCHAR brand
    }

    DIM_STORE {
        BIGINT store_id PK
        VARCHAR name
        VARCHAR region
        VARCHAR city
        VARCHAR country
    }

    DIM_DATE {
        BIGINT date_id PK
        DATE date
        VARCHAR day_of_week
        VARCHAR month
        VARCHAR quarter
        VARCHAR year
        VARCHAR fiscal_period
    }

    FACT_SALES }|..|{ DIM_CUSTOMER : "belongs to"
    FACT_SALES }|..|{ DIM_PRODUCT : "sold at"
    FACT_SALES }|..|{ DIM_STORE : "at"
    FACT_SALES }|..|{ DIM_DATE : "on"
```

## Data Warehouse Schema

### Fact Tables
- **fact_sales**: Granular transaction records with grain = one order line item
  - Primary Key: `order_id`
  - Foreign Keys: `customer_id`, `product_id`, `store_id`, `date_id`
  - Metrics: `amount`, `quantity`, `discount`

### Dimension Tables
- **dim_customer**: Customer master data
- **dim_product**: Product master data
- **dim_store**: Store/location master data
- **dim_date**: Date dimension with time hierarchies

### Partitioning Strategy
Parquet files are Hive-partitioned by:
- Date columns (year/month/day)
- Region or other high-cardinality keys
- Automatically detected from data profiles

## Module Structure

```
src/
├── etl/
│   ├── ingestion.py    # Multi-format file discovery and loading
│   ├── transformation.py # Deterministic cleaning with audit trail
│   └── load.py         # Partitioned Parquet writer, DDL generator
├── quality/
│   ├── assertions.py   # Null rate, PK uniqueness, FK integrity
│   ├── validation.py   # Schema drift detection
│   └── quarantine.py     # Failed record isolation
sql/
├── ddl.py              # PostgreSQL/Snowflake DDL generation
├── dml.py              # Transformation SQL builder
└── schema.py           # Schema specification classes
config/
├── pipeline.yaml       # Pipeline configuration
└── environments.yaml   # Environment overrides
```

## Setup

```bash
# Clone and install
git clone <repo>
python -m venv .venv
.venv\Scripts\activate  # Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## CLI Usage

### Run full pipeline
```bash
python main.py run --input-dir data --output-dir outputs --config config/pipeline.yaml
```

### Subcommands
```bash
# Ingest only
python main.py ingest --input-dir data --output-dir outputs

# Transform existing Parquet
python main.py transform --input-parquet data.parquet --output-dir outputs

# Run quality checks
python main.py quality --input-parquet data.parquet --config config/pipeline.yaml

# Legacy single-file mode
python main.py data.csv
```

### Quality Gates
Exit code 2 if any gate fails:
- Null rate > threshold (default: 50%)
- PK uniqueness violations
- FK referential integrity failures
- Retention < threshold (default: 80%)

## Configuration

`config/pipeline.yaml`:
```yaml
pipeline:
  ingestion:
    large_file_threshold_mb: 64
  quality:
    null_rate_threshold: 0.5
    retention_threshold: 0.8
  storage:
    parquet_compression: snappy
quality:
  primary_keys: {table_name: pk_column}
  foreign_keys: [{table, column, ref_table, ref_column}]
```

## Docker

```bash
docker build -t datapilot-pipeline .
docker run --rm -v ./data:/app/data -v ./outputs:/app/outputs datapilot-pipeline run --input-dir /app/data --output-dir /app/outputs
```

## Testing

```bash
python -m pytest tests/ -v
```

## Quality Assertions

| Check | Description | Default Threshold |
|-------|-------------|-------------------|
| Null Rate | Null cells / total cells | 50% |
| PK Uniqueness | Duplicate PK values | 0 |
| FK Integrity | Orphan FK references | 0 |
| Retention Gate | Rows after vs before | 80% |

## Interfaces

### ingestion.py
```python
def ingest_files(input_dir: Path | str, config: dict | None = None) -> dict[str, pd.DataFrame]
```

### transformation.py
```python
def transform_dataframe(df: pd.DataFrame, table_name: str, config: dict | None = None) -> tuple[pd.DataFrame, dict]
```

### assertions.py
```python
def run_quality_checks(df: pd.DataFrame, table_name: str, config: dict | None = None) -> dict[str, Any]
```

### load.py
```python
def write_parquet(df: pd.DataFrame, path: str | Path, partition_by: list[str] | None = None) -> str

def generate_ddl(tables: dict[str, pd.DataFrame], relationships: list, primary_keys: dict | None = None) -> str
```

---