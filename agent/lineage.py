from __future__ import annotations
from pathlib import Path

def generate_lineage_map(dataset_name: str, run_dir: Path) -> str:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mermaid = f"""# Data Lineage Map

```mermaid
graph TD
    classDef raw fill:#f9f,stroke:#333,stroke-width:2px;
    classDef staging fill:#bbf,stroke:#333,stroke-width:2px;
    classDef cleaned fill:#dfd,stroke:#333,stroke-width:2px;
    classDef mart fill:#fdd,stroke:#333,stroke-width:2px;

    subgraph Raw_Sources [Raw Sources]
        A["Raw Input File ({dataset_name})"]:::raw
    end

    subgraph Staging_Layer [Staging Layer]
        B["DuckDB / Pandas Ingestion"]:::staging
        C["Header & Encoding Normalization"]:::staging
    end

    subgraph Cleaned_Layer [Cleaned Layer]
        D["Text Trimming & Null Token Conversion"]:::cleaned
        E["Date & Numeric Standardization"]:::cleaned
        F["Exact Duplicate Removal"]:::cleaned
        G["Cleaned Parquet Export"]:::cleaned
    end

    subgraph Analytical_Data_Marts [Analytical Data Marts]
        H["Star Schema (Fact & Dimension Tables)"]:::mart
        I["Power BI Kit & DAX Measures"]:::mart
        J["Executive Reports & Dashboards"]:::mart
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    H --> J
```
"""
    output_path = out_dir / "data_lineage.md"
    output_path.write_text(mermaid, encoding="utf-8")
    return str(output_path)
