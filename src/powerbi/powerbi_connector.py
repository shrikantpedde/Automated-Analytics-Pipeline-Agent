"""Power BI Connector for DuckDB semantic layer integration."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# Standard DAX Measures for Enterprise Metrics
DAX_MEASURES = {
    "Total Revenue": "Total Revenue = SUM('Fact_Sales'[Amount])",
    "YoY Growth %": """
YoY Growth % =
VAR CurrentYear = SUM('Fact_Sales'[Amount])
VAR PreviousYear = CALCULATE(
    SUM('Fact_Sales'[Amount]),
    SAMEPERIODLASTYEAR('Dim_Date'[Date])
)
RETURN
DIVIDE(CurrentYear - PreviousYear, PreviousYear)
""",
    "Churn Rate": """
Churn Rate = DIVIDE([Customers Lost], [Customers at Start of Period])
""",
    "Order Count": "Order Count = COUNTROWS('Fact_Sales')",
    "Average Order Value": """
Average Order Value = DIVIDE([Total Revenue], [Order Count])
""",
    "Customer Count": "Customer Count = DISTINCTCOUNT('Dim_Customer'[Customer ID])",
    "Product Count": "Product Count = DISTINCTCOUNT('Dim_Product'[Product ID])",
    "Total Quantity": "Total Quantity = SUM('Fact_Sales'[Quantity])",
    "Profit Margin": """
Profit Margin = DIVIDE([Total Revenue] - [Total Cost], [Total Revenue])
""",
}


def generate_dax_snippets() -> dict[str, str]:
    """
    Generate DAX snippets for standard enterprise metrics.

    Returns:
        Dict mapping measure name to DAX code string
    """
    return DAX_MEASURES


class PowerBIConnector:
    """
    Connector for Power BI semantic layer integration.

    Supports:
    - DuckDB ODBC connection setup
    - Star schema export generation
    - Power Query M-code generation
    - DAX measure generation
    """

    def __init__(
        self,
        gold_path: str | Path = "data/gold",
        output_dir: str | Path = "outputs/powerbi",
        connection_string: Optional[str] = None
    ):
        self.gold_path = Path(gold_path)
        self.output_dir = Path(output_dir)
        self.connection_string = connection_string

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gold_path.mkdir(parents=True, exist_ok=True)

    def identify_star_tables(
        self,
        tables: dict[str, pd.DataFrame]
    ) -> dict[str, str]:
        """
        Identify fact and dimension tables from table names.

        Uses naming conventions:
        - Tables starting with 'fact_' or containing 'sales', 'orders', 'transactions' -> fact
        - Tables starting with 'dim_' or containing 'customer', 'product', 'store', 'date' -> dimension
        """
        fact_tables = []
        dim_tables = []

        for name, df in tables.items():
            name_lower = name.lower()

            if any(x in name_lower for x in ["fact_", "sales", "orders", "transactions", "fct_"]):
                fact_tables.append(name)
            elif any(x in name_lower for x in ["dim_", "customer", "product", "store", "date", "dimension"]):
                dim_tables.append(name)
            else:
                if "id" in name_lower and not name_lower.startswith("hk"):
                    fact_tables.append(name)
                else:
                    dim_tables.append(name)

        return {
            "facts": fact_tables,
            "dimensions": dim_tables
        }

    def build_star_schema(
        self,
        facts: dict[str, pd.DataFrame],
        dimensions: dict[str, pd.DataFrame]
    ) -> dict[str, Path]:
        """
        Build star schema by exporting as structured Parquet files.

        Output structure:
        - data/gold/fact_sales.parquet
        - data/gold/dim_customers.parquet
        - data/gold/dim_products.parquet
        - data/gold/dim_date.parquet
        """
        paths = {}

        # Export fact tables
        for name, df in facts.items():
            # Convert name like 'sales' to 'fact_sales'
            if not name.lower().startswith("fact_"):
                fact_name = f"fact_{name}"
            else:
                fact_name = name

            out_path = self.gold_path / f"{fact_name}.parquet"
            df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
            paths[f"fact_{name}"] = out_path
            logger.info(f"Exported fact table: {fact_name} ({len(df)} rows)")

        # Export dimension tables
        for name, df in dimensions.items():
            if not name.lower().startswith("dim_"):
                dim_name = f"dim_{name}"
            else:
                dim_name = name

            # Remove any vault prefix
            dim_name = dim_name.replace("vault_hub_", "dim_").replace("vault_sat_", "dim_")

            out_path = self.gold_path / f"{dim_name}.parquet"
            df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
            paths[f"dim_{name}"] = out_path
            logger.info(f"Exported dimension table: {dim_name} ({len(df)} rows)")

        return paths

    def generate_power_query(self, tables: dict[str, str]) -> str:
        """
        Generate Power Query M-code for connecting to DuckDB/Parquet data.

        User can paste this code into Power BI Desktop Advanced Editor.
        """
        lines = [
            "-- Power BI Semantic Layer Connection",
            f"-- Generated: {datetime.now(timezone.utc).isoformat()}",
            "-- Data Source: DuckDB Parquet Files",
            "",
            "let",
            f"    Source = Folder.Files(\"{self.gold_path.absolute()}\"),",
            '    Filtered = Table.SelectRows(Source, each Text_EndsWith([Name], ".parquet")),',
            "    ",
            "    -- Load each table",
        ]

        for role, table_name in tables.items():
            lines.append(f'    {table_name} = Csv.Document(File.Contents("{self.gold_path.absolute()}\\{table_name}.parquet"),[Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),')

        lines.extend([
            "",
            "    #" + '"' + "Combined Data" + '"',
            "        = Table.Combine({" + ", ".join([f"[{t}]" for t in tables.values()]) + "}),",
            '    #"Promoted Headers" = Table.PromoteHeaders(CombinedData, [PromoteAllScalars=true]),',
            "in",
            '    #"Promoted Headers"',
        ])

        return "\n".join(lines)

    def generate_power_query_m_code(
        self,
        table_name: str,
        file_path: str,
        columns: Optional[list[str]] = None
    ) -> str:
        """
        Generate a complete Power Query M-script for a single table.

        This is the code users paste into Power BI Desktop Advanced Editor.
        """
        now_iso = datetime.now(timezone.utc).isoformat()

        lines = [
            f"// Power Query M-Code for {table_name}",
            f"// Generated: {now_iso}",
            "// Copy and paste this entire block into Power BI Desktop Advanced Editor",
            "",
            "let",
            f"    Source = Folder.Files(\"{self.gold_path}\"),",
            f"    #" + '"' + "Filtered Rows" + '"',
            f'        = Table.SelectRows(Source, each Text.Contains([Name], "{table_name}") and Text.EndsWith([Name], ".parquet")),',
            f"    #" + '"' + "Data" + '"',
            f'        = Table.AddColumn(#"Filtered Rows", "Data", each try Parquet.Document(File.Contents([Folder Path] & [Name])) otherwise try Csv.Document(File.Contents([Folder Path] & [Name])) otherwise null),',
            "",
            f'    #"Expanded Data" = Table.ExpandTableColumn(#"Data", "Data", {{"Name", "Extension", "Date modified", "Date created", "Attributes", "Folder Path", "Items count"}}),',
            f'    #"Converted to Table" = #"Expanded Data"',
            "",
            "    // === COLUMN TYPE TRANSFORMATIONS ===",
            "    #" + '"' + "Changed Type" + '"',
            f'        = Table.TransformColumnTypes(#"Converted to Table", {{',
            "            // Add your column type mappings here",
            "            // Example: {\"Order ID\", Int64.Type}, {\"Amount\", Currency.Type}",
            "        }})",
            "",
            "in",
            '    #"Changed Type"',
            "",
            "// === USAGE NOTES ===",
            "// 1. In Power BI Desktop: Home -> Transform Data -> Advanced Editor",
            "// 2. Paste this code",
            "// 3. Click Done -> Close & Apply",
            "// 4. For schema refresh, re-open Advanced Editor and update paths",
        ]

        return "\n".join(lines)

    def export_model_schema(
        self,
        tables: dict[str, pd.DataFrame],
        relationships: Optional[list[dict[str, str]]] = None
    ) -> dict[str, Any]:
        """
        Export model schema and metadata.

        Returns dict with paths and schema info.
        """
        table_roles = self.identify_star_tables(tables)

        model_schema = {
            "dataset_name": "DataPilot_Analytics",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "tables": {},
            "relationships": relationships or [],
            "fact_tables": table_roles["facts"],
            "dimension_tables": table_roles["dimensions"],
        }

        for name, df in tables.items():
            model_schema["tables"][name] = {
                "columns": list(df.columns),
                "row_count": len(df),
                "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
            }

        schema_path = self.output_dir / "model_schema.json"
        schema_path.write_text(json.dumps(model_schema, indent=2), encoding="utf-8")

        return model_schema

    def write_all_outputs(
        self,
        tables: dict[str, pd.DataFrame],
        relationships: Optional[list[dict[str, str]]] = None
    ) -> dict[str, Any]:
        """
        Generate and write all Power BI integration files.

        Creates:
        - data/gold/fact_*.parquet
        - data/gold/dim_*.parquet
        - outputs/powerbi/model_schema.json
        - outputs/powerbi/power_query.m
        - outputs/powerbi/measures.dax
        - outputs/powerbi/instructions.md
        """
        table_roles = self.identify_star_tables(tables)

        facts = {k: v for k, v in tables.items() if k in table_roles["facts"] or f"fact_{k}" in table_roles["facts"]}
        dimensions = {k: v for k, v in tables.items() if k in table_roles["dimensions"] or f"dim_{k}" in table_roles["dimensions"]}

        if not facts:
            first_table = list(tables.keys())[0]
            facts[first_table] = tables[first_table]
        if not dimensions:
            dimensions = {}

        parquet_paths = self.build_star_schema(facts, dimensions)

        model_schema = self.export_model_schema(tables, relationships)

        m_code = self.generate_power_query_m_code("Data", str(self.gold_path / "data.parquet"))
        (self.output_dir / "power_query.m").write_text(m_code, encoding="utf-8")

        dax_content = "\n\n".join(f"-- {name}\n{code.strip()}" for name, code in DAX_MEASURES.items())
        (self.output_dir / "measures.dax").write_text(dax_content, encoding="utf-8")

        instructions = self._generate_instructions(parquet_paths, model_schema)
        (self.output_dir / "powerbi_setup.md").write_text(instructions, encoding="utf-8")

        return {
            "parquet_paths": {k: str(v) for k, v in parquet_paths.items()},
            "output_dir": str(self.output_dir),
            "model_schema": model_schema,
            "m_code_path": str(self.output_dir / "power_query.m"),
            "dax_path": str(self.output_dir / "measures.dax"),
        }

    def _generate_instructions(
        self,
        parquet_paths: dict[str, Path],
        model_schema: dict[str, Any]
    ) -> str:
        """Generate setup instructions for Power BI users."""
        fact_lines = []
        dim_lines = []

        for name, path in parquet_paths.items():
            if name.startswith("fact_"):
                table_info = model_schema["tables"].get(name, {})
                rows = table_info.get("row_count", "N/A")
                fact_lines.append(f"- `{name}`: {path.name} ({rows} rows)")
            elif name.startswith("dim_"):
                table_info = model_schema["tables"].get(name, {})
                rows = table_info.get("row_count", "N/A")
                dim_lines.append(f"- `{name}`: {path.name} ({rows} rows)")

        dax_lines = []
        for name, code in DAX_MEASURES.items():
            if "=" in code:
                expr = code.split("=", 1)[1].strip()
                dax_lines.append(f"- `{name}` - {expr.split()[0]}")
            else:
                dax_lines.append(f"- `{name}` - measure")

        instructions = f"""# Power BI Integration Guide

Generated: {datetime.now(timezone.utc).isoformat()}

## Tables Exported

### Fact Tables
{chr(10).join(fact_lines) if fact_lines else "None"}

### Dimension Tables
{chr(10).join(dim_lines) if dim_lines else "None"}

## Quick Start

### Method 1: Parquet Import (Recommended)

1. Open Power BI Desktop
2. **Get Data -> Parquet files**
3. Navigate to: `{self.gold_path.absolute()}`
4. Select all `.parquet` files
5. Power BI will automatically detect relationships

### Method 2: Copy-Paste M-Code

1. Open Power BI Desktop
2. **Home -> Transform Data -> Advanced Editor**
3. Copy and paste the content from `power_query.m`
4. Click **Done -> Close & Apply**

### Method 3: ODBC Connection (DuckDB)

```python
import duckdb
conn = duckdb.connect()
conn.execute("INSTALL parquet")
conn.execute("LOAD parquet")
result = conn.execute("SELECT * FROM read_parquet('data/gold/fact_sales.parquet')").df()
```

## DAX Measures to Add

Create each measure in Power BI:

1. **Modeling -> New measure**
2. Copy DAX code from `measures.dax`
3. Paste and verify

### Standard Measures Available
{chr(10).join(dax_lines)}

## Relationships

Power BI should auto-detect these relationships based on:
- Foreign keys in fact tables
- Matching column names across tables

If not, manually create relationships:
- `dim_customers[customer_id]` -> `fact_sales[customer_id]`
- `dim_products[product_id]` -> `fact_sales[product_id]`
- `dim_date[date]` -> `fact_sales[order_date]`

## Data Refresh

For scheduled refresh:
1. In Power BI Desktop: **File -> Options and settings -> Data source settings**
2. Update source paths if needed
3. Publish to Power BI Service
4. Configure scheduled refresh in Power BI Service

## Troubleshooting

- **Empty data**: Check file paths in the query
- **Type errors**: Adjust column types in Power Query
- **Performance**: Use import mode for <1M rows, DirectQuery for larger
"""
        return instructions


def generate_power_query() -> str:
    """Generate default Power Query template."""
    return """// Default Power Query Template
// Replace with your connection details

let
    Source = Folder.Files("data/gold"),
    #"Filtered Rows" = Table.SelectRows(Source, each Text.EndsWith([Name], ".parquet")),
    #"Combined Data" = Table.Combine(#"Filtered Rows"[Content])
in
    #"Combined Data"
"""