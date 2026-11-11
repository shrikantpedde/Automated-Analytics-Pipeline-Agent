from __future__ import annotations
import csv
from pathlib import Path
from typing import Any
import pandas as pd

def generate_data_dictionary(df: pd.DataFrame, table_name: str, run_dir: Path) -> dict[str, str]:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    columns_meta = []
    total_rows = len(df)

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        null_pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0
        unique_count = int(s.nunique(dropna=True))
        dtype = str(s.dtype)

        # Check primary key designation (heuristic: unique and non-null)
        is_pk = (unique_count == total_rows and null_count == 0 and total_rows > 0) or ("id" in col.lower() and null_count == 0)

        columns_meta.append({
            "table_name": table_name,
            "column_name": col,
            "data_type": dtype,
            "null_count": null_count,
            "null_percent": round(null_pct, 2),
            "unique_count": unique_count,
            "is_primary_key": is_pk,
            "is_foreign_key": col.endswith("_id") and not is_pk,
            "description": f"Automated profile for {col} ({dtype})"
        })

    # Export CSV
    csv_path = out_dir / "data_dictionary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns_meta[0].keys()) if columns_meta else [])
        writer.writeheader()
        writer.writerows(columns_meta)

    # Export Markdown
    md_path = out_dir / "data_dictionary.md"
    md_lines = [
        f"# Comprehensive Data Dictionary",
        f"",
        f"**Table Name:** `{table_name}`",
        f"**Total Rows:** {total_rows:,}",
        f"",
        "| Column Name | Data Type | Null Count | Null % | Unique Count | Primary Key | Foreign Key | Description |",
        "|---|---|---:|---:|---:|:---:|:---:|---|",
    ]
    for m in columns_meta:
        md_lines.append(
            f"| {m['column_name']} | {m['data_type']} | {m['null_count']:,} | {m['null_percent']}% | "
            f"{m['unique_count']:,} | {'Yes' if m['is_primary_key'] else 'No'} | "
            f"{'Yes' if m['is_foreign_key'] else 'No'} | {m['description']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Export schema_info.json for engineering handoff (LAW 4)
    import json
    json_path = out_dir / "schema_info.json"
    schema_doc = {
        "table_name": table_name,
        "total_rows": total_rows,
        "column_count": len(columns_meta),
        "columns": columns_meta,
    }
    json_path.write_text(json.dumps(schema_doc, indent=2), encoding="utf-8")

    return {"csv": str(csv_path), "markdown": str(md_path), "json": str(json_path)}
