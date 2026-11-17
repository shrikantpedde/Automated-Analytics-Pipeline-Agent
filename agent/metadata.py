from __future__ import annotations
import csv
from pathlib import Path
from typing import Any
import pandas as pd
from .semantic_profile import profile_dataset


def generate_data_dictionary(
    df: pd.DataFrame,
    table_name: str,
    run_dir: Path,
    *,
    semantic_profile: dict[str, Any] | None = None,
    metric_definition: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
) -> dict[str, str]:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    columns_meta = []
    total_rows = len(df)
    semantic_profile = semantic_profile or profile_dataset(df, source_name=table_name).to_dict()
    semantic_columns = {item.get("name"): item for item in semantic_profile.get("columns", [])}
    entity_ids = set(semantic_profile.get("entity_ids", []))
    metric_name = semantic_profile.get("primary_metric")
    metric_definition = metric_definition or {}
    metric_verification = metric_verification or {}

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        null_pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0
        unique_count = int(s.nunique(dropna=True))
        dtype = str(s.dtype)

        profiled = semantic_columns.get(col, {})
        # A primary key must be both profiled as an identifier and unique/non-null.
        is_pk = col in entity_ids and unique_count == total_rows and null_count == 0 and total_rows > 0
        is_fk = col in entity_ids and not is_pk
        role = str(profiled.get("role", "unknown"))
        description = f"Semantic profile: {role}; confidence {float(profiled.get('confidence', 0) or 0):.0%}."
        if profiled.get("unit"):
            description += f" Inferred unit: {profiled['unit']}."
        if col == metric_name:
            if metric_verification.get("reportable") is False:
                description += " Selected primary metric is blocked by verification."
            else:
                description += " Verified primary metric candidate."
            exact = metric_definition.get("exact_expression")
            if exact and metric_definition.get("metric_name") == col:
                description += f" Derived formula: {exact}."
        if col == semantic_profile.get("primary_event_timestamp"):
            description += " Primary event timestamp selected for temporal analysis."

        columns_meta.append({
            "table_name": table_name,
            "column_name": col,
            "data_type": dtype,
            "null_count": null_count,
            "null_percent": round(null_pct, 2),
            "unique_count": unique_count,
            "is_primary_key": is_pk,
            "is_foreign_key": is_fk,
            "semantic_role": role,
            "unit": profiled.get("unit"),
            "description": description,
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
        "semantic_profile": semantic_profile,
        "metric_definition": metric_definition,
        "metric_verification": metric_verification,
        "columns": columns_meta,
    }
    json_path.write_text(json.dumps(schema_doc, indent=2), encoding="utf-8")

    return {"csv": str(csv_path), "markdown": str(md_path), "json": str(json_path)}
