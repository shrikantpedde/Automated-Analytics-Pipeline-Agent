from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd

SENSITIVE = ("name", "email", "phone", "address", "ssn", "passport", "token", "password", "birth", "dob")

def export_powerbi_kit(frame: pd.DataFrame, outdir: str | Path, cleaned_csv: str | Path, dataset_name: str) -> dict[str, str]:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    numeric = [str(c) for c in frame.select_dtypes(include="number").columns if not any(w in str(c).lower() for w in SENSITIVE)][:8]
    dates = [str(c) for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    categories = [str(c) for c in frame.select_dtypes(include=["object", "string", "category"]).columns if not any(w in str(c).lower() for w in SENSITIVE)][:8]
    measure_blocks: list[str] = []

    def add_measure(name: str, logic: str, formula: str, breakdown: list[str]) -> None:
        measure_blocks.append("\n".join([
            f"// Measure Name: {name}",
            f"// Business Logic: {logic}",
            "// Formula / DAX Code:",
            formula,
            "// Filter Context & Logic Breakdown:",
            *[f"// Step {index}: {step}" for index, step in enumerate(breakdown, start=1)],
        ]))

    add_measure(
        "Record Count",
        "Counts rows in the imported Data table in the current filter context.",
        "Record Count = COUNTROWS('Data')",
        ["COUNTROWS is evaluated after report filters and model relationships."],
    )
    for col in numeric:
        dax_name = col.replace("'", "''").replace("]", "]]")
        label = col.replace("_", " ").title()
        add_measure(
            f"Total {label}",
            f"Sums the {col} values in the Data table under the current filter context.",
            f"Total {label} = SUM('Data'[{dax_name}])",
            [f"SUM adds nonblank {col} values.", "Slicers and report filters define the included rows."],
        )
        add_measure(
            f"Average {label}",
            f"Calculates the arithmetic mean of nonblank {col} values in the Data table.",
            f"Average {label} = AVERAGE('Data'[{dax_name}])",
            [f"AVERAGE ignores blank {col} cells.", "Slicers and report filters define the included rows."],
        )
    (out / "measures.dax").write_text("\n\n".join(measure_blocks) + "\n", encoding="utf-8")
    schema = {"dataset_name": dataset_name, "fact_table": "Data", "table_roles": {"Data": "fact"},
              "cleaned_csv": str(Path(cleaned_csv).name), "refresh_parameters": {"FolderPath": "directory containing the cleaned CSV", "FileName": Path(cleaned_csv).name},
              "date_columns": dates, "numeric_columns": numeric, "category_columns": categories,
              "generated_at": None, "pbix_generated": False}
    (out / "model_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    power_query = [
        "// Create Text parameters named FolderPath and FileName before using this query.",
        "// FolderPath should end with a slash or backslash; no machine-specific path is stored.",
        "let",
        '    Source = Csv.Document(File.Contents(FolderPath & FileName), [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
        '    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true])',
        "in",
        "    Headers",
    ]
    (out / "power_query_parameters.m").write_text("\n".join(power_query) + "\n", encoding="utf-8")
    lines = [f"# Power BI setup: {dataset_name}", "", "## Import the refreshable data", "",
             f"1. In Power BI Desktop, choose **Get data → Text/CSV** and select `{Path(cleaned_csv).name}`.",
             "2. Name the imported table `Data` (the single-file model is a fact table).",
             "3. For refreshes on another machine, create Text parameters `FolderPath` and `FileName`, then use `power_query_parameters.m` in Advanced Editor.",
             "4. Load `measures.dax` by creating each measure from **Modeling → New measure**.",
             "5. Use the table columns for slicers; Power BI visuals cross-filter by default.", "",
             "## Suggested visuals", "", "- KPI card: `Record Count` and totals/averages below."]
    if dates:
        lines.append(f"- Date slicer and line chart using `{dates[0]}`.")
    for col in categories[:3]:
        lines.append(f"- Bar chart and slicer using `{col}`.")
    lines += ["", "## Artifact status", "", "This folder contains Power BI-ready data instructions and DAX. It does not contain a `.pbix` or `.pbip` file.",
              "No Power BI Desktop installation was detected by the build environment, so a genuine Desktop-authored file could not be created or opened for validation."]
    (out / "powerbi_setup.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"measures": str(out / "measures.dax"), "schema": str(out / "model_schema.json"), "instructions": str(out / "powerbi_setup.md"), "power_query": str(out / "power_query_parameters.m")}
