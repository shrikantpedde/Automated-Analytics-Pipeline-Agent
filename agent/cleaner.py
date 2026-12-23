from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re
import pandas as pd

from .date_parsing import parse_dates
from .ingest import DataAsset, _quoted

NULL_WORDS = {"", "n/a", "na", "null", "none", "nan", "-", "?"}
_ID_WORDS = {"id", "uuid", "zip", "postal_code", "phone", "account_number", "invoice_number"}

# Currency symbols and common thousand/decimal separators
# Using ASCII-safe pattern to avoid pyarrow regex issues
_CURRENCY_SYMBOLS = r"[$€£¥₹\s]"


def _is_id(column: str) -> bool:
    parts = set(column.lower().split("_"))
    return bool(parts & _ID_WORDS) or column.lower().endswith("_id")


def _parse_currency_text(series: pd.Series) -> pd.Series:
    """Parse currency/percentage strings to float.

    Handles:
    - Currency symbols: $1,234.56, € 1.234,56, £1,234.56, ₹1,23,456.78
    - European format (dot=thousands, comma=decimal): 1.234,56
    - US/standard format (comma=thousands, dot=decimal): 1,234.56
    - Plain numbers with commas: 1,234
    - Percentages: 15%, 3.5% (converted to 0.15, 0.035)
    - Accounting negative format: (1,234.56) -> -1234.56
    - Trailing/leading whitespace
    """
    # Work with string representation, strip whitespace first
    s = series.astype("string").str.strip()

    # Detect percentage BEFORE removing % sign
    pct_mask = s.str.endswith("%", na=False)

    # Detect accounting negative format: (1,234.56) or (1.234,56)
    paren_mask = s.str.match(r"^\(.*\)$", na=False)

    # Remove currency symbols and spaces
    cleaned = s.str.replace(_CURRENCY_SYMBOLS, "", regex=True)

    # Remove percentage sign for numeric parsing
    cleaned = cleaned.str.replace("%", "", regex=False)

    # Handle accounting parentheses: (1,234.56) -> -1,234.56
    # Do this before comma/dot processing
    cleaned = cleaned.where(
        ~paren_mask,
        "-" + cleaned.str.slice(1, -1)  # Remove parentheses and prepend minus
    )

    # Heuristic for European vs US format:
    # - If both comma and dot present, and comma is to the right of dot -> European (1.234,56)
    # - If only comma present and no dot, or comma left of dot -> US thousands separator (1,234.56 or 1,234)
    has_comma = cleaned.str.contains(",", regex=False)
    has_dot = cleaned.str.contains(".", regex=False)

    # European: both present, last comma after last dot
    european = has_comma & has_dot & (cleaned.str.rfind(",") > cleaned.str.rfind("."))

    # Convert European: remove dots (thousands), replace comma with dot (decimal)
    cleaned = cleaned.where(
        ~european,
        cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    )

    # Convert US/standard: remove commas (thousands)
    cleaned = cleaned.where(
        ~(has_comma & ~european),
        cleaned.str.replace(",", "", regex=False)
    )

    # Parse to numeric
    numeric = pd.to_numeric(cleaned, errors="coerce")

    # Apply percentage conversion: 15% -> 0.15
    numeric = numeric.where(~pct_mask, numeric / 100.0)

    return numeric

def winsorize_series(series: pd.Series, iqr_multiplier: float = 5.0) -> tuple[pd.Series, dict[str, Any]]:
    """Flag and capping for extreme outliers based on IQR."""
    if not pd.api.types.is_numeric_dtype(series) or series.isna().all():
        return series, {"flagged": 0}

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - iqr_multiplier * iqr
    upper_bound = q3 + iqr_multiplier * iqr

    outliers = (series < lower_bound) | (series > upper_bound)
    flagged_count = int(outliers.sum())

    # We only flag, don't silently delete or cap unless requested.
    # But for analysis stability, some modules might use a capped version.
    return series, {
        "flagged": flagged_count,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "iqr": iqr
    }

def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Conservative, deterministic cleaning; never evaluates model-generated code."""
    clean = frame.copy(deep=True)
    actions: list[dict[str, Any]] = []
    outlier_summary: list[dict[str, Any]] = []

    for col in clean.columns:
        series = clean[col]
        if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype):
            before = series.astype("string")
            trimmed = before.str.strip().str.replace(r"\s+", " ", regex=True)
            null_mask = trimmed.str.lower().isin(NULL_WORDS)
            trimmed = trimmed.mask(null_mask)
            changed = int((before.fillna("<NA>") != trimmed.fillna("<NA>")).sum())
            if changed:
                examples = before[before.fillna("<NA>") != trimmed.fillna("<NA>")].head(3).tolist()
                clean[col] = trimmed
                actions.append({"operation": "normalize_text", "column": col, "affected_cells": changed,
                                "reason": "Trim whitespace and normalize common missing-value tokens.", "examples": [str(x) for x in examples]})
            if not _is_id(col):
                values = clean[col]
                nonnull = values.notna().sum()
                if nonnull:
                    # Try enhanced currency/percentage parsing first
                    numeric = _parse_currency_text(values)
                    ratio = float(numeric.notna().sum() / nonnull)
                    if ratio >= 0.95:
                        lost = int((values.notna() & numeric.isna()).sum())
                        clean[col] = numeric
                        actions.append({"operation": "convert_numeric", "column": col, "affected_cells": int(nonnull),
                                        "reason": f"At least 95% of nonmissing sample values parsed as numeric ({ratio:.1%}).",
                                        "new_missing_cells": lost})

                        # Run outlier detection on converted numeric
                        _, o_stats = winsorize_series(clean[col])
                        if o_stats["flagged"] > 0:
                            outlier_summary.append({"column": col, **o_stats})
                        continue
                    date_values = parse_dates(values, utc=True)
                    date_ratio = float(date_values.notna().sum() / nonnull)
                    date_name = any(word in col.lower() for word in ("date", "time", "created", "updated"))
                    if date_name and date_ratio >= 0.8:
                        lost = int((values.notna() & date_values.isna()).sum())
                        clean[col] = date_values
                        actions.append({"operation": "convert_datetime", "column": col, "affected_cells": int(nonnull),
                                        "reason": f"Date-like column; {date_ratio:.1%} parsed successfully.", "new_missing_cells": lost})
        elif pd.api.types.is_numeric_dtype(series) and not _is_id(col):
             # Outlier detection for native numeric columns
             _, o_stats = winsorize_series(clean[col])
             if o_stats["flagged"] > 0:
                 outlier_summary.append({"column": col, **o_stats})

    if outlier_summary:
        actions.append({"operation": "detect_outliers", "summary": outlier_summary, "reason": "Flagged statistical anomalies > 5 IQR for business review."})

    # Impute missing descriptions by mapping each StockCode to its most frequent non-null Description
    stock_col = next((c for c in clean.columns if re.sub(r"[^a-z0-9]", "", c.lower()) in {"stockcode", "itemcode", "sku", "productcode"}), None)
    desc_col = next((c for c in clean.columns if re.sub(r"[^a-z0-9]", "", c.lower()) in {"description", "productdescription", "itemdescription", "productname"}), None)
    if stock_col and desc_col:
        clean[desc_col] = clean[desc_col].astype("string").str.strip().str.upper()
        clean[desc_col] = clean[desc_col].replace({"": pd.NA, "<NA>": pd.NA})
        non_null_desc = clean[clean[desc_col].notna() & (clean[desc_col] != "")]
        if not non_null_desc.empty:
            modes = non_null_desc.groupby(stock_col)[desc_col].agg(lambda s: s.mode().iloc[0] if not s.empty else pd.NA)
            missing_mask = clean[desc_col].isna()
            missing_count = int(missing_mask.sum())
            if missing_count:
                clean.loc[missing_mask, desc_col] = clean.loc[missing_mask, stock_col].map(modes)
                filled = missing_count - int(clean[desc_col].isna().sum())
                if filled:
                    actions.append({
                        "operation": "impute_description",
                        "column": desc_col,
                        "affected_cells": filled,
                        "reason": f"Imputed missing {desc_col} values from most frequent value per {stock_col}.",
                    })

    empty_rows = int(clean.isna().all(axis=1).sum())
    if empty_rows:
        clean = clean.dropna(how="all").reset_index(drop=True)
        actions.append({"operation": "drop_empty_rows", "column": None, "affected_rows": empty_rows,
                        "reason": "Rows with no values contain no usable observations."})
    # Sort on every column with an explicit stable tie-breaker before DISTINCT,
    # making duplicate retention independent of source read/insertion order.
    if len(clean.columns):
        clean = clean.sort_values(
            by=list(clean.columns),
            kind="stable",
            na_position="first",
        ).reset_index(drop=True)
    dupes = int(clean.duplicated().sum())
    if dupes:
        preview = clean.loc[clean.duplicated(keep="first")].head(3).astype("string").fillna("<NA>").to_dict(orient="records")
        clean = clean.drop_duplicates(keep="first").reset_index(drop=True)
        actions.append({"operation": "remove_exact_duplicates", "column": None, "affected_rows": dupes,
                        "reason": "Exact duplicate rows were previewed and removed; non-identical key collisions are preserved.",
                        "preview": preview})
    return clean, actions

def clean_large_asset(asset: DataAsset, destination: str | Path) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    if not asset.large or asset.connection is None or not asset.relation_name:
        raise ValueError("Large-file cleaning requires a DuckDB-backed data asset.")
    conn = asset.connection
    cols = conn.execute("DESCRIBE source_data").fetchdf()["column_name"].astype(str).tolist()
    info = conn.execute("DESCRIBE source_data").fetchdf()
    expressions = []
    for col, dtype in zip(cols, info["column_type"].astype(str).tolist()):
        qcol = _quoted(col)
        if "VARCHAR" in dtype.upper() or "STRING" in dtype.upper():
            sql_words = ", ".join("'" + word.replace("'", "''") + "'" for word in sorted(NULL_WORDS))
            expr = f"CASE WHEN lower(trim(CAST({qcol} AS VARCHAR))) IN ({sql_words}) THEN NULL ELSE trim(CAST({qcol} AS VARCHAR)) END"
            expressions.append(f"{expr} AS {qcol}")
        else:
            expressions.append(qcol)
    query = f"SELECT DISTINCT {', '.join(expressions)} FROM source_data"
    order_columns = ", ".join(q for q in expressions if " AS " not in q)
    if order_columns:
        query += f" ORDER BY {order_columns}"
    before_rows = int(conn.execute("SELECT COUNT(*) FROM source_data").fetchone()[0])
    after_rows = int(conn.execute(f"SELECT COUNT(*) FROM ({query}) q").fetchone()[0])
    path = Path(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    sql_path = "'" + str(path).replace("'", "''") + "'"
    from .sql_utils import duckdb_csv_safe_projection
    safe_query_proj = duckdb_csv_safe_projection(conn, f"({query}) _clean_export")
    conn.execute(f"COPY (SELECT {safe_query_proj} FROM ({query}) _clean_export) TO {sql_path} (HEADER, DELIMITER ',')")
    sample = conn.execute(f"SELECT * FROM ({query}) q LIMIT 50000").fetchdf()
    actions = []
    if before_rows != after_rows:
        actions.append({"operation": "remove_exact_duplicates", "column": None, "affected_rows": before_rows - after_rows,
                        "reason": "DuckDB deduplicated exact rows during the disk-backed export; key collisions are preserved."})
    actions.append({"operation": "normalize_text", "column": None, "affected_cells": None,
                    "reason": "DuckDB trimmed text fields and converted recognized null tokens in a disk-backed query."})
    return sample, actions, {"rows_before": before_rows, "rows_after": after_rows, "duplicate_rows_removed": before_rows-after_rows}

def write_parquet(df: pd.DataFrame, destination: str | Path, partition_cols: list[str] | None = None) -> str:
    """Write dataframe to optimized partitioned Parquet format."""
    path = Path(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure date columns are properly typed for Parquet
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.tz_localize(None) if df[col].dt.tz else df[col]

    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy", partition_cols=partition_cols)
    return str(path)

def write_audit(actions: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).write_text(json.dumps(actions, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
