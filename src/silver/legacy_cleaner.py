"""
Data Cleaning & Preprocessing Pipeline for Multi-Dataset Analytics.

Handles encoding normalization, line-ending standardization, header integrity,
date normalization, and missing value handling for various dataset formats.
"""
from __future__ import annotations

import codecs
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


NULL_WORDS = {"", "n/a", "na", "null", "none", "nan", "-", "?", "—", "..."}
def _detect_encoding(file_path: Path) -> str:
    """Detect a supported source encoding; downstream decoding remains strict."""
    raw_bytes = file_path.read_bytes()

    bom_encodings = [
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF8, "utf-8-sig"),
    ]
    for bom, encoding in bom_encodings:
        if raw_bytes.startswith(bom):
            return encoding

    try:
        raw_bytes.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

    result = from_bytes(raw_bytes).best()
    if result and result.encoding:
        return result.encoding
    raise UnicodeError(f"Unable to determine a valid text encoding for {file_path}")


def _read_file_safely(file_path: Path) -> pd.DataFrame:
    """Read CSV/TSV file with encoding detection and delimiter sniffing."""
    encoding = _detect_encoding(file_path)

    with file_path.open("r", encoding=encoding, errors="strict", newline="") as f:
        sample = f.read(4096)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    try:
        frame = pd.read_csv(
            file_path,
            sep=delimiter,
            encoding=encoding,
            encoding_errors="strict",
            low_memory=False,
            na_values=NULL_WORDS,
            keep_default_na=True,
        )
    except (UnicodeError, pd.errors.ParserError, OSError, ValueError) as e:
        raise ValueError(f"Failed to read {file_path}: {e}") from e

    frame = _clean_dataframe(frame, file_path.name)
    return frame


def _clean_dataframe(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Apply all cleaning transformations to a DataFrame."""
    df = df.copy()

    df.columns = _clean_headers(df.columns.tolist(), source_name)

    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("string"):
            df[col] = _clean_string_column(df[col])

    for col in df.columns:
        if _is_date_column(col):
            df[col] = _convert_date_column(df[col], col)

    df = df.dropna(how="all")
    df = df.reset_index(drop=True)

    df = df.loc[~df.duplicated(keep="first")]
    df = df.reset_index(drop=True)

    return df


def _clean_headers(headers: list[str], source_name: str) -> list[str]:
    """Ensure header integrity - no missing, empty, or corrupted names."""
    cleaned = []
    seen = set()

    for idx, header in enumerate(headers):
        name = "" if header is None or pd.isna(header) else str(header).strip()
        name = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", name)
        name = re.sub(r"^Unnamed(?::\s*\d+)?$", "", name, flags=re.IGNORECASE)
        name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        name = name or f"column_{idx + 1}"

        base_name = name
        counter = 2
        while name.casefold() in seen:
            name = f"{base_name}_{counter}"
            counter += 1
        seen.add(name.casefold())

        cleaned.append(name)

    return cleaned


def _clean_string_column(series: pd.Series) -> pd.Series:
    """Clean string column: normalize whitespace and null tokens."""

    def clean_value(val):
        if pd.isna(val):
            return pd.NA
        s = str(val)
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        if s.lower() in NULL_WORDS:
            return pd.NA
        return s

    return series.apply(clean_value)


def _is_date_column(column_name: str) -> bool:
    """Identify date/time fields without matching unrelated names like 'format'."""
    name = column_name.casefold()
    tokens = set(re.split(r"[^a-z0-9]+", name))
    return bool(tokens.intersection({"date", "time", "timestamp", "created", "updated"})) or name.endswith("_at")


def _convert_date_column(series: pd.Series, col_name: str) -> pd.Series:
    """Convert date column to ISO format YYYY-MM-DD."""

    def parse_date(val):
        if pd.isna(val):
            return pd.NA
        s = str(val).strip()
        formats = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%m/%d/%Y", "%m-%d-%Y")
        for date_format in formats:
            try:
                return datetime.strptime(s, date_format).date().isoformat()
            except ValueError:
                continue
        return pd.NA

    return series.apply(parse_date).astype("string")


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Conservative, deterministic cleaning; never evaluates model-generated code.

    Args:
        frame: Input DataFrame to clean

    Returns:
        Tuple of (cleaned DataFrame, list of cleaning actions)
    """
    clean = frame.copy(deep=True)
    actions: list[dict[str, Any]] = []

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
                actions.append({
                    "operation": "normalize_text",
                    "column": col,
                    "affected_cells": changed,
                    "reason": "Trim whitespace and normalize common missing-value tokens.",
                    "examples": [str(x) for x in examples]
                })

    empty_rows = int(clean.isna().all(axis=1).sum())
    if empty_rows:
        clean = clean.dropna(how="all").reset_index(drop=True)
        actions.append({
            "operation": "drop_empty_rows",
            "column": None,
            "affected_rows": empty_rows,
            "reason": "Rows with no values contain no usable observations."
        })

    dupes = int(clean.duplicated().sum())
    if dupes:
        preview = clean.loc[clean.duplicated(keep="first")].head(3).astype("string").fillna("<NA>").to_dict(orient="records")
        clean = clean.drop_duplicates(keep="first").reset_index(drop=True)
        actions.append({
            "operation": "remove_exact_duplicates",
            "column": None,
            "affected_rows": dupes,
            "reason": "Exact duplicate rows were previewed and removed; non-identical key collisions are preserved.",
            "preview": preview
        })

    return clean, actions


def clean_csv_file(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    """
    Clean a CSV file and write to output.

    Args:
        input_path: Path to input CSV file
        output_path: Path for cleaned output (default: cleaned_{name}.csv)

    Returns:
        Cleaned DataFrame
    """
    df = _read_file_safely(input_path)

    if output_path is None:
        output_path = input_path.parent / f"cleaned_{input_path.stem}.csv"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8")

    return df


def clean_multiple_files(
    input_dir: Path,
    output_dir: Path,
    file_patterns: list[str] | None = None,
) -> dict[str, Path]:
    """
    Clean multiple CSV files from input directory.

    Args:
        input_dir: Directory containing source files
        output_dir: Directory for cleaned files
        file_patterns: List of file names to process (default: all .csv files)

    Returns:
        Dict mapping input filenames to output paths
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if file_patterns is None:
        file_patterns = ["stores.csv", "holidays_events.csv", "train.csv", "test.csv", "oil.csv", "sample_submission.csv"]

    results = {}
    for pattern in file_patterns:
        input_path = input_dir / pattern
        if input_path.exists():
            output_path = output_dir / f"cleaned_{pattern}"
            try:
                clean_csv_file(input_path, output_path)
                results[pattern] = output_path
            except Exception as e:
                print(f"Warning: Failed to clean {pattern}: {e}")

    return results


def generate_sample_data(output_dir: Path) -> dict[str, Path]:
    """Generate sample data files for testing the pipeline."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_data = {
        "stores.csv": pd.DataFrame({
            "store_id": [1, 2, 3],
            "store_name": ["Store A", "Store B", "Store C"],
            "region": ["North", "South", "East"],
            "sales": [1000.50, 2000.75, 1500.00],
            "transactions": [50, 75, 60],
            "opening_date": ["2020-01-15", "2020-02-20", "2020-03-10"],
        }),
        "holidays_events.csv": pd.DataFrame({
            "event_date": ["2024-01-01", "2024-12-25", "2024-07-04"],
            "event_name": ["New Year", "Christmas", "Independence Day"],
            "is_holiday": [True, True, True],
        }),
        "train.csv": pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "sales": [150.50, 200.00, 175.25, 300.00, 250.75],
            "transactions": [5, 8, 6, 10, 7],
            "store_id": [1, 1, 2, 2, 3],
            "date": ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02", "2024-01-03"],
        }),
        "test.csv": pd.DataFrame({
            "id": [6, 7, 8],
            "sales": [180.00, 220.50, 195.25],
            "transactions": [6, 9, 7],
            "store_id": [1, 2, 3],
            "date": ["2024-01-04", "2024-01-04", "2024-01-05"],
        }),
        "oil.csv": pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "dcoilwciam": [72.50, 73.15, 72.80],
        }),
        "sample_submission.csv": pd.DataFrame({
            "id": [1, 2, 3],
            "sales": [0.0, 0.0, 0.0],
        }),
    }

    for name, df in sample_data.items():
        path = output_dir / name
        df.to_csv(path, index=False, encoding="utf-8")

    return {name: path for name, path in ((name, output_dir / name) for name in sample_data.keys())}


def main():
    """CLI entry point for data cleaning."""
    import argparse

    parser = argparse.ArgumentParser(description="Clean CSV data files")
    parser.add_argument("--input-dir", type=Path, help="Input directory with source files")
    parser.add_argument("--output-dir", type=Path, default=Path("cleaned_data"), help="Output directory")
    parser.add_argument("--generate-sample", action="store_true", help="Generate sample data")
    parser.add_argument("--files", nargs="*", help="Specific files to clean")

    args = parser.parse_args()

    if args.generate_sample:
        paths = generate_sample_data(args.output_dir)
        print(f"Generated {len(paths)} sample files in {args.output_dir}")
        return

    if args.input_dir:
        results = clean_multiple_files(args.input_dir, args.output_dir, args.files)
        print(f"Cleaned {len(results)} files to {args.output_dir}")
        for inp, out in results.items():
            print(f"  {inp} -> {out.name}")


if __name__ == "__main__":
    main()