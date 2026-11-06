"""Ingestion module for multi-format data loading."""
from __future__ import annotations

import codecs
import csv
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from agent.format_ingest import SUPPORTED_FORMATS, detect_delimiter, expand_sources
from agent.ingest import DataAsset, load_dataset

logger = logging.getLogger(__name__)

SUPPORTED = SUPPORTED_FORMATS


def discover_inputs(input_dir: Path) -> list[Path]:
    """Discover all supported data files in input directory."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input folder does not exist: {input_dir}")

    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED
        and not any(part.startswith(".") for part in path.relative_to(input_dir).parts)
    )


def _dataset_name(source: Path) -> str:
    """Generate a clean dataset name from source path."""
    import re
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", source.stem).strip("_") or "dataset"
    return name[:60]


def ingest_files(input_dir: Path | str, config: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    """
    Ingest all supported data files from input directory.

    Args:
        input_dir: Directory containing source files
        config: Configuration dict with optional keys:
            - large_file_threshold_mb: Size threshold for DuckDB processing (default: 64)
            - encoding: Force specific encoding (default: auto-detect)

    Returns:
        Dict mapping table_name -> DataFrame with metadata attached as .attrs
    """
    config = config or {}
    input_dir = Path(input_dir).resolve()
    files = discover_inputs(input_dir)

    if not files:
        raise ValueError(f"No supported data files found in {input_dir}")

    result = {}
    large_file_threshold_mb = config.get("large_file_threshold_mb", 64)

    for file_path in files:
        table_name = _dataset_name(file_path)
        try:
            # Check file size for large file handling
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            use_duckdb = file_size_mb >= large_file_threshold_mb

            # Load dataset using existing agent logic
            settings = type('Settings', (), {
                'large_file_threshold_mb': large_file_threshold_mb,
                'duckdb_temp_directory': None
            })()

            asset = load_dataset(file_path, settings=settings)

            # Get DataFrame (sample for large files, full for small)
            if asset.large:
                # For large files, we return a sample but note the full size
                df = asset.frame.copy()
                df.attrs["_full_row_count"] = asset.metadata["rows"]
                df.attrs["_is_large"] = True
                df.attrs["_source_path"] = str(file_path)
                df.attrs["_encoding"] = asset.metadata.get("encoding", "unknown")
            else:
                df = asset.frame.copy()
                df.attrs["_full_row_count"] = len(df)
                df.attrs["_is_large"] = False
                df.attrs["_source_path"] = str(file_path)
                df.attrs["_encoding"] = asset.metadata.get("encoding", "unknown")

            df.attrs["_table_name"] = table_name
            df.attrs["_columns"] = list(df.columns)
            df.attrs["_dtypes"] = df.dtypes.to_dict()

            result[table_name] = df
            asset.close()
            logger.info(f"Ingested {table_name}: {len(df)} rows, {len(df.columns)} columns")

        except Exception as e:
            logger.error(f"Failed to ingest {file_path}: {e}")
            raise

    return result