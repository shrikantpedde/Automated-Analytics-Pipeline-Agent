from __future__ import annotations

import codecs
import csv
import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings, duckdb_memory_limit_is_explicit, effective_duckdb_memory_limit
from .excel_cache import EXCEL_CACHE_LOCK, pandas_sheet_cache_path, publish_cached_file, temporary_parquet_path
from .excel_warnings import suppress_openpyxl_extension_warnings
from .semantic_profile import profile_dataset
from .validation import normalize_column_names, validate_frame

# Codecs pandas knows natively; kept as an allow-list so charset_normalizer can
# freely suggest others without producing UnsupportedEncoding errors downstream.
PANDAS_ENCODINGS = {
    "utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be",
    "cp1252", "latin-1", "gbk", "shift_jis", "euc-kr", "iso-8859-1", "windows-1252",
}

# Default DuckDB SET settings for memory management and performance
# memory_limit: at most 60% of effective container/system RAM unless overridden
# threads: 2 (limit parallelism to prevent OOM)
# preserve_insertion_order: true (source ordering is part of the output contract)
# temp_directory: per-run temp directory for spill-to-disk
def _configure_duckdb_pragmas(conn: Any, temp_dir: Path, memory_limit: str | None = None) -> None:
    """Configure memory, ordering, and disk spill for a DuckDB connection."""
    if memory_limit is not None and not duckdb_memory_limit_is_explicit(memory_limit):
        raise ValueError("DuckDB memory limit must be a size such as 512MB or 4GB")
    memory_limit = effective_duckdb_memory_limit(memory_limit)

    conn.execute(f"SET memory_limit='{memory_limit}'")
    conn.execute("SET threads=2")
    conn.execute("SET preserve_insertion_order=true")
    conn.execute(f"SET temp_directory='{temp_dir}'")


def _canonical_codec(name: str) -> str | None:
    """Return Python's canonical codec name, or None if the codec is unknown.

    charset_normalizer reports underscore names (``utf_16_le``, ``shift_jis``) while
    this module's allow-list uses hyphenated names (``utf-16-le``). Comparing the raw
    strings never matches, so both sides are normalised through ``codecs.lookup``.
    """
    try:
        return codecs.lookup(name).name
    except LookupError:
        return None


_ALLOWED_CANONICAL = {c for c in map(_canonical_codec, PANDAS_ENCODINGS) if c}

# Order matters: the UTF-32-LE BOM (FF FE 00 00) starts with the UTF-16-LE BOM (FF FE).
_BOM_ENCODINGS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def _sniff_bom(sample: bytes) -> str | None:
    """Detect an encoding from a leading byte-order mark; the BOM is authoritative."""
    for bom, encoding in _BOM_ENCODINGS:
        if sample.startswith(bom):
            return encoding
    return None


_CHUNK = 1024 * 1024


def _decodes_fully(path: Path, encoding: str) -> int | None:
    """Stream the whole file through a strict decoder.

    Returns None if every byte decodes, otherwise the byte offset of the first failure.
    Checking only a leading sample misses files that are ASCII for the first N KB and
    carry accented characters later, which is exactly how DuckDB ends up crashing.
    """
    import codecs as _codecs

    decoder = _codecs.getincrementaldecoder(encoding)(errors="strict")
    offset = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            try:
                decoder.decode(chunk, final=not chunk)
            except UnicodeDecodeError as exc:
                return offset + exc.start
            if not chunk:
                return None
            offset += len(chunk)


def detect_file_encoding(path: Path) -> str:
    """Return a Python codec that decodes the *entire* file strictly.

    Order: BOM -> plain UTF-8 -> charset_normalizer candidates -> cp1252 -> latin-1.
    latin-1 maps every byte, so this function always returns something usable.
    Unlike ``PANDAS_ENCODINGS`` there is no allow-list here: callers decode with Python
    (not pandas/DuckDB), so any codec Python knows is acceptable.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(64_000)

    bom = _sniff_bom(head)
    if bom and _decodes_fully(path, bom) is None:
        return bom
    failure_at = _decodes_fully(path, "utf-8")
    if failure_at is None:
        return "utf-8"

    # Run detection on a window around the first bad byte so late-appearing accents
    # are part of what charset_normalizer sees (small files are read whole).
    start = 0 if size <= 2 * _CHUNK else max(0, failure_at - 32_000)
    with path.open("rb") as handle:
        handle.seek(start)
        window = handle.read(2 * _CHUNK if start == 0 else 64_000)

    candidates: list[str] = []
    try:
        from charset_normalizer import from_bytes

        matches = list(from_bytes(window))[:5]
        if matches:
            # Prefer an identified multibyte codec for CJK and similar inputs. For
            # ambiguous single-byte candidates, use the common Windows CSV codec.
            multibyte_codecs = {
                "big5", "big5hkscs", "euc_jp", "euc_jis_2004", "euc_kr", "gb18030", "gbk",
                "hz", "iso2022_jp", "johab", "shift_jis", "shift_jis_2004",
                "utf_16_be", "utf_16_le", "utf_32_be", "utf_32_le",
            }
            multibyte = [
                match.encoding for match in matches
                if (_canonical_codec(match.encoding) or "").replace("-", "_") in multibyte_codecs
            ]
            single_byte = [match.encoding for match in matches if match.encoding not in multibyte]
            candidates += multibyte + ["cp1252"] + single_byte
    except Exception:
        pass  # detection is best-effort; the fixed fallbacks below still apply
    candidates += ["cp1252", "latin-1"]

    seen: set[str] = set()
    for encoding in candidates:
        canonical = _canonical_codec(encoding)
        if canonical is None or canonical in seen or canonical == "utf-8":
            continue
        seen.add(canonical)
        if _decodes_fully(path, encoding) is None:
            return encoding
    return "latin-1"


SAMPLE_ROWS = 50_000

@dataclass
class DataAsset:
    frame: pd.DataFrame
    metadata: dict[str, Any]
    large: bool = False
    source_path: Path | None = None
    connection: Any = None
    relation_name: str | None = None
    def close(self) -> None:
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
            finally:
                self.connection = None
                gc.collect()

def _read_csv(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if path.stat().st_size == 0:
        raise ValueError(f"CSV file is empty: {path.name}. Add a header row and at least one record, or choose another file.")

    has_content = False
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            if any(byte not in b" \t\r\n\v\f" for byte in chunk):
                has_content = True
                break
    if not has_content:
        raise ValueError(f"CSV file contains only whitespace: {path.name}. Add a header row and at least one record, or choose another file.")

    # Validate the complete byte stream in bounded chunks; a late single-byte
    # character must not invalidate a UTF-8 guess based only on the file prefix.
    detected = detect_file_encoding(path)

    # Sniff delimiter only after the encoding has been validated against bytes.
    delimiter = ","
    with path.open("r", encoding=detected, newline="") as handle:
        delim_sample = handle.read(4_096)
    try:
        delimiter = csv.Sniffer().sniff(delim_sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    try:
        frame = pd.read_csv(path, sep=delimiter, encoding=detected, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file contains no readable header row: {path.name}.") from exc
    return frame, {"encoding": detected, "delimiter": delimiter}

def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'

def load_dataset(source: str | Path, settings: Settings | None = None, sheet: str | int | None = None) -> DataAsset:
    settings = settings or Settings()
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    ext = path.suffix.lower()
    supported = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls", ".json", ".parquet"}
    if ext not in supported:
        raise ValueError(f"Unsupported input format {ext!r}. Supported: {', '.join(sorted(supported))}.")
    size_mb = path.stat().st_size / (1024 * 1024)
    metadata: dict[str, Any] = {"source_filename": path.name, "source_type": ext[1:], "file_size_mb": round(size_mb, 3)}
    large = size_mb >= settings.large_file_threshold_mb
    disk_backed_types = {".csv", ".tsv", ".txt", ".parquet", ".json"}
    if large and ext not in disk_backed_types:
        raise ValueError(f"This {size_mb:.1f} MB {ext} file is above the in-memory safety threshold and has no disk-backed reader. Convert it to CSV or Parquet, or explicitly raise LARGE_FILE_THRESHOLD_MB if you have enough RAM.")
    if large:
        try:
            import duckdb
        except ImportError as exc:
            raise RuntimeError("Large-file mode requires DuckDB. Install the project requirements, then retry.") from exc
        temp_dir = Path(settings.duckdb_temp_directory).resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(database=":memory:", config={"memory_limit": settings.duckdb_memory_limit, "temp_directory": str(temp_dir)})
        # Configure PRAGMA settings for memory management
        _configure_duckdb_pragmas(conn, temp_dir, settings.duckdb_memory_limit)
        reader = {".parquet": "read_parquet", ".json": "read_json_auto"}.get(ext, "read_csv_auto")
        source_literal = "'" + str(path).replace("'", "''") + "'"
        conn.execute(f"CREATE VIEW raw_source AS SELECT * FROM {reader}({source_literal})")
        original_columns = conn.execute("DESCRIBE raw_source").fetchdf()["column_name"].astype(str).tolist()
        normalized = normalize_column_names(original_columns)
        select_list = ", ".join(f"{_quoted(old)} AS {_quoted(new)}" for old, new in zip(original_columns, normalized))
        conn.execute(f"CREATE VIEW source_data AS SELECT {select_list} FROM raw_source")
        row_count = int(conn.execute("SELECT COUNT(*) FROM source_data").fetchone()[0])
        sample = conn.execute(f"SELECT * FROM source_data LIMIT {SAMPLE_ROWS}").fetchdf()
        validation = validate_frame(sample)
        metadata.update({"rows": row_count, "columns": len(normalized), "engine": "duckdb", "sample_rows": len(sample),
                         "streaming": True, "validation": validation, "source_columns": original_columns,
                         "semantic_profile": profile_dataset(sample, source_name=path.name).to_dict()})
        return DataAsset(sample, metadata, True, path, conn, "source_data")
    extra: dict[str, Any] = {}
    if ext in {".csv", ".tsv", ".txt"}:
        frame, extra = _read_csv(path)
        if ext == ".tsv" and extra.get("delimiter") == ",":
            frame = pd.read_csv(path, sep="\t", encoding=extra["encoding"], low_memory=False)
            extra["delimiter"] = "\t"
    elif ext in {".xlsx", ".xlsm"}:
        cache_path = pandas_sheet_cache_path(path, sheet)
        frame = None
        with EXCEL_CACHE_LOCK:
            if cache_path.is_file():
                try:
                    frame = pd.read_parquet(cache_path)
                except Exception:
                    cache_path.unlink(missing_ok=True)
            if frame is None:
                with suppress_openpyxl_extension_warnings():
                    frame = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
                temporary = temporary_parquet_path(cache_path)
                try:
                    frame.to_parquet(temporary, index=False)
                    publish_cached_file(temporary, cache_path)
                except Exception:
                    temporary.unlink(missing_ok=True)
        # Strip trailing empty rows and columns
        frame = frame.dropna(how='all').dropna(axis=1, how='all')
        extra["sheet"] = sheet if sheet is not None else 0
    elif ext == ".xls":
        # Use xlrd engine for legacy .xls files
        frame = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, engine='xlrd')
        # Strip trailing empty rows and columns
        frame = frame.dropna(how='all').dropna(axis=1, how='all')
        extra["sheet"] = sheet if sheet is not None else 0
    elif ext == ".json":
        try:
            frame = pd.read_json(path)
        except ValueError:
            frame = pd.read_json(path, lines=True)
    else:
        frame = pd.read_parquet(path)
    frame.columns = normalize_column_names(frame.columns.tolist())
    validation = validate_frame(frame)
    metadata.update(extra, rows=len(frame), columns=len(frame.columns), engine="pandas", streaming=False, validation=validation,
                    semantic_profile=profile_dataset(frame, source_name=path.name).to_dict())
    return DataAsset(frame, metadata, False, path)
