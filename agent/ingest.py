from __future__ import annotations

import codecs
import csv
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings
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
# memory_limit: 4GB or 60% of system RAM via psutil
# threads: 2 (limit parallelism to prevent OOM)
# preserve_insertion_order: false (disable for performance)
# temp_directory: per-run temp directory for spill-to-disk
def _configure_duckdb_pragmas(conn: Any, temp_dir: Path, memory_limit: str) -> None:
    """Configure DuckDB connection with SET settings for memory management."""
    try:
        import psutil
        # Calculate 60% of available RAM
        total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        dynamic_limit = f"{int(total_ram_gb * 0.6)}GB"
        # Use the smaller of configured limit and 60% RAM
        configured_gb = int(memory_limit.rstrip('GB').rstrip('gb').rstrip('G').rstrip('g'))
        effective_limit = min(configured_gb, int(total_ram_gb * 0.6))
        memory_limit = f"{effective_limit}GB"
    except Exception:
        # Fall back to configured memory_limit if psutil unavailable
        pass

    conn.execute(f"SET memory_limit='{memory_limit}'")
    conn.execute("SET threads=2")
    conn.execute("SET preserve_insertion_order=false")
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
            top = matches[0]
            # Short single-byte files often score identically under cp1250/cp1252/iso8859-x
            # and the tie is broken arbitrarily (cp1250 turns "Luleå" into "Luleĺ"). When the
            # detector genuinely cannot tell, choose the most common Windows default.
            tied = [m.encoding for m in matches if (m.chaos, m.coherence) == (top.chaos, top.coherence)]
            if "cp1252" in tied:
                candidates.append("cp1252")
        candidates += [m.encoding for m in matches]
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
    error: Exception | None = None
    # Read a bounded sample once; charset_normalizer + pandas both decode from
    # bytes so the file is never opened twice during the sniff step.
    sample = path.read_bytes()[:64_000]
    # A BOM is unambiguous, so it wins over statistical detection. The "utf-16"/"utf-32"
    # codecs consume the BOM and pick endianness, so it never leaks into a header name.
    detected: str | None = _sniff_bom(sample)
    if detected is None:
        try:
            from charset_normalizer import from_bytes
            best = from_bytes(sample).best()
            if best is not None and _canonical_codec(best.encoding) in _ALLOWED_CANONICAL:
                detected = best.encoding
        except Exception as exc:  # detection tool itself failed — best-effort below
            error = exc

    if detected is None:
        # No confident match. Try a short ordered fallback chain for files that
        # look like classic Western encodings (cp1252 / latin-1 / windows-1252).
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            if enc not in PANDAS_ENCODINGS:
                continue
            try:
                with path.open("r", encoding=enc, newline="") as handle:
                    handle.read(32_000)
                detected = enc
                break
            except UnicodeDecodeError:
                continue
        else:
            nonascii = sum(1 for b in sample[:1024] if b >= 0x80)
            raise ValueError(
                f"Could not decode CSV using any supported encoding; first 1 KB "
                f"contains {nonascii} non-ASCII byte(s). Try converting to UTF-8."
            ) from error

    # Sniff delimiter only after the encoding has been validated against bytes.
    delimiter = ","
    try:
        with path.open("r", encoding=detected, newline="") as handle:
            delim_sample = handle.read(4_096)
        try:
            delimiter = csv.Sniffer().sniff(delim_sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Encoding '{detected}' produced a decode error near line {sum(1 for _ in open(path, 'rb'))}; "
            f"file size={path.stat().st_size} bytes"
        ) from exc
    return pd.read_csv(path, sep=delimiter, encoding=detected, low_memory=False), {"encoding": detected, "delimiter": delimiter}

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
