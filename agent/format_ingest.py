"""Input format discovery and conversion for the multi-dataset pipeline.

Readers return DuckDB-friendly CSV staging files for formats that DuckDB
does not read directly. Staging files live under the pipeline's temp folder
and are removed after the run.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import logging
import os
import re
import sqlite3
import stat
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Iterator
from urllib.parse import quote

from .excel_warnings import suppress_openpyxl_extension_warnings
from .excel_cache import excel_cache_key, read_workbook_cache
from .ingest import detect_file_encoding


SUPPORTED_FORMATS = {
    ".csv", ".xlsx", ".xls", ".xlsm", ".tsv", ".json", ".jsonl",
    ".parquet", ".sqlite", ".db", ".sql", ".feather", ".orc",
    ".sav", ".sas7bdat", ".dta", ".pkl", ".zip",
    ".pickle", ".txt", ".xml",
}
PICKLE_FORMATS = {".pkl", ".pickle"}
MAX_ARCHIVE_DEPTH = 2
MAX_ARCHIVE_FILES = 100
MAX_ARCHIVE_FILE_BYTES = 200 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024
log = logging.getLogger(__name__)


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_").lower()
    value = value or "table"
    if value[0].isdigit():
        value = "t_" + value
    return value[:100]


def unique_headers(values: Iterable[Any]) -> list[str]:
    headers: list[str] = []
    used: set[str] = set()
    for index, value in enumerate(values, start=1):
        name = str(value).strip() if value is not None else ""
        name = name or f"column_{index}"
        base = name
        suffix = 2
        while name.casefold() in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name.casefold())
        headers.append(name)
    return headers


def _staging_token(path: Path) -> str:
    identity = path.resolve().as_posix().casefold().encode("utf-8")
    return hashlib.sha1(identity).hexdigest()[:10]


def _cell_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _excel_header(rows: list[tuple[Any, ...]], max_columns: int) -> tuple[int, list[str], int]:
    """Find a likely header row and combine a preceding multi-row banner when clear."""
    if not rows:
        return 0, [], max_columns

    def filled(row: tuple[Any, ...]) -> list[str]:
        return [_cell_text(value) for value in row]

    candidates: list[tuple[float, int, int]] = []
    for index, row in enumerate(rows[:50]):
        cells = filled(row)
        nonempty = [value for value in cells if value]
        if len(nonempty) < 2:
            continue
        alpha = sum(any(char.isalpha() for char in value) for value in nonempty) / len(nonempty)
        uniqueness = len({re.sub(r"\W+", "", value.casefold()) for value in nonempty}) / len(nonempty)
        following = [
            sum(bool(_cell_text(value)) for value in following_row)
            for following_row in rows[index + 1 : index + 7]
        ]
        shape = sum(count >= max(2, int(len(nonempty) * 0.5)) for count in following) / max(len(following), 1)
        banner_penalty = 0.2 if len(nonempty) <= 2 and any(
            re.search(r"\b(report|summary|export|prepared|generated|as of)\b", value, re.I)
            for value in nonempty
        ) else 0.0
        coverage = len(nonempty) / max(1, max_columns)
        score = 0.35 * alpha + 0.20 * uniqueness + 0.25 * shape + 0.20 * coverage - banner_penalty
        candidates.append((score, index, len(nonempty)))
    if not candidates:
        header_index = next((i for i, row in enumerate(rows) if any(_cell_text(v) for v in row)), 0)
    else:
        # Prefer the earliest row among near-ties so a data row is not mistaken for a later header.
        best_score = max(item[0] for item in candidates)
        header_index = min(index for score, index, _count in candidates if score >= best_score - 0.08)

    header = list(rows[header_index])
    parent_index = header_index - 1
    if parent_index >= 0:
        parent = list(rows[parent_index])
        parent_values = [_cell_text(value) for value in parent]
        header_values = [_cell_text(value) for value in header]
        nonempty_parent = sum(bool(value) for value in parent_values)
        nonempty_header = sum(bool(value) for value in header_values)
        if 2 <= nonempty_parent < nonempty_header and len(parent_values) >= len(header_values):
            active_parent = ""
            combined: list[Any] = []
            for parent_value, child_value in zip(parent_values, header_values):
                if parent_value:
                    active_parent = parent_value
                if child_value and active_parent and child_value.casefold() != active_parent.casefold():
                    combined.append(f"{active_parent} / {child_value}")
                else:
                    combined.append(child_value or active_parent)
            header = combined

    observed_width = max(
        [max_columns, len(header), *(len(row) for row in rows[: min(len(rows), 50)])],
        default=len(header),
    )
    padded = list(header[:observed_width]) + [None] * max(0, observed_width - len(header))
    return header_index, unique_headers(padded), observed_width


_EXCEL_FOOTER = re.compile(r"^(?:(?:grand\s+)?total|sub\s*total)s?\s*:?\s*$", re.I)


def _is_excel_footer(row: Iterable[Any]) -> bool:
    first = next((_cell_text(value) for value in row if _cell_text(value)), "")
    return bool(_EXCEL_FOOTER.search(first))


def csv_identifier_type_overrides(
    path: str | Path,
    delimiter: str,
    encoding: str | None = None,
) -> dict[str, str]:
    """Keep identifier-looking CSV headers as text so leading zeroes survive inference."""
    source = Path(path)
    resolved_encoding = encoding or detect_file_encoding(source)
    sample_lines: list[str] = []
    with source.open("r", encoding=resolved_encoding, errors="replace", newline="") as stream:
        for _ in range(30):
            line = stream.readline()
            if not line:
                break
            sample_lines.append(line)
        header_offset = _find_csv_header_offset(sample_lines, delimiter)
        headers: list[str] = []
        if sample_lines:
            tail = "".join(sample_lines[header_offset:])
            headers = next(csv.reader(io.StringIO(tail, newline=""), delimiter=delimiter, quotechar='"'), [])

    overrides: dict[str, str] = {}
    preserved_tokens = {"zip", "postal", "postcode", "pincode", "code", "account", "phone", "mobile", "sku", "invoice", "hash", "uuid", "guid"}
    sequential_tokens = {"sequential", "seq", "installments"}
    compact_identifiers = {
        "zipcode", "postalcode", "pincode", "ssn", "ein", "iban", "upc",
    }
    entity_id_prefixes = ("customer", "order", "product", "user", "employee", "vendor", "record", "transaction", "invoice", "seller", "review")
    for header in headers:
        name = str(header).strip()
        words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
        normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
        is_sequential_id = bool(words.intersection(sequential_tokens)) or normalized.endswith(("itemid", "sequential", "seq")) or (
            normalized == "count" or normalized.endswith("_count")
        )
        if is_sequential_id and not words.intersection(preserved_tokens):
            continue
        has_id = bool(words.intersection({"id", "identifier", "uuid", "guid"})) or normalized in {"id", "uuid", "guid"}
        has_compact_entity_id = any(normalized == f"{prefix}id" for prefix in entity_id_prefixes)
        if words.intersection(preserved_tokens) or has_id or has_compact_entity_id or normalized in compact_identifiers:
            overrides[name] = "VARCHAR"
    return overrides

def _excel_xlsx_to_csv(path: Path, staging: Path, *, include_metadata: bool = False) -> list[tuple[Any, ...]]:
    from openpyxl import load_workbook

    with suppress_openpyxl_extension_warnings():
        workbook = load_workbook(path, read_only=True, data_only=True)
        formula_workbook = load_workbook(path, read_only=True, data_only=False)
    results: list[tuple[str, Path]] = []
    try:
        for index, sheet in enumerate(workbook.worksheets, start=1):
            if getattr(sheet, "sheet_state", "visible") != "visible":
                log.warning("Skipping hidden worksheet %r in %s.", sheet.title, path.name)
                continue
            formula_sheet = formula_workbook[sheet.title]
            for worksheet in (sheet, formula_sheet):
                try:
                    worksheet.reset_dimensions()
                    worksheet.calculate_dimension(force=True)
                except (AttributeError, ValueError):
                    pass
            rows = sheet.iter_rows(values_only=True)
            preview = list(itertools.islice(rows, 50))
            if not preview:
                continue
            observed_preview_width = max((len(row) for row in preview), default=0)
            header_width = max(int(sheet.max_column or 0), observed_preview_width)
            header_index, headers, width = _excel_header(preview, header_width)
            if not headers or not any(str(value).strip() for value in headers):
                continue
            target = staging / f"{safe_name(path.stem)}_{_staging_token(path)}_{index}.csv"
            header_signature = tuple(re.sub(r"\W+", "", str(value).casefold()) for value in headers)
            formula_rows = formula_sheet.iter_rows(values_only=True)
            for _ in range(header_index + 1):
                next(formula_rows, None)
            body_rows = itertools.chain(preview[header_index + 1 :], rows)
            uncached_formula_cells = 0
            footers_skipped = 0
            row_buffer: list[list[Any]] = []
            with target.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                for row in body_rows:
                    values = list(row[:width]) + [None] * max(0, width - len(row))
                    formula_row = next(formula_rows, ())
                    if not any(_cell_text(value) for value in values):
                        continue
                    if _is_excel_footer(values):
                        footers_skipped += 1
                        continue
                    row_signature = tuple(re.sub(r"\W+", "", _cell_text(value).casefold()) for value in values)
                    if row_signature == header_signature:
                        continue
                    cached_row = values
                    uncached_formula_cells += sum(
                        1 for formula, cached in zip(formula_row, cached_row)
                        if isinstance(formula, str) and formula.startswith("=") and cached is None
                    )
                    row_buffer.append(values)
                    if len(row_buffer) >= 50_000:
                        writer.writerows(row_buffer)
                        row_buffer.clear()
                if row_buffer:
                    writer.writerows(row_buffer)
            record = (safe_name(f"{path.stem}_{sheet.title}"), target)
            metadata = {"source_file": str(path), "sheet_name": sheet.title, "source_kind": "excel"}
            warnings = []
            if uncached_formula_cells:
                warnings.append(f"{uncached_formula_cells} formula cell(s) have no cached result and were imported as blank.")
            if footers_skipped:
                warnings.append(f"{footers_skipped} trailing summary or footnote row(s) were skipped.")
            metadata.update({"uncached_formula_cells": uncached_formula_cells, "footer_rows_skipped": footers_skipped, "warnings": warnings})
            results.append((*record, metadata) if include_metadata else record)
    finally:
        workbook.close()
        formula_workbook.close()
    return results


def _excel_xls_to_csv(path: Path, staging: Path, *, include_metadata: bool = False) -> list[tuple[Any, ...]]:
    import xlrd

    workbook = xlrd.open_workbook(str(path), on_demand=True)
    results: list[tuple[str, Path]] = []
    try:
        for index, sheet in enumerate(workbook.sheets(), start=1):
            if sheet.nrows == 0:
                continue
            preview = [tuple(sheet.row_values(row_index)) for row_index in range(min(sheet.nrows, 50))]
            header_index, headers, width = _excel_header(preview, sheet.ncols)
            target = staging / f"{safe_name(path.stem)}_{_staging_token(path)}_{index}.csv"
            header_signature = tuple(re.sub(r"\W+", "", str(value).casefold()) for value in headers)
            footer_rows_skipped = 0
            with target.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                for row_index in range(header_index + 1, sheet.nrows):
                    row = []
                    for cell in sheet.row(row_index)[:width]:
                        value = cell.value
                        if cell.ctype == xlrd.XL_CELL_DATE:
                            try:
                                value = xlrd.xldate.xldate_as_datetime(
                                    value, workbook.datemode
                                ).isoformat()
                            except (ValueError, OverflowError):
                                value = str(value)
                        row.append(value)
                    row.extend([None] * (width - len(row)))
                    if not any(_cell_text(value) for value in row):
                        continue
                    if _is_excel_footer(row):
                        footer_rows_skipped += 1
                        continue
                    if tuple(re.sub(r"\W+", "", _cell_text(value).casefold()) for value in row) == header_signature:
                        continue
                    writer.writerow(row)
            record = (safe_name(f"{path.stem}_{sheet.name}"), target)
            metadata = {"source_file": str(path), "sheet_name": sheet.name, "source_kind": "excel",
                        "footer_rows_skipped": footer_rows_skipped, "warnings": ([f"{footer_rows_skipped} trailing summary or footnote row(s) were skipped."] if footer_rows_skipped else [])}
            results.append((*record, metadata) if include_metadata else record)
    finally:
        workbook.release_resources()
    return results


def _write_frames(
    table_name: str,
    frames: Iterable[Any],
    target: Path,
) -> tuple[str, Path]:
    first = True
    wrote_header = False
    for frame in frames:
        if frame is None:
            continue
        if not hasattr(frame, "to_csv"):
            import pandas as pd

            frame = pd.DataFrame(frame)
        headers = unique_headers(frame.columns)
        frame = frame.copy()
        frame.columns = headers
        frame.to_csv(
            target,
            index=False,
            mode="w" if first else "a",
            header=first,
            encoding="utf-8-sig" if first else "utf-8",
        )
        first = False
        wrote_header = True

    if not wrote_header:
        raise ValueError(f"No tabular data found in {table_name}.")
    return safe_name(table_name), target


def _pandas_frames(path: Path, suffix: str) -> Iterator[tuple[str, Iterable[Any]]]:
    if suffix in {".sav", ".sas7bdat"}:
        import pyreadstat

        reader = pyreadstat.read_sav if suffix == ".sav" else pyreadstat.read_sas7bdat

        def chunks():
            for frame, _metadata in pyreadstat.read_file_in_chunks(
                reader, str(path), chunksize=100_000
            ):
                yield frame

        yield path.stem, chunks()
        return

    if suffix == ".dta":
        import pandas as pd

        reader = pd.read_stata(path, iterator=True, chunksize=100_000)
        try:
            yield path.stem, iter(reader)
        finally:
            reader.close()
        return

    if suffix in {".pkl", ".pickle"}:
        import pandas as pd

        value = pd.read_pickle(path)
        if isinstance(value, pd.Series):
            value = value.to_frame()
        if not isinstance(value, pd.DataFrame):
            raise ValueError(
                f"{path.name} contains {type(value).__name__}; only a pandas "
                "DataFrame or Series can be analyzed from a pickle file."
            )
        yield path.stem, (value,)
        return

    if suffix == ".xml":
        import pandas as pd

        try:
            frame = pd.read_xml(path)
        except Exception as exc:
            raise ValueError(
                f"Could not read XML file {path.name}. Ensure it contains a "
                "repeating record/row structure."
            ) from exc
        if frame is None:
            raise ValueError(f"XML file {path.name} has no tabular records.")
        yield path.stem, (frame,)
        return

    if suffix == ".feather":
        import pyarrow as pa
        import pyarrow.ipc as ipc

        try:
            with pa.memory_map(str(path), "r") as source:
                reader = ipc.open_file(source)
                yield path.stem, (
                    reader.get_batch(index).to_pandas()
                    for index in range(reader.num_record_batches)
                )
            return
        except (pa.ArrowInvalid, OSError):
            import pandas as pd

            # Feather v1 files do not support record-batch iteration.
            yield path.stem, (pd.read_feather(path),)
        return

    if suffix == ".orc":
        import pyarrow.orc as orc

        reader = orc.ORCFile(path)
        yield path.stem, (
            reader.read_stripe(index).to_pandas()
            for index in range(reader.nstripes)
        )
        return

    raise ValueError(f"No conversion reader is configured for {suffix}.")


def _convert_tabular_file(path: Path, staging: Path) -> list[tuple[str, Path]]:
    suffix = path.suffix.lower()
    results: list[tuple[str, Path]] = []
    for table_name, frames in _pandas_frames(path, suffix):
        target = staging / f"{safe_name(table_name)}_{_staging_token(path)}.csv"
        results.append(_write_frames(table_name, frames, target))
    return results


def _sqlite_uri(path: Path) -> str:
    absolute = path.resolve().as_posix()
    return f"file:{quote(absolute, safe='/:')}?mode=ro"


def _sqlite_tables_to_csv(
    database: Path,
    staging: Path,
    source_name: str,
) -> list[tuple[str, Path]]:
    connection = sqlite3.connect(_sqlite_uri(database), uri=True)
    results: list[tuple[str, Path]] = []
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for index, (table_name,) in enumerate(tables, start=1):
            escaped = str(table_name).replace('"', '""')
            cursor = connection.execute(f'SELECT * FROM "{escaped}"')
            headers = [item[0] for item in cursor.description or []]
            if not headers:
                continue
            headers = unique_headers(headers)
            target = staging / f"{safe_name(source_name)}_{_staging_token(database)}_{index}.csv"
            with target.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                while batch := cursor.fetchmany(10_000):
                    writer.writerows(
                        [value.hex() if isinstance(value, bytes) else value for value in row]
                        for row in batch
                    )
            results.append((safe_name(f"{source_name}_{table_name}"), target))
    finally:
        connection.close()
    if not results:
        raise ValueError(f"No user tables found inside {database.name}.")
    return results


def _sql_dump_to_sqlite(path: Path, staging: Path) -> list[tuple[str, Path]]:
    import sqlparse

    database = staging / f"{safe_name(path.stem)}_{_staging_token(path)}_import.sqlite"
    connection = sqlite3.connect(database)
    try:
        sql_text = path.read_text(encoding="utf-8-sig")
        for statement in sqlparse.split(sql_text):
            statement = sqlparse.format(statement, strip_comments=True).strip().rstrip(";").strip()
            if not statement:
                continue
            allowed = re.match(
                r"^(?:CREATE\s+(?:(?:TEMP|TEMPORARY)\s+)?TABLE\b|"
                r"CREATE\s+(?:UNIQUE\s+)?INDEX\b|"
                r"INSERT(?:\s+OR\s+(?:ROLLBACK|ABORT|REPLACE|FAIL|IGNORE))?\s+INTO\b|"
                r"REPLACE\s+INTO\b|BEGIN(?:\s+TRANSACTION)?\b|"
                r"COMMIT\b|END(?:\s+TRANSACTION)?\b|"
                r"ROLLBACK(?:\s+TRANSACTION)?\b|"
                r"DELETE\s+FROM\s+sqlite_sequence\b|"
                r"PRAGMA\s+foreign_keys\s*=\s*(?:ON|OFF)\b)",
                statement,
                flags=re.IGNORECASE,
            )
            if not allowed:
                raise ValueError(
                    f"SQL file {path.name} contains a statement this importer "
                    "does not allow. Only SQLite CREATE TABLE, CREATE INDEX, "
                    "INSERT/REPLACE, transaction, and foreign_keys PRAGMA "
                    "statements are accepted."
                )
            connection.executescript(statement + ";")
    except sqlite3.Error as exc:
        raise ValueError(f"Could not import SQLite SQL dump {path.name}: {exc}") from exc
    finally:
        connection.close()
    return _sqlite_tables_to_csv(database, staging, path.stem)


def _safe_archive_member_path(member_name: str) -> PurePosixPath:
    """Validate a ZIP member path before writing it under staging."""
    normalized = str(member_name).replace("\\", "/")
    windows_path = PureWindowsPath(normalized)
    member_path = PurePosixPath(normalized)
    if (
        not normalized
        or normalized.startswith("/")
        or windows_path.is_absolute()
        or windows_path.drive
        or member_path.is_absolute()
        or any(part == ".." or ":" in part for part in member_path.parts)
    ):
        raise ValueError(f"ZIP member has an unsafe extraction path: {member_name!r}.")
    parts = [part for part in member_path.parts if part not in {"", "."}]
    if not parts:
        raise ValueError("ZIP member has an empty extraction path.")
    return PurePosixPath(*parts)


def _is_archive_metadata(path: PurePosixPath) -> bool:
    return any(
        part == "__MACOSX"
        or part.startswith("._")
        or part in {".DS_Store", "Thumbs.db"}
        for part in path.parts
    )


def _extract_zip_sources(path: Path, staging: Path) -> list[Path]:
    """Safely stage supported files from a ZIP and its bounded nested archives."""
    archive_root = staging / "archives" / f"{safe_name(path.stem)}_{_staging_token(path)}"
    archive_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    seen_paths: set[str] = set()
    counters = {"files": 0, "bytes": 0, "nested": 0}

    def copy_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo, destination: Path) -> None:
        if member.file_size > MAX_ARCHIVE_FILE_BYTES:
            raise ValueError(f"ZIP member {member.filename!r} exceeds the {MAX_ARCHIVE_FILE_BYTES}-byte limit.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        resolved_root = archive_root.resolve()
        resolved_destination = destination.resolve()
        if resolved_root not in resolved_destination.parents or destination.is_symlink():
            raise ValueError(f"ZIP member has an unsafe extraction path: {member.filename!r}.")
        written = 0
        try:
            with archive.open(member, "r") as source, destination.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    written += len(chunk)
                    counters["bytes"] += len(chunk)
                    if written > MAX_ARCHIVE_FILE_BYTES:
                        raise ValueError(f"ZIP member {member.filename!r} exceeds the per-file size limit.")
                    if counters["bytes"] > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                        raise ValueError("ZIP archive contents exceed the 1 GiB uncompressed size limit.")
                    target.write(chunk)
        except (RuntimeError, NotImplementedError, zipfile.BadZipFile, OSError) as exc:
            destination.unlink(missing_ok=True)
            raise ValueError(f"Could not safely extract ZIP member {member.filename!r}: {exc}.") from exc
        if written != member.file_size:
            destination.unlink(missing_ok=True)
            raise ValueError(f"ZIP member {member.filename!r} has an invalid size record.")

    def walk(current_archive: Path, destination_root: Path, depth: int) -> None:
        try:
            with zipfile.ZipFile(current_archive) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    member_path = _safe_archive_member_path(member.filename)
                    if _is_archive_metadata(member_path):
                        continue
                    if stat.S_ISLNK((member.external_attr >> 16) & 0xFFFF):
                        raise ValueError("ZIP archives containing symbolic links are not accepted.")
                    suffix = Path(member_path.name).suffix.casefold()
                    if suffix == ".zip":
                        if depth >= MAX_ARCHIVE_DEPTH:
                            raise ValueError(f"Nested ZIP depth exceeds the maximum of {MAX_ARCHIVE_DEPTH}.")
                        counters["nested"] += 1
                        nested_path = archive_root / ".nested" / f"nested_{counters['nested']}.zip"
                        copy_member(archive, member, nested_path)
                        try:
                            nested_root = destination_root.joinpath(*member_path.with_suffix("").parts)
                            walk(nested_path, nested_root, depth + 1)
                        finally:
                            nested_path.unlink(missing_ok=True)
                        continue
                    if suffix not in SUPPORTED_FORMATS:
                        continue
                    target = destination_root.joinpath(*member_path.parts)
                    key = target.relative_to(archive_root).as_posix().casefold()
                    if key in seen_paths:
                        raise ValueError(f"ZIP archive contains duplicate data paths: {member_path.as_posix()}.")
                    if counters["files"] >= MAX_ARCHIVE_FILES:
                        raise ValueError(f"ZIP archive contains more than {MAX_ARCHIVE_FILES} supported files.")
                    copy_member(archive, member, target)
                    seen_paths.add(key)
                    counters["files"] += 1
                    extracted.append(target)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"{current_archive.name} is not a valid ZIP archive.") from exc
        except OSError as exc:
            raise ValueError(f"Could not read ZIP archive {current_archive.name}: {exc}.") from exc

    walk(path, archive_root, 0)
    return extracted


_CSV_BANNER_PREFIX = re.compile(
    r"^(?:generated|exported|prepared|created|report|summary|confidential|notes?|title|as of)\b\s*[:\-–—]",
    re.IGNORECASE,
)


def _looks_like_banner_line(raw_line: str) -> bool:
    stripped = raw_line.strip()
    if not stripped:
        return True
    if stripped.startswith(("# ", "##", "//", "--")):
        return True
    if stripped == "#":
        return True
    return bool(_CSV_BANNER_PREFIX.match(stripped))


def _find_csv_header_offset(
    raw_lines: list[str],
    delimiter: str,
    *,
    max_skip: int = 25,
) -> int:
    """Identify the 0-based physical line index of the true header, skipping banner/metadata lines."""
    if not raw_lines:
        return 0
    limit = min(max_skip, max(0, len(raw_lines) - 1))
    first_nonempty = next((idx for idx, line in enumerate(raw_lines[: limit + 1]) if line.strip()), 0)

    best_offset: int | None = None
    best_score = -1.0
    for start in range(first_nonempty, limit + 1):
        line = raw_lines[start]
        if not line.strip():
            continue
        tail = "".join(raw_lines[start : min(len(raw_lines), start + 120)])
        try:
            parsed = [
                row
                for row in csv.reader(io.StringIO(tail, newline=""), delimiter=delimiter)
                if any(str(cell).strip() for cell in row)
            ]
        except csv.Error:
            continue
        if not parsed:
            continue
        header = parsed[0]
        if len(header) < 2:
            continue
        body_rows = parsed[1:60]
        header_nonempty = sum(bool(str(cell).strip()) for cell in header)
        body_nonempty = [sum(bool(str(cell).strip()) for cell in row) for row in body_rows]
        if body_rows and header_nonempty < max(2, int(max(body_nonempty or [0]) * 0.5)):
            continue
        if _looks_like_banner_line(line) and (len(body_rows) > 0 and header_nonempty < 3):
            continue
        if body_rows:
            consistency = sum(len(row) == len(header) for row in body_rows) / len(body_rows)
            # If line 0 already forms a valid multi-column header with body rows, preserve start immediately
            # so legitimate ragged CSVs do not accidentally skip row 0.
            if start == first_nonempty and not _looks_like_banner_line(line) and consistency >= 0.5:
                return start
            if consistency < 0.5:
                continue
        else:
            if _looks_like_banner_line(line):
                continue
            consistency = 0.5

        nonempty_cells = [str(cell).strip() for cell in header if str(cell).strip()]
        alpha_ratio = sum(any(ch.isalpha() for ch in cell) for cell in nonempty_cells) / max(1, len(nonempty_cells))
        uniq_ratio = len({re.sub(r"\W+", "", cell.casefold()) for cell in nonempty_cells}) / max(1, len(nonempty_cells))
        score = consistency * 0.65 + alpha_ratio * 0.25 + uniq_ratio * 0.10
        if start == first_nonempty and not _looks_like_banner_line(line):
            score += 0.15
        if score > best_score:
            best_score = score
            best_offset = start

    if best_offset is not None:
        return best_offset

    # Single-column or no consistent multi-column header: skip only unambiguous blank/# banner lines
    for idx in range(first_nonempty, limit + 1):
        line = raw_lines[idx]
        if line.strip() and not _looks_like_banner_line(line):
            return idx
    return first_nonempty


def _detect_csv_layout(
    path: Path,
    candidates: tuple[str, ...] = (",", ";", "\t", "|"),
    *,
    encoding: str | None = None,
) -> tuple[str, int]:
    """Return ``(delimiter, header_offset)`` tolerating leading banner/metadata rows."""
    limit = 256_000
    resolved_encoding = encoding or detect_file_encoding(path)
    with path.open("r", encoding=resolved_encoding, errors="replace", newline="") as handle:
        sample = handle.read(limit)
    if len(sample) >= limit and "\n" in sample:
        sample = sample[: sample.rindex("\n")]
    raw_lines = sample.splitlines(keepends=True)

    best_delim, best_offset, best_score = ",", 0, -1.0
    for delimiter in candidates:
        offset = _find_csv_header_offset(raw_lines, delimiter)
        tail = "".join(raw_lines[offset:])
        try:
            rows = [
                r
                for r in csv.reader(io.StringIO(tail, newline=""), delimiter=delimiter)
                if any(str(c).strip() for c in r)
            ][:300]
        except csv.Error:
            continue
        if not rows:
            continue
        counts: dict[int, int] = {}
        for row in rows:
            counts[len(row)] = counts.get(len(row), 0) + 1
        modal_fields, modal_rows = max(counts.items(), key=lambda item: (item[1], item[0]))
        consistency = modal_rows / len(rows)
        if modal_fields >= 2 and consistency >= 0.5:
            header_cells = [str(c).strip() for c in rows[0] if str(c).strip()]
            alpha_ratio = sum(any(ch.isalpha() for ch in c) for c in header_cells) / max(1, len(header_cells))
            score = (
                consistency * 0.60
                + (min(modal_fields, 12) / 12.0) * 0.25
                + alpha_ratio * 0.20
                - offset * 0.03
            )
            if score > best_score + 1e-9:
                best_delim, best_offset, best_score = delimiter, offset, score

    if best_score < 0.0:
        best_offset = _find_csv_header_offset(raw_lines, best_delim)
    return best_delim, best_offset


def detect_delimiter(path: Path, candidates: tuple[str, ...] = (",", ";", "\t", "|")) -> str:
    """Pick the field delimiter of a delimited text table by how consistently it splits rows.

    Skips leading banner/metadata lines before scoring delimiters so exports with
    comment or report-title preambles split cleanly on their true table delimiter.
    """
    delimiter, _offset = _detect_csv_layout(path, candidates=candidates)
    return delimiter


def preflight_csv(path: str | Path, staging: str | Path) -> tuple[Path, dict[str, Any]]:
    """Validate a delimited text file, strip leading banners, and repair unescaped interior quotes.

    The input is streamed into UTF-8 staging. Ragged records are retained by
    padding short rows and assigning deterministic names to extra fields.
    """
    source = Path(path)
    target_dir = Path(staging)
    target_dir.mkdir(parents=True, exist_ok=True)
    if source.stat().st_size == 0:
        raise ValueError(f"CSV file {source.name} is empty (line 1: no header row).")

    encoding = detect_file_encoding(source)
    if source.suffix.casefold() == ".tsv":
        delimiter, header_offset = _detect_csv_layout(source, candidates=("\t",), encoding=encoding)
        delimiter = "\t"
    else:
        delimiter, header_offset = _detect_csv_layout(source, encoding=encoding)
    token = _staging_token(source)
    if header_offset == 0 and encoding.casefold().replace("_", "-") in {"utf-8", "utf-8-sig"}:
        try:
            fast_rows = 0
            fast_data_rows = 0
            fast_header: list[str] | None = None
            fast_ragged = False
            fast_limit = 25_000 if source.stat().st_size > 25 * 1024 * 1024 else None
            with source.open("r", encoding=encoding, errors="strict", newline="") as fast_stream:
                sample_head = fast_stream.read(128_000)
                if sample_head:
                    ctrl = sum(unicodedata.category(ch) == "Cc" and ch not in "\r\n\t\f" for ch in sample_head)
                    if ctrl / len(sample_head) > 0.02:
                        raise ValueError(f"CSV file {source.name} contains binary/control data near line 1.")
                fast_stream.seek(0)
                fast_reader = csv.reader(fast_stream, delimiter=delimiter, strict=True)
                for row in fast_reader:
                    fast_rows += 1
                    if not row:
                        continue
                    if fast_header is None:
                        fast_header = row
                        continue
                    fast_data_rows += 1
                    if len(row) != len(fast_header):
                        fast_ragged = True
                        break
                    if fast_limit is not None and fast_data_rows >= fast_limit:
                        break
            if fast_header is not None and not fast_ragged:
                return source, {
                    "encoding": encoding,
                    "delimiter": delimiter,
                    "rows": fast_rows,
                    "data_rows": fast_data_rows,
                    "columns": len(fast_header),
                    "repaired_quotes": 0,
                    "ragged_rows_normalized": False,
                    "skipped_banner_lines": 0,
                }
        except (csv.Error, UnicodeDecodeError):
            pass

    repaired_path = target_dir / f"{safe_name(source.stem)}_{token}_preflight.csv"
    control_count = 0
    sample_chars = 0
    repaired_quotes = 0
    in_quotes = False
    field_start = True

    with source.open("r", encoding=encoding, errors="strict", newline="") as input_stream, \
            repaired_path.open("w", encoding="utf-8", newline="") as output_stream:
        for physical_line, line in enumerate(input_stream, start=1):
            if physical_line <= header_offset:
                continue
            inspected = line[:128_000]
            sample_chars += len(inspected)
            control_count += sum(
                unicodedata.category(char) == "Cc" and char not in "\r\n\t\f"
                for char in inspected
            )
            if '"' not in line and not in_quotes:
                output_stream.write(line)
                field_start = True
                continue

            index = 0
            while index < len(line):
                char = line[index]
                if in_quotes:
                    if char != '"':
                        output_stream.write(char)
                        index += 1
                        continue
                    following = line[index + 1] if index + 1 < len(line) else ""
                    if following == '"':
                        output_stream.write('""')
                        index += 2
                    elif following in {delimiter, "\r", "\n"} or (not following and physical_line == 1 and not line.endswith(("\r", "\n"))):
                        output_stream.write(char)
                        in_quotes = False
                        field_start = False
                        index += 1
                    elif not following and not line.endswith(("\r", "\n")):
                        output_stream.write(char)
                        in_quotes = False
                        field_start = False
                        index += 1
                    else:
                        output_stream.write('""')
                        repaired_quotes += 1
                        index += 1
                    continue

                if char == '"':
                    if field_start:
                        in_quotes = True
                        output_stream.write(char)
                    else:
                        output_stream.write('""')
                        repaired_quotes += 1
                    index += 1
                    continue

                output_stream.write(char)
                if char == delimiter:
                    field_start = True
                elif char not in "\r\n":
                    field_start = False
                else:
                    field_start = True
                index += 1

    if sample_chars and control_count / sample_chars > 0.02:
        repaired_path.unlink(missing_ok=True)
        raise ValueError(f"CSV file {source.name} contains binary/control data near line 1.")

    row_count = 0
    data_rows = 0
    maximum_width = 0
    ragged_rows = False
    header: list[str] | None = None
    try:
        with repaired_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            for row in reader:
                row_count += 1
                if not row:
                    continue
                if header is None:
                    header = row
                    maximum_width = len(row)
                    continue
                data_rows += 1
                maximum_width = max(maximum_width, len(row))
                ragged_rows = ragged_rows or len(row) != len(header)
    except (UnicodeDecodeError, csv.Error) as exc:
        line_number = max(1, getattr(locals().get("reader"), "line_num", 1))
        detail = "unclosed quoted field" if "unexpected end of data" in str(exc).casefold() else str(exc)
        repaired_path.unlink(missing_ok=True)
        raise ValueError(f"CSV file {source.name} is malformed at line {line_number}: {detail}.") from exc

    if header is None:
        repaired_path.unlink(missing_ok=True)
        raise ValueError(f"CSV file {source.name} has no readable header row (line 1).")

    original_width = len(header)
    if ragged_rows:
        normalized_path = target_dir / f"{safe_name(source.stem)}_{token}_normalized.csv"
        expanded_header = [*header, *(f"column_{index + 1}" for index in range(original_width, maximum_width))]
        with repaired_path.open("r", encoding="utf-8", newline="") as input_stream, \
                normalized_path.open("w", encoding="utf-8", newline="") as output_stream:
            reader = csv.reader(input_stream, delimiter=delimiter, strict=True)
            writer = csv.writer(output_stream, delimiter=delimiter, lineterminator="\n")
            next(reader, None)
            writer.writerow(expanded_header)
            for row in reader:
                if row:
                    writer.writerow([*row, *([""] * (maximum_width - len(row)))])
        repaired_path.unlink(missing_ok=True)
        repaired_path = normalized_path
    elif header_offset == 0 and encoding.casefold().replace("_", "-") in {"utf-8", "utf-8-sig"} and repaired_quotes == 0:
        repaired_path.unlink(missing_ok=True)
        repaired_path = source

    return repaired_path, {
        "encoding": encoding,
        "delimiter": delimiter,
        "rows": row_count,
        "data_rows": data_rows,
        "columns": maximum_width,
        "repaired_quotes": repaired_quotes,
        "ragged_rows_normalized": ragged_rows,
        "skipped_banner_lines": header_offset,
    }


def _ensure_utf8_text(path: Path, staging: Path) -> Path:
    """Return a path DuckDB can read as UTF-8.

    DuckDB's CSV reader is strict UTF-8 and raises InvalidInputException on cp1252 /
    latin-1 / UTF-16 files (e.g. Northwind's customers.csv). Files that are already valid
    UTF-8 without leading banner rows are used in place; anything else is streamed into
    a UTF-8 copy in ``staging``. Line endings are preserved byte-for-byte (newline="").
    """
    target, report = preflight_csv(path, staging)
    source = Path(path)
    encoding = str(report.get("encoding") or "").casefold().replace("_", "-")
    if (
        target != source
        and encoding not in {"utf-8", "utf-8-sig"}
        and not report.get("ragged_rows_normalized")
        and not report.get("repaired_quotes")
        and not report.get("skipped_banner_lines")
    ):
        utf8_target = Path(staging) / f"{safe_name(source.stem)}_{_staging_token(source)}_utf8{source.suffix.lower()}"
        target.replace(utf8_target)
        return utf8_target
    return target


def expand_sources(
    files: list[Path],
    staging: Path,
    allow_pickle: bool = False,
    *,
    include_metadata: bool = False,
) -> list[tuple[Any, ...]]:
    """Return source tuples for the DuckDB loader.

    The default three-value tuple API is retained for callers that only need a
    table name, path, and reader kind.  Ingestion orchestration can request a
    fourth metadata value to preserve workbook and sheet provenance.
    """
    staging.mkdir(parents=True, exist_ok=True)
    sources: list[tuple[Any, ...]] = []

    def append_converted(
        converted: list[tuple[Any, ...]],
        source_kind: str,
        *,
        cache_key: str | None = None,
        reader_kind: str = "csv",
    ) -> None:
        for item in converted:
            name, target = item[:2]
            metadata = dict(item[2]) if len(item) > 2 else {"source_file": str(path), "source_kind": source_kind}
            if cache_key:
                metadata["_excel_cache_sha256"] = cache_key
            entry = (name, target, reader_kind)
            sources.append((*entry, metadata) if include_metadata else entry)

    for path in files:
        suffix = path.suffix.lower()
        pickle_enabled = os.getenv("DATAPILOT_ALLOW_PICKLE", "").strip().casefold() in {"1", "true", "yes"}
        if suffix == ".zip":
            extracted = _extract_zip_sources(path, staging)
            if not extracted:
                if len(files) == 1:
                    raise ValueError(f"ZIP archive {path.name} contains no supported data files.")
                continue
            archive_root = staging / "archives" / f"{safe_name(path.stem)}_{_staging_token(path)}"
            expanded = expand_sources(
                extracted,
                staging / "archive_readers" / f"{safe_name(path.stem)}_{_staging_token(path)}",
                allow_pickle=allow_pickle,
                include_metadata=include_metadata,
            )
            if include_metadata:
                for name, source_path, reader_kind, metadata in expanded:
                    member_source = Path(str(metadata.get("source_file") or source_path))
                    archive_member = member_source.relative_to(archive_root).as_posix()
                    archive_metadata = {
                        **metadata,
                        "source_file": str(path),
                        "source_kind": "zip_member",
                        "archive_member": archive_member,
                    }
                    sources.append((name, source_path, reader_kind, archive_metadata))
            else:
                sources.extend(expanded)
            continue
        if suffix in PICKLE_FORMATS and not pickle_enabled:
            raise ValueError(
                f"{path.name} is a pickle file. Pickle can execute code while "
                "loading. Set DATAPILOT_ALLOW_PICKLE=true on the server only "
                "when every input pickle is trusted."
            )

        if suffix in {".xlsx", ".xlsm"}:
            cache_key = excel_cache_key(path)
            cached_sheets = read_workbook_cache(path, cache_key)
            if cached_sheets is not None:
                for item in cached_sheets:
                    name = safe_name(f"{path.stem}_{item['sheet_name']}")
                    target = Path(item["file"])
                    metadata = {
                        "source_file": str(path),
                        "sheet_name": item["sheet_name"],
                        "source_kind": "excel",
                    }
                    entry = (name, target, "parquet")
                    sources.append((*entry, metadata) if include_metadata else entry)
            else:
                converted = _excel_xlsx_to_csv(path, staging, include_metadata=include_metadata)
                append_converted(converted, "excel", cache_key=cache_key)
        elif suffix == ".xls":
            converted = _excel_xls_to_csv(path, staging, include_metadata=include_metadata)
            append_converted(converted, "excel")
        elif suffix in {".sqlite", ".db"}:
            converted = _sqlite_tables_to_csv(path, staging, path.stem)
            append_converted(converted, "database_table")
        elif suffix == ".sql":
            converted = _sql_dump_to_sqlite(path, staging)
            append_converted(converted, "sql_table")
        elif suffix in {
            ".feather", ".orc", ".sav", ".sas7bdat",
            ".dta", ".pkl", ".pickle", ".xml",
        }:
            converted = _convert_tabular_file(path, staging)
            append_converted(converted, suffix[1:])
        elif suffix in {".csv", ".tsv", ".txt"}:
            item = (safe_name(path.stem), _ensure_utf8_text(path, staging), suffix[1:])
            sources.append((*item, {"source_file": str(path), "source_kind": suffix[1:]}) if include_metadata else item)
        elif suffix in {".json", ".jsonl", ".parquet"}:
            item = (safe_name(path.stem), path, suffix[1:])
            sources.append((*item, {"source_file": str(path), "source_kind": suffix[1:]}) if include_metadata else item)
        else:
            raise ValueError(f"Unsupported input extension: {path.suffix}")

    return sources
