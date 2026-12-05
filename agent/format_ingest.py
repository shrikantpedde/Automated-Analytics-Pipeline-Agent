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
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote

from .excel_warnings import suppress_openpyxl_extension_warnings
from .excel_cache import excel_cache_key, read_workbook_cache
from .ingest import detect_file_encoding


SUPPORTED_FORMATS = {
    ".csv", ".xlsx", ".xls", ".xlsm", ".tsv", ".json", ".jsonl",
    ".parquet", ".sqlite", ".db", ".sql", ".feather", ".orc",
    ".h5", ".hdf5", ".sav", ".sas7bdat", ".dta", ".pkl",
    ".pickle", ".txt", ".xml",
}
PICKLE_FORMATS = {".pkl", ".pickle"}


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


_EXCEL_FOOTER = re.compile(r"^(?:grand\s+)?(?:sub\s*total|total|note\s*:|source\s*:|footnote\s*:|disclaimer\s*:|prepared\b|generated\b)", re.I)


def _is_excel_footer(row: Iterable[Any]) -> bool:
    first = next((_cell_text(value) for value in row if _cell_text(value)), "")
    return bool(_EXCEL_FOOTER.search(first))


def csv_identifier_type_overrides(path: str | Path, delimiter: str) -> dict[str, str]:
    """Keep identifier-looking CSV headers as text so leading zeroes survive inference."""
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        headers = next(csv.reader(stream, delimiter=delimiter, quotechar='"'), [])

    overrides: dict[str, str] = {}
    preserved_tokens = {"zip", "postal", "postcode", "code", "account", "phone", "sku", "invoice"}
    entity_id_prefixes = ("customer", "order", "product", "user", "employee", "vendor", "record", "transaction", "invoice")
    for header in headers:
        name = str(header).strip()
        words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
        normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
        has_id = bool(words.intersection({"id", "identifier", "uuid", "guid"})) or normalized in {"id", "uuid", "guid"}
        has_compact_entity_id = any(normalized == f"{prefix}id" for prefix in entity_id_prefixes)
        if words.intersection(preserved_tokens) or has_id or has_compact_entity_id:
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


def _generic_hdf5_frames(path: Path) -> Iterator[tuple[str, Iterable[Any]]]:
    import h5py
    import pandas as pd

    found = False
    with h5py.File(path, "r") as hdf:
        datasets: list[tuple[str, Any]] = []

        def collect(name: str, node: Any) -> None:
            if isinstance(node, h5py.Dataset) and node.ndim in {1, 2}:
                datasets.append((name, node))

        hdf.visititems(collect)
        for name, dataset in datasets:
            found = True
            table_name = name.replace("/", "_")

            def chunks(dataset=dataset, table_name=table_name):
                for offset in range(0, dataset.shape[0], 100_000):
                    values = dataset[offset : offset + 100_000]
                    if dataset.dtype.names:
                        frame = pd.DataFrame.from_records(values)
                    elif dataset.ndim == 1:
                        frame = pd.DataFrame({table_name: values})
                    else:
                        raw_columns = dataset.attrs.get("columns")
                        if raw_columns is not None and len(raw_columns) == values.shape[1]:
                            columns = [
                                item.decode("utf-8") if isinstance(item, bytes) else str(item)
                                for item in raw_columns
                            ]
                        else:
                            columns = [f"column_{index + 1}" for index in range(values.shape[1])]
                        frame = pd.DataFrame(values, columns=columns)
                    yield frame

            yield table_name, chunks()

    if not found:
        raise ValueError(
            f"No one- or two-dimensional datasets found in HDF5 file {path.name}."
        )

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

    if suffix in {".h5", ".hdf5"}:
        import pandas as pd

        try:
            store = pd.HDFStore(path, mode="r")
        except Exception:
            yield from _generic_hdf5_frames(path)
            return
        with store:
            keys = store.keys()
            if not keys:
                store.close()
                yield from _generic_hdf5_frames(path)
                return
            for index, key in enumerate(keys, start=1):
                try:
                    frames = store.select(key, chunksize=100_000)
                except (TypeError, ValueError):
                    frames = (store.select(key),)
                yield f"{path.stem}_{key.strip('/') or index}", frames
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


def detect_delimiter(path: Path, candidates: tuple[str, ...] = (",", ";", "\t", "|")) -> str:
    """Pick the field delimiter of a UTF-8 text table by how consistently it splits rows.

    A hardcoded ``,`` turns every semicolon-separated export (the default of Excel in many
    locales) into a single giant column, so nothing downstream can clean or analyse it.
    Each candidate is scored on the first rows with the csv module (so quoted fields that
    contain the delimiter are respected): it must yield 2+ fields, and the same field count
    on at least 80% of rows. Ties keep the order of ``candidates``; no signal means ``,``.
    """
    limit = 256_000
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(limit)
    if len(sample) >= limit and "\n" in sample:
        sample = sample[: sample.rindex("\n")]  # drop a record cut in half by the read limit

    best, best_score = ",", 0.0
    for delimiter in candidates:
        try:
            rows = [r for r in csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter) if r][:300]
        except csv.Error:
            continue
        if len(rows) < 1:
            continue
        counts: dict[int, int] = {}
        for row in rows:
            counts[len(row)] = counts.get(len(row), 0) + 1
        modal_fields, modal_rows = max(counts.items(), key=lambda item: (item[1], item[0]))
        consistency = modal_rows / len(rows)
        if modal_fields >= 2 and consistency >= 0.8 and consistency > best_score:
            best, best_score = delimiter, consistency
    return best


def _ensure_utf8_text(path: Path, staging: Path) -> Path:
    """Return a path DuckDB can read as UTF-8.

    DuckDB's CSV reader is strict UTF-8 and raises InvalidInputException on cp1252 /
    latin-1 / UTF-16 files (e.g. Northwind's customers.csv). Files that are already valid
    UTF-8 are used in place; anything else is streamed into a UTF-8 copy in ``staging``.
    Line endings are preserved byte-for-byte (newline="").
    """
    encoding = detect_file_encoding(path)
    if encoding in {"utf-8", "utf-8-sig"}:  # DuckDB reads a UTF-8 BOM natively
        return path
    target = staging / f"{safe_name(path.stem)}_{_staging_token(path)}_utf8{path.suffix.lower()}"
    with path.open("r", encoding=encoding, newline="") as src, \
            target.open("w", encoding="utf-8", newline="") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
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
            ".feather", ".orc", ".h5", ".hdf5", ".sav", ".sas7bdat",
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
