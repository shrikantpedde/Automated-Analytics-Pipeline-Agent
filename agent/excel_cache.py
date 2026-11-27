"""Content-addressed cache for parsed Excel intermediates."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any


EXCEL_CACHE_LOCK = threading.RLock()
EXCEL_CACHE_VERSION = 1


def excel_cache_root() -> Path:
    configured = os.environ.get("DATAPILOT_EXCEL_CACHE_DIR", "").strip()
    root = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[1] / "work" / "excel_cache"
    return root.resolve()


def excel_content_hash(path: str | Path) -> str:
    """Hash the complete workbook so changed content never reuses stale tables."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def workbook_cache_directory(content_hash: str) -> Path:
    if len(content_hash) != 64 or any(char not in "0123456789abcdef" for char in content_hash.casefold()):
        raise ValueError("Invalid Excel cache content hash.")
    return excel_cache_root() / content_hash.casefold()


def read_workbook_cache(path: str | Path, content_hash: str | None = None) -> list[dict[str, str]] | None:
    """Return valid per-sheet Parquet entries or None for a cache miss."""
    source = Path(path)
    digest = content_hash or excel_content_hash(source)
    cache_dir = workbook_cache_directory(digest)
    manifest_path = cache_dir / "manifest.json"
    try:
        if cache_dir.is_symlink() or manifest_path.is_symlink():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return None
        sheets = manifest.get("sheets")
        if manifest.get("version") != EXCEL_CACHE_VERSION or manifest.get("sha256") != digest or not isinstance(sheets, list) or not sheets:
            return None
        result: list[dict[str, str]] = []
        for item in sheets:
            if not isinstance(item, dict):
                return None
            sheet_name = item.get("sheet_name")
            filename = item.get("file")
            if not isinstance(sheet_name, str) or not isinstance(filename, str) or Path(filename).name != filename:
                return None
            cached_file = cache_dir / filename
            if cached_file.is_symlink() or not cached_file.is_file() or cached_file.resolve().parent != cache_dir.resolve():
                return None
            result.append({"sheet_name": sheet_name, "file": str(cached_file)})
        return result
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def write_workbook_cache_manifest(
    content_hash: str,
    sheets: list[dict[str, str]],
) -> None:
    """Publish a manifest only after every converted sheet Parquet is complete."""
    cache_dir = workbook_cache_directory(content_hash)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cache_dir, 0o700)
    except OSError:
        pass
    payload: dict[str, Any] = {
        "version": EXCEL_CACHE_VERSION,
        "sha256": content_hash,
        "sheets": sheets,
    }
    with EXCEL_CACHE_LOCK:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", prefix="manifest-", suffix=".tmp",
            dir=cache_dir, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, cache_dir / "manifest.json")


def pandas_sheet_cache_path(path: str | Path, sheet: str | int | None = None) -> Path:
    """Path for the single-sheet DataFrame cache used by the legacy loader."""
    selection = 0 if sheet is None else sheet
    selector_hash = hashlib.sha256(str(selection).encode("utf-8")).hexdigest()[:16]
    return excel_cache_root() / "pandas" / excel_content_hash(path) / f"sheet_{selector_hash}.parquet"


def temporary_parquet_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    return target.with_name(f".{target.stem}.{os.getpid()}.{threading.get_ident()}.tmp.parquet")


def publish_cached_file(temporary: Path, target: Path) -> None:
    os.replace(temporary, target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
