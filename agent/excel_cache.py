"""Content-addressed cache for parsed Excel intermediates."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any


EXCEL_CACHE_LOCK = threading.RLock()
EXCEL_CACHE_VERSION = 2
DEFAULT_EXCEL_CACHE_MAX_BYTES = 512 * 1024 * 1024
_HASH_DIRECTORY = re.compile(r"^[0-9a-f]{64}$")
logger = logging.getLogger(__name__)


def excel_cache_root() -> Path:
    configured = os.environ.get("DATAPILOT_EXCEL_CACHE_DIR", "").strip()
    root = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[1] / "work" / "excel_cache"
    return root.resolve()


def _cache_limit_bytes() -> int:
    raw_limit = os.environ.get("DATAPILOT_EXCEL_CACHE_MAX_BYTES", "").strip()
    if not raw_limit:
        return DEFAULT_EXCEL_CACHE_MAX_BYTES
    try:
        limit = int(raw_limit)
    except ValueError:
        logger.warning("Ignoring invalid DATAPILOT_EXCEL_CACHE_MAX_BYTES; using the 512 MiB default.")
        return DEFAULT_EXCEL_CACHE_MAX_BYTES
    if limit < 1:
        logger.warning("Ignoring DATAPILOT_EXCEL_CACHE_MAX_BYTES values below 1.")
        return DEFAULT_EXCEL_CACHE_MAX_BYTES
    return limit


def _cache_tree_size(path: Path) -> int:
    total = 0
    for current, directories, files in os.walk(path, followlinks=False):
        current_path = Path(current)
        directories[:] = [
            name for name in directories
            if not (current_path / name).is_symlink()
        ]
        for name in files:
            item = current_path / name
            try:
                if not item.is_symlink() and item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    return total


def _cache_directories(root: Path) -> list[Path]:
    candidates: list[Path] = []
    try:
        for entry in root.iterdir():
            if entry.name == "pandas":
                if entry.is_symlink() or not entry.is_dir():
                    continue
                for child in entry.iterdir():
                    if child.is_symlink() or not child.is_dir():
                        continue
                    if _HASH_DIRECTORY.fullmatch(child.name):
                        candidates.append(child)  # legacy pre-v2 pandas cache
                    elif child.name == "v2":
                        candidates.extend(
                            cache for cache in child.iterdir()
                            if not cache.is_symlink()
                            and cache.is_dir()
                            and _HASH_DIRECTORY.fullmatch(cache.name)
                        )
            elif _HASH_DIRECTORY.fullmatch(entry.name) and not entry.is_symlink() and entry.is_dir():
                candidates.append(entry)
    except OSError:
        logger.warning("Could not enumerate Excel cache entries under %s", root)
    return candidates


def _touch_cache_entry(path: Path) -> None:
    try:
        if path.is_symlink():
            return
        now = time.time()
        os.utime(path, (now, now))
    except (NotImplementedError, OSError):
        pass


def prune_excel_cache(max_bytes: int | None = None) -> int:
    """Evict least-recently-used recognized cache entries until the size cap is met."""
    root = excel_cache_root()
    if root.is_symlink() or not root.is_dir():
        return 0
    limit = _cache_limit_bytes() if max_bytes is None else max(1, int(max_bytes))
    with EXCEL_CACHE_LOCK:
        entries: list[tuple[int, int, Path]] = []
        total_size = 0
        for path in _cache_directories(root):
            try:
                resolved = path.resolve()
                if resolved.parent == root.resolve() and path.parent == root:
                    pass
                elif not (root.resolve() in resolved.parents):
                    continue
                size = _cache_tree_size(path)
                total_size += size
                entries.append((path.stat().st_mtime_ns, size, path))
            except OSError:
                continue

        removed_size = 0
        for _, size, path in sorted(entries, key=lambda item: item[0]):
            if total_size <= limit:
                break
            try:
                if path.is_symlink() or not path.is_dir():
                    continue
                shutil.rmtree(path)
                total_size -= size
                removed_size += size
            except OSError:
                logger.warning("Could not evict Excel cache entry %s", path)

        pandas_root = root / "pandas"
        for candidate in (pandas_root / "v2", pandas_root):
            try:
                candidate.rmdir()
            except OSError:
                pass
        return removed_size


def excel_content_hash(path: str | Path) -> str:
    """Hash the complete workbook so changed content never reuses stale tables."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def excel_cache_key(path: str | Path) -> str:
    """Key parsed sheets by both workbook content and its filesystem revision."""
    source = Path(path)
    content_hash = excel_content_hash(source)
    modified_ns = source.stat().st_mtime_ns
    return hashlib.sha256(f"{content_hash}:{modified_ns}".encode("ascii")).hexdigest()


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
        _touch_cache_entry(cache_dir)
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
    _touch_cache_entry(cache_dir)
    prune_excel_cache()


def pandas_sheet_cache_path(path: str | Path, sheet: str | int | None = None) -> Path:
    """Path for the single-sheet DataFrame cache used by the legacy loader."""
    selection = 0 if sheet is None else sheet
    selector_hash = hashlib.sha256(str(selection).encode("utf-8")).hexdigest()[:16]
    cache_dir = excel_cache_root() / "pandas" / "v2" / excel_content_hash(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _touch_cache_entry(cache_dir)
    return cache_dir / f"sheet_{selector_hash}.parquet"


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
    _touch_cache_entry(target.parent)
