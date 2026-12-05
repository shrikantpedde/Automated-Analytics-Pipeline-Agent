import json
import os
import time

from agent import excel_cache


def test_prune_excel_cache_evicts_oldest_entries_to_size_cap(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("DATAPILOT_EXCEL_CACHE_DIR", str(cache_root))

    oldest_hash = "1" * 64
    newest_hash = "2" * 64
    oldest = excel_cache.workbook_cache_directory(oldest_hash)
    newest = excel_cache.workbook_cache_directory(newest_hash)
    oldest.mkdir(parents=True)
    newest.mkdir(parents=True)
    (oldest / "sheet.parquet").write_bytes(b"o" * 6)
    (newest / "sheet.parquet").write_bytes(b"n" * 6)
    now = time.time()
    os.utime(oldest, (now - 60, now - 60))
    os.utime(newest, (now, now))

    removed = excel_cache.prune_excel_cache(max_bytes=6)

    assert removed == 6
    assert not oldest.exists()
    assert newest.exists()


def test_pandas_cache_path_is_versioned_by_schema(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    workbook = tmp_path / "source.xlsx"
    workbook.write_bytes(b"workbook contents")
    monkeypatch.setenv("DATAPILOT_EXCEL_CACHE_DIR", str(cache_root))

    path = excel_cache.pandas_sheet_cache_path(workbook, "Revenue")

    assert path.parts[-3] == "v2"
    assert path.parent.name == excel_cache.excel_content_hash(workbook)


def test_read_workbook_cache_rejects_previous_schema_version(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    source = tmp_path / "source.xlsx"
    source.write_bytes(b"workbook contents")
    monkeypatch.setenv("DATAPILOT_EXCEL_CACHE_DIR", str(cache_root))
    digest = excel_cache.excel_content_hash(source)
    cache_dir = excel_cache.workbook_cache_directory(digest)
    cache_dir.mkdir(parents=True)
    (cache_dir / "sheet.parquet").write_bytes(b"cached parquet")
    (cache_dir / "manifest.json").write_text(json.dumps({
        "version": 1,
        "sha256": digest,
        "sheets": [{"sheet_name": "Sheet1", "file": "sheet.parquet"}],
    }), encoding="utf-8")

    assert excel_cache.read_workbook_cache(source, digest) is None
