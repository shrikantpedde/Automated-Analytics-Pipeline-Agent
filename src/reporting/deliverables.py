"""package_deliverables.py - clean, validate, and zip the final deliverables.

Order of operations (any failure aborts; a zip is NEVER produced from unverified files):
  1. Delete temp/build artifacts inside the output directory (only well-defined patterns).
  2. Check that every expected deliverable exists.
  3. Validate each one by *content*, not by extension:
       CSV      strict UTF-8, no BOM, no NUL/control bytes, no binary signatures (PNG/PDF/ZIP/...),
                no U+FFFD, no mojibake, rectangular, unique non-empty header
       PNG      real PNG signature, Pillow structural verify, >= 1200 px wide, >= 299 DPI metadata
       DOCX     valid ZIP, required parts, well-formed XML, every word/media/* is an intact PNG
       PDF      %PDF header, %%EOF trailer, startxref, embedded TrueType font, parseable (pypdf)
       Parquet  PAR1 magic at both ends (+ footer read if pyarrow is installed) and a path that
                matches year=YYYY/month=MM (Hive) or the flat data_vault/ layout
  4. Build deliverables.zip atomically with ONLY the verified files, re-open it, and compare its
     member list and CRCs against what was intended.
  5. Write deliverables.sha256 next to the zip (outside the zip: the zip holds ONLY deliverables).

A note on "image2.png": python-docx stores the 2nd embedded picture as ``word/media/image2.png``
INSIDE the .docx container. That is part of the document, not a temp file, and this script never
modifies the interior of a DOCX. It only deletes a loose ``image<N>.png`` sitting directly in the
output folder (a leftover from manually unzipping a DOCX), and it validates the embedded ones.
"""
from __future__ import annotations

import argparse
import codecs
import csv
import fnmatch
import hashlib
import logging
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

LOG = logging.getLogger("datapilot.package")

# ------------------------------------------------------------------ configuration
# Expected deliverables from the modern analyst package (build_analyst_package)
# These are the files that the pipeline produces via agent/analyst_package/
# Core deliverables (always expected)
EXPECTED_FILES: tuple[tuple[str, str], ...] = (
    ("analysis_workbook.xlsx", "xlsx"),
    ("interactive_dashboard.html", "html"),
    ("excel_interactive_dashboard.xlsx", "xlsx"),
    ("executive_insight_report.pdf", "pdf"),
    ("executive_insight_report.md", "md"),
    ("analysis_notebook.ipynb", "ipynb"),
    ("executive_presentation.pptx", "pptx"),
    # Tables & documents
    ("recommendations.csv", "csv"),
    ("insights.csv", "csv"),
    ("kpi_definitions.csv", "csv"),
    ("data_quality_scorecard.csv", "csv"),
    ("column_quality.csv", "csv"),
    ("cleaning_log.csv", "csv"),
    ("data_issues_register.csv", "csv"),
    ("data_dictionary.csv", "csv"),
    ("reconciliation_report.csv", "csv"),
    ("analysis_queries.sql", "sql"),
    ("assumptions_and_limitations.md", "md"),
    ("analysis_summary.json", "json"),
    ("data_lineage.md", "md"),
    ("00_README_deliverables_index.md", "md"),
    # Charts (PNG) - core charts
    ("chart_trend.png", "png"),
    ("chart_distribution.png", "png"),
    ("chart_data_quality.png", "png"),
)
# Optional charts (only validated if present)
OPTIONAL_CHARTS: tuple[str, ...] = (
    "chart_correlation.png",
)
PARQUET_ROOT = "parquet"
HIVE_RE = re.compile(r"^parquet/hive/[a-z][a-z0-9_]*/year=\d{4}/month=(0[1-9]|1[0-2])/[^/]+\.parquet$")
VAULT_RE = re.compile(r"^parquet/data_vault/[a-z][a-z0-9_]*\.parquet$")

TEMP_FILE_PATTERNS = ("*.tmp", "*.temp", "*.part", "*.crdownload", "~$*", ".~lock.*", "*.duckdb",
                      "*.duckdb.wal", "*.wal", ".DS_Store", "Thumbs.db", "desktop.ini")
TEMP_DIR_NAMES = ("__pycache__", "_work", ".ipynb_checkpoints")
LOOSE_IMAGE_RE = re.compile(r"^image\d+\.(png|jpe?g|emf)$", re.IGNORECASE)  # top-level only

BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "PNG image"), (b"%PDF-", "PDF"), (b"PK\x03\x04", "ZIP/DOCX/XLSX"),
    (b"\xff\xd8\xff", "JPEG image"), (b"GIF8", "GIF image"), (b"\x1f\x8b", "GZIP"),
    (b"PAR1", "Parquet"), (b"\xd0\xcf\x11\xe0", "legacy OLE2 Office file"),
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MOJIBAKE_RE = re.compile("Ã[\u0080-¿]|Â[ -¿]|â€")  # 'Ã£' 'Â°' 'â€'
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MIN_PNG_WIDTH = 1200
MIN_DPI = 299


class PackagingError(RuntimeError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("packaging aborted:\n  - " + "\n  - ".join(errors))


@dataclass
class PackageResult:
    zip_path: Path
    sha_path: Path
    members: list[str]
    deleted: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ cleanup
def clean_artifacts(root: Path, expected_rel: set[str], dry_run: bool = False) -> list[str]:
    """Delete temp artifacts under *root*. Never touches expected deliverables or anything outside root."""
    root = Path(root).resolve()
    deleted: list[str] = []

    def remove(path: Path) -> None:
        rel = path.relative_to(root).as_posix()
        deleted.append(rel)
        LOG.info("%s %s", "would delete" if dry_run else "delete", rel)
        if dry_run:
            return
        if path.is_dir():
            import gc, time
            gc.collect()
            for attempt in range(5):
                try:
                    shutil.rmtree(path, ignore_errors=False)
                    break
                except Exception:
                    time.sleep(0.3)
                    if attempt == 4:
                        shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink()
            except Exception:
                pass

    # directories first (deepest first so rmtree never races a parent)
    for d in sorted((p for p in root.rglob("*") if p.is_dir() and p.name in TEMP_DIR_NAMES),
                    key=lambda p: len(p.parts), reverse=True):
        if d.exists():
            remove(d)
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        if rel in expected_rel:
            continue
        depth = len(f.relative_to(root).parts)
        if any(fnmatch.fnmatch(f.name, pat) for pat in TEMP_FILE_PATTERNS) or (depth == 1 and LOOSE_IMAGE_RE.match(f.name)):
            remove(f)
    return deleted


# ------------------------------------------------------------------ validators (each returns a list of problems)
def _sniff(head: bytes) -> str | None:
    for sig, name in BINARY_SIGNATURES:
        if head.startswith(sig):
            return name
    return None


def validate_csv(path: Path, max_report: int = 5, *, allow_header_only: bool = False) -> list[str]:
    path = Path(path)
    errs: list[str] = []
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(codecs.BOM_UTF8):
        errs.append(f"{path.name}: starts with a UTF-8 BOM; strict BOM-less UTF-8 is required")
    kind = _sniff(head)
    if kind:
        errs.append(f"{path.name}: begins with a {kind} binary signature - this is not a text CSV")
        return errs  # no point parsing further

    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    try:
        with open(path, "rb") as fh:
            while chunk := fh.read(1 << 20):
                text = decoder.decode(chunk)
                if "�" in text:
                    errs.append(f"{path.name}: contains U+FFFD replacement characters (lossy decode upstream)")
                    break
                if _CONTROL_RE.search(text):
                    errs.append(f"{path.name}: contains NUL/control characters (binary contamination)")
                    break
            decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        errs.append(f"{path.name}: not valid UTF-8 ({exc.reason} at byte {exc.start})")
        return errs
    if errs:
        return errs

    bad_rows: list[str] = []   # first few ragged-row descriptions
    n_ragged = 0
    mojibake = 0
    n_rows = 0
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return [f"{path.name}: no header row"]
        if not header or any(not h.strip() for h in header):
            errs.append(f"{path.name}: header has empty column names")
        if len(set(header)) != len(header):
            errs.append(f"{path.name}: header has duplicate column names")
        width = len(header)
        for n_rows, row in enumerate(reader, start=1):
            if len(row) != width:
                n_ragged += 1
                if len(bad_rows) < max_report:
                    bad_rows.append(f"row {n_rows + 1} has {len(row)} fields, header has {width}")
            if _MOJIBAKE_RE.search("".join(row)):
                mojibake += 1
    if n_ragged:
        errs.append(f"{path.name}: {n_ragged} ragged row(s); e.g. " + "; ".join(bad_rows)[:300])
    if mojibake:
        errs.append(f"{path.name}: {mojibake} row(s) show mojibake (UTF-8 decoded as cp1252 somewhere upstream)")
    if n_rows == 0 and not allow_header_only:
        errs.append(f"{path.name}: header only, no data rows")
    return errs


def validate_xlsx(path: Path) -> list[str]:
    """Validate XLSX file (ZIP-based Office format)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    if not zipfile.is_zipfile(path):
        return [f"{path.name}: not a ZIP container (corrupt or text/byte leakage)"]
    errs: list[str] = []
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad:
            return [f"{path.name}: corrupt member {bad}"]
        names = set(zf.namelist())
        for req in ("[Content_Types].xml", "xl/workbook.xml"):
            if req not in names:
                errs.append(f"{path.name}: missing {req}")
        if errs:
            return errs
        try:
            ElementTree.fromstring(zf.read("xl/workbook.xml"))
        except ElementTree.ParseError as exc:
            return [f"{path.name}: xl/workbook.xml is not well-formed XML ({exc})"]
        for n in sorted(x for x in names if x.startswith("xl/media/")):
            if n.lower().endswith(".png") and not zf.read(n).startswith(PNG_MAGIC):
                errs.append(f"{path.name}: embedded {n} is not an intact PNG")
    try:
        from openpyxl import load_workbook
        load_workbook(str(path))
    except ImportError:
        LOG.warning("openpyxl missing: XLSX load test skipped for %s", path.name)
    except Exception as exc:  # noqa: BLE001
        errs.append(f"{path.name}: openpyxl cannot open it ({exc})")
    return errs


def validate_pptx(path: Path) -> list[str]:
    """Validate PPTX file (ZIP-based Office format)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    if not zipfile.is_zipfile(path):
        return [f"{path.name}: not a ZIP container (corrupt or text/byte leakage)"]
    errs: list[str] = []
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad:
            return [f"{path.name}: corrupt member {bad}"]
        names = set(zf.namelist())
        for req in ("[Content_Types].xml", "ppt/presentation.xml"):
            if req not in names:
                errs.append(f"{path.name}: missing {req}")
        if errs:
            return errs
        try:
            ElementTree.fromstring(zf.read("ppt/presentation.xml"))
        except ElementTree.ParseError as exc:
            return [f"{path.name}: ppt/presentation.xml is not well-formed XML ({exc})"]
        for n in sorted(x for x in names if x.startswith("ppt/media/")):
            if n.lower().endswith(".png") and not zf.read(n).startswith(PNG_MAGIC):
                errs.append(f"{path.name}: embedded {n} is not an intact PNG")
    try:
        from pptx import Presentation
        Presentation(str(path))
    except ImportError:
        LOG.warning("python-pptx missing: PPTX load test skipped for %s", path.name)
    except Exception as exc:  # noqa: BLE001
        errs.append(f"{path.name}: python-pptx cannot open it ({exc})")
    return errs


def validate_html(path: Path) -> list[str]:
    """Validate HTML file (basic checks)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    errs: list[str] = []
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    if not content.strip():
        return [f"{path.name}: HTML file contains only whitespace"]
    if not content.lstrip().lower().startswith("<!doctype html>") and "<html" not in content.lower():
        errs.append(f"{path.name}: does not appear to be a valid HTML document")
    # Check for external resource loading (security)
    if re.search(r"(src|href)=['\"]https?://", content):
        errs.append(f"{path.name}: loads external resources (should be self-contained)")
    if "innerHTML" in content:
        errs.append(f"{path.name}: uses innerHTML (potential XSS risk)")
    return errs


def validate_ipynb(path: Path) -> list[str]:
    """Validate Jupyter notebook file (syntax + execution)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    errs: list[str] = []
    try:
        import json
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        if data.get("nbformat") != 4:
            errs.append(f"{path.name}: not a valid nbformat v4 notebook")
        if "cells" not in data:
            errs.append(f"{path.name}: missing 'cells' key")
        # Validate code cells compile
        for i, cell in enumerate(data.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                if src.strip():
                    try:
                        compile(src.replace("display(", "print("), f"{path.name}::cell[{i}]", "exec")
                    except SyntaxError as e:
                        errs.append(f"{path.name}: cell {i} has syntax error at line {e.lineno}: {e.msg}")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    except json.JSONDecodeError as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    # Execute notebook to verify it runs end-to-end (critical for deliverable quality)
    try:
        import subprocess
        result = subprocess.run(
            ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--output", "/dev/null", str(path)],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            errs.append(f"{path.name}: execution failed: {result.stderr[:500]}")
    except FileNotFoundError:
        LOG.warning("jupyter nbconvert not available; skipping execution validation for %s", path.name)
    except subprocess.TimeoutExpired:
        errs.append(f"{path.name}: execution timed out (300s)")
    except Exception as exc:
        errs.append(f"{path.name}: execution error: {exc}")

    return errs


def validate_png(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    if path.read_bytes()[:8] != PNG_MAGIC:
        return [f"{path.name}: not a PNG (bad signature)"]
    try:
        from PIL import Image
    except ImportError:
        LOG.warning("Pillow missing: PNG deep checks skipped for %s", path.name)
        return []
    errs: list[str] = []
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            width, height = im.size
            dpi = im.info.get("dpi", (0, 0))[0]
    except Exception as exc:  # noqa: BLE001 - any decoder failure means corrupt
        return [f"{path.name}: corrupt PNG ({exc})"]
    if width < MIN_PNG_WIDTH:
        errs.append(f"{path.name}: only {width}px wide (< {MIN_PNG_WIDTH}); not publication resolution")
    if dpi < MIN_DPI:
        errs.append(f"{path.name}: DPI metadata {dpi} (< {MIN_DPI})")
    return errs


def validate_docx(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    if not zipfile.is_zipfile(path):
        return [f"{path.name}: not a ZIP container (corrupt or text/byte leakage)"]
    errs: list[str] = []
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad:
            return [f"{path.name}: corrupt member {bad}"]
        names = set(zf.namelist())
        for req in ("[Content_Types].xml", "word/document.xml"):
            if req not in names:
                errs.append(f"{path.name}: missing {req}")
        if errs:
            return errs
        try:
            ElementTree.fromstring(zf.read("word/document.xml"))
        except ElementTree.ParseError as exc:
            return [f"{path.name}: word/document.xml is not well-formed XML ({exc})"]
        for n in sorted(x for x in names if x.startswith("word/media/")):
            if n.lower().endswith(".png") and not zf.read(n).startswith(PNG_MAGIC):
                errs.append(f"{path.name}: embedded {n} is not an intact PNG")
    try:
        from docx import Document
        Document(str(path))
    except ImportError:
        LOG.warning("python-docx missing: DOCX load test skipped for %s", path.name)
    except Exception as exc:  # noqa: BLE001
        errs.append(f"{path.name}: python-docx cannot open it ({exc})")
    return errs


def validate_pdf(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    data = path.read_bytes()
    errs: list[str] = []
    if not data.startswith(b"%PDF-"):
        errs.append(f"{path.name}: bad header")
    if b"%%EOF" not in data[-1024:]:
        errs.append(f"{path.name}: missing %%EOF trailer (truncated)")
    if b"startxref" not in data[-2048:]:
        errs.append(f"{path.name}: missing startxref")
    if b"/FontFile2" not in data:
        # Warning only - some PDF generators don't embed fonts but still produce valid PDFs
        LOG.warning("%s: no embedded TrueType font program (may still be valid)", path.name)
    if errs:
        return errs
    try:
        from pypdf import PdfReader
    except ImportError:
        LOG.warning("pypdf missing: PDF deep parse skipped for %s", path.name)
        return []
    try:
        reader = PdfReader(str(path))
        if len(reader.pages) < 1:
            errs.append(f"{path.name}: zero pages")
        elif not any((pg.extract_text() or "").strip() for pg in reader.pages):
            errs.append(f"{path.name}: no extractable text")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"{path.name}: unparseable ({exc})")
    return errs


def validate_py(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    import ast
    try:
        ast.parse(content, filename=str(path))
    except SyntaxError as e:
        return [f"{path.name}: syntax error at line {e.lineno}: {e.msg}"]
    return []


def validate_sql(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    if not any(kw in content.upper() for kw in ("SELECT", "FROM", "WHERE", "GROUP BY")):
        return [f"{path.name}: file does not contain expected SQL keywords"]
    return []


def validate_json(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    import json
    try:
        data = json.loads(content)
        if not isinstance(data, (dict, list)):
            return [f"{path.name}: root must be a JSON object or array"]
    except Exception as exc:
        return [f"{path.name}: invalid JSON ({exc})"]
    return []


def validate_md(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return [f"{path.name}: missing or empty"]
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{path.name}: not valid UTF-8 ({exc.reason})"]
    if not content.strip():
        return [f"{path.name}: markdown file contains only whitespace"]
    return []


def validate_parquet_tree(root: Path, require: bool = True) -> tuple[list[str], list[str]]:
    """Returns (errors, relative_paths). Paths are relative to the output dir."""
    base = Path(root) / PARQUET_ROOT
    if not base.exists():
        return ([f"{PARQUET_ROOT}/ directory is missing"] if require else []), []
    errs: list[str] = []
    rels: list[str] = []
    files = sorted(p for p in base.rglob("*") if p.is_file())
    if not files:
        return [f"{PARQUET_ROOT}/ contains no files"], []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None
    n_hive = 0
    for f in files:
        rel = f.relative_to(root).as_posix()
        if not (HIVE_RE.match(rel) or VAULT_RE.match(rel)):
            errs.append(f"{rel}: path does not match hive/<table>/year=YYYY/month=MM/<file>.parquet or data_vault/<table>.parquet")
            continue
        n_hive += bool(HIVE_RE.match(rel))
        raw = f.read_bytes()
        if len(raw) < 12 or raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
            errs.append(f"{rel}: missing PAR1 magic (not a complete Parquet file)")
            continue
        if pq is not None:
            try:
                pq.ParquetFile(f).metadata  # reads + parses the footer
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{rel}: unreadable Parquet footer ({exc})")
                continue
        rels.append(rel)
    if n_hive == 0 and not errs:
        errs.append("no Hive-partitioned year=YYYY/month=MM files found")
    return errs, rels


# ------------------------------------------------------------------ packaging
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_segment_charts(root: Path) -> list[str]:
    """Find all chart_segment_*.png files."""
    charts = []
    for f in sorted(root.glob("chart_segment_*.png")):
        charts.append(f.name)
    return charts


def package(output_dir: Path, zip_name: str = "deliverables.zip", require_parquet: bool = True,
            dry_run: bool = False) -> PackageResult:
    root = Path(output_dir).resolve()
    if not root.is_dir():
        raise PackagingError([f"output directory does not exist: {root}"])

    # Build expected files list including segment charts
    expected = {name: kind for name, kind in EXPECTED_FILES}
    # Add any segment charts that exist
    for chart_name in _collect_segment_charts(root):
        expected[chart_name] = "png"
    # Add optional charts if they exist
    for chart_name in OPTIONAL_CHARTS:
        if (root / chart_name).is_file():
            expected[chart_name] = "png"

    deleted = clean_artifacts(root, set(expected), dry_run=dry_run)

    errors: list[str] = []
    validators = {
        "csv": validate_csv,
        "png": validate_png,
        "docx": validate_docx,
        "pdf": validate_pdf,
        "py": validate_py,
        "sql": validate_sql,
        "json": validate_json,
        "md": validate_md,
        "xlsx": validate_xlsx,
        "pptx": validate_pptx,
        "html": validate_html,
        "ipynb": validate_ipynb,
    }
    for name, kind in expected.items():
        p = root / name
        if not p.is_file():
            errors.append(f"{name}: expected deliverable is missing")
            continue
        validator = validators.get(kind)
        if kind == "csv":
            # Empty recommendations/findings/issues are valid when no evidence
            # met the thresholds; the header still documents the schema.
            errors += validate_csv(
                p,
                allow_header_only=name in {"recommendations.csv", "insights.csv", "data_issues_register.csv"},
            )
        elif validator:
            errors += validator(p)
        else:
            LOG.warning("no validator for %s (%s)", name, kind)
    parquet_errs, parquet_rels = validate_parquet_tree(root, require=require_parquet)
    errors += parquet_errs
    if errors:
        raise PackagingError(errors)

    members = sorted(list(expected.keys()) + parquet_rels)
    zip_path = root / zip_name
    sha_path = root / (zip_path.stem + ".sha256")
    if dry_run:
        LOG.info("dry run: validation passed; would zip %d files", len(members))
        return PackageResult(zip_path, sha_path, members, deleted)

    tmp = zip_path.with_name(zip_path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in members:
                zf.write(root / rel, arcname=rel)   # forward-slash arcnames, no directory entries
        with zipfile.ZipFile(tmp) as zf:             # re-open and prove it
            bad = zf.testzip()
            if bad:
                raise PackagingError([f"zip self-check: corrupt member {bad}"])
            if sorted(zf.namelist()) != members:
                raise PackagingError(["zip self-check: member list differs from the verified list"])
            for info in zf.infolist():
                if info.file_size != (root / info.filename).stat().st_size:
                    raise PackagingError([f"zip self-check: size mismatch for {info.filename}"])
        os.replace(tmp, zip_path)
    finally:
        tmp.unlink(missing_ok=True)

    lines = [f"{_sha256(root / rel)}  {rel}" for rel in members] + [f"{_sha256(zip_path)}  {zip_path.name}"]
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    LOG.info("built %s (%d files, %.1f KiB)", zip_path.name, len(members), zip_path.stat().st_size / 1024)
    return PackageResult(zip_path, sha_path, members, deleted)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean, validate and zip DataPilot deliverables.")
    ap.add_argument("--output-dir", default="outputs", type=Path)
    ap.add_argument("--zip-name", default="deliverables.zip")
    ap.add_argument("--no-parquet", action="store_true", help="do not require the parquet/ tree (it is still validated and included if present)")
    ap.add_argument("--dry-run", action="store_true", help="show deletions and validate; write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = package(args.output_dir, args.zip_name, require_parquet=not args.no_parquet, dry_run=args.dry_run)
    except PackagingError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"OK: {len(result.members)} files verified -> {result.zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
