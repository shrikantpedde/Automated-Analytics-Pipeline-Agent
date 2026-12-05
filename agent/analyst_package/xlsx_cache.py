"""Write cached results into formula cells so non-recalculating viewers never show blanks.

openpyxl stores formulas without a cached ``<v>`` value. Excel recomputes on open, but Quick Look, Google Drive
preview, Python ``data_only`` readers and most mobile viewers show an empty cell. This module post-processes the saved
XLSX:

1. values registered at formula-creation time (``register_cached``) are written straight into the sheet XML - no
   external tool and exactly the number the formula evaluates to;
2. any formula that still has no value is evaluated by headless LibreOffice when it is installed
   (``DATAPILOT_WORKBOOK_RECALC=0`` disables this); if LibreOffice is missing the file is left as saved and the
   result says so, instead of failing the package.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree

log = logging.getLogger(__name__)
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS = {"m": _MAIN}


def register_cached(ws: Any, coordinate: str, value: Any) -> None:
    """Remember the value a formula cell evaluates to (keyed by sheet title + coordinate)."""
    registry = ws.parent.__dict__.setdefault("_dp_cached", {})
    registry[(ws.title, coordinate)] = value


def registry_for(wb: Any) -> dict[tuple[str, str], Any]:
    return dict(wb.__dict__.get("_dp_cached", {}))


def _sheet_parts(files: dict[str, bytes]) -> dict[str, str]:
    workbook = etree.fromstring(files["xl/workbook.xml"])
    rels = etree.fromstring(files["xl/_rels/workbook.xml.rels"])
    targets = {rel.get("Id"): rel.get("Target") for rel in rels}
    parts: dict[str, str] = {}
    for sheet in workbook.find("m:sheets", _NS):
        target = targets.get(sheet.get(f"{{{_REL}}}id"), "")
        parts[sheet.get("name")] = target.lstrip("/") if target.startswith("/") else "xl/" + target
    return parts


def _set_value(cell: Any, value: Any) -> bool:
    if value is None:
        return False
    for child in cell.findall("m:v", _NS):
        cell.remove(child)
    v = etree.SubElement(cell, f"{{{_MAIN}}}v")
    if isinstance(value, bool):
        cell.set("t", "b")
        v.text = "1" if value else "0"
    elif isinstance(value, (int, float)):
        if value != value or value in (float("inf"), float("-inf")):
            cell.remove(v)
            return False
        cell.attrib.pop("t", None)
        v.text = repr(float(value)) if isinstance(value, float) else str(value)
    else:
        text = str(value)
        if text.startswith("#"):
            cell.set("t", "e")
        else:
            cell.set("t", "str")
        v.text = text
    return True


def _inject(path: Path, values: dict[tuple[str, str], Any]) -> tuple[int, list[tuple[str, str]]]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        files = {name: archive.read(name) for name in names}
    parts = _sheet_parts(files)
    written, missing = 0, []
    for sheet_name, part in parts.items():
        if part not in files:
            continue
        tree = etree.fromstring(files[part])
        changed = False
        for cell in tree.iter(f"{{{_MAIN}}}c"):
            if cell.find("m:f", _NS) is None:
                continue
            key = (sheet_name, cell.get("r"))
            if _set_value(cell, values.get(key)):
                written += 1
                changed = True
            else:
                missing.append(key)
        if changed:
            files[part] = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        for name in names:
            out.writestr(name, files[name])
    tmp.replace(path)
    return written, missing


def _libreoffice_values(path: Path, wanted: list[tuple[str, str]]) -> dict[tuple[str, str], Any]:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return {}
    import openpyxl
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run([soffice, "--headless", "--calc", "--convert-to", "xlsx", "--outdir", tmp, str(path)],
                           capture_output=True, timeout=180, check=False)
            recalculated = Path(tmp) / path.name
            if not recalculated.is_file():
                return {}
            book = openpyxl.load_workbook(recalculated, data_only=True, read_only=False)
            return {(sheet, coord): book[sheet][coord].value for sheet, coord in wanted if sheet in book.sheetnames}
        except Exception:  # pragma: no cover - the recalculation path must never break package creation
            log.exception("LibreOffice recalculation failed")
            return {}


def add_cached_values(
    path: Path,
    registry: dict[tuple[str, str], Any],
    *,
    recalculate: bool = True,
) -> dict[str, Any]:
    """Fill every formula cell's cached value. Returns {formulas, cached, recalculated, unresolved, method}."""
    path = Path(path)
    written, missing = _inject(path, registry)
    recalculated = 0
    method = "registered values"
    if recalculate and missing and os.getenv("DATAPILOT_WORKBOOK_RECALC", "1").strip().lower() not in {"0", "false", "no"}:
        values = _libreoffice_values(path, missing)
        if values:
            extra, missing = _inject(path, {**registry, **values})
            recalculated = max(0, extra - written)
            written = extra
            method = "registered values + LibreOffice recalculation"
    return {"formulas": written + len(missing), "cached": written, "recalculated": recalculated,
            "unresolved": len(missing), "method": method}
