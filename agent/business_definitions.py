"""Explicit business definitions, data dictionary intake, and fail-closed defaults.

Allows operators to supply fiscal year start month, accounting basis, primary
date/grain/deduplication rules, currency override, ambiguous date preference,
SCD Type 2 active filtering, and column alias/role/unit mappings (for cryptic
ERP schemas such as ``Z_AMT_04``, ``KUNNR``, or ``BUKRS``). When skipped,
explicit safe defaults are persisted in ``business_definitions.json`` and
printed in all executive deliverables.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Mapping


MONTH_ABBR = (
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_MONTH_LOOKUP: dict[str, int] = {
    **{str(i): i for i in range(1, 13)},
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_VALID_ACCOUNTING_BASIS = {"auto", "accrual", "cash"}
_VALID_DATE_ORDERS = {"fail_closed", "DMY", "MDY"}
_VALID_DEDUP_RULES = {"auto", "keep_all", "explicit_key", "latest_by_date", "scd2_current_only"}
_VALID_SCD2_MODES = {"current_only", "as_of_date", "disabled"}
_VALID_ROLES = {"metric", "dimension", "identifier", "timestamp", "text", "ignore"}
_VALID_AGGS = {"sum", "avg", "mean", "snapshot", "ratio", "count"}

DEFAULT_BUSINESS_DEFINITIONS: dict[str, Any] = {
    "fiscal_year_start_month": 1,
    "accounting_basis": "auto",
    "primary_date_column": None,
    "ambiguous_date_order": "fail_closed",
    "currency_override": None,
    "primary_grain": None,
    "dedup_rule": "auto",
    "scd2_mode": "current_only",
    "scd2_as_of_date": None,
    "column_mappings": {},
}


def parse_month_number(value: Any, *, default: int = 1) -> int:
    """Parse month input (1..12 or 'Apr'/'April') into an integer month 1..12."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        num = int(value)
        return num if 1 <= num <= 12 else default
    text = str(value).strip().casefold()
    if text in _MONTH_LOOKUP:
        return _MONTH_LOOKUP[text]
    digits = re.sub(r"[^0-9]", "", text)
    if digits:
        num = int(digits)
        if 1 <= num <= 12:
            return num
    return default


def fiscal_calendar_description(start_month: int) -> str:
    """Return human label like 'Jan-Dec Calendar Year' or 'Apr-Mar Fiscal Year'."""
    m = parse_month_number(start_month, default=1)
    end_month = 12 if m == 1 else (m - 1)
    kind = "Calendar Year" if m == 1 else "Fiscal Year"
    return f"{MONTH_ABBR[m]}-{MONTH_ABBR[end_month]} {kind} (starts {MONTH_ABBR[m]})"


def _normalize_date_order(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"dmy", "dd/mm", "dd/mm/yyyy", "day-first", "day_first", "eu", "intl", "uk"}:
        return "DMY"
    if text in {"mdy", "mm/dd", "mm/dd/yyyy", "month-first", "month_first", "us"}:
        return "MDY"
    return "fail_closed"


def _normalize_accounting_basis(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"accrual", "booking", "booked", "order", "invoice", "invoiced"}:
        return "accrual"
    if text in {"cash", "settlement", "settled", "payment", "paid", "return"}:
        return "cash"
    return "auto"


def _normalize_dedup_rule(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in _VALID_DEDUP_RULES:
        return text
    return "auto"


def _normalize_scd2_mode(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in _VALID_SCD2_MODES:
        return text
    return "current_only"


def _normalize_column_mapping_entry(raw_entry: Any, col_name: str) -> dict[str, Any]:
    if isinstance(raw_entry, str):
        return {
            "source_column": col_name,
            "label": raw_entry.strip() or col_name,
            "role": None,
            "unit": None,
            "aggregation": None,
        }
    if not isinstance(raw_entry, Mapping):
        return {
            "source_column": col_name,
            "label": col_name,
            "role": None,
            "unit": None,
            "aggregation": None,
        }
    label = str(
        raw_entry.get("label")
        or raw_entry.get("business_name")
        or raw_entry.get("name")
        or col_name
    ).strip() or col_name
    role_raw = str(raw_entry.get("role") or "").strip().casefold() or None
    if role_raw in {"key", "entity", "id"}:
        role_raw = "identifier"
    elif role_raw in {"date", "datetime"}:
        role_raw = "timestamp"
    elif role_raw in {"measure", "amount", "kpi"}:
        role_raw = "metric"
    elif role_raw not in _VALID_ROLES:
        role_raw = None if role_raw is None else role_raw

    unit_raw = str(raw_entry.get("unit") or "").strip() or None
    if unit_raw and re.fullmatch(r"[A-Za-z]{3}", unit_raw):
        unit_raw = f"currency:{unit_raw.upper()}"

    agg_raw = str(raw_entry.get("aggregation") or raw_entry.get("agg") or "").strip().casefold() or None
    if agg_raw == "average":
        agg_raw = "avg"
    elif agg_raw not in _VALID_AGGS:
        agg_raw = None

    return {
        "source_column": col_name,
        "label": label,
        "role": role_raw,
        "unit": unit_raw,
        "aggregation": agg_raw,
    }


def parse_data_dictionary_file(path: Path) -> dict[str, dict[str, Any]]:
    """Load column mappings from JSON or CSV data dictionary file."""
    if not path.is_file():
        return {}
    suffix = path.suffix.casefold()
    mappings: dict[str, dict[str, Any]] = {}
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, Mapping):
            raw_map = payload.get("column_mappings") if isinstance(payload.get("column_mappings"), Mapping) else payload
            for key, val in raw_map.items():
                col = str(key).strip()
                if col:
                    mappings[col] = _normalize_column_mapping_entry(val, col)
        elif isinstance(payload, list):
            for item in payload:
                if not isinstance(item, Mapping):
                    continue
                col = str(item.get("source_column") or item.get("column") or item.get("field") or "").strip()
                if col:
                    mappings[col] = _normalize_column_mapping_entry(item, col)
        return mappings

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not isinstance(row, Mapping):
                    continue
                col = str(row.get("source_column") or row.get("column") or row.get("field") or row.get("raw_column") or "").strip()
                if col:
                    mappings[col] = _normalize_column_mapping_entry(row, col)
        return mappings
    return mappings


def is_business_definition_config_file(path: Path) -> bool:
    """Return True for metadata intake files placed in an upload folder alongside data files."""
    name = path.name.casefold()
    if name == "business_definitions.json":
        return True
    if name in {"data_dictionary.json", "column_mappings.json"}:
        return True
    if name == "data_dictionary.csv":
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                hdr = next(csv.reader(fh), [])
            norm = {re.sub(r"[^a-z0-9]", "", h.casefold()) for h in hdr}
            return bool(norm & {"sourcecolumn", "rawcolumn", "column", "field"}) and bool(norm & {"label", "businessname", "role", "unit", "aggregation"})
        except OSError:
            return False
    return False


def load_business_definitions(
    input_dir: Path | None = None,
    *,
    explicit: Mapping[str, Any] | str | Path | None = None,
    data_dictionary: str | Path | None = None,
) -> dict[str, Any]:
    """Load, merge, and normalize business definitions with explicit default tracking."""
    merged: dict[str, Any] = dict(DEFAULT_BUSINESS_DEFINITIONS)
    merged["column_mappings"] = {}

    if input_dir is not None and input_dir.is_dir():
        for cand_name in ("business_definitions.json",):
            cand = input_dir / cand_name
            if cand.is_file():
                try:
                    loaded = json.loads(cand.read_text(encoding="utf-8-sig"))
                    if isinstance(loaded, Mapping):
                        merged.update({k: v for k, v in loaded.items() if k != "column_mappings"})
                        if isinstance(loaded.get("column_mappings"), Mapping):
                            merged["column_mappings"].update(loaded["column_mappings"])
                except (OSError, ValueError):
                    pass
        for dict_name in ("data_dictionary.json", "column_mappings.json", "data_dictionary.csv"):
            dcand = input_dir / dict_name
            if dcand.is_file() and is_business_definition_config_file(dcand):
                merged["column_mappings"].update(parse_data_dictionary_file(dcand))

    if explicit is not None:
        raw_obj: Mapping[str, Any] | None = None
        if isinstance(explicit, Mapping):
            raw_obj = explicit
        elif isinstance(explicit, Path) or (isinstance(explicit, str) and not explicit.strip().startswith("{")):
            p = Path(str(explicit))
            if p.is_file():
                loaded = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, Mapping):
                    raw_obj = loaded
        elif isinstance(explicit, str) and explicit.strip():
            loaded = json.loads(explicit)
            if isinstance(loaded, Mapping):
                raw_obj = loaded
        if isinstance(raw_obj, Mapping):
            # Accept either top-level keys or {"definitions": {...}} payload
            inner = raw_obj.get("definitions") if isinstance(raw_obj.get("definitions"), Mapping) else raw_obj
            for k, v in inner.items():
                if k == "column_mappings" and isinstance(v, Mapping):
                    merged["column_mappings"].update(v)
                elif k != "column_mappings":
                    merged[k] = v

    if data_dictionary is not None:
        dpath = Path(str(data_dictionary))
        merged["column_mappings"].update(parse_data_dictionary_file(dpath))

    fy_month = parse_month_number(merged.get("fiscal_year_start_month"), default=1)
    basis = _normalize_accounting_basis(merged.get("accounting_basis"))
    primary_date = str(merged.get("primary_date_column") or "").strip() or None
    date_order = _normalize_date_order(merged.get("ambiguous_date_order"))
    currency_raw = str(merged.get("currency_override") or "").strip().upper()
    currency_override = currency_raw if re.fullmatch(r"[A-Z]{3}", currency_raw) else None
    primary_grain = str(merged.get("primary_grain") or "").strip() or None
    dedup_rule = _normalize_dedup_rule(merged.get("dedup_rule"))
    scd2_mode = _normalize_scd2_mode(merged.get("scd2_mode"))
    scd2_as_of = str(merged.get("scd2_as_of_date") or "").strip() or None
    norm_mappings: dict[str, dict[str, Any]] = {}
    for k, v in (merged.get("column_mappings") or {}).items():
        col = str(k).strip()
        if col:
            norm_mappings[col] = _normalize_column_mapping_entry(v, col)

    definitions = {
        "fiscal_year_start_month": fy_month,
        "accounting_basis": basis,
        "primary_date_column": primary_date,
        "ambiguous_date_order": date_order,
        "currency_override": currency_override,
        "primary_grain": primary_grain,
        "dedup_rule": dedup_rule,
        "scd2_mode": scd2_mode,
        "scd2_as_of_date": scd2_as_of,
        "column_mappings": norm_mappings,
    }
    defaults_applied = [
        key for key, default_val in DEFAULT_BUSINESS_DEFINITIONS.items()
        if definitions.get(key) == default_val
    ]
    overrides_applied = [
        key for key, default_val in DEFAULT_BUSINESS_DEFINITIONS.items()
        if definitions.get(key) != default_val
    ]
    return {
        "definitions": definitions,
        "fiscal_calendar": fiscal_calendar_description(fy_month),
        "defaults_applied": defaults_applied,
        "overrides_applied": overrides_applied,
        "detected_traps": [],
        "pending_confirmations": [],
    }


def lookup_column_mapping(definitions_doc: Mapping[str, Any] | None, column_name: str) -> dict[str, Any] | None:
    """Find user-supplied dictionary entry matching column_name (exact, casefold, or compact)."""
    if not definitions_doc:
        return None
    defs = definitions_doc.get("definitions") if isinstance(definitions_doc.get("definitions"), Mapping) else definitions_doc
    mappings = defs.get("column_mappings") if isinstance(defs, Mapping) else None
    if not isinstance(mappings, Mapping) or not mappings:
        return None
    if column_name in mappings:
        return dict(mappings[column_name])
    lower_target = str(column_name).strip().casefold()
    compact_target = re.sub(r"[^a-z0-9]", "", lower_target)
    for k, v in mappings.items():
        lk = str(k).strip().casefold()
        if lk == lower_target or (compact_target and re.sub(r"[^a-z0-9]", "", lk) == compact_target):
            return dict(v)
    return None


def assumptions_and_definitions_lines(definitions_doc: Mapping[str, Any] | None) -> list[str]:
    """Format concise human-readable Assumptions & Definitions Applied lines for deliverables."""
    if not definitions_doc:
        definitions_doc = load_business_definitions()
    defs = definitions_doc.get("definitions") if isinstance(definitions_doc.get("definitions"), Mapping) else definitions_doc
    fy_month = parse_month_number(defs.get("fiscal_year_start_month"), default=1)
    basis = str(defs.get("accounting_basis") or "auto")
    primary_date = defs.get("primary_date_column")
    date_order = str(defs.get("ambiguous_date_order") or "fail_closed")
    currency = defs.get("currency_override")
    grain = defs.get("primary_grain")
    dedup = str(defs.get("dedup_rule") or "auto")
    scd2_mode = str(defs.get("scd2_mode") or "current_only")
    scd2_as_of = defs.get("scd2_as_of_date")
    mappings = defs.get("column_mappings") or {}
    defaults = set(definitions_doc.get("defaults_applied") or [])

    def _tag(key: str) -> str:
        return "default" if key in defaults else "user-defined"

    lines = [
        f"Fiscal calendar: {fiscal_calendar_description(fy_month)} ({_tag('fiscal_year_start_month')}); YoY/QoQ/YTD comparisons align to FY start month {fy_month}.",
        f"Accounting basis & date axis: basis={basis} ({_tag('accounting_basis')})"
        + (f"; explicit date column='{primary_date}'" if primary_date else "; primary event date auto-ranked from schema") + ".",
        f"Ambiguous date policy: {date_order} ({_tag('ambiguous_date_order')}) — DD/MM vs MM/DD ties with no day > 12 are flagged AMBIGUOUS_DATE_FORMAT rather than silently assumed.",
        f"Currency & grain policy: currency={currency or 'auto-detected without cross-currency summing'} ({_tag('currency_override')}); "
        f"primary grain={grain or 'inferred fact grain'}; dedup={dedup} ({_tag('dedup_rule')}).",
        f"SCD Type 2 policy: {scd2_mode}" + (f" (as_of={scd2_as_of})" if scd2_as_of else "") + f" ({_tag('scd2_mode')}).",
        (
            f"Data dictionary mappings: {len(mappings)} custom column definition(s) applied ({', '.join(list(mappings)[:8])}{'...' if len(mappings) > 8 else ''})."
            if mappings else "Data dictionary mappings: none uploaded (schema inferred strictly from source headers without guessing cryptic ERP codes)."
        ),
    ]
    for trap in (definitions_doc.get("detected_traps") or [])[:6]:
        lines.append(f"Enterprise trap notice: {trap}")
    return lines
