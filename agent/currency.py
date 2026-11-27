"""Currency detection from source metadata.

Order of evidence (first hit wins, each labelled with its source and confidence):
  1. explicit domain (e.g. Olist -> BRL)
  2. a currency-code token in a column name (``price_gbp``, ``Sales USD``, ``AmountEUR``)  - whole tokens only
  3. a single-valued ``currency`` / ``currency_code`` column
  4. a currency symbol seen in the raw values (semantic profile) - unambiguous symbols only give a code
  5. a currency symbol in the Excel number format of the source workbook (e.g. ``[$£-809]#,##0.00``)
Ambiguous symbols (``$``, ``¥``) are reported with the symbol and a *low-confidence* code so the report can say so.
When nothing identifies a currency the caller must show currency-neutral units - never a guessed code.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

KNOWN_CODES = {"BRL": "pt-BR", "USD": "en-US", "EUR": "de-DE", "GBP": "en-GB", "CAD": "en-CA", "AUD": "en-AU",
               "JPY": "ja-JP", "INR": "en-IN", "MXN": "es-MX", "CHF": "de-CH", "CNY": "zh-CN", "SEK": "sv-SE",
               "NZD": "en-NZ", "ZAR": "en-ZA", "SGD": "en-SG", "AED": "ar-AE"}
# symbol -> (code, confidence)
SYMBOLS: dict[str, tuple[str, str]] = {
    "£": ("GBP", "high"), "€": ("EUR", "high"), "₹": ("INR", "high"), "R$": ("BRL", "high"),
    "$": ("USD", "low"), "¥": ("JPY", "low"),
}
CODE_SYMBOLS = {"GBP": "£", "EUR": "€", "INR": "₹", "BRL": "R$", "JPY": "¥", "USD": "$",
                "CAD": "C$", "AUD": "A$", "CHF": "CHF", "CNY": "¥", "MXN": "MX$", "SEK": "kr",
                "NZD": "NZ$", "ZAR": "R", "SGD": "S$", "AED": "د.إ"}
_WORDS = {"sterling": "GBP", "pounds": "GBP", "rupees": "INR", "rupee": "INR", "euros": "EUR", "dollars": "USD"}


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced) if t]


def currency_from_column_names(names: list[str]) -> str | None:
    """Whole-token match only: ``fraud``/``audience`` must not read as AUD, ``winrate`` must not read as INR."""
    for name in names:
        for token in _tokens(name):
            up = token.upper()
            if up in KNOWN_CODES and (token.isupper() or token.islower() or token.istitle()):
                return up
            if token.lower() in _WORDS:
                return _WORDS[token.lower()]
    return None


def detect_symbol_currency(symbol: str | None) -> dict[str, str] | None:
    if not symbol:
        return None
    code, confidence = SYMBOLS.get(symbol, (symbol.upper() if symbol.upper() in KNOWN_CODES else "", "low"))
    if not code:
        return None
    return {"code": code, "locale": KNOWN_CODES.get(code, "en"), "symbol": symbol, "confidence": confidence,
            "source": f"currency symbol '{symbol}' in source values" + (" (ambiguous symbol)" if confidence == "low" else "")}


def currency_from_excel_formats(files: list[Path], max_rows: int = 40) -> dict[str, str] | None:
    """Look for a currency symbol in the number formats of the first rows of each worksheet."""
    from .excel_warnings import suppress_openpyxl_extension_warnings

    try:
        import openpyxl
    except ImportError:  # pragma: no cover
        return None
    counts: dict[str, int] = {}
    for path in files:
        path = Path(path)
        if path.suffix.lower() not in {".xlsx", ".xlsm"}:
            continue
        try:
            with suppress_openpyxl_extension_warnings():
                wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        except Exception:
            continue
        try:
            for ws in wb.worksheets[:3]:
                for row in ws.iter_rows(min_row=2, max_row=max_rows):
                    for cell in row:
                        fmt = str(getattr(cell, "number_format", "") or "")
                        if isinstance(cell.value, (int, float)) and fmt and fmt != "General":
                            for sym in ("R$", "£", "€", "₹", "$", "¥"):
                                if sym in fmt:
                                    counts[sym] = counts.get(sym, 0) + 1
                                    break
        finally:
            wb.close()
    if not counts:
        return None
    symbol = max(counts, key=counts.get)
    found = detect_symbol_currency(symbol)
    if found:
        found["source"] = f"Excel number format containing '{symbol}'" + (" (ambiguous symbol)" if found["confidence"] == "low" else "")
    return found


def detect_currency(
    parquet_path: Path | None, domain_id: str | None, semantic_profiles: dict[str, Any] | None, input_files: list[Path] | None,
) -> dict[str, str] | None:
    from .relational_analytics import infer_currency_metadata
    from .sql_utils import extract_currency_symbol

    import os
    declared = os.environ.get("DATAPILOT_CURRENCY", "").strip().upper()
    if declared in KNOWN_CODES:  # the operator knows the dataset's currency even if the file does not say
        return {"code": declared, "locale": KNOWN_CODES[declared], "source": "declared via DATAPILOT_CURRENCY", "confidence": "high"}
    found = infer_currency_metadata(parquet_path, domain_id) if parquet_path else None
    if found:
        found.setdefault("confidence", "high")
        return found
    symbol = ""
    try:
        symbol = extract_currency_symbol(semantic_profiles) or ""
    except Exception:
        symbol = ""
    found = detect_symbol_currency(symbol if symbol in SYMBOLS else (symbol if symbol.upper() in KNOWN_CODES else ""))
    if found:
        return found
    return currency_from_excel_formats([Path(p) for p in (input_files or [])])


def dashboard_currency(currency: dict[str, Any] | None = None) -> dict[str, str]:
    """Resolve the shared dashboard/report currency; configured code wins, USD is the documented fallback."""
    import os

    configured = os.environ.get("DATAPILOT_CURRENCY", "").strip().upper()
    code = configured if configured in KNOWN_CODES else str((currency or {}).get("code") or "USD").upper()
    if code not in KNOWN_CODES:
        code = "USD"
    result = {
        "code": code,
        "locale": KNOWN_CODES[code],
        "symbol": str(CODE_SYMBOLS.get(code, code) if configured else (currency or {}).get("symbol") or CODE_SYMBOLS.get(code, code)),
        "source": str((currency or {}).get("source") or ("declared via DATAPILOT_CURRENCY" if configured else "default currency (DATAPILOT_CURRENCY unset)")),
        "confidence": str((currency or {}).get("confidence") or ("high" if configured or currency else "low")),
    }
    return result


def money_text(value: float | int | None, currency: dict[str, Any] | str | None, *, decimals: int = 2) -> str:
    """'GBP 20,349,660.90' when a currency is known, else a clean currency-neutral number."""
    if value is None:
        return "n/a"
    code = currency.get("code") if isinstance(currency, dict) else currency
    body = f"{float(value):,.{decimals}f}"
    return f"{code} {body}" if code else body


def unit_statement(currency: dict[str, Any] | str | None) -> str:
    code = currency.get("code") if isinstance(currency, dict) else currency
    if not code:
        return "Currency is not specified in the source; amounts are shown as currency-neutral units (no conversion applied)."
    detail = ""
    if isinstance(currency, dict):
        detail = f" (identified from {currency.get('source', 'source metadata')}" + (", low confidence" if currency.get("confidence") == "low" else "") + ")"
    return f"Amounts are in {code}{detail}; no currency conversion or inflation adjustment is applied."
