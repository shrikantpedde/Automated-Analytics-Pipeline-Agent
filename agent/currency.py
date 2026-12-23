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

from .config import duckdb_connection_config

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
_MONETARY_TOKENS = {
    "revenue", "sales", "price", "amount", "cost", "salary", "fee", "balance",
    "income", "expense", "payment", "profit", "spend", "debit", "credit", "mrr", "arr",
}
_CURRENCY_COLUMN_NAMES = {"currency", "currencycode", "transactioncurrency", "ccy", "curr", "currencyiso", "isocurrency"}
_CURRENCY_HEADER_SYMBOLS = ("R$", "$", "€", "£", "₹", "¥")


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


_COUNTRY_CURRENCY = {
    "united kingdom": "GBP", "uk": "GBP", "great britain": "GBP", "england": "GBP", "gb": "GBP",
    "united states": "USD", "usa": "USD", "us": "USD", "united states of america": "USD",
    "germany": "EUR", "france": "EUR", "spain": "EUR", "italy": "EUR", "netherlands": "EUR", "ireland": "EUR", "eire": "EUR",
    "belgium": "EUR", "austria": "EUR", "portugal": "EUR", "finland": "EUR", "greece": "EUR",
    "india": "INR", "brazil": "BRL", "canada": "CAD", "australia": "AUD", "japan": "JPY", "switzerland": "CHF",
    "china": "CNY", "mexico": "MXN", "sweden": "SEK", "new zealand": "NZD", "south africa": "ZAR",
    "singapore": "SGD", "united arab emirates": "AED", "uae": "AED",
}


def _profile_has_monetary_evidence(semantic_profiles: dict[str, Any] | None) -> bool:
    if not isinstance(semantic_profiles, dict):
        return False
    possible_profiles = [semantic_profiles, *[value for value in semantic_profiles.values() if isinstance(value, dict)]]
    for profile in possible_profiles:
        columns = profile.get("columns")
        if not isinstance(columns, list):
            continue
        for column in columns:
            if not isinstance(column, dict):
                continue
            if str(column.get("unit") or "").casefold() == "currency":
                return True
            if any(str(pattern).startswith("currency_symbol:") for pattern in (column.get("sample_patterns") or [])):
                return True
    return False


def _parquet_has_monetary_evidence(parquet_path: Path | None) -> bool:
    if not parquet_path or not Path(parquet_path).is_file():
        return False
    import duckdb

    source = str(Path(parquet_path).resolve()).replace("'", "''")
    connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        columns = connection.execute(f"DESCRIBE SELECT * FROM read_parquet('{source}')").fetchall()
        for row in columns:
            name = str(row[0])
            normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
            if normalized in _CURRENCY_COLUMN_NAMES or set(token.casefold() for token in _tokens(name)) & _MONETARY_TOKENS:
                return True
            if any(symbol in name for symbol in _CURRENCY_HEADER_SYMBOLS):
                return True
    finally:
        connection.close()
    return False


def currency_from_dominant_country(
    parquet_path: Path | None,
    min_share: float = 0.75,
    *,
    monetary_evidence: bool | None = None,
) -> dict[str, str] | None:
    """Infer a currency from a country column dominated (>= 75 % of rows) by one country.

    It is evidence, not proof, so confidence is "medium" and the source says exactly what was seen; a declared
    ``DATAPILOT_CURRENCY`` or an explicit currency column/symbol always wins over it.
    """
    if not parquet_path or not Path(parquet_path).is_file():
        return None
    if monetary_evidence is None:
        monetary_evidence = _parquet_has_monetary_evidence(parquet_path)
    if not monetary_evidence:
        return None
    try:
        import duckdb

        con = duckdb.connect(config=duckdb_connection_config())
        try:
            columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{str(parquet_path).replace(chr(39), chr(39) * 2)}')").fetchall()]
            for name in columns:
                if "country" not in _tokens(name) and name.casefold() not in {"country", "nation"}:
                    continue
                quoted = '"' + name.replace('"', '""') + '"'
                rows = con.execute(
                    f"SELECT lower(trim(CAST({quoted} AS VARCHAR))) AS v, COUNT(*) AS n FROM read_parquet('{str(parquet_path).replace(chr(39), chr(39) * 2)}') "
                    f"WHERE {quoted} IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 1").fetchall()
                total = con.execute(f"SELECT COUNT({quoted}) FROM read_parquet('{str(parquet_path).replace(chr(39), chr(39) * 2)}')").fetchone()[0]
                if rows and total and rows[0][1] / total >= min_share and rows[0][0] in _COUNTRY_CURRENCY:
                    code = _COUNTRY_CURRENCY[rows[0][0]]
                    return {"code": code, "locale": KNOWN_CODES[code], "symbol": CODE_SYMBOLS.get(code, code), "confidence": "medium",
                            "source": f"the dominant country '{rows[0][0]}' ({rows[0][1] / total:.0%} of rows)"}
        finally:
            con.close()
    except Exception:
        return None
    return None


def _profile_mixed_currencies(semantic_profiles: dict[str, Any] | None) -> list[str]:
    if not isinstance(semantic_profiles, dict):
        return []
    found: list[str] = []
    profiles = [semantic_profiles, *[v for v in semantic_profiles.values() if isinstance(v, dict)]]
    for profile in profiles:
        for col in (profile.get("columns") or []):
            if not isinstance(col, dict):
                continue
            unit = str(col.get("unit") or "").strip()
            if unit.casefold() == "currency:mixed":
                for pat in (col.get("sample_patterns") or []):
                    if isinstance(pat, str) and pat.startswith("currency:"):
                        code = pat.split(":", 1)[1].strip().upper()
                        if code in KNOWN_CODES and code not in found:
                            found.append(code)
                if not found:
                    found.append("MIXED")
    return found


def detect_currency(
    parquet_path: Path | None,
    domain_id: str | None,
    semantic_profiles: dict[str, Any] | None,
    input_files: list[Path] | None,
    *,
    currency_override: str | None = None,
) -> dict[str, Any] | None:
    from .relational_analytics import infer_currency_metadata
    from .sql_utils import extract_currency_symbol

    import os
    declared = os.environ.get("DATAPILOT_CURRENCY", "").strip().upper()
    if declared in KNOWN_CODES:  # the operator knows the dataset's currency even if the file does not say
        return {"code": declared, "locale": KNOWN_CODES[declared], "source": "declared via DATAPILOT_CURRENCY", "confidence": "high"}
    mixed_codes = _profile_mixed_currencies(semantic_profiles)
    if len(mixed_codes) > 1 or mixed_codes == ["MIXED"]:
        return {
            "code": "MIXED",
            "locale": "",
            "symbol": "",
            "mixed": True,
            "currencies": [c for c in mixed_codes if c != "MIXED"],
            "source": f"mixed currencies detected in source values ({', '.join(c for c in mixed_codes if c != 'MIXED') or 'multiple'})",
            "confidence": "high",
        }
    override_code = str(currency_override or "").strip().upper()
    if override_code in KNOWN_CODES:
        return {
            "code": override_code,
            "locale": KNOWN_CODES[override_code],
            "symbol": CODE_SYMBOLS.get(override_code, override_code),
            "source": "declared via business_definitions.currency_override",
            "confidence": "high",
        }
    found = infer_currency_metadata(parquet_path, domain_id) if parquet_path else None
    if found and found.get("mixed"):
        return found
    monetary_evidence = _parquet_has_monetary_evidence(parquet_path) or _profile_has_monetary_evidence(semantic_profiles)
    excel_currency = currency_from_excel_formats([Path(p) for p in (input_files or [])])
    if not monetary_evidence and excel_currency is None:
        return None
    if found:
        found.setdefault("confidence", "high")
        return found
    found = currency_from_dominant_country(parquet_path, monetary_evidence=monetary_evidence)
    if found:
        return found
    symbol = ""
    try:
        symbol = extract_currency_symbol(semantic_profiles) or ""
    except Exception:
        symbol = ""
    found = detect_symbol_currency(symbol if symbol in SYMBOLS else (symbol if symbol.upper() in KNOWN_CODES else ""))
    if found:
        return found
    return excel_currency


def dashboard_currency(currency: dict[str, Any] | None = None) -> dict[str, str]:
    """Resolve a known currency, preserving currency-neutral units when evidence is absent."""
    import os

    configured = os.environ.get("DATAPILOT_CURRENCY", "").strip().upper()
    detected = str((currency or {}).get("code") or "").upper()
    if (currency or {}).get("mixed") or detected == "MIXED":
        currencies = [str(c) for c in ((currency or {}).get("currencies") or []) if str(c)]
        return {
            "code": "",
            "locale": "",
            "symbol": "",
            "mixed": "true",
            "currencies": ", ".join(currencies),
            "source": str((currency or {}).get("source") or f"mixed currencies detected ({', '.join(currencies) or 'multiple'}) without verified FX conversion"),
            "confidence": "none",
        }
    code = configured if configured in KNOWN_CODES else detected if detected in KNOWN_CODES else ""
    if not code:
        return {
            "code": "",
            "locale": "",
            "symbol": "",
            "source": str((currency or {}).get("source") or "currency not identified in source data"),
            "confidence": str((currency or {}).get("confidence") or "none"),
        }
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
    if str(code or "").upper() == "MIXED":
        code = ""
    body = f"{float(value):,.{decimals}f}"
    return f"{code} {body}" if code else body


def unit_statement(currency: dict[str, Any] | str | None) -> str:
    if isinstance(currency, dict) and (currency.get("mixed") or str(currency.get("code") or "").upper() == "MIXED"):
        codes = ", ".join(str(c) for c in (currency.get("currencies") or []) if str(c)) or "multiple currencies"
        return (
            f"Mixed currencies ({codes}) detected in source data without verified FX conversion; "
            "amounts are strictly partitioned by currency and never summed across currencies."
        )
    code = currency.get("code") if isinstance(currency, dict) else currency
    if not code:
        return "Currency is not specified in the source; amounts are shown as currency-neutral units (no conversion applied)."
    detail = ""
    if isinstance(currency, dict):
        detail = f" (identified from {currency.get('source', 'source metadata')}" + (", low confidence" if currency.get("confidence") == "low" else "") + ")"
    return f"Amounts are in {code}{detail}; no currency conversion or inflation adjustment is applied."
