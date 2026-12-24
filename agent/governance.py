"""Enterprise data-governance helpers shared by every pipeline entry point."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from src.analytics_guardrails import is_internal_column, sanitize_csv_header, sanitize_spreadsheet_cell


def _sanitize_csv_strings_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Escape formula triggers (=, +, -, @, tab, CR, LF) in string columns only; preserve numerics."""
    out = frame.copy()
    for col in out.columns:
        series = out[col]
        if (
            pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_datetime64_any_dtype(series)
        ):
            continue
        out[col] = series.map(sanitize_spreadsheet_cell)
    return out

log = logging.getLogger(__name__)


PII_NAME_TOKENS = (
    "email", "phone", "mobile", "ssn", "aadhaar", "pan", "passport",
    "credit_card", "card_number", "ip_address", "address", "street",
    "full_name", "first_name", "last_name",
)
PROTECTED_COLUMN_TOKENS = (
    "revenue", "price", "quantity", "amount", "total", "charges", "tenure",
    "age", "score", "invoice", "stock_code",
)
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[ .-]?\(?\d{2,4}\)?[ .-]?\d{3,4}[ .-]?\d{3,4}|\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}|\b\d{10,15}\b)(?!\d)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)
CARD_RE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _is_protected_column(column: object) -> bool:
    name = snake_case(column)
    if "id" in name.split("_"):
        return True
    if re.search(r"(?:^|_)(?:date|datetime|timestamp|time|period|month|day)(?:_|$)|(?:_at)$|^dt_", name):
        return True
    return any(re.search(rf"(?:^|_){re.escape(token)}(?:_|$)", name) for token in PROTECTED_COLUMN_TOKENS)


def _is_text_column(series: pd.Series) -> bool:
    dtype = series.dtype
    if (
        pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
    ):
        return False
    values = series.dropna()
    return not values.empty and all(isinstance(value, str) for value in values)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snake_case(name: object) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    if text.isascii():
        text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    else:
        # Preserve non-ASCII letters and combining marks (e.g. Hindi/Spanish/German headers)
        # while normalizing punctuation/whitespace to underscores.
        chars = [
            ch if (ch.isalnum() or ch == "_" or unicodedata.category(ch).startswith(("L", "M", "N"))) else "_"
            for ch in text.casefold()
        ]
        text = re.sub(r"_+", "_", "".join(chars)).strip("_")
    return text or "column"


def normalize_headers(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy(deep=True)
    out.columns = [snake_case(column) for column in out.columns]
    if len(set(out.columns)) != len(out.columns):
        counts: dict[str, int] = {}
        unique = []
        for column in out.columns:
            counts[column] = counts.get(column, 0) + 1
            unique.append(column if counts[column] == 1 else f"{column}_{counts[column]}")
        out.columns = unique
    return out


def enforce_iso_formats(frame: pd.DataFrame) -> pd.DataFrame:
    """Render date and timestamp columns in portable ISO-8601 formats."""
    out = frame.copy(deep=True)
    for column in out.columns:
        name = column.lower()
        if not re.search(r"(date|time|timestamp|_at$|^dt_|period|month|day)", name):
            continue
        original = out[column]
        text = original.astype("string").str.strip()
        numeric = pd.to_numeric(original, errors="coerce")
        numeric_mask = numeric.notna() & original.notna()
        converted = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")

        # Numeric timestamps in uploaded data can mix epoch seconds and
        # milliseconds. Eight-digit calendar dates are handled separately so
        # YYYYMMDD is never mistaken for an epoch value.
        calendar_mask = (
            numeric_mask
            & text.str.fullmatch(r"\d{8}").fillna(False)
            & numeric.between(19000101, 20991231)
        )
        if calendar_mask.any():
            converted.loc[calendar_mask] = pd.to_datetime(
                text.loc[calendar_mask], format="%Y%m%d", errors="coerce", utc=True
            )
        magnitude = numeric.abs()
        seconds_mask = numeric_mask & ~calendar_mask & magnitude.between(100_000_000, 100_000_000_000, inclusive="left")
        milliseconds_mask = numeric_mask & ~calendar_mask & magnitude.between(100_000_000_000, 100_000_000_000_000, inclusive="left")
        if seconds_mask.any():
            converted.loc[seconds_mask] = pd.to_datetime(
                numeric.loc[seconds_mask], unit="s", errors="coerce", utc=True
            )
        if milliseconds_mask.any():
            converted.loc[milliseconds_mask] = pd.to_datetime(
                numeric.loc[milliseconds_mask], unit="ms", errors="coerce", utc=True
            )

        text_mask = original.notna() & ~numeric_mask
        if text_mask.any():
            date_text = text.loc[text_mask]
            converted.loc[text_mask] = pd.to_datetime(
                date_text, errors="coerce", format="ISO8601", utc=True
            )
            missing_text = converted.loc[text_mask].isna()
            if missing_text.any():
                unresolved_text = date_text.loc[missing_text]
                # Resolve slash dates only when one ordering is valid and the
                # other is not. Values such as 01/02/2025 remain unchanged because
                # their meaning cannot be inferred safely from the value alone.
                day_first = pd.to_datetime(unresolved_text, errors="coerce", format="%d/%m/%Y", utc=True)
                month_first = pd.to_datetime(unresolved_text, errors="coerce", format="%m/%d/%Y", utc=True)
                only_day_first = day_first.notna() & month_first.isna()
                only_month_first = month_first.notna() & day_first.isna()
                converted.loc[only_day_first.index[only_day_first]] = day_first.loc[only_day_first]
                converted.loc[only_month_first.index[only_month_first]] = month_first.loc[only_month_first]

        valid = converted.notna()
        if not valid.any():
            continue
        has_time_component = bool(
            (converted.loc[valid].dt.hour != 0).any()
            or (converted.loc[valid].dt.minute != 0).any()
            or (converted.loc[valid].dt.second != 0).any()
        )
        formatted = original.astype(object).copy()
        if has_time_component or re.search(r"(timestamp|datetime|time|_at$)", name):
            formatted.loc[valid] = converted.loc[valid].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            formatted.loc[valid] = converted.loc[valid].dt.strftime("%Y-%m-%d")
        out[column] = formatted
    return out


# Strong name signals. These win over the "protected identifier" shortcut, so a column called
# ``email_id`` or ``phone_no`` is PII even though it contains the token "id"/"no".
_PII_STRONG_NAME = re.compile(
    r"(?:^|_)(?:e_?mail|phone|mobile|msisdn|ssn|aadhaar|aadhar|passport|credit_card|card_number|"
    r"ip_address|street|surname|forename|given_name|family_name|dob|date_of_birth|birth_?date|"
    r"contact_(?:no|number|num)|pan_(?:no|number|card)|pan)(?:_|$)"
    r"|(?:^|_)(?:first|middle|last|full|customer|cust|client|person|employee|patient|student|contact|user|member|guest|passenger)_?name(?:_|$)"
    r"|(?:^|_)(?:customer|cust|client|person|employee|patient|student|user|member)_?(?:unique_)?id(?:_|$)"
    r"|(?:^|_)address(?:_line_?\d?|_1|_2)?$|^address(?:_|$)"
)
# Primary and foreign join keys preserved verbatim for relational traceability (never SHA-256 hashed).
JOIN_KEY_PII_ALLOWLIST = frozenset({
    "account_id",
    "campaign_id",
    "client_id",
    "cust_id",
    "customer_id",
    "customer_unique_id",
    "employee_id",
    "encounter_id",
    "event_id",
    "invoice_id",
    "line_id",
    "member_id",
    "merchant_id",
    "order_id",
    "patient_id",
    "person_id",
    "product_id",
    "record_id",
    "seller_id",
    "store_id",
    "student_id",
    "subscriber_id",
    "subscription_id",
    "supplier_id",
    "transaction_id",
    "user_id",
    "vendor_id",
})
_MACRO_GEOGRAPHY_COLUMNS = {
    "customer_city", "geolocation_city", "seller_city", "supplier_city",
    "vendor_city", "store_city", "warehouse_city", "branch_city",
    "origin_city", "destination_city", "shipping_city", "billing_city",
}
_MACRO_GEOGRAPHY_RE = re.compile(
    r"(?:^|_)(?:customer|geolocation|seller|supplier|vendor|store|warehouse|branch|origin|destination|shipping|billing)_city$"
)
# Descriptors of a PII-ish word are not PII themselves (address_type, email_domain, phone_flag ...).
_PII_NAME_EXEMPT = re.compile(r"(?:_type|_flag|_count|_status|_category|_domain|_valid|_verified|_present|_length|_hash|_masked|_kind)$")
_PHONE_STRICT = re.compile(r"^\s*(?:(?:\+\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)\d{3,4}[ .-]?\d{3,4}|\+?\d{1,3}[ .-]?\d{5}[ .-]?\d{5})\s*$")
_IPV4_STRICT = re.compile(r"^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)$")


def _luhn_ok(digits: str) -> bool:
    if not digits.isascii() or not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
        flip = not flip
    return total % 10 == 0


def _value_pii_kind(values: list[str]) -> str | None:
    """Return the PII kind if a sample of string values is dominated by PII patterns."""
    if not values:
        return None
    n = len(values)
    share = lambda pred: sum(1 for v in values if pred(v)) / n  # noqa: E731
    if share(lambda v: bool(EMAIL_RE.fullmatch(v.strip()))) >= 0.2:
        return "email"
    if any(EMAIL_RE.search(v) for v in values):  # a single address inside free text is still personal data
        return "email-in-text"
    if sum(1 for v in values if _FREE_TEXT_PHONE.search(v) and len(v) > 12) >= max(2, int(0.01 * n)):
        return "phone-in-text"
    if share(lambda v: bool(SSN_RE.fullmatch(v.strip()))) >= 0.2:
        return "ssn"
    if share(lambda v: bool(PAN_RE.fullmatch(v.strip()))) >= 0.2:
        return "pan"
    if share(lambda v: bool(re.fullmatch(r"\d{4}[ -]\d{4}[ -]\d{4}", v.strip()))) >= 0.2:
        return "aadhaar"
    if share(lambda v: _luhn_ok(re.sub(r"[ -]", "", v.strip())) and re.fullmatch(r"[\d -]+", v.strip()) is not None) >= 0.8:
        return "card"
    if share(lambda v: bool(_IPV4_STRICT.fullmatch(v.strip()))) >= 0.3:
        return "ip"
    # Phones need a "+" or separators; a bare 10-15 digit run is far more often an order/ID number.
    if share(lambda v: bool(_PHONE_STRICT.fullmatch(v)) and (any(c in v for c in "+-. ()"))) >= 0.5:
        return "phone"
    return None


def pii_column_report(frame: pd.DataFrame, *, protected_join_keys: Iterable[str] | None = None) -> list[dict[str, str]]:
    """Detect PII columns and say why. Name signals apply to any dtype; value signals to text-like columns."""
    explicit_join_keys = {snake_case(k).lower() for k in (protected_join_keys or ())}
    found: list[dict[str, str]] = []
    for column in frame.columns:
        name = snake_case(column).lower()
        if name in JOIN_KEY_PII_ALLOWLIST or (name in explicit_join_keys and not re.search(r"(?:e_?mail|phone|mobile|ssn|aadhaar|aadhar|passport|credit_card|card_number|pan)", name)):
            continue
        if name in _MACRO_GEOGRAPHY_COLUMNS or _MACRO_GEOGRAPHY_RE.search(name):
            continue
        if _PII_NAME_EXEMPT.search(name):
            continue
        if name == "city":
            found.append({"column": str(column), "detection": "column-name", "kind": "quasi-identifier"})
            continue
        if _PII_STRONG_NAME.search(name):
            found.append({"column": str(column), "detection": "column-name", "kind": "name-pattern"})
            continue
        series = frame[column]
        if _is_protected_column(column) or pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series) \
                or pd.api.types.is_datetime64_any_dtype(series):
            continue
        sample = series.dropna()
        if sample.empty:
            continue
        sample = sample.head(2000) if len(sample) <= 2000 else sample.sample(2000, random_state=7)
        strings = [v for v in sample.tolist() if isinstance(v, str)]
        if len(strings) / len(sample) < 0.95:
            continue
        kind = _value_pii_kind(strings)
        if kind:
            found.append({"column": str(column), "detection": "value-pattern", "kind": kind})
    return found


def detect_pii_columns(frame: pd.DataFrame) -> list[str]:
    return [item["column"] for item in pii_column_report(frame)]


def _retained_unmasked_identifier_columns(frame: pd.DataFrame, pii: list[str]) -> list[str]:
    """Identify entity/join keys retained verbatim so the manifest can disclose that handling."""
    pattern = re.compile(r"(?:^|_)(?:customer(?:_unique)?|cust|client|user|member|patient|employee|account|subscriber|order|seller|product)_?(?:id|key|no|number)(?:_|$)")
    return [
        str(c)
        for c in frame.columns
        if str(c) not in pii and (snake_case(c).lower() in JOIN_KEY_PII_ALLOWLIST or pattern.search(snake_case(c)))
    ]


def mask_pii_value(value: object, salt: str, *, kind: str | None = None) -> object:
    if value is None or pd.isna(value):
        return ""
    if not isinstance(value, str):
        return value
    text = str(value)
    stripped = text.strip()
    if kind in {"phone", "card"} or (
        kind in {None, "name-pattern"}
        and (PHONE_RE.fullmatch(stripped) or CARD_RE.fullmatch(stripped))
    ):
        digits = "".join(re.findall(r"\d", stripped))
        return "***" + digits[-4:] if digits else "***"
    email = EMAIL_RE.search(text)
    if email and kind in {None, "email", "email-in-text"}:
        local = email.group(0).split("@", 1)[0]
        digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()[:16]
        return f"{local[:1]}***@***sha256-{digest}"
    if kind in {None, "ssn", "pan", "aadhaar"} and (
        SSN_RE.fullmatch(stripped) or AADHAAR_RE.fullmatch(stripped) or PAN_RE.fullmatch(stripped)
    ):
        return hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    if kind in {None, "ip"} and IP_RE.fullmatch(stripped):
        return "0.0.0.0"
    digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    return f"sha256:{digest[:16]}"


def preserve_raw_baseline(files: Iterable[Path], run_dir: Path) -> dict[str, str]:
    from concurrent.futures import ThreadPoolExecutor

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(source) for source in files if Path(source).is_file()]

    def _copy_and_hash(source: Path) -> tuple[str, str]:
        destination = raw_dir / source.name
        same_file = False
        try:
            same_file = destination.resolve() == source.resolve()
        except OSError:
            same_file = False
        digest = hashlib.sha256()
        if not same_file and not destination.exists():
            tmp_dst = destination.with_suffix(destination.suffix + ".tmp")
            with source.open("rb") as src_fh, tmp_dst.open("wb") as dst_fh:
                while True:
                    chunk = src_fh.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    dst_fh.write(chunk)
            os.replace(tmp_dst, destination)
            digest_hex = digest.hexdigest()
        else:
            digest_hex = sha256_file(source)
        try:
            os.chmod(destination, 0o400)
        except (OSError, NotImplementedError):
            pass
        return source.name, digest_hex

    checksums: dict[str, str] = {}
    if len(source_paths) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(source_paths))) as pool:
            for name, digest_hex in pool.map(_copy_and_hash, source_paths):
                checksums[name] = digest_hex
    else:
        for src in source_paths:
            name, digest_hex = _copy_and_hash(src)
            checksums[name] = digest_hex
    try:
        os.chmod(raw_dir, 0o500)
        os.chmod(run_dir, 0o700)
    except (OSError, NotImplementedError):
        pass
    return checksums


_ISO_DATE_VALUE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)?$")


def _can_duckdb_hash_direct_pii(
    sample_df: pd.DataFrame,
    pii_columns: list[str],
    pii_kind_by_col: dict[str, str | None],
    scrub_cols: set[str],
) -> bool:
    """Return True when every PII column uses uniform `sha256:{16}` hashing in DuckDB SQL."""
    if not pii_columns or scrub_cols:
        return False
    disallowed_kinds = {"phone", "card", "email", "email-in-text", "ssn", "pan", "aadhaar", "ip"}
    for col in pii_columns:
        if col not in sample_df.columns or pii_kind_by_col.get(col) in disallowed_kinds:
            return False
        vals = [v for v in sample_df[col].dropna().head(300).tolist() if v != ""]
        for v in vals:
            if not isinstance(v, str):
                return False
            stripped = v.strip()
            if (
                PHONE_RE.fullmatch(stripped)
                or CARD_RE.fullmatch(stripped)
                or EMAIL_RE.search(v)
                or SSN_RE.fullmatch(stripped)
                or AADHAAR_RE.fullmatch(stripped)
                or PAN_RE.fullmatch(stripped)
                or IP_RE.fullmatch(stripped)
            ):
                return False
    return True


def _duckdb_quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _duckdb_hash_csv_in_place(
    export_path: Path,
    columns: list[str],
    pii_columns: list[str],
    salt: str,
) -> bool:
    """Hash direct-ID PII columns in a CSV file using multi-threaded DuckDB SQL."""
    try:
        from .config import open_duckdb_connection

        tmp_exp = export_path.with_suffix(".csv.tmp")
        pii_set = set(pii_columns)
        params: list[Any] = []
        select_parts: list[str] = []
        for col in columns:
            q = _duckdb_quote_ident(col)
            q_safe = _duckdb_quote_ident(sanitize_csv_header(col))
            if col in pii_set:
                select_parts.append(
                    f"CASE WHEN {q} IS NULL OR {q} = '' THEN '' "
                    f"ELSE 'sha256:' || substr(sha256(? || {q}), 1, 16) END AS {q_safe}"
                )
                params.append(salt)
            else:
                select_parts.append(
                    f"CASE WHEN {q} IS NOT NULL AND regexp_matches({q}, '^[\\t\\r\\n]|^\\s*[=+\\-@]') "
                    rf"AND NOT regexp_matches({q}, '^\s*[+-]\s*(?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+)\s*$') "
                    f"THEN '''' || {q} ELSE {q} END AS {q_safe}"
                )
        params.append(str(export_path))
        spill_base = export_path.parent / ".duckdb_tmp"
        with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False, heavy=True) as con:
            con.execute(
                f"COPY (SELECT {', '.join(select_parts)} FROM read_csv(?, header=true, all_varchar=true, null_padding=true)) "
                f"TO '{tmp_exp.as_posix()}' (HEADER, DELIMITER ',', NULL '')",
                params,
            )
        try:
            spill_base.rmdir()
        except OSError:
            pass
        if tmp_exp.is_file() and tmp_exp.stat().st_size > 0:
            os.replace(tmp_exp, export_path)
            return True
        tmp_exp.unlink(missing_ok=True)
    except Exception:
        export_path.with_suffix(".csv.tmp").unlink(missing_ok=True)
    return False


def _mask_governance_frame(
    frame: pd.DataFrame,
    pii_columns: list[str],
    pii_kind_by_col: dict[str, str | None],
    scrub_cols: set[str],
    salt: str,
) -> pd.DataFrame:
    masked = frame

    def _mask_any(value: object, k: str | None = None) -> object:
        if value is None or pd.isna(value):
            return ""
        return mask_pii_value(value if isinstance(value, str) else str(value), salt, kind=k)

    def _scrub_any(value: object) -> object:
        if value is None or pd.isna(value):
            return ""
        return _scrub_text(value if isinstance(value, str) else str(value), salt)

    for column in pii_columns:
        if column not in masked.columns:
            continue
        col_kind = pii_kind_by_col.get(column)
        if column in scrub_cols:
            masked[column] = masked[column].map(_scrub_any)
        else:
            masked[column] = masked[column].map(lambda v, k=col_kind: _mask_any(v, k))
    return masked


def _detect_iso_datetime_columns(frame: pd.DataFrame, pii_columns: list[str]) -> set[str]:
    """Identify non-PII columns holding ISO dates/timestamps so Parquet retains native TIMESTAMP."""
    iso_cols: set[str] = set()
    pii_set = set(pii_columns)
    for col in frame.columns:
        if col in pii_set:
            continue
        series = frame[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            iso_cols.add(str(col))
            continue
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        sample = series.dropna().head(200).astype(str).str.strip()
        sample = sample[sample.ne("")]
        if sample.empty:
            continue
        if float(sample.str.match(_ISO_DATE_VALUE_RE).mean()) >= 0.90:
            iso_cols.add(str(col))
    return iso_cols


def _is_preserved_string_code(column_name: Any) -> bool:
    """Return True for identifier/zip/postal/phone/hash columns whose leading zeros must never be stripped."""
    name = str(column_name)
    norm_name = re.sub(r"[^a-z0-9]", "", name.casefold())
    norm_snake = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    if norm_name.endswith(("itemid", "sequential", "seq")):
        return False
    tokens = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
    # Never treat monetary/duration/count measure columns (e.g. account_balance, phone_wait_seconds) as text codes.
    if tokens & {"balance", "amount", "value", "revenue", "sales", "mrr", "arr", "price", "cost", "fee", "salary", "count", "days", "months", "seconds", "minutes", "hours", "duration", "rate", "pct"}:
        return False
    if tokens & {"zip", "postal", "postcode", "pincode", "phone", "mobile", "tel", "fax", "ssn", "ein", "iban", "upc", "sku", "hash", "uuid", "guid"}:
        return True
    if any(tok in norm_name for tok in ("zip", "postal", "postcode", "pincode", "phone", "hash", "uuid", "guid")):
        return True
    if re.search(r"(^|_)(account|acct)_?(id|key|no|num|number|code|ref)$", norm_snake):
        return True
    return bool(norm_name.endswith("id") and len(norm_name) > 2)


def _parquet_cell_text(value: Any) -> str | None:
    from .semantic_profile import _is_non_scalar_container, _safe_is_missing

    if _safe_is_missing(value):
        return None
    if _is_non_scalar_container(value):
        return str(value.tolist() if hasattr(value, "tolist") else value)
    return str(value)


def _prepare_parquet_frame(
    frame: pd.DataFrame,
    iso_datetime_cols: set[str],
    *,
    duckdb_types: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Prepare a DataFrame for PyArrow Parquet output preserving native TIMESTAMP/numeric types."""
    pq_frame = frame.copy()
    for col in pq_frame.columns:
        col_str = str(col)
        target_dtype = str((duckdb_types or {}).get(col_str, "")).upper()
        is_explicit_float = any(tok in target_dtype for tok in ("DOUBLE", "FLOAT", "REAL", "DECIMAL"))
        if col_str in iso_datetime_cols or "TIMESTAMP" in target_dtype or target_dtype == "DATE":
            parsed = pd.to_datetime(pq_frame[col], errors="coerce", format="ISO8601", utc=True)
            pq_frame[col] = parsed.dt.tz_convert(None)
        elif _is_preserved_string_code(col_str) and not is_explicit_float:
            pq_frame[col] = pq_frame[col].map(_parquet_cell_text).astype("string")
        elif pd.api.types.is_numeric_dtype(pq_frame[col]) or pd.api.types.is_bool_dtype(pq_frame[col]) or pd.api.types.is_datetime64_any_dtype(pq_frame[col]):
            if pd.api.types.is_integer_dtype(pq_frame[col]) and duckdb_types and "DOUBLE" in target_dtype:
                pq_frame[col] = pd.to_numeric(pq_frame[col], errors="coerce").astype("float64")
        else:
            if duckdb_types and is_explicit_float:
                pq_frame[col] = pd.to_numeric(pq_frame[col], errors="coerce").astype("float64")
            elif duckdb_types and any(tok in target_dtype for tok in ("BIGINT", "INTEGER", "HUGEINT", "INT")):
                pq_frame[col] = pd.to_numeric(pq_frame[col], errors="coerce")
            else:
                pq_frame[col] = pq_frame[col].map(_parquet_cell_text).astype("string")
    return pq_frame


_DUCKDB_CSV_NA_VALUES = ["", "NULL", "null", "NaN", "nan", "#N/A", "N/A", "n/a"]


def apply_governance_outputs(
    run_dir: Path,
    *,
    run_id: str,
    input_files: Iterable[Path],
    master_csv: str = "final_analytics_dataset.csv",
    raw_checksums: dict[str, str] | None = None,
    protected_join_keys: Iterable[str] | None = None,
) -> dict[str, object]:
    """Normalize, PII-mask, version, and assert the canonical business handoff exports."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if raw_checksums is None:
        raw_checksums = preserve_raw_baseline(input_files, run_dir)

    csv_path = run_dir / master_csv
    if not csv_path.is_file() and master_csv == "final_analytics_dataset.csv" and (run_dir / "master_analytics.csv").is_file():
        csv_path = run_dir / "master_analytics.csv"
    elif not csv_path.is_file() and master_csv == "master_analytics.csv" and (run_dir / "final_analytics_dataset.csv").is_file():
        csv_path = run_dir / "final_analytics_dataset.csv"
    parquet_path = run_dir / "master_analytics.parquet"
    salt, salt_source = pii_salt(run_id)
    large_threshold_bytes = 2 * 1024 * 1024
    streaming_master = csv_path.exists() and csv_path.stat().st_size > large_threshold_bytes

    duckdb_types: dict[str, str] = {}
    if parquet_path.is_file():
        try:
            pq_schema = pq.read_schema(parquet_path)
            for pq_field in pq_schema:
                duckdb_types[str(pq_field.name)] = str(pq_field.type).upper()
        except Exception:
            duckdb_types = {}

    master_string_dtypes: dict[str, str] = {}
    if csv_path.exists():
        try:
            import csv as _csv_master
            with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as _m_hdr:
                master_cols = next(_csv_master.reader(_m_hdr), [])
            master_string_dtypes = {col: "string" for col in master_cols if _is_preserved_string_code(col)}
        except Exception:
            master_string_dtypes = {}

    if streaming_master:
        sample_raw = pd.read_csv(csv_path, encoding="utf-8", nrows=5000, dtype=master_string_dtypes or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES)
        sample_norm = enforce_iso_formats(normalize_headers(sample_raw))
        sample_norm = sample_norm.loc[:, [c for c in sample_norm.columns if not is_internal_column(str(c))]]
        pii_report = pii_column_report(sample_norm, protected_join_keys=protected_join_keys)
        pii_columns = [item["column"] for item in pii_report]
        pii_kind_by_col = {item["column"]: item.get("kind") for item in pii_report}
        scrub_cols = {item["column"] for item in pii_report if item["kind"] in {"email-in-text", "phone-in-text"}}
        retained_unmasked_ids = _retained_unmasked_identifier_columns(sample_norm, pii_columns)
        iso_datetime_cols = _detect_iso_datetime_columns(sample_norm, pii_columns)
        final_columns = list(sample_norm.columns)
        tmp_path = csv_path.with_suffix(".csv.tmp")
        parquet_fd, parquet_tmp_name = tempfile.mkstemp(prefix=".master_analytics.", suffix=".parquet.tmp", dir=run_dir)
        os.close(parquet_fd)
        parquet_tmp_path = Path(parquet_tmp_name)
        total_rows = 0

        fast_master_done = False
        iso_ok_in_parquet = all(
            ("TIMESTAMP" in duckdb_types.get(c, "") or duckdb_types.get(c, "").startswith("DATE"))
            for c in iso_datetime_cols
        )
        if parquet_path.is_file() and iso_ok_in_parquet:
            try:
                pq_cols = [str(f.name) for f in pq.read_schema(parquet_path)]
                if not pii_columns and master_cols == final_columns and set(final_columns).issubset(set(pq_cols)):
                    total_rows = int(pq.read_metadata(parquet_path).num_rows)
                    fast_master_done = True
                elif (
                    _can_duckdb_hash_direct_pii(sample_norm, pii_columns, pii_kind_by_col, scrub_cols)
                    and set(final_columns).issubset(set(pq_cols))
                    and not any(is_internal_column(c) for c in final_columns)
                ):
                    from .config import open_duckdb_connection

                    pii_set = set(pii_columns)
                    params: list[Any] = []
                    select_parts: list[str] = []
                    for col in final_columns:
                        q = _duckdb_quote_ident(col)
                        if col in pii_set:
                            select_parts.append(
                                f"CASE WHEN {q} IS NULL OR CAST({q} AS VARCHAR) = '' THEN '' "
                                f"ELSE 'sha256:' || substr(sha256(? || CAST({q} AS VARCHAR)), 1, 16) END AS {q}"
                            )
                            params.append(salt)
                        else:
                            select_parts.append(q)
                    params.append(str(parquet_path))
                    from .sql_utils import duckdb_csv_safe_projection

                    spill_base = run_dir / ".duckdb_tmp"
                    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False, heavy=True) as con_m:
                        con_m.execute(
                            f"COPY (SELECT {', '.join(select_parts)} FROM read_parquet(?)) "
                            f"TO '{parquet_tmp_path.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)",
                            params,
                        )
                        pq_rel = f"read_parquet('{parquet_tmp_path.as_posix()}')"
                        safe_csv_proj = duckdb_csv_safe_projection(con_m, pq_rel)
                        con_m.execute(
                            f"COPY (SELECT {safe_csv_proj} FROM {pq_rel}) "
                            f"TO '{tmp_path.as_posix()}' (HEADER, DELIMITER ',', NULL '')"
                        )
                    try:
                        spill_base.rmdir()
                    except OSError:
                        pass
                    total_rows = int(pq.read_metadata(parquet_tmp_path).num_rows)
                    os.replace(tmp_path, csv_path)
                    os.replace(parquet_tmp_path, parquet_path)
                    fast_master_done = True
            except Exception as fast_exc:
                log.info("DuckDB master fast-path skipped (%s: %s)", type(fast_exc).__name__, fast_exc)
                tmp_path.unlink(missing_ok=True)
                parquet_tmp_path.unlink(missing_ok=True)
                fast_master_done = False

        if not fast_master_done:
            # Lock Arrow schema up front across chunks (coerce non-PII numeric/datetime reliably)
            sample_masked = _mask_governance_frame(sample_norm.copy(), pii_columns, pii_kind_by_col, scrub_cols, salt)
            sample_pq = _prepare_parquet_frame(sample_masked, iso_datetime_cols, duckdb_types=duckdb_types)
            pa_fields: list[pa.Field] = []
            for col in sample_pq.columns:
                col_name = str(col)
                if col_name in pii_columns:
                    pa_fields.append(pa.field(col_name, pa.string()))
                elif col_name in iso_datetime_cols:
                    pa_fields.append(pa.field(col_name, pa.timestamp("us")))
                elif pd.api.types.is_bool_dtype(sample_pq[col]):
                    pa_fields.append(pa.field(col_name, pa.bool_()))
                elif pd.api.types.is_integer_dtype(sample_pq[col]):
                    pa_fields.append(pa.field(col_name, pa.int64()))
                elif pd.api.types.is_numeric_dtype(sample_pq[col]):
                    pa_fields.append(pa.field(col_name, pa.float64()))
                else:
                    pa_fields.append(pa.field(col_name, pa.string()))
            locked_schema = pa.schema(pa_fields)

            wrote_header = False
            pq_writer: pq.ParquetWriter | None = None
            try:
                pq_writer = pq.ParquetWriter(str(parquet_tmp_path), locked_schema, compression="snappy")
                for chunk in pd.read_csv(csv_path, encoding="utf-8", chunksize=100_000, dtype=master_string_dtypes or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES):
                    chunk = enforce_iso_formats(normalize_headers(chunk))
                    chunk = chunk.loc[:, [c for c in chunk.columns if not is_internal_column(str(c))]]
                    chunk = _mask_governance_frame(chunk, pii_columns, pii_kind_by_col, scrub_cols, salt)
                    _sanitize_csv_strings_frame(chunk).to_csv(tmp_path, mode="w" if not wrote_header else "a", header=not wrote_header, index=False, encoding="utf-8")
                    wrote_header = True
                    pq_chunk = _prepare_parquet_frame(chunk, iso_datetime_cols, duckdb_types=duckdb_types)
                    for field_item in locked_schema:
                        fname = field_item.name
                        if pa.types.is_integer(field_item.type) and not pd.api.types.is_integer_dtype(pq_chunk[fname]):
                            pq_chunk[fname] = pd.to_numeric(pq_chunk[fname], errors="coerce").astype("Int64")
                    table = pa.Table.from_pandas(pq_chunk[final_columns], schema=locked_schema, preserve_index=False, safe=False)
                    pq_writer.write_table(table)
                    total_rows += len(chunk)
                if pq_writer is not None:
                    pq_writer.close()
                    pq_writer = None
                if wrote_header:
                    os.replace(tmp_path, csv_path)
                    os.replace(parquet_tmp_path, parquet_path)
            except Exception as exc:
                if pq_writer is not None:
                    pq_writer.close()
                tmp_path.unlink(missing_ok=True)
                parquet_tmp_path.unlink(missing_ok=True)
                log.exception("Could not stream privacy-masked master_analytics exports")
                raise RuntimeError("Could not write privacy-masked master_analytics exports") from exc
    else:
        use_parquet_source = False
        if csv_path.name == "final_analytics_dataset.csv" and parquet_path.is_file():
            try:
                pq_names = [str(f.name) for f in pq.read_schema(parquet_path)]
                if [snake_case(c) for c in pq_names] == [snake_case(c) for c in master_cols]:
                    use_parquet_source = True
            except Exception:
                use_parquet_source = False
        if use_parquet_source:
            frame = pd.read_parquet(parquet_path)
        else:
            frame = pd.read_csv(csv_path, encoding="utf-8", dtype=master_string_dtypes or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES) if csv_path.exists() else pd.DataFrame()
        frame = normalize_headers(frame)
        frame = enforce_iso_formats(frame)
        frame = frame.loc[:, [column for column in frame.columns if not is_internal_column(str(column))]]

        pii_report = pii_column_report(frame, protected_join_keys=protected_join_keys)
        pii_columns = [item["column"] for item in pii_report]
        pii_kind_by_col = {item["column"]: item.get("kind") for item in pii_report}
        scrub_cols = {item["column"] for item in pii_report if item["kind"] in {"email-in-text", "phone-in-text"}}
        retained_unmasked_ids = _retained_unmasked_identifier_columns(frame, pii_columns)
        iso_datetime_cols = _detect_iso_datetime_columns(frame, pii_columns)
        masked = _mask_governance_frame(frame, pii_columns, pii_kind_by_col, scrub_cols, salt)
        final_columns = list(masked.columns)
        total_rows = int(len(masked))

        if not masked.empty:
            # Atomic replace: never truncate the only copy of the master export before the new one is on disk.
            tmp_path = csv_path.with_suffix(".csv.tmp")
            _sanitize_csv_strings_frame(masked).to_csv(tmp_path, index=False, encoding="utf-8")
            os.replace(tmp_path, csv_path)
            parquet_fd, parquet_tmp_name = tempfile.mkstemp(prefix=".master_analytics.", suffix=".parquet.tmp", dir=run_dir)
            os.close(parquet_fd)
            parquet_tmp_path = Path(parquet_tmp_name)
            try:
                pq_ready = _prepare_parquet_frame(masked, iso_datetime_cols, duckdb_types=duckdb_types)
                with parquet_tmp_path.open("wb") as parquet_file:
                    pq_ready.to_parquet(parquet_file, index=False, engine="pyarrow", compression="snappy")
                os.replace(parquet_tmp_path, parquet_path)
                del pq_ready
            except Exception as exc:
                parquet_tmp_path.unlink(missing_ok=True)
                log.exception("Could not write privacy-masked master_analytics.parquet")
                raise RuntimeError("Could not write privacy-masked master_analytics.parquet") from exc
            finally:
                del masked
                gc.collect()

    # Apply the same protection to canonical table exports (cleaned_* and eligible_analytics_dataset) that may contain PII.
    export_candidates = [p for p in run_dir.glob("cleaned_*.csv") if p != csv_path]
    for extra_csv in ("final_analytics_dataset.csv", "eligible_analytics_dataset.csv"):
        candidate_csv = run_dir / extra_csv
        if candidate_csv.is_file() and candidate_csv != csv_path:
            export_candidates.append(candidate_csv)
    known_pii_map = {col: pii_kind_by_col.get(col, "pii") for col in pii_columns}

    def _protect_single_export(export_path: Path) -> list[str]:
        discovered: list[str] = []
        try:
            with export_path.open("r", encoding="utf-8", errors="replace", newline="") as _hdr_fh:
                import csv as _csv_hdr
                header_cols = next(_csv_hdr.reader(_hdr_fh), [])
            string_dtype_map = {col: "string" for col in header_cols if _is_preserved_string_code(col)}
            safe_header_cols = [sanitize_csv_header(col) for col in header_cols]
            header_needs_sanitize = safe_header_cols != header_cols
            sample_threshold_bytes = min(large_threshold_bytes, 256 * 1024)
            if export_path.stat().st_size > sample_threshold_bytes:
                sample_exp = enforce_iso_formats(pd.read_csv(export_path, encoding="utf-8", nrows=2000, dtype=string_dtype_map or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES))
                export_report = pii_column_report(sample_exp, protected_join_keys=protected_join_keys)
                export_cols = [item["column"] for item in export_report]
                export_kind = {item["column"]: item.get("kind") for item in export_report}
                export_scrub = {item["column"] for item in export_report if item["kind"] in {"email-in-text", "phone-in-text"}}
                for col in sample_exp.columns:
                    if col in known_pii_map and col not in export_cols:
                        export_cols.append(col)
                        export_kind[col] = known_pii_map[col]
                discovered.extend(export_cols)
                if export_cols or header_needs_sanitize:
                    if not (
                        export_cols
                        and list(sample_exp.columns) == header_cols
                        and _can_duckdb_hash_direct_pii(sample_exp, export_cols, export_kind, export_scrub)
                        and _duckdb_hash_csv_in_place(export_path, header_cols, export_cols, salt)
                    ):
                        tmp_exp = export_path.with_suffix(".csv.tmp")
                        wrote_exp = False
                        for exp_chunk in pd.read_csv(export_path, encoding="utf-8", chunksize=100_000, dtype=string_dtype_map or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES):
                            exp_chunk = _mask_governance_frame(enforce_iso_formats(exp_chunk), export_cols, export_kind, export_scrub, salt)
                            safe_chunk = _sanitize_csv_strings_frame(exp_chunk)
                            if safe_chunk.columns.tolist() != [sanitize_csv_header(c) for c in safe_chunk.columns]:
                                safe_chunk.columns = [sanitize_csv_header(c) for c in safe_chunk.columns]
                            safe_chunk.to_csv(tmp_exp, mode="w" if not wrote_exp else "a", header=not wrote_exp, index=False, encoding="utf-8")
                            wrote_exp = True
                        if wrote_exp:
                            os.replace(tmp_exp, export_path)
                return discovered
            raw_sample = pd.read_csv(export_path, encoding="utf-8", dtype=string_dtype_map or None, low_memory=False, keep_default_na=False, na_values=_DUCKDB_CSV_NA_VALUES)
        except Exception:
            return discovered
        export = enforce_iso_formats(raw_sample)
        iso_changed = not export.equals(raw_sample)
        protected = export
        num_changed = False
        for column in protected.columns:
            if column not in pii_columns and not _is_preserved_string_code(column) and pd.api.types.is_object_dtype(protected[column]):
                parsed = pd.to_numeric(protected[column], errors="coerce")
                non_null = protected[column].notna().sum()
                if non_null and parsed.notna().sum() / non_null >= 0.95:
                    protected[column] = parsed
                    num_changed = True
        export_report = pii_column_report(protected, protected_join_keys=protected_join_keys)
        export_cols = [item["column"] for item in export_report]
        export_kind = {item["column"]: item.get("kind") for item in export_report}
        export_scrub = {item["column"] for item in export_report if item["kind"] in {"email-in-text", "phone-in-text"}}
        for col in protected.columns:
            if col in known_pii_map and col not in export_cols:
                export_cols.append(col)
                export_kind[col] = known_pii_map[col]
        discovered.extend(export_cols)
        if export_cols or iso_changed or num_changed or header_needs_sanitize or list(protected.columns) != header_cols:
            if not (
                not iso_changed
                and not num_changed
                and list(protected.columns) == header_cols
                and len(protected) >= 10_000
                and _can_duckdb_hash_direct_pii(protected, export_cols, export_kind, export_scrub)
                and _duckdb_hash_csv_in_place(export_path, header_cols, export_cols, salt)
            ):
                protected = _mask_governance_frame(protected, export_cols, export_kind, export_scrub, salt)
                tmp_small = export_path.with_suffix(".csv.tmp")
                safe_small = _sanitize_csv_strings_frame(protected)
                safe_small.columns = [sanitize_csv_header(c) for c in safe_small.columns]
                safe_small.to_csv(tmp_small, index=False, encoding="utf-8")
                os.replace(tmp_small, export_path)
        del raw_sample, export, protected
        return discovered

    if export_candidates:
        any_large_export = any(p.exists() and p.stat().st_size > 10 * 1024 * 1024 for p in export_candidates)
        if any_large_export or len(export_candidates) == 1:
            for exp_path in export_candidates:
                for c in _protect_single_export(exp_path):
                    if c not in pii_columns:
                        pii_columns.append(c)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(4, len(export_candidates))) as _gov_exp_pool:
                for extra_cols in _gov_exp_pool.map(_protect_single_export, export_candidates):
                    for c in extra_cols:
                        if c not in pii_columns:
                            pii_columns.append(c)
        gc.collect()

    detail = {item["column"]: item for item in pii_report}
    audit_rows = [
        {"column": column, "detection": detail.get(column, {}).get("detection", "column-name-or-value-pattern"),
         "kind": detail.get(column, {}).get("kind", ""), "action": "masked_or_hashed",
         "business_rule": "PII excluded or protected in business handoff"}
        for column in pii_columns
    ] + [
        {"column": column, "detection": "column-name", "kind": "identifier-retained-unmasked",
         "action": "retained_unmasked", "business_rule": "Identifier retained unmasked for joins/analysis; treat as personal data and confirm lawful basis before sharing"}
        for column in retained_unmasked_ids
    ]
    pii_audit = pd.DataFrame(audit_rows, columns=["column", "detection", "kind", "action", "business_rule"])
    privacy_path = run_dir / "Privacy_&_PII_Audit.csv"
    _sanitize_csv_strings_frame(pii_audit).to_csv(privacy_path, index=False, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "utc_timestamp": utc_now(),
        "dataset_owner": "Data Owners / Pipeline Operator",
        "recommended_refresh_cadence": "On source refresh",
        "pipeline_version": "enterprise-governance-v1",
        "input_sha256": raw_checksums,
        "pii_columns": pii_columns,
        # Deprecated field is empty: these identifiers are explicitly not pseudonymized.
        "pseudonymous_id_columns": [],
        "privacy_actions": {
            **{str(column): "masked_or_hashed" for column in pii_columns},
            **{str(column): "retained_unmasked" for column in retained_unmasked_ids},
        },
        "retained_unmasked_columns": retained_unmasked_ids,
        "masking": {"method": "sha256-salted-truncated", "applies_to": pii_columns, "salt_source": salt_source},
        "raw_baseline_directory": "raw/",
        "row_count": total_rows,
        "column_count": int(len(final_columns)),
    }
    privacy_md = ["# Privacy & PII Audit", "", f"- Run ID: `{run_id}`",
                  f"- UTC timestamp: `{manifest['utc_timestamp']}`",
                  f"- Dataset owner: Data Owners / Pipeline Operator",
                  f"- Recommended refresh: On source refresh",
                  "", "| Column | Detection | Action |", "|---|---|---|"]
    if audit_rows:
        privacy_md.extend(f"| {row['column']} | {row['detection']} ({row['kind']}) | {row['action']} |" for row in audit_rows)
    else:
        privacy_md.append("| No direct PII detected by name or value patterns | N/A | N/A |")
    privacy_md.extend(["", f"- Masking salt source: {salt_source}",
                       "- Detection is heuristic (column names + value patterns on a sample). It cannot prove the absence of PII in free text; review before external sharing."])
    (run_dir / "privacy_pii_audit.md").write_text("\n".join(privacy_md) + "\n", encoding="utf-8")

    # Placeholder only. The real row/metric tie-out is written by finalize_reconciliation_signoff()
    # once the pipeline has computed it; until then the status must not claim PASS.
    _write_signoff(run_dir, run_id=run_id, utc_timestamp=manifest["utc_timestamp"], master_rows=total_rows, reconciliation=None)
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for generated in run_dir.iterdir():
        if generated.is_file() and generated.parent == run_dir:
            try:
                os.chmod(generated, 0o600)
            except (OSError, NotImplementedError):
                pass

    return {
        "pii_columns": pii_columns,
        "raw_checksums": raw_checksums,
        "utc_timestamp": manifest["utc_timestamp"],
        "row_count": total_rows,
    }


def _write_signoff(run_dir: Path, *, run_id: str, utc_timestamp: str, master_rows: int | None,
                   reconciliation: dict | None) -> dict[str, object]:
    """Write metric_reconciliation_signoff.csv from REAL counts; never a hard-coded PASS."""
    rc = (reconciliation or {}).get("row_counts") or {}
    mt = (reconciliation or {}).get("metric_totals") or {}
    row: dict[str, object] = {
        "run_id": run_id, "utc_timestamp": utc_timestamp, "raw_rows": None, "duplicate_rows": None,
        "conflicting_key_rows": None, "blank_or_sparse_rows": None, "quarantined_rows": None, "eligible_rows": None,
        "master_export_rows": master_rows, "metric_raw_total": mt.get("raw_normalized_total"),
        "metric_after_dedup": mt.get("after_deduplication_total"),
        "exact_duplicate_metric_removed": mt.get("exact_duplicate_metric_removed"),
        "conflict_quarantined_metric_value": mt.get("conflict_quarantined_metric_value"),
        "metric_eligible_total": (
            mt.get("net_revenue_value") if rc.get("grain_counts") else mt.get("all_eligible_revenue")
        ),
        "gross_sales": mt.get("gross_sales_value"), "matched_returns": mt.get("matched_returns_value"),
        "excluded_cancelled_sales": mt.get("excluded_cancelled_sales_value"),
        "net_revenue": mt.get("net_revenue_value"), "unmatched_returns": mt.get("unmatched_returns_value"),
        "net_after_all_credits": mt.get("net_after_all_credits_value"),
        "gross_eligible_sales": mt.get("gross_sales_value"),
        "matched_returns_credits": mt.get("matched_returns_value"),
        "unmatched_credit_notes": mt.get("unmatched_returns_value"),
        "net_merchandise_revenue": mt.get("net_merchandise_revenue"),
        "primary_revenue_label": mt.get("primary_revenue_label"),
        "primary_revenue_value": mt.get("primary_revenue_value"),
        "non_merchandise_shipping_fees": mt.get("shipping_fees_manual_adjustments"),
        "total_source_orders": ((rc.get("grain_counts") or {}).get("total_source_orders")),
        "eligible_orders": ((rc.get("grain_counts") or {}).get("eligible_orders")),
        "eligible_item_rows": ((rc.get("grain_counts") or {}).get("eligible_item_rows")),
        "eligible_source_items": ((rc.get("grain_counts") or {}).get("eligible_source_items")),
        "reconciliation_adjustment_rows": rc.get("reconciliation_adjustment_rows", 0),
        "mixed_currency": "YES" if mt.get("mixed_currency") else "NO",
        "eligible_minus_raw_net": None, "returns_netted": "UNKNOWN", "reconciliation_status": "NOT_VERIFIED",
        "status_reason": "Row/metric reconciliation was not supplied to the governance step.",
        "currency_format": "#,##0.00",
    }
    if rc.get("raw_ingested_rows") is not None:
        raw = int(rc.get("raw_ingested_rows") or 0)
        dup = int(rc.get("duplicate_rows_removed") or 0)
        conflict_rows = int(rc.get("conflicting_key_rows") or 0)
        blank = int(rc.get("blank_rows_removed") or 0) + int(rc.get("sparse_rows_removed") or 0)
        quar = int(rc.get("business_rule_quarantined_rows") or 0)
        adjustments = int(rc.get("reconciliation_adjustment_rows") or 0)
        elig = int(rc.get("eligible_rows") or 0)
        row.update({"raw_rows": raw, "duplicate_rows": dup, "conflicting_key_rows": conflict_rows,
                    "blank_or_sparse_rows": blank, "quarantined_rows": quar, "eligible_rows": elig})
        problems = []
        grain_counts = rc.get("grain_counts") or {}
        if not grain_counts and raw - dup - conflict_rows - blank - quar + adjustments != elig:
            problems.append(
                f"raw-duplicates-conflicting_keys-blank-quarantined+reconciliation-adjustments="
                f"{raw - dup - conflict_rows - blank - quar + adjustments:,} != eligible={elig:,}"
            )
        if conflict_rows > 0 and not mt.get("conflict_quarantine_logged", True):
            problems.append(f"{conflict_rows:,} conflicting duplicate primary-key rows were not isolated cleanly")
        if mt.get("mixed_currency") and not mt.get("fx_converted") and mt.get("primary_revenue_value") is not None:
            problems.append(
                "Mixed currencies detected without verified FX conversion, yet primary_revenue_value contains a scalar cross-currency sum"
            )
        if mt.get("currency_partitions"):
            for part in mt.get("currency_partitions") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("conserves") is False or abs(float(part.get("conservation_diff") or 0.0)) > 0.01:
                    problems.append(
                        f"Currency partition {part.get('currency_code', '?')} failed conservation check "
                        f"(diff={float(part.get('conservation_diff') or 0.0):,.2f})"
                    )
        if (
            not grain_counts
            and mt.get("raw_normalized_total") is not None
            and mt.get("after_deduplication_total") is not None
            and (
                mt.get("exact_duplicate_metric_removed") is not None
                or mt.get("conflict_quarantined_metric_value") is not None
            )
        ):
            expected_dedup = (
                float(mt["raw_normalized_total"])
                - float(mt.get("blank_sparse_metric_removed") or 0.0)
                - float(mt.get("exact_duplicate_metric_removed") or 0.0)
                - float(mt.get("conflict_quarantined_metric_value") or 0.0)
            )
            dedup_gap = expected_dedup - float(mt["after_deduplication_total"])
            if abs(dedup_gap) > 0.01:
                problems.append(
                    f"Dedup/conflict conservation gap: raw ({float(mt['raw_normalized_total']):,.2f}) - accounted removals "
                    f"!= after_dedup ({float(mt['after_deduplication_total']):,.2f}); diff={dedup_gap:+,.2f}"
                )
        if grain_counts:
            total_source_orders = grain_counts.get("total_source_orders")
            eligible_orders = grain_counts.get("eligible_orders")
            order_mart_rows = grain_counts.get("order_mart_rows")
            eligible_item_rows = grain_counts.get("eligible_item_rows")
            eligible_source_items = grain_counts.get("eligible_source_items")
            required_grain_counts = {
                "total_source_orders": total_source_orders,
                "eligible_orders": eligible_orders,
                "order_mart_rows": order_mart_rows,
                "eligible_item_rows": eligible_item_rows,
                "eligible_source_items": eligible_source_items,
            }
            missing_grain_counts = [name for name, value in required_grain_counts.items() if value is None]
            if missing_grain_counts:
                problems.append("Missing required grain-aware row counts: " + ", ".join(missing_grain_counts))
            if str(grain_counts.get("grain_counts_status") or "").upper() != "PASS":
                problems.append(
                    "Grain-aware source reconciliation status is "
                    + str(grain_counts.get("grain_counts_status") or "missing")
                )
            if master_rows is None:
                problems.append("Order-grain master export row count is missing.")
            elif (
                total_source_orders is not None
                and master_rows != int(total_source_orders)
                and not (eligible_orders is not None and master_rows == int(eligible_orders))
            ):
                problems.append(
                    f"order-grain master rows {master_rows:,} != source orders {int(total_source_orders):,} "
                    f"(and != eligible orders {int(eligible_orders) if eligible_orders is not None else 'missing'})"
                )
            if total_source_orders is not None and order_mart_rows is not None and int(order_mart_rows) != int(total_source_orders):
                problems.append(
                    f"order-grain mart rows {int(order_mart_rows):,} != source orders {int(total_source_orders):,}"
                )
            if eligible_orders is not None and rc.get("eligible_rows") is not None and int(eligible_orders) != int(rc["eligible_rows"]):
                problems.append(
                    f"eligible source orders {int(eligible_orders):,} != eligible row count {int(rc['eligible_rows']):,}"
                )
            if eligible_item_rows is None or eligible_source_items is None or int(eligible_item_rows) != int(eligible_source_items):
                problems.append(
                    f"eligible item rows {eligible_item_rows if eligible_item_rows is not None else 'missing'} != "
                    f"eligible source items {eligible_source_items if eligible_source_items is not None else 'missing'}"
                )
        elif master_rows is not None and master_rows != elig:
            problems.append(f"master export rows {master_rows:,} != eligible rows {elig:,}")
        after, eligible_total = mt.get("after_deduplication_total"), (
            mt.get("net_revenue_value") if grain_counts else mt.get("all_eligible_revenue")
        )
        if after is not None and eligible_total is not None:
            delta = float(eligible_total) - float(after)
            row["eligible_minus_raw_net"] = round(delta, 2)
            # Eligible > raw net means negative rows were dropped, not netted: headline is gross of returns.
            row["returns_netted"] = "NO" if abs(delta) > 0.01 else "YES"
        if mt.get("returns_netted") is True:
            row["returns_netted"] = "YES"
            gross, matched = mt.get("gross_sales_value"), mt.get("matched_returns_value")
            net = mt.get("net_after_all_credits_value")
            unmatched = float(mt.get("unmatched_returns_value") or 0)
            if None not in (gross, matched, net) and abs(float(gross) - float(matched) - unmatched - float(net)) > 0.01:
                problems.append(
                    f"gross {float(gross):,.2f} - matched returns {float(matched):,.2f} - "
                    f"unmatched credits {unmatched:,.2f} != net merchandise revenue {float(net):,.2f}"
                )
        elif mt.get("returns_netted") is False:
            row["returns_netted"] = "NO"
        elif mt.get("returns_netted") is None and mt.get("returns_data_present") is False:
            row["returns_netted"] = "NOT_APPLICABLE"
        elif mt.get("returns_netted") is None and not mt.get("returns_note") and abs(float(row["eligible_minus_raw_net"] or 0)) <= 0.01:
            row["returns_netted"] = "NOT_APPLICABLE"
        if grain_counts:
            required_financials = {
                "gross_sales": mt.get("gross_sales_value"),
                "matched_returns": mt.get("matched_returns_value"),
                "excluded_cancelled_sales": mt.get("excluded_cancelled_sales_value"),
                "net_revenue": mt.get("net_revenue_value"),
                "primary_revenue_value": mt.get("primary_revenue_value"),
                "non_merchandise_shipping_fees": mt.get("shipping_fees_manual_adjustments"),
            }
            missing_financials = [name for name, value in required_financials.items() if value is None]
            if missing_financials:
                problems.append("Missing required grain-aware financial values: " + ", ".join(missing_financials))
            elif abs(
                float(mt["gross_sales_value"]) - float(mt["excluded_cancelled_sales_value"])
                - float(mt["net_revenue_value"])
            ) > 0.01:
                problems.append("gross_sales - excluded_cancelled_sales != eligible net_revenue")
            if mt.get("primary_revenue_value") is not None and mt.get("net_revenue_value") is not None and abs(
                float(mt["primary_revenue_value"]) - float(mt["net_revenue_value"])
            ) > 0.01:
                problems.append("primary_revenue_value != grain-aware net_revenue")
        for difference_key, bridge_name in (
            ("net_reconciliation_difference", "gross merchandise - matched returns - unmatched credits = net merchandise"),
            ("revenue_reconciliation_difference", "net merchandise + non-merchandise charges = net reconciled revenue"),
        ):
            difference = mt.get(difference_key)
            if difference is not None and abs(float(difference)) >= 0.01:
                problems.append(f"{bridge_name} difference is {float(difference):,.2f}")
        row["reconciliation_status"] = "FAIL" if problems else "PASS"
        row["status_reason"] = "; ".join(problems) if problems else (
            "Row counts tie out. " + (
                "Matched and unmatched credits were netted: Gross Eligible Sales - Matched Returns/Credits - "
                "Unmatched Credit Notes = Net Merchandise Revenue."
                if row["returns_netted"] == "YES" and mt.get("returns_netted") is True else
                "No source return or credit-note table was present; order cancellations were excluded and reconciled cleanly."
                if row["returns_netted"] == "NOT_APPLICABLE" and mt.get("returns_data_present") is False else
                "Eligible revenue differs from raw net revenue: returns/cancellations were excluded, not netted."
                if row["returns_netted"] == "NO" else "Eligible revenue equals raw net revenue."))
    pd.DataFrame([row]).to_csv(run_dir / "metric_reconciliation_signoff.csv", index=False, encoding="utf-8")
    return row


def finalize_reconciliation_signoff(run_dir: Path, dataset_reconciliation: dict | None) -> dict[str, object]:
    """Re-write the sign-off with the pipeline's real reconciliation (call after quality_report.json exists)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    result = _write_signoff(run_dir, run_id=str(manifest.get("run_id") or run_dir.name),
                            utc_timestamp=str(manifest.get("utc_timestamp") or utc_now()),
                            master_rows=manifest.get("row_count"), reconciliation=dataset_reconciliation)
    rc = (dataset_reconciliation or {}).get("row_counts") or {}
    if rc and manifest_path.is_file():
        manifest["raw_row_count"] = rc.get("raw_ingested_rows")
        manifest["reconciliation_status"] = result.get("reconciliation_status")
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def apply_qa_result(run_dir: Path, qa_result: dict | None) -> dict[str, object]:
    """Propagate the package QA gate outcome into the sign-off CSV and run manifest.

    Before this existed the sign-off said ``reconciliation_status = PASS`` while ``qa_audit_report.json`` said FAIL.
    A crashed or missing gate counts as FAIL: an unverified package must never read as verified.
    """
    run_dir = Path(run_dir)
    checks = (qa_result or {}).get("checks") or {}
    failed = [name for name, check in checks.items() if (check or {}).get("status") != "PASS"]
    if not qa_result:
        failed = ["qa_gate_did_not_run"]
    qa_status = "PASS" if qa_result and qa_result.get("overall") == "PASS" and not failed else "FAIL"
    reconciliation_failed = any(name in failed for name in ("reconciliation", "canonical_revenue_consistency"))
    signoff_path = run_dir / "metric_reconciliation_signoff.csv"
    outcome: dict[str, object] = {"qa_status": qa_status, "qa_failed_checks": "; ".join(failed)}
    if signoff_path.is_file():
        frame = pd.read_csv(signoff_path)
        if not frame.empty:
            if str(frame.loc[0].get("reconciliation_status", "")).upper() == "FAIL":
                reconciliation_failed = True
                qa_status = "FAIL"
                failed = list(dict.fromkeys([*failed, "metric_reconciliation_signoff"]))
                outcome["qa_status"] = qa_status
                outcome["qa_failed_checks"] = "; ".join(failed)
            frame["qa_status"], frame["qa_failed_checks"] = qa_status, outcome["qa_failed_checks"]
            if reconciliation_failed:
                frame.loc[0, "reconciliation_status"] = "FAIL"
                reason = str(frame.loc[0, "status_reason"]) if "status_reason" in frame.columns and pd.notna(frame.loc[0, "status_reason"]) else ""
                frame.loc[0, "status_reason"] = (reason + " " if reason else "") + "Package QA gate failed: " + "; ".join(failed) + "."
            frame.to_csv(signoff_path, index=False, encoding="utf-8")
            outcome["reconciliation_status"] = frame.loc[0, "reconciliation_status"]
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["qa_status"], manifest["qa_failed_checks"] = qa_status, failed
        if reconciliation_failed:
            manifest["reconciliation_status"] = "FAIL"
            manifest["qa_status"] = "FAIL"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if reconciliation_failed:
        report_path = run_dir / "reconciliation_report.md"
        if report_path.is_file():
            report = report_path.read_text(encoding="utf-8")
            report = re.sub(
                r"(?m)^\*\*Status:\*\* .*?$",
                "**Status:** FAIL — the metric reconciliation signoff or canonical revenue check failed.",
                report,
                count=1,
            )
            note = "Metric reconciliation signoff status: FAIL; QA cannot report PASS."
            if note not in report:
                report = re.sub(r"(?m)^\*\*Status:.*?$", lambda match: match.group(0) + "\n\n" + note, report, count=1)
            report_path.write_text(report, encoding="utf-8")
        index_path = run_dir / "00_README_deliverables_index.md"
        if index_path.is_file():
            index = index_path.read_text(encoding="utf-8")
            index = re.sub(
                r"(?m)^- \*\*Reconciliation:\*\* ALL CHECKS PASS.*$",
                "- **Reconciliation:** CHECKS FAIL — see reconciliation_report.md and metric_reconciliation_signoff.csv.",
                index,
                count=1,
            )
            index_path.write_text(index, encoding="utf-8")
    return outcome


# --------------------------------------------------------------------------------------------------
# Sidecar exports (quarantined_rows.csv, outlier_flags.csv, invalid_timestamp_flags.csv, future_date_flags.csv)
# These carry row snapshots / raw values and were previously written unmasked. They are written to a temporary
# ``*.unmasked.tmp`` path and only the protected copy ever reaches the deliverable file name.
# --------------------------------------------------------------------------------------------------

_SIDECAR_VALUE_COLUMNS = ("value", "q1", "q3", "iqr", "lower_bound", "upper_bound", "original_value", "raw_value", "invalid_value")
_SIDECAR_NAME_COLUMNS = ("column_name", "column")


def pii_salt(run_id: str) -> tuple[str, str]:
    """Salt for PII hashing and its provenance label (shared by the master export and every sidecar)."""
    pepper = os.environ.get("DATAPILOT_PII_PEPPER", "")
    salt = hashlib.sha256((run_id + pepper).encode("utf-8")).hexdigest()
    return salt, ("run_id+DATAPILOT_PII_PEPPER" if pepper else "run_id_only (weak: set DATAPILOT_PII_PEPPER)")


def is_pii_column_name(name: object) -> bool:
    key = snake_case(name).lower()
    if key in JOIN_KEY_PII_ALLOWLIST:
        return False
    if key in _MACRO_GEOGRAPHY_COLUMNS or _MACRO_GEOGRAPHY_RE.search(key):
        return False
    return (key == "city" or bool(_PII_STRONG_NAME.search(key))) and not _PII_NAME_EXEMPT.search(key)


# Phone numbers inside free text: international (+CC ...), grouped Indian (99999 88888), US (555-123-4567), bare 10-digit mobiles.
_FREE_TEXT_PHONE = re.compile(
    r"(?<![A-Za-z0-9.])(?:\+\d{1,3}[ -]?\d[\d -]{7,12}\d|\d{5}[ -]\d{5}|\d{3}[ -]\d{3}[ -]\d{4}|[6-9]\d{9})(?![A-Za-z0-9.])"
)


def _scrub_text(text: str, salt: str) -> str:
    """Mask PII patterns that appear inside free text, leaving the surrounding text intact."""
    def sub(pattern: re.Pattern[str], value: str) -> str:
        return pattern.sub(lambda m: str(mask_pii_value(m.group(0), salt)), value)
    out = text
    if "@" in out:
        out = sub(EMAIL_RE, out)
    out = sub(SSN_RE, out)
    out = sub(PAN_RE, out)
    out = sub(_FREE_TEXT_PHONE, out)
    return out


def scrub_pii_text(value: object) -> object:
    """Salt-free pattern redaction for places that only need to hide PII (profile min/max, samples)."""
    if not isinstance(value, str):
        return value
    return _scrub_text(value, "profile-redaction")


def redact_profile_stats(name: str, column_type: str, minimum: object, maximum: object, mean: object = None, median: object = None,
                         sample_values: list[str] | None = None) -> tuple[object, object, object, object, bool]:
    """Profile min/max/mean/median must never expose raw PII (an email column's alphabetical min IS an email)."""
    flagged = is_pii_column_name(name)
    if not flagged and sample_values:
        flagged = _value_pii_kind([v for v in sample_values if isinstance(v, str)]) is not None
    if flagged:
        return "[redacted: PII]", "[redacted: PII]", None, None, True
    return scrub_pii_text(minimum), scrub_pii_text(maximum), mean, median, False


def _protect_snapshot(raw: str, salt: str) -> str:
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return _scrub_text(str(raw), salt)  # not JSON: still strip embedded patterns
    if not isinstance(data, dict):
        return _scrub_text(str(raw), salt)
    cleaned: dict[str, object] = {}
    for key, value in data.items():
        if value is None:
            cleaned[key] = None
        elif is_pii_column_name(key):
            cleaned[key] = mask_pii_value(value if isinstance(value, str) else str(value), salt)
        elif isinstance(value, str):
            cleaned[key] = _scrub_text(value, salt)
        else:
            cleaned[key] = value
    return json.dumps(cleaned, ensure_ascii=False)


def protected_output_path(final_path: Path) -> Path:
    """Where to write the UNMASKED version before protection; never the deliverable path."""
    final_path = Path(final_path)
    return final_path.with_name(final_path.name + ".unmasked.tmp")


def protect_sidecar_csv(src: Path, dest: Path, run_id: str, *, chunksize: int = 100_000) -> dict[str, int]:
    """Mask PII in a sidecar CSV and atomically write it to ``dest``. Raises on any failure (fail closed)."""
    src, dest = Path(src), Path(dest)
    salt, _ = pii_salt(run_id)
    tmp = dest.with_name(dest.name + ".protect.tmp")
    stats = {"rows": 0, "masked_cells": 0}
    try:
        try:
            header = list(pd.read_csv(src, nrows=0, dtype=str).columns)
        except pd.errors.EmptyDataError:
            dest.write_text("", encoding="utf-8")
            return stats
        name_col = next((c for c in header if c in _SIDECAR_NAME_COLUMNS), None)
        value_cols = [c for c in header if c in _SIDECAR_VALUE_COLUMNS]
        safe_header = [sanitize_csv_header(c) for c in header]
        wrote_header = False
        for chunk in pd.read_csv(src, dtype=str, keep_default_na=False, chunksize=chunksize):
            if "source_values_json" in chunk.columns:
                before = chunk["source_values_json"]
                chunk["source_values_json"] = before.map(lambda v: _protect_snapshot(v, salt) if v else v)
                stats["masked_cells"] += int((before != chunk["source_values_json"]).sum())
            if name_col and value_cols:
                hit = chunk[name_col].map(is_pii_column_name)
                if hit.any():
                    for col in value_cols:
                        chunk.loc[hit, col] = chunk.loc[hit, col].map(lambda v: mask_pii_value(v, salt) if v else v)
                    stats["masked_cells"] += int(hit.sum()) * len(value_cols)
            for col in chunk.columns:
                if col in {"source_values_json"} or col in value_cols and name_col:
                    continue
                series = chunk[col]
                if series.str.contains("@", regex=False).any():
                    chunk[col] = series.map(lambda v: _scrub_text(v, salt) if v else v)
            safe_chunk = _sanitize_csv_strings_frame(chunk)
            if safe_header != list(safe_chunk.columns):
                safe_chunk.columns = safe_header
            safe_chunk.to_csv(tmp, mode="a", header=not wrote_header, index=False, encoding="utf-8")
            wrote_header = True
            stats["rows"] += len(chunk)
        if not wrote_header:  # header-only file
            pd.DataFrame(columns=safe_header).to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, dest)
        return stats
    except Exception:
        tmp.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        raise
    finally:
        src.unlink(missing_ok=True)  # the unmasked intermediate never survives, success or failure


def finalize_sidecar(raw_path: Path, final_path: Path, run_id: str) -> dict[str, int] | None:
    """Protect ``raw_path`` -> ``final_path`` and fail closed if masking fails."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        return None
    return protect_sidecar_csv(raw_path, final_path, run_id)
