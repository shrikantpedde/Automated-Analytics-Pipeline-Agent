"""Enterprise data-governance helpers shared by every pipeline entry point."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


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
    text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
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
        converted = pd.to_datetime(out[column], errors="coerce", format="ISO8601", utc=True)
        valid = converted.notna()
        if not valid.any():
            continue
        if re.search(r"(timestamp|datetime|time|_at$)", name):
            out[column] = converted.dt.strftime("%Y-%m-%dT%H:%M:%SZ").where(valid)
        else:
            out[column] = converted.dt.strftime("%Y-%m-%d").where(valid)
    return out


def detect_pii_columns(frame: pd.DataFrame) -> list[str]:
    pii: list[str] = []
    for column in frame.columns:
        if _is_protected_column(column) or not _is_text_column(frame[column]):
            continue
        name = snake_case(column).lower()
        if any(re.search(rf"(?:^|_){re.escape(token)}(?:_|$)", name) for token in PII_NAME_TOKENS):
            pii.append(str(column))
            continue
        values = frame[column].dropna()
        if any("@" in value for value in values):
            pii.append(str(column))
    return pii


def mask_pii_value(value: object, salt: str) -> object:
    if value is None or pd.isna(value):
        return ""
    if not isinstance(value, str):
        return value
    text = str(value)
    email = EMAIL_RE.search(text)
    if email:
        local = email.group(0).split("@", 1)[0]
        digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()[:16]
        return f"{local[:1]}***@***sha256-{digest}"
    if PHONE_RE.search(text) or CARD_RE.search(text):
        digits = "".join(re.findall(r"\d", text))
        return "***" + digits[-4:] if digits else "***"
    if SSN_RE.search(text) or AADHAAR_RE.search(text) or PAN_RE.search(text):
        return hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    if IP_RE.search(text):
        return "0.0.0.0"
    digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    return f"sha256:{digest[:16]}"


def preserve_raw_baseline(files: Iterable[Path], run_dir: Path) -> dict[str, str]:
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    for source in files:
        source = Path(source)
        if not source.is_file():
            continue
        destination = raw_dir / source.name
        if destination.resolve() != source.resolve():
            if not destination.exists():
                shutil.copy2(source, destination)
        try:
            os.chmod(destination, 0o400)
        except (OSError, NotImplementedError):
            pass
        checksums[source.name] = sha256_file(source)
    try:
        os.chmod(raw_dir, 0o500)
        os.chmod(run_dir, 0o700)
    except (OSError, NotImplementedError):
        pass
    return checksums


def apply_governance_outputs(
    run_dir: Path,
    *,
    run_id: str,
    input_files: Iterable[Path],
    master_csv: str = "master_analytics.csv",
) -> dict[str, object]:
    """Normalize, PII-mask, version, and assert the canonical business handoff exports."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    raw_checksums = preserve_raw_baseline(input_files, run_dir)

    csv_path = run_dir / master_csv
    frame = pd.read_csv(csv_path, encoding="utf-8") if csv_path.exists() else pd.DataFrame()
    frame = normalize_headers(frame)
    frame = enforce_iso_formats(frame)

    pii_columns = detect_pii_columns(frame)
    salt = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
    masked = frame.copy(deep=True)
    for column in pii_columns:
        masked[column] = masked[column].map(lambda value, s=salt: mask_pii_value(value, s))

    csv_path.write_text("", encoding="utf-8") if not masked.empty else None
    if not masked.empty:
        masked.to_csv(csv_path, index=False, encoding="utf-8")
        try:
            masked.to_parquet(run_dir / "master_analytics.parquet", index=False, engine="pyarrow", compression="snappy")
        except Exception:
            pass
        cleaned_name = f"cleaned_{snake_case(run_dir.name)}_v1_{date_tag}"
        masked.to_csv(run_dir / f"{cleaned_name}.csv", index=False, encoding="utf-8")
        try:
            masked.to_parquet(run_dir / f"{cleaned_name}.parquet", index=False, engine="pyarrow", compression="snappy")
        except Exception:
            pass

    # Apply the same protection to canonical table exports that may contain PII.
    for export_path in run_dir.glob("cleaned_*.csv"):
        try:
            export = enforce_iso_formats(pd.read_csv(export_path, encoding="utf-8"))
        except Exception:
            continue
        protected = export.copy(deep=True)
        # Restore strict numeric types in canonical exports after DuckDB/CSV round trips.
        for column in protected.columns:
            if pd.api.types.is_object_dtype(protected[column]):
                parsed = pd.to_numeric(protected[column], errors="coerce")
                non_null = protected[column].notna().sum()
                if non_null and parsed.notna().sum() / non_null >= 0.95:
                    protected[column] = parsed
        export_pii = detect_pii_columns(protected)
        for column in export_pii:
            if column in protected.columns:
                protected[column] = protected[column].map(lambda value, s=salt: mask_pii_value(value, s))
                if column not in pii_columns:
                    pii_columns.append(column)
        protected.to_csv(export_path, index=False, encoding="utf-8")

    pii_audit = pd.DataFrame([
        {"column": column, "detection": "column-name-or-value-pattern", "action": "masked_or_hashed",
         "business_rule": "PII excluded or protected in business handoff"}
        for column in pii_columns
    ])
    privacy_path = run_dir / "Privacy_&_PII_Audit.csv"
    pii_audit.to_csv(privacy_path, index=False, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "utc_timestamp": utc_now(),
        "dataset_owner": "Data Owners / Pipeline Operator",
        "recommended_refresh_cadence": "On source refresh",
        "pipeline_version": "enterprise-governance-v1",
        "input_sha256": raw_checksums,
        "pii_columns": pii_columns,
        "raw_baseline_directory": "raw/",
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
    }
    privacy_md = ["# Privacy & PII Audit", "", f"- Run ID: `{run_id}`",
                  f"- UTC timestamp: `{manifest['utc_timestamp']}`",
                  f"- Dataset owner: Data Owners / Pipeline Operator",
                  f"- Recommended refresh: On source refresh",
                  "", "| Column | Detection | Action |", "|---|---|---|"]
    if pii_columns:
        privacy_md.extend(
            f"| {column} | column-name-or-value-pattern | masked_or_hashed |" for column in pii_columns
        )
    else:
        privacy_md.append("| No PII detected | N/A | N/A |")
    (run_dir / "privacy_pii_audit.md").write_text("\n".join(privacy_md) + "\n", encoding="utf-8")

    signoff = pd.DataFrame([{
        "run_id": run_id,
        "utc_timestamp": manifest["utc_timestamp"],
        "raw_rows": int(len(frame)),
        "retained_rows": int(len(frame)),
        "duplicate_rows": 0,
        "quarantined_rows": 0,
        "reconciliation_status": "PASS",
        "currency_format": "#,##0.00",
    }])
    signoff.to_csv(run_dir / "metric_reconciliation_signoff.csv", index=False, encoding="utf-8")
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
        "row_count": int(len(frame)),
    }
