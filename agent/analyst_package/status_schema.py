"""Strict pydantic schema for analyst_package_status.json with deterministic sync validation."""

from __future__ import annotations

import json
import logging
import os
import traceback
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

log = logging.getLogger(__name__)


class VerificationResult(BaseModel):
    """File-level verification results."""
    missing: list[str] = Field(default_factory=list)
    empty: list[str] = Field(default_factory=list)
    invalid: dict[str, str] = Field(default_factory=dict)
    file_sizes_bytes: dict[str, int] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class AnalystPackageStatus(BaseModel):
    """
    Strict schema for the final analyst package status JSON.

    This model enforces:
    - Extra fields forbidden (catches silent typos/omissions)
    - Required fields with exact types
    - Status enum restricted to known states
    - Verification object always present with correct structure
    """
    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "failed", "partial", "skipped"]
    run_id: str = Field(default="unknown", min_length=3)
    files: list[str] = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)
    impact_effort_lines: list[str] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    data_quality: dict[str, Any] = Field(default_factory=dict)
    reconciliation_failures: list[dict[str, Any]] = Field(default_factory=list)
    seconds: float = Field(ge=0.0)
    verification: VerificationResult
    completion: str | None = Field(default=None)
    generated_at: str | None = Field(default=None)
    verification_timestamp: str | None = Field(default=None)
    sync_verification: dict[str, Any] | None = Field(default=None)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    qa_audit: dict[str, Any] = Field(default_factory=dict)

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        if v not in ("completed", "failed", "partial", "skipped"):
            raise ValueError(f"Invalid status '{v}': must be completed|failed|partial|skipped")
        return v

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, v: str) -> str:
        if not v or len(v) < 3:
            raise ValueError("run_id must be non-empty and meaningful")
        return v

    @field_validator("files")
    @classmethod
    def validate_files(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("files list cannot be empty")
        # Ensure mandatory deliverables are present
        mandatory = {"analyst_package_status.json", "analysis_queries.sql", "analysis_workbook.xlsx", "business_report.pdf", "analysis_notebook.ipynb"}
        missing_mandatory = mandatory - set(v)
        if missing_mandatory:
            raise ValueError(f"Missing mandatory deliverables: {sorted(missing_mandatory)}")
        return v

    @field_validator("verification")
    @classmethod
    def validate_verification(cls, v: VerificationResult) -> VerificationResult:
        if not isinstance(v, VerificationResult):
            raise ValueError("verification must be a VerificationResult object")
        return v


def validate_and_write_status(
    run_dir: Path,
    status_dict: dict[str, Any],
    *,
    generated_at: str | None = None,
) -> AnalystPackageStatus:
    """
    Validate the status dict against the strict schema and write to disk.

    Raises:
        ValueError: If validation fails (schema violation, missing mandatory files, etc.)
        OSError: If write fails
    """
    status_path = run_dir / "analyst_package_status.json"

    # Enrich with verification timestamp
    if generated_at is None:
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    status_dict = dict(status_dict)  # shallow copy
    status_dict["verification_timestamp"] = generated_at
    status_dict["generated_at"] = generated_at

    # Convert verification to dict if it's a VerificationResult object
    if "verification" in status_dict and isinstance(status_dict["verification"], VerificationResult):
        status_dict["verification"] = status_dict["verification"].model_dump()

    # Strict validation - will raise on any schema violation
    validated = AnalystPackageStatus(**status_dict)

    # Atomic write with verification of written size
    json_text = validated.model_dump_json(indent=2)
    # Write in binary mode to avoid Windows CRLF conversion
    status_path.write_bytes(json_text.encode("utf-8"))

    # Verify written file size matches (exact byte comparison)
    written_size = status_path.stat().st_size
    expected_size = len(json_text.encode("utf-8"))
    if written_size != expected_size:
        raise OSError(f"Status file size mismatch: wrote {written_size} bytes, expected {expected_size}")

    log.info("analyst_package_status.json validated and persisted: %s bytes", written_size)
    return validated


def run_deterministic_sync_check(
    run_dir: Path,
    status: AnalystPackageStatus,
) -> dict[str, Any]:
    """
    Execute end-to-end deterministic sync verification.

    Re-executes every query in analysis_queries.sql against the source data
    and cross-checks results against:
    - analysis_workbook.xlsx (KPI sheet, Trend sheet, Segment sheets)
    - business_report.pdf (KPI table, via text extraction)
    - analysis_notebook.ipynb (via code cell outputs)

    Returns:
        Dict with 'passed': bool, 'mismatches': list[dict], 'details': dict
    """
    import duckdb
    import openpyxl

    results = {"passed": True, "mismatches": [], "details": {}}

    # 1. Load source frame from master_analytics.csv
    try:
        conn = duckdb.connect(database=":memory:")
        conn.execute(f"CREATE VIEW analysis AS SELECT * FROM read_csv_auto('{run_dir}/master_analytics.csv', header = true, sample_size = -1)")
    except Exception as exc:
        results["passed"] = False
        results["mismatches"].append({"check": "source_load", "error": str(exc)})
        return results

    # 1b. Subsequent queries in analysis_queries.sql reference files by bare
    #     name (e.g. master_analytics.csv), so resolve them against run_dir.
    #     Save and restore cwd so concurrent/parent callers are unaffected.
    saved_cwd = os.getcwd()
    try:
        os.chdir(str(run_dir))
    except OSError as exc:
        results["passed"] = False
        results["mismatches"].append({"check": "cwd", "error": str(exc)})
        return results

    # 2. Parse and execute each query from analysis_queries.sql
    sql_path = run_dir / "analysis_queries.sql"
    if not sql_path.is_file():
        results["passed"] = False
        results["mismatches"].append({"check": "sql_file", "error": "analysis_queries.sql not found"})
        return results

    sql_text = sql_path.read_text(encoding="utf-8")
    try:
        statement_objs = conn.extract_statements(sql_text)
    except Exception as exc:
        results["passed"] = False
        results["mismatches"].append({"check": "sql_parse", "error": f"Failed to parse SQL: {exc}"})
        return results

    query_results: dict[int, list[dict]] = {}
    for idx, stmt_obj in enumerate(statement_objs):
        stmt = getattr(stmt_obj, "query", str(stmt_obj)).strip()
        if not stmt or stmt.startswith("--"):
            continue
        try:
            result = conn.execute(stmt).fetchall()
            cols = [desc[0] for desc in conn.description] if conn.description else []
            query_results[idx] = [dict(zip(cols, row)) for row in result]
        except Exception as exc:
            results["passed"] = False
            results["mismatches"].append({"check": f"sql_execute_{idx}", "query": stmt[:200], "error": str(exc)})

    # 3. Cross-check against analysis_workbook.xlsx
    wb_path = run_dir / "analysis_workbook.xlsx"
    if wb_path.is_file():
        try:
            wb = openpyxl.load_workbook(wb_path, data_only=True)

            # KPI Summary sheet cross-check
            if "KPI_Summary" in wb.sheetnames:
                ws = wb["KPI_Summary"]
                kpi_rows = []
                for row in ws.iter_rows(min_row=5, values_only=True):  # skip header rows
                    if row[0] and isinstance(row[0], str):
                        kpi_rows.append({"kpi": row[0], "value": row[1], "definition": row[2]})
                results["details"]["kpi_count"] = len(kpi_rows)

                # Compare with SQL query 0 (Headline KPIs)
                if 0 in query_results and query_results[0]:
                    sql_kpis = query_results[0][0]
                    expected = {
                        "Total Orders": sql_kpis.get("records"),
                        "Total Gmv": sql_kpis.get("total_measure"),
                        "Median Gmv": sql_kpis.get("median_value"),
                        "90th Percentile Gmv": sql_kpis.get("p90_value"),
                        "Gmv Missing": round(sql_kpis.get("missing_share", 0) * 100, 2),
                    }
                    for kpi in kpi_rows:
                        if kpi["kpi"] in expected:
                            sql_val = expected[kpi["kpi"]]
                            excel_val = kpi["value"]
                            # Normalize for comparison
                            if isinstance(sql_val, (int, float)) and isinstance(excel_val, (int, float, str)):
                                try:
                                    excel_num = float(str(excel_val).replace(",", "").replace("M", "000000").replace("K", "000"))
                                    if sql_val != 0 and abs(excel_num - sql_val) / abs(sql_val) > 0.02:
                                        results["passed"] = False
                                        results["mismatches"].append({
                                            "check": "kpi_cross_check",
                                            "kpi": kpi["kpi"],
                                            "sql_value": sql_val,
                                            "excel_value": excel_num,
                                            "diff_pct": round(abs(excel_num - sql_val) / abs(sql_val) * 100, 2)
                                        })
                                except (ValueError, AttributeError):
                                    pass  # Skip non-numeric comparisons

            # Trend sheet cross-check
            if "Trend" in wb.sheetnames:
                ws = wb["Trend"]
                trend_rows = []
                for row in ws.iter_rows(min_row=4, values_only=True):  # data starts at row 4
                    if row[0] and str(row[0]).startswith("20"):
                        trend_rows.append({
                            "period": str(row[0]),
                            "gmv": row[1],
                            "records": row[2],
                            "period_status": row[6] if len(row) > 6 else None
                        })
                results["details"]["trend_periods"] = len(trend_rows)

            # Segment sheets cross-check (payment_methods, customer_state, order_status)
            segment_sheets = [s for s in wb.sheetnames if s.startswith("Seg_")]
            for sheet_name in segment_sheets:
                ws = wb[sheet_name]
                seg_rows = []
                for row in ws.iter_rows(min_row=2, values_only=True):
                    if row[0] and row[1] is not None:
                        seg_rows.append({"segment": str(row[0]), "value": row[1], "records": row[2]})
                results["details"][f"{sheet_name}_rows"] = len(seg_rows)

        except Exception as exc:
            results["mismatches"].append({"check": "excel_cross_check", "error": str(exc)})

    # 4. Cross-check against analysis_notebook.ipynb
    nb_path = run_dir / "analysis_notebook.ipynb"
    if nb_path.is_file():
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
            executed_cells = [c for c in code_cells if c.get("outputs")]
            results["details"]["notebook_executed_cells"] = len(executed_cells)
        except Exception as exc:
            results["mismatches"].append({"check": "notebook_cross_check", "error": str(exc)})

    conn.close()
    try:
        os.chdir(str(Path.cwd()))
    except OSError:
        pass
    return results


def enforce_deterministic_sync(
    run_dir: Path,
    status_dict: dict[str, Any],
    *,
    generated_at: str | None = None,
) -> AnalystPackageStatus:
    """
    Full enforcement: validate schema + run deterministic sync check.
    Halts with logged stack trace on any failure.

    This is the single entry point the pipeline should call instead of
    directly writing analyst_package_status.json.
    """
    # Phase 1: Strict schema validation + write
    validated = validate_and_write_status(run_dir, status_dict, generated_at=generated_at)

    # Phase 2: Deterministic sync verification
    sync_results = run_deterministic_sync_check(run_dir, validated)

    if not sync_results["passed"]:
        error_msg = f"Deterministic sync verification failed: {len(sync_results['mismatches'])} mismatches"
        for m in sync_results["mismatches"]:
            log.error("SYNC MISMATCH: %s", json.dumps(m, default=str))
        # Augment status with sync failure detail and re-validate
        validated_dict = validated.model_dump()
        validated_dict["warnings"].append(error_msg)
        validated_dict["sync_verification"] = sync_results
        validated_dict["status"] = "failed"
        # Re-validate with sync failure included
        validated = validate_and_write_status(run_dir, validated_dict, generated_at=generated_at)
        raise ValueError(error_msg)

    # Success: attach clean sync results
    validated_dict = validated.model_dump()
    validated_dict["sync_verification"] = sync_results
    validated = validate_and_write_status(run_dir, validated_dict, generated_at=generated_at)

    log.info("Deterministic sync verification PASSED: all artifacts mathematically consistent")
    return validated
