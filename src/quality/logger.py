"""Structured audit logging engine for pipeline execution tracking."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ExecutionAuditLogger:
    """
    Structured audit logger for pipeline execution tracking.

    Writes to both file (logs/execution_audit.log) and JSON summary
    (pipeline_audit_summary.json).
    """

    def __init__(self, log_dir: str | Path = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_dir / "execution_audit.log"
        self.summary_file = self.log_dir / "pipeline_audit_summary.json"

        self._start_time: Optional[datetime] = None
        self._summary: dict[str, Any] = {
            "total_rows_processed": 0,
            "quarantined_rows": 0,
            "missing_hashes": 0,
            "schema_drift_detected": False,
            "run_timestamp": None,
            "execution_time_sec": 0.0,
            "stages": {},
            "errors": [],
        }

    def start_pipeline(self, pipeline_name: str = "dynamic_pipeline") -> None:
        """Mark the start of pipeline execution."""
        self._start_time = datetime.now(timezone.utc)
        self._summary["run_timestamp"] = self._start_time.isoformat()

        self._log("INFO", f"Pipeline START: {pipeline_name}")

    def end_pipeline(self, status: str = "success") -> None:
        """Mark the end of pipeline execution."""
        end_time = datetime.now(timezone.utc)

        if self._start_time:
            duration = (end_time - self._start_time).total_seconds()
            self._summary["execution_time_sec"] = round(duration, 3)

        self._summary["status"] = status
        self._summary["end_timestamp"] = end_time.isoformat()

        self._write_summary()
        self._log("INFO", f"Pipeline END: status={status}, duration={self._summary['execution_time_sec']}s")

    def record_stage(self, stage_name: str, stats: dict[str, Any]) -> None:
        """Record statistics for a pipeline stage."""
        self._summary["stages"][stage_name] = stats
        self._log("INFO", f"Stage COMPLETE: {stage_name} - {stats}")

    def record_dq_check(
        self,
        table_name: str,
        total_rows: int,
        quarantined: int = 0,
        missing_hashes: int = 0,
        schema_drift: bool = False,
        details: Optional[dict[str, Any]] = None
    ) -> None:
        """Record data quality check results."""
        self._summary["total_rows_processed"] += total_rows
        self._summary["quarantined_rows"] += quarantined
        self._summary["missing_hashes"] += missing_hashes

        if schema_drift:
            self._summary["schema_drift_detected"] = True

        check_result = {
            "table": table_name,
            "total_rows": total_rows,
            "quarantined": quarantined,
            "missing_hashes": missing_hashes,
            "schema_drift": schema_drift,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if details:
            check_result["details"] = details

        self._log("INFO", f"DQ Check: {table_name} - rows={total_rows}, quarantined={quarantined}, drift={schema_drift}")

    def add_error(self, stage: str, error: str, exception: Optional[Exception] = None) -> None:
        """Record a pipeline error."""
        error_record = {
            "stage": stage,
            "error": error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if exception:
            error_record["exception_type"] = type(exception).__name__
            error_record["exception_message"] = str(exception)

        self._summary["errors"].append(error_record)
        self._log("ERROR", f"Error in {stage}: {error}")

    def update_field(self, field: str, value: Any) -> None:
        """Update a specific field in the summary."""
        if field in self._summary:
            self._summary[field] = value

    def _log(self, level: str, message: str) -> None:
        """Write a message to the log file."""
        timestamp = datetime.now(timezone.utc).isoformat()
        log_line = f"{timestamp} [{level}] {message}\n"

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_line)

    def _write_summary(self) -> None:
        """Write the summary JSON file."""
        self._summary["total_rows_processed"] = int(self._summary["total_rows_processed"])
        self._summary["quarantined_rows"] = int(self._summary["quarantined_rows"])
        self._summary["missing_hashes"] = int(self._summary["missing_hashes"])

        with open(self.summary_file, "w", encoding="utf-8") as f:
            json.dump(self._summary, f, indent=2)


_logger_instance: Optional[ExecutionAuditLogger] = None


def get_logger(log_dir: str | Path = "logs") -> ExecutionAuditLogger:
    """Get or create the global audit logger instance."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = ExecutionAuditLogger(log_dir)
    return _logger_instance


def reset_logger() -> None:
    """Reset the global logger instance (useful for testing)."""
    global _logger_instance
    _logger_instance = None