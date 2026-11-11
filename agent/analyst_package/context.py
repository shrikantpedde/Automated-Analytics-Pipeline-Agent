"""Shared context passed between the package builders."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .engine import Analysis


@dataclass
class PackageContext:
    run_dir: Path
    run_id: str
    generated_at: str
    input_files: list[str]
    analysis: Analysis
    frame: pd.DataFrame                      # analysis-ready table (dates parsed); PII columns still present
    safe_columns: list[str]                  # columns that may be shown in samples/dashboards (no PII)
    gate_status: str = "UNKNOWN"
    quality_status: str = "UNKNOWN"
    fact_table: str = ""
    table_rows: dict[str, tuple[int, int]] = field(default_factory=dict)   # table -> (raw, clean)
    scorecard: pd.DataFrame = field(default_factory=pd.DataFrame)
    overall_dq: dict[str, Any] = field(default_factory=dict)
    column_quality: pd.DataFrame = field(default_factory=pd.DataFrame)
    cleaning_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: pd.DataFrame = field(default_factory=pd.DataFrame)
    dictionary: pd.DataFrame = field(default_factory=pd.DataFrame)
    reconciliation: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)
    extra_insights: list[dict[str, Any]] = field(default_factory=list)   # pipeline/domain findings (e.g. Olist)
    chart_files: list[str] = field(default_factory=list)
    domain: str = ""

    @property
    def insights(self) -> list[dict[str, Any]]:
        return self.analysis.insights

    @property
    def recommendations(self) -> list[dict[str, Any]]:
        return self.analysis.recommendations
