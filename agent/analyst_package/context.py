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
    source_row_count: int = 0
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
    strategic_insights: list[dict[str, Any]] = field(default_factory=list)
    chart_titles: dict[str, Any] = field(default_factory=dict)
    cohort_rfm: dict[str, Any] = field(default_factory=dict)
    chart_files: list[str] = field(default_factory=list)
    domain: str = ""
    business_context: str = ""               # Optional free-text business context for LLM synthesis
    audit: dict[str, Any] = field(default_factory=dict)

    def audit_lines(self) -> list[str]:
        """Human-readable formula, eligibility, and verification audit for every renderer."""
        audit = self.audit or {}
        lines: list[str] = []
        metric = audit.get("metric_name") or self.analysis.fields.metric
        definition = audit.get("metric_definition") or {}
        verification = audit.get("metric_verification") or {}
        formula = definition.get("exact_expression") or definition.get("formula")
        if formula and definition.get("status") not in {None, "not_proposed"}:
            label = definition.get("metric_name") or metric or "Derived metric"
            lines.append(f"Derived metric formula: {label} = {formula}.")
            source_columns = definition.get("source_columns") or []
            if source_columns:
                lines.append("Formula source columns: " + ", ".join(map(str, source_columns)) + ".")
            modifiers = definition.get("modifier_columns_detected") or []
            if modifiers:
                lines.append("Detected modifiers not applied: " + ", ".join(map(str, modifiers)) + ".")
            for assumption in definition.get("assumptions", []) or []:
                if assumption and assumption not in lines:
                    lines.append(f"Formula assumption: {assumption}")
        elif metric and audit.get("metric_reportable", True):
            lines.append(f"Primary metric: {metric}; aggregation: {self.analysis.fields.metric_agg}.")

        eligibility = audit.get("eligibility") or {}
        if eligibility:
            lines.append(
                "Row eligibility: "
                f"{int(eligibility.get('total_ingested_rows', 0)):,} source rows ingested; "
                f"{int(eligibility.get('eligible_rows_analyzed', self.analysis.n_rows)):,} eligible rows analyzed; "
                f"{int(eligibility.get('quarantined_rows', 0)):,} rows quarantined."
            )
            for reason, count in (eligibility.get("quarantined_by_reason") or {}).items():
                if int(count or 0):
                    lines.append(f"Quarantined for {reason}: {int(count):,} rows.")
            for table, counts in (eligibility.get("tables") or {}).items():
                lines.append(
                    f"{table}: {int(counts.get('raw_rows', 0)):,} ingested, "
                    f"{int(counts.get('eligible_rows', counts.get('cleaned_rows', 0))):,} eligible, "
                    f"{int(counts.get('quarantined_rows', 0)):,} quarantined."
                )
            if eligibility.get("domain_row_grain"):
                lines.append(
                    f"Domain-grain reconciliation ({eligibility['domain_row_grain']}): "
                    f"{int(eligibility.get('domain_eligible_rows', 0)):,} eligible rows analyzed; "
                    f"{int(eligibility.get('domain_cancelled_rows', 0)):,} cancelled/unavailable rows; "
                    f"{int(eligibility.get('domain_quarantined_rows', 0)):,} source rows quarantined."
                )
                for reason, count in (eligibility.get("domain_quarantined_by_reason") or {}).items():
                    if int(count or 0):
                        lines.append(f"Domain quarantine — {reason}: {int(count):,} rows.")

        for block in audit.get("hard_blocks", []) or []:
            message = block.get("message") if isinstance(block, dict) else str(block)
            if message:
                lines.append(f"HARD BLOCK — {message}")
        for caveat in audit.get("soft_caveats", []) or []:
            message = caveat.get("message") if isinstance(caveat, dict) else str(caveat)
            if message:
                lines.append(f"Caveat — {message}")
        rfm_block = audit.get("rfm_block")
        if rfm_block:
            lines.append(f"HARD BLOCK — RFM section suppressed: {rfm_block}")
        rfm_caveats = audit.get("rfm_caveats") or []
        for caveat in rfm_caveats:
            lines.append(f"RFM caveat — {caveat}")
        if verification.get("status") == "blocked" and not audit.get("hard_blocks"):
            lines.append("HARD BLOCK — The verified metric is not reportable; dependent metric analyses were suppressed.")
        return list(dict.fromkeys(lines))

    @property
    def insights(self) -> list[dict[str, Any]]:
        return self.analysis.insights

    @property
    def recommendations(self) -> list[dict[str, Any]]:
        return self.analysis.recommendations
