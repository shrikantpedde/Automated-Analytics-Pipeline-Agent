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
    product_revenue: pd.DataFrame = field(default_factory=pd.DataFrame)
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
            reconciliation = audit.get("dataset_reconciliation") or {}
            row_counts = reconciliation.get("row_counts") or {}
            if row_counts:
                duplicate_count = int(row_counts.get("duplicate_rows_removed", 0) or 0)
                duplicate_detail = []
                if row_counts.get("cross_sheet_duplicate_rows_removed"):
                    duplicate_detail.append(f"{int(row_counts['cross_sheet_duplicate_rows_removed']):,} cross-sheet")
                if row_counts.get("within_sheet_duplicate_rows_removed"):
                    duplicate_detail.append(f"{int(row_counts['within_sheet_duplicate_rows_removed']):,} within-sheet")
                duplicate_text = f"{duplicate_count:,} exact duplicates removed" + (f" ({' + '.join(duplicate_detail)})" if duplicate_detail else "")
                lines.append(
                    "Reconciliation: "
                    f"{int(row_counts.get('raw_ingested_rows', 0)):,} raw rows; {duplicate_text}; "
                    f"{int(row_counts.get('business_rule_quarantined_rows', 0)):,} business-rule quarantines; "
                    f"{int(row_counts.get('eligible_rows', 0)):,} eligible rows."
                )
            metric_totals = reconciliation.get("metric_totals") or {}
            if metric_totals.get("all_eligible_revenue") is not None:
                lines.append(f"All-eligible revenue: {float(metric_totals['all_eligible_revenue']):,.2f} source-currency units.")
            if metric_totals.get("net_merchandise_revenue") is not None:
                lines.append(
                    f"Net merchandise revenue: {float(metric_totals['net_merchandise_revenue']):,.2f}; "
                    f"shipping / fees / manual adjustments: {float(metric_totals.get('shipping_fees_manual_adjustments') or 0):,.2f}; "
                    f"combined eligible revenue: {float(metric_totals['all_eligible_revenue']):,.2f} source-currency units."
                )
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
        for join in audit.get("blocked_joins", []) or []:
            if not isinstance(join, dict):
                lines.append(f"BLOCKED JOIN — {join}")
                continue
            source = f"{join.get('fact_table') or join.get('fromTable') or '(source)'}.{join.get('fact_column') or join.get('fromColumn') or '?'}"
            target = f"{join.get('dimension_table') or join.get('toTable') or '(target)'}.{join.get('dimension_column') or join.get('toColumn') or '?'}"
            reason = join.get("block_reason") or join.get("reason") or "Join failed cardinality or reconciliation checks."
            lines.append(f"BLOCKED JOIN — {source} -> {target}: {reason}")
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
