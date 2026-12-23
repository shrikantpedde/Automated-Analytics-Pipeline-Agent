"""Shared context passed between the package builders."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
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
    dashboard_frame: pd.DataFrame | None = None  # reconciled source values for interactive filter/cube parity
    data_source_path: Path | None = None      # DuckDB source for exact full-population aggregates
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
    entity_label_lookups: dict[str, dict[str, str]] = field(default_factory=dict)
    chart_titles: dict[str, Any] = field(default_factory=dict)
    cohort_rfm: dict[str, Any] = field(default_factory=dict)
    chart_files: list[str] = field(default_factory=list)
    domain: str = ""
    business_context: str = ""               # Optional free-text business context for LLM synthesis
    audit: dict[str, Any] = field(default_factory=dict)
    metrics_registry: dict[str, Any] = field(default_factory=dict)
    dashboard_cube: dict[str, Any] | None = field(default=None, repr=False)
    dashboard_cube_lock: Lock = field(default_factory=Lock, repr=False)
    dashboard_payload: dict[str, Any] | None = field(default=None, repr=False)
    dashboard_payload_lock: Lock = field(default_factory=Lock, repr=False)

    @property
    def currency(self) -> dict[str, Any] | None:
        """Shared reporting currency ({code, symbol, source, confidence})."""
        found = (self.audit or {}).get("currency")
        from ..currency import dashboard_currency
        return dashboard_currency(found if isinstance(found, dict) else None)

    def audit_lines(self) -> list[str]:
        """Human-readable formula, eligibility, and verification audit for every renderer."""
        audit = self.audit or {}
        metrics_registry = self.metrics_registry or {}
        canonical = metrics_registry.get("canonical_revenue") or {}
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
                duplicate_text = f"{duplicate_count:,} explicit-key / cross-sheet overlap rows removed" + (f" ({' + '.join(duplicate_detail)})" if duplicate_detail else "")
                lines.append(
                    "Reconciliation: "
                    f"{int(row_counts.get('raw_ingested_rows', 0)):,} raw rows; {duplicate_text}; "
                    f"{int(row_counts.get('conflicting_key_rows', 0)):,} conflicting primary-key quarantines; "
                    f"{int(row_counts.get('business_rule_quarantined_rows', 0)):,} business-rule quarantines; "
                    f"{int(row_counts.get('eligible_rows', 0)):,} eligible rows."
                )
            metric_totals = reconciliation.get("metric_totals") or {}
            from ..currency import money_text, unit_statement
            cur = self.currency
            registry_bridge = metrics_registry.get("revenue_bridge") or {}
            registry_steps = {item.get("key"): item for item in registry_bridge.get("steps", []) if isinstance(item, dict)}
            if registry_steps.get("gross") and registry_steps.get("net"):
                gross_step = registry_steps["gross"]
                matched_step = registry_steps.get("matched") or {}
                unmatched_step = registry_steps.get("unmatched") or {}
                net_step = registry_steps["net"]
                lines.append(
                    f"Revenue bridge: {gross_step.get('label', 'Gross merchandise sales')} {money_text(float(gross_step.get('amount') or 0), cur)} + "
                    f"{matched_step.get('label', 'Returns')}: {money_text(float(matched_step.get('amount') or 0), cur)} + "
                    f"{unmatched_step.get('label', 'Unmatched credits')}: {money_text(float(unmatched_step.get('amount') or 0), cur)} = "
                    f"{net_step.get('label', 'Canonical revenue')} {money_text(float(net_step.get('amount') or 0), cur)}."
                )
                for step in registry_bridge.get("steps", []):
                    lines.append(
                        f"Canonical bridge step: {step.get('label')} = "
                        f"{money_text(float(step.get('amount') or 0), cur, decimals=2)}; running total "
                        f"{money_text(float(step.get('running_total') or 0), cur, decimals=2)}."
                    )
            elif metric_totals.get("returns_netted") and metric_totals.get("gross_sales_value") is not None:
                gross_v, matched_v = float(metric_totals["gross_sales_value"]), float(metric_totals.get("matched_returns_value") or 0)
                net_v = float(metric_totals.get("net_revenue_value") or 0)
                pre_credit = float(metric_totals.get("net_before_unmatched_credits_value") or net_v)
                unm_v = float(metric_totals.get("unmatched_returns_value") or 0)
                bridge_net = float(metric_totals.get("net_after_all_credits_value") or net_v)
                lines.append(
                    f"Revenue bridge: Gross Merchandise Sales {money_text(gross_v, cur)} - Matched Merchandise Returns "
                    f"{money_text(matched_v, cur)} - Unmatched Merchandise Credits {money_text(unm_v, cur)} = "
                    f"Net Merchandise Revenue {money_text(bridge_net, cur)}."
                )
                lines.append(
                    f"Unmatched Merchandise Credits with no traceable original sale: {money_text(unm_v, cur)}; "
                    f"Net merchandise before unmatched-credit adjustment: {money_text(pre_credit, cur)}."
                )
                for item in (metric_totals.get("largest_reversals") or [])[:1]:
                    lines.append(
                        f"Largest reversed sale: {item.get('sku')} on invoice {item.get('invoice') or 'n/a'} - {float(item.get('units') or 0):,.0f} units, "
                        f"{money_text(float(item.get('value') or 0), cur)}, {'reversed in full' if item.get('fully_reversed') else 'partly reversed'}; excluded from Net Revenue."
                    )
            elif metric_totals.get("returns_note"):
                lines.append(f"Returns not netted: {metric_totals['returns_note']} Revenue shown is gross of returns.")
            if metric_totals.get("all_eligible_revenue") is not None:
                lines.append(f"All-eligible revenue: {money_text(float(metric_totals['all_eligible_revenue']), cur)}.")
            if metric_totals.get("recognized_delivered_revenue") is not None:
                rec_r = float(metric_totals["recognized_delivered_revenue"])
                rec_n = int(metric_totals.get("recognized_delivered_orders") or 0)
                inf_r = float(metric_totals.get("in_flight_pending_gmv") or 0.0)
                inf_n = int(metric_totals.get("in_flight_pending_orders") or 0)
                lines.append(
                    f"Revenue recognition split: Recognized (Delivered) Revenue = {money_text(rec_r, cur)} ({rec_n:,} delivered orders); "
                    f"In-Flight / Pending GMV = {money_text(inf_r, cur)} ({inf_n:,} non-delivered eligible orders)."
                )
            if metric_totals.get("eligible_payment_total") is not None and metric_totals.get("product_plus_freight_revenue") is not None:
                ppf = float(metric_totals["product_plus_freight_revenue"])
                pay_t = float(metric_totals["eligible_payment_total"])
                p_diff = float(metric_totals.get("price_plus_freight_vs_payment_diff") or (pay_t - ppf))
                lines.append(
                    f"Payment reconciliation: Price + Freight = {money_text(ppf, cur)} vs SUM(payment_value) = {money_text(pay_t, cur)} "
                    f"(delta {p_diff:+,.2f})."
                )
            if metric_totals.get("mixed_currency") and not metric_totals.get("fx_converted"):
                lines.append(
                    f"Mixed unconverted currencies ({', '.join(metric_totals.get('currencies') or [])}); "
                    "headline cross-currency scalar sum suppressed."
                )
                for part in metric_totals.get("currency_partitions") or []:
                    if isinstance(part, dict):
                        code = str(part.get("currency_code") or "UNSPECIFIED")
                        lines.append(
                            f"Currency partition {code}: eligible={float(part.get('eligible_total') or 0.0):,.2f} "
                            f"(raw={float(part.get('raw_total') or 0.0):,.2f})."
                        )
            elif canonical.get("value") is not None:
                lines.append(
                    f"Canonical headline revenue: {canonical.get('label') or 'Primary Metric'} = "
                    f"{money_text(float(canonical['value']), cur)}."
                )
            elif metric_totals.get("primary_revenue_value") is not None:
                lines.append(
                    f"Canonical primary revenue: {metric_totals.get('primary_revenue_label') or 'Primary Metric'} = "
                    f"{money_text(float(metric_totals['primary_revenue_value']), cur)}."
                )
            from ..domains.legacy_olist_adapter import geo_shares_from_registry
            geo_shares = geo_shares_from_registry(metrics_registry)
            _dim_name = str(geo_shares.get("dimension") or "").strip()
            _geo_label = str(geo_shares.get("geo_label") or (_dim_name.replace("_", " ").title() if _dim_name else "Geographic Segment"))
            _share_label = str(
                geo_shares.get("share_label")
                or ("Country Share" if str(geo_shares.get("geo_level") or "") == "country" else f"{_geo_label} Share")
            )
            for item in (geo_shares.get("values") or [])[:10]:
                if item.get("share_pct") is not None:
                    lines.append(
                        f"{_share_label}: {item.get('label')} = {float(item['share_pct']):.2f}% "
                        f"of {canonical.get('label') or 'canonical revenue'}."
                    )
            for adjustment in geo_shares.get("reconciliation_adjustments") or []:
                lines.append(
                    f"{_share_label} reconciliation adjustment: {adjustment.get('label')} = "
                    f"{money_text(float(adjustment.get('value') or 0), cur, decimals=2)}."
                )
            registered_periods = metrics_registry.get("periods") or {}
            latest_period = registered_periods.get("latest_period")
            if latest_period and latest_period.get("value") is not None:
                lines.append(
                    f"Latest complete period: {latest_period.get('label') or latest_period.get('period')} = "
                    f"{money_text(float(latest_period['value']), cur)}."
                )
            incomplete = registered_periods.get("incomplete_trailing_periods") or []
            if incomplete:
                lines.append(
                    "Incomplete trailing periods excluded from latest-complete and MoM headlines: "
                    + ", ".join(map(str, incomplete)) + "."
                )
            if metric_totals.get("net_merchandise_revenue") is not None:
                nm_label = str(metric_totals.get("non_merchandise_label") or "shipping / non-merchandise fees").lower()
                lines.append(
                    f"Net merchandise revenue: {float(metric_totals['net_merchandise_revenue']):,.2f}; "
                    f"{nm_label}: {float(metric_totals.get('shipping_fees_manual_adjustments') or 0):,.2f}; "
                    f"combined eligible revenue: {money_text(float(metric_totals['all_eligible_revenue']), cur)}."
                )
            lines.append(unit_statement(cur))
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

        from ..currency import money_text
        registry_bridge = metrics_registry.get("revenue_bridge") or {}
        for step in registry_bridge.get("steps") or []:
            if isinstance(step, dict):
                lines.append(
                    f"Canonical bridge step: {step.get('label')} = "
                    f"{money_text(float(step.get('amount') or 0), self.currency, decimals=2)}; running total "
                    f"{money_text(float(step.get('running_total') or 0), self.currency, decimals=2)}."
                )

        for block in audit.get("hard_blocks", []) or []:
            message = block.get("message") if isinstance(block, dict) else str(block)
            if message:
                lines.append(f"HARD BLOCK — {message}")
        for caveat in audit.get("soft_caveats", []) or []:
            message = caveat.get("message") if isinstance(caveat, dict) else str(caveat)
            if message:
                lines.append(f"Caveat — {message}")
        entity_name = str(getattr(self.analysis.fields, "entity", None) or "").lower()
        dom_low = str(self.domain or "").strip().casefold()
        is_commerce_entity = (
            not dom_low
            or dom_low in {"retail", "ecommerce", "e-commerce", "commerce", "marketplace", "general", "general tabular", "general_tabular"}
            or any(k in dom_low for k in ("retail", "commerce", "consumer", "store", "shop"))
        ) and (
            not entity_name or any(t in entity_name for t in ("customer", "client", "buyer", "shopper", "user", "account"))
        )
        cohort_tag = "RFM" if is_commerce_entity else "Entity segmentation"
        rfm_block = audit.get("rfm_block")
        if rfm_block:
            lines.append(f"HARD BLOCK — {cohort_tag} section suppressed: {rfm_block}")
        rfm_caveats = audit.get("rfm_caveats") or []
        for caveat in rfm_caveats:
            lines.append(f"{cohort_tag} caveat — {caveat}")
        if verification.get("status") == "blocked" and not audit.get("hard_blocks"):
            lines.append("HARD BLOCK — The verified metric is not reportable; dependent metric analyses were suppressed.")
        deduplicated: list[str] = []
        seen: set[str] = set()
        for line in lines:
            key = " ".join(str(line).split()).casefold()
            if key and key not in seen:
                seen.add(key)
                deduplicated.append(line)
        return deduplicated

    def technical_lineage_rows(self) -> list[dict[str, str]]:
        """Return structured join-blocker rows for the Technical Lineage / Appendix section."""
        audit = self.audit if isinstance(self.audit, dict) else {}
        rows: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for join in audit.get("blocked_joins", []) or []:
            if not isinstance(join, dict):
                row = {"source": str(join), "target": "-", "reason": "Blocked by join safety guard."}
            else:
                src = f"{join.get('fact_table') or join.get('fromTable') or '(source)'}.{join.get('fact_column') or join.get('fromColumn') or '?'}"
                tgt = f"{join.get('dimension_table') or join.get('toTable') or '(target)'}.{join.get('dimension_column') or join.get('toColumn') or '?'}"
                reason = str(join.get("block_reason") or join.get("reason") or "Join failed cardinality or reconciliation checks.")
                row = {"source": src, "target": tgt, "reason": reason}
            sig = (row["source"], row["target"], row["reason"])
            if sig not in seen:
                seen.add(sig)
                rows.append(row)
        return rows

    def technical_lineage_lines(self) -> list[str]:
        return [
            f"BLOCKED JOIN — {r['source']} -> {r['target']}: {r['reason']}"
            for r in self.technical_lineage_rows()
        ]

    @property
    def insights(self) -> list[dict[str, Any]]:
        return self.analysis.insights

    @property
    def recommendations(self) -> list[dict[str, Any]]:
        return self.analysis.recommendations
