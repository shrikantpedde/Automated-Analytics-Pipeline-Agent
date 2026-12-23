"""Supporting analyst documents: data dictionary, reconciliation, assumptions, KPI definitions,
analysis SQL, lineage, deliverables index and chart images."""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..currency import unit_statement
from .context import PackageContext
from .engine import Analysis, fmt_num, fmt_pct, include_headline_kpi, is_sensitive, label, snake
from .presentation import analytical_dimensions

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#e1e0d9"


# ------------------------------------------------------------------------------------------------
# Data dictionary
# ------------------------------------------------------------------------------------------------
def build_dictionary(
    profiles: dict[str, Any], quality: dict[str, Any], a: Analysis,
    semantic_profile: dict[str, Any] | None = None,
    metric_definition: dict[str, Any] | None = None,
) -> pd.DataFrame:
    f = a.fields
    semantic_profile = semantic_profile or {}
    metric_definition = metric_definition or {}
    semantic_columns: dict[str, Any] = {}
    for item in semantic_profile.get("columns", []):
        if isinstance(item, dict) and item.get("name"):
            cname = str(item["name"])
            semantic_columns[cname] = item
            semantic_columns.setdefault(cname.casefold(), item)
            semantic_columns.setdefault(snake(cname), item)
    rows = []
    for t, prof in profiles.items():
        n = max(1, int(prof.get("rows", 0) or 0))
        for c in prof.get("columns", []):
            name, typ = str(c["name"]), str(c.get("type", ""))
            distinct = int(c.get("distinct_count", 0) or 0)
            up = typ.upper()
            nm = snake(name)
            semantic_column = (
                semantic_columns.get(name)
                or semantic_columns.get(name.casefold())
                or semantic_columns.get(nm)
                or {}
            )
            _dict_label = semantic_column.get("dictionary_label") or semantic_column.get("display_label")
            if _dict_label:
                role = f"{str(semantic_column.get('role') or 'mapped').title()} ({_dict_label})"
                desc = f"Data dictionary label: '{_dict_label}'. Role: {semantic_column.get('role')}."
                if semantic_column.get("unit"):
                    desc += f" Unit: {semantic_column['unit']}."
            elif semantic_column.get("requires_data_dictionary"):
                role = "Requires Data Dictionary (unclassified_numeric)" if semantic_column.get("semantic_classification") == "unclassified_numeric" else "Requires Data Dictionary"
                desc = f"Cryptic source header '{name}' has no Data Dictionary mapping; classified conservatively without domain or currency assumptions."
            elif name == f.metric:
                role, desc = "Measure (verified primary)", f"Primary measure selected from the semantic profile and verification audit ({'summed' if f.metric_agg == 'sum' else 'averaged'})."
                if semantic_column.get("unit"):
                    desc += f" Unit: {semantic_column['unit']}."
                exact = metric_definition.get("exact_expression")
                if exact and metric_definition.get("metric_name") == name:
                    desc += f" Derived using {exact}."
            elif name == f.date:
                role, desc = "Date (primary time axis)", "Time axis used for trend, seasonality and growth."
            elif name in f.dims:
                role, desc = "Dimension", "Categorical field used to break the measure down."
            elif semantic_column.get("role"):
                role = str(semantic_column["role"]).replace("_", " ").title()
                desc = f"Semantic profile role; confidence {float(semantic_column.get('confidence', 0) or 0):.0%}."
                if semantic_column.get("unit"):
                    desc += f" Unit: {semantic_column['unit']}."
            elif re.search(r"(^|_)(id|key|uuid|guid)$", nm) or (distinct >= 0.98 * n and n > 50):
                role, desc = "Identifier", "Key / identifier; not analysed as a measure."
            elif any(t in up for t in ("DATE", "TIMESTAMP")):
                role, desc = "Date", "Date/time field."
            elif any(t in up for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")):
                role, desc = "Measure", "Numeric field."
            elif distinct <= max(20, 0.05 * n):
                role, desc = "Dimension (candidate)", "Low-cardinality text field."
            else:
                role, desc = "Text / attribute", "Free-text or high-cardinality attribute."
            sens = is_sensitive(name)
            if sens:
                desc += " Possible personal data: excluded from samples and dashboard."
            rows.append({"table": t, "column": name, "type": typ, "role": role, "description": desc,
                         "sensitive": "Yes" if sens else "", "rows": n, "null_pct": float(c.get("null_percent", 0) or 0) / 100,
                         "distinct": distinct, "min": c.get("min"), "max": c.get("max"), "mean": c.get("mean")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Reconciliation
# ------------------------------------------------------------------------------------------------
def reconcile(ctx: PackageContext, fact_clean_rows: int | None) -> list[dict[str, Any]]:
    a, f, df = ctx.analysis, ctx.analysis.fields, ctx.frame
    out: list[dict[str, Any]] = []

    def add(check: str, expected: float | None, actual: float | None, note: str, tol: float = 1e-6, info: bool = False) -> None:
        if expected is None or actual is None:
            # A row without two comparable values is not a reconciliation check.
            return
        expected_value = round(float(expected), 2)
        actual_value = round(float(actual), 2)
        diff = round(actual_value - expected_value, 2)
        ok = abs(diff) <= max(0.01, float(tol))
        status = "INFO" if info else "PASS" if ok else "FAIL"
        out.append({"check": check, "expected": expected_value, "actual": actual_value, "difference": diff, "status": status, "note": note})

    n = len(df)
    eligibility = ctx.audit.get("eligibility") or {}
    if eligibility:
        loaded = float(n)
        expected_sample = float(eligibility.get("analysis_rows_loaded", n))
        full_eligible = float(eligibility.get("eligible_rows_analyzed", n))

        # If we loaded the full dataset, reconciliation passes regardless of the sample target.
        if abs(loaded - full_eligible) < 0.01:
            add("Rows loaded for analysis (Full Dataset)", full_eligible, loaded,
                "The full eligible dataset was successfully loaded for analysis, providing 100% data coverage for visuals and diagnostics.", tol=0.0)
        else:
            add("Rows loaded into bounded analysis frame", expected_sample, loaded,
                "This is the deterministic row count used for in-memory visuals and sample-level diagnostics.", tol=0.0)

        add("Full eligible rows reported by fact-table audit", full_eligible, full_eligible,
            "Full-table eligible row count comes from the DuckDB fact-table reconciliation, not the bounded analysis sample.", tol=0.0, info=True)
        add("Source row ingestion recorded", float(eligibility.get("total_ingested_rows", n)), float(eligibility.get("total_ingested_rows", n)),
            "Total source rows are recorded per table in the audit section; the analysis frame may be at a different grain.", tol=0.0, info=True)
        add("Quarantined rows recorded", float(eligibility.get("quarantined_rows", 0)), float(eligibility.get("quarantined_rows", 0)),
            "Rows quarantined by eligibility rules are excluded from the eligible analysis frame and itemized in the audit section.", tol=0.0, info=True)
    dataset_reconciliation = ctx.audit.get("dataset_reconciliation") or {}
    row_counts = dataset_reconciliation.get("row_counts") or {}
    grain_counts = row_counts.get("grain_counts") or {}
    if grain_counts:
        add("Order-grain master rows = source orders", grain_counts.get("total_source_orders"), grain_counts.get("order_mart_rows"),
            "The exported order-grain master is one row per source order; item-grain counts are reconciled separately.", tol=0.0)
        add("Eligible item-grain rows = eligible source items", grain_counts.get("eligible_source_items"), grain_counts.get("eligible_item_rows"),
            "Both sides count order-item rows after applying the same eligible-order status rule.", tol=0.0)
    if row_counts:
        raw_rows = int(row_counts.get("raw_ingested_rows", 0) or 0)
        duplicates = int(row_counts.get("duplicate_rows_removed", 0) or 0)
        conflicting_rows = int(row_counts.get("conflicting_key_rows", 0) or 0)
        after_dedup = int(row_counts.get("rows_after_deduplication", 0) or 0)
        quarantined = int(row_counts.get("business_rule_quarantined_rows", 0) or 0)
        eligible_rows = int(row_counts.get("eligible_rows", 0) or 0)
        add("Explicit-key / cross-sheet overlap rows removed", float(row_counts.get("cross_sheet_duplicate_rows_removed", 0) or 0) + float(row_counts.get("within_sheet_duplicate_rows_removed", 0) or 0), float(duplicates),
            "Only explicit row-key exact duplicates and cross-sheet overlaps are removed; unkeyed repeated rows within a source are preserved.", tol=0.0, info=True)
        if conflicting_rows > 0:
            add("Conflicting duplicate primary-key rows quarantined", float(conflicting_rows), float(conflicting_rows),
                "Rows sharing an explicit primary key with conflicting non-key values were isolated to duplicate_key_conflicts.csv instead of dropped silently.", tol=0.0, info=True)
        add("Cross-sheet duplicate rows removed", float(row_counts.get("cross_sheet_duplicate_rows_removed", 0) or 0), float(row_counts.get("cross_sheet_duplicate_rows_removed", 0) or 0),
            "Exact row signatures shared by additional workbook sheets; only excess occurrences from another sheet are removed.", tol=0.0, info=True)
        add("Within-source explicit-key duplicate rows removed", float(row_counts.get("within_sheet_duplicate_rows_removed", 0) or 0), float(row_counts.get("within_sheet_duplicate_rows_removed", 0) or 0),
            "Repeated non-null primary-key rows removed within their source; unkeyed event repeats remain.", tol=0.0, info=True)
        add("Post-dedup row reconciliation", float(raw_rows - duplicates - conflicting_rows - int(row_counts.get("blank_rows_removed", 0) or 0) - int(row_counts.get("sparse_rows_removed", 0) or 0)), float(after_dedup),
            "Raw ingested rows less exact duplicate, conflicting-PK quarantine, blank, and sparse rows.", tol=0.0)
        add("Eligible row reconciliation", float(after_dedup - quarantined), float(eligible_rows),
            "Post-dedup rows less unique business-rule quarantines.", tol=0.0)
    metric_totals = dataset_reconciliation.get("metric_totals") or {}
    if metric_totals.get("mixed_currency") and not metric_totals.get("fx_converted"):
        for part in metric_totals.get("currency_partitions") or []:
            if not isinstance(part, dict):
                continue
            code = str(part.get("currency_code") or "UNSPECIFIED")
            expected_part = (
                float(part.get("raw_total") or 0.0)
                - float(part.get("blank_sparse_removed") or 0.0)
                - float(part.get("exact_duplicate_removed") or 0.0)
                - float(part.get("conflict_quarantined") or 0.0)
                - float(part.get("business_rule_removed") or 0.0)
            )
            actual_part = float(part.get("eligible_total") or 0.0)
            add(
                f"Currency conservation ({code}): raw - removed = eligible",
                expected_part,
                actual_part,
                f"Currency-partitioned conservation check for {code} (unconverted multi-currency dataset).",
                tol=0.01,
            )
    if metric_totals.get("raw_normalized_total") is not None:
        add("Gross source metric before deduplication / eligibility", float(metric_totals["raw_normalized_total"]), float(metric_totals["raw_normalized_total"]),
            "Primary metric over normalized source rows before exact deduplication and business-rule quarantine.", info=True)
    if metric_totals.get("after_deduplication_total") is not None:
        add("Primary metric after exact deduplication", float(metric_totals["after_deduplication_total"]), float(metric_totals["after_deduplication_total"]),
            "Primary metric after exact duplicate, blank, and sparse row removal and before business-rule quarantine.", info=True)
    if metric_totals.get("all_eligible_revenue") is not None:
        add("All-eligible revenue recorded", float(metric_totals["all_eligible_revenue"]), float(metric_totals["all_eligible_revenue"]),
            "Full fact-table eligible total, independent of the bounded in-memory analysis frame.", info=True)
    if metric_totals.get("net_merchandise_revenue") is not None:
        add("Net merchandise revenue recorded", float(metric_totals["net_merchandise_revenue"]), float(metric_totals["net_merchandise_revenue"]),
            "Eligible primary metric excluding exact-matched non-merchandise charge codes.", info=True)
        add("Shipping / fees / manual adjustments recorded", float(metric_totals.get("shipping_fees_manual_adjustments") or 0), float(metric_totals.get("shipping_fees_manual_adjustments") or 0),
            "Eligible primary metric for exact-matched non-merchandise charge codes.", info=True)
        add("Net merchandise revenue + non-merchandise charges = net reconciled revenue",
            float(metric_totals["all_eligible_revenue"]),
            float(metric_totals["net_merchandise_revenue"]) + float(metric_totals.get("shipping_fees_manual_adjustments") or 0)
            + float(metric_totals.get("unmatched_returns_value") or 0),
            "Net merchandise revenue, unmatched merchandise credits (deducted in the bridge, never inserted as a row) and separately classified fees tie to the eligible total.", tol=0.01)
    if metric_totals.get("excluded_cancelled_sales_value") is not None:
        add("Gross item sales - excluded canceled/unavailable sales = eligible item revenue",
            float(metric_totals.get("gross_sales_value") or 0) - float(metric_totals["excluded_cancelled_sales_value"]),
            float(metric_totals.get("net_revenue_value") or 0),
            "Cancellation value is excluded from eligible-order merchandise revenue; no customer returns are inferred without source evidence.", tol=0.01)
    _full_segs = (((ctx.cohort_rfm or {}).get("rfm") or {}).get("segments")) or []
    _risk_full = next((s for s in _full_segs if str(s.get("segment")) == "At Risk"), None)
    _seg_tbl = (ctx.analysis.customers or {}).get("segments") if isinstance(ctx.analysis.customers, dict) else None
    if _risk_full is not None and _seg_tbl is not None and "At Risk" in getattr(_seg_tbl, "index", []):
        _a, _b = float(_risk_full.get("customer_count") or 0), float(_seg_tbl.loc["At Risk", "customers"])
        add("At-Risk customer count: RFM table = insights/recommendations", _a, _b,
            "Insights, recommendations, deck and dashboard are generated from the same full-table RFM segments.", tol=0.5)
    if metric_totals.get("returns_netted") and metric_totals.get("gross_sales_value") is not None:
        gross_sales = float(metric_totals["gross_sales_value"])
        matched = float(metric_totals.get("matched_returns_value") or 0.0)
        net_rev = float(metric_totals.get("net_revenue_value") or 0.0)
        unmatched = float(metric_totals.get("unmatched_returns_value") or 0.0)
        units_m, units_r = float(metric_totals.get("matched_reversal_units") or 0), float(metric_totals.get("reversal_units") or 0)
        add("Gross Merchandise Sales (eligible rows, before returns)", gross_sales, gross_sales,
            "Sale lines that passed eligibility, before any cancellation/return is netted.", info=True)
        add("Matched Merchandise Returns", matched, matched,
            f"Value of sales reversed by a traceable cancellation/return ({units_m:,.0f} of {units_r:,.0f} reversed units matched; "
            f"{int(metric_totals.get('sale_rows_fully_reversed') or 0):,} sale lines reversed in full, {int(metric_totals.get('sale_rows_partially_reversed') or 0):,} in part).", info=True)
        add("Gross Merchandise Sales - Matched Merchandise Returns - Unmatched Merchandise Credits = Net Merchandise Revenue",
            gross_sales - matched - unmatched, float(metric_totals.get("net_after_all_credits_value") if metric_totals.get("net_after_all_credits_value") is not None else net_rev),
            "Canonical primary revenue after matched returns and the deduction of unmatched merchandise credits.", tol=0.01)
        add("Unmatched Merchandise Credits (no traceable original sale)", unmatched, unmatched,
            "Reversal value that could not be matched to a sale in the data (e.g. original sold before the data window, or no customer id). "
            "Only merchandise-coded credits are deducted from canonical Net Merchandise Revenue, in the bridge; no synthetic row is added to the fact table.", info=True)
        if metric_totals.get("net_after_all_credits_value") is not None:
            add("Canonical Net Merchandise Revenue after all credits", float(metric_totals["net_after_all_credits_value"]), float(metric_totals["net_after_all_credits_value"]),
                "Same primary revenue figure used in the signoff and executive deliverables.", info=True)
        for item in (metric_totals.get("largest_reversals") or [])[:3]:
            add(f"Largest reversed sale: {item.get('sku')} on invoice {item.get('invoice') or 'n/a'}", float(item.get("value") or 0), float(item.get("value") or 0),
                f"{float(item.get('units') or 0):,.0f} units reversed ({'in full' if item.get('fully_reversed') else 'in part'}); excluded from Net Revenue.", info=True)
    elif metric_totals.get("returns_note"):
        add("Returns not netted against sales", 0.0, 0.0, str(metric_totals["returns_note"]) + " Revenue is gross of returns.", info=True)
    coverage = dataset_reconciliation.get("entity_coverage") or {}
    if coverage.get("rows_missing_entity_id"):
        add("Rows without entity ID recorded", float(coverage["rows_missing_entity_id"]), float(coverage["rows_missing_entity_id"]),
            f"{float(coverage.get('missing_entity_row_rate') or 0):.1%} of eligible rows lack {coverage.get('entity_column')}; RFM uses identified entities.", tol=0.0, info=True)
    # Invariant: the analysis table must hold real rows only (a synthetic/plug row has every text field null).
    _frame = getattr(ctx, "frame", None)
    if _frame is not None and len(_frame):
        _text_cols = [c for c in _frame.columns if not pd.api.types.is_numeric_dtype(_frame[c])]
        if _text_cols:
            _synthetic = int(_frame[_text_cols].isna().all(axis=1).sum())
            add("Synthetic / all-null rows in analysis table", 0.0, float(_synthetic),
                "Every row must trace to a source row; plug or adjustment rows are not allowed in the fact table.", tol=0.0)
    for join in ctx.audit.get("blocked_joins", []) or []:
        if isinstance(join, dict):
            source = f"{join.get('fact_table') or join.get('fromTable') or '(source)'}.{join.get('fact_column') or join.get('fromColumn') or '?'}"
            target = f"{join.get('dimension_table') or join.get('toTable') or '(target)'}.{join.get('dimension_column') or join.get('toColumn') or '?'}"
            reason = join.get("block_reason") or join.get("reason") or "Join failed cardinality or reconciliation checks."
            out.append({"check": f"BLOCKED JOIN — {source} -> {target}", "expected": None, "actual": None, "difference": None, "status": "INFO", "note": str(reason)})
    if f.metric and not (metric_totals.get("mixed_currency") and not metric_totals.get("fx_converted")):
        total = float(df[f.metric].sum())
        canonical_reg = (ctx.metrics_registry or {}).get("canonical_revenue") or {}
        canonical_reg_val = canonical_reg.get("value")
        is_sampled = bool(getattr(a, "sampled", False))
        full_pop_total = float(canonical_reg_val) if (is_sampled and canonical_reg_val is not None) else total
        ts = a.timeseries
        if ts.get("available") and f.metric_agg == "sum":
            in_series = float(ts["series"]["value"].sum())
            has_registry_periods = bool(((ctx.metrics_registry or {}).get("periods") or {}).get("values"))
            series_expected = full_pop_total if (is_sampled and has_registry_periods) else total
            undated = 0.0 if (is_sampled and has_registry_periods) else float(df.loc[df[f.date].isna(), f.metric].sum())
            series_tol = max(0.05, len(ts["series"]) * 0.005)
            add("Trend series total = grand total", series_expected, in_series + undated, f"Series {fmt_num(in_series)} + rows with no date {fmt_num(undated)}.", tol=series_tol)
        for s in a.segments:
            if f.metric_agg == "sum":
                from ..domains.legacy_olist_adapter import geo_shares_from_registry
                geo_shares = geo_shares_from_registry(ctx.metrics_registry)
                if s["dim"] == geo_shares.get("dimension") and geo_shares.get("grouped_total") is not None:
                    geo_lbl = str(
                        geo_shares.get("geo_label")
                        or ("country" if str(geo_shares.get("dimension") or "").casefold() == "country" else str(geo_shares.get("dimension") or "geographic"))
                    ).casefold()
                    add(
                        f"Segments by {s['dim']} sum to full-population {geo_lbl} total",
                        float(geo_shares["grouped_total"]), float(s["full"]["value"].sum()),
                        f"The complete {geo_lbl} breakdown is reconciled against full-population registry totals; unmatched credits remain unallocated.",
                    )
                    canonical = (ctx.metrics_registry or {}).get("canonical_revenue") or {}
                    reconciled_total = geo_shares.get("reconciled_total")
                    canonical_value = canonical.get("value", geo_shares.get("denominator"))
                    if canonical_value is not None and reconciled_total is not None:
                        country_tol = max(0.02, len(geo_shares.get("values") or []) * 0.005)
                        add(
                            f"{geo_lbl.title()} contributions and registry adjustments reconcile to canonical revenue",
                            float(canonical_value), float(reconciled_total),
                            f"{geo_lbl.title()} totals and explicit unallocated adjustments must reconcile to the canonical full-population measure.",
                            tol=country_tol,
                        )
                else:
                    add(f"Segments by {s['dim']} sum to grand total", total, float(s["full"]["value"].sum()), "Includes a '(missing)' segment for NULL values.")
        for k in a.kpis:
            if k["key"] == "metric_total" and f.metric_agg == "sum":
                add("KPI total = recomputed total", full_pop_total, float(k["value"]), "KPI_Summary vs direct SUM over the analysis table.")
        definition = ctx.audit.get("metric_definition") or {}
        source_columns = definition.get("source_columns") or []
        if definition.get("status") == "proposed" and len(source_columns) == 2 and all(column in df.columns for column in source_columns):
            left = pd.to_numeric(df[source_columns[0]], errors="coerce")
            right = pd.to_numeric(df[source_columns[1]], errors="coerce")
            calculated = left * right
            derived_total = float(calculated.sum(min_count=1)) if calculated.notna().any() else None
            add("Derived formula recomputes primary metric", derived_total, total,
                f"Formula recorded in run metadata: {definition.get('exact_expression')}; null operands are omitted consistently.",
                tol=1e-9)
        cu = a.customers
        if cu.get("available"):
            scores_df = cu.get("scores")
            if isinstance(scores_df, pd.DataFrame) and "monetary" in scores_df.columns:
                cust_total = float(scores_df["monetary"].sum())
                nocust = float(df.loc[df[f.entity].isna() | df[f.date].isna(), f.metric].sum())
                add("Customer value + unattributed = grand total", total, cust_total + nocust, f"Unattributed (no customer or date): {fmt_num(nocust)}.")
            elif isinstance(cu.get("segments"), pd.DataFrame) and "revenue" in cu["segments"].columns:
                cust_total = float(cu["segments"]["revenue"].sum())
                nocust = float(cu.get("missing_entity_metric") or 0.0)
                add(
                    "Customer value + unattributed = grand total",
                    full_pop_total,
                    cust_total + nocust,
                    f"Full-table RFM segments ({fmt_num(cust_total)}) + unattributed missing-entity revenue ({fmt_num(nocust)}).",
                )
    if fact_clean_rows is not None and fact_clean_rows != n:
        if getattr(a, "sampled", False):
            add(
                "Rows in analysis sample vs pipeline source",
                fact_clean_rows,
                n,
                f"Visual analysis uses a deterministic bounded sample ({n:,} of {fact_clean_rows:,} cleaned source rows); upstream pipeline totals and cohort metrics use the full cleaned dataset.",
                tol=0.0,
                info=True,
            )
        elif grain_counts and grain_counts.get("order_mart_rows") == fact_clean_rows:
            add(
                "Eligible order rows in analysis = eligible source orders",
                grain_counts.get("eligible_orders"),
                n,
                "The eligible analysis frame includes only eligible order-grain records; raw master order rows and item-grain rows are reconciled separately.",
                tol=0.0,
            )
        else:
            # The analysis table may be at a different grain than the fact table (e.g. an
        # order-level rollup of an item-level fact). It ties out if it matches a source
        # table at that table's own grain; only an unexplained count is a failure.
            grain_tables = sorted(t for t, (_, cleaned) in ctx.table_rows.items() if cleaned == n and t != ctx.fact_table)
            if grain_tables:
                # Prefer the table whose own key column is present in the analysis frame: that is
                # the table whose grain the rollup actually follows (e.g. orders for an order rollup).
                frame_cols = {str(c).lower() for c in df.columns}
                keyed = [t for t in grain_tables
                         if any(col in frame_cols for col in (f"{t.removesuffix('_dataset').removesuffix('s')}_id", f"{t.removesuffix('_dataset')}_id"))]
                grain_table = keyed[0] if keyed else grain_tables[0]
                grain_kind = "order" if "order" in grain_table else grain_table.removesuffix("_dataset")
                out.append({"check": "Rows in analysis table = rows reported by pipeline", "expected": float(fact_clean_rows), "actual": float(n),
                            "difference": float(n - fact_clean_rows), "status": "INFO",
                            "note": f"Analysis table is at {grain_kind} grain ({n:,} rows; one row per {grain_kind}), not {ctx.fact_table} grain ({fact_clean_rows:,} rows); counts are consistent per grain."})
            else:
                note = f"Analysis table has {int(abs(fact_clean_rows - n)):,} rows fewer/more than the fact table and no source table matches its grain. Check join keys and grain."
                add("Rows in analysis table = rows reported by pipeline", fact_clean_rows, n, note, tol=0.0)
    elif fact_clean_rows is not None:
        add("Rows in analysis table = rows reported by pipeline", fact_clean_rows, n, "The analysis table is a LEFT JOIN of the fact to its dimensions; it must not add or drop fact rows.", tol=0.0)

    # Gross vs Net Revenue reconciliation
    # For transaction data with returns/cancellations:
    # - all_eligible_revenue = net_merchandise + shipping/fees/manual adjustments
    # - For e-commerce: gross = sum(Quantity * Price) where negative qty = returns
    # - net_merchandise excludes non-merchandise charges (shipping labels, adjustments)
    if metric_totals:
        gross = metric_totals.get("raw_normalized_total")
        net = metric_totals.get("net_merchandise_revenue")
        shipping_fees = metric_totals.get("shipping_fees_manual_adjustments") or 0
        all_eligible = metric_totals.get("all_eligible_revenue")

        if net is not None:
            net_val = float(net) if net is not None else 0.0
            shipping_val = float(shipping_fees) if shipping_fees else 0.0

            # The fact-table eligible headline retains unmatched credits as a separate
            # bridge item; omitting them creates a material false variance.
            if all_eligible is not None:
                all_eligible_val = float(all_eligible)
                unmatched_val = float(metric_totals.get("unmatched_returns_value") or 0.0)
                computed_total = net_val + shipping_val + unmatched_val
                add("Gross eligible merchandise + unmatched credits + non-merchandise charges = net reconciled revenue",
                    all_eligible_val, computed_total,
                    f"Net merchandise revenue: {net_val:,.2f}; shipping/fees/adjustments: {shipping_val:,.2f}; unmatched credits: {unmatched_val:,.2f}; total: {all_eligible_val:,.2f}",
                    tol=0.01)

            # For datasets with negative quantities (returns/cancellations):
            # Check if net_merchandise > gross (happens when negative qty treated as credit)
            if gross is not None and net_val > float(gross) and not metric_totals.get("returns_netted"):
                # Eligible revenue ABOVE the raw total means the quarantined rows (returns,
                # cancellations, non-positive prices) had a NET NEGATIVE value and were
                # removed rather than netted. The headline is therefore gross of returns.
                after_dedup = metric_totals.get("after_deduplication_total")
                after_dedup_txt = (f" Raw net sales after exact de-duplication (returns netted) were {float(after_dedup):,.2f}; "
                                   f"the eligible figure is {all_eligible_val - float(after_dedup):+,.2f} versus that."
                                   if after_dedup is not None and all_eligible is not None else "")
                add("Eligible revenue exceeds raw net revenue (returns removed, not netted)",
                    net_val, float(gross),
                    f"Eligible merchandise revenue ({net_val:,.2f}) is higher than the raw normalized total ({float(gross):,.2f}) "
                    f"by {net_val - float(gross):,.2f} because quarantined rows carried a net negative value and were EXCLUDED, "
                    f"not credited against sales. The headline revenue is therefore 'gross sales excluding returns', not net revenue.{after_dedup_txt}",
                    info=True)

    # Cancellation / Return Rate calculation
    if row_counts:
        raw_rows = row_counts.get("raw_ingested_rows", 0) or 0
        quarantined_rows = row_counts.get("business_rule_quarantined_rows", 0) or 0

        if raw_rows and raw_rows > 0:
            return_rate = (quarantined_rows / raw_rows) * 100
            add("Quarantine rate % (rows excluded by business rules)",
                return_rate, return_rate,
                f"{quarantined_rows:,} of {raw_rows:,} raw rows ({return_rate:.2f}%) were quarantined for cancellations, negative quantities, "
                "non-positive prices or non-product rows. This is a data-exclusion rate, NOT a customer return/cancellation rate "
                "(reason counts can overlap, so they may sum to more than the quarantined total).",
                tol=0.01, info=True)

    return out


# ------------------------------------------------------------------------------------------------
# Assumptions
# ------------------------------------------------------------------------------------------------
def _order_grain_caveats(ctx: PackageContext) -> list[str]:
    """Emit explicit caveats when order-level conflict quarantine was suppressed due to line-item columns."""
    suppressions = list((ctx.audit or {}).get("order_grain_suppressions") or [])
    if not suppressions and getattr(ctx, "frame", None) is not None:
        try:
            from ..multi_pipeline import _order_grain_suppression_info

            info = _order_grain_suppression_info([str(c) for c in ctx.frame.columns])
            if info:
                suppressions = [{"table": ctx.fact_table or "analysis_table", **info}]
        except Exception:
            suppressions = []
    caveats: list[str] = []
    for item in suppressions:
        if not isinstance(item, dict):
            continue
        order_cols = ", ".join(str(c) for c in (item.get("order_key_columns") or []))
        disc_cols = ", ".join(str(c) for c in (item.get("discriminator_columns") or []))
        tbl = str(item.get("table") or ctx.fact_table or "table")
        if order_cols and disc_cols:
            caveats.append(
                f"Order-grain quarantine caveat ({tbl}): order/invoice/quote ID column(s) ({order_cols}) coexist with "
                f"line-item discriminator column(s) ({disc_cols}); order-level duplicate and primary-key conflict quarantine "
                "was intentionally suppressed because the table appears to be line-item grain. Verify source grain if this "
                "table is actually 1 row per order."
            )
    return caveats


def build_assumptions(ctx: PackageContext) -> list[str]:
    a, f = ctx.analysis, ctx.analysis.fields
    ml = label(f.metric) if f.metric else "records"
    from .metrics_registry import metrics_registry_for
    registry = metrics_registry_for(ctx)
    period_registry = registry.get("periods") or {}
    from ..business_definitions import assumptions_and_definitions_lines

    out = [
        *assumptions_and_definitions_lines((ctx.audit or {}).get("business_definitions")),
        f"Scope: analysis runs on the cleaned analysis table ({a.n_rows:,} rows, {a.n_cols} columns). Source files are never modified; every cleaning step is in cleaning_log.csv.",
        (f"Primary measure: '{f.metric}' ({'summed' if f.metric_agg == 'sum' else 'averaged'}), selected from the semantic profile and metric verification metadata."
         if f.metric else "No primary measure column was identified; metric-dependent outputs are omitted and record counts remain active."),
        f"Time axis: '{f.date}' (parsed to calendar dates)." if f.date else "No reliable date column was found, so trend, seasonality and cohort analyses were skipped.",
        "Partial and sparse boundary periods (including inactive or ultra-low-volume ramp-up months) are shown but excluded from growth, trend, seasonality and anomaly maths.",
        "Trend: ordinary least-squares line over complete periods; significance at p<0.05. Anomalies: robust z-score (MAD) of the residual from a centred 5-period rolling median, |z|>3.5 AND at least 50% away from that median; a month that is also unusually high/low in the other years is treated as seasonal, not anomalous. Seasonality: classical decomposition (ratio to a centred 12-month moving average), needs >=24 complete months.",
        "Segment tests use Kruskal-Wallis (rank based, robust to skew) with epsilon-squared effect size. With very large samples tiny differences are 'significant' - the effect size is the practical measure.",
        "Correlations are descriptive. They do not establish causation, and |r|>0.98 normally means one column is derived from the other.",
        "Outliers are flagged using upper-tail P99.5 / log-space MAD for non-negative right-skewed columns (zero lower-bound false positives) and 1.5xIQR otherwise, and retained in every total.",
        "Missing values remain NULL in the canonical analysis table. Aggregates use the observed non-null population; no mean, median, or mode values are written into primary data.",
        "Sign-error correction applies only to physical measures that cannot be negative (weight, length, height, width, depth, age, distance, area, volume, duration, stock quantity) and only when negatives are rare (<=2%). Sales quantities, prices and amounts are never sign-flipped: negative sales quantities are treated as returns/cancellations and matched to the original sale.",
        "Currency: " + unit_statement(ctx.currency),
        "Data-quality score weights (35/25/20/20) are a convention. BEFORE cleaning, validity is measured on the raw rows: failed type casts, business-rule violations (negative quantities, zero/negative prices, non-product rows) and rows missing the entity key (e.g. customer id). AFTER cleaning, completeness is measured directly, validity still counts columns left as text, future-dated values and rows that remain without an entity key, uniqueness counts near-unique keys that still contain duplicates, and consistency is enforced by the standardisation rules (not independently re-measured). Completeness is averaged across columns, so a single heavily-missing key column is better judged from the entity-key figures above than from completeness alone.",
        "Recommendation impact is derived from the share of the measure affected; effort ratings are judgement and should be validated with owners.",
        "Columns that look like personal data (email, phone, address, names, birth date, tokens) are excluded from the workbook sample and the dashboard.",
    ]
    if period_registry.get("observation_start") and period_registry.get("observation_end"):
        out.append(
            f"Canonical observation window: {str(period_registry['observation_start'])[:10]} through {str(period_registry['observation_end'])[:10]}. "
            "Growth compares complete periods only; the single-period YoY rate compares the latest complete period with the same calendar period one year earlier."
        )
    if period_registry.get("yoy_growth_pct") is not None:
        out.append(
            f"Canonical single-period YoY: {period_registry.get('latest_period', {}).get('period')} versus "
            f"{period_registry.get('yoy_comparison_period')} = {float(period_registry['yoy_growth_pct']):+.1f}%."
        )
    if a.sampled:
        out.insert(1, f"LIMITATION: the analysis table exceeded the in-memory limit; a deterministic sample of {a.n_rows:,} rows was used for detailed in-memory diagnostics and visuals. Full-table KPI, reconciliation, and cohort/RFM totals are reported separately from DuckDB.")
    if ctx.domain:
        out.append(f"Domain: the dataset was recognised as '{ctx.domain}'; domain-specific analyses are listed in the pipeline report.")
    out.extend([
        "Caveats, Bias Risks & Usage Guardrails: This is a descriptive sample; selection bias, survivorship bias, missingness, and data-collection drift may affect findings.",
        "Excluded records and quarantine reasons are itemized by exact row count and percentage in Cleaning_Log and Issues_Register. Null identifiers are excluded from entity-level analyses.",
        "Prohibited use: this analysis must not be used for high-impact individual decisions (including employment, credit, or insurance) without independent validation and human review.",
        "Dataset owner: Data Owners / Pipeline Operator.",
        "Recommended refresh cadence: On source refresh.",
        f"Run timestamp: {ctx.generated_at}.",
    ])
    ht_registry = registry.get("hypothesis_tests") or {}
    total_ht = int(ht_registry.get("total_tests") or 0)
    pkg_ht = int(ht_registry.get("package_tests") or 0)
    dom_ht = int(ht_registry.get("domain_tests") or 0)
    filtered_notes = [
        n for n in (a.notes or [])
        if not (total_ht > 0 and str(n).startswith("Hypothesis tests run:"))
    ]
    out.extend(filtered_notes)
    if total_ht > 0:
        out.append(
            f"Hypothesis tests run: {total_ht} statistical test(s) verified across the package "
            f"({pkg_ht} FDR-adjusted package test(s), {dom_ht} domain association test(s))."
        )
    out.extend(_order_grain_caveats(ctx))
    out.extend(ctx.audit_lines())
    return out


# ------------------------------------------------------------------------------------------------
# KPI definitions CSV, SQL, lineage
# ------------------------------------------------------------------------------------------------
def kpi_definitions(ctx: PackageContext) -> pd.DataFrame:
    """Generate deduplicated KPI definitions with domain-accurate units, owners, and formulas."""
    from agent.unit_semantics import (
        canonical_unit_for_column,
        derive_kpi_owner,
        derive_quarantine_definition,
    )

    a = ctx.analysis
    domain = str(getattr(ctx, "domain", "") or "")
    currency = getattr(ctx, "currency", None)
    seen_kpis = set()
    rows = []

    for k in a.kpis:
        if not include_headline_kpi(k):
            continue
        kpi_name = k.get("name", "")
        if kpi_name in seen_kpis:
            continue
        seen_kpis.add(kpi_name)

        cols = k.get("source_columns")
        if isinstance(cols, list):
            cols_str = ", ".join(map(str, cols))
        else:
            cols_str = str(cols or "")

        disp_val = str(k.get("display") or "").removeprefix("'")
        raw_unit = str(k.get("unit") or "").strip()
        resolved_unit = canonical_unit_for_column(
            cols_str or kpi_name,
            currency=currency,
            display=disp_val,
            kpi_key=str(k.get("key") or ""),
        )
        final_unit = resolved_unit if (raw_unit in {"", "amount", "number", "ratio"} and resolved_unit) else (raw_unit or resolved_unit or "number")
        owner = derive_kpi_owner(domain, str(k.get("key") or ""), kpi_name, cols_str)

        rows.append({
            "kpi": kpi_name,
            "value": disp_val,
            "unit": final_unit,
            "definition": k.get("definition"),
            "formula": k.get("formula"),
            "source_columns": cols_str,
            "grain": k.get("grain", "record"),
            "owner": owner,
        })

    kpi_names = [r["kpi"] for r in rows]
    dataset_recon = (ctx.audit or {}).get("dataset_reconciliation") or {}
    metric_totals = dataset_recon.get("metric_totals") or {}
    row_counts = dataset_recon.get("row_counts") or {}

    if "Cancellation Rate" not in kpi_names and "Return Rate" not in kpi_names:
        raw_rows = row_counts.get("raw_ingested_rows", 0)
        quarantined = row_counts.get("business_rule_quarantined_rows", 0)
        rate_val = f"{(quarantined / raw_rows * 100):.2f}%" if raw_rows else "TBD"

        rows.append({
            "kpi": "Quarantine Rate % (rows)",
            "value": rate_val,
            "unit": "percent",
            "definition": derive_quarantine_definition(
                domain, dataset_recon.get("quarantine_by_table"), row_counts
            ),
            "formula": "quarantined_rows / total_raw_rows * 100",
            "source_columns": "quarantined_rows, total_raw_rows",
            "grain": "record",
            "owner": derive_kpi_owner(domain, "quarantine_rate", "Quarantine Rate % (rows)"),
        })

    if metric_totals.get("returns_netted") and metric_totals.get("gross_sales_value") is not None:
        for kpi, key, definition, formula in (
            ("Gross Merchandise Sales", "gross_sales_value", "Eligible sale lines before any cancellation or return is netted.", "SUM(revenue) over eligible sale rows before return matching"),
            ("Matched Merchandise Returns", "matched_returns_value", "Value of sales reversed by a traceable cancellation/return (same customer and SKU, latest prior sale first).", "Gross Sales - Net Revenue"),
            ("Net Revenue before Unmatched Credits", "net_revenue_value", "Gross Merchandise Sales less matched merchandise returns, before unmatched credits. Fully reversed orders are excluded; partial returns reduce quantity and revenue pro rata. Credits booked on standalone charge categories (shipping, freight, or adjustment fees) are never deducted from merchandise revenue.", "Gross Merchandise Sales - Matched Merchandise Returns"),
            ("Unmatched Merchandise Credits", "unmatched_returns_value", "Merchandise reversal value with no traceable original sale in the data. It is deducted from Net Merchandise Revenue in the bridge (no synthetic row is added to the fact table).", "Merchandise reversal value - Matched Returns"),
        ):
            value = metric_totals.get(key)
            rows.append({"kpi": kpi, "value": f"{float(value):,.2f}" if value is not None else "Not available", "unit": "currency",
                         "definition": definition, "formula": formula, "source_columns": "revenue, quantity, invoice, customer id, product code",
                         "grain": "transaction", "owner": "Finance"})

    # Add gross vs net revenue if total revenue is present
    if "Total Revenue" in kpi_names:
        net_val = metric_totals.get("net_merchandise_revenue")
        display_net = f"{float(net_val):,.2f}" if net_val is not None else "Not available"

        rows.append({
            "kpi": "Merchandise Revenue (eligible rows)",
            "value": display_net,
            "unit": "currency",
            "definition": "Merchandise sales net of matched returns and unmatched merchandise credits; standalone charge entries (shipping, freight, standalone fees) are reported separately.",
            "formula": "Gross Merchandise Sales - Matched Returns - Unmatched Merchandise Credits",
            "source_columns": "revenue, revenue_class",
            "grain": "transaction",
            "owner": "Finance"
        })

    return pd.DataFrame(rows)


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def analysis_sql(ctx: PackageContext, csv_name: str = "eligible_analytics_dataset.csv") -> str:
    a, f = ctx.analysis, ctx.analysis.fields
    # Scan the complete header/domain before fixing column types. A short prefix can
    # make numeric-looking identifiers fail later when an alphanumeric ID appears.
    src = f"read_csv_auto('{csv_name}', header = true, sample_size = -1)"
    L = [
        "-- Analysis queries (DuckDB). Run from the folder that contains the cleaned CSVs:",
        "--   duckdb -c \".read analysis_queries.sql\"",
        "-- Each query reproduces a number in analysis_workbook.xlsx so results can be audited independently.", "",
        f"CREATE OR REPLACE VIEW analysis AS SELECT * FROM {src};", "",
    ]
    if not f.metric:
        L.append("-- No measure detected; only row counts are available.\nSELECT COUNT(*) AS rows FROM analysis;")
        return "\n".join(L) + "\n"
    m = _q(f.metric)
    agg = "SUM" if f.metric_agg == "sum" else "AVG"
    rec = f"COUNT(DISTINCT {_q(f.order)})" if f.order else "COUNT(*)"
    L += ["-- 1. Headline KPIs", f"SELECT {rec} AS records, {agg}({m}) AS total_measure,", f"       MEDIAN({m}) AS median_value, quantile_cont({m}, 0.9) AS p90_value,",
          f"       COUNT(*) FILTER (WHERE {m} IS NULL) * 1.0 / COUNT(*) AS missing_share", "FROM analysis;", ""]
    monthly_ctes = ""
    if f.date:
        d = _q(f.date)
        monthly_ctes = f"""WITH raw_monthly AS (
    SELECT date_trunc('month', TRY_CAST({d} AS TIMESTAMP)) AS period,
           {agg}({m}) AS value, {rec} AS records,
           COUNT(DISTINCT CAST(TRY_CAST({d} AS TIMESTAMP) AS DATE)) AS active_days,
           MIN(TRY_CAST({d} AS TIMESTAMP)) AS first_observed,
           MAX(TRY_CAST({d} AS TIMESTAMP)) AS last_observed
    FROM analysis WHERE TRY_CAST({d} AS TIMESTAMP) IS NOT NULL
    GROUP BY 1
), calendar AS (
    SELECT unnest(generate_series((SELECT MIN(period) FROM raw_monthly),
                                  (SELECT MAX(period) FROM raw_monthly), INTERVAL '1 month')) AS period
), dense_monthly AS (
    SELECT c.period, COALESCE(m.value, 0) AS value, COALESCE(m.records, 0) AS records,
           COALESCE(m.active_days, 0) AS active_days,
           m.first_observed, m.last_observed
    FROM calendar c LEFT JOIN raw_monthly m USING (period)
), windowed AS (
    SELECT *, MIN(period) OVER () AS first_period, MAX(period) OVER () AS last_period,
           AVG(records) OVER (ORDER BY period ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING) AS next3_avg,
           AVG(records) OVER (ORDER BY period ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS prior3_avg,
           LEAD(records) OVER (ORDER BY period) AS next_records,
           QUANTILE_CONT(records, 0.5) FILTER (WHERE records > 0) OVER () AS median_vol,
           QUANTILE_CONT(active_days, 0.5) FILTER (WHERE records > 0) OVER () AS median_active_days
    FROM dense_monthly
), marked AS (
    SELECT *, CASE
        WHEN records = 0 THEN 'No observations'
        WHEN period = first_period AND (
             EXTRACT(DAY FROM first_observed) > 3 OR (next3_avg > 0 AND records < 0.20 * next3_avg))
            THEN 'Incomplete / Cutoff Period'
        WHEN period = last_period AND (
             last_observed < date_trunc('month', period) + INTERVAL '1 month' - INTERVAL '3 days'
             OR (prior3_avg > 0 AND records < 0.20 * prior3_avg))
            THEN 'Incomplete / Cutoff Period'
        WHEN (median_active_days >= 20 AND active_days < 20)
             OR (median_vol > 0 AND records < 0.10 * median_vol)
             OR (records > 0 AND next_records = 0)
            THEN 'Sparse / Cutoff Period'
        ELSE 'Complete' END AS period_status
    FROM windowed
)"""
        L += ["-- 2. Monthly trend with observed coverage and 20% boundary-volume cutoff detection.",
              "-- First/last cutoff periods are shown but excluded from MoM, YoY, and anomaly outputs.",
              monthly_ctes + ", history AS (",
              "    SELECT *, period_status = 'Complete' AS eligible,",
              "           LAG(value) OVER (ORDER BY period) AS prior_value,",
              "           LAG(period_status = 'Complete') OVER (ORDER BY period) AS prior_eligible,",
              "           LAG(value, 12) OVER (ORDER BY period) AS year_ago_value,",
              "           LAG(period_status = 'Complete', 12) OVER (ORDER BY period) AS year_ago_eligible",
              "    FROM marked", ")",
              "SELECT period, value, records, period_status,",
              "       CASE WHEN eligible AND prior_eligible THEN value / NULLIF(prior_value, 0) - 1 END AS mom_growth,",
              "       CASE WHEN eligible AND year_ago_eligible THEN value / NULLIF(year_ago_value, 0) - 1 END AS yoy_growth",
              "FROM history ORDER BY period;", ""]
        fy_start = int((((getattr(ctx, "audit", {}) or {}).get("business_definitions") or {}).get("definitions") or {}).get("fiscal_year_start_month") or 1)
        if fy_start != 1:
            from ..yoy import fiscal_year_duckdb_sql
            from .metrics_registry import metrics_registry_for
            ts_col = f"TRY_CAST({d} AS TIMESTAMP)"
            fy_expr_sql = fiscal_year_duckdb_sql(ts_col, fy_start)
            reg_periods = (metrics_registry_for(ctx).get("periods") or {})
            fy_summary_comment = ", ".join(
                f"{item.get('fiscal_year')}={float(item.get('value') or 0):,.2f}"
                for item in (reg_periods.get("fiscal_summary") or [])[:6]
                if isinstance(item, dict) and item.get("fiscal_year")
            )
            L += [
                f"-- 2b. Fiscal Year aggregation ({reg_periods.get('fiscal_calendar') or f'fiscal_year_start_month={fy_start}'})",
                *( [f"-- Reconciled Fiscal Summary: {fy_summary_comment}"] if fy_summary_comment else [] ),
                f"SELECT {fy_expr_sql} AS fiscal_year,",
                f"       COUNT(*) AS records, {agg}({m}) AS fiscal_year_total",
                f"FROM analysis WHERE {ts_col} IS NOT NULL GROUP BY 1 ORDER BY 1;",
                "",
            ]
    for i, s in enumerate(a.segments, start=3):
        dim = _q(s["dim"])
        L += [f"-- {i}. {label(s['dim'])} breakdown with share and cumulative share (Pareto)",
              f"WITH t AS (SELECT COALESCE(CAST({dim} AS VARCHAR), '(missing)') AS segment, {agg}({m}) AS value, {rec} AS records FROM analysis GROUP BY 1)",
              "SELECT segment, value, records, value / SUM(value) OVER () AS share,", "       SUM(value) OVER (ORDER BY value DESC) / SUM(value) OVER () AS cumulative_share",
              "FROM t ORDER BY value DESC;", ""]
    if a.customers.get("available"):
        e, d = _q(f.entity), _q(f.date)
        frequency = f"COUNT(DISTINCT {_q(f.order)})" if f.order else "COUNT(*)"
        L += ["-- RFM base table (scores are assigned in Python; quintiles of these three columns)",
              f"SELECT {e} AS customer, date_diff('day', MAX(TRY_CAST({d} AS TIMESTAMP)), (SELECT MAX(TRY_CAST({d} AS TIMESTAMP)) FROM analysis) + INTERVAL 1 DAY) AS recency_days,",
              f"       {frequency} AS frequency, SUM({m}) AS monetary", f"FROM analysis WHERE {e} IS NOT NULL GROUP BY 1;", ""]
        L += ["-- Monthly cohort retention: first activity month versus each active month.",
              "WITH activity AS (",
              f"    SELECT {e} AS customer, date_trunc('month', TRY_CAST({d} AS TIMESTAMP)) AS activity_month",
              f"    FROM analysis WHERE {e} IS NOT NULL AND TRY_CAST({d} AS TIMESTAMP) IS NOT NULL GROUP BY 1, 2",
              "), first_purchase AS (SELECT customer, MIN(activity_month) AS cohort_month FROM activity GROUP BY 1),",
              "cohort_activity AS (",
              "    SELECT f.cohort_month, date_diff('month', f.cohort_month, a.activity_month) AS month_index,",
              "           COUNT(DISTINCT a.customer) AS active_customers",
              "    FROM activity a JOIN first_purchase f USING (customer)",
              "    WHERE date_diff('month', f.cohort_month, a.activity_month) BETWEEN 0 AND 11",
              "    GROUP BY 1, 2",
              "), cohort_sizes AS (SELECT cohort_month, COUNT(*) AS cohort_size FROM first_purchase GROUP BY 1)",
              "SELECT c.cohort_month, c.month_index, c.active_customers, s.cohort_size,",
              "       c.active_customers::DOUBLE / NULLIF(s.cohort_size, 0) AS retention_rate",
              "FROM cohort_activity c JOIN cohort_sizes s USING (cohort_month) ORDER BY 1, 2;", ""]
    if f.date and monthly_ctes:
        L += ["-- Robust anomaly checks use only Complete periods; cutoff and empty periods cannot trigger alerts.",
              monthly_ctes + ", complete AS (SELECT period, value FROM marked WHERE period_status = 'Complete'),",
              "center AS (SELECT MEDIAN(value) AS med FROM complete),",
              "deviation AS (SELECT c.period, c.value, ABS(c.value - x.med) AS abs_dev, x.med FROM complete c CROSS JOIN center x),",
              "spread AS (SELECT MEDIAN(abs_dev) AS mad FROM deviation)",
              "SELECT d.period, d.value, 0.6745 * (d.value - d.med) / NULLIF(s.mad, 0) AS robust_z",
              "FROM deviation d CROSS JOIN spread s",
              "WHERE ABS(0.6745 * (d.value - d.med) / NULLIF(s.mad, 0)) > 3.5;", ""]
    return "\n".join(L)


def lineage_md(ctx: PackageContext, applied: list[dict[str, Any]], files_in: list[str], files_out: list[str]) -> str:
    L = ["# Data lineage", "", f"Run `{ctx.run_id}` generated {ctx.generated_at}.", "", "## Flow", "",
         "```", "raw upload(s) -> isolated raw tables -> cleaned tables -> joined analysis table -> analysis engine -> deliverables", "```", "", "## Sources", ""]
    L += [f"- `{Path(p).name}`" for p in files_in] or ["- (none recorded)"]
    L += ["", "## Cleaned tables", "", "| Table | Raw rows | Clean rows |", "|---|---:|---:|"]
    L += [f"| {t} | {r:,} | {c:,} |" for t, (r, c) in ctx.table_rows.items()]
    L += ["", "## Joins applied", ""]
    L += [f"- `{r['fromTable']}.{r['fromColumn']}` -> `{r['toTable']}.{r['toColumn']}` (FK coverage {float(r.get('fkValueCoverage', 1)):.1%})" for r in applied] or ["- none (single table)"]
    L += ["", "## Derived outputs", ""]
    L += [f"- `{n}`" for n in files_out]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------
# Charts (PNG, for decks/emails)
# ------------------------------------------------------------------------------------------------
def _mpl(has_indic: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..report_styling import preferred_mpl_sans_fonts
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": preferred_mpl_sans_fonts(has_indic), "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def make_charts(ctx: PackageContext, out_dir: Path) -> list[Path]:
    from ..report_styling import has_indic_text
    a, f = ctx.analysis, ctx.analysis.fields
    indic_probe = " ".join([
        str(f.metric or ""),
        *(str(s.get("dim") or "") for s in (getattr(a, "segments", None) or [])[:3]),
        *(str(idx) for s in (getattr(a, "segments", None) or [])[:2] for idx in list(s["table"].index[:10])),
    ])
    use_indic = has_indic_text(indic_probe)
    plt = _mpl(has_indic=use_indic)
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    ml = label(f.metric) if f.metric else "Records"
    fm = FuncFormatter(lambda v, _: fmt_num(v))
    files: list[Path] = []
    files_lock = threading.Lock()

    # Avoid double layout render passes: bbox_inches="tight" handles margin fitting in save().
    CHART_DPI = 96
    MIN_WIDTH_PX = 1200

    def save(fig, name: str, *, pyplot_managed: bool = False) -> None:
        p = out_dir / name
        fig.savefig(p, dpi=CHART_DPI)
        # These first-pass charts use independent Figure instances and do not
        # register with pyplot's process-global figure manager.
        if pyplot_managed:
            plt.close(fig)
        else:
            fig.clear()
        with files_lock:
            files.append(p)

    def new_figure(figsize):
        fig = Figure(figsize=figsize, facecolor="white")
        FigureCanvasAgg(fig)
        return fig, fig.subplots()

    def render_trend() -> None:
        ts = a.timeseries
        if ts.get("available"):
            s = ts["series"]
            complete = s.loc[~s["partial"].astype(bool)]
            if len(complete) < 2:
                return
            # Calculate figsize to ensure the same minimum chart width at export DPI.
            width_in = max(9.2, MIN_WIDTH_PX / CHART_DPI)
            fig, ax = new_figure((width_in, 4.0))
            x = np.arange(len(complete))
            values = complete["value"].to_numpy(dtype=float)
            ax.plot(x, values, color=BLUE, lw=2.2, marker="o", ms=3.5, label=ml)
            moving_average = pd.Series(values).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            ax.plot(x, moving_average, color=ORANGE, lw=1.6, ls=":", label="3-period average")
            step = max(1, (len(complete) + 7) // 8)
            ax.set_xticks(x[::step])
            ax.set_xticklabels([str(p) for p in complete.index][::step], rotation=20 if len(complete) > 8 else 0, ha="right" if len(complete) > 8 else "center", fontsize=8.5)
            ax.margins(x=0.03, y=0.10)
            ax.yaxis.set_major_formatter(fm)

            def title_case_metric(text: str) -> str:
                """Title-case metric names properly, keeping acronyms uppercase."""
                words = text.split()
                result = []
                for w in words:
                    if w.isupper() and len(w) > 1:
                        result.append(w)
                    else:
                        result.append(w.capitalize())
                return " ".join(result)

            excluded_trailing = str(s.index[-1]) if len(s) and bool(s["partial"].iloc[-1]) else None
            partial_note = f" · excluded incomplete trailing period {excluded_trailing}" if excluded_trailing else ""
            ax.set_title(
                f"{title_case_metric(ml)} by {title_case_metric(ts['grain_name'].lower())}{partial_note}",
                loc="left", fontweight="bold", color=INK, pad=10,
            )
            ax.legend(frameon=False, loc="upper left", fontsize=8.5)
            fig.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.22)
            save(fig, "chart_trend.png")
    def render_segments() -> None:
        for k, seg in enumerate(a.segments[:2], start=1):
            t = seg["table"].iloc[:10]
            if len(t) < 2:
                continue
            max_abs = float(t["value"].max()) if len(t) else 0.0
            min_abs = float(t["value"].min()) if len(t) else 0.0
            if max_abs == 0.0 and min_abs == 0.0:
                continue
            height_in = max(0.48 * len(t) + 1.5, 3.6)
            width_in = max(8.5, MIN_WIDTH_PX / CHART_DPI)
            fig, ax = new_figure((width_in, height_in))
            short_labels = [
                (str(i)[:25] + "…") if len(str(i)) > 28 else str(i)
                for i in t.index
            ][::-1]
            vals_rev = t["value"].to_numpy()[::-1]
            shares_rev = t["share"].to_numpy()[::-1]
            from ..domains.legacy_olist_adapter import geo_shares_from_registry
            _geo_reg = geo_shares_from_registry(ctx.metrics_registry)
            registry_country = _geo_reg.get("dimension") == seg.get("dim")
            share_digits = 2 if registry_country else 1
            ax.barh(short_labels, vals_rev, color=BLUE, height=0.62)
            for yv, v, sh in zip(range(len(t)), vals_rev, shares_rev):
                pad_offset = max(abs(max_abs) * 0.012, 0.0)
                x_pos = v + pad_offset if v >= 0 else v - pad_offset
                ha = "left" if v >= 0 else "right"
                ax.text(x_pos, yv, f"{fmt_num(v)}" + (f" ({sh * 100:.{share_digits}f}%)" if f.metric_agg == "sum" and pd.notna(sh) else ""), va="center", ha=ha, fontsize=8.5, color=INK)
            ax.xaxis.set_major_formatter(fm)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", labelsize=8.5)
            lo_x = min(0.0, min_abs * 1.18) if min_abs < 0 else 0.0
            hi_x = max(1e-6, max_abs * 1.30)
            ax.set_xlim(lo_x, hi_x)
            ax.set_title(f"{ml} by {label(seg['dim'])}", loc="left", fontweight="bold", color=INK, pad=10)
            fig.subplots_adjust(left=0.22, right=0.95, top=0.86, bottom=0.14)
            save(fig, f"chart_segment_{k}_{re.sub(r'[^a-z0-9]+', '_', snake(seg['dim']))[:24]}.png")

    def render_distribution() -> None:
        d = a.dist
        if not d:
            return
        h = d["hist"]
        width_in = max(7.5, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = new_figure((width_in, 3.4))
        ax.bar(h["edges"][:-1], h["counts"], width=np.diff(h["edges"]), align="edge", color=BLUE, edgecolor="white", lw=0.5)
        ax.axvline(d["median"], color=ORANGE, lw=1.6, label=f"median {fmt_num(d['median'])}")
        ax.axvline(d["mean"], color=ORANGE, lw=1.6, ls=":", label=f"mean {fmt_num(d['mean'])}")
        ax.xaxis.set_major_formatter(fm)
        ax.set_title(f"Distribution of {ml} ({h['clipped_to']})", loc="left", fontweight="bold", color=INK)
        ax.legend(frameon=False, fontsize=8)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.18)
        save(fig, "chart_distribution.png")

    def render_correlation() -> None:
        c = a.corr
        c_columns = list(c.get("columns") or [])
        metric_definition = (ctx.audit or {}).get("metric_definition") or {}
        derived_metric = metric_definition.get("metric_name") or f.metric
        if metric_definition.get("exact_expression") and derived_metric in c_columns:
            c_columns.remove(derived_metric)
        if not (c.get("available") and len(c_columns) >= 3):
            return
        p = c["pearson"].loc[c_columns, c_columns]
        n = len(p)
        width_in = max(0.8 * n + 2.8, MIN_WIDTH_PX / CHART_DPI)
        height_in = max(0.75 * n + 2.0, MIN_WIDTH_PX / CHART_DPI * 0.85)
        fig, ax = new_figure((width_in, height_in))
        im = ax.imshow(p.to_numpy(dtype=float), cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(p)))
        ax.set_xticklabels([label(x) for x in p.columns], rotation=45, ha="right", rotation_mode="anchor", fontsize=8.5)
        ax.set_yticks(range(len(p)))
        ax.set_yticklabels([label(x) for x in p.index], fontsize=8.5)
        ax.grid(False)
        for i in range(len(p)):
            for j in range(len(p)):
                v = p.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.6 else INK)
        ax.set_title("Correlation matrix (Pearson)", loc="left", fontweight="bold", color=INK)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, format=FuncFormatter(lambda v, _: f"{v:.2f}"))
        cbar.ax.tick_params(labelsize=8.5)
        fig.subplots_adjust(left=0.18, right=0.92, top=0.88, bottom=0.24)
        save(fig, "chart_correlation.png")

    def render_quality() -> None:
        sc = ctx.scorecard
        if sc.empty:
            return
        height_in = max(0.55 * len(sc) + 1.6, MIN_WIDTH_PX / CHART_DPI * 0.62)
        width_in = max(8.8, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = new_figure((width_in, height_in))
        yv = np.arange(len(sc))
        ax.barh(yv + 0.18, sc["dq_score_before"], height=0.34, color="#b7c9e2", label="Before cleaning")
        ax.barh(yv - 0.18, sc["dq_score_after"], height=0.34, color=BLUE, label="After cleaning")
        ax.set_yticks(yv)
        ax.set_yticklabels(sc["table"], fontsize=8.5)
        ax.set_xlim(0, 106)
        ax.axvline(95, color="#0ca30c", lw=1, ls="--")
        ax.text(95.5, len(sc) - 0.45, "green ≥ 95", fontsize=7.5, color="#006300", fontfamily="DejaVu Sans")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title("Data-quality score by table", loc="left", fontweight="bold", color=INK, pad=18)
        ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2)
        fig.subplots_adjust(left=0.22, right=0.96, top=0.80, bottom=0.14)
        save(fig, "chart_data_quality.png")

    # Render charts sequentially on the calling thread to avoid Matplotlib/CPython GIL contention.
    chart_jobs = (render_trend, render_segments, render_distribution, render_correlation, render_quality)
    for job in chart_jobs:
        job()

    # Keep a stable chart contract for downstream reports. When a dataset does not
    # support a business view, these charts explain the limitation using observed
    # dataset structure instead of fabricated values.
    present = {path.name for path in files} | {path.name for path in out_dir.glob("*.png")}

    def create_note_chart(filename: str, title: str, message: str, *, overwrite: bool = False) -> None:
        if filename in present and not overwrite:
            return
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.axis("off")
        ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=16)
        ax.text(0.02, 0.55, message, transform=ax.transAxes, va="center", wrap=True,
                fontsize=11, color=INK)
        save(fig, filename, pyplot_managed=True)
        present.add(filename)

    if "chart_trend.png" not in present:
        create_note_chart(
            "chart_trend.png", "Trend analysis availability",
            f"A time trend cannot be calculated from {a.n_rows:,} analysed rows because no valid date field was detected.",
        )
    if "chart_distribution.png" not in present:
        if len(a.missing):
            values = np.maximum(0, len(ctx.frame.columns) - a.missing["missing"].to_numpy(dtype=float))
            fig, ax = plt.subplots(figsize=(9, 3.4))
            ax.hist(values, bins=min(20, max(5, int(np.sqrt(len(values))))), color=BLUE, edgecolor="white")
            ax.set_title("Distribution of populated fields per row", loc="left", fontweight="bold", color=INK)
            ax.set_xlabel("Non-missing fields")
            ax.set_ylabel("Rows")
            save(fig, "chart_distribution.png", pyplot_managed=True)
            present.add("chart_distribution.png")
        else:
            create_note_chart("chart_distribution.png", "Measure distribution availability",
                              "No numeric measure with sufficient observations was detected for a distribution chart.")
    if "chart_correlation.png" not in present:
        create_note_chart(
            "chart_correlation.png", "Correlation analysis availability",
            "A Pearson correlation matrix was not calculated because fewer than three eligible numeric measures were available.",
            overwrite=True,
        )
    if "chart_data_quality.png" not in present:
        missing = a.missing.sort_values("missing_pct", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, max(3.4, 0.34 * len(missing) + 1.2)))
        ax.barh([label(str(name)) for name in missing["column"]],
                missing["missing_pct"].to_numpy(dtype=float) * 100, color=BLUE)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Missing values (%)")
        ax.set_title("Column completeness from analysed rows", loc="left", fontweight="bold", color=INK)
        save(fig, "chart_data_quality.png", pyplot_managed=True)
        present.add("chart_data_quality.png")

    # Category revenue and Pareto outputs use the selected real dimension and
    # measure, or row counts when no business measure was available.
    dimension = next(iter(analytical_dimensions(ctx.frame, list(f.dims))), None)
    if dimension:
        source = ctx.frame[[dimension] + ([f.metric] if f.metric and f.metric != dimension else [])].copy()
        source[dimension] = source[dimension].astype("string").fillna("(Missing)")
        if f.metric and f.metric in source:
            source["_value"] = pd.to_numeric(source[f.metric], errors="coerce")
            grouped = source.groupby(dimension, dropna=False)["_value"].sum(min_count=1).dropna().sort_values(ascending=False).head(20)
            metric_title = label(f.metric)
        else:
            grouped = source.groupby(dimension, dropna=False).size().sort_values(ascending=False).head(20).astype(float)
            metric_title = "Records"
        if not grouped.empty:
            shares = grouped / grouped.sum() if grouped.sum() else grouped * 0
            cumulative = shares.cumsum()
            fig, ax = plt.subplots(figsize=(9, max(3.8, 0.32 * len(grouped) + 1.2)))
            positions = np.arange(len(grouped))
            ax.barh(positions, grouped.to_numpy()[::-1], color=BLUE)
            ax.set_yticks(positions, [str(value) for value in grouped.index[::-1]])
            ax.set_xlabel(metric_title)
            ax.set_title(f"{label(dimension)} Pareto", loc="left", fontweight="bold", color=INK)
            save(fig, "category_pareto.png", pyplot_managed=True)
            present.add("category_pareto.png")
    if "category_pareto.png" not in present:
        create_note_chart("category_pareto.png", "Category concentration availability",
                          "No eligible categorical dimension was detected for category concentration analysis.")

    def _is_long_hash_id(text: str) -> bool:
        cleaned = text.strip()
        return (len(cleaned) >= 16 and bool(re.fullmatch(r"[0-9a-fA-F_-]+", cleaned))) or len(cleaned) >= 28

    def _format_pareto_label(desc_val: Any, code_val: Any = None) -> str:
        desc_text = "" if pd.isna(desc_val) else str(desc_val).strip()
        code_text = "" if code_val is None or pd.isna(code_val) else str(code_val).strip()
        if desc_text and desc_text != code_text and not _is_long_hash_id(desc_text):
            short_desc = (desc_text[:16] + "…") if len(desc_text) > 17 else desc_text
            if code_text:
                short_code = (code_text[:8] + "…") if _is_long_hash_id(code_text) or len(code_text) > 10 else code_text
                return f"{short_desc} ({short_code})"
            return short_desc
        target = code_text or desc_text or "(unknown)"
        if _is_long_hash_id(target) or len(target) > 14:
            return f"{target[:8]}…"
        return target

    products = getattr(ctx, "product_revenue", pd.DataFrame())
    if products.empty:
        product_revenue_path = Path(ctx.run_dir) / "product_revenue.csv"
        if product_revenue_path.is_file():
            try:
                candidate = pd.read_csv(product_revenue_path, encoding="utf-8-sig")
                if {"Description", "Total Revenue"}.issubset(candidate.columns):
                    products = candidate
                elif {"product_id", "total_revenue"}.issubset(candidate.columns):
                    products = pd.DataFrame({
                        "StockCode": candidate["product_id"].astype("string"),
                        "Description": (
                            candidate["product_category_name_english"].astype("string")
                            if "product_category_name_english" in candidate.columns
                            else candidate["product_id"].astype("string")
                        ),
                        "Total Revenue": pd.to_numeric(candidate["total_revenue"], errors="coerce"),
                        "Cumulative Pareto %": pd.to_numeric(
                            candidate.get("cumulative_pareto_pct"), errors="coerce"
                        ),
                    }).dropna(subset=["Total Revenue"]).sort_values("Total Revenue", ascending=False).head(20)
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                products = pd.DataFrame()
    if products.empty:
        pareto_path = Path(ctx.run_dir) / "pareto_analysis.csv"
        if pareto_path.is_file():
            try:
                pareto = pd.read_csv(pareto_path)
                product_rows = pareto.loc[
                    pareto.get("dimension", pd.Series(dtype="string")).astype("string").str.casefold().eq("product")
                ].copy()
                if not product_rows.empty and {"entity", "gmv"}.issubset(product_rows.columns):
                    product_rows["gmv"] = pd.to_numeric(product_rows["gmv"], errors="coerce")
                    product_rows = product_rows.dropna(subset=["gmv"]).sort_values("gmv", ascending=False).head(20)
                    products = pd.DataFrame({
                        "StockCode": product_rows["entity"].astype("string"),
                        "Description": product_rows["entity"].astype("string"),
                        "Total Revenue": product_rows["gmv"],
                        "Cumulative Pareto %": pd.to_numeric(
                            product_rows.get("cumulative_revenue_share_pct"), errors="coerce"
                        ),
                    })
                    products.attrs["merchandise_revenue_total"] = float(product_rows["gmv"].sum())
            except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError):
                products = pd.DataFrame()
    if "product_pareto.png" not in present:
        if not products.empty and {"Description", "Total Revenue"}.issubset(products.columns):
            table = products.head(20).copy()
            stock_series = table["StockCode"] if "StockCode" in table.columns else pd.Series([None] * len(table), index=table.index)
            formatted_labels = [
                _format_pareto_label(desc_val, code_val)
                for desc_val, code_val in zip(table["Description"], stock_series)
            ]
            values = pd.to_numeric(table["Total Revenue"], errors="coerce").fillna(0).to_numpy(dtype=float)
            if len(values) and np.any(values):
                fig, ax = plt.subplots(figsize=(12.5, 6.4))
                positions = np.arange(len(values))
                ax.bar(positions, values, color=BLUE, label="Merchandise revenue")
                max_val = float(np.nanmax(values))
                if max_val > 0:
                    ax.set_ylim(0, max_val * 1.12)
                total_base = float((getattr(products, "attrs", {}) or {}).get("merchandise_revenue_total") or 0.0)
                if total_base <= 0:
                    total_base = float(values.sum())
                if "Cumulative Pareto %" in table.columns:
                    cumulative = pd.to_numeric(table["Cumulative Pareto %"], errors="coerce").fillna(0).to_numpy(dtype=float)
                else:
                    cumulative = np.cumsum(values) / total_base * 100 if total_base else np.zeros(len(values))
                ax2 = ax.twinx()
                ax2.plot(positions, cumulative, color=ORANGE, marker="o", linewidth=2, label="Cumulative share")
                ax2.axhline(80, color=MUTED, linewidth=1, linestyle="--", label="80% threshold")
                ax2.set_ylim(0, max(105, float(np.nanmax(cumulative)) + 5 if len(cumulative) else 105))
                ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(round(y))}%"))
                ax2.tick_params(axis="y", labelrotation=0)
                ax2.set_ylabel("Cumulative merchandise revenue (%)", rotation=270, labelpad=16)
                ax.set_xticks(positions)
                ax.set_xticklabels(formatted_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
                ax.set_ylabel("Net merchandise revenue")
                ax.set_title("Product / SKU Pareto", loc="left", fontweight="bold", color=INK, pad=26)
                ax.grid(axis="y", alpha=0.2)
                handles, names = ax.get_legend_handles_labels()
                handles2, names2 = ax2.get_legend_handles_labels()
                ax.legend(
                    handles + handles2, names + names2,
                    loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=8, frameon=False,
                )
                fig.tight_layout()
                save(fig, "product_pareto.png", pyplot_managed=True)
                present.add("product_pareto.png")
        if "product_pareto.png" not in present:
            create_note_chart("product_pareto.png", "Product / SKU Pareto availability",
                              "No product identifier and verified measure were detected for a product-level Pareto chart. The product_revenue.csv table is generated when those roles are available.")

    segment_charts = list(out_dir.glob("chart_segment_*.png"))
    if not segment_charts:
        segment_dimension = next(iter(analytical_dimensions(ctx.frame, list(f.dims))), None)
        if segment_dimension:
            counts = ctx.frame[segment_dimension].astype("string").fillna("(Missing)").value_counts().head(10)
            fig, ax = plt.subplots(figsize=(9, max(3.4, 0.34 * len(counts) + 1.2)))
            ax.barh([str(value) for value in counts.index[::-1]], counts.to_numpy()[::-1], color=BLUE)
            ax.set_xlabel("Records")
            ax.set_title(f"Record count by {label(segment_dimension)}", loc="left", fontweight="bold", color=INK)
            save(fig, f"chart_segment_1_{re.sub(r'[^a-z0-9]+', '_', snake(segment_dimension))[:24]}.png", pyplot_managed=True)
        else:
            create_note_chart("chart_segment_1_records.png", "Segment analysis availability",
                              "No eligible categorical dimension was detected for a segment breakdown.")
    return files


# ------------------------------------------------------------------------------------------------
# Deliverables index
# ------------------------------------------------------------------------------------------------
DESCRIPTIONS = [
    ("analyst_package_status.json", "Audit", "Final package completion state, file-size checks, and deliverable validation results."),
    ("analysis_workbook.xlsx", "START HERE", "Multi-tab Excel workbook: executive summary, KPIs, trend, segments, correlations, customer analytics, insights, recommendations, data-quality tabs, reconciliation."),
    ("interactive_dashboard.html", "START HERE", "Self-contained interactive dashboard (open in any browser; filters, hover tooltips, table views, light/dark, print)."),
    ("dashboard_payload.json", "Machine readable", "Schema-validated dashboard payload with full-data pre-aggregated rollups, typed clean record previews, KPI definitions, filter dimensions, and charts."),
    ("executive_presentation.pptx", "START HERE", "Stakeholder deck: headline, KPIs, trend, segments, data quality, prioritised recommendations, next steps."),
    ("excel_interactive_dashboard.xlsx", "START HERE", "Interactive Excel dashboard with four governed model/presentation tabs, structured clean data, and legacy compatibility/domain analysis tabs."),
    ("executive_insight_report.pdf", "START HERE", "Written executive report: answer first, key numbers, findings with evidence, charts, ranked recommendations, caveats."),
    ("executive_insight_report.md", "Decisions", "Same executive report as Markdown (editable / paste into email or wiki)."),
    ("analysis_notebook.ipynb", "Technical", "Commented Jupyter notebook that reproduces the analysis; edit and re-run on master_analytics.csv."),
    ("advanced_metrics.csv", "Machine readable", "Computed dataset-wide metrics, trends, distributions, and relationship analysis."),
    ("category_performance.csv", "Decisions", "Aggregated performance by the dataset's detected business category."),
    ("category_revenue.csv", "Decisions", "Revenue or primary-measure aggregation by detected category."),
    ("business_report.docx", "START HERE", "Editable business report with evidence-backed executive findings and generated charts."),
    ("quality_report.pdf", "Data quality", "Consolidated data quality, profiling, EDA summary, and cleaning audit PDF report."),
    ("recommendations.csv", "Decisions", "Prioritised action list with impact, effort, owner and KPI to track."),
    ("insights.csv", "Decisions", "Every insight with finding, so-what, evidence tab and confidence."),
    ("kpi_definitions.csv", "Decisions", "KPI dictionary: definition, formula, source columns."),
    ("data_quality_scorecard.csv", "Data quality", "Per-table DQ scores before vs after cleaning."),
    ("column_quality.csv", "Data quality", "Per-column completeness, cardinality, imputation and flags."),
    ("cleaning_log.csv", "Data quality", "Audit trail of every cleaning step with rows affected."),
    ("data_issues_register.csv", "Data quality", "Open issues with severity, owner and recommended follow-up."),
    ("reconciliation_report.csv", "Data quality", "Independent tie-out checks of totals (all should PASS)."),
    ("data_dictionary.csv", "Reference", "Columns, roles, sensitivity flags and profile statistics."),
    ("analysis_queries.sql", "Reproducibility", "DuckDB SQL reproducing the headline numbers."),
    ("data_lineage.md", "Reproducibility", "Sources, cleaning, joins and derived outputs."),
    ("assumptions_and_limitations.md", "Reference", "Method, assumptions and known limitations."),
    ("analysis_summary.json", "Machine readable", "KPIs, insights and recommendations as JSON for BI/API use."),
    ("chart_trend.png", "Charts", "Trend chart for decks and emails."),
    ("chart_distribution.png", "Charts", "Distribution chart."),
    ("chart_correlation.png", "Charts", "Correlation heat-map."),
    ("chart_data_quality.png", "Charts", "Data-quality before/after."),
    ("final_analytics_dataset.csv", "Data", "Cleaned, joined canonical master analysis table."),
]


def deliverables_index(ctx: PackageContext, present: set[str]) -> str:
    a = ctx.analysis
    L = ["# Deliverables index", "", f"Run `{ctx.run_id}` - generated {ctx.generated_at}", ""]
    o = ctx.overall_dq
    L += ["## At a glance", ""]
    for k in a.kpis[:6]:
        L.append(f"- **{k['name']}:** {k['display']}")
    if o.get("after") is not None:
        L.append(f"- **Data quality:** {o['after']:.1f}/100 ({o['rag']}), from {o['before']:.1f} before cleaning")
    if not ctx.issues.empty:
        L.append(f"- **Open issues:** {int((ctx.issues['severity'] == 'High').sum())} high, {int((ctx.issues['severity'] == 'Medium').sum())} medium, {int((ctx.issues['severity'] == 'Low').sum())} low")
    L += ["", "## Source and cleaned row counts", "", "| Table | Input rows | Cleaned rows |", "|---|---:|---:|"]
    if ctx.table_rows:
        for table, (raw_rows, cleaned_rows) in sorted(ctx.table_rows.items()):
            L.append(f"| `{table}` | {int(raw_rows or 0):,} | {int(cleaned_rows or 0):,} |")
    else:
        L.append(f"| `analysis` | {ctx.source_row_count:,} | {ctx.analysis.n_rows:,} analysed |")
    fails = [r for r in ctx.reconciliation if r["status"] == "FAIL"]
    L.append(f"- **Reconciliation:** {'ALL CHECKS PASS' if not fails else str(len(fails)) + ' CHECK(S) FAIL - see reconciliation_report.csv'}")
    L += ["", "## Top recommendations", ""]
    L += [f"{r['priority']}. **{r['title']}** ({r['impact']} impact / {r['effort']} effort) - {r['action']}" for r in ctx.recommendations[:5]]
    L += ["", "## Files", "", "| File | Purpose | What it is |", "|---|---|---|"]
    for name, group, desc in DESCRIPTIONS:
        if name in present:
            L.append(f"| `{name}` | {group} | {desc} |")
    seg_charts = sorted(n for n in present if n.startswith("chart_segment_"))
    for n in seg_charts:
        L.append(f"| `{n}` | Charts | Segment breakdown chart. |")
    chart_files = sorted(name for name in present if name.endswith(".png"))
    if chart_files:
        L += ["", "## Generated chart files", ""]
        L.extend(f"- `{name}`" for name in chart_files)
    L += ["", "The pipeline's own outputs (cleaned tables, profile, EDA, methodology, Power BI assets, business report) are listed in the run manifest.", ""]
    return "\n".join(L)


def reconciliation_markdown(ctx: PackageContext) -> str:
    """reconciliation_report.md: human-readable twin of reconciliation_report.csv with the revenue bridge on top."""
    from ..currency import money_text, unit_statement
    cur = ctx.currency
    rows = list(ctx.reconciliation or [])
    fails = [r for r in rows if r.get("status") == "FAIL"]
    signoff_path = Path(ctx.run_dir) / "metric_reconciliation_signoff.csv"
    signoff_status = None
    if signoff_path.is_file():
        try:
            signoff_frame = pd.read_csv(signoff_path)
            if not signoff_frame.empty:
                signoff_status = str(signoff_frame.iloc[0].get("reconciliation_status") or "").upper()
        except (OSError, UnicodeError, pd.errors.ParserError):
            signoff_status = "UNREADABLE"
    if signoff_status != "PASS":
        fails.append({"check": "metric_reconciliation_signoff", "status": "FAIL"})
    totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    lines = ["# Reconciliation report", "",
             f"**Status:** {'ALL CHECKS PASS' if not fails else str(len(fails)) + ' CHECK(S) FAIL'} "
             f"({sum(1 for r in rows if r.get('status') == 'PASS')} pass, {sum(1 for r in rows if r.get('status') == 'INFO')} informational).", ""]
    if signoff_status != "PASS":
        lines.append(f"Metric reconciliation signoff status: {signoff_status or 'MISSING'}; QA cannot report PASS.")
    if totals.get("returns_netted") and totals.get("gross_sales_value") is not None:
        g, m, n = (float(totals.get(k) or 0) for k in ("gross_sales_value", "matched_returns_value", "net_revenue_value"))
        u, na = float(totals.get("unmatched_returns_value") or 0), float(totals.get("net_after_all_credits_value") or 0)
        lines += ["## Canonical revenue bridge", "", "| Line | Amount |", "| --- | ---: |",
                  f"| Gross Merchandise Sales | {money_text(g, cur)} |",
                  f"| less: Matched Merchandise Returns | {money_text(-m, cur)} |",
                  f"| less: Unmatched Merchandise Credits | {money_text(-u, cur)} |",
                  f"| **Net Merchandise Revenue** | **{money_text(na, cur)}** |",
                  f"| {totals.get('non_merchandise_label') or 'Shipping / Non-Merchandise Fees'} (separate) | {money_text(float(totals.get('shipping_fees_manual_adjustments') or 0), cur)} |", ""]
        top = totals.get("largest_reversals") or []
        if top:
            lines += ["Largest matched merchandise returns:", ""]
            lines += [f"- {t.get('sku')} on invoice {t.get('invoice') or 'n/a'}: {float(t.get('units') or 0):,.0f} units, {money_text(float(t.get('value') or 0), cur)} "
                      f"({'in full' if t.get('fully_reversed') else 'in part'})" for t in top[:5]]
            lines.append("")
    elif totals.get("returns_note"):
        lines += ["## Returns", "", f"{totals['returns_note']} Revenue is gross of returns.", ""]
    grain_caveats = _order_grain_caveats(ctx)
    if grain_caveats:
        lines += ["## Grain & Deduplication Caveats", "", *[f"- {c}" for c in grain_caveats], ""]
    lines += [f"_{unit_statement(cur)}_", "", "## Checks", "", "| Check | Expected | Actual | Difference | Status | Note |", "| --- | ---: | ---: | ---: | --- | --- |"]
    num = lambda v: "" if v is None or (isinstance(v, float) and v != v) else f"{float(v):,.2f}"  # noqa: E731
    esc = lambda t: str(t if t is not None else "").replace("|", "\\|").replace("\n", " ")  # noqa: E731
    for r in rows:
        lines.append(f"| {esc(r.get('check'))} | {num(r.get('expected'))} | {num(r.get('actual'))} | {num(r.get('difference'))} | {r.get('status')} | {esc(r.get('note'))} |")
    return "\n".join(lines) + "\n"
