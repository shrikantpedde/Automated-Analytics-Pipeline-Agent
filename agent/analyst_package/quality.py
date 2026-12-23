"""Data-quality scorecard, cleaning log and issues register.

These are the governance deliverables a senior analyst hands over with every dataset:
  * data_quality_scorecard.csv  - per-table scores on four DQ dimensions, before vs after cleaning
  * column_quality.csv          - per-column diagnostics
  * cleaning_log.csv            - every transformation, with rows affected (an audit trail)
  * data_issues_register.csv    - what is still wrong / risky, how severe, who should fix it

All inputs are structures the pipeline already produces (`quality`, `profiles`, validation
summaries); nothing is re-read from the source files.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd

from .engine import snake

# Documented weights. Completeness is exact; the others are rule-conformance measures (see README).
WEIGHTS = {"completeness": 0.35, "validity": 0.25, "uniqueness": 0.20, "consistency": 0.20}
ISSUE_REGISTER_COLUMNS: tuple[str, ...] = (
    "issue_id", "severity", "category", "table", "column", "description", "rows_affected",
    "pct_affected", "action_taken", "residual_risk", "recommended_follow_up", "owner", "status",
)
RAG_GREEN, RAG_AMBER = 95.0, 85.0
_NON_NEGATIVE = re.compile(r"(^|_)(price|amount|qty|quantity|age|weight|height|length|width|revenue|sales|cost|freight|count|units)(_|$)")


def rag(score: float) -> str:
    return "GREEN" if score >= RAG_GREEN else "AMBER" if score >= RAG_AMBER else "RED"


def _num(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _sign_error(item: dict[str, Any]) -> bool:
    return "sign error" in str(item.get("rule", ""))


def table_scorecard(
    quality: dict[str, Any],
    profiles: dict[str, Any],
    date_validation: dict[str, Any] | None = None,
    *,
    analysis_column_count: int | None = None,
    domain_dq_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """One row per table: DQ dimensions before and after cleaning plus the weighted score."""
    rows = []
    # Aggregate unresolved domain rules / chronological violations by table for validity scoring.
    chrono_by_table: dict[str, int] = {}
    for item in domain_dq_rows or []:
        if not isinstance(item, dict):
            continue
        rule_name = str(item.get("rule") or "")
        flagged = int(float(item.get("flagged_count") or 0))
        if flagged <= 0:
            continue
        if rule_name.startswith("lifecycle_order_") or "chronolog" in rule_name.casefold():
            src_tbl = str(item.get("source_table") or "")
            chrono_by_table[src_tbl] = chrono_by_table.get(src_tbl, 0) + flagged
    for name, q in quality.items():
        prof = profiles.get(name, {})
        n_cols = max(1, len(q.get("data_columns") or q.get("columns") or prof.get("columns") or []))
        raw, clean = int(q.get("raw_rows", 0) or 0), int(q.get("cleaned_rows", 0) or 0)
        cells_before, cells_after = max(1, raw * n_cols), max(1, clean * n_cols)

        nulls_before = sum(int(v) for v in (q.get("before_null_counts") or {}).values())
        nulls_after = sum(int(c.get("null_count", 0)) for c in prof.get("columns", [])) or \
            sum(int(v) for v in (q.get("after_null_counts") or {}).values())
        imputed = sum(int(c.get("missing_filled", 0) or 0) for c in q.get("imputation_checks", []))
        comp_before = 1 - nulls_before / cells_before
        comp_after = 1 - nulls_after / cells_after
        # nulls that were filled by imputation are not observed data, so the score excludes them
        comp_native = max(0.0, 1 - (nulls_after + imputed) / cells_after)

        dup_removed = int(q.get("duplicate_rows_removed", 0) or 0)
        dup_detected = max(dup_removed, int(q.get("exact_duplicate_rows_detected", dup_removed) or 0))
        uniq_before = 1 - min(raw, dup_detected) / raw if raw else 1.0

        checks = [c for c in (q.get("timestamp_checks", []) + q.get("numeric_cast_checks", [])) if c.get("attempted")]
        invalid = sum(int(c.get("invalid_values", 0) or 0) for c in checks)
        checked = sum(int(c.get("nonempty_values", 0) or 0) for c in checks)
        sign = [i for i in q.get("value_standardizations", []) if _sign_error(i)]
        invalid += sum(int(i.get("rows", 0) or 0) for i in sign)
        checked += raw * len(sign)
        # ---- raw business-rule defects the type-cast checks cannot see (measured on the RAW rows) ----
        # negative quantities, zero/negative prices, non-product rows, ... and rows with no entity key (e.g. customer id).
        # Netted sales (valid at the time, later reversed) are not defects, so they are excluded here.
        netted_rows = int((q.get("returns_netting") or {}).get("rows_removed") or 0)
        business_invalid = max(0, int(q.get("business_rule_quarantined", 0) or 0) - netted_rows)
        entity_names = [str(c.get("name")) for c in prof.get("columns", [])
                        if re.search(r"(^|_)(customer|client|account|member|patient|subscriber|user)_?(id|key|no|number)$", snake(str(c.get("name"))))]
        entity_col = entity_names[0] if entity_names else None
        miss_after = int(next((c.get("null_count", 0) for c in prof.get("columns", []) if c.get("name") == entity_col), 0) or 0) if entity_col else 0
        before_nulls = q.get("before_null_counts") or {}
        miss_before = int(next((v for k, v in before_nulls.items() if snake(str(k)) == snake(entity_col or "")), miss_after) or 0) if entity_col else 0
        # Attribute lifecycle chronological timestamp violations to orders/fact table (also exists pre-cleaning).
        chrono_n = int(chrono_by_table.get(name, 0) or 0)
        if chrono_n == 0 and any("order" in k.casefold() for k in chrono_by_table) and (
            "order" in name.casefold() and "item" not in name.casefold() and "payment" not in name.casefold() and "review" not in name.casefold()
        ):
            chrono_n = sum(v for k, v in chrono_by_table.items() if k.endswith("_order_analytics") or k == name)
        if "business_rule_quarantined" in q and raw:
            invalid += business_invalid
            checked += raw
        if entity_col and raw:
            invalid += miss_before
            checked += raw
        if chrono_n and raw:
            invalid += chrono_n
            checked += raw
        valid_before = max(0.0, 1 - invalid / checked) if checked else 1.0

        std = [i for i in q.get("value_standardizations", []) if not _sign_error(i)]
        std_cols = {i.get("column") for i in std}
        incons = sum(int(i.get("rows", 0) or 0) for i in std)
        cons_before = max(0.0, 1 - incons / (raw * len(std_cols))) if std_cols and raw else 1.0

        # ---- residual defects that cleaning could NOT remove (measured, not assumed) ----
        # validity: columns left as text because too few values parsed, future dates, and chronological violations
        left_invalid = sum(int(c.get("invalid_values", 0) or 0) for c in checks if not c.get("converted"))
        left_checked = sum(int(c.get("nonempty_values", 0) or 0) for c in checks if not c.get("converted"))
        future = {k.partition(".")[2]: int(v) for k, v in ((date_validation or {}).get("future_date_by_column") or {}).items() if k.partition(".")[0] == name}
        future_n = sum(future.values())
        denom = max(1, (clean * max(1, len(future) + (1 if chrono_n else 0))) + left_checked)
        biz_units = clean if ("business_rule_quarantined" in q and clean) else 0
        entity_units = clean if (entity_col and clean) else 0
        valid_after = (
            max(0.0, 1 - (left_invalid + future_n + miss_after + chrono_n) / (denom + biz_units + entity_units))
            if (left_invalid or future_n or miss_after or chrono_n)
            else 1.0
        )
        # uniqueness: evaluate both near-unique PK duplication AND any unremoved exact duplicates
        n_clean = max(1, int(prof.get("rows", clean) or clean))
        table_singular = snake(name).rstrip("s")
        col_names_snake = {snake(c["name"]) for c in prof.get("columns", [])}
        has_composite_seq = any(
            tok in cn for cn in col_names_snake
            for tok in ("payment_sequential", "order_item_id", "line_number", "line_id", "sequence", "_seq")
        )
        pk_candidates = [
            c for c in prof.get("columns", [])
            if n_clean > 100 and (
                snake(c["name"]) in {"id", f"{table_singular}_id", f"{table_singular}_key"}
                or bool(c.get("is_primary_key"))
            )
        ]
        if not pk_candidates and not has_composite_seq and len([
            c for c in prof.get("columns", [])
            if re.search(r"(^|_)(id|key|uuid|guid)$", snake(c["name"]))
        ]) == 1:
            pk_candidates = [
                c for c in prof.get("columns", [])
                if re.search(r"(^|_)(id|key|uuid|guid)$", snake(c["name"])) and n_clean > 100
            ]
        key_ratios = [
            int(c.get("distinct_count", 0) or 0) / max(1, n_clean - int(c.get("null_count", 0) or 0))
            for c in pk_candidates
        ]
        residual_dups = max(0, dup_detected - dup_removed)
        residual_uniq = max(0.0, 1 - min(clean, residual_dups) / max(1, clean)) if residual_dups and clean else 1.0
        uniq_after = min([*(r for r in key_ratios if 0.98 <= r < 1.0), residual_uniq])
        if dup_removed > 0:
            uniq_after = max(uniq_before, uniq_after)
        elif (residual_dups > 0 or raw == clean) and uniq_after < uniq_before:
            uniq_before = min(uniq_before, uniq_after) if dup_detected == 0 else uniq_before
            if residual_dups > 0:
                uniq_after = max(uniq_after, uniq_before)

        def score(c: float, v: float, u: float, k: float) -> float:
            return 100 * (WEIGHTS["completeness"] * c + WEIGHTS["validity"] * v + WEIGHTS["uniqueness"] * u + WEIGHTS["consistency"] * k)

        before = score(comp_before, valid_before, uniq_before, cons_before)
        after = score(max(comp_native, comp_before) if imputed == 0 and valid_after >= valid_before else comp_native, valid_after, uniq_after, 1.0)
        if valid_after >= valid_before and uniq_after >= uniq_before and after < before:
            after = before
        rows.append({
            "table": name, "rows_raw": raw, "rows_clean": clean,
            "source_rows_available": int(q.get("source_rows_available", raw) or raw),
            "profile_scope": str(q.get("profile_scope", "pipeline quality metadata")),
            # Canonical column count = business columns the user sees; internal lineage columns are not counted.
            "columns": len([c for c in prof.get("columns", []) if not str(c.get("name", "")).startswith(("__agent_", "_source_"))]) or n_cols,
            "analysis_column_count": int(analysis_column_count if analysis_column_count is not None else n_cols),
            "completeness_before": comp_before, "completeness_after": comp_after, "imputed_cells": imputed,
            "completeness_after_native": comp_native,
            "validity_before": valid_before, "validity_after": valid_after,
            "business_rule_defect_rows": business_invalid, "missing_entity_key_rows_before": miss_before,
            "missing_entity_key_rows_after": miss_after, "entity_key_column": entity_col or "",
            "exact_duplicates_detected": dup_detected, "duplicates_removed": dup_removed,
            "uniqueness_before": uniq_before, "uniqueness_after": uniq_after,
            "consistency_before": cons_before, "consistency_after": 1.0,
            "dq_score_before": before, "dq_score_after": after, "improvement_pts": after - before,
            "rag_before": rag(before), "rag_after": rag(after),
        })
    return pd.DataFrame(rows)


def _table_criticality_weight(row: pd.Series) -> float:
    """Compute bounded business-criticality weight so high-volume lookup tables don't mask core facts."""
    import math

    rows_raw = max(1.0, float(row.get("rows_raw", 1) or 1))
    scale_w = math.log1p(rows_raw)
    tname = str(row.get("table", "") or "").casefold()
    biz_defects = float(row.get("business_rule_defect_rows", 0) or 0)
    has_entity = bool(str(row.get("entity_key_column", "") or "").strip())
    if any(tok in tname for tok in ("geolocation", "zip_lookup", "postal", "translation", "lookup", "reference")):
        mult = 0.45
    elif (
        any(tok in tname for tok in ("order", "item", "payment", "fact", "sale", "invoice", "transaction", "review", "customer"))
        or biz_defects > 0
        or has_entity
    ):
        mult = 2.0
    else:
        mult = 1.15
    return max(0.25, scale_w * mult)


def overall_score(
    sc: pd.DataFrame,
    *,
    issues: pd.DataFrame | None = None,
    blocked_joins: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if sc.empty:
        return {"before": None, "after": None, "rag": "n/a"}
    weights = sc.apply(_table_criticality_weight, axis=1).astype(float)
    w_sum = float(weights.sum()) or 1.0
    before = float((sc["dq_score_before"].astype(float) * weights).sum() / w_sum)
    after = float((sc["dq_score_after"].astype(float) * weights).sum() / w_sum)

    high_total = 0
    high_open = 0
    med_open = 0
    chrono_violations = 0
    blocked_join_count = len([b for b in (blocked_joins or []) if isinstance(b, dict) and not b.get("join_allowed", True)])
    if issues is not None and not issues.empty:
        sev = issues["severity"].astype(str)
        st = issues["status"].astype(str).str.casefold() if "status" in issues.columns else pd.Series("", index=issues.index)
        cat = issues["category"].astype(str).str.casefold() if "category" in issues.columns else pd.Series("", index=issues.index)
        is_mitigated = st.str.startswith("mitigated") | st.str.startswith("removed") | st.isin({"none.", "none"})
        high_total = int((sev == "High").sum())
        high_open = int(((sev == "High") & (~is_mitigated)).sum())
        med_open = int(((sev == "Medium") & (~is_mitigated)).sum())
        chrono_violations = int(cat.str.contains("chronolog").sum())
        if blocked_join_count == 0:
            blocked_join_count = int((cat.str.contains("referential") & (sev == "High")).sum())

    # Penalize unresolved structural defects (blocked 1:N joins, chronological violations, open High/Med issues)
    # and enforce an honest AMBER/RED RAG cap whenever open High severity issues or blocked joins exist.
    dup_tables_unremoved = int(sc["uniqueness_after"].astype(float).lt(0.999).sum()) if "uniqueness_after" in sc.columns else 0
    miss_critical_tables = int(sc["missing_entity_key_rows_after"].astype(float).gt(0).sum()) if "missing_entity_key_rows_after" in sc.columns else 0
    penalty_after = min(
        32.0,
        high_open * 3.0 + med_open * 0.65 + blocked_join_count * 3.5 + chrono_violations * 1.5 + dup_tables_unremoved * 1.5 + miss_critical_tables * 1.5,
    )
    mitigated_penalty = min(15.0, max(0, high_total - high_open) * 2.5)
    after = max(0.0, after - penalty_after)
    before = max(0.0, min(after, before - penalty_after - mitigated_penalty) if (penalty_after or mitigated_penalty) else before)
    if (high_open > 0 or blocked_join_count > 0 or high_total > 0) and after >= 94.0:
        after = min(after, 89.5)
        before = min(before, after)

    return {
        "before": before,
        "after": after,
        "rag": rag(after),
        "rag_before": rag(before),
        "weighting": "business_criticality_and_severity",
        "high_severity_issues": high_total,
        "open_high_severity_issues": high_open,
        "blocked_joins_count": blocked_join_count,
    }


def column_quality(quality: dict[str, Any], profiles: dict[str, Any], today: datetime | None = None) -> pd.DataFrame:
    today = today or datetime.now()
    rows = []
    for tname, prof in profiles.items():
        q = quality.get(tname, {})
        imp = {c["column"]: c for c in q.get("imputation_checks", [])}
        std: dict[str, int] = {}
        for i in q.get("value_standardizations", []):
            std[i.get("column")] = std.get(i.get("column"), 0) + int(i.get("rows", 0) or 0)
        casts = {c["column"]: c for c in (q.get("timestamp_checks", []) + q.get("numeric_cast_checks", []))}
        n = max(1, int(prof.get("rows", 0) or 0))
        for c in prof.get("columns", []):
            name, typ = c["name"], str(c.get("type", ""))
            flags = []
            distinct = int(c.get("distinct_count", 0) or 0)
            nn = n - int(c.get("null_count", 0) or 0)
            # A column is only "constant" when it has a single value *after* cleaning.
            # A text column whose distinct count was measured on the pre-cleaning frame
            # (before imputation filled blanks) is not constant even if the stale
            # distinct_count reads as 1.
            is_text = str(typ).upper().startswith(("VARCHAR", "STRING", "TEXT"))
            if distinct <= 1 and nn and not (is_text and int(c.get("null_count", 0) or 0) > 0):
                flags.append("constant")
            if _num(c.get("null_percent")) >= 30:
                flags.append("high_missing")
            if typ.upper().startswith("VARCHAR") and nn and distinct / max(nn, 1) > 0.9 and nn > 100:
                flags.append("high_cardinality_text")
            mn = c.get("min")
            if _NON_NEGATIVE.search(snake(name)) and isinstance(mn, (int, float)) and mn < 0:
                flags.append("negative_values")
            if any(t in typ.upper() for t in ("DATE", "TIMESTAMP")) and c.get("max") is not None:
                try:
                    if pd.Timestamp(c["max"]) > pd.Timestamp(today):
                        flags.append("future_dates")
                except Exception:
                    pass
            cast = casts.get(name, {})
            rows.append({
                "table": tname, "column": name, "type": typ, "rows": n,
                "null_count": int(c.get("null_count", 0) or 0), "null_pct": _num(c.get("null_percent")) / 100,
                "null_before": int((q.get("before_null_counts") or {}).get(name, 0)),
                "distinct": distinct, "distinct_ratio": distinct / max(nn, 1),
                "min": c.get("min"), "max": c.get("max"), "mean": c.get("mean"), "median": c.get("median"),
                "imputed": int((imp.get(name) or {}).get("missing_filled", 0) or 0),
                "imputation": f"{imp[name]['strategy']}={imp[name]['value']}" if name in imp else "",
                "values_standardised": std.get(name, 0),
                "unparseable_values": int(cast.get("invalid_values", 0) or 0),
                "flags": ", ".join(flags),
            })
    return pd.DataFrame(rows)


def cleaning_log(quality: dict[str, Any], applied_relationships: list[dict[str, Any]] | None = None,
                 outlier_summary: dict[str, Any] | None = None, date_validation: dict[str, Any] | None = None) -> pd.DataFrame:
    """Step-by-step audit trail. Every row says what was done, to what, and how many rows/cells it touched."""
    out: list[dict[str, Any]] = []

    def add(stage: str, table: str, column: str, rule: str, detail: str, affected: int | str, before: int | None,
            after: int | None, evidence: str = "", row_loss: str = "No") -> None:
        pct = (float(affected) / before) if isinstance(affected, (int, float)) and before else None
        out.append({"step": len(out) + 1, "stage": stage, "table": table, "column": column, "rule": rule, "detail": detail,
                    "rows_or_cells_affected": affected, "rows_before": before, "rows_after": after,
                    "pct_of_table": pct, "removes_rows": row_loss, "evidence": evidence})

    for t, q in quality.items():
        raw, clean = int(q.get("raw_rows", 0) or 0), int(q.get("cleaned_rows", 0) or 0)
        # Skip processing when no rows exist - avoids ZeroDivisionError in retention calc
        if raw == 0:
            continue
        if q.get("provenance_unavailable"):
            add(
                "Analysis", t, "(all)", "Profile supplied analysis frame",
                "Upstream cleaning provenance was not supplied; this package profiles the analysis frame as received and makes no cleaning-operation claims.",
                "n/a", raw, clean, "analysis_summary.json",
            )
            continue
        add("Ingest", t, "(all)", "Load source", f"Loaded {raw:,} source rows into an isolated working copy; source files are never modified.", raw, raw, raw)
        add("Standardise", t, "(text columns)", "Trim whitespace; blank text -> NULL",
            "Leading/trailing spaces removed and empty strings converted to NULL so they count as missing, not as a value.", "all text cells", raw, raw)
        for i in q.get("value_standardizations", []):
            sign = _sign_error(i)
            add("Fix sign error" if sign else "Standardise category", t, i.get("column", ""), i.get("rule", ""),
                f"'{i.get('from')}' -> '{i.get('to')}'", int(i.get("rows", 0) or 0), raw, raw, "value_standardization_log.csv")
        for c in q.get("timestamp_checks", []):
            if c.get("attempted"):
                add("Type conversion", t, c["column"], "Parse text to TIMESTAMP",
                    f"{c.get('action', '')}; {int(c.get('invalid_values', 0)):,} of {int(c.get('nonempty_values', 0)):,} values unparseable -> NULL, listed in invalid_timestamp_flags.csv",
                    int(c.get("invalid_values", 0) or 0), raw, raw, "invalid_timestamp_flags.csv")
        for c in q.get("numeric_cast_checks", []):
            if c.get("attempted"):
                add("Type conversion", t, c["column"], "Parse numeric text (currency, separators) to DOUBLE",
                    f"{c.get('action', '')}; {int(c.get('invalid_values', 0)):,} unparseable -> NULL", int(c.get("invalid_values", 0) or 0), raw, raw)
        for c in q.get("nonfinite_numeric_checks", []):
            add("Type conversion", t, c["column"], "NaN/Infinity -> NULL", "Non-finite numbers cannot be summed or averaged.", int(c.get("count", 0)), raw, raw)
        e, s_, d = int(q.get("empty_rows_removed", 0) or 0), int(q.get("sparse_rows_removed", 0) or 0), int(q.get("duplicate_rows_removed", 0) or 0)
        conf_k = int(q.get("conflicting_key_rows", 0) or 0)
        add("Remove rows", t, "(row)", "Remove fully blank rows", "Rows with every field empty carry no information.", e, raw, raw - e, "", "Yes" if e else "No")
        add("Remove rows", t, "(row)", "Remove near-empty rows (<=25% of columns filled)",
            "Applied only when such rows are a small minority of a mostly-filled table, so naturally sparse tables are untouched.", s_, raw - e, raw - e - s_, "", "Yes" if s_ else "No")
        after_empty = max(0, raw - e)
        after_sparse = max(0, after_empty - s_)
        after_dedup = max(0, after_sparse - d)
        add("Remove rows", t, "(row)", "Remove exact duplicates (only with explicit-key / cross-sheet evidence)",
            "no line-item sequence key is available, so unkeyed same-source repeats are retained; only identical explicit-key rows or exact cross-sheet overlaps are removed (conflicting keys are quarantined).",
            d, after_sparse, after_dedup, "", "Yes" if d else "No")
        after_conflicts = max(0, after_dedup - conf_k)
        if conf_k:
            add("Quarantine", t, "(row)", "Quarantine conflicting duplicate primary keys",
                f"{conf_k:,} rows sharing duplicate explicit primary keys with different non-key values isolated for audit.",
                conf_k, after_dedup, after_conflicts, "duplicate_key_conflicts.csv", "Yes")
        removed_after_dedup = max(0, after_conflicts - clean)
        netting = q.get("returns_netting") if isinstance(q.get("returns_netting"), dict) else {}
        full_reversal_rows = int(netting.get("rows_removed", 0) or 0)
        # Counts in nested audit objects are evidence, while the cleaned table
        # row count is the final authority. Reconcile the stages to that final
        # row count if a provider/version reports overlapping rule counts.
        full_reversal_rows = min(full_reversal_rows, removed_after_dedup)
        quarantine_rows = max(0, removed_after_dedup - full_reversal_rows)
        after_quarantine = max(0, after_conflicts - quarantine_rows)
        add("Eligibility", t, "(row)", "Quarantine and non-product removal",
            "Rows excluded by detected eligibility, adjustment, service-line, or non-product rules.",
            quarantine_rows, after_conflicts, after_quarantine, "quarantined_rows.csv", "Yes" if quarantine_rows else "No")
        add("Returns", t, "(row)", "Remove fully reversed rows",
            "Fully reversed transactions removed after matched return/cancellation reconciliation.",
            full_reversal_rows, after_quarantine, clean, "returns_netting_audit.csv", "Yes" if full_reversal_rows else "No")
        for c in q.get("imputation_checks", []):
            add("Impute missing", t, c["column"], f"Fill NULL with {c['strategy']}",
                f"{c['strategy']} = {c['value']}" + (f" (skewness {c['skewness']:.2f})" if c.get("skewness") is not None else ""),
                int(c.get("missing_filled", 0) or 0), clean, clean, "Imputed values are model assumptions, not observations.")
        retention_pct = (clean / raw) if raw else 0.0
        add("Validate", t, "(all)", "Retention check", f"{clean:,} of {raw:,} rows retained ({retention_pct:.1%}).", raw - clean, raw, clean)
    for r in applied_relationships or []:
        add("Join", f"{r['fromTable']} -> {r['toTable']}", f"{r['fromColumn']} = {r['toColumn']}", "LEFT JOIN many-to-one (fan-out checked)",
            f"Foreign-key coverage {float(r.get('fkValueCoverage', 1)):.1%}; unmatched facts are kept with NULL dimension values.", "n/a", None, None, "master_join_query.sql")
    if outlier_summary:
        for c in outlier_summary.get("columns", []):
            if c.get("flagged_rows"):
                add("Flag only", c["table"], c["column"], f"{c.get('method') or 'IQR 1.5x'} outlier flag", "Flagged for review; values retained.", int(c["flagged_rows"]),
                    int(c.get("non_null_values", 0)), int(c.get("non_null_values", 0)), "outlier_flags.csv")
    if date_validation and date_validation.get("future_date_values"):
        for k, v in (date_validation.get("future_date_by_column") or {}).items():
            tb, _, col = k.partition(".")
            add("Flag only", tb, col, "Future date flag", "Date later than the run time; retained and flagged.", int(v), None, None, date_validation.get("future_file", ""))
    return pd.DataFrame(out)


def _sev_by_pct(pct: float, hi: float, mid: float) -> str:
    return "High" if pct >= hi else "Medium" if pct >= mid else "Low"


def issues_register(quality: dict[str, Any], profiles: dict[str, Any], *, min_retention: float = 0.8,
                    outlier_summary: dict[str, Any] | None = None, date_validation: dict[str, Any] | None = None,
                    schema_validation: dict[str, Any] | None = None, applied_relationships: list[dict[str, Any]] | None = None,
                    drift: list[dict[str, Any]] | None = None, business_warnings: list[str] | None = None,
                    colq: pd.DataFrame | None = None, blocked_joins: list[dict[str, Any]] | None = None,
                    domain_dq_rows: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    issues: list[dict[str, Any]] = []

    def add(sev: str, cat: str, table: str, col: str, desc: str, affected: Any, pct: float | None, action: str,
            residual: str, follow: str, owner: str, status: str) -> None:
        issues.append({"issue_id": f"DQ-{len(issues) + 1:03d}", "severity": sev, "category": cat, "table": table, "column": col,
                       "description": desc, "rows_affected": affected, "pct_affected": pct, "action_taken": action,
                       "residual_risk": residual, "recommended_follow_up": follow, "owner": owner, "status": status})

    for t, q in quality.items():
        raw = max(1, int(q.get("raw_rows", 0) or 0))
        ret = float(q.get("retention", 1.0) or 1.0)
        quarantined = int(q.get("business_rule_quarantined", 0) or 0)
        if quarantined:
            rules = q.get("business_rule_quarantine_rules", []) or []
            rule_summary = "; ".join(
                f"{item.get('rule')}: {int(item.get('rows', 0)):,} row(s)"
                for item in rules if int(item.get("rows", 0) or 0)
            )
            add("High", "Business rule", t, "(row)",
                f"{quarantined:,} row(s) violated deterministic business checks and were excluded from analysis. {rule_summary}",
                quarantined, quarantined / raw, "Preserved the source row number, reason, and row snapshot in quarantined_rows.csv.",
                "Metric totals exclude the quarantined records.", "Review the quarantined rows and resolve defects at source.",
                "Data owner", "Quarantined")
        if ret < min_retention and not q.get("retention_gate_exempt"):
            add("High", "Retention", t, "(table)", f"Only {ret:.1%} of rows survived cleaning (threshold {min_retention:.0%}).", raw - int(q.get("cleaned_rows", 0)), 1 - ret,
                "Rows removed per documented rules.", "Results may not represent the source population.", "Review removed rows in cleaning_log.csv with the data owner.", "Data owner", "Open")
        d = int(q.get("duplicate_rows_removed", 0) or 0)
        d_det = max(d, int(q.get("exact_duplicate_rows_detected", d) or 0))
        if d:
            add(_sev_by_pct(d / raw, 0.05, 0.01), "Uniqueness", t, "(row)", f"{d:,} duplicate/overlap rows removed ({d / raw:.2%}).", d, d / raw,
                "Exact lookup/explicit-key duplicates and cross-sheet overlaps removed; unkeyed within-source events retained.", "Repeated rows in source may inflate raw ingestion counts if uncleaned.",
                "Add deduplication / idempotent load controls at source.", "Data engineering", "Mitigated in cleaned copy; source fix open")
        elif d_det:
            add(_sev_by_pct(d_det / raw, 0.05, 0.01), "Uniqueness", t, "(row)", f"{d_det:,} exact full-row duplicates detected ({d_det / raw:.2%}) on unkeyed table; retained in cleaned copy.", d_det, d_det / raw,
                "Detected exact duplicate rows across all columns and retained them without guessing a key.", "Unkeyed exact duplicates may represent either repeated valid events or duplicate exports.",
                "Confirm primary key / event uniqueness semantics with data owner.", "Data engineering", "Open - needs review")
        conf_k = int(q.get("conflicting_key_rows", 0) or 0)
        if conf_k:
            add("High", "Primary key conflict", t, ", ".join(q.get("explicit_key_columns") or ["(key)"]),
                f"{conf_k:,} row(s) shared duplicate primary keys with conflicting non-key values across {int(q.get('conflicting_key_distinct_keys') or 0):,} key(s).",
                conf_k, conf_k / raw,
                "Quarantined conflicting rows to duplicate_key_conflicts.csv instead of dropping them silently.",
                "Conflicting source keys are excluded from primary metrics until resolved upstream.",
                "Resolve conflicting duplicate key records in source system and re-run.", "Data engineering", "Quarantined")
        if q.get("mixed_currency_detected"):
            cur_list = ", ".join(q.get("detected_currencies") or [])
            add("High", "Mixed currency", t, str(q.get("currency_column") or "(currency)"),
                f"Detected multiple unconverted currencies ({cur_list or 'multiple'}); cross-currency scalar aggregation blocked.",
                raw, 1.0,
                "Partitioned monetary metrics and reconciliations strictly by currency code.",
                "Unconverted currency sums are invalid; convert with verified FX rates before combining.",
                "Supply verified FX rates or keep reporting partitioned by currency.", "Finance / Data owner", "Partitioned (no FX rates)")
        s_ = int(q.get("sparse_rows_removed", 0) or 0)
        if s_:
            add(_sev_by_pct(s_ / raw, 0.05, 0.01), "Completeness", t, "(row)", f"{s_:,} near-empty rows (<=25% of fields filled).", s_, s_ / raw,
                "Removed to avoid fabricating observations through imputation.", "Low.", "Check the extract/export that produced partial rows.", "Data engineering", "Mitigated")
        e = int(q.get("empty_rows_removed", 0) or 0)
        if e:
            add("Low", "Completeness", t, "(row)", f"{e:,} fully blank rows.", e, e / raw, "Removed.", "None.", "Trim blank lines at export.", "Data engineering", "Mitigated")
        for c in q.get("timestamp_checks", []):
            if c.get("ambiguous_date_format"):
                add(
                    "High",
                    "AMBIGUOUS_DATE_FORMAT",
                    t,
                    str(c.get("column") or ""),
                    f"AMBIGUOUS_DATE_FORMAT: {t}.{c.get('column')} contains no day > 12 to disambiguate DD/MM vs MM/DD; refusing silent US MM/DD assumption (supply business_definitions.ambiguous_date_order = 'DMY' or 'MDY').",
                    int(c.get("nonempty_values") or raw),
                    1.0,
                    "Flagged AMBIGUOUS_DATE_FORMAT; provisional DMY parsing noted with caveat until user confirms.",
                    "Half the year's dates (day <= 12) can invert months and days if DMY vs MM/DD is wrong.",
                    "Specify 'DMY' or 'MDY' in business_definitions.json.",
                    "Data owner",
                    "Open - confirmation required",
                )
        smeta = q.get("source_metadata") if isinstance(q.get("source_metadata"), dict) else {}
        if int(smeta.get("uncached_formula_cells") or 0) > 0:
            uc_cnt = int(smeta["uncached_formula_cells"])
            uc_cols = smeta.get("uncached_formula_columns") or {}
            add(
                "High",
                "UNCACHED_EXCEL_FORMULAS",
                t,
                ", ".join(list(uc_cols)[:5]) or "(formula)",
                f"UNCACHED_EXCEL_FORMULAS: {uc_cnt:,} Excel formula cell(s) have no cached result (data_only=True returned None) and were NOT silently treated as 0.",
                uc_cnt,
                min(1.0, uc_cnt / raw),
                "Left uncached formula results blank/NULL and raised fail-closed warning instead of coercing to zero.",
                "Sums/metrics over uncached formula cells will be incomplete or unavailable until workbook recalculation.",
                "Open and save the workbook in Microsoft Excel (or LibreOffice Calc) to persist cached formula values.",
                "Source workbook author",
                "Open - action required",
            )
        sub_cnt = int(smeta.get("subtotal_rows_excluded") or 0)
        if sub_cnt > 0:
            samples = ", ".join((smeta.get("subtotal_samples") or [])[:5])
            add(
                "Medium",
                "Excel subtotal exclusion",
                t,
                "(row)",
                f"Excluded {sub_cnt:,} inline Excel Subtotal/Grand Total row(s) ({samples or 'summary rows'}) to prevent double-counting.",
                sub_cnt,
                min(1.0, sub_cnt / raw),
                "Filtered inline subtotal/grand-total summary rows during Excel ingestion.",
                "Low once excluded cleanly from detail rows.",
                "Export flat detail tables without inline summary rows when automating feeds.",
                "Data engineering",
                "Mitigated in cleaned copy",
            )
        scd2_info = q.get("scd2") if isinstance(q.get("scd2"), dict) else {}
        if scd2_info.get("detected") and scd2_info.get("applied") and int(scd2_info.get("superseded_rows") or 0) > 0:
            sup_cnt = int(scd2_info["superseded_rows"])
            add(
                "Medium",
                "SCD Type 2 history filter",
                t,
                str(scd2_info.get("current_col") or scd2_info.get("end_col") or "(effective_range)"),
                str(scd2_info.get("description") or f"Filtered {sup_cnt:,} historical SCD2 version(s) to retain current snapshot only."),
                sup_cnt,
                min(1.0, sup_cnt / raw),
                "Retained active/current (or as-of) snapshot records only in canonical metrics to prevent historical double-counting.",
                "Historical versions are preserved in quarantined_rows.csv for auditability.",
                "Confirm snapshot as-of date or active filter if point-in-time historical replay is needed.",
                "Analytics / Data owner",
                "Mitigated",
            )
        cryptic_cols = list(q.get("cryptic_unmapped_columns") or [])
        if cryptic_cols:
            add(
                "High",
                "UNMAPPED_CRYPTIC_SCHEMA",
                t,
                ", ".join(cryptic_cols[:6]),
                f"UNMAPPED_CRYPTIC_SCHEMA: cryptic column(s) ({', '.join(cryptic_cols[:6])}) lack business definitions; labeled honestly as unclassified_numeric / Requires Data Dictionary without guessing domain or currency labels.",
                raw,
                1.0,
                "Ran generic profiling/DQ/IQR anomalies cleanly while withholding domain & currency assumptions.",
                "Stakeholders cannot verify units, currency, or business semantics until mapped.",
                "Upload a Data Dictionary or column_mappings in business_definitions.json.",
                "Business / ERP owner",
                "Open - Data Dictionary required",
            )
        for c in q.get("timestamp_checks", []) + q.get("numeric_cast_checks", []):
            inv, ne = int(c.get("invalid_values", 0) or 0), max(1, int(c.get("nonempty_values", 0) or 0))
            if c.get("attempted") and inv:
                kind = "date" if "TIMESTAMP" in str(c.get("action", "")) else "numeric"
                add(_sev_by_pct(inv / ne, 0.05, 0.01), "Validity", t, c["column"], f"{inv:,} {kind} values could not be parsed ({inv / ne:.1%}).", inv, inv / ne,
                    "Set to NULL and listed for review.", "Time- or value-based analysis excludes these rows.", "Validate formats at data entry; map the listed values.", "Source system owner", "Mitigated in cleaned copy; source fix open")
        for c in q.get("imputation_checks", []):
            m = int(c.get("missing_filled", 0) or 0)
            if m:
                pct = m / max(1, int(q.get("cleaned_rows", 1)))
                add(_sev_by_pct(pct, 0.2, 0.05), "Completeness", t, c["column"], f"{m:,} missing values ({pct:.1%}) filled with {c['strategy']} {c['value']}.", m, pct,
                    "Imputed in the cleaned copy.", "Imputation shrinks variance and biases segment comparisons toward the fill value." if pct >= 0.05 else "Minor.",
                    "Treat results on this column as estimates; capture the real value upstream.", "Data owner", "Mitigated (estimated)")
        std = [i for i in q.get("value_standardizations", []) if not _sign_error(i)]
        if std:
            rows = sum(int(i.get("rows", 0) or 0) for i in std)
            add(_sev_by_pct(rows / raw, 0.10, 0.02), "Consistency", t, ", ".join(sorted({str(i.get('column')) for i in std}))[:80],
                f"{len(std)} inconsistent spellings/cases/abbreviations merged across {rows:,} values.", rows, rows / raw, "Standardised to the dominant form.",
                "A merge is a judgement; review the mapping.", "Use a controlled vocabulary / lookup at entry.", "Data governance", "Mitigated; review mapping")
        sg = [i for i in q.get("value_standardizations", []) if _sign_error(i)]
        for i in sg:
            add("Medium", "Validity", t, i.get("column", ""), f"{int(i.get('rows', 0)):,} negative values in a quantity that cannot be negative.", int(i.get("rows", 0)), int(i.get("rows", 0)) / raw,
                "Sign flipped to absolute value (rare-typo rule).", "If the negatives were real (returns), totals are now overstated.", "Confirm whether negatives are returns/credits.", "Source system owner", "Mitigated (assumption)")

    if colq is not None and not colq.empty:
        for r in colq.itertuples():
            fl = r.flags or ""
            if "high_missing" in fl:
                add(_sev_by_pct(r.null_pct, 0.5, 0.3), "Completeness", r.table, r.column, f"{r.table}.{r.column}: {r.null_pct:.1%} of values ({int(r.null_count):,} rows) remain missing after cleaning.", int(r.null_count), r.null_pct,
                    "Left as NULL (or imputed - see column_quality.csv).", "Analyses using this column cover only part of the data.", "Improve capture or drop from analyses.", "Data owner", "Open")
            if "constant" in fl:
                add("Low", "Relevance", r.table, r.column, "Column has a single value; it carries no analytical information.", int(r.rows), 1.0, "None.", "None.", "Drop from the model.", "Analytics", "Open")
            if "future_dates" in fl:
                add("Medium", "Validity", r.table, r.column, f"Dates extend beyond the run date (max {r.max}).", None, None, "Flagged in future_date_flags.csv; not removed.",
                    "Forecast/scheduled dates mixed with actuals would distort time series.", "Confirm whether these are scheduled/planned values.", "Source system owner", "Open")
            if "negative_values" in fl:
                add("Low", "Validity", r.table, r.column, f"Negative values present (min {r.min}).", None, None, "Retained.", "May be refunds/credits or errors.", "Confirm business meaning.", "Business owner", "Open")
    if date_validation:
        for k, v in (date_validation.get("future_date_by_column") or {}).items():
            tb, _, col = k.partition(".")
            add("Medium", "Validity", tb, col, f"{int(v):,} future-dated values.", int(v), None, "Flagged; rows retained.", "Distorts recency and time series.", "Confirm they are planned dates.", "Source system owner", "Open")
    for c in (outlier_summary or {}).get("columns", []):
        if c.get("flagged_rows") and float(c.get("flagged_percent", 0)) >= 1.0:
            add("Medium" if float(c["flagged_percent"]) >= 5 else "Low", "Outliers", c["table"], c["column"],
                f"{int(c['flagged_rows']):,} values ({float(c['flagged_percent']):.2f}%) outside the 1.5xIQR fences.", int(c["flagged_rows"]), float(c["flagged_percent"]) / 100,
                "Flagged in outlier_flags.csv; retained.", "A few extreme rows can dominate totals and averages.", "Verify against source; keep if genuine.", "Domain expert", "Open - needs review")
    for r in applied_relationships or []:
        cov = float(r.get("fkValueCoverage", 1.0))
        if cov < 1.0:
            add("High" if cov < 0.9 else "Medium", "Referential integrity", r["fromTable"], r["fromColumn"],
                f"Only {cov:.1%} of {r['fromColumn']} values exist in {r['toTable']}.{r['toColumn']}.", None, 1 - cov,
                "LEFT JOIN keeps unmatched rows with NULL dimension attributes.", "Breakdowns by the joined dimension omit the unmatched share.", "Fix missing dimension rows or orphan keys.", "Data engineering", "Open")
    for b in blocked_joins or []:
        if isinstance(b, dict) and not b.get("join_allowed", True):
            ft = str(b.get("fact_table") or "")
            fc = str(b.get("fact_column") or "")
            dt = str(b.get("dimension_table") or "")
            dc = str(b.get("dimension_column") or "")
            reason = str(b.get("block_reason") or "Cardinality / fan-out risk blocked direct 1:N join.")
            add("High", "Referential integrity", f"{ft} -> {dt}", f"{fc}/{dc}",
                f"Blocked 1:N join on `{ft}.{fc} -> {dt}.{dc}`: {reason}",
                None, None, "Direct detail join blocked to prevent row fan-out; table retained separately or pre-aggregated.",
                "Ad-hoc cross-table joins without pre-aggregation would multiply revenue/order counts.",
                "Pre-aggregate the many-side table to fact grain before joining.", "Data engineering", "Blocked")
    for item in domain_dq_rows or []:
        if not isinstance(item, dict):
            continue
        rule = str(item.get("rule") or "")
        if rule in {"blank_rows_removed", "exact_duplicate_rows_removed", "iqr_outlier_values_flagged"}:
            continue
        flagged = int(float(item.get("flagged_count") or 0))
        checked_n = max(1, int(float(item.get("rows_checked") or 0)))
        if flagged <= 0:
            continue
        pct_f = flagged / checked_n
        src_t = str(item.get("source_table") or "(domain)")
        src_c = str(item.get("source_column") or "")
        act = str(item.get("action") or "Flagged and retained for review.")
        if rule.startswith("lifecycle_order_") or "chronolog" in rule.casefold():
            sev = "High" if pct_f >= 0.005 else "Medium"
            cat = "Timestamp chronology"
            desc = f"{flagged:,} records ({pct_f:.2%}) violate chronological order `{rule}` in `{src_c}`."
        else:
            sev = "High" if pct_f >= 0.05 else "Medium"
            cat = "Domain rule"
            desc = f"{flagged:,} records ({pct_f:.2%}) triggered `{rule}` on `{src_c}`."
        add(sev, cat, src_t, src_c, desc, flagged, pct_f, act,
            "Chronological or domain anomalies can distort transit metrics or source reconciliation if left unfixed.",
            "Audit source records in domain_data_quality_log.csv and invalid_timestamp_flags.csv.", "Source system owner", "Open - needs review")
    for w in drift or []:
        add("Medium", "Schema drift", "(multiple)", str(w.get("normalized_column", "")), f"Same-named column has differing types across tables: {w.get('types')}.", None, None,
            "None.", "Joins/unions may silently coerce values.", "Align types in the source schemas.", "Data engineering", "Open")
    for err in (schema_validation or {}).get("errors", [])[:10]:
        add("Medium", "Schema", "(multiple)", "", str(err)[:240], None, None, "None.", "Contract violation.", "Review against the profile contract.", "Data engineering", "Open")
    for w in business_warnings or []:
        add("Medium", "Business logic", "(analysis)", "", str(w)[:240], None, None, "Reported in the analysis.", "Derived metrics may be misleading.", "Check timestamp/timezone handling and metric definitions.", "Analytics", "Open")

    df = pd.DataFrame(issues, columns=ISSUE_REGISTER_COLUMNS)
    if not df.empty:
        order = {"High": 0, "Medium": 1, "Low": 2}
        df = df.sort_values(by=["severity", "category"], key=lambda s: s.map(order) if s.name == "severity" else s, kind="stable").reset_index(drop=True)
        df["issue_id"] = [f"DQ-{i:03d}" for i in range(1, len(df) + 1)]
    return df


def audit_issues(audit: dict[str, Any], table: str = "(analysis)") -> pd.DataFrame:
    """Represent metric-scoped hard blocks and soft caveats as governance issues."""
    rows: list[dict[str, Any]] = []
    metric = str(audit.get("metric_name") or "")
    for finding in audit.get("hard_blocks", []) or []:
        details = finding.get("details") or {}
        rows.append({
            "issue_id": "", "severity": "High", "category": "Metric verification", "table": table,
            "column": metric, "description": finding.get("message", "Verified metric is blocked."),
            "rows_affected": details.get("rows"), "pct_affected": details.get("rate"),
            "action_taken": "Suppressed only analyses that depend on this blocked metric.",
            "residual_risk": "Metric-dependent results are unavailable until the block is resolved.",
            "recommended_follow_up": "Review metric_verification.json and resolve the listed verification finding.",
            "owner": "Analytics", "status": "Blocked",
        })
    for finding in audit.get("soft_caveats", []) or []:
        details = finding.get("details") or {}
        rows.append({
            "issue_id": "", "severity": "Medium", "category": "Metric caveat", "table": table,
            "column": metric, "description": finding.get("message", "Metric has an audit caveat."),
            "rows_affected": details.get("rows"), "pct_affected": details.get("rate"),
            "action_taken": "Metric retained for eligible rows; limitation is surfaced with the result.",
            "residual_risk": "Interpret the result with the documented coverage and assumptions.",
            "recommended_follow_up": "Review the source records and metric assumptions.",
            "owner": "Analytics", "status": "Reported as caveat",
        })
    return pd.DataFrame(rows, columns=[
        "issue_id", "severity", "category", "table", "column", "description", "rows_affected", "pct_affected",
        "action_taken", "residual_risk", "recommended_follow_up", "owner", "status",
    ])
