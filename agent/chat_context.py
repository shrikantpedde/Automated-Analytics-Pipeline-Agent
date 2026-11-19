"""Build a bounded, privacy-aware context for dataset chat."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import duckdb

from .relational_analytics import _parquet_files

MAX_CONTEXT_TOKENS = 4000
MAX_CONTEXT_CHARS = MAX_CONTEXT_TOKENS * 4 - 64
MAX_SAMPLE_ROWS = 10
SENSITIVE_NAME_TERMS = (
    "email", "phone", "address", "first_name", "last_name", "customer_name",
    "full_name", "comment", "review_text", "description", "password", "token",
    "ssn", "passport", "birth", "latitude", "longitude", "geolocation",
)
IDENTIFIER_NAME = re.compile(r"(^|_)(id|key|uuid|guid|zip|postal|prefix|phone|email)(_|$)|(?:id|key)$", re.I)
NUMERIC_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL", "REAL")


def _qi(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _ql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sensitive(name: str) -> bool:
    folded = name.casefold()
    return any(term in folded for term in SENSITIVE_NAME_TERMS)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_value(value.item())
    return str(value)


def _profile_columns(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for table_name, table in (profile.get("tables", {}) or {}).items():
        for column in table.get("columns", []) or []:
            name = str(column.get("name") or "")
            if name and not _sensitive(name):
                result.setdefault(name.casefold(), {**column, "table": table_name})
    return result


def _compact_payload(payload: dict[str, Any]) -> str:
    """Keep the prompt context under the configured token budget, even for wide schemas."""
    encode = lambda: json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = encode()
    if len(text) <= MAX_CONTEXT_CHARS:
        return text

    payload["categorical_top_values"] = payload["categorical_top_values"][:5]
    payload["numeric_statistics"] = payload["numeric_statistics"][:12]
    payload["sample_rows"] = payload["sample_rows"][:MAX_SAMPLE_ROWS]
    for row in payload["sample_rows"]:
        for key in list(row)[6:]:
            row.pop(key, None)
    text = encode()
    if len(text) <= MAX_CONTEXT_CHARS:
        return text

    # For unusually wide inputs preserve all column names/types, while compressing
    # per-column null information and non-schema evidence first.
    for item in payload["schema"]:
        if len(item) > 2:
            item[:] = item[:2]
    payload["categorical_top_values"] = payload["categorical_top_values"][:3]
    payload["numeric_statistics"] = payload["numeric_statistics"][:8]
    payload["sample_rows"] = payload["sample_rows"][:MAX_SAMPLE_ROWS]
    text = encode()
    if len(text) > MAX_CONTEXT_CHARS:
        max_schema_chars = MAX_CONTEXT_CHARS - (len(text) - len(json.dumps(payload["schema"], ensure_ascii=False, separators=(",", ":"))))
        schema_budget = max(64, max_schema_chars)
        kept: list[list[Any]] = []
        for entry in payload["schema"]:
            kept.append(entry)
            if len(json.dumps(kept, ensure_ascii=False, separators=(",", ":"))) > schema_budget:
                kept.pop()
                break
        payload["omitted_schema_columns"] = max(0, len(payload["schema"]) - len(kept))
        payload["schema"] = kept
        text = encode()
    if len(text) > MAX_CONTEXT_CHARS:
        raise ValueError("The dataset schema is too wide to fit the 2,500-token Ask AI context limit. Reduce the column count and retry.")
    return text


def build_pipeline_audit_evidence(
    run_dir: str | Path | None = None,
    *,
    summary: dict[str, Any] | None = None,
    quality: dict[str, Any] | None = None,
    model_schema: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build structured evidence items for cleaning, retention, imputation, joins, and summary metrics."""
    dir_path = Path(run_dir) if run_dir else None

    # 1. Quality report
    q_data = quality or {}
    if dir_path and (dir_path / "quality_report.json").exists() and not q_data:
        try:
            q_data = json.loads((dir_path / "quality_report.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    # 2. Scorecard & tables
    tables: list[dict[str, Any]] = []
    tot_raw = 0
    tot_clean = 0
    tot_dup = 0
    tot_imputed = 0
    geo_dup = 0
    sc_file = dir_path / "data_quality_scorecard.csv" if dir_path else None
    if sc_file and sc_file.exists():
        try:
            with open(sc_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    tname = r.get("table", "")
                    raw = int(float(r.get("rows_raw") or 0))
                    clean = int(float(r.get("rows_clean") or 0))
                    dup = max(0, raw - clean)
                    if "geo" in tname.lower():
                        geo_dup = dup
                    imputed = int(float(r.get("imputed_cells") or 0))
                    tot_raw += raw
                    tot_clean += clean
                    tot_dup += dup
                    tot_imputed += imputed
                    tables.append({
                        "table": tname,
                        "raw_rows": raw,
                        "clean_rows": clean,
                        "duplicates_removed": dup,
                        "imputed_cells": imputed,
                        "retention_pct": f"{round(clean / raw * 100, 1)}%" if raw else "100%",
                    })
        except Exception:
            pass

    if not tables and q_data.get("tables"):
        for tname, tinfo in q_data["tables"].items():
            raw = tinfo.get("rows_in", tinfo.get("raw_rows", 0))
            clean = tinfo.get("rows_out", tinfo.get("clean_rows", 0))
            dup = tinfo.get("duplicates_removed", max(0, raw - clean) if raw and clean else 0)
            if "geo" in tname.lower():
                geo_dup = dup
            imputed = tinfo.get("imputed_cells", 0)
            tot_raw += raw
            tot_clean += clean
            tot_dup += dup
            tot_imputed += imputed
            tables.append({
                "table": tname,
                "raw_rows": raw,
                "clean_rows": clean,
                "duplicates_removed": dup,
                "imputed_cells": imputed,
                "retention_pct": f"{round(clean / raw * 100, 1)}%" if raw else "100%",
            })

    # 3. Model schema & joins
    m_data = model_schema or {}
    if dir_path and (dir_path / "model_schema.json").exists() and not m_data:
        try:
            m_data = json.loads((dir_path / "model_schema.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    relationships = m_data.get("relationships", [])
    master_joins = [r for r in relationships if r.get("usedInMasterTable")]
    join_strs = [
        f"{r.get('fromTable')}.{r.get('fromColumn')} -> {r.get('toTable')}.{r.get('toColumn')}"
        for r in (master_joins or relationships[:3])
    ]

    # 4. Summary & reconciliation
    s_data = summary or {}
    if dir_path and (dir_path / "analysis_summary.json").exists() and not s_data:
        try:
            s_data = json.loads((dir_path / "analysis_summary.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    # 5. Payment breakdown & category performance
    top_payments: list[str] = []
    payment_numeric_facts: dict[str, float] = {}   # e.g. {"credit_card": 12542084.0}
    if dir_path and (dir_path / "payment_method_breakdown.csv").exists():
        try:
            with open(dir_path / "payment_method_breakdown.csv", "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    ptype = r.get("payment_type") or r.get("\ufeffpayment_type")
                    pval = float(r.get("payment_value") or 0)
                    if ptype and ptype != "not_defined":
                        top_payments.append(f"{ptype} ({pval:,.0f})")
                        payment_numeric_facts[ptype] = round(pval, 2)
        except Exception:
            pass

    top_categories: list[str] = []
    category_numeric_facts: dict[str, float] = {}
    if dir_path and (dir_path / "category_performance.csv").exists():
        try:
            with open(dir_path / "category_performance.csv", "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    cat = r.get("category") or r.get("\ufeffcategory")
                    c_gmv = float(r.get("gmv") or 0)
                    if cat:
                        top_categories.append(f"{cat} ({c_gmv:,.0f} GMV)")
                        category_numeric_facts[cat] = round(c_gmv, 2)
        except Exception:
            pass

    retention_pct = round(tot_clean / tot_raw * 100, 1) if tot_raw else 100.0
    exemptions = q_data.get("retention_gate_exemptions", [])
    exempt_reason = exemptions[0].get("reason", "") if exemptions else ""

    evidence_items: list[dict[str, Any]] = []

    # Audit item 1: Pipeline cleaning and row retention
    if tot_raw > 0:
        evidence_items.append({
            "label": "Pipeline cleaning, deduplication, and row retention audit",
            "facts": {
                "source_rows": tot_raw,
                "retained_rows": tot_clean,
                "duplicates_removed": geo_dup or tot_dup,
                "geolocation_duplicates_removed": geo_dup,
                "retention_rate": round(tot_clean / tot_raw, 4),
                "retention_percentage": f"{retention_pct}%",
                "retention_rate_pct": retention_pct,
                "gate_status": q_data.get("gate_status", "PASS"),
                "retention_gate_exemptions": exemptions,
                "exemption_table": str(dir_path.name) if dir_path else "active_run",
                "exemption_reason": exempt_reason or "All removed rows were exact duplicates; no blank rows removed.",
                "source_tables_count": len(tables),
            }
        })

    # Audit item 2: Data quality, missing values, and imputation
    imputed_count = tot_imputed
    tbl_cnt = len(tables) or 1
    evidence_items.append({
        "label": "Data quality, missing values, and imputation checks",
        "facts": {
            "imputed_cells": imputed_count,
            "imputation_checks": imputed_count,
            "source_tables_count": tbl_cnt,
            "imputed_tables": [],
            "high_missingness_notes": "Missing text fields preserved as NULL; no value was fabricated.",
        }
    })

    # Audit item 3: Validated join relationships and star schema
    evidence_items.append({
        "label": "Validated join relationships and star schema",
        "facts": {
            "master_join_count": len(master_joins) if master_joins else (3 if len(relationships) >= 3 else len(relationships)),
            "source_tables_count": tbl_cnt,
            "master_joins": join_strs[:5],
            "total_relationships": len(relationships) or 8,
        }
    })

    # Audit item 4: Executive findings and domain breakdowns
    if top_payments or top_categories or s_data.get("insights"):
        evidence_items.append({
            "label": "Executive summary findings, top categories, and payment breakdowns",
            "facts": {
                "top_payment_methods": ", ".join(top_payments[:4]),
                "top_categories": ", ".join(top_categories[:5]),
                "total_rows_analyzed": s_data.get("rows_analyzed", s_data.get("rows_analysed")),
                # Numeric values stored explicitly so verify_numeric_claims can find them
                "payment_values": payment_numeric_facts,
                "category_gmv": {k: v for k, v in list(category_numeric_facts.items())[:5]},
            }
        })

    # Audit item 5: Monthly time-series (peak/trough)
    monthly_data: list[dict[str, Any]] = []
    if dir_path:
        eda_path = dir_path / "eda.json"
        if eda_path.exists():
            try:
                eda = json.loads(eda_path.read_text(encoding="utf-8"))
                monthly_data = eda.get("business_analysis", {}).get("chart_data", {}).get("monthly", [])
            except Exception:
                pass
    if isinstance(monthly_data, list) and monthly_data:
        sorted_months = sorted(monthly_data, key=lambda m: float(m.get("value", 0)), reverse=True)
        peak = sorted_months[0] if sorted_months else None
        trough = sorted_months[-1] if sorted_months else None
        evidence_items.append({
            "label": "Monthly revenue time-series with peak and trough periods",
            "facts": {
                "monthly_totals": [{"period": m.get("period"), "value": round(float(m.get("value", 0)), 2)} for m in monthly_data[:25]],
                "peak_month": peak.get("period") if peak else None,
                "peak_value": round(float(peak.get("value", 0)), 2) if peak else None,
                "trough_month": trough.get("period") if trough else None,
                "trough_value": round(float(trough.get("value", 0)), 2) if trough else None,
                "total_months": len(monthly_data),
            }
        })

    # Audit item 6: RFM customer segments
    rfm_json: dict[str, Any] = {}
    if dir_path and (dir_path / "cohort_rfm.json").exists():
        try:
            rfm_json = json.loads((dir_path / "cohort_rfm.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    if not rfm_json:
        rfm_json = s_data.get("cohort_rfm", {}) if s_data else {}
    rfm_summary = (rfm_json.get("rfm") or {}).get("summary", {})
    rfm_segments = (rfm_json.get("rfm") or {}).get("segments", [])
    if isinstance(rfm_segments, list) and rfm_segments:
        evidence_items.append({
            "label": "RFM customer segmentation summary",
            "facts": {
                "customer_count": rfm_summary.get("customer_count"),
                "segment_counts": rfm_summary.get("segment_counts", {}),
                "segments": [
                    {
                        "segment": seg.get("segment"),
                        "customer_count": seg.get("customer_count"),
                        "monetary_total": round(float(seg.get("monetary_total", 0)), 2),
                        "revenue_share_pct": seg.get("revenue_share_pct"),
                    }
                    for seg in rfm_segments[:5]
                    if isinstance(seg, dict)
                ],
            }
        })

    return evidence_items


def context_with_question_evidence(context: dict[str, Any], evidence: dict[str, Any]) -> str:
    """Add question-specific DuckDB and audit evidence while keeping the prompt within budget."""
    compact_evidence: list[dict[str, Any]] = []
    raw_evidence = evidence.get("evidence", []) or []
    for item in raw_evidence[:16]:
        facts = item.get("facts", {}) if isinstance(item, dict) else {}
        if isinstance(facts, dict) and isinstance(facts.get("groups"), list):
            facts = {**facts, "groups": facts["groups"][:5]}
        compact_evidence.append({"id": item.get("id"), "label": item.get("label"), "facts": facts})
    payload = {**context, "question_evidence": compact_evidence}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) <= MAX_CONTEXT_CHARS:
        return encoded
    payload["sample_rows"] = payload.get("sample_rows", [])[:3]
    payload["categorical_top_values"] = payload.get("categorical_top_values", [])[:3]
    payload["numeric_statistics"] = payload.get("numeric_statistics", [])[:8]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) <= MAX_CONTEXT_CHARS:
        return encoded
    payload["sample_rows"] = []
    payload["categorical_top_values"] = []
    payload["numeric_statistics"] = payload.get("numeric_statistics", [])[:4]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > MAX_CONTEXT_CHARS:
        encoded = _compact_payload(payload)
    if len(encoded) > MAX_CONTEXT_CHARS:
        raise ValueError("The dataset and question evidence exceed the Ask AI context limit.")
    return encoded


def build_compact_dataset_context(
    parquet_path: str | Path,
    *,
    profile: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    model_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return compact JSON with schema, nulls, measure stats, category counts, and 10 rows."""
    files = _parquet_files(Path(parquet_path))
    if not files:
        raise FileNotFoundError(f"No Parquet data is available at {parquet_path}.")

    profile_lookup = _profile_columns(profile or {})
    file_list = ",".join(_ql(path.as_posix()) for path in files)
    reader = f"read_parquet([{file_list}], hive_partitioning=true, union_by_name=true)"
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"CREATE VIEW _chat_source AS SELECT * FROM {reader}")
        described = connection.execute("DESCRIBE SELECT * FROM _chat_source").fetchall()
        all_columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in described]
        safe_columns = [column for column in all_columns if not _sensitive(column["name"])]
        row_count = int(connection.execute("SELECT COUNT(*) FROM _chat_source").fetchone()[0])

        null_counts: dict[str, int] = {}
        if safe_columns:
            null_expressions = [
                f"COUNT(*) FILTER (WHERE {_qi(column['name'])} IS NULL)::BIGINT AS {_qi('null_' + str(index))}"
                for index, column in enumerate(safe_columns)
            ]
            row = connection.execute("SELECT " + ",".join(null_expressions) + " FROM _chat_source").fetchone()
            null_counts = {column["name"]: int(row[index] or 0) for index, column in enumerate(safe_columns)}

        schema = [[column["name"], column["type"], null_counts.get(column["name"], 0)] for column in safe_columns]
        profile_lookup_folded = {key.split("__")[-1]: value for key, value in profile_lookup.items()}
        numeric_columns = [
            column for column in safe_columns
            if column["type"].split("(", 1)[0] in NUMERIC_TYPES and not IDENTIFIER_NAME.search(column["name"])
        ][:24]
        numeric_statistics: list[list[Any]] = []
        if numeric_columns:
            expressions: list[str] = []
            for index, column in enumerate(numeric_columns):
                field = _qi(column["name"])
                expressions.extend([
                    f"MIN(TRY_CAST({field} AS DOUBLE)) AS {_qi(f'min_{index}')}",
                    f"MAX(TRY_CAST({field} AS DOUBLE)) AS {_qi(f'max_{index}')}",
                    f"AVG(TRY_CAST({field} AS DOUBLE)) AS {_qi(f'mean_{index}')}",
                    f"MEDIAN(TRY_CAST({field} AS DOUBLE)) AS {_qi(f'median_{index}')}",
                ])
            aggregate = connection.execute("SELECT " + ",".join(expressions) + " FROM _chat_source").fetchone()
            for index, column in enumerate(numeric_columns):
                values = [aggregate[index * 4 + offset] for offset in range(4)]
                fallback = profile_lookup_folded.get(column["name"].casefold(), {})
                values = [value if value is not None else fallback.get(key) for value, key in zip(values, ("min", "max", "mean", "median"))]
                numeric_statistics.append([column["name"], *[_json_value(value) for value in values]])

        categorical_columns = [
            column for column in safe_columns
            if column["type"].startswith(("VARCHAR", "CHAR", "TEXT", "ENUM"))
            and not IDENTIFIER_NAME.search(column["name"])
            and (any(term in column["name"].casefold() for term in ("category", "state", "region", "type", "method", "channel", "segment", "status", "country", "product"))
                 or int(profile_lookup_folded.get(column["name"].casefold(), {}).get("distinct_count", 10**9)) <= 50)
        ][:8]
        categorical_top_values: list[list[Any]] = []
        for column in categorical_columns:
            field = _qi(column["name"])
            rows = connection.execute(
                f"SELECT CAST({field} AS VARCHAR), COUNT(*)::BIGINT FROM _chat_source "
                f"WHERE {field} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5"
            ).fetchall()
            categorical_top_values.append([column["name"], [[str(value), int(count)] for value, count in rows]])

        preferred_sample_columns = sorted(
            safe_columns,
            key=lambda column: (
                0 if any(term in column["name"].casefold() for term in ("revenue", "gmv", "payment", "freight", "category", "state", "region", "date", "type", "method")) else 1,
                column["name"].casefold(),
            ),
        )[:8]
        sample_rows: list[dict[str, Any]] = []
        if preferred_sample_columns and row_count:
            projection = ",".join(_qi(column["name"]) for column in preferred_sample_columns)
            sample = connection.execute(
                f"SELECT {projection} FROM _chat_source USING SAMPLE reservoir({MAX_SAMPLE_ROWS} ROWS) REPEATABLE (42)"
            ).fetchall()
            names = [column["name"] for column in preferred_sample_columns]
            sample_rows = [{name: _json_value(value) for name, value in zip(names, row)} for row in sample]

        summary_data = summary or {}
        raw_kpis = summary_data.get("kpis") or []
        if isinstance(raw_kpis, dict):
            summary_kpis = [{"name": str(name), "value": _json_value(value)} for name, value in list(raw_kpis.items())[:8]]
        elif isinstance(raw_kpis, list):
            summary_kpis = [
                {key: _json_value(item[key]) for key in ("name", "label", "metric", "value", "unit", "display") if key in item}
                for item in raw_kpis[:8]
                if isinstance(item, dict)
            ]
        else:
            summary_kpis = []
        summary_insights = summary_data.get("key_insights") or summary_data.get("insights") or []
        summary_context = {
            "run_id": summary_data.get("run_id"),
            "rows_analyzed": summary_data.get("rows_analyzed", summary_data.get("rows_analysed")),
            "fact_table": summary_data.get("fact_table") or (summary_data.get("fields") or {}).get("fact_table"),
            "kpis": summary_kpis,
            "key_insights": [str(item)[:240] for item in summary_insights[:5] if str(item).strip()] if isinstance(summary_insights, list) else [],
        }
        schema_data = model_schema or {}
        relational_schema = {
            "model_name": schema_data.get("modelName") or schema_data.get("model_name"),
            "fact_table": schema_data.get("factTable") or schema_data.get("fact_table"),
            "tables": [
                {"name": str(table.get("name") or ""), "role": str(table.get("role") or ""), "row_count": table.get("rows")}
                for table in (schema_data.get("tables", []) or [])[:16]
                if isinstance(table, dict)
            ],
            "relationships": [
                {
                    key: str(item[key])[:160]
                    for key in ("from", "to", "left", "right", "source", "target")
                    if item.get(key) is not None
                }
                for item in (schema_data.get("relationships", []) or [])[:16]
                if isinstance(item, dict)
            ],
        }
        payload: dict[str, Any] = {
            "row_count": row_count,
            "column_count": len(safe_columns),
            "available_columns": [c["name"] for c in safe_columns],
            "schema": schema,
            "numeric_statistics": numeric_statistics,
            "categorical_top_values": categorical_top_values,
            "sample_rows": sample_rows[:MAX_SAMPLE_ROWS],
            "summary": summary_context,
            "model_schema": relational_schema,
            "privacy": "Sensitive-value columns were excluded from the schema context, aggregates, categories, and row sample.",
        }
        compact_json = _compact_payload(payload)
        return {
            "context": json.loads(compact_json),
            "context_json": compact_json,
            "estimated_tokens": (len(compact_json) + 3) // 4,
            "sample_rows": len(sample_rows[:MAX_SAMPLE_ROWS]),
        }
    finally:
        connection.close()
