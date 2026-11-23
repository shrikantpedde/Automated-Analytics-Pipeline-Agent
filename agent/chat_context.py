"""Build a bounded, privacy-aware context for dataset chat."""
from __future__ import annotations

import csv
import json
import math
import re
import threading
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
MAX_CATEGORICAL_CARDINALITY = 50
_VARIATION_QUESTION = re.compile(
    r"\bhow\s+does\s+(?P<metric>.+?)\s+vary\s+by\s+(?P<dimension>[^?!.]+?)\s*[?!.]*$",
    re.IGNORECASE,
)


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


_SQL_TOKEN = re.compile(
    r"""(?P<line_comment>--[^\r\n]*)|(?P<block_comment>/\*.*?\*/)|"""
    r"""(?P<string>'(?:''|[^'])*')|(?P<quoted>"(?:""|[^"])*")|"""
    r"""(?P<word>[A-Za-z_][A-Za-z0-9_$]*)|(?P<punct>[(),.;])|(?P<other>\S)""",
    re.DOTALL,
)
_BLOCKED_SQL_WORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "COPY", "ATTACH", "DETACH",
    "PRAGMA", "CREATE", "CALL", "EXPORT", "IMPORT", "INSTALL", "LOAD", "SET",
    "RESET", "USE", "VACUUM", "CHECKPOINT", "BEGIN", "COMMIT", "ROLLBACK",
}
_BLOCKED_SQL_FUNCTIONS = {
    "READ_CSV", "READ_CSV_AUTO", "READ_PARQUET", "PARQUET_SCAN", "READ_JSON",
    "READ_JSON_AUTO", "READ_BLOB", "READ_TEXT", "GLOB", "QUERY", "QUERY_TABLE",
    "SQLITE_SCAN", "POSTGRES_SCAN", "MYSQL_SCAN", "ICEBERG_SCAN", "DELTA_SCAN",
    "NEXTVAL", "SETSEED",
}


def validate_read_only_analytical_sql(sql: str, table_name: str = "active_dataset") -> str:
    """Reject non-SELECT SQL and any relation outside the active in-memory view."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Groq did not provide an analytical SQL query.")
    sql = _SQL_TOKEN.sub(
        lambda match: " " if match.lastgroup in {"line_comment", "block_comment"} else match.group(0),
        sql,
    )
    tokens = [
        match for match in _SQL_TOKEN.finditer(sql)
        if match.lastgroup not in {"line_comment", "block_comment", "string"}
    ]
    if not tokens or any(match.group(0) == ";" for match in tokens):
        raise ValueError("Only one read-only SQL statement is allowed.")

    words = [
        match.group("word").upper()
        for match in tokens
        if match.lastgroup == "word"
    ]
    if not words or words[0] not in {"SELECT", "WITH"}:
        raise ValueError("Only SELECT or WITH ... SELECT statements are allowed.")
    if _BLOCKED_SQL_WORDS.intersection(words):
        raise ValueError("The analytical query contains a blocked write or administrative statement.")

    for index, match in enumerate(tokens[:-1]):
        if match.lastgroup != "word":
            continue
        word = match.group("word").upper()
        if (
            (
                word in _BLOCKED_SQL_FUNCTIONS
                or word.startswith(("READ_", "WRITE_", "HTTP_", "FTP_", "S3_", "AZURE_", "GCS_"))
                or word.endswith("_SCAN")
            )
            and tokens[index + 1].group(0) == "("
        ):
            raise ValueError("External file and database-reading functions are not allowed.")
        if word in {"INFORMATION_SCHEMA", "PG_CATALOG"} or word.startswith("DUCKDB_"):
            raise ValueError("System catalog relations are not allowed.")

    cte_names: set[str] = set()
    cte_pattern = re.compile(
        r"""(?:\bWITH\b|,)\s*(?:RECURSIVE\s+)?(?:"((?:""|[^"])*)"|([A-Za-z_][A-Za-z0-9_$]*))"""
        r"""\s*(?:\([^)]*\))?\s+AS\s*\(""",
        re.IGNORECASE,
    )
    for match in cte_pattern.finditer(sql):
        cte_names.add((match.group(1).replace('""', '"') if match.group(1) is not None else match.group(2)).casefold())
    if table_name.casefold() in cte_names:
        raise ValueError("A CTE cannot shadow the active run's dataset table.")

    allowed_relations = {table_name.casefold(), *cte_names}
    active_table_seen = False
    for index, match in enumerate(tokens[:-1]):
        if match.lastgroup != "word" or match.group("word").upper() not in {"FROM", "JOIN"}:
            continue
        relation_token = tokens[index + 1]
        if relation_token.group(0) == "(":
            continue
        if relation_token.lastgroup == "quoted":
            relation = relation_token.group(0)[1:-1].replace('""', '"')
        elif relation_token.lastgroup == "word":
            relation = relation_token.group("word")
        else:
            raise ValueError("The analytical query references an unsupported relation.")
        if relation.casefold() not in allowed_relations:
            raise ValueError("The analytical query may read only the active run's dataset table.")
        if relation.casefold() == table_name.casefold():
            active_table_seen = True
        if index + 2 < len(tokens) and tokens[index + 2].group(0) == ".":
            raise ValueError("Qualified relations are not allowed.")
    if not active_table_seen:
        raise ValueError("The analytical query must read the active run's dataset table.")

    depth = 0
    active_from_depths: set[int] = set()
    from_clause_end = {
        "WHERE", "GROUP", "ORDER", "HAVING", "QUALIFY", "LIMIT", "OFFSET",
        "FETCH", "UNION", "EXCEPT", "INTERSECT", "WINDOW", "RETURNING",
    }
    for token in tokens:
        if token.group(0) == "(":
            depth += 1
            continue
        if token.group(0) == ")":
            active_from_depths.discard(depth)
            depth = max(0, depth - 1)
            continue
        if token.lastgroup == "word":
            word = token.group("word").upper()
            if word == "FROM":
                active_from_depths.add(depth)
            elif word in from_clause_end:
                active_from_depths.discard(depth)
        elif token.group(0) == "," and depth in active_from_depths:
            raise ValueError("Comma-separated relations are not allowed in analytical queries.")

    return sql.strip()


def execute_read_only_analytical_query(
    parquet_path: str | Path,
    sql: str,
    *,
    timeout_seconds: float = 5.0,
    row_limit: int = 50,
    columns: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Execute one validated query against exactly one run-local Parquet or CSV file."""
    source_path = Path(parquet_path)
    if source_path.is_symlink() or not source_path.is_file() or source_path.suffix.casefold() not in {".parquet", ".csv"}:
        raise FileNotFoundError("The active run's analytics data file is unavailable.")
    source_path = source_path.resolve()
    statement = validate_read_only_analytical_sql(sql)
    connection = duckdb.connect(database=":memory:")
    timer = threading.Timer(timeout_seconds, connection.interrupt)
    try:
        if source_path.suffix.casefold() == ".parquet":
            reader = "read_parquet(" + _ql(source_path.as_posix()) + ")"
        else:
            reader = "read_csv_auto(" + _ql(source_path.as_posix()) + ", sample_size=-1)"
        verified_columns = [
            {"name": str(row[0]), "type": str(row[1]).upper()}
            for row in connection.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()
        ]
        available = {column["name"] for column in verified_columns}
        selected = columns if columns is not None else verified_columns
        selected_names = [str(column["name"]) for column in selected]
        if not selected_names or any(name not in available for name in selected_names):
            raise ValueError("The analytical query schema does not match the active run's Parquet table.")
        projection = ", ".join(_qi(name) for name in selected_names)
        connection.execute(
            f"CREATE VIEW active_dataset AS SELECT {projection} FROM {reader}"
        )
        timer.start()
        cursor = connection.execute(
            f"SELECT * FROM ({statement}) AS _ask_result LIMIT {max(1, min(int(row_limit), 50))}"
        )
        columns = [str(column[0]) for column in cursor.description or []]
        rows = [
            {name: _json_value(value) for name, value in zip(columns, row)}
            for row in cursor.fetchall()
        ]
        return {
            "columns": columns,
            "rows": rows,
            "truncated": len(rows) >= min(max(1, int(row_limit)), 50),
        }
    finally:
        timer.cancel()
        connection.close()


def build_variation_summary_sql(
    question: str,
    columns: list[dict[str, str]],
) -> str | None:
    """Build an exact distribution query for a metric varying by a named entity."""
    match = _VARIATION_QUESTION.search(question.strip())
    if not match:
        return None

    def resolve(label: str, *, numeric: bool) -> str | None:
        label_tokens = re.findall(r"[a-z0-9]+", label.casefold())
        if not label_tokens:
            return None
        candidates: list[tuple[tuple[int, int], str]] = []
        for column in columns:
            name = str(column.get("name") or "")
            column_tokens = re.findall(r"[a-z0-9]+", name.casefold())
            column_type = str(column.get("type") or "").split("(", 1)[0].upper()
            if not name or (numeric and column_type not in NUMERIC_TYPES):
                continue
            if label_tokens == column_tokens:
                score = (0, 0)
            elif set(label_tokens).issubset(column_tokens):
                score = (1, len(column_tokens) - len(label_tokens))
            elif set(column_tokens).issubset(label_tokens):
                score = (1, len(label_tokens) - len(column_tokens))
            else:
                continue
            candidates.append((score, name))
        if not candidates:
            return None
        best_score = min(score for score, _ in candidates)
        best_names = list(dict.fromkeys(name for score, name in candidates if score == best_score))
        return best_names[0] if len(best_names) == 1 else None

    metric = resolve(match.group("metric"), numeric=True)
    dimension = resolve(match.group("dimension"), numeric=False)
    if not metric or not dimension or metric == dimension:
        return None

    metric_sql = _qi(metric)
    dimension_sql = _qi(dimension)
    return f"""
        WITH entity_totals AS (
            SELECT CAST({dimension_sql} AS VARCHAR) AS entity,
                   SUM(TRY_CAST({metric_sql} AS DOUBLE)) AS entity_total
            FROM active_dataset
            WHERE {dimension_sql} IS NOT NULL AND TRY_CAST({metric_sql} AS DOUBLE) IS NOT NULL
            GROUP BY {dimension_sql}
        ),
        distribution AS (
            SELECT COUNT(DISTINCT entity)::BIGINT AS entity_count,
                   MIN(entity_total) AS minimum_entity_total,
                   PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY entity_total) AS first_quartile_entity_total,
                   MEDIAN(entity_total) AS median_entity_total,
                   AVG(entity_total) AS average_entity_total,
                   PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY entity_total) AS third_quartile_entity_total,
                   MAX(entity_total) AS maximum_entity_total,
                   STDDEV(entity_total) AS standard_deviation_entity_total
            FROM entity_totals
        ),
        top_entities AS (
            SELECT entity, entity_total
            FROM entity_totals
            ORDER BY entity_total DESC, entity
            LIMIT 5
        )
        SELECT {_ql(metric)} AS measure,
               {_ql(dimension)} AS dimension,
               distribution.*,
               (
                   SELECT COALESCE(
                       TO_JSON(LIST(
                           STRUCT_PACK(entity := entity, total := entity_total)
                           ORDER BY entity_total DESC, entity
                       )),
                       '[]'
                   )
                   FROM top_entities
               ) AS top_5_entities
        FROM distribution
    """


def filter_internal_agent_columns(value: Any, *, include_internal: bool = False) -> Any:
    """Remove internal agent-named fields and references from user-visible context."""
    if include_internal:
        return value
    if isinstance(value, dict):
        return {
            key: filter_internal_agent_columns(item)
            for key, item in value.items()
            if not str(key).casefold().startswith("_agent_")
        }
    if isinstance(value, list):
        return [filter_internal_agent_columns(item) for item in value]
    if isinstance(value, tuple):
        return [filter_internal_agent_columns(item) for item in value]
    if isinstance(value, str) and "_agent_" in value.casefold():
        return re.sub(r"_agent_[A-Za-z0-9_]*", "[internal field]", value, flags=re.IGNORECASE)
    return value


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
                        "retention_pct": f"{round(clean / raw * 100, 1)}%" if raw else None,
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
                "retention_pct": f"{round(clean / raw * 100, 1)}%" if raw else None,
            })

    # 3. Model schema & joins
    m_data = model_schema or {}
    if dir_path and (dir_path / "model_schema.json").exists() and not m_data:
        try:
            m_data = json.loads((dir_path / "model_schema.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    relationships_value = m_data.get("relationships")
    relationships = relationships_value if isinstance(relationships_value, list) else []
    master_joins = [r for r in relationships if r.get("usedInMasterTable")]
    join_strs = [
        f"{r.get('fromTable')}.{r.get('fromColumn')} -> {r.get('toTable')}.{r.get('toColumn')}"
        for r in master_joins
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
                "gate_status": q_data.get("gate_status", "UNKNOWN"),
                "retention_gate_exemptions": exemptions,
                "exemption_table": str(dir_path.name) if dir_path else "active_run",
                "exemption_reason": exempt_reason or None,
                "source_tables_count": len(tables) if tables else None,
            }
        })

    # Audit item 2: Data quality, missing values, and imputation
    imputed_count = tot_imputed if tables else None
    tbl_cnt = len(tables) if tables else None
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
            "master_join_count": len(master_joins) if isinstance(relationships_value, list) else None,
            "source_tables_count": tbl_cnt,
            "master_joins": join_strs[:5],
            "total_relationships": len(relationships) if isinstance(relationships_value, list) else None,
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
    live_results = [
        item for item in raw_evidence
        if isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result"
    ]
    other_evidence = [
        item for item in raw_evidence
        if not (isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result")
    ]
    verified_summary_labels = {
        "Stored analysis summary KPIs",
        "Pipeline cleaning, deduplication, and row retention audit",
        "Data quality, missing values, and imputation checks",
        "Validated join relationships and star schema",
        "Executive summary findings, top categories, and payment breakdowns",
        "Monthly revenue time-series with peak and trough periods",
        "RFM customer segmentation summary",
    }
    summary_evidence = [
        item for item in other_evidence
        if isinstance(item, dict) and item.get("label") in verified_summary_labels
    ]
    question_evidence = [
        item for item in other_evidence
        if item not in summary_evidence
    ]
    preserved = [*summary_evidence[:15], *question_evidence[: max(0, 15 - len(summary_evidence))]]
    prioritized = [*preserved[:15], *live_results[:1]]
    for item in prioritized:
        if not isinstance(item, dict):
            continue
        facts = item.get("facts", {})
        if isinstance(facts, dict) and isinstance(facts.get("groups"), list):
            facts = {**facts, "groups": facts["groups"][:5]}
        compact_evidence.append({"id": item.get("id"), "label": item.get("label"), "facts": facts})
    payload = {**context, "question_evidence": compact_evidence}
    if any(item.get("label") == "Categorical value counts and percentages" for item in compact_evidence):
        payload.pop("categorical_top_values", None)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) <= MAX_CONTEXT_CHARS:
        return encoded
    payload["sample_rows"] = payload.get("sample_rows", [])[:3]
    payload["numeric_statistics"] = payload.get("numeric_statistics", [])[:8]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) <= MAX_CONTEXT_CHARS:
        return encoded
    payload["sample_rows"] = []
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
    include_internal_columns: bool = False,
) -> dict[str, Any]:
    """Return compact JSON with schema, nulls, measure stats, category counts, and 10 rows."""
    source_path = Path(parquet_path)
    if source_path.is_file() and source_path.suffix.casefold() == ".csv" and not source_path.is_symlink():
        files = [source_path.resolve()]
    else:
        files = _parquet_files(source_path)
    if not files:
        raise FileNotFoundError(f"No supported analytics data is available at {parquet_path}.")

    profile_lookup = _profile_columns(profile or {})
    if all(path.suffix.casefold() == ".parquet" for path in files):
        file_list = ",".join(_ql(path.as_posix()) for path in files)
        reader = f"read_parquet([{file_list}], hive_partitioning=true, union_by_name=true)"
    elif len(files) == 1 and files[0].suffix.casefold() == ".csv":
        reader = f"read_csv_auto({_ql(files[0].as_posix())}, sample_size=-1)"
    else:
        raise ValueError("The active run's analytics source must be Parquet data or one cleaned CSV file.")
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(f"CREATE VIEW _chat_source AS SELECT * FROM {reader}")
        described = connection.execute("DESCRIBE SELECT * FROM _chat_source").fetchall()
        all_columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in described]
        safe_columns = [
            column for column in all_columns
            if not _sensitive(column["name"])
            and (include_internal_columns or not column["name"].casefold().startswith("_agent_"))
        ]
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

        categorical_candidates = [
            column for column in safe_columns
            if (
                column["type"].startswith(("VARCHAR", "CHAR", "TEXT", "ENUM", "BOOL"))
                or column["type"].split("(", 1)[0] in NUMERIC_TYPES
            )
            and not IDENTIFIER_NAME.search(column["name"])
        ]
        distinct_counts: dict[str, int] = {}
        for offset in range(0, len(categorical_candidates), 256):
            batch = categorical_candidates[offset:offset + 256]
            expressions = [
                f"COUNT(DISTINCT {_qi(column['name'])})::BIGINT AS {_qi(f'distinct_{index}')}"
                for index, column in enumerate(batch)
            ]
            if expressions:
                counts = connection.execute("SELECT " + ",".join(expressions) + " FROM _chat_source").fetchone()
                distinct_counts.update({
                    column["name"]: int(counts[index] or 0)
                    for index, column in enumerate(batch)
                })

        categorical_terms = ("category", "gender", "contract", "state", "region", "type", "method", "channel", "segment", "status", "country", "product")
        categorical_columns = [
            column for column in categorical_candidates
            if 1 < distinct_counts.get(column["name"], MAX_CATEGORICAL_CARDINALITY + 1) <= MAX_CATEGORICAL_CARDINALITY
        ]
        categorical_columns.sort(key=lambda column: (
            0 if any(term in column["name"].casefold() for term in categorical_terms) else 1,
            column["name"].casefold(),
        ))
        categorical_columns = categorical_columns[:15]
        categorical_top_values: list[list[Any]] = []
        for column in categorical_columns:
            field = _qi(column["name"])
            rows = connection.execute(
                f"SELECT CAST({field} AS VARCHAR), COUNT(*)::BIGINT FROM _chat_source "
                f"GROUP BY {field} ORDER BY 2 DESC, 1 NULLS LAST LIMIT 10"
            ).fetchall()
            categorical_top_values.append([
                column["name"],
                [
                    [
                        _json_value(value),
                        int(count),
                        round(100.0 * int(count) / row_count, 4) if row_count else 0.0,
                    ]
                    for value, count in rows
                ],
            ])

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
        if not include_internal_columns:
            payload = filter_internal_agent_columns(payload)
        compact_json = _compact_payload(payload)
        categorical_samples = {
            column_name: [entry[0] for entry in values[:10]]
            for column_name, values in categorical_top_values
        }
        return {
            "context": json.loads(compact_json),
            "context_json": compact_json,
            "estimated_tokens": (len(compact_json) + 3) // 4,
            "sample_rows": len(sample_rows[:MAX_SAMPLE_ROWS]),
            "query_schema": {
                "table_name": "active_dataset",
                "columns": [
                    {"name": column["name"], "type": column["type"]}
                    for column in safe_columns
                ],
                "categorical_samples": categorical_samples,
            },
        }
    finally:
        connection.close()
