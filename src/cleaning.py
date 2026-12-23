"""Schema, timestamp and scalable outlier checks used by the DuckDB pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from src.analytics_guardrails import classify_column_role


class ColumnProfileContract(BaseModel):
    """Strict shape for a measured column profile."""
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    rows: int = Field(ge=0)
    null_count: int = Field(ge=0)
    null_percent: float = Field(ge=0, le=100)
    distinct_count: int = Field(ge=0)
    min: Any = None
    max: Any = None
    mean: Any = None
    median: Any = None
    semantic_role: str | None = None
    additive: bool | None = None            # emitted by the profiler: may this measure be summed?
    text_profile: dict[str, Any] | None = None
    pii_redacted: bool | None = None         # governance annotation, not a source-data column


class TableProfileContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rows: int = Field(ge=0)
    columns: list[ColumnProfileContract]


def describe_validation_error(table_name: str, exc: ValidationError) -> str:
    """One readable sentence per problem - never a raw Pydantic/Python error dump in a user-facing file."""
    problems = []
    for item in exc.errors(include_url=False)[:3]:
        location = ".".join(str(part) for part in item.get("loc", ()) if part != "columns")
        kind = item.get("type", "")
        if kind == "extra_forbidden":
            reason = "has a field the profile contract does not define"
        elif kind == "missing":
            reason = "is missing a required profile field"
        else:
            reason = "has an invalid profile value"
        problems.append(f"{location or 'profile'} {reason}")
    more = len(exc.errors()) - len(problems)
    return f"{table_name}: " + "; ".join(problems) + (f" (+{more} more)" if more > 0 else "")


def validate_schema_profiles(profiles: dict[str, Any]) -> dict[str, Any]:
    """Validate generated schema metadata and report all table-level issues."""
    errors: list[str] = []
    for table_name, payload in profiles.items():
        try:
            table = TableProfileContract.model_validate(payload)
            names = [column.name.casefold() for column in table.columns]
            if len(names) != len(set(names)):
                errors.append(f"{table_name}: duplicate column names after case folding")
            table_norms = {re.sub(r"[^a-z0-9]", "", col.name.casefold()) for col in table.columns}
            is_olist_commerce_table = (
                ("orderid" in table_norms and bool(table_norms & {"freightvalue", "paymentvalue", "price", "reviewscore"}))
                or ("geolocationlat" in table_norms and "geolocationlng" in table_norms)
            )
            numeric_contract = {
                "price", "freightvalue", "paymentvalue", "reviewscore",
                "latitude", "longitude", "productweightg", "paymentinstallments",
            } if is_olist_commerce_table else set()
            for column in table.columns:
                if column.rows != table.rows:
                    errors.append(f"{table_name}.{column.name}: profile row count mismatch")
                if column.null_count > table.rows:
                    errors.append(f"{table_name}.{column.name}: null_count exceeds row count")
                normalized = re.sub(r"[^a-z0-9]", "", column.name.casefold())
                dtype = column.type.upper()
                if normalized in numeric_contract and not any(
                    token in dtype for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")
                ):
                    errors.append(f"{table_name}.{column.name}: expected numeric type, got {column.type}")
                if is_date_like_column(column.name) and "VARCHAR" in dtype:
                    errors.append(f"{table_name}.{column.name}: date-like column remains text; review invalid timestamp flags")
        except ValidationError as exc:
            errors.append(describe_validation_error(table_name, exc))
    return {"valid": not errors, "errors": errors, "tables_checked": len(profiles), "validator": "pydantic strict profile contract"}


def is_date_like_column(name: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    words = re.findall(r"[a-z0-9]+", spaced.casefold())
    if not words:
        return False
    normalized = "".join(words)
    if normalized in {"overtime", "lifetime", "downtime", "uptime", "runtime", "parttime", "fulltime"}:
        return False
    if normalized.endswith(("createdby", "updatedby", "lastupdatedby")):
        return False
    non_date_tail = {
        "by", "count", "qty", "quantity", "days", "day", "hours", "hour",
        "mins", "minutes", "seconds", "sec", "duration", "delay", "lag",
        "flag", "status", "score", "amount", "price", "cost", "fee",
        "rate", "pct", "percent", "ratio", "id", "uuid", "guid", "key",
        "code", "name", "type", "method", "channel", "reason", "notes",
        "note", "diff", "difference", "total", "sum", "avg", "mean",
        "year", "month", "week", "quarter", "period",
    }
    if words[-1] in non_date_tail and words[-1] not in {"date", "dates", "timestamp", "timestamps", "datetime", "dob", "birthdate"}:
        return False
    if len(words) >= 2 and words[-1] == "at":
        return True
    if any(word in {"date", "dates", "timestamp", "timestamps", "datetime", "dob", "birthdate"} for word in words):
        return True
    if any(token in normalized for token in ("date", "timestamp", "datetime", "birthdate")) and words[-1] not in {"id", "key", "code"}:
        return True
    return words[-1] in {"created", "updated", "modified", "purchased", "delivered", "shipped", "approved"}


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


SKEW_LIMIT = 1.0


def _outlier_query(con: Any, source_name: str, name: str, col: str, table: str) -> tuple[str, str]:
    """Pick the outlier rule from the column's shape and return (SELECT sql, method label).

    Raw 1.5x IQR assumes a roughly symmetric distribution. For non-negative right-skewed
    columns (price, freight_value, product_weight_g, revenue, amount), symmetric lower bounds
    falsely flag valid low values (e.g. cheap items or small parcels), and linear MAD flags
    ordinary heavy-tailed values. We therefore apply upper-tail P99.5 / log-space MAD (lv = ln(x+1))
    with no lower-tail flagging when skewness > 1.5 and MIN(value) >= 0; two-sided MAD 3.5 when
    skewed with negatives; and IQR 1.5x for roughly symmetric distributions.
    """
    row_id = _sql_identifier("__agent_source_row__")
    base = (f"SELECT CAST(t.{row_id} AS BIGINT) AS source_row, TRY_CAST(t.{col} AS DOUBLE) AS value FROM {table} t "
            f"WHERE t.{col} IS NOT NULL AND isfinite(TRY_CAST(t.{col} AS DOUBLE))")
    skew, low, median, n = con.execute(
        f"WITH v AS ({base}) SELECT skewness(value), MIN(value), median(value), COUNT(*) FROM v").fetchone()
    skew = float(skew) if skew is not None and skew == skew else 0.0
    from agent.sql_utils import sql_csv_formula_escape

    head = (
        f"{sql_csv_formula_escape(_sql_literal(source_name))} AS source_table, "
        f"source_row, {sql_csv_formula_escape(_sql_literal(name))} AS column_name, value"
    )
    if n and skew > SKEW_LIMIT and low is not None and float(low) >= 0.0:
        stats_row = con.execute(
            f"WITH vals AS ({base}), "
            "logv AS (SELECT ln(value + 1.0) AS lv FROM vals), "
            "lm AS (SELECT median(lv) AS log_med FROM logv) "
            "SELECT (SELECT quantile_cont(value, 0.995) FROM vals), "
            "(SELECT log_med FROM lm), "
            "(SELECT median(abs(logv.lv - lm.log_med)) FROM logv CROSS JOIN lm)"
        ).fetchone()
        p995 = float(stats_row[0]) if stats_row and stats_row[0] is not None else 0.0
        log_med = float(stats_row[1]) if stats_row and stats_row[1] is not None else 0.0
        log_mad = float(stats_row[2]) if stats_row and stats_row[2] is not None else 0.0
        if log_mad > 0.0:
            log_mad_upper = math.expm1(min(700.0, log_med + 3.5 * log_mad / 0.6745))
            upper = max(p995, log_mad_upper)
        else:
            upper = p995
        query = (
            f"WITH vals AS ({base}), "
            "rb AS (SELECT quantile_cont(value, 0.25) AS q1, quantile_cont(value, 0.75) AS q3 FROM vals) "
            f"SELECT {head}, rb.q1, rb.q3, rb.q3 - rb.q1 AS iqr, "
            f"0.0::DOUBLE AS lower_bound, {upper}::DOUBLE AS upper_bound "
            f"FROM vals CROSS JOIN rb WHERE value > {upper}"
        )
        return query, f"log-scale MAD / upper-tail P99.5 (skewness {skew:.1f})"
    if n and abs(skew) > SKEW_LIMIT:
        mad = con.execute(
            f"WITH v AS ({base}), m AS (SELECT median(value) AS m FROM v) SELECT median(abs(value - m)) FROM v CROSS JOIN m").fetchone()[0]
        if mad:
            half_width = 3.5 * float(mad) / 0.6745
            lower, upper = float(median) - half_width, float(median) + half_width
            query = (
                f"WITH vals AS ({base}), rb AS (SELECT quantile_cont(value, 0.25) AS q1, quantile_cont(value, 0.75) AS q3 FROM vals) "
                f"SELECT {head}, rb.q1, rb.q3, rb.q3 - rb.q1 AS iqr, {lower}::DOUBLE AS lower_bound, {upper}::DOUBLE AS upper_bound "
                f"FROM vals CROSS JOIN rb WHERE value < {lower} OR value > {upper}"
            )
            return query, f"MAD 3.5 (skewness {skew:.1f})"
    query = (
        f"WITH numeric_values AS ({base}), scale AS (SELECT NULLIF(MAX(ABS(value)), 0.0) AS factor FROM numeric_values), "
        "scaled AS (SELECT source_row, value, CASE WHEN factor IS NULL THEN value ELSE value / factor END AS scaled_value "
        "FROM numeric_values CROSS JOIN scale), "
        "bounds AS (SELECT quantile_cont(scaled_value, 0.25) AS q1, quantile_cont(scaled_value, 0.75) AS q3 FROM scaled), "
        "scored AS (SELECT scaled.source_row, scaled.value, scaled.scaled_value, bounds.q1, bounds.q3, (bounds.q3 - bounds.q1) AS iqr, scale.factor "
        "FROM scaled CROSS JOIN bounds CROSS JOIN scale) "
        f"SELECT {head}, q1 * COALESCE(factor, 1.0) AS q1, q3 * COALESCE(factor, 1.0) AS q3, iqr * COALESCE(factor, 1.0) AS iqr, "
        "(q1 - 1.5 * iqr) * COALESCE(factor, 1.0) AS lower_bound, (q3 + 1.5 * iqr) * COALESCE(factor, 1.0) AS upper_bound "
        "FROM scored WHERE scaled_value < q1 - 1.5 * iqr OR scaled_value > q3 + 1.5 * iqr"
    )
    return query, "IQR 1.5x"


def detect_iqr_outliers(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """Flag IQR outliers in numeric measures across every table; never delete rows."""
    queries: list[str] = []
    summary: list[dict[str, Any]] = []
    for source_name, physical_table in clean_tables.items():
        for column in profiles[source_name]["columns"]:
            name = str(column["name"])
            normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
            dtype = str(column["type"]).upper()
            identifier_like = normalized.endswith(("id", "key", "code", "zipcode", "postalcode", "phonenumber"))
            role = str(column.get("semantic_role") or "")
            sample_values = None
            if not role and ("status" in normalized or "state" in normalized):
                sample_values = [r[0] for r in con.execute(
                    f"SELECT DISTINCT CAST({_sql_identifier(name)} AS VARCHAR) FROM {_sql_identifier(physical_table)} "
                    f"WHERE {_sql_identifier(name)} IS NOT NULL LIMIT 100"
                ).fetchall()]
            role = role or classify_column_role(name, sample_values, dtype)
            if role in {"free_text", "geographic_identifier", "lifecycle_status"} or identifier_like or is_date_like_column(name):
                continue
            if role in {"geolocation_coordinate", "bounded_ordinal"}:
                tokens = set(re.findall(r"[a-z]+", name.casefold()))
                if role == "geolocation_coordinate":
                    lower, upper = (-90.0, 90.0) if tokens.intersection({"lat", "latitude"}) else (-180.0, 180.0)
                    method = f"valid range [{lower:g}, {upper:g}]"
                else:
                    lower, upper, method = 1.0, 5.0, "bounded ordinal [1, 5]"
                col, table = _sql_identifier(name), _sql_identifier(physical_table)
                from agent.sql_utils import sql_csv_formula_escape

                query = (
                    "SELECT "
                    f"{sql_csv_formula_escape(_sql_literal(source_name))} AS source_table, "
                    f"CAST(t.{_sql_identifier('__agent_source_row__')} AS BIGINT) AS source_row, "
                    f"{sql_csv_formula_escape(_sql_literal(name))} AS column_name, TRY_CAST(t.{col} AS DOUBLE) AS value, "
                    f"NULL::DOUBLE AS q1, NULL::DOUBLE AS q3, NULL::DOUBLE AS iqr, "
                    f"{lower}::DOUBLE AS lower_bound, {upper}::DOUBLE AS upper_bound "
                    f"FROM {table} t WHERE t.{col} IS NOT NULL AND "
                    f"(TRY_CAST(t.{col} AS DOUBLE) IS NULL OR TRY_CAST(t.{col} AS DOUBLE) < {lower} "
                    f"OR TRY_CAST(t.{col} AS DOUBLE) > {upper})"
                )
                count, non_null = con.execute(
                    f"SELECT (SELECT COUNT(*) FROM ({query}) flagged), "
                    f"(SELECT COUNT(*) FROM {table} WHERE {col} IS NOT NULL)"
                ).fetchone()
                count, non_null = int(count or 0), int(non_null or 0)
                summary.append({"table": source_name, "column": name, "method": method,
                                "flagged_rows": count, "non_null_values": non_null,
                                "flagged_percent": round(count * 100 / non_null, 3) if non_null else 0.0})
                if count:
                    queries.append(query)
                continue
            if not any(token in dtype for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")):
                continue
            col = _sql_identifier(name)
            table = _sql_identifier(physical_table)
            query, method = _outlier_query(con, source_name, name, col, table)
            skew_val = con.execute(
                f"SELECT skewness(TRY_CAST({col} AS DOUBLE)) FROM {table} WHERE {col} IS NOT NULL AND isfinite(TRY_CAST({col} AS DOUBLE))"
            ).fetchone()[0]
            skew_num = round(float(skew_val), 3) if skew_val is not None and skew_val == skew_val else 0.0
            count, non_null = con.execute(
                f"SELECT (SELECT COUNT(*) FROM ({query}) flagged), "
                f"(SELECT COUNT(*) FROM {table} WHERE {col} IS NOT NULL)"
            ).fetchone()
            count, non_null = int(count or 0), int(non_null or 0)
            summary.append({
                "table": source_name,
                "column": name,
                "method": method,
                "skewness": skew_num,
                "flagged_rows": count,
                "non_null_values": non_null,
                "flagged_percent": round(count * 100 / non_null, 3) if non_null else 0.0,
            })
            queries.append(query)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if queries:
        union = " UNION ALL ".join(f"({query})" for query in queries)
        con.execute(f"COPY ({union}) TO {_sql_literal(str(output_path))} (HEADER, DELIMITER ',')")
    else:
        output_path.write_text("source_table,source_row,column_name,value,q1,q3,iqr,lower_bound,upper_bound\n", encoding="utf-8")
    return {
        "method": "Skew-aware: IQR 1.5x (|skew| <= 1.5), log-scale IQR 1.5x (right-skewed positive), MAD 3.5 (skewed with non-positive values)",
        "flagged_rows": sum(item["flagged_rows"] for item in summary),
        "columns": summary,
        "file": output_path.name,
        "rows_removed": 0,
    }


def write_timestamp_flags(
    con: Any,
    raw_tables: dict[str, str],
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    quality: dict[str, Any],
    invalid_output: Path,
    future_output: Path,
) -> dict[str, Any]:
    """Write row-level invalid and future date flags without dropping rows."""
    from agent.sql_utils import sql_csv_formula_escape

    qi = _sql_identifier
    ql = _sql_literal
    invalid_queries: list[str] = []
    future_queries: list[str] = []
    invalid_counts: dict[str, int] = {}
    future_counts: dict[str, int] = {}

    for name, details in quality.items():
        raw = qi(raw_tables[name])
        parsers = {
            str(item["column"]): item["parse_sql"]
            for item in details.get("timestamp_checks", [])
            if item.get("converted") and item.get("parse_sql")
        }
        for item in details.get("timestamp_checks", []):
            if not item.get("attempted") or not item.get("invalid_values"):
                continue
            col_name = str(item["column"])
            col = qi(col_name)
            # Same parser the cleaning step used (multi-format), so the flagged rows match the count.
            expr = item.get("parse_sql") or f"TRY_CAST(NULLIF(TRIM(CAST({col} AS VARCHAR)), '') AS TIMESTAMP)"
            query = (
                f"SELECT {sql_csv_formula_escape(ql(name))} AS source_table, CAST({qi('__agent_source_row__')} AS BIGINT) AS source_row, "
                f"{sql_csv_formula_escape(ql(item['column']))} AS column_name, {sql_csv_formula_escape(f'CAST({col} AS VARCHAR)')} AS raw_value "
                f"FROM {raw} WHERE NULLIF(TRIM(CAST({col} AS VARCHAR)), '') IS NOT NULL AND {expr} IS NULL"
            )
            invalid_queries.append(query)
            invalid_counts[f"{name}.{item['column']}"] = int(item["invalid_values"])

        for column in details.get("columns", []):
            col_name = str(column["name"])
            source_type = str(column.get("type", "")).upper()
            if not is_date_like_column(col_name) or not any(
                token in source_type for token in ("VARCHAR", "DATE", "TIMESTAMP")
            ):
                continue
            col = qi(col_name)
            table = raw
            query = (
                f"SELECT {sql_csv_formula_escape(ql(name))} AS source_table, CAST({qi('__agent_source_row__')} AS BIGINT) AS source_row, "
                f"{sql_csv_formula_escape(ql(col_name))} AS column_name, {sql_csv_formula_escape(f'CAST({col} AS VARCHAR)')} AS future_value "
                f"FROM {table} WHERE {parsers.get(col_name, f'TRY_CAST({col} AS TIMESTAMP)')} > CURRENT_TIMESTAMP"
            )
            count = int(con.execute(f"SELECT COUNT(*) FROM ({query}) future_rows").fetchone()[0])
            if count:
                future_queries.append(query)
                future_counts[f"{name}.{col_name}"] = count

    invalid_output.parent.mkdir(parents=True, exist_ok=True)
    future_output.parent.mkdir(parents=True, exist_ok=True)
    if invalid_queries:
        con.execute(f"COPY ({' UNION ALL '.join(f'({q})' for q in invalid_queries)}) TO {ql(str(invalid_output))} (HEADER, DELIMITER ',')")
    else:
        invalid_output.write_text("source_table,source_row,column_name,raw_value\n", encoding="utf-8")
    if future_queries:
        con.execute(f"COPY ({' UNION ALL '.join(f'({q})' for q in future_queries)}) TO {ql(str(future_output))} (HEADER, DELIMITER ',')")
    else:
        future_output.write_text("source_table,source_row,column_name,future_value\n", encoding="utf-8")
    return {
        "invalid_timestamp_values": sum(invalid_counts.values()),
        "invalid_timestamp_by_column": invalid_counts,
        "future_date_values": sum(future_counts.values()),
        "future_date_by_column": future_counts,
        "invalid_file": invalid_output.name,
        "future_file": future_output.name,
        "rows_removed": 0,
    }
