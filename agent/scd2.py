"""SCD Type 2 history detection and active-record filtering for DuckDB tables."""
from __future__ import annotations

import re
from typing import Any

from .sql_utils import qi, ql


_START_PATTERNS = re.compile(
    r"^(?:effective|valid|eff|active|version)[_ ]?(?:from|start|date|dt|ts)|^(?:valid_from|effective_from|eff_from|active_from|start_date)$",
    re.I,
)
_END_PATTERNS = re.compile(
    r"^(?:effective|valid|eff|active|expir|version)[_ ]?(?:to|end|thru|through|date|dt|until)|^(?:valid_to|effective_to|eff_to|active_to|expiration_date|end_date)$",
    re.I,
)
_CURRENT_PATTERNS = re.compile(
    r"^(?:is_?current(?:_?(?:flag|ind|indicator|record|row))?|current_?(?:flag|ind|indicator|record|row)|is_?active(?:_?flag)?|active_?(?:flag|ind)|record_?current)$",
    re.I,
)
_KEY_PATTERNS = re.compile(
    r"(?:^|_)(?:id|key|code|no|number|sku|kunnr|employee|customer|account|contract|member|product)(?:_|$)",
    re.I,
)
_ACTIVE_TRUE_VALUES = ("1", "true", "t", "y", "yes", "active", "current")


def detect_scd2_columns(columns: list[dict[str, Any]] | list[str]) -> dict[str, Any]:
    """Identify SCD Type 2 effective range, active flag, and entity key columns."""
    col_names = [str(c.get("name") if isinstance(c, dict) else c) for c in columns]
    start_col = next((c for c in col_names if _START_PATTERNS.search(c.strip())), None)
    end_col = next((c for c in col_names if c != start_col and _END_PATTERNS.search(c.strip())), None)
    current_col = next((c for c in col_names if c not in {start_col, end_col} and _CURRENT_PATTERNS.search(c.strip())), None)

    has_pair = (bool(start_col) and bool(end_col)) or (bool(start_col) and bool(current_col)) or (bool(end_col) and bool(current_col))
    entity_col = next(
        (
            c for c in col_names
            if c not in {start_col, end_col, current_col}
            and not str(c).startswith("_")
            and _KEY_PATTERNS.search(c)
        ),
        None,
    )
    return {
        "has_candidate_columns": has_pair,
        "start_col": start_col,
        "end_col": end_col,
        "current_col": current_col,
        "entity_col": entity_col,
    }


def _date_sql(col: str) -> str:
    return (
        f"COALESCE(TRY_CAST({qi(col)} AS DATE), "
        f"CAST(TRY_CAST({qi(col)} AS TIMESTAMP) AS DATE))"
    )


def evaluate_scd2_table(
    con: Any,
    table: str,
    columns: list[dict[str, Any]] | list[str],
    *,
    mode: str = "current_only",
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Verify whether `table` holds SCD Type 2 history and return active filter SQL."""
    structure = detect_scd2_columns(columns)
    if not structure["has_candidate_columns"]:
        return {"detected": False, "applied": False}

    start_col = structure["start_col"]
    end_col = structure["end_col"]
    current_col = structure["current_col"]
    entity_col = structure["entity_col"]

    total_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0] or 0)
    if total_rows == 0:
        return {"detected": False, "applied": False}

    # Confirm genuine versioning (active/inactive flags, open-ended sentinel dates, or repeating key).
    has_current_flags = False
    if current_col:
        flag_vals = {
            str(r[0]).strip().casefold()
            for r in con.execute(
                f"SELECT DISTINCT LOWER(TRIM(CAST({qi(current_col)} AS VARCHAR))) "
                f"FROM {qi(table)} WHERE {qi(current_col)} IS NOT NULL LIMIT 20"
            ).fetchall()
            if r and r[0] is not None
        }
        has_current_flags = bool(flag_vals & set(_ACTIVE_TRUE_VALUES))

    has_open_end_sentinel = False
    if end_col:
        open_cnt = int(con.execute(
            f"SELECT COUNT(*) FROM {qi(table)} WHERE {qi(end_col)} IS NULL "
            f"OR TRIM(CAST({qi(end_col)} AS VARCHAR)) = '' "
            f"OR {_date_sql(end_col)} >= DATE '2099-01-01'"
        ).fetchone()[0] or 0)
        has_open_end_sentinel = open_cnt > 0

    repeated_entity_versions = False
    if entity_col:
        distinct_entities = int(con.execute(
            f"SELECT COUNT(DISTINCT {qi(entity_col)}) FROM {qi(table)} WHERE {qi(entity_col)} IS NOT NULL"
        ).fetchone()[0] or 0)
        repeated_entity_versions = distinct_entities > 0 and distinct_entities < total_rows

    confirmed = has_current_flags or (bool(start_col and end_col) and (repeated_entity_versions or has_open_end_sentinel))
    if not confirmed:
        return {"detected": False, "applied": False}

    if mode == "disabled":
        return {
            **structure,
            "detected": True,
            "applied": False,
            "mode": "disabled",
            "total_rows": total_rows,
            "active_rows": total_rows,
            "superseded_rows": 0,
            "filter_sql": None,
            "description": "SCD Type 2 history columns detected; filtering explicitly disabled by business_definitions.",
        }

    if (mode == "as_of_date" or as_of_date) and as_of_date and start_col:
        start_sql = _date_sql(start_col)
        target_lit = ql(str(as_of_date)[:10])
        if end_col:
            end_sql = _date_sql(end_col)
            where_sql = (
                f"({start_sql} <= TRY_CAST({target_lit} AS DATE) "
                f"AND ({qi(end_col)} IS NULL OR TRIM(CAST({qi(end_col)} AS VARCHAR)) = '' OR {end_sql} >= TRY_CAST({target_lit} AS DATE)))"
            )
        else:
            where_sql = f"({start_sql} <= TRY_CAST({target_lit} AS DATE))"
        active_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)} WHERE {where_sql}").fetchone()[0] or 0)
        return {
            **structure,
            "detected": True,
            "applied": True,
            "mode": "as_of_date",
            "as_of_date": str(as_of_date)[:10],
            "total_rows": total_rows,
            "active_rows": active_rows,
            "superseded_rows": total_rows - active_rows,
            "filter_sql": where_sql,
            "description": f"SCD Type 2 point-in-time snapshot as of {str(as_of_date)[:10]} via {where_sql}.",
        }

    if current_col and has_current_flags:
        in_list = ", ".join(f"'{v}'" for v in _ACTIVE_TRUE_VALUES)
        where_sql = f"LOWER(TRIM(CAST({qi(current_col)} AS VARCHAR))) IN ({in_list})"
        active_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)} WHERE {where_sql}").fetchone()[0] or 0)
        if active_rows > 0:
            return {
                **structure,
                "detected": True,
                "applied": True,
                "mode": "current_only",
                "total_rows": total_rows,
                "active_rows": active_rows,
                "superseded_rows": total_rows - active_rows,
                "filter_sql": where_sql,
                "description": (
                    f"SCD Type 2 active filter applied ({qi(current_col)} IN current/active markers): "
                    f"retained {active_rows:,} active rows and excluded {total_rows - active_rows:,} historical superseded versions."
                ),
            }

    if end_col and has_open_end_sentinel:
        end_sql = _date_sql(end_col)
        where_sql = (
            f"({qi(end_col)} IS NULL OR TRIM(CAST({qi(end_col)} AS VARCHAR)) = '' "
            f"OR {end_sql} >= DATE '2099-01-01')"
        )
        active_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(table)} WHERE {where_sql}").fetchone()[0] or 0)
        if active_rows > 0:
            return {
                **structure,
                "detected": True,
                "applied": True,
                "mode": "current_only",
                "total_rows": total_rows,
                "active_rows": active_rows,
                "superseded_rows": total_rows - active_rows,
                "filter_sql": where_sql,
                "description": (
                    f"SCD Type 2 active filter applied via open-end {qi(end_col)}: "
                    f"retained {active_rows:,} active rows and excluded {total_rows - active_rows:,} historical versions."
                ),
            }

    if entity_col and start_col:
        # Latest effective version per natural key when no active flag / sentinel date exists.
        order_row = ", __agent_source_row__ DESC" if any(
            (c.get("name") if isinstance(c, dict) else c) == "__agent_source_row__" for c in columns
        ) else ""
        active_rows = int(con.execute(f"SELECT COUNT(DISTINCT {qi(entity_col)}) FROM {qi(table)}").fetchone()[0] or 0)
        return {
            **structure,
            "detected": True,
            "applied": True,
            "mode": "latest_per_key",
            "total_rows": total_rows,
            "active_rows": active_rows,
            "superseded_rows": max(0, total_rows - active_rows),
            "filter_sql": None,
            "qualify_sql": f"ROW_NUMBER() OVER (PARTITION BY {qi(entity_col)} ORDER BY {_date_sql(start_col)} DESC NULLS LAST{order_row}) = 1",
            "description": (
                f"SCD Type 2 active filter applied (latest {qi(start_col)} per {qi(entity_col)}): "
                f"retained {active_rows:,} current entity records and excluded {max(0, total_rows - active_rows):,} prior versions."
            ),
        }

    return {"detected": False, "applied": False}
