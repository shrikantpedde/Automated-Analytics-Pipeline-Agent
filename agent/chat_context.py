"""Build a bounded, privacy-aware context for dataset chat."""
from __future__ import annotations

import csv
import json
import math
import re
import threading
import tempfile
import time
from pathlib import Path
from typing import Any

import duckdb

from .config import duckdb_connection_config, effective_duckdb_memory_limit
from .relational_analytics import _parquet_files
from src.analytics_guardrails import classify_column_role

MAX_CONTEXT_TOKENS = 1400
MAX_CONTEXT_CHARS = MAX_CONTEXT_TOKENS * 4 - 64
MAX_SAMPLE_ROWS = 10
ASK_AI_DETERMINISTIC_QUERY_TIMEOUT_SECONDS = 6.0

_REAL_DUCKDB_CONNECT = duckdb.connect
_AST_CON_LOCK = threading.RLock()
_AST_CON: duckdb.DuckDBPyConnection | None = None


def _serialize_sql_ast(sql: str) -> dict[str, Any]:
    global _AST_CON
    with _AST_CON_LOCK:
        if _AST_CON is None:
            _AST_CON = _REAL_DUCKDB_CONNECT(database=":memory:")
        try:
            serialized = _AST_CON.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
        except duckdb.Error:
            try:
                _AST_CON.close()
            except Exception:
                pass
            _AST_CON = _REAL_DUCKDB_CONNECT(database=":memory:")
            serialized = _AST_CON.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
    return json.loads(serialized)

_RUN_DUCKDB_CONNECTIONS_LOCK = threading.Lock()
_RUN_DUCKDB_CONNECTIONS: dict[int, tuple[str, Any]] = {}


def _register_run_duckdb_connection(run_scope: str, connection: Any) -> None:
    with _RUN_DUCKDB_CONNECTIONS_LOCK:
        _RUN_DUCKDB_CONNECTIONS[id(connection)] = (str(run_scope), connection)


def _unregister_run_duckdb_connection(connection: Any) -> None:
    with _RUN_DUCKDB_CONNECTIONS_LOCK:
        _RUN_DUCKDB_CONNECTIONS.pop(id(connection), None)


def close_run_duckdb_connections(run_id: str, run_dir: Path | None = None) -> int:
    """Close any tracked open DuckDB connections referencing a run before deletion."""
    needles = {str(run_id)}
    if run_dir is not None:
        needles.add(str(run_dir))
        try:
            needles.add(str(run_dir.resolve()))
        except OSError:
            pass
    to_close: list[tuple[int, Any]] = []
    with _RUN_DUCKDB_CONNECTIONS_LOCK:
        for conn_id, (scope, conn) in list(_RUN_DUCKDB_CONNECTIONS.items()):
            if any(needle and needle in scope for needle in needles):
                to_close.append((conn_id, conn))
        for conn_id, _ in to_close:
            _RUN_DUCKDB_CONNECTIONS.pop(conn_id, None)
    closed = 0
    for _, conn in to_close:
        try:
            conn.close()
            closed += 1
        except Exception:
            pass
    return closed
SENSITIVE_NAME_TERMS = (
    "email", "phone", "address", "first_name", "last_name", "customer_name",
    "full_name", "comment", "review_text", "password", "token",
    "ssn", "passport", "birth", "latitude", "longitude", "geolocation",
)
IDENTIFIER_NAME = re.compile(r"(^|_)(id|key|uuid|guid|zip|postal|prefix|phone|email)(_|$)|(?:id|key)$", re.I)
NUMERIC_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL", "REAL")
MAX_CATEGORICAL_CARDINALITY = 50
_VARIATION_QUESTION = re.compile(
    r"\bhow\s+does\s+(?P<metric>.+?)\s+vary\s+by\s+(?P<dimension>[^?!.]+?)\s*[?!.]*$",
    re.IGNORECASE,
)
_MONETARY_COLUMN_TERMS = frozenset({
    "revenue", "sales", "gmv", "price", "payment", "freight", "cost", "amount",
    "spend", "profit", "fee", "fees", "charge", "charges", "balance", "income", "expense",
})
_NON_MONETARY_COLUMN_TERMS = frozenset({
    "count", "counts", "order", "orders", "record", "records", "row", "rows", "seller", "sellers",
    "customer", "customers", "review", "score", "rating", "day", "days", "duration", "time", "age",
    "quantity", "qty", "unit", "units", "share", "rate", "ratio", "percent", "percentage", "pct",
    "rank", "index", "frequency", "freq", "tenure", "recency", "sequence", "sequential",
})


def _qi(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _ql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sensitive(name: str) -> bool:
    folded = name.casefold()
    return any(term in folded for term in SENSITIVE_NAME_TERMS)


def _column_unit_class(name: str, dtype: str = "") -> str:
    """Classify output units from canonical column semantics, never inventing currency."""
    from .unit_semantics import canonical_unit_for_column

    unit = canonical_unit_for_column(name, dtype=dtype or "DOUBLE", for_semantic_column_profile=True)
    if unit in {"score", None}:
        tokens = set(re.findall(r"[a-z0-9]+", str(name).casefold()))
        if tokens & _MONETARY_COLUMN_TERMS:
            return "currency"
        if any(marker in str(dtype).upper() for marker in NUMERIC_TYPES):
            return "number"
        return "text"
    if unit == "monetary_unspecified":
        return "monetary_unspecified"
    if unit and unit.startswith("currency"):
        return "currency"
    return str(unit)


def _output_unit_class(
    column_name: str,
    *,
    column_units: dict[str, Any] | None = None,
    source_column: str | None = None,
) -> str:
    """Resolve an output alias's unit while keeping non-monetary aliases unitless."""
    alias_unit = _column_unit_class(column_name)
    alias_tokens = set(re.findall(r"[a-z0-9]+", column_name.casefold()))
    supplied = None
    if isinstance(column_units, dict):
        supplied = next(
            (str(value).casefold() for key, value in column_units.items() if str(key).casefold() == column_name.casefold()),
            None,
        )
    source_unit = _column_unit_class(source_column or "") if source_column else ""
    if alias_unit in {"percent", "ratio", "seconds", "minutes", "hours", "days", "months", "milliseconds", "duration"}:
        return alias_unit
    if alias_unit == "count":
        if source_unit == "currency" and "value" in alias_tokens:
            return "currency"
        return alias_unit
    if alias_unit == "number" and re.search(
        r"\b(review|score|rating|day|days|duration|time|share|rate|ratio|percent|pct|count|orders?|records?|rows?|customers?|sellers?)\b",
        column_name.casefold(),
    ):
        return alias_unit
    if supplied in {"count", "percent", "ratio", "seconds", "minutes", "hours", "days", "months", "duration", "text", "monetary_unspecified"}:
        return supplied
    if supplied == "number":
        if source_unit in {"currency", "monetary_unspecified"} or source_unit.startswith("currency:"):
            return source_unit
        if not source_column and (alias_unit in {"currency", "monetary_unspecified"} or alias_unit.startswith("currency:")):
            return alias_unit
        return supplied
    if (alias_unit == "currency" or supplied == "currency" or source_unit == "currency") and source_unit != "number":
        return "currency"
    if source_unit == "monetary_unspecified" and alias_unit == "monetary_unspecified":
        return "monetary_unspecified"
    return alias_unit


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
_BLOCKED_SQL_FUNCTIONS = {
    "READ_CSV", "READ_CSV_AUTO", "READ_PARQUET", "PARQUET_SCAN", "READ_JSON",
    "READ_JSON_AUTO", "READ_BLOB", "READ_TEXT", "GLOB", "QUERY", "QUERY_TABLE",
    "SQLITE_SCAN", "POSTGRES_SCAN", "MYSQL_SCAN", "ICEBERG_SCAN", "DELTA_SCAN",
    "INSTALL", "LOAD", "ATTACH", "DETACH", "PRAGMA", "EXPORT_DATABASE", "IMPORT_DATABASE", "CALL",
    "NEXTVAL", "SETSEED",
}
_FUNCTION_FROM_KEYWORDS = {"EXTRACT", "SUBSTRING", "TRIM"}


def _sql_relation_keyword_positions(tokens: list[re.Match[str]]) -> set[int]:
    """Locate relation clauses while ignoring FROM syntax inside DuckDB functions."""
    positions: set[int] = set()
    function_stack: list[str | None] = []
    for index, token in enumerate(tokens):
        text = token.group(0)
        if text == "(":
            previous = tokens[index - 1] if index else None
            function_name = previous.group("word").upper() if previous is not None and previous.lastgroup == "word" else None
            function_stack.append(function_name)
            continue
        if text == ")":
            if function_stack:
                function_stack.pop()
            continue
        if token.lastgroup == "word" and token.group("word").upper() in {"FROM", "JOIN"}:
            if not any(name in _FUNCTION_FROM_KEYWORDS for name in function_stack):
                positions.add(index)
    return positions


_JOIN_REF_BLOCKED = {"CROSS", "NATURAL", "POSITIONAL"}
_MAX_ANALYTICAL_JOINS = 4


def _ast_condition_has_column_ref(node: Any) -> bool:
    if isinstance(node, dict):
        if node.get("type") == "COLUMN_REF" or node.get("class") == "COLUMN_REF":
            return True
        return any(_ast_condition_has_column_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_ast_condition_has_column_ref(v) for v in node)
    return False


def _collect_relation_aliases(node: Any) -> set[str]:
    """Collect effective table aliases exposed by a FROM/JOIN relation subtree."""
    if not isinstance(node, dict):
        return set()
    ntype = str(node.get("type") or "").upper()
    if ntype == "JOIN":
        return _collect_relation_aliases(node.get("left")) | _collect_relation_aliases(node.get("right"))
    alias = str(node.get("alias") or "").strip()
    if alias:
        return {alias.casefold()}
    tname = str(node.get("table_name") or "").strip()
    if tname:
        return {tname.casefold()}
    return set()


_SAFE_JOIN_KEY_FUNCTIONS = {
    "trim", "btrim", "ltrim", "rtrim", "lower", "upper",
    "cast", "try_cast", "nullif", "coalesce", "regexp_replace", "regexp_full_match",
}


def _extract_column_ref(node: Any) -> tuple[str | None, str] | None:
    """Return ``(table_alias_or_none, column_name)`` from a COLUMN_REF or safe key-normalization wrapper."""
    if not isinstance(node, dict):
        return None
    ntype = str(node.get("type") or "").upper()
    nclass = str(node.get("class") or "").upper()
    if ntype == "COLUMN_REF" or nclass == "COLUMN_REF":
        names = [str(part).strip() for part in (node.get("column_names") or []) if str(part).strip()]
        if len(names) >= 2:
            return names[-2].casefold(), names[-1].casefold()
        if len(names) == 1:
            return None, names[0].casefold()
        return None
    if ntype in {"OPERATOR_CAST", "CAST", "OPERATOR_TRY_CAST"} and isinstance(node.get("child"), dict):
        return _extract_column_ref(node["child"])
    if ntype == "CASE_EXPR" or nclass == "CASE":
        checks = node.get("case_checks") or []
        else_expr = node.get("else_expr")
        if not checks or not isinstance(else_expr, dict):
            return None
        refs: list[tuple[str | None, str]] = []
        for chk in checks:
            if not isinstance(chk, dict):
                return None
            wref = _extract_column_ref(chk.get("when_expr"))
            tref = _extract_column_ref(chk.get("then_expr"))
            if wref is None or tref is None:
                return None
            refs.extend([wref, tref])
        eref = _extract_column_ref(else_expr)
        if eref is None:
            return None
        refs.append(eref)
        if refs and len(set(refs)) == 1:
            return refs[0]
        return None
    if (
        ntype == "OPERATOR_COALESCE"
        or (
            (ntype == "FUNCTION" or nclass == "FUNCTION")
            and str(node.get("function_name") or "").strip().casefold() in _SAFE_JOIN_KEY_FUNCTIONS
        )
    ):
        children = node.get("children") or []
        if children:
            col_refs: list[tuple[str | None, str]] = []
            for child in children:
                cref = _extract_column_ref(child)
                if cref is not None:
                    col_refs.append(cref)
                    continue
                is_const, _ = _constant_eval(child)
                if not is_const:
                    return None
            if col_refs and len(set(col_refs)) == 1:
                return col_refs[0]
    return None


def _constant_eval(node: Any) -> tuple[bool, Any]:
    if not isinstance(node, dict):
        return False, None
    ntype = str(node.get("type") or "").upper()
    nclass = str(node.get("class") or "").upper()
    if ntype == "VALUE_CONSTANT" or nclass == "CONSTANT":
        val = node.get("value")
        if isinstance(val, dict):
            if val.get("is_null"):
                return True, None
            return True, val.get("value")
        return True, val
    return False, None


def _is_constant_or_self_tautology(node: Any) -> bool:
    """Return True if a predicate node or comparison evaluates identically on constants or self-columns."""
    if not isinstance(node, dict):
        return True
    ntype = str(node.get("type") or "").upper()
    if not _ast_condition_has_column_ref(node):
        return True
    if ntype in {"CONJUNCTION_OR", "CONJUNCTION_AND"}:
        children = node.get("children") or []
        return any(_is_constant_or_self_tautology(child) for child in children)
    if ntype == "COMPARE_EQUAL":
        left = node.get("left")
        right = node.get("right")
        l_col = _extract_column_ref(left)
        r_col = _extract_column_ref(right)
        if l_col is not None and r_col is not None:
            l_tbl, _ = l_col
            r_tbl, _ = r_col
            if l_tbl is None or r_tbl is None or l_tbl == r_tbl:
                return True
        l_is_const, l_val = _constant_eval(left)
        r_is_const, r_val = _constant_eval(right)
        if l_is_const and r_is_const:
            return l_val == r_val
    return False


def _has_cross_relation_equi_pair(
    node: Any,
    left_aliases: set[str],
    right_aliases: set[str],
) -> bool:
    """Return True only when predicate contains a non-tautological cross-relation equality key pair."""
    if not isinstance(node, dict):
        return False
    ntype = str(node.get("type") or "").upper()
    if ntype == "CONJUNCTION_OR":
        children = node.get("children") or []
        return bool(children) and all(
            not _is_constant_or_self_tautology(child)
            and _has_cross_relation_equi_pair(child, left_aliases, right_aliases)
            for child in children
        )
    if ntype == "CONJUNCTION_AND":
        children = node.get("children") or []
        if not children or any(_is_constant_or_self_tautology(child) for child in children):
            return False
        return any(
            _has_cross_relation_equi_pair(child, left_aliases, right_aliases)
            for child in children
        )
    if ntype == "COMPARE_EQUAL":
        l_col = _extract_column_ref(node.get("left"))
        r_col = _extract_column_ref(node.get("right"))
        if l_col is None or r_col is None:
            return False
        l_tbl, _ = l_col
        r_tbl, _ = r_col
        if not l_tbl or not r_tbl or l_tbl == r_tbl:
            return False
        if left_aliases and right_aliases:
            return (
                (l_tbl in left_aliases and r_tbl in right_aliases)
                or (l_tbl in right_aliases and r_tbl in left_aliases)
            )
        return True
    return False


def _ast_condition_is_tautology(
    node: Any,
    *,
    left_aliases: set[str] | None = None,
    right_aliases: set[str] | None = None,
) -> bool:
    """Return True if a JOIN ON expression is a constant/self tautology or lacks cross-relation equality."""
    if _is_constant_or_self_tautology(node):
        return True
    if not _has_cross_relation_equi_pair(node, left_aliases or set(), right_aliases or set()):
        return True
    return False


def _validate_ast_joins(ast_doc: Any) -> None:
    """Reject Cartesian/CROSS/NATURAL joins, tautological/self-column predicates, and >4 JOINs."""
    join_count = 0

    def _walk(node: Any) -> None:
        nonlocal join_count
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        ntype = str(node.get("type") or "").upper()
        if ntype == "CROSS_PRODUCT":
            raise ValueError("CROSS JOIN and Cartesian products are not allowed in analytical queries.")
        if ntype == "JOIN":
            ref_type = str(node.get("ref_type") or "").upper()
            join_type = str(node.get("join_type") or "").upper()
            if ref_type in _JOIN_REF_BLOCKED or join_type == "CROSS":
                raise ValueError(f"{ref_type or join_type} JOIN is not allowed in analytical queries.")
            join_count += 1
            if join_count > _MAX_ANALYTICAL_JOINS:
                raise ValueError(f"Analytical queries may include at most {_MAX_ANALYTICAL_JOINS} JOIN clauses.")
            condition = node.get("condition")
            using_cols = node.get("using_columns") or []
            left_aliases = _collect_relation_aliases(node.get("left"))
            right_aliases = _collect_relation_aliases(node.get("right"))
            if not using_cols and _ast_condition_is_tautology(
                condition, left_aliases=left_aliases, right_aliases=right_aliases
            ):
                raise ValueError(
                    "Each JOIN must specify a valid non-tautological cross-relation key equality "
                    "(e.g. ON a.id = b.id; self-column joins like a.id = a.id and OR tautologies are blocked)."
                )
        for value in node.values():
            if isinstance(value, (dict, list)):
                _walk(value)

    _walk(ast_doc)


def validate_read_only_analytical_sql(
    sql: str,
    table_name: str = "active_dataset",
    *,
    allowed_tables: list[str] | set[str] | None = None,
) -> str:
    """Reject non-SELECT SQL and any relation outside the active in-memory view."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("LLM did not provide an analytical SQL query.")
    fenced = re.search(r"```(?:sql|duckdb)?\s*([\s\S]*?)\s*```", sql, re.IGNORECASE)
    if fenced:
        sql = fenced.group(1)
    else:
        sql = re.sub(r"^\s*```(?:sql|duckdb)?\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```\s*$", "", sql)
    sql = _SQL_TOKEN.sub(
        lambda match: " " if match.lastgroup in {"line_comment", "block_comment"} else match.group(0),
        sql,
    ).strip()
    while sql.endswith(";"):
        sql = sql[:-1].rstrip()
    tokens = [
        match for match in _SQL_TOKEN.finditer(sql)
        if match.lastgroup not in {"line_comment", "block_comment"}
    ]
    semicolons = [match for match in tokens if match.group(0) == ";"]
    if not tokens or semicolons:
        raise ValueError("Only one read-only SQL statement is allowed.")

    words = [
        match.group("word").upper()
        for match in tokens
        if match.lastgroup == "word"
    ]
    if not words or words[0] not in {"SELECT", "WITH"}:
        raise ValueError("Only SELECT or WITH ... SELECT statements are allowed. Never use DESCRIBE, SHOW, PRAGMA, EXPLAIN, or DDL/DML.")
    try:
        parsed_statements = duckdb.extract_statements(sql)
    except duckdb.Error as exc:
        raise ValueError(f"The analytical query has a parser error: {exc}") from exc
    if len(parsed_statements) != 1 or parsed_statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only one read-only SELECT statement is allowed.")

    for index, match in enumerate(tokens[:-1]):
        if match.lastgroup != "word":
            continue
        word = match.group("word").upper()
        if (
            (
                word in _BLOCKED_SQL_FUNCTIONS
                or word.startswith(("READ_CSV", "READ_PARQUET", "READ_JSON", "HTTP"))
                or word.startswith(("READ_", "WRITE_", "HTTP_", "FTP_", "S3_", "AZURE_", "GCS_"))
                or word.endswith("_SCAN")
            )
            and tokens[index + 1].group(0) == "("
        ):
            raise ValueError("External file and database-reading functions are not allowed.")
    cte_names: set[str] = set()
    cte_pattern = re.compile(
        r"""(?:\bWITH\b|,)\s*(?:RECURSIVE\s+)?(?:"((?:""|[^"])*)"|([A-Za-z_][A-Za-z0-9_$]*))"""
        r"""\s*(?:\([^)]*\))?\s+AS\s*\(""",
        re.IGNORECASE,
    )
    for match in cte_pattern.finditer(sql):
        cte_names.add((match.group(1).replace('""', '"') if match.group(1) is not None else match.group(2)).casefold())
    data_tables = {str(name).casefold() for name in (allowed_tables or {table_name})}
    if not data_tables or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in data_tables):
        raise ValueError("The active run's dataset catalog is invalid.")
    if data_tables & cte_names:
        raise ValueError("A CTE cannot shadow a run dataset table.")

    allowed_relations = {*data_tables, *cte_names}
    dataset_table_seen = False
    relation_positions = _sql_relation_keyword_positions(tokens)
    for index, match in enumerate(tokens[:-1]):
        if index not in relation_positions:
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
        if relation.upper() in {"INFORMATION_SCHEMA", "PG_CATALOG"} or relation.upper().startswith("DUCKDB_"):
            raise ValueError("System catalog relations are not allowed.")
        if relation.casefold() in data_tables:
            dataset_table_seen = True
        if index + 2 < len(tokens) and tokens[index + 2].group(0) == ".":
            raise ValueError("Qualified relations are not allowed.")
    if not dataset_table_seen:
        raise ValueError("The analytical query must read a table from the active run's dataset catalog.")

    depth = 0
    active_from_depths: set[int] = set()
    from_clause_end = {
        "WHERE", "GROUP", "ORDER", "HAVING", "QUALIFY", "LIMIT", "OFFSET",
        "FETCH", "UNION", "EXCEPT", "INTERSECT", "WINDOW", "RETURNING",
    }
    for token_index, token in enumerate(tokens):
        if token.group(0) == "(":
            depth += 1
            continue
        if token.group(0) == ")":
            active_from_depths.discard(depth)
            depth = max(0, depth - 1)
            continue
        if token.lastgroup == "word":
            word = token.group("word").upper()
            if word == "FROM" and token_index in relation_positions:
                active_from_depths.add(depth)
            elif word in from_clause_end:
                active_from_depths.discard(depth)
        elif token.group(0) == "," and depth in active_from_depths:
            raise ValueError("Comma-separated relations are not allowed in analytical queries.")

    # AST check via DuckDB parser guarantees Cartesian/CROSS/tautology joins and nested CTE abuse are blocked.
    try:
        ast_doc = _serialize_sql_ast(sql)
    except duckdb.Error as exc:
        raise ValueError(f"The analytical query has a parser error: {exc}") from exc
    if ast_doc.get("error"):
        raise ValueError(f"The analytical query has a parser error: {ast_doc.get('error_message') or 'invalid SQL'}")
    stmts = ast_doc.get("statements") or []
    if len(stmts) != 1 or (stmts[0].get("node") or {}).get("type") not in {"SELECT_NODE", "SET_OPERATION_NODE", "CTE_NODE"}:
        raise ValueError("Only one read-only SELECT statement is allowed.")
    _validate_ast_joins(stmts[0])

    return sql.strip()


def execute_read_only_analytical_query(
    parquet_path: str | Path | dict[str, str | Path],
    sql: str,
    *,
    timeout_seconds: float = ASK_AI_DETERMINISTIC_QUERY_TIMEOUT_SECONDS,
    row_limit: int = 50,
    columns: list[dict[str, str]] | None = None,
    table_schemas: list[dict[str, Any]] | None = None,
    active_dataset_where: str | None = None,
) -> dict[str, Any]:
    """Execute a validated query over projected, run-local snapshots under one deadline."""
    sources = dict(parquet_path) if isinstance(parquet_path, dict) else {"active_dataset": parquet_path}
    primary = sources.get("active_dataset")
    if primary is None:
        raise FileNotFoundError("The active run's analytics data file is unavailable.")
    resolved_sources: dict[str, Path] = {}
    source_root = Path(primary).resolve().parent
    for table_name, raw_path in sources.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(table_name)):
            raise ValueError("The active run's dataset catalog contains an invalid table name.")
        candidate = Path(raw_path)
        if candidate.is_symlink() or not candidate.is_file() or candidate.suffix.casefold() not in {".parquet", ".csv"}:
            raise FileNotFoundError("A cleaned table in the active run is unavailable.")
        resolved = candidate.resolve()
        if source_root not in resolved.parents:
            raise FileNotFoundError("A cleaned table is outside the active run directory.")
        resolved_sources[str(table_name)] = resolved
    source_names = set(resolved_sources)
    schemas_by_name = {str(item.get("name")): item for item in (table_schemas or []) if isinstance(item, dict)}
    statement = validate_read_only_analytical_sql(sql, allowed_tables=source_names)
    sql_tokens = [match for match in _SQL_TOKEN.finditer(statement) if match.lastgroup not in {"line_comment", "block_comment"}]
    relation_names: set[str] = set()
    relation_positions = _sql_relation_keyword_positions(sql_tokens)
    for index, token in enumerate(sql_tokens[:-1]):
        if index in relation_positions:
            relation = sql_tokens[index + 1]
            relation_name = relation.group("word") if relation.lastgroup == "word" else relation.group(0)[1:-1].replace('""', '"') if relation.lastgroup == "quoted" else ""
            if relation_name.casefold() in {name.casefold() for name in source_names}:
                relation_names.add(relation_name.casefold())
    star_projection = any(
        token.group(0) == "*" and index > 0
        and (
            sql_tokens[index - 1].group("word").upper() in {"SELECT", "DISTINCT", "ALL"}
            if sql_tokens[index - 1].lastgroup == "word"
            else sql_tokens[index - 1].group(0) in {",", "."}
        )
        for index, token in enumerate(sql_tokens)
    )
    referenced_tokens = {
        (token.group(0)[1:-1].replace('""', '"') if token.lastgroup == "quoted" else token.group("word")).casefold()
        for token in sql_tokens if token.lastgroup in {"quoted", "word"}
    }
    timeout_seconds = max(0.001, float(timeout_seconds))
    deadline = time.monotonic() + timeout_seconds
    timed_out = threading.Event()
    connection_holder: list[Any] = []

    def interrupt_query() -> None:
        timed_out.set()
        if connection_holder:
            try:
                connection_holder[0].interrupt()
            except duckdb.Error:
                pass

    timer = threading.Timer(timeout_seconds, interrupt_query)
    temp_root = tempfile.TemporaryDirectory(prefix="datapilot-ask-")
    connection = None

    def check_deadline(stage: str) -> None:
        if timed_out.is_set():
            raise TimeoutError(f"Ask AI exceeded its {timeout_seconds:g}s query deadline during {stage}.")
        if time.monotonic() >= deadline:
            interrupt_query()
            raise TimeoutError(f"Ask AI exceeded its {timeout_seconds:g}s query deadline during {stage}.")

    try:
        timer.start()
        database_path = Path(temp_root.name) / "ask-session.duckdb"
        connection = duckdb.connect(database=str(database_path))
        _register_run_duckdb_connection(str(source_root), connection)
        connection_holder.append(connection)
        check_deadline("session startup")
        spill_directory = Path(temp_root.name) / "spill"
        spill_directory.mkdir(parents=True, exist_ok=True)
        duck_cfg = duckdb_connection_config(temp_directory=spill_directory)
        connection.execute(f"SET memory_limit={_ql(duck_cfg['memory_limit'])}")
        connection.execute(f"SET temp_directory={_ql(duck_cfg['temp_directory'])}")
        connection.execute("SET TimeZone = 'UTC'")
        folded_schema_lookup = {name.casefold(): item for name, item in schemas_by_name.items()}
        schema_lookup = {
            name.casefold(): (
                columns if name.casefold() == "active_dataset" and columns is not None
                else folded_schema_lookup.get(name.casefold(), {}).get("columns")
            )
            for name in resolved_sources
        }
        for source_index, (table_name, source_path) in enumerate(resolved_sources.items()):
            check_deadline("schema setup")
            if table_name.casefold() not in relation_names:
                continue
            reader = (
                f"read_parquet({_ql(source_path.as_posix())})"
                if source_path.suffix.casefold() == ".parquet"
                else f"read_csv_auto({_ql(source_path.as_posix())}, sample_size=20480)"
            )
            allowed = schema_lookup.get(table_name.casefold())
            if allowed is not None:
                verified = [
                    {"name": str(column["name"]), "type": str(column.get("type") or "UNKNOWN").upper()}
                    for column in allowed
                    if isinstance(column, dict) and column.get("name")
                ]
            else:
                verified = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in connection.execute(
                    f"DESCRIBE SELECT * FROM {reader}"
                ).fetchall()]
                check_deadline("schema setup")
            if not verified:
                raise ValueError(f"The analytical query schema for {table_name} has no user-visible columns.")
            if star_projection:
                selected = verified
            else:
                selected = [column for column in verified if column["name"].casefold() in referenced_tokens]
                if not selected:
                    selected = verified[:1]
            apply_active_filter = bool(active_dataset_where and table_name.casefold() in {"active_dataset", "master_analytics"})
            if apply_active_filter:
                available_cols = {column["name"].casefold(): column["name"] for column in verified}
                filter_col_match = re.search(r'"([^"]+)"', active_dataset_where or "")
                filter_col_name = filter_col_match.group(1) if filter_col_match else None
                if filter_col_name and filter_col_name.casefold() in available_cols:
                    projection_cols = list(selected)
                    if not any(c["name"].casefold() == filter_col_name.casefold() for c in projection_cols):
                        projection_cols.append({"name": available_cols[filter_col_name.casefold()], "type": "VARCHAR"})
                    raw_projection = ", ".join(_qi(column["name"]) for column in projection_cols)
                    selected_projection = ", ".join(_qi(column["name"]) for column in selected)
                    connection.execute(f"CREATE TEMP VIEW {_qi(table_name)} AS SELECT * FROM {reader}")
                    snapshot_name = f"_ask_snapshot_{source_index}"
                    connection.execute(
                        f"CREATE TEMP TABLE {_qi(snapshot_name)} AS "
                        f"SELECT {selected_projection} FROM (SELECT {raw_projection} FROM {_qi(table_name)} WHERE {active_dataset_where}) _filtered_src"
                    )
                else:
                    apply_active_filter = False
            if not apply_active_filter:
                projection = ", ".join(_qi(column["name"]) for column in selected)
                connection.execute(f"CREATE TEMP VIEW {_qi(table_name)} AS SELECT * FROM {reader}")
                snapshot_name = f"_ask_snapshot_{source_index}"
                connection.execute(
                    f"CREATE TEMP TABLE {_qi(snapshot_name)} AS SELECT {projection} FROM {_qi(table_name)}"
                )
            connection.execute(f"DROP VIEW {_qi(table_name)}")
            connection.execute(
                f"CREATE TEMP VIEW {_qi(table_name)} AS SELECT * FROM {_qi(snapshot_name)}"
            )
            check_deadline("table snapshot setup")
        connection.execute("SET enable_external_access=false")
        connection.execute(f"SET memory_limit={_ql(duck_cfg['memory_limit'])}")
        connection.execute("SET preserve_insertion_order=false")
        connection.execute("SET threads=2")
        connection.execute("SET lock_configuration=true")
        check_deadline("session setup")
        capped_limit = max(1, min(int(row_limit), 500))
        cursor = connection.execute(
            f"SELECT * FROM ({statement}) AS _ask_result LIMIT {capped_limit}"
        )
        check_deadline("query execution")
        columns = [str(column[0]) for column in cursor.description or []]
        identifier_pattern = re.compile(
            r"(?:^|[^a-z0-9])(?:id|identifier|uuid|guid|key|sku|code|reference|ref|number)(?:$|[^a-z0-9])",
            re.I,
        )
        rows = []
        for raw_row in cursor.fetchall():
            check_deadline("result materialization")
            result_row: dict[str, Any] = {}
            for name, value in zip(columns, raw_row):
                if (identifier_pattern.search(name) and isinstance(value, (int, float))
                        and not isinstance(value, bool) and math.isfinite(float(value)) and float(value).is_integer()):
                    result_row[name] = str(int(value))
                elif identifier_pattern.search(name) and isinstance(value, str) and re.fullmatch(r"-?\d+\.0+", value.strip()):
                    result_row[name] = value.strip().split(".")[0]          # "18102.0" -> "18102"
                else:
                    result_row[name] = _json_value(value)
            rows.append(result_row)
        return {
            "columns": columns,
            "rows": rows,
            "truncated": len(rows) >= capped_limit,
        }
    except duckdb.Error as exc:
        if timed_out.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"Ask AI exceeded its {timeout_seconds:g}s query deadline during setup or execution.") from exc
        raise
    finally:
        timer.cancel()
        if connection is not None:
            _unregister_run_duckdb_connection(connection)
            connection.close()
        temp_root.cleanup()


_SQL_INTERNAL_PREFIXES = ("__", "_source_", "_agent_")

_MEASURE_SYNONYM_PATTERNS: list[tuple[re.Pattern[str], tuple[str, ...]]] = [
    (re.compile(r"\b(revenue|sales|gmv|turnover|income|bookings|arr|mrr|billings)\b"), ("revenue", "sales", "gmv", "amount", "total", "mrr", "arr", "value")),
    (re.compile(r"\b(profit|margin|ebitda|earnings|net_income)\b"), ("profit", "margin", "ebitda", "income", "net")),
    (re.compile(r"\b(cost|expense|cogs|spend|freight|shipping|discount)\b"), ("cost", "expense", "spend", "freight", "shipping", "discount")),
    (re.compile(r"\b(quantity|units|qty|volume|items)\b"), ("quantity", "qty", "units", "volume", "count")),
    (re.compile(r"\b(price|rate|fee|fare|charge|salary|wage)\b"), ("price", "rate", "charge", "salary", "fee")),
]

_DIM_SYNONYM_PATTERNS: list[tuple[re.Pattern[str], tuple[str, ...]]] = [
    (re.compile(r"\b(countr(?:y|ies)|nation|market)\b"), ("country", "nation", "market")),
    (re.compile(r"\b(region|territory|state|province|area|zone)\b"), ("region", "state", "territory", "zone", "area")),
    (re.compile(r"\b(cit(?:y|ies)|town|branch|location|store)\b"), ("city", "location", "branch", "store")),
    (re.compile(r"\b(categor(?:y|ies)|segment|group|department|division|line)\b"), ("category", "segment", "department", "division", "line", "type")),
    (re.compile(r"\b(product|products|item|items|sku|description|merchandise)\b"), ("product", "description", "item", "title", "service", "sku")),
    (re.compile(r"\b(customer|customers|client|clients|account|accounts|user|users|member|members|patient|patients|buyer|buyers)\b"), ("customer", "client", "account", "user", "member", "patient", "buyer")),
    (re.compile(r"\b(channel|source|medium|campaign|platform|device)\b"), ("channel", "source", "platform", "device", "campaign")),
    (re.compile(r"\b(plan|contract|tier|subscription|package|payment)\b"), ("plan", "contract", "tier", "payment", "method")),
    (re.compile(r"\b(status|state|outcome|churn|attrition)\b"), ("status", "state", "churn", "outcome")),
]

_STOP_FILTER_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which", "where", "when",
    "show", "give", "list", "find", "tell", "how", "many", "much", "top", "bottom", "by",
    "all", "total", "average", "avg", "sum", "mean", "median", "revenue", "sales", "month",
    "monthly", "year", "yearly", "trend", "data", "dataset", "rate", "share", "percent",
}


def _planner_is_internal(name: str) -> bool:
    s = str(name or "").strip()
    lower = s.lower()
    if not s or lower.startswith("_") or any(lower.startswith(p) for p in _SQL_INTERNAL_PREFIXES):
        return True
    try:
        from src.analytics_guardrails import is_internal_column
        return bool(is_internal_column(s))
    except Exception:
        return False


def _planner_role(col_name: str, col_meta: dict[str, Any]) -> str:
    role = str(col_meta.get("role") or "").strip().lower()
    if role:
        return role
    try:
        from src.analytics_guardrails import classify_column_role
        return str(classify_column_role(col_name) or "").lower()
    except Exception:
        return ""


def _q_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _q_lit(val: Any) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def _norm_tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+", str(text or "").lower())
    out: set[str] = set()
    for tok in raw:
        out.add(tok)
        if len(tok) > 4 and tok.endswith("ies"):
            out.add(tok[:-3] + "y")
        elif len(tok) > 3 and tok.endswith("s"):
            out.add(tok[:-1])
    return out


_FUZZY_STOPWORDS = frozenset({
    "which", "what", "when", "where", "with", "from", "have", "produced", "generate", "generated",
    "least", "most", "highest", "lowest", "best", "worst", "top", "bottom", "largest", "smallest",
    "year", "month", "quarter", "week", "daily", "during", "over", "time", "show", "give", "list",
    "compare", "across", "average", "total", "mean", "many", "much", "their", "this", "that", "there",
    "revenue", "sales", "amount", "profit", "price", "value", "orders", "records", "count",
})


def _extract_year_filters(q_lower: str) -> list[int]:
    """Extract explicit 4-digit year filters like 'in the year 2011' or 'in 2011'."""
    years: list[int] = []
    for m in re.finditer(r"\b(?:in\s+(?:the\s+)?year|for\s+(?:the\s+)?year|during(?:\s+the\s+year)?|year|in|for|during)\s+((?:19|20)\d{2})\b", q_lower):
        yr = int(m.group(1))
        if yr not in years:
            years.append(yr)
    return years


def missing_schema_capability(
    question: str,
    columns: list[dict[str, Any]],
    *,
    table_schemas: list[dict[str, Any]] | None = None,
    has_forecast: bool = False,
    categorical_samples: dict[str, Any] | None = None,
    known_values: set[str] | list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Return the semantic input missing for a requested analysis, if any."""
    folded = str(question or "").casefold()
    catalog_columns = [
        column
        for table in (table_schemas or [])
        if isinstance(table, dict)
        for column in (table.get("columns") or [])
        if isinstance(column, dict)
    ]
    visible_columns = catalog_columns or [column for column in columns if isinstance(column, dict)]
    names = [
        re.sub(r"[^a-z0-9]+", " ", str(column.get("name") or "").casefold()).strip()
        for column in visible_columns
    ]
    known_identifiers = set(names)
    known_identifiers.update(
        re.sub(r"[^a-z0-9]+", " ", str(table.get("name") or "").casefold()).strip()
        for table in (table_schemas or []) if isinstance(table, dict)
    )
    for name in list(known_identifiers):
        if name.endswith("ies") and len(name) > 4:
            known_identifiers.add(name[:-3] + "y")
        elif name.endswith("s") and not name.endswith("ss") and len(name) > 3:
            known_identifiers.add(name[:-1])
        else:
            known_identifiers.add(name + "s")
    if any("categor" in n for n in names):
        known_identifiers.update({
            "product category",
            "product categories",
            "product category name",
            "product category name english",
            "category",
        })
    if any("payment" in n for n in names):
        known_identifiers.update({
            "payment method",
            "payment methods",
            "payment type",
            "payment types",
        })
    normalized_known_values: set[str] = set()
    if isinstance(categorical_samples, dict):
        for values in categorical_samples.values():
            if isinstance(values, (list, tuple, set)):
                for value in values:
                    norm_val = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
                    if norm_val:
                        normalized_known_values.add(norm_val)
    if known_values:
        for value in known_values:
            norm_val = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
            if norm_val:
                normalized_known_values.add(norm_val)
    for column in visible_columns:
        raw_samples = column.get("samples") if isinstance(column.get("samples"), (list, tuple)) else []
        for value in raw_samples:
            norm_val = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
            if norm_val:
                normalized_known_values.add(norm_val)

    has_payment_or_category_dim = any(
        any(tok in n for tok in ("payment", "categor")) for n in names
    )
    _column_or_metric_suffix_re = re.compile(
        r"(?:_id|_key|_code|_rate|_pct|_ratio|_score|_count|_amount|_value|_price|_cost|"
        r"_margin|_revenue|_metric|_col|_column|_field|_table|_date|_time|_timestamp|_at|_flag|_status)$",
        re.I,
    )
    for match in re.finditer(
        r"`([^`]+)`|\"([^\"]+)\"|(?<![\w])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![\w])",
        folded,
        re.IGNORECASE,
    ):
        is_quoted = bool(match.group(1) or match.group(2))
        identifier = next(group for group in match.groups() if group)
        normalized_identifier = re.sub(r"[^a-z0-9]+", " ", identifier.casefold()).strip()
        if not ("_" in identifier and normalized_identifier):
            continue
        if normalized_identifier in known_identifiers or normalized_identifier in normalized_known_values:
            continue
        if not is_quoted and has_payment_or_category_dim and not _column_or_metric_suffix_re.search(identifier):
            prefix = folded[:match.start()].rstrip()
            if not re.search(
                r"\b(?:column|field|table|sum\s+of|avg\s+of|average\s+of|mean\s+of|median\s+of|value\s+of)\s*$",
                prefix,
                re.I,
            ):
                continue
        return identifier.strip()
    if re.search(r"\b(forecast|forecasting|predict|prediction|project(?:ion)?)\b", folded):
        beyond_horizon = bool(re.search(r"\b(beyond\s+the\s+observed|next\s+year|long[-\s]*term|20\d{2})\b", folded))
        if not has_forecast or beyond_horizon:
            return "a verified forecasting model or future observed data"
    if re.search(r"\b(sentiment|sentiment\s+score|polarity)\b", folded) and not any(
        re.search(r"\b(sentiment|polarity|review\s+text|feedback\s+text)\b", name)
        for name in names
    ):
        return "review text or a sentiment column"
    if re.search(r"\b(churn|churned|attrition)\b", folded) and not any(
        re.search(r"\b(churn|churned|attrition|exited|left)\b", name) for name in names
    ):
        return "a churn or attrition outcome column"
    if re.search(r"\b(discount|markdown|rebate|coupon|promotion)\b", folded) and not any(
        re.search(r"\b(discount|markdown|rebate|coupon|promotion)\b", name) for name in names
    ):
        return "a discount or promotional pricing column"
    if re.search(r"\bages?\b", folded) and not any(re.search(r"\bage\b", name) for name in names):
        return "an age column"
    if re.search(r"\bprofit\s+margin\b", folded):
        direct = any("profit margin" in name for name in names)
        profit = any(re.search(r"\bprofit\b", name) for name in names)
        revenue = any(re.search(r"\b(revenue|sales|gmv|turnover)\b", name) for name in names)
        if not direct and not (profit and revenue):
            return "a profit-margin column, or both profit and revenue columns"
    if re.search(r"\bmarketing\s+(?:spend|cost|expense|budget)\b", folded) and not any(
        re.search(r"\b(marketing|advertising|ads?)\b", name)
        and re.search(r"\b(spend|cost|expense|budget|investment)\b", name)
        for name in names
    ):
        return "a marketing spend, cost, or budget column"
    if re.search(r"\b(revenue|sales|gmv|turnover|mrr|arr|bookings)\b", folded):
        explicit = any(re.search(r"\b(revenue|sales|gmv|turnover|mrr|arr|bookings|amount|total price|line total|payment value)\b", name) for name in names)
        quantity = any(re.fullmatch(r"(quantity|qty|units|unit qty|units sold)", name) for name in names)
        unit_price = any(re.fullmatch(r"(price|unit price|unitprice|item price|unit rate)", name) for name in names)
        if not explicit and not (quantity and unit_price):
            return "a revenue or sales column, or both quantity and unit-price columns"
    if re.search(r"\b(return|refund|cancel|cancellation|reversal)\w*\b", folded) and not any(
        re.search(r"\b(return|refund|cancel|cancellation|reversal)\w*\b", name) for name in names
    ):
        status_column_exists = any(
            re.search(r"\b(?:order\s+)?status\b|\bstate\b|\bstatus\s+code\b", name)
            or re.search(r"(?:^|_)(?:delivery|payment|order)_?status(?:_|$)", str(column.get("name") or ""), re.I)
            for column, name in zip(visible_columns, names)
        )
        explicit_catalog_reference = any(
            len(name) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", folded)
            for name in names
        )
        if not status_column_exists and not explicit_catalog_reference:
            return "a return, refund, cancellation, or reversal outcome column"
    rfm_prompt = bool(re.search(r"\b(rfm|cohort|at[- ]?risk|customer\s+(?:segment|segments|tier|tiers|value|distribution))\b", folded))
    if rfm_prompt:
        has_entity = any(
            re.search(r"\b(customer|client|account|user|patient|member)\b", name)
            or re.search(r"(?:customer|client|account|user|patient|member)(?:id|key|number)$", re.sub(r"[^a-z0-9]", "", name))
            for name in names
        )
        if not has_entity:
            return "a customer, client, account, or user identifier column"
        has_quantity = any(re.fullmatch(r"(quantity|qty|units|unit qty|units sold)", name) for name in names)
        has_unit_price = any(re.fullmatch(r"(price|unit price|unitprice|item price|unit rate)", name) for name in names)
        has_money = any(re.search(r"\b(revenue|sales|gmv|turnover|amount|total price|line total|payment value|monetary value|spend|price)\b", name) for name in names)
        has_other_numeric = any(
            re.search(r"\b(?:int|decimal|numeric|float|double|real|bigint|smallint)\b", str(column.get("type") or ""), re.I)
            and not re.fullmatch(r"(quantity|qty|units|unit qty|units sold|price|unit price|unitprice|item price|unit rate)", name)
            for column, name in zip(visible_columns, names)
        )
        if not has_money and not has_other_numeric and not (has_quantity and has_unit_price):
            return "a monetary value column, or both quantity and unit-price columns for customer value"
    if _extract_year_filters(folded) and not any(
        re.search(r"\b(date|time|timestamp|month|year)\b", name)
        or re.search(r"\b(date|time|timestamp)\b", str(column.get("type") or ""), re.I)
        for column, name in zip(visible_columns, names)
    ):
        return "a date or time column for the requested year filter"
    dimension_requirements = (
        (r"\b(countr(?:y|ies)|nation|nationality)\b", "a country or nation column", r"\b(country|nation|nationality)\b"),
        (r"\b(region|territory|state|province|area|zone)\b", "a region, state, or territory column", r"\b(region|territory|state|province|area|zone)\b"),
        (r"\b(cit(?:y|ies)|town|branch|location|store)\b", "a city, branch, location, or store column", r"\b(city|town|branch|location|store)\b"),
        (r"\b(category|categories|department|division)\b", "the requested category or department column", r"\b(categor(?:y|ies)|department|division)\b"),
        (r"\b(product|products|sku|stock\s*code|item|items|merchandise)\b", "a product, item, or SKU column", r"\b(product|item|sku|stock\s*code|description|merchandise)\b"),
        (r"\b(plan|contract|tier|subscription|package|payment)\b", "a plan, contract, or payment column", r"\b(plan|contract|tier|subscription|package|payment|methods?)\b"),
    )
    for mention_pattern, missing_label, column_pattern in dimension_requirements:
        if re.search(mention_pattern, folded) and not any(re.search(column_pattern, name) for name in names):
            if missing_label.startswith("a product") and re.search(r"\bproduct\s+categor", folded):
                continue
            return missing_label
    return None


_UNMAPPED_METRIC_CONCEPTS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"\b(?:cac|customer\s+acquisition\s+cost)\b", re.I),
        re.compile(r"\bcac\b|acquisition.*\b(?:cost|spend|expense)\b|\b(?:cost|spend|expense).*acquisition\b", re.I),
    ),
    (
        re.compile(r"\b(?:marketing\s+roi|return\s+on\s+(?:ad\s+spend|marketing(?:\s+investment)?)|roas)\b", re.I),
        re.compile(r"\b(?:roas|roi)\b|(?:marketing|advertising|ads?)\b.*\b(?:roi|return|spend|cost|budget|investment)\b", re.I),
    ),
    (
        re.compile(r"\b(?:roi|return\s+on\s+investment)\b", re.I),
        re.compile(r"\broi\b|return\s+on\s+investment", re.I),
    ),
    (
        re.compile(r"\b(?:ltv|cltv|clv|lifetime\s+value)\b", re.I),
        re.compile(r"\b(?:ltv|cltv|clv)\b|lifetime.*value|value.*lifetime", re.I),
    ),
    (
        re.compile(r"\b(?:arpu|arpa)\b", re.I),
        re.compile(r"\b(?:arpu|arpa)\b|average\s+revenue\s+per", re.I),
    ),
    (
        re.compile(r"\b(?:mrr|arr)\b", re.I),
        re.compile(r"\b(?:mrr|arr)\b|(?:monthly|annual)\s+recurring", re.I),
    ),
    (
        re.compile(r"\b(?:conversion\s+rate|cvr)\b", re.I),
        re.compile(r"\b(?:conversion|cvr|converted)\b", re.I),
    ),
    (
        re.compile(r"\b(?:ctr|click[- ]?through\s+rate)\b", re.I),
        re.compile(r"\b(?:ctr|click)\b", re.I),
    ),
    (
        re.compile(r"\b(?:cpc|cost\s+per\s+click|cpm|cpa|cpl)\b", re.I),
        re.compile(r"\b(?:cpc|cpm|cpa|cpl|clicks?|impressions?|leads?)\b", re.I),
    ),
    (
        re.compile(r"\b(?:impressions?|clicks?|pageviews?|bounce\s+rate)\b", re.I),
        re.compile(r"\b(?:impression|click|pageview|bounce)\b", re.I),
    ),
    (
        re.compile(r"\b(?:cogs|cost\s+of\s+goods(?:\s+sold)?)\b", re.I),
        re.compile(r"\b(?:cogs|cost\s+of\s+goods|unit\s+cost|product\s+cost)\b", re.I),
    ),
    (
        re.compile(r"\b(?:ebitda|ebit|gross\s+profit|net\s+profit|operating\s+profit|gross\s+margin|net\s+margin|operating\s+margin)\b", re.I),
        re.compile(r"\b(?:ebitda|ebit|profit|margin)\b", re.I),
    ),
    (
        re.compile(r"\b(?:nps|net\s+promoter(?:\s+score)?|csat)\b", re.I),
        re.compile(r"\b(?:nps|promoter|csat|satisfaction)\b", re.I),
    ),
    (
        re.compile(r"\b(?:headcount|payroll|salary|salaries|wages?)\b", re.I),
        re.compile(r"\b(?:headcount|payroll|salary|salaries|wage|compensation|pay)\b", re.I),
    ),
)

_UNMAPPED_DIMENSION_CONCEPTS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"\b(?:marketing\s+|sales\s+|acquisition\s+|traffic\s+|distribution\s+)?channels?\b", re.I),
        re.compile(r"\bchannel\b", re.I),
    ),
    (
        re.compile(r"\b(?:ad\s+)?campaigns?\b", re.I),
        re.compile(r"\bcampaign\b", re.I),
    ),
    (
        re.compile(r"\b(?:traffic\s+|acquisition\s+|lead\s+)?mediums?\b|\butm(?:_[a-z]+)?\b|\breferrers?\b", re.I),
        re.compile(r"\b(?:medium|utm|referrer)\b", re.I),
    ),
    (
        re.compile(r"\b(?:devices?|browsers?|operating\s+systems?)\b", re.I),
        re.compile(r"\b(?:device|browser|os|operating\s+system)\b", re.I),
    ),
    (
        re.compile(r"\bplatforms?\b", re.I),
        re.compile(r"\bplatform\b", re.I),
    ),
    (
        re.compile(r"\b(?:warehouses?|fulfillment\s+centers?)\b", re.I),
        re.compile(r"\b(?:warehouse|fulfillment)\b", re.I),
    ),
    (
        re.compile(r"\b(?:sales\s+reps?|salespersons?|account\s+executives?)\b", re.I),
        re.compile(r"\b(?:rep|salesperson|executive)\b", re.I),
    ),
    (
        re.compile(r"\bbrands?\b", re.I),
        re.compile(r"\bbrand\b", re.I),
    ),
    (
        re.compile(r"\b(?:suppliers?|vendors?|manufacturers?)\b", re.I),
        re.compile(r"\b(?:supplier|vendor|manufacturer)\b", re.I),
    ),
)


def has_unmapped_requested_concepts(
    question: str,
    columns: list[dict[str, Any]],
    *,
    table_schemas: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when the prompt asks for domain metrics or dimensions absent from the schema."""
    q_clean = " ".join(str(question or "").split()).strip()
    if not q_clean:
        return False
    catalog_columns = [
        column
        for table in (table_schemas or [])
        if isinstance(table, dict)
        for column in (table.get("columns") or [])
        if isinstance(column, dict) and column.get("name")
    ]
    visible_columns = [*columns, *catalog_columns]
    normalized_names = [
        re.sub(r"[^a-z0-9]+", " ", str(column.get("name") or "").casefold()).strip()
        for column in visible_columns
        if isinstance(column, dict) and column.get("name") and not _planner_is_internal(str(column.get("name")))
    ]
    if not normalized_names:
        return False

    for mention_re, column_re in (*_UNMAPPED_METRIC_CONCEPTS, *_UNMAPPED_DIMENSION_CONCEPTS):
        if mention_re.search(q_clean) and not any(column_re.search(name) for name in normalized_names):
            return True
    return False


def _col_match_score(q_lower: str, q_tokens: set[str], col_name: str, synonym_groups: list[tuple[re.Pattern[str], tuple[str, ...]]]) -> float:
    from difflib import SequenceMatcher

    col_lower = col_name.lower()
    col_norm = re.sub(r"[^a-z0-9]+", " ", col_lower).strip()
    col_tokens = _norm_tokens(col_norm)
    score = 0.0
    if col_norm and re.search(rf"\b{re.escape(col_norm)}\b", q_lower):
        score += 120.0
    overlap = len(q_tokens & col_tokens)
    if overlap:
        score += 45.0 * overlap
    elif col_tokens:
        fuzzy_best = 0.0
        for qt in q_tokens:
            if len(qt) < 4 or qt in _FUZZY_STOPWORDS:
                continue
            for ct in col_tokens:
                if len(ct) < 4:
                    continue
                ratio = SequenceMatcher(None, qt, ct).ratio()
                if ratio >= 0.78 and ratio > fuzzy_best:
                    fuzzy_best = ratio
        if fuzzy_best >= 0.78:
            score += 46.0 * fuzzy_best
    for pattern, targets in synonym_groups:
        if pattern.search(q_lower):
            for idx, kw in enumerate(targets):
                if kw in col_norm or kw in col_tokens:
                    score += max(25.0, 55.0 - idx * 5.0)
                    break
    return score


def _infer_planner_schema(
    columns: list[dict[str, Any]],
    compact_context: dict[str, Any] | None = None,
    categorical_samples: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_ctx = compact_context if isinstance(compact_context, dict) else {}
    ctx = raw_ctx.get("context") if isinstance(raw_ctx.get("context"), dict) else raw_ctx
    top_cats = ctx.get("top_categories", {}) if isinstance(ctx.get("top_categories"), dict) else {}
    num_sum = ctx.get("numeric_summary", {}) if isinstance(ctx.get("numeric_summary"), dict) else {}
    cat_top_list = ctx.get("categorical_top_values") if isinstance(ctx.get("categorical_top_values"), list) else []
    samples = categorical_samples if isinstance(categorical_samples, dict) else {}
    if not samples and isinstance(raw_ctx.get("query_schema"), dict):
        samples = raw_ctx["query_schema"].get("categorical_samples", {}) or {}

    summary_block = ctx.get("summary") if isinstance(ctx.get("summary"), dict) else {}
    primary_metric = str(ctx.get("primary_metric") or summary_block.get("primary_metric") or "").strip()
    currency_info = ctx.get("currency") if isinstance(ctx.get("currency"), dict) else {}
    if not currency_info and isinstance(evidence, dict) and isinstance(evidence.get("currency"), dict):
        currency_info = evidence["currency"]
    currency_symbol = str(currency_info.get("symbol") or "").strip()
    if not currency_symbol and currency_info.get("code"):
        currency_symbol = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹", "JPY": "¥", "CAD": "C$", "AUD": "A$", "BRL": "R$"}.get(
            str(currency_info["code"]).upper(), ""
        )

    measures: list[dict[str, Any]] = []
    dimensions: list[dict[str, Any]] = []
    timestamps: list[dict[str, Any]] = []
    identifiers: list[dict[str, Any]] = []
    flag_cols: list[dict[str, Any]] = []
    all_visible: list[dict[str, Any]] = []

    num_types = ("INT", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL")
    date_types = ("DATE", "TIMESTAMP", "DATETIME", "TIME")
    id_re = re.compile(r"(^id$|_id$|^id_|sku|code$|invoice|order_no|customer_id|client_id|user_id|account_id|member_id|patient_id|transaction_id|ticket_id)")
    date_name_re = re.compile(r"(date|timestamp|created_at|updated_at|invoice_date|order_date|signup|period|month|week|day)")
    flag_re = re.compile(r"(churn|return|cancel|refund|attrit|void|fraud|default|status|outcome|state|is_)")
    biz_dim_re = re.compile(r"(country|region|state|city|category|segment|channel|department|division|plan|tier|contract|product|type|gender|industry|payment|shipping|market)")
    geo_noise_re = re.compile(r"(lat|lon|lng|latitude|longitude|zip|postal)")

    for col in columns:
        name = str(col.get("name") or "").strip()
        if not name or _planner_is_internal(name):
            continue
        dtype = str(col.get("type") or "").upper()
        role = _planner_role(name, col)
        name_snake = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

        card = col.get("cardinality")
        if card is None and isinstance(top_cats.get(name), dict):
            card = top_cats[name].get("distinct_count") or top_cats[name].get("cardinality")
        if card is None and isinstance(samples.get(name), list):
            sample_list = samples[name]
            if len(sample_list) >= 2:
                # categorical_samples only includes columns with 2 <= cardinality <= 50
                card = len(sample_list) if len(sample_list) < 10 else 25
        card_int = int(card) if isinstance(card, (int, float)) and not isinstance(card, bool) else None

        meta = {
            "name": name,
            "type": dtype,
            "role": role,
            "snake": name_snake,
            "table": str(col.get("table") or ""),
            "cardinality": card_int,
            "samples": samples.get(name, []),
        }
        all_visible.append(meta)

        is_date_type = any(t in dtype for t in date_types)
        is_num_type = any(t in dtype for t in num_types)
        is_bool_type = "BOOL" in dtype

        if is_date_type or role in {"time", "date", "datetime", "timestamp"} or (not is_num_type and date_name_re.search(name_snake) and "day" not in name_snake):
            # Prefer true DATE/TIMESTAMP columns first
            meta["date_rank"] = 2 if is_date_type else 1
            timestamps.append(meta)
            continue

        if role == "identifier" or (id_re.search(name_snake) and not re.search(r"(amount|total|revenue|price|qty|quantity|count|rate|pct)", name_snake)):
            identifiers.append(meta)
            # Customer / entity identifiers can also participate when explicitly queried
            continue

        if flag_re.search(name_snake):
            flag_cols.append(meta)

        if is_num_type and not is_bool_type:
            if geo_noise_re.search(name_snake) or name_snake == "year":
                continue
            rank = 0.0
            if primary_metric and name.lower() == primary_metric.lower():
                rank += 200.0
            if re.search(r"(revenue|sales|gmv|amount|mrr|arr|profit|value|income|bookings)", name_snake):
                rank += 80.0
            elif re.search(r"(quantity|qty|units|cost|price|spend)", name_snake):
                rank += 40.0
            if name in num_sum:
                rank += 20.0
            meta["metric_rank"] = rank
            measures.append(meta)
            if card_int is not None and 2 <= card_int <= 12 and re.search(r"(rating|tier|level|class|grade|score|flag|churn)", name_snake):
                dimensions.append(meta)
            continue

        if role == "free_text":
            continue
        if role in {"pii", "sensitive"} or re.search(r"(email|phone|ssn|password|token|address|street)", name_snake):
            continue
        if card_int is not None and card_int < 2:
            continue
        dim_rank = 0.0
        if card_int is not None:
            if 2 <= card_int <= 50:
                dim_rank += 100.0 - abs(card_int - 10) * 0.5
            else:
                dim_rank -= 80.0
        else:
            dim_rank += 30.0
        if biz_dim_re.search(name_snake):
            dim_rank += 35.0
        if re.search(r"(description|title|name|comment|note|reason)", name_snake) and (card_int is None or card_int > 50):
            dim_rank -= 60.0
        meta["dim_rank"] = dim_rank
        dimensions.append(meta)

    timestamps.sort(key=lambda x: (-x.get("date_rank", 0), x["name"]))
    measures.sort(key=lambda x: (-x.get("metric_rank", 0), x["name"]))
    dimensions.sort(key=lambda x: (-x.get("dim_rank", 0), x["name"]))

    # Rank customer/entity identifier separately from order/invoice identifier
    cust_ids = sorted(
        identifiers,
        key=lambda x: (
            -(3 if re.search(r"(customer|client|account|user|member|patient|employee)", x["snake"]) else
              1 if not re.search(r"(invoice|order|line|row|seq|stock|sku)", x["snake"]) else 0),
            x["name"],
        ),
    )

    return {
        "measures": measures,
        "dimensions": dimensions,
        "timestamps": timestamps,
        "identifiers": cust_ids,
        "flag_cols": flag_cols,
        "all_visible": all_visible,
        "primary_metric": measures[0]["name"] if measures else primary_metric or None,
        "currency_symbol": currency_symbol,
    }


def _detect_value_filters(
    q_lower: str,
    schema: dict[str, Any],
    exclude_col: str | None = None,
) -> list[tuple[str, str]]:
    """Detect explicit categorical filter literals mentioned in the user prompt."""
    matches_by_col: dict[str, tuple[int, str]] = {}
    for col in schema.get("dimensions", []):
        cname = col["name"]
        if exclude_col and cname == exclude_col:
            continue
        for val in col.get("samples") or []:
            v_str = str(val or "").strip()
            if len(v_str) < 2 or v_str.lower() in _STOP_FILTER_WORDS:
                continue
            if len(v_str) == 2 and v_str.lower() not in {"no", "us", "uk"}:
                continue
            if re.search(rf"\b{re.escape(v_str.lower())}\b", q_lower):
                prev = matches_by_col.get(cname)
                if prev is None or len(v_str) > prev[0]:
                    matches_by_col[cname] = (len(v_str), v_str)
    # Sort longest match first and keep distinct-column filters up to 3 clauses
    ordered = sorted(
        ((cname, pair[1], pair[0]) for cname, pair in matches_by_col.items()),
        key=lambda item: (-item[2], item[0]),
    )
    return [(cname, val) for cname, val, _ in ordered[:3]]


def _detect_value_filter(q_lower: str, schema: dict[str, Any], exclude_col: str | None = None) -> tuple[str, str] | None:
    """Detect single best categorical filter literal mentioned in the user prompt."""
    filters = _detect_value_filters(q_lower, schema, exclude_col=exclude_col)
    return filters[0] if filters else None


def _pick_metric_for_question(q_lower: str, q_tokens: set[str], schema: dict[str, Any]) -> str | None:
    name, _, _ = _pick_metric_spec(q_lower, q_tokens, schema)
    return name


def _pick_metric_spec(q_lower: str, q_tokens: set[str], schema: dict[str, Any]) -> tuple[str | None, str | None, str]:
    name, expr, label, _raw_score = _pick_metric_spec_with_score(q_lower, q_tokens, schema)
    return name, expr, label


def _pick_metric_spec_with_score(q_lower: str, q_tokens: set[str], schema: dict[str, Any]) -> tuple[str | None, str | None, str, float]:
    """Resolve best metric column or derived (quantity * price) SQL expression for the prompt."""
    measures = [
        item for item in (schema.get("measures") or [])
        if not item.get("table") or item.get("table") == "active_dataset"
    ]
    if not measures:
        return None, None, "Value", 0.0

    def _mlabel(col: str) -> str:
        return re.sub(r"[_\-]+", " ", str(col or "Value")).strip().title()

    best_col = measures[0]["name"]
    best_raw_score = -1.0
    best_total = -1.0
    for idx, m in enumerate(measures):
        sc = _col_match_score(q_lower, q_tokens, m["name"], _MEASURE_SYNONYM_PATTERNS)
        total = sc + (5.0 if idx == 0 else 0.0)
        if total > best_total:
            best_total = total
            best_raw_score = sc
            best_col = m["name"]

    # If the dataset lacks an explicit revenue/sales column but contains both quantity and unit-price
    # columns (e.g. Online Retail II), compute Quantity * Price automatically when revenue/sales/gmv
    # or general KPI/breakdown analysis is requested (and user didn't explicitly ask for raw price/qty).
    has_explicit_revenue = any(
        re.search(r"(revenue|sales|gmv|turnover|mrr|arr|bookings|amount|total_value|total_price|line_total|payment_value)", m["snake"])
        for m in measures
    )
    if not has_explicit_revenue:
        qty_col = next(
            (m["name"] for m in measures if re.fullmatch(r"(quantity|qty|units|unit_qty|units_sold)", m["snake"])),
            None,
        )
        price_col = next(
            (m["name"] for m in measures if re.fullmatch(r"(price|unit_price|unitprice|item_price|unit_rate)", m["snake"])),
            None,
        )
        explicitly_asks_qty_or_price = bool(re.search(r"\b(quantity|qty|units|unit\s*price|price)\b", q_lower))
        asks_revenue_or_exec = bool(
            re.search(r"\b(revenue|sales|gmv|turnover|risk|risks|kpi|kpis|summary|summarize|overview|rfm|cohort|trend|monthly|return|returns|cancel|cancelled|canceled|cancellation|refund|refunds|leakage)\b", q_lower)
        )
        if qty_col and price_col and not explicitly_asks_qty_or_price and (asks_revenue_or_exec or best_raw_score < 40.0):
            expr = f"(TRY_CAST({_q_ident(qty_col)} AS DOUBLE) * TRY_CAST({_q_ident(price_col)} AS DOUBLE))"
            return "revenue", expr, "Revenue", max(best_raw_score, 60.0)
        if re.search(r"\b(revenue|sales|gmv|turnover|mrr|arr|bookings)\b", q_lower):
            return None, None, "Revenue", 0.0

    return best_col, _q_ident(best_col), _mlabel(best_col), max(0.0, best_raw_score)


def _resolve_schema_monetary_metric(
    schema: dict[str, Any],
    metric: str | None,
    expression: str | None,
    metric_label: str,
    *,
    prefer_unit_price: bool = False,
) -> tuple[str | None, str | None, str]:
    """Resolve a monetary value only to a measure present in active_dataset."""
    measures = [
        item for item in (schema.get("measures") or [])
        if not item.get("table") or item.get("table") == "active_dataset"
    ]
    by_name = {re.sub(r"[^a-z0-9]", "", str(item.get("name") or "").casefold()): item for item in measures}
    aliases = (
        ("itemprice", "price", "gmv", "totalrevenue", "paymentvalue", "revenue")
        if prefer_unit_price
        else ("gmv", "totalrevenue", "revenue", "paymentvalue", "itemprice", "price")
    )
    for alias in aliases:
        item = by_name.get(alias)
        if item:
            name = str(item["name"])
            return name, _q_ident(name), re.sub(r"[_\-]+", " ", name).strip().title()

    # Keep a verified quantity × unit-price expression ahead of raw unit price.
    if metric == "revenue" and expression and expression.startswith("("):
        return metric, expression, metric_label

    selected = next((item for item in measures if item.get("name") == metric), None)
    if selected and expression:
        name = str(selected["name"])
        return name, expression, re.sub(r"[_\-]+", " ", name).strip().title()
    return None, None, "Value"


def _requested_ranking_measure(question: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve the measure named by the ranking clause, independently of secondary metrics."""
    folded = question.casefold()
    phrase_match = re.search(
        r"\bby\s+(?P<metric>[^,?!.]+?)(?=\balong with\b|\bwith\b|\band (?:their|its|an?)\b|$)",
        folded,
    )
    if not phrase_match:
        phrase_match = re.search(
            r"\bsabse\s+zyada\s+(?P<metric>.+?)(?=\s+den\w*\b|\s+top\b|\s+customer\b|\s+state\b|\s+aur\b|,|$)",
            folded,
        )
    if not phrase_match:
        phrase_match = re.search(
            r"\b(?:highest|most|largest|greatest)\s+(?P<metric>.+?)(?=\s+by\b|,|$)",
            folded,
        )
    if not phrase_match:
        return None
    phrase = phrase_match.group("metric").strip()
    tokens = _norm_tokens(phrase)
    measures = [
        measure for measure in (schema.get("measures") or [])
        if not measure.get("table") or measure.get("table") == "active_dataset"
    ]
    ranked = [
        (_col_match_score(phrase, tokens, measure["name"], _MEASURE_SYNONYM_PATTERNS), measure)
        for measure in measures
    ]
    best_score, best = max(ranked, key=lambda item: item[0], default=(0.0, None))
    return {**best, "requested_phrase": phrase} if best is not None and best_score >= 25 else None


def _requested_total_metrics(question: str, schema: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return requested full-population measures as (label, expression, source column)."""
    folded = question.casefold()
    if re.search(
        r"\b(?:by|per|across|top|bottom|breakdown|category|categories|state|states|country|countries|region|regions|segment|segments|month|year|most|highest|lowest|largest|smallest|best|worst|which)\b",
        folded,
    ):
        return []
    asks_total = bool(re.search(r"\b(?:total|sum|overall|combined|how much|amount of)\b", folded))
    measures = [
        item for item in (schema.get("measures") or [])
        if not item.get("table") or item.get("table") == "active_dataset"
    ]
    requested: list[tuple[str, str, str]] = []
    intents = (
        ("Revenue", r"\b(?:revenue|sales|gmv|turnover)\b", r"(?:revenue|sales|gmv|turnover)"),
        ("Freight Value", r"\bfreight\b", r"freight"),
        ("Payment Value", r"\bpayment\s+value\b", r"payment.*value|value.*payment"),
        ("Product Price", r"\b(?:product|item|unit)?\s*price\b", r"(?:product|item|unit)?.*price|price.*(?:product|item|unit)?"),
        ("Cost", r"\b(?:cost|expense|spend)\b", r"(?:cost|expense|spend)"),
    )
    for label, mention_pattern, source_pattern in intents:
        if not asks_total or not re.search(mention_pattern, folded):
            continue
        candidates = [item for item in measures if re.search(source_pattern, item["snake"])]
        if not candidates:
            continue
        # Prefer the most specific source match so revenue cannot collapse onto
        # an unrelated amount or payment column.
        source = max(candidates, key=lambda item: sum(token in item["snake"] for token in re.findall(r"[a-z]+", source_pattern)))
        requested.append((label, _q_ident(source["name"]), source["name"]))

    if re.search(
        r"\b(?:distinct|unique|total|overall|all|eligible|valid|active)\s+orders?\b|\borders?\s+(?:distinct|unique)\b|"
        r"\b(?:order\s+counts?|count\s+of\s+orders?|number\s+of\s+orders?|how\s+many\s+orders?)\b",
        folded,
    ):
        ids = [
            item for item in (schema.get("identifiers") or [])
            if (not item.get("table") or item.get("table") == "active_dataset")
            and re.search(r"order", item["snake"])
            and re.search(r"(?:^|_)(?:id|key|number)(?:_|$)", item["snake"])
        ]
        if ids:
            source = next((item for item in ids if item["snake"] == "order_id"), ids[0])
            status_col = next(
                (
                    item["name"]
                    for item in (schema.get("all_visible") or [])
                    if (not item.get("table") or item.get("table") == "active_dataset")
                    and item["snake"] in {"order_status", "status"}
                ),
                None,
            )
            if status_col:
                eligible_expr = (
                    f"COUNT(DISTINCT CASE WHEN COALESCE(NULLIF(UPPER(TRIM(CAST({_q_ident(status_col)} AS VARCHAR))), ''), 'UNKNOWN') "
                    f"NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE') THEN {_q_ident(source['name'])} END)"
                )
                requested.append(("Eligible Orders", eligible_expr, source["name"]))
                requested.append(("Full Population Orders", f"COUNT(DISTINCT {_q_ident(source['name'])})", source["name"]))
            else:
                requested.append(("Distinct Orders", f"COUNT(DISTINCT {_q_ident(source['name'])})", source["name"]))
    return requested


def _pick_dimension_for_question(
    q_lower: str,
    q_tokens: set[str],
    schema: dict[str, Any],
    *,
    allow_high_card_explicit: bool = True,
    allow_default_fallback: bool = True,
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = list(schema.get("dimensions") or [])
    if allow_high_card_explicit:
        candidates.extend(schema.get("identifiers") or [])
        for c in schema.get("all_visible") or []:
            if c not in candidates and c.get("role") in {"free_text", "dimension", "category"}:
                candidates.append(c)

    # Disambiguate "top <DIMENSION> by <METRIC>" vs "<METRIC> by <DIMENSION>"
    top_before_by = re.search(
        r"\b(?:top|bottom|best|worst|leading|highest|lowest|first|rank(?:ed)?)(?:\s+\d{1,2})?\s+(?P<dim_part>.+?)\s+\b(?:by|across|for|per)\b",
        q_lower,
    )
    after_by = re.search(r"\bby\s+(?P<after_part>[a-z0-9_ ]+?)(?:[?!.]|$)", q_lower)
    dim_part_tokens = _norm_tokens(top_before_by.group("dim_part")) if top_before_by else set()
    after_part_tokens = _norm_tokens(after_by.group("after_part")) if after_by else set()

    best_explicit: tuple[float, dict[str, Any]] | None = None
    for c in candidates:
        sc = _col_match_score(q_lower, q_tokens, c["name"], _DIM_SYNONYM_PATTERNS)
        c_tokens = _norm_tokens(re.sub(r"[^a-z0-9]+", " ", c["name"].lower()))
        if dim_part_tokens and c_tokens and (c_tokens & dim_part_tokens):
            sc += 100.0 * len(c_tokens & dim_part_tokens)
        elif dim_part_tokens and after_part_tokens and c_tokens and (c_tokens <= after_part_tokens):
            sc -= 80.0
        if sc >= 35.0:
            # Boost low/medium cardinality business dims over huge free-text on close matches
            card = c.get("cardinality")
            bonus = 8.0 if (card is not None and 2 <= card <= 50) else 0.0
            if best_explicit is None or (sc + bonus) > best_explicit[0]:
                best_explicit = (sc + bonus, c)
    if best_explicit is not None:
        return best_explicit[1]
    if not allow_default_fallback:
        return None

    # Default highest-signal business dimension strictly 2 <= cardinality <= 50 when known
    dims = schema.get("dimensions") or []
    bounded = [d for d in dims if d.get("cardinality") is None or 2 <= int(d["cardinality"]) <= 50]
    return bounded[0] if bounded else (dims[0] if dims else None)


def _normalize_join_value_sql(alias: str, column: str) -> str:
    """Compare heterogeneous FK values without changing source identifiers."""
    value = f"TRIM(CAST({alias}.{_q_ident(column)} AS VARCHAR))"
    digits = f"regexp_full_match({value}, '[0-9]+')"
    normalized_digits = f"COALESCE(NULLIF(regexp_replace({value}, '^0+', ''), ''), '0')"
    return f"CASE WHEN {digits} THEN {normalized_digits} ELSE LOWER({value}) END"


def _plan_multitable_category_revenue(
    question: str,
    query_schema: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Plan category revenue from a verified fact-to-lookup path, with safe lookup deduplication."""
    if not isinstance(query_schema, dict) or not re.search(r"\b(category|categories)\b", question, re.I):
        return None
    if not re.search(r"\b(revenue|sales|gmv|item|units? sold|quantity|qty)\b", question, re.I):
        return None
    tables = [item for item in query_schema.get("tables", []) if isinstance(item, dict) and item.get("name")]
    relationships = [item for item in query_schema.get("relationships", []) if isinstance(item, dict)]
    if not tables or not relationships:
        return None

    def normalize_table(value: Any) -> str:
        return re.sub(r"^(?:cleaned_|staged_|fact_|dim_)", "", str(value or ""), flags=re.I).casefold()

    canonical: dict[str, dict[str, Any]] = {}
    for table in tables:
        key = normalize_table(table["name"])
        if key in {"active_dataset", "master_analytics"}:
            continue
        previous = canonical.get(key)
        if previous is None or str(table["name"]).casefold().startswith("cleaned_"):
            canonical[key] = table

    safe_edges: list[tuple[str, str, str, str]] = []
    for relationship in relationships:
        cardinality = str(relationship.get("cardinality") or "").casefold()
        mode = str(relationship.get("preaggregationMode") or "").casefold()
        verified = (
            relationship.get("join_allowed") is True
            or relationship.get("usedInMasterTable") is True
            or (cardinality in {"many-to-one", "one-to-one"} and mode in {"", "deduplicate"})
        )
        left_table = normalize_table(relationship.get("fromTable"))
        right_table = normalize_table(relationship.get("toTable"))
        left_column = str(relationship.get("fromColumn") or "")
        right_column = str(relationship.get("toColumn") or "")
        if verified and left_table in canonical and right_table in canonical and left_column and right_column:
            safe_edges.append((left_table, left_column, right_table, right_column))

    columns_by_table: dict[str, list[dict[str, Any]]] = {}
    for table in canonical.values():
        columns_by_table[normalize_table(table["name"])] = [
            item for item in table.get("columns", []) if isinstance(item, dict) and item.get("name")
        ]

    wants_english = bool(re.search(r"\benglish\b", question, re.I))
    dimensions: list[tuple[str, dict[str, Any]]] = []
    for table_key, table_columns in columns_by_table.items():
        for column in table_columns:
            name = str(column.get("name") or "")
            folded = name.casefold()
            if "categor" in folded and (not wants_english or "english" in folded):
                dimensions.append((table_key, column))
    if not dimensions:
        return None
    dimensions.sort(key=lambda item: (0 if "english" in str(item[1]["name"]).casefold() else 1, str(item[1]["name"]).casefold()))
    dimension_table, dimension_column = dimensions[0]

    requested_path: list[tuple[str, str, str, str]] | None = None
    source_table: str | None = None
    price_column: dict[str, Any] | None = None
    quantity_column: dict[str, Any] | None = None
    order_column: str | None = None
    for candidate_key, candidate_columns in columns_by_table.items():
        names = [str(item.get("name") or "") for item in candidate_columns]
        item_key = next((name for name in names if re.search(r"(?:product|item|sku|stock).*(?:id|key|code)|(?:^|_)product_id$", name, re.I)), None)
        candidate_price = next((item for item in candidate_columns if re.search(r"(?:^|_)(?:item_)?price$|(?:item|product)_revenue$", str(item.get("name") or ""), re.I)), None)
        if not item_key or not candidate_price:
            continue
        pending: list[tuple[str, list[tuple[str, str, str, str]]]] = [(candidate_key, [])]
        visited = {candidate_key}
        path = None
        while pending:
            current, current_path = pending.pop(0)
            if current == dimension_table:
                path = current_path
                break
            if len(current_path) >= 3:
                continue
            for edge in safe_edges:
                left, left_col, right, right_col = edge
                if left == current and right not in visited:
                    visited.add(right)
                    pending.append((right, [*current_path, edge]))
                elif right == current and left not in visited:
                    visited.add(left)
                    pending.append((left, [*current_path, (right, right_col, left, left_col)]))
        if path:
            source_table, price_column, requested_path = candidate_key, candidate_price, path
            quantity_column = next((item for item in candidate_columns if re.fullmatch(r"(?:quantity|qty|units|units_sold)", str(item.get("name") or ""), re.I)), None)
            order_column = next((name for name in names if re.search(r"(?:^|_)order_(?:id|key|number)$", name, re.I)), None)
            break
    if source_table is None or price_column is None or requested_path is None:
        return None

    source = canonical[source_table]
    joins: list[str] = []
    aliases = {source_table: "f"}
    path_keys = [source_table]
    for index, (left_table, left_key, right_table, right_key) in enumerate(requested_path, start=1):
        if left_table not in aliases:
            return None
        right = right_table
        target_alias = f"d{index}"
        target = canonical[right]
        aliases[right] = target_alias
        path_keys.append(right)
        needed = {right_key}
        for later in requested_path[index:]:
            if later[0] == right:
                needed.add(later[1])
            elif later[2] == right:
                needed.add(later[3])
        if right == dimension_table:
            needed.add(str(dimension_column["name"]))
        target_names = {str(item.get("name")) for item in columns_by_table[right]}
        if not needed.issubset(target_names):
            return None
        projection = ", ".join(_q_ident(name) for name in sorted(needed))
        stable_order = ", ".join(_q_ident(name) for name in sorted(needed))
        left_alias = aliases[left_table]
        left_expr = _normalize_join_value_sql(left_alias, left_key)
        right_expr = _normalize_join_value_sql(target_alias, right_key)
        deduped = (
            f"(SELECT {projection} FROM {_q_ident(str(target['name']))} src "
            f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {_normalize_join_value_sql('src', right_key)} "
            f"ORDER BY {stable_order}) = 1)"
        )
        joins.append(f"LEFT JOIN {deduped} {target_alias} ON {left_expr} = {right_expr}")

    dim_alias = aliases.get(dimension_table)
    if not dim_alias:
        return None
    dim_name = str(dimension_column["name"])
    fallback_cat_expr = None
    if "english" in dim_name.casefold():
        for table_key, hop_alias in aliases.items():
            if table_key == dimension_table or table_key not in columns_by_table:
                continue
            raw_cat = next(
                (
                    str(c.get("name"))
                    for c in columns_by_table[table_key]
                    if str(c.get("name") or "").casefold() == "product_category_name"
                ),
                None,
            )
            if raw_cat:
                fallback_cat_expr = f"NULLIF(TRIM(CAST({hop_alias}.{_q_ident(raw_cat)} AS VARCHAR)), '')"
                break
    if fallback_cat_expr:
        dim_expr = f"COALESCE(NULLIF(TRIM(CAST({dim_alias}.{_q_ident(dim_name)} AS VARCHAR)), ''), {fallback_cat_expr}, 'Uncategorized')"
    else:
        dim_expr = f"COALESCE(NULLIF(TRIM(CAST({dim_alias}.{_q_ident(dim_name)} AS VARCHAR)), ''), 'Uncategorized')"
    eligibility_join = ""
    eligibility_where = ""
    wants_gross_unfiltered = bool(re.search(
        r"\b(?:gross|including\s+cancel(?:ed|led)|all\s+statuses|before\s+exclusions|unfiltered|raw)\b",
        question,
        re.I,
    ))
    if order_column and not wants_gross_unfiltered:
        orders_key = next(
            (
                key for key, cols in columns_by_table.items()
                if "order" in key and "item" not in key and "payment" not in key and "review" not in key
                and any(str(c.get("name") or "").casefold() == "order_id" for c in cols)
                and any(str(c.get("name") or "").casefold() == "order_status" for c in cols)
            ),
            None,
        )
        if orders_key and orders_key in canonical:
            orders_table_name = _q_ident(str(canonical[orders_key]["name"]))
            orders_cols = {str(c.get("name") or "").casefold(): str(c.get("name")) for c in columns_by_table[orders_key]}
            o_id = _q_ident(orders_cols["order_id"])
            o_status = _q_ident(orders_cols["order_status"])
            eligibility_join = (
                f" JOIN (SELECT {o_id}, {o_status} FROM {orders_table_name} "
                f"WHERE COALESCE(NULLIF(UPPER(TRIM(CAST({o_status} AS VARCHAR))), ''), 'UNKNOWN') "
                f"NOT IN ('CANCELED', 'CANCELLED', 'UNAVAILABLE')) o "
                f"ON {_normalize_join_value_sql('f', order_column)} = {_normalize_join_value_sql('o', orders_cols['order_id'])}"
            )
    metric_expr = f"TRY_CAST(f.{_q_ident(str(price_column['name']))} AS DOUBLE)"
    units_expr = f"SUM(TRY_CAST(f.{_q_ident(str(quantity_column['name']))} AS DOUBLE))" if quantity_column else "COUNT(*)::BIGINT"
    asks_order_count = bool(re.search(r"\b(?:orders?|transactions?)\b", question, re.I))
    order_expr = (
        f", COUNT(DISTINCT CAST(f.{_q_ident(order_column)} AS VARCHAR)) AS \"Order Count\""
        if order_column and asks_order_count else ""
    )
    limit_match = re.search(r"\btop\s+(\d{1,2})\b", question, re.I)
    limit = max(1, min(25, int(limit_match.group(1)))) if limit_match else 10
    sql = (
        f"SELECT {dim_expr} AS \"{_humanize_sql_header(dim_name)}\", "
        f"ROUND(COALESCE(SUM({metric_expr}), 0), 2) AS \"Total Item Revenue\", "
        f"{units_expr} AS \"Units Sold\"{order_expr} "
        f"FROM {_q_ident(str(source['name']))} f {' '.join(joins)}{eligibility_join} "
        f"WHERE {metric_expr} IS NOT NULL{eligibility_where} GROUP BY 1 "
        f"ORDER BY SUM({metric_expr}) DESC NULLS LAST LIMIT {limit}"
    )
    return {
        "intent": "top_n",
        "multitable_category": True,
        "sql": sql,
        "title": f"Top {limit} {('English ' if wants_english else '')}Product Categories by Item Revenue",
        "metric": str(price_column["name"]),
        "dimension": dim_name,
        "time_col": None,
        "grain": "category",
        "top_n": limit,
        "unit_hint": "",
        "unit_hints": {"Total Item Revenue": "currency", "Units Sold": "count", **({"Order Count": "count"} if order_column and asks_order_count else {})},
        "source_columns": {
            "revenue": str(price_column["name"]),
            "units": str(quantity_column["name"]) if quantity_column else "item rows",
            **({"Order Count": order_column} if order_column and asks_order_count else {}),
        },
        "primary_metric_column": "Total Item Revenue",
    }


def _plan_repeat_customer_rate(
    question: str,
    columns: list[dict[str, Any]],
    compact_context: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compute repeat-entity rate from the registry-defined event and entity keys."""
    if not re.search(r"\brepeat(?:ing)?\s+(?:customer|client|account|user|patient|member)s?\b", question, re.I):
        return None
    visible = [
        item for item in columns
        if isinstance(item, dict) and item.get("name")
        and (not item.get("table") or str(item.get("table")).casefold() == "active_dataset")
    ]
    names = {str(item["name"]).casefold(): str(item["name"]) for item in visible}
    context = compact_context if isinstance(compact_context, dict) else {}
    registry = context.get("metrics_registry") if isinstance(context.get("metrics_registry"), dict) else {}
    order_metric = registry.get("canonical_orders") if isinstance(registry.get("canonical_orders"), dict) else {}
    customer_metric = registry.get("canonical_customers") if isinstance(registry.get("canonical_customers"), dict) else {}

    def resolve_registry_column(record: dict[str, Any], fallbacks: tuple[str, ...]) -> str | None:
        registered = str(record.get("source_column") or "")
        if registered.casefold() in names:
            return names[registered.casefold()]
        for item in visible:
            name = str(item["name"])
            tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
            if tokens.intersection(fallbacks) and tokens.intersection({"id", "key", "uuid", "guid", "number"}):
                return name
        return None

    event_column = resolve_registry_column(order_metric, ("order", "transaction", "event", "purchase"))
    if event_column:
        event_tokens = set(re.findall(r"[a-z0-9]+", event_column.casefold()))
        if "item" in event_tokens or "line" in event_tokens:
            event_column = None
    if not event_column:
        event_column = next((
            str(item["name"]) for item in visible
            if set(re.findall(r"[a-z0-9]+", str(item["name"]).casefold())).intersection(
                {"order", "transaction", "event", "purchase"}
            )
            and set(re.findall(r"[a-z0-9]+", str(item["name"]).casefold())).intersection(
                {"id", "key", "uuid", "guid", "number"}
            )
            and not set(re.findall(r"[a-z0-9]+", str(item["name"]).casefold())).intersection({"item", "line"})
        ), None)
    customer_column = resolve_registry_column(
        customer_metric,
        ("customer", "client", "account", "user", "patient", "member"),
    )
    if not event_column or not customer_column:
        return None

    eligibility_column = str(order_metric.get("eligibility_column") or "")
    excluded_statuses = order_metric.get("excluded_statuses")
    eligibility_filter = ""
    if eligibility_column.casefold() in names and isinstance(excluded_statuses, list) and excluded_statuses:
        statuses = ", ".join(_q_lit(str(status).strip().casefold()) for status in excluded_statuses if str(status).strip())
        if statuses:
            eligibility_filter = (
                f" AND LOWER(TRIM(CAST({_q_ident(names[eligibility_column.casefold()])} AS VARCHAR))) "
                f"NOT IN ({statuses})"
            )

    event_sql = _q_ident(event_column)
    customer_sql = _q_ident(customer_column)
    sql = (
        "WITH raw_events AS ("
        f"SELECT DISTINCT {event_sql} AS event_id FROM active_dataset WHERE {event_sql} IS NOT NULL"
        "), eligible_events AS ("
        f"SELECT DISTINCT {event_sql} AS event_id FROM active_dataset "
        f"WHERE {event_sql} IS NOT NULL{eligibility_filter}"
        "), eligible_customer_events AS ("
        f"SELECT DISTINCT {event_sql} AS event_id, {customer_sql} AS customer_id FROM active_dataset "
        f"WHERE {event_sql} IS NOT NULL AND {customer_sql} IS NOT NULL{eligibility_filter}"
        "), customer_event_counts AS ("
        "SELECT customer_id, COUNT(DISTINCT event_id) AS event_count "
        "FROM eligible_customer_events GROUP BY customer_id"
        ") SELECT "
        "(SELECT COUNT(*) FROM raw_events)::BIGINT AS \"Raw Orders\", "
        "(SELECT COUNT(*) FROM eligible_events)::BIGINT AS \"Eligible Orders\", "
        "(SELECT COUNT(*) FROM customer_event_counts)::BIGINT AS \"Unique Customers\", "
        "(SELECT COUNT(*) FROM customer_event_counts WHERE event_count > 1)::BIGINT AS \"Repeat Customers\", "
        "ROUND(100.0 * (SELECT COUNT(*) FROM customer_event_counts WHERE event_count > 1) / "
        "NULLIF((SELECT COUNT(*) FROM customer_event_counts), 0), 2) AS \"Repeat Customer Rate (%)\""
    )
    return {
        "intent": "repeat_rate",
        "sql": sql,
        "title": "Eligible Orders, Unique Customers, and Repeat Customer Rate",
        "metric": customer_column,
        "dimension": customer_column,
        "time_col": None,
        "grain": "event and customer",
        "top_n": 1,
        "unit_hint": "",
        "unit_hints": {
            "Raw Orders": "count",
            "Eligible Orders": "count",
            "Unique Customers": "count",
            "Repeat Customers": "count",
            "Repeat Customer Rate (%)": "percent",
        },
        "source_columns": {
            "Raw Orders": event_column,
            "Eligible Orders": event_column,
            "Unique Customers": customer_column,
            "Repeat Customers": customer_column,
            "Repeat Customer Rate (%)": customer_column,
        },
        "primary_metric_column": "Repeat Customer Rate (%)",
    }


def _plan_complete_period_ranking(
    question: str,
    columns: list[dict[str, Any]],
    compact_context: dict[str, Any] | None,
    schema: dict[str, Any],
) -> dict[str, Any] | None:
    """Aggregate all registry-confirmed complete months and retain cutoff metadata."""
    if not re.search(r"\b(?:complete|completed)\s+months?\b", question, re.I):
        return None
    if not re.search(r"\b(?:highest|peak|maximum|max|revenue|sales|gmv|total)\b", question, re.I):
        return None
    context = compact_context if isinstance(compact_context, dict) else {}
    registry = context.get("metrics_registry") if isinstance(context.get("metrics_registry"), dict) else {}
    canonical_revenue = registry.get("canonical_revenue") if isinstance(registry.get("canonical_revenue"), dict) else {}
    period_registry = registry.get("periods") if isinstance(registry.get("periods"), dict) else {}
    registered_grain = str(period_registry.get("grain") or "").strip().casefold()
    if registered_grain and registered_grain not in {"m", "month", "monthly", "months"}:
        return None
    period_values = period_registry.get("values")
    if not isinstance(period_values, list):
        return None
    complete_periods: list[str] = []
    cutoff_periods: list[dict[str, Any]] = []
    for item in period_values:
        if not isinstance(item, dict):
            continue
        period = str(item.get("period") or item.get("label") or "").strip()[:7]
        status = str(item.get("status") or item.get("period_status") or "").casefold()
        excluded = bool(item.get("excluded_from_growth"))
        if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", period):
            continue
        if status == "complete" and not excluded:
            complete_periods.append(period)
        else:
            cutoff_periods.append({
                "period": period,
                "status": item.get("period_status") or item.get("status"),
                "cutoff_reason": item.get("cutoff_reason") or item.get("reason") or item.get("period_status"),
                "observed_start": item.get("observed_start"),
                "observed_end": item.get("observed_end"),
                "records": item.get("records"),
                "source_records": item.get("source_records"),
                "max_day": item.get("max_day"),
                "excluded_from_growth": excluded,
            })
    complete_periods = list(dict.fromkeys(complete_periods))
    if not complete_periods:
        return None

    active_columns = [
        item for item in columns
        if isinstance(item, dict) and item.get("name")
        and (not item.get("table") or str(item.get("table")).casefold() == "active_dataset")
    ]
    active_names = {str(item["name"]).casefold(): str(item["name"]) for item in active_columns}
    timestamps = [
        item for item in (schema.get("timestamps") or [])
        if str(item.get("name") or "").casefold() in active_names
        and (not item.get("table") or str(item.get("table")).casefold() == "active_dataset")
    ]

    def event_date_score(item: dict[str, Any]) -> int:
        tokens = set(re.findall(r"[a-z0-9]+", str(item.get("name") or "").casefold()))
        score = 0
        score += 8 if tokens.intersection({"purchase", "transaction", "sale", "event", "activity", "created", "occurred"}) else 0
        score += 3 if tokens.intersection({"order", "invoice", "recorded"}) else 0
        score += 1 if tokens.intersection({"date", "time", "timestamp", "at"}) else 0
        score -= 6 if tokens.intersection({"approval", "approved", "delivery", "delivered", "shipment", "shipped", "estimated", "due", "review", "answer", "updated", "modified"}) else 0
        return score

    timestamps.sort(key=lambda item: (-event_date_score(item), str(item.get("name") or "").casefold()))
    time_column = str(timestamps[0].get("name") or "") if timestamps else ""
    metric_column, _metric_sql, metric_label, _score = _pick_metric_spec_with_score(
        question,
        _norm_tokens(question.casefold()),
        schema,
    )
    registered_metric_column = str(canonical_revenue.get("source_column") or "")
    if registered_metric_column.casefold() in active_names:
        metric_column = registered_metric_column
        metric_label = str(canonical_revenue.get("label") or "Revenue")
    visible_names = active_names
    if not time_column or metric_column is None or time_column.casefold() not in visible_names or metric_column.casefold() not in visible_names:
        return None
    time_column = visible_names[time_column.casefold()]
    metric_column = visible_names[metric_column.casefold()]
    month_expr = f"strftime(TRY_CAST({_q_ident(time_column)} AS TIMESTAMP), '%Y-%m')"
    complete_values = ", ".join(_q_lit(period) for period in complete_periods)
    revenue_alias = "Total Revenue"
    sql = (
        f"SELECT {month_expr} AS \"Year Month\", "
        f"ROUND(COALESCE(SUM(TRY_CAST({_q_ident(metric_column)} AS DOUBLE)), 0), 2) AS \"{revenue_alias}\" "
        f"FROM active_dataset WHERE {month_expr} IN ({complete_values}) "
        f"GROUP BY 1 ORDER BY SUM(TRY_CAST({_q_ident(metric_column)} AS DOUBLE)) DESC NULLS LAST "
        f"LIMIT {len(complete_periods)}"
    )
    return {
        "intent": "complete_period_ranking",
        "sql": sql,
        "title": "Revenue by Complete Month",
        "metric": metric_column,
        "dimension": time_column,
        "time_col": time_column,
        "grain": "month",
        "top_n": len(complete_periods),
        "unit_hint": schema.get("currency_symbol") or "",
        "unit_hints": {"Total Revenue": "currency", "Year Month": "text"},
        "source_columns": {"Total Revenue": metric_column},
        "primary_metric_column": "Total Revenue",
        "period_completeness": {
            "complete_periods": complete_periods,
            "cutoff_periods": cutoff_periods,
            "definition": "Complete status and excluded_from_growth=false, as recorded in metrics_registry.periods.",
        },
    }


def _plan_recent_complete_period_comparison(
    question: str,
    columns: list[dict[str, Any]],
    compact_context: dict[str, Any] | None,
    schema: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare the latest two complete periods (excluding partial cutoff months) and optional segments."""
    if not re.search(
        r"\b(?:mom|month[- ]over[- ]month|most\s+recent\s+complete|last\s+two\s+complete|latest\s+two\s+complete|"
        r"two\s+most\s+recent\s+(?:complete\s+)?(?:months?|periods?)|drove\s+the\s+.*change)\b",
        question,
        re.I,
    ):
        return None
    if re.search(r"\b(?:forecast|forecasting|predict|projection)\b", question, re.I):
        return None
    context = compact_context if isinstance(compact_context, dict) else {}
    registry = context.get("metrics_registry") if isinstance(context.get("metrics_registry"), dict) else {}
    canonical_revenue = registry.get("canonical_revenue") if isinstance(registry.get("canonical_revenue"), dict) else {}
    period_registry = registry.get("periods") if isinstance(registry.get("periods"), dict) else {}
    period_values = period_registry.get("values")
    if not isinstance(period_values, list):
        return None
    complete_periods: list[str] = []
    cutoff_periods: list[str] = []
    for item in period_values:
        if not isinstance(item, dict):
            continue
        period = str(item.get("period") or item.get("label") or "").strip()[:7]
        status = str(item.get("status") or item.get("period_status") or "").casefold()
        excluded = bool(item.get("excluded_from_growth"))
        if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", period):
            continue
        if status == "complete" and not excluded:
            complete_periods.append(period)
        else:
            cutoff_periods.append(period)
    complete_periods = sorted(set(complete_periods))
    cutoff_periods = list(dict.fromkeys(cutoff_periods))
    if len(complete_periods) < 2:
        return None
    prev_period, curr_period = complete_periods[-2], complete_periods[-1]
    explicit_months = re.findall(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        question,
        re.I,
    )
    explicit_ym = re.findall(r"\b((?:19|20)\d{2}-(?:0[1-9]|1[0-2]))\b", question)
    if explicit_months and not re.search(r"\b(?:most\s+recent\s+complete|last\s+two\s+complete|latest\s+two\s+complete)\b", question, re.I):
        return None
    if explicit_ym and not set(explicit_ym).issubset({prev_period, curr_period, *cutoff_periods}):
        return None

    active_columns = [
        item for item in columns
        if isinstance(item, dict) and item.get("name")
        and (not item.get("table") or str(item.get("table")).casefold() == "active_dataset")
    ]
    active_names = {str(item["name"]).casefold(): str(item["name"]) for item in active_columns}
    timestamps = [
        item for item in (schema.get("timestamps") or [])
        if str(item.get("name") or "").casefold() in active_names
        and (not item.get("table") or str(item.get("table")).casefold() == "active_dataset")
    ]

    def _ev_score(item: dict[str, Any]) -> int:
        name_cf = str(item.get("name") or "").casefold()
        if name_cf == "order_purchase_timestamp":
            return 100
        tokens = set(re.findall(r"[a-z0-9]+", name_cf))
        score = 8 if tokens & {"purchase", "transaction", "sale", "event", "activity", "created", "occurred"} else 0
        score += 3 if tokens & {"order", "invoice", "recorded"} else 0
        score += 1 if tokens & {"date", "time", "timestamp", "at"} else 0
        score -= 4 if "period" in tokens else 0
        score -= 8 if tokens & {"approval", "approved", "delivery", "delivered", "shipment", "shipped", "carrier", "estimated", "due", "review", "answer", "updated", "modified", "shipping"} else 0
        return score

    timestamps.sort(key=lambda item: (-_ev_score(item), str(item.get("name") or "").casefold()))
    time_column = active_names.get("order_purchase_timestamp") or (str(timestamps[0].get("name") or "") if timestamps else "")
    metric_column, _msql, _mlabel, _mscore = _pick_metric_spec_with_score(question, _norm_tokens(question.casefold()), schema)
    reg_col = str(canonical_revenue.get("source_column") or "")
    if reg_col.casefold() in active_names:
        metric_column = active_names[reg_col.casefold()]
    elif metric_column and metric_column.casefold() in active_names:
        metric_column = active_names[metric_column.casefold()]
    else:
        return None
    if not time_column or time_column.casefold() not in active_names:
        return None
    time_column = active_names[time_column.casefold()]

    # Order-status eligibility filter if available
    canonical_orders = registry.get("canonical_orders") if isinstance(registry.get("canonical_orders"), dict) else {}
    elig_col = str(canonical_orders.get("eligibility_column") or "").strip().casefold()
    excl_statuses = [str(s).strip().lower() for s in (canonical_orders.get("excluded_statuses") or []) if str(s).strip()]
    elig_where = ""
    if elig_col and elig_col in active_names and excl_statuses:
        excl_sql = ", ".join(_q_lit(s) for s in excl_statuses)
        elig_where = (
            f" AND COALESCE(NULLIF(LOWER(TRIM(CAST({_q_ident(active_names[elig_col])} AS VARCHAR))), ''), 'unknown') "
            f"NOT IN ({excl_sql})"
        )

    dim = _pick_dimension_for_question(
        question.casefold(),
        _norm_tokens(question.casefold()),
        schema,
        allow_high_card_explicit=True,
        allow_default_fallback=False,
    )
    if dim is not None:
        dim_name_cf = str(dim.get("name") or "").casefold()
        dim_type_cf = str(dim.get("type") or "").casefold()
        if (
            str(dim.get("table") or "").casefold() not in {"", "active_dataset"}
            or dim_name_cf not in active_names
            or dim_name_cf.startswith("is_")
            or dim_name_cf.endswith("_flag")
            or "bool" in dim_type_cf
        ):
            dim = None
        else:
            dim = {"name": active_names[dim_name_cf]}
    if dim is None:
        # Always compute segment delta across primary geographic/category column (e.g. customer_state)
        dims_list = [
            d for d in (schema.get("dimensions") or [])
            if str(d.get("name") or "").casefold() in active_names
            and (not d.get("table") or str(d.get("table")).casefold() == "active_dataset")
            and not str(d.get("name") or "").casefold().startswith("is_")
            and not str(d.get("name") or "").casefold().endswith("_flag")
            and "bool" not in str(d.get("type") or "").casefold()
        ]
        dim = (
            ({"name": active_names["customer_state"]} if "customer_state" in active_names else None)
            or next((d for d in dims_list if re.search(r"(?:^|_)(?:state|region|country|province)$", str(d.get("name") or ""), re.I)), None)
            or next((d for d in dims_list if re.search(r"(?:^|_)(?:category|categories|segment|channel)$", str(d.get("name") or ""), re.I)), None)
            or (dims_list[0] if dims_list else None)
        )

    m_sql = f"TRY_CAST({_q_ident(metric_column)} AS DOUBLE)"
    p_expr = f"strftime(TRY_CAST({_q_ident(time_column)} AS TIMESTAMP), '%Y-%m')"
    base_cte = (
        f"WITH base AS ("
        f" SELECT {p_expr} AS period, {m_sql} AS val"
        + (f", COALESCE(NULLIF(TRIM(CAST({_q_ident(dim['name'])} AS VARCHAR)), ''), 'Unknown') AS seg" if dim else "")
        + f" FROM active_dataset WHERE {p_expr} IN ({_q_lit(prev_period)}, {_q_lit(curr_period)}) "
        + f" AND {m_sql} IS NOT NULL{elig_where}"
        + ")"
    )
    if dim:
        seg_label = _humanize_sql_header(dim["name"])
        sql = (
            f"{base_cte}, totals AS ("
            f" SELECT COALESCE(SUM(CASE WHEN period = {_q_lit(prev_period)} THEN val ELSE 0 END), 0) AS ov_prev,"
            f" COALESCE(SUM(CASE WHEN period = {_q_lit(curr_period)} THEN val ELSE 0 END), 0) AS ov_curr FROM base"
            f"), seg_agg AS ("
            f" SELECT seg,"
            f" ROUND(COALESCE(SUM(CASE WHEN period = {_q_lit(prev_period)} THEN val ELSE 0 END), 0), 2) AS prev_val,"
            f" ROUND(COALESCE(SUM(CASE WHEN period = {_q_lit(curr_period)} THEN val ELSE 0 END), 0), 2) AS curr_val"
            f" FROM base GROUP BY 1"
            f") "
            f"SELECT seg AS \"{seg_label}\", "
            f"prev_val AS \"{prev_period}\", curr_val AS \"{curr_period}\", "
            f"ROUND(curr_val - prev_val, 2) AS \"Abs Change\", "
            f"ROUND(100.0 * (curr_val - prev_val) / NULLIF(ABS(prev_val), 0), 2) AS \"MoM Change (%)\", "
            f"ROUND((SELECT ov_prev FROM totals), 2) AS \"Overall {prev_period}\", "
            f"ROUND((SELECT ov_curr FROM totals), 2) AS \"Overall {curr_period}\", "
            f"ROUND((SELECT ov_curr - ov_prev FROM totals), 2) AS \"Overall Abs Change\", "
            f"ROUND(100.0 * (SELECT ov_curr - ov_prev FROM totals) / NULLIF(ABS((SELECT ov_prev FROM totals)), 0), 2) AS \"Overall Change (%)\" "
            f"FROM seg_agg "
            f"ORDER BY ABS(curr_val - prev_val) DESC, seg ASC "
            f"LIMIT 50"
        )
    else:
        sql = (
            f"{base_cte}, totals AS ("
            f" SELECT ROUND(COALESCE(SUM(CASE WHEN period = {_q_lit(prev_period)} THEN val ELSE 0 END), 0), 2) AS prev_val,"
            f" ROUND(COALESCE(SUM(CASE WHEN period = {_q_lit(curr_period)} THEN val ELSE 0 END), 0), 2) AS curr_val FROM base"
            f") SELECT {_q_lit(prev_period)} AS \"Prior Complete Month\", {_q_lit(curr_period)} AS \"Latest Complete Month\", "
            f"prev_val AS \"{prev_period}\", curr_val AS \"{curr_period}\", "
            f"ROUND(curr_val - prev_val, 2) AS \"Abs Change\", "
            f"ROUND(100.0 * (curr_val - prev_val) / NULLIF(ABS(prev_val), 0), 2) AS \"MoM Change (%)\" FROM totals"
        )
    return {
        "intent": "recent_complete_period_comparison",
        "sql": sql,
        "title": f"Month-over-Month Change ({curr_period} vs {prev_period}, Complete Months)",
        "metric": metric_column,
        "dimension": dim["name"] if dim else None,
        "time_col": time_column,
        "grain": "month",
        "top_n": 50 if dim else 1,
        "unit_hint": schema.get("currency_symbol") or "",
        "unit_hints": {
            prev_period: "currency",
            curr_period: "currency",
            "Abs Change": "currency",
            "MoM Change (%)": "percent",
            f"Overall {prev_period}": "currency",
            f"Overall {curr_period}": "currency",
            "Overall Abs Change": "currency",
            "Overall Change (%)": "percent",
        },
        "source_columns": {"metric": metric_column},
        "primary_metric_column": "Abs Change",
        "prev_period": prev_period,
        "curr_period": curr_period,
        "cutoff_periods": cutoff_periods,
    }


def _plan_olist_payment_method(
    question: str,
    table_schemas: list[dict[str, Any]] | None,
    *,
    metrics_registry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Plan payment-method totals only when the run catalog verifies both source columns."""
    if not re.search(r"\bpayment(?:[_ ]method|[_ ]type|s?\s+method|s?\s+type)|how\s+.*pay\b", question, re.I):
        return None
    tables = [table for table in (table_schemas or []) if isinstance(table, dict) and table.get("name")]
    candidates = []
    for table in tables:
        columns = {
            str(column.get("name") or "").casefold(): str(column.get("name") or "")
            for column in table.get("columns", []) if isinstance(column, dict) and column.get("name")
        }
        if "payment_type" in columns and "payment_value" in columns:
            candidates.append((table, columns))
    if not candidates:
        return None
    table, columns = next(
        (candidate for candidate in candidates if "payment" in str(candidate[0]["name"]).casefold()),
        candidates[0],
    )
    table_name = _q_ident(str(table["name"]))
    payment_type = _q_ident(columns["payment_type"])
    payment_value = _q_ident(columns["payment_value"])
    order_id = columns.get("order_id")
    wants_unfiltered = bool(re.search(
        r"\b(?:raw|unfiltered|including\s+cancel(?:ed|led)|all\s+(?:order\s+)?statuses|before\s+exclusions)\b",
        question,
        re.I,
    ))
    canonical_orders = (metrics_registry or {}).get("canonical_orders") if isinstance(metrics_registry, dict) else None
    has_defined_eligibility = isinstance(canonical_orders, dict) and bool(canonical_orders.get("eligibility_column")) and bool(canonical_orders.get("excluded_statuses"))
    eligibility_join = ""
    if order_id and not wants_unfiltered and has_defined_eligibility:
        elig_status_col = str(canonical_orders.get("eligibility_column") or "").strip().casefold()
        excluded_list = [str(s).strip().lower() for s in (canonical_orders.get("excluded_statuses") or []) if str(s).strip()]
        excluded_sql = ", ".join("'" + s.replace("'", "''") + "'" for s in excluded_list)
        for order_candidate in tables:
            oc_cols = {
                str(c.get("name") or "").casefold(): str(c.get("name") or "")
                for c in order_candidate.get("columns", []) if isinstance(c, dict) and c.get("name")
            }
            o_name = str(order_candidate.get("name") or "")
            if (
                "order_id" in oc_cols
                and (elig_status_col in oc_cols or "order_status" in oc_cols or "status" in oc_cols)
                and "payment" not in o_name.casefold()
                and "item" not in o_name.casefold()
                and "review" not in o_name.casefold()
            ):
                status_col = oc_cols.get(elig_status_col) or oc_cols.get("order_status") or oc_cols.get("status")
                o_table_ref = _q_ident(o_name)
                o_id_ref = _q_ident(oc_cols["order_id"])
                o_st_ref = _q_ident(status_col)
                eligibility_join = (
                    f" JOIN (SELECT DISTINCT CAST({o_id_ref} AS VARCHAR) AS _elig_oid FROM {o_table_ref} "
                    f"WHERE COALESCE(NULLIF(LOWER(TRIM(CAST({o_st_ref} AS VARCHAR))), ''), 'unknown') "
                    f"NOT IN ({excluded_sql})) _elig "
                    f"ON TRIM(CAST(p.{_q_ident(order_id)} AS VARCHAR)) = TRIM(_elig._elig_oid)"
                )
                break
    orders = f", COUNT(DISTINCT CAST(p.{_q_ident(order_id)} AS VARCHAR)) AS \"Order Count\"" if order_id else ""
    sql = (
        f"SELECT COALESCE(NULLIF(TRIM(CAST(p.{payment_type} AS VARCHAR)), ''), 'Unknown') AS \"Payment Type\", "
        f"COUNT(*) AS \"Payment Records\"{orders}, "
        f"ROUND(COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0), 2) AS \"Total Payment Value\", "
        f"ROUND(100.0 * COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0) / "
        f"NULLIF(SUM(COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0)) OVER (), 0), 2) AS \"Share (%)\", "
        f"ROUND(AVG(TRY_CAST(p.{payment_value} AS DOUBLE)), 2) AS \"Average Payment Value\" "
        f"FROM {table_name} p{eligibility_join} WHERE p.{payment_type} IS NOT NULL GROUP BY 1 "
        f"ORDER BY SUM(TRY_CAST(p.{payment_value} AS DOUBLE)) DESC NULLS LAST LIMIT 20"
    )
    return {
        "intent": "payment_method_breakdown",
        "sql": sql,
        "title": "Payment Methods",
        "metric": columns["payment_value"],
        "dimension": columns["payment_type"],
        "time_col": None,
        "grain": None,
        "top_n": 20,
        "unit_hint": "",
        "unit_hints": {"Total Payment Value": "currency", "Average Payment Value": "currency", "Share (%)": "percent"},
        "source_columns": {"Payment Type": columns["payment_type"], "Payment Value": columns["payment_value"]},
        "primary_metric_column": columns["payment_value"],
    }


def _plan_olist_delivery_review(
    question: str,
    table_schemas: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Compare verified review scores by delivery status using the run's order dates."""
    if not re.search(r"\b(review|rating)\b", question, re.I) or not re.search(
        r"\b(deliver(?:y|ies|ed)?|late|delayed|on[- ]?time)\b", question, re.I
    ):
        return None
    if re.search(r"\b(?:by\s+month|monthly|by\s+week|weekly|by\s+quarter|quarterly|by\s+year|yearly|trend)\b", question, re.I):
        return None
    tables = [table for table in (table_schemas or []) if isinstance(table, dict) and table.get("name")]

    def columns_for(table: dict[str, Any]) -> dict[str, str]:
        return {
            str(column.get("name") or "").casefold(): str(column.get("name") or "")
            for column in table.get("columns", []) if isinstance(column, dict) and column.get("name")
        }

    review_candidates = [
        (table, columns_for(table)) for table in tables
        if {"review_score", "order_id"}.issubset(columns_for(table))
    ]
    order_candidates = []
    for table in tables:
        columns = columns_for(table)
        delivered = next((columns[key] for key in (
            "order_delivered_customer_date", "order_delivered_date", "delivered_at"
        ) if key in columns), None)
        estimated = next((columns[key] for key in (
            "order_estimated_delivery_date", "estimated_delivery_date", "estimated_delivery_at"
        ) if key in columns), None)
        if "order_id" in columns and delivered and estimated:
            order_candidates.append((table, columns, delivered, estimated))
    if not review_candidates or not order_candidates:
        return None
    review_table, review_columns = next(
        (candidate for candidate in review_candidates if "review" in str(candidate[0]["name"]).casefold()),
        review_candidates[0],
    )
    order_table, order_columns, delivered_name, estimated_name = next(
        (candidate for candidate in order_candidates if "order" in str(candidate[0]["name"]).casefold()),
        order_candidates[0],
    )
    review_ref = _q_ident(str(review_table["name"]))
    order_ref = _q_ident(str(order_table["name"]))
    review_key = _q_ident(review_columns["order_id"])
    order_key = _q_ident(order_columns["order_id"])
    review_score = _q_ident(review_columns["review_score"])
    status_col = order_columns.get("order_status") or order_columns.get("status")
    eligible_where = ""
    if status_col:
        eligible_where = (
            f" WHERE COALESCE(NULLIF(LOWER(TRIM(CAST(o.{_q_ident(status_col)} AS VARCHAR))), ''), 'unknown') "
            f"NOT IN ('canceled', 'cancelled', 'unavailable')"
        )
    delivered = f"TRY_CAST(o.{_q_ident(delivered_name)} AS TIMESTAMP)"
    estimated = f"TRY_CAST(o.{_q_ident(estimated_name)} AS TIMESTAMP)"
    sql = (
        f"WITH rev AS ("
        f"SELECT TRIM(CAST({review_key} AS VARCHAR)) AS order_id, "
        f"AVG(TRY_CAST({review_score} AS DOUBLE)) AS review_score "
        f"FROM {review_ref} WHERE {review_key} IS NOT NULL GROUP BY 1"
        f"), joined AS ("
        f"SELECT CAST(o.{order_key} AS VARCHAR) AS order_id, r.review_score AS review_score, "
        f"{delivered} AS delivered_at, {estimated} AS estimated_at "
        f"FROM {order_ref} o "
        f"LEFT JOIN rev r ON TRIM(CAST(o.{order_key} AS VARCHAR)) = r.order_id"
        f"{eligible_where}"
        f"), timestamped AS ("
        f"SELECT * FROM joined WHERE delivered_at IS NOT NULL AND estimated_at IS NOT NULL"
        f") SELECT "
        f"CASE WHEN delivered_at <= estimated_at THEN 'On time' ELSE 'Late' END AS \"Delivery Status\", "
        f"COUNT(DISTINCT order_id)::BIGINT AS \"Orders with Dates\", "
        f"ROUND(100.0 * COUNT(DISTINCT order_id) / NULLIF((SELECT COUNT(DISTINCT order_id) FROM timestamped), 0), 2) AS \"Share of Timestamped Orders (%)\", "
        f"COUNT(DISTINCT CASE WHEN review_score IS NOT NULL THEN order_id END)::BIGINT AS \"Reviewed Orders\", "
        f"ROUND(AVG(review_score), 2) AS \"Average Review Score\", "
        f"ROUND(AVG(CASE WHEN delivered_at > estimated_at "
        f"THEN DATE_DIFF('day', CAST(estimated_at AS DATE), CAST(delivered_at AS DATE)) END), 2) AS \"Average Delay Days\" "
        f"FROM timestamped GROUP BY 1 ORDER BY 1"
    )
    return {
        "intent": "delivery_review_comparison",
        "sql": sql,
        "title": "Review Scores & SLA Rate by Delivery Status (Timestamped Eligible Orders)",
        "metric": review_columns["review_score"],
        "dimension": "Delivery Status",
        "time_col": delivered_name,
        "grain": "eligible orders with delivered and estimated timestamps",
        "top_n": 2,
        "unit_hint": "",
        "unit_hints": {
            "Orders with Dates": "count",
            "Share of Timestamped Orders (%)": "percent",
            "Reviewed Orders": "count",
            "Average Review Score": "score",
            "Average Delay Days": "days",
        },
        "source_columns": {
            "Review Score": review_columns["review_score"],
            "Delivered Date": delivered_name,
            "Estimated Delivery Date": estimated_name,
        },
        "primary_metric_column": review_columns["review_score"],
    }


def _plan_delivery_sla_rate(
    question: str,
    table_schemas: list[dict[str, Any]] | None,
    *,
    metrics_registry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute canonical SLA / late-delivery breach rate over all delivered eligible timestamped orders."""
    if not re.search(r"\b(?:late|delay(?:ed)?|sla|breach)\b", question, re.I) or not re.search(
        r"\b(?:deliver(?:y|ies|ed)?|sla|breach|rate|percent(?:age)?|share)\b", question, re.I
    ):
        return None
    if re.search(r"\b(?:review|rating|score|by\s+month|monthly|by\s+state|by\s+category|trend)\b", question, re.I):
        return None
    tables = [table for table in (table_schemas or []) if isinstance(table, dict) and table.get("name")]
    candidates = []
    for table in tables:
        cols = {
            str(c.get("name") or "").casefold(): str(c.get("name") or "")
            for c in table.get("columns", []) if isinstance(c, dict) and c.get("name")
        }
        delivered = next((cols[k] for k in ("order_delivered_customer_date", "order_delivered_date", "delivered_at", "actual_delivery_date") if k in cols), None)
        estimated = next((cols[k] for k in ("order_estimated_delivery_date", "estimated_delivery_date", "estimated_delivery_at", "promised_delivery_date") if k in cols), None)
        if delivered and estimated:
            candidates.append((table, cols, delivered, estimated))
    if not candidates:
        return None
    table, cols, delivered_name, estimated_name = next(
        (c for c in candidates if "order" in str(c[0]["name"]).casefold() and "item" not in str(c[0]["name"]).casefold()),
        candidates[0],
    )
    t_ref = _q_ident(str(table["name"]))
    d_expr = f"TRY_CAST({_q_ident(delivered_name)} AS TIMESTAMP)"
    e_expr = f"TRY_CAST({_q_ident(estimated_name)} AS TIMESTAMP)"
    canonical_orders = (metrics_registry or {}).get("canonical_orders") if isinstance(metrics_registry, dict) else None
    elig_col_pref = str((canonical_orders or {}).get("eligibility_column") or "").strip().casefold()
    status_col = cols.get(elig_col_pref) or cols.get("order_status") or cols.get("status")
    excl_list = [str(s).strip().lower() for s in ((canonical_orders or {}).get("excluded_statuses") or ["canceled", "cancelled", "unavailable"]) if str(s).strip()]
    wants_unfiltered = bool(re.search(r"\b(?:raw|unfiltered|all\s+statuses|including\s+cancel(?:ed|led))\b", question, re.I))
    status_where = ""
    if status_col and excl_list and not wants_unfiltered:
        quoted_excl = ", ".join("'" + s.replace("'", "''") + "'" for s in excl_list)
        status_where = f" AND COALESCE(NULLIF(LOWER(TRIM(CAST({_q_ident(status_col)} AS VARCHAR))), ''), 'unknown') NOT IN ({quoted_excl})"
    sql = (
        f"WITH _sla_rows AS ("
        f"SELECT {d_expr} AS d_ts, {e_expr} AS e_ts FROM {t_ref} "
        f"WHERE {d_expr} IS NOT NULL AND {e_expr} IS NOT NULL{status_where}"
        f"), _sla_mode AS ("
        f"SELECT COALESCE(AVG(CASE WHEN EXTRACT(HOUR FROM e_ts) = 0 "
        f"AND EXTRACT(MINUTE FROM e_ts) = 0 AND EXTRACT(SECOND FROM e_ts) = 0 "
        f"THEN 1.0 ELSE 0.0 END), 0.0) > 0.95 AS use_calendar_date FROM _sla_rows"
        f") "
        f"SELECT "
        f"COUNT(*)::BIGINT AS \"Delivered Eligible Timestamped Orders\", "
        f"COUNT(*) FILTER (WHERE CASE WHEN (SELECT use_calendar_date FROM _sla_mode) "
        f"THEN CAST(d_ts AS DATE) > CAST(e_ts AS DATE) ELSE d_ts > e_ts END)::BIGINT AS \"Late Orders\", "
        f"ROUND(100.0 * COUNT(*) FILTER (WHERE CASE WHEN (SELECT use_calendar_date FROM _sla_mode) "
        f"THEN CAST(d_ts AS DATE) > CAST(e_ts AS DATE) ELSE d_ts > e_ts END) / NULLIF(COUNT(*), 0), 2) "
        f"AS \"Delivery SLA Breach Rate (%)\" "
        f"FROM _sla_rows"
    )
    return {
        "intent": "delivery_sla_summary",
        "sql": sql,
        "title": "Canonical Delivery SLA Breach Rate",
        "metric": "Delivery SLA Breach Rate (%)",
        "dimension": None,
        "time_col": delivered_name,
        "grain": "all delivered eligible orders with valid delivery and estimated timestamps",
        "top_n": 1,
        "unit_hint": "percent",
        "unit_hints": {
            "Delivered Eligible Timestamped Orders": "count",
            "Late Orders": "count",
            "Delivery SLA Breach Rate (%)": "percent",
        },
        "source_columns": {
            "Delivered Date": delivered_name,
            "Estimated Delivery Date": estimated_name,
        },
        "primary_metric_column": "Delivery SLA Breach Rate (%)",
    }


def plan_deterministic_analytical_sql(
    question: str,
    columns: list[dict[str, Any]],
    *,
    compact_context: dict[str, Any] | None = None,
    categorical_samples: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Plan a valid, read-only DuckDB analytical SQL query from question intent + semantic schema."""
    q_clean = " ".join(str(question or "").split()).strip()
    if not q_clean or not columns:
        return None
    q_lower = q_clean.lower()
    q_tokens = _norm_tokens(q_lower)

    schema = _infer_planner_schema(columns, compact_context=compact_context, categorical_samples=categorical_samples, evidence=evidence)
    if not schema["all_visible"]:
        return None

    query_schema = compact_context.get("query_schema") if isinstance(compact_context, dict) else None
    table_schemas = query_schema.get("tables") if isinstance(query_schema, dict) else None
    summary_ctx = ((compact_context.get("context") or {}).get("summary") or compact_context.get("summary") or {}) if isinstance(compact_context, dict) else {}
    forecast_artifact = summary_ctx.get("forecast") if isinstance(summary_ctx, dict) else None
    has_forecast = bool(isinstance(forecast_artifact, dict) and forecast_artifact.get("available") and forecast_artifact.get("forecast"))
    known_values = compact_context.get("known_values") if isinstance(compact_context, dict) else None
    missing = missing_schema_capability(
        q_clean,
        columns,
        table_schemas=table_schemas,
        has_forecast=has_forecast,
        categorical_samples=categorical_samples,
        known_values=known_values,
    )
    if missing:
        return {
            "intent": "schema_refusal",
            "refusal": f"The active dataset is missing {missing}, so I cannot compute this request.",
            "missing": missing,
        }
    if has_forecast and re.search(r"\b(forecast|forecasting|predict|prediction|project(?:ion)?)\b", q_lower):
        pts = forecast_artifact.get("forecast") or []
        val_fc = forecast_artifact.get("validation") or {}
        pts_text = "; ".join(
            f"{pt.get('period')}: {float(pt.get('value') or 0):,.2f} (95% CI {float(pt.get('ci_lower') or 0):,.2f}–{float(pt.get('ci_upper') or 0):,.2f})"
            for pt in pts
        )
        val_text = (
            f" Holdout validation ({val_fc.get('holdout_periods', 0)} periods): RMSE={val_fc.get('rmse')}, MAPE={float(val_fc['mape']) * 100:.1f}%."
            if isinstance(val_fc.get("mape"), (int, float))
            else ""
        )
        return {
            "intent": "forecast_summary",
            "artifact_answer": f"Deterministic short-horizon {forecast_artifact.get('method', 'time-series')} forecast ({forecast_artifact.get('grain', 'M')}): {pts_text}.{val_text}",
            "forecast": forecast_artifact,
            "sql": None,
        }
    if has_unmapped_requested_concepts(q_clean, columns, table_schemas=table_schemas):
        return None
    recent_period_cmp = _plan_recent_complete_period_comparison(q_clean, columns, compact_context, schema)
    if recent_period_cmp:
        return recent_period_cmp
    # Route statistical significance, hypothesis test, driver importance, and correlation
    # questions to precomputed statistical artifacts — never fall back to an unrelated rollup.
    is_stat_or_driver_question = bool(re.search(
        r"\b(?:hypothesis|anova|kruskal|chi[- ]?square|t[- ]?test|mann[- ]?whitney|p[- ]?value|"
        r"statistically\s+significant|statistical\s+significance|significance|"
        r"feature\s+importance|permutation\s+importance|predictors?|"
        r"correlat(?:e|ed|es|ion|ions)|pearson|spearman|"
        r"(?:key|top|main|primary|significant)?\s*drivers?)\b",
        q_lower,
    ))
    explicit_dim_in_stat = bool(re.search(r"\b(?:by|per|across|grouped\s+by)\s+[a-z0-9_]+", q_lower))
    categorical_driver_request = bool(
        re.search(r"\b(?:categorical|segment|dimension|group)\b", q_lower)
        and re.search(r"\b(?:impact|effect|significant|significance|driver|drivers|predictor|predictors|feature|features|anova|kruskal|chi)\b", q_lower)
    )
    if is_stat_or_driver_question and (
        categorical_driver_request
        or not explicit_dim_in_stat
        or re.search(r"\b(?:hypothesis|anova|kruskal|chi[- ]?square|t[- ]?test|p[- ]?value|significan|correlat|pearson|spearman|importance|predictor)\b", q_lower)
    ):
        ht_list = summary_ctx.get("hypothesis_tests") if isinstance(summary_ctx, dict) else None
        if (
            categorical_driver_request
            or re.search(r"\b(?:hypothesis|anova|kruskal|chi[- ]?square|t[- ]?test|p[- ]?value|significan)\b", q_lower)
        ):
            if isinstance(ht_list, list) and ht_list:
                return {
                    "intent": "hypothesis_summary",
                    "artifact_rows": ht_list,
                    "sql": None,
                    "title": "Categorical Statistical Hypothesis Tests (FDR-Adjusted)",
                }
            # Allow _persisted_artifact_query_result to read hypothesis_tests.csv directly
            return None
        fi_block = summary_ctx.get("feature_importance") if isinstance(summary_ctx, dict) else None
        if re.search(r"\b(?:driver|drivers|importance|predictor|predictors|feature)\b", q_lower) and isinstance(fi_block, dict) and fi_block.get("features"):
            return {
                "intent": "feature_importance_summary",
                "artifact_block": fi_block,
                "sql": None,
                "title": f"Predictive Drivers ({fi_block.get('metric', 'Target')})",
            }
        return None
    repeat_rate_plan = _plan_repeat_customer_rate(q_clean, columns, compact_context)
    if repeat_rate_plan:
        return repeat_rate_plan
    complete_period_plan = _plan_complete_period_ranking(q_clean, columns, compact_context, schema)
    if complete_period_plan:
        return complete_period_plan
    if re.search(r"\b(?:complete|completed)\s+months?\b", q_clean, re.I):
        registry = compact_context.get("metrics_registry") if isinstance(compact_context, dict) else None
        periods = registry.get("periods") if isinstance(registry, dict) else None
        if isinstance(periods, dict) and isinstance(periods.get("values"), list):
            grain = str(periods.get("grain") or "").strip().casefold()
            if grain and grain not in {"m", "month", "monthly", "months"}:
                return None
    registry_ctx = compact_context.get("metrics_registry") if isinstance(compact_context, dict) else None
    specialized = _plan_olist_payment_method(q_clean, table_schemas, metrics_registry=registry_ctx)
    if specialized:
        return specialized
    specialized = _plan_olist_delivery_review(q_clean, table_schemas)
    if specialized:
        return specialized
    specialized = _plan_delivery_sla_rate(q_clean, table_schemas, metrics_registry=registry_ctx)
    if specialized:
        return specialized

    multitable_plan = _plan_multitable_category_revenue(q_clean, query_schema)
    if multitable_plan:
        return multitable_plan

    if re.search(r"\b(?:quarantin[a-z]*|exclud[a-z]*|drop(?:ped|s)?|remov(?:ed|e|es)|retain(?:ed|s)?|flag(?:ged)?\s+vs)\b", q_lower) and re.search(
        r"\b(?:outlier[a-z]*|quarantin[a-z]*|rows?|iqr|flag(?:ged)?|impact)\b", q_lower
    ):
        return {
            "intent": "outlier_quarantine_reconciliation",
            "sql": None,
            "title": "Quarantined Exclusions vs Retained Statistical Outlier Flags",
        }

    if re.search(
        r"\b(?:how many|number of|count of)\s+(?:the\s+)?(?:rows?|records?|entries|observations)\b|"
        r"\b(?:row|record)\s+count\b",
        q_lower,
    ):
        return {
            "intent": "row_count",
            "sql": 'SELECT COUNT(*) AS "row_count" FROM active_dataset',
            "title": "Row Count",
            "metric": None,
            "dimension": None,
            "time_col": None,
            "grain": None,
            "top_n": 1,
            "unit_hint": "",
        }

    requested_totals = _requested_total_metrics(q_clean, schema)
    if requested_totals and not _extract_year_filters(q_lower):
        select_items = []
        for label, expression, _source in requested_totals:
            aggregate = expression if expression.startswith("COUNT(") else f"SUM(TRY_CAST({expression} AS DOUBLE))"
            select_items.append(f"COALESCE({aggregate}, 0) AS {_q_ident(label)}")
        return {
            "intent": "kpi_summary",
            "multitable_kpi": len(requested_totals) >= 2,
            "sql": f"SELECT {', '.join(select_items)} FROM active_dataset",
            "title": "Requested Totals" if len(requested_totals) >= 1 else "Requested Full Population Totals",
            "metric": None,
            "dimension": None,
            "time_col": None,
            "grain": None,
            "top_n": 1,
            "unit_hint": schema.get("currency_symbol") or "",
            "source_columns": {label: source for label, _expression, source in requested_totals},
            "unit_hints": {
                label: "count" if label == "Distinct Orders" else "currency"
                for label, _expression, _source in requested_totals
            },
        }

    metric, qm, metric_label, metric_match_score = _pick_metric_spec_with_score(q_lower, q_tokens, schema)
    ranking_measure = _requested_ranking_measure(q_clean, schema)
    if ranking_measure:
        metric = ranking_measure["name"]
        qm = _q_ident(metric)
        metric_label = re.sub(r"[_\-]+", " ", metric).strip().title()
    rfm_intent = bool(
        re.search(r"\b(rfm|cohort|loyal|loyalty|champion|hibernat|retention|at[- ]?risk)\b", q_lower)
        or re.search(r"\b(customer|client|account|user|patient|member)s?\s+(segment|segments|tier|tiers|value|distribution)\b", q_lower)
    )
    price_intent = bool(re.search(r"\b(?:price|unit\s+price|item\s+price|product\s+price)\b", q_lower))
    if rfm_intent:
        metric, qm, metric_label = _resolve_schema_monetary_metric(schema, metric, qm, metric_label)
    elif price_intent:
        metric, qm, metric_label = _resolve_schema_monetary_metric(
            schema,
            metric,
            qm,
            metric_label,
            prefer_unit_price=True,
        )
    timestamps = schema.get("timestamps") or []
    time_col = timestamps[0]["name"] if timestamps else None
    identifiers = schema.get("identifiers") or []
    entity_col = identifiers[0]["name"] if identifiers else None
    flag_cols = schema.get("flag_cols") or []
    unit_hint = schema.get("currency_symbol") or ""
    if metric and re.search(r"(qty|quantity|units|count|age|tenure|days|score|rating)", metric.lower()):
        unit_hint = ""

    def m_label(col: str | None) -> str:
        return _humanize_sql_header(re.sub(r"[_\-]+", " ", str(col or "Value")).strip() and str(col or "Value").replace(" ", "_"))

    # 0. Exact row / line-item lookup: "which single row has the highest revenue, and what are its invoice, code ...?"
    row_noun = r"(?:rows?|line\s*items?|lines|transactions?|records?|entries|order\s+lines?)"
    row_noun_singular = r"(?:row|line\s*item|line|transaction|record|entry|order\s+line)"
    extreme = r"(?:highest|largest|biggest|top|maximum|max|lowest|smallest|least|minimum|min)"
    is_row_lookup = bool(
        re.search(rf"\b(?:single|individual|one)\s+{row_noun}\b", q_lower)
        or re.search(rf"\b{extreme}\s+(?:\d+\s+)?(?:single\s+)?{row_noun}\b", q_lower)
        or re.search(rf"\b(?:single|individual|one)\s+{extreme}\b.{{0,50}}\b{row_noun}\b", q_lower)
        or re.search(rf"\b{extreme}\b.{{0,50}}\b(?:revenue|sales|gmv|turnover)\s+{row_noun}\b", q_lower)
        or re.search(rf"\bwhich\s+(?:single\s+)?{row_noun_singular}[^?]*\b{extreme}\b", q_lower)
    )
    if is_row_lookup and qm and not re.search(r"\b(group|grouped|by\s+(?:country|month|category|segment|sku|product|item))\b", q_lower):
        n_rows = re.search(r"\b(?:top|highest|largest|biggest|lowest|smallest)\s+(\d+)\b", q_lower)
        limit = max(1, min(10, int(n_rows.group(1)))) if n_rows else 1
        ascending = bool(re.search(r"\b(lowest|least|smallest|minimum|min)\b", q_lower))
        visible = [c["name"] for c in schema["all_visible"] if not _planner_is_internal(c["name"])][:12]
        select_list = ", ".join(_q_ident(name) for name in visible)
        year_filters = _extract_year_filters(q_lower)
        year_clause = ""
        if year_filters and time_col:
            years = ", ".join(str(year) for year in year_filters)
            year_clause = f" AND EXTRACT(YEAR FROM TRY_CAST({_q_ident(time_col)} AS TIMESTAMP)) IN ({years})"
        sql = (f"SELECT {select_list} FROM active_dataset WHERE {qm} IS NOT NULL{year_clause} "
               f"ORDER BY {qm} {'ASC' if ascending else 'DESC'} NULLS LAST LIMIT {limit}")
        return {
            "intent": "row_lookup",
            "sql": sql,
            "title": f"{'Lowest' if ascending else 'Highest'} {metric_label} {'row' if limit == 1 else f'{limit} rows'}",
            "metric": metric,
            "dimension": None,
            "time_col": time_col,
            "grain": None,
            "top_n": limit,
            "unit_hint": unit_hint,
        }

    # 1. Missing / Data Quality Intent
    if re.search(r"\b(missing|null|nulls|empty|incomplete|completeness|quality|duplicate|duplicates|unattributed)\b", q_lower):
        inspect_cols = []
        seen_c: set[str] = set()
        for bucket in (identifiers[:2], timestamps[:1], schema["measures"][:3], schema["dimensions"][:4]):
            for item in bucket:
                if item["name"] not in seen_c:
                    seen_c.add(item["name"])
                    inspect_cols.append(item["name"])
        if not inspect_cols:
            inspect_cols = [c["name"] for c in schema["all_visible"][:8]]
        unions = []
        for cname in inspect_cols[:8]:
            qc = _q_ident(cname)
            extra_val = (
                f", ROUND(COALESCE(SUM(CASE WHEN {qc} IS NULL OR TRIM(CAST({qc} AS VARCHAR)) = '' THEN {qm} ELSE 0 END), 0), 2)"
                if qm else ", 0.0"
            )
            unions.append(
                f"SELECT {_q_lit(cname)} AS \"Column\", "
                f"COUNT(*) AS \"Total Rows\", "
                f"SUM(CASE WHEN {qc} IS NOT NULL AND TRIM(CAST({qc} AS VARCHAR)) <> '' THEN 1 ELSE 0 END) AS \"Populated\", "
                f"SUM(CASE WHEN {qc} IS NULL OR TRIM(CAST({qc} AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS \"Missing Rows\", "
                f"ROUND(100.0 * SUM(CASE WHEN {qc} IS NULL OR TRIM(CAST({qc} AS VARCHAR)) = '' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS \"Missing (%)\""
                f"{extra_val} AS \"Unattributed {metric_label}\" "
                f"FROM active_dataset"
            )
        sql = " ".join(["WITH q AS (", " UNION ALL ".join(unions), ') SELECT * FROM q ORDER BY "Missing Rows" DESC, "Column" ASC'])
        return {
            "intent": "missing_quality",
            "sql": sql,
            "title": "Data Completeness & Unattributed Impact",
            "metric": metric,
            "dimension": None,
            "time_col": time_col,
            "grain": None,
            "top_n": len(inspect_cols[:8]),
            "unit_hint": unit_hint,
        }

    # 2. Outliers / Anomalies Intent
    if qm and re.search(r"\b(outlier|outliers|anomal(?:y|ies)|spike|spikes|extreme|unusual|abnormal|iqr)\b", q_lower):
        ml = metric_label
        dim = _pick_dimension_for_question(q_lower, q_tokens, schema, allow_high_card_explicit=False)
        dim_select = f"COALESCE(CAST({_q_ident(dim['name'])} AS VARCHAR), 'Unassigned')" if dim else "'Overall Dataset'"
        sql = (
            f"WITH base AS ("
            f" SELECT {dim_select} AS segment, {qm} AS val FROM active_dataset WHERE {qm} IS NOT NULL"
            f"), stats AS ("
            f" SELECT COUNT(*) AS n_rows,"
            f" QUANTILE_CONT(val, 0.25) AS q1,"
            f" QUANTILE_CONT(val, 0.50) AS med,"
            f" QUANTILE_CONT(val, 0.75) AS q3,"
            f" COALESCE(SUM(val), 0) AS grand_total FROM base"
            f"), bounds AS ("
            f" SELECT *, (q3 - q1) AS iqr,"
            f" (q3 + 1.5 * (q3 - q1)) AS hi_fence,"
            f" (q1 - 1.5 * (q3 - q1)) AS lo_fence FROM stats"
            f"), flagged AS ("
            f" SELECT base.segment, base.val, b.n_rows, b.grand_total, b.hi_fence, b.lo_fence"
            f" FROM base CROSS JOIN bounds b"
            f" WHERE b.iqr > 0 AND (base.val > b.hi_fence OR base.val < b.lo_fence)"
            f") "
            f"SELECT segment AS \"{(m_label(dim['name']) if dim else 'Scope')}\", "
            f"COUNT(*) AS \"Outlier Rows\", "
            f"ROUND(100.0 * COUNT(*) / NULLIF(MAX(n_rows), 0), 2) AS \"Row Share (%)\", "
            f"ROUND(SUM(val), 2) AS \"Outlier {ml}\", "
            f"ROUND(MAX(val), 2) AS \"Peak {ml}\", "
            f"ROUND(MAX(hi_fence), 2) AS \"Upper IQR Fence\", "
            f"ROUND(100.0 * SUM(val) / NULLIF(MAX(grand_total), 0), 2) AS \"Value Share (%)\" "
            f"FROM flagged GROUP BY 1 ORDER BY COUNT(*) DESC, SUM(ABS(val)) DESC LIMIT 10"
        )
        return {
            "intent": "anomalies",
            "sql": sql,
            "title": f"{ml} Outlier & Extreme Value Analysis",
            "metric": metric,
            "dimension": dim["name"] if dim else None,
            "time_col": time_col,
            "grain": None,
            "top_n": 10,
            "unit_hint": unit_hint,
        }

    # 3. Return / Cancellation / Churn Rate Intent
    explicit_status_count_breakdown = bool(
        re.search(r"\b(?:order\s+counts?|count\s+of\s+orders?)\b", q_lower)
        and re.search(r"\b(?:order[_ ]status|status|state)\b", q_lower)
    )
    if (
        re.search(r"\b(return|returns|cancel|cancelled|canceled|cancellation|refund|refunds|void|chargeback|churn|churned|attrition|leakage|negative|default|readmission)\b", q_lower)
        and not explicit_status_count_breakdown
    ):
        ml = metric_label
        flag_c = flag_cols[0]["name"] if flag_cols else None
        if not flag_c:
            flag_c = next(
                (m["name"] for m in schema["measures"] if re.search(r"(churn|attrit|default|readmit|cancel|return)", m["snake"])),
                None,
            )
        explicit_dim = _pick_dimension_for_question(q_lower, q_tokens, schema, allow_high_card_explicit=True)
        has_dim_cue = bool(
            explicit_dim
            and flag_c
            and explicit_dim["name"] != flag_c
            and re.search(r"\b(by|across|compare|which|highest|lowest|top|bottom|per)\b", q_lower)
            and _col_match_score(q_lower, q_tokens, explicit_dim["name"], _DIM_SYNONYM_PATTERNS) >= 35.0
        )
        if flag_c and has_dim_cue and not re.search(r"\b(negative|reversal)\b", q_lower):
            qf = _q_ident(flag_c)
            qd = _q_ident(explicit_dim["name"])
            dl = m_label(explicit_dim["name"])
            fl = m_label(flag_c)
            filters = _detect_value_filters(q_lower, schema, exclude_col=explicit_dim["name"])
            where_parts = [f"{qd} IS NOT NULL", f"TRIM(CAST({qd} AS VARCHAR)) <> ''"]
            for fc, fv in filters:
                if fc != flag_c:
                    where_parts.append(f"LOWER(CAST({_q_ident(fc)} AS VARCHAR)) = LOWER({_q_lit(fv)})")
            where_clause = " AND ".join(where_parts)
            pos_expr = (
                f"(LOWER(TRIM(CAST({qf} AS VARCHAR))) IN ('yes', 'y', 'true', '1', 'churned', 'canceled', 'cancelled', 'returned', 'default', 'defaulted', 'left', 'attrited') "
                f"OR COALESCE(TRY_CAST({qf} AS DOUBLE), 0) > 0)"
            )
            order_dir = "ASC" if re.search(r"\b(lowest|least|bottom|best|smallest)\b", q_lower) else "DESC"
            val_col = f", ROUND(COALESCE(SUM({qm}), 0), 2) AS \"Total {ml}\"" if (qm and explicit_dim["name"] != metric and flag_c != metric) else ""
            sql = (
                f"SELECT CAST({qd} AS VARCHAR) AS \"{dl}\", COUNT(*) AS \"Records\", "
                f"SUM(CASE WHEN {pos_expr} THEN 1 ELSE 0 END) AS \"Positive {fl}\", "
                f"ROUND(100.0 * SUM(CASE WHEN {pos_expr} THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS \"{fl} Rate (%)\""
                f"{val_col} "
                f"FROM active_dataset WHERE {where_clause} GROUP BY 1 ORDER BY \"{fl} Rate (%)\" {order_dir}, COUNT(*) DESC LIMIT 12"
            )
            return {
                "intent": "flag_rate_by_dimension",
                "sql": sql,
                "title": f"{fl} Rate by {dl}",
                "metric": flag_c,
                "dimension": explicit_dim["name"],
                "time_col": time_col,
                "grain": None,
                "top_n": 12,
                "unit_hint": "",
            }
        if flag_c and not re.search(r"\b(negative|reversal)\b", q_lower):
            qf = _q_ident(flag_c)
            filters = _detect_value_filters(q_lower, schema, exclude_col=flag_c)
            filter_sql = " AND ".join(
                f"LOWER(CAST({_q_ident(fc)} AS VARCHAR)) = LOWER({_q_lit(fv)})"
                for fc, fv in filters
            )
            where_clause = f" WHERE {filter_sql}" if filter_sql else ""
            val_expr = f", ROUND(COALESCE(SUM({qm}), 0), 2) AS \"Total {ml}\", ROUND(100.0 * COALESCE(SUM({qm}), 0) / NULLIF((SELECT SUM({qm}) FROM active_dataset{where_clause + (' AND ' if where_clause else ' WHERE ')}{qm} IS NOT NULL), 0), 2) AS \"Value Share (%)\"" if qm else ""
            sql = (
                f"WITH tot AS (SELECT COUNT(*) AS n_all FROM active_dataset{where_clause}) "
                f"SELECT COALESCE(CAST({qf} AS VARCHAR), 'Unknown') AS \"{m_label(flag_c)}\", "
                f"COUNT(*) AS \"Records\", "
                f"ROUND(100.0 * COUNT(*) / NULLIF((SELECT n_all FROM tot), 0), 2) AS \"Row Rate (%)\""
                f"{val_expr} "
                f"FROM active_dataset{where_clause} GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 12"
            )
            return {
                "intent": "return_cancel_rate",
                "sql": sql,
                "title": f"{m_label(flag_c)} Rate & Impact Breakdown",
                "metric": metric,
                "dimension": flag_c,
                "time_col": time_col,
                "grain": None,
                "top_n": 12,
                "unit_hint": unit_hint,
            }
        if qm:
            qty_col = next((m["name"] for m in schema["measures"] if re.search(r"(qty|quantity|units)", m["snake"])), None)
            cond = f"(val < 0 OR qty_v < 0)" if qty_col else f"val < 0"
            qty_sel = f", {_q_ident(qty_col)} AS qty_v" if qty_col else ""
            sql = (
                f"WITH base AS (SELECT {qm} AS val{qty_sel} FROM active_dataset WHERE {qm} IS NOT NULL), "
                f"classified AS ("
                f" SELECT CASE WHEN {cond} THEN 'Reversed / Return / Negative' ELSE 'Completed / Positive' END AS bucket, val"
                f" FROM base"
                f"), tot AS (SELECT COUNT(*) AS n_all, SUM(ABS(val)) AS abs_all FROM classified) "
                f"SELECT bucket AS \"Outcome\", COUNT(*) AS \"Records\", "
                f"ROUND(100.0 * COUNT(*) / NULLIF((SELECT n_all FROM tot), 0), 2) AS \"Row Share (%)\", "
                f"ROUND(SUM(val), 2) AS \"Net {ml}\", "
                f"ROUND(SUM(ABS(val)), 2) AS \"Gross Exposure\", "
                f"ROUND(100.0 * SUM(ABS(val)) / NULLIF((SELECT abs_all FROM tot), 0), 2) AS \"Value Share (%)\" "
                f"FROM classified GROUP BY 1 ORDER BY COUNT(*) DESC"
            )
            return {
                "intent": "return_cancel_rate",
                "sql": sql,
                "title": "Return / Cancellation & Reversal Exposure",
                "metric": metric,
                "dimension": None,
                "time_col": time_col,
                "grain": None,
                "top_n": 5,
                "unit_hint": unit_hint,
            }

    # 4. Risk Summary Intent
    if re.search(r"(?<![-\w])(?:risk|risks|vulnerab|exposure|warning|warnings|alert|alerts|caveat|issue|issues|weakness)\b", q_lower):
        dim = _pick_dimension_for_question(q_lower, q_tokens, schema, allow_high_card_explicit=False)
        ctes: list[str] = []
        selects: list[str] = []
        if qm and dim:
            qd = _q_ident(dim["name"])
            ml = metric_label
            ctes.append(
                f"r_conc AS ("
                f"SELECT 'Concentration Risk' AS \"Risk Area\", "
                f"'Top ' || {_q_lit(m_label(dim['name']))} || ' (' || COALESCE((SELECT CAST({qd} AS VARCHAR) FROM active_dataset WHERE {qd} IS NOT NULL AND {qm} IS NOT NULL GROUP BY {qd} ORDER BY SUM({qm}) DESC LIMIT 1), 'N/A') || ')' AS \"Indicator\", "
                f"ROUND(100.0 * COALESCE((SELECT SUM({qm}) FROM active_dataset WHERE {qd} IS NOT NULL AND {qm} IS NOT NULL GROUP BY {qd} ORDER BY SUM({qm}) DESC LIMIT 1), 0) / NULLIF((SELECT SUM({qm}) FROM active_dataset WHERE {qm} IS NOT NULL), 0), 2) AS \"Share (%)\", "
                f"ROUND(COALESCE((SELECT SUM({qm}) FROM active_dataset WHERE {qd} IS NOT NULL AND {qm} IS NOT NULL GROUP BY {qd} ORDER BY SUM({qm}) DESC LIMIT 1), 0), 2) AS \"Exposure ({ml})\" "
                f"FROM active_dataset LIMIT 1)"
            )
            selects.append("SELECT * FROM r_conc")
        if entity_col:
            qe = _q_ident(entity_col)
            qm_val = f"ROUND(COALESCE(SUM(CASE WHEN {qe} IS NULL OR TRIM(CAST({qe} AS VARCHAR)) = '' THEN {qm} ELSE 0 END), 0), 2)" if qm else "0.0"
            ctes.append(
                f"r_unattr AS ("
                f"SELECT 'Unattributed Records' AS \"Risk Area\", "
                f"'Missing ' || {_q_lit(m_label(entity_col))} AS \"Indicator\", "
                f"ROUND(100.0 * SUM(CASE WHEN {qe} IS NULL OR TRIM(CAST({qe} AS VARCHAR)) = '' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS \"Share (%)\", "
                f"{qm_val} AS \"Exposure ({metric_label})\" FROM active_dataset)"
            )
            selects.append("SELECT * FROM r_unattr")
        if qm:
            ml = metric_label
            ctes.append(
                f"r_neg AS ("
                f"SELECT 'Reversal / Negative Flow' AS \"Risk Area\", "
                f"'Negative ' || {_q_lit(ml)} || ' Records' AS \"Indicator\", "
                f"ROUND(100.0 * SUM(CASE WHEN {qm} < 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS \"Share (%)\", "
                f"ROUND(COALESCE(SUM(CASE WHEN {qm} < 0 THEN ABS({qm}) ELSE 0 END), 0), 2) AS \"Exposure ({ml})\" FROM active_dataset)"
            )
            selects.append("SELECT * FROM r_neg")
            ctes.append(
                f"r_out AS ("
                f"WITH mv AS (SELECT {qm} AS val FROM active_dataset WHERE {qm} IS NOT NULL), "
                f"f AS (SELECT QUANTILE_CONT(val, 0.75) + 1.5 * (QUANTILE_CONT(val, 0.75) - QUANTILE_CONT(val, 0.25)) AS hi FROM mv) "
                f"SELECT 'Extreme Value Skew' AS \"Risk Area\", "
                f"'Values Above Upper IQR Fence' AS \"Indicator\", "
                f"ROUND(100.0 * COALESCE((SELECT COUNT(*) FROM mv CROSS JOIN f WHERE val > hi), 0) / NULLIF((SELECT COUNT(*) FROM active_dataset), 0), 2) AS \"Share (%)\", "
                f"ROUND(COALESCE((SELECT SUM(val) FROM mv CROSS JOIN f WHERE val > hi), 0), 2) AS \"Exposure ({ml})\" FROM active_dataset LIMIT 1)"
            )
            selects.append("SELECT * FROM r_out")
        if ctes and selects:
            sql = "WITH " + ", ".join(ctes) + " " + " UNION ALL ".join(selects)
            return {
                "intent": "risk_summary",
                "sql": sql,
                "title": "Dataset Risk & Concentration Audit",
                "metric": metric,
                "dimension": dim["name"] if dim else None,
                "time_col": time_col,
                "grain": None,
                "top_n": len(selects),
                "unit_hint": unit_hint,
            }

    # 5. Customer / RFM / Entity Segments Intent
    if qm and entity_col and rfm_intent:
        qe = _q_ident(entity_col)
        ml = metric_label
        if time_col:
            qt = _q_ident(time_col)
            sql = (
                f"WITH ts_ref AS (SELECT MAX(TRY_CAST({qt} AS TIMESTAMP)) AS max_ts FROM active_dataset), "
                f"cust AS ("
                f" SELECT CAST({qe} AS VARCHAR) AS eid, COUNT(*) AS freq, COALESCE(SUM({qm}), 0) AS monetary,"
                f" GREATEST(0, COALESCE(DATEDIFF('day', MAX(TRY_CAST({qt} AS TIMESTAMP)), (SELECT max_ts FROM ts_ref)), 0)) AS rec_days"
                f" FROM active_dataset WHERE {qe} IS NOT NULL AND TRIM(CAST({qe} AS VARCHAR)) <> '' AND {qm} IS NOT NULL GROUP BY 1"
                f"), scored AS ("
                f" SELECT *, NTILE(5) OVER (ORDER BY rec_days DESC) AS r_s,"
                f" CASE WHEN freq >= 4 THEN 5 WHEN freq = 3 THEN 4 WHEN freq = 2 THEN 3 ELSE 1 END AS f_s,"
                f" NTILE(5) OVER (ORDER BY monetary ASC) AS m_s FROM cust"
                f"), seg AS ("
                f" SELECT *, CASE"
                f" WHEN freq > 1 AND r_s >= 4 AND f_s >= 4 AND m_s >= 4 THEN 'Champions'"
                f" WHEN freq > 1 AND f_s >= 4 AND m_s >= 3 THEN 'Loyal'"
                f" WHEN freq <= 1 AND r_s >= 4 AND m_s <= 3 THEN 'New Customers'"
                f" WHEN r_s >= 3 THEN 'Promising'"
                f" WHEN r_s <= 2 AND (freq > 1 OR m_s >= 4) THEN 'At Risk'"
                f" ELSE 'Hibernating' END AS segment FROM scored"
                f"), tot AS (SELECT COUNT(*) AS n_ent, SUM(monetary) AS v_ent FROM seg) "
                f"SELECT segment AS \"Segment\", COUNT(*) AS \"Entities\", "
                f"ROUND(100.0 * COUNT(*) / NULLIF((SELECT n_ent FROM tot), 0), 2) AS \"Entity Share (%)\", "
                f"ROUND(SUM(monetary), 2) AS \"Total {ml}\", "
                f"ROUND(AVG(monetary), 2) AS \"Avg {ml}\", "
                f"ROUND(AVG(freq), 1) AS \"Avg Freq\", "
                f"ROUND(AVG(rec_days), 0) AS \"Avg Recency (Days)\", "
                f"ROUND(100.0 * SUM(monetary) / NULLIF((SELECT v_ent FROM tot), 0), 2) AS \"Value Share (%)\" "
                f"FROM seg GROUP BY 1 ORDER BY SUM(monetary) DESC"
            )
        else:
            sql = (
                f"WITH cust AS ("
                f" SELECT CAST({qe} AS VARCHAR) AS eid, COUNT(*) AS freq, COALESCE(SUM({qm}), 0) AS monetary"
                f" FROM active_dataset WHERE {qe} IS NOT NULL AND TRIM(CAST({qe} AS VARCHAR)) <> '' AND {qm} IS NOT NULL GROUP BY 1"
                f"), scored AS ("
                f" SELECT *, NTILE(4) OVER (ORDER BY monetary ASC) AS tier_num FROM cust"
                f"), seg AS ("
                f" SELECT *, CASE tier_num WHEN 4 THEN 'Top Quartile (VIP)' WHEN 3 THEN 'Upper-Mid Tier' WHEN 2 THEN 'Lower-Mid Tier' ELSE 'Occasional / Entry' END AS segment FROM scored"
                f"), tot AS (SELECT COUNT(*) AS n_ent, SUM(monetary) AS v_ent FROM seg) "
                f"SELECT segment AS \"Segment\", COUNT(*) AS \"Entities\", "
                f"ROUND(100.0 * COUNT(*) / NULLIF((SELECT n_ent FROM tot), 0), 2) AS \"Entity Share (%)\", "
                f"ROUND(SUM(monetary), 2) AS \"Total {ml}\", "
                f"ROUND(AVG(monetary), 2) AS \"Avg {ml}\", "
                f"ROUND(AVG(freq), 1) AS \"Avg Freq\", "
                f"ROUND(100.0 * SUM(monetary) / NULLIF((SELECT v_ent FROM tot), 0), 2) AS \"Value Share (%)\" "
                f"FROM seg GROUP BY 1 ORDER BY SUM(monetary) DESC"
            )
        return {
            "intent": "rfm_segments",
            "sql": sql,
            "title": f"{m_label(entity_col)} Value & RFM Segmentation",
            "metric": metric,
            "dimension": entity_col,
            "time_col": time_col,
            "grain": None,
            "top_n": 6,
            "unit_hint": unit_hint,
        }

    year_filters = _extract_year_filters(q_lower)
    n_match = re.search(r"\b(?:top|bottom|highest|lowest|best|worst|first|largest|smallest)\s+(\d{1,2})\b", q_lower)
    is_bottom = bool(re.search(r"\b(bottom|lowest|worst|smallest|least|weakest)\b", q_lower))
    is_top_n = bool(n_match or is_bottom or re.search(r"\b(top|bottom|highest|lowest|best|worst|largest|smallest|leading|most)\b", q_lower))
    is_breakdown = bool(re.search(r"\b(by|breakdown|break down|per|across|split|compare|comparison|segment|category|mix|distribution|vary|varies|variation)\b", q_lower))
    is_time_series_question = bool(re.search(r"\b(month|monthly|week|weekly|quarter|quarterly|yearly|annual|daily|trend|trends|over time|time series|growth|mom|yoy|season|seasonal)\b", q_lower))
    asks_year_filtered_metric = bool(re.search(r"\b(revenue|sales|gmv|turnover|mrr|arr|bookings|amount|profit|price|value)\b", q_lower))
    if year_filters and time_col and qm and asks_year_filtered_metric and not is_top_n and not is_breakdown and not is_time_series_question:
        qt = _q_ident(time_col)
        years = ", ".join(str(year) for year in year_filters)
        where = "(" + " OR ".join(
            f"(TRY_CAST({qt} AS DATE) >= DATE '{year}-01-01' AND "
            f"TRY_CAST({qt} AS DATE) < DATE '{year + 1}-01-01')"
            for year in year_filters
        ) + ")"
        sql = (
            f"SELECT 'Total {metric_label}' AS \"Metric\", CAST(ROUND(COALESCE(SUM({qm}), 0), 2) AS VARCHAR) AS \"Value\", "
            f"'Filtered to {', '.join(str(year) for year in year_filters)}' AS \"Context\" FROM active_dataset WHERE {where} "
            f"UNION ALL SELECT 'Average {metric_label}', CAST(ROUND(COALESCE(AVG({qm}), 0), 2) AS VARCHAR), 'Per matching record' FROM active_dataset WHERE {where} "
            f"UNION ALL SELECT 'Records', CAST(COUNT(*) AS VARCHAR), 'Matching records' FROM active_dataset WHERE {where}"
        )
        return {
            "intent": "kpi_summary",
            "sql": sql,
            "title": f"{', '.join(str(year) for year in year_filters)} {metric_label} Summary",
            "metric": metric,
            "dimension": None,
            "time_col": time_col,
            "grain": None,
            "top_n": 1,
            "unit_hint": unit_hint,
        }
    # Do not let "in the year 2011" trigger Time Trend when the user asks for top/least/breakdown by a business dimension
    explicit_non_time_cue = bool(year_filters and (is_top_n or is_breakdown) and not re.search(r"\b(month|monthly|week|weekly|quarter|quarterly|daily|trend|trends|over time|time series|growth|mom|yoy)\b", q_lower))

    # 6. Time Trend Intent
    if time_col and not explicit_non_time_cue and re.search(r"\b(month|monthly|week|weekly|quarter|quarterly|year|yearly|annual|daily|trend|trends|over time|time series|growth|mom|yoy|season|seasonal|peak|trough)\b", q_lower):
        grain = "month"
        fmt = "%Y-%m"
        if re.search(r"\b(year|yearly|annual|yoy)\b", q_lower) and not re.search(r"\bmonth", q_lower):
            grain, fmt = "year", "%Y"
        elif re.search(r"\b(quarter|quarterly|qtr)\b", q_lower):
            grain, fmt = "quarter", "%Y-%m"
        elif re.search(r"\b(week|weekly)\b", q_lower):
            grain, fmt = "week", "%Y-%m-%d"
        elif re.search(r"\b(day|daily)\b", q_lower):
            grain, fmt = "day", "%Y-%m-%d"

        qt = _q_ident(time_col)
        filters = _detect_value_filters(q_lower, schema)
        where_extra = "".join(
            f" AND LOWER(CAST({_q_ident(fc)} AS VARCHAR)) = LOWER({_q_lit(fv)})"
            for fc, fv in filters
        )
        if year_filters:
            yr_list = ", ".join(str(y) for y in year_filters)
            where_extra += f" AND EXTRACT(YEAR FROM TRY_CAST({qt} AS TIMESTAMP)) IN ({yr_list})"

        if qm:
            ml = metric_label
            period_expr = (
                f"strftime(DATE_TRUNC('quarter', _ts), '%Y') || '-Q' || CAST(EXTRACT(quarter FROM DATE_TRUNC('quarter', _ts)) AS VARCHAR)"
                if grain == "quarter" else f"strftime(DATE_TRUNC('{grain}', _ts), '{fmt}')"
            )
            sql = (
                f"WITH base AS ("
                f" SELECT TRY_CAST({qt} AS TIMESTAMP) AS _ts, {qm} AS _m"
                f" FROM active_dataset WHERE TRY_CAST({qt} AS TIMESTAMP) IS NOT NULL{where_extra}"
                f"), agg AS ("
                f" SELECT DATE_TRUNC('{grain}', _ts) AS _p_ts, {period_expr} AS period,"
                f" COUNT(*) AS records, ROUND(COALESCE(SUM(_m), 0), 2) AS total_val, ROUND(COALESCE(AVG(_m), 0), 2) AS avg_val"
                f" FROM base GROUP BY 1, 2"
                f"), wd AS ("
                f" SELECT *, LAG(total_val) OVER (ORDER BY _p_ts) AS prev_val, SUM(total_val) OVER () AS g_tot FROM agg"
                f"), rec AS ("
                f" SELECT _p_ts, period AS \"Period\", records AS \"Records\", total_val AS \"Total {ml}\", avg_val AS \"Avg {ml}\","
                f" ROUND(100.0 * (total_val - prev_val) / NULLIF(ABS(prev_val), 0), 2) AS \"Change (%)\","
                f" ROUND(100.0 * total_val / NULLIF(g_tot, 0), 2) AS \"Share (%)\" FROM wd ORDER BY _p_ts DESC LIMIT 24"
                f") SELECT \"Period\", \"Records\", \"Total {ml}\", \"Avg {ml}\", \"Change (%)\", \"Share (%)\" FROM rec ORDER BY \"Period\" ASC"
            )
        else:
            sql = (
                f"WITH base AS (SELECT TRY_CAST({qt} AS TIMESTAMP) AS _ts FROM active_dataset WHERE TRY_CAST({qt} AS TIMESTAMP) IS NOT NULL{where_extra}), "
                f"agg AS (SELECT DATE_TRUNC('{grain}', _ts) AS _p_ts, strftime(DATE_TRUNC('{grain}', _ts), '{fmt}') AS period, COUNT(*) AS records FROM base GROUP BY 1, 2), "
                f"rec AS (SELECT _p_ts, period AS \"Period\", records AS \"Records\", ROUND(100.0 * records / NULLIF(SUM(records) OVER (), 0), 2) AS \"Share (%)\" FROM agg ORDER BY _p_ts DESC LIMIT 24) "
                f"SELECT \"Period\", \"Records\", \"Share (%)\" FROM rec ORDER BY \"Period\" ASC"
            )
        return {
            "intent": "time_trend",
            "sql": sql,
            "title": f"{grain.title()} {metric_label} Trend" if qm else f"{grain.title()} Record Volume Trend",
            "metric": metric,
            "dimension": filters[0][0] if filters else None,
            "time_col": time_col,
            "grain": grain,
            "top_n": 24,
            "unit_hint": unit_hint,
        }

    # 7. Top / Bottom N or Breakdown by Dimension
    explicit_dim_requested = bool(
        re.search(r"\b(?:by|across|per|split\s+by|grouped\s+by)\s+[a-z0-9_]", q_lower)
        or re.search(r"\b(?:top|bottom|best|worst|leading|highest|lowest|which)\s+(?:\d{1,2}\s+)?[a-z]", q_lower)
    )
    dim = _pick_dimension_for_question(
        q_lower,
        q_tokens,
        schema,
        allow_high_card_explicit=True,
        allow_default_fallback=not explicit_dim_requested,
    )
    if explicit_dim_requested and dim is None and (is_top_n or is_breakdown):
        return None
    explicit_count_request = bool(
        re.search(r"\b(?:count|counts|how\s+many|number\s+of|records?|rows?|orders?|customers?|items?|products?)\b", q_lower)
    )
    explicit_metric_clause = re.search(
        r"\b(?:what\s+is|show|compare|calculate|compute|by)\s+(?:our\s+|the\s+)?(?P<phrase>[a-z][a-z0-9_ ]{2,40})",
        q_lower,
    )
    if (
        (is_top_n or is_breakdown)
        and dim is not None
        and qm
        and metric_match_score <= 0.0
        and not ranking_measure
        and not explicit_count_request
        and not rfm_intent
        and not price_intent
        and explicit_metric_clause
    ):
        # Do not silently substitute the first unrelated numeric measure (e.g. freight_value)
        # when the user asked for an unmapped metric concept.
        phrase = explicit_metric_clause.group("phrase").strip()
        dim_tokens = _norm_tokens(re.sub(r"[^a-z0-9]+", " ", dim["name"].casefold()))
        phrase_tokens = _norm_tokens(phrase) - {
            "top", "bottom", "best", "worst", "most", "least", "highest", "lowest", "largest", "smallest",
            "average", "avg", "mean", "total", "sum", "overall", "the", "a", "an", "our", "all",
        }
        if phrase_tokens and not (phrase_tokens <= dim_tokens):
            return None
    if (
        dim
        and re.search(r"\b(?:order\s+counts?|count\s+of\s+orders?)\b", q_lower)
        and re.search(r"(?:^|_)(?:status|state)(?:_|$)", re.sub(r"[^a-z0-9]+", "_", dim["name"].casefold()))
    ):
        order_ids = [
            item for item in (schema.get("identifiers") or [])
            if (not item.get("table") or item.get("table") == "active_dataset")
            and re.search(r"order", item["snake"])
            and re.search(r"(?:^|_)(?:id|key|number)(?:_|$)", item["snake"])
        ]
        order_id = next((item["name"] for item in order_ids if item["snake"] == "order_id"), None)
        order_id = order_id or (order_ids[0]["name"] if order_ids else None)
        count_expr = f"COUNT(DISTINCT {_q_ident(order_id)})" if order_id else "COUNT(*)"
        status_col = _q_ident(dim["name"])
        sql = (
            f"SELECT CAST({status_col} AS VARCHAR) AS {_q_ident(m_label(dim['name']))}, "
            f"{count_expr} AS order_count FROM active_dataset "
            f"WHERE {status_col} IS NOT NULL GROUP BY 1 ORDER BY order_count DESC, 1"
        )
        return {
            "intent": "breakdown",
            "sql": sql,
            "title": f"Order Counts by {m_label(dim['name'])}",
            "metric": "order_count",
            "dimension": dim["name"],
            "time_col": time_col,
            "grain": None,
            "top_n": None,
            "unit_hint": "",
            "unit_hints": {m_label(dim["name"]): "text", "order_count": "count"},
            "source_columns": {"order_count": order_id or ""},
        }
    if (is_top_n or is_breakdown) and dim is not None:
        top_n = max(1, min(25, int(n_match.group(1)))) if n_match else (5 if is_top_n else 10)
        qd = _q_ident(dim["name"])
        dl = m_label(dim["name"])
        secondary_aggs: list[tuple[str, str, str, str]] = []
        filters = _detect_value_filters(q_lower, schema, exclude_col=dim["name"])
        where_parts = [
            f"{qd} IS NOT NULL",
            f"TRIM(CAST({qd} AS VARCHAR)) <> ''",
            f"LOWER(TRIM(CAST({qd} AS VARCHAR))) NOT IN ('nan', 'none', 'null', 'null (unnamed)', '(null)', '(unnamed)')",
        ]
        for fc, fv in filters:
            where_parts.append(f"LOWER(CAST({_q_ident(fc)} AS VARCHAR)) = LOWER({_q_lit(fv)})")
        if year_filters and time_col:
            qt = _q_ident(time_col)
            yr_list = ", ".join(str(y) for y in year_filters)
            where_parts.append(f"TRY_CAST({qt} AS TIMESTAMP) IS NOT NULL AND EXTRACT(YEAR FROM TRY_CAST({qt} AS TIMESTAMP)) IN ({yr_list})")
        where_clause = " AND ".join(where_parts)
        order_dir = "ASC" if is_bottom else "DESC"

        if qm:
            ml = metric_label
            metric_meta = next((m for m in schema.get("measures") or [] if m["name"] == metric), None)
            is_rate_metric = bool(
                (metric and re.search(r"(rate|ratio|pct|percent|percentage|score|rating|margin|discount|delay|duration|days|tenure|ltv|dti|age|unit_?price|avg|average|mean)", metric.lower()))
                or (metric_meta and metric_meta.get("cardinality") == 2)
            )
            average_primary_requested = bool(
                ranking_measure
                and re.search(r"\b(average|avg|mean)\b", str(ranking_measure.get("requested_phrase") or ""))
            )
            if average_primary_requested:
                agg_fn = "AVG"
            else:
                agg_fn = "SUM"
            average_mentions = re.finditer(
                r"\b(?:average|avg|mean)\s+(?P<phrase>[a-z0-9_ ]{2,48}?)(?=,|\band\b|\balong with\b|\bin\b|\bfor\b|\bto\b|[?.!]|$)",
                q_lower,
            )
            for mention in average_mentions:
                phrase = mention.group("phrase").strip()
                if not phrase:
                    continue
                phrase_tokens = _norm_tokens(phrase)
                candidates = [
                    item for item in (schema.get("measures") or [])
                    if item["name"] != metric and (not item.get("table") or item.get("table") == "active_dataset")
                ]
                best_secondary = max(
                    candidates,
                    key=lambda item: _col_match_score(phrase, phrase_tokens, item["name"], _MEASURE_SYNONYM_PATTERNS),
                    default=None,
                )
                if best_secondary is not None:
                    score = _col_match_score(phrase, phrase_tokens, best_secondary["name"], _MEASURE_SYNONYM_PATTERNS)
                    if score >= 45:
                        sec_name = best_secondary["name"]
                        sec_unit = _column_unit_class(sec_name)
                        if sec_unit == "count":
                            sec_unit = "number"
                        alias = f"Avg {m_label(sec_name)}"
                        if not any(item[0] == alias for item in secondary_aggs):
                            secondary_aggs.append((alias, _q_ident(sec_name), sec_name, sec_unit))

            for entity in schema.get("identifiers") or []:
                if entity.get("table") and entity.get("table") != "active_dataset":
                    continue
                name = entity["name"]
                snake = entity["snake"]
                noun = next((kind for kind in ("seller", "customer", "order", "product") if re.search(rf"\b{kind}s?\b", q_lower) and re.search(rf"\b{kind}\b", snake)), None)
                if noun and re.search(rf"\b(?:count|number|distinct|unique)\b.{{0,30}}\b{noun}s?\b|\b{noun}s?\b.{{0,30}}\b(?:count|distinct|unique)\b", q_lower):
                    alias = f"Distinct {noun.title()}s"
                    if not any(item[0] == alias for item in secondary_aggs):
                        secondary_aggs.append((alias, _q_ident(name), name, "count"))

            secondary_select = "".join(
                f", {('COUNT(DISTINCT ' + expression + ')') if unit == 'count' else ('AVG(TRY_CAST(' + expression + ' AS DOUBLE))')} AS {_q_ident(alias)}"
                for alias, expression, _source, unit in secondary_aggs
            )
            secondary_output = "".join(f", { _q_ident(alias)}" for alias, _expression, _source, _unit in secondary_aggs)
            all_total = f"(SELECT SUM({qm}) FROM active_dataset WHERE {qm} IS NOT NULL)"
            share_of_total = (f", ROUND(100.0 * sum_val / NULLIF({all_total}, 0), 2) AS \"Share of Total (%)\"" if agg_fn == "SUM" else "")
            sql = (
                f"WITH tot AS (SELECT SUM({qm}) AS g_tot FROM active_dataset WHERE {qm} IS NOT NULL AND {where_clause}), "
                f"agg AS ("
                f" SELECT CAST({qd} AS VARCHAR) AS seg, COUNT(*) AS records{secondary_select},"
                f" ROUND(COALESCE(SUM({qm}), 0), 2) AS sum_val, ROUND(COALESCE(AVG({qm}), 0), 2) AS avg_val"
                f" FROM active_dataset WHERE {qm} IS NOT NULL AND {where_clause} GROUP BY 1"
                f") SELECT seg AS \"{dl}\", records AS \"Records\"{secondary_output}, "
                f"sum_val AS \"Total {ml}\", avg_val AS \"Avg {ml}\", "
                f"ROUND(100.0 * sum_val / NULLIF((SELECT g_tot FROM tot), 0), 2) AS \"Share (%)\"{share_of_total} "
                f"FROM agg ORDER BY {'avg_val' if agg_fn == 'AVG' else 'sum_val'} {order_dir} LIMIT {top_n}"
            )
            denominator_note = (
                f"Share (%) is measured against {ml} from records that have a known {dl} only (records with no {dl} are excluded from the ranking and from this denominator)"
                + ("; Share of Total (%) is measured against all " + ml + ", including records with no " + dl + "." if agg_fn == "SUM" else ".")
            )
        else:
            sql = (
                f"WITH tot AS (SELECT COUNT(*) AS n_tot FROM active_dataset WHERE {where_clause}) "
                f"SELECT CAST({qd} AS VARCHAR) AS \"{dl}\", COUNT(*) AS \"Records\", "
                f"ROUND(100.0 * COUNT(*) / NULLIF((SELECT n_tot FROM tot), 0), 2) AS \"Share (%)\" "
                f"FROM active_dataset WHERE {where_clause} GROUP BY 1 ORDER BY COUNT(*) {order_dir} LIMIT {top_n}"
            )
        _primary_unit = _column_unit_class(metric or "") if metric else "number"
        return {
            "intent": "bottom_n" if is_bottom else ("top_n" if is_top_n else "breakdown"),
            "denominator_note": locals().get("denominator_note", f"Share (%) is measured against all records with a known {dl}."),
            "sql": sql,
            "title": f"{'Bottom' if is_bottom else 'Top'} {top_n} {dl} by {metric_label if qm else 'Records'}",
            "metric": metric,
            "dimension": dim["name"],
            "time_col": time_col,
            "grain": None,
            "top_n": top_n,
            "unit_hint": unit_hint,
            "unit_hints": {
                **{alias: unit for alias, _expression, _source, unit in secondary_aggs},
                f"Total {metric_label}": _primary_unit if _primary_unit in {"currency", "monetary_unspecified", "count", "percent", "seconds", "minutes", "hours", "days", "months", "duration"} else "number",
                f"Avg {metric_label}": _primary_unit if _primary_unit in {"currency", "monetary_unspecified", "percent", "seconds", "minutes", "hours", "days", "months", "duration"} else "number",
            },
            "source_columns": {
                **{alias: source for alias, _expression, source, _unit in secondary_aggs},
                f"Total {metric_label}": metric,
                f"Avg {metric_label}": metric,
            },
            "primary_metric_column": f"Avg {metric_label}" if agg_fn == "AVG" else f"Total {metric_label}",
        }

    # 8. Overall KPI Summary / Executive Snapshot / Health Check
    is_kpi_summary_intent = bool(re.search(
        r"\b(kpi|kpis|summary|summarize|summarise|overview|highlights|executive|profile|"
        r"snapshot|dashboard|describe|health|overall|about\s+(?:this|the)\s+(?:dataset|data|run|business)|"
        r"key\s+(?:metrics|findings|stats|numbers))\b",
        q_lower,
    ))
    if not is_kpi_summary_intent:
        return None
    dim = _pick_dimension_for_question(q_lower, q_tokens, schema, allow_high_card_explicit=False)
    kpi_rows: list[str] = ["SELECT 'Total Records' AS \"Metric\", CAST(COUNT(*) AS VARCHAR) AS \"Value\", 'All dataset records analyzed' AS \"Context\" FROM active_dataset"]
    if entity_col:
        qe = _q_ident(entity_col)
        kpi_rows.append(
            f"SELECT 'Unique {m_label(entity_col)}s' AS \"Metric\", CAST(COUNT(DISTINCT {qe}) AS VARCHAR) AS \"Value\", "
            f"'Distinct non-null entities' AS \"Context\" FROM active_dataset WHERE {qe} IS NOT NULL"
        )
    if time_col:
        qt = _q_ident(time_col)
        kpi_rows.append(
            f"SELECT 'Time Coverage' AS \"Metric\", "
            f"COALESCE(strftime(MIN(TRY_CAST({qt} AS TIMESTAMP)), '%Y-%m-%d') || ' to ' || strftime(MAX(TRY_CAST({qt} AS TIMESTAMP)), '%Y-%m-%d'), 'N/A') AS \"Value\", "
            f"'Observed date range' AS \"Context\" FROM active_dataset"
        )
    if qm:
        ml = metric_label
        kpi_rows.append(
            f"SELECT 'Total {ml}' AS \"Metric\", CAST(ROUND(COALESCE(SUM({qm}), 0), 2) AS VARCHAR) AS \"Value\", "
            f"'Net sum across dataset' AS \"Context\" FROM active_dataset"
        )
        kpi_rows.append(
            f"SELECT 'Average {ml}' AS \"Metric\", CAST(ROUND(COALESCE(AVG({qm}), 0), 2) AS VARCHAR) AS \"Value\", "
            f"'Mean per record' AS \"Context\" FROM active_dataset WHERE {qm} IS NOT NULL"
        )
        kpi_rows.append(
            f"SELECT 'Median {ml}' AS \"Metric\", CAST(ROUND(COALESCE(QUANTILE_CONT({qm}, 0.5), 0), 2) AS VARCHAR) AS \"Value\", "
            f"'Typical record (P50)' AS \"Context\" FROM active_dataset WHERE {qm} IS NOT NULL"
        )
    if qm and dim:
        qd = _q_ident(dim["name"])
        kpi_rows.append(
            f"SELECT 'Leading {m_label(dim['name'])}' AS \"Metric\", "
            f"COALESCE((SELECT CAST({qd} AS VARCHAR) || ' (' || CAST(ROUND(100.0 * SUM({qm}) / NULLIF((SELECT SUM({qm}) FROM active_dataset WHERE {qm} IS NOT NULL), 0), 1) AS VARCHAR) || '%)' "
            f"FROM active_dataset WHERE {qd} IS NOT NULL AND {qm} IS NOT NULL GROUP BY {qd} ORDER BY SUM({qm}) DESC LIMIT 1), 'N/A') AS \"Value\", "
            f"'Top segment share of total' AS \"Context\""
        )
    return {
        "intent": "kpi_summary",
        "sql": " UNION ALL ".join(kpi_rows),
        "title": "Executive KPI Summary",
        "metric": metric,
        "dimension": dim["name"] if dim else None,
        "time_col": time_col,
        "grain": None,
        "top_n": len(kpi_rows),
        "unit_hint": unit_hint,
    }


def execute_planned_analytical_query(
    question: str,
    parquet_path: str | Path,
    *,
    compact_context: dict[str, Any] | None = None,
    categorical_samples: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    columns: list[dict[str, Any]] | None = None,
    timeout_seconds: float = 12.0,
    row_limit: int = 30,
) -> dict[str, Any] | None:
    """Plan and run deterministic DuckDB analytical SQL for any dataset question."""
    cols = list(columns or [])
    if not cols and isinstance(compact_context, dict):
        qs = compact_context.get("query_schema")
        if isinstance(qs, dict) and isinstance(qs.get("columns"), list):
            cols = [c for c in qs["columns"] if isinstance(c, dict)]
        elif isinstance(compact_context.get("columns"), list):
            cols = [{"name": str(c), "type": "VARCHAR"} if not isinstance(c, dict) else c for c in compact_context["columns"]]
    plan = plan_deterministic_analytical_sql(
        question,
        cols,
        compact_context=compact_context,
        categorical_samples=categorical_samples,
        evidence=evidence,
    )
    if not plan or not plan.get("sql"):
        return None
    try:
        res = execute_read_only_analytical_query(
            parquet_path,
            plan["sql"],
            timeout_seconds=timeout_seconds,
            row_limit=row_limit,
            columns=cols,
        )
        return {
            "status": "ok",
            "sql": plan["sql"],
            "plan": plan,
            "columns": res.get("columns", []),
            "rows": res.get("rows", []),
            "truncated": bool(res.get("truncated", False)),
        }
    except Exception:
        return None


_NON_MERCHANDISE_CODES = frozenset({"POST", "DOT", "AMAZONFEE", "BANK CHARGES", "ADJUST", "ADJUST2", "CRUK", "MANUAL",
                                    "DOTCOM POSTAGE", "POSTAGE", "CARRIAGE"})
_NON_MERCHANDISE_LABEL = re.compile(r"\b(?:manual|postage|carriage|shipping|bank charges?|amazon fee|adjust(?:ment)?|discount|commission)\b", re.I)


def _fmt_cell(
    val: Any,
    col_name: str,
    unit_hint: str = "",
    *,
    column_units: dict[str, Any] | None = None,
    source_column: str | None = None,
) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    c_low = col_name.lower()
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        fval = float(val)
        identifier_key = re.sub(r"[^a-z0-9]", "", c_low)
        if identifier_key.endswith(("id", "identifier", "uuid", "guid", "key", "sku", "code", "reference", "ref", "number")) and fval.is_integer():
            return str(int(fval))
        unit_class = _output_unit_class(
            col_name,
            column_units=column_units,
            source_column=source_column,
        )
        c_norm = re.sub(r"[_\-\s]+", " ", c_low).strip()
        has_percent_token = bool(re.search(r"(?:%|percent(?:age)?|\bpct\b|\brate\b|\bshare\b)", c_norm))
        is_delta_col = bool(re.search(r"\b(?:change|diff|delta|variance)\b", c_norm))
        unit_sym_map = {"BRL": "R$ ", "USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥"}
        resolved_unit_hint = unit_sym_map.get(unit_hint.strip().upper(), unit_hint) if unit_hint else ""
        if (
            unit_class == "percent"
            or "%" in col_name
            or (has_percent_token and unit_class != "currency")
        ):
            sign = "+" if (is_delta_col or "growth" in c_norm or "yoy" in c_norm or "mom" in c_norm) and fval > 0 else ""
            return f"{sign}{fval:,.2f}%"
        if unit_class == "count" or any(k in c_norm for k in ("records", "rows", "entities", "populated", "missing rows", "outlier rows")):
            return f"{int(round(fval)):,}"
        if any(k in c_norm for k in ("days", "freq")):
            return f"{fval:,.1f}" if abs(fval) < 100 and not float(fval).is_integer() else f"{int(round(fval)):,}"
        prefix = resolved_unit_hint if resolved_unit_hint and (unit_class in {"currency", "monetary_unspecified"} or unit_class.startswith("currency:") or (is_delta_col and unit_class != "count")) else ""
        if is_delta_col:
            sign = "+" if fval > 0 else ("-" if fval < 0 else "")
            if prefix:
                spacer = "" if (prefix.endswith((" ", "\u00a0")) or not sign) else " "
                return f"{prefix}{spacer}{sign}{abs(fval):,.2f}"
            return f"{sign}{abs(fval):,.2f}"
        if float(fval).is_integer() and not prefix:
            return f"{int(fval):,}"
        return f"{prefix}{fval:,.2f}"
    # Handle numeric string in kpi_summary Value column nicely
    s = str(val).strip()
    if re.fullmatch(r"-?\d+\.0+", s) and re.sub(r"[^a-z0-9]", "", c_low).endswith(("id", "identifier", "uuid", "guid", "key", "sku", "code", "reference", "ref", "number")):
        return s.split(".")[0]
    return s or "—"


def _humanize_sql_header(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return "Value"
    if " " in s or "(" in s or "%" in s:
        return s
    acronyms = {"id", "sku", "uk", "gmv", "kpi", "rfm", "sla", "pii", "iqr", "aov", "roas", "yoy", "mom"}
    return " ".join(
        part.upper() if part.lower() in acronyms or re.fullmatch(r"(?i)ii|iii|iv|vi|vii|viii|ix|xi|xii", part) else part.capitalize()
        for part in re.sub(r"[_\-]+", " ", s).strip().split()
    )


def _dynamic_query_title(question: str, plan: dict[str, Any], columns: list[str]) -> str:
    """Use plan titles only when their intent matches the requested analysis."""
    title = str(plan.get("title") or "").strip()
    question_lower = str(question or "").casefold()
    dimension = str(plan.get("dimension") or "").casefold()
    if "categor" in dimension and not re.search(r"\bcategor(?:y|ies)\b", question_lower):
        title = ""
    if title.casefold().startswith("top ") and not re.search(
        r"\b(top|highest|largest|most|rank|ranking|best)\b", question_lower,
    ):
        title = ""
    if "gmv" in title.casefold() and not re.search(r"\b(gmv|revenue|sales)\b", question_lower):
        title = ""
    if title:
        return title
    labels = [column for column in columns[:3] if column and column.casefold() not in {"value", "result"}]
    return " and ".join(labels) if labels else "Verified Query Result"


def format_deterministic_analyst_response(
    question: str,
    *,
    query_result: dict[str, Any] | None = None,
    query_plan: dict[str, Any] | None = None,
    evidence_id: str | None = None,
    context_data: dict[str, Any] | None = None,
) -> str | None:
    """Format verified DuckDB SQL results as an executive Senior Data Analyst Markdown brief."""
    qr = query_result if isinstance(query_result, dict) else {}
    raw_cols = [str(c) for c in (qr.get("columns") or []) if not _planner_is_internal(str(c))]
    rows = qr.get("rows") or []
    plan = query_plan or (qr.get("plan") if isinstance(qr.get("plan"), dict) else {})
    intent = str(plan.get("intent") or "").strip()
    unit_hint = str(plan.get("unit_hint") or "").strip()
    if unit_hint.casefold() in {"currency", "money"}:
        unit_hint = ""
    unit_hints = plan.get("unit_hints") if isinstance(plan.get("unit_hints"), dict) else {}
    source_columns = plan.get("source_columns") if isinstance(plan.get("source_columns"), dict) else {}
    cite = f" [{evidence_id}]" if evidence_id else ""

    if not unit_hint and isinstance(context_data, dict):
        cur = context_data.get("currency")
        if isinstance(cur, dict):
            unit_hint = str(cur.get("symbol") or "").strip()

    if not raw_cols and isinstance(rows, list) and rows and isinstance(rows[0], dict):
        raw_cols = [str(k) for k in rows[0].keys() if not _planner_is_internal(str(k))]

    if not raw_cols:
        return None
    if not rows:
        if intent == "anomalies":
            return (
                f"**No statistical outliers exceeded the upper or lower threshold bounds for `{plan.get('metric') or 'primary metric'}`.**{cite}\n\n"
                f"**Key Takeaways:**\n- Distribution values remain within normal statistical bounds across evaluated records{cite}."
            )
        return None

    cols = [_humanize_sql_header(c) for c in raw_cols]
    response_title = _dynamic_query_title(question, plan, cols)

    def format_cell(index: int, value: Any) -> str:
        raw_name = raw_cols[index]
        return _fmt_cell(
            value,
            raw_name,
            unit_hint,
            column_units=unit_hints,
            source_column=str(source_columns.get(raw_name) or "") or None,
        )

    def format_kpi_value(label: str, value: Any) -> str:
        unit_class = _output_unit_class(
            label,
            column_units=unit_hints,
            source_column=str(source_columns.get("Value") or "") or None,
        )
        return _fmt_cell(value, label, unit_hint if (unit_class in {"currency", "monetary_unspecified"} or unit_class.startswith("currency:")) else "")

    # Normalize dict or list rows cleanly into positional tuples aligned with `raw_cols`
    norm_rows: list[list[Any]] = []
    for raw_r in rows:
        if isinstance(raw_r, dict):
            norm_rows.append([raw_r.get(c) for c in raw_cols])
        elif isinstance(raw_r, (list, tuple)):
            norm_rows.append([raw_r[i] if i < len(raw_r) else None for i in range(len(raw_cols))])
        else:
            norm_rows.append([raw_r])
    rows = norm_rows

    # Build direct answer headline + 1-2 analytical takeaways
    if len(rows) == 1 and not intent:
        summary_pairs = [
            f"**{cols[idx]}:** {format_cell(idx, rows[0][idx])}"
            for idx in range(len(cols))
            if rows[0][idx] is not None
        ]
        headline = f"**{response_title}**{cite}"
        if summary_pairs:
            takeaways = [" · ".join(summary_pairs[:4]) + f"{cite}."]
        else:
            takeaways = []
    else:
        headline = f"**{response_title}**{cite}"
        takeaways = []

    col_idx = {c: i for i, c in enumerate(cols)}
    first_row = rows[0] if rows else []

    def add_verified_result_summary() -> None:
        nonlocal headline
        headline = f"**{response_title}**{cite}"
        pairs = [
            f"**{cols[index]}:** {format_cell(index, first_row[index])}"
            for index in range(min(len(cols), len(first_row)))
            if first_row[index] is not None
        ]
        if pairs:
            takeaways.append(" · ".join(pairs) + f"{cite}.")

    if intent in {"top_n", "bottom_n", "breakdown", "payment_method_breakdown", "category_breakdown"} and len(cols) >= 3:
        share_col = next((c for c in cols if "Share (%)" in c or c.casefold() in {"share pct", "share %", "revenue share pct"}), None)
        requested_primary = _humanize_sql_header(str(plan.get("primary_metric_column") or ""))
        val_col = requested_primary if requested_primary in col_idx else next(
            (c for c in cols if c.startswith("Total ") or c.startswith("Avg ")),
            cols[min(2, len(cols) - 1)],
        )
        top_name = first_row[0]
        top_val = format_cell(col_idx[val_col], first_row[col_idx[val_col]])
        top_share = f" ({_fmt_cell(first_row[col_idx[share_col]], share_col)})" if share_col else ""
        verb = "ranks lowest" if intent == "bottom_n" else "leads"
        if plan.get("total_eligible_value") is not None and plan.get("denominator_label"):
            tot_disp = _fmt_cell(float(plan["total_eligible_value"]), val_col, unit_hint, column_units=unit_hints)
            takeaways.append(f"{plan['denominator_label']}: **{tot_disp}**{cite}.")
        elif plan.get("denominator_note"):
            takeaways.append(f"Basis: {plan['denominator_note']}{cite}")
        raw_dim_label = str(plan.get("dimension") or "").strip()
        resolved_dim_label = _humanize_sql_header(raw_dim_label) if raw_dim_label else ""
        if not resolved_dim_label or resolved_dim_label.casefold() in {"segment", "dimension", "group", "value"}:
            for src_k, src_v in source_columns.items():
                if str(src_k).casefold() in {"segment", "dimension", str(raw_cols[0]).casefold(), str(cols[0]).casefold()} and str(src_v).strip():
                    resolved_dim_label = _humanize_sql_header(str(src_v))
                    break
        if (not resolved_dim_label or resolved_dim_label.casefold() in {"segment", "dimension", "group", "value"}) and plan.get("title"):
            title_match = re.search(r"\bby\s+(.+)$", str(plan["title"]), re.I)
            if title_match:
                resolved_dim_label = _humanize_sql_header(title_match.group(1).strip())
        if not resolved_dim_label:
            resolved_dim_label = cols[0]
        headline = f"**{top_name} {verb} {resolved_dim_label} at {top_val}{top_share}.**{cite}"
        if share_col and len(rows) >= 2:
            top3_share = sum(float(r[col_idx[share_col]] or 0) for r in rows[:min(3, len(rows))] if isinstance(r[col_idx[share_col]], (int, float)))
            takeaways.append(
                f"Top {min(3, len(rows))} segment(s) account for **{top3_share:.1f}%** of total {val_col.replace('Total ', '').lower()} across returned groups{cite}."
            )
        if len(rows) >= 2 and isinstance(first_row[col_idx[val_col]], (int, float)) and isinstance(rows[1][col_idx[val_col]], (int, float)):
            v1, v2 = float(first_row[col_idx[val_col]]), float(rows[1][col_idx[val_col]])
            if v2 > 0 and v1 > v2 and intent != "bottom_n":
                takeaways.append(f"`{top_name}` outperforms runner-up `{rows[1][0]}` by **{v1 / v2:.1f}x** ({top_val} vs {format_cell(col_idx[val_col], v2)}){cite}.")

    elif intent == "row_lookup":
        pairs = []
        for idx, name in enumerate(cols):
            shown = format_cell(idx, first_row[idx]) if first_row[idx] is not None else "none recorded (NULL)"
            pairs.append(f"**{name}:** {shown}")
        headline = f"**{response_title}**{cite}"
        takeaways.append(" · ".join(pairs) + f"{cite}.")
        flagged = [str(v) for v in first_row if isinstance(v, str) and (v.strip().upper() in _NON_MERCHANDISE_CODES or _NON_MERCHANDISE_LABEL.search(v))]
        if flagged:
            takeaways.append(
                f"⚠ This is a manual / non-merchandise entry ({', '.join(dict.fromkeys(flagged))}), not a product sale; exclude such lines when ranking products or customers{cite}."
            )
        if any(v is None for v in first_row):
            takeaways.append(f"Fields shown as NULL are blank in the source row (for example no customer was recorded){cite}.")

    elif intent == "time_trend":
        val_col = next((c for c in cols if c.startswith("Total ")), cols[min(2, len(cols) - 1)])
        chg_col = next((c for c in cols if "Change (%)" in c), None)
        scored_rows = [r for r in rows if isinstance(r[col_idx[val_col]], (int, float))]
        if scored_rows:
            peak_r = max(scored_rows, key=lambda r: float(r[col_idx[val_col]]))
            trough_r = min(scored_rows, key=lambda r: float(r[col_idx[val_col]]))
            latest_r = scored_rows[-1]
            chg_txt = ""
            if chg_col and isinstance(latest_r[col_idx[chg_col]], (int, float)):
                chg_txt = f" ({_fmt_cell(latest_r[col_idx[chg_col]], chg_col)} vs prior period)"
            headline = (
                f"**{val_col.replace('Total ', '')} peaked in {peak_r[0]} at {_fmt_cell(peak_r[col_idx[val_col]], val_col, unit_hint)}; "
                f"latest period {latest_r[0]} recorded {_fmt_cell(latest_r[col_idx[val_col]], val_col, unit_hint)}{chg_txt}.**{cite}"
            )
            if len(scored_rows) >= 2:
                takeaways.append(
                    f"Peak-to-trough spread across {len(scored_rows)} periods runs from **{_fmt_cell(trough_r[col_idx[val_col]], val_col, unit_hint)}** ({trough_r[0]}) to **{_fmt_cell(peak_r[col_idx[val_col]], val_col, unit_hint)}** ({peak_r[0]}){cite}."
                )
            else:
                takeaways.append(
                    f"Only one period is available, so a peak-to-trough comparison cannot be calculated; the observed value is **{_fmt_cell(peak_r[col_idx[val_col]], val_col, unit_hint)}** ({peak_r[0]}){cite}."
                )
            if len(scored_rows) >= 2 and float(scored_rows[0][col_idx[val_col]]) > 0:
                net_chg = 100.0 * (float(latest_r[col_idx[val_col]]) - float(scored_rows[0][col_idx[val_col]])) / abs(float(scored_rows[0][col_idx[val_col]]))
                takeaways.append(f"End-to-end change from {scored_rows[0][0]} to {latest_r[0]} is **{net_chg:+.1f}%**{cite}.")

    elif intent == "recent_complete_period_comparison":
        prev_p = str(plan.get("prev_period") or "").strip()
        curr_p = str(plan.get("curr_period") or "").strip()
        if not prev_p or not curr_p:
            inferred_periods = [
                m.group(1) for c in cols
                if (m := re.fullmatch(r"(?:Overall\s+)?(\d{4}-\d{2})", str(c).strip()))
            ]
            uniq_p = list(dict.fromkeys(inferred_periods))
            if len(uniq_p) >= 2:
                prev_p, curr_p = uniq_p[-2], uniq_p[-1]
        cutoffs = [str(c) for c in (plan.get("cutoff_periods") or []) if c]
        abs_col = col_idx.get("Abs Change")
        pct_col = col_idx.get("MoM Change (%)")
        ov_abs_col = col_idx.get("Overall Abs Change")
        ov_pct_col = col_idx.get("Overall Change (%)")
        ov_prev_col = col_idx.get(f"Overall {prev_p}")
        ov_curr_col = col_idx.get(f"Overall {curr_p}")
        if ov_abs_col is not None and ov_pct_col is not None:
            ov_abs_val = float(first_row[ov_abs_col] or 0)
            ov_pct_val = float(first_row[ov_pct_col] or 0)
            ov_prev_s = _fmt_cell(first_row[ov_prev_col], f"Overall {prev_p}", unit_hint, column_units=unit_hints) if ov_prev_col is not None else ""
            ov_curr_s = _fmt_cell(first_row[ov_curr_col], f"Overall {curr_p}", unit_hint, column_units=unit_hints) if ov_curr_col is not None else ""
            ov_abs_s = _fmt_cell(ov_abs_val, "Overall Abs Change", unit_hint, column_units=unit_hints)
            ov_pct_s = _fmt_cell(ov_pct_val, "Overall Change (%)", "", column_units=unit_hints)
            headline = f"**Complete-month change ({curr_p} vs {prev_p}): {ov_abs_s} ({ov_pct_s}).**{cite}"
            takeaways.append(f"Total shifted from **{ov_prev_s}** ({prev_p}) to **{ov_curr_s}** ({curr_p}){cite}.")
            if abs_col is not None:
                neg_segs = sorted(
                    [r for r in rows if isinstance(r[abs_col], (int, float)) and float(r[abs_col]) < 0],
                    key=lambda r: float(r[abs_col]),
                )
                pos_segs = sorted(
                    [r for r in rows if isinstance(r[abs_col], (int, float)) and float(r[abs_col]) > 0],
                    key=lambda r: float(r[abs_col]),
                    reverse=True,
                )
                if ov_abs_val < 0 and neg_segs:
                    neg_list = ", ".join(f"**{r[0]}** ({_fmt_cell(r[abs_col], 'Abs Change', unit_hint, column_units=unit_hints)})" for r in neg_segs[:3])
                    off_list = ", ".join(f"**{r[0]}** ({_fmt_cell(r[abs_col], 'Abs Change', unit_hint, column_units=unit_hints)})" for r in pos_segs[:2])
                    msg = f"Largest net decline drivers: {neg_list}"
                    if off_list:
                        msg += f"; partially offset by positive growth in {off_list}"
                    takeaways.append(msg + f"{cite}.")
                elif ov_abs_val >= 0 and pos_segs:
                    pos_list = ", ".join(f"**{r[0]}** ({_fmt_cell(r[abs_col], 'Abs Change', unit_hint, column_units=unit_hints)})" for r in pos_segs[:3])
                    takeaways.append(f"Largest positive growth drivers: {pos_list}{cite}.")
        elif abs_col is not None and pct_col is not None:
            abs_val = float(first_row[abs_col] or 0)
            pct_val = float(first_row[pct_col] or 0)
            abs_s = _fmt_cell(abs_val, "Abs Change", unit_hint, column_units=unit_hints)
            pct_s = _fmt_cell(pct_val, "MoM Change (%)", "", column_units=unit_hints)
            headline = f"**Complete-month change ({curr_p} vs {prev_p}): {abs_s} ({pct_s}).**{cite}"
        if cutoffs:
            takeaways.append(f"Excluded incomplete/partial cutoff months: {', '.join(cutoffs[:8])}{cite}.")

    elif intent == "hypothesis_summary":
        sig_col = col_idx.get("Significant") or col_idx.get("significant")
        eff_col = col_idx.get("Effect Size") or col_idx.get("effect_size")
        p_col = col_idx.get("P Value Adjusted") or col_idx.get("p_value_adjusted") or col_idx.get("P Value")
        top_row = rows[0] if rows else []
        if top_row:
            eff_txt = f" (effect size {top_row[eff_col]})" if eff_col is not None and top_row[eff_col] is not None else ""
            p_txt = f", adjusted p = {top_row[p_col]}" if p_col is not None and top_row[p_col] is not None else ""
            headline = f"**Strongest statistically significant categorical impact: `{top_row[0]}`{eff_txt}{p_txt}.**{cite}"
            sig_names = [str(r[0]) for r in rows if sig_col is None or str(r[sig_col]).lower() in {"true", "yes", "1"}]
            if sig_names:
                takeaways.append(f"Significant categorical dimensions (FDR-adjusted): {', '.join(f'`{s}`' for s in sig_names[:5])}{cite}.")

    elif intent == "outlier_quarantine_reconciliation":
        headline = f"**Population scope, quarantined exclusions, and retained statistical IQR outlier flags are tracked separately.**{cite}"
        add_verified_result_summary()

    elif intent == "complete_period_ranking":
        period_col = next((c for c in cols if c.casefold() in {"year month", "period", "month"}), cols[0])
        value_col = _humanize_sql_header(str(plan.get("primary_metric_column") or "Total Revenue"))
        if value_col not in col_idx:
            value_col = next((c for c in cols if c.startswith("Total ")), cols[-1])
        peak = max(
            (row for row in rows if isinstance(row[col_idx[value_col]], (int, float))),
            key=lambda row: float(row[col_idx[value_col]]),
            default=None,
        )
        if peak is not None:
            headline = (
                f"**Highest complete month was {peak[col_idx[period_col]]} at "
                f"{_fmt_cell(peak[col_idx[value_col]], value_col, unit_hint, column_units=unit_hints)}.**{cite}"
            )
        completeness = plan.get("period_completeness") if isinstance(plan.get("period_completeness"), dict) else {}
        cutoff_periods = completeness.get("cutoff_periods")
        if isinstance(cutoff_periods, list):
            for cutoff in cutoff_periods[:4]:
                if not isinstance(cutoff, dict):
                    continue
                period = str(cutoff.get("period") or "").strip()
                status = str(cutoff.get("status") or "incomplete").strip()
                reason = str(cutoff.get("cutoff_reason") or "excluded by period completeness metadata").strip()
                if period:
                    coverage = ""
                    observed_start = str(cutoff.get("observed_start") or "")[:10]
                    observed_end = str(cutoff.get("observed_end") or "")[:10]
                    records = cutoff.get("records")
                    source_records = cutoff.get("source_records")
                    if observed_start or observed_end:
                        coverage = f" Observed dates: {observed_start or 'unknown'} to {observed_end or 'unknown'};"
                    if records is not None or source_records is not None:
                        coverage += (
                            f" {records if records is not None else 'unknown'} eligible records from "
                            f"{source_records if source_records is not None else 'unknown'} source records."
                        )
                    takeaways.append(
                        f"{period} is flagged {status}: {reason}.{coverage} "
                        f"It is excluded as an incomplete boundary period, not treated as a null month{cite}."
                    )

    elif intent == "repeat_rate":
        def claim(column: str) -> str:
            index = col_idx.get(column)
            return _fmt_cell(first_row[index], column, column_units=unit_hints) if index is not None else "unavailable"

        rate_col = next((column for column in cols if "rate (%)" in column.casefold()), "Repeat Customer Rate (%)")
        unique_col = next((column for column in cols if "unique customer" in column.casefold()), "Unique Customers")
        eligible_col = next((column for column in cols if "eligible order" in column.casefold()), "Eligible Orders")
        raw_col = next((column for column in cols if "raw order" in column.casefold()), "Raw Orders")
        repeat_col = next((column for column in cols if "repeat customer" in column.casefold()), "Repeat Customers")
        headline = f"**Repeat customer rate was {claim(rate_col)} across {claim(unique_col)} unique customers.**{cite}"
        takeaways.append(
            f"The full population contains {claim(eligible_col)} eligible orders from {claim(raw_col)} raw orders; "
            f"{claim(repeat_col)} customers had more than one eligible order{cite}."
        )

    elif intent == "return_cancel_rate":
        rate_col = next((c for c in cols if "Rate (%)" in c or "Share (%)" in c), None)
        neg_row = next(
            (r for r in rows if re.search(r"(return|cancel|reversal|negative|churn|yes|true|void|fail|refund)", str(r[0]).lower())),
            rows[-1] if len(rows) > 1 else rows[0],
        )
        rate_txt = _fmt_cell(neg_row[col_idx[rate_col]], rate_col) if rate_col else ""
        val_col = next((c for c in cols if "Exposure" in c or "Total " in c or "Net " in c), None)
        val_txt = f" ({_fmt_cell(neg_row[col_idx[val_col]], val_col, unit_hint)})" if val_col else ""
        headline = f"**{neg_row[0]} represents {rate_txt} of records{val_txt}.**{cite}"
        if len(rows) >= 2:
            takeaways.append(f"Across {sum(int(r[col_idx['Records']]) for r in rows if isinstance(r[col_idx.get('Records', 1)], (int, float))):,} evaluated records, isolating these events highlights gross-to-net leakage clearly{cite}.")

    elif intent == "risk_summary":
        top_risk = max(rows, key=lambda r: float(r[col_idx["Share (%)"]] or 0) if "Share (%)" in col_idx and isinstance(r[col_idx["Share (%)"]], (int, float)) else 0.0)
        headline = f"**Highest exposure identified under {top_risk[0]} ({top_risk[1]}: {_fmt_cell(top_risk[col_idx['Share (%)']], 'Share (%)')}).**{cite}"
        takeaways.append("Addressing the highest concentration and unattributed-record exposures will materially improve forecast stability and downstream reporting accuracy.")

    elif intent == "missing_quality":
        if "Missing Rows" not in col_idx:
            add_verified_result_summary()
        else:
            worst = rows[0]
            m_pct = _fmt_cell(worst[col_idx["Missing (%)"]], "Missing (%)") if "Missing (%)" in col_idx else ""
            headline = f"**Highest missingness occurs in `{worst[0]}` with {_fmt_cell(worst[col_idx['Missing Rows']], 'Missing Rows')} missing rows ({m_pct}).**{cite}"
            unattr_col = next((c for c in cols if c.startswith("Unattributed ")), None)
            if unattr_col and isinstance(worst[col_idx[unattr_col]], (int, float)) and float(worst[col_idx[unattr_col]]) != 0:
                takeaways.append(f"Records missing `{worst[0]}` leave **{_fmt_cell(worst[col_idx[unattr_col]], unattr_col, unit_hint)}** in unattributed {unattr_col.replace('Unattributed ', '').lower()}{cite}.")

    elif intent == "rfm_segments":
        if not {"Value Share (%)", "Entities"}.issubset(col_idx):
            add_verified_result_summary()
        else:
            headline = f"**{first_row[0]} drives the largest segment share at {_fmt_cell(first_row[col_idx['Value Share (%)']], 'Value Share (%)')} ({_fmt_cell(first_row[col_idx['Entities']], 'Entities')} entities).**{cite}"
            at_risk = next((r for r in rows if "at-risk" in str(r[0]).lower() or "hibernating" in str(r[0]).lower()), None)
            if at_risk:
                takeaways.append(f"`{at_risk[0]}` still holds **{_fmt_cell(at_risk[col_idx['Value Share (%)']], 'Value Share (%)')}** of total value—prime candidates for targeted retention outreach{cite}.")

    elif intent == "anomalies":
        total_out = sum(int(r[col_idx["Outlier Rows"]] or 0) for r in rows if "Outlier Rows" in col_idx and isinstance(r[col_idx["Outlier Rows"]], (int, float)))
        headline = f"**Detected {total_out:,} extreme outlier records led by `{first_row[0]}`.**{cite}"
        if "Upper IQR Fence" in col_idx:
            takeaways.append(f"Values exceeding the upper statistical fence ({_fmt_cell(first_row[col_idx['Upper IQR Fence']], 'Upper IQR Fence', unit_hint)}) skew averages upward; track median alongside mean{cite}.")

    elif intent == "kpi_summary":
        val_map = {str(r[0]): str(r[1]) for r in rows if len(r) >= 2}
        rec_raw = val_map.get("Total Records", "")
        try:
            rec_s = f"{int(float(rec_raw.replace(',', ''))):,}" if rec_raw else ""
        except Exception:
            rec_s = rec_raw
        tot_k = next((k for k in val_map if k.startswith("Total ") and k != "Total Records"), None)
        tot_s = val_map.get(tot_k, "") if tot_k else ""
        lead_k = next((k for k in val_map if k.startswith("Leading ")), None)
        lead_s = f"; leading segment is **{val_map[lead_k]}**" if lead_k else ""
        if tot_k and tot_s:
            try:
                num_v = float(tot_s.replace(",", ""))
                tot_fmt = format_kpi_value(tot_k, num_v)
            except Exception:
                tot_fmt = tot_s
            headline = f"**Dataset spans {rec_s} records with {tot_k.lower()} of {tot_fmt}{lead_s}.**{cite}"

    # Render Markdown table (max 12 rows for crisp chat readability)
    display_rows = rows[:12]
    headers = "| " + " | ".join(cols) + " |"
    aligns = []
    for c in cols:
        c_low = c.lower()
        is_num_col = (
            c_low in {"records", "rows", "entities", "populated", "missing rows", "outlier rows"}
            or "%" in c
            or any(c.startswith(p) for p in ("Total ", "Avg ", "Peak ", "Net ", "Gross ", "Outlier ", "Exposure", "Upper ", "Unattributed "))
        )
        aligns.append("---:" if is_num_col else ":---")
    sep = "| " + " | ".join(aligns) + " |"

    body_lines = []
    for r in display_rows:
        cells = []
        for idx, c in enumerate(cols):
            raw_v = r[idx] if idx < len(r) else None
            # Format numeric strings in KPI Value column too
            if c == "Value" and isinstance(raw_v, str) and idx > 0 and str(r[0]).lower().startswith(("total ", "average ", "median ")):
                try:
                    raw_v_num = float(raw_v.replace(",", ""))
                    cells.append(format_kpi_value(str(r[0]), raw_v_num))
                    continue
                except Exception:
                    pass
            cells.append(format_cell(idx, raw_v).replace("|", "\\|"))
        body_lines.append("| " + " | ".join(cells) + " |")

    sections = [headline, "", headers, sep, *body_lines]
    if takeaways:
        sections.extend(["", "**Key Takeaways:**", *[f"- {t}" for t in takeaways[:3]]])
    return "\n".join(sections)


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
    dimension_metadata = next((column for column in columns if str(column.get("name")) == dimension), {})
    dimension_sample = dimension_metadata.get("sample")
    dimension_values = dimension_sample if isinstance(dimension_sample, list) else ([dimension_sample] if dimension_sample is not None else [])
    dimension_role = classify_column_role(
        dimension, dimension_values, str(dimension_metadata.get("type") or ""),
    )
    is_descriptive_dim = dimension_role in {"free_text", "categorical", "geographic_identifier", "lifecycle_status"}
    if is_descriptive_dim:
        charge_label_pattern = "(?i)(postage|shipping|freight|fee|fees|charge|charges|commission|adjustment|discount|manual|sample|samples|carriage)"
        non_merch_pred = f"regexp_matches(CAST({dimension_sql} AS VARCHAR), '{charge_label_pattern}')"
        merch_extra = f"""
        , merch_totals AS (
            SELECT CAST({dimension_sql} AS VARCHAR) AS entity,
                   COUNT(*)::BIGINT AS records,
                   SUM(TRY_CAST({metric_sql} AS DOUBLE)) AS entity_total,
                   AVG(TRY_CAST({metric_sql} AS DOUBLE)) AS avg_val
            FROM active_dataset
            WHERE {dimension_sql} IS NOT NULL
              AND TRIM(CAST({dimension_sql} AS VARCHAR)) <> ''
              AND TRY_CAST({metric_sql} AS DOUBLE) IS NOT NULL
              AND NOT {non_merch_pred}
            GROUP BY {dimension_sql}
        ),
        merch_sum AS (SELECT COALESCE(SUM(entity_total), 0.0) AS merch_tot FROM merch_totals),
        top_10_merch AS (
            SELECT entity, records, entity_total, avg_val,
                   ROUND(100.0 * entity_total / NULLIF((SELECT merch_tot FROM merch_sum), 0), 2) AS share_pct
            FROM merch_totals
            ORDER BY entity_total DESC, entity
            LIMIT 10
        ),
        excl_stats AS (
            SELECT COUNT(*)::BIGINT AS excluded_count,
                   ROUND(COALESCE(SUM(TRY_CAST({metric_sql} AS DOUBLE)), 0.0), 2) AS excluded_total
            FROM active_dataset
            WHERE {dimension_sql} IS NOT NULL
              AND TRY_CAST({metric_sql} AS DOUBLE) IS NOT NULL
              AND {non_merch_pred}
        )"""
        merch_select = """,
               (SELECT COALESCE(
                   TO_JSON(LIST(
                       STRUCT_PACK(entity := entity, records := records, total := entity_total, avg := avg_val, share_pct := share_pct)
                       ORDER BY entity_total DESC, entity
                   )),
                   '[]'
               ) FROM top_10_merch) AS top_10_entities,
               (SELECT excluded_count FROM excl_stats) AS excluded_non_merchandise_count,
               (SELECT excluded_total FROM excl_stats) AS excluded_non_merchandise_total"""
    else:
        merch_extra = ""
        merch_select = ""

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
        ){merch_extra}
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
               ) AS top_5_entities{merch_select}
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
            if not str(key).startswith("_")
        }
    if isinstance(value, list):
        return [filter_internal_agent_columns(item) for item in value]
    if isinstance(value, tuple):
        return [filter_internal_agent_columns(item) for item in value]
    if isinstance(value, str) and re.search(r"(?<![A-Za-z0-9])_[A-Za-z0-9][A-Za-z0-9_]*", value):
        return "[internal field]"
    return value


def _profile_columns(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for table_name, table in (profile.get("tables", {}) or {}).items():
        for column in table.get("columns", []) or []:
            name = str(column.get("name") or "")
            if name and not _sensitive(name):
                result.setdefault(name.casefold(), {**column, "table": table_name})
    return result


def _question_relevance_score(item: dict[str, Any], question: str) -> int:
    """Count domain-agnostic keyword stem overlaps between a user question and an evidence block."""
    if not question or not isinstance(item, dict):
        return 0
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what", "which", "where", "when",
        "are", "was", "were", "have", "has", "had", "does", "did", "can", "could", "would",
        "should", "into", "about", "there", "their", "them", "they", "show", "give", "tell",
    }
    q_tokens = [tok for tok in re.findall(r"[a-z0-9]+", question.casefold()) if len(tok) >= 3 and tok not in stop]
    if not q_tokens:
        return 0
    stems: set[str] = set()
    for tok in q_tokens:
        stems.add(tok)
        if tok.endswith("s") and len(tok) > 4:
            stems.add(tok[:-1])
        if tok.endswith("ed") and len(tok) > 5:
            stems.add(tok[:-2])
        if tok.endswith("ing") and len(tok) > 6:
            stems.add(tok[:-3])
        if tok in {"review", "reviews", "rating", "ratings"}:
            stems.update({"review", "rating", "score", "late", "delay", "delivery"})
        elif tok in {"why", "cause", "driver", "drivers", "low", "drop", "reason", "reasons"}:
            stems.update({"driver", "impact", "correlation", "significant", "topic", "keyword", "delay"})
    haystack = (
        f"{item.get('label') or ''} "
        f"{json.dumps(item.get('facts') or {}, ensure_ascii=False, default=str)[:900]}"
    ).casefold()
    return sum(1 for s in stems if s in haystack)


def _compact_payload(payload: dict[str, Any], *, question: str = "") -> str:
    """Keep serialized model context below the configured 1,400-token estimate."""
    preserve_48 = {"monthly_totals", "periods", "series", "monthly", "monthly_revenue", "forecast", "rows"}
    preserve_24 = {"groups", "top_categories", "payment_methods", "segments", "delivery_review_rows"}

    def encode() -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def compact_values(value: Any, *, depth: int = 0, key: str = "") -> Any:
        if isinstance(value, float):
            return round(value, 4) if math.isfinite(value) else None
        if isinstance(value, dict):
            if depth >= 5:
                return {}
            item_limit = 24 if key == "facts" else 18
            return {
                str(k)[:96]: compact_values(item, depth=depth + 1, key=str(k))
                for k, item in list(value.items())[:item_limit]
            }
        if isinstance(value, list):
            if key in preserve_48:
                cap = 48
            elif key in preserve_24:
                cap = 24
            else:
                cap = MAX_SAMPLE_ROWS
            return [compact_values(item, depth=depth + 1, key=key) for item in value[:cap]]
        if isinstance(value, str):
            return value[:160]
        return value

    original_schema_count = len(payload.get("schema", []))
    payload["sample_rows"] = compact_values(payload.get("sample_rows", [])[:MAX_SAMPLE_ROWS], key="sample_rows")
    payload["numeric_statistics"] = compact_values(payload.get("numeric_statistics", [])[:12], key="numeric_statistics")
    payload["categorical_top_values"] = compact_values(payload.get("categorical_top_values", [])[:8], key="categorical_top_values")
    schema = payload.get("schema", [])
    payload["schema"] = [[str(item[0])[:96], str(item[1])[:40]] for item in schema if isinstance(item, list) and len(item) >= 2]
    text = encode()
    if len(text) <= MAX_CONTEXT_CHARS:
        return text

    payload["sample_rows"] = []
    payload["categorical_top_values"] = []
    payload["numeric_statistics"] = payload["numeric_statistics"][:6]
    payload["summary"] = compact_values(payload.get("summary", {}), key="summary")
    payload["model_schema"] = compact_values(payload.get("model_schema", {}), key="model_schema")
    orig_avail_cols = [str(column)[:96] for column in payload.get("available_columns", [])[:100]]
    payload["available_columns"] = orig_avail_cols
    for limit in (100, 50, 20, 10, 5, 1, 0):
        payload["schema"] = payload["schema"][:limit]
        payload["available_columns"] = orig_avail_cols[:max(limit, min(len(orig_avail_cols), 30))]
        text = encode()
        if len(text) <= MAX_CONTEXT_CHARS:
            omitted = max(0, original_schema_count - len(payload["schema"]))
            if omitted:
                payload["omitted_schema_columns"] = omitted
                text = encode()
            if len(text) <= MAX_CONTEXT_CHARS:
                return text
    payload["available_columns"] = []
    text = encode()
    if len(text) <= MAX_CONTEXT_CHARS:
        return text

    # Progressive trimming: shed secondary metadata BEFORE touching question_evidence / live SQL!
    if isinstance(payload.get("summary"), dict):
        payload["summary"].pop("key_insights", None)
    payload["model_schema"] = {}
    payload["numeric_statistics"] = []
    text = encode()
    if len(text) <= MAX_CONTEXT_CHARS:
        return text

    priority_labels = {
        "Persisted canonical metrics registry",
        "Population scope and cleaning vs outlier retention",
        "Verified Olist order, customer, cancellation, and delivery KPIs",
        "Verified delivery status vs review score comparison",
        "Categorical statistical hypothesis tests (ANOVA / Kruskal-Wallis)",
        "Verified product category revenue and units sold",
        "Verified monthly revenue with complete-period peak and cutoff flags",
        "Monthly revenue time-series with peak and trough periods",
        "Deterministic time-series forecast and projections",
        "Executive summary findings, top categories, and payment breakdowns",
    }
    q_ev = payload.get("question_evidence")
    forecast_summary = (payload.get("summary") or {}).get("forecast") if isinstance(payload.get("summary"), dict) else None
    series_snapshot: dict[str, Any] | None = None
    scope_snapshot: dict[str, Any] | None = None
    if isinstance(q_ev, list):
        for item in q_ev:
            if not isinstance(item, dict) or not isinstance(item.get("facts"), dict):
                continue
            lbl = str(item.get("label") or "")
            f_dict = item["facts"]
            if lbl == "Monthly revenue time-series with peak and trough periods" and f_dict.get("monthly_totals"):
                series_snapshot = {
                    "peak_month": f_dict.get("peak_month"),
                    "peak_value": f_dict.get("peak_value"),
                    "trough_month": f_dict.get("trough_month"),
                    "trough_value": f_dict.get("trough_value"),
                    "periods": [[m.get("period"), m.get("value")] for m in f_dict["monthly_totals"] if isinstance(m, dict)],
                }
            elif lbl == "Deterministic time-series forecast and projections" and f_dict.get("forecast") and not forecast_summary:
                forecast_summary = {
                    "method": f_dict.get("method"),
                    "grain": f_dict.get("grain"),
                    "horizon": f_dict.get("horizon"),
                    "forecast": f_dict.get("forecast"),
                }
            elif lbl == "Population scope and cleaning vs outlier retention":
                scope_snapshot = f_dict
        # Pin canonical monthly series, forecast, and population scope snapshots inside summary
        # whenever evidence trimming begins, so large evidence sets never evict complete periods/forecasts.
        if series_snapshot or forecast_summary or scope_snapshot:
            sum_box = dict(payload.get("summary") or {}) if isinstance(payload.get("summary"), dict) else {}
            if series_snapshot:
                sum_box["monthly_series"] = series_snapshot
            if forecast_summary:
                sum_box["forecast"] = forecast_summary
            if scope_snapshot:
                sum_box["population_scopes"] = scope_snapshot
            payload["summary"] = sum_box
        live_ev = [item for item in q_ev if isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result"]
        kpi_ev = [item for item in q_ev if isinstance(item, dict) and item.get("label") == "Stored analysis summary KPIs"]
        remaining_ev = [item for item in q_ev if item not in live_ev and item not in kpi_ev]
        if question:
            other_ev = sorted(
                remaining_ev,
                key=lambda item: (
                    _question_relevance_score(item, question),
                    1 if str(item.get("label") or "") in priority_labels else 0,
                ),
            )
        else:
            other_low = [item for item in remaining_ev if str(item.get("label") or "") not in priority_labels]
            other_hi = [item for item in remaining_ev if str(item.get("label") or "") in priority_labels]
            other_ev = [*other_low, *other_hi]
        for ev_limit in (8, 6, 4, 3, 2, 1, 0):
            # Prefer live DuckDB result + stored KPIs + trailing (most specific) question evidence
            tail = other_ev[-ev_limit:] if ev_limit > 0 else []
            payload["question_evidence"] = [*kpi_ev[:1], *tail, *live_ev[:1]]
            text = encode()
            if len(text) <= MAX_CONTEXT_CHARS:
                return text

    # Final bounded summary while strictly preserving live DuckDB result, complete period series, forecast & scopes.
    live_ev_final: list[Any] = []
    if isinstance(payload.get("question_evidence"), list):
        for item in payload["question_evidence"]:
            if isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result":
                f_copy = dict(item.get("facts") or {})
                if isinstance(f_copy.get("rows"), list):
                    f_copy["rows"] = f_copy["rows"][:36]
                live_ev_final.append({**item, "facts": f_copy})
                break
    minimal: dict[str, Any] = {
        "row_count": payload.get("row_count"),
        "column_count": payload.get("column_count", original_schema_count),
        "available_columns": [str(column)[:48] for column in payload.get("available_columns", [])[:5]],
        "schema": payload.get("schema", [])[:5],
        "omitted_schema_columns": max(0, original_schema_count - min(original_schema_count, 5)),
    }
    if payload.get("currency"):
        minimal["currency"] = payload["currency"]
    if forecast_summary or series_snapshot or scope_snapshot:
        minimal["summary"] = {}
        if forecast_summary:
            minimal["summary"]["forecast"] = forecast_summary
        if series_snapshot:
            minimal["summary"]["monthly_series"] = series_snapshot
        if scope_snapshot:
            minimal["summary"]["population_scopes"] = scope_snapshot
    if live_ev_final:
        minimal["question_evidence"] = live_ev_final
    encoded = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > MAX_CONTEXT_CHARS:
        minimal.pop("currency", None)
        minimal["available_columns"] = []
        minimal["schema"] = []
        encoded = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > MAX_CONTEXT_CHARS and live_ev_final:
        for row_cap in (24, 12, 6):
            if isinstance(live_ev_final[0].get("facts", {}).get("rows"), list):
                live_ev_final[0]["facts"]["rows"] = live_ev_final[0]["facts"]["rows"][:row_cap]
            encoded = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if len(encoded) <= MAX_CONTEXT_CHARS:
                break
    if len(encoded) > MAX_CONTEXT_CHARS and isinstance(minimal.get("summary"), dict):
        minimal["summary"].pop("population_scopes", None)
        encoded = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return encoded


def build_pipeline_audit_evidence(
    run_dir: str | Path | None = None,
    *,
    summary: dict[str, Any] | None = None,
    quality: dict[str, Any] | None = None,
    model_schema: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build structured evidence items for cleaning, retention, imputation, joins, and summary metrics."""
    dir_path = Path(run_dir) if run_dir else None
    evidence_items: list[dict[str, Any]] = []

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

    # Preserve the full-population Olist facts and period contract as explicit
    # evidence so Ask AI does not have to reconstruct them from sampled summaries.
    if dir_path:
        try:
            olist = json.loads((dir_path / "olist_analysis.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            olist = {}
        olist_kpis = olist.get("kpis") if isinstance(olist, dict) else None
        if isinstance(olist_kpis, dict) and olist_kpis:
            evidence_items.append({
                "label": "Verified Olist order, customer, cancellation, and delivery KPIs",
                "facts": {
                    key: value for key, value in olist_kpis.items()
                    if isinstance(value, (str, int, bool)) or (isinstance(value, float) and math.isfinite(value))
                },
            })

        try:
            delivery = json.loads((dir_path / "delivery_driver_analysis.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
            delivery = {}
        if isinstance(delivery, dict):
            statistical_tests = delivery.get("statistical_tests")
            feature_importance = delivery.get("feature_importance")
            delivery_warnings = delivery.get("warnings")
            statistical_tests = statistical_tests if isinstance(statistical_tests, list) else []
            feature_importance = feature_importance if isinstance(feature_importance, list) else []
            delivery_warnings = delivery_warnings if isinstance(delivery_warnings, list) else []
            scalar_keys = {"sample_rows", "validation_auc", "importance_method"}
            test_keys = {
                "test", "driver", "target", "statistic", "p_value", "degrees_of_freedom",
                "cramers_v", "breach_mean", "no_breach_mean", "group_count", "rows", "interpretation",
            }
            importance_keys = {"feature", "mean_roc_auc_drop", "std_roc_auc_drop", "model_validation_auc"}
            driver_facts = {
                key: value[:400] if isinstance(value, str) else value
                for key, value in delivery.items()
                if key in scalar_keys and isinstance(value, (str, int, float, bool))
                and (not isinstance(value, float) or math.isfinite(value))
            }
            driver_facts["statistical_tests"] = [
                {
                    key: value[:400] if isinstance(value, str) else value
                    for key, value in item.items()
                    if key in test_keys and isinstance(value, (str, int, float, bool))
                    and (not isinstance(value, float) or math.isfinite(value))
                }
                for item in statistical_tests[:10]
                if isinstance(item, dict)
            ]
            driver_facts["feature_importance"] = [
                {
                    key: value[:200] if isinstance(value, str) else value
                    for key, value in item.items()
                    if key in importance_keys and isinstance(value, (str, int, float, bool))
                    and (not isinstance(value, float) or math.isfinite(value))
                }
                for item in feature_importance[:10]
                if isinstance(item, dict)
            ]
            driver_facts["warnings"] = [
                str(value)[:300] for value in delivery_warnings[:5]
                if isinstance(value, str)
            ]
            if any(driver_facts.values()):
                evidence_items.append({
                    "label": "Verified delivery driver statistical and feature analyses",
                    "facts": driver_facts,
                })

        insights_path = dir_path / "insights.csv"
        if insights_path.is_file():
            try:
                with insights_path.open("r", encoding="utf-8-sig", newline="") as stream:
                    insights = []
                    for row in csv.DictReader(stream):
                        insight = {
                            key: str(row.get(key) or "")[:500]
                            for key in ("id", "category", "title", "finding", "so_what", "evidence", "confidence")
                            if row.get(key)
                        }
                        if insight:
                            insights.append(insight)
                        if len(insights) >= 12:
                            break
            except (OSError, csv.Error, UnicodeError):
                insights = []
            if insights:
                evidence_items.append({
                    "label": "Stored full-run findings and recommendations",
                    "facts": {"insights": insights},
                })

        try:
            registry = json.loads((dir_path / "metrics_registry.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            registry = {}
        if isinstance(registry, dict):
            canonical_facts = {
                key: registry[key]
                for key in ("canonical_revenue", "canonical_orders", "canonical_customers", "cohort_retention", "revenue_bridge")
                if isinstance(registry.get(key), dict)
            }
            if canonical_facts:
                evidence_items.append({
                    "label": "Persisted canonical metrics registry",
                    "facts": canonical_facts,
                })
        registry_periods = registry.get("periods") if isinstance(registry, dict) else None
        if isinstance(registry_periods, dict):
            evidence_items.append({
                "label": "Canonical full-population observation window and period growth",
                "facts": {
                    key: registry_periods.get(key)
                    for key in (
                        "observation_start", "observation_end", "latest_period_label",
                        "mom_growth_pct", "mom_comparison_period", "yoy_growth_pct",
                        "yoy_comparison_period", "yoy_definition",
                        "ytd_lfl_yoy_growth_pct", "ytd_lfl_comparison", "ytd_lfl_definition",
                    )
                    if registry_periods.get(key) is not None
                },
            })

        monthly_path = dir_path / "monthly_revenue.csv"
        if monthly_path.is_file():
            try:
                with monthly_path.open("r", encoding="utf-8-sig", newline="") as stream:
                    monthly_rows = list(csv.DictReader(stream))
                def monthly_number(row: dict[str, Any]) -> float | None:
                    raw = row.get("gmv") or row.get("revenue") or row.get("value")
                    try:
                        value = float(raw)
                    except (TypeError, ValueError, OverflowError):
                        return None
                    return value if math.isfinite(value) else None
                complete_rows = [
                    row for row in monthly_rows
                    if str(row.get("period_status") or row.get("status") or "complete").casefold() == "complete"
                    and str(row.get("excluded_from_growth") or "false").casefold() not in {"true", "1", "yes"}
                    and monthly_number(row) is not None
                ]
                if complete_rows:
                    peak = max(complete_rows, key=lambda row: (monthly_number(row) or 0.0, str(row.get("revenue_month") or row.get("period") or "")))
                    partial_rows = [
                        {
                            "period": row.get("revenue_month") or row.get("period"),
                            "status": row.get("period_status") or row.get("status"),
                            "orders": row.get("orders") or row.get("records"),
                            "reason": row.get("cutoff_reason") or row.get("reason"),
                        }
                        for row in monthly_rows
                        if str(row.get("period_status") or row.get("status") or "").casefold() != "complete"
                    ]
                    evidence_items.append({
                        "label": "Verified monthly revenue with complete-period peak and cutoff flags",
                        "facts": {
                            "complete_month_peak": {
                                "period": peak.get("revenue_month") or peak.get("period"),
                                "value": round(monthly_number(peak) or 0.0, 2),
                                "currency_code": (registry.get("canonical_revenue") or {}).get("currency_code") if isinstance(registry, dict) else None,
                                "currency_symbol": (registry.get("canonical_revenue") or {}).get("currency_symbol") if isinstance(registry, dict) else None,
                            },
                            "latest_complete_month": (registry_periods.get("latest_period") or {}).get("period") if isinstance(registry_periods, dict) else None,
                            "latest_complete_month_yoy_pct": registry_periods.get("yoy_growth_pct") if isinstance(registry_periods, dict) else None,
                            "yoy_comparison_period": registry_periods.get("yoy_comparison_period") if isinstance(registry_periods, dict) else None,
                            "cutoff_periods": partial_rows[:12],
                            "definition": "Peak ranks only periods with Complete status and excluded_from_growth=false; sparse ramp-up and partial cutoff periods are excluded.",
                        },
                    })
            except (OSError, csv.Error, UnicodeError):
                pass

        category_path = dir_path / "category_performance.csv"
        if category_path.is_file():
            try:
                with category_path.open("r", encoding="utf-8-sig", newline="") as stream:
                    category_rows = list(csv.DictReader(stream))
                category_rows = sorted(
                    (row for row in category_rows if row.get("category")),
                    key=lambda row: float(row.get("gmv") or 0.0) if math.isfinite(float(row.get("gmv") or 0.0)) else 0.0,
                    reverse=True,
                )
                evidence_items.append({
                    "label": "Verified product category revenue and units sold",
                    "facts": {
                        "grain": "product category; item-level revenue aggregated after product and translation lookup joins",
                        "top_categories": [
                            {
                                "category_english": row.get("category"),
                                "total_item_revenue": round(float(row.get("gmv") or 0.0), 2),
                                "units_sold": int(float(row.get("order_items") or 0)),
                                "order_count": int(float(row.get("order_volume") or 0)),
                            }
                            for row in category_rows[:10]
                        ],
                    },
                })
            except (OSError, csv.Error, UnicodeError, TypeError, ValueError, OverflowError):
                pass

    # 5. Payment breakdown & category performance
    top_payments: list[str] = []
    payment_numeric_facts: dict[str, float] = {}   # e.g. eligible credit_card breakdown from payment_method_breakdown.csv
    payment_method_rows: list[dict[str, Any]] = []
    if dir_path and (dir_path / "payment_method_breakdown.csv").exists():
        try:
            with open(dir_path / "payment_method_breakdown.csv", "r", encoding="utf-8") as f:
                raw_payment_rows = list(csv.DictReader(f))
            total_pay_val = sum(
                float(r.get("payment_value") or 0)
                for r in raw_payment_rows
                if (r.get("payment_type") or r.get("\ufeffpayment_type")) not in {None, "", "not_defined"}
            )
            for r in raw_payment_rows:
                ptype = r.get("payment_type") or r.get("\ufeffpayment_type")
                pval = float(r.get("payment_value") or 0)
                if ptype and ptype != "not_defined":
                    share_pct = round(100.0 * pval / total_pay_val, 2) if total_pay_val else 0.0
                    top_payments.append(f"{ptype} ({pval:,.0f})")
                    payment_numeric_facts[ptype] = round(pval, 2)
                    payment_method_rows.append({
                        "payment_type": ptype,
                        "orders": int(float(r.get("orders") or 0)),
                        "payment_transactions": int(float(r.get("payment_transactions") or 0)),
                        "payment_value": round(pval, 2),
                        "share_pct": share_pct,
                    })
        except Exception:
            pass

    review_impact_path = None
    if dir_path:
        for candidate_name in ("delivery_review_impact.csv", "late_delivery_vs_review.csv"):
            candidate_path = dir_path / candidate_name
            if candidate_path.exists():
                review_impact_path = candidate_path
                break
    if review_impact_path is not None:
        try:
            with open(review_impact_path, "r", encoding="utf-8-sig") as f:
                dr_rows = []
                for r in csv.DictReader(f):
                    if r.get("delivery_status"):
                        dr_entry: dict[str, Any] = {
                            "delivery_status": r.get("delivery_status"),
                            "orders": int(float(r.get("orders") or 0)),
                            "average_review_score": round(float(r.get("average_review_score") or 0), 2),
                            "average_delivery_delay_days": round(float(r.get("average_delivery_delay_days") or 0), 2),
                        }
                        if r.get("late_rate") not in (None, ""):
                            dr_entry["late_rate"] = round(float(r["late_rate"]), 4)
                        if r.get("review_score_delta_vs_on_time") not in (None, ""):
                            dr_entry["review_score_delta_vs_on_time"] = round(float(r["review_score_delta_vs_on_time"]), 2)
                        dr_rows.append(dr_entry)
                if dr_rows:
                    evidence_items.append({
                        "label": "Verified delivery status vs review score comparison",
                        "facts": {"delivery_review_rows": dr_rows},
                    })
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
                **({"payment_methods": payment_method_rows[:6]} if payment_method_rows else {}),
                "top_categories": ", ".join(top_categories[:5]),
                "total_rows_analyzed": s_data.get("rows_analyzed", s_data.get("rows_analysed")),
                # Numeric values stored explicitly so verify_numeric_claims can find them
                "payment_values": payment_numeric_facts,
                "category_gmv": {k: v for k, v in list(category_numeric_facts.items())[:5]},
            }
        })

    # Audit item 5: Complete monthly/period time-series (peak/trough across all periods) & forecast
    monthly_data: list[dict[str, Any]] = []
    if isinstance(registry_periods, dict) and isinstance(registry_periods.get("values"), list) and registry_periods["values"]:
        monthly_data = [
            {
                "period": str(m.get("period") or m.get("label") or ""),
                "value": round(float(m.get("value")), 2),
                **({"status": str(m.get("status"))} if m.get("status") else {}),
            }
            for m in registry_periods["values"]
            if isinstance(m, dict) and m.get("value") is not None and math.isfinite(float(m.get("value")))
        ]
    if not monthly_data and dir_path:
        eda_path = dir_path / "eda.json"
        if eda_path.exists():
            try:
                eda = json.loads(eda_path.read_text(encoding="utf-8"))
                monthly_data = eda.get("business_analysis", {}).get("chart_data", {}).get("monthly", [])
            except Exception:
                pass
    if isinstance(monthly_data, list) and monthly_data:
        complete_months = [
            m for m in monthly_data
            if str(m.get("status") or "complete").casefold() not in {"partial", "incomplete", "sparse", "no_observations"}
        ] or monthly_data
        sorted_months = sorted(complete_months, key=lambda m: float(m.get("value", 0)), reverse=True)
        peak = sorted_months[0] if sorted_months else None
        trough = sorted_months[-1] if sorted_months else None
        evidence_items.append({
            "label": "Monthly revenue time-series with peak and trough periods",
            "facts": {
                "monthly_totals": [
                    {"period": m.get("period"), "value": round(float(m.get("value", 0)), 2)}
                    for m in monthly_data[-60:]
                ],
                "peak_month": peak.get("period") if peak else None,
                "peak_value": round(float(peak.get("value", 0)), 2) if peak else None,
                "trough_month": trough.get("period") if trough else None,
                "trough_value": round(float(trough.get("value", 0)), 2) if trough else None,
                "total_months": len(monthly_data),
            }
        })

    fc_block = s_data.get("forecast") if isinstance(s_data, dict) else None
    if isinstance(fc_block, dict) and fc_block.get("available") and fc_block.get("forecast"):
        fc_points = []
        for point in fc_block.get("forecast") or []:
            if not isinstance(point, dict):
                continue
            entry = {"period": point.get("period")}
            for num_k in ("value", "ci_lower", "ci_upper"):
                if point.get(num_k) is not None and math.isfinite(float(point[num_k])):
                    entry[num_k] = round(float(point[num_k]), 2)
            fc_points.append(entry)
        if fc_points:
            evidence_items.append({
                "label": "Deterministic time-series forecast and projections",
                "facts": {
                    "method": fc_block.get("method"),
                    "grain": fc_block.get("grain"),
                    "horizon": fc_block.get("horizon"),
                    "validation": fc_block.get("validation"),
                    "forecast": fc_points,
                },
            })

    # Explicit population scope reconciliation: eligible orders vs raw orders & retained outlier flags vs excluded rows
    retained_outlier_flags: int | None = None
    quarantined_excluded_rows: int | None = None
    if dir_path:
        out_path = dir_path / "outlier_flags.csv"
        if out_path.is_file():
            try:
                with out_path.open("rb") as fh:
                    retained_outlier_flags = max(0, sum(1 for _ in fh) - 1)
            except OSError:
                retained_outlier_flags = None
        quar_path = dir_path / "quarantined_rows.csv"
        if quar_path.is_file():
            try:
                with quar_path.open("rb") as fh:
                    quarantined_excluded_rows = max(0, sum(1 for _ in fh) - 1)
            except OSError:
                quarantined_excluded_rows = None
    ord_metric = registry.get("canonical_orders") if isinstance(registry, dict) and isinstance(registry.get("canonical_orders"), dict) else {}
    eligible_orders_val = ord_metric.get("value") if isinstance(ord_metric, dict) else None
    raw_orders_val = s_data.get("source_rows") if isinstance(s_data, dict) else None
    if any(v is not None for v in (eligible_orders_val, raw_orders_val, retained_outlier_flags, quarantined_excluded_rows)):
        evidence_items.append({
            "label": "Population scope and cleaning vs outlier retention",
            "facts": {
                **({"raw_source_rows": int(raw_orders_val)} if raw_orders_val is not None else {}),
                **({"eligible_analyzed_rows": int(eligible_orders_val)} if eligible_orders_val is not None else {}),
                **({"quarantined_excluded_rows": int(quarantined_excluded_rows)} if quarantined_excluded_rows is not None else {}),
                **({"retained_outlier_flag_events": int(retained_outlier_flags)} if retained_outlier_flags is not None else {}),
                "outlier_rows_excluded": 0,
                "note": "Eligible metrics use active non-excluded orders; statistical outlier flags are retained for audit and never excluded.",
            },
        })

    if dir_path:
        recon_rows: list[dict[str, Any]] = []
        recon_path = dir_path / "reconciliation_report.csv"
        if recon_path.is_file():
            try:
                with recon_path.open("r", encoding="utf-8-sig", newline="") as rf:
                    for rr in csv.DictReader(rf):
                        recon_rows.append({
                            k: (round(float(v), 2) if k in {"expected", "actual", "difference"} and str(v or "").strip() not in {"", "None"} else v)
                            for k, v in rr.items()
                        })
            except (OSError, csv.Error, ValueError):
                recon_rows = []
        qa_audit_facts: dict[str, Any] = {}
        qa_path = dir_path / "qa_audit_report.json"
        if qa_path.is_file():
            try:
                qa_raw = json.loads(qa_path.read_text(encoding="utf-8"))
                if isinstance(qa_raw, dict):
                    qa_audit_facts = {
                        "overall": qa_raw.get("overall"),
                        "summary": qa_raw.get("summary"),
                    }
            except (OSError, ValueError, TypeError):
                qa_audit_facts = {}
        if recon_rows or qa_audit_facts:
            evidence_items.append({
                "label": "Canonical reconciliation and QA audit checks",
                "facts": {
                    **({"reconciliation_checks": recon_rows[:16]} if recon_rows else {}),
                    **({"qa_audit": qa_audit_facts} if qa_audit_facts else {}),
                },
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

    # Audit item 7: Categorical hypothesis test table (ANOVA / Kruskal-Wallis) for driver significance routing
    if dir_path and (dir_path / "hypothesis_tests.csv").is_file():
        try:
            with (dir_path / "hypothesis_tests.csv").open("r", encoding="utf-8-sig", newline="") as hf:
                ht_rows = list(csv.DictReader(hf))
            if ht_rows:
                parsed_ht = []
                for r in ht_rows:
                    dim_n = str(r.get("dimension") or r.get("driver") or "").strip()
                    if not dim_n:
                        continue
                    try:
                        p_adj = float(r.get("p_value_adjusted") or r.get("p_value") or 1.0)
                    except (TypeError, ValueError):
                        p_adj = 1.0
                    try:
                        eff = float(r.get("effect_size") or 0.0)
                    except (TypeError, ValueError):
                        eff = 0.0
                    sig_flag = str(r.get("significant") or "").strip().casefold() in {"true", "1", "yes"}
                    parsed_ht.append({
                        "dimension": dim_n,
                        "test": str(r.get("test") or "").strip(),
                        "p_value_adjusted": round(p_adj, 6),
                        "effect_size": round(eff, 4),
                        "significant": sig_flag,
                        "groups": r.get("groups"),
                    })
                parsed_ht.sort(key=lambda item: (0 if item["significant"] else 1, -item["effect_size"], item["p_value_adjusted"]))
                if parsed_ht:
                    evidence_items.append({
                        "label": "Categorical statistical hypothesis tests (ANOVA / Kruskal-Wallis)",
                        "facts": {"categorical_hypothesis_tests": parsed_ht[:10]},
                    })
        except (OSError, csv.Error, UnicodeError):
            pass

    # Audit item 8: Free-text keyword/topic mining and Geospatial Haversine enrichment (when present)
    if dir_path and (dir_path / "text_mining_topics.csv").is_file():
        try:
            with (dir_path / "text_mining_topics.csv").open("r", encoding="utf-8-sig", newline="") as tf:
                tm_rows = [dict(r) for _, r in zip(range(12), csv.DictReader(tf))]
            if tm_rows:
                evidence_items.append({
                    "label": "Free-text / comment topic mining and sentiment keywords",
                    "facts": {"top_text_topics": tm_rows},
                })
        except (OSError, csv.Error, UnicodeError):
            pass

    if dir_path and (dir_path / "geospatial_haversine_analysis.json").is_file():
        try:
            geo_raw = json.loads((dir_path / "geospatial_haversine_analysis.json").read_text(encoding="utf-8"))
            if isinstance(geo_raw, dict) and geo_raw.get("summary"):
                evidence_items.append({
                    "label": "Geospatial Haversine distance impact on delivery and cost",
                    "facts": geo_raw.get("summary") if isinstance(geo_raw.get("summary"), dict) else {"summary": geo_raw.get("summary")},
                })
        except (OSError, ValueError, TypeError):
            pass

    return evidence_items


def context_with_question_evidence(context: dict[str, Any], evidence: dict[str, Any], *, question: str = "") -> str:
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
        "Persisted canonical metrics registry",
        "Canonical reconciliation and QA audit checks",
        "Stored analysis summary KPIs",
        "Population scope and cleaning vs outlier retention",
        "Pipeline cleaning, deduplication, and row retention audit",
        "Data quality, missing values, and imputation checks",
        "Validated join relationships and star schema",
        "Executive summary findings, top categories, and payment breakdowns",
        "Monthly revenue time-series with peak and trough periods",
        "Deterministic time-series forecast and projections",
        "Verified Olist order, customer, cancellation, and delivery KPIs",
        "Canonical full-population observation window and period growth",
        "Verified monthly revenue with complete-period peak and cutoff flags",
        "Verified product category revenue and units sold",
        "Verified delivery status vs review score comparison",
        "Categorical statistical hypothesis tests (ANOVA / Kruskal-Wallis)",
        "RFM customer segmentation summary",
        "Metric verification and reportability",
        "Cohort and RFM analysis",
    }

    high_priority_summary = {
        "Persisted canonical metrics registry",
        "Population scope and cleaning vs outlier retention",
        "Verified Olist order, customer, cancellation, and delivery KPIs",
        "Verified delivery status vs review score comparison",
        "Categorical statistical hypothesis tests (ANOVA / Kruskal-Wallis)",
        "Verified product category revenue and units sold",
        "Verified monthly revenue with complete-period peak and cutoff flags",
        "Monthly revenue time-series with peak and trough periods",
        "Deterministic time-series forecast and projections",
        "Verified delivery driver statistical and feature analyses",
        "Free-text / comment topic mining and sentiment keywords",
        "Geospatial Haversine distance impact on delivery and cost",
        "Executive summary findings, top categories, and payment breakdowns",
    }
    if question:
        scored_other = sorted(
            other_evidence,
            key=lambda item: (
                _question_relevance_score(item, question),
                1 if str(item.get("label") or "") in high_priority_summary else 0,
            ),
            reverse=True,
        )
        preserved = list(reversed(scored_other[:15]))
    else:
        summary_evidence = [
            item for item in other_evidence
            if isinstance(item, dict) and item.get("label") in verified_summary_labels
        ]
        summary_evidence.sort(key=lambda item: 1 if str(item.get("label") or "") in high_priority_summary else 0)
        question_evidence = [
            item for item in other_evidence
            if item not in summary_evidence
        ]
        preserved = [*summary_evidence[:15], *question_evidence[: max(0, 15 - len(summary_evidence))]]
    prioritized = [*preserved[:15], *live_results[:1]]
    ev_preserve_48 = {"monthly_totals", "periods", "series", "monthly", "forecast", "rows"}
    ev_preserve_24 = {"groups", "top_categories", "payment_methods", "segments", "delivery_review_rows"}

    def compact_fact(value: Any, key: str = "") -> Any:
        if isinstance(value, float):
            return round(value, 4) if math.isfinite(value) else None
        if isinstance(value, str):
            if key == "top_5_entities":
                if len(value) <= 600:
                    return value
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        trimmed = [
                            {
                                "entity": str(item.get("entity", ""))[:28],
                                "total": round(float(item.get("total", 0)), 4)
                                if isinstance(item.get("total"), (int, float)) else item.get("total"),
                            }
                            for item in parsed[:5]
                            if isinstance(item, dict)
                        ]
                        return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
                return value[:600]
            return value[:120]
        if isinstance(value, dict):
            return {str(k)[:80]: compact_fact(item, str(k)) for k, item in list(value.items())[:18]}
        if isinstance(value, list):
            cap = 48 if key in ev_preserve_48 else (24 if key in ev_preserve_24 else MAX_SAMPLE_ROWS)
            return [compact_fact(item, key) for item in value[:cap]]
        return value

    for item in prioritized:
        if not isinstance(item, dict):
            continue
        facts = item.get("facts", {})
        if isinstance(facts, dict):
            facts = dict(facts)
            for caveat_key in ("caveats", "warnings", "coverage_notes"):
                if isinstance(facts.get(caveat_key), list):
                    facts[caveat_key] = facts[caveat_key][:5]
            if isinstance(facts.get("rows"), list):
                facts["rows"] = facts["rows"][:48]
            if isinstance(facts.get("groups"), list):
                facts["groups"] = facts["groups"][:24]
        compact_evidence.append({
            "id": str(item.get("id") or "")[:12],
            "label": str(item.get("label") or "")[:100],
            "facts": compact_fact(facts),
        })
    payload = {**context, "question_evidence": compact_evidence}
    if isinstance(payload.get("caveats"), list):
        payload["caveats"] = payload["caveats"][:5]
    if any(item.get("label") == "Categorical value counts and percentages" for item in compact_evidence):
        payload.pop("categorical_top_values", None)
    payload["sample_rows"] = payload.get("sample_rows", [])[:MAX_SAMPLE_ROWS]
    payload["numeric_statistics"] = payload.get("numeric_statistics", [])[:8]
    return _compact_payload(payload, question=question)


def build_compact_dataset_context(
    parquet_path: str | Path | dict[str, str | Path],
    *,
    profile: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    model_schema: dict[str, Any] | None = None,
    include_internal_columns: bool = False,
) -> dict[str, Any]:
    """Return compact JSON with schema, nulls, measure stats, and category counts."""
    if isinstance(parquet_path, dict):
        sources = dict(parquet_path)
        primary = sources.pop("active_dataset", None)
        if primary is None:
            raise FileNotFoundError("The active run has no primary analytics table.")
        context = build_compact_dataset_context(
            primary,
            profile=profile,
            summary=summary,
            model_schema=model_schema,
            include_internal_columns=include_internal_columns,
        )
        primary_root = Path(primary).resolve().parent
        schema_data = model_schema or {}
        model_tables = [item for item in schema_data.get("tables", []) if isinstance(item, dict)]
        model_relationships = [item for item in schema_data.get("relationships", []) if isinstance(item, dict)]

        def normalized_table_name(value: Any) -> str:
            return re.sub(r"^(?:cleaned_|staged_|fact_|dim_)", "", str(value or ""), flags=re.IGNORECASE).casefold()

        def table_metadata(name: str) -> dict[str, Any]:
            match = next((item for item in model_tables if normalized_table_name(item.get("name")) == normalized_table_name(name)), {})
            join_keys = sorted({
                str(edge.get("fromColumn") or "")
                for edge in model_relationships
                if normalized_table_name(edge.get("fromTable")) == normalized_table_name(name) and edge.get("fromColumn")
            } | {
                str(edge.get("toColumn") or "")
                for edge in model_relationships
                if normalized_table_name(edge.get("toTable")) == normalized_table_name(name) and edge.get("toColumn")
            })
            return {
                "role": str(match.get("role") or ""),
                "grain": match.get("grain"),
                "row_count": match.get("rows"),
                "join_keys": join_keys,
            }

        catalog: list[dict[str, Any]] = [{
            "name": "active_dataset",
            "columns": [{**column, "table": "active_dataset"} for column in context["query_schema"]["columns"]],
        }]
        all_columns = list(catalog[0]["columns"])
        connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
        described_by_path: dict[str, list[tuple[str, str]]] = {}
        try:
            for table_name, raw_path in sources.items():
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(table_name)) or str(table_name).casefold() == "active_dataset":
                    raise ValueError("The active run's dataset catalog contains an invalid table name.")
                candidate = Path(raw_path)
                if candidate.is_symlink() or not candidate.is_file() or candidate.suffix.casefold() not in {".parquet", ".csv"}:
                    raise FileNotFoundError(f"The cleaned table {table_name} is unavailable.")
                resolved = candidate.resolve()
                if primary_root not in resolved.parents:
                    raise FileNotFoundError(f"The cleaned table {table_name} is outside the active run directory.")
                resolved_key = str(resolved).casefold()
                if resolved_key not in described_by_path:
                    reader = (
                        f"read_parquet({_ql(resolved.as_posix())})"
                        if resolved.suffix.casefold() == ".parquet"
                        else f"read_csv_auto({_ql(resolved.as_posix())}, sample_size=1024)"
                    )
                    described_by_path[resolved_key] = [
                        (str(row[0]), str(row[1]).upper())
                        for row in connection.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()
                    ]
                described = described_by_path[resolved_key]
                table_columns = [
                    {"name": col_name, "type": col_type, "table": str(table_name)}
                    for col_name, col_type in described
                    if (include_internal_columns or not col_name.startswith("_")) and not _sensitive(col_name)
                ]
                if not table_columns:
                    continue
                catalog.append({"name": str(table_name), **table_metadata(str(table_name)), "columns": table_columns})
                all_columns.extend(table_columns)
        finally:
            connection.close()
        context["query_schema"]["columns"] = all_columns
        context["query_schema"]["tables"] = catalog
        context["query_schema"]["relationships"] = [
            {
                key: item.get(key)
                for key in (
                    "fromTable", "fromColumn", "toTable", "toColumn", "cardinality",
                    "preaggregationMode", "join_allowed", "usedInMasterTable",
                )
                if item.get(key) is not None
            }
            for item in model_relationships
        ]
        return context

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
    connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        connection.execute(f"CREATE VIEW _chat_source AS SELECT * FROM {reader}")
        described = connection.execute("DESCRIBE SELECT * FROM _chat_source").fetchall()
        all_columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in described]
        safe_columns = [
            column for column in all_columns
            if not _sensitive(column["name"])
            and (include_internal_columns or not column["name"].startswith("_"))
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

        # Keep raw examples out of model prompts. Verified aggregates, schema roles,
        # and categorical top values provide the needed context without row leakage.
        sample_rows: list[dict[str, Any]] = []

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
        raw_insights = summary_data.get("key_insights") or summary_data.get("insights") or []
        clean_insights: list[str] = []
        if isinstance(raw_insights, list):
            for item in raw_insights[:5]:
                if isinstance(item, dict):
                    t = str(item.get("title") or "").strip()
                    f = str(item.get("finding") or "").strip()
                    msg = f"{t}: {f}".strip(": ") if (t or f) else ""
                else:
                    msg = str(item or "").strip()
                if msg:
                    clean_insights.append(msg[:180])
        summary_context: dict[str, Any] = {
            "run_id": summary_data.get("run_id"),
            "rows_analyzed": summary_data.get("rows_analyzed", summary_data.get("rows_analysed")),
            "fact_table": summary_data.get("fact_table") or (summary_data.get("fields") or {}).get("fact_table"),
            "kpis": summary_kpis,
            "key_insights": clean_insights,
        }
        fc_summary = summary_data.get("forecast")
        if isinstance(fc_summary, dict) and fc_summary.get("available"):
            summary_context["forecast"] = {
                "available": True,
                "method": fc_summary.get("method"),
                "grain": fc_summary.get("grain"),
                "horizon": fc_summary.get("horizon"),
                "validation": fc_summary.get("validation"),
                "forecast": list(fc_summary.get("forecast") or []),
            }
        fi_summary = summary_data.get("target_drivers") if isinstance(summary_data.get("target_drivers"), dict) and (summary_data.get("target_drivers") or {}).get("available") else summary_data.get("feature_importance")
        if isinstance(fi_summary, dict) and fi_summary.get("available"):
            summary_context["feature_importance"] = {
                "metric": fi_summary.get("metric"),
                "task_type": fi_summary.get("task_type"),
                "validation": fi_summary.get("validation"),
                "features": [{"feature": x.get("feature"), "importance": x.get("importance")} for x in (fi_summary.get("features") or [])[:5]],
            }
        ht_summary = summary_data.get("hypothesis_tests")
        if isinstance(ht_summary, dict) and ht_summary.get("available"):
            summary_context["hypothesis_tests"] = [
                {k: item.get(k) for k in ("test", "dimension", "metric", "p_value_adjusted", "effect_size", "effect_size_name", "significant") if item.get(k) is not None}
                for item in (ht_summary.get("tests") or [])[:4]
            ]
        schema_data = model_schema or {}
        relational_schema = {
            "model_name": schema_data.get("modelName") or schema_data.get("model_name"),
            "fact_table": schema_data.get("factTable") or schema_data.get("fact_table"),
            "tables": [
                {
                    "name": str(table.get("name") or ""),
                    "role": str(table.get("role") or ""),
                    "row_count": table.get("rows"),
                    "grain": table.get("grain"),
                }
                for table in (schema_data.get("tables", []) or [])
                if isinstance(table, dict)
            ],
            "relationships": [
                {
                    key: str(item[key])[:160]
                    for key in (
                        "from", "to", "left", "right", "source", "target",
                        "fromTable", "fromColumn", "toTable", "toColumn",
                        "factTable", "factColumn", "dimensionTable", "dimensionColumn",
                        "cardinality", "preaggregationMode",
                    )
                    if item.get(key) is not None
                } | {
                    key: bool(item[key])
                    for key in ("join_allowed", "usedInMasterTable")
                    if key in item
                }
                for item in (schema_data.get("relationships", []) or [])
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
            "privacy": "Raw rows and sensitive-value columns were excluded from the model context.",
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
            "sample_rows": 0,
            "query_schema": {
                "table_name": "active_dataset",
                "columns": [
                    {"name": column["name"], "type": column["type"], "table": "active_dataset"}
                    for column in safe_columns
                ],
                "categorical_samples": categorical_samples,
                "tables": [{
                    "name": "active_dataset",
                    "columns": [{"name": column["name"], "type": column["type"], "table": "active_dataset"} for column in safe_columns],
                }],
            },
        }
    finally:
        connection.close()
