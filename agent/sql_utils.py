import re
from typing import Any

def extract_currency_symbol(semantic_profiles: dict[str, Any] | None) -> str:
    """Extract currency symbol from semantic profiles metrics."""
    if not semantic_profiles:
        return ""
    profiles = semantic_profiles if isinstance(semantic_profiles, dict) else {}
    symbols = {}

    def _find_currency_from_patterns(columns):
        for col in columns:
            if isinstance(col, dict):
                for pattern in (col.get("sample_patterns") or []):
                    if isinstance(pattern, str) and pattern.startswith("currency:"):
                        currency_code = pattern.split(":", 1)[1]
                        return symbols.get(currency_code, currency_code)
        return ""

    for table_name, profile in profiles.items():
        if isinstance(profile, dict):
            metrics = profile.get("metrics", [])
            for metric in metrics:
                if isinstance(metric, dict):
                    unit = metric.get("unit")
                    if not isinstance(unit, str):
                        continue
                    if isinstance(unit, str) and unit.startswith("currency:") and unit.casefold() != "currency:mixed":
                        currency_code = unit.split(":", 1)[1]
                        return symbols.get(currency_code, currency_code)
                    if unit == "currency":
                        columns = profile.get("columns", [])
                        sym = _find_currency_from_patterns(columns)
                        if sym:
                            return sym

            columns = profile.get("columns", [])
            columns_sym = _find_currency_from_patterns(columns)
            if columns_sym:
                return columns_sym

    return ""

def qi(name: str) -> str:
    """Quote SQL identifier safely."""
    clean = str(name).replace('"', '""')
    return f'"{clean}"'

def ql(value) -> str:
    """Quote SQL literal safely."""
    if value is None:
        return "NULL"
    clean = str(value).replace("'", "''")
    return f"'{clean}'"


_STRING_DUCKDB_TYPES = ("VARCHAR", "CHAR", "STRING", "TEXT")


def sql_csv_formula_escape(expr: str) -> str:
    """Neutralize spreadsheet formula triggers (=, +, -, @, tab, CR, LF) on a VARCHAR expression."""
    text_expr = f"CAST({expr} AS VARCHAR)"
    return (
        f"CASE WHEN {expr} IS NOT NULL AND "
        rf"regexp_matches({text_expr}, '^[\t\r\n]|^\s*[=+\-@]') "
        f"THEN '''' || {text_expr} ELSE {text_expr} END"
    )


def duckdb_csv_safe_projection(
    con: Any,
    relation_sql: str,
    select_expressions: list[str] | None = None,
) -> str:
    """Return a DuckDB SELECT projection escaping VARCHAR columns for CSV formula injection while leaving numerics raw."""
    base_select = ", ".join(select_expressions) if select_expressions is not None else "*"
    desc_rows = con.execute(f"DESCRIBE SELECT {base_select} FROM {relation_sql}").fetchall()
    if select_expressions is not None and len(desc_rows) == len(select_expressions):
        safe_parts: list[str] = []
        for expr, row in zip(select_expressions, desc_rows):
            col_name = str(row[0])
            col_type = str(row[1] or "").upper()
            if any(tok in col_type for tok in _STRING_DUCKDB_TYPES):
                # Strip trailing " AS alias" if present before wrapping the value expression
                m_alias = re.match(r"^(?P<val>.+?)\s+AS\s+(?P<alias>.+)$", expr.strip(), flags=re.IGNORECASE | re.DOTALL)
                if m_alias:
                    val_expr = m_alias.group("val").strip()
                    alias_expr = m_alias.group("alias").strip()
                    safe_parts.append(f"{sql_csv_formula_escape(val_expr)} AS {alias_expr}")
                else:
                    safe_parts.append(f"{sql_csv_formula_escape(expr.strip())} AS {qi(col_name)}")
            else:
                safe_parts.append(expr)
        return ", ".join(safe_parts)
    safe_parts = []
    for row in desc_rows:
        col_name = str(row[0])
        col_type = str(row[1] or "").upper()
        col_ref = qi(col_name)
        if any(tok in col_type for tok in _STRING_DUCKDB_TYPES):
            safe_parts.append(f"{sql_csv_formula_escape(col_ref)} AS {col_ref}")
        else:
            safe_parts.append(col_ref)
    return ", ".join(safe_parts) if safe_parts else base_select

def validate_identifier(name: str, context: str = "identifier") -> str:
    """Validate a SQL identifier to prevent injection.

    Args:
        name: The identifier to validate
        context: Context for error messages (e.g., "table", "column")

    Returns:
        The validated identifier name

    Raises:
        ValueError: If the identifier is invalid or contains injection attempts
    """
    if not name:
        raise ValueError(f"Empty {context} is not allowed")

    # Must start with letter or underscore
    if not re.match(r'^[a-zA-Z_]', name):
        raise ValueError(f"Invalid {context}: must start with a letter or underscore")

    # Only alphanumeric and underscore allowed
    if not re.match(r'^[a-zA-Z0-9_]+$', name):
        raise ValueError(f"Invalid {context}: contains invalid characters")

    # Check for SQL injection patterns
    dangerous_patterns = [
        r';\s*--',           # Comment termination
        r';\s*DROP\s',       # DROP statements
        r';\s*DELETE\s',     # DELETE statements
        r';\s*INSERT\s',     # INSERT statements
        r';\s*UPDATE\s',     # UPDATE statements
        r';\s*SELECT\s',     # SELECT statements
        r';\s*UNION\s',      # UNION statements
        r'OR\s+[\'"]?1[\'"]?\s*=\s*[\'"]?1[\'"]?',  # '1'='1' pattern
        r'--',               # SQL comments
        r'/\*',              # Block comment start
        r'\*/',              # Block comment end
        r'`',                # Backticks (MySQL identifiers)
    ]

    name_lower = name.lower()
    for pattern in dangerous_patterns:
        if re.search(pattern, name_lower, re.IGNORECASE):
            raise ValueError(f"Invalid {context}: potential SQL injection detected")

    return name