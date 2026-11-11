import re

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