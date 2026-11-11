"""Security tests for SQL injection prevention and input validation."""
from __future__ import annotations

import pytest

from agent.sql_utils import qi, ql, validate_identifier


class TestSQLInjectionPrevention:
    """Test SQL identifier and literal quoting functions."""

    def test_valid_identifier(self):
        """Test that valid identifiers pass validation."""
        assert validate_identifier("orders") == "orders"
        assert validate_identifier("order_id") == "order_id"
        assert validate_identifier("user123") == "user123"
        assert validate_identifier("_temp") == "_temp"

    def test_invalid_identifier_sql_injection(self):
        """Test that SQL injection attempts in identifiers are blocked."""
        injection_attempts = [
            "DROP TABLE users;--",
            "orders; DELETE FROM users",
            "' OR '1'='1",
            "1; SELECT * FROM users",
            "table`name",
            "name--",
            "users/*",
        ]
        for attempt in injection_attempts:
            with pytest.raises(ValueError, match="Invalid"):
                validate_identifier(attempt, "identifier")

    def test_qi_quotes_valid_identifier(self):
        """Test that qi properly quotes valid identifiers."""
        assert qi("orders") == '"orders"'
        assert qi("order_id") == '"order_id"'

    def test_ql_quotes_string_literal(self):
        """Test that ql properly escapes string literals."""
        assert ql("hello") == "'hello'"
        assert ql("O'Brien") == "'O''Brien'"
        assert ql("/path/to/file.csv") == "'/path/to/file.csv'"

    def test_ql_handles_path_literal(self):
        from pathlib import Path, PurePosixPath
        path = PurePosixPath("/tmp/data/file.csv")
        assert ql(path) == "'/tmp/data/file.csv'"

    def test_identifier_must_start_with_letter_or_underscore(self):
        """Test that identifiers cannot start with a number."""
        with pytest.raises(ValueError):
            validate_identifier("123orders")

    def test_empty_identifier_fails(self):
        """Test that empty identifiers fail validation."""
        with pytest.raises(ValueError):
            validate_identifier("")

    def test_identifier_with_spaces_fails(self):
        """Test that identifiers with spaces fail validation."""
        with pytest.raises(ValueError):
            validate_identifier("order id")

    def test_nested_quotes_in_literal(self):
        """Test that nested single quotes are properly escaped."""
        text = "it's a 'test' value"
        assert ql(text) == "'it''s a ''test'' value'"