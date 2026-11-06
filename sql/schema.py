"""Schema module for schema management and versioning."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ColumnSpec:
    """Column specification for schema."""
    name: str
    type: str
    nullable: bool = True
    default: Any = None
    constraints: list[str] = None

    def __post_init__(self):
        if self.constraints is None:
            self.constraints = []


@dataclass
class TableSpec:
    """Table specification for schema."""
    name: str
    columns: list[ColumnSpec]
    primary_key: str | None = None
    foreign_keys: list[dict[str, str]] = None

    def __post_init__(self):
        if self.foreign_keys is None:
            self.foreign_keys = []


def build_schema(
    name: str,
    columns: list[dict[str, Any]],
    primary_key: str | None = None
) -> TableSpec:
    """Build a TableSpec from column definitions."""
    col_specs = []
    for col in columns:
        col_specs.append(ColumnSpec(
            name=col["name"],
            type=col["type"],
            nullable=col.get("nullable", True),
            default=col.get("default"),
            constraints=col.get("constraints", [])
        ))

    return TableSpec(name=name, columns=col_specs, primary_key=primary_key)