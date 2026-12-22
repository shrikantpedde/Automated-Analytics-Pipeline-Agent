"""Domain plugin base classes and registry.

A domain plugin encapsulates all dataset-specific logic:
- Table detection & column mapping (which tables/columns are relevant)
- Metric definitions (KPI formulas, grain, business rules)
- Domain-specific analyses (cohort, RFM, SLA, etc.)
- Domain-specific charts & chart insights
- Narrative templates (executive takeaways, limitations, methodology)

The core pipeline detects the domain from the data, loads the plugin, and delegates
all domain-specific work to it. This keeps multi_pipeline.py generic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .sql_utils import qi


@dataclass
class DomainTable:
    """A table required by this domain, with column expectations."""
    logical_name: str
    required_columns: set[str]
    table_name_hints: tuple[str, ...] = ()
    optional_columns: set[str] = field(default_factory=set)


@dataclass
class DomainKPI:
    """A KPI defined by the domain."""
    key: str
    label: str
    description: str
    unit: str  # "currency", "count", "ratio", "percent", "days", "text"
    formula_sql: str | None = None  # If None, computed in Python
    dependencies: tuple[str, ...] = ()  # Required column names


@dataclass
class DomainChart:
    """A chart produced by the domain."""
    filename: str
    title: str
    observation: str
    hypothesis: str
    recommendation: str
    dataframe_key: str  # Key in the frames dict returned by analyze()


@dataclass
class DomainAnalysisOutput:
    """Structured output from a domain's analyze() method."""
    detected: bool
    kpis: dict[str, Any]
    insights: list[str]
    warnings: list[str]
    frames: dict[str, pd.DataFrame]  # DataFrames for charts / export
    charts: list[DomainChart]
    chart_insights: list[dict[str, str]]  # For CSV export
    correlations: list[dict[str, Any]] = field(default_factory=list)
    statistical_tests: list[dict[str, Any]] = field(default_factory=list)
    feature_importance: list[dict[str, Any]] = field(default_factory=list)
    analysis_warnings: list[str] = field(default_factory=list)
    quality_flagged: int = 0
    quality_removed: int = 0
    quality_retained: int = 0


class DomainPlugin(ABC):
    """Base class for a domain plugin. Subclass and implement the abstract methods."""

    # Domain identifier (must be unique across plugins)
    domain_id: str = ""

    # Human-readable name
    domain_name: str = ""

    # Whether this plugin materializes the final canonical dataset directly
    owns_final_dataset: bool = False

    def get_kpi_labels(self) -> dict[str, str]:
        """Return optional display labels keyed by domain KPI identifier."""
        return {}

    def get_currency_hint(self) -> dict[str, str] | None:
        """Return optional currency hint dict (code, symbol) for this domain."""
        return None

    def preferred_analysis_table(self, available_tables: set[str]) -> str | None:
        """Return optional materialized analysis table name owned by this plugin."""
        return None

    def get_dax_measures(self, con: Any, analysis_table: str) -> list[dict[str, Any]]:
        """Return optional domain-specific DAX measure definitions."""
        return []

    # List of required tables. The pipeline will try to find tables matching these.
    required_tables: list[DomainTable] = field(default_factory=list)

    # List of KPIs this domain defines
    kpi_definitions: list[DomainKPI] = field(default_factory=list)

    @abstractmethod
    def analyze(
        self,
        con: Any,                    # DuckDB connection
        clean_tables: dict[str, str],  # logical_name -> physical_table
        profiles: dict[str, Any],     # Table profiles from pipeline
        run_dir: Path,                # Output directory
        quality: dict[str, Any] | None = None,
        outlier_summary: dict[str, Any] | None = None,
    ) -> DomainAnalysisOutput:
        """Run domain-specific analysis. Return structured output."""
        ...

    def get_table_mapping(
        self,
        clean_tables: dict[str, str],
        profiles: dict[str, Any],
    ) -> dict[str, str | None]:
        """Map logical table names to physical table names.

        Returns dict with keys = logical_name, values = physical_table_name or None if not found.
        """
        mapping: dict[str, str | None] = {}
        for dt in self.required_tables:
            found = None
            for name, physical in clean_tables.items():
                if dt.table_name_hints and not any(h in name.lower() for h in dt.table_name_hints):
                    continue
                columns = {norm(str(c.get("name", ""))) for c in profiles.get(name, {}).get("columns", [])}
                if dt.required_columns.issubset(columns):
                    found = physical
                    break
            mapping[dt.logical_name] = found
        return mapping

    def get_column(
        self,
        table: tuple[str, str, dict[str, str]] | None,
        *candidates: str,
    ) -> str | None:
        """Extract a column name from a found table tuple (name, physical, columns_dict)."""
        if not table:
            return None
        for cand in candidates:
            if norm(cand) in table[2]:
                return table[2][norm(cand)]
        return None

    def build_generic_kpis(
        self,
        business_analysis: dict[str, Any],
        olist_kpis: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge generic business KPIs with domain KPIs. Override if needed."""
        kpis = {}
        kpis.update(business_analysis.get("kpis", {}))
        kpis.update(olist_kpis)
        return kpis


# ----------------------------------------------------------------------
# Plugin registry
# ----------------------------------------------------------------------
_PLUGINS: dict[str, DomainPlugin] = {}


def register_plugin(plugin: DomainPlugin) -> None:
    """Register a domain plugin."""
    if not plugin.domain_id:
        raise ValueError("Plugin must have a domain_id")
    _PLUGINS[plugin.domain_id] = plugin


def get_plugin(domain_id: str) -> DomainPlugin | None:
    """Get a plugin by its domain_id."""
    return _PLUGINS.get(domain_id)


def list_plugins() -> list[DomainPlugin]:
    """List all registered plugins."""
    return list(_PLUGINS.values())


def detect_domain(
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
) -> DomainPlugin | None:
    """Auto-detect which domain plugin applies to the dataset.

    Returns the first plugin whose required tables are all found.
    """
    for plugin in _PLUGINS.values():
        mapping = plugin.get_table_mapping(clean_tables, profiles)
        if all(v is not None for v in mapping.values()):
            return plugin
    return None


# ----------------------------------------------------------------------
# Helper functions (copied from olist_analysis to avoid circular imports)
# ----------------------------------------------------------------------
def norm(value: str) -> str:
    """Normalize column name for matching."""
    import re
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def find_table(
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    required: set[str],
    terms: tuple[str, ...] = (),
) -> tuple[str, str, dict[str, str]] | None:
    """Find a table matching required columns and optional name hints."""
    required_norm = {norm(c) for c in required}
    found = []
    for name, physical in clean_tables.items():
        columns = {norm(str(c.get("name", ""))): str(c.get("name", ""))
                   for c in profiles.get(name, {}).get("columns", [])}
        if required_norm.issubset(columns) and (not terms or any(t in norm(name) for t in terms)):
            found.append((name, physical, columns))
    return sorted(found, key=lambda item: (len(item[0]), item[0]))[0] if found else None


def field(table: tuple[str, str, dict[str, str]] | None, *candidates: str) -> str | None:
    """Get a column name from a found table."""
    if not table:
        return None
    for name in candidates:
        if norm(name) in table[2]:
            return table[2][norm(name)]
    return None