"""Domain plugin protocol definition - separate module to avoid circular imports."""
from __future__ import annotations

from typing import Protocol, Any
from pathlib import Path


class DomainPlugin(Protocol):
    """Protocol for domain-specific analysis plugins.

    A domain plugin encapsulates all dataset-specific logic:
    - Detection: how to recognize this domain from schema/column names
    - Analysis: domain-specific KPIs, charts, statistical tests
    - Insights: domain-specific narrative templates
    - Exports: domain-specific SQL, CSV, JSON outputs
    """

    # Unique domain identifier (lowercase, no spaces)
    domain_id: str

    # Human-readable domain name
    domain_name: str

    # Column name patterns that suggest this domain (case-insensitive substrings)
    detection_patterns: dict[str, list[str]]
    """
    Maps required table roles to lists of column name patterns.
    Example: {"orders": ["order_id", "order_date"], "items": ["order_id", "price"]}
    All patterns in at least one required role must match for detection.
    """

    def detect(self, clean_tables: dict[str, str], profiles: dict[str, Any]) -> bool:
        """Return True if this domain is detected in the dataset."""
        ...

    def analyze(
        self,
        con: Any,
        clean_tables: dict[str, str],
        profiles: dict[str, Any],
        run_dir: Path,
        quality: dict[str, Any] | None = None,
        outlier_summary: dict[str, Any] | None = None,
        semantic_profiles: dict[str, Any] | None = None,
        metric_verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run domain-specific analysis.

        Returns dict with keys:
        - detected: bool
        - kpis: dict[str, Any]  (prefixed with domain_id, e.g. "olist_gross_merchandise_value")
        - insights: list[str]
        - warnings: list[str]
        - charts: list[str] (file paths)
        - chart_insights: list[dict]
        - tables: dict (optional, for domain-specific intermediate tables)
        - correlations: list[dict]
        - statistical_tests: list[dict]
        - feature_importance: list[dict]
        - analysis_warnings: list[str]
        - domain_quality_flagged: int
        - domain_quality_removed: int
        - domain_quality_retained: int
        - metric_audit: shared semantic/verification evidence for reported domain metrics
        - eligibility: source, eligible, and quarantined row counts
        """
        ...

    def get_executive_kpis(self, kpis: dict[str, Any], currency_sym: str = "") -> list[str]:
        """Return executive KPI callout lines for reports (EXEC_KPI format)."""
        ...

    def get_executive_takeaways(self, kpis: dict[str, Any], currency_sym: str = "") -> list[str]:
        """Return executive summary takeaway lines."""
        ...

    def get_methodology_notes(self) -> list[str]:
        """Return domain-specific methodology/limitations lines for reports."""
        ...

    def get_chart_insights(self, chart_files: list[str], frames: dict[str, Any]) -> list[dict[str, Any]]:
        """Return chart insight dicts for each generated chart."""
        ...

    def get_kpi_labels(self) -> dict[str, str]:
        """Return optional display labels keyed by domain KPI identifier."""
        ...

    def get_currency_hint(self) -> dict[str, str] | None:
        """Return optional currency hint dict (code, symbol) when known for this domain."""
        ...

    def preferred_analysis_table(self, available_tables: set[str]) -> str | None:
        """Return preferred materialized analysis table name if this domain owns final outputs."""
        ...

    def get_dax_measures(self, con: Any, analysis_table: str) -> list[dict[str, Any]]:
        """Return optional domain-specific DAX measure definitions."""
        ...
