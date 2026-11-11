"""Executive reporting package for DataPilot AI."""
from .executive_report import (
    ExecutiveReportGenerator,
    build_executive_report
)

__all__ = ["ExecutiveReportGenerator", "build_executive_report", "generate_executive_report"]

# Alias for backwards compatibility
generate_executive_report = build_executive_report