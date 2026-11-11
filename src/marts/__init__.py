"""Data mart modules for analytical outputs."""
from __future__ import annotations

from .category_revenue import CategoryRevenueMart
from .profitability import ProfitabilityMart
from .rfm_analysis import RFMMart

__all__ = ["CategoryRevenueMart", "ProfitabilityMart", "RFMMart"]