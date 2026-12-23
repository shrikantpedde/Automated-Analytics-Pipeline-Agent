from __future__ import annotations

import math
import re
from numbers import Real
from typing import Any


_CURRENCY_MARKER = r"(?:R\$|[$€£¥₹₩₽₺₫₴₦₱₪₡₲₵₸₭₮])"
_AMOUNT = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CURRENCY_AMOUNT = re.compile(
    rf"(?:{_CURRENCY_MARKER}\s*(?P<prefix_amount>{_AMOUNT})|"
    rf"(?P<suffix_amount>{_AMOUNT})\s*{_CURRENCY_MARKER})"
)
_CURRENCY_MARKER_ONLY = re.compile(_CURRENCY_MARKER)


def source_currency_text(value: Any) -> str:
    """Remove currency glyphs and normalize marked monetary values to source units."""
    text = str(value)

    def format_amount(match: re.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return f"{float(amount.replace(',', '')):,.2f}"

    text = _CURRENCY_AMOUNT.sub(format_amount, text)
    return _CURRENCY_MARKER_ONLY.sub("", text)


def presentation_kpi_display(kpi: dict[str, Any]) -> str:
    """Format monetary KPI values consistently with the Excel dashboard."""
    value = kpi.get("value")
    unit = str(kpi.get("unit") or "").casefold()
    is_monetary = unit in {"amount", "currency", "monetary_unspecified"} or unit.startswith("currency:")
    if is_monetary and isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
        return f"{value:,.2f}"
    return source_currency_text(kpi.get("display", ""))
