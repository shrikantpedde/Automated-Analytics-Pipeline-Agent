"""Narrow suppression for harmless unsupported Excel extensions from openpyxl."""
from __future__ import annotations

from contextlib import contextmanager
import warnings
from collections.abc import Iterator


# These two extension-preservation warnings are harmless and can otherwise be
# emitted by any workbook reader, including readers outside the upload path.
warnings.filterwarnings(
    "ignore",
    message=r".*extension is not supported and will be removed.*",
    category=UserWarning,
    module=r"openpyxl.*",
)


@contextmanager
def suppress_openpyxl_extension_warnings() -> Iterator[None]:
    """Hide only openpyxl's two benign extension-preservation warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"^Unknown extension is not supported",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"^Conditional Formatting extension is not supported",
            category=UserWarning,
        )
        yield
