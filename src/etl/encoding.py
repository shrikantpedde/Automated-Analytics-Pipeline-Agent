"""Dynamic encoding detection for arbitrary CSV files.

Detects the text encoding of a file by probing candidate encodings and
measuring decoding success. Falls back gracefully when a file mixes
encodings (e.g. a UTF-8 file with a stray Latin-1 byte).
"""
from __future__ import annotations

import codecs
from pathlib import Path
from typing import Any

# Candidate encodings probed in priority order.  Each is tried against the
# whole file; the first that decodes without error (and without excessive
# replacement characters) wins.
_CANDIDATE_ENCODINGS: tuple[str, ...] = (
    "utf-8-sig",  # UTF-8 with BOM (most common for modern exports)
    "utf-8",
    "cp1252",     # Windows-1252 (very common in Excel exports)
    "latin-1",    # ISO-8859-1 (never fails, used as a safety net)
    "iso-8859-1",
    "cp437",      # IBM PC (legacy)
    "mac-roman",
    "shift_jis",
    "euc-kr",
    "gbk",
    "big5",
)


def _read_bytes(path: Path, sample_size: int = 65536) -> bytes:
    """Read up to ``sample_size`` bytes from a file for probing."""
    with open(path, "rb") as handle:
        return handle.read(sample_size)


def _decode_score(data: bytes, encoding: str) -> tuple[bool, int, str]:
    """Try to decode ``data`` with ``encoding``.

    Returns ``(ok, replacement_count, decoded_text)``.  ``ok`` is True when
    decoding succeeded and produced no replacement characters.
    """
    try:
        decoded = data.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        return False, -1, ""
    replacement_count = decoded.count("�")
    return replacement_count == 0, replacement_count, decoded


def detect_encoding(file_path: str | Path, sample_size: int = 65536) -> dict[str, Any]:
    """Detect the text encoding of a file.

    Probes a list of candidate encodings in priority order and returns the
    best one.  When multiple encodings decode cleanly, the first one wins.

    Args:
        file_path: Path to the file to probe.
        sample_size: Number of bytes to read for the probe (default 64 KiB).

    Returns:
        Dict with keys:
          - encoding: detected encoding name
          - confidence: 0.0-1.0 confidence score
          - has_bom: whether a UTF-8 BOM was detected
          - candidates: list of {encoding, ok, replacements} for each probe
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    data = _read_bytes(path, sample_size)
    has_bom = data.startswith(codecs.BOM_UTF8)

    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for encoding in _CANDIDATE_ENCODINGS:
        ok, replacements, _ = _decode_score(data, encoding)
        entry = {"encoding": encoding, "ok": ok, "replacements": replacements}
        candidates.append(entry)

        if ok and best is None:
            best = entry

    # Fallback: if nothing decoded cleanly, use latin-1 (it never fails).
    if best is None:
        best = {"encoding": "latin-1", "ok": True, "replacements": 0}

    confidence = 1.0 if best["replacements"] == 0 else 0.8

    return {
        "encoding": best["encoding"],
        "confidence": confidence,
        "has_bom": has_bom,
        "candidates": candidates,
    }


def read_with_detected_encoding(file_path: str | Path, sample_size: int = 65536) -> tuple[str, str]:
    """Detect encoding and return ``(encoding, decoded_text)`` for a file.

    The decoded text is the full file content (not just the sample) so it
    can be handed to ``csv``/``pandas`` readers that accept a string.
    """
    path = Path(file_path)
    info = detect_encoding(path, sample_size=sample_size)
    encoding = info["encoding"]

    with open(path, "rb") as handle:
        raw = handle.read()

    # Strip a UTF-8 BOM if present so downstream readers don't see it.
    if raw.startswith(codecs.BOM_UTF8):
        raw = raw[len(codecs.BOM_UTF8):]

    text = raw.decode(encoding, errors="replace")
    return encoding, text


def is_readable_text(file_path: str | Path) -> bool:
    """Return True if the file appears to be text (not binary).

    Heuristic: the first chunk decodes as UTF-8/Latin-1 with a low ratio
    of non-text bytes.
    """
    path = Path(file_path)
    with open(path, "rb") as handle:
        head = handle.read(4096)
    if not head:
        return False
    # Count bytes that are not printable ASCII or common whitespace.
    non_text = sum(1 for b in head if b < 0x09 or (0x0E <= b <= 0x1F) or b == 0x7F)
    return non_text / len(head) < 0.30