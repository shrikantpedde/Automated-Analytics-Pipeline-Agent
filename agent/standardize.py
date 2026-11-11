"""Deterministic, auditable standardization of inconsistent categorical text.

Real exports contain the same category spelled many ways: ``red squirel`` /
``red squirrell``, ``lynx?``, ``European bison(TM)``, ``PL`` for ``Poland``. Counting or
grouping on such a column silently splits one category into several.

This module only *plans* the corrections (a list of ``from -> to`` records with the
reason); the pipeline applies them and writes every change to
``value_standardization_log.csv``. It is intentionally conservative, because merging two
genuinely different values (``male`` / ``female``, ``Austria`` / ``Australia``) is worse
than leaving a typo in place:

* only low-cardinality, label-like text columns are touched (never names, e-mails, ids);
* a value is only ever rewritten to a value that is at least 3x more frequent;
* rare variants only (<= 5% of the column), unambiguous matches only;
* short words (< 5 characters) are never fuzzy-matched.
"""

from __future__ import annotations

import re
from typing import Any

# Symbols that are noise when they trail or sit inside a label. "+", "-", "/", "#" and "."
# are deliberately NOT here: "A+" and "A-" (or "v1.2") are different values.
_NOISE_CHARS = "\u2122\u00ae\u00a9?!*~^`\u00bf\u00a1\"'\u200b\u200c\u200d\ufeff\u00ad"
_NOISE_TABLE = {ord(char): None for char in _NOISE_CHARS}

# Column names that identify people/entities or are free text/identifiers: never rewritten.
_SKIP_TOKENS = (
    "name", "email", "phone", "address", "url", "uuid", "guid", "passport", "password",
    "token", "ssn", "birth", "dob", "zip", "postal", "postcode", "code", "comment",
    "description", "note",
)
_ID_COLUMN = re.compile(r"(^|_)(id|key)$")

# Smallest table / widest vocabulary for which "this column is a category" is credible.
MIN_ROWS = 30
MAX_DISTINCT = 200
MAX_DISTINCT_SHARE = 0.25
MIN_CANONICAL_COUNT = 5
DOMINANCE = 3          # canonical value must be at least this many times more frequent
MAX_VARIANT_SHARE = 0.05
MIN_FUZZY_LENGTH = 5
CATEGORICAL_COVERAGE = 0.85

# ISO 3166 codes -> country name. Applied only to columns named like "country" and only
# when the resulting country is itself an established value of that column.
_ISO_COUNTRIES = {
    "AT": "Austria", "AU": "Australia", "BE": "Belgium", "BG": "Bulgaria", "BR": "Brazil",
    "CA": "Canada", "CH": "Switzerland", "CN": "China", "CZ": "Czech Republic",
    "DE": "Germany", "DK": "Denmark", "EE": "Estonia", "ES": "Spain", "FI": "Finland",
    "FR": "France", "GB": "United Kingdom", "GR": "Greece", "HR": "Croatia",
    "HU": "Hungary", "IE": "Ireland", "IN": "India", "IT": "Italy", "JP": "Japan",
    "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "MX": "Mexico",
    "NL": "Netherlands", "NO": "Norway", "NZ": "New Zealand", "PL": "Poland",
    "PT": "Portugal", "RO": "Romania", "RS": "Serbia", "RU": "Russia", "SE": "Sweden",
    "SI": "Slovenia", "SK": "Slovakia", "UA": "Ukraine", "UK": "United Kingdom",
    "US": "United States", "ZA": "South Africa",
}
_ISO3_COUNTRIES = {
    "AUT": "Austria", "AUS": "Australia", "BEL": "Belgium", "CAN": "Canada",
    "CHE": "Switzerland", "CZE": "Czech Republic", "DEU": "Germany", "DNK": "Denmark",
    "ESP": "Spain", "FIN": "Finland", "FRA": "France", "GBR": "United Kingdom",
    "HUN": "Hungary", "IRL": "Ireland", "ITA": "Italy", "NLD": "Netherlands",
    "NOR": "Norway", "POL": "Poland", "PRT": "Portugal", "ROU": "Romania",
    "SVK": "Slovakia", "SWE": "Sweden", "UKR": "Ukraine", "USA": "United States",
}


def normalize_label(value: str) -> str:
    """Case-fold, drop noise symbols and collapse whitespace; the grouping key for a label."""
    text = value.translate(_NOISE_TABLE).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip().casefold()


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def column_is_eligible(column: str) -> bool:
    snake = _snake(column)
    compact = snake.replace("_", "")
    if _ID_COLUMN.search(snake):
        return False
    return not any(token in compact for token in _SKIP_TOKENS)


def _is_country_column(column: str) -> bool:
    compact = _snake(column).replace("_", "")
    return "country" in compact or "nation" in compact


def edit_distance(left: str, right: str, limit: int) -> int:
    """Optimal-string-alignment distance (adjacent swaps count 1); ``limit + 1`` if exceeded."""
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous2: list[int] | None = None
    previous = list(range(len(right) + 1))
    for i, lchar in enumerate(left, start=1):
        current = [i] + [0] * len(right)
        for j, rchar in enumerate(right, start=1):
            cost = 0 if lchar == rchar else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if (
                previous2 is not None and i > 1 and j > 1
                and lchar == right[j - 2] and left[i - 2] == rchar
            ):
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return previous[-1]


def plan_value_standardization(counts: dict[str, int], *, column: str) -> list[dict[str, Any]]:
    """Return ``[{"from", "to", "rows", "rule"}]`` rewrites for one text column.

    ``counts`` maps each distinct non-null value to its number of rows.
    """
    counts = {str(value): int(count) for value, count in counts.items() if str(value).strip()}
    total = sum(counts.values())
    if (
        total < MIN_ROWS or len(counts) < 2 or len(counts) > MAX_DISTINCT
        or len(counts) > MAX_DISTINCT_SHARE * total or not column_is_eligible(column)
    ):
        return []

    # Rule 1: same label up to case / spacing / noise symbols -> one group.
    groups: dict[str, dict[str, Any]] = {}
    for raw, count in counts.items():
        key = normalize_label(raw)
        if not key:
            continue
        group = groups.setdefault(key, {"members": {}, "count": 0})
        group["members"][raw] = count
        group["count"] += count
    for group in groups.values():
        group["canonical"] = max(group["members"].items(), key=lambda item: (item[1], item[0]))[0]

    # Only treat the column as a category if a handful of values carry almost all the rows.
    established = max(MIN_CANONICAL_COUNT, int(0.005 * total))
    covered = sum(g["count"] for g in groups.values() if g["count"] >= established)
    if covered < CATEGORICAL_COVERAGE * total:
        return []

    plan: dict[str, tuple[str, str]] = {}  # raw value -> (target raw value, rule)
    for key, group in groups.items():
        for raw in group["members"]:
            if raw != group["canonical"]:
                plan[raw] = (group["canonical"], "case, spacing or stray symbol")

    # Rules 2-4: rare group -> a clearly dominant group.
    country_like = _is_country_column(column)
    for key, group in sorted(groups.items(), key=lambda item: item[1]["count"]):
        if group["count"] > MAX_VARIANT_SHARE * total:
            continue
        candidates = {
            k: g for k, g in groups.items()
            if k != key and g["count"] >= MIN_CANONICAL_COUNT and g["count"] >= DOMINANCE * group["count"]
        }
        if not candidates:
            continue
        target_key, rule = _match_group(key, candidates, country_like)
        if target_key is not None:
            target = candidates[target_key]["canonical"]
            for raw in group["members"]:
                plan[raw] = (target, rule)

    # Resolve chains (a -> b -> c) so every value points at its final label.
    def final(raw: str, seen: tuple[str, ...] = ()) -> str:
        target = plan.get(raw, (raw, ""))[0]
        if target == raw or target in seen:
            return target
        return final(target, seen + (raw,))

    records = []
    for raw, (_, rule) in plan.items():
        target = final(raw)
        if target != raw:
            records.append({"from": raw, "to": target, "rows": counts[raw], "rule": rule})
    return sorted(records, key=lambda item: (-item["rows"], item["from"]))


def _match_group(key: str, candidates: dict[str, dict[str, Any]], country_like: bool) -> tuple[str | None, str]:
    if country_like:
        iso = key.upper()
        name = _ISO_COUNTRIES.get(iso) if len(key) == 2 else _ISO3_COUNTRIES.get(iso) if len(key) == 3 else None
        if name and normalize_label(name) in candidates:
            return normalize_label(name), "country code"

    if len(key) >= 4:
        prefixed = [k for k in candidates if k.startswith(key + " ")]
        if len(prefixed) == 1:
            return prefixed[0], "abbreviated value"

    if len(key) >= MIN_FUZZY_LENGTH and not re.search(r"\d", key):
        best_distance, best = None, []
        for other in candidates:
            if re.search(r"\d", other) or len(other) < MIN_FUZZY_LENGTH:
                continue
            limit = 1 if min(len(key), len(other)) <= 7 else 2
            distance = edit_distance(key, other, limit)
            if distance > limit:
                continue
            if best_distance is None or distance < best_distance:
                best_distance, best = distance, [other]
            elif distance == best_distance:
                best.append(other)
        if len(best) == 1:  # ambiguous matches are left alone
            return best[0], "likely typo"
    return None, ""
