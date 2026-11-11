"""KPI cards derived from the columns a dataset actually has.

The dashboard used to show fixed "Total revenue" / "Average order" cards, which read
"Not available" for anything that is not sales data (animal observations, HR records, sensor
logs...). This module profiles the final analysis table and proposes cards that fit it:

* a *category* card per label-like column  -> "Animal type: 5 categories (top: red squirrel 50.5%)"
* a *measure* card per numeric column      -> "Avg Weight kg: 123.4 (median, range in the note)"
* a *time span* card for the first date column
* a *completeness* card (share of non-empty cells)

It only reads aggregates from DuckDB; nothing is loaded into Python memory.
"""

from __future__ import annotations

import re
from typing import Any

from src.cleaning import is_date_like_column

_NUMERIC_PREFIXES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UBIGINT", "UINTEGER",
                     "USMALLINT", "UTINYINT", "FLOAT", "DOUBLE", "REAL", "DECIMAL")
_ID_LIKE = re.compile(r"(^|_)(id|key|uuid|guid|index|idx|sku|zip|postal|postcode|phone|code)$")
_AUTO_INDEX = re.compile(r"^(unnamed|column|col|index|idx)_?\d*$")
_COORDINATE = re.compile(r"(^|_)(lat|latitude|lon|lng|long|longitude)(_|$)")
_CALENDAR_PART = re.compile(r"(^|_)(year|month|day|week|quarter|hour|minute)$")
_SKIP_CATEGORY = ("name", "email", "phone", "address", "url", "uuid", "guid", "comment",
                  "description", "note", "token", "password")

MAX_CATEGORY_VALUES = 30     # more distinct values than this is not a "category"
MIN_COVERAGE = 0.5           # column must be filled in at least half the rows
MIN_NUMERIC_DISTINCT = 8     # fewer distinct numbers look like codes/flags, not measures
MAX_PROFILED_COLUMNS = 60


def _qi(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).casefold()).strip("_")


def _is_numeric(dtype: str) -> bool:
    return str(dtype).upper().startswith(_NUMERIC_PREFIXES)


def _is_temporal(dtype: str) -> bool:
    return str(dtype).upper().startswith(("DATE", "TIMESTAMP"))


def _label(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).replace("_", " ")).strip()


def _number(value: Any, decimals: int | None = None) -> str:
    number = float(value)
    if decimals is None:
        decimals = 0 if number.is_integer() else 2
    if abs(number) >= 1000:
        decimals = min(decimals, 1) if not number.is_integer() else 0
    return f"{number:,.{decimals}f}"


def build_dataset_kpi_cards(
    con: Any,
    master_sql: str,
    table_columns: list[dict[str, Any]],
    *,
    max_cards: int = 6,
) -> list[dict[str, str]]:
    """Return up to ``max_cards`` cards ``{key, label, display, note}`` describing the dataset."""
    columns = [
        (str(c.get("name", "")), str(c.get("type", "")))
        for c in table_columns
        if str(c.get("name", "")) and str(c.get("name")) != "__agent_source_row__"
    ][:MAX_PROFILED_COLUMNS]
    if not columns:
        return []

    select = ["COUNT(*)"]
    for name, dtype in columns:
        select.append(f"COUNT({_qi(name)})")
        select.append(f"approx_count_distinct({_qi(name)})")
    row = con.execute(f"SELECT {', '.join(select)} FROM ({master_sql}) m").fetchone()
    total = int(row[0] or 0)
    if not total:
        return []
    stats = {
        name: {"type": dtype, "filled": int(row[1 + 2 * i] or 0), "distinct": int(row[2 + 2 * i] or 0)}
        for i, (name, dtype) in enumerate(columns)
    }

    def coverage(name: str) -> float:
        return stats[name]["filled"] / total

    categories: list[str] = []
    measures: list[str] = []
    dates: list[str] = []
    for name, dtype in columns:
        snake, info = _snake(name), stats[name]
        compact = snake.replace("_", "")
        if coverage(name) < MIN_COVERAGE:
            continue
        if _is_temporal(dtype):
            dates.append(name)
            continue
        if dtype.upper().startswith("VARCHAR") and is_date_like_column(name):
            continue  # text that merely looks like a date is not a category
        if _ID_LIKE.search(snake) or _AUTO_INDEX.match(snake) or compact.endswith(("id", "key")):
            continue
        if _is_numeric(dtype):
            if _COORDINATE.search(snake) or _CALENDAR_PART.search(snake) or info["distinct"] < MIN_NUMERIC_DISTINCT:
                continue
            measures.append(name)
        elif dtype.upper().startswith(("VARCHAR", "BOOLEAN", "ENUM")):
            if any(token in compact for token in _SKIP_CATEGORY):
                continue
            if 2 <= info["distinct"] <= MAX_CATEGORY_VALUES:
                categories.append(name)

    # Binary columns (yes/no, male/female) make weaker headline cards than richer categories.
    categories.sort(key=lambda n: (stats[n]["distinct"] < 3,))

    cards: list[dict[str, str]] = []

    def category_card(name: str) -> dict[str, str] | None:
        col = _qi(name)
        top = con.execute(
            f"SELECT {col}, COUNT(*) AS n FROM ({master_sql}) m "
            f"WHERE {col} IS NOT NULL GROUP BY {col} ORDER BY n DESC, {col} LIMIT 1"
        ).fetchone()
        if not top:
            return None
        distinct = int(con.execute(f"SELECT COUNT(DISTINCT {col}) FROM ({master_sql}) m").fetchone()[0] or 0)
        share = int(top[1]) / max(stats[name]["filled"], 1)
        return {
            "key": f"category_{_snake(name)}", "label": _label(name),
            "display": f"{distinct:,} categories" if distinct != 1 else "1 category",
            "note": f"Most common: {top[0]} ({share:.1%} of rows)",
        }

    def measure_card(name: str) -> dict[str, str] | None:
        col = f"TRY_CAST({_qi(name)} AS DOUBLE)"
        avg, median, low, high = con.execute(
            f"SELECT AVG({col}), MEDIAN({col}), MIN({col}), MAX({col}) FROM ({master_sql}) m "
            f"WHERE {col} IS NOT NULL AND isfinite({col})"
        ).fetchone()
        if avg is None:
            return None
        return {
            "key": f"average_{_snake(name)}", "label": f"Avg {_label(name)}",
            "display": _number(avg, 2),
            "note": f"Median {_number(median, 2)} | range {_number(low, 2)} to {_number(high, 2)}",
        }

    def date_card(name: str) -> dict[str, str] | None:
        col = _qi(name)
        first, last = con.execute(f"SELECT MIN({col}), MAX({col}) FROM ({master_sql}) m").fetchone()
        if first is None or last is None:
            return None
        days = (last - first).days + 1 if hasattr(last - first, "days") else 0
        return {
            "key": f"timespan_{_snake(name)}", "label": f"{_label(name)} span",
            "display": f"{days:,} days", "note": f"{str(first)[:10]} to {str(last)[:10]}",
        }

    # Interleave so a small grid still shows a mix: category, measure, time, measure, category.
    plan: list[tuple[str, str]] = []
    if categories:
        plan.append(("category", categories[0]))
    if measures:
        plan.append(("measure", measures[0]))
    if dates:
        plan.append(("date", dates[0]))
    if len(measures) > 1:
        plan.append(("measure", measures[1]))
    if len(categories) > 1:
        plan.append(("category", categories[1]))
    builders = {"category": category_card, "measure": measure_card, "date": date_card}
    for kind, name in plan:
        card = builders[kind](name)
        if card:
            cards.append(card)

    if len(cards) < max_cards:
        cells = total * len(columns)
        filled = sum(item["filled"] for item in stats.values())
        cards.append({
            "key": "completeness", "label": "Data completeness",
            "display": f"{filled / cells:.1%}" if cells else "-",
            "note": f"Non-empty cells across {len(columns)} columns",
        })
    return cards[:max_cards]
