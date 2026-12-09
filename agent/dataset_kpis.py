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

from agent.semantic_profile import profile_dataset
from src.cleaning import is_date_like_column
from src.analytics_guardrails import is_internal_column, verified_primary_metric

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
    semantic_profile: dict[str, Any] | None = None,
    metric_verification: dict[str, Any] | None = None,
    metric_definition: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Return up to ``max_cards`` cards ``{key, label, display, note}`` describing the dataset."""
    all_columns = [
        (str(c.get("name", "")), str(c.get("type", "")))
        for c in table_columns
        if str(c.get("name", "")) and not is_internal_column(str(c.get("name")))
    ]
    if not all_columns:
        return []

    if semantic_profile is None:
        sample_frame = con.execute(f"SELECT * FROM ({master_sql}) AS semantic_sample LIMIT 5000").fetchdf()
        semantic_profile = profile_dataset(sample_frame).to_dict()
    metric_selection = verified_primary_metric(semantic_profile, metric_verification, available_columns=[name for name, _ in all_columns])
    selected_names = [name for name, _ in all_columns[:MAX_PROFILED_COLUMNS]]
    if metric_selection.get("metric_name") and metric_selection["metric_name"] not in selected_names:
        selected_names.append(metric_selection["metric_name"])
    column_types = dict(all_columns)
    columns = [(name, column_types[name]) for name in selected_names]
    semantic_columns = {str(item.get("name")): item for item in semantic_profile.get("columns", []) if isinstance(item, dict)}
    primary_metric = metric_selection.get("metric_name")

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
        semantic_role = semantic_columns.get(name, {}).get("role")
        compact = snake.replace("_", "")
        if coverage(name) < MIN_COVERAGE:
            continue
        if semantic_role == "timestamp" or _is_temporal(dtype) or name == semantic_profile.get("primary_event_timestamp"):
            dates.append(name)
            continue
        if dtype.upper().startswith("VARCHAR") and is_date_like_column(name):
            continue  # text that merely looks like a date is not a category
        if semantic_role == "identifier" or _ID_LIKE.search(snake) or _AUTO_INDEX.match(snake) or compact.endswith(("id", "key")):
            continue
        if _is_numeric(dtype) or semantic_role == "metric":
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

    if metric_selection.get("reportable") and primary_metric in stats and coverage(primary_metric) >= MIN_COVERAGE:
        candidate = semantic_columns.get(primary_metric, {})
        metric_info = next((item for item in semantic_profile.get("metrics", []) if item.get("column") == primary_metric), {})
        aggregation = metric_info.get("aggregation", "sum")
        operation = "SUM" if aggregation == "sum" else "AVG"
        value = con.execute(
            f"SELECT {operation}(TRY_CAST({_qi(primary_metric)} AS DOUBLE)) FROM ({master_sql}) m "
            f"WHERE TRY_CAST({_qi(primary_metric)} AS DOUBLE) IS NOT NULL AND isfinite(TRY_CAST({_qi(primary_metric)} AS DOUBLE))"
        ).fetchone()[0]
        if value is not None:
            definition = metric_definition or (metric_verification or {}).get("definition") or {}
            exact = definition.get("exact_expression")
            unit = candidate.get("unit")
            label = _label(primary_metric)
            note = f"Verified primary metric; {operation}({primary_metric})"
            if unit:
                note += f"; unit {unit}"
            if exact:
                note += f"; derived formula {exact}"
            card_label = f"{operation.title()} {label}" if operation == "AVG" else f"Total {label}"
            # Skip if creating a "Total X" card (operation == "SUM"), as the caller already
            # created a metric_total card with the same label when semantic_profile.primary_metric
            # matches our primary_metric
            if semantic_profile.get("primary_metric") == primary_metric and operation == "SUM":
                pass  # Skip - metric_total already created by caller for this metric
            else:
                cards.append({"key": "verified_primary_metric", "label": card_label,
                              "display": _number(value, 2), "note": note})
    elif primary_metric and not metric_selection.get("reportable"):
        cards.append({"key": "metric_block", "label": "Primary metric blocked", "display": "Not reported",
                      "note": metric_selection.get("block_reason") or "The verified primary metric failed a hard verification check."})

    def category_card(name: str) -> dict[str, str] | None:
        col = _qi(name)
        known_category = f"LOWER(TRIM(CAST({col} AS VARCHAR))) NOT IN ('uncategorized', 'unknown')"
        top = con.execute(
            f"SELECT {col}, COUNT(*) AS n FROM ({master_sql}) m "
            f"WHERE {col} IS NOT NULL AND {known_category} GROUP BY {col} ORDER BY n DESC, {col} LIMIT 1"
        ).fetchone()
        if not top:
            return None
        distinct = int(con.execute(
            f"SELECT COUNT(DISTINCT {col}) FROM ({master_sql}) m "
            f"WHERE {col} IS NOT NULL AND {known_category}"
        ).fetchone()[0] or 0)
        if not distinct:
            return None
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
        first, last = con.execute(
            f"SELECT MIN(TRY_CAST({col} AS TIMESTAMP)), MAX(TRY_CAST({col} AS TIMESTAMP)) FROM ({master_sql}) m"
        ).fetchone()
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
