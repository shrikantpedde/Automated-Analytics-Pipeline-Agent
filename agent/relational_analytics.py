from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from .config import duckdb_connection_config, open_duckdb_connection


_NUMERIC_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT", "DOUBLE", "DECIMAL", "REAL")
_PRIMARY_MEASURE_TERMS = ("revenue", "gmv", "sales", "amount", "payment", "price", "total")
_MEASURE_TERMS = (*_PRIMARY_MEASURE_TERMS, "freight", "quantity", "qty", "profit", "cost", "review", "score", "delivery", "delay", "discount", "margin")
_DIMENSION_TERMS = ("category", "segment", "region", "state", "province", "country", "market", "territory", "department", "product_type")
_SENSITIVE_DIMENSION_TERMS = ("email", "phone", "address", "first_name", "last_name", "customer_name", "full_name", "comment", "review_text", "password", "token", "ssn", "passport", "birth", "latitude", "longitude", "geolocation")
_TARGET_FLAG_TERMS = ("churn", "attrition", "target", "default", "survived", "outcome", "status", "flag", "label")
_MAX_CATEGORICAL_CARDINALITY = 50
_CURRENCY_LOCALES = {"BRL": "pt-BR", "USD": "en-US", "EUR": "de-DE", "GBP": "en-GB", "CAD": "en-CA", "AUD": "en-AU", "JPY": "ja-JP", "INR": "en-IN", "MXN": "es-MX"}


def _qi(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _ql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _safe(value.item())
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _field(columns: list[dict[str, str]], candidates: tuple[str, ...]) -> str | None:
    normalized = {re.sub(r"[^a-z0-9]", "", item["name"].casefold()): item["name"] for item in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


_COST_MEASURE_TERMS = ("cost", "cogs", "expense", "freight", "shipping", "tax", "vat", "fee", "discount")


def _is_diagnostic_or_cost(name: str) -> bool:
    norm = re.sub(r"[^a-z0-9]", "", name.casefold())
    if norm == "entityvaluetier" or re.search(r"_(?:raw_audit|analysis|missing_flag|outlier_flag)(?:_\d+)?$", name, re.I):
        return True
    tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
    return bool(tokens & set(_COST_MEASURE_TERMS)) and not bool(tokens & {"revenue", "gmv", "sales", "income", "profit", "mrr", "arr"})


def _is_identifier(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    return bool(re.search(r"(^|_)(id|key|code|zip|postal|phone|index|rank|number)(_|$)", normalized))


def _is_numeric_type(dtype: str) -> bool:
    base_type = dtype.upper().split("(", maxsplit=1)[0].split(" ", maxsplit=1)[0]
    return base_type in _NUMERIC_TYPES


def _normalized_words(value: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _question_mentions_column(question: str, column_name: str) -> bool:
    name = _normalized_words(column_name)
    if not name:
        return False
    question_words = set(_normalized_words(question).split())
    name_words = name.split()
    if len(name_words) > 1:
        return all(word in question_words for word in name_words)
    return bool(re.search(rf"\b{re.escape(name)}\b", _normalized_words(question)))


def _parquet_files(path: Path) -> list[Path]:
    path = Path(path).absolute()
    if path.is_symlink():
        return []
    root = path.resolve()
    candidates = sorted(path.rglob("*.parquet")) if path.is_dir() else ([path] if path.is_file() else [])
    files = []
    for item in candidates:
        if item.is_symlink() or not item.is_file():
            continue
        resolved = item.resolve()
        if resolved == root or root in resolved.parents:
            files.append(resolved)
    return files


def infer_currency_metadata(parquet_path: Path, domain_id: str | None = None) -> dict[str, Any] | None:
    """Infer a single currency only from an explicit domain, field name, or currency-code field."""
    from .domains.legacy_olist_adapter import legacy_domain_currency

    domain_currency = legacy_domain_currency(domain_id)
    if domain_currency:
        code = domain_currency["code"]
        return {"code": code, "locale": _CURRENCY_LOCALES.get(code, code), "source": domain_currency["source"]}

    files = _parquet_files(parquet_path)
    if not files:
        return None
    reader_sql = "read_parquet([" + ", ".join(_ql(path.as_posix()) for path in files) + "], hive_partitioning = true, union_by_name = true)"
    spill_base = (parquet_path.parent if parquet_path.is_file() else parquet_path) / ".duckdb_tmp"
    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as connection:
        connection.execute(f"CREATE VIEW _currency_source AS SELECT * FROM {reader_sql}")
        columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in connection.execute("DESCRIBE SELECT * FROM _currency_source").fetchall()]
        currency_field = next((column["name"] for column in columns if re.sub(r"[^a-z0-9]", "", column["name"].casefold()) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr"}), None)
        if currency_field:
            values = connection.execute(
                f"SELECT DISTINCT upper(trim(CAST({_qi(currency_field)} AS VARCHAR))) FROM _currency_source "
                f"WHERE {_qi(currency_field)} IS NOT NULL AND trim(CAST({_qi(currency_field)} AS VARCHAR)) <> '' LIMIT 20"
            ).fetchall()
            codes = sorted({str(row[0]).strip() for row in values if row and row[0]})
            if len(codes) > 1:
                return {
                    "code": "MIXED",
                    "locale": "",
                    "symbol": "",
                    "mixed": True,
                    "currencies": codes,
                    "source": f"multiple currency codes in {currency_field} ({', '.join(codes)})",
                    "confidence": "high",
                }
            if len(codes) == 1:
                code = codes[0]
                if code in _CURRENCY_LOCALES:
                    return {"code": code, "locale": _CURRENCY_LOCALES[code], "source": f"{currency_field} values"}
        from .currency import currency_from_column_names  # whole-token match: 'fraud' or 'audience' must not read as AUD
        named = currency_from_column_names([column["name"] for column in columns])
        if named and named in _CURRENCY_LOCALES:
            return {"code": named, "locale": _CURRENCY_LOCALES[named], "source": "currency field name", "confidence": "high"}
        return None


def build_question_evidence(parquet_path: Path, question: str) -> dict[str, Any]:
    """Run bounded aggregate-only DuckDB queries for a natural-language question."""
    files = _parquet_files(parquet_path)
    if not files:
        raise FileNotFoundError(f"No generated Parquet data is available at {parquet_path}.")
    reader_sql = "read_parquet([" + ", ".join(_ql(path.as_posix()) for path in files) + "], hive_partitioning = true, union_by_name = true)"
    run_dir = parquet_path.parent if parquet_path.is_file() else parquet_path
    registry_path = run_dir / "metrics_registry.json"
    registry: dict[str, Any] = {}
    if registry_path.is_file():
        try:
            loaded_reg = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(loaded_reg, dict):
                registry = loaded_reg
        except (OSError, ValueError, TypeError):
            registry = {}
    wants_unfiltered = bool(re.search(
        r"\b(?:raw|unfiltered|all\s+statuses|including\s+cancel(?:ed|led)|before\s+exclusions|quarantin(?:e|ed)?)\b",
        str(question or ""),
        re.I,
    ))
    evidence: list[dict[str, Any]] = []
    with open_duckdb_connection(temp_directory=run_dir / ".duckdb_tmp", preserve_insertion_order=False) as connection:
        connection.execute(f"CREATE VIEW _qa_fact_raw AS SELECT * FROM {reader_sql}")
        raw_schema_rows = connection.execute("DESCRIBE SELECT * FROM _qa_fact_raw").fetchall()
        raw_col_map = {str(row[0]).casefold(): str(row[0]) for row in raw_schema_rows}
        canonical_orders = registry.get("canonical_orders") if isinstance(registry.get("canonical_orders"), dict) else {}
        elig_col_key = str(canonical_orders.get("eligibility_column") or "").strip().casefold()
        excluded_statuses = [
            str(s).strip().casefold()
            for s in (canonical_orders.get("excluded_statuses") or [])
            if str(s).strip()
        ]
        population_scope = "raw_all_rows"
        applied_excluded: list[str] = []
        if not wants_unfiltered and elig_col_key and elig_col_key in raw_col_map and excluded_statuses:
            elig_col_sql = _qi(raw_col_map[elig_col_key])
            excl_sql = ", ".join(_ql(status) for status in excluded_statuses)
            connection.execute(
                f"CREATE VIEW _qa_fact AS SELECT * FROM _qa_fact_raw "
                f"WHERE COALESCE(NULLIF(LOWER(TRIM(CAST({elig_col_sql} AS VARCHAR))), ''), 'unknown') NOT IN ({excl_sql})"
            )
            population_scope = "eligible"
            applied_excluded = excluded_statuses
        else:
            connection.execute("CREATE VIEW _qa_fact AS SELECT * FROM _qa_fact_raw")
        schema_rows = raw_schema_rows
        columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in schema_rows]
        available_columns = {column["name"] for column in columns}
        row_count = int(connection.execute("SELECT COUNT(*) FROM _qa_fact").fetchone()[0])
        categorical_candidates = [
            column for column in columns
            if (
                column["type"].startswith(("VARCHAR", "ENUM", "CHAR", "TEXT", "BOOL"))
                or _is_numeric_type(column["type"])
            )
            and not _is_identifier(column["name"])
            and not any(term in column["name"].casefold() for term in _SENSITIVE_DIMENSION_TERMS)
        ]
        distinct_counts: dict[str, int] = {}
        for offset in range(0, len(categorical_candidates), 256):
            batch = categorical_candidates[offset:offset + 256]
            expressions = [
                f"COUNT(DISTINCT {_qi(column['name'])})::BIGINT AS {_qi(f'distinct_{index}')}"
                for index, column in enumerate(batch)
            ]
            if expressions:
                counts = connection.execute("SELECT " + ", ".join(expressions) + " FROM _qa_fact").fetchone()
                distinct_counts.update({
                    column["name"]: int(counts[index] or 0)
                    for index, column in enumerate(batch)
                })
        categorical_columns = [
            column for column in categorical_candidates
            if 1 < distinct_counts.get(column["name"], _MAX_CATEGORICAL_CARDINALITY + 1) <= _MAX_CATEGORICAL_CARDINALITY
        ]
        size_facts: dict[str, Any] = {
            "row_count": row_count,
            "column_count": len(columns),
            "parquet_file_count": len(files),
            "population_scope": population_scope,
            **({"excluded_statuses": applied_excluded} if applied_excluded else {}),
        }
        order_field = _field(columns, ("orderid", "orderkey", "orderidentifier"))
        if order_field:
            distinct_orders = connection.execute(
                f"SELECT COUNT(DISTINCT CAST({_qi(order_field)} AS VARCHAR))::BIGINT FROM _qa_fact "
                f"WHERE {_qi(order_field)} IS NOT NULL"
            ).fetchone()
            size_facts["distinct_orders"] = int(distinct_orders[0] or 0)
            size_facts["order_key"] = order_field
        customer_field = _field(columns, ("customeruniqueid", "customerid", "customerkey"))
        if customer_field:
            distinct_customers = connection.execute(
                f"SELECT COUNT(DISTINCT CAST({_qi(customer_field)} AS VARCHAR))::BIGINT FROM _qa_fact "
                f"WHERE {_qi(customer_field)} IS NOT NULL"
            ).fetchone()
            size_facts["distinct_customers"] = int(distinct_customers[0] or 0)
            size_facts["customer_key"] = customer_field
        evidence.append({"id": "E1", "label": "Dataset size and entity counts", "facts": size_facts})

        question_folded = question.casefold()
        question_terms = set(re.findall(r"[a-z0-9]+", question_folded))
        has_canonical_payment_table = (run_dir / "payment_method_breakdown.csv").is_file()
        numeric_columns = [
            column for column in columns
            if _is_numeric_type(column["type"])
            and not _is_identifier(column["name"])
            and not (has_canonical_payment_table and re.search(r"payment_value", column["name"], re.I))
        ]
        priority_terms = ("revenue", "gmv", "sales", "amount", "payment", "price", "total", "profit", "cost", "freight", "quantity", "review", "score")

        def score_field(column: dict[str, str]) -> tuple[int, int, str]:
            normalized = re.sub(r"[^a-z0-9]+", " ", column["name"].casefold()).strip()
            parts = set(normalized.split())
            alias = set()
            for term in priority_terms:
                if term in normalized.replace(" ", ""):
                    alias.add(term)
            matched = len(parts & question_terms) + len(alias & question_terms)
            priority = next((index for index, term in enumerate(priority_terms) if term in normalized.replace(" ", "")), len(priority_terms))
            return (-matched, priority, column["name"].casefold())

        numeric_columns.sort(key=score_field)
        requested_measures = [column for column in numeric_columns if score_field(column)[0] < 0]
        measures = (requested_measures or numeric_columns)[:3]
        for index, column in enumerate(measures, start=2):
            name = column["name"]
            field = _qi(name)
            row = connection.execute(
                f"SELECT\n"
                f"  COUNT(TRY_CAST({field} AS DOUBLE))::BIGINT AS observed_rows,\n"
                f"  SUM(TRY_CAST({field} AS DOUBLE)) AS total,\n"
                f"  AVG(TRY_CAST({field} AS DOUBLE)) AS average,\n"
                f"  MEDIAN(TRY_CAST({field} AS DOUBLE)) AS median,\n"
                f"  MIN(TRY_CAST({field} AS DOUBLE)) AS minimum,\n"
                f"  MAX(TRY_CAST({field} AS DOUBLE)) AS maximum\n"
                f"FROM _qa_fact\n"
                f"WHERE TRY_CAST({field} AS DOUBLE) IS NOT NULL AND isfinite(TRY_CAST({field} AS DOUBLE))"
            ).fetchone()
            facts = {"field": name, **dict(zip(("observed_rows", "total", "average", "median", "minimum", "maximum"), row or []))}
            evidence.append({"id": f"E{index}", "label": f"Aggregate summary for {name}", "facts": _safe(facts)})

        categorical_columns = [
            column for column in categorical_candidates
            if distinct_counts.get(column["name"], _MAX_CATEGORICAL_CARDINALITY + 1) <= _MAX_CATEGORICAL_CARDINALITY
        ]
        dimension_terms = (*_DIMENSION_TERMS, "gender", "contract", "internet_service", "payment_method", "type", "status", "method", "channel", "brand", "product")

        def dimension_score(column: dict[str, str]) -> tuple[int, int, str]:
            normalized = _normalized_words(column["name"])
            matched = 1 if _question_mentions_column(question, column["name"]) else 0
            priority = next((index for index, term in enumerate(dimension_terms) if term in normalized.replace(" ", "")), len(dimension_terms))
            return (-matched, priority, column["name"].casefold())

        categorical_columns.sort(key=dimension_score)
        asks_for_breakdown = bool(re.search(r"\b(?:by|per|group(?:ed)?|breakdown|across|within)\b", question_folded))
        asks_for_leaders = bool(re.search(r"\b(?:top|highest|lowest|leading|most|least)\b", question_folded))
        # A rank question ("3rd total revenue") needs the full ranked breakdown so the
        # answer can state what the 3rd value actually is instead of fabricating one.
        asks_for_rank = bool(re.search(r"\b\d+(?:st|nd|rd|th)\b", question_folded))
        requested_dimensions = [column for column in categorical_columns if dimension_score(column)[0] < 0]
        if asks_for_rank or asks_for_breakdown:
            dimensions = (requested_dimensions or categorical_columns)[:2]
        elif asks_for_leaders:
            dimensions = requested_dimensions[:2]
        else:
            dimensions = []
        prebuilt_groups: set[str] = set()
        for index, column in enumerate(dimensions, start=2 + len(measures)):
            dimension = column["name"]
            prebuilt_groups.add(dimension)
            dim_sql = _qi(dimension)
            measure = measures[0]["name"] if measures else None
            aggregate_sql = f"SUM(TRY_CAST({_qi(measure)} AS DOUBLE))" if measure else "COUNT(*)::BIGINT"
            results = connection.execute(
                f"SELECT CAST({dim_sql} AS VARCHAR) AS segment, {aggregate_sql} AS aggregate_value, COUNT(*)::BIGINT AS records "
                f"FROM _qa_fact WHERE {dim_sql} IS NOT NULL GROUP BY 1 "
                "ORDER BY aggregate_value DESC NULLS LAST LIMIT 10"
            ).fetchall()
            facts = [{"segment": _safe(row[0]), "aggregate_value": _safe(row[1]), "records": int(row[2])} for row in results]
            # `total` is the sum across every group in the breakdown (not just the top 10 shown),
            # and `record_count` is the number of rows contributing to this dimension. Both are
            # needed so the answerer can state "X of Y" or rank an ordinal position honestly.
            total_aggregate = f"SUM(TRY_CAST({_qi(measure)} AS DOUBLE))" if measure else "COUNT(*)::BIGINT"
            total_filter = (
                f"WHERE {dim_sql} IS NOT NULL AND TRY_CAST({_qi(measure)} AS DOUBLE) IS NOT NULL"
                if measure else f"WHERE {dim_sql} IS NOT NULL"
            )
            total_row = connection.execute(
                f"SELECT {total_aggregate} AS total, COUNT(*)::BIGINT AS record_count "
                f"FROM _qa_fact {total_filter}"
            ).fetchone()
            total_value = _safe(total_row[0]) if total_row else None
            record_count = int(total_row[1]) if total_row else 0
            ranked = []
            for rank, group in enumerate(facts, start=1):
                ranked.append({"rank": rank, "segment": group["segment"], "aggregate_value": group["aggregate_value"], "records": group["records"]})
            evidence.append({"id": f"E{index}", "label": f"Top aggregate groups by {dimension}", "facts": {
                "dimension": dimension, "measure": measure or "record count",
                "total": total_value, "record_count": record_count,
                "groups": facts, "ranked": ranked,
            }})

        category_distributions: list[dict[str, Any]] = []
        all_category_values: dict[str, list[str]] = {}
        for column in categorical_columns[:15]:
            name = column["name"]
            field = _qi(name)
            rows = connection.execute(
                f"SELECT CAST({field} AS VARCHAR), COUNT(*)::BIGINT FROM _qa_fact "
                f"GROUP BY {field} ORDER BY 2 DESC, 1 NULLS LAST"
            ).fetchall()
            all_category_values[name] = [str(row[0]) for row in rows if row[0] is not None]
            category_distributions.append({
                "column": name,
                "values": [
                    {
                        "value": _safe(value),
                        "count": int(count),
                        "percent_of_rows": round(100.0 * int(count) / row_count, 4) if row_count else 0.0,
                    }
                    for value, count in rows[:10]
                ],
            })
        if category_distributions:
            evidence.append({
                "id": f"E{len(evidence) + 1}",
                "label": "Categorical value counts and percentages",
                "facts": {"columns": category_distributions},
            })

        target_flags = [
            column for column in categorical_candidates
            if 1 < distinct_counts.get(column["name"], _MAX_CATEGORICAL_CARDINALITY + 1) <= 5
            and (
                column["type"].startswith("BOOL")
                or any(term in _normalized_words(column["name"]).replace(" ", "") for term in _TARGET_FLAG_TERMS)
            )
        ]
        target_flags = [
            column for column in target_flags
            if _question_mentions_column(question, column["name"])
            or any(
                term in _normalized_words(column["name"]).replace(" ", "")
                and re.search(rf"\b{term}\w*\b", question_folded)
                for term in _TARGET_FLAG_TERMS
            )
        ]
        asks_for_target_rate = bool(re.search(r"\b(?:rate|churn|attrition|default|surviv(?:al|ed)|outcome|target)\b", question_folded))
        if not target_flags and asks_for_target_rate:
            target_flags = [column for column in categorical_candidates
                            if column["type"].startswith("BOOL")
                            and 1 < distinct_counts.get(column["name"], _MAX_CATEGORICAL_CARDINALITY + 1) <= 5]

        target_dimensions = [
            column for column in categorical_columns
            if _question_mentions_column(question, column["name"])
            and column["name"] not in {target["name"] for target in target_flags}
        ]
        if asks_for_breakdown or asks_for_leaders:
            target_dimensions = (target_dimensions or categorical_columns)[:5]
        else:
            target_dimensions = target_dimensions[:5]

        def positive_value(target_name: str, values: list[str]) -> str | None:
            normalized_values = {_normalized_words(value): value for value in values}
            target_name_words = set(_normalized_words(target_name).split())
            preferred = ["yes", "true", "1", "y", "positive"]
            if any(
                term in "".join(target_name_words)
                for term in ("churn", "attrition", "default", "outcome", "target", "flag", "label")
            ):
                preferred = ["yes", "true", "1", "y", "positive", "churn", "churned", "attrition", "attrited", "default", "defaulted"]
            if "survived" in target_name_words:
                preferred = ["yes", "true", "1", "y", "positive", "survived"]
            for candidate in preferred:
                if candidate in normalized_values:
                    return normalized_values[candidate]
            return None

        for target in target_flags:
            target_name = target["name"]
            target_sql = _qi(target_name)
            if target_dimensions:
                for dimension in target_dimensions:
                    dimension_name = dimension["name"]
                    dimension_sql = _qi(dimension_name)
                    rows = connection.execute(
                        f"SELECT CAST({dimension_sql} AS VARCHAR), CAST({target_sql} AS VARCHAR), COUNT(*)::BIGINT "
                        f"FROM _qa_fact WHERE {dimension_sql} IS NOT NULL AND {target_sql} IS NOT NULL "
                        f"GROUP BY 1, 2 ORDER BY 1, 3 DESC"
                    ).fetchall()
                    by_dimension: dict[str, dict[str, Any]] = {}
                    for segment, value, count in rows:
                        segment_key = str(segment)
                        group = by_dimension.setdefault(segment_key, {"segment": _safe(segment), "records": 0, "target_counts": []})
                        group["records"] += int(count)
                        group["target_counts"].append({"value": _safe(value), "count": int(count)})
                    for group in by_dimension.values():
                        group["target_counts"] = [
                            {
                                **outcome,
                                "rate_pct": round(100.0 * outcome["count"] / group["records"], 4) if group["records"] else 0.0,
                            }
                            for outcome in group["target_counts"]
                        ]
                        positive = positive_value(target_name, [str(item["value"]) for item in group["target_counts"]])
                        if positive is not None:
                            outcome = next(item for item in group["target_counts"] if item["value"] == positive)
                            group.update({
                                "positive_value": positive,
                                "positive_count": outcome["count"],
                                "target_rate_pct": outcome["rate_pct"],
                            })
                    grouped = sorted(
                        by_dimension.values(),
                        key=lambda item: (
                            -float(item.get("target_rate_pct", -1)),
                            -int(item["records"]),
                            str(item["segment"]).casefold(),
                        ),
                    )
                    evidence.append({
                        "id": f"E{len(evidence) + 1}",
                        "label": f"{target_name} target-rate breakdown by {dimension_name}",
                        "facts": {
                            "target": target_name,
                            "dimension": dimension_name,
                            "rate_definition": "Each target value's count divided by non-null target rows in its dimension group.",
                            "groups": grouped[:50],
                        },
                    })
            else:
                rows = connection.execute(
                    f"SELECT CAST({target_sql} AS VARCHAR), COUNT(*)::BIGINT FROM _qa_fact "
                    f"WHERE {target_sql} IS NOT NULL GROUP BY {target_sql} ORDER BY 2 DESC"
                ).fetchall()
                total_target_rows = sum(int(row[1]) for row in rows)
                values = [str(row[0]) for row in rows]
                positive = positive_value(target_name, values)
                outcomes = [
                    {
                        "value": _safe(value),
                        "count": int(count),
                        "rate_pct": round(100.0 * int(count) / total_target_rows, 4) if total_target_rows else 0.0,
                    }
                    for value, count in rows
                ]
                evidence.append({
                    "id": f"E{len(evidence) + 1}",
                    "label": f"{target_name} target-rate summary",
                    "facts": {
                        "target": target_name,
                        "record_count": total_target_rows,
                        "positive_value": positive,
                        "values": outcomes,
                    },
                })

        distribution_requested = bool(re.search(r"\b(?:distribution|frequency|frequencies|count|counts)\b", question_folded))
        variation_requested = bool(re.search(r"\b(?:vary|varies|variation)\b", question_folded))
        if asks_for_breakdown or distribution_requested or variation_requested:
            for column in columns:
                name = column["name"]
                if (
                    name not in available_columns
                    or not _question_mentions_column(question, name)
                    or name in prebuilt_groups
                    or any(item["column"] == name for item in category_distributions)
                    or any((item.get("facts") or {}).get("dimension") == name for item in evidence if "target-rate breakdown" in item.get("label", ""))
                ):
                    continue
                field = _qi(name)
                # When a numeric measure exists, compute SUM/AVG alongside COUNT
                # so Ask AI can report actual metric breakdowns for explicitly named columns
                _fb_measure = measures[0]["name"] if measures else None
                if _fb_measure:
                    _fb_mf = _qi(_fb_measure)
                    fb_rows = connection.execute(
                        f"SELECT CAST({field} AS VARCHAR), COUNT(*)::BIGINT, "
                        f"SUM(TRY_CAST({_fb_mf} AS DOUBLE)) AS sum_val, "
                        f"AVG(TRY_CAST({_fb_mf} AS DOUBLE)) AS avg_val "
                        f"FROM _qa_fact "
                        f"WHERE {field} IS NOT NULL GROUP BY {field} ORDER BY sum_val DESC NULLS LAST, 1 LIMIT 10"
                    ).fetchall()
                    # Total across all groups for share calculation
                    _fb_total_row = connection.execute(
                        f"SELECT SUM(TRY_CAST({_fb_mf} AS DOUBLE)) FROM _qa_fact WHERE {field} IS NOT NULL AND TRY_CAST({_fb_mf} AS DOUBLE) IS NOT NULL"
                    ).fetchone()
                    _fb_grand_total = _safe(_fb_total_row[0]) if _fb_total_row else None
                    evidence.append({
                        "id": f"E{len(evidence) + 1}",
                        "label": f"Fallback metric breakdown for {name}",
                        "facts": {
                            "column": name,
                            "measure": _fb_measure,
                            "total": _fb_grand_total,
                            "groups": [
                                {
                                    "value": _safe(value),
                                    "count": int(count),
                                    "aggregate_value": _safe(sum_val),
                                    "average_value": _safe(avg_val),
                                    "percent_of_rows": round(100.0 * int(count) / row_count, 4) if row_count else 0.0,
                                }
                                for value, count, sum_val, avg_val in fb_rows
                            ],
                        },
                    })
                else:
                    rows = connection.execute(
                        f"SELECT CAST({field} AS VARCHAR), COUNT(*)::BIGINT FROM _qa_fact "
                        f"WHERE {field} IS NOT NULL GROUP BY {field} ORDER BY 2 DESC, 1 LIMIT 10"
                    ).fetchall()
                    evidence.append({
                        "id": f"E{len(evidence) + 1}",
                        "label": f"Fallback exact count breakdown for {name}",
                        "facts": {
                            "column": name,
                            "groups": [
                                {
                                    "value": _safe(value),
                                    "count": int(count),
                                    "percent_of_rows": round(100.0 * int(count) / row_count, 4) if row_count else 0.0,
                                }
                                for value, count in rows
                            ],
                        },
                    })

        category_value_matches: list[tuple[str, str]] = []
        normalized_question = _normalized_words(question)
        for name, values in all_category_values.items():
            for value in values:
                normalized_value = _normalized_words(value)
                if (
                    len(normalized_value) >= 2
                    and re.search(rf"\b{re.escape(normalized_value)}\b", normalized_question)
                ):
                    category_value_matches.append((name, value))
        for name, value in category_value_matches[:3]:
            if any(
                item["column"] == name and any(group["value"] == value for group in item["values"])
                for item in category_distributions
            ):
                continue
            field = _qi(name)
            count_row = connection.execute(
                f"SELECT COUNT(*)::BIGINT FROM _qa_fact WHERE CAST({field} AS VARCHAR) = ?",
                [value],
            ).fetchone()
            count = int(count_row[0] or 0) if count_row else 0
            evidence.append({
                "id": f"E{len(evidence) + 1}",
                "label": f"Fallback exact value count for {name}",
                "facts": {
                    "column": name,
                    "value": value,
                    "count": count,
                    "percent_of_rows": round(100.0 * count / row_count, 4) if row_count else 0.0,
                },
            })

        if re.search(r"\b(missing|null|blank|empty|quality)\b", question_folded):
            requested = [column for column in columns if column["name"].casefold() in question_terms]
            selected = requested or columns[:6]
            null_fields = ", ".join(
                f"COUNT(*) FILTER (WHERE {_qi(column['name'])} IS NULL)::BIGINT AS {_qi('nulls_' + str(index))}"
                for index, column in enumerate(selected)
            )
            null_row = connection.execute(f"SELECT COUNT(*)::BIGINT AS rows_total, {null_fields} FROM _qa_fact").fetchone()
            facts = {"row_count": int(null_row[0]), "columns": [{"name": column["name"], "null_rows": int(null_row[index + 1] or 0)} for index, column in enumerate(selected)]}
            evidence.append({"id": f"E{len(evidence) + 1}", "label": "Missing-value counts", "facts": facts})

        return {"row_count": row_count, "columns": columns, "evidence": evidence, "source": "DuckDB aggregates over this run's generated Parquet data"}


def run_hive_analytics(
    parquet_path: Path,
    output_dir: Path,
    *,
    preferred_metric: str | None = None,
    preferred_agg: str = "sum",
) -> dict[str, Any]:
    """Execute deterministic DuckDB analytics over an exported Hive Parquet relation."""
    parquet_path = Path(parquet_path).resolve()
    output_dir = Path(output_dir).resolve()
    parquet_files = sorted(parquet_path.rglob("*.parquet")) if parquet_path.is_dir() else ([parquet_path] if parquet_path.is_file() else [])
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files were found at the generated master export: {parquet_path}")

    file_list = ", ".join(_ql(file.as_posix()) for file in parquet_files)
    reader_sql = f"read_parquet([{file_list}], hive_partitioning = true, union_by_name = true)"
    queries: list[dict[str, Any]] = []
    query_sql: list[str] = []

    with open_duckdb_connection(temp_directory=output_dir / ".duckdb_tmp", preserve_insertion_order=False, heavy=True) as connection:
        def execute(query_id: str, title: str, sql: str, limit: int = 20) -> list[dict[str, Any]]:
            cursor = connection.execute(sql)
            names = [str(description[0]) for description in (cursor.description or [])]
            raw_rows = cursor.fetchmany(limit)
            rows = [{name: _safe(value) for name, value in zip(names, row)} for row in raw_rows]
            queries.append({"id": query_id, "title": title, "sql": sql, "columns": names, "rows": rows})
            query_sql.append(f"-- {title}\n{sql.rstrip(';')};")
            return rows

        connection.execute(f"CREATE VIEW _hive_fact AS SELECT * FROM {reader_sql}")
        schema_rows = connection.execute("DESCRIBE SELECT * FROM _hive_fact").fetchall()
        columns = [{"name": str(row[0]), "type": str(row[1]).upper()} for row in schema_rows]
        numeric_columns = [
            column for column in columns
            if _is_numeric_type(column["type"])
            and not _is_identifier(column["name"])
            and not re.search(r"_(?:raw_audit|analysis|missing_flag|outlier_flag)(?:_\d+)?$", column["name"], re.I)
            and re.sub(r"[^a-z0-9]", "", column["name"].casefold()) != "entityvaluetier"
        ]
        numeric_columns.sort(key=lambda column: (
            1 if _is_diagnostic_or_cost(column["name"]) else 0,
            next((index for index, term in enumerate(_PRIMARY_MEASURE_TERMS) if term in column["name"].casefold()), len(_PRIMARY_MEASURE_TERMS))
            if any(term in column["name"].casefold() for term in _PRIMARY_MEASURE_TERMS)
            else len(_MEASURE_TERMS) + next((index for index, term in enumerate(_MEASURE_TERMS) if term in column["name"].casefold()), len(_MEASURE_TERMS)),
            column["name"].casefold(),
        ))

        summary_rows = execute(
            "fact_summary",
            "Fact row count",
            "SELECT COUNT(*)::BIGINT AS fact_rows FROM _hive_fact",
            1,
        )
        fact_rows = int(summary_rows[0]["fact_rows"]) if summary_rows else 0

        currency_col = next(
            (
                col for col in columns
                if re.sub(r"[^a-z0-9]", "", col["name"].casefold()) in {"currency", "currencycode", "transactioncurrency", "ccy", "curr"}
            ),
            None,
        )
        mixed_currencies: list[str] = []
        if currency_col:
            c_sql = _qi(currency_col["name"])
            c_codes = [
                str(r[0]) for r in connection.execute(
                    f"SELECT DISTINCT UPPER(TRIM(CAST({c_sql} AS VARCHAR))) FROM _hive_fact "
                    f"WHERE {c_sql} IS NOT NULL AND TRIM(CAST({c_sql} AS VARCHAR)) <> '' ORDER BY 1 LIMIT 20"
                ).fetchall() if r and r[0]
            ]
            if len(c_codes) > 1:
                mixed_currencies = c_codes
        is_mixed_currency = len(mixed_currencies) > 1
        ccy_expr = f"UPPER(TRIM(CAST({_qi(currency_col['name'])} AS VARCHAR)))" if is_mixed_currency and currency_col else None

        metric = numeric_columns[0] if numeric_columns else None
        if preferred_metric:
            pref_norm = re.sub(r"[^a-z0-9]", "", str(preferred_metric).casefold())
            matched = next(
                (
                    col for col in numeric_columns
                    if re.sub(r"[^a-z0-9]", "", col["name"].casefold()) == pref_norm
                ),
                None,
            )
            if matched is not None:
                metric = matched
        kpis: dict[str, Any] = {"fact_rows": fact_rows, "parquet_files": len(parquet_files)}
        if metric:
            field = _qi(metric["name"])
            agg_mode = str(preferred_agg or "sum").casefold()
            kpis["primary_measure"] = metric["name"]
            kpis["primary_measure_agg"] = agg_mode
            if is_mixed_currency and ccy_expr:
                part_summary = execute(
                    "measure_summary_by_currency",
                    f"{metric['name']} summary by currency",
                    f"SELECT\n"
                    f"  {ccy_expr} AS currency,\n"
                    f"  COUNT(TRY_CAST({field} AS DOUBLE))::BIGINT AS observed_rows,\n"
                    f"  SUM(TRY_CAST({field} AS DOUBLE)) AS total,\n"
                    f"  AVG(TRY_CAST({field} AS DOUBLE)) AS average,\n"
                    f"  MEDIAN(TRY_CAST({field} AS DOUBLE)) AS median,\n"
                    f"  MIN(TRY_CAST({field} AS DOUBLE)) AS minimum,\n"
                    f"  MAX(TRY_CAST({field} AS DOUBLE)) AS maximum\n"
                    f"FROM _hive_fact\n"
                    f"WHERE TRY_CAST({field} AS DOUBLE) IS NOT NULL AND isfinite(TRY_CAST({field} AS DOUBLE)) AND {ccy_expr} IS NOT NULL\n"
                    f"GROUP BY 1 ORDER BY 1",
                    20,
                )
                kpis["mixed_currency"] = True
                kpis["currencies"] = mixed_currencies
                kpis["currency_partitions"] = part_summary
            else:
                summary = execute(
                    "measure_summary",
                    f"{metric['name']} summary",
                    f"SELECT\n"
                    f"  COUNT(TRY_CAST({field} AS DOUBLE))::BIGINT AS observed_rows,\n"
                    f"  SUM(TRY_CAST({field} AS DOUBLE)) AS total,\n"
                    f"  AVG(TRY_CAST({field} AS DOUBLE)) AS average,\n"
                    f"  MEDIAN(TRY_CAST({field} AS DOUBLE)) AS median,\n"
                    f"  MIN(TRY_CAST({field} AS DOUBLE)) AS minimum,\n"
                    f"  MAX(TRY_CAST({field} AS DOUBLE)) AS maximum\n"
                    f"FROM _hive_fact\n"
                    f"WHERE TRY_CAST({field} AS DOUBLE) IS NOT NULL AND isfinite(TRY_CAST({field} AS DOUBLE))",
                    1,
                )
                if summary:
                    kpis.update({f"measure_{key}": value for key, value in summary[0].items()})
                    if agg_mode == "mean" and summary[0].get("average") is not None:
                        kpis["measure_headline_value"] = summary[0]["average"]
                    elif summary[0].get("total") is not None:
                        kpis["measure_headline_value"] = summary[0]["total"]

        date_column = _field(columns, (
            "orderpurchasetimestamp", "orderpurchaseat", "transactiontimestamp",
            "transactiondate", "purchasedate", "eventtimestamp", "eventdate",
            "saledate", "createdat", "createddate",
        ))
        date_column = next((column for column in columns if column["name"] == date_column), None)
        if date_column is None:
            date_column = next((column for column in columns if "DATE" in column["type"] or "TIMESTAMP" in column["type"]), None)
        if date_column is None:
            date_column = next((column for column in columns if re.search(r"date|time|period|month", column["name"], re.I)), None)
        if date_column and metric:
            dt, measure = _qi(date_column["name"]), _qi(metric["name"])
            if is_mixed_currency and ccy_expr:
                execute(
                    "monthly_trend_by_currency",
                    f"Monthly {metric['name']} trend by currency",
                    f"SELECT strftime(date_trunc('month', TRY_CAST({dt} AS TIMESTAMP)), '%Y-%m') AS period, "
                    f"{ccy_expr} AS currency, "
                    f"SUM(TRY_CAST({measure} AS DOUBLE)) AS total, COUNT(*)::BIGINT AS records "
                    f"FROM _hive_fact WHERE TRY_CAST({dt} AS TIMESTAMP) IS NOT NULL "
                    f"AND TRY_CAST({measure} AS DOUBLE) IS NOT NULL AND {ccy_expr} IS NOT NULL "
                    f"GROUP BY 1, 2 ORDER BY 1 DESC, 2 LIMIT 60",
                    60,
                )
                queries[-1]["rows"].reverse()
            else:
                execute(
                    "monthly_trend",
                    f"Monthly {metric['name']} trend",
                    f"SELECT strftime(date_trunc('month', TRY_CAST({dt} AS TIMESTAMP)), '%Y-%m') AS period, "
                    f"SUM(TRY_CAST({measure} AS DOUBLE)) AS total, COUNT(*)::BIGINT AS records "
                    f"FROM _hive_fact WHERE TRY_CAST({dt} AS TIMESTAMP) IS NOT NULL "
                    f"AND TRY_CAST({measure} AS DOUBLE) IS NOT NULL "
                    f"GROUP BY 1 ORDER BY 1 DESC LIMIT 36",
                    36,
                )
                queries[-1]["rows"].reverse()

        dimension = None
        dim_candidates = [
            column
            for term in _DIMENSION_TERMS
            for column in columns
            if term in column["name"].casefold()
            and not _is_identifier(column["name"])
            and not re.search(r"categories|categorylist|description|comment|notes?|title|summary", column["name"].casefold())
        ]
        # Deduplicate preserving priority order, then pick first with 2 <= cardinality <= 50
        seen_dim_names: set[str] = set()
        ordered_dims = [c for c in dim_candidates if not (c["name"] in seen_dim_names or seen_dim_names.add(c["name"]))]
        from src.analytics_guardrails import classify_column_role

        for cand in ordered_dims:
            if classify_column_role(cand["name"], dtype=cand.get("type")) in {"free_text", "identifier", "internal_metadata", "pii", "sensitive"}:
                continue
            try:
                cd_row = connection.execute(
                    f"SELECT COUNT(DISTINCT {_qi(cand['name'])}) FROM _hive_fact WHERE {_qi(cand['name'])} IS NOT NULL"
                ).fetchone()
                nu = int(cd_row[0] or 0) if cd_row else 0
                if 2 <= nu <= 50:
                    dimension = cand
                    break
            except Exception:
                continue
        if dimension is None:
            # Universal fallback across all text/varchar columns with 2 <= cardinality <= 50
            for cand in columns:
                if cand.get("type", "").upper() in {"VARCHAR", "STRING", "TEXT"} and not _is_identifier(cand["name"]):
                    cname_low = cand["name"].casefold()
                    if re.search(r"description|comment|notes?|title|address|email|phone|url", cname_low):
                        continue
                    if classify_column_role(cand["name"], dtype=cand.get("type")) in {"free_text", "identifier", "internal_metadata", "pii", "sensitive"}:
                        continue
                    try:
                        cd_row = connection.execute(
                            f"SELECT COUNT(DISTINCT {_qi(cand['name'])}) FROM _hive_fact WHERE {_qi(cand['name'])} IS NOT NULL"
                        ).fetchone()
                        nu = int(cd_row[0] or 0) if cd_row else 0
                        if 2 <= nu <= 50:
                            dimension = cand
                            break
                    except Exception:
                        continue
        if dimension and metric:
            dim, measure = _qi(dimension["name"]), _qi(metric["name"])
            if is_mixed_currency and ccy_expr:
                execute(
                    "segment_breakdown_by_currency",
                    f"{metric['name']} by {dimension['name']} and currency",
                    f"SELECT CAST({dim} AS VARCHAR) AS segment, {ccy_expr} AS currency, SUM(TRY_CAST({measure} AS DOUBLE)) AS total, "
                    f"COUNT(*)::BIGINT AS records FROM _hive_fact WHERE {dim} IS NOT NULL "
                    f"AND TRIM(CAST({dim} AS VARCHAR)) <> '' "
                    f"AND {ccy_expr} IS NOT NULL "
                    f"AND TRY_CAST({measure} AS DOUBLE) IS NOT NULL GROUP BY 1, 2 ORDER BY currency, total DESC LIMIT 40",
                    40,
                )
            else:
                execute(
                    "segment_breakdown",
                    f"{metric['name']} by {dimension['name']}",
                    f"SELECT CAST({dim} AS VARCHAR) AS segment, SUM(TRY_CAST({measure} AS DOUBLE)) AS total, "
                    f"COUNT(*)::BIGINT AS records FROM _hive_fact WHERE {dim} IS NOT NULL "
                    f"AND TRIM(CAST({dim} AS VARCHAR)) <> '' "
                    f"AND TRY_CAST({measure} AS DOUBLE) IS NOT NULL GROUP BY 1 ORDER BY total DESC LIMIT 20",
                    20,
                )

        actual = _field(columns, ("orderdeliveredcustomerdate", "actualdeliverydate", "delivereddate", "deliveredat"))
        estimated = _field(columns, ("orderestimateddeliverydate", "estimateddeliverydate", "estimateddeliveryat"))
        review = _field(columns, ("averagereviewscore", "reviewscore", "rating"))
        if actual and estimated:
            from src.analytics_guardrails import is_midnight_truncated_timestamp, sql_deadline_breach_expr

            actual_sql, estimate_sql = _qi(actual), _qi(estimated)
            est_midnight = is_midnight_truncated_timestamp(connection, "_hive_fact", estimate_sql)
            late_expr = sql_deadline_breach_expr(
                f"TRY_CAST({actual_sql} AS TIMESTAMP)",
                f"TRY_CAST({estimate_sql} AS TIMESTAMP)",
                midnight_truncated=est_midnight,
            )
            review_sql = f"TRY_CAST({_qi(review)} AS DOUBLE)" if review else "NULL::DOUBLE"
            delivery_rows = execute(
                "delivery_performance",
                "Late delivery rate and review impact",
                f"WITH eligible AS (SELECT {late_expr} AS is_late, "
                f"{review_sql} AS review_score FROM _hive_fact WHERE TRY_CAST({actual_sql} AS TIMESTAMP) IS NOT NULL "
                f"AND TRY_CAST({estimate_sql} AS TIMESTAMP) IS NOT NULL) "
                "SELECT COUNT(*)::BIGINT AS orders_with_dates, COUNT(*) FILTER (WHERE is_late)::BIGINT AS late_orders, "
                "AVG(is_late::INT) AS late_rate, AVG(review_score) FILTER (WHERE is_late) AS late_review_average, "
                "AVG(review_score) FILTER (WHERE NOT is_late) AS on_time_review_average, "
                "AVG(review_score) FILTER (WHERE NOT is_late) - AVG(review_score) FILTER (WHERE is_late) AS review_score_gap "
                "FROM eligible",
                1,
            )
            if delivery_rows:
                kpis.update({f"delivery_{key}": value for key, value in delivery_rows[0].items()})

        correlation_columns = numeric_columns[:8]
        correlations_sql_parts = []
        for left_index, left in enumerate(correlation_columns):
            for right in correlation_columns[left_index + 1:]:
                left_sql, right_sql = _qi(left["name"]), _qi(right["name"])
                correlations_sql_parts.append(
                    "SELECT " + _ql(left["name"]) + " AS x, " + _ql(right["name"]) + " AS y, "
                    + f"corr(TRY_CAST({left_sql} AS DOUBLE), TRY_CAST({right_sql} AS DOUBLE)) AS correlation, "
                    + f"COUNT(*) FILTER (WHERE TRY_CAST({left_sql} AS DOUBLE) IS NOT NULL AND TRY_CAST({right_sql} AS DOUBLE) IS NOT NULL)::BIGINT AS paired_rows FROM _hive_fact"
                )
        if correlations_sql_parts:
            correlations_sql = "SELECT * FROM (\n" + "\nUNION ALL\n".join(correlations_sql_parts) + "\n) AS correlation_results ORDER BY abs(correlation) DESC"
            execute("measure_correlations", "Correlations at the validated fact grain", correlations_sql, 12)

        insights = [f"DuckDB scanned {fact_rows:,} fact rows from {len(parquet_files):,} Hive Parquet file(s)."]
        delivery = kpis.get("delivery_late_rate")
        late_reviews = kpis.get("delivery_late_review_average")
        on_time_reviews = kpis.get("delivery_on_time_review_average")
        if delivery is not None:
            message = f"Late deliveries were {float(delivery):.1%} of {int(kpis.get('delivery_orders_with_dates') or 0):,} orders with both delivery dates."
            if late_reviews is not None and on_time_reviews is not None:
                message += f" Mean review scores were {float(late_reviews):.2f} for late versus {float(on_time_reviews):.2f} for on-time/early orders; the observed gap was {float(kpis.get('delivery_review_score_gap') or 0):.2f} points."
            insights.append(message)

        result = {
            "executed": True,
            "engine": f"DuckDB {duckdb.__version__}",
            "source": "Hive-partitioned master Parquet export",
            "parquet_files": len(parquet_files),
            "query_count": len(queries),
            "kpis": _safe(kpis),
            "insights": insights,
            "queries": queries,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "relational_analysis.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        portable_files: list[str] = []
        for file in parquet_files:
            try:
                rel = file.relative_to(output_dir).as_posix()
                portable_files.append(f"./{rel}")
            except ValueError:
                portable_files.append(f"./{file.name}")
        portable_file_list = ", ".join(_ql(item) for item in portable_files)
        portable_reader_sql = (
            f"read_parquet([{portable_file_list}], hive_partitioning = true, union_by_name = true)"
            if portable_files
            else "read_parquet('./master_analytics.parquet', hive_partitioning = true, union_by_name = true)"
        )
        (output_dir / "relational_analysis.sql").write_text(
            "-- Queries executed automatically over the generated Hive-partitioned Parquet export.\n"
            f"CREATE OR REPLACE VIEW _hive_fact AS SELECT * FROM {portable_reader_sql};\n\n"
            + "\n\n".join(query_sql) + "\n",
            encoding="utf-8",
        )
        return result
