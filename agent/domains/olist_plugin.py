"""Olist E-commerce Domain Plugin for DataPilot AI.

This plugin encapsulates all Olist-specific analysis logic that was previously
hardcoded in multi_pipeline.py and olist_analysis.py. It implements the
DomainPlugin protocol for automatic detection and execution.
"""
from __future__ import annotations

import json
import math
import re
import csv
import shutil
from pathlib import Path
from typing import Any

from agent.verification import ExclusionImpact, MetricEvidence, verify_metric
from agent.semantic_profile import profile_dataset

from .protocol import DomainPlugin
from . import register_plugin
from agent.sql_utils import qi, ql, extract_currency_symbol
from src.features import analyze_delivery_drivers, score_rfm_quantiles
from src.analytics_guardrails import detect_boundary_cutoffs, is_internal_column


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _humanize_category_slug(value: Any) -> Any:
    if value is None:
        return value
    text = str(value)
    if "_" not in text:
        return text
    return " ".join(part[:1].upper() + part[1:].lower() for part in text.replace("_", " ").split())


def find_table(clean_tables, profiles, required, terms=()):
    required = {norm(column) for column in required}
    found = []
    for name, physical in clean_tables.items():
        columns = {norm(str(c.get("name", ""))): str(c.get("name", ""))
                   for c in profiles.get(name, {}).get("columns", [])}
        if required.issubset(columns) and (not terms or any(t in norm(name) for t in terms)):
            found.append((name, physical, columns))
    return sorted(found, key=lambda item: (len(item[0]), item[0]))[0] if found else None


def field(table, *candidates):
    if not table:
        return None
    for name in candidates:
        if norm(name) in table[2]:
            return table[2][norm(name)]
    return None


_ACCENT_FROM = "áàâãäåéèêëíìîïóòôõöúùûüçñýÿÁÀÂÃÄÅÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇÑÝ"
_ACCENT_TO = "aaaaaaeeeeiiiiooooouuuucnyyAAAAAAEEEEIIIIOOOOOUUUUCNY"
_OLIST_FALLBACK_CATEGORIES = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "small_appliances_kitchen_food_prep",
}
_OLIST_CATEGORY_TYPO_FIXES = {
    "home_confort": "home_comfort",
    "costruction_tools_garden": "construction_tools_garden",
    "fashio_female_clothing": "fashion_female_clothing",
}


def _table_descriptions(con: Any, table: str) -> list[dict[str, str]]:
    return [
        {"name": str(row[0]), "type": str(row[1])}
        for row in con.execute(f"DESCRIBE {qi(table)}").fetchall()
    ]


def _replace_olist_source_table(
    con: Any,
    logical_name: str,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    quality: dict[str, Any] | None,
    select_sql: str,
    *,
    deduplicated_rows: bool = False,
    reprofile_columns: set[str] | None = None,
) -> None:
    """Materialize one bounded Olist source cleanup and refresh its exposed schema."""
    target = f"_olist_normalized_{norm(logical_name)}"
    old_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(clean_tables[logical_name])}").fetchone()[0])
    con.execute(f"CREATE OR REPLACE TEMP TABLE {qi(target)} AS {select_sql}")
    clean_tables[logical_name] = target
    descriptions = _table_descriptions(con, target)
    new_rows = int(con.execute(f"SELECT COUNT(*) FROM {qi(target)}").fetchone()[0])
    old_columns = profiles.get(logical_name, {}).get("columns", [])
    old_by_name = {norm(str(item.get("name", ""))): item for item in old_columns if isinstance(item, dict)}
    renamed_aliases = {
        "product_name_length": "product_name_lenght",
        "product_description_length": "product_description_lenght",
    }
    refresh = {norm(name) for name in (reprofile_columns or set())}
    profile_columns = []
    refresh_descriptions = [column for column in descriptions if norm(column["name"]) in refresh]
    refresh_stats = {}
    if refresh_descriptions:
        # Called only after multi_pipeline has loaded completely; profile transformed values in one DuckDB scan.
        from agent.multi_pipeline import _batch_column_profile_stats, column_profile

        _rows, refresh_stats = _batch_column_profile_stats(con, target, refresh_descriptions)
    for column in descriptions:
        name = column["name"]
        prior_name = renamed_aliases.get(name, name)
        prior = old_by_name.get(norm(prior_name), {})
        if norm(name) in refresh and name in refresh_stats:
            profile_columns.append(column_profile(con, target, column, profile_stats=refresh_stats[name]))
        elif prior:
            profile_columns.append({
                **prior, **column, "rows": new_rows,
                "null_count": prior.get("null_count", 0),
                "null_percent": prior.get("null_percent", 0.0),
                "distinct_count": prior.get("distinct_count", 0),
                "min": prior.get("min"), "max": prior.get("max"),
                "mean": prior.get("mean"), "median": prior.get("median"),
            })
        else:
            # Keep the profile contract complete for newly-added, non-refreshed fields.
            profile_columns.append({
                **column, "rows": new_rows, "null_count": 0, "null_percent": 0.0,
                "distinct_count": 0, "min": None, "max": None, "mean": None, "median": None,
            })
    profile = profiles.setdefault(logical_name, {})
    profile["columns"] = profile_columns
    profile["rows"] = new_rows
    if quality is not None and logical_name in quality:
        details = quality[logical_name]
        details["columns"] = descriptions
        details["data_columns"] = [
            column["name"] for column in descriptions
            if not str(column["name"]).startswith("__agent_")
        ]
        details["cleaned_rows"] = new_rows
        raw_rows = int(details.get("raw_rows", new_rows) or new_rows)
        details["retention"] = new_rows / max(raw_rows, 1)
        if deduplicated_rows and old_rows > new_rows:
            details["duplicate_rows_removed"] = int(details.get("duplicate_rows_removed", 0) or 0) + old_rows - new_rows
        data_columns = details["data_columns"]
        if data_columns:
            null_counts = con.execute(
                "SELECT " + ", ".join(f"COUNT(*) FILTER (WHERE {qi(column)} IS NULL)" for column in data_columns)
                + f" FROM {qi(target)}"
            ).fetchone()
            details["after_null_counts"] = {column: int(null_counts[index] or 0) for index, column in enumerate(data_columns)}
        details.setdefault("olist_hygiene", []).append({
            "rows_before": old_rows,
            "rows_after": new_rows,
            "rows_removed": max(old_rows - new_rows, 0),
            "deduplicated_rows": max(old_rows - new_rows, 0) if deduplicated_rows else 0,
        })


def _source_column_map(con: Any, table: str) -> dict[str, str]:
    return {norm(column["name"]): column["name"] for column in _table_descriptions(con, table)}


def _accent_normalized_city(column: str, *, strip_state_suffix: bool = False) -> str:
    source = f"LOWER(TRIM(REGEXP_REPLACE(CAST(s.{qi(column)} AS VARCHAR), '^[*\\s]+', '')))"
    normalized = f"TRANSLATE({source}, '{_ACCENT_FROM}', '{_ACCENT_TO}')"
    if strip_state_suffix:
        normalized = f"TRIM(REGEXP_REPLACE({normalized}, '\\s+-\\s+[a-z]{{2}}$', '', 'i'))"
        normalized = f"CASE WHEN REGEXP_FULL_MATCH({normalized}, '[0-9]{{5,}}') THEN NULL ELSE NULLIF({normalized}, '') END"
    return normalized


def _zip_prefix_expression(column: str) -> str:
    value = f"TRIM(CAST(s.{qi(column)} AS VARCHAR))"
    return f"CASE WHEN REGEXP_FULL_MATCH({value}, '[0-9]{{1,5}}') THEN LPAD({value}, 5, '0') ELSE NULLIF({value}, '') END"


def normalize_olist_source_tables(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    quality: dict[str, Any] | None = None,
) -> None:
    """Normalize Olist-specific known source defects before any analytics/export path."""
    for logical_name, table in list(clean_tables.items()):
        key = norm(logical_name)
        columns = _source_column_map(con, table)
        projections = [f"s.{qi(column)} AS {qi(column)}" for column in columns.values()]
        projection_by_name = {norm(column): index for index, column in enumerate(columns.values())}

        if "geolocation" in key:
            for semantic, bounds in (("geolocationlat", (-34.0, 5.5)), ("geolocationlng", (-74.0, -34.0))):
                column = columns.get(semantic)
                if column:
                    low, high = bounds
                    projections[projection_by_name[semantic]] = (
                        f"CASE WHEN TRY_CAST(s.{qi(column)} AS DOUBLE) BETWEEN {low} AND {high} "
                        f"THEN TRY_CAST(s.{qi(column)} AS DOUBLE) ELSE NULL END AS {qi(column)}"
                    )
            city = columns.get("geolocationcity")
            if city:
                projections[projection_by_name["geolocationcity"]] = f"{_accent_normalized_city(city)} AS {qi(city)}"
            postal = columns.get("geolocationzipcodeprefix")
            if postal:
                projections[projection_by_name["geolocationzipcodeprefix"]] = f"{_zip_prefix_expression(postal)} AS {qi(postal)}"
            geo_projections = [
                projection for column, projection in zip(columns.values(), projections)
                if not is_internal_column(column)
            ]
            source = f"{qi(table)} s"
            _replace_olist_source_table(
                con, logical_name, clean_tables, profiles, quality,
                "SELECT DISTINCT * FROM (SELECT " + ", ".join(geo_projections) + f" FROM {source}) cleaned_geo",
                deduplicated_rows=True,
                reprofile_columns=set(columns.values()),
            )
            continue

        if "seller" in key and "translation" not in key:
            city = columns.get("sellercity")
            postal = columns.get("sellerzipcodeprefix")
            if city or postal:
                for semantic, column in (("sellercity", city), ("sellerzipcodeprefix", postal)):
                    if not column:
                        continue
                    index = projection_by_name[semantic]
                    expression = _accent_normalized_city(column, strip_state_suffix=True) if semantic == "sellercity" else _zip_prefix_expression(column)
                    projections[index] = f"{expression} AS {qi(column)}"
                _replace_olist_source_table(
                    con, logical_name, clean_tables, profiles, quality,
                    f"SELECT {', '.join(projections)} FROM {qi(table)} s",
                    reprofile_columns={column for column in (city, postal) if column},
                )
            continue

        if "product" in key and "translation" not in key:
            category = columns.get("productcategoryname")
            typo_aliases = {
                "productnamelenght": "product_name_length",
                "productdescriptionlenght": "product_description_length",
            }
            dimension_columns = [
                columns[name] for name in ("productweightg", "productlengthcm", "productheightcm", "productwidthcm")
                if name in columns
            ]
            if category:
                category_value = f"COALESCE(NULLIF(TRIM(CAST(s.{qi(category)} AS VARCHAR)), ''), 'uncategorized')"
            else:
                category_value = "'uncategorized'"
            medians = [
                f"MEDIAN(NULLIF(TRY_CAST({qi(column)} AS DOUBLE), 0)) OVER (PARTITION BY __olist_category) AS {qi('__median_' + norm(column))}"
                for column in dimension_columns
            ]
            source_select = ", ".join(["s.*", f"{category_value} AS __olist_category"])
            median_select = ", ".join(["normalized.*", *medians])
            outputs = []
            for source_column in columns.values():
                semantic = norm(source_column)
                if semantic == "isdimensionimputed":
                    continue
                alias = typo_aliases.get(semantic, source_column)
                if semantic == "productcategoryname":
                    outputs.append(f"__olist_category AS {qi(alias)}")
                elif source_column in dimension_columns:
                    median = qi("__median_" + norm(source_column))
                    outputs.append(
                        f"COALESCE(NULLIF(TRY_CAST({qi(source_column)} AS DOUBLE), 0), {median}) AS {qi(alias)}"
                    )
                else:
                    outputs.append(f"{qi(source_column)} AS {qi(alias)}")
            imputation_tests = [
                f"((TRY_CAST({qi(column)} AS DOUBLE) IS NULL OR TRY_CAST({qi(column)} AS DOUBLE) = 0) "
                f"AND {qi('__median_' + norm(column))} IS NOT NULL)"
                for column in dimension_columns
            ]
            flag_expr = "CAST(" + (" OR ".join(imputation_tests) if imputation_tests else "FALSE") + " AS INTEGER)"
            outputs.append(f"{flag_expr} AS is_dimension_imputed")
            _replace_olist_source_table(
                con, logical_name, clean_tables, profiles, quality,
                "WITH normalized AS (SELECT " + source_select + f" FROM {qi(table)} s), "
                "medians AS (SELECT " + median_select + " FROM normalized) "
                "SELECT " + ", ".join(outputs) + " FROM medians",
                reprofile_columns={
                    *([category] if category else []), *dimension_columns, "is_dimension_imputed",
                },
            )
            continue

        if "translation" in key:
            portuguese = columns.get("productcategoryname")
            english = columns.get("productcategorynameenglish")
            if portuguese and english:
                rows = []
                for source_column in columns.values():
                    if norm(source_column) == "productcategorynameenglish":
                        value = f"LOWER(TRIM(CAST(s.{qi(source_column)} AS VARCHAR)))"
                        cases = " ".join(
                            f"WHEN {value} = '{bad}' THEN '{good}'"
                            for bad, good in _OLIST_CATEGORY_TYPO_FIXES.items()
                        )
                        rows.append(f"CASE {cases} ELSE COALESCE(NULLIF({value}, ''),")
                        fallback_cases = " ".join(
                            f"WHEN LOWER(TRIM(CAST(s.{qi(portuguese)} AS VARCHAR))) = '{bad}' THEN '{good}'"
                            for bad, good in _OLIST_FALLBACK_CATEGORIES.items()
                        )
                        rows[-1] += f"CASE {fallback_cases} ELSE LOWER(TRIM(CAST(s.{qi(portuguese)} AS VARCHAR))) END) END AS {qi(source_column)}"
                    else:
                        rows.append(f"s.{qi(source_column)} AS {qi(source_column)}")
                source = f"(SELECT * FROM {qi(table)}) s"
                fallback_rows = []
                for bad, good in _OLIST_FALLBACK_CATEGORIES.items():
                    values = [
                        f"'{bad}'" if norm(column) == norm(portuguese)
                        else f"'{good}'" if norm(column) == norm(english)
                        else "NULL"
                        for column in columns.values()
                    ]
                    fallback_rows.append(
                        "SELECT " + ", ".join(f"{value} AS {qi(column)}" for value, column in zip(values, columns.values()))
                        + f" WHERE NOT EXISTS (SELECT 1 FROM {qi(table)} WHERE LOWER(TRIM(CAST({qi(portuguese)} AS VARCHAR))) = '{bad}')"
                    )
                union_sql = " UNION ALL ".join(fallback_rows)
                _replace_olist_source_table(
                    con, logical_name, clean_tables, profiles, quality,
                    "WITH cleaned AS (SELECT " + ", ".join(rows) + f" FROM {source}) "
                    f"SELECT * FROM cleaned UNION ALL {union_sql}",
                    reprofile_columns={english},
                )
            continue

        if "orders" in key:
            status = columns.get("orderstatus")
            approved = columns.get("orderapprovedat")
            carrier = columns.get("orderdeliveredcarrierdate")
            delivered = columns.get("orderdeliveredcustomerdate")
            status_expr = f"LOWER(TRIM(CAST(s.{qi(status)} AS VARCHAR)))" if status else "''"
            approved_expr = f"TRY_CAST(s.{qi(approved)} AS TIMESTAMP)" if approved else "NULL::TIMESTAMP"
            carrier_expr = f"TRY_CAST(s.{qi(carrier)} AS TIMESTAMP)" if carrier else "NULL::TIMESTAMP"
            delivered_expr = f"TRY_CAST(s.{qi(delivered)} AS TIMESTAMP)" if delivered else "NULL::TIMESTAMP"
            inverted_conditions = []
            if approved and carrier:
                inverted_conditions.append(f"({carrier_expr} IS NOT NULL AND {approved_expr} IS NOT NULL AND {carrier_expr} < {approved_expr})")
            if carrier and delivered:
                inverted_conditions.append(f"({delivered_expr} IS NOT NULL AND {carrier_expr} IS NOT NULL AND {delivered_expr} < {carrier_expr})")
            purchase = columns.get("orderpurchasetimestamp")
            if purchase:
                purchase_expr = f"TRY_CAST(s.{qi(purchase)} AS TIMESTAMP)"
                if approved:
                    inverted_conditions.append(f"({approved_expr} IS NOT NULL AND {purchase_expr} IS NOT NULL AND {approved_expr} < {purchase_expr})")
                if delivered:
                    inverted_conditions.append(f"({delivered_expr} IS NOT NULL AND {purchase_expr} IS NOT NULL AND {delivered_expr} < {purchase_expr})")
            inverted = " OR ".join(inverted_conditions) or "FALSE"
            status_conflicts = []
            if delivered:
                status_conflicts.append(f"({status_expr} IN ('canceled', 'cancelled', 'unavailable') AND ({carrier_expr} IS NOT NULL OR {delivered_expr} IS NOT NULL))")
                status_conflicts.append(f"({delivered_expr} IS NOT NULL AND {status_expr} <> '' AND {status_expr} <> 'delivered')")
                status_conflicts.append(f"({status_expr} = 'delivered' AND {delivered_expr} IS NULL)")
            status_conflict = " OR ".join(status_conflicts) or "FALSE"
            invalid = f"(({inverted}) OR ({status_conflict}))"
            clear_delivery_dates = f"(({inverted}) OR ({status_expr} IN ('canceled', 'cancelled', 'unavailable') AND ({carrier_expr} IS NOT NULL OR {delivered_expr} IS NOT NULL)) OR ({delivered_expr} IS NOT NULL AND {status_expr} <> '' AND {status_expr} <> 'delivered'))"
            order_outputs = []
            for source_column in columns.values():
                semantic = norm(source_column)
                if semantic == "hasinvaliddeliverytimestamps":
                    continue
                if semantic in {"orderdeliveredcarrierdate", "orderdeliveredcustomerdate"}:
                    order_outputs.append(f"CASE WHEN ({clear_delivery_dates}) THEN NULL ELSE TRY_CAST(s.{qi(source_column)} AS TIMESTAMP) END AS {qi(source_column)}")
                else:
                    order_outputs.append(f"s.{qi(source_column)} AS {qi(source_column)}")
            order_outputs.append(f"CAST(({invalid}) AS INTEGER) AS has_invalid_delivery_timestamps")
            _replace_olist_source_table(
                con, logical_name, clean_tables, profiles, quality,
                f"SELECT {', '.join(order_outputs)} FROM {qi(table)} s",
                reprofile_columns={
                    *([carrier] if carrier else []), *([delivered] if delivered else []),
                    "has_invalid_delivery_timestamps",
                },
            )
            continue

        if "payment" in key:
            payment_value = columns.get("paymentvalue")
            installments = columns.get("paymentinstallments")
            payment_type = columns.get("paymenttype")
            invalid_conditions = []
            if payment_value:
                invalid_conditions.append(f"TRY_CAST(s.{qi(payment_value)} AS DOUBLE) <= 0")
            if installments:
                invalid_conditions.append(f"TRY_CAST(s.{qi(installments)} AS DOUBLE) < 1")
            invalid = " OR ".join(f"COALESCE(({condition}), FALSE)" for condition in invalid_conditions) or "FALSE"
            outputs = []
            for source_column in columns.values():
                semantic = norm(source_column)
                if semantic == "haspaymentanomaly":
                    continue
                if payment_value and semantic == "paymentvalue":
                    outputs.append(f"CASE WHEN TRY_CAST(s.{qi(source_column)} AS DOUBLE) <= 0 THEN NULL ELSE TRY_CAST(s.{qi(source_column)} AS DOUBLE) END AS {qi(source_column)}")
                elif installments and semantic == "paymentinstallments":
                    outputs.append(f"CASE WHEN TRY_CAST(s.{qi(source_column)} AS DOUBLE) < 1 THEN NULL ELSE TRY_CAST(s.{qi(source_column)} AS INTEGER) END AS {qi(source_column)}")
                elif payment_type and semantic == "paymenttype":
                    value = f"LOWER(TRIM(CAST(s.{qi(source_column)} AS VARCHAR)))"
                    outputs.append(f"CASE WHEN {value} IN ('', 'not defined', 'not-defined', 'not_defined') THEN 'not_defined' ELSE {value} END AS {qi(source_column)}")
                else:
                    outputs.append(f"s.{qi(source_column)} AS {qi(source_column)}")
            outputs.append(f"CAST(({invalid}) AS INTEGER) AS has_payment_anomaly")
            _replace_olist_source_table(
                con, logical_name, clean_tables, profiles, quality,
                f"SELECT {', '.join(outputs)} FROM {qi(table)} s",
                reprofile_columns={
                    *([payment_value] if payment_value else []), *([installments] if installments else []),
                    *([payment_type] if payment_type else []), "has_payment_anomaly",
                },
            )
            continue

        if "review" in key:
            review_id = columns.get("reviewid")
            outputs = []
            for source_column in columns.values():
                if norm(source_column) in {"reviewcommenttitle", "reviewcommentmessage"}:
                    outputs.append(f"REGEXP_REPLACE(COALESCE(CAST(s.{qi(source_column)} AS VARCHAR), ''), '[\\r\\n]+', ' ', 'g') AS {qi(source_column)}")
                else:
                    outputs.append(f"s.{qi(source_column)} AS {qi(source_column)}")
            if review_id:
                sort_columns = [column for column in columns.values() if column != review_id]
                preferred = [column for column in sort_columns if norm(column) in {"reviewanswertimestamp", "reviewcreationdate"}]
                remaining = [column for column in sort_columns if column not in preferred]
                order_by = ", ".join(
                    [*(f"TRY_CAST({qi(column)} AS TIMESTAMP) DESC NULLS LAST" for column in preferred),
                     *(f"CAST({qi(column)} AS VARCHAR) ASC NULLS LAST" for column in remaining)]
                ) or qi(review_id)
                query = f"SELECT {', '.join(outputs)} FROM {qi(table)} s QUALIFY ROW_NUMBER() OVER (PARTITION BY s.{qi(review_id)} ORDER BY {order_by}) = 1"
            else:
                query = f"SELECT {', '.join(outputs)} FROM {qi(table)} s"
            _replace_olist_source_table(
                con, logical_name, clean_tables, profiles, quality, query,
                deduplicated_rows=bool(review_id), reprofile_columns=set(columns.values()),
            )
            continue

        if "customer" in key:
            postal = columns.get("customerzipcodeprefix")
            if postal:
                projections[projection_by_name["customerzipcodeprefix"]] = f"{_zip_prefix_expression(postal)} AS {qi(postal)}"
                _replace_olist_source_table(
                    con, logical_name, clean_tables, profiles, quality,
                    f"SELECT {', '.join(projections)} FROM {qi(table)} s",
                    reprofile_columns={postal},
                )


def _top20_category_gmv_share(pareto: Any) -> float | None:
    """Return category GMV share captured by the top 20% of categories."""
    import pandas as pd

    if pareto is None or pareto.empty or not {"dimension", "gmv", "top_20_percent_flag"}.issubset(pareto.columns):
        return None
    categories = pareto.loc[pareto["dimension"].astype(str).str.casefold().eq("category")]
    if categories.empty:
        return None
    values = pd.to_numeric(categories["gmv"], errors="coerce")
    total = values.sum(min_count=1)
    if pd.isna(total) or total <= 0:
        return None
    top20 = categories["top_20_percent_flag"].fillna(False).astype(bool)
    share = values.loc[top20].sum(min_count=1) / total
    if pd.isna(share) or not math.isfinite(float(share)):
        return None
    return float(share)


def _category_gmv_share_for(pareto: Any, flag_column: str) -> float | None:
    """Calculate a category revenue share from the ranked, joined category fact."""
    import pandas as pd

    if pareto is None or pareto.empty or not {"dimension", "gmv", flag_column}.issubset(pareto.columns):
        return None
    categories = pareto.loc[pareto["dimension"].astype(str).str.casefold().eq("category")]
    values = pd.to_numeric(categories["gmv"], errors="coerce")
    total = values.sum(min_count=1)
    if pd.isna(total) or total <= 0:
        return None
    share = values.loc[categories[flag_column].fillna(False).astype(bool)].sum(min_count=1) / total
    if pd.isna(share) or not math.isfinite(float(share)):
        return None
    return float(share)


def _domain_kpi_cards(kpis: dict[str, Any], currency_sym: str = "") -> list[dict[str, str]]:
    """Build display-ready business KPIs from whichever Olist measures were computed."""
    specs = [
        ("olist_eligible_orders", "Eligible orders", "Distinct non-cancelled, non-unavailable orders in the final dataset."),
        ("olist_gross_merchandise_value", "Gross merchandise value", "Eligible item price; freight is reported separately."),
        ("olist_average_order_value", "Average order value", "GMV divided by orders with positive GMV."),
        ("olist_average_delivery_days", "Average delivery time", "Average purchase-to-customer delivery time."),
        ("olist_delivery_sla_breach_rate", "Delivery SLA breach rate", "Share of orders delivered after the estimate."),
        ("olist_unique_customers", "Unique customers", "Distinct eligible customer identities."),
        ("olist_repeat_customer_rate", "Repeat customer rate", "Share of eligible customers with two or more orders."),
        ("olist_product_revenue", "Product revenue", "Item price; freight excluded."),
        ("olist_shipping_revenue", "Shipping revenue", "Freight value, shown separately from item price."),
        ("olist_freight_to_price_ratio", "Freight-to-price ratio", "Shipping revenue divided by product revenue."),
        ("olist_month_1_cohort_retention", "Month 1 cohort retention", "Average observed month-one retention."),
        ("olist_top_20pct_category_gmv_share", "Top 20% category GMV share", "GMV contribution of the highest ranked 20% of categories."),
        ("olist_top_3_category_gmv_share", "Top 3 category GMV share", "Exact share of eligible item revenue from the three highest revenue categories."),
        ("olist_top_10pct_category_gmv_share", "Top 10% category GMV share", "Exact share of eligible item revenue from the highest revenue decile of categories."),
        ("olist_high_freight_item_share", "High freight item-line rate", "Valid item lines where freight exceeds 30% of item price."),
        ("olist_reviewed_delivery_late_rate", "Late rate in reviewed orders", "Share of reviewed orders with both delivery dates that arrived late."),
        ("olist_late_delivery_review_score_gap", "Delivery review score gap", "On-time/early average review score minus late-delivery average review score."),
        ("olist_review_score_delivery_delay_correlation", "Review / delivery-delay correlation", "Pearson association; descriptive, not causal."),
    ]
    currency_keys = {
        "olist_gross_merchandise_value", "olist_average_order_value",
        "olist_historical_clv_proxy_mean", "olist_product_revenue", "olist_shipping_revenue",
    }
    percentage_keys = {
        "olist_delivery_sla_breach_rate", "olist_repeat_customer_rate",
        "olist_freight_to_price_ratio", "olist_month_1_cohort_retention",
        "olist_top_20pct_category_gmv_share",
        "olist_top_3_category_gmv_share", "olist_top_10pct_category_gmv_share",
        "olist_high_freight_item_share", "olist_reviewed_delivery_late_rate",
    }
    cards: list[dict[str, str]] = []
    for key, label, note in specs:
        value = kpis.get(key)
        if value is None:
            continue
        number = float(value)
        if key in currency_keys:
            display = f"{currency_sym} {number:,.2f}" if currency_sym else f"{number:,.2f}"
        elif key in percentage_keys:
            display = f"{number:.1%}"
        elif key.endswith("_days"):
            display = f"{number:,.1f} days"
        elif "review_score_gap" in key:
            display = f"{number:+.2f} stars"
        elif "review_average" in key:
            display = f"{number:.2f} stars"
        elif "correlation" in key:
            display = f"{number:.3f}"
        else:
            display = f"{int(number):,}"
        cards.append({"key": key, "label": label, "display": display, "note": note})
    return cards


class OlistPlugin:
    """Olist E-commerce domain plugin."""

    domain_id = "olist"
    domain_name = "Olist Brazilian E-commerce"

    # Detection patterns: required table roles -> column name substrings
    detection_patterns = {
        "orders": ["order_id", "order_purchase_timestamp", "order_status"],
        "items": ["order_id", "price", "product_id"],
        "customers": ["customer_id"],
    }

    def detect(self, clean_tables: dict[str, str], profiles: dict[str, Any]) -> bool:
        """Detect Olist schema by checking for required table/column patterns."""
        # Check for orders table
        orders = find_table(clean_tables, profiles,
                           {"order_id", "order_purchase_timestamp"}, ("order",))
        if not orders:
            return False

        # Check for items table
        items = find_table(clean_tables, profiles,
                          {"order_id", "price"}, ("orderitem", "item"))
        if not items:
            return False

        # Check for customers table
        customers = find_table(clean_tables, profiles,
                              {"customer_id"}, ("customer",))
        if not customers:
            return False

        return True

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
        """Run full Olist analysis - extracted from build_olist_analysis."""
        normalize_olist_source_tables(con, clean_tables, profiles, quality)
        orders = find_table(clean_tables, profiles, {"order_id", "order_purchase_timestamp"}, ("order",))
        if not orders:
            return self._empty_result()

        currency_sym = extract_currency_symbol(semantic_profiles)

        items = find_table(clean_tables, profiles, {"order_id", "price"}, ("orderitem", "item"))
        customers = find_table(clean_tables, profiles, {"customer_id"}, ("customer",))
        products = find_table(clean_tables, profiles, {"product_id"}, ("product",))
        sellers = find_table(clean_tables, profiles, {"seller_id"}, ("seller",))
        payments = find_table(clean_tables, profiles, {"order_id", "payment_value"}, ("payment",))
        reviews = find_table(clean_tables, profiles, {"order_id", "review_score"}, ("review",))
        translation = find_table(clean_tables, profiles, {"product_category_name", "product_category_name_english"}, ("translation",))

        # Build order-grain mart (same SQL as before)
        oid = field(orders, "order_id")
        purchase = field(orders, "order_purchase_timestamp")
        cid = field(orders, "customer_id")
        status = field(orders, "order_status")
        estimated = field(orders, "order_estimated_delivery_date")
        delivered = field(orders, "order_delivered_customer_date")

        def cast_order(source, alias, typ="TIMESTAMP"):
            return f"TRY_CAST(o.{qi(source)} AS {typ}) AS {alias}" if source else f"NULL::{typ} AS {alias}"

        fields = [f"CAST(o.{qi(oid)} AS VARCHAR) AS order_id",
                  f"CAST(o.{qi(cid)} AS VARCHAR) AS customer_id" if cid else "NULL::VARCHAR AS customer_id",
                  cast_order(status, "order_status", "VARCHAR"),
                  f"CAST(CASE WHEN LOWER(TRIM(COALESCE(CAST(o.{qi(status)} AS VARCHAR), ''))) NOT IN ('canceled','cancelled','unavailable') THEN 1 ELSE 0 END AS INTEGER) AS is_eligible_order" if status else "1::INTEGER AS is_eligible_order",
                  cast_order(purchase, "order_purchase_timestamp"),
                  cast_order(field(orders, "order_approved_at"), "order_approved_at"),
                  cast_order(field(orders, "order_delivered_carrier_date"), "order_delivered_carrier_date"),
                  cast_order(delivered, "order_delivered_customer_date"),
                  cast_order(estimated, "order_estimated_delivery_date")]

        ctes = ["orders_base AS (SELECT " + ", ".join(fields) + f" FROM {qi(orders[1])} o QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(o.{qi(oid)} AS VARCHAR) ORDER BY TRY_CAST(o.{qi(purchase)} AS TIMESTAMP) DESC NULLS LAST)=1)"]

        iorder = field(items, "order_id")
        price = field(items, "price")
        freight = field(items, "freight_value")
        iproduct = field(items, "product_id")
        iseller = field(items, "seller_id")
        pid = field(products, "product_id")
        pcat = field(products, "product_category_name")
        tcat = field(translation, "product_category_name")
        teng = field(translation, "product_category_name_english")
        sid = field(sellers, "seller_id")
        sstate = field(sellers, "seller_state")

        item_semantics = (semantic_profiles or {}).get(items[0], {}) if items else {}
        if items and not item_semantics:
            item_sample = con.execute(f"SELECT * FROM {qi(items[1])} LIMIT 5000").fetchdf()
            item_semantics = profile_dataset(item_sample, source_name=items[0]).to_dict()
        item_columns = {item.get("name"): item for item in item_semantics.get("columns", []) if isinstance(item, dict)}
        item_metric_audit = (metric_verification or {}).get(items[0]) if items else None
        item_metric_audit = item_metric_audit or ((quality or {}).get(items[0], {}) or {}).get("metric_verification")
        if isinstance(item_metric_audit, dict) and "verification" in item_metric_audit and "reportable" not in item_metric_audit:
            item_metric_audit = item_metric_audit.get("verification") or {}
        price_profile = item_columns.get(price, {})
        price_unit = price_profile.get("unit")
        price_parse_rate = price_profile.get("numeric_parse_rate")
        price_total = None
        if items and price:
            price_total = con.execute(
                f"SELECT SUM(TRY_CAST({qi(price)} AS DOUBLE)) FROM {qi(items[1])}"
            ).fetchone()[0]
        price_is_currency = price_unit == "currency" or str(price_unit or "").startswith("currency:")
        price_is_blocked_upstream = bool(
            isinstance(item_metric_audit, dict)
            and item_metric_audit.get("reportable") is False
            and item_metric_audit.get("metric_name") == price
        )
        price_verification = verify_metric(MetricEvidence(
            metric_name=str(price or "item monetary value"),
            value=float(price_total) if price_total is not None else None,
            unit=str(price_unit or "unknown"), expected_unit="currency",
            units_compatible=price_is_currency and not price_is_blocked_upstream,
            expected_numeric=True,
            numeric_parse_rate=float(price_parse_rate) if price_parse_rate is not None else None,
            numeric_parse_failure_rows=(max(0, round((1.0 - float(price_parse_rate)) * int((quality or {}).get(items[0], {}).get("raw_rows", 0) or 0))) if price_parse_rate is not None and items else 0),
            formula=f"SUM({price})" if price else None,
        )).to_dict()
        price_block_reason = "; ".join(
            item.get("message", "The item monetary source is blocked.") for item in price_verification.get("findings", [])
            if item.get("kind") == "hard_block"
        ) or None
        item_price_expr = f"TRY_CAST(i.{qi(price)} AS DOUBLE)" if price and not price_block_reason else "NULL::DOUBLE"
        item_freight_expr = f"TRY_CAST(i.{qi(freight)} AS DOUBLE)" if freight else "NULL::DOUBLE"

        if items:
            joins = [f"JOIN orders_base ob ON CAST(i.{qi(iorder)} AS VARCHAR)=ob.order_id"]
            category = "NULL::VARCHAR"
            if products and iproduct and pid:
                joins.append(f"LEFT JOIN {qi(products[1])} p ON CAST(i.{qi(iproduct)} AS VARCHAR)=CAST(p.{qi(pid)} AS VARCHAR)")
                if pcat:
                    category = f"CAST(p.{qi(pcat)} AS VARCHAR)"
                    if translation and tcat and teng:
                        joins.append(f"LEFT JOIN {qi(translation[1])} t ON CAST(p.{qi(pcat)} AS VARCHAR)=CAST(t.{qi(tcat)} AS VARCHAR)")
                        category = f"COALESCE(NULLIF(CAST(t.{qi(teng)} AS VARCHAR),''),CAST(p.{qi(pcat)} AS VARCHAR))"
            seller = "NULL::VARCHAR"
            if sellers and iseller and sid and sstate:
                joins.append(f"LEFT JOIN {qi(sellers[1])} s ON CAST(i.{qi(iseller)} AS VARCHAR)=CAST(s.{qi(sid)} AS VARCHAR)")
                seller = f"CAST(s.{qi(sstate)} AS VARCHAR)"
            stat_filter = "LOWER(COALESCE(ob.order_status,'')) NOT IN ('canceled','cancelled','unavailable')"
            ctes.append("items_by_order AS (SELECT ob.order_id, COUNT(*) AS item_count, "
                        f"SUM({item_price_expr}) AS gmv, SUM({item_freight_expr}) AS freight_value, "
                        f"string_agg(DISTINCT {category}, ', ') AS product_categories, string_agg(DISTINCT {seller}, ', ') AS seller_states "
                        f"FROM {qi(items[1])} i {' '.join(joins)} WHERE {stat_filter} GROUP BY ob.order_id)")
        else:
            ctes.append("items_by_order AS (SELECT NULL::VARCHAR order_id,NULL::BIGINT item_count,NULL::DOUBLE gmv,NULL::DOUBLE freight_value,NULL::VARCHAR product_categories,NULL::VARCHAR seller_states WHERE FALSE)")

        if payments:
            po = field(payments, "order_id")
            pv = field(payments, "payment_value")
            pt = field(payments, "payment_type")
            methods = f"string_agg(DISTINCT CAST({qi(pt)} AS VARCHAR), ', ')" if pt else "NULL::VARCHAR"
            ctes.append(f"payments_by_order AS (SELECT CAST({qi(po)} AS VARCHAR) order_id,SUM(TRY_CAST({qi(pv)} AS DOUBLE)) payment_value,{methods} payment_methods FROM {qi(payments[1])} GROUP BY CAST({qi(po)} AS VARCHAR))")
        else:
            ctes.append("payments_by_order AS (SELECT NULL::VARCHAR order_id,NULL::DOUBLE payment_value,NULL::VARCHAR payment_methods WHERE FALSE)")

        if reviews:
            ro = field(reviews, "order_id")
            rs = field(reviews, "review_score")
            ctes.append(f"reviews_by_order AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) average_review_score,COUNT(*) review_count FROM {qi(reviews[1])} GROUP BY CAST({qi(ro)} AS VARCHAR))")
        else:
            ctes.append("reviews_by_order AS (SELECT NULL::VARCHAR order_id,NULL::DOUBLE average_review_score,NULL::BIGINT review_count WHERE FALSE)")

        custkey = field(customers, "customer_id")
        unique = field(customers, "customer_unique_id")
        city = field(customers, "customer_city")
        cstate = field(customers, "customer_state")
        zipcode = field(customers, "customer_zip_code_prefix")
        if customers and custkey:
            cfields = []
            for src, alias in ((unique, "customer_unique_id"), (city, "customer_city"), (cstate, "customer_state"), (zipcode, "customer_zip_code_prefix")):
                cfields.append(f"ANY_VALUE(CAST({qi(src)} AS VARCHAR)) {alias}" if src else f"NULL::VARCHAR {alias}")
            ctes.append(f"customers_dim AS (SELECT CAST({qi(custkey)} AS VARCHAR) customer_id,{','.join(cfields)} FROM {qi(customers[1])} GROUP BY CAST({qi(custkey)} AS VARCHAR))")
        else:
            ctes.append("customers_dim AS (SELECT NULL::VARCHAR customer_id,NULL::VARCHAR customer_unique_id,NULL::VARCHAR customer_city,NULL::VARCHAR customer_state,NULL::VARCHAR customer_zip_code_prefix WHERE FALSE)")

        select = ["o.order_id", "o.customer_id", "c.customer_unique_id", "o.order_status", "o.is_eligible_order", "o.order_purchase_timestamp", "o.order_approved_at", "o.order_delivered_carrier_date", "o.order_delivered_customer_date", "o.order_estimated_delivery_date", "c.customer_city", "c.customer_state", "c.customer_zip_code_prefix", "COALESCE(i.item_count, 0)::BIGINT AS item_count", "CASE WHEN i.item_count IS NULL THEN 0 ELSE i.gmv END::DOUBLE AS gmv", "CASE WHEN i.item_count IS NULL THEN 0 ELSE i.freight_value END::DOUBLE AS freight_value", "COALESCE(NULLIF(TRIM(i.product_categories), ''), 'uncategorized') AS product_categories", "COALESCE(NULLIF(TRIM(i.seller_states), ''), 'unknown') AS seller_states", "p.payment_value", "COALESCE(NULLIF(TRIM(p.payment_methods), ''), 'unknown') AS payment_methods", "r.average_review_score", "COALESCE(r.review_count, 0)::BIGINT AS review_count",
                  "CAST(CASE WHEN LOWER(TRIM(COALESCE(o.order_status, ''))) = 'delivered' THEN 1 ELSE 0 END AS INTEGER) AS is_delivered",
                  "CAST(CASE WHEN COALESCE(r.review_count, 0) > 0 THEN 1 ELSE 0 END AS INTEGER) AS has_review",
                  "CASE WHEN o.order_delivered_customer_date IS NOT NULL THEN date_diff('day',CAST(o.order_purchase_timestamp AS DATE),CAST(o.order_delivered_customer_date AS DATE)) ELSE NULL END AS delivery_days",
                  "CASE WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL THEN date_diff('day',CAST(o.order_estimated_delivery_date AS DATE),CAST(o.order_delivered_customer_date AS DATE)) ELSE NULL END AS delivery_delay_days",
                  "CASE WHEN LOWER(TRIM(COALESCE(o.order_status, ''))) = 'delivered' AND o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL THEN CAST(o.order_delivered_customer_date>o.order_estimated_delivery_date AS INTEGER) ELSE NULL END AS sla_breach"]

        analytics_columns = [
            "order_id", "customer_id", "customer_unique_id", "order_status", "is_eligible_order",
            "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
            "order_delivered_customer_date", "order_estimated_delivery_date", "customer_city",
            "customer_state", "customer_zip_code_prefix", "item_count", "gmv", "freight_value",
            "product_categories", "seller_states", "payment_value", "payment_methods",
            "average_review_score", "review_count", "is_delivered", "has_review", "delivery_days", "delivery_delay_days", "sla_breach",
        ]

        ctes.append("order_analytics AS (SELECT " + ", ".join(select) + " FROM orders_base o LEFT JOIN customers_dim c ON o.customer_id=c.customer_id LEFT JOIN items_by_order i ON o.order_id=i.order_id LEFT JOIN payments_by_order p ON o.order_id=p.order_id LEFT JOIN reviews_by_order r ON o.order_id=r.order_id)")
        projection = ", ".join(qi(column) for column in analytics_columns)
        con.execute("CREATE OR REPLACE TEMP TABLE _olist_order_analytics AS WITH " + ", ".join(ctes) + f" SELECT {projection} FROM order_analytics")
        con.execute("CREATE OR REPLACE TEMP TABLE _olist_eligible_order_analytics AS SELECT * FROM _olist_order_analytics WHERE is_eligible_order = 1")

        # Write reproducible SQL
        (run_dir / "olist_order_analytics.sql").write_text(
            "-- Reproducible order-grain mart. Run after registering the cleaned source tables\n"
            "-- named below in the same DuckDB session. Child tables are aggregated to one row per\n"
            "-- order before joining, preventing item/payment/review fan-out.\n"
            "CREATE OR REPLACE VIEW olist_order_analytics AS WITH " + ",\n".join(ctes)
            + f"\nSELECT {projection} FROM order_analytics WHERE is_eligible_order = 1;\n",
            encoding="utf-8",
        )

        # Preserve the full lifecycle for audit while the canonical analytical CSV is eligible-order scoped.
        all_orders = run_dir / "master_orders_all.csv"
        all_orders_path = "'" + str(all_orders).replace("'", "''") + "'"
        con.execute(f"COPY (SELECT {projection} FROM _olist_order_analytics ORDER BY order_id) TO {all_orders_path} (HEADER, DELIMITER ',')")
        master = run_dir / "final_analytics_dataset.csv"
        master_path = "'" + str(master).replace("'", "''") + "'"
        con.execute(f"COPY (SELECT {projection} FROM _olist_eligible_order_analytics ORDER BY order_id) TO {master_path} (HEADER, DELIMITER ',')")

        # Core KPIs
        row = con.execute("SELECT COUNT(*),COUNT(*) FILTER(WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable')),SUM(gmv),COUNT(*) FILTER(WHERE gmv>0),AVG(delivery_days) FILTER(WHERE delivery_days IS NOT NULL),COUNT(*) FILTER(WHERE sla_breach IS NOT NULL),SUM(sla_breach) FROM _olist_order_analytics").fetchone()
        total_gmv = float(row[2]) if row[2] is not None else None
        cancelled_orders = max(0, int(row[0] or 0) - int(row[1] or 0))
        kpis = {
            "olist_total_orders": int(row[0] or 0),
            "olist_eligible_orders": int(row[1] or 0),
            "olist_cancelled_orders": cancelled_orders,
            "olist_gross_merchandise_value": total_gmv,
            "olist_average_order_value": total_gmv / int(row[3]) if total_gmv is not None and int(row[3] or 0) else None,
            "olist_average_delivery_days": float(row[4]) if row[4] is not None else None,
            "olist_delivery_sla_breach_rate": float(row[6] or 0) / int(row[5]) if int(row[5] or 0) else None
        }

        import pandas as pd
        frames = {}
        warnings = []
        analysis_notes = []
        correlations = []

        # Customer counts/cohorts remain available if only monetary verification fails.
        if cid:
            cx = "COALESCE(NULLIF(customer_unique_id,''),customer_id)"
            if not price_block_reason:
                rfm_base = con.execute(f"""WITH cr AS (
                    SELECT {cx} customer_key, MAX(CAST(order_purchase_timestamp AS DATE)) last_purchase_date,
                           COUNT(DISTINCT order_id) frequency, SUM(COALESCE(gmv,0)) historical_clv_proxy
                    FROM _olist_order_analytics
                    WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable')
                      AND {cx} IS NOT NULL GROUP BY 1
                ), with_recency AS (
                    SELECT customer_key, MAX(last_purchase_date) OVER() dataset_as_of,
                           date_diff('day',last_purchase_date,MAX(last_purchase_date) OVER()) recency_days,
                           frequency, historical_clv_proxy
                    FROM cr
                ) SELECT customer_key,dataset_as_of,recency_days,frequency,historical_clv_proxy
                  FROM with_recency ORDER BY historical_clv_proxy DESC""").fetchdf()
                frames["rfm"] = score_rfm_quantiles(rfm_base)
                frames["rfm"].to_csv(run_dir / "customer_rfm.csv", index=False, encoding="utf-8-sig")
                if not frames["rfm"].empty:
                    kpis["olist_historical_clv_proxy_mean"] = float(frames["rfm"].historical_clv_proxy.fillna(0).mean())
            else:
                warnings.append(f"Customer monetary/RFM analysis was suppressed: {price_block_reason}")
            customer_counts = con.execute(f"WITH c AS (SELECT {cx} customer_key,COUNT(DISTINCT order_id) n FROM _olist_order_analytics WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable') AND {cx} IS NOT NULL GROUP BY 1) SELECT COUNT(*),COUNT(*) FILTER(WHERE n>=2) FROM c").fetchone()
            kpis["olist_unique_customers"] = int(customer_counts[0] or 0)
            kpis["olist_repeat_customers"] = int(customer_counts[1] or 0)
            kpis["olist_repeat_customer_rate"] = int(customer_counts[1]) / int(customer_counts[0]) if int(customer_counts[0] or 0) else None
            cohort_long = con.execute(f"""WITH activity AS (
                SELECT {cx} customer_key,date_trunc('month',order_purchase_timestamp)::DATE activity_month
                FROM _olist_order_analytics
                WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable')
                  AND {cx} IS NOT NULL GROUP BY 1,2
            ), first_purchase AS (
                SELECT customer_key,MIN(activity_month) cohort_month FROM activity GROUP BY 1
            ), cohort_activity AS (
                SELECT f.cohort_month,a.activity_month,
                       date_diff('month',f.cohort_month,a.activity_month)::INTEGER month_index,
                       COUNT(DISTINCT a.customer_key) active_customers
                FROM activity a JOIN first_purchase f USING(customer_key)
                WHERE date_diff('month',f.cohort_month,a.activity_month) BETWEEN 0 AND 11
                GROUP BY 1,2,3
            ), cohort_sizes AS (
                SELECT cohort_month,COUNT(*) cohort_size FROM first_purchase GROUP BY 1
            )
            SELECT strftime(c.cohort_month,'%Y-%m') cohort_month,c.month_index,
                   c.active_customers,s.cohort_size,
                   c.active_customers::DOUBLE/NULLIF(s.cohort_size,0) retention_rate
            FROM cohort_activity c JOIN cohort_sizes s USING(cohort_month)
            ORDER BY c.cohort_month,c.month_index""").fetchdf()
            if not cohort_long.empty:
                frames["cohort_long"] = cohort_long
                retention = cohort_long.pivot(index="cohort_month", columns="month_index", values="retention_rate")
                retention.columns = [f"month_{int(column)}" for column in retention.columns]
                frames["cohort"] = retention.reset_index()
                frames["cohort"].to_csv(run_dir / "cohort_retention.csv", index=False, encoding="utf-8-sig")
                m1 = cohort_long.loc[cohort_long.month_index.eq(1), "retention_rate"]
                kpis["olist_month_1_cohort_retention"] = float(m1.mean()) if not m1.empty else None
        else:
            warnings.append("Customer ID missing: repeat-customer rate and RFM were skipped.")

        # Monthly revenue with boundary detection
        if items:
            frames["monthly"] = con.execute("""WITH month_totals AS (
                SELECT strftime(date_trunc('month',order_purchase_timestamp),'%Y-%m') AS revenue_month,
                       SUM(gmv) AS gmv, COUNT(DISTINCT order_id) AS orders
                FROM _olist_order_analytics
                WHERE gmv IS NOT NULL AND LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable')
                GROUP BY 1
            ) SELECT * FROM month_totals ORDER BY revenue_month""").fetchdf()
            monthly = frames["monthly"]
            if not monthly.empty:
                monthly["_period"] = pd.PeriodIndex(monthly["revenue_month"], freq="M")
                full_periods = pd.period_range(monthly["_period"].min(), monthly["_period"].max(), freq="M")
                monthly = monthly.set_index("_period").reindex(full_periods)
                monthly.index.name = "_period"
                monthly["revenue_month"] = monthly.index.astype(str)
                monthly[["gmv", "orders"]] = monthly[["gmv", "orders"]].fillna(0)
                first_date, last_date = con.execute(
                    "SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp) FROM _olist_order_analytics"
                ).fetchone()
                partial = pd.Series(False, index=monthly.index)
                calendar_partial = pd.Series(False, index=monthly.index)
                reasons = pd.Series("", index=monthly.index, dtype="object")
                flags, cutoff_reasons = detect_boundary_cutoffs(
                    monthly["revenue_month"], monthly["orders"], threshold=0.15,
                    baseline_periods=6, baseline_median=True, trailing_only=False,
                )
                for position, (flagged, reason) in enumerate(zip(flags, cutoff_reasons)):
                    if flagged:
                        partial.iloc[position] = True
                        reasons.iloc[position] = reason
                if first_date is not None and pd.Timestamp(first_date).day > 3:
                    partial.iloc[0] = True
                    calendar_partial.iloc[0] = True
                    reasons.iloc[0] = (str(reasons.iloc[0]) + "; " if reasons.iloc[0] else "") + "First calendar month is partial."
                if last_date is not None and pd.Timestamp(last_date).day < pd.Timestamp(last_date).days_in_month - 2:
                    partial.iloc[-1] = True
                    calendar_partial.iloc[-1] = True
                    reasons.iloc[-1] = (str(reasons.iloc[-1]) + "; " if reasons.iloc[-1] else "") + "Last calendar month is partial."
                    # Low-volume periods immediately preceding a partial final
                    # month are also cutoff periods, not completed sparse months.
                    position = len(monthly) - 2
                    while position >= 0 and flags[position]:
                        partial.iloc[position] = True
                        calendar_partial.iloc[position] = True
                        reasons.iloc[position] = (
                            (str(reasons.iloc[position]) + "; ") if reasons.iloc[position] else ""
                        ) + "Low-volume tail precedes the partial final calendar month."
                        position -= 1
                monthly["partial"] = partial
                sparse = reasons.str.contains(r"Volume |No eligible orders", regex=True)
                monthly["period_status"] = "Complete"
                monthly.loc[partial, "period_status"] = "Incomplete / Cutoff Period"
                monthly.loc[partial & sparse & ~calendar_partial, "period_status"] = "Sparse / Cutoff Period"
                monthly["cutoff_reason"] = reasons
                monthly["excluded_from_growth"] = partial
                monthly["excluded_from_anomaly"] = partial
                monthly["prior_month_gmv"] = monthly["gmv"].shift(1)
                eligible = ~partial & monthly["orders"].gt(0)
                monthly["excluded_from_growth"] = ~eligible
                monthly["excluded_from_anomaly"] = ~eligible
                no_observations = monthly["orders"].eq(0) & ~partial
                monthly.loc[no_observations, "period_status"] = "No observations"
                monthly.loc[no_observations, "cutoff_reason"] = "No eligible orders were recorded in this period."
                monthly["mom_growth_pct"] = (monthly["gmv"].pct_change(fill_method=None) * 100).where(
                    eligible & eligible.shift(1, fill_value=False)
                )
                monthly["yoy_growth_pct"] = (monthly["gmv"].pct_change(periods=12, fill_method=None) * 100).where(
                    eligible & eligible.shift(12, fill_value=False)
                )
                frames["monthly"] = monthly.reset_index(drop=True)
            frames["monthly"].to_csv(run_dir / "monthly_revenue.csv", index=False, encoding="utf-8-sig")

        # Distribution summaries
        metric_columns = ["gmv", "freight_value", "payment_value", "average_review_score",
                          "delivery_days", "delivery_delay_days", "item_count"]
        advanced_rows = []
        for metric in metric_columns:
            stats = con.execute(
                f"SELECT COUNT({qi(metric)}), AVG(TRY_CAST({qi(metric)} AS DOUBLE)), "
                f"MEDIAN(TRY_CAST({qi(metric)} AS DOUBLE)), "
                f"QUANTILE_CONT(TRY_CAST({qi(metric)} AS DOUBLE), 0.25), "
                f"QUANTILE_CONT(TRY_CAST({qi(metric)} AS DOUBLE), 0.75), "
                f"MIN(TRY_CAST({qi(metric)} AS DOUBLE)), MAX(TRY_CAST({qi(metric)} AS DOUBLE)) "
                f"FROM _olist_order_analytics WHERE {qi(metric)} IS NOT NULL"
            ).fetchone()
            if stats[0]:
                advanced_rows.append({"metric": metric, "n": int(stats[0]), "mean": stats[1],
                                      "median": stats[2], "q1": stats[3], "q3": stats[4],
                                      "iqr": (stats[4] - stats[3]) if stats[3] is not None and stats[4] is not None else None,
                                      "min": stats[5], "max": stats[6]})
        frames["advanced_metrics"] = pd.DataFrame(advanced_rows)
        frames["advanced_metrics"].to_csv(run_dir / "advanced_metrics.csv", index=False, encoding="utf-8-sig")

        frames["sla"] = con.execute("SELECT CASE WHEN delivery_delay_days < -7 THEN 'More than 7 days early' WHEN delivery_delay_days<0 THEN '1-7 days early' WHEN delivery_delay_days=0 THEN 'On estimated date' WHEN delivery_delay_days<=7 THEN '1-7 days late' ELSE 'More than 7 days late' END delivery_bucket,COUNT(*) orders,ROUND(AVG(delivery_delay_days),2) average_delay_days FROM _olist_order_analytics WHERE delivery_delay_days IS NOT NULL GROUP BY 1 ORDER BY 1").fetchdf()
        frames["sla"].to_csv(run_dir / "delivery_sla_analysis.csv", index=False, encoding="utf-8-sig")

        # Category analysis
        if items and products and pcat and iproduct and pid:
            cat = f"CAST(p.{qi(pcat)} AS VARCHAR)"
            joins = [f"JOIN {qi(products[1])} p ON CAST(i.{qi(iproduct)} AS VARCHAR)=CAST(p.{qi(pid)} AS VARCHAR)"]
            if translation and tcat and teng:
                joins.append(f"LEFT JOIN {qi(translation[1])} t ON CAST(p.{qi(pcat)} AS VARCHAR)=CAST(t.{qi(tcat)} AS VARCHAR)")
                cat = f"COALESCE(NULLIF(CAST(t.{qi(teng)} AS VARCHAR),''),CAST(p.{qi(pcat)} AS VARCHAR))"
            joins.insert(0, f"JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR)")
            status_where = f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
            freight_sum = f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE))" if freight else "NULL::DOUBLE"
            frames["category"] = con.execute(f"SELECT COALESCE(NULLIF({cat},''),'Uncategorized') category,COUNT(*) order_items,COUNT(DISTINCT i.{qi(iorder)}) orders,SUM({item_price_expr}) gmv,{freight_sum} freight_value FROM {qi(items[1])} i {' '.join(joins)} WHERE {status_where} GROUP BY 1 ORDER BY gmv DESC").fetchdf()
            frames["category"]["category"] = frames["category"]["category"].map(_humanize_category_slug)
            frames["category"].to_csv(run_dir / "category_revenue.csv", index=False, encoding="utf-8-sig")

            # Category performance with review scores
            review_join = ""
            review_value = "NULL::DOUBLE"
            if reviews and field(reviews, "review_score"):
                ro, rs = field(reviews, "order_id"), field(reviews, "review_score")
                review_join = (f"LEFT JOIN (SELECT CAST({qi(ro)} AS VARCHAR) order_id, "
                               f"AVG(TRY_CAST({qi(rs)} AS DOUBLE)) average_review_score FROM {qi(reviews[1])} "
                               f"GROUP BY 1) r ON CAST(i.{qi(iorder)} AS VARCHAR)=r.order_id")
                review_value = "AVG(r.average_review_score)"
            category_item_sql = (
                f"WITH item_category AS (SELECT CAST(i.{qi(iorder)} AS VARCHAR) order_id, "
                f"COALESCE(NULLIF({cat},''),'Uncategorized') category, COUNT(*) order_items, "
                f"SUM({item_price_expr}) product_revenue, "
                f"{freight_sum} shipping_revenue, {review_value} average_review_score "
                f"FROM {qi(items[1])} i {' '.join(joins)} "
                f"{review_join} WHERE {status_where} GROUP BY 1,2) "
                f"SELECT category,SUM(order_items) order_items,COUNT(*) order_volume, "
                f"SUM(product_revenue) gmv,SUM(shipping_revenue) shipping_revenue, "
                f"AVG(average_review_score) average_review_score FROM item_category GROUP BY 1"
            )
            frames["category_performance"] = con.execute(category_item_sql).fetchdf()
            frames["category_performance"]["category"] = frames["category_performance"]["category"].map(_humanize_category_slug)
            for measure in ("gmv", "order_volume", "average_review_score"):
                values = pd.to_numeric(frames["category_performance"][measure], errors="coerce")
                frames["category_performance"][f"top10_{measure}"] = values.rank(method="first", ascending=False).le(10)
                frames["category_performance"][f"bottom10_{measure}"] = values.rank(method="first", ascending=True).le(10)
            frames["category_performance"] = frames["category_performance"].sort_values("gmv", ascending=False)
            frames["category_performance"].to_csv(run_dir / "category_performance.csv", index=False, encoding="utf-8-sig")
        else:
            warnings.append("Product/category fields missing: category revenue was skipped.")

        # Pareto analysis
        pareto_parts = []

        def add_pareto(dimension, label, frame):
            if frame is None or frame.empty or "gmv" not in frame:
                return
            part = frame[[label, "gmv"]].copy().rename(columns={label: "entity"})
            part["gmv"] = pd.to_numeric(part["gmv"], errors="coerce")
            part = part.dropna(subset=["gmv"]).sort_values(
                ["gmv", "entity"], ascending=[False, True], kind="mergesort"
            ).reset_index(drop=True)
            total = float(part["gmv"].sum())
            if part.empty or total <= 0:
                return
            part["dimension"] = dimension
            part["rank"] = range(1, len(part) + 1)
            part["entity_count"] = len(part)
            part["revenue_share_pct"] = part["gmv"] / total * 100
            part["cumulative_revenue_share_pct"] = part["revenue_share_pct"].cumsum()
            part["cumulative_entity_share_pct"] = part["rank"] / len(part) * 100
            part["top_20_percent_flag"] = part["rank"] <= max(1, math.ceil(len(part) * 0.2))
            part["top_10_percent_flag"] = part["rank"] <= max(1, math.ceil(len(part) * 0.1))
            part["top_3_flag"] = part["rank"] <= min(3, len(part))
            part["pareto_80pct_revenue_flag"] = (part["cumulative_revenue_share_pct"] - part["revenue_share_pct"]) < 80
            pareto_parts.append(part[["dimension", "entity", "rank", "entity_count", "gmv",
                                      "revenue_share_pct", "cumulative_revenue_share_pct",
                                      "cumulative_entity_share_pct", "top_3_flag", "top_10_percent_flag",
                                      "top_20_percent_flag",
                                      "pareto_80pct_revenue_flag"]])

        add_pareto("category", "category", frames.get("category"))
        if items and iproduct:
            product_status_where = (
                f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) "
                "NOT IN ('canceled','cancelled','unavailable')"
                if status else "TRUE"
            )
            product_rows = con.execute(
                f"SELECT CAST(i.{qi(iproduct)} AS VARCHAR) product_id, "
                f"SUM({item_price_expr}) gmv, COUNT(*)::BIGINT units_sold, "
                f"COUNT(DISTINCT CAST(i.{qi(iorder)} AS VARCHAR))::BIGINT order_count "
                f"FROM {qi(items[1])} i JOIN {qi(orders[1])} o "
                f"ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR) "
                f"WHERE {product_status_where} "
                f"AND i.{qi(iproduct)} IS NOT NULL "
                f"AND TRIM(CAST(i.{qi(iproduct)} AS VARCHAR)) <> '' "
                f"GROUP BY 1"
            ).fetchdf()
            if products and pid and pcat:
                category_join = ""
                category_value = f"NULLIF(CAST(p.{qi(pcat)} AS VARCHAR),'')"
                if translation and tcat and teng:
                    category_join = (
                        f" LEFT JOIN (SELECT CAST({qi(tcat)} AS VARCHAR) category_key, "
                        f"MIN(NULLIF(CAST({qi(teng)} AS VARCHAR),'')) category_english "
                        f"FROM {qi(translation[1])} GROUP BY 1) t "
                        f"ON CAST(p.{qi(pcat)} AS VARCHAR)=t.category_key"
                    )
                    category_value = f"COALESCE(NULLIF(t.category_english,''),{category_value})"
                product_categories = con.execute(
                    f"SELECT CAST(p.{qi(pid)} AS VARCHAR) product_id, "
                    f"MIN(COALESCE({category_value},'Uncategorized')) product_category_name_english "
                    f"FROM {qi(products[1])} p{category_join} "
                    f"GROUP BY CAST(p.{qi(pid)} AS VARCHAR)"
                ).fetchdf()
                product_rows = product_rows.merge(product_categories, on="product_id", how="left", validate="one_to_one")
                product_rows["product_category_name_english"] = product_rows["product_category_name_english"].fillna("Uncategorized")
            add_pareto("product", "product_id", product_rows)
            if price and not price_block_reason and not product_rows.empty:
                product_rows["gmv"] = pd.to_numeric(product_rows["gmv"], errors="coerce")
                product_rows = product_rows.dropna(subset=["product_id", "gmv"]).sort_values(
                    ["gmv", "product_id"], ascending=[False, True], kind="mergesort",
                ).reset_index(drop=True)
                merchandise_total = float(product_rows["gmv"].sum())
                if merchandise_total > 0:
                    product_revenue = pd.DataFrame({
                        "product_id": product_rows["product_id"].astype("string"),
                        "product_category_name_english": product_rows.get("product_category_name_english", pd.Series("Uncategorized", index=product_rows.index)).astype("string"),
                        "total_revenue": product_rows["gmv"].round(2),
                        "units_sold": pd.to_numeric(product_rows["units_sold"], errors="coerce").fillna(0).astype("int64"),
                        "order_count": pd.to_numeric(product_rows["order_count"], errors="coerce").fillna(0).astype("int64"),
                    })
                    product_revenue["revenue_share_pct"] = product_revenue["total_revenue"] / merchandise_total * 100
                    product_revenue["cumulative_pareto_pct"] = product_revenue["revenue_share_pct"].cumsum()
                    product_revenue.to_csv(run_dir / "product_revenue.csv", index=False, encoding="utf-8-sig")
        frames["pareto"] = pd.concat(pareto_parts, ignore_index=True) if pareto_parts else pd.DataFrame()
        frames["pareto"].to_csv(run_dir / "pareto_analysis.csv", index=False, encoding="utf-8-sig")
        kpis["olist_top_3_category_gmv_share"] = _category_gmv_share_for(frames["pareto"], "top_3_flag")
        kpis["olist_top_10pct_category_gmv_share"] = _category_gmv_share_for(frames["pareto"], "top_10_percent_flag")

        # Payment analysis
        if payments and field(payments, "payment_type"):
            po = field(payments, "order_id")
            pv = field(payments, "payment_value")
            pt = field(payments, "payment_type")
            frames["payment"] = con.execute(f"SELECT CAST({qi(pt)} AS VARCHAR) payment_type,COUNT(*) payment_transactions,COUNT(DISTINCT CAST({qi(po)} AS VARCHAR)) orders,SUM(TRY_CAST({qi(pv)} AS DOUBLE)) payment_value,SUM(TRY_CAST({qi(pv)} AS DOUBLE))/NULLIF(COUNT(DISTINCT CAST({qi(po)} AS VARCHAR)),0) average_value_per_order FROM {qi(payments[1])} GROUP BY 1 ORDER BY payment_value DESC").fetchdf()
            frames["payment"].to_csv(run_dir / "payment_method_breakdown.csv", index=False, encoding="utf-8-sig")

        # Geographic analysis
        if items and sellers and customers and sstate and iseller and sid and cstate and custkey and cid:
            status_where = f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
            freight_sum = f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE))" if freight else "NULL::DOUBLE"
            frames["geo"] = con.execute(f"SELECT CAST(s.{qi(sstate)} AS VARCHAR) seller_state,CAST(c.{qi(cstate)} AS VARCHAR) customer_state,COUNT(*) order_items,COUNT(DISTINCT o.{qi(oid)}) orders,{freight_sum} freight_value,AVG(a.delivery_delay_days) average_delivery_delay_days FROM {qi(items[1])} i JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR) JOIN {qi(sellers[1])} s ON CAST(i.{qi(iseller)} AS VARCHAR)=CAST(s.{qi(sid)} AS VARCHAR) JOIN {qi(customers[1])} c ON CAST(o.{qi(cid)} AS VARCHAR)=CAST(c.{qi(custkey)} AS VARCHAR) LEFT JOIN _olist_order_analytics a ON CAST(o.{qi(oid)} AS VARCHAR)=a.order_id WHERE {status_where} AND s.{qi(sstate)} IS NOT NULL AND c.{qi(cstate)} IS NOT NULL GROUP BY 1,2 ORDER BY freight_value DESC").fetchdf()
            frames["geo"].to_csv(run_dir / "geographic_freight_delivery.csv", index=False, encoding="utf-8-sig")
        else:
            warnings.append("Seller/customer state fields missing: geographic freight analysis was skipped.")

        # Freight economics
        if items and customers and cstate and custkey and cid and price and freight and not price_block_reason:
            status_where = f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
            frames["freight_state"] = con.execute(
                f"SELECT CAST(c.{qi(cstate)} AS VARCHAR) customer_state,COUNT(DISTINCT i.{qi(iorder)}) orders,"
                f"SUM({item_price_expr}) product_revenue,"
                f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE)) shipping_revenue,"
                f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE))/NULLIF(SUM({item_price_expr}),0) freight_to_price_ratio "
                f"FROM {qi(items[1])} i JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR) "
                f"JOIN {qi(customers[1])} c ON CAST(o.{qi(cid)} AS VARCHAR)=CAST(c.{qi(custkey)} AS VARCHAR) "
                f"WHERE {status_where} AND c.{qi(cstate)} IS NOT NULL GROUP BY 1 ORDER BY freight_to_price_ratio DESC"
            ).fetchdf()
            frames["freight_state"].to_csv(run_dir / "freight_economics_by_state.csv", index=False, encoding="utf-8-sig")
            totals = con.execute("SELECT SUM(gmv),SUM(freight_value) FROM _olist_order_analytics WHERE gmv IS NOT NULL").fetchone()
            product_total, freight_total = float(totals[0] or 0), float(totals[1] or 0)
            kpis["olist_product_revenue"] = product_total
            kpis["olist_shipping_revenue"] = freight_total
            kpis["olist_freight_to_price_ratio"] = freight_total / product_total if product_total else None
        else:
            warnings.append("Customer state, item price, or freight fields missing: state-level freight economics was skipped.")

        if items and price and freight and not price_block_reason:
            item_status_where = f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
            item_join = f"JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR)"
            product_projection = f"CAST(i.{qi(iproduct)} AS VARCHAR)" if iproduct else "NULL::VARCHAR"
            freight_stats = con.execute(
                f"WITH item_economics AS (SELECT {item_price_expr} item_price, "
                f"TRY_CAST(i.{qi(freight)} AS DOUBLE) item_freight, {product_projection} product_id "
                f"FROM {qi(items[1])} i {item_join} WHERE {item_status_where}) "
                "SELECT COUNT(*) FILTER (WHERE item_freight > 0.30 * item_price)::BIGINT flagged_lines, "
                "COUNT(*)::BIGINT valid_lines, COUNT(DISTINCT product_id) FILTER (WHERE item_freight > 0.30 * item_price)::BIGINT affected_products "
                "FROM item_economics WHERE item_price > 0 AND item_freight >= 0"
            ).fetchone()
            flagged_lines, valid_lines, affected_products = (int(value or 0) for value in freight_stats)
            kpis["olist_high_freight_item_count"] = flagged_lines
            kpis["olist_high_freight_valid_item_count"] = valid_lines
            kpis["olist_high_freight_affected_product_count"] = affected_products
            kpis["olist_high_freight_item_share"] = flagged_lines / valid_lines if valid_lines else None
            if iproduct:
                frames["freight_anomalies"] = con.execute(
                    f"WITH item_economics AS (SELECT {product_projection} product_id, "
                    f"{item_price_expr} item_price, TRY_CAST(i.{qi(freight)} AS DOUBLE) item_freight "
                    f"FROM {qi(items[1])} i {item_join} WHERE {item_status_where}) "
                    "SELECT product_id, COUNT(*)::BIGINT valid_item_lines, "
                    "COUNT(*) FILTER (WHERE item_freight > 0.30 * item_price)::BIGINT high_freight_lines, "
                    "AVG(item_freight / NULLIF(item_price, 0)) AS average_freight_to_price_ratio "
                    "FROM item_economics WHERE item_price > 0 AND item_freight >= 0 "
                    "GROUP BY 1 HAVING COUNT(*) FILTER (WHERE item_freight > 0.30 * item_price) > 0 "
                    "ORDER BY high_freight_lines DESC, average_freight_to_price_ratio DESC LIMIT 100"
                ).fetchdf()
                frames["freight_anomalies"].to_csv(run_dir / "freight_price_anomalies.csv", index=False, encoding="utf-8-sig")

        # Review analysis
        if reviews:
            ro = field(reviews, "order_id")
            rs = field(reviews, "review_score")
            frames["review"] = con.execute(f"WITH r AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) review_score FROM {qi(reviews[1])} GROUP BY 1) SELECT r.review_score,COUNT(*) orders,AVG(a.delivery_delay_days) avg_delivery_delay_days,AVG(a.sla_breach) late_rate,AVG(a.delivery_days) average_delivery_days FROM r JOIN _olist_order_analytics a USING(order_id) WHERE a.delivery_delay_days IS NOT NULL AND r.review_score IS NOT NULL GROUP BY 1 ORDER BY 1").fetchdf()
            frames["review"].to_csv(run_dir / "review_delay_analysis.csv", index=False, encoding="utf-8-sig")
            frames["delivery_review"] = con.execute(
                f"WITH r AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) review_score "
                f"FROM {qi(reviews[1])} GROUP BY 1) SELECT CASE WHEN a.sla_breach=1 THEN 'Late Delivery' "
                f"ELSE 'On Time' END delivery_status,COUNT(*) orders,AVG(r.review_score) average_review_score,"
                f"AVG(a.delivery_delay_days) average_delivery_delay_days,AVG(a.sla_breach) late_rate "
                f"FROM r JOIN _olist_order_analytics a USING(order_id) WHERE a.sla_breach IS NOT NULL "
                f"AND r.review_score IS NOT NULL GROUP BY 1 ORDER BY delivery_status"
            ).fetchdf()
            if not frames["delivery_review"].empty:
                frames["delivery_review"]["review_score_delta_vs_on_time"] = (
                    frames["delivery_review"]["average_review_score"]
                    - float(frames["delivery_review"].loc[frames["delivery_review"].delivery_status.eq("On Time"), "average_review_score"].iloc[0])
                    if frames["delivery_review"].delivery_status.eq("On Time").any() else None
                )
                delivery_reviews = frames["delivery_review"]
                late_mask = delivery_reviews["delivery_status"].eq("Late Delivery")
                on_time_mask = delivery_reviews["delivery_status"].eq("On Time")
                late_count = int(delivery_reviews.loc[late_mask, "orders"].sum())
                reviewed_delivery_count = int(delivery_reviews["orders"].sum())
                kpis["olist_reviewed_delivery_late_count"] = late_count
                kpis["olist_reviewed_delivery_order_count"] = reviewed_delivery_count
                kpis["olist_reviewed_delivery_late_rate"] = late_count / reviewed_delivery_count if reviewed_delivery_count else None
                if late_mask.any():
                    kpis["olist_late_delivery_review_average"] = float(delivery_reviews.loc[late_mask, "average_review_score"].iloc[0])
                if on_time_mask.any():
                    kpis["olist_on_time_delivery_review_average"] = float(delivery_reviews.loc[on_time_mask, "average_review_score"].iloc[0])
                if late_mask.any() and on_time_mask.any():
                    kpis["olist_late_delivery_review_score_gap"] = (
                        kpis["olist_on_time_delivery_review_average"] - kpis["olist_late_delivery_review_average"]
                    )
            frames["delivery_review"].to_csv(run_dir / "delivery_review_impact.csv", index=False, encoding="utf-8-sig")
            corr, paired_rows = con.execute(f"WITH r AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) review_score FROM {qi(reviews[1])} GROUP BY 1) SELECT CORR(r.review_score,a.delivery_delay_days),COUNT(*) FROM r JOIN _olist_order_analytics a USING(order_id) WHERE r.review_score IS NOT NULL AND a.delivery_delay_days IS NOT NULL").fetchone()
            kpis["olist_review_score_delivery_delay_correlation"] = float(corr) if corr is not None else None
            if corr is not None:
                correlations.append({"x": "review_score", "y": "delivery_delay_days", "pearson_r": float(corr), "paired_rows": int(paired_rows or 0), "source": "Olist order-level review/delivery join"})
                analysis_notes.append(f"Review score / delivery-delay Pearson correlation: {float(corr):.3f} (descriptive association, not causation).")
        else:
            warnings.append("Review score missing: review/delivery analysis was skipped.")

        if frames.get("review") is not None and not frames["review"].empty:
            review_kpi = frames["review"].copy()
            score = pd.to_numeric(review_kpi["review_score"], errors="coerce")
            bins = [0.99, 1.99, 2.99, 3.99, 4.99, 5.01]
            labels = ["1.0–1.9", "2.0–2.9", "3.0–3.9", "4.0–4.9", "5.0"]
            review_kpi["review_score_bucket"] = pd.cut(score, bins=bins, labels=labels, include_lowest=True)
            review_kpi["orders"] = pd.to_numeric(review_kpi["orders"], errors="coerce").fillna(0)
            grouped_review = []
            for bucket, group in review_kpi.dropna(subset=["review_score_bucket"]).groupby("review_score_bucket", observed=True, sort=True):
                weights = pd.to_numeric(group["orders"], errors="coerce").fillna(0)
                total_orders = float(weights.sum())
                bucket_row = {"review_score": str(bucket), "review_score_bucket": str(bucket), "orders": int(total_orders)}
                for column in ("avg_delivery_delay_days", "late_rate", "average_delivery_days", "review_score"):
                    values = pd.to_numeric(group[column], errors="coerce")
                    valid = values.notna() & weights.gt(0)
                    denominator = float(weights[valid].sum())
                    bucket_row[column if column != "review_score" else "average_review_score"] = (
                        float((values[valid] * weights[valid]).sum() / denominator) if denominator else None
                    )
                bucket_row["late_rate_pct"] = bucket_row["late_rate"] * 100 if bucket_row.get("late_rate") is not None else None
                grouped_review.append(bucket_row)
            review_kpi = pd.DataFrame(grouped_review)
            review_kpi.to_csv(run_dir / "review_score_delay_buckets.csv", index=False, encoding="utf-8-sig")
        if frames.get("delivery_review") is not None and not frames["delivery_review"].empty:
            frames["delivery_review"].to_csv(run_dir / "late_delivery_vs_review.csv", index=False, encoding="utf-8-sig")

        # Domain quality audit
        dq_rows = []

        def add_dq(rule, source_table, source_column, flagged, denominator, action, examples=""):
            dq_rows.append({"rule": rule, "source_table": source_table, "source_column": source_column,
                            "flagged_count": int(flagged or 0), "rows_checked": int(denominator or 0),
                            "action": action, "sample_keys": examples})

        for source_name, details in (quality or {}).items():
            add_dq("blank_rows_removed", source_name, "*", details.get("empty_rows_removed", 0),
                   details.get("raw_rows", 0), "Removed rows that were blank across all columns.")
            add_dq("exact_duplicate_rows_removed", source_name, "*", details.get("duplicate_rows_removed", 0),
                   details.get("raw_rows", 0), "Removed exact duplicate rows; source values otherwise retained.")
        for item in (outlier_summary or {}).get("columns", []):
            add_dq("iqr_outlier_values_flagged", item.get("table", ""), item.get("column", ""),
                   item.get("flagged_rows", 0),
                   item.get("rows_checked", item.get("non_null_values", item.get("rows", 0))),
                   "Flagged by Tukey 1.5×IQR; retained, not capped or dropped.")

        def mart_rule(rule, column, condition, action):
            count, total = con.execute(
                f"SELECT COUNT(*) FILTER (WHERE {condition}), COUNT(*) FROM _olist_order_analytics"
            ).fetchone()
            examples = con.execute(
                f"SELECT order_id FROM _olist_order_analytics WHERE {condition} ORDER BY order_id LIMIT 5"
            ).fetchall()
            add_dq(rule, "_olist_order_analytics", column, count, total, action,
                   json.dumps([str(row[0]) for row in examples]))

        lifecycle_pairs = (
            ("order_purchase_timestamp", "order_approved_at"),
            ("order_approved_at", "order_delivered_carrier_date"),
            ("order_delivered_carrier_date", "order_delivered_customer_date"),
        )
        lifecycle_flags = []
        for earlier, later in lifecycle_pairs:
            violations = con.execute(
                f"SELECT order_id, CAST({qi(earlier)} AS VARCHAR), CAST({qi(later)} AS VARCHAR) "
                f"FROM _olist_order_analytics WHERE {qi(earlier)} IS NOT NULL AND {qi(later)} IS NOT NULL "
                f"AND {qi(later)} < {qi(earlier)} ORDER BY order_id"
            ).fetchall()
            lifecycle_flags.extend(
                ("_olist_order_analytics", str(order_id), f"{earlier} <= {later}",
                 json.dumps({earlier: earlier_value, later: later_value}, ensure_ascii=False))
                for order_id, earlier_value, later_value in violations
            )
            add_dq(f"lifecycle_order_{earlier}_before_{later}", "_olist_order_analytics", f"{earlier}/{later}",
                   len(violations), int(kpis.get("olist_total_orders") or 0), "Flagged for lifecycle timestamp chronology review; retained.")
        if lifecycle_flags:
            flags_path = Path(run_dir) / "invalid_timestamp_flags.csv"
            from agent.governance import finalize_sidecar, protected_output_path

            unmasked_flags_path = protected_output_path(flags_path)
            if flags_path.is_file() and not unmasked_flags_path.exists():
                shutil.copyfile(flags_path, unmasked_flags_path)
            with unmasked_flags_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows(lifecycle_flags)
            finalize_sidecar(unmasked_flags_path, flags_path, Path(run_dir).name)

        mart_rule("delivery_before_purchase", "order_delivered_customer_date",
                  "order_delivered_customer_date IS NOT NULL AND order_purchase_timestamp IS NOT NULL AND order_delivered_customer_date < order_purchase_timestamp",
                  "Flagged for timestamp/time-zone review; retained.")
        mart_rule("missing_customer_identity", "customer_id/customer_unique_id",
                  "customer_id IS NOT NULL AND customer_unique_id IS NULL",
                  "Order record retained; repeat-customer calculations fall back to customer_id.")
        if payments:
            pv, installments = field(payments, "payment_value"), field(payments, "payment_installments")
            payment_total = int(con.execute(f"SELECT COUNT(*) FROM {qi(payments[1])}").fetchone()[0] or 0)
            for label, column, condition in (
                ("nonpositive_payment_value", pv, f"TRY_CAST({qi(pv)} AS DOUBLE) <= 0" if pv else None),
                ("nonpositive_payment_installments", installments, f"TRY_CAST({qi(installments)} AS DOUBLE) <= 0" if installments else None),
            ):
                if condition:
                    count = int(con.execute(f"SELECT COUNT(*) FROM {qi(payments[1])} WHERE {condition}").fetchone()[0] or 0)
                    key = field(payments, "order_id")
                    samples = con.execute(f"SELECT DISTINCT CAST({qi(key)} AS VARCHAR) FROM {qi(payments[1])} WHERE {condition} LIMIT 5").fetchall() if key else []
                    add_dq(label, payments[0], column, count, payment_total,
                           "Flagged for payment reconciliation; retained and not coerced to a valid amount.",
                           json.dumps([row[0] for row in samples]))
        if reviews:
            score = field(reviews, "review_score")
            review_total = int(con.execute(f"SELECT COUNT(*) FROM {qi(reviews[1])}").fetchone()[0] or 0)
            invalid = int(con.execute(f"SELECT COUNT(*) FROM {qi(reviews[1])} WHERE TRY_CAST({qi(score)} AS DOUBLE) NOT BETWEEN 1 AND 5").fetchone()[0] or 0)
            review_id = field(reviews, "review_id") or field(reviews, "order_id")
            samples = con.execute(f"SELECT CAST({qi(review_id)} AS VARCHAR) FROM {qi(reviews[1])} WHERE TRY_CAST({qi(score)} AS DOUBLE) NOT BETWEEN 1 AND 5 LIMIT 5").fetchall()
            add_dq("review_score_outside_1_to_5", reviews[0], score, invalid, review_total,
                   "Flagged for source validation; retained.", json.dumps([row[0] for row in samples]))
        if items and price:
            item_total = int(con.execute(f"SELECT COUNT(*) FROM {qi(items[1])}").fetchone()[0] or 0)
            invalid_price = int(con.execute(f"SELECT COUNT(*) FROM {qi(items[1])} WHERE TRY_CAST({qi(price)} AS DOUBLE) <= 0").fetchone()[0] or 0)
            add_dq("nonpositive_item_price", items[0], price, invalid_price, item_total,
                   "Flagged for refund/price reconciliation; retained.")
        geolocation = find_table(clean_tables, profiles, {"geolocation_lat", "geolocation_lng"}, ("geolocation", "geo"))
        if geolocation:
            lat, lon = field(geolocation, "geolocation_lat"), field(geolocation, "geolocation_lng")
            outside = f"(TRY_CAST({qi(lat)} AS DOUBLE) NOT BETWEEN -34 AND -5 OR TRY_CAST({qi(lon)} AS DOUBLE) NOT BETWEEN -74 AND -34)"
            geo_total = int(con.execute(f"SELECT COUNT(*) FROM {qi(geolocation[1])} WHERE {qi(lat)} IS NOT NULL AND {qi(lon)} IS NOT NULL").fetchone()[0] or 0)
            geo_bad = int(con.execute(f"SELECT COUNT(*) FROM {qi(geolocation[1])} WHERE {qi(lat)} IS NOT NULL AND {qi(lon)} IS NOT NULL AND {outside}").fetchone()[0] or 0)
            add_dq("coordinates_outside_broad_brazil_bounds", geolocation[0], f"{lat}/{lon}", geo_bad, geo_total,
                   "Broad geographic plausibility flag only; coordinates retained for mapping/source review.")
        pd.DataFrame(dq_rows).to_csv(run_dir / "domain_data_quality_log.csv", index=False, encoding="utf-8-sig")

        # Feature importance & statistical tests
        analysis_columns = [
            "sla_breach", "delivery_delay_days", "item_count", "gmv", "freight_value",
            "customer_state", "seller_states", "payment_methods", "product_categories",
            "order_purchase_timestamp",
        ]
        analysis_projection = ", ".join(qi(column) for column in analysis_columns)
        analysis_frame = con.execute(
            f"SELECT {analysis_projection} FROM _olist_order_analytics "
            "WHERE sla_breach IS NOT NULL ORDER BY hash(order_id) LIMIT 15000"
        ).fetchdf()
        driver_analysis = analyze_delivery_drivers(analysis_frame)
        (run_dir / "delivery_driver_analysis.json").write_text(
            json.dumps(_json_safe(driver_analysis), indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8"
        )
        pd.DataFrame(driver_analysis.get("statistical_tests", [])).to_csv(
            run_dir / "hypothesis_tests.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(driver_analysis.get("feature_importance", [])).to_csv(
            run_dir / "delivery_feature_importance.csv", index=False, encoding="utf-8-sig"
        )

        charts = self._charts(run_dir, frames, currency_sym)
        charts.extend(self._save_diagnostic_charts(analysis_frame, driver_analysis, run_dir))

        dq_total_flagged = sum(int(item.get("flagged_count", 0) or 0) for item in dq_rows)
        dq_removed = sum(int(item.get("flagged_count", 0) or 0) for item in dq_rows
                         if item.get("rule") in {"blank_rows_removed", "exact_duplicate_rows_removed"})
        dq_retained = sum(int(item.get("flagged_count", 0) or 0) for item in dq_rows
                          if item.get("action", "").startswith("Flagged"))

        chart_insights = self.get_chart_insights([str(p) for p in charts], frames)

        # Build insights
        insights = [f"Olist order-grain master dataset contains {int(row[0] or 0):,} orders.",
                    "GMV is item price excluding canceled/unavailable orders; freight is reported separately."]
        insights.append(f"Domain quality log: {dq_removed:,} fully blank/exact-duplicate source rows removed during cleaning; {dq_retained:,} business-rule or IQR findings flagged and retained for review.")
        if kpis["olist_delivery_sla_breach_rate"] is not None:
            insights.append(f"Delivery SLA breach rate is {kpis['olist_delivery_sla_breach_rate']:.1%} of orders with both dates.")
        if kpis.get("olist_repeat_customer_rate") is not None:
            insights.append(f"Repeat-customer rate is {kpis['olist_repeat_customer_rate']:.1%}; RFM recency is relative to the latest purchase in this dataset.")
        if kpis.get("olist_product_revenue") is not None:
            currency_display = f"{currency_sym} " if currency_sym else ""
            insights.append(f"Unit economics split: product revenue is {currency_display}{kpis['olist_product_revenue']:,.2f}; shipping revenue is {currency_display}{kpis['olist_shipping_revenue']:,.2f}; freight-to-price is {kpis['olist_freight_to_price_ratio']:.1%}." if kpis.get("olist_freight_to_price_ratio") is not None else f"Product revenue is {currency_display}{kpis['olist_product_revenue']:,.2f}; freight remains reported separately.")
        if kpis.get("olist_month_1_cohort_retention") is not None:
            insights.append(f"Average month-1 cohort retention across cohorts with a month-1 observation is {kpis['olist_month_1_cohort_retention']:.1%}.")
        if kpis.get("olist_reviewed_delivery_late_rate") is not None and kpis.get("olist_late_delivery_review_average") is not None and kpis.get("olist_on_time_delivery_review_average") is not None:
            insights.append(
                f"Among {kpis['olist_reviewed_delivery_order_count']:,} reviewed orders with both delivery dates, late deliveries account for "
                f"{kpis['olist_reviewed_delivery_late_rate']:.1%}; average review scores were "
                f"{kpis['olist_late_delivery_review_average']:.2f} for late versus "
                f"{kpis['olist_on_time_delivery_review_average']:.2f} for on-time/early orders "
                f"(observed difference {kpis.get('olist_late_delivery_review_score_gap', 0):+.2f} stars; descriptive association)."
            )
        if kpis.get("olist_high_freight_item_share") is not None:
            insights.append(
                f"Freight exceeded 30% of item price on {kpis['olist_high_freight_item_count']:,} of "
                f"{kpis['olist_high_freight_valid_item_count']:,} eligible item lines ({kpis['olist_high_freight_item_share']:.1%}), "
                f"across {kpis['olist_high_freight_affected_product_count']:,} products."
            )
        insights += ["Historical customer value is observed spend, not a predictive CLV forecast.",
                     "Category profitability is not reported because cost/margin is unavailable.",
                     *analysis_notes, *warnings]
        if driver_analysis.get("statistical_tests"):
            insights.append(f"Ran {len(driver_analysis['statistical_tests'])} association/hypothesis tests on a deterministic sample of {driver_analysis['sample_rows']:,} orders.")
            for test in driver_analysis["statistical_tests"]:
                insights.append(
                    f"{test['test']} for {test['driver']} vs {test['target']}: "
                    f"p={test['p_value']:.4g}; {test['interpretation']}"
                )
        for item in driver_analysis.get("feature_importance", [])[:5]:
            insights.append(
                f"Permutation importance, {item['feature']}: mean held-out ROC AUC drop "
                f"{item['mean_roc_auc_drop']:.4f}."
            )

        # Root-cause analysis
        if frames.get("geo") is not None and not frames["geo"].empty:
            geo_df = frames["geo"]
            high_delay_destinations = geo_df.nlargest(5, "average_delivery_delay_days")[["customer_state", "average_delivery_delay_days", "orders"]].to_dict("records")
            high_delay_sellers = geo_df.nlargest(5, "freight_value")[["seller_state", "freight_value", "orders"]].to_dict("records")
            insights.append("Root-cause analysis: Delivery delays vary by state. Highest delay destination states: " + "; ".join([f"{d['customer_state']} ({d['average_delivery_delay_days']:.1f} days, {int(d['orders']):,} orders)" for d in high_delay_destinations if d['average_delivery_delay_days'] > 0]) + ".")

        # Revenue concentration
        if frames.get("category") is not None and not frames["category"].empty:
            cat_df = frames["category"]
            top_categories = cat_df.head(5).to_dict("records")
            category_total_gmv = float(pd.to_numeric(cat_df["gmv"], errors="coerce").sum())
            if category_total_gmv > 0:
                top5_share = float(pd.to_numeric(cat_df.head(5)["gmv"], errors="coerce").sum()) / category_total_gmv
                currency_display = f"{currency_sym} " if currency_sym else ""
                insights.append(f"Revenue concentration: Top 5 categories account for {top5_share:.1%} of category GMV. Primary revenue drivers: " + "; ".join([f"{c['category']} ({currency_display}{c['gmv']:,.0f})" for c in top_categories]) + ".")
            category_pareto = frames.get("pareto")
            category_pareto_count = (
                int(category_pareto["dimension"].astype(str).str.casefold().eq("category").sum())
                if category_pareto is not None and "dimension" in category_pareto.columns else 0
            )
            top20_category_share = _top20_category_gmv_share(category_pareto)
            if top20_category_share is not None:
                kpis["olist_top_20pct_category_gmv_share"] = top20_category_share
                insights.append(f"Pareto: the top 20% of {category_pareto_count} categories account for {top20_category_share:.1%} of category GMV.")
            if kpis.get("olist_top_3_category_gmv_share") is not None:
                insights.append(f"The three highest-revenue categories contribute {kpis['olist_top_3_category_gmv_share']:.1%} of eligible category GMV across {category_pareto_count} categories.")
            if kpis.get("olist_top_10pct_category_gmv_share") is not None:
                top_decile_count = max(1, math.ceil(category_pareto_count * 0.1))
                top_decile_pct = top_decile_count / category_pareto_count if category_pareto_count else 0
                insights.append(f"The top {top_decile_count} categories ({top_decile_pct:.1%} of category count) contribute {kpis['olist_top_10pct_category_gmv_share']:.1%} of eligible category GMV.")

        # Review score vs delivery delay
        if frames.get("review") is not None and not frames["review"].empty:
            if corr is not None:
                direction = "positive" if corr > 0 else "negative" if corr < 0 else "neutral"
                magnitude = "strong" if abs(corr) > 0.5 else "moderate" if abs(corr) > 0.3 else "weak" if abs(corr) > 0.1 else "very weak"
                insights.append(f"Order-level review score and delivery delay show a {magnitude} {direction} association (Pearson r={corr:.3f}, n={paired_rows:,}); this is descriptive, not causal.")

        item_quality = (quality or {}).get(items[0], {}) if items else {}
        source_definition = item_quality.get("metric_definition") or {}
        modifier_columns = list(source_definition.get("modifier_columns_detected") or [])
        if items:
            modifier_columns = list(dict.fromkeys([*modifier_columns, *[
                str(column) for column in item_semantics.get("columns", [])
                if any(token in norm(str(column.get("name", ""))) for token in ("discount", "tax", "refund", "adjustment", "credit", "rebate"))
            ]]))
        formula_assumptions = [
            "One item-table row is treated as one purchased line; the source has no separately verified quantity operand for this plugin metric.",
            "The item price unit is treated as currency only after semantic profiling and numeric verification.",
            "Cancelled and unavailable orders are excluded from monetary order KPIs by the explicit status eligibility rule.",
        ]
        metric_caveats = []
        if modifier_columns:
            metric_caveats.append("Detected modifier fields were not applied to item-price GMV: " + ", ".join(modifier_columns) + ".")
        quarantined_rows = sum(int(item.get("business_rule_quarantined", 0) or 0) for item in (quality or {}).values() if isinstance(item, dict))
        quarantine_reasons: dict[str, int] = {}
        for table_name, table_quality in (quality or {}).items():
            if not isinstance(table_quality, dict):
                continue
            for rule in table_quality.get("business_rule_quarantine_rules", []) or []:
                reason, count = str(rule.get("rule") or "business rule"), int(rule.get("rows", 0) or 0)
                if count:
                    quarantine_reasons[reason] = quarantine_reasons.get(reason, 0) + count
        if quarantined_rows:
            metric_caveats.append(f"{quarantined_rows:,} source rows were quarantined by business eligibility rules; see the table-level quarantine audit.")
        price_verification = verify_metric(MetricEvidence(
            metric_name="gmv", value=total_gmv,
            unit=str(price_unit or "unknown"), expected_unit="currency",
            units_compatible=price_is_currency and not price_is_blocked_upstream,
            expected_numeric=True, numeric_parse_rate=float(price_parse_rate) if price_parse_rate is not None else None,
            formula=f"SUM({price})" if price else None,
            formula_assumptions=tuple(formula_assumptions),
            exclusions={"cancelled_or_unavailable_orders": ExclusionImpact(cancelled_orders, reason="Excluded by explicit order-status eligibility rule.")},
        )).to_dict()
        metric_audit_payload = {
            "metric_name": "gmv",
            "kpi_name": "olist_gross_merchandise_value",
            "status": "blocked" if price_block_reason else price_verification.get("status", "passed"),
            "reportable": not bool(price_block_reason),
            "formula": f"SUM({price})" if price else None,
            "exact_expression": f"SUM({price})" if price else None,
            "source_columns": [price] if price else [],
            "unit": price_unit,
            "value": total_gmv,
            "assumptions": formula_assumptions,
            "modifier_columns_detected": modifier_columns,
            "verification": price_verification,
            "hard_block_reason": price_block_reason,
            "soft_caveats": metric_caveats,
        }
        source_row_count = sum(int(item.get("raw_rows", 0) or 0) for item in (quality or {}).values() if isinstance(item, dict))
        eligibility_payload = {
            "source_rows_ingested": source_row_count,
            "eligible_orders_analyzed": int(row[1] or 0),
            "cancelled_or_unavailable_orders": cancelled_orders,
            "business_rule_quarantined_source_rows": quarantined_rows,
            "quarantined_by_reason": quarantine_reasons,
            "row_grain": "one row per order in the joined Olist analytics output",
        }
        if price_block_reason:
            warnings.append(f"GMV and price-dependent sections were suppressed: {price_block_reason}")

        return {
            "detected": True,
            "tables": {"orders": orders[0]},
            "master_file": master.name,
            "kpis": kpis,
            "metric_audit": metric_audit_payload,
            "eligibility": eligibility_payload,
            "insights": insights,
            "warnings": warnings,
            "charts": [str(p) for p in charts],
            "chart_insights": chart_insights,
            "domain_quality_flagged": dq_total_flagged,
            "domain_quality_removed": dq_removed,
            "domain_quality_retained": dq_retained,
            "correlations": correlations,
            "statistical_tests": driver_analysis.get("statistical_tests", []),
            "feature_importance": driver_analysis.get("feature_importance", []),
            "analysis_warnings": driver_analysis.get("warnings", []),
            "joined_dataset": {
                "file": str(master.name),
                "row_count": int(kpis.get("olist_eligible_orders") or 0),
                "grain": "One row per order",
                "kpi_cards": _domain_kpi_cards(kpis, currency_sym) + ([{"key": "metric_block", "label": "GMV blocked", "display": "Not reported", "note": price_block_reason}] if price_block_reason else []),
            },
        }

    def _empty_result(self) -> dict[str, Any]:
        return {"detected": False, "kpis": {}, "insights": [], "charts": [], "warnings": []}

    def _charts(self, run_dir: Path, frames: dict[str, Any], currency_sym: str = "") -> list[Path]:
        """Generate enterprise-styled charts with Seaborn theme."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="whitegrid")

        NAVY = "#1B365D"
        SLATE = "#B0B0B0"

        plt.rcParams.update({
            "figure.dpi": 100,
            "savefig.dpi": 130,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
        })

        result = []
        currency_label = f"{currency_sym} " if currency_sym else ""

        def save(fig, name, caption=None):
            for axis in fig.axes:
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
                axis.grid(axis="both", alpha=0.16, linewidth=0.45)
                axis.set_axisbelow(True)
            fig.tight_layout()
            target = run_dir / name
            fig.savefig(target, bbox_inches="tight", facecolor="white", dpi=130)
            plt.close(fig)
            result.append(target)
            return target

        def annotate_bars(ax, values, positions, offset=3):
            for i, v in enumerate(values):
                if v > 0:
                    ax.text(positions[i], v + offset, f'{v:,.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

        # Monthly GMV chart
        f = frames.get("monthly")
        if f is not None and not f.empty:
            fig, ax = plt.subplots(figsize=(10, 4.8))
            colors = [SLATE] * len(f)
            if len(f):
                colors[int(f.gmv.to_numpy().argmax())] = NAVY
            if "partial" in f:
                for i, is_partial in enumerate(f.partial.astype(bool)):
                    if is_partial:
                        colors[i] = "#D7DCE3"
            bars = ax.bar(f.revenue_month.astype(str), f.gmv, color=colors, edgecolor='none')
            if "partial" in f:
                for bar, is_partial in zip(bars, f.partial.astype(bool)):
                    if is_partial:
                        bar.set_hatch("//")
            peak = f.loc[f.gmv.idxmax()]
            ax.set(title=f"GMV peaked at {currency_label}{peak.gmv:,.0f} in {peak.revenue_month}", xlabel="Purchase Month", ylabel=f"GMV {currency_label}".strip())
            ax.tick_params(axis='x', rotation=35)
            ax.grid(axis='y', alpha=0.3, linewidth=0.5)
            for bar, val in zip(bars, f.gmv):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, val, f'{currency_label}{val:,.0f}', ha='center', va='bottom', fontsize=8)
            save(fig, "monthly_revenue.png")

        # Delivery SLA analysis chart
        f = frames.get("sla")
        if f is not None and not f.empty:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            colors = [SLATE] * len(f)
            late_idx = [i for i, bucket in enumerate(f.delivery_bucket) if "late" in str(bucket).lower()]
            if late_idx:
                colors[max(late_idx, key=lambda i: f.orders.iloc[i])] = NAVY
            bars = ax.bar(f.delivery_bucket.astype(str), f.orders, color=colors, edgecolor='none')
            ax.set(title="Delivery Timing Against Estimated Date", xlabel="Delivery Timing", ylabel="Orders")
            ax.tick_params(axis='x', rotation=18)
            ax.grid(axis='y', alpha=0.3, linewidth=0.5)
            annotate_bars(ax, f.orders.tolist(), range(len(f.orders)))
            save(fig, "delivery_delay_analysis.png")

        # Category revenue chart
        f = frames.get("category")
        if f is not None and not f.empty and len(f) > 1:
            all_gmv = float(f.gmv.sum())
            f = f.head(15).sort_values("gmv", ascending=True)
            fig, ax = plt.subplots(figsize=(10, max(5, 0.32*len(f))))
            colors = [SLATE] * len(f)
            if colors: colors[-1] = NAVY
            bars = ax.barh(f.category.astype(str), f.gmv, color=colors, edgecolor='none')
            top_share = (float(f.gmv.sum()) / all_gmv) if all_gmv else 0
            ax.set(title=f"Top {len(f)} categories generate {top_share:.1%} of GMV", xlabel=f"GMV {currency_label}".strip(), ylabel="Category")
            ax.grid(axis='x', alpha=0.3, linewidth=0.5)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{currency_label}{x:,.0f}'))
            for i, (idx, row) in enumerate(f.iterrows()):
                ax.text(row.gmv + 100, i, f'{currency_label}{row.gmv:,.0f}', va='center', fontsize=8)
            save(fig, "category_revenue.png")

        f = frames.get("category_performance")
        if f is not None and not f.empty:
            top = f.nlargest(10, "gmv").sort_values("gmv")
            fig, ax = plt.subplots(figsize=(10, max(4.5, 0.36 * len(top))))
            colors = [SLATE] * len(top)
            if colors: colors[-1] = NAVY
            bars = ax.barh(top.category.astype(str), top.gmv, color=colors, edgecolor="none")
            ax.set(title="Top 10 translated categories by product revenue", xlabel=f"Product Revenue {currency_label}".strip(), ylabel="Product Category")
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{currency_label}{x:,.0f}" if currency_label else f"{x:,.0f}"))
            for bar, value in zip(bars, top.gmv):
                ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2, f"{currency_label}{value:,.0f}" if currency_label else f"{value:,.0f}", va="center", fontsize=8)
            save(fig, "category_performance_top10.png")

        f = frames.get("delivery_review")
        if f is not None and not f.empty:
            f = f.set_index("delivery_status").reindex(["On Time", "Late Delivery"]).dropna(subset=["average_review_score"])
            if not f.empty:
                fig, ax = plt.subplots(figsize=(7.5, 4.2))
                colors = [SLATE if str(name) == "On Time" else NAVY for name in f.index]
                bars = ax.bar(f.index.astype(str), f.average_review_score, color=colors, edgecolor="none")
                ax.set_ylim(0, 5)
                delta = None
                if "On Time" in f.index and "Late Delivery" in f.index:
                    delta = float(f.loc["Late Delivery", "average_review_score"] - f.loc["On Time", "average_review_score"])
                title = "On-time vs late delivery average review score"
                if delta is not None:
                    title += f" (late delivery delta {delta:+.2f} stars)"
                ax.set(title=title, xlabel="Delivery SLA", ylabel="Average Review Score (1–5)")
                for bar, value in zip(bars, f.average_review_score):
                    ax.text(bar.get_x() + bar.get_width()/2, value + 0.06, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
                save(fig, "delivery_review_impact.png")

        f = frames.get("freight_state")
        if f is not None and not f.empty:
            f = f.nlargest(10, "freight_to_price_ratio").sort_values("freight_to_price_ratio")
            fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.35 * len(f))))
            colors = [SLATE] * len(f)
            if colors: colors[-1] = NAVY
            bars = ax.barh(f.customer_state.astype(str), f.freight_to_price_ratio * 100, color=colors, edgecolor="none")
            ax.set(title="Highest freight-to-price ratio states", xlabel="Freight / Product Revenue (%)", ylabel="Customer State")
            for bar, value in zip(bars, f.freight_to_price_ratio * 100):
                ax.text(value, bar.get_y() + bar.get_height()/2, f"{value:.1f}%", va="center", fontsize=8)
            save(fig, "freight_to_price_by_state.png")

        f = frames.get("cohort")
        if f is not None and not f.empty:
            matrix = f.set_index("cohort_month")
            matrix.columns = [str(column).replace("month_", "M") for column in matrix.columns]
            fig, ax = plt.subplots(figsize=(10, max(4.5, 0.34 * len(matrix))))
            sns.heatmap(matrix, cmap=sns.light_palette(NAVY, as_cmap=True), annot=True, fmt=".0%", linewidths=0.35,
                        linecolor="white", vmin=0, vmax=1, cbar_kws={"label": "Customers retained"}, ax=ax)
            ax.set(title="Monthly customer cohort retention", xlabel="Months since first order", ylabel="First-purchase cohort")
            save(fig, "cohort_retention.png")

        # Customer RFM segments chart
        f = frames.get("rfm")
        if f is not None and not f.empty:
            counts = f.segment.value_counts().sort_values()
            fig, ax = plt.subplots(figsize=(8.5, 5))
            colors = [NAVY if str(name).casefold() == "champions" else SLATE for name in counts.index]
            bars = ax.barh(counts.index.astype(str), counts.values, color=colors, edgecolor='none')
            champ_count = int(f.segment.eq("Champions").sum())
            ax.set(title=f"{champ_count:,} customers qualify as Champions", xlabel="Number of Customers", ylabel="Segment")
            ax.grid(axis='x', alpha=0.3, linewidth=0.5)
            for i, (bar, val) in enumerate(zip(bars, counts.values)):
                ax.text(val + 0.5, i, f'{int(val):,}', va='center', fontsize=8)
            save(fig, "customer_rfm_distribution.png")

        # Geographic freight delivery chart
        f = frames.get("geo")
        if f is not None and not f.empty:
            f = f.head(15).sort_values("freight_value")
            labels = f.seller_state.astype(str) + " → " + f.customer_state.astype(str)
            fig, ax = plt.subplots(figsize=(10, max(5, 0.32*len(f))))
            colors = [SLATE] * len(f)
            if colors: colors[-1] = NAVY
            bars = ax.barh(labels, f.freight_value, color=colors, edgecolor='none')
            top = f.iloc[-1]
            ax.set(title=f"Top route {top.seller_state} → {top.customer_state}: {currency_label}{top.freight_value:,.0f} freight", xlabel=f"Freight Value {currency_label}".strip(), ylabel="State Route")
            ax.grid(axis='x', alpha=0.3, linewidth=0.5)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{currency_label}{x:,.0f}' if currency_label else f'{x:,.0f}'))
            for i, (idx, row) in enumerate(f.iterrows()):
                ax.text(row.freight_value + 2, i, f'{currency_label}{row.freight_value:,.0f}' if currency_label else f'{row.freight_value:,.0f}', va='center', fontsize=8)
            save(fig, "geographic_freight_delivery.png")

        # Review score vs delivery delay chart
        f = frames.get("review")
        if f is not None and not f.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            colors = [SLATE] * len(f)
            if len(f): colors[int(f.late_rate.fillna(-1).to_numpy().argmax())] = NAVY
            bars = ax.bar(f.review_score.astype(str), f.avg_delivery_delay_days, color=colors, edgecolor='none')
            ax.axhline(0, color=SLATE, linewidth=1.5, linestyle='--', alpha=0.7)
            max_late = f.loc[f.late_rate.idxmax()] if f.late_rate.notna().any() else f.iloc[0]
            ax.set(title=f"Score {max_late.review_score:g} orders have {max_late.late_rate:.1%} late deliveries", xlabel="Review Score", ylabel="Average Days vs Estimate (Positive = Late)")
            ax.grid(axis='y', alpha=0.3, linewidth=0.5)
            for bar, val in zip(bars, f.avg_delivery_delay_days):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.1f}', ha='center', va='bottom' if val > 0 else 'top', fontsize=8)
            save(fig, "review_score_vs_delivery_delay.png")

        # Payment method breakdown chart
        f = frames.get("payment")
        if f is not None and not f.empty:
            f = f.sort_values("payment_value", ascending=True)
            fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.38*len(f))))
            colors = [SLATE] * len(f)
            if colors: colors[-1] = NAVY
            bars = ax.barh(f.payment_type.astype(str), f.payment_value, color=colors, edgecolor='none')
            leader = f.iloc[-1]
            ax.set(title=f"{leader.payment_type} leads payment value at {currency_label}{leader.payment_value:,.0f}", xlabel=f"Payment Value {currency_label}".strip(), ylabel="Payment Method")
            ax.grid(axis='x', alpha=0.3, linewidth=0.5)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{currency_label}{x:,.0f}' if currency_label else f'{x:,.0f}'))
            for i, (idx, row) in enumerate(f.iterrows()):
                ax.text(row.payment_value + 5, i, f'{currency_label}{row.payment_value:,.0f}' if currency_label else f'{row.payment_value:,.0f}', va='center', fontsize=8)
            save(fig, "payment_method_breakdown.png")

        f = frames.get("pareto")
        if f is not None and not f.empty:
            category = f[f.dimension == "category"].head(15).sort_values("gmv", ascending=True)
            if not category.empty:
                fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(category))))
                colors = [SLATE] * len(category)
                colors[-1] = NAVY
                max_val = float(category.gmv.max())
                ax.set_xlim(0, max_val * 1.18)
                bars = ax.barh(category.entity.astype(str), category.gmv, color=colors, edgecolor="none")
                share = float(category.loc[category.top_20_percent_flag, "revenue_share_pct"].sum())
                ax.set(title=f"Top 20% of categories contribute {share:.1f}% of GMV", xlabel=f"GMV {currency_label}".strip(), ylabel="Category")
                ax.grid(axis='x', alpha=0.3, linewidth=0.5)
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{currency_label}{x:,.0f}' if currency_label else f'{x:,.0f}'))
                for bar, value in zip(bars, category.gmv):
                    ax.text(bar.get_width() + max_val * 0.012, bar.get_y() + bar.get_height()/2, f"{currency_label}{value:,.0f}" if currency_label else f"{value:,.0f}", va="center", fontsize=8)
                save(fig, "category_pareto.png")
        return result

    def _save_diagnostic_charts(self, analysis_frame, driver_analysis, run_dir: Path) -> list[Path]:
        """Save diagnostic charts from driver analysis."""
        from src.visualization import save_diagnostic_charts
        return save_diagnostic_charts(analysis_frame, driver_analysis, run_dir)

    def get_executive_kpis(self, kpis: dict[str, Any], currency_sym: str = "") -> list[str]:
        """Return executive KPI callout lines for reports (EXEC_KPI format)."""
        lines = []
        total_gmv = kpis.get("olist_gross_merchandise_value")
        breakeven_orders = kpis.get("olist_eligible_orders", 0)
        breakeven_gmv = kpis.get("olist_average_order_value")
        sla_breach = kpis.get("olist_delivery_sla_breach_rate")
        repeat_rate = kpis.get("olist_repeat_customer_rate")
        review_corr = kpis.get("olist_review_score_delivery_delay_correlation")
        currency_display = f"{currency_sym} " if currency_sym else ""

        if total_gmv is not None:
            lines.append(f"EXEC_KPI | Total Revenue | {currency_display}{total_gmv:,.2f} | Gross Merchandise Value from Olist orders")
        if breakeven_orders:
            lines.append(f"EXEC_KPI | Eligible Orders | {breakeven_orders:,} | Orders counted for GMV calculation")
        if breakeven_gmv is not None:
            lines.append(f"EXEC_KPI | Avg Order Value | {currency_display}{breakeven_gmv:,.2f} | Revenue per eligible order")
        if sla_breach is not None:
            lines.append(f"EXEC_KPI | Delivery SLA Breach | {sla_breach:.1%} | Orders delivered late vs estimated")
        if repeat_rate is not None:
            lines.append(f"EXEC_KPI | Repeat Customer Rate | {repeat_rate:.1%} | Customers with 2+ orders")
        if review_corr is not None:
            lines.append(f"EXEC_KPI | Delay/Satisfaction Correlation | r={review_corr:.3f} | Delivery delay vs review score")
        for key, label in (
            ("olist_top_3_category_gmv_share", "Top 3 Category Revenue Share"),
            ("olist_top_10pct_category_gmv_share", "Top Decile Category Revenue Share"),
            ("olist_high_freight_item_share", "Item Lines Above 30% Freight Ratio"),
            ("olist_reviewed_delivery_late_rate", "Late Share of Reviewed Deliveries"),
        ):
            if kpis.get(key) is not None:
                denominator = "eligible item lines" if key == "olist_high_freight_item_share" else "eligible category/order population"
                lines.append(f"EXEC_KPI | {label} | {kpis[key]:.1%} | Computed over {denominator}")
        if kpis.get("olist_late_delivery_review_score_gap") is not None:
            lines.append(f"EXEC_KPI | On-time vs late review gap | {kpis['olist_late_delivery_review_score_gap']:+.2f} stars | Descriptive order-level comparison")
        return lines

    def get_executive_takeaways(self, kpis: dict[str, Any], currency_sym: str = "") -> list[str]:
        """Return executive summary takeaway lines."""
        takeaways = []
        currency_display = f"{currency_sym} " if currency_sym else ""
        if kpis.get("olist_gross_merchandise_value") is not None:
            takeaways.append(f"GMV is {currency_display}{kpis['olist_gross_merchandise_value']:,.0f} across {kpis.get('olist_eligible_orders', 0):,} eligible orders; freight is excluded from GMV.")
        if kpis.get("olist_delivery_sla_breach_rate") is not None:
            takeaways.append(f"{kpis['olist_delivery_sla_breach_rate']:.1%} of orders with delivery estimates arrived late.")
        if kpis.get("olist_repeat_customer_rate") is not None:
            takeaways.append(f"Repeat purchase rate is {kpis['olist_repeat_customer_rate']:.1%} using customer_unique_id where available.")
        if kpis.get("olist_top_20pct_category_gmv_share") is not None:
            takeaways.append(f"The top 20% of categories contribute {kpis['olist_top_20pct_category_gmv_share']:.1%} of category GMV.")
        if kpis.get("olist_top_3_category_gmv_share") is not None:
            takeaways.append(f"The three leading categories contribute {kpis['olist_top_3_category_gmv_share']:.1%} of eligible category GMV.")
        if kpis.get("olist_high_freight_item_share") is not None:
            takeaways.append(f"{kpis['olist_high_freight_item_share']:.1%} of eligible item lines have freight above 30% of item price.")
        if kpis.get("olist_late_delivery_review_score_gap") is not None:
            takeaways.append(f"On-time/early orders average {kpis['olist_late_delivery_review_score_gap']:+.2f} review stars versus late deliveries, among the reviewed orders with both delivery dates.")
        return takeaways

    def get_methodology_notes(self) -> list[str]:
        """Return domain-specific methodology/limitations lines for reports."""
        return [
            "### Olist Order-Mart Derivations",
            "- Orders define the one-row-per-order grain. Item, payment, and review rows are aggregated to order grain before joining; customer_id joins the order to its customer record, while customer_unique_id identifies repeat customers.",
            "- Monthly growth is (current-month GMV − prior-month GMV) / prior-month GMV; the first month and months without a positive prior base are blank.",
            "- Advanced distribution metrics report median, Q1, Q3, and IQR (Q3 − Q1) for order-level monetary, delivery, review, and item-count measures.",
            "- Pareto tables rank categories and products by eligible GMV and expose revenue share, cumulative share, and the share contributed by the top 20% of entities.",
            "- Late-delivery and review outputs group order-grain late rate and delivery duration against the order-level mean review score; associations are descriptive, not causal.",
            "- Domain anomaly review flagged business-rule/outlier records and retained them; the rule-level audit is domain_data_quality_log.csv.",
        ]

    def get_chart_insights(self, chart_files: list[str], frames: dict[str, Any]) -> list[dict[str, Any]]:
        """Return chart insight dicts for each generated chart."""
        from pathlib import Path
        import pandas as pd

        titles = {
            "monthly_revenue.png": ("Monthly GMV trend", "Monthly GMV varies across the observed purchase months.", "Seasonality or changes in product and customer mix may explain the pattern; this is a hypothesis.", "Compare the high and low months with promotions, inventory, and category mix before setting monthly targets."),
            "delivery_delay_analysis.png": ("Delivery timing vs estimate", "Orders are distributed across early, on-time, and late delivery buckets.", "Route mix, carrier capacity, and order handling time may contribute; this chart alone cannot identify cause.", "Prioritize late buckets by order volume and review the underlying routes before changing carrier plans."),
            "category_revenue.png": ("Category GMV concentration", f"The top {min(15, len(frames.get('category', [])))} displayed categories account for {float(frames['category'].head(15).gmv.sum()) / float(frames['category'].gmv.sum() or 1):.1%} of category GMV." if frames.get("category") is not None and not frames["category"].empty else "Category totals are unavailable.", "Differences may reflect assortment breadth and customer demand; cost and margin are not present in the source data.", "Use margin and stockout data alongside GMV before changing category investment."),
            "category_pareto.png": ("Category Pareto analysis", f"The top 20% of categories contribute {frames.get('pareto', pd.DataFrame())[frames.get('pareto', pd.DataFrame()).dimension == 'category'].loc[frames.get('pareto', pd.DataFrame()).top_20_percent_flag, 'revenue_share_pct'].sum():.1f}% of GMV." if not frames.get("pareto", pd.DataFrame()).empty else "Category Pareto data is unavailable.", "A small set of categories may drive a disproportionate share of sales; the figure is descriptive.", "Protect availability for leading categories and validate the concentration against margin and return rates."),
            "customer_rfm_distribution.png": ("Customer RFM segments", "The chart shows counts by recency, frequency, and historical-spend segment.", "Segment size may reflect acquisition and repeat-purchase mix; this is not a forecast of customer value.", "Test retention messaging on high-value at-risk cohorts and track repeat purchase lift."),
            "geographic_freight_delivery.png": ("Route freight concentration", "Freight totals differ across the displayed seller-to-customer state routes.", "Distance, parcel characteristics, and carrier pricing may contribute; route totals are not unit costs.", "Compare per-order freight and delivery delay on high-volume routes before renegotiating rates."),
            "category_performance_top10.png": ("Top categories by product revenue", "Translated category ranking uses item price, distinct order-category volume, and joined order review scores.", "Assortment demand and category mix may drive the ranking; no category margin/cost data is present.", "Review high and low category performance with inventory and margin data before changing assortment."),
            "delivery_review_impact.png": ("Delivery SLA and customer review impact", "Average review score is compared between delivered on-time/early orders and late orders.", "Late delivery can contribute to dissatisfaction, but the comparison is observational.", "Prioritize seller SLA and carrier routes where late volume and review-score loss overlap."),
            "freight_to_price_by_state.png": ("State freight-to-price ratio", "States are ranked by shipping freight divided by product revenue.", "Geography, parcel mix, and carrier pricing can change the ratio; it is not a contribution-margin measure.", "Review high-ratio states with freight contracts and seller dispatch SLA data."),
            "cohort_retention.png": ("Monthly customer cohort retention", "The heatmap tracks customers returning in each month after their first purchase.", "Cohort age and right-censoring make newer cohorts appear shorter; compare only months with complete follow-up.", "Use mature cohorts to target category and replenishment experiments, then measure repeat orders."),
            "review_score_vs_delivery_delay.png": ("Late delivery and review score", "The grouped chart compares mean delay and late share by average review score.", "Delivery experience may relate to satisfaction, but the grouped association does not establish causality.", "Review low-score orders alongside customer comments and delivery events, then test service changes."),
            "payment_method_breakdown.png": ("Payment method contribution", "Payment value is concentrated across the listed payment methods.", "Method mix may vary by customer and basket; the chart does not explain why customers choose a method.", "Monitor authorization failures and conversion by payment method before adjusting checkout options."),
        }

        chart_insights = []
        for chart in chart_files:
            filename = Path(chart).name
            title, observation, hypothesis, recommendation = titles.get(
                filename,
                (Path(filename).stem.replace("_", " ").title(),
                 "The chart summarizes the measured delivery-driver association in the selected order sample.",
                 "The observed association is not causal evidence.",
                 "Validate the leading signal with operational owners and a controlled follow-up before acting."),
            )
            chart_insights.append({"file": filename, "title": title, "observation": observation,
                                   "hypothesis": hypothesis, "recommendation": recommendation})
        return chart_insights


# Register the plugin
olist_plugin = OlistPlugin()
register_plugin(olist_plugin)
