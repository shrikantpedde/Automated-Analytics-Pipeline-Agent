"""Centralized backward-compatibility adapters for legacy Olist / ``country_shares`` artifacts.

Generic runtime code in ``agent/`` and ``agent/analyst_package/`` calls these helpers
instead of scattering dataset-specific ``olist_*`` or ``country_shares`` branches across
core modules. When existing runs contain legacy ``olist_analysis.json`` or ``country_shares``
keys, these adapters translate them cleanly into the canonical domain-neutral contracts.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import duckdb

from agent.revenue_bridge import build_revenue_bridge
from agent.sql_utils import qi, ql
from src.analytics_guardrails import is_internal_column


LEGACY_DOMAIN_ANALYSIS_FILENAME = "olist_analysis.json"
LEGACY_MART_TABLE_NAME = "_olist_order_analytics"
COMMERCE_KPI_EVIDENCE_LABEL = "Verified commerce order, customer, cancellation, and delivery KPIs"


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _read_json_safe(path: Path, default: Any = None) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        pass
    return default


def geo_shares_from_registry(registry: dict[str, Any] | None) -> dict[str, Any]:
    """Read geographic shares canonically (``geo_shares`` first, legacy ``country_shares`` fallback)."""
    if not isinstance(registry, dict):
        return {}
    shares = registry.get("geo_shares") or registry.get("country_shares")
    return shares if isinstance(shares, dict) else {}


def legacy_domain_currency(domain_id: str | None) -> dict[str, Any] | None:
    """Resolve an explicit domain currency metadata dict without hardcoding domain names in core."""
    if not domain_id:
        return None
    from agent.domains import get_plugin

    plugin = get_plugin(str(domain_id).strip().casefold())
    if plugin is not None:
        code = str(getattr(plugin, "default_currency", "") or "").strip().upper()
        if code:
            return {"code": code, "source": f"{getattr(plugin, 'domain_id', domain_id)} domain plugin"}
    return None


def legacy_domain_registry_kpis(domain_kpis: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize legacy ``olist_*`` KPI aliases into domain-neutral domain_kpi keys."""
    if not isinstance(domain_kpis, dict):
        return {}
    out = dict(domain_kpis)
    alias_pairs = (
        ("month_1_cohort_retention", ("olist_month_1_cohort_retention",)),
        ("repeat_customer_rate", ("olist_repeat_customer_rate",)),
        ("cancelled_order_count", ("olist_cancelled_orders", "olist_canceled_orders")),
        ("delivery_sla_breach_rate", ("olist_delivery_sla_breach_rate", "olist_late_delivery_rate")),
        ("late_delivery_count", ("olist_late_delivery_count", "olist_late_deliveries")),
        ("reviewed_delivery_order_count", ("reviewed_delivered_orders", "olist_reviewed_delivery_order_count")),
        ("total_orders", ("olist_total_orders",)),
        ("eligible_orders", ("olist_eligible_orders",)),
        ("positive_revenue_orders", ("olist_positive_gmv_orders",)),
        ("sla_eligible_delivered_orders", ("olist_sla_eligible_delivered_orders", "delivered_orders")),
        ("gross_merchandise_value", ("delivered_gmv", "total_gmv", "olist_gross_merchandise_value")),
    )
    for k, v in domain_kpis.items():
        if isinstance(k, str) and k.startswith("olist_") and v is not None:
            out.setdefault(k[6:], v)
    for canonical_key, legacy_keys in alias_pairs:
        if out.get(canonical_key) is None:
            for lk in legacy_keys:
                if out.get(lk) is not None:
                    out[canonical_key] = out[lk]
                    break
    return out


def legacy_domain_joined_dataset(
    domain_analysis: dict[str, Any],
    format_number: Callable[[Any, int], str],
) -> dict[str, Any]:
    """Fallback joined dataset summary when a domain plugin omits ``joined_dataset``."""
    raw_kpis = domain_analysis.get("kpis", {}) or {}
    kpis = legacy_domain_registry_kpis(raw_kpis)
    specs = (
        ("eligible_orders", "Eligible orders", "count", "Distinct orders excluding canceled/unavailable status"),
        ("net_merchandise_revenue", "Net merchandise revenue", "amount", "Eligible item price; freight is reported separately"),
        ("average_order_value", "Average order value", "amount", "Net merchandise revenue divided by eligible positive-value orders"),
        ("average_delivery_days", "Average delivery time", "days", "Purchase to customer delivery"),
        ("delivery_sla_breach_rate", "Delivery SLA breach rate", "percent", "Delivered after the estimated calendar date"),
        ("unique_customers", "Unique customers", "count", "Eligible customer identities in the final joined data"),
        ("repeat_customer_rate", "Repeat customer rate", "percent", "Eligible customers with at least two orders"),
    )
    cards = []
    for key, label, kind, note in specs:
        fallback_key = "gross_merchandise_value" if key == "net_merchandise_revenue" else key
        val = kpis.get(key) if kpis.get(key) is not None else kpis.get(fallback_key)
        if val is None and isinstance(raw_kpis, dict):
            val = raw_kpis.get(f"olist_{key}")
        if val is None:
            continue
        if kind == "amount":
            display = f"{float(val):,.2f}"
        elif kind == "percent":
            display = f"{float(val):.2%}"
        elif kind == "days":
            display = f"{float(val):,.1f} days"
        else:
            display = format_number(val, 0)
        cards.append({"key": key, "label": label, "display": display, "note": note})
    eligible_val = kpis.get("eligible_orders") or 0
    return {
        "file": str(domain_analysis.get("master_file") or "eligible_analytics_dataset.csv"),
        "row_count": int(eligible_val),
        "grain": "One row per eligible order",
        "kpi_cards": cards,
    }


def resolve_domain_analysis_table(con: Any, default_table: str) -> str:
    """Resolve the active order-grain mart table without naming it in generic code."""
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        if LEGACY_MART_TABLE_NAME in tables:
            return LEGACY_MART_TABLE_NAME
    except Exception:
        pass
    return default_table


def legacy_commerce_grain_reconciliation(
    con: Any,
    clean_tables: dict[str, str],
    profiles: dict[str, Any],
    analysis_table: str,
    columns_for: Callable[[Any, str], list[dict[str, Any]]],
    json_safe: Callable[[Any], Any],
) -> dict[str, Any]:
    """Reconcile an order-grain commerce mart against source orders and eligible item rows."""
    normalized_profiles = {
        table_name: {
            re.sub(r"[^a-z0-9]", "", str(column.get("name", "")).casefold()): str(column.get("name", ""))
            for column in (profiles.get(table_name) or {}).get("columns", [])
        }
        for table_name in clean_tables
    }
    orders_name = next((
        name for name, columns in normalized_profiles.items()
        if {"orderid", "orderstatus"}.issubset(columns)
    ), None)
    items_name = next((
        name for name, columns in normalized_profiles.items()
        if "orderid" in columns and any(key in columns for key in ("price", "linetotal", "salesamount", "amount"))
    ), None)
    counts: dict[str, Any] = {
        "total_source_orders": None,
        "eligible_orders": None,
        "eligible_item_rows": None,
        "eligible_source_items": None,
        "grain_counts_status": "FAIL",
    }
    totals: dict[str, Any] = {
        "gross_sales_value": None,
        "matched_returns_value": None,
        "excluded_cancelled_sales_value": None,
        "net_revenue_value": None,
        "primary_revenue_value": None,
        "shipping_fees_manual_adjustments": None,
        "returns_data_present": False,
        "returns_netted": None,
        "returns_note": "Source return or credit-note table not present in schema (NOT_APPLICABLE); order cancellations were excluded from eligible merchandise sales.",
    }
    if not orders_name or not items_name:
        counts["grain_counts_status"] = "MISSING_SOURCE_TABLES"
        return {"row_counts": {"grain_counts": counts}, "metric_totals": totals, "entity_coverage": {}}

    order_columns, item_columns = normalized_profiles[orders_name], normalized_profiles[items_name]
    order_key, order_status = order_columns["orderid"], order_columns["orderstatus"]
    item_key = item_columns["orderid"]
    metric = next((item_columns[key] for key in ("price", "linetotal", "salesamount", "amount") if key in item_columns), None)
    freight = next((item_columns[key] for key in ("freightvalue", "shippingfee", "shippingamount") if key in item_columns), None)
    eligible_status = f"UPPER(TRIM(COALESCE(CAST(o.{qi(order_status)} AS VARCHAR), ''))) NOT IN ('CANCELED','CANCELLED','UNAVAILABLE')"
    order_match = (
        f"EXISTS (SELECT 1 FROM {qi(clean_tables[orders_name])} o WHERE "
        f"CAST(o.{qi(order_key)} AS VARCHAR) = CAST(i.{qi(item_key)} AS VARCHAR) AND {eligible_status})"
    )
    total_orders = con.execute(
        f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(order_key)} AS VARCHAR)), '')) FROM {qi(clean_tables[orders_name])}"
    ).fetchone()[0]
    eligible_orders = con.execute(
        f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(order_key)} AS VARCHAR)), '')) FROM {qi(clean_tables[orders_name])} o WHERE {eligible_status}"
    ).fetchone()[0]
    analysis_columns = {
        re.sub(r"[^a-z0-9]", "", str(column.get("name", "")).casefold()): str(column.get("name", ""))
        for column in columns_for(con, analysis_table)
    }
    customer_aliases = (
        "customeruniqueid", "hashedcustomeruniqueid", "customeruniqueidhash",
        "customerid", "hashedcustomerid", "customeridhash", "userid", "hasheduserid",
        "useridhash", "accountid", "hashedaccountid", "accountidhash", "clientid",
        "hashedclientid", "clientidhash",
    )
    customer_column = next((analysis_columns[name] for name in customer_aliases if name in analysis_columns), None)
    customer_expr = (
        f"COUNT(DISTINCT NULLIF(TRIM(CAST({qi(customer_column)} AS VARCHAR)), ''))"
        if customer_column else "0"
    )
    eligible_where = "TRUE"
    if "orderstatus" in analysis_columns:
        eligible_where = (
            f"UPPER(TRIM(COALESCE(CAST({qi(analysis_columns['orderstatus'])} AS VARCHAR), ''))) "
            f"NOT IN ('CANCELED','CANCELLED','UNAVAILABLE')"
        )
    mart_rows = con.execute(f"SELECT COUNT(*) FROM {qi(analysis_table)}").fetchone()[0]
    customer_count = con.execute(
        f"SELECT {customer_expr} FROM {qi(analysis_table)} WHERE {eligible_where}"
    ).fetchone()[0]
    eligible_item_rows = con.execute(
        f"SELECT COUNT(*) FROM {qi(clean_tables[items_name])} i WHERE {order_match}"
    ).fetchone()[0]
    eligible_source_items = int(eligible_item_rows or 0)
    counts.update({
        "total_source_orders": int(total_orders or 0),
        "eligible_orders": int(eligible_orders or 0),
        "eligible_item_rows": eligible_source_items,
        "eligible_source_items": eligible_source_items,
        "order_mart_rows": int(mart_rows or 0),
        "distinct_customers": int(customer_count or 0),
        "grain_counts_status": "PASS",
    })
    price_ref = f"TRY_CAST(i.{qi(metric)} AS DOUBLE)" if metric else "NULL::DOUBLE"
    price_totals = con.execute(
        f"SELECT SUM({price_ref}), SUM({price_ref}) FILTER (WHERE {order_match}) "
        f"FROM {qi(clean_tables[items_name])} i"
    ).fetchone()
    freight_value = con.execute(
        f"SELECT SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE)) FROM {qi(clean_tables[items_name])} i WHERE {order_match}"
    ).fetchone()[0] if freight else 0.0
    gross = json_safe(price_totals[0])
    eligible_sales = json_safe(price_totals[1])
    delivered_sales = None
    in_flight_sales = None
    delivered_orders_count = None
    in_flight_orders_count = None
    eligible_payment_total = None
    product_plus_freight = json_safe(float(eligible_sales or 0.0) + float(freight_value or 0.0))

    if "orderstatus" in analysis_columns:
        try:
            st_col = qi(analysis_columns["orderstatus"])
            gmv_col = qi(analysis_columns["gmv"]) if "gmv" in analysis_columns else "NULL::DOUBLE"
            pay_col = qi(analysis_columns["paymentvalue"]) if "paymentvalue" in analysis_columns else "NULL::DOUBLE"
            elig_filter = f"COALESCE({qi(analysis_columns['iseligible'])}, TRUE)" if "iseligible" in analysis_columns else eligible_where
            split_row = con.execute(
                f"SELECT "
                f"COALESCE(SUM({gmv_col}) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) = 'delivered'), 0.0), "
                f"COUNT(*) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) = 'delivered'), "
                f"COALESCE(SUM({gmv_col}) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered'), 0.0), "
                f"COUNT(*) FILTER (WHERE LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered'), "
                f"SUM({pay_col}) "
                f"FROM {qi(analysis_table)} WHERE {elig_filter}"
            ).fetchone()
            if split_row:
                delivered_sales = json_safe(split_row[0])
                delivered_orders_count = int(split_row[1] or 0)
                in_flight_sales = json_safe(split_row[2])
                in_flight_orders_count = int(split_row[3] or 0)
                eligible_payment_total = json_safe(split_row[4]) if split_row[4] is not None else None
        except Exception:
            pass

    excluded = json_safe(float(gross or 0.0) - float(eligible_sales or 0.0)) if gross is not None and eligible_sales is not None else None
    payment_diff = (
        json_safe(round(float(eligible_payment_total) - float(product_plus_freight), 2))
        if eligible_payment_total is not None and product_plus_freight is not None else None
    )
    in_flight_status_breakdown: list[dict[str, Any]] = []
    if "orderstatus" in analysis_columns:
        try:
            st_col = qi(analysis_columns["orderstatus"])
            gmv_col = qi(analysis_columns["gmv"]) if "gmv" in analysis_columns else "NULL::DOUBLE"
            elig_filter = f"COALESCE({qi(analysis_columns['iseligible'])}, TRUE)" if "iseligible" in analysis_columns else eligible_where
            bd_rows = con.execute(
                f"SELECT LOWER(COALESCE(CAST({st_col} AS VARCHAR), 'unknown')) AS st, "
                f"COUNT(*)::BIGINT, COALESCE(SUM({gmv_col}), 0.0) "
                f"FROM {qi(analysis_table)} WHERE {elig_filter} "
                f"AND LOWER(COALESCE(CAST({st_col} AS VARCHAR), '')) <> 'delivered' "
                f"GROUP BY 1 ORDER BY 3 DESC"
            ).fetchall()
            in_flight_status_breakdown = [
                {"status": str(r[0]), "orders": int(r[1] or 0), "gmv": round(float(r[2] or 0.0), 2)}
                for r in bd_rows
            ]
        except Exception:
            pass
    totals.update({
        "gross_sales_value": gross,
        "matched_returns_value": 0.0,
        "excluded_cancelled_sales_value": excluded,
        "net_revenue_value": eligible_sales,
        "all_eligible_revenue": product_plus_freight,
        "net_reconciled_revenue_value": product_plus_freight,
        "net_merchandise_revenue": eligible_sales,
        "recognized_delivered_revenue": delivered_sales,
        "recognized_delivered_orders": delivered_orders_count,
        "in_flight_pending_gmv": in_flight_sales,
        "in_flight_pending_orders": in_flight_orders_count,
        "in_flight_status_breakdown": in_flight_status_breakdown,
        "eligible_payment_total": eligible_payment_total,
        "product_plus_freight_revenue": product_plus_freight,
        "product_plus_freight_total": product_plus_freight,
        "price_plus_freight_vs_payment_diff": payment_diff,
        "primary_revenue_label": "Net Merchandise Revenue",
        "primary_revenue_value": eligible_sales,
        "metric_column": analysis_columns.get("gmv") or metric or "gmv",
        "shipping_fees_manual_adjustments": json_safe(freight_value or 0.0),
        "non_merchandise_label": "Shipping / Freight Revenue",
    })
    try:
        existing_q = int(con.execute(
            "SELECT COUNT(*) FROM _datapilot_business_quarantine WHERE source_table = ?",
            [orders_name],
        ).fetchone()[0] or 0)
    except duckdb.Error:
        con.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _datapilot_business_quarantine ("
            "source_table VARCHAR, source_row_number BIGINT, quarantine_reason VARCHAR, source_values_json JSON)"
        )
        existing_q = 0
    if existing_q == 0 and int(total_orders or 0) > int(eligible_orders or 0):
        order_cols = columns_for(con, clean_tables[orders_name])
        row_id_col = qi("__agent_source_row__") if any(c["name"] == "__agent_source_row__" for c in order_cols) else "rowid"
        json_args = ", ".join(
            f"{ql(str(c['name']))}, o.{qi(str(c['name']))}"
            for c in order_cols
            if not is_internal_column(str(c["name"]))
        )
        con.execute(
            f"INSERT INTO _datapilot_business_quarantine "
            f"SELECT ?, CAST(o.{row_id_col} AS BIGINT), "
            f"'Order status canceled or unavailable (excluded from eligible revenue)', "
            f"json_object({json_args}) "
            f"FROM {qi(clean_tables[orders_name])} o WHERE NOT ({eligible_status})",
            [orders_name],
        )
    revenue_bridge = build_revenue_bridge(totals)
    totals["revenue_bridge"] = revenue_bridge["steps"]
    totals["revenue_bridge_foots"] = bool(revenue_bridge["foots"])
    totals["revenue_bridge_difference"] = revenue_bridge.get("net_difference") if revenue_bridge.get("difference") == 0.0 else revenue_bridge.get("difference")
    return {
        "orders_table": orders_name,
        "row_counts": {
            "eligible_rows": int(eligible_orders or 0),
            "business_rule_quarantined_rows": max(0, int(total_orders or 0) - int(eligible_orders or 0)),
            "grain_counts": counts,
        },
        "metric_totals": totals,
        "entity_coverage": {"distinct_identified_entities": int(customer_count or 0), "eligible_orders": int(eligible_orders or 0)},
    }


def plan_commerce_payment_method(
    question: str,
    table_schemas: list[dict[str, Any]] | None,
    *,
    q_ident: Callable[[str], str] = qi,
    metrics_registry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Plan payment-method totals when the run catalog verifies payment columns."""
    if not re.search(r"\bpayment(?:[_ ]method|[_ ]type|s?\s+method|s?\s+type)|how\s+.*pay\b", question, re.I):
        return None
    tables = [table for table in (table_schemas or []) if isinstance(table, dict) and table.get("name")]
    candidates = []
    for table in tables:
        columns = {
            str(column.get("name") or "").casefold(): str(column.get("name") or "")
            for column in table.get("columns", []) if isinstance(column, dict) and column.get("name")
        }
        if "payment_type" in columns and "payment_value" in columns:
            candidates.append((table, columns))
    if not candidates:
        return None
    table, columns = next(
        (candidate for candidate in candidates if "payment" in str(candidate[0]["name"]).casefold()),
        candidates[0],
    )
    table_name = q_ident(str(table["name"]))
    payment_type = q_ident(columns["payment_type"])
    payment_value = q_ident(columns["payment_value"])
    order_id = columns.get("order_id")
    wants_unfiltered = bool(re.search(
        r"\b(?:raw|unfiltered|including\s+cancel(?:ed|led)|all\s+(?:order\s+)?statuses|before\s+exclusions)\b",
        question,
        re.I,
    ))
    canonical_orders = (metrics_registry or {}).get("canonical_orders") if isinstance(metrics_registry, dict) else None
    has_defined_eligibility = isinstance(canonical_orders, dict) and bool(canonical_orders.get("eligibility_column")) and bool(canonical_orders.get("excluded_statuses"))
    eligibility_join = ""
    if order_id and not wants_unfiltered and has_defined_eligibility:
        elig_status_col = str(canonical_orders.get("eligibility_column") or "").strip().casefold()
        excluded_list = [str(s).strip().lower() for s in (canonical_orders.get("excluded_statuses") or []) if str(s).strip()]
        excluded_sql = ", ".join("'" + s.replace("'", "''") + "'" for s in excluded_list)
        for order_candidate in tables:
            oc_cols = {
                str(c.get("name") or "").casefold(): str(c.get("name") or "")
                for c in order_candidate.get("columns", []) if isinstance(c, dict) and c.get("name")
            }
            o_name = str(order_candidate.get("name") or "")
            if (
                "order_id" in oc_cols
                and (elig_status_col in oc_cols or "order_status" in oc_cols or "status" in oc_cols)
                and "payment" not in o_name.casefold()
                and "item" not in o_name.casefold()
                and "review" not in o_name.casefold()
            ):
                status_col = oc_cols.get(elig_status_col) or oc_cols.get("order_status") or oc_cols.get("status")
                o_table_ref = q_ident(o_name)
                o_id_ref = q_ident(oc_cols["order_id"])
                o_st_ref = q_ident(status_col)
                eligibility_join = (
                    f" JOIN (SELECT DISTINCT CAST({o_id_ref} AS VARCHAR) AS _elig_oid FROM {o_table_ref} "
                    f"WHERE COALESCE(NULLIF(LOWER(TRIM(CAST({o_st_ref} AS VARCHAR))), ''), 'unknown') "
                    f"NOT IN ({excluded_sql})) _elig "
                    f"ON TRIM(CAST(p.{q_ident(order_id)} AS VARCHAR)) = TRIM(_elig._elig_oid)"
                )
                break
    orders = f", COUNT(DISTINCT CAST(p.{q_ident(order_id)} AS VARCHAR)) AS \"Order Count\"" if order_id else ""
    sql = (
        f"SELECT COALESCE(NULLIF(TRIM(CAST(p.{payment_type} AS VARCHAR)), ''), 'Unknown') AS \"Payment Type\", "
        f"COUNT(*) AS \"Payment Records\"{orders}, "
        f"ROUND(COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0), 2) AS \"Total Payment Value\", "
        f"ROUND(100.0 * COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0) / "
        f"NULLIF(SUM(COALESCE(SUM(TRY_CAST(p.{payment_value} AS DOUBLE)), 0)) OVER (), 0), 2) AS \"Share (%)\", "
        f"ROUND(AVG(TRY_CAST(p.{payment_value} AS DOUBLE)), 2) AS \"Average Payment Value\" "
        f"FROM {table_name} p{eligibility_join} WHERE p.{payment_type} IS NOT NULL GROUP BY 1 "
        f"ORDER BY SUM(TRY_CAST(p.{payment_value} AS DOUBLE)) DESC NULLS LAST LIMIT 20"
    )
    return {
        "intent": "payment_method_breakdown",
        "sql": sql,
        "title": "Payment Methods",
        "metric": columns["payment_value"],
        "dimension": columns["payment_type"],
        "time_col": None,
        "grain": None,
        "top_n": 20,
        "unit_hint": "",
        "unit_hints": {"Total Payment Value": "currency", "Average Payment Value": "currency", "Share (%)": "percent"},
        "source_columns": {"Payment Type": columns["payment_type"], "Payment Value": columns["payment_value"]},
        "primary_metric_column": columns["payment_value"],
    }


def plan_commerce_delivery_review(
    question: str,
    table_schemas: list[dict[str, Any]] | None,
    *,
    q_ident: Callable[[str], str] = qi,
) -> dict[str, Any] | None:
    """Compare review scores by delivery status using order delivery timestamps."""
    if not re.search(r"\b(review|rating)\b", question, re.I) or not re.search(
        r"\b(deliver(?:y|ies|ed)?|late|delayed|on[- ]?time)\b", question, re.I
    ):
        return None
    if re.search(r"\b(?:by\s+month|monthly|by\s+week|weekly|by\s+quarter|quarterly|by\s+year|yearly|trend)\b", question, re.I):
        return None
    tables = [table for table in (table_schemas or []) if isinstance(table, dict) and table.get("name")]

    def columns_for(table: dict[str, Any]) -> dict[str, str]:
        return {
            str(column.get("name") or "").casefold(): str(column.get("name") or "")
            for column in table.get("columns", []) if isinstance(column, dict) and column.get("name")
        }

    review_candidates = [
        (table, columns_for(table)) for table in tables
        if {"review_score", "order_id"}.issubset(columns_for(table))
    ]
    order_candidates = []
    for table in tables:
        columns = columns_for(table)
        delivered = next((columns[key] for key in ("order_delivered_customer_date", "order_delivered_date", "delivered_at") if key in columns), None)
        estimated = next((columns[key] for key in ("order_estimated_delivery_date", "estimated_delivery_date", "estimated_delivery_at") if key in columns), None)
        if "order_id" in columns and delivered and estimated:
            order_candidates.append((table, columns, delivered, estimated))
    if not review_candidates or not order_candidates:
        return None
    review_table, review_columns = next(
        (c for c in review_candidates if "review" in str(c[0]["name"]).casefold()),
        review_candidates[0],
    )
    order_table, order_columns, delivered_name, estimated_name = next(
        (c for c in order_candidates if "order" in str(c[0]["name"]).casefold()),
        order_candidates[0],
    )
    review_ref = q_ident(str(review_table["name"]))
    order_ref = q_ident(str(order_table["name"]))
    review_key = q_ident(review_columns["order_id"])
    order_key = q_ident(order_columns["order_id"])
    review_score = q_ident(review_columns["review_score"])
    status_col = order_columns.get("order_status") or order_columns.get("status")
    eligible_where = ""
    if status_col:
        eligible_where = (
            f" WHERE COALESCE(NULLIF(LOWER(TRIM(CAST(o.{q_ident(status_col)} AS VARCHAR))), ''), 'unknown') "
            f"NOT IN ('canceled', 'cancelled', 'unavailable')"
        )
    delivered = f"TRY_CAST(o.{q_ident(delivered_name)} AS TIMESTAMP)"
    estimated = f"TRY_CAST(o.{q_ident(estimated_name)} AS TIMESTAMP)"
    sql = (
        f"WITH rev AS ("
        f"SELECT TRIM(CAST({review_key} AS VARCHAR)) AS order_id, "
        f"AVG(TRY_CAST({review_score} AS DOUBLE)) AS review_score "
        f"FROM {review_ref} WHERE {review_key} IS NOT NULL GROUP BY 1"
        f"), joined AS ("
        f"SELECT CAST(o.{order_key} AS VARCHAR) AS order_id, r.review_score AS review_score, "
        f"{delivered} AS delivered_at, {estimated} AS estimated_at "
        f"FROM {order_ref} o "
        f"LEFT JOIN rev r ON TRIM(CAST(o.{order_key} AS VARCHAR)) = r.order_id"
        f"{eligible_where}"
        f"), timestamped AS ("
        f"SELECT * FROM joined WHERE delivered_at IS NOT NULL AND estimated_at IS NOT NULL"
        f") SELECT "
        f"CASE WHEN delivered_at <= estimated_at THEN 'On time' ELSE 'Late' END AS \"Delivery Status\", "
        f"COUNT(DISTINCT order_id)::BIGINT AS \"Orders with Dates\", "
        f"ROUND(100.0 * COUNT(DISTINCT order_id) / NULLIF((SELECT COUNT(DISTINCT order_id) FROM timestamped), 0), 2) AS \"Share of Timestamped Orders (%)\", "
        f"COUNT(DISTINCT CASE WHEN review_score IS NOT NULL THEN order_id END)::BIGINT AS \"Reviewed Orders\", "
        f"ROUND(AVG(review_score), 2) AS \"Average Review Score\", "
        f"ROUND(AVG(CASE WHEN delivered_at > estimated_at "
        f"THEN DATE_DIFF('day', CAST(estimated_at AS DATE), CAST(delivered_at AS DATE)) END), 2) AS \"Average Delay Days\" "
        f"FROM timestamped GROUP BY 1 ORDER BY 1"
    )
    return {
        "intent": "delivery_review_comparison",
        "sql": sql,
        "title": "Review Scores & SLA Rate by Delivery Status (Timestamped Eligible Orders)",
        "metric": review_columns["review_score"],
        "dimension": "Delivery Status",
        "time_col": delivered_name,
        "grain": "eligible orders with delivered and estimated timestamps",
        "top_n": 2,
        "unit_hint": "",
        "unit_hints": {
            "Orders with Dates": "count",
            "Share of Timestamped Orders (%)": "percent",
            "Reviewed Orders": "count",
            "Average Review Score": "score",
            "Average Delay Days": "days",
        },
        "source_columns": {
            "Review Score": review_columns["review_score"],
            "Delivered Date": delivered_name,
            "Estimated Delivery Date": estimated_name,
        },
        "primary_metric_column": review_columns["review_score"],
    }


def load_legacy_domain_evidence_item(dir_path: Path) -> dict[str, Any] | None:
    """Load legacy domain analysis JSON as a normalized Ask AI evidence item when present."""
    doc = _read_json_safe(dir_path / LEGACY_DOMAIN_ANALYSIS_FILENAME, {})
    kpis = doc.get("kpis") if isinstance(doc, dict) else None
    if isinstance(kpis, dict) and kpis:
        normalized = legacy_domain_registry_kpis(kpis)
        return {
            "label": COMMERCE_KPI_EVIDENCE_LABEL,
            "facts": {
                k: v for k, v in {**kpis, **normalized}.items()
                if isinstance(v, (str, int, bool)) or (isinstance(v, float) and math.isfinite(v))
            },
        }
    return None


def legacy_population_funnel_overrides(
    run_dir: Path,
    recon_counts: dict[str, Any],
) -> dict[str, int | None]:
    """Read raw/eligible/positive/SLA order counts from legacy domain artifacts when present."""
    doc = _read_json_safe(run_dir / LEGACY_DOMAIN_ANALYSIS_FILENAME, {}) or {}
    kpis = legacy_domain_registry_kpis(doc.get("kpis") if isinstance(doc, dict) else None)
    elig = (doc.get("eligibility") if isinstance(doc, dict) else None) or {}
    return {
        "raw_orders": kpis.get("total_orders") or elig.get("raw_orders") or recon_counts.get("raw_ingested_rows"),
        "eligible_orders": kpis.get("eligible_orders") or elig.get("eligible_orders_analyzed") or recon_counts.get("eligible_rows"),
        "positive_orders": kpis.get("positive_revenue_orders") or elig.get("positive_metric_orders"),
        "delivered_timestamped_orders": kpis.get("sla_eligible_delivered_orders") or elig.get("delivered_timestamped_orders"),
    }


def legacy_llm_delivery_or_gmv_answer(
    evidence: list[dict[str, Any]],
    words: set[str],
    format_metric: Callable[[Any], str | None],
) -> str | None:
    """Answer delivery-review or GMV/orders facts using normalized or legacy evidence keys."""
    if (words & {"review", "reviews", "rating", "score", "scores"}) and (
        words & {"deliver", "delivered", "delivery", "deliveries", "late", "delayed", "time"}
    ):
        for item in evidence:
            facts = item.get("facts")
            if not isinstance(facts, dict):
                continue
            on_time = format_metric(facts.get("on_time_delivery_review_average", facts.get("olist_on_time_delivery_review_average")))
            late = format_metric(facts.get("late_delivery_review_average", facts.get("olist_late_delivery_review_average")))
            if on_time and late:
                gap = format_metric(facts.get("late_delivery_review_score_gap", facts.get("olist_late_delivery_review_score_gap")))
                reviewed = format_metric(facts.get("reviewed_delivery_order_count", facts.get("olist_reviewed_delivery_order_count")))
                extra = f" (a {gap}-point difference across {reviewed} reviewed orders)" if gap and reviewed else ""
                return f"On-time deliveries average a review score of {on_time} compared to {late} for late deliveries{extra} [{item['id']}]."
            dr_rows = facts.get("delivery_review_rows")
            if isinstance(dr_rows, list) and dr_rows:
                rendered = [
                    f"{str(r.get('delivery_status') or '').strip()}: {format_metric(r.get('average_review_score'))} avg score"
                    + (f" ({format_metric(r.get('orders'))} orders)" if format_metric(r.get("orders")) else "")
                    for r in dr_rows
                    if isinstance(r, dict) and str(r.get("delivery_status") or "").strip() and format_metric(r.get("average_review_score"))
                ]
                if rendered:
                    return f"Review score comparison by delivery status: {'; '.join(rendered)} [{item['id']}]."

    asks_gmv_and_orders = bool(words & {"gmv", "revenue", "sales"}) and bool(words & {"order", "orders"})
    if asks_gmv_and_orders:
        for item in evidence:
            facts = item.get("facts")
            if not isinstance(facts, dict):
                continue
            gmv = format_metric(facts.get("gross_merchandise_value", facts.get("olist_gross_merchandise_value")))
            elig = format_metric(facts.get("eligible_orders", facts.get("olist_eligible_orders")))
            tot = format_metric(facts.get("total_orders", facts.get("olist_total_orders")))
            if gmv and elig and tot:
                return f"Total GMV is {gmv} across {elig} eligible orders (and {tot} full-population orders) [{item['id']}]."
    return None


def legacy_commerce_artifact_query(
    question: str,
    run_dir: Path,
    q_words: set[str],
    q_lower: str,
    registry: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve Ask AI requests against precomputed commerce / legacy domain artifacts."""
    legacy_doc = _read_json_safe(run_dir / LEGACY_DOMAIN_ANALYSIS_FILENAME, {}) or {}
    legacy_kpis = legacy_domain_registry_kpis(legacy_doc.get("kpis") if isinstance(legacy_doc, dict) else {})
    sla_reg = registry.get("delivery_sla") if isinstance(registry.get("delivery_sla"), dict) else {}

    # 1. SLA rate
    canonical_sla = _finite_float(legacy_kpis.get("delivery_sla_breach_rate"))
    if canonical_sla is None and sla_reg.get("late_delivery_rate_pct") is not None:
        raw_pct = _finite_float(sla_reg.get("late_delivery_rate_pct"))
        canonical_sla = (raw_pct / 100.0) if raw_pct is not None else None
    if (
        (q_words & {"late", "delayed", "sla", "breach"})
        and (q_words & {"deliver", "delivered", "delivery", "deliveries", "rate", "percent", "percentage", "share"})
        and not (q_words & {"review", "reviews", "rating", "score", "scores"})
        and not re.search(r"\b(?:by|per)\s+(?:month|week|day|year|quarter|state|category)\b", q_lower)
        and canonical_sla is not None
    ):
        sla_row: dict[str, Any] = {
            "scope": "All delivered eligible orders with valid delivery and estimated calendar dates",
            "delivery_sla_breach_rate_pct": round(canonical_sla * 100.0, 2),
        }
        if _finite_float(legacy_kpis.get("sla_eligible_delivered_orders")) is not None:
            sla_row["delivered_eligible_orders"] = int(float(legacy_kpis["sla_eligible_delivered_orders"]))
        if _finite_float(legacy_kpis.get("late_delivery_count")) is not None:
            sla_row["late_orders"] = int(float(legacy_kpis["late_delivery_count"]))
        return {
            "status": "ok",
            "columns": list(sla_row.keys()),
            "rows": [sla_row],
            "truncated": False,
            "plan": {"intent": "delivery_sla_summary", "title": "Canonical Delivery SLA Breach Rate", "unit_hint": "percent", "primary_metric_column": "delivery_sla_breach_rate_pct"},
        }

    # 2. Payment fallback from legacy domain doc
    wants_unfiltered = bool(re.search(r"\b(?:raw|unfiltered|including\s+cancel(?:ed|led)|all\s+(?:order\s+)?statuses|before\s+exclusions)\b", q_lower))
    if (
        (re.search(r"\bpayment(?:s)?\s*(?:_|\s)?(?:method|methods|type|types)\b", q_lower) or (q_words & {"credit", "boleto", "voucher", "debit"}) or ((q_words & {"payment", "payments", "pay"}) and (q_words & {"share", "breakdown", "compare", "comparison", "distribution", "mix", "top", "most", "value"})))
        and not (q_words & {"missing", "null"})
        and not wants_unfiltered
        and isinstance(legacy_doc.get("payment_methods"), list)
        and not (run_dir / "payment_method_breakdown.csv").is_file()
    ):
        raw_list = [r for r in legacy_doc["payment_methods"] if isinstance(r, dict) and r.get("payment_type") != "not_defined"]
        total_val = sum(_finite_float(r.get("payment_value")) or 0.0 for r in raw_list)
        pay_rows = []
        for r in raw_list:
            pt = str(r.get("payment_type") or "").strip()
            oc = _finite_float(r.get("orders"))
            pv = _finite_float(r.get("payment_value"))
            if pt and oc is not None and pv is not None:
                pay_rows.append({"payment_type": pt, "orders": int(oc), "payment_value": round(pv, 2), "share_pct": round(pv * 100.0 / total_val, 2) if total_val > 0 else 0.0})
        if pay_rows:
            return {
                "status": "ok", "columns": list(pay_rows[0].keys()), "rows": pay_rows, "truncated": False,
                "canonical_metrics": {"total_eligible_payment_value": round(total_val, 2)},
                "plan": {"intent": "payment_method_breakdown", "title": "Payment Method Comparison (Eligible Orders)", "dimension": "payment_type", "unit_hint": "", "unit_hints": {"payment_value": "currency", "share_pct": "percent", "orders": "count"}, "primary_metric_column": "payment_value"},
            }

    # 3. Top states fallback from legacy domain doc
    if (q_words & {"state", "states"}) and not (q_words & {"bottom", "worst", "lowest", "least"}):
        state_rows = []
        if isinstance(legacy_doc.get("top_states"), list):
            for entry in legacy_doc["top_states"][:10]:
                if not isinstance(entry, dict):
                    continue
                st = str(entry.get("customer_state") or entry.get("state") or "").strip()
                gmv = _finite_float(entry.get("gmv", entry.get("product_revenue")))
                share = _finite_float(entry.get("share_pct"))
                if st and gmv is not None:
                    state_rows.append({"customer_state": st, "gmv": round(gmv, 2), "share_pct": round(share, 2) if share is not None else None})
        if state_rows:
            return {
                "status": "ok", "columns": ["customer_state", "gmv", "share_pct"], "rows": state_rows, "truncated": False,
                "plan": {"intent": "top_n", "dimension": "customer_state", "title": "Top Customer States by GMV", "unit_hint": "currency", "primary_metric_column": "gmv"},
            }

    # 4. Top categories fallback from legacy domain doc
    if (q_words & {"category", "categories"}) and not (q_words & {"bottom", "worst", "lowest", "least", "profit", "margin", "discount", "missing", "null"}) and isinstance(legacy_doc.get("top_categories"), list):
        cat_rows = []
        for entry in legacy_doc["top_categories"][:10]:
            if not isinstance(entry, dict):
                continue
            cname = str(entry.get("category_english") or entry.get("category") or "").strip()
            gmv = _finite_float(entry.get("total_item_revenue", entry.get("gmv")))
            units = _finite_float(entry.get("units_sold", entry.get("order_items")))
            if cname and gmv is not None:
                cat_rows.append({"product_category": cname, "gmv": round(gmv, 2), "units_sold": int(units) if units is not None else 0})
        if cat_rows:
            total_cat_gmv = _finite_float((registry.get("canonical_revenue") or {}).get("value") if isinstance(registry, dict) else None) or 0.0
            return {
                "status": "ok", "columns": list(cat_rows[0].keys()), "rows": cat_rows, "truncated": False,
                "canonical_metrics": {"total_eligible_category_gmv": round(total_cat_gmv, 2)} if total_cat_gmv > 0 else {},
                "plan": {"intent": "category_breakdown", "dimension": "product_category", "title": "Top Product Categories by GMV and Share", "unit_hint": "", "unit_hints": {"gmv": "currency", "units_sold": "count"}, "primary_metric_column": "gmv"},
            }

    # 5. Headline GMV + orders fallback
    if (q_words & {"gmv", "revenue", "sales"}) and (q_words & {"order", "orders"}) and not (q_words & {"category", "categories", "state", "states", "payment", "month", "monthly", "delivery", "late", "review"}) and not re.search(r"\b(?:by|per)\b", q_lower):
        row_data: dict[str, Any] = {}
        gmv_val = _finite_float(legacy_kpis.get("gross_merchandise_value"))
        elig_val = _finite_float(legacy_kpis.get("eligible_orders"))
        tot_val = _finite_float(legacy_kpis.get("total_orders"))
        if gmv_val is not None:
            row_data["total_gmv"] = round(gmv_val, 2)
        if elig_val is not None:
            row_data["eligible_orders"] = int(elig_val)
        if tot_val is not None:
            row_data["full_population_orders"] = int(tot_val)
        if not row_data and isinstance(registry, dict):
            rev = _finite_float((registry.get("canonical_revenue") or {}).get("value") if isinstance(registry.get("canonical_revenue"), dict) else None)
            ords = _finite_float((registry.get("canonical_orders") or {}).get("value") if isinstance(registry.get("canonical_orders"), dict) else None)
            if rev is not None:
                row_data["total_gmv"] = round(rev, 2)
            if ords is not None:
                row_data["eligible_orders"] = int(ords)
        if row_data:
            return {
                "status": "ok", "columns": list(row_data.keys()), "rows": [row_data], "truncated": False,
                "plan": {"intent": "headline_summary", "title": "Canonical GMV and Order Scope", "unit_hint": "currency", "primary_metric_column": "total_gmv"},
            }
    return None
