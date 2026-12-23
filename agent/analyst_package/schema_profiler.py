"""Automated domain, grain, metric & dimension auto-discovery for DataPilot AI."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Domain indicators
DOMAIN_INDICATORS = {
    "ecommerce": {
        "tables": ["order", "item", "product", "customer", "cart", "payment", "shipment", "refund", "inventory"],
        "columns": ["revenue", "gmv", "sales", "price", "quantity", "sku", "stockcode", "order_id", "invoice", "customer_id", "product_id", "category", "brand", "shipping", "freight", "discount", "promotion", "coupon"],
        "metrics": ["revenue", "gmv", "sales", "order_value", "aov", "conversion_rate", "cart_abandonment", "repeat_rate"],
        "grain": "order_line",
        "entity_types": ["customer", "product", "order", "seller"]
    },
    "saas_subscription": {
        "tables": ["subscription", "account", "user", "plan", "billing", "usage", "feature", "event", "churn", "renewal"],
        "columns": ["mrr", "arr", "subscription_id", "plan", "tier", "status", "start_date", "end_date", "trial_end", "churn_date", "renewal_date", "seats", "usage", "feature_flag", "payment_method", "invoice_amount", "ltv", "cac", "payback_period"],
        "metrics": ["mrr", "arr", "churn_rate", "expansion_revenue", "contraction_revenue", "net_revenue_retention", "ltv", "cac", "payback", "active_users", "dau", "mau"],
        "grain": "subscription",
        "entity_types": ["account", "user", "subscription", "plan"],
        "dimensions": ["plan", "tier", "status", "billing_cycle", "channel"]
    },
    "hr_attrition": {
        "tables": ["employee", "department", "position", "salary", "performance", "leave", "termination", "hire", "promotion", "training"],
        "columns": ["employee_id", "department", "role", "title", "level", "hire_date", "termination_date", "tenure", "salary", "bonus", "performance_rating", "age", "gender", "location", "manager_id", "employment_status", "attrition_risk", "engagement_score", "overtime_hours"],
        "metrics": ["attrition_rate", "headcount", "avg_tenure", "avg_salary", "promotion_rate", "engagement_score", "overtime_hours", "time_to_fill", "cost_per_hire"],
        "grain": "employee",
        "entity_types": ["employee", "department", "manager", "role"],
        "dimensions": ["department", "role", "location", "gender", "employment_status", "performance_rating"]
    },
    "healthcare_clinical": {
        "tables": ["patient", "encounter", "diagnosis", "procedure", "medication", "lab_result", "vital", "provider", "facility", "claim", "admission", "discharge"],
        "columns": ["patient_id", "encounter_id", "admission_date", "discharge_date", "length_of_stay", "diagnosis_code", "icd10", "procedure_code", "cpt", "medication", "dosage", "lab_value", "vital_sign", "provider_id", "facility_id", "drg", "severity", "readmission", "mortality", "cost", "reimbursement"],
        "metrics": ["avg_los", "readmission_rate", "mortality_rate", "cost_per_case", "reimbursement_rate", "patient_volume", "provider_efficiency", "quality_score"],
        "grain": "encounter",
        "entity_types": ["patient", "provider", "facility", "diagnosis", "payer"],
        "dimensions": ["diagnosis_code", "facility", "provider", "severity", "department"]
    },
    "support_ticket": {
        "tables": ["ticket", "agent", "customer", "category", "sla", "resolution", "satisfaction", "escalation", "knowledge_base"],
        "columns": ["ticket_id", "created_at", "resolved_at", "first_response_at", "status", "priority", "category", "subcategory", "agent_id", "customer_id", "sla_breach", "resolution_time", "first_contact_resolution", "reopen_count", "csat_score", "nps", "channel", "language", "product_area"],
        "metrics": ["avg_resolution_time", "first_response_time", "fcr_rate", "sla_compliance", "csat", "nps", "ticket_volume", "backlog", "agent_utilization", "reopen_rate"],
        "grain": "ticket",
        "entity_types": ["customer", "agent", "category", "product_area"],
        "dimensions": ["status", "priority", "category", "channel", "agent_id"]
    },
    "marketing_campaign": {
        "tables": ["campaign", "ad", "impression", "click", "conversion", "lead", "channel", "creative", "audience", "attribution"],
        "columns": ["campaign_id", "ad_id", "impression", "click", "conversion", "spend", "revenue", "roas", "cpa", "cpc", "cpm", "ctr", "cvr", "channel", "platform", "creative_id", "audience_segment", "attribution_model", "touchpoint", "date", "budget", "bid"],
        "metrics": ["roas", "cpa", "ctr", "cvr", "cpc", "cpm", "spend", "revenue", "conversions", "impressions", "clicks", "leads", "mql", "sql"],
        "grain": "impression_or_click",
        "entity_types": ["campaign", "creative", "channel", "audience", "ad"],
        "dimensions": ["channel", "platform", "audience_segment", "campaign_id"]
    },
    "supply_chain_logistics": {
        "tables": ["shipment", "order", "warehouse", "carrier", "route", "inventory", "sku", "supplier", "purchase_order", "receipt", "delivery"],
        "columns": ["shipment_id", "order_id", "tracking_number", "origin", "destination", "carrier", "service_level", "pickup_date", "delivery_date", "estimated_delivery", "weight", "volume", "dimensions", "freight_cost", "fuel_surcharge", "accessorial", "warehouse_id", "sku", "quantity", "unit_cost", "inventory_level", "reorder_point", "lead_time", "fill_rate", "on_time_delivery", "damage_rate"],
        "metrics": ["on_time_delivery", "avg_transit_time", "freight_cost_per_unit", "fill_rate", "inventory_turns", "carrier_performance", "damage_rate", "cost_per_shipment", "capacity_utilization"],
        "grain": "shipment",
        "entity_types": ["shipment", "carrier", "warehouse", "sku", "route", "supplier"],
        "dimensions": ["carrier", "service_level", "origin", "destination", "warehouse_id"]
    },
    "finance_accounting": {
        "tables": ["transaction", "account", "journal", "ledger", "budget", "forecast", "vendor", "invoice", "payment", "reconciliation", "tax", "asset", "liability", "equity"],
        "columns": ["transaction_id", "account_code", "account_name", "debit", "credit", "amount", "currency", "exchange_rate", "date", "period", "fiscal_year", "cost_center", "project", "vendor_id", "invoice_number", "payment_terms", "due_date", "payment_date", "gl_code", "dimension", "segment", "budget_amount", "actual_amount", "variance"],
        "metrics": ["revenue", "expense", "net_income", "gross_margin", "operating_margin", "ebitda", "cash_flow", "dso", "dpo", "current_ratio", "debt_to_equity", "variance_pct"],
        "grain": "transaction",
        "entity_types": ["account", "cost_center", "project", "vendor", "dimension", "segment"],
        "dimensions": ["account_name", "cost_center", "project", "segment", "fiscal_year"]
    },
    "banking_lending": {
        "tables": ["loan", "application", "borrower", "credit", "collateral", "payment", "default", "recovery", "portfolio", "underwriting"],
        "columns": ["loan_id", "application_id", "borrower_id", "credit_score", "fico", "loan_amount", "principal", "interest_rate", "apr", "term", "installment", "ltv", "dti", "collateral_value", "delinquent", "default", "prepayment", "origination_date", "maturity_date", "disbursement_date", "repayment_date", "outstanding_balance", "mortgage_type"],
        "metrics": ["default_rate", "delinquency_rate", "recovery_rate", "net_charge_off", "provision", "npl_ratio", "avg_credit_score", "avg_ltv", "portfolio_yield", "loss_given_default"],
        "grain": "loan",
        "entity_types": ["borrower", "loan", "application", "portfolio", "branch"],
        "dimensions": ["loan_type", "term", "credit_grade", "branch", "origination_year"]
    }
}

# Token sets for metric detection
REVENUE_TOKENS = (
    "revenue", "gmv", "netsales", "grosssales", "sales", "turnover", "paymentvalue", "payment",
    "amount", "totalprice", "total", "spend", "income", "value", "price", "mrr", "arr",
    "freight", "shipping", "cost", "expense", "profit", "margin", "budget", "actual", "variance"
)
RATE_TOKENS = ("rate", "ratio", "pct", "percent", "percentage", "score", "rating", "margin", "discount")
ID_RE = re.compile(r"(^|_)(id|key|uuid|guid|zip|zipcode|postal|postcode|code|sku|index|idx|no|num|number|hash|prefix|lat|lng|lon|latitude|longitude)$|.*(_id|_key|_uuid|row_id|record_id)$")


def snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _detect_domain(df: pd.DataFrame, table_name: str = "") -> tuple[str, float]:
    """Detect the most likely domain from column names and table name."""
    all_text = " ".join(df.columns.astype(str)).lower() + " " + table_name.lower()
    scores = {}

    for domain, indicators in DOMAIN_INDICATORS.items():
        score = 0
        # Check table names
        for t in indicators["tables"]:
            if t in all_text:
                score += 3
        # Check column names
        for c in indicators["columns"]:
            if c in all_text:
                score += 2
        # Check metric names
        for m in indicators["metrics"]:
            if m in all_text:
                score += 2
        if score > 0:
            scores[domain] = score

    if not scores:
        return "generic", 0.0

    best_domain = max(scores, key=scores.get)
    max_score = scores[best_domain]
    total = sum(scores.values())
    confidence = max_score / total if total > 0 else 0.0

    return best_domain, min(confidence, 1.0)


def _infer_grain(df: pd.DataFrame, domain: str, entity_col: str | None, order_col: str | None, date_col: str | None) -> str:
    """Infer the analytical grain of the dataset."""
    if domain in DOMAIN_INDICATORS:
        indicators = DOMAIN_INDICATORS[domain]
        grain = indicators.get("grain", "record")
        # Ensure grain matches column content if possible
        if entity_col and grain == "record":
            return "entity"
        return grain

    # Fallback heuristics
    if order_col and entity_col:
        return "order_line"
    elif order_col:
        return "order"
    elif entity_col and date_col:
        return "entity_event"
    elif entity_col:
        return "entity"
    return "record"


def _select_primary_metric(
    df: pd.DataFrame,
    domain: str,
    measures: list[str],
    *,
    is_longitudinal: bool = False,
) -> tuple[str | None, str]:
    """Select the primary North-Star metric and its aggregation."""
    if not measures:
        return None, "sum"
    from agent.unit_semantics import recommended_aggregation

    def _pick_agg(col: str) -> str:
        if any(t in snake(col) for t in RATE_TOKENS):
            return "mean"
        return recommended_aggregation(col, is_longitudinal=is_longitudinal)

    # Domain-specific metric preference
    if domain in DOMAIN_INDICATORS:
        preferred = DOMAIN_INDICATORS[domain].get("metrics", [])
        for p in preferred:
            for m in measures:
                if p in snake(m):
                    return m, _pick_agg(m)

    # Generic revenue-like metric selection
    for m in measures:
        c = compact(m)
        for tok in REVENUE_TOKENS:
            if tok in c and not any(b in c for b in ("profit", "cost", "tax", "discount", "freight", "shipping", "fee")):
                return m, _pick_agg(m)

    # Fallback: most complete, most variable numeric column
    best = max(measures, key=lambda m: (df[m].notna().mean(), df[m].std() or 0))
    return best, _pick_agg(best)


def _select_dimensions(df: pd.DataFrame, domain: str, entity_col: str | None, order_col: str | None,
                       date_col: str | None, metric_col: str | None, max_dims: int = 4) -> list[str]:
    """Select top high-signal categorical dimensions."""
    n = len(df)
    if n == 0:
        return []

    # Domain-preferred dimensions
    domain_dims = DOMAIN_INDICATORS.get(domain, {}).get("dimensions", [])

    scored: list[tuple[float, str]] = []
    for col in df.columns:
        if col in [entity_col, order_col, date_col, metric_col] or is_numeric(df[col]):
            continue
        s = df[col]
        nn = int(s.notna().sum())
        if nn < 0.3 * n:
            continue
        nu = int(s.nunique(dropna=True))
        if nu < 2 or nu > min(100, max(20, 0.1 * n)):
            continue

        c = compact(col)
        score = 0.0

        # Domain-specific dimension boost
        for d in domain_dims:
            if d in c:
                score += 5.0

        # Generic dimension quality signals
        if any(tok in c for tok in ("country", "region", "state", "city", "category", "segment", "channel",
                                     "status", "type", "department", "brand", "tier", "class", "product",
                                     "store", "market", "territory", "source", "group", "plan", "service",
                                     "specialty", "provider", "payer", "portfolio", "fund", "campaign")):
            score += 3.0

        if 3 <= nu <= 30:
            score += 2.0
        elif 30 < nu <= 100:
            score += 1.0

        score += 1.0 * float(s.notna().mean())
        score -= 0.02 * nu

        scored.append((score, col))

    scored.sort(key=lambda t: (-t[0], t[1]))
    return [col for _, col in scored[:max_dims]]


def _select_date_axis(df: pd.DataFrame, domain: str, date_cols: list[str]) -> str | None:
    """Select the primary date/time axis."""
    if not date_cols:
        return None

    # Domain-specific date preferences
    date_prefs = {
        "ecommerce": ["order", "purchase", "transaction", "invoice", "sale"],
        "saas_subscription": ["start", "created", "activation", "billing", "renewal"],
        "hr_attrition": ["hire", "start", "termination", "exit", "employment"],
        "healthcare_clinical": ["admission", "encounter", "visit", "service", "procedure"],
        "support_ticket": ["created", "opened", "first_response", "resolved", "closed"],
        "marketing_campaign": ["impression", "click", "conversion", "date", "touchpoint"],
        "supply_chain_logistics": ["pickup", "delivery", "ship", "receipt", "order"],
        "finance_accounting": ["transaction", "posting", "period", "date", "due", "payment"],
        "banking_lending": ["origination", "disbursement", "application", "repayment", "transaction", "date"],
    }

    prefs = date_prefs.get(domain, ["order", "purchase", "transaction", "date", "created", "event"])

    for pref in prefs:
        for col in date_cols:
            if pref in snake(col):
                return col

    # Fallback: most complete date column
    return max(date_cols, key=lambda c: df[c].notna().mean())


def _select_entity_id(df: pd.DataFrame, domain: str, id_cols: list[str]) -> str | None:
    """Select the primary entity identifier (customer/user/patient/account)."""
    if not id_cols:
        return None

    # Domain-specific entity preferences
    entity_prefs = {
        "ecommerce": ["customer", "client", "buyer", "shopper", "user"],
        "saas_subscription": ["account", "customer", "organization", "tenant", "user"],
        "hr_attrition": ["employee", "staff", "worker", "personnel"],
        "healthcare_clinical": ["patient", "member", "beneficiary"],
        "support_ticket": ["customer", "client", "requester", "contact"],
        "marketing_campaign": ["lead", "prospect", "contact", "account"],
        "supply_chain_logistics": ["supplier", "vendor", "carrier", "warehouse"],
        "finance_accounting": ["vendor", "customer", "counterparty", "account"],
        "banking_lending": ["borrower", "applicant", "customer", "client", "account"],
    }

    prefs = entity_prefs.get(domain, ["customer", "client", "user", "account", "member", "patient", "employee"])

    for pref in prefs:
        for col in id_cols:
            if pref in snake(col):
                return col

    # Fallback: first ID column ending with _id/_key that looks like an entity
    entity_like = [c for c in id_cols if re.search(r"(customer|client|user|account|member|patient|employee|vendor|supplier)", snake(c))]
    if entity_like:
        return entity_like[0]

    return id_cols[0]


def discover_schema(df: pd.DataFrame, table_name: str = "",
                    semantic_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Main entry point: dynamically discover domain, grain, metrics, and dimensions.
    """
    # Use semantic profile if available
    if semantic_profile and semantic_profile.get("domain"):
        domain = semantic_profile["domain"]
        confidence = semantic_profile.get("domain_confidence", 1.0)
    else:
        domain, confidence = _detect_domain(df, table_name)

    # Detect date columns
    date_cols = []
    for col in df.columns:
        s = df[col]
        if is_numeric(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
            continue
        nm = snake(col)
        if re.search(r"(date|time|timestamp|_at$|^dt_|_dt$|day$|period|month$)", nm):
            sample = s.dropna().astype("string").head(200)
            if not sample.empty:
                looks_like = sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}", regex=True).mean()
                if looks_like >= 0.8:
                    date_cols.append(col)

    # Detect ID columns
    id_cols = []
    for col in df.columns:
        nm = snake(col)
        s = df[col]
        if ID_RE.search(nm):
            id_cols.append(col)

    # Detect numeric measures
    measures = []
    from agent.unit_semantics import classify_aggregation_semantics

    for col in df.columns:
        s = df[col]
        if not is_numeric(s) or re.search(r"(^|_)(year|month|day|week|quarter|hour)$", snake(col)):
            continue
        _sem = classify_aggregation_semantics(col, is_longitudinal=True)
        _is_explicit = (_sem in {"additive_flow", "stock_snapshot", "rate_or_average"} or any(tok in compact(col) for tok in REVENUE_TOKENS)) and not re.search(r"(^|_)(flag|is_|has_)", snake(col))
        _min_uniq = 2 if _is_explicit else 3
        if s.notna().sum() >= max(5, 0.1 * len(df)) and s.nunique(dropna=True) >= _min_uniq:
            measures.append(col)

    # Select key fields
    date_axis = _select_date_axis(df, domain, date_cols)
    entity_id = _select_entity_id(df, domain, id_cols)
    _is_long = False
    if date_axis and entity_id and date_axis in df.columns and entity_id in df.columns and len(df) >= 4:
        _ent_n = int(df[entity_id].nunique(dropna=True))
        if 0 < _ent_n < len(df) * 0.85 and int(df[date_axis].nunique(dropna=True)) >= 2:
            _is_long = True
    primary_metric, metric_agg = _select_primary_metric(df, domain, measures, is_longitudinal=_is_long)
    dimensions = _select_dimensions(df, domain, entity_id, None, date_axis, primary_metric)
    grain = _infer_grain(df, domain, entity_id, None, date_axis)

    return {
        "domain": domain,
        "domain_confidence": confidence,
        "grain": grain,
        "primary_metric": primary_metric,
        "metric_aggregation": metric_agg,
        "date_axis": date_axis,
        "entity_id": entity_id,
        "dimensions": dimensions,
        "available_measures": measures,
        "available_dimensions": [c for c in df.columns if not is_numeric(df[c]) and c not in id_cols + date_cols],
        "available_id_columns": id_cols,
        "available_date_columns": date_cols,
        "entity_types": DOMAIN_INDICATORS.get(domain, {}).get("entity_types", []),
    }


@dataclass
class ModuleActivation:
    """Determines which specialized analysis modules should run."""
    rfm_cohort: bool = False
    funnel_conversion: bool = False
    attrition_tenure: bool = False
    clinical_quality: bool = False
    sla_ticket: bool = False
    campaign_roi: bool = False
    supply_chain_performance: bool = False
    financial_variance: bool = False

    def any_active(self) -> bool:
        return any(v for v in self.__dict__.values())


def determine_active_modules(discovered: dict[str, Any], df: pd.DataFrame) -> ModuleActivation:
    """
    Determine which specialized analysis modules should activate based on detected schema.
    """
    domain = discovered.get("domain", "")
    entity_id = discovered.get("entity_id")
    date_axis = discovered.get("date_axis")
    primary_metric = discovered.get("primary_metric")
    metric_agg = discovered.get("metric_aggregation", "sum")
    dimensions = discovered.get("dimensions", [])

    activation = ModuleActivation()

    # RFM/Cohort: Customer + Date + Monetary metric (sum)
    if entity_id and date_axis and primary_metric and metric_agg == "sum":
        activation.rfm_cohort = True

    # Funnel/Conversion: Stage/status columns + date + entity
    status_cols = [c for c in dimensions if any(t in snake(c) for t in ("stage", "status", "step", "phase", "funnel", "pipeline"))]
    if status_cols and date_axis and entity_id:
        activation.funnel_conversion = True

    # Attrition/Tenure: HR domain or hire/exit dates + employment status
    if domain == "hr_attrition":
        activation.attrition_tenure = True
    elif entity_id and date_axis:
        hire_cols = [c for c in df.columns if any(t in snake(c) for t in ("hire", "start_date", "employment_date", "join_date"))]
        exit_cols = [c for c in df.columns if any(t in snake(c) for t in ("termination", "exit", "end_date", "leave", "churn"))]
        status_cols = [c for c in df.columns if "status" in snake(c) and any(t in snake(c) for t in ("employ", "active", "inactive", "term"))]
        if hire_cols and (exit_cols or status_cols):
            activation.attrition_tenure = True

    # Clinical Quality: Healthcare domain
    if domain == "healthcare_clinical":
        activation.clinical_quality = True

    # SLA/Ticket: Support domain or ticket + SLA + resolution time
    if domain == "support_ticket":
        activation.sla_ticket = True
    elif any(t in domain for t in ("ticket", "support", "case", "incident")):
        sla_cols = [c for c in df.columns if "sla" in snake(c)]
        resolution_cols = [c for c in df.columns if "resolution" in snake(c) or "response" in snake(c)]
        if sla_cols or resolution_cols:
            activation.sla_ticket = True

    # Campaign ROI: Marketing domain
    if domain == "marketing_campaign":
        activation.campaign_roi = True

    # Supply Chain: Logistics domain
    if domain == "supply_chain_logistics":
        activation.supply_chain_performance = True

    # Financial Variance: Finance domain or budget/actual/variance columns
    if domain == "finance_accounting":
        activation.financial_variance = True
    elif any(c for c in df.columns if any(t in snake(c) for t in ("budget", "actual", "variance", "forecast"))):
        activation.financial_variance = True

    return activation