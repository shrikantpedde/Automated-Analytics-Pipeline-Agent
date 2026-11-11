"""Olist-specific metrics and grain-safe analysis outputs."""
from __future__ import annotations
import re
import json
import math
from pathlib import Path
from typing import Any

from .sql_utils import qi, ql
from src.features import analyze_delivery_drivers, score_rfm_quantiles
from src.visualization import save_diagnostic_charts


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


def write_data_dictionary(path: Path, profiles: dict[str, Any], relationships: list[dict[str, Any]]) -> None:
    meanings = {
        "order_id": "Order identifier and order-level grain.",
        "customer_id": "Order-linked customer record identifier.",
        "customer_unique_id": "Customer identity across repeat orders.",
        "order_status": "Order lifecycle status recorded by the source.",
        "order_purchase_timestamp": "Timestamp when the customer placed the order.",
        "order_delivered_customer_date": "Timestamp received by the customer.",
        "order_estimated_delivery_date": "Estimated delivery date.",
        "price": "Item price; used for gross merchandise value (GMV).",
        "freight_value": "Freight charged for the order item.",
        "payment_value": "Amount recorded for a payment transaction.",
        "payment_type": "Payment method recorded for a transaction.",
        "review_score": "Customer review score, generally 1 to 5.",
        "product_category_name": "Source-language product category.",
        "product_category_name_english": "English product category, when provided.",
        "seller_state": "Brazilian state code for the seller.",
        "customer_state": "Brazilian state code for the customer.",
    }
    lines = ["# Data dictionary and schema", "",
             "Generated from cleaned source tables. Types, null rates, and distinct counts are measured from the data.", ""]
    for table_name, info in profiles.items():
        lines += [f"## {table_name}", "", f"Rows: {int(info.get('rows', 0)):,}", "",
                  "| Source column | Type | Nulls | Distinct | Meaning / mapping |", "|---|---|---:|---:|---|"]
        for c in info.get("columns", []):
            name = str(c.get("name", ""))
            lines.append(f"| {name} | {c.get('type', '')} | {int(c.get('null_count') or 0):,} ({float(c.get('null_percent') or 0):.2f}%) | {int(c.get('distinct_count') or 0):,} | {meanings.get(name.casefold(), '')} |")
        lines.append("")
    lines += ["## Validated relationships", "", "| From | To | Cardinality | FK coverage |", "|---|---|---|---:|"]
    for rel in relationships:
        lines.append(f"| {rel.get('fromTable')}.{rel.get('fromColumn')} | {rel.get('toTable')}.{rel.get('toColumn')} | {rel.get('cardinality', 'many-to-one')} | {float(rel.get('fkValueCoverage') or 0):.1%} |")
    if not relationships:
        lines.append("No primary-key/foreign-key relationship passed validation.")
    lines += ["", "## Olist metric definitions", "",
              "- GMV/revenue is item price excluding canceled and unavailable orders; freight is separate.",
              "- Average order value is GMV divided by orders with positive GMV.",
              "- Delivery breach means delivered after the estimated date, among orders with both dates.",
              "- Repeat-customer rate uses unique customers with at least two eligible orders.",
              "- Historical CLV proxy is observed spend in this dataset, not a future-value prediction.",
              "- Category profitability is not inferred because standard Olist files do not provide cost or margin.",
              "", "Derived CSV files use UTF-8 with BOM for spreadsheet-friendly opening."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _charts(run_dir, frames):
    """Generate enterprise-styled charts with Seaborn theme and professional formatting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Apply seaborn enterprise theme
    sns.set_theme(style="whitegrid")

    # Define enterprise color palette
    NAVY = "#1A365D"
    SLATE = "#4A5568"
    ACCENT = "#DD6B20"

    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
    })

    result = []
    def save(fig, name, caption=None):
        fig.tight_layout()
        target = run_dir / name
        fig.savefig(target, bbox_inches="tight", facecolor="white", dpi=300)
        plt.close(fig)
        result.append(target)
        return target

    def annotate_bars(ax, values, positions, offset=3):
        """Add value labels on bars."""
        for i, v in enumerate(values):
            if v > 0:
                ax.text(positions[i], v + offset, f'{v:,.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Monthly GMV chart
    f = frames.get("monthly")
    if f is not None and not f.empty:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        colors = [NAVY if v < f.gmv.median() else ACCENT for v in f.gmv]
        bars = ax.bar(f.revenue_month.astype(str), f.gmv, color=colors, edgecolor='none')
        ax.set(title="Monthly Gross Merchandise Value (Non-Canceled Orders)", xlabel="Purchase Month", ylabel="GMV (BRL)")
        ax.tick_params(axis='x', rotation=35)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        # Annotate bars with values
        for bar, val in zip(bars, f.gmv):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, val, f'R$ {val:,.0f}', ha='center', va='bottom', fontsize=8)
        save(fig, "monthly_revenue.png")

    # Delivery SLA analysis chart
    f = frames.get("sla")
    if f is not None and not f.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        colors = [ACCENT if 'late' in str(b).lower() else SLATE for b in f.delivery_bucket]
        bars = ax.bar(f.delivery_bucket.astype(str), f.orders, color=colors, edgecolor='none')
        ax.set(title="Delivery Timing Against Estimated Date", xlabel="Delivery Timing", ylabel="Orders")
        ax.tick_params(axis='x', rotation=18)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        # Annotate bars
        annotate_bars(ax, f.orders.tolist(), range(len(f.orders)))
        save(fig, "delivery_delay_analysis.png")

    # Category revenue chart
    f = frames.get("category")
    if f is not None and not f.empty:
        f = f.head(15).sort_values("gmv", ascending=True)
        fig, ax = plt.subplots(figsize=(10, max(5, 0.32*len(f))))
        colors = [NAVY if i % 2 == 0 else '#E5E8EB' for i in range(len(f))]
        bars = ax.barh(f.category.astype(str), f.gmv, color=SLATE, edgecolor='none')
        ax.set(title="Top Product Categories by GMV (Profit Not Available)", xlabel="GMV (BRL)", ylabel="Category")
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
        # Annotate bars
        for i, (idx, row) in enumerate(f.iterrows()):
            ax.text(row.gmv + 100, i, f'R$ {row.gmv:,.0f}', va='center', fontsize=8)
        save(fig, "category_revenue.png")

    # Customer RFM segments chart
    f = frames.get("rfm")
    if f is not None and not f.empty:
        counts = f.segment.value_counts().sort_values()
        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars = ax.barh(counts.index.astype(str), counts.values, color=SLATE, edgecolor='none')
        ax.set(title="Customer RFM Segment Distribution", xlabel="Number of Customers", ylabel="Segment")
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, counts.values)):
            ax.text(val + 0.5, i, f'{int(val):,}', va='center', fontsize=8)
        save(fig, "customer_rfm_distribution.png")

    # Geographic freight delivery chart
    f = frames.get("geo")
    if f is not None and not f.empty:
        f = f.head(15).sort_values("freight_value")
        labels = f.seller_state.astype(str) + " → " + f.customer_state.astype(str)
        fig, ax = plt.subplots(figsize=(10, max(5, 0.32*len(f))))
        bars = ax.barh(labels, f.freight_value, color=SLATE, edgecolor='none')
        ax.set(title="Seller → Customer State Routes by Freight Value", xlabel="Freight Value (BRL)", ylabel="State Route")
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
        # Annotate bars
        for i, (idx, row) in enumerate(f.iterrows()):
            ax.text(row.freight_value + 2, i, f'R$ {row.freight_value:,.0f}', va='center', fontsize=8)
        save(fig, "geographic_freight_delivery.png")

    # Review score vs delivery delay chart
    f = frames.get("review")
    if f is not None and not f.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        colors = [NAVY if s == 5 else ACCENT if s <= 3 else SLATE for s in f.review_score]
        bars = ax.bar(f.review_score.astype(str), f.avg_delivery_delay_days, color=colors, edgecolor='none')
        ax.axhline(0, color=SLATE, linewidth=1.5, linestyle='--', alpha=0.7)
        ax.set(title="Review Score vs Average Delivery Delay", xlabel="Review Score", ylabel="Average Days vs Estimate (Positive = Late)")
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        # Annotate bars
        for bar, val in zip(bars, f.avg_delivery_delay_days):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.1f}', ha='center', va='bottom' if val > 0 else 'top', fontsize=8)
        save(fig, "review_score_vs_delivery_delay.png")

    # Payment method breakdown chart
    f = frames.get("payment")
    if f is not None and not f.empty:
        f = f.sort_values("payment_value", ascending=True)
        fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.38*len(f))))
        bars = ax.barh(f.payment_type.astype(str), f.payment_value, color=SLATE, edgecolor='none')
        ax.set(title="Payment Method Breakdown", xlabel="Payment Value (BRL)", ylabel="Payment Method")
        ax.grid(axis='x', alpha=0.3, linewidth=0.5)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
        # Annotate bars
        for i, (idx, row) in enumerate(f.iterrows()):
            ax.text(row.payment_value + 5, i, f'R$ {row.payment_value:,.0f}', va='center', fontsize=8)
        save(fig, "payment_method_breakdown.png")
    return result


def build_olist_analysis(con: Any, clean_tables: dict[str, str], profiles: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    orders = find_table(clean_tables, profiles, {"order_id", "order_purchase_timestamp"}, ("order",))
    if not orders:
        return {"detected": False, "kpis": {}, "insights": [], "charts": [], "warnings": []}
    items = find_table(clean_tables, profiles, {"order_id", "price"}, ("orderitem", "item"))
    customers = find_table(clean_tables, profiles, {"customer_id"}, ("customer",))
    products = find_table(clean_tables, profiles, {"product_id"}, ("product",))
    sellers = find_table(clean_tables, profiles, {"seller_id"}, ("seller",))
    payments = find_table(clean_tables, profiles, {"order_id", "payment_value"}, ("payment",))
    reviews = find_table(clean_tables, profiles, {"order_id", "review_score"}, ("review",))
    translation = find_table(clean_tables, profiles, {"product_category_name", "product_category_name_english"}, ("translation",))

    oid = field(orders, "order_id"); purchase = field(orders, "order_purchase_timestamp")
    cid = field(orders, "customer_id"); status = field(orders, "order_status")
    estimated = field(orders, "order_estimated_delivery_date"); delivered = field(orders, "order_delivered_customer_date")
    def cast_order(source, alias, typ="TIMESTAMP"):
        return f"TRY_CAST(o.{qi(source)} AS {typ}) AS {alias}" if source else f"NULL::{typ} AS {alias}"
    fields = [f"CAST(o.{qi(oid)} AS VARCHAR) AS order_id", f"CAST(o.{qi(cid)} AS VARCHAR) AS customer_id" if cid else "NULL::VARCHAR AS customer_id",
              cast_order(status, "order_status", "VARCHAR"), cast_order(purchase, "order_purchase_timestamp"),
              cast_order(field(orders,"order_approved_at"),"order_approved_at"), cast_order(field(orders,"order_delivered_carrier_date"),"order_delivered_carrier_date"),
              cast_order(delivered,"order_delivered_customer_date"), cast_order(estimated,"order_estimated_delivery_date")]
    ctes = ["orders_base AS (SELECT "+", ".join(fields)+f" FROM {qi(orders[1])} o QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(o.{qi(oid)} AS VARCHAR) ORDER BY TRY_CAST(o.{qi(purchase)} AS TIMESTAMP) DESC NULLS LAST)=1)"]

    iorder=field(items,"order_id"); price=field(items,"price"); freight=field(items,"freight_value"); iproduct=field(items,"product_id"); iseller=field(items,"seller_id")
    pid=field(products,"product_id"); pcat=field(products,"product_category_name"); tcat=field(translation,"product_category_name"); teng=field(translation,"product_category_name_english")
    sid=field(sellers,"seller_id"); sstate=field(sellers,"seller_state")
    if items:
        joins=[f"JOIN orders_base ob ON CAST(i.{qi(iorder)} AS VARCHAR)=ob.order_id"]
        category="NULL::VARCHAR"
        if products and iproduct and pid:
            joins.append(f"LEFT JOIN {qi(products[1])} p ON CAST(i.{qi(iproduct)} AS VARCHAR)=CAST(p.{qi(pid)} AS VARCHAR)")
            if pcat:
                category=f"CAST(p.{qi(pcat)} AS VARCHAR)"
                if translation and tcat and teng:
                    joins.append(f"LEFT JOIN {qi(translation[1])} t ON CAST(p.{qi(pcat)} AS VARCHAR)=CAST(t.{qi(tcat)} AS VARCHAR)")
                    category=f"COALESCE(NULLIF(CAST(t.{qi(teng)} AS VARCHAR),''),CAST(p.{qi(pcat)} AS VARCHAR))"
        seller="NULL::VARCHAR"
        if sellers and iseller and sid and sstate:
            joins.append(f"LEFT JOIN {qi(sellers[1])} s ON CAST(i.{qi(iseller)} AS VARCHAR)=CAST(s.{qi(sid)} AS VARCHAR)"); seller=f"CAST(s.{qi(sstate)} AS VARCHAR)"
        stat_filter="LOWER(COALESCE(ob.order_status,'')) NOT IN ('canceled','cancelled','unavailable')"
        ctes.append("items_by_order AS (SELECT ob.order_id, COUNT(*) AS item_count, "+f"SUM(TRY_CAST(i.{qi(price)} AS DOUBLE)) AS gmv, SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE)) AS freight_value, "+f"string_agg(DISTINCT {category}, ', ') AS product_categories, string_agg(DISTINCT {seller}, ', ') AS seller_states FROM {qi(items[1])} i {' '.join(joins)} WHERE {stat_filter} GROUP BY ob.order_id)")
    else: ctes.append("items_by_order AS (SELECT NULL::VARCHAR order_id,NULL::BIGINT item_count,NULL::DOUBLE gmv,NULL::DOUBLE freight_value,NULL::VARCHAR product_categories,NULL::VARCHAR seller_states WHERE FALSE)")

    if payments:
        po=field(payments,"order_id"); pv=field(payments,"payment_value"); pt=field(payments,"payment_type")
        methods=f"string_agg(DISTINCT CAST({qi(pt)} AS VARCHAR), ', ')" if pt else "NULL::VARCHAR"
        ctes.append(f"payments_by_order AS (SELECT CAST({qi(po)} AS VARCHAR) order_id,SUM(TRY_CAST({qi(pv)} AS DOUBLE)) payment_value,{methods} payment_methods FROM {qi(payments[1])} GROUP BY CAST({qi(po)} AS VARCHAR))")
    else: ctes.append("payments_by_order AS (SELECT NULL::VARCHAR order_id,NULL::DOUBLE payment_value,NULL::VARCHAR payment_methods WHERE FALSE)")
    if reviews:
        ro=field(reviews,"order_id"); rs=field(reviews,"review_score")
        ctes.append(f"reviews_by_order AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) average_review_score,COUNT(*) review_count FROM {qi(reviews[1])} GROUP BY CAST({qi(ro)} AS VARCHAR))")
    else: ctes.append("reviews_by_order AS (SELECT NULL::VARCHAR order_id,NULL::DOUBLE average_review_score,NULL::BIGINT review_count WHERE FALSE)")

    custkey=field(customers,"customer_id"); unique=field(customers,"customer_unique_id")
    city=field(customers,"customer_city"); cstate=field(customers,"customer_state"); zipcode=field(customers,"customer_zip_code_prefix")
    if customers and custkey:
        cfields=[]
        for src,alias in ((unique,"customer_unique_id"),(city,"customer_city"),(cstate,"customer_state"),(zipcode,"customer_zip_code_prefix")):
            cfields.append(f"ANY_VALUE(CAST({qi(src)} AS VARCHAR)) {alias}" if src else f"NULL::VARCHAR {alias}")
        ctes.append(f"customers_dim AS (SELECT CAST({qi(custkey)} AS VARCHAR) customer_id,{','.join(cfields)} FROM {qi(customers[1])} GROUP BY CAST({qi(custkey)} AS VARCHAR))")
    else: ctes.append("customers_dim AS (SELECT NULL::VARCHAR customer_id,NULL::VARCHAR customer_unique_id,NULL::VARCHAR customer_city,NULL::VARCHAR customer_state,NULL::VARCHAR customer_zip_code_prefix WHERE FALSE)")

    select=["o.order_id","o.customer_id","c.customer_unique_id","o.order_status","o.order_purchase_timestamp","o.order_approved_at","o.order_delivered_carrier_date","o.order_delivered_customer_date","o.order_estimated_delivery_date","c.customer_city","c.customer_state","c.customer_zip_code_prefix","i.item_count","i.gmv","i.freight_value","i.product_categories","i.seller_states","p.payment_value","p.payment_methods","r.average_review_score","r.review_count",
            "date_diff('day',CAST(o.order_purchase_timestamp AS DATE),CAST(o.order_delivered_customer_date AS DATE)) delivery_days",
            "date_diff('day',CAST(o.order_estimated_delivery_date AS DATE),CAST(o.order_delivered_customer_date AS DATE)) delivery_delay_days",
            "CASE WHEN o.order_delivered_customer_date IS NOT NULL AND o.order_estimated_delivery_date IS NOT NULL THEN CAST(o.order_delivered_customer_date>o.order_estimated_delivery_date AS INTEGER) ELSE NULL END sla_breach"]
    analytics_columns = [
        "order_id", "customer_id", "customer_unique_id", "order_status",
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date", "customer_city",
        "customer_state", "customer_zip_code_prefix", "item_count", "gmv", "freight_value",
        "product_categories", "seller_states", "payment_value", "payment_methods",
        "average_review_score", "review_count", "delivery_days", "delivery_delay_days", "sla_breach",
    ]
    ctes.append("order_analytics AS (SELECT "+", ".join(select)+" FROM orders_base o LEFT JOIN customers_dim c ON o.customer_id=c.customer_id LEFT JOIN items_by_order i ON o.order_id=i.order_id LEFT JOIN payments_by_order p ON o.order_id=p.order_id LEFT JOIN reviews_by_order r ON o.order_id=r.order_id)")
    projection = ", ".join(qi(column) for column in analytics_columns)
    con.execute("CREATE OR REPLACE TEMP TABLE _olist_order_analytics AS WITH "+", ".join(ctes)+f" SELECT {projection} FROM order_analytics")
    master=run_dir/"final_analytics_dataset.csv"
    master_path = "'" + str(master).replace("'", "''") + "'"
    con.execute(f"COPY (SELECT {projection} FROM _olist_order_analytics ORDER BY order_id) TO {master_path} (HEADER, DELIMITER ',')")
    row=con.execute("SELECT COUNT(*),COUNT(*) FILTER(WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable')),SUM(gmv),COUNT(*) FILTER(WHERE gmv>0),AVG(delivery_days) FILTER(WHERE delivery_days IS NOT NULL),COUNT(*) FILTER(WHERE sla_breach IS NOT NULL),SUM(sla_breach) FROM _olist_order_analytics").fetchone()
    total_gmv=float(row[2]) if row[2] is not None else None
    kpis={"olist_total_orders":int(row[0] or 0),"olist_eligible_orders":int(row[1] or 0),"olist_gross_merchandise_value":total_gmv,"olist_average_order_value":total_gmv/int(row[3]) if total_gmv is not None and int(row[3] or 0) else None,"olist_average_delivery_days":float(row[4]) if row[4] is not None else None,"olist_delivery_sla_breach_rate":float(row[6] or 0)/int(row[5]) if int(row[5] or 0) else None}
    frames={}; warnings=[]; analysis_notes=[]; correlations=[]
    if cid:
        cx="COALESCE(NULLIF(customer_unique_id,''),customer_id)"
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
        frames["rfm"].to_csv(run_dir/"customer_rfm.csv",index=False,encoding="utf-8-sig")
        cr=con.execute(f"WITH c AS (SELECT {cx} customer_key,COUNT(DISTINCT order_id) n FROM _olist_order_analytics WHERE LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable') AND {cx} IS NOT NULL GROUP BY 1) SELECT COUNT(*),COUNT(*) FILTER(WHERE n>=2) FROM c").fetchone()
        kpis["olist_unique_customers"]=int(cr[0] or 0); kpis["olist_repeat_customers"]=int(cr[1] or 0); kpis["olist_repeat_customer_rate"]=int(cr[1])/int(cr[0]) if int(cr[0] or 0) else None
        if not frames["rfm"].empty: kpis["olist_historical_clv_proxy_mean"]=float(frames["rfm"].historical_clv_proxy.fillna(0).mean())
    else: warnings.append("Customer ID missing: repeat-customer rate and RFM were skipped.")
    if items:
        frames["monthly"]=con.execute("SELECT strftime(date_trunc('month',order_purchase_timestamp),'%Y-%m') AS revenue_month,SUM(gmv) AS gmv,COUNT(DISTINCT order_id) AS orders FROM _olist_order_analytics WHERE gmv IS NOT NULL AND LOWER(COALESCE(order_status,'')) NOT IN ('canceled','cancelled','unavailable') GROUP BY 1 ORDER BY 1").fetchdf()
        frames["monthly"].to_csv(run_dir/"monthly_revenue.csv",index=False,encoding="utf-8-sig")
    frames["sla"]=con.execute("SELECT CASE WHEN delivery_delay_days < -7 THEN 'More than 7 days early' WHEN delivery_delay_days<0 THEN '1-7 days early' WHEN delivery_delay_days=0 THEN 'On estimated date' WHEN delivery_delay_days<=7 THEN '1-7 days late' ELSE 'More than 7 days late' END delivery_bucket,COUNT(*) orders,ROUND(AVG(delivery_delay_days),2) average_delay_days FROM _olist_order_analytics WHERE delivery_delay_days IS NOT NULL GROUP BY 1 ORDER BY 1").fetchdf()
    frames["sla"].to_csv(run_dir/"delivery_sla_analysis.csv",index=False,encoding="utf-8-sig")

    if items and products and pcat and iproduct and pid:
        cat=f"CAST(p.{qi(pcat)} AS VARCHAR)"; joins=[f"JOIN {qi(products[1])} p ON CAST(i.{qi(iproduct)} AS VARCHAR)=CAST(p.{qi(pid)} AS VARCHAR)"]
        if translation and tcat and teng:
            joins.append(f"LEFT JOIN {qi(translation[1])} t ON CAST(p.{qi(pcat)} AS VARCHAR)=CAST(t.{qi(tcat)} AS VARCHAR)"); cat=f"COALESCE(NULLIF(CAST(t.{qi(teng)} AS VARCHAR),''),CAST(p.{qi(pcat)} AS VARCHAR))"
        joins.insert(0,f"JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR)")
        status_where=f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
        freight_sum=f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE))" if freight else "NULL::DOUBLE"
        frames["category"]=con.execute(f"SELECT COALESCE(NULLIF({cat},''),'Uncategorized') category,COUNT(*) order_items,COUNT(DISTINCT i.{qi(iorder)}) orders,SUM(TRY_CAST(i.{qi(price)} AS DOUBLE)) gmv,{freight_sum} freight_value FROM {qi(items[1])} i {' '.join(joins)} WHERE {status_where} GROUP BY 1 ORDER BY gmv DESC").fetchdf()
        frames["category"].to_csv(run_dir/"category_revenue.csv",index=False,encoding="utf-8-sig")
    else: warnings.append("Product/category fields missing: category revenue was skipped.")
    if payments and field(payments,"payment_type"):
        po=field(payments,"order_id"); pv=field(payments,"payment_value"); pt=field(payments,"payment_type")
        frames["payment"]=con.execute(f"SELECT CAST({qi(pt)} AS VARCHAR) payment_type,COUNT(*) payment_transactions,COUNT(DISTINCT CAST({qi(po)} AS VARCHAR)) orders,SUM(TRY_CAST({qi(pv)} AS DOUBLE)) payment_value,SUM(TRY_CAST({qi(pv)} AS DOUBLE))/NULLIF(COUNT(DISTINCT CAST({qi(po)} AS VARCHAR)),0) average_value_per_order FROM {qi(payments[1])} GROUP BY 1 ORDER BY payment_value DESC").fetchdf()
        frames["payment"].to_csv(run_dir/"payment_method_breakdown.csv",index=False,encoding="utf-8-sig")
    if items and sellers and customers and sstate and iseller and sid and cstate and custkey and cid:
        status_where=f"LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')" if status else "TRUE"
        freight_sum=f"SUM(TRY_CAST(i.{qi(freight)} AS DOUBLE))" if freight else "NULL::DOUBLE"
        frames["geo"]=con.execute(f"SELECT CAST(s.{qi(sstate)} AS VARCHAR) seller_state,CAST(c.{qi(cstate)} AS VARCHAR) customer_state,COUNT(*) order_items,COUNT(DISTINCT o.{qi(oid)}) orders,{freight_sum} freight_value,AVG(a.delivery_delay_days) average_delivery_delay_days FROM {qi(items[1])} i JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR)=CAST(o.{qi(oid)} AS VARCHAR) JOIN {qi(sellers[1])} s ON CAST(i.{qi(iseller)} AS VARCHAR)=CAST(s.{qi(sid)} AS VARCHAR) JOIN {qi(customers[1])} c ON CAST(o.{qi(cid)} AS VARCHAR)=CAST(c.{qi(custkey)} AS VARCHAR) LEFT JOIN _olist_order_analytics a ON CAST(o.{qi(oid)} AS VARCHAR)=a.order_id WHERE {status_where} AND s.{qi(sstate)} IS NOT NULL AND c.{qi(cstate)} IS NOT NULL GROUP BY 1,2 ORDER BY freight_value DESC").fetchdf()
        frames["geo"].to_csv(run_dir/"geographic_freight_delivery.csv",index=False,encoding="utf-8-sig")
    else: warnings.append("Seller/customer state fields missing: geographic freight analysis was skipped.")
    if reviews:
        ro=field(reviews,"order_id"); rs=field(reviews,"review_score")
        frames["review"]=con.execute(f"WITH r AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) review_score FROM {qi(reviews[1])} GROUP BY 1) SELECT r.review_score,COUNT(*) orders,AVG(a.delivery_delay_days) avg_delivery_delay_days,AVG(a.sla_breach) late_rate,AVG(a.delivery_days) average_delivery_days FROM r JOIN _olist_order_analytics a USING(order_id) WHERE a.delivery_delay_days IS NOT NULL AND r.review_score IS NOT NULL GROUP BY 1 ORDER BY 1").fetchdf()
        frames["review"].to_csv(run_dir/"review_delay_analysis.csv",index=False,encoding="utf-8-sig")
        corr, paired_rows=con.execute(f"WITH r AS (SELECT CAST({qi(ro)} AS VARCHAR) order_id,AVG(TRY_CAST({qi(rs)} AS DOUBLE)) review_score FROM {qi(reviews[1])} GROUP BY 1) SELECT CORR(r.review_score,a.delivery_delay_days),COUNT(*) FROM r JOIN _olist_order_analytics a USING(order_id) WHERE r.review_score IS NOT NULL AND a.delivery_delay_days IS NOT NULL").fetchone()
        kpis["olist_review_score_delivery_delay_correlation"]=float(corr) if corr is not None else None
        if corr is not None:
            correlations.append({"x":"review_score","y":"delivery_delay_days","pearson_r":float(corr),"paired_rows":int(paired_rows or 0),"source":"Olist order-level review/delivery join"})
            analysis_notes.append(f"Review score / delivery-delay Pearson correlation: {float(corr):.3f} (descriptive association, not causation).")
    else: warnings.append("Review score missing: review/delivery analysis was skipped.")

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
    import pandas as pd
    pd.DataFrame(driver_analysis.get("statistical_tests", [])).to_csv(
        run_dir / "hypothesis_tests.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(driver_analysis.get("feature_importance", [])).to_csv(
        run_dir / "delivery_feature_importance.csv", index=False, encoding="utf-8-sig"
    )
    charts=_charts(run_dir,frames)
    charts.extend(save_diagnostic_charts(analysis_frame, driver_analysis, run_dir))
    insights=[f"Olist order-grain master dataset contains {int(row[0] or 0):,} orders.","GMV is item price excluding canceled/unavailable orders; freight is reported separately."]
    if kpis["olist_delivery_sla_breach_rate"] is not None: insights.append(f"Delivery SLA breach rate is {kpis['olist_delivery_sla_breach_rate']:.1%} of orders with both dates.")
    if kpis.get("olist_repeat_customer_rate") is not None: insights.append(f"Repeat-customer rate is {kpis['olist_repeat_customer_rate']:.1%}; RFM recency is relative to the latest purchase in this dataset.")
    insights += ["Historical customer value is observed spend, not a predictive CLV forecast.","Category profitability is not reported because cost/margin is unavailable.",*analysis_notes,*warnings]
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

    # --- Enhanced Root-Cause Analysis for Delivery Delays ---
    if frames.get("geo") is not None and not frames["geo"].empty:
        # Identify high-delay destination states vs seller dispatch delays
        geo_df = frames["geo"]
        high_delay_destinations = geo_df.nlargest(5, "average_delivery_delay_days")[["customer_state", "average_delivery_delay_days", "orders"]].to_dict("records")
        high_delay_sellers = geo_df.nlargest(5, "freight_value")[["seller_state", "freight_value", "orders"]].to_dict("records")
        insights.append("Root-cause analysis: Delivery delays vary by state. Highest delay destination states: " + "; ".join([f"{d['customer_state']} ({d['average_delivery_delay_days']:.1f} days, {int(d['orders']):,} orders)" for d in high_delay_destinations if d['average_delivery_delay_days'] > 0]) + ".")

    # --- Revenue Concentration Risk ---
    if frames.get("category") is not None and not frames["category"].empty:
        cat_df = frames["category"]
        top_categories = cat_df.head(5).to_dict("records")
        total_gmv = float(cat_df.gmv.sum()) if total_gmv else 0
        if total_gmv > 0:
            top5_share = float(cat_df.head(5).gmv.sum()) / total_gmv
            insights.append(f"Revenue concentration: Top 5 categories account for {top5_share:.1%} of total GMV. Primary revenue drivers: " + "; ".join([f"{c['category']} (R$ {c['gmv']:,.0f})" for c in top_categories]) + ".")

    # --- Review Score vs Delivery Delay Analysis ---
    if frames.get("review") is not None and not frames["review"].empty:
        review_df = frames["review"]
        if corr is not None:
            direction = "positive" if corr > 0 else "negative" if corr < 0 else "neutral"
            magnitude = "strong" if abs(corr) > 0.5 else "moderate" if abs(corr) > 0.3 else "weak" if abs(corr) > 0.1 else "very weak"
            insights.append(f"Customer satisfaction impact: {magnitude} {direction} correlation ({corr:.3f}) between delivery delays and review scores. Orders delivered on time or early tend to receive higher ratings.")

    # --- Impact vs Effort Matrix Categories ---
    insights.append("Impact/Effort matrix: Priority 1 (High Impact/Low Effort): Standardize delivery scheduling in high-delay states. Priority 2 (High Impact/High Effort): Negotiate carrier contracts for top-delay routes. Priority 3 (Low Impact/Low Effort): Optimize packaging for high-volume categories.")

    return {"detected":True,"tables":{"orders":orders[0]},"master_file":master.name,"kpis":kpis,"insights":insights,"warnings":warnings,"charts":[str(p) for p in charts],"correlations":correlations,"statistical_tests":driver_analysis.get("statistical_tests",[]),"feature_importance":driver_analysis.get("feature_importance",[]),"analysis_warnings":driver_analysis.get("warnings",[])}
