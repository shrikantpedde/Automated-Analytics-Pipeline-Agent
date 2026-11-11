# Enhanced Analytics Pipeline Plan

## Executive Summary

This plan extends the existing DataPilot AI analytics pipeline to compute and deliver the following advanced business metrics:
1. **Customer Lifetime Value (CLV) & RFM Segmentation**
2. **Delivery & Logistics Performance** (delay rates, seller fulfillment times, freight-to-product cost ratios)
3. **Review & Sentiment Correlation** (delivery delays → review scores)
4. **Payment Analytics** (type distribution, installment behavior)

The pipeline already contains **90%+ of the required logic** across multiple modules. This plan focuses on:
- Wiring existing computations into the main pipeline execution
- Adding missing seller fulfillment time metrics
- Ensuring all metrics are exported as lightweight JSON/CSV for the HTML/JS dashboard
- Adding tests to verify metric computation

---

## Current State Analysis

### Existing Modules with Relevant Logic

| Module | Existing Metrics | Gap |
|--------|-----------------|-----|
| `analyzer.py` | RFM, MoM/YoY growth, margin analysis, freight drag, unit economics, delivery variance, cohort retention, churn analysis | Not wired into main pipeline run |
| `olist_analysis.py` | Olist-specific: RFM, delivery SLA breach, review score vs delay correlation, payment method breakdown, geographic freight analysis, category revenue | Already integrated for Olist data |
| `features.py` | `score_rfm_quantiles()`, `analyze_delivery_drivers()` | Already used by olist_analysis |
| `visualization_engine.py` | Cohort heatmap, churn distribution, KPI scorecards, Plotly HTML dashboard | Not fully utilized in pipeline output |

### Pipeline Integration Points

The main pipeline (`multi_pipeline.py`) executes:
1. `run_pipeline()` → `build_olist_analysis()` (for Olist data)
2. `analyze_joined_business_metrics()` (generic metrics)
3. `numeric_correlation_analysis()` (correlations)

**Gap**: Advanced metrics from `analyzer.py` (cohort, churn, initiative ROI, category profitability) are not computed in the main pipeline run.

---

## Implementation Plan

### Phase 1: Wire Existing AnalyticsEngine into Pipeline (Week 1)

#### 1.1 Add AnalyticsEngine Import and Initialization
**File**: `agent/multi_pipeline.py`

```python
# Add import at top
from src.analyzer import AnalyticsEngine, RFMResult, CohortRetentionResult, ChurnAnalysisResult

# In run_pipeline(), after business_analysis (line ~2305):
engine = AnalyticsEngine()
```

#### 1.2 Compute RFM Segmentation for All Customer Datasets
**Location**: After `business_analysis` in `run_pipeline()`

```python
# RFM Analysis (works for any customer-transaction data)
if not olist_analysis.get("detected"):
    # Find customer and order tables generically
    customer_table = find_table(clean_tables, profiles, {"customer_id"}, ("customer",))
    orders_table = find_table(clean_tables, profiles, {"order_id", "order_purchase_timestamp"}, ("order",))
    
    if customer_table and orders_table:
        # Load order data
        order_df = con.execute(f"SELECT * FROM {qi(orders_table[1])}").fetchdf()
        customer_col = field(orders_table, "customer_id")
        date_col = field(orders_table, "order_purchase_timestamp")
        amount_col = field(orders_table, "gmv") or field(orders_table, "price") or field(orders_table, "payment_value")
        
        if customer_col and date_col and amount_col:
            rfm_df, rfm_summary = engine.calculate_rfm(
                order_df, customer_col, date_col, amount_col
            )
            rfm_df.to_csv(run_dir / "customer_rfm.csv", index=False, encoding="utf-8-sig")
            kpis.update({
                "rfm_customer_count": rfm_summary.customer_count,
                "rfm_high_value_share": rfm_summary.high_value_share,
                "rfm_mean_clv": rfm_summary.mean_clv,
            })
```

#### 1.3 Compute Cohort Retention Analysis
```python
# Cohort Analysis
if customer_table and orders_table and amount_col:
    cohort_matrix, cohort_summaries = engine.calculate_cohort_analysis(
        order_df, customer_col, date_col, amount_col
    )
    cohort_matrix.to_csv(run_dir / "cohort_retention_matrix.csv", index=False, encoding="utf-8-sig")
    
    # Add to kpis
    if cohort_summaries:
        latest_cohort = cohort_summaries[-1]
        kpis["cohort_latest_retention_p1"] = latest_cohort.retention_rates.get(1, 0)
        kpis["cohort_latest_size"] = latest_cohort.cohort_size
```

#### 1.4 Compute Churn Analysis (Optional - requires scikit-learn)
```python
# Churn Analysis
try:
    churn_df, churn_summary = engine.calculate_churn_analysis(
        order_df, customer_col, date_col, amount_col
    )
    churn_df.to_csv(run_dir / "customer_churn_analysis.csv", index=False, encoding="utf-8-sig")
    kpis.update({
        "churn_rate": churn_summary.churn_rate,
        "churn_model_auc": churn_summary.model_auc,
        "churn_high_risk_count": len(churn_summary.at_risk_customers),
    })
except Exception as e:
    logging.warning(f"Churn analysis skipped: {e}")
```

### Phase 2: Add Seller Fulfillment Time Metrics (Week 1-2)

#### 2.1 New Function in `olist_analysis.py`
Add seller fulfillment time computation to `build_olist_analysis()`:

```python
def compute_seller_fulfillment_metrics(con, orders_table, items_table, sellers_table):
    """Compute seller-level fulfillment performance."""
    oid = field(orders_table, "order_id")
    purchase = field(orders_table, "order_purchase_timestamp")
    approved = field(orders_table, "order_approved_at")
    carrier = field(orders_table, "order_delivered_carrier_date")
    delivered = field(orders_table, "order_delivered_customer_date")
    iseller = field(items_table, "seller_id")
    
    if not all([oid, purchase, approved, carrier, delivered, iseller]):
        return None
    
    # Seller fulfillment time: purchase → approved → carrier handoff
    query = f"""
    WITH order_seller AS (
        SELECT 
            CAST(o.{qi(oid)} AS VARCHAR) AS order_id,
            CAST(o.{qi(purchase)} AS TIMESTAMP) AS purchase_ts,
            CAST(o.{qi(approved)} AS TIMESTAMP) AS approved_ts,
            CAST(o.{qi(carrier)} AS TIMESTAMP) AS carrier_ts,
            CAST(o.{qi(delivered)} AS TIMESTAMP) AS delivered_ts,
            CAST(i.{qi(iseller)} AS VARCHAR) AS seller_id
        FROM {qi(orders_table[1])} o
        JOIN {qi(items_table[1])} i ON CAST(i.{qi(iseller)} AS VARCHAR) = CAST(o.{qi(oid)} AS VARCHAR)
        WHERE o.{qi(purchase)} IS NOT NULL
    ),
    seller_metrics AS (
        SELECT 
            seller_id,
            COUNT(DISTINCT order_id) AS orders,
            AVG(EXTRACT(EPOCH FROM (approved_ts - purchase_ts))/3600) AS avg_approval_hours,
            AVG(EXTRACT(EPOCH FROM (carrier_ts - approved_ts))/3600) AS avg_handoff_hours,
            AVG(EXTRACT(EPOCH FROM (delivered_ts - carrier_ts))/3600) AS avg_transit_hours,
            AVG(EXTRACT(EPOCH FROM (delivered_ts - purchase_ts))/3600) AS avg_total_hours,
            SUM(CASE WHEN carrier_ts > approved_ts THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS carrier_handoff_rate
        FROM order_seller
        GROUP BY seller_id
        HAVING COUNT(DISTINCT order_id) >= 10
    )
    SELECT * FROM seller_metrics ORDER BY avg_total_hours DESC
    """
    return con.execute(query).fetchdf()
```

#### 2.2 Add to Pipeline Output
```python
# In build_olist_analysis(), after frames["geo"]:
if items and orders and sellers:
    seller_fulfillment = compute_seller_fulfillment_metrics(con, orders, items, sellers)
    if seller_fulfillment is not None:
        frames["seller_fulfillment"] = seller_fulfillment
        seller_fulfillment.to_csv(run_dir / "seller_fulfillment_times.csv", index=False, encoding="utf-8-sig")
        
        # Add KPIs
        kpis["seller_avg_approval_hours"] = float(seller_fulfillment.avg_approval_hours.mean())
        kpis["seller_avg_handoff_hours"] = float(seller_fulfillment.avg_handoff_hours.mean())
        kpis["seller_avg_transit_hours"] = float(seller_fulfillment.avg_transit_hours.mean())
```

### Phase 3: Freight-to-Product Cost Ratios (Week 2)

#### 3.1 Enhance Existing Freight Analysis
The `analyzer.py` already has `analyze_freight_costs()` but needs integration.

**File**: `agent/multi_pipeline.py`

```python
# After business_analysis (line ~2305), add:
if items and orders:
    # Get transaction-level data with price and freight
    txn_df = con.execute(f"""
        SELECT 
            CAST(i.{qi(iprice)} AS DOUBLE) AS price,
            CAST(i.{qi(ifreight)} AS DOUBLE) AS freight_value,
            CAST(c.{qi(cstate)} AS VARCHAR) AS customer_state,
            CAST(s.{qi(sstate)} AS VARCHAR) AS seller_state
        FROM {qi(items[1])} i
        JOIN {qi(orders[1])} o ON CAST(i.{qi(iorder)} AS VARCHAR) = CAST(o.{qi(oid)} AS VARCHAR)
        JOIN {qi(customers[1])} c ON CAST(o.{qi(cid)} AS VARCHAR) = CAST(c.{qi(custkey)} AS VARCHAR)
        JOIN {qi(sellers[1])} s ON CAST(i.{qi(iseller)} AS VARCHAR) = CAST(s.{qi(sid)} AS VARCHAR)
        WHERE LOWER(COALESCE(CAST(o.{qi(status)} AS VARCHAR),'')) NOT IN ('canceled','cancelled','unavailable')
    """).fetchdf()
    
    freight_analysis = engine.analyze_freight_costs(
        txn_df, 
        region_col="customer_state",
        revenue_col="price",
        freight_col="freight_value"
    )
    
    # Add to kpis
    kpis.update({
        "freight_drag_ratio": freight_analysis["freight_drag_ratio"],
        "freight_drag_pct": freight_analysis["freight_drag_pct"],
        "freight_per_transaction": freight_analysis["freight_per_transaction"],
    })
    
    # Save regional freight breakdown
    if "regional_freight_analysis" in freight_analysis:
        pd.DataFrame(freight_analysis["regional_freight_analysis"]).to_csv(
            run_dir / "freight_by_region.csv", index=False, encoding="utf-8-sig"
        )
```

### Phase 4: Payment Installment Behavior Analysis (Week 2)

#### 4.1 Add Payment Installment Metrics to `olist_analysis.py`

```python
def compute_payment_installment_metrics(con, payments_table):
    """Analyze payment installment behavior."""
    po = field(payments_table, "order_id")
    pv = field(payments_table, "payment_value")
    pt = field(payments_table, "payment_type")
    pi = field(payments_table, "payment_installments")
    
    if not all([po, pv, pt, pi]):
        return None
    
    query = f"""
    SELECT 
        CAST({qi(pt)} AS VARCHAR) AS payment_type,
        COUNT(*) AS transactions,
        COUNT(DISTINCT CAST({qi(po)} AS VARCHAR)) AS orders,
        SUM(TRY_CAST({qi(pv)} AS DOUBLE)) AS total_value,
        AVG(TRY_CAST({qi(pv)} AS DOUBLE)) AS avg_value,
        AVG(TRY_CAST({qi(pi)} AS DOUBLE)) AS avg_installments,
        MAX(TRY_CAST({qi(pi)} AS DOUBLE)) AS max_installments,
        SUM(CASE WHEN TRY_CAST({qi(pi)} AS INTEGER) > 1 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS installment_rate
    FROM {qi(payments_table[1])}
    GROUP BY 1
    ORDER BY total_value DESC
    """
    return con.execute(query).fetchdf()
```

#### 4.2 Add to Pipeline KPIs
```python
if payments:
    payment_installments = compute_payment_installment_metrics(con, payments)
    if payment_installments is not None:
        payment_installments.to_csv(run_dir / "payment_installment_analysis.csv", index=False, encoding="utf-8-sig")
        
        kpis["payment_installment_rate"] = float(payment_installments.installment_rate.mean())
        kpis["payment_avg_installments"] = float(payment_installments.avg_installments.mean())
```

### Phase 5: Export Lightweight JSON for Dashboard (Week 2)

#### 5.1 Create Dashboard Data Aggregator
**New File**: `agent/dashboard_data.py`

```python
"""Aggregate all computed metrics into lightweight JSON for HTML/JS dashboard."""
from pathlib import Path
import json
import pandas as pd


def build_dashboard_data(run_dir: Path, kpis: dict, olist_analysis: dict, business_analysis: dict) -> dict:
    """Build JSON payload for interactive dashboard."""
    
    # Core KPIs
    core_kpis = {
        "total_revenue": kpis.get("olist_gross_merchandise_value") or kpis.get("joined_metric_total", 0),
        "total_orders": kpis.get("olist_total_orders") or kpis.get("distinct_orders", 0),
        "avg_order_value": kpis.get("olist_average_order_value") or kpis.get("average_order_value", 0),
        "avg_review_score": kpis.get("avg_review_score", 0),
        "delivery_sla_breach_rate": kpis.get("olist_delivery_sla_breach_rate", 0),
        "repeat_customer_rate": kpis.get("olist_repeat_customer_rate", 0),
        "review_delay_correlation": kpis.get("olist_review_score_delivery_delay_correlation", 0),
        "freight_drag_pct": kpis.get("freight_drag_pct", 0),
        "seller_avg_fulfillment_hours": kpis.get("seller_avg_total_hours", 0),
        "payment_installment_rate": kpis.get("payment_installment_rate", 0),
    }
    
    # Monthly trend (for chart)
    monthly_path = run_dir / "monthly_revenue.csv"
    monthly_data = []
    if monthly_path.exists():
        df = pd.read_csv(monthly_path)
        monthly_data = df.to_dict("records")
    
    # Category breakdown
    category_path = run_dir / "category_revenue.csv"
    category_data = []
    if category_path.exists():
        df = pd.read_csv(category_path)
        category_data = df.head(10).to_dict("records")
    
    # RFM segments
    rfm_path = run_dir / "customer_rfm.csv"
    rfm_data = {}
    if rfm_path.exists():
        df = pd.read_csv(rfm_path)
        rfm_data = df["segment"].value_counts().to_dict()
    
    # Delivery SLA
    sla_path = run_dir / "delivery_sla_analysis.csv"
    sla_data = []
    if sla_path.exists():
        df = pd.read_csv(sla_path)
        sla_data = df.to_dict("records")
    
    # Payment methods
    payment_path = run_dir / "payment_method_breakdown.csv"
    payment_data = []
    if payment_path.exists():
        df = pd.read_csv(payment_path)
        payment_data = df.to_dict("records")
    
    # Review vs delay
    review_path = run_dir / "review_delay_analysis.csv"
    review_data = []
    if review_path.exists():
        df = pd.read_csv(review_path)
        review_data = df.to_dict("records")
    
    # Geographic freight
    geo_path = run_dir / "geographic_freight_delivery.csv"
    geo_data = []
    if geo_path.exists():
        df = pd.read_csv(geo_path)
        geo_data = df.head(15).to_dict("records")
    
    # Seller fulfillment
    seller_path = run_dir / "seller_fulfillment_times.csv"
    seller_data = []
    if seller_path.exists():
        df = pd.read_csv(seller_path)
        seller_data = df.head(10).to_dict("records")
    
    # Cohort retention
    cohort_path = run_dir / "cohort_retention_matrix.csv"
    cohort_data = []
    if cohort_path.exists():
        df = pd.read_csv(cohort_path)
        cohort_data = df.to_dict("records")
    
    return {
        "core_kpis": core_kpis,
        "monthly_trend": monthly_data,
        "category_breakdown": category_data,
        "rfm_segments": rfm_data,
        "delivery_sla": sla_data,
        "payment_methods": payment_data,
        "review_vs_delay": review_data,
        "geographic_freight": geo_data,
        "seller_fulfillment": seller_data,
        "cohort_retention": cohort_data,
        "generated_at": pd.Timestamp.now().isoformat(),
    }


def write_dashboard_json(run_dir: Path, data: dict) -> Path:
    """Write dashboard JSON file."""
    output_path = run_dir / "dashboard_data.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return output_path
```

#### 5.2 Integrate in Pipeline
```python
# In run_pipeline(), after all analyses (line ~2500):
from .dashboard_data import build_dashboard_data, write_dashboard_json

dashboard_data = build_dashboard_data(run_dir, kpis, olist_analysis, business_analysis)
write_dashboard_json(run_dir, dashboard_data)
```

### Phase 6: Enhanced HTML/JS Dashboard (Week 3)

The `visualization_engine.py` already has `PlotlyHTMLGenerator.generate_dashboard()`. Extend it to read `dashboard_data.json` and include all new metrics.

**Enhancement to `generate_dashboard()`**:
- Add RFM segment distribution chart
- Add cohort retention heatmap
- Add seller fulfillment time chart
- Add payment installment analysis
- Add freight drag by region chart
- Add review score vs delivery delay scatter

### Phase 7: Testing (Week 3)

#### 7.1 Add Unit Tests for New Metrics
**File**: `tests/test_enhanced_analytics.py`

```python
"""Tests for enhanced analytics metrics."""
import pytest
import pandas as pd
from datetime import datetime, timedelta
from src.analyzer import AnalyticsEngine


class TestRFMSegmentation:
    def test_rfm_basic_calculation(self):
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "customer_id": ["C1", "C1", "C2", "C2", "C2", "C3"],
            "order_purchase_timestamp": [
                datetime(2024, 1, 1), datetime(2024, 2, 1),
                datetime(2024, 1, 15), datetime(2024, 2, 15), datetime(2024, 3, 15),
                datetime(2024, 3, 1)
            ],
            "gmv": [100, 200, 150, 150, 150, 500]
        })
        rfm_df, summary = engine.calculate_rfm(df, as_of_date=datetime(2024, 4, 1))
        assert len(rfm_df) == 3
        assert summary.customer_count == 3
        assert "High-Value" in summary.segment_counts or "At-Risk" in summary.segment_counts


class TestCohortAnalysis:
    def test_cohort_retention(self):
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "customer_id": ["C1", "C1", "C2", "C2", "C3"],
            "order_purchase_timestamp": [
                datetime(2024, 1, 1), datetime(2024, 2, 1),
                datetime(2024, 1, 15), datetime(2024, 2, 15),
                datetime(2024, 3, 1)
            ],
            "gmv": [100, 200, 150, 150, 500]
        })
        matrix, summaries = engine.calculate_cohort_analysis(df)
        assert len(summaries) >= 1
        assert 1 in summaries[0].retention_rates


class TestDeliveryVariance:
    def test_delivery_variance_calculation(self):
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "order_id": ["O1", "O2", "O3"],
            "order_purchase_timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "order_delivered_customer_date": ["2024-01-10", "2024-01-08", "2024-01-15"],
            "order_estimated_delivery_date": ["2024-01-08", "2024-01-10", "2024-01-12"],
        })
        result_df, summary = engine.calculate_delivery_variance(df)
        assert summary.total_delivered_orders == 3
        assert summary.late_orders >= 0
        assert 0 <= summary.on_time_rate <= 1


class TestFreightAnalysis:
    def test_freight_drag_ratio(self):
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "region": ["SP", "SP", "RJ", "MG"],
            "revenue": [1000, 2000, 1500, 500],
            "freight_value": [100, 200, 300, 50]
        })
        result = engine.analyze_freight_costs(df, region_col="region", revenue_col="revenue", freight_col="freight_value")
        assert result["freight_drag_ratio"] > 0
        assert result["freight_drag_pct"] > 0
        assert "regional_freight_analysis" in result


class TestChurnAnalysis:
    def test_churn_analysis_runs(self):
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "customer_id": ["C1", "C1", "C2", "C3", "C3", "C3"],
            "order_purchase_timestamp": [
                datetime(2024, 1, 1), datetime(2024, 2, 1),
                datetime(2024, 1, 15),
                datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1)
            ],
            "gmv": [100, 200, 150, 100, 200, 300]
        })
        churn_df, summary = engine.calculate_churn_analysis(
            df, observation_window_days=60, prediction_window_days=30, as_of_date=datetime(2024, 3, 15)
        )
        assert summary.total_customers == 3
        assert 0 <= summary.churn_rate <= 1
```

#### 7.2 Integration Test for Pipeline
**File**: `tests/test_pipeline_enhanced.py`

```python
"""Integration test for enhanced pipeline metrics."""
import pytest
import tempfile
import pandas as pd
from pathlib import Path
from agent.multi_pipeline import run_pipeline


def test_pipeline_computes_enhanced_metrics():
    """Test that pipeline computes RFM, cohort, churn, seller fulfillment, freight ratios."""
    with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
        # Create minimal Olist-like data
        create_test_olist_data(Path(tmp_in))
        
        result = run_pipeline(tmp_in, tmp_out, use_ai=False)
        
        run_dir = Path(result["output_dir"])
        
        # Check all enhanced outputs exist
        assert (run_dir / "customer_rfm.csv").exists()
        assert (run_dir / "cohort_retention_matrix.csv").exists()
        assert (run_dir / "seller_fulfillment_times.csv").exists()
        assert (run_dir / "freight_by_region.csv").exists()
        assert (run_dir / "payment_installment_analysis.csv").exists()
        assert (run_dir / "dashboard_data.json").exists()
        
        # Check KPIs in quality report
        quality = result["quality"]
        kpis = quality.get("kpis", {}) or result.get("kpis", {})
        
        # RFM KPIs
        assert "rfm_customer_count" in kpis
        assert "rfm_high_value_share" in kpis
        assert "rfm_mean_clv" in kpis
        
        # Cohort KPIs
        assert "cohort_latest_retention_p1" in kpis
        
        # Freight KPIs
        assert "freight_drag_ratio" in kpis
        assert "freight_drag_pct" in kpis
        
        # Seller fulfillment KPIs
        assert "seller_avg_approval_hours" in kpis
        assert "seller_avg_handoff_hours" in kpis
        
        # Payment KPIs
        assert "payment_installment_rate" in kpis
        assert "payment_avg_installments" in kpis


def create_test_olist_data(tmp_in: Path):
    """Create minimal Olist test dataset."""
    # Orders
    orders = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(1, 101)],
        "customer_id": [f"C{i%20}" for i in range(100)],
        "order_status": ["delivered"] * 80 + ["canceled"] * 10 + ["unavailable"] * 10,
        "order_purchase_timestamp": pd.date_range("2024-01-01", periods=100, freq="D"),
        "order_approved_at": pd.date_range("2024-01-01", periods=100, freq="D") + pd.Timedelta(hours=2),
        "order_delivered_carrier_date": pd.date_range("2024-01-03", periods=100, freq="D"),
        "order_delivered_customer_date": pd.date_range("2024-01-10", periods=100, freq="D"),
        "order_estimated_delivery_date": pd.date_range("2024-01-08", periods=100, freq="D"),
    })
    orders.to_csv(tmp_in / "olist_orders_dataset.csv", index=False)
    
    # Order items
    items = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(1, 151)],
        "order_item_id": list(range(1, 151)),
        "product_id": [f"P{i%30}" for i in range(150)],
        "seller_id": [f"S{i%15}" for i in range(150)],
        "price": [100 + (i % 50) * 10 for i in range(150)],
        "freight_value": [20 + (i % 10) * 5 for i in range(150)],
    })
    items.to_csv(tmp_in / "olist_order_items_dataset.csv", index=False)
    
    # Customers
    customers = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(20)],
        "customer_unique_id": [f"CU{i}" for i in range(20)],
        "customer_city": ["City_" + str(i%5) for i in range(20)],
        "customer_state": ["SP", "RJ", "MG", "RS", "PR"] * 4,
        "customer_zip_code_prefix": [10000 + i for i in range(20)],
    })
    customers.to_csv(tmp_in / "olist_customers_dataset.csv", index=False)
    
    # Sellers
    sellers = pd.DataFrame({
        "seller_id": [f"S{i}" for i in range(15)],
        "seller_city": ["Seller_City_" + str(i%3) for i in range(15)],
        "seller_state": ["SP", "RJ", "MG"] * 5,
    })
    sellers.to_csv(tmp_in / "olist_sellers_dataset.csv", index=False)
    
    # Payments
    payments = pd.DataFrame({
        "order_id": [f"O{i}" for i in range(1, 101)],
        "payment_sequential": [1] * 100,
        "payment_type": ["credit_card", "boleto", "voucher", "debit_card"] * 25,
        "payment_installments": [1, 1, 1, 2, 3, 1, 4, 1, 1, 6] * 10,
        "payment_value": [100 + (i % 50) * 10 for i in range(100)],
    })
    payments.to_csv(tmp_in / "olist_order_payments_dataset.csv", index=False)
    
    # Reviews
    reviews = pd.DataFrame({
        "review_id": [f"R{i}" for i in range(1, 81)],
        "order_id": [f"O{i}" for i in range(1, 81)],
        "review_score": [5, 4, 5, 3, 4, 5, 2, 5, 4, 3] * 8,
    })
    reviews.to_csv(tmp_in / "olist_order_reviews_dataset.csv", index=False)
    
    # Products
    products = pd.DataFrame({
        "product_id": [f"P{i}" for i in range(30)],
        "product_category_name": [f"cat_{i%8}" for i in range(30)],
    })
    products.to_csv(tmp_in / "olist_products_dataset.csv", index=False)
    
    # Translation
    translation = pd.DataFrame({
        "product_category_name": [f"cat_{i}" for i in range(8)],
        "product_category_name_english": [f"Category {i}" for i in range(8)],
    })
    translation.to_csv(tmp_in / "product_category_name_translation.csv", index=False)
    
    # Geolocation
    geo = pd.DataFrame({
        "geolocation_zip_code_prefix": list(range(10000, 10020)),
        "geolocation_lat": [-23.5] * 20,
        "geolocation_lng": [-46.6] * 20,
        "geolocation_city": ["Sao Paulo"] * 20,
        "geolocation_state": ["SP"] * 20,
    })
    geo.to_csv(tmp_in / "olist_geolocation_dataset.csv", index=False)
```

---

## Directory Structure for Deliverables

After implementation, the pipeline output will have:

```
outputs/
└── run_YYYYMMDD_HHMMSS/
    ├── cleaned_*.csv                    # Cleaned source tables
    ├── master_analytics.csv             # Final joined dataset
    ├── master_analytics.parquet         # Parquet with partitioning
    ├── customer_rfm.csv                 # NEW: RFM scores per customer
    ├── cohort_retention_matrix.csv      # NEW: Cohort retention rates
    ├── customer_churn_analysis.csv      # NEW: Churn probabilities
    ├── seller_fulfillment_times.csv     # NEW: Seller fulfillment metrics
    ├── freight_by_region.csv            # NEW: Freight drag by region
    ├── payment_installment_analysis.csv # NEW: Payment installment behavior
    ├── category_revenue.csv             # Category revenue
    ├── monthly_revenue.csv              # Monthly GMV trend
    ├── delivery_sla_analysis.csv        # Delivery timing buckets
    ├── review_delay_analysis.csv        # Review score vs delay
    ├── geographic_freight_delivery.csv  # State-to-state freight
    ├── payment_method_breakdown.csv     # Payment type distribution
    ├── dashboard_data.json              # NEW: Lightweight JSON for HTML/JS dashboard
    ├── interactive_dashboard.html       # Plotly interactive dashboard
    ├── visualizations.pdf               # All charts in PDF
    ├── business_report.docx/.pdf        # Executive report
    ├── data_dictionary.md               # Schema documentation
    ├── methodology.md                   # Calculation methodologies
    └── manifest.json                    # Run manifest
```

---

## File Organization Standards

### Data Directories
```
/data
  /raw                    # Original source files (read-only)
  /processed              # Cleaned CSV/Parquet outputs
/scripts
  /pipeline               # multi_pipeline.py, data_cleaner.py
  /analytics              # analyzer.py, features.py
  /visualization          # visualization_engine.py, dashboard_data.py
/dashboard
  index.html              # Main dashboard entry
  dashboard_data.json     # Lightweight data payload
  assets/                 # JS/CSS libraries (Chart.js, Plotly.js)
/notebooks                # Exploratory analysis notebooks
/README.md                # Business metrics, KPI logic, setup instructions
```

---

## Validation Checklist

### Functional Requirements
- [ ] RFM segmentation computed and exported
- [ ] Cohort retention analysis computed and exported
- [ ] Customer churn analysis computed (with sklearn)
- [ ] Seller fulfillment times (approval, handoff, transit)
- [ ] Freight-to-product cost ratios by region
- [ ] Payment installment behavior analysis
- [ ] Review score vs delivery delay correlation
- [ ] All metrics in `dashboard_data.json`
- [ ] Interactive HTML dashboard renders all metrics

### Quality Requirements
- [ ] All new tests pass (`pytest tests/test_enhanced_analytics.py -v`)
- [ ] Integration test passes (`pytest tests/test_pipeline_enhanced.py -v`)
- [ ] All existing tests still pass (`pytest tests/ -v`)
- [ ] No pytest failures
- [ ] Dashboard loads without JS errors
- [ ] Output files are valid UTF-8 CSV/JSON

### Documentation
- [ ] README.md updated with new metrics definitions
- [ ] data_dictionary.md includes new columns
- [ ] methodology.md documents all calculations

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| scikit-learn not installed | Churn analysis wrapped in try/except; graceful degradation |
| Large dataset memory | Use DuckDB for aggregation before loading to pandas |
| Missing columns in non-Olist data | Generic table detection with fallback; skip gracefully |
| Dashboard data too large | Aggregate to top-N; use sampling for correlation matrices |

---

## Timeline Summary

| Week | Deliverable |
|------|-------------|
| 1 | Phase 1-2: Wire AnalyticsEngine, add seller fulfillment metrics |
| 2 | Phase 3-5: Freight ratios, payment installments, dashboard JSON |
| 3 | Phase 6-7: Enhanced dashboard, comprehensive tests |

---

## Success Criteria

1. **All 234+ existing tests pass** + new tests pass
2. **Pipeline runs end-to-end** on Olist dataset producing all new outputs
3. **Dashboard loads** and displays all KPIs with interactive filtering
4. **JSON payload < 500KB** for fast dashboard loading
5. **Documentation complete** with business metric definitions