#!/usr/bin/env python3
"""DataPilot AI - Interactive Streamlit Dashboard.

Provides an interactive web interface for exploring analytics outputs,
visualizing key metrics, and exploring root-cause insights from data analysis.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="DataPilot AI - Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Main theme colors - enterprise palette */
    .main {
        background-color: #f8f9fa;
    }
    .naavy {
        color: #1a365d;
        font-weight: 600;
    }
    .slate {
        color: #4a5568;
    }
    .accent {
        color: #dd6b20;
    }
    .card {
        background: white;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .stSelectbox > div > div { margin-bottom: 0; }
    .stRadio > div { flex-direction: row; justify-content: center; }
</style>
""", unsafe_allow_html=True)

st.title("📊 DataPilot AI - Interactive Dashboard")
st.markdown("### Data Analytics & BI Agent - Executive Insights")

# Sidebar for navigation
st.sidebar.title("Navigation")
analysis_page = st.sidebar.radio("Go to", ["Executive Summary", "RFM Analysis", "Delivery Impact", "Cohort & Churn", "Data Exploration"])

# Initialize session state
if "run_data" not in st.session_state:
    st.session_state.run_data = None
if "run_id" not in st.session_state:
    st.session_state.run_id = None

# Load analysis data
def load_run_data(run_id):
    """Load analysis run data from the outputs directory."""
    run_dir = Path(f"outputs/run_{run_id}") if run_id else None
    if run_dir and run_dir.exists():
        try:
            # Load EDA JSON which contains KPIs, findings, chart data
            eda_path = run_dir / "eda.json"
            if eda_path.exists():
                with open(eda_path) as f:
                    eda = json.load(f)
                return eda
        except Exception as e:
            st.error(f"Error loading run data: {e}")
    return None

# Executive Summary Page
if analysis_page == "Executive Summary":
    st.header("📋 Executive Summary")

    run_id = st.text_input("Run ID", placeholder="e.g., run_20261101_120000")
    if run_id:
        st.session_state.run_id = run_id
        data = load_run_data(run_id)
        if data:
            kpis = data.get("kpis", {})
            findings = data.get("findings", [])
            recommendations = data.get("recommendations", [])
            quality = data.get("quality", {})

            # KPI Metrics Row
            st.subheader("Key Performance Indicators")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                total = kpis.get("total_revenue_or_amount") or kpis.get("joined_metric_total", 0)
                st.metric("Total Revenue", f"${total:,.2f}" if total else "N/A")

            with col2:
                orders = kpis.get("joined_rows", 0)
                st.metric("Total Orders", f"{orders:,}" if orders else "N/A")

            with col3:
                retention = kpis.get("minimum_retention", 0.80) * 100
                st.metric("Data Retention", f"{retention:.1f}%")

            with col4:
                profit = kpis.get("profit_margin_pct", 0)
                st.metric("Profit Margin", f"{profit:.1%}" if profit else "N/A")

            # Insights Expander
            with st.expander("🔍 Key Findings", expanded=True):
                for finding in findings[:10]:
                    st.info(finding)

            # Recommendations
            if recommendations:
                st.subheader("🎯 Strategic Recommendations")
                for rec in recommendations[:5]:
                    st.success(f"• {rec}")
        else:
            st.warning("Run ID not found or no data available. Please upload data to start analysis.")

# RFM Analysis Page
elif analysis_page == "RFM Analysis":
    st.header("👥 RFM Customer Segmentation")

    run_id = st.text_input("Run ID for RFM Analysis", placeholder="e.g., run_20261101_120000")
    if run_id:
        st.session_state.run_id = run_id
        data = load_run_data(run_id)
        if data and data.get("rfm_analysis"):
            rfm_data = data["rfm_analysis"]

            if rfm_data:
                # Convert to DataFrame for visualization
                df = pd.DataFrame(rfm_data)

                # Segment distribution
                st.subheader("Customer Segment Distribution")
                if "segment" in df.columns:
                    segment_counts = df["segment"].value_counts()
                    fig = px.pie(
                        values=segment_counts.values,
                        names=segment_counts.index,
                        title="Customer Segment Distribution",
                        color_discrete_map={
                            "Champions": "#2ecc71",
                            "Loyal": "#3498db",
                            "Big Spenders": "#9b59b6",
                            "At Risk": "#e74c3c",
                            "Needs Attention": "#f39c12",
                            "Regular": "#95a5a6"
                        }
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Key metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg Recency", f"{data.get('delivery_review_impact', {}).get('facts', {}).get('avg_recency', 0):.1f} days")
                with col2:
                    st.metric("Avg Frequency", f"{data.get('delivery_review_impact', {}).get('facts', {}).get('avg_frequency', 0):.1f} orders")
                with col3:
                    st.metric("Avg Monetary", f"${data.get('delivery_review_impact', {}).get('facts', {}).get('avg_monetary', 0):,.2f}")

                # At-risk customers
                at_risk = df[df.get("segment", "") == "At Risk"] if "segment" in df.columns else pd.DataFrame()
                st.metric("At-Risk Customers", len(at_risk))
            else:
                st.info("RFM analysis data not available for this run. RFM requires recency_days, frequency, and historical_clv_proxy columns.")
        else:
            st.warning("Run ID not found or RFM data not available.")

# Delivery Impact Page
elif analysis_page == "Delivery Impact":
    st.header("🚚 Delivery Delay & Review Impact")

    run_id = st.text_input("Run ID for Delivery Analysis", placeholder="e.g., run_20261101_120000")
    if run_id:
        st.session_state.run_id = run_id
        data = load_run_data(run_id)
        if data and data.get("delivery_review_impact"):
            impact = data["delivery_review_impact"]

            st.subheader("Delivery-to-Review Correlation")

            col1, col2 = st.columns(2)
            with col1:
                avg_delay = impact.get("facts", {}).get("avg_delivery_delay", 0)
                st.metric("Average Delivery Delay", f"{avg_delay:.1f} days" if avg_delay else "N/A")

            with col2:
                avg_review = impact.get("facts", {}).get("avg_review_score", 0)
                st.metric("Average Review Score", f"{avg_review:.1f}/5" if avg_review else "N/A")

            # Correlation
            pearson = impact.get("facts", {}).get("correlation_pearson", None)
            spearman = impact.get("facts", {}).get("correlation_spearman", None)

            if pearson is not None:
                st.subheader("Correlation Analysis")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Pearson r", f"{pearson:.3f}")
                with col2:
                    st.metric("Spearman ρ", f"{spearman:.3f}" if spearman else "N/A")

                # Interpret correlation
                if abs(pearson) > 0.5:
                    direction = "strong" + (" positive" if pearson > 0 else " negative")
                    st.info(f"📈 {direction} correlation between delivery delays and review scores")
                elif abs(pearson) > 0.3:
                    direction = "moderate" + (" positive" if pearson > 0 else " negative")
                    st.warning(f"⚠️ {direction} correlation")
                elif abs(pearson) > 0:
                    direction = "weak" + (" positive" if pearson > 0 else " negative")
                    st.info(f"ℹ️ {direction} correlation")
                else:
                    st.info("ℹ️ No significant correlation detected")

            # Valid pairs count
            valid_pairs = impact.get("facts", {}).get("valid_pairs", 0)
            st.metric("Valid Order-Review Pairs", f"{valid_pairs:,}")
        else:
            st.warning("Run ID not found or delivery-review impact data not available.")

# Cohort & Churn Page
elif analysis_page == "Cohort & Churn":
    st.header("📈 Cohort & Customer Retention Analysis")

    run_id = st.text_input("Run ID for Cohort Analysis", placeholder="e.g., run_20261101_120000")
    if run_id:
        st.session_state.run_id = run_id
        data = load_run_data(run_id)
        if data and data.get("churn_indicators"):
            churn = data["churn_indicators"]

            st.subheader("Customer Retention Metrics")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Customers", f"{churn.get('facts', {}).get('total_customers', 0):,}")
            with col2:
                st.metric("Repeat Customers", f"{churn.get('facts', {}).get('repeat_customers', 0):,}")
            with col3:
                st.metric("Repeat Rate", f"{churn.get('facts', {}).get('repeat_rate_pct', 0):.1f}%")

            churn_rate = churn.get("facts", {}).get("churn_rate_pct", 0)
            with col1:
                st.metric("Churn Rate", f"{churn_rate:.1f}%")

            avg_orders = churn.get("facts", {}).get("avg_orders_per_customer", 0)
            st.metric("Avg Orders per Customer", f"{avg_orders:.2f}")

            max_orders = churn.get("facts", {}).get("max_orders_single_customer", 0)
            st.metric("Max Orders (Single Customer)", f"{max_orders}")

            # Insights
            st.subheader("📋 Cohort Insights")
            for finding in churn.get("findings", []):
                st.info(finding)
        else:
            st.warning("Run ID not found or cohort analysis data not available. Requires customer ID and date columns.")

# Data Exploration Page
elif analysis_page == "Data Exploration":
    st.header("🔍 Data Exploration")

    run_id = st.text_input("Run ID for Data Exploration", placeholder="e.g., run_20261101_120000")
    if run_id:
        st.session_state.run_id = run_id
        data = load_run_data(run_id)
        if data:
            st.subheader("Quality Metrics")
            quality = data.get("quality", {})

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Rows", f"{quality.get('rows', 0):,}")
            with col2:
                st.metric("Total Columns", f"{quality.get('columns', 0)}")
            with col3:
                st.metric("Missing Data", f"{quality.get('missing_pct', 0):.1f}%")

            # Top categories
            cat_counts = quality.get("category_counts", [])
            if cat_counts:
                st.subheader("Top Categories")
                for cat in cat_counts[:5]:
                    st.write(f"• {cat['field']}: {cat['largest_group_share_pct']:.1f}% largest group ({cat['distinct_groups']} groups)")
        else:
            st.warning("Run ID not found or no data available.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.8rem;">
    DataPilot AI &bull; Interactive Analytics Dashboard &bull;
    <a href='https://claude.com/claude-code' target='_blank'>Generated with Claude Code</a>
</div>
""", unsafe_allow_html=True)
