#!/usr/bin/env python3
"""
Olist E-Commerce Deep Analytics Pipeline

Computes comprehensive business metrics from the Olist dataset:
- Customer Lifetime Value (CLV) & RFM Segmentation
- Delivery & Logistics Performance
- Review & Sentiment Correlation
- Payment Analytics
- Geographic Analysis
- Category Revenue Analysis

Exports pre-aggregated JSON files for dashboard consumption.
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timedelta
import warnings

import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# Paths
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
AGGREGATED_DIR = Path(__file__).resolve().parents[2] / "data" / "aggregated"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> dict[str, pd.DataFrame]:
    """Load all raw CSV files."""
    files = {
        'customers': 'olist_customers_dataset.csv',
        'geolocation': 'olist_geolocation_dataset.csv',
        'order_items': 'olist_order_items_dataset.csv',
        'order_payments': 'olist_order_payments_dataset.csv',
        'order_reviews': 'olist_order_reviews_dataset.csv',
        'orders': 'olist_orders_dataset.csv',
        'products': 'olist_products_dataset.csv',
        'sellers': 'olist_sellers_dataset.csv',
        'category_translation': 'product_category_name_translation.csv',
    }

    data = {}
    for name, filename in files.items():
        path = RAW_DIR / filename
        print(f"Loading {filename}...")
        data[name] = pd.read_csv(path, low_memory=False)

    return data


def clean_data(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean and prepare all datasets."""
    print("Cleaning data...")

    # Convert date columns
    date_cols_orders = [
        'order_purchase_timestamp', 'order_approved_at',
        'order_delivered_carrier_date', 'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]
    for col in date_cols_orders:
        if col in data['orders'].columns:
            data['orders'][col] = pd.to_datetime(data['orders'][col], errors='coerce')

    if 'shipping_limit_date' in data['order_items'].columns:
        data['order_items']['shipping_limit_date'] = pd.to_datetime(
            data['order_items']['shipping_limit_date'], errors='coerce'
        )

    if 'review_creation_date' in data['order_reviews'].columns:
        data['order_reviews']['review_creation_date'] = pd.to_datetime(
            data['order_reviews']['review_creation_date'], errors='coerce'
        )
    if 'review_answer_timestamp' in data['order_reviews'].columns:
        data['order_reviews']['review_answer_timestamp'] = pd.to_datetime(
            data['order_reviews']['review_answer_timestamp'], errors='coerce'
        )

    # Merge category translation
    data['products'] = data['products'].merge(
        data['category_translation'], on='product_category_name', how='left'
    )

    # Save processed data
    for name, df in data.items():
        out_path = PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  Saved {name} to {out_path}")

    return data


def build_master_table(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the master analytics table by joining all relevant tables."""
    print("Building master analytics table...")

    # Start with orders (delivered only for most metrics)
    orders = data['orders'][data['orders']['order_status'] == 'delivered'].copy()

    # Join order_items to get price, freight, product, seller
    items = data['order_items'].copy()

    # Aggregate items per order
    order_items_agg = items.groupby('order_id').agg(
        total_price=('price', 'sum'),
        total_freight=('freight_value', 'sum'),
        item_count=('order_item_id', 'count'),
        unique_products=('product_id', 'nunique'),
        unique_sellers=('seller_id', 'nunique'),
        product_ids=('product_id', lambda x: list(x.unique())),
        seller_ids=('seller_id', lambda x: list(x.unique())),
    ).reset_index()

    master = orders.merge(order_items_agg, on='order_id', how='left')

    # Join payments
    payments = data['order_payments'].groupby('order_id').agg(
        total_payment=('payment_value', 'sum'),
        payment_types=('payment_type', lambda x: list(x.unique())),
        max_installments=('payment_installments', 'max'),
        payment_count=('payment_sequential', 'max'),
    ).reset_index()
    master = master.merge(payments, on='order_id', how='left')

    # Join reviews
    reviews = data['order_reviews'].groupby('order_id').agg(
        review_score=('review_score', 'mean'),
        review_count=('review_id', 'count'),
    ).reset_index()
    master = master.merge(reviews, on='order_id', how='left')

    # Join customers
    customers = data['customers'][['customer_id', 'customer_unique_id', 'customer_city', 'customer_state', 'customer_zip_code_prefix']]
    master = master.merge(customers, on='customer_id', how='left')

    # Add product categories
    # Explode product_ids and join categories
    product_cats = data['products'][['product_id', 'product_category_name_english']].drop_duplicates('product_id')
    product_cats.columns = ['product_id', 'category_english']

    # Get primary category per order (most expensive item's category)
    items_with_cat = items.merge(product_cats, on='product_id', how='left')
    primary_cat = items_with_cat.sort_values('price', ascending=False).groupby('order_id').first()['category_english'].reset_index()
    primary_cat.columns = ['order_id', 'primary_category']
    master = master.merge(primary_cat, on='order_id', how='left')

    # Calculate delivery metrics
    master['delivery_delay_days'] = (
        master['order_delivered_customer_date'] - master['order_estimated_delivery_date']
    ).dt.total_seconds() / (24 * 3600)
    master['is_delayed'] = master['delivery_delay_days'] > 0

    master['fulfillment_days'] = (
        master['order_delivered_carrier_date'] - master['order_approved_at']
    ).dt.total_seconds() / (24 * 3600)

    master['carrier_days'] = (
        master['order_delivered_customer_date'] - master['order_delivered_carrier_date']
    ).dt.total_seconds() / (24 * 3600)

    master['freight_to_product_ratio'] = master['total_freight'] / master['total_price']

    # Add time features
    master['purchase_year'] = master['order_purchase_timestamp'].dt.year
    master['purchase_month'] = master['order_purchase_timestamp'].dt.month
    master['purchase_quarter'] = master['order_purchase_timestamp'].dt.quarter
    master['purchase_year_month'] = master['order_purchase_timestamp'].dt.to_period('M').astype(str)

    return master


def compute_clv_rfm(master: pd.DataFrame, data: dict[str, pd.DataFrame]) -> dict:
    """Compute Customer Lifetime Value and RFM Segmentation."""
    print("Computing CLV and RFM...")

    # Filter delivered orders only
    delivered = master[master['order_status'] == 'delivered'].copy()

    # Reference date (max purchase date in dataset)
    ref_date = delivered['order_purchase_timestamp'].max()

    # Customer-level aggregations
    customer_metrics = delivered.groupby('customer_unique_id').agg(
        first_purchase=('order_purchase_timestamp', 'min'),
        last_purchase=('order_purchase_timestamp', 'max'),
        total_orders=('order_id', 'nunique'),
        total_revenue=('total_payment', 'sum'),
        avg_order_value=('total_payment', 'mean'),
        total_items=('item_count', 'sum'),
        unique_categories=('primary_category', 'nunique'),
        avg_review_score=('review_score', 'mean'),
        total_freight=('total_freight', 'sum'),
        delayed_orders=('is_delayed', 'sum'),
    ).reset_index()

    # RFM Calculations
    customer_metrics['recency_days'] = (ref_date - customer_metrics['last_purchase']).dt.days
    customer_metrics['frequency'] = customer_metrics['total_orders']
    customer_metrics['monetary'] = customer_metrics['total_revenue']

    # RFM Scoring (1-5 quintiles)
    for col in ['recency_days', 'frequency', 'monetary']:
        if col == 'recency_days':
            # Lower recency is better (more recent)
            customer_metrics[f'{col}_score'] = pd.qcut(
                customer_metrics[col].rank(method='first'),
                q=5, labels=[5,4,3,2,1], duplicates='drop'
            ).astype(int)
        else:
            # Higher frequency/monetary is better
            customer_metrics[f'{col}_score'] = pd.qcut(
                customer_metrics[col].rank(method='first'),
                q=5, labels=[1,2,3,4,5], duplicates='drop'
            ).astype(int)

    customer_metrics['rfm_score'] = (
        customer_metrics['recency_days_score'].astype(str) +
        customer_metrics['frequency_score'].astype(str) +
        customer_metrics['monetary_score'].astype(str)
    )

    # RFM Segmentation
    def segment_rfm(row):
        r, f, m = row['recency_days_score'], row['frequency_score'], row['monetary_score']
        if r >= 4 and f >= 4 and m >= 4:
            return 'Champions'
        elif r >= 3 and f >= 3 and m >= 3:
            return 'Loyal Customers'
        elif r >= 4 and f <= 2:
            return 'New Customers'
        elif r <= 2 and f >= 3 and m >= 3:
            return 'At Risk'
        elif r <= 2 and f <= 2 and m <= 2:
            return 'Lost Customers'
        elif r >= 3 and f <= 2 and m >= 3:
            return 'Potential Loyalists'
        elif r <= 2 and f >= 3 and m <= 2:
            return 'Need Attention'
        else:
            return 'Others'

    customer_metrics['rfm_segment'] = customer_metrics.apply(segment_rfm, axis=1)

    # CLV Calculation (simplified: avg_order_value * purchase_frequency * customer_lifespan)
    # Using cohort-based approach
    customer_metrics['customer_lifespan_days'] = (
        customer_metrics['last_purchase'] - customer_metrics['first_purchase']
    ).dt.days
    customer_metrics['customer_lifespan_days'] = customer_metrics['customer_lifespan_days'].clip(lower=1)

    # Purchase frequency per year
    customer_metrics['purchase_freq_per_year'] = (
        customer_metrics['total_orders'] / (customer_metrics['customer_lifespan_days'] / 365.25)
    ).clip(lower=1)

    # Predictive CLV (simplified)
    customer_metrics['predicted_clv'] = (
        customer_metrics['avg_order_value'] *
        customer_metrics['purchase_freq_per_year'] *
        2  # Assume 2-year horizon
    )

    # Overall metrics
    total_customers = len(customer_metrics)
    repeat_customers = (customer_metrics['total_orders'] > 1).sum()

    rfm_distribution = customer_metrics['rfm_segment'].value_counts().to_dict()

    return {
        'customer_metrics': customer_metrics,
        'summary': {
            'total_customers': int(total_customers),
            'repeat_customers': int(repeat_customers),
            'repeat_rate': float(repeat_customers / total_customers),
            'avg_clv': float(customer_metrics['predicted_clv'].mean()),
            'median_clv': float(customer_metrics['predicted_clv'].median()),
            'rfm_distribution': rfm_distribution,
        }
    }


def compute_delivery_performance(master: pd.DataFrame) -> dict:
    """Compute delivery and logistics performance metrics."""
    print("Computing delivery performance...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    # Overall delivery metrics
    total_delivered = len(delivered)
    delayed_orders = delivered['is_delayed'].sum()
    delay_rate = delayed_orders / total_delivered if total_delivered > 0 else 0

    avg_delay_days = delivered[delivered['is_delayed']]['delivery_delay_days'].mean()
    avg_fulfillment_days = delivered['fulfillment_days'].mean()
    avg_carrier_days = delivered['carrier_days'].mean()

    # Delivery delay by category
    delay_by_category = delivered.groupby('primary_category').agg(
        total_orders=('order_id', 'count'),
        delayed_orders=('is_delayed', 'sum'),
        avg_delay_days=('delivery_delay_days', 'mean'),
        avg_fulfillment_days=('fulfillment_days', 'mean'),
        avg_carrier_days=('carrier_days', 'mean'),
    ).reset_index()
    delay_by_category['delay_rate'] = delay_by_category['delayed_orders'] / delay_by_category['total_orders']

    # Delivery delay by state
    delay_by_state = delivered.groupby('customer_state').agg(
        total_orders=('order_id', 'count'),
        delayed_orders=('is_delayed', 'sum'),
        avg_delay_days=('delivery_delay_days', 'mean'),
    ).reset_index()
    delay_by_state['delay_rate'] = delay_by_state['delayed_orders'] / delay_by_state['total_orders']

    # Seller fulfillment performance
    seller_perf = master[master['order_status'] == 'delivered'].copy()
    # Explode seller_ids
    seller_rows = []
    for _, row in seller_perf.iterrows():
        if isinstance(row.get('seller_ids'), list) and row['seller_ids']:
            for seller_id in row['seller_ids']:
                seller_rows.append({
                    'seller_id': seller_id,
                    'fulfillment_days': row['fulfillment_days'],
                    'delivery_delay_days': row['delivery_delay_days'],
                    'is_delayed': row['is_delayed'],
                    'total_price': row['total_price'] / len(row['seller_ids']) if len(row['seller_ids']) > 0 else 0,
                })

    if seller_rows:
        seller_df = pd.DataFrame(seller_rows)
        seller_metrics = seller_df.groupby('seller_id').agg(
            total_orders=('seller_id', 'count'),
            avg_fulfillment_days=('fulfillment_days', 'mean'),
            avg_delivery_delay=('delivery_delay_days', 'mean'),
            delay_rate=('is_delayed', 'mean'),
            total_revenue=('total_price', 'sum'),
        ).reset_index()
        seller_metrics = seller_metrics.sort_values('total_revenue', ascending=False).head(20)
    else:
        seller_metrics = pd.DataFrame()

    # Freight analysis
    freight_stats = {
        'avg_freight_to_product_ratio': float(delivered['freight_to_product_ratio'].mean()),
        'median_freight_to_product_ratio': float(delivered['freight_to_product_ratio'].median()),
        'avg_freight_value': float(delivered['total_freight'].mean()),
        'avg_product_value': float(delivered['total_price'].mean()),
    }

    return {
        'summary': {
            'total_delivered_orders': int(total_delivered),
            'delayed_orders': int(delayed_orders),
            'delay_rate': float(delay_rate),
            'avg_delay_days': float(avg_delay_days) if not pd.isna(avg_delay_days) else 0,
            'avg_fulfillment_days': float(avg_fulfillment_days) if not pd.isna(avg_fulfillment_days) else 0,
            'avg_carrier_days': float(avg_carrier_days) if not pd.isna(avg_carrier_days) else 0,
        },
        'delay_by_category': delay_by_category.to_dict('records'),
        'delay_by_state': delay_by_state.to_dict('records'),
        'top_sellers': seller_metrics.to_dict('records') if not seller_metrics.empty else [],
        'freight_stats': freight_stats,
    }


def compute_review_analysis(master: pd.DataFrame) -> dict:
    """Compute review score analysis and correlation with delivery."""
    print("Computing review analysis...")

    delivered = master[master['order_status'] == 'delivered'].dropna(subset=['review_score']).copy()

    if len(delivered) == 0:
        return {'summary': {}, 'score_distribution': {}, 'delay_impact': []}

    # Score distribution
    score_dist = delivered['review_score'].value_counts().sort_index().to_dict()
    avg_score = delivered['review_score'].mean()

    # Review score vs delivery delay
    delay_bins = [-np.inf, 0, 1, 3, 7, 14, np.inf]
    delay_labels = ['Early/On-time', '1 day late', '2-3 days late', '4-7 days late', '1-2 weeks late', '2+ weeks late']
    delivered['delay_bucket'] = pd.cut(delivered['delivery_delay_days'], bins=delay_bins, labels=delay_labels)

    delay_impact = delivered.groupby('delay_bucket', observed=True).agg(
        avg_score=('review_score', 'mean'),
        order_count=('order_id', 'count'),
        pct_1_star=('review_score', lambda x: (x == 1).mean() * 100),
        pct_5_star=('review_score', lambda x: (x == 5).mean() * 100),
    ).reset_index()

    # Review score by category
    score_by_category = delivered.groupby('primary_category').agg(
        avg_score=('review_score', 'mean'),
        order_count=('order_id', 'count'),
        pct_5_star=('review_score', lambda x: (x == 5).mean() * 100),
    ).reset_index().sort_values('avg_score')

    # Review score by payment type
    # Explode payment types
    payment_rows = []
    for _, row in delivered.iterrows():
        if isinstance(row.get('payment_types'), list) and row['payment_types']:
            for ptype in row['payment_types']:
                payment_rows.append({
                    'payment_type': ptype,
                    'review_score': row['review_score'],
                })

    if payment_rows:
        payment_df = pd.DataFrame(payment_rows)
        score_by_payment = payment_df.groupby('payment_type').agg(
            avg_score=('review_score', 'mean'),
            order_count=('review_score', 'count'),
        ).reset_index().sort_values('avg_score', ascending=False)
    else:
        score_by_payment = pd.DataFrame()

    return {
        'summary': {
            'total_reviews': int(len(delivered)),
            'avg_review_score': float(avg_score),
            'score_distribution': {str(k): int(v) for k, v in score_dist.items()},
        },
        'delay_impact': delay_impact.to_dict('records'),
        'score_by_category': score_by_category.to_dict('records'),
        'score_by_payment': score_by_payment.to_dict('records') if not score_by_payment.empty else [],
    }


def compute_payment_analytics(master: pd.DataFrame) -> dict:
    """Compute payment type distribution and installment behavior."""
    print("Computing payment analytics...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    # Explode payment types
    payment_rows = []
    for _, row in delivered.iterrows():
        if isinstance(row.get('payment_types'), list) and row['payment_types']:
            for ptype in row['payment_types']:
                payment_rows.append({
                    'payment_type': ptype,
                    'payment_value': row['total_payment'] / len(row['payment_types']) if len(row['payment_types']) > 0 else 0,
                    'installments': row['max_installments'],
                    'order_id': row['order_id'],
                })

    if not payment_rows:
        return {'summary': {}, 'payment_type_distribution': [], 'installment_analysis': []}

    payment_df = pd.DataFrame(payment_rows)

    # Payment type distribution
    payment_dist = payment_df.groupby('payment_type').agg(
        order_count=('order_id', 'count'),
        total_revenue=('payment_value', 'sum'),
        avg_order_value=('payment_value', 'mean'),
        avg_installments=('installments', 'mean'),
    ).reset_index().sort_values('order_count', ascending=False)
    payment_dist['pct_orders'] = payment_dist['order_count'] / payment_dist['order_count'].sum() * 100
    payment_dist['pct_revenue'] = payment_dist['total_revenue'] / payment_dist['total_revenue'].sum() * 100

    # Installment analysis
    installment_analysis = payment_df.groupby('installments').agg(
        order_count=('order_id', 'count'),
        total_revenue=('payment_value', 'sum'),
        avg_order_value=('payment_value', 'mean'),
        unique_payment_types=('payment_type', 'nunique'),
    ).reset_index().sort_values('installments')
    installment_analysis['pct_orders'] = installment_analysis['order_count'] / installment_analysis['order_count'].sum() * 100

    # Installments by payment type
    installments_by_type = payment_df.groupby(['payment_type', 'installments']).agg(
        order_count=('order_id', 'count'),
    ).reset_index()

    return {
        'summary': {
            'total_transactions': int(len(payment_df)),
            'total_revenue': float(payment_df['payment_value'].sum()),
            'avg_installments': float(payment_df['installments'].mean()),
        },
        'payment_type_distribution': payment_dist.to_dict('records'),
        'installment_analysis': installment_analysis.to_dict('records'),
        'installments_by_type': installments_by_type.to_dict('records'),
    }


def compute_geographic_analysis(master: pd.DataFrame, data: dict[str, pd.DataFrame]) -> dict:
    """Compute geographic analysis by state and city."""
    print("Computing geographic analysis...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    # State-level metrics
    state_metrics = delivered.groupby('customer_state').agg(
        total_orders=('order_id', 'count'),
        total_revenue=('total_payment', 'sum'),
        unique_customers=('customer_unique_id', 'nunique'),
        avg_order_value=('total_payment', 'mean'),
        avg_review_score=('review_score', 'mean'),
        delay_rate=('is_delayed', 'mean'),
        avg_freight_ratio=('freight_to_product_ratio', 'mean'),
    ).reset_index().sort_values('total_revenue', ascending=False)

    state_metrics['revenue_per_customer'] = state_metrics['total_revenue'] / state_metrics['unique_customers']

    # Top cities
    city_metrics = delivered.groupby(['customer_state', 'customer_city']).agg(
        total_orders=('order_id', 'count'),
        total_revenue=('total_payment', 'sum'),
        unique_customers=('customer_unique_id', 'nunique'),
    ).reset_index().sort_values('total_revenue', ascending=False).head(30)

    # Seller geography
    seller_geo = data['sellers'][['seller_id', 'seller_state', 'seller_city']].drop_duplicates()
    seller_counts = seller_geo.groupby('seller_state').size().reset_index(name='seller_count')
    state_metrics = state_metrics.merge(seller_counts, left_on='customer_state', right_on='seller_state', how='left')
    state_metrics['seller_count'] = state_metrics['seller_count'].fillna(0).astype(int)

    return {
        'by_state': state_metrics.to_dict('records'),
        'top_cities': city_metrics.to_dict('records'),
    }


def compute_category_revenue(master: pd.DataFrame) -> dict:
    """Compute revenue by product category."""
    print("Computing category revenue...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    cat_metrics = delivered.groupby('primary_category').agg(
        total_orders=('order_id', 'count'),
        total_revenue=('total_payment', 'sum'),
        total_freight=('total_freight', 'sum'),
        unique_customers=('customer_unique_id', 'nunique'),
        avg_order_value=('total_payment', 'mean'),
        avg_review_score=('review_score', 'mean'),
        avg_freight_ratio=('freight_to_product_ratio', 'mean'),
        delay_rate=('is_delayed', 'mean'),
    ).reset_index().sort_values('total_revenue', ascending=False)

    cat_metrics['revenue_share_pct'] = cat_metrics['total_revenue'] / cat_metrics['total_revenue'].sum() * 100
    cat_metrics['cum_revenue_share'] = cat_metrics['revenue_share_pct'].cumsum()

    # Monthly revenue by category (top 10)
    top_cats = cat_metrics.head(10)['primary_category'].tolist()
    monthly_cat = delivered[delivered['primary_category'].isin(top_cats)].groupby(
        ['purchase_year_month', 'primary_category']
    ).agg(
        revenue=('total_payment', 'sum'),
        orders=('order_id', 'count'),
    ).reset_index()

    return {
        'category_summary': cat_metrics.to_dict('records'),
        'monthly_by_category': monthly_cat.to_dict('records'),
    }


def compute_time_series(master: pd.DataFrame) -> dict:
    """Compute time series metrics for trend analysis."""
    print("Computing time series...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    # Monthly metrics
    monthly = delivered.groupby('purchase_year_month').agg(
        total_orders=('order_id', 'count'),
        total_revenue=('total_payment', 'sum'),
        unique_customers=('customer_unique_id', 'nunique'),
        avg_order_value=('total_payment', 'mean'),
        avg_review_score=('review_score', 'mean'),
        delay_rate=('is_delayed', 'mean'),
        total_freight=('total_freight', 'sum'),
    ).reset_index().sort_values('purchase_year_month')

    monthly['aov'] = monthly['total_revenue'] / monthly['total_orders']
    monthly['freight_ratio'] = monthly['total_freight'] / monthly['total_revenue']

    # Quarterly metrics
    quarterly = delivered.groupby(['purchase_year', 'purchase_quarter']).agg(
        total_orders=('order_id', 'count'),
        total_revenue=('total_payment', 'sum'),
        unique_customers=('customer_unique_id', 'nunique'),
    ).reset_index().sort_values(['purchase_year', 'purchase_quarter'])

    quarterly['period'] = quarterly['purchase_year'].astype(str) + 'Q' + quarterly['purchase_quarter'].astype(str)

    # Cohort analysis (monthly cohorts)
    customer_first = delivered.groupby('customer_unique_id')['order_purchase_timestamp'].min().reset_index()
    customer_first.columns = ['customer_unique_id', 'first_purchase']
    customer_first['cohort'] = customer_first['first_purchase'].dt.to_period('M').astype(str)

    delivered_with_cohort = delivered.merge(customer_first[['customer_unique_id', 'cohort']], on='customer_unique_id')

    cohort_sizes = customer_first.groupby('cohort').size().reset_index(name='cohort_size')

    cohort_retention = delivered_with_cohort.groupby(['cohort', 'purchase_year_month']).agg(
        active_customers=('customer_unique_id', 'nunique'),
    ).reset_index()

    cohort_retention = cohort_retention.merge(cohort_sizes, on='cohort')
    cohort_retention['retention_rate'] = cohort_retention['active_customers'] / cohort_retention['cohort_size']

    # Pivot for heatmap
    cohort_pivot = cohort_retention.pivot(index='cohort', columns='purchase_year_month', values='retention_rate')

    return {
        'monthly': monthly.to_dict('records'),
        'quarterly': quarterly.to_dict('records'),
        'cohort_retention': cohort_pivot.fillna(0).round(3).to_dict(),
        'cohort_sizes': cohort_sizes.to_dict('records'),
    }


def compute_kpis(master: pd.DataFrame, clv_result: dict, delivery_result: dict,
                 review_result: dict, payment_result: dict) -> dict:
    """Compute overall KPIs for dashboard."""
    print("Computing KPIs...")

    delivered = master[master['order_status'] == 'delivered'].copy()

    kpis = {
        'total_revenue': float(delivered['total_payment'].sum()),
        'total_orders': int(len(delivered)),
        'total_customers': int(delivered['customer_unique_id'].nunique()),
        'avg_order_value': float(delivered['total_payment'].mean()),
        'avg_review_score': float(delivered['review_score'].mean()),
        'delay_rate': float(delivery_result['summary']['delay_rate']),
        'avg_delivery_delay_days': float(delivery_result['summary']['avg_delay_days']),
        'repeat_customer_rate': float(clv_result['summary']['repeat_rate']),
        'avg_clv': float(clv_result['summary']['avg_clv']),
        'freight_to_product_ratio': float(delivery_result['freight_stats']['avg_freight_to_product_ratio']),
        'orders_by_status': master['order_status'].value_counts().to_dict(),
        'date_range': {
            'start': master['order_purchase_timestamp'].min().strftime('%Y-%m-%d'),
            'end': master['order_purchase_timestamp'].max().strftime('%Y-%m-%d'),
        },
        'top_category': delivered['primary_category'].mode()[0] if not delivered['primary_category'].isna().all() else 'N/A',
        'top_state': master.groupby('customer_state')['total_payment'].sum().idxmax(),
    }

    return kpis


def export_json(data: dict, filename: str):
    """Export data to JSON file with custom encoder for numpy types."""
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, pd.Timestamp):
                return obj.strftime('%Y-%m-%d')
            if isinstance(obj, pd.Period):
                return str(obj)
            if pd.isna(obj):
                return None
            return super().default(obj)

    path = AGGREGATED_DIR / filename
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, cls=NumpyEncoder, indent=2)
    print(f"  Exported {filename}")


def main():
    print("=" * 60)
    print("OLIST E-COMMERCE DEEP ANALYTICS PIPELINE")
    print("=" * 60)

    # Load and clean data
    data = load_raw_data()
    data = clean_data(data)

    # Build master table
    master = build_master_table(data)
    print(f"Master table: {len(master)} orders")

    # Save master table
    master.to_parquet(PROCESSED_DIR / "master_analytics.parquet", index=False)

    # Compute all analytics
    clv_result = compute_clv_rfm(master, data)
    delivery_result = compute_delivery_performance(master)
    review_result = compute_review_analysis(master)
    payment_result = compute_payment_analytics(master)
    geographic_result = compute_geographic_analysis(master, data)
    category_result = compute_category_revenue(master)
    timeseries_result = compute_time_series(master)
    kpis = compute_kpis(master, clv_result, delivery_result, review_result, payment_result)

    # Export all JSON files
    print("\nExporting JSON files for dashboard...")
    export_json(kpis, 'kpis.json')
    export_json(clv_result['summary'], 'clv_summary.json')
    export_json(clv_result['customer_metrics'].to_dict('records'), 'rfm_segments.json')
    export_json(delivery_result, 'delivery_performance.json')
    export_json(review_result, 'review_analysis.json')
    export_json(payment_result, 'payment_analysis.json')
    export_json(geographic_result, 'geographic_data.json')
    export_json(category_result, 'category_revenue.json')
    export_json(timeseries_result, 'time_series_data.json')

    # Executive insights
    insights = {
        'key_findings': [
            f"Total revenue: ${kpis['total_revenue']:,.2f} across {kpis['total_orders']:,} orders",
            f"Average order value: ${kpis['avg_order_value']:.2f}",
            f"Customer repeat rate: {kpis['repeat_customer_rate']*100:.1f}%",
            f"Average review score: {kpis['avg_review_score']:.2f}/5.0",
            f"Delivery delay rate: {kpis['delay_rate']*100:.1f}% (avg {kpis['avg_delivery_delay_days']:.1f} days late)",
            f"Freight-to-product ratio: {kpis['freight_to_product_ratio']*100:.1f}%",
            f"Top category: {kpis['top_category']}",
            f"Top state: {kpis['top_state']}",
        ],
        'recommendations': [
            "Focus on reducing delivery delays - they strongly correlate with lower review scores",
            "Credit card installments drive higher AOV - promote installment options",
            "SP state dominates revenue - consider targeted marketing in other high-potential states",
            "Categories with high freight ratios need logistics optimization",
            "RFM 'At Risk' and 'Lost' segments need win-back campaigns",
        ],
    }
    export_json(insights, 'executive_insights.json')

    print("\n" + "=" * 60)
    print("ANALYTICS COMPLETE")
    print("=" * 60)
    print(f"Output directory: {AGGREGATED_DIR}")
    print(f"Files created: {len(list(AGGREGATED_DIR.glob('*.json')))} JSON files")
    print("\nKey KPIs:")
    for k, v in kpis.items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        elif isinstance(v, int):
            print(f"  {k}: {v:,}")
        else:
            print(f"  {k}: {v}")


if __name__ == '__main__':
    main()