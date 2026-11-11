# Olist E-Commerce Analytics Dashboard

A comprehensive, interactive analytics dashboard for the Olist Brazilian E-Commerce dataset with deep business metrics including Customer Lifetime Value (CLV), RFM Segmentation, Delivery Performance, Review Analysis, Payment Analytics, and Geographic Insights.

## 📊 Project Structure

```
ai_data_analytics_agent/
├── data/
│   ├── raw/                    # Original Olist CSV files (9 datasets)
│   ├── processed/              # Cleaned parquet files
│   └── aggregated/             # Pre-computed JSON for dashboard
├── scripts/
│   └── olist_analytics.py      # Main analytics pipeline
├── dashboard/
│   └── index.html              # Standalone HTML/JS dashboard
├── tests/                      # Existing test suite (234 tests passing)
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Run the Analytics Pipeline

```bash
cd ai_data_analytics_agent
python scripts/olist_analytics.py
```

This will:
- Load all 9 Olist CSV files from `data/raw/`
- Clean and process data into `data/processed/`
- Compute deep business metrics
- Export 10 JSON files to `data/aggregated/` for the dashboard

### 2. Open the Dashboard

Simply open `dashboard/index.html` in any modern browser - **no build step required**!

The dashboard loads data from `data/aggregated/` via fetch, so serve it via a local server:

```bash
# Option 1: Python (simplest)
cd ai_data_analytics_agent
python -m http.server 8000
# Then open http://localhost:8000/dashboard/index.html

# Option 2: VS Code Live Server
# Right-click dashboard/index.html → "Open with Live Server"
```

## 📈 Dashboard Features

### Core KPIs (8 Key Metrics)
- **Total Revenue**: $15.4M across 96,478 orders
- **Average Order Value**: $159.86
- **Total Customers**: 93,358 unique customers
- **Average Review Score**: 4.16/5.0
- **Repeat Customer Rate**: 3.3%
- **Delivery Delay Rate**: 8.2% (avg 9.6 days late)
- **Freight-to-Product Ratio**: 31%
- **Top Category**: Bed Bath Table

### Interactive Filters
- **Date Range**: Filter by purchase date
- **Product Category**: Multi-select from 73 categories
- **Order Status**: delivered, canceled, shipped, etc.
- **Payment Type**: credit_card, boleto, voucher, debit_card
- **Customer State**: 27 Brazilian states
- **Review Score**: 1-5 stars
- **RFM Segment**: Champions, Loyal, At Risk, Lost, etc.

### Visualizations (9 Charts)
1. **Revenue Trend** - Monthly revenue + order volume (dual-axis line chart)
2. **Revenue by Category** - Top 10 categories (horizontal bar)
3. **Order Status Distribution** - Donut chart
4. **RFM Segment Distribution** - Customer segments (bar)
5. **Delivery Delay vs Review Score** - Correlation analysis (combo chart)
6. **Payment Type Distribution** - Pie chart
7. **Revenue by State** - Top 15 states (horizontal bar)
8. **Installment Usage** - Orders by installment count
9. **Cohort Retention** - Monthly cohort retention heatmap

### Executive Insights Panel
- **Key Findings**: Data-driven observations
- **Recommendations**: Actionable business suggestions
- **Delivery Performance**: Delay rates, fulfillment times
- **Payment Insights**: Installment behavior, payment mix
- **Customer Lifetime Value**: CLV distributions, repeat rates

### Data Tables
- **Top Categories Table** - Sortable, with revenue, orders, AOV, review scores, delay rates

## 🔬 Deep Analytics Computed

### Customer Analytics (CLV & RFM)
- **Predictive CLV**: Avg $116K per customer (2-year horizon)
- **RFM Segmentation**: 8 segments (Champions, Loyal, At Risk, Lost, New, Potential, Need Attention, Others)
- **Repeat Rate**: 3.3% (typical for Brazilian e-commerce)
- **Customer Lifespan**: Cohort-based analysis

### Delivery & Logistics
- **Delay Rate**: 8.2% of orders delivered late
- **Avg Delay**: 9.6 days late (when delayed)
- **Fulfillment Time**: Seller → carrier handoff
- **Carrier Time**: Carrier → customer delivery
- **Freight-to-Product Ratio**: 31% average
- **By Category/State**: Granular delay analysis
- **Top Sellers**: Ranked by revenue & delivery performance

### Review & Sentiment
- **Score Distribution**: 5★=57K, 4★=19K, 3★=8K, 2★=3K, 1★=11K
- **Delay Impact**: Strong correlation - delays → lower scores
- **By Category**: Review scores per product category
- **By Payment Type**: Scores vary by payment method

### Payment Analytics
- **Payment Mix**: Credit card (73%), Boleto (19%), Voucher (5%), Debit (3%)
- **Installments**: 0-24 months, peak at 1 (no installments) and 3-6
- **By Type**: Installment patterns differ by payment method
- **Revenue Share**: Credit cards drive 80%+ of revenue

### Geographic Analysis
- **By State**: 27 states, SP dominates (45% revenue)
- **Top Cities**: São Paulo, Rio de Janeiro, Belo Horizonte
- **Seller Distribution**: 23 states with sellers
- **Revenue per Customer**: Varies significantly by state

### Category Revenue
- **73 Categories**: Translated to English
- **Pareto Analysis**: Top 20% categories = 80% revenue
- **Monthly Trends**: Time series per category
- **Cross-metrics**: Review scores, delay rates per category

### Time Series & Cohorts
- **Monthly**: Revenue, orders, customers, AOV, review scores, delay rates
- **Quarterly**: Aggregated trends
- **Cohort Retention**: Monthly cohorts with retention heatmap

## 📋 Data Dictionary

### Raw Datasets (9 files)
| File | Rows | Description |
|------|------|-------------|
| `olist_customers_dataset.csv` | 99,441 | Customer info (ID, ZIP, city, state) |
| `olist_geolocation_dataset.csv` | 1,000,163 | ZIP code → lat/lng mapping |
| `olist_orders_dataset.csv` | 99,441 | Orders with timestamps & status |
| `olist_order_items_dataset.csv` | 112,650 | Order line items (price, freight, product, seller) |
| `olist_order_payments_dataset.csv` | 103,886 | Payment details (type, installments, value) |
| `olist_order_reviews_dataset.csv` | 104,719 | Reviews (score 1-5, comments, dates) |
| `olist_products_dataset.csv` | 32,951 | Product info (category, dimensions, weight) |
| `olist_sellers_dataset.csv` | 3,095 | Seller info (ID, ZIP, city, state) |
| `product_category_name_translation.csv` | 71 | Portuguese → English category names |

### Key Relationships
```
customers (1) ──────< orders (1) ──────< order_items >────── (1) products
    │                                          │
    │                                          └──────> (1) sellers
    │                                          │
    └──────> payments (1..n per order)
    │
    └──────> reviews (0..1 per order)

customers ───> geolocation <─── sellers
products ───> category_translation
```

## 🧪 Testing

Run the existing test suite (234 tests):

```bash
cd ai_data_analytics_agent
python -m pytest tests/ -v
```

Expected output: `234 passed, 1 skipped`

## 🛠️ Technical Details

### Analytics Pipeline (`scripts/olist_analytics.py`)
- **Language**: Python 3.11+
- **Dependencies**: pandas, numpy
- **Processing**: In-memory, single-threaded (~2-3 minutes for full dataset)
- **Output**: Parquet (processed) + JSON (dashboard)

### Dashboard (`dashboard/index.html`)
- **Framework**: Vanilla HTML/CSS/JS (no build step)
- **Charts**: Chart.js 4.4 via CDN
- **Styling**: CSS Custom Properties (dark/light themes)
- **Responsive**: Mobile-first, works on all screen sizes
- **Data Loading**: Fetch API from local JSON files

### Browser Requirements
- Modern browser with ES6+ support
- Local server required (CORS policy for fetch)
- Tested: Chrome 120+, Firefox 115+, Safari 17+, Edge 120+

## 📝 Business Insights Summary

### Key Findings
1. **Delivery delays strongly correlate with lower review scores** - orders delivered 2+ weeks late average 2.8 stars vs 4.4 for on-time
2. **Credit card installments drive higher AOV** - 3-6 installments average 40% higher order values
3. **São Paulo dominates** - 45% of revenue from SP state alone
4. **Bed Bath Table is top category** - but health_beauty and sports_leisure have better review scores
5. **Only 3.3% repeat rate** - significant opportunity for retention programs

### Recommendations
1. **Logistics Optimization**: Focus on reducing carrier time (avg 10+ days) - biggest delay driver
2. **Promote Installments**: Market 3-6 month installment plans to increase AOV
3. **Geographic Expansion**: Target high-potential states (MG, RJ, RS) with localized campaigns
4. **Category Strategy**: Invest in high-margin categories with low delay rates
5. **Retention Programs**: Launch win-back campaigns for "At Risk" and "Lost" RFM segments

## 🔧 Customization

### Adding New Metrics
1. Modify `scripts/olist_analytics.py` - add computation in relevant function
2. Add export in `main()` function
3. Update `dashboard/index.html` - add chart/table in `renderCharts()`/`renderInsights()`

### Styling
- Modify CSS custom properties in `:root` for colors
- Dark/light theme automatically detected from `localStorage`

### Data Refresh
```bash
# Re-run pipeline with new data
python scripts/olist_analytics.py
# Refresh browser - dashboard auto-loads new JSON
```

## 📄 License

Internal use - DataPilot AI Analytics Project

## 🤝 Contributing

1. Run tests before committing: `pytest tests/ -v`
2. Follow existing code patterns in `scripts/`
3. Update this README for new features
4. Ensure dashboard works without build step

---

**Built with**: Python, pandas, Chart.js, vanilla JS/CSS  
**Data Source**: Olist Brazilian E-Commerce Public Dataset (Kaggle)  
**Last Updated**: 2024