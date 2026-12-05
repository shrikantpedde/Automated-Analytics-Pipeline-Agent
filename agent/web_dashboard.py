"""Interactive Web Dashboard Generator - Standalone HTML with Plotly.js.

Generates a single-file HTML dashboard that opens in any browser with:
- Client-side filtering (no server required)
- KPI cards, multi-tab layout
- Revenue drivers, margin analysis, customer cohorts, forecasting
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .date_parsing import parse_dates

SLATE_BLUE = "#1E3A8A"
DEEP_TEAL = "#0D5C75"
CHARCOAL = "#1F2937"
MUTED_SLATE = "#4A5568"
CORAL_ACCENT = "#E53E3E"
MINT_ACCENT = "#10B981"
AMBER_ACCENT = "#D97706"
LIGHT_BG = "#F8FAFC"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#CBD5E1"


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if not np.isnan(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if pd.isna(obj):
        return None
    return obj


def _prepare_dashboard_data(
    df: pd.DataFrame,
    kpis: dict[str, Any],
    cohort_data: dict[str, Any] | None = None,
    forecast_data: dict[str, Any] | None = None,
    audit_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    date_col = None
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or "date" in col.lower():
            date_col = col
            break

    if date_col:
        df = df.copy()
        df[date_col] = parse_dates(df[date_col])
        df["_year_month"] = df[date_col].dt.to_period("M").astype(str)
        df["_year"] = df[date_col].dt.year
        df["_quarter"] = df[date_col].dt.to_period("Q").astype(str)
    else:
        df = df.copy()
        df["_year_month"] = "All"
        df["_year"] = 2024
        df["_quarter"] = "2024-Q1"

    metric_col = None
    for col in ["revenue", "sales", "amount", "price", "gmv", "total", "Total_Revenue"]:
        if col in df.columns:
            metric_col = col
            break
    if not metric_col:
        num_cols = df.select_dtypes(include=[np.number]).columns
        metric_col = num_cols[0] if len(num_cols) > 0 else df.columns[0]

    from src.analytics_guardrails import classify_column_role, is_internal_column

    dim_cols = []
    for c in df.columns:
        if c in [metric_col, date_col, "_year_month", "_year", "_quarter"] or is_internal_column(str(c)):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            continue
        series = df[c]
        nu = int(series.dropna().nunique())
        if nu < 2 or nu > 50:
            continue
        role = classify_column_role(str(c), series.dropna().head(50).tolist(), str(series.dtype))
        if role in {"free_text", "identifier", "internal_metadata", "datetime", "pii", "sensitive"}:
            continue
        dim_cols.append(c)

    dim_options = {}
    for col in dim_cols[:10]:
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) <= 50:
            dim_options[col] = sorted([str(v) for v in unique_vals])

    monthly_data = []
    if date_col and metric_col:
        monthly = df.groupby("_year_month")[metric_col].sum().reset_index()
        monthly = monthly.sort_values("_year_month")
        monthly_data = [
            {"month": str(row["_year_month"]), "value": float(row[metric_col])}
            for _, row in monthly.iterrows()
        ]

    top_categories = []
    bottom_categories = []
    if dim_cols and metric_col:
        cat_data = df.groupby(dim_cols[0])[metric_col].sum().reset_index()
        cat_data = cat_data.sort_values(metric_col, ascending=False)
        top_categories = [
            {"category": str(row[dim_cols[0]]), "value": float(row[metric_col])}
            for _, row in cat_data.head(10).iterrows()
        ]
        bottom_categories = [
            {"category": str(row[dim_cols[0]]), "value": float(row[metric_col])}
            for _, row in cat_data.tail(5).iterrows()
        ]

    segment_data = {}
    for col in dim_cols[:5]:
        if col in df.columns:
            seg = df.groupby(col)[metric_col].sum().reset_index()
            seg = seg.sort_values(metric_col, ascending=False)
            segment_data[col] = [
                {"segment": str(row[col]), "value": float(row[metric_col])}
                for _, row in seg.iterrows()
            ]

    cohort_matrix = []
    if cohort_data and "retention_matrix" in cohort_data:
        mat = cohort_data["retention_matrix"]
        if isinstance(mat, pd.DataFrame):
            cohort_matrix = mat.reset_index().to_dict("records")
        elif isinstance(mat, list):
            cohort_matrix = mat

    forecast_series = []
    if forecast_data and "forecast" in forecast_data:
        fc = forecast_data["forecast"]
        if isinstance(fc, pd.DataFrame):
            forecast_series = fc.to_dict("records")
        elif isinstance(fc, list):
            forecast_series = fc

    return {
        "meta": {
            "generated_at": datetime.now().isoformat(),
            "rows": int(len(df)),
            "metric_column": str(metric_col),
            "date_column": str(date_col) if date_col else None,
            "dimension_columns": [str(c) for c in dim_cols],
            "dimension_options": dim_options,
        },
        "kpis": _to_jsonable(kpis),
        "monthly_trend": monthly_data,
        "top_categories": top_categories,
        "bottom_categories": bottom_categories,
        "segment_breakdown": segment_data,
        "cohort_matrix": cohort_matrix,
        "forecast_series": forecast_series,
        "audit": _to_jsonable(audit_data or {}),
    }


def _build_html_template(dashboard_data: dict[str, Any]) -> str:
    data_json = (
        json.dumps(dashboard_data, default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DataPilot AI - Executive Analytics Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #F8FAFC;
            --card-bg: #FFFFFF;
            --text-primary: #1E293B;
            --text-muted: #64748B;
            --accent-blue: __SLATE_BLUE__;
            --accent-teal: __DEEP_TEAL__;
            --accent-coral: __CORAL_ACCENT__;
            --accent-mint: __MINT_ACCENT__;
            --accent-amber: __AMBER_ACCENT__;
            --border: #E2E8F0;
            --shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
            --shadow-hover: 0 4px 16px rgba(15, 23, 42, 0.12);
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Inter', sans-serif; background: var(--bg-primary); color: var(--text-primary); min-height: 100vh; }
        header { background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%); color: #FFFFFF; padding: 24px 32px; box-shadow: var(--shadow); position: sticky; top: 0; z-index: 100; }
        .header-content { max-width: 1600px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }
        .brand-badge { display: inline-block; background: rgba(255, 255, 255, 0.15); padding: 4px 12px; border-radius: 4px; font-size: 11px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 8px; }
        h1 { font-size: 24px; font-weight: 800; margin-bottom: 4px; }
        .header-meta { font-size: 13px; color: #94A3B8; }
        .header-actions { display: flex; gap: 12px; align-items: center; }
        .btn { padding: 10px 20px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer; border: none; transition: all 0.2s ease; }
        .btn-primary { background: var(--accent-mint); color: #0F172A; }
        .btn-primary:hover { background: #059669; transform: translateY(-1px); }
        .btn-secondary { background: rgba(255,255,255,0.1); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.2); }
        .btn-secondary:hover { background: rgba(255,255,255,0.2); }
        .filter-bar { background: var(--card-bg); border-bottom: 1px solid var(--border); padding: 16px 32px; position: sticky; top: 72px; z-index: 99; box-shadow: var(--shadow); }
        .filter-content { max-width: 1600px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end; }
        .filter-group { display: flex; flex-direction: column; gap: 4px; min-width: 160px; }
        .filter-label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }
        .filter-select { padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; background: var(--card-bg); color: var(--text-primary); cursor: pointer; }
        main { max-width: 1600px; margin: 0 auto; padding: 24px 32px 40px; }
        .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }
        .kpi-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 20px; box-shadow: var(--shadow); }
        .kpi-label { font-size: 11px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px; }
        .kpi-value { font-size: 28px; font-weight: 800; color: var(--accent-blue); margin-bottom: 4px; line-height: 1.2; }
        .tabs { display: flex; gap: 4px; margin-bottom: 24px; border-bottom: 1px solid var(--border); }
        .tab-btn { padding: 12px 24px; background: transparent; border: none; border-bottom: 3px solid transparent; font-size: 13px; font-weight: 600; color: var(--text-muted); cursor: pointer; }
        .tab-btn.active { color: var(--accent-blue); border-bottom-color: var(--accent-blue); background: rgba(30, 58, 138, 0.05); }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }
        .chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 20px; margin-bottom: 24px; }
        .chart-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 20px; box-shadow: var(--shadow); }
        .chart-title { font-size: 14px; font-weight: 700; color: var(--text-primary); margin-bottom: 4px; }
        .chart-container { width: 100%; height: 380px; }
        .chart-full { grid-column: 1 / -1; }
        .table-container { overflow-x: auto; border-radius: 8px; border: 1px solid var(--border); }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 12px 16px; text-align: left; font-size: 13px; }
        th { background: var(--bg-primary); font-weight: 700; color: var(--text-muted); text-transform: uppercase; font-size: 11px; border-bottom: 2px solid var(--border); }
        td { color: var(--text-primary); border-bottom: 1px solid var(--border); }
        footer { background: var(--card-bg); border-top: 1px solid var(--border); padding: 20px 32px; margin-top: 40px; font-size: 12px; color: var(--text-muted); }
    </style>
</head>
<body>
    <header>
        <div class="header-content">
            <div>
                <span class="brand-badge">DataPilot AI</span>
                <h1>Executive Analytics Dashboard</h1>
                <div class="header-meta" id="headerMeta">Loading...</div>
            </div>
            <div class="header-actions">
                <button class="btn btn-secondary" onclick="downloadData()">📥 Download Data (CSV)</button>
                <button class="btn btn-primary" onclick="toggleFullscreen()">⛶ Fullscreen</button>
            </div>
        </div>
    </header>

    <div class="filter-bar">
        <div class="filter-content" id="filterContainer"></div>
    </div>

    <main>
        <div class="kpi-grid" id="kpiGrid"></div>

        <div class="tabs" id="tabBar">
            <button class="tab-btn active" data-tab="overview" onclick="switchTab('overview')">📊 Overview</button>
            <button class="tab-btn" data-tab="financial" onclick="switchTab('financial')">💰 Financial Performance</button>
            <button class="tab-btn" data-tab="cohorts" onclick="switchTab('cohorts')">👥 Customer Cohorts</button>
            <button class="tab-btn" data-tab="forecast" onclick="switchTab('forecast')">🔮 Predictive Forecast</button>
            <button class="tab-btn" data-tab="data" onclick="switchTab('data')">📋 Data Explorer</button>
            <button class="tab-btn" data-tab="audit" onclick="switchTab('audit')">🧾 Data Model / Audit</button>
        </div>

        <div class="tab-panel active" id="tab-overview">
            <div class="chart-grid">
                <div class="chart-card"><div class="chart-title">Revenue Trend</div><div class="chart-container" id="chart-trend"></div></div>
                <div class="chart-card"><div class="chart-title">Top Categories</div><div class="chart-container" id="chart-top-cats"></div></div>
            </div>
            <div class="chart-grid">
                <div class="chart-card"><div class="chart-title">Segment Breakdown</div><div class="chart-container" id="chart-segment"></div></div>
                <div class="chart-card"><div class="chart-title">Bottom Performers</div><div class="chart-container" id="chart-bottom-cats"></div></div>
            </div>
        </div>

        <div class="tab-panel" id="tab-financial">
            <div class="chart-grid">
                <div class="chart-card chart-full"><div class="chart-title">Monthly Revenue with Moving Average</div><div class="chart-container" id="chart-fin-trend"></div></div>
            </div>
            <div class="chart-grid">
                <div class="chart-card"><div class="chart-title">Quarterly Comparison</div><div class="chart-container" id="chart-quarterly"></div></div>
                <div class="chart-card"><div class="chart-title">Margin Analysis</div><div class="chart-container" id="chart-margin"></div></div>
            </div>
        </div>

        <div class="tab-panel" id="tab-cohorts">
            <div class="chart-grid">
                <div class="chart-card chart-full"><div class="chart-title">Cohort Retention Heatmap</div><div class="chart-container" id="chart-cohort"></div></div>
            </div>
        </div>

        <div class="tab-panel" id="tab-forecast">
            <div class="chart-grid">
                <div class="chart-card chart-full"><div class="chart-title">Revenue Forecast</div><div class="chart-container" id="chart-forecast"></div></div>
            </div>
        </div>

        <div class="tab-panel" id="tab-data">
            <div class="chart-card">
                <div class="chart-title">Filtered Data Preview</div>
                <div class="table-container">
                    <table id="dataTable"><thead><tr></tr></thead><tbody></tbody></table>
                </div>
            </div>
        </div>
        <div class="tab-panel" id="tab-audit">
            <div class="chart-card"><div class="chart-title">Data Model / Audit</div><ul id="auditList"></ul></div>
        </div>
    </main>

    <footer>
        <div style="max-width:1600px;margin:0 auto;display:flex;justify-content:space-between;">
            <div>Generated by DataPilot AI • <span id="genTime"></span></div>
            <div>Rows: <span id="totalRows">—</span> | Metric: <span id="metricName">—</span></div>
        </div>
    </footer>

    <script>
        const DASHBOARD_DATA = __DATA_JSON__;
        let activeFilters = {};

        function escapeHtml(value) {
            return String(value ?? '').replace(/[&<>"']/g, character => ({
                '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
            })[character]);
        }

        function csvCell(value) {
            let text = String(value ?? '');
            if (typeof value === 'string' && /^\\s*[=+@-]/.test(text)) text = "'" + text;
            return `"${text.replace(/"/g, '""')}"`;
        }

        document.addEventListener('DOMContentLoaded', function() {
            initializeDashboard();
        });

        function initializeDashboard() {
            const meta = DASHBOARD_DATA.meta;
            document.getElementById('headerMeta').textContent = `${meta.rows.toLocaleString()} rows • Metric: ${meta.metric_column}`;
            document.getElementById('genTime').textContent = new Date(meta.generated_at).toLocaleString();
            document.getElementById('totalRows').textContent = meta.rows.toLocaleString();
            document.getElementById('metricName').textContent = meta.metric_column;

            renderKPIs(DASHBOARD_DATA.kpis);
            renderAllCharts();
            renderDataTable();
            renderAudit();
        }

        function renderAudit() {
            const audit = DASHBOARD_DATA.audit || {};
            const lines = [...(audit.audit_lines || audit.audit_summary || audit.lines || [])];
            const reconciliation = audit.dataset_reconciliation || {};
            const rowCounts = reconciliation.row_counts || {};
            if (rowCounts.raw_ingested_rows !== undefined) {
                lines.push(`Reconciliation: ${Number(rowCounts.raw_ingested_rows).toLocaleString()} raw rows; ${Number(rowCounts.cross_sheet_duplicate_rows_removed || 0).toLocaleString()} cross-sheet + ${Number(rowCounts.within_sheet_duplicate_rows_removed || 0).toLocaleString()} within-sheet duplicates; ${Number(rowCounts.business_rule_quarantined_rows || 0).toLocaleString()} quarantined; ${Number(rowCounts.eligible_rows || 0).toLocaleString()} eligible.`);
            }
            const metricTotals = reconciliation.metric_totals || {};
            if (metricTotals.all_eligible_revenue !== undefined) lines.push(`All-eligible revenue: ${Number(metricTotals.all_eligible_revenue).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})} source-currency units.`);
            if (metricTotals.net_merchandise_revenue !== undefined) lines.push(`Net merchandise revenue: ${Number(metricTotals.net_merchandise_revenue).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}; shipping / fees / manual adjustments: ${Number(metricTotals.shipping_fees_manual_adjustments || 0).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}.`);
            for (const join of (audit.blocked_joins || [])) {
                const source = `${join.fact_table || join.fromTable || '(source)'}.${join.fact_column || join.fromColumn || '?'}`;
                const target = `${join.dimension_table || join.toTable || '(target)'}.${join.dimension_column || join.toColumn || '?'}`;
                lines.push(`BLOCKED JOIN — ${source} -> ${target}: ${join.block_reason || join.reason || 'Join failed validation.'}`);
            }
            for (const caveat of (audit.rfm_caveats || [])) lines.push(`RFM caveat — ${caveat}`);
            const list = document.getElementById('auditList');
            for (const line of [...new Set(lines)]) {
                const item = document.createElement('li');
                item.textContent = String(line);
                list.appendChild(item);
            }
            if (!list.children.length) {
                const item = document.createElement('li');
                item.textContent = 'No blocked joins or additional audit caveats were recorded.';
                list.appendChild(item);
            }
        }

        function renderKPIs(kpis) {
            const grid = document.getElementById('kpiGrid');
            if (!kpis) return;
            const items = [
                {k: 'total_gmv', l: 'Total Revenue', f: 'curr'},
                {k: 'orders', l: 'Total Orders', f: 'num'},
                {k: 'avg_order_value', l: 'Avg Order Value', f: 'curr'},
                {k: 'unique_customers', l: 'Unique Customers', f: 'num'},
                {k: 'cancel_rate', l: 'Cancel Rate', f: 'pct'},
                {k: 'top_category', l: 'Top Category', f: 'text'}
            ];
            // De-duplicate: keep the first occurrence of each label so the same
            // KPI (e.g. metric_total vs total_gmv aliases) never renders twice.
            const seen = new Set();
            grid.innerHTML = items.map(item => {
                let v = kpis[item.k];
                if (v === undefined || v === null) return '';
                if (seen.has(item.l)) return '';
                seen.add(item.l);
                if (item.f === 'curr') v = '$' + Number(v).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
                else if (item.f === 'num') v = Number(v).toLocaleString();
                else if (item.f === 'pct') v = (Number(v) * 100).toFixed(1) + '%';
                return `<div class="kpi-card"><div class="kpi-label">${item.l}</div><div class="kpi-value">${escapeHtml(v)}</div></div>`;
            }).join('');
        }

        function renderAllCharts() {
            renderTrendChart();
            renderTopCategoriesChart();
            renderSegmentChart();
            renderBottomCategoriesChart();
        }

        function renderTrendChart() {
            const data = DASHBOARD_DATA.monthly_trend;
            if (!data || !data.length) return;
            const trace = {
                x: data.map(d => d.month), y: data.map(d => d.value),
                type: 'scatter', mode: 'lines+markers',
                line: {color: '__DEEP_TEAL__', width: 3}, fill: 'tozeroy',
                fillcolor: 'rgba(13, 92, 117, 0.1)'
            };
            const layout = {title: 'Monthly Revenue Trend', xaxis: {title: 'Month'}, yaxis: {title: 'Revenue ($)'}, margin: {t:40,b:40,l:60,r:30}};
            Plotly.newPlot('chart-trend', [trace], layout, {responsive: true, displayModeBar: false});
        }

        function renderTopCategoriesChart() {
            const data = DASHBOARD_DATA.top_categories;
            if (!data || !data.length) return;
            // A bar chart over a single category (e.g. the whole table when only
            // one table exists) carries no information; swap to the product
            // breakdown instead so the card still shows something useful.
            if (data.length < 2 && DASHBOARD_DATA.top_products && DASHBOARD_DATA.top_products.length >= 2) {
                const products = DASHBOARD_DATA.top_products;
                const trace = {
                    y: products.map(d => d.product).reverse(), x: products.map(d => d.value).reverse(),
                    type: 'bar', orientation: 'h', marker: {color: '__SLATE_BLUE__'}
                };
                const layout = {title: 'Top Products by Revenue', xaxis: {title: 'Revenue ($)'}, margin: {t:40,b:40,l:140,r:30}};
                Plotly.newPlot('chart-top-cats', [trace], layout, {responsive: true, displayModeBar: false});
                return;
            }
            const trace = {
                y: data.map(d => d.category).reverse(), x: data.map(d => d.value).reverse(),
                type: 'bar', orientation: 'h', marker: {color: '__SLATE_BLUE__'}
            };
            const layout = {title: 'Top Categories by Revenue', xaxis: {title: 'Revenue ($)'}, margin: {t:40,b:40,l:140,r:30}};
            Plotly.newPlot('chart-top-cats', [trace], layout, {responsive: true, displayModeBar: false});
        }

        function renderSegmentChart() {
            const segs = DASHBOARD_DATA.segment_breakdown;
            const k = Object.keys(segs)[0];
            if (!k) return;
            const data = segs[k].slice(0, 6);
            const trace = {
                labels: data.map(d => d.segment), values: data.map(d => d.value),
                type: 'pie', hole: 0.4
            };
            const layout = {title: `Revenue by ${k}`, margin: {t:40,b:40,l:30,r:30}};
            Plotly.newPlot('chart-segment', [trace], layout, {responsive: true, displayModeBar: false});
        }

        function renderBottomCategoriesChart() {
            const data = DASHBOARD_DATA.bottom_categories;
            if (!data || !data.length) return;
            const trace = {
                y: data.map(d => d.category), x: data.map(d => d.value),
                type: 'bar', orientation: 'h', marker: {color: '__CORAL_ACCENT__'}
            };
            const layout = {title: 'Bottom Categories', xaxis: {title: 'Revenue ($)'}, margin: {t:40,b:40,l:140,r:30}};
            Plotly.newPlot('chart-bottom-cats', [trace], layout, {responsive: true, displayModeBar: false});
        }

        function renderDataTable() {
            const data = DASHBOARD_DATA.top_categories.concat(DASHBOARD_DATA.bottom_categories);
            if (!data.length) return;
            const table = document.getElementById('dataTable');
            const cols = Object.keys(data[0]);
            table.querySelector('thead tr').innerHTML = cols.map(c => `<th>${escapeHtml(c)}</th>`).join('');
            table.querySelector('tbody').innerHTML = data.map(row =>
                '<tr>' + cols.map(c => `<td>${escapeHtml(row[c])}</td>`).join('') + '</tr>'
            ).join('');
        }

        function switchTab(tabId) {
            document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('tab-' + tabId).classList.add('active');
            document.querySelector(`[data-tab="${tabId}"]`).classList.add('active');
        }

        function downloadData() {
            let csv = 'Category,Revenue\\n';
            DASHBOARD_DATA.top_categories.forEach(d => csv += `${csvCell(d.category)},${csvCell(d.value)}\\n`);
            const blob = new Blob([csv], {type: 'text/csv'});
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = 'dashboard_data.csv';
            a.click();
        }

        function toggleFullscreen() {
            if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
            else document.exitFullscreen();
        }
    </script>
</body>
</html>"""

    html = html_template.replace("__DATA_JSON__", data_json)
    html = html.replace("__SLATE_BLUE__", SLATE_BLUE)
    html = html.replace("__DEEP_TEAL__", DEEP_TEAL)
    html = html.replace("__CHARCOAL__", CHARCOAL)
    html = html.replace("__MUTED_SLATE__", MUTED_SLATE)
    html = html.replace("__CORAL_ACCENT__", CORAL_ACCENT)
    html = html.replace("__MINT_ACCENT__", MINT_ACCENT)
    html = html.replace("__AMBER_ACCENT__", AMBER_ACCENT)

    return html


def generate_dashboard_html(
    output_path: Path | str,
    df: pd.DataFrame,
    kpis: dict[str, Any],
    cohort_data: dict[str, Any] | None = None,
    forecast_data: dict[str, Any] | None = None,
    audit_data: dict[str, Any] | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dashboard_data = _prepare_dashboard_data(df, kpis, cohort_data, forecast_data, audit_data)
    html = _build_html_template(dashboard_data)

    output_path.write_text(html, encoding="utf-8")
    return output_path
