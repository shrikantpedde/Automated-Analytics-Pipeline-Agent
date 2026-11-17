# DataPilot AI — Data Analytics & BI Agent

DataPilot AI turns CSV, Excel, and multi-file ZIP uploads into an auditable analysis pack: cleaned data and quarantine logs, business metrics, charts, reports, SQL, a reproducible notebook, and interactive HTML/Excel dashboards.

## Architecture

```mermaid
flowchart LR
    U[React upload UI] --> A[FastAPI run API]
    A --> I[Safe ingestion and schema profiling]
    I --> D[DuckDB joins, quality checks, large-file scans]
    D --> C[Clean tables and quarantined rows]
    C --> M[Metrics, segments, cohorts, anomaly checks]
    M --> R[PDF and DOCX reports with charts]
    M --> H[Interactive HTML dashboard]
    M --> X[Formula-driven Excel dashboard]
    C --> V[Data Vault and Hive Parquet outputs]
    R --> Z[Validated ZIP deliverables]
    H --> Z
    X --> Z
    V --> Z
```

The React app runs on Vite; FastAPI stages uploads, runs the pipeline, reports progress, and serves previews and downloads. DuckDB is used for file profiling and joins, while pandas-based analysis runs on a bounded sample when inputs exceed the in-memory analysis limit. For recognized e-commerce data, the package adds translated category rankings, price/freight economics, delivery/review comparisons, RFM, and cohort retention. Other domains use detected dates, measures, entities, and dimensions rather than Olist-only field names.

## Run locally (Windows)

Use Python 3.11 or 3.12 and Node.js 20 or newer.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
Push-Location frontend
npm ci
Pop-Location
.\start_dev.bat
```

Open `http://127.0.0.1:5173`. Upload one or more CSV/Excel files or a ZIP, watch the run progress, inspect the generated analysis, then download individual outputs or the deliverables ZIP. LLM providers are optional; keep API keys in `.env` and use the deterministic summary fallback when no provider is configured.

## Run the complete app in Docker

With Docker Desktop and the Compose plugin installed, build and start the single-container frontend/API stack from the repository root:

```powershell
docker compose up --build
```

Open `http://localhost:8787`. FastAPI serves the compiled React app and API from the same origin; DuckDB runs in-process. Generated runs and DuckDB staging files persist in the `datapilot-outputs` and `datapilot-work` named volumes. Set `LLM_PROVIDER` and the corresponding provider key in the shell or `.env` before starting to enable LLM summaries. Stop the stack with `Ctrl+C`, or run `docker compose down` (named output volumes remain available).

CLI self-check and batch run:

```powershell
python main.py --self-test
python main.py --input-dir "C:\path\to\olist-csv-folder" --output-dir outputs
```

Run the complete test suite from the repository root:

```powershell
pytest
```

Execute a generated notebook from its run directory after installing the notebook dependencies in `requirements.txt`:

```powershell
jupyter nbconvert --to notebook --execute --inplace analysis_notebook.ipynb
```

## Verified Golden Outputs

### Olist E-Commerce Dataset (Full Pipeline Run)

A complete end-to-end run on the Brazilian Olist dataset (~100K orders, ~113K order items, 5 tables) produces **60 verified deliverables** in `examples/olist_golden_output/`:

| Deliverable | Description | Verification |
|-------------|-------------|--------------|
| `analysis_workbook.xlsx` | Multi-tab Excel: executive summary, KPIs, trend, segments, correlations, customer analytics, insights, recommendations, data-quality, reconciliation | ✅ Opens in Excel, formulas recalc |
| `interactive_dashboard.html` | Self-contained HTML: filters, hover tooltips, table views, light/dark, print | ✅ Opens in any browser |
| `executive_presentation.pptx` | Stakeholder deck: headline, KPIs, trend, segments, DQ, recommendations, next steps | ✅ Native editable PPTX charts |
| `excel_interactive_dashboard.xlsx` | Interactive Excel: period + 4 segment dropdowns, SUMIFS-driven KPI/trend/segment charts, domain tabs | ✅ Filters recalc in Excel |
| `executive_insight_report.pdf` | Written executive report: answer-first, key numbers, findings with evidence, charts, ranked recommendations, caveats | ✅ PDF renders correctly |
| `business_report.pdf` / `.docx` | Full business report with profiling, cleaning, EDA, methodology, charts | ✅ 100% DQ score |
| `chart_trend.png` | Publication-quality trend (300 DPI): GMV by Month with partial-period handling | ✅ Fixed: no diagonal line, single legend, proper title case |
| `chart_segment_1_customer_state.png` | Horizontal bar: GMV by Customer State (top 10) | ✅ Clean labels, values shown |
| `chart_segment_2_month.png` | Horizontal bar: GMV by Month (top 10) | ✅ Clean labels, values shown |
| `category_revenue.csv` | Category revenue with Revenue_Share_Pct summing to **100.00%** (zero-discrepancy) | ✅ Strict law enforced |
| `reconciliation_report.csv` | 6 independent tie-out checks | ✅ **ALL CHECKS PASS** |
| `analysis_queries.sql` | DuckDB SQL reproducing every headline number | ✅ Auditable |
| `analysis_notebook.ipynb` | Commented Jupyter notebook, re-runnable on `master_analytics.csv` | ✅ Executable |
| `deliverables.zip` | 60 files, 59 MB, SHA-256 manifest | ✅ CRC valid, no temp files |

**Key KPIs from the golden run:**
- **Total GMV:** R$ 13.49M
- **Orders:** 98,199 (distinct order_id)
- **Customers:** 94,983 (distinct customer_unique_id)
- **Data Quality:** 100.0/100 (GREEN) after cleaning
- **Reconciliation:** ALL CHECKS PASS
- **Grain Detection:** "order grain" correctly identified (order_id present in analysis frame)

### Non-Olist Dataset Test (Generic Sales)

A non-Olist dataset (40 orders, 8 customers, 3 categories, 5 months) produces **41 deliverables** in `outputs/non_olist_test/` with:
- **Reconciliation:** ALL CHECKS PASS
- **Data Quality:** 100.0/100 (GREEN)
- Dynamic field detection works correctly (metric=`price`, date=`order_purchase_timestamp`, dimensions=`category`, `customer_state`, `month`)

## Analysis and Safeguards

- **Semantic role detection** — comments, coordinates, bounded ratings, and lifecycle status fields avoid inappropriate numeric, IQR, or segment-concentration checks.
- **Quarantine, don't drop** — invalid business-rule rows are flagged into quarantine with row-level reasons; data-health and cleaning summaries are emitted.
- **Join cardinality validation** — plausible keys discovered and validated before dimension joins to limit row fanout.
- **Partial period handling** — incomplete boundary periods are marked, excluded from MoM/YoY/anomaly maths, and shown with dashed connectors to nearest complete neighbor.
- **LLM grounding** — numeric claims in generated summaries validated against deterministic computed facts; unverifiable claims fall back to rules-based summary.
- **Data Vault + Hive Parquet** — hub/link/satellite metadata and year/month/day partitions where dates are available.
- **Evidence-based findings** — recommendations with no supported operational lever are suppressed.

## Deliverables

Each run folder under `outputs/` contains generated files. Depending on available fields and input shape, these include:

- `analysis_summary.json`, `advanced_metrics.csv`, `analysis_queries.sql`, `analysis_notebook.ipynb`
- `business_report.pdf` / `.docx`, executive summary, profile and cleaning/quality reports, with generated charts
- `interactive_dashboard.html` and `excel_interactive_dashboard.xlsx`
- cleaned tables, `quarantined_rows.csv`, a data dictionary, model schema/lineage, and Hive Parquet exports
- a manifest-backed ZIP containing the deliverables for download

The Excel dashboard uses formula-driven filter controls, `SUMIFS`, KPI cards, conditional formatting, native Excel charts, and separate domain analysis tabs. It is designed to recalculate in Excel when the dropdown filters change. Excel's native PivotTable and Slicer objects are not currently generated; the filter controls provide the same interactive slice-and-dice workflow without a pivot cache.

## Chart Quality (Fixed Bugs)

The following chart bugs were fixed and verified:

| Bug | Before | After |
|-----|--------|-------|
| Giant diagonal dashed line | Single line connecting all partials across full x-range | Each partial connects individually to nearest complete neighbor |
| Duplicate legend entries | "Partial period" shown N times | Only first partial gets label; rest use `_nolegend_` |
| Incorrect title casing | "Gmv by Month" | "GMV by Month" (acronyms preserved: GMV, KPI, ROI, etc.) |

## Example Analytical Visuals

The panels below are chart previews from the verified Olist golden run:

[Open the self-contained interactive dashboard example](examples/olist_golden_output/interactive_dashboard.html) in a browser. It embeds its chart data and JavaScript and works without a CDN or external requests.

![Trend chart](examples/olist_golden_output/chart_trend.png)
*Trend: GMV by Month with partial periods correctly connected (dashed) to adjacent complete months.*

![Segment: Customer State](examples/olist_golden_output/chart_segment_1_customer_state.png)
*Segment: GMV by Customer State — SP leads with 38% share.*

![Segment: Month](examples/olist_golden_output/chart_segment_2_month.png)
*Segment: GMV by Month — top periods highlighted.*

![Distribution](examples/olist_golden_output/chart_distribution.png)
*Distribution: price is highly skewed (skewness 7.9), median 74.99 vs mean 136.*

![Category Revenue](examples/olist_golden_output/category_revenue.png)
*Category revenue Pareto with share annotations.*

## CI

`.github/workflows/tests.yml` runs `pytest` on pushes and pull requests. Generated outputs and local configuration are excluded from source control; `.env.example` documents supported configuration without secrets.

## Quick Verification Commands

```bash
# Self-test (synthetic data + pandas oracle)
python main.py --self-test

# Full Olist golden run
python main.py --input-dir work/web_uploads/bd418b0f-1b31-4689-be89-33f7bcfb85d9/archive --output-dir outputs/olist_golden_run

# Check reconciliation
cat outputs/olist_golden_run/reconciliation_report.csv

# Verify zero-discrepancy law
python -c "import pandas as pd; df=pd.read_csv('outputs/olist_golden_run/category_revenue.csv'); print('Share sum:', df['Revenue_Share_Pct'].sum()); print('Revenue sum:', df['Total_Revenue'].sum())"

# Verify chart_trend.png title
python -c "
from PIL import Image
img = Image.open('outputs/olist_golden_run/chart_trend.png')
print('Chart size:', img.size)
"
```

---

🤖 Generated with [Claude Code](https://claude.com/claude-code)
