---
title: DataPilot AI
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Automated Analytics Pipeline Agent

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/Engine-DuckDB%20%2B%20Parquet-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Test Suite](https://img.shields.io/badge/Pytest-650%20Tests%20Verified-2EA44F?logo=pytest&logoColor=white)](#verification--test-suite)

**An autonomous, schema-agnostic data engineering, reconciliation, and executive analytics engine.**  
Upload any raw single-file dataset, multi-sheet workbook, or multi-table relational directory—across **Retail, Finance/GL, SaaS, Healthcare, HR, Supply Chain, Telecom Churn, or Messy Surveys**—and automatically generate a fully reconciled, PII-governed **Lead Data Analyst deliverable suite** alongside a guardrailed **Text-to-SQL Q&A interface**.

---

## Why This Is Not Another "Chat With Your CSV" Wrapper

Most AI data tools dump raw rows into an LLM prompt, hallucinate aggregations, double-count dirty joins, and break past 50,000 rows. **Automated Analytics Pipeline Agent** separates **deterministic computation** from **natural-language interaction**:

| Dimension | Typical AI CSV Chatbots | Automated Analytics Pipeline Agent |
| :--- | :--- | :--- |
| **Core Computation** | LLM guesses math from small row samples | **100% deterministic DuckDB + Python engine** (`0` LLM calls in batch) over full multi-million-row datasets |
| **Multi-Sheet & Multi-Table** | Blindly concatenates or crashes on multiple files | Classifies **temporal partitions** (union with lineage) vs. **relational star/snowflake schemas** (`1:1` / `N:1` joins) and **hard-blocks `M:N` fanout** |
| **Accounting & Data Hygiene** | Ignores duplicates, cancellations, subtotals, and returns | Cross-sheet & within-sheet deduplication, quarantine logs, FIFO/latest-prior-sale return netting, and **penny-exact reconciliation bridges** |
| **Statistical Rigor** | Reports misleading trends on incomplete trailing months | Auto-detects **partial-period cutoffs**, runs like-for-like YoY/MoM, and reports **effect sizes** ($\epsilon^2$, Cohen's $d$) alongside $p$-values |
| **Privacy & Security** | Leaks emails, phone numbers, and IDs into charts/prompts | **Fail-closed PII detection & masking** across sidecars, logs, charts, and reports; AST-validated read-only SQL sandbox |
| **Deliverables** | A single chat box | **25+ boardroom-ready artifacts**: PDF reports, 14-slide PPTX deck, formula-driven Excel dashboard, Power BI DAX/M kit, SQL, and Jupyter Notebook |

---

## Universal Dataset Coverage (Schema-Agnostic by Design)

The semantic profiler infers column roles (`measure`, `dimension`, `event_time`, `entity_id`, `transaction_id`, `status`, `pii`, `geographic`) dynamically—with **zero hardcoded column names** and **zero domain leakage**:

- **Multi-Sheet & Multi-Million-Row Retail / E-Commerce:** Unions overlapping temporal sheets with `source_sheet` lineage, segregates non-merchandise charges (shipping, manual adjustments), matches customer+SKU returns, and computes RFM, cohort retention, whale concentration, and market basket rules.
- **Multi-Table Relational & Star-Schema Warehouses:** Discovers single and composite keys across separate CSV/Parquet/Excel tables, audits orphan foreign-key rates, validates `1:1` and `N:1` joins, and blocks `M:N` Cartesian fanout before metrics are computed.
- **Finance & General Ledger (GL):** Preserves signed debits/credits and accounting negatives without corrupting ledger totals through retail cancellation rules.
- **SaaS & Subscription Billing:** Computes MRR/ARR movements, expansion/contraction bridges, and cohort retention without imposing physical SKU assumptions.
- **Customer Churn, HR Attrition & Healthcare:** Evaluates target rates, cohort/segment drivers, hypothesis tests, and feature importance with strict non-monetary guards (never attaching currency symbols to counts, rates, or vitals).
- **Supply Chain, Operations & Dirty Surveys:** Normalizes mixed date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY`, ISO-8601) without `NaT` collapse, strips Excel subtotal/footnote rows to prevent double-counting, and masks free-text/contact PII.

---

## End-to-End Architecture

```text
+---------------------------------------------------------------------------------------------------+
| 1. UNIVERSAL INGESTION & ENCODING ENGINE                                                          |
|    CSV (UTF-8/16, CP1252, Latin-1, GBK, Shift-JIS, auto-delimiter) | XLSX/XLS | Parquet | JSON    |
+---------------------------------------------------------------------------------------------------+
                                                 |
                                                 v
+---------------------------------------------------------------------------------------------------+
| 2. SEMANTIC PROFILER & MULTI-TABLE RELATIONSHIP ENGINE                                            |
|    Role Inference | Temporal Partition Union vs. 1:1 / N:1 Relational Join | M:N Fanout Blocker   |
+---------------------------------------------------------------------------------------------------+
                                                 |
                                                 v
+---------------------------------------------------------------------------------------------------+
| 3. ACCOUNTING HYGIENE, RECONCILIATION & PII GOVERNANCE                                            |
|    Exact Dedup | Mixed-Date Parser | Business-Rule Quarantine | Return Netting | Fail-Closed PII  |
+---------------------------------------------------------------------------------------------------+
                                                 |
                                                 v
+---------------------------------------------------------------------------------------------------+
| 4. DETERMINISTIC DUCKDB ANALYTICS & STATISTICAL ENGINE (ZERO HALLUCINATION)                       |
|    Canonical KPIs | Partial-Period Like-for-Like YoY/MoM | Kruskal-Wallis / t-test + Effect Size  |
|    MAD/IQR Outliers | RFM & Cohort Retention | Pareto Concentration | Market Basket Affinity    |
+---------------------------------------------------------------------------------------------------+
                         |                                                 |
                         v                                                 v
+-------------------------------------------------+   +---------------------------------------------+
| 5A. 25+ EXECUTIVE & BI DELIVERABLES             |   | 5B. GUARDRAILED ASK AI (TEXT-TO-SQL)        |
|  - PDF & DOCX Executive Reports + EDA           |   |  - Multi-Provider LLM Waterfall + Local     |
|  - 14-Slide Executive PPTX + Speaker Notes      |   |    Deterministic Fallback                   |
|  - Interactive React & Offline HTML Dashboards  |   |  - Read-Only DuckDB AST Sandbox             |
|  - Formula-Driven Excel Workbook (.xlsx)        |   |  - Numeric Claim Verifier (Zero Fabrication)|
|  - Power BI DAX + Power Query M Kit             |   +---------------------------------------------+
|  - Reconciliation Report, Audit Logs, SQL, IPYNB|
+-------------------------------------------------+
```

---

## Complete Output Pack (Lead Data Analyst Deliverables)

Every completed run writes a self-contained, cross-reconciled deliverable bundle where **every chart, table, slide, and workbook cell ties back to the exact same canonical DuckDB metrics**:

### 1. Executive Reports & Boardroom Presentations
| Artifact | Description |
| :--- | :--- |
| `executive_insight_report.pdf` | Comprehensive management report with canonical KPIs, statistical proofs, segment drivers, risk quantification, and prioritized recommendations |
| `executive_summary.pdf` | C-suite one-to-two page decision brief with headline findings and financial/operational impact |
| `eda.pdf` | Technical Exploratory Data Analysis detailing schema profiling, distributions, hypothesis tests, outlier bounds, and relationship discovery |
| `executive_report.docx` | Editable Microsoft Word executive report mirroring the canonical findings and audit caveats |
| `executive_presentation.pptx` | 14-slide executive slide deck with high-DPI embedded visuals, clean callouts, and data-grounded speaker notes |

### 2. Interactive Dashboards & Self-Service BI Kits
| Artifact | Description |
| :--- | :--- |
| **Live React Web Workspace** | Interactive multi-tab analytics UI (Overview, Data Quality & Reconciliation, Segments & Cohorts, Visual Explorer, Deliverables, and Ask AI) |
| `interactive_dashboard.html` | Zero-dependency, self-contained offline HTML dashboard powered by a bounded pre-aggregated OLAP cube |
| `excel_interactive_dashboard.xlsx` | Multi-tab workbook with live dynamic Excel formulas (`SUMIFS`, `INDEX/MATCH`, dropdown slicers), cached values, reconciliation bridge, and domain tabs |
| `powerbi_connector_kit/` | Ready-to-import Power BI package containing star-schema metadata, DAX measure definitions, and Power Query M ingestion scripts |
| `visualizations.pdf` & `images/*.png` | Publication-grade, 300-DPI Matplotlib/Seaborn charts (time-series trends with partial-period exclusion, Pareto curves, distributions, cohort heatmaps) |

### 3. Data Engineering, Audit, Governance & Reproducible Code
| Artifact | Description |
| :--- | :--- |
| `reconciliation_report.md` | Line-by-line accounting bridge from raw ingested rows/totals to deduplicated, quarantined, return-netted canonical metrics (`33/33` automated checks) |
| `cleaning_log.csv` | Sequential audit trail of every row removed, normalized, or quarantined with exact rule IDs and pre/post counts |
| `data_issues_register.csv` | Severity-ranked data quality register with affected row counts, quantified metric impact, and remediation owners |
| `data_dictionary.csv` & `kpi_definitions.csv` | Column-level lineage, semantic roles, null rates, additivity rules, and exact KPI formulas/denominators |
| `quality_scorecard.json` & `pii_audit.json` | Machine-readable before/after data quality scorecard, release gate sign-off, and PII masking audit log |
| `analysis.sql` & `analysis_notebook.ipynb` | Pure DuckDB SQL transformation script and executable, markdown-documented Jupyter Notebook reproducing the full analysis |
| `00_README_deliverables_index.md` | Run manifest and executive index summarizing headline KPIs and linking every generated deliverable |

---

## Key Engineering & Statistical Guardrails

1. **Multi-Table Join & Fanout Protection:** Automatically distinguishes temporal file partitions from relational dimension tables. Evaluates key uniqueness before joining and **hard-blocks many-to-many (`M:N`) joins** that would silently inflate sums.
2. **Canonical Reconciliation Bridge:** Separates gross volume, exact duplicates, cancellations, non-positive anomalies, non-merchandise fees, and matched reversals so net metrics never suffer from silent row drops or plug rows.
3. **Partial-Period & Effect-Size Discipline:** Trailing incomplete periods (e.g., a partial final month) are flagged and excluded from MoM/YoY/trend regressions. Large-sample hypothesis tests pair $p$-values with practical effect sizes ($\epsilon^2$, Cohen's $d$) so trivial noise is never misrepresented as business signal.
4. **Zero-Hallucination Numeric Verification:** Both the batch narrative generator and live **Ask AI** endpoint validate every numeric token and currency claim against executed DuckDB query rows and verified run artifacts—failing closed to deterministic evidence if an unverified number is detected.

---

## Quickstart

### 1. Local Setup (Windows / macOS / Linux)

```bash
# Clone the repository
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent

# Create and activate a virtual environment
python --version  # Use Python 3.12
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Copy environment template and add optional LLM API keys
cp .env.example .env
```

### 2. Build Frontend & Launch the Web Application

```bash
# Build the React + TypeScript frontend (if modifying UI)
cd frontend
npm install
npm run build
cd ..

# Start the FastAPI server (do not use --reload during large dataset runs)
uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

Open **`[http://127.0.0.1:7860](http://127.0.0.1:7860)`** in your browser, upload any CSV, Excel workbook, Parquet, JSON, or ZIP archive, and download the complete deliverable pack.

### 3. CLI Batch Execution (Headless Mode)

```bash
python main.py --input path/to/dataset.xlsx --output outputs/custom_run
```

### 4. Run with Docker

```bash
docker build -t automated-analytics-pipeline-agent .
docker run -p 7860:7860 --env-file .env automated-analytics-pipeline-agent
```

### 5. Free hosting options and limits

This repository is configured as a Docker Space on port `7860`. Hugging Face CPU Basic lists 2 vCPU and 16 GB RAM at no hourly compute charge, but running Docker Spaces on that hardware requires a Hugging Face PRO subscription. Its default disk is not persistent, so generated runs and cache files can disappear after restarts. See [Hugging Face Spaces hardware and billing](https://huggingface.co/docs/hub/en/spaces-overview).

The repository includes deployment profiles for Cloud Run, Oracle Cloud Infrastructure (OCI), and Render. They are zero-cost eligible configurations, not a promise of unlimited free usage: provider quotas, bandwidth, storage, region capacity, and account requirements still apply.

#### Google Cloud Run

After authenticating `gcloud` and selecting a project with billing enabled, deploy from the repository root with one command:

```powershell
.\deploy\deploy-cloud-run.ps1 -ProjectId YOUR_PROJECT_ID -Region us-central1
```

The script builds the Docker image and applies [`deploy/cloud-run.yaml`](deploy/cloud-run.yaml), which sets 2 GiB RAM, 2 CPU, one concurrent request, a 900-second request timeout, scale-to-zero, a one-instance maximum, and `/api/health` startup/liveness probes. The service keeps Cloud Run IAM authentication enabled. To open it through your authenticated Google account, run `gcloud run services proxy datapilot-ai --region us-central1 --project YOUR_PROJECT_ID` and browse to `http://localhost:8080`. Runs and DuckDB spill files use ephemeral instance storage; persist outputs externally before treating Cloud Run as durable storage. The free quota is finite and workloads beyond it can incur charges. See [Cloud Run pricing](https://cloud.google.com/run/pricing) and [Cloud Run IAM access control](https://cloud.google.com/run/docs/securing/managing-access).

#### OCI Always Free Ampere A1

On an OCI Linux VM with Docker Compose installed, clone the repository and deploy with one command from its root:

```bash
docker compose -f deploy/docker-compose.oracle-free.yml up -d --build
```

The profile keeps the API bound to VM loopback, sets an 8 GiB container memory limit, and persists `outputs/` and `work/` in Docker volumes. OCI Always Free currently covers up to 2 OCPUs and 12 GiB RAM total for Ampere A1, subject to home-region capacity and account quotas. Connect through an SSH tunnel (`ssh -L 7860:127.0.0.1:7860 USER@YOUR_VM`) and open `http://127.0.0.1:7860`; do not publish port 7860 directly. See [OCI Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).

#### Render Free

Create the Blueprint from `render.yaml`, configure `DATAPILOT_WEB_AUTH_USER` and `DATAPILOT_WEB_AUTH_PASSWORD_HASH` as service secrets, then redeploy any later commit with one command:

```bash
render deploys create YOUR_RENDER_SERVICE_ID --wait
```

Generate a Caddy bcrypt hash locally with `docker run --rm caddy:2-alpine caddy hash-password --plaintext YOUR_PASSWORD`; store only the resulting hash in Render. The container requires those credentials and places Caddy Basic Auth in front of the app while keeping the FastAPI process loopback-bound, preserving the API's public-bind token guard. The health endpoint remains available to Render's probe. The 512 MiB plan is automatically restricted to 25 MiB and 100,000 rows per run, with DuckDB capped at 256 MiB and spilling to disk. Render Free sleeps after 15 minutes idle, has ephemeral storage, and can restart at any time, so it is for authenticated previews and not durable production. See [Render Free limits](https://render.com/docs/free) and the [Render CLI](https://render.com/docs/cli-reference).

The authoritative analysis invariants are documented in [`docs/DATA_ANALYSIS_STANDARDS.md`](docs/DATA_ANALYSIS_STANDARDS.md).

The analytics pipeline runs without paid API keys. Optional external LLM providers may incur charges according to their own terms.

---

## Configuration & Multi-Provider LLM Waterfall

The core batch analytics, reconciliation, charting, Excel, PDF, and PPTX pipeline runs **100% deterministically with zero API keys**. For interactive **Ask AI** natural-language querying, configure one or more providers in `.env`:

```env
# Primary / Secondary Hosted Providers (Automatic Model Rotation on 429/503)
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
NVIDIA_API_KEY=your_nvidia_nim_key
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key

# Optional Local Offline Provider
OLLAMA_BASE_URL=http://localhost:11434
```

If all external LLM providers are unconfigured or rate-limited, Ask AI automatically degrades to a **local deterministic DuckDB SQL planner** backed by `data_dictionary.csv` and pre-computed run aggregates.

---

## Repository Structure

```text
Automated-Analytics-Pipeline-Agent/
├── agent/                  # FastAPI routes, Ask AI Text-to-SQL sandbox, LLM router, numeric verifier
├── src/                    # Core ingestion, semantic profiler, multi-table joiner, reconciler,
│                           # statistical engine, chart/PDF/DOCX/PPTX/Excel/PowerBI builders
├── frontend/               # React + TypeScript + Vite interactive analytics UI
├── dashboard/              # Bounded OLAP cube & offline HTML dashboard generator
├── tools/                  # CLI utilities, validation helpers, and packaging scripts
├── tests/                  # 650 automated unit, integration, and end-to-end archetype tests
├── main.py                 # CLI entrypoint for headless batch runs
├── Dockerfile              # Production container build (FastAPI + built React UI)
└── requirements.txt        # Locked Python dependencies
```

---

## Verification & Test Suite

The codebase is validated by **650 automated tests** covering multi-encoding ingestion, mixed date formats, accounting reconciliation bridges, star-schema joins, `M:N` fanout blocking, PII redaction, SQL injection defense, workbook formula integrity, and universal domain generalization (Retail, Finance GL, HR Attrition, SaaS Billing, Supply Chain, Healthcare, Churn, and Surveys):

```bash
pytest -n auto -rs --strict-markers
```
