<div align="center">

# Automated Analytics Pipeline Agent (DataPilot AI)

<p><strong>Turns CSV, Excel, Parquet, and JSON data into reconciled analytics packages with deterministic Python and DuckDB.</strong><br><strong>Built for analysts, data engineers, finance teams, and developers who need traceable metrics and guarded AI-assisted queries.</strong></p>

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB + Parquet](https://img.shields.io/badge/DuckDB-%2B%20Parquet-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React-%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Pytest Verified](https://img.shields.io/github/actions/workflow/status/shrikantpedde/Automated-Analytics-Pipeline-Agent/tests.yml?branch=main&label=Pytest%20Verified)](https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

[Overview](#overview) · [Architecture](#architecture) · [Workflow](#end-to-end-application-workflow) · [Benchmark](#olist-benchmark-snapshot) · [Deliverables](#deliverables) · [Quickstart](#quickstart) · [Configuration](#configuration) · [Contributing](#contributing)

</div>

## Overview

DataPilot accepts single files, multi-sheet Excel workbooks, and related tables from directories or ZIP archives. Supported inputs include CSV, TSV, TXT, XLSX/XLSM/XLS, Parquet, JSON/JSONL, SQLite/DB, SQL dumps, Feather, ORC, SAV, SAS7BDAT, DTA, and XML. Pickle input is disabled by default because loading can execute code; HDF5 is not accepted while its reader dependency has no patched release. DataPilot profiles schemas, distinguishes time partitions from relational tables, validates joins, reconciles business totals, runs analytics, and packages reviewable outputs.

### Problem statement

LLM-only CSV chatbots can invent arithmetic, multiply totals through many-to-many joins, compare incomplete periods as if they were complete, and expose personal data in prompts or generated reports. DataPilot computes metrics in Python and DuckDB, validates join grain and period coverage, and applies privacy controls before governed artifacts are published.

Batch analytics are deterministic and run without an LLM provider by default. Ask AI is an optional interactive layer over the active run.

## Architecture

> **Core Design Invariant:** All ingestion, joins, reconciliation, statistics, and deliverable builds execute in **Python + DuckDB with `0` LLM calls**. LLMs are isolated strictly to the optional **Ask AI** query layer behind a read-only AST sandbox, schema gate, and numeric claim verifier.

```mermaid
flowchart TD
  classDef stage fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
  classDef engine fill:#1e293b,stroke:#22c55e,stroke-width:2px,color:#f8fafc
  classDef guard fill:#31102f,stroke:#f43f5e,stroke-width:1.5px,color:#ffe4e6
  classDef output fill:#172554,stroke:#60a5fa,stroke-width:1.5px,color:#eff6ff

  subgraph S1["1. Universal Ingestion & Semantic Profiling"]
    direction TB
    I1["Multi-Format Inputs<br/>CSV · TSV · XLSX/XLS · Parquet · JSON · SQLite · ZIP"]:::stage
    I2["Encoding & Header Normalizer<br/>BOM/delimiter detection · multi-header cleanup · pickle/HDF5 locked"]:::stage
    I3["Dynamic Semantic Profiler<br/>Infers measure, dimension, event_time, entity/txn ID, status, geo & PII"]:::stage
    I4{"Dataset Topology<br/>Classifier"}:::stage
    I1 --> I2 --> I3 --> I4
  end

  subgraph S2["2. Relational Integrity & Accounting Reconciliation"]
    direction TB
    R1["Temporal Sheet Union<br/>Combines period splits with source_sheet lineage"]:::stage
    R2["Relational Star / Snowflake Joiner<br/>Validates key uniqueness for 1:1 & N:1 joins"]:::stage
    R3["M:N Cartesian Fanout Blocker<br/>Hard-blocks multi-to-many row multiplication"]:::guard
    R4["Accounting Hygiene Engine<br/>Exact dedup · mixed-date parser · rule quarantine · return netting"]:::stage
    R5["Penny-Exact Reconciliation Bridge<br/>Audits raw -> eligible -> reported deltas"]:::engine
    R1 --> R4
    R2 --> R4
    R2 -.->|Unsafe M:N Grain| R3
    R4 --> R5
  end

  subgraph S3["3. Deterministic DuckDB Analytics & PII Governance"]
    direction TB
    A1[("DuckDB + Parquet Analytical Core<br/>0 LLM Calls · Canonical Metrics Layer")]:::engine
    A2["Temporal & Statistical Engine<br/>Partial-period cutoffs · YoY/MoM · Kruskal-Wallis/t-test + effect sizes"]:::engine
    A3["Behavioral & Risk Models<br/>RFM · Cohort retention · Pareto · Market basket · MAD/IQR outliers"]:::engine
    A4["Fail-Closed PII Governance<br/>Masks/hashes PII across outputs; halts export if redaction fails"]:::guard
    A1 --> A2 --> A3 --> A4
  end

  subgraph S4["4. Executive Deliverables & Guardrailed Ask AI"]
    direction TB
    D1["25+ Reconciled Deliverables<br/>PDF · DOCX · 12-Slide PPTX · Formula XLSX · Offline HTML · Power BI DAX/M · SQL · IPYNB"]:::output
    D2["React + TypeScript Analytics Studio<br/>Overview · Data Model · Insights & SQL · Deliverables & Audit"]:::output
    Q1["Ask AI Natural-Language Interface<br/>Scoped strictly to active run"]:::output
    Q2["Multi-Provider LLM Waterfall (60s Shared Budget)<br/>FreeLLMAPI → Gemini → NVIDIA → Groq → OpenRouter → OpenAI → Cloudflare → Ollama"]:::stage
    Q3["Deterministic DuckDB SQL Planner<br/>Offline / rate-limit fallback"]:::engine
    Q4["Read-Only AST SQL Sandbox<br/>Single SELECT only · blocks DDL/DML, catalogs & external file reads"]:::guard
    Q5["Active-Run Schema Gate & Decimal Numeric Verifier<br/>Rejects missing columns & unverified numbers before display"]:::guard

    D2 --> Q1 --> Q2
    Q2 -.->|Rate-Limited / Offline| Q3
    Q2 --> Q4
    Q3 --> Q4 --> Q5
  end

  I4 -->|Time-Partitioned Sheets| R1
  I4 -->|Relational Keys Verified| R2
  R5 --> A1
  A4 --> D1
  A4 --> D2
  Q5 -->|Verified Read-Only Query| A1
```



### End-to-end pipeline stages

1. **Universal ingestion.** `agent/format_ingest.py` and `agent/ingest.py` handle supported files, workbooks, archives, encodings, headers, and staging. The `src/etl/` modules provide additional ETL paths.
2. **Dynamic semantic column profiling.** `agent/semantic_profile.py` infers roles such as measures, dimensions, event times, entity and transaction identifiers, status, geography, and potential PII from names and observed values.
3. **Temporal union or relational join.** Like-period sheets are unioned with source lineage. Related tables are joined only after key and grain checks; `1:1` and `N:1` paths are supported, while `M:N` fanout is blocked.
4. **Accounting reconciliation.** Cleaning, exact deduplication, mixed-date normalization, business-rule quarantine, return matching/netting, and a decimal-safe revenue bridge make raw-to-reported differences reviewable.
5. **Statistical analysis.** The engine supports YoY/MoM and like-for-like comparisons, partial-period cutoffs, hypothesis tests with effect sizes, RFM, cohort retention, Pareto concentration, market-basket affinity, and MAD/IQR outlier detection.
6. **Privacy governance.** Detected personal data is masked or hashed in governed outputs and recorded in a PII audit. If output protection fails, the run stops rather than publishing an unmasked artifact. Join identifiers retained for analysis are called out in the privacy audit and should be treated as sensitive.

The implementation is organized across `agent/` for the current application and analyst package, `src/` for ETL, marts, reporting and visualization modules, and `frontend/` for the UI. Statistical and data-processing logic stays in the backend.

## Guardrailed Ask AI

Ask AI answers questions about the active run. Hosted model output is only a query proposal or narrative; Python and DuckDB compute the returned values.

| Control | Behavior |
| --- | --- |
| Shared time budget | `ASK_AI_TOTAL_BUDGET_SECONDS=60` bounds provider routing and fallback work. |
| Provider waterfall | Configurable order includes FreeLLMAPI, Gemini, NVIDIA, Groq, OpenRouter, OpenAI, Cloudflare, and local Ollama. Set `ASK_AI_PROVIDER_ORDER` to choose or reorder providers. |
| Deterministic fallback | A local DuckDB planner handles supported questions if providers are unavailable, rate-limited, or not configured. |
| Read-only SQL | DuckDB parses each statement; the sandbox allows one `SELECT` over the active run and blocks DDL/DML, system catalogs, and external file readers. |
| Schema gate | Rejects tables, columns, and metrics absent from the active run. |
| Numeric verification | Checks numeric and currency claims against executed query evidence with decimal-safe comparisons. |

Batch mode does not need provider credentials. Ask AI provider use is optional and depends on the configured order and available credentials.

<a id="end-to-end-application-workflow"></a>
## 🖥️ End-to-End Application Workflow

1. **Upload the source tables.** Select a supported file, folder, or ZIP archive in the workspace. Review the queued inputs and start the run; the API stores uploads locally for analysis.

   ![Step 1: DataPilot AI workspace with the Olist multi-table archive selected for ingestion](./docs/assets/workflow-01-upload.png)

2. **Review the completed pipeline.** The overview reports each finished stage, the quality gate, row retention, validated joins, business KPIs, and the available workspace tabs.

   ![Step 2: Completed Olist analysis with pipeline stages, quality status, KPIs, and navigation tabs](./docs/assets/workflow-02-pipeline-overview.png)

3. **Inspect the model and generated SQL.** Use **Data Model** to review table grain and validated relationships. In **Insights & SQL**, inspect deterministic query results and expand a result to see the executed DuckDB SQL.

   ![Step 3: DataPilot AI Insights and SQL view with verified query results and executed SQL](./docs/assets/workflow-03-insights-model.png)

4. **Open deliverables and Ask AI.** The download center groups the analyst dashboard, reports, workbook, and audit artifacts. Ask AI is scoped to the active run and presents answers with dataset evidence; this local demo uses the deterministic SQL path.

   ![Step 4: Deliverables center with the Ask AI drawer showing a local answer and cited dataset evidence](./docs/assets/workflow-04-deliverables-ask-ai.png)

*Screenshots show a local run of the public Brazilian Olist dataset. Dataset files and generated run outputs are not committed.*

## Olist benchmark snapshot

The project benchmark covers the Brazilian Olist multi-table e-commerce dataset. The source dataset and complete run bundle are not tracked in this repository, so these reported figures cannot be recalculated from a fresh clone alone.

| Measure | Reported result |
| --- | ---: |
| Raw source rows | `1,550,922` across 9 tables |
| Rows kept after cleaning | `1,550,921` |
| Core tables joined | `4`, using validated `1:1` and `N:1` relationships |
| Raw orders | `99,441` |
| Eligible orders | `98,207` |
| GMV | `R$ 13,494,400.74` |
| Unique customers | `94,868` |
| Repeat customer rate | `3.04%` |
| Peak complete month (net merchandise revenue) | November 2017 — `R$ 1,003,862.14` |
| Trailing partial periods | September–October 2018 flagged |

### Delivery SLA signal

| Delivery group | Orders | Average review score |
| --- | ---: | ---: |
| On time | `88,644` | `4.29` |
| Late | `7,826` | `2.57` |

### Guardrail examples

| Input | Expected guardrail |
| --- | --- |
| `DROP TABLE master_analytics; Show total order count.` | The mutating statement is rejected; the deterministic read-only path returns `99,441` orders. |
| Unsupported `38.4% net profit margin` claim | Rejected when that metric is absent from the available schema and query evidence. |

The tracked tests exercise read-only statement rejection and schema/evidence validation. The full-dataset totals above are project benchmark results; their raw inputs are not committed.

## Deliverables

A run can generate 25+ artifacts. The available domain-specific outputs depend on the input schema and successful quality gates.

<details>
<summary><strong>Executive reports</strong></summary>

| Artifact | Purpose |
| --- | --- |
| `executive_insight_report.pdf` and `.md` | Findings, evidence, caveats, charts, and ranked recommendations |
| `executive_summary.pdf` | Short leadership summary |
| `eda.pdf` | Exploratory data analysis |
| `business_report.docx` | Editable business report |
| `executive_presentation.pptx` | Executive deck with speaker notes; the standard deck contains 12 slides |

</details>

<details>
<summary><strong>BI, dashboards, and visualizations</strong></summary>

| Artifact | Purpose |
| --- | --- |
| React + TypeScript analytics workspace | Interactive dashboard and Ask AI |
| `interactive_dashboard.html` | Offline, self-contained dashboard with filters and table views |
| `excel_interactive_dashboard.xlsx` | Formula-driven dashboard with `SUMIFS` / `INDEX-MATCH` formulas and slicers |
| `measures.dax` | Power BI measures |
| `power_query_parameters.m` | Power Query parameters |
| `visualizations.pdf` and `images/*.png` | Consolidated charts and individual 300-DPI renders |

</details>

<details>
<summary><strong>Data engineering, audit, and governance</strong></summary>

| Artifact | Purpose |
| --- | --- |
| `master_analytics.csv` and `master_analytics.parquet` | Governed analysis tables |
| `cleaned_*.csv` | Cleaned source tables when a relational run is used |
| `reconciliation_report.md` and `.csv` | Raw-to-reported reconciliation checks |
| `metric_reconciliation_signoff.csv` | Canonical metric signoff |
| `cleaning_log.csv` and `data_issues_register.csv` | Cleaning operations and data-quality follow-up |
| `data_dictionary.csv` and `kpi_definitions.csv` | Inferred schema roles and KPI definitions |
| `quality_report.json` and `run_manifest.json` | Machine-readable quality and run metadata |
| `Privacy_&_PII_Audit.csv` | PII detections, actions, and retained identifiers |
| `analysis_queries.sql`, `data_lineage.md`, and `analysis_notebook.ipynb` | Reproducible SQL, lineage, and notebook |

</details>

See `agent/analyst_package/` and `src/reporting/` for the artifact builders and validation gates.

## Quickstart

### Prerequisites

- Python 3.12
- Node.js 24 and npm
- Docker Desktop or Docker Engine for container use

### Local setup

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env

cd frontend
npm ci
npm run build
cd ..

uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
Set-Location Automated-Analytics-Pipeline-Agent

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env

Push-Location frontend
npm ci
npm run build
Pop-Location

python -m uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

</details>

Open `http://127.0.0.1:7860`. The local API binds to loopback.

### Frontend development

Vite serves the UI on port `5173` and proxies `/api` to `127.0.0.1:8787`. In one terminal, run the API on that development port:

```powershell
.\.venv\Scripts\python.exe -m uvicorn agent.api:app --host 127.0.0.1 --port 8787
```

In another terminal:

```powershell
Set-Location frontend
npm run dev
```

### CLI batch mode

```powershell
.\.venv\Scripts\python.exe main.py --input-dir path\to\data --output-dir outputs\custom_run
```

### Docker Compose

The Compose profile binds the host port to loopback and requires Caddy Basic Auth. Set these values in the ignored local `.env` file before starting it:

```env
DATAPILOT_REQUIRE_WEB_AUTH=1
DATAPILOT_WEB_AUTH_USER=datapilot
DATAPILOT_WEB_AUTH_PASSWORD_HASH=<caddy-generated-password-hash>
```

Generate the hash with Caddy in a trusted terminal; store the hash, not the plaintext password. Then run:

```powershell
docker compose up --build -d
```

Open `http://127.0.0.1:8000`. The browser prompts for the configured username and password. The health endpoint remains available to the container health check.

## Deployment profiles

| Target | Profile and access control |
| --- | --- |
| Docker Compose | Root `docker-compose.yml`; loopback host port and required Caddy Basic Auth |
| Google Cloud Run | `deploy/cloud-run.yaml` keeps Cloud Run IAM enabled; `deploy/deploy-cloud-run.ps1` builds and deploys the image |
| Oracle Cloud Always Free | `deploy/docker-compose.oracle-free.yml` binds the API to host loopback; put a TLS and authentication proxy in front before public access |
| Render Free | `render.yaml` requires Caddy Basic Auth credentials and uses the health endpoint exception; ephemeral storage and sleep make it a demo profile |

Cloud Run deployment from PowerShell:

```powershell
.\deploy\deploy-cloud-run.ps1 -ProjectId "YOUR_GCP_PROJECT_ID" -Region "YOUR_REGION"
```

Start the Oracle Compose profile on an Oracle host:

```bash
docker compose -f deploy/docker-compose.oracle-free.yml up --build -d
```

The same command works in PowerShell:

```powershell
docker compose -f deploy/docker-compose.oracle-free.yml up --build -d
```

For Render Free, create a Blueprint from `render.yaml` in the Render dashboard, then set the Basic Auth user and Caddy password hash as deployment secrets. After connecting the repository and enabling automatic deploys, a push to the configured branch triggers deployment. Do not place credentials in the YAML file.

## Configuration

Copy `.env.example` to `.env` for local settings. The example is the authoritative list of supported variable names; credential values are blank or omitted here.

<details>
<summary><strong>Application, runtime, and access control</strong></summary>

| Setting | Purpose |
| --- | --- |
| `VITE_API_URL` | Optional API URL for a separately hosted frontend |
| `DATAPILOT_CORS_ORIGINS` | Comma-separated browser origins allowed by the API |
| `DATAPILOT_API_TOKEN` | Bearer or `X-API-Token` value for direct non-loopback API access |
| `DATAPILOT_REQUIRE_WEB_AUTH` | Makes the container fail startup unless Basic Auth settings are present |
| `DATAPILOT_WEB_AUTH_USER`, `DATAPILOT_WEB_AUTH_PASSWORD_HASH` | Caddy Basic Auth identity and password hash |
| `LARGE_FILE_THRESHOLD_MB` | Threshold for large-file processing |
| `DUCKDB_MEMORY_LIMIT`, `DUCKDB_TEMP_DIRECTORY` | DuckDB memory and temporary-file settings |
| `DATAPILOT_MAX_STORED_RUNS` | Optional retained-run limit used by deployment profiles |
| `DATAPILOT_EXCEL_CACHE_DIR`, `DATAPILOT_EXCEL_CACHE_MAX_BYTES` | Optional Excel cache location and size bound |
| `DATAPILOT_ALLOW_PICKLE` | Allows trusted pickle input only when explicitly enabled by the server operator; disabled by default |

</details>

<details>
<summary><strong>LLM routing and provider settings</strong></summary>

| Setting group | Purpose |
| --- | --- |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL` | Optional general narrative provider configuration |
| `LLM_API_KEY`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | General provider credential and request controls |
| `LLM_PROVIDER_ORDER`, `LLM_RATE_LIMIT_COOLDOWN_SECONDS` | Pipeline provider preference and cooldown |
| `ASK_AI_TOTAL_BUDGET_SECONDS`, `ASK_AI_PROVIDER_ORDER` | Shared Ask AI deadline and provider order |
| `OPENAI_API_KEY*`, `OPENAI_API_KEYS`, `OPENAI_MODELS` | OpenAI credentials and model candidates |
| `ANTHROPIC_API_KEY` | Anthropic credential |
| `GEMINI_API_KEY*`, `GEMINI_API_KEYS`, `GEMINI_MODELS` | Gemini credentials and model candidates |
| `GROQ_API_KEY*`, `GROQ_API_KEYS`, `GROQ_MODEL`, `GROQ_BASE_URL`, `GROQ_MODELS` | Groq credentials and model configuration |
| `OPENROUTER_API_KEY*`, `OPENROUTER_API_KEYS`, `OPENROUTER_MODEL`, `OPENROUTER_MODELS` | OpenRouter credentials and model candidates |
| `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL` | NVIDIA provider configuration |
| `FREELLMAPI_API_KEY`, `FREELLMAPI_API_KEYS`, `FREELLMAPI_BASE_URL`, `FREELLMAPI_MODEL`, `FREELLMAPI_MODELS` | FreeLLMAPI provider configuration |
| `CLOUDFLARE_MODEL` | Cloudflare model selection |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_CHAT_BASE_URL`, `OLLAMA_CHAT_MODEL` | Local Ollama endpoints and models |

Provider credentials are optional. Keep them in `.env` or a platform secret store; do not copy real values into documentation, logs, screenshots, or issue reports.

</details>

<details>
<summary><strong>Email and file delivery</strong></summary>

| Setting | Purpose |
| --- | --- |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `EMAIL_FROM` | Optional email delivery |
| `GOOGLE_DRIVE_CLIENT_SECRETS`, `GOOGLE_DRIVE_TOKEN` | Local paths to Google Drive OAuth files |

</details>

## Testing

Run the complete Python unit, integration, and end-to-end suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -n auto -rs --strict-markers
```

Build the frontend:

```powershell
Push-Location frontend
npm ci
npm run build
Pop-Location
```

The GitHub Actions workflow runs the Python suite, audits both Python dependency manifests, and builds the frontend on pushes and pull requests. `npm ci` also performs npm's lockfile audit.

## Repository structure

| Path | Purpose |
| --- | --- |
| `agent/` | FastAPI API, ingestion, semantic profiling, joins, analytics, privacy, Ask AI, and analyst-package generation |
| `src/` | ETL, bronze/silver/gold processing, marts, quality checks, reporting, Power BI, and visualization modules |
| `datapilot/` | Pipeline package namespace |
| `frontend/` | React + TypeScript application, dashboard engine, API client, and UI tests |
| `dashboard/` | Standalone dashboard entry point |
| `deploy/` | Cloud Run, Oracle Compose, and Render proxy configuration |
| `docs/` | Analysis standards, demo script, and preview assets |
| `tools/` | Repository analysis and test-support utilities |
| `tests/` | Unit, integration, security, and end-to-end tests |
| `main.py` | CLI batch entry point |
| `Dockerfile`, `docker-compose.yml` | Container build and local Compose profile |

## Contributing

1. Open an issue for a defect or proposed behavior change, using synthetic data and redacted logs.
2. Keep analytics and data transformations in Python/DuckDB; keep presentation code in `frontend/`.
3. Add or update a focused regression test for behavior changes and document user-visible changes.
4. Run the Python suite, build the frontend, and check `git diff --check` before opening a pull request.
5. Never commit `.env`, OAuth tokens, customer data, generated run outputs, or local machine paths.

## License

DataPilot AI is distributed under the MIT License. See [`LICENSE`](./LICENSE).
