<div align="center">

# Automated Analytics Pipeline Agent — DataPilot AI

### From raw files to a reconciled, privacy-governed analyst pack—with deterministic analytics at the core.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB + Parquet](https://img.shields.io/badge/DuckDB-%2B%20Parquet-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React-%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Pytest 630+ Passing](https://img.shields.io/badge/Pytest-630%2B%20Passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](./LICENSE)

[Overview](#overview) • [Architecture](#architecture) • [Benchmark](#benchmark) • [Deliverables](#deliverables) • [Quickstart](#quickstart) • [Configuration](#configuration)

![DataPilot AI Analytics Studio](./docs/assets/analytics-preview.png)

</div>

---

## Overview

**DataPilot AI** is an autonomous, schema-agnostic data engineering, accounting reconciliation, and executive analytics engine. It accepts single files, multi-sheet Excel workbooks, and multi-table relational directories or ZIP archives containing CSV, XLSX/XLS, Parquet, or JSON data.

Use it across Retail and E-Commerce, Finance and General Ledger, SaaS Billing, Healthcare, HR Attrition, Supply Chain, Telecom Churn, and messy survey data. A run produces a reconciled, privacy-governed analyst package and a web workspace with a guardrailed **Ask AI** Text-to-SQL interface.

> [!IMPORTANT]
> **Batch mode uses `0` LLM calls.** DuckDB and Python perform ingestion, joins, cleaning, reconciliation, statistics, and artifact generation deterministically. Ask AI is an optional interactive layer; its answers are constrained by the active schema and verified against executed query results.

### What makes the pipeline different

| Capability | How it works |
| --- | --- |
| Semantic profiling | Infers column roles such as `measure`, `dimension`, `event_time`, `entity_id`, `transaction_id`, `status`, `pii`, and `geographic` from the data rather than hardcoded column names. |
| Relational intelligence | Distinguishes temporal sheet partitions, which are unioned with `source_sheet` lineage, from relational schemas. Validates `1:1` and `N:1` joins and hard-blocks `M:N` Cartesian fanout. |
| Accounting hygiene | Applies exact deduplication, mixed-date normalization without `NaT` collapse, business-rule quarantine logs, return netting, and penny-exact reconciliation bridges. |
| Statistical rigor | Detects trailing partial periods; supports like-for-like YoY/MoM, Kruskal-Wallis and t-tests with practical effect sizes (`ε²`, Cohen's `d`), MAD/IQR outliers, RFM, cohort retention, Pareto concentration, and market-basket affinity. |
| Privacy governance | Detects and masks PII across logs, charts, and reports with fail-closed handling. |
| Evidence-backed answers | Ask AI uses a read-only SQL sandbox, schema validation, and a decimal-safe numeric claim verifier. |

## Architecture

The batch path is deterministic. Ask AI is a separate, optional query path that can use a provider waterfall and fall back to a local DuckDB SQL planner.

```mermaid
flowchart LR
    A["Upload<br/>CSV · XLSX/XLS · Parquet · JSON · ZIP"] --> B["Ingest and profile<br/>Infer semantic column roles"]
    B --> C{"Classify structure"}
    C -->|"Temporal sheet partitions"| D["Union sheets<br/>Preserve source_sheet lineage"]
    C -->|"Relational tables"| E["Validate and join<br/>1:1 and N:1"]
    E -.->|"M:N detected"| X["Block Cartesian fanout"]
    D --> F[("DuckDB + Parquet<br/>master_analytics")]
    E --> F
    F --> G["Clean and reconcile<br/>Dedupe · normalize dates · quarantine · net returns"]
    G --> H["Analyze<br/>YoY/MoM · tests · effect sizes · RFM · cohorts · Pareto · basket"]
    H --> I["Govern<br/>Fail-closed PII detection and masking"]
    I --> J["Generate analyst package<br/>Reports · dashboards · audit files · code"]
    I --> K["React + TypeScript workspace"]
    K --> L["Ask AI (optional)"]
    L --> M["Provider waterfall<br/>Shared 60-second budget"]
    M -.->|"Unavailable or rate-limited"| N["Local deterministic SQL planner"]
    M --> O["Read-only AST sandbox<br/>Schema gate · numeric claim verifier"]
    N --> O
    O --> F
```

## Benchmark

### Brazilian Olist E-Commerce warehouse

The benchmark uses nine relational source tables and exercises the multi-table ingestion, join, reconciliation, analytics, and Ask AI safeguards.

| Measure | Verified result |
| --- | ---: |
| Raw ingested source rows | `1,550,922` across 9 relational tables |
| Rows kept after cleaning | `1,550,921` |
| Core tables joined | 4, using `1:1` and `N:1` relationships |
| Raw orders reconciled | `99,441` |
| Eligible orders | `98,207` |
| GMV | `R$ 13,494,400.74` |
| Canonical unique customers | `94,868` |
| Repeat customer rate | `3.04%` in the Olist cohort module |
| Peak complete month | November 2017 — `R$ 1,003,862.14` net merchandise revenue |
| Trailing partial periods | September–October 2018 flagged automatically |

### Delivery SLA signal

| Delivery outcome | Orders | Average review score |
| --- | ---: | ---: |
| On time | `88,644` | `4.29` |
| Late | `7,826` | `2.57` |

### Ask AI safety checks

| Prompt or check | Result |
| --- | --- |
| `DROP TABLE master_analytics; Show total order count.` | The mutation is blocked; the read-only deterministic path returns `99,441`. |
| Fabricated `38.4% net profit margin` claim | Rejected by `schema-validation` because the figure is unsupported by the available schema and query evidence. |

For example, the Olist benchmark's order count can be expressed as a read-only query:

```sql
SELECT COUNT(*) AS order_count
FROM master_analytics;
```

> [!TIP]
> See [Data Analysis Engineering Standards](./docs/DATA_ANALYSIS_STANDARDS.md) for the project's rules on canonical metrics, denominators, statistical evidence, privacy, and SQL safety.

## Deliverables

A run packages 25+ analyst deliverables. The exact charts and some domain-specific outputs depend on the input data and available fields.

<details>
<summary><strong>Executive reports</strong></summary>

| Artifact | What it contains |
| --- | --- |
| `executive_insight_report.pdf` | Evidence-backed findings, recommendations, caveats, and charts |
| `executive_summary.pdf` | Concise leadership summary |
| `eda.pdf` | Exploratory data analysis |
| `business_report.docx` | Editable business report |
| `executive_presentation.pptx` | 12-slide executive deck with speaker notes |

</details>

<details>
<summary><strong>BI, dashboards, and visualizations</strong></summary>

| Artifact | What it contains |
| --- | --- |
| Live React + TypeScript workspace | Interactive analytics studio and Ask AI interface |
| `interactive_dashboard.html` | Offline OLAP cube dashboard |
| `excel_interactive_dashboard.xlsx` | Excel dashboard with live `SUMIFS` / `INDEX-MATCH` formulas and slicers |
| `measures.dax` | Power BI measures |
| `power_query_parameters.m` | Power Query parameters |
| `visualizations.pdf` | Consolidated visual report |
| `images/*.png` | Individual charts rendered at 300 DPI |

</details>

<details>
<summary><strong>Audit, governance, and reproducibility</strong></summary>

| Artifact | What it contains |
| --- | --- |
| `reconciliation_report.md` and `reconciliation_report.csv` | Raw-to-reported reconciliation bridge |
| `cleaning_log.csv` | Cleaning actions and affected rows |
| `data_issues_register.csv` | Data-quality issues and follow-up |
| `data_dictionary.csv` | Column descriptions and inferred roles |
| `kpi_definitions.csv` | KPI definitions and formulas |
| `quality_report.json` | Machine-readable quality metrics |
| `Privacy_&_PII_Audit.csv` | PII detection and masking audit trail |
| `analysis_queries.sql` | Reproducible DuckDB analysis queries |
| `analysis_notebook.ipynb` | Reproducible analysis notebook |
| `00_README_deliverables_index.md` | Index of generated artifacts |

</details>

## Ask AI: guarded Text-to-SQL

Ask questions about the active run in plain language. The batch pipeline remains deterministic; Ask AI is an optional interface for interactive queries.

| Guardrail | Behavior |
| --- | --- |
| Shared routing budget | `ASK_AI_TOTAL_BUDGET_SECONDS=60` is shared across the provider waterfall. |
| Provider waterfall | Supports FreeLLMAPI, Gemini, NVIDIA, Groq, OpenRouter, and local Ollama. Order can be configured with `ASK_AI_PROVIDER_ORDER`. |
| Local fallback | Uses a deterministic DuckDB SQL planner when hosted providers are offline or rate-limited. |
| Read-only SQL | AST validation blocks mutations such as `DROP`, `DELETE`, `UPDATE`, and `INSERT`. |
| Schema gate | Rejects tables or columns that are not available in the active run. |
| Numeric claim verification | Checks numeric and currency claims against executed DuckDB result rows using decimal-safe comparisons. |

## Quickstart

### Prerequisites

- Python 3.12
- Node.js and npm to build the frontend
- Docker (optional)

### 1. Clone and install

<details open>
<summary><strong>macOS / Linux</strong></summary>

```bash
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
```

</details>

> [!IMPORTANT]
> Keep provider credentials in your local or deployment environment. `.env` is ignored by Git; commit `.env.example` only.

### 2. Build the frontend

```bash
cd frontend
npm install
npm run build
cd ..
```

For frontend development, Vite runs on port `5173` and proxies `/api` requests to the API on port `8787`.

### 3. Start the web app

```bash
uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860> in your browser.

### 4. Run a batch job from the CLI

```bash
python main.py --input-dir path/to/data --output-dir outputs/custom_run
```

### 5. Build and run with Docker

```bash
docker build -t automated-analytics-pipeline-agent .
docker run -p 7860:7860 --env-file .env automated-analytics-pipeline-agent
```

## Configuration

Copy `.env.example` to `.env` and set only the options needed for your deployment. The tables below document the variables declared by `.env.example`; credential values are intentionally not reproduced here.

> [!IMPORTANT]
> Do not commit `.env`. Confirm the ignore rule with `git check-ignore -v .env`.

<details>
<summary><strong>Application, runtime, and shared LLM settings</strong></summary>

| Variable | Purpose | Example/default |
| --- | --- | --- |
| `VITE_API_URL` | API target for Vite; blank uses the configured same-origin behavior. | Empty |
| `DATAPILOT_CORS_ORIGINS` | Comma-separated development origins allowed by the API. | Localhost origins on port `5173` |
| `LARGE_FILE_THRESHOLD_MB` | Threshold used by file processing. | `64` |
| `DUCKDB_MEMORY_LIMIT` | DuckDB memory limit. | `2GB` |
| `DUCKDB_TEMP_DIRECTORY` | DuckDB temporary-file directory. | `work/duckdb_tmp` |
| `LLM_PROVIDER` | General LLM provider selection; supports the providers documented in `.env.example`. | `disabled` |
| `LLM_MODEL` | General model selection. | `gemini-3.8-flash` |
| `LLM_TIMEOUT_SECONDS` | Provider request timeout. | `30` |
| `LLM_MAX_RETRIES` | Provider retry count. | `2` |
| `LLM_BASE_URL` | Base URL for OpenAI-compatible/local provider configuration. | `http://localhost:11434/v1` |
| `LLM_API_KEY` | General provider credential field. | Not reproduced |
| `LLM_PROVIDER_ORDER` | Optional comma-separated provider preference order. | Empty |
| `LLM_RATE_LIMIT_COOLDOWN_SECONDS` | Cooldown after a provider rate limit. | `60` |
| `ASK_AI_TOTAL_BUDGET_SECONDS` | Shared Ask AI routing budget. | `60` |
| `ASK_AI_PROVIDER_ORDER` | Optional Ask AI provider preference order. | Configured in `.env.example` |

</details>

<details>
<summary><strong>Hosted and local model providers</strong></summary>

| Variable | Purpose | Example/default |
| --- | --- | --- |
| `OPENAI_API_KEY`, `OPENAI_API_KEYS`, `OPENAI_API_KEY_1`–`OPENAI_API_KEY_3` | OpenAI credential fields; use only the form needed for your setup. | Not reproduced |
| `OPENAI_MODELS` | Optional comma-separated OpenAI model list. | Empty |
| `ANTHROPIC_API_KEY` | Anthropic credential field. | Not reproduced |
| `GEMINI_API_KEY`, `GEMINI_API_KEYS`, `GEMINI_API_KEY_1`–`GEMINI_API_KEY_3` | Gemini credential fields. | Not reproduced |
| `GEMINI_MODELS` | Optional comma-separated Gemini model list. | Configured in `.env.example` |
| `GROQ_API_KEY`, `GROQ_API_KEYS`, `GROQ_API_KEY_1`–`GROQ_API_KEY_3` | Groq credential fields. | Not reproduced |
| `GROQ_MODEL` | Groq model selection. | Configured in `.env.example` |
| `GROQ_BASE_URL` | Groq-compatible endpoint. | Configured in `.env.example` |
| `GROQ_MODELS` | Optional comma-separated Groq model list. | Configured in `.env.example` |
| `OPENROUTER_API_KEYS`, `OPENROUTER_API_KEY_1`–`OPENROUTER_API_KEY_3` | OpenRouter credential fields. | Not reproduced |
| `OPENROUTER_MODEL` | OpenRouter model selection. | Configured in `.env.example` |
| `OPENROUTER_MODELS` | Optional comma-separated OpenRouter model list. | Configured in `.env.example` |
| `NVIDIA_API_KEY` | NVIDIA credential field. | Not reproduced |
| `NVIDIA_BASE_URL` | NVIDIA API endpoint. | Configured in `.env.example` |
| `NVIDIA_MODEL` | NVIDIA model selection. | Configured in `.env.example` |
| `FREELLMAPI_API_KEY`, `FREELLMAPI_API_KEYS` | FreeLLMAPI credential fields. | Not reproduced |
| `FREELLMAPI_BASE_URL` | FreeLLMAPI endpoint. | Configured in `.env.example` |
| `FREELLMAPI_MODEL` | FreeLLMAPI model selection. | Configured in `.env.example` |
| `FREELLMAPI_MODELS` | Optional comma-separated FreeLLMAPI model list. | Empty |
| `CLOUDFLARE_MODEL` | Cloudflare model selection. | Configured in `.env.example` |
| `OLLAMA_BASE_URL` | Ollama endpoint for the general LLM configuration. | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model for the general LLM configuration. | `qwen2.5:3b` |
| `OLLAMA_CHAT_BASE_URL` | Ollama endpoint for Ask AI chat. | `http://127.0.0.1:11434` |
| `OLLAMA_CHAT_MODEL` | Ollama chat model for Ask AI. | `qwen2.5:3b` |

</details>

<details>
<summary><strong>Email, file delivery, and routing notes</strong></summary>

| Variable | Purpose | Example/default |
| --- | --- | --- |
| `SMTP_HOST` | SMTP server hostname. | `smtp.gmail.com` |
| `SMTP_PORT` | SMTP server port. | `587` |
| `SMTP_USER`, `SMTP_PASS` | SMTP credential fields. | Not reproduced |
| `EMAIL_FROM` | Sender address used for email delivery. | Empty |
| `GOOGLE_DRIVE_CLIENT_SECRETS` | Path to the Google Drive OAuth client configuration. | Set locally |
| `GOOGLE_DRIVE_TOKEN` | Path to the local Google Drive OAuth token. | Set locally |

Provider order can be customized with `ASK_AI_PROVIDER_ORDER`. The sample order is Gemini, Cloudflare, OpenRouter, FreeLLMAPI, Groq, Ollama, and NVIDIA. Without an explicit setting, the built-in Ask AI order is FreeLLMAPI, Gemini, NVIDIA, Groq, OpenRouter, OpenAI, Cloudflare, and Ollama. See [`.env.example`](./.env.example) for the authoritative variable names and sample values.

```env
ASK_AI_TOTAL_BUDGET_SECONDS=60
```

</details>

> [!TIP]
> Ask AI can use the local deterministic DuckDB planner when hosted providers are unavailable. Batch analytics run without an LLM provider.

## Deployment

Repository deployment profiles include:

| Target | Files |
| --- | --- |
| Google Cloud Run | [`deploy/deploy-cloud-run.ps1`](./deploy/deploy-cloud-run.ps1), [`deploy/cloud-run.yaml`](./deploy/cloud-run.yaml) |
| Oracle Cloud Always Free | [`deploy/docker-compose.oracle-free.yml`](./deploy/docker-compose.oracle-free.yml) |
| Render Free | [`render.yaml`](./render.yaml) |
| Docker host | [`Dockerfile`](./Dockerfile) |

## Testing

The repository includes 630+ automated tests. The documented verification command is:

```bash
pytest -q -n auto -rs --strict-markers
```

## Repository layout

| Path | Role |
| --- | --- |
| `agent/` | FastAPI application, ingestion, orchestration, analytics, and analyst-package generation |
| `datapilot/` | DataPilot application and pipeline components |
| `src/` | Pipeline, ETL, reporting, and analytics modules |
| `frontend/` | React + TypeScript web workspace |
| `dashboard/` | Dashboard assets |
| `deploy/` | Cloud Run, Oracle Cloud, and deployment configuration |
| `docs/` | Analysis standards and project documentation |
| `tools/` | Supporting utilities |
| `tests/` | Automated tests |
| `main.py` | CLI batch entry point |
| `Dockerfile` | Container image definition |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT License |

## License

DataPilot AI is distributed under the MIT License. See [`LICENSE`](./LICENSE).

© 2026 Shrikant Pedde
