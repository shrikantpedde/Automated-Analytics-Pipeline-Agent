---
title: DataPilot AI
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Automated Analytics Pipeline Agent (DataPilot AI)

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB + Parquet](https://img.shields.io/badge/analytics-DuckDB%20%2B%20Parquet-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/UI-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Pytest suite](https://img.shields.io/badge/tests-pytest-2EA44F?logo=pytest&logoColor=white)](#verification)
[![License](https://img.shields.io/badge/license-not%20specified-lightgrey)](#license)

DataPilot AI profiles CSV, Excel, Parquet, JSON, and multi-table inputs, then computes reconciled analytics with Python and DuckDB. It is built for analysts and engineering teams that need repeatable, schema-aware analysis, auditable deliverables, and a guardrailed natural-language query interface.

![DataPilot AI Analytics Studio](./docs/assets/analytics-preview.png)

## Overview: Why This Is Not Another “Chat With Your CSV” Wrapper

DataPilot separates deterministic computation from natural-language interaction. Python and DuckDB calculate metrics; Ask AI can explain evidence from the active run but does not perform dataset arithmetic.

| Area | Typical LLM CSV wrapper | DataPilot AI |
| --- | --- | --- |
| Computation | Estimates totals from sampled rows or prompt context | Computes metrics with Python and DuckDB over the ingested data |
| Multiple tables | May join raw tables without checking their grain | Profiles relationships, validates key coverage, and guards against fanout before aggregating |
| Data quality | Often hides parsing, duplicate, or exclusion decisions | Records cleaning, quarantine, reconciliation, and data-quality outputs |
| Natural-language queries | Can return unsupported columns or unverified numbers | Uses active schema validation, read-only SQL execution, and numeric claim checks |
| Outputs | Chat response | Reports, dashboards, spreadsheets, SQL, notebooks, and audit artifacts |

## Verified Olist Benchmark and Domain Coverage

The latest generated Olist run in this checkout passed its QA and reconciliation gates. It contains nine source tables and demonstrates multi-table analytics; metrics below retain the definitions reported by the run.

| Check | Generated-run result | Evidence or guardrail |
| --- | --- | --- |
| Source volume | `1,550,922` rows across nine Olist source tables | `analysis_summary.json` row-eligibility summary |
| Order model | Four checked joins from the order fact to customers, payments, reviews, and items | Join preparation and relationship validation prevent grain changes from silently inflating metrics |
| Order reconciliation | `99,441` raw orders → `98,207` eligible orders; `1,234` canceled or unavailable orders excluded | Canonical order reconciliation |
| Merchandise value | `R$ 13,494,400.74` net merchandise revenue | Canonical revenue registry; freight is reported separately |
| Customers | `94,868` distinct customer identities in the canonical metrics registry | The Olist domain output separately reports a `3.04%` repeat-purchase rate; its customer population is not the same as the canonical count |
| Complete-month revenue | November 2017: `R$ 1,003,862.14` | Monthly revenue registry marks the month complete |
| Trailing periods | September 2018 (last observed day 29) and October 2018 (last observed day 17) are flagged incomplete | Excluded from complete-period growth comparisons |
| Delivery and reviews | On-time/early average review: `4.29`; late-delivery average review: `2.57` | Olist domain KPI output; descriptive comparison |
| SQL safety | DDL and other non-read-only SQL are rejected | Read-only query validation; security tests include `DROP TABLE` inputs |
| Schema safety | A request for an unavailable metric such as profit margin is refused with `schema-validation` | Refusal happens before SQL generation when required fields are absent |

> **Metric note:** The figures above come from the current QA-passed generated run. Its source-row total, November value, and repeat-rate output differ from older README figures; the canonical customer count and Olist repeat-rate calculation also use different populations. See the generated run’s metric definitions before comparing those measures.

Designed for schema-driven analysis across these domains:

- **Retail and e-commerce**, including multi-table order and product data.
- **Multi-table star schemas**, with relationship and join-grain checks.
- **Finance and general ledger** data, including signed amounts.
- **SaaS billing and subscriptions**, including recurring-revenue and cohort measures when the input supports them.
- **Churn, HR, and healthcare** datasets, with domain-aware handling of rates and units.
- **Supply chain, operations, and surveys**, including mixed dates and free-text PII controls.

## Architecture and Deliverables

```text
Files / workbooks / relational tables
                 |
                 v
+-----------------------------------------------+
| Ingestion, format detection, and profiling    |
+-----------------------------------------------+
                 |
                 v
+-----------------------------------------------+
| Semantic profiler and relationship discovery |
| Key, grain, and M:N fanout checks             |
+-----------------------------------------------+
                 |
                 v
+-----------------------------------------------+
| Reconciliation, cleaning, quarantine, and PII |
+-----------------------------------------------+
                 |
                 v
+-----------------------------------------------+
| Deterministic Python + DuckDB analytics       |
+-----------------------------------------------+
                 |
          +------+--------------------+
          |                           |
          v                           v
+------------------------+  +----------------------------+
| 25+ report and audit   |  | Guardrailed Ask AI         |
| deliverable artifacts  |  | schema → read-only SQL     |
|                        |  | → verified numeric claims  |
+------------------------+  +----------------------------+
```

A completed run can produce more than 25 artifacts. Output availability depends on the input data and the enabled analysis stages.

| Group | Example outputs |
| --- | --- |
| Executive reports | `executive_insight_report.pdf`, `executive_summary.pdf`, `eda.pdf`, `business_report.docx`, and `executive_presentation.pptx` (12 slides in the latest generated Olist run) |
| Interactive dashboards | React web UI, offline `interactive_dashboard.html`, and formula-driven `excel_interactive_dashboard.xlsx` |
| BI handoff | `measures.dax`, `power_query_parameters.m`, and `powerbi_setup.md` |
| Audit and governance | `reconciliation_report.md`, `reconciliation_report.csv`, `cleaning_log.csv`, `data_issues_register.csv`, `data_dictionary.csv`, `kpi_definitions.csv`, and `Privacy_&_PII_Audit.csv` |
| Reproducibility | `analysis_queries.sql`, `analysis_notebook.ipynb`, `metrics_registry.json`, and `00_README_deliverables_index.md` |

## Prerequisites and Installation

- Python 3.12 (the Docker runtime is based on Python 3.12).
- Node.js and npm to build or run the React frontend.
- Docker for container builds and the included Compose profiles.

### Clone and install

```powershell
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For a Bash shell:

```bash
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

`.env.example` contains optional configuration defaults. Add provider credentials to your local `.env` only when enabling a hosted integration; `.env` is ignored by Git.

### Build the frontend

```powershell
cd frontend
npm install
npm run build
cd ..
```

### Run locally

To serve the built UI and API from the same origin, build the frontend and run the API on the Hugging Face/Docker port:

```powershell
uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860`.

For frontend development, Vite listens on port `5173` and proxies `/api` to `http://127.0.0.1:8787` by default. Run the API and Vite in separate terminals:

```powershell
# Terminal 1, from the repository root
uvicorn agent.api:app --host 127.0.0.1 --port 8787

# Terminal 2
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`.

### CLI batch mode

`main.py` accepts an input directory and an output directory. Replace the input path with a directory containing supported tabular files; use a fresh output directory because a run clears stale deliverables in its target directory.

```powershell
python main.py --input-dir "<existing-input-directory>" --output-dir "outputs/<new-run-directory>"
```

To exercise the synthetic-data self-test instead:

```powershell
python main.py --self-test
```

### Docker

Build and run the image on port `7860`:

```powershell
docker build -t datapilot-ai .
docker run --rm -p 7860:7860 --env-file .env datapilot-ai
```

The root `docker-compose.yml` publishes port `8000` by default:

```powershell
docker compose up --build
```

Open `http://127.0.0.1:8000` when using the root Compose file.

### Cloud deployment profiles

- **Google Cloud Run:** run `deploy/deploy-cloud-run.ps1` with the required `ProjectId` and `Region` parameters. The script builds the image and applies `deploy/cloud-run.yaml`.
- **Oracle Cloud Infrastructure:** `docker compose -f deploy/docker-compose.oracle-free.yml up --build -d` starts the host-network profile; the API binds to loopback on port `7860`.
- **Render:** create a Blueprint from `render.yaml`. Set `DATAPILOT_WEB_AUTH_USER` and `DATAPILOT_WEB_AUTH_PASSWORD_HASH` in the service configuration; the free profile uses local ephemeral storage.

## Usage Examples and Guardrailed Ask AI

Example questions for an Olist run:

- “What was net merchandise revenue by complete month?”
- “Compare average review scores for on-time and late deliveries.”
- “Show eligible orders by customer state using the orders and customers tables.”

Ask AI validates requested fields against the active run before generating SQL. It executes read-only queries against allowed data, rejects schema-incompatible questions, and verifies numeric claims against query results. The numeric verifier handles decimal and currency formatting; the model explains returned evidence but does not calculate it.

The shared Ask AI routing budget is `60` seconds by default. Provider attempts follow the configured order and fail over when a provider is unavailable; when no configured provider can answer, the deterministic DuckDB planner is used where the question can be answered from verified run data. SQL mutations such as `DROP TABLE` are rejected.

## Environment Variables and Configuration

All variables below are documented in `.env.example`. They are optional unless a row says they are needed for a selected provider or integration. Keep credential values out of source control; this README documents variable names and template defaults only.

| Variable(s) | Purpose | Template default/example | Required? |
| --- | --- | --- | --- |
| `VITE_API_URL` | Override the API target used by the Vite development proxy | Blank; Vite defaults to `http://127.0.0.1:8787` | Optional |
| `DATAPILOT_CORS_ORIGINS` | Allowed browser origins for the API | `http://127.0.0.1:5173,http://localhost:5173` | Optional |
| `LLM_PROVIDER` | Select the general LLM provider | `disabled` | Optional |
| `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | Model and request behavior | `gemini-3.8-flash`; `30`; `2` | Optional |
| `LLM_BASE_URL`, `LLM_API_KEY` | Base URL and credential for a compatible provider | `http://localhost:11434/v1`; template uses a local placeholder | Conditional on selected provider |
| `LLM_PROVIDER_ORDER` | General LLM provider failover order | Blank; built-in order is used | Optional |
| `LLM_RATE_LIMIT_COOLDOWN_SECONDS` | Cooldown after provider rate limiting | `60` | Optional |
| `ASK_AI_TOTAL_BUDGET_SECONDS` | Shared Ask AI provider-routing budget | `60` | Optional |
| `ASK_AI_PROVIDER_ORDER` | Provider order for Ask AI routing | `gemini,cloudflare,openrouter,freellmapi,groq,ollama,nvidia` | Optional |
| `OPENAI_API_KEY`, `OPENAI_API_KEYS`, `OPENAI_API_KEY_1`–`OPENAI_API_KEY_3`, `OPENAI_MODELS` | OpenAI credentials, key rotation, and model list | Credentials and model list are blank | Conditional on OpenAI use |
| `ANTHROPIC_API_KEY` | Anthropic credential | Blank | Conditional on Anthropic use |
| `GEMINI_API_KEY`, `GEMINI_API_KEYS`, `GEMINI_API_KEY_1`–`GEMINI_API_KEY_3`, `GEMINI_MODELS` | Gemini credentials, key rotation, and model list | Credentials blank; models `gemini-3.8-flash,gemini-3.5-flash-lite` | Conditional on Gemini use |
| `GROQ_API_KEY`, `GROQ_API_KEYS`, `GROQ_API_KEY_1`–`GROQ_API_KEY_3`, `GROQ_MODELS` | Groq credentials, key rotation, and model list | Credentials blank; models `openai/gpt-oss-20b,qwen/qwen3.8-27b` | Conditional on Groq use |
| `GROQ_MODEL`, `GROQ_BASE_URL` | Groq model and API base URL | `openai/gpt-oss-20b`; `https://api.groq.com/openai/v1` | Optional |
| `OPENROUTER_API_KEYS`, `OPENROUTER_API_KEY_1`–`OPENROUTER_API_KEY_3`, `OPENROUTER_MODELS` | OpenRouter credentials, key rotation, and model list | Credentials blank; model `@preset/free-stack` | Conditional on OpenRouter use |
| `OPENROUTER_MODEL` | OpenRouter model selection | `@preset/free-stack` | Optional |
| `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL` | NVIDIA NIM credential, endpoint, and model | Credential blank; `https://integrate.api.nvidia.com/v1`; `nvidia/llama-3.3-nemotron-super-49b-v1` | Conditional on NVIDIA use |
| `FREELLMAPI_API_KEY`, `FREELLMAPI_API_KEYS`, `FREELLMAPI_MODELS`, `FREELLMAPI_BASE_URL`, `FREELLMAPI_MODEL` | FreeLLMAPI credentials, key rotation, endpoint, and model | Credentials and model list blank; `https://api.freellmapi.com/v1`; `auto:fastest` | Conditional on FreeLLMAPI use |
| `CLOUDFLARE_MODEL` | Cloudflare model selection | `@cf/meta/llama-3.1-8b-instruct-fast` | Conditional on Cloudflare use |
| `OLLAMA_CHAT_BASE_URL`, `OLLAMA_CHAT_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Local Ollama endpoints and models for the general and Ask AI routers | `http://127.0.0.1:11434`; `qwen2.5:3b`; `http://localhost:11434`; `qwen2.5:3b` | Conditional on Ollama use |
| `LARGE_FILE_THRESHOLD_MB` | Large-file processing threshold | `64` | Optional |
| `DUCKDB_MEMORY_LIMIT`, `DUCKDB_TEMP_DIRECTORY` | DuckDB memory limit and spill directory | `2GB`; `work/duckdb_tmp` | Optional |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `EMAIL_FROM` | SMTP delivery settings | `smtp.gmail.com`; `587`; remaining fields blank | Conditional on email delivery |
| `GOOGLE_DRIVE_CLIENT_SECRETS`, `GOOGLE_DRIVE_TOKEN` | Google Drive OAuth file locations | `credentials.json`; `token.json` | Conditional on Drive delivery |

Batch analytics and report generation do not require LLM credentials. Ask AI can use the configured `freellmapi`, Gemini, NVIDIA, Groq, OpenRouter, and Ollama providers (the template also includes Cloudflare and other optional providers); the deterministic DuckDB fallback does not call an LLM.

## Repository Structure

```text
datapilot-ai/
├── agent/                 # API, analytics orchestration, Ask AI, and domain logic
├── dashboard/             # Standalone dashboard entry page
├── datapilot/             # Pipeline package namespace
├── deploy/                # Cloud Run, OCI Compose, and Render Caddy configuration
├── docs/                   # Analysis standards, demo guide, and image assets
├── frontend/               # React + TypeScript + Vite application
├── src/                    # Ingestion, transformations, analytics, and reporting
├── tests/                  # Pytest unit, integration, and end-to-end coverage
├── tools/                  # Project utilities
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── main.py                 # Batch pipeline entry point
├── pytest.ini
├── requirements.txt
├── requirements-lock.txt
├── render.yaml
└── README.md
```

`pyproject.toml` and a root `LICENSE` file are not present in the current repository. Python dependencies are declared in `requirements.txt`.

## Verification

Run the Python test suite from the repository root:

```powershell
.\.venv\Scripts\pytest.exe -n auto -rs --strict-markers
```

Run the frontend tests and production build from `frontend/`:

```powershell
npm test
npm run build
```

## Contributing

Open an issue or pull request with a concise description, a reproducible example, and the expected behavior. Keep analytics deterministic, preserve schema and privacy guardrails, and run the relevant Python tests or frontend checks for changes.

## License

No root `LICENSE` file is present, so this repository does not currently declare a license. The badge above reports that repository state; it does not imply a license grant.
