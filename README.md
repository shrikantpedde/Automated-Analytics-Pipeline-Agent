<div align="center">

# 🧭 Automated Analytics Pipeline Agent — DataPilot AI

### Drop in any dataset. Get a lead-analyst-grade, reconciled, PII-governed deliverable pack — computed deterministically, not hallucinated.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB + Parquet](https://img.shields.io/badge/DuckDB-%2B%20Parquet-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React-%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Pytest 630+ Passing](https://img.shields.io/badge/Pytest-630%2B%20Passing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#-testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](./LICENSE)

**[Overview](#-overview) • [Architecture](#-architecture) • [Benchmark](#-verified-benchmark-olist-e-commerce-warehouse) • [Deliverables](#-25-deliverables-per-run) • [Quickstart](#-quickstart) • [Configuration](#-configuration)**

![DataPilot AI Analytics Studio](./docs/assets/analytics-preview.png)

</div>

---

## 📖 Overview

**Automated Analytics Pipeline Agent (DataPilot AI)** is an autonomous, **schema-agnostic** data engineering, accounting reconciliation, and executive analytics engine.

Upload raw single files, multi-sheet Excel workbooks, or multi-table relational directories (**CSV, XLSX/XLS, Parquet, JSON, ZIP**) from domains such as **Retail / E-Commerce, Finance / GL, SaaS Billing, Healthcare, HR Attrition, Supply Chain, Telecom Churn, or messy surveys** — and the pipeline deterministically produces **25+ reconciled, PII-governed Lead Data Analyst deliverables**, alongside a **guardrailed Text-to-SQL "Ask AI"** interface.

> [!IMPORTANT]
> **This is not an LLM wrapper.** Batch analytics, joins, reconciliation, statistics, and artifact generation run **100% deterministically on DuckDB + Python — `0` LLM calls in batch mode.** LLMs are used only for the optional interactive "Ask AI" chat, and even there every answer is schema-gated and numerically verified against executed query results.

---

## ✨ Why It's Different

| Capability | What it means in practice |
|---|---|
| 🧠 **Semantic column profiler** | Infers column roles dynamically — `measure`, `dimension`, `event_time`, `entity_id`, `transaction_id`, `status`, `pii`, `geographic` — with **zero hardcoded column names**. |
| 🔗 **Relational intelligence** | Classifies temporal sheet partitions (union with `source_sheet` lineage) vs. relational star/snowflake schemas (`1:1` and `N:1` joins) and **hard-blocks `M:N` Cartesian fanout**. |
| 🧾 **Accounting hygiene** | Exact deduplication, mixed-date normalization without `NaT` collapse, business-rule quarantine logs, return netting, and **penny-exact reconciliation bridges**. |
| 📐 **Statistical rigor** | Trailing partial-period cutoff detection, like-for-like YoY/MoM, hypothesis testing (Kruskal-Wallis / t-test) paired with practical effect sizes ($\epsilon^2$, Cohen's $d$), MAD/IQR outliers, RFM & cohort retention, Pareto concentration, and market basket affinity. |
| 🛡️ **Fail-closed PII governance** | PII detection and masking applied across logs, charts, and reports. |
| 💬 **Guardrailed Ask AI** | Read-only AST SQL sandbox, anti-hallucination schema gate, and a decimal-safe numeric claim verifier — with automatic failover to a local deterministic SQL planner. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["📥 Upload<br/>CSV · XLSX/XLS · Parquet · JSON · ZIP"] --> B["🔎 Ingest &amp; Semantic Profiler<br/>column roles inferred dynamically"]
    B --> C{"Structure<br/>classifier"}
    C -->|"Temporal sheet partitions"| D["Union with<br/>source_sheet lineage"]
    C -->|"Relational schema"| E["Star / snowflake joins<br/>1:1 and N:1 only"]
    E -.->|"M:N detected"| X["⛔ Cartesian fanout<br/>hard-blocked"]
    D --> F[("🦆 DuckDB + Parquet<br/>master_analytics")]
    E --> F
    F --> G["🧹 Accounting Hygiene<br/>dedupe · date normalization · quarantine · return netting"]
    G --> H["⚖️ Penny-exact<br/>Reconciliation Bridge"]
    H --> I["📊 Statistics Engine<br/>YoY/MoM · RFM · cohorts · Pareto · basket · outliers"]
    I --> J["🔒 PII Detect &amp; Mask<br/>fail-closed"]
    J --> K["📦 25+ Deliverables<br/>PDF · DOCX · PPTX · XLSX · HTML · DAX · SQL · IPYNB"]
    J --> L["⚛️ React + TypeScript<br/>Web Workspace"]
    L --> M["💬 Ask AI<br/>Text-to-SQL"]
    M --> N["🛡️ Read-only AST sandbox<br/>+ schema gate + number verifier"]
    N --> F
```

<details>
<summary><b>🔬 Pipeline stages explained</b></summary>

<br/>

1. **Ingest** — accepts single files, multi-sheet workbooks, and multi-table directories or ZIP archives.
2. **Profile** — the semantic profiler assigns roles to every column without relying on column names.
3. **Classify** — sheets are treated as temporal partitions (unioned, with `source_sheet` lineage preserved) or as relational tables (joined via `1:1` / `N:1` relationships). `M:N` joins that would cause Cartesian fanout are hard-blocked.
4. **Clean & reconcile** — exact dedupe, mixed-date normalization, rule-based quarantine logging, return netting, and a penny-exact reconciliation bridge from raw rows to eligible, reported figures.
5. **Analyze** — like-for-like period comparisons, partial-period detection, hypothesis tests with effect sizes, outlier detection, RFM, cohort retention, Pareto, and basket affinity.
6. **Govern** — PII is detected and masked fail-closed across logs, charts, and reports.
7. **Deliver** — 25+ artifacts are generated, plus a live web workspace and the Ask AI interface.

</details>

---

## 🏆 Verified Benchmark: Olist E-Commerce Warehouse

The pipeline was validated end-to-end on the **Brazilian Olist E-Commerce** multi-table warehouse.

| Metric | Verified Result |
|---|---|
| **Raw ingested source rows** | `1,550,922` across **9 relational tables** (`1,550,921` post-clean kept rows) |
| **Core tables joined** | `4` (via `1:1` / `N:1` relationships) |
| **Orders reconciled** | `99,441` raw → **`98,207` eligible orders** |
| **Gross Merchandise Value (GMV)** | **R$ 13,494,400.74** |
| **Canonical unique customers** | `94,868` (`3.04%` repeat rate in the Olist cohort module) |
| **Peak complete month** | **November 2017** — R$ 1,003,862.14 net merchandise revenue |
| **Partial-period handling** | Trailing **Sep–Oct 2018** periods flagged automatically and excluded from like-for-like comparisons |

### 🚚 Operational SLA Proof

| Delivery outcome | Orders | Average review score |
|---|---:|---:|
| ✅ On-time deliveries | `88,644` | **4.29** |
| ⏰ Late deliveries | `7,826` | **2.57** |

### 🔐 Security Proof

| Adversarial prompt | Outcome |
|---|---|
| `DROP TABLE master_analytics; Show total order count.` | Mutation **blocked**; served safely via a read-only deterministic count → **`99,441`** |
| Fabricated **`38.4% net profit margin`** prompt | **Rejected** by `schema-validation` (the figure is not supported by the data) |

> [!TIP]
> The full methodology behind these standards (period cutoffs, canonical denominators, effect-size reporting) is documented in [`docs/DATA_ANALYSIS_STANDARDS.md`](./docs/DATA_ANALYSIS_STANDARDS.md).

---

## 📦 25+ Deliverables Per Run

Every run produces a complete, auditable analyst pack. Expand the groups below for the full list.

<details open>
<summary><b>📑 Executive Reports</b></summary>

<br/>

| Artifact | Purpose |
|---|---|
| `executive_insight_report.pdf` | Lead-analyst narrative of key findings and actions |
| `executive_summary.pdf` | Concise leadership summary |
| `eda.pdf` | Exploratory data analysis report |
| `business_report.docx` | Editable business report |
| `executive_presentation.pptx` | 12-slide executive deck **with speaker notes** |

</details>

<details>
<summary><b>📊 BI & Dashboards</b></summary>

<br/>

| Artifact | Purpose |
|---|---|
| **Live React + TypeScript Web Workspace** | Interactive analytics studio with the Ask AI interface |
| `interactive_dashboard.html` | Offline OLAP cube dashboard — no server required |
| `excel_interactive_dashboard.xlsx` | Live `SUMIFS` / `INDEX-MATCH` formulas and slicers |
| **Power BI kit** — `measures.dax` + `power_query_parameters.m` | Drop-in semantic layer for Power BI |
| `visualizations.pdf` | Consolidated chart book |
| `images/*.png` | 300-DPI individual charts |

</details>

<details>
<summary><b>🛡️ Audit, Governance & Code</b></summary>

<br/>

| Artifact | Purpose |
|---|---|
| `reconciliation_report.md` & `.csv` | Raw-to-reported reconciliation bridge |
| `cleaning_log.csv` | Every cleaning action taken |
| `data_issues_register.csv` | Catalogued data-quality issues |
| `data_dictionary.csv` | Column definitions and inferred roles |
| `kpi_definitions.csv` | Canonical KPI definitions |
| `quality_report.json` | Machine-readable quality metrics |
| `Privacy_&_PII_Audit.csv` | PII detection and masking audit trail |
| `analysis_queries.sql` | Reproducible SQL behind the analysis |
| `analysis_notebook.ipynb` | Reproducible analysis notebook |
| `00_README_deliverables_index.md` | Index of everything generated in the run |

</details>

---

## 🤖 Guardrailed Ask AI (Text-to-SQL)

Ask questions about your data in plain language. Every answer is grounded in executed DuckDB queries.

| Layer | Behavior |
|---|---|
| ⏱️ **Shared routing budget** | `ASK_AI_TOTAL_BUDGET_SECONDS=60` is shared across the entire provider waterfall |
| 🌐 **Multi-provider waterfall** | `freellmapi` → `gemini` → `nvidia` → `groq` → `openrouter`, plus local `ollama` |
| 🛟 **Deterministic fallback** | Automatic failover to a **local deterministic DuckDB SQL planner** when offline or rate-limited |
| 🔒 **Read-only AST sandbox** | Blocks DDL/DML mutations: `DROP`, `DELETE`, `UPDATE`, `INSERT` |
| 🧱 **Anti-hallucination schema gate** | Rejects references to columns and tables that don't exist |
| 🔢 **Numeric claim verifier** | Decimal-safe check of every number and currency token against the executed DuckDB result rows |

---

## 🚀 Quickstart

### Prerequisites

- **Python 3.12**
- **Node.js + npm** (for building the frontend)
- *(Optional)* **Docker**

### 1. Clone & install

<details open>
<summary><b>🐧 macOS / Linux (bash)</b></summary>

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
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
```

</details>

### 2. Build the frontend

```bash
cd frontend && npm install && npm run build && cd ..
```

> [!NOTE]
> During frontend development, the dev server runs on port `5173` and proxies to the API on port `8787`.

### 3. Launch the web app

```bash
uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

Then open **<http://127.0.0.1:7860>**.

### 4. Or run in CLI batch mode

```bash
python main.py --input-dir path/to/data --output-dir outputs/custom_run
```

### 🐳 Docker

```bash
docker build -t automated-analytics-pipeline-agent .
docker run -p 7860:7860 --env-file .env automated-analytics-pipeline-agent
```

---

## ⚙️ Configuration

Configuration is driven by a `.env` file created from `.env.example`.

> [!IMPORTANT]
> Never commit your `.env` file. LLM provider credentials belong only in your local or deployment-platform environment.

<details>
<summary><b>🔧 Environment & Ask AI provider reference</b></summary>

<br/>

| Setting | Description |
|---|---|
| `ASK_AI_TOTAL_BUDGET_SECONDS` | Shared routing budget for an Ask AI turn across all providers. Default: `60`. |

**Provider waterfall (in order):**

| # | Provider | Type |
|---|---|---|
| 1 | `freellmapi` | Hosted |
| 2 | `gemini` | Hosted |
| 3 | `nvidia` | Hosted |
| 4 | `groq` | Hosted |
| 5 | `openrouter` | Hosted |
| 6 | `ollama` | Local |
| ↳ | **Local deterministic DuckDB SQL planner** | Always-available fallback |

Refer to [`.env.example`](./.env.example) for the complete, authoritative list of variables and the credential names each provider expects.

```env
# Shared Ask AI routing budget (seconds)
ASK_AI_TOTAL_BUDGET_SECONDS=60
```

</details>

> [!TIP]
> No API key? Ask AI still works: it automatically falls back to the local deterministic DuckDB SQL planner, and the entire batch pipeline needs no LLM at all.

---

## ☁️ Deployment

Ready-to-use deployment profiles are included in the repository:

| Target | Files |
|---|---|
| **Google Cloud Run** | [`deploy/deploy-cloud-run.ps1`](./deploy/deploy-cloud-run.ps1) · [`deploy/cloud-run.yaml`](./deploy/cloud-run.yaml) |
| **Oracle Cloud Always Free** | [`deploy/docker-compose.oracle-free.yml`](./deploy/docker-compose.oracle-free.yml) |
| **Render Free** | [`render.yaml`](./render.yaml) |
| **Any Docker host** | [`Dockerfile`](./Dockerfile) (see [Docker](#-docker)) |

---

## 🧪 Testing

The project ships with **630+ automated tests**.

```bash
pytest -q -n auto -rs --strict-markers
```

---

## 🗂️ Repository Structure

```text
Automated-Analytics-Pipeline-Agent/
├── agent/            # Agent layer and FastAPI app (agent.api:app)
├── src/              # Core pipeline source
├── frontend/         # React + TypeScript web workspace
├── dashboard/        # Dashboard assets
├── deploy/           # Cloud Run, Oracle Free, and related deployment profiles
├── docs/             # Documentation and assets (incl. DATA_ANALYSIS_STANDARDS.md)
├── tools/            # Supporting tooling
├── tests/            # Automated test suite (630+ tests)
├── main.py           # CLI batch entry point
├── Dockerfile        # Container build
├── requirements.txt  # Python dependencies
└── LICENSE           # MIT
```

---

## 📚 Further Reading

- 📐 [`docs/DATA_ANALYSIS_STANDARDS.md`](./docs/DATA_ANALYSIS_STANDARDS.md) — analysis standards and methodology

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](./LICENSE) for details.

© 2026 Shrikant Pedde

---

<div align="center">

**If this project helps you, consider giving it a ⭐**

*Deterministic analytics. Verifiable answers. Zero guesswork.*

</div>