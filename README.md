<div align="center">

# DataPilot AI — Automated Analytics Pipeline Agent

**Local-first, fail-closed automated analytics workbench and AI copilot built on DuckDB, Python, FastAPI, and React.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![React + TypeScript](https://img.shields.io/badge/React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tests: 998 Passing](https://img.shields.io/badge/Tests-998%20Passing-22c55e)](#deliverables--testing)
[![CI Status](https://img.shields.io/github/actions/workflow/status/shrikantpedde/Automated-Analytics-Pipeline-Agent/tests.yml?branch=main&label=CI%20Status)](https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](./LICENSE)

[Overview](#executive-overview--verified-benchmarks) · [Architecture](#system-architecture) · [Capabilities](#core-capabilities) · [Known Limits](#known-limitations--verified-scope) · [Structure](#project-structure) · [Quickstart](#quickstart) · [Deliverables & Testing](#deliverables--testing)

</div>

---

## Executive Overview & Verified Benchmarks

**DataPilot AI** is a local-first, fail-closed corporate analytics workbench for single-user laptops that transforms raw single-table exports or multi-table relational datasets (`CSV`, `XLSX/XLS`, `Parquet`, `JSON/JSONL`, `TSV`, SQLite, archives) into reconciled executive insight reports, interactive dashboards, reproducible DuckDB SQL, and grounded natural-language Q&A—with **zero LLM arithmetic**.

Every KPI, statistical hypothesis test, geospatial calculation, cohort retention matrix, and cross-table reconciliation is executed deterministically in **DuckDB and Python**, while LLMs serve strictly as semantic planners, query proposers, and grounded narrative synthesizers—surfacing ambiguities and asking for business definitions rather than silently guessing.

### Performance & Reliability Scorecard

| Dimension | Verified Result (15.27 GB Windows 11 Laptop / Ubuntu CI) |
| :--- | :--- |
| **Olist 9-Table (`126.19 MB`) Execution** | **45.06s** (`728.71 MB` peak RSS, `0.0 MB` DuckDB spill, `80.4%` sys RAM) at `threads=2`; **27.57s** (`774.16 MB` peak RSS) under live `508MB` low-RAM DuckDB reserve (`0.0` oracle variance: `13,494,400.74 BRL`, `98,207` eligible orders) |
| **Synthetic 4-Table (`524.81 MB`) Scaling** | **126.79s** at `threads=2` (**2,835.57 MB** transient export RSS peak, **422.41 MB** DuckDB disk spill, **85.7%** peak sys RAM, `0.0` oracle variance on `526,460,000.0 USD` / `1,078,000` orders; vs `133.56s` / `92.6%` RAM at `threads=4`) |
| **Local Ollama (`qwen2.5:3b`) Ask AI** | RAM-gated automatic warmup (`>= 5.5 GB` free RAM required; `OLLAMA_RESIDENT_RESERVE_MB = 2250`); **2.75s–8.08s** warm live answers with grounded numeric checks, mixed-currency segregation, prompt-injection resistance, and deterministic DuckDB failover |
| **Enterprise Trap & Business Controls** | Fail-closed checks for ambiguous `DD/MM` dates (`AMBIGUOUS_DATE_FORMAT`), SCD Type 2 current-only snapshot isolation, uncached Excel formulas (`UNCACHED_EXCEL_FORMULAS`) & inline subtotals (`rows_excluded` oracle match), UTF-8-BOM Hindi & CP1252 readback, cryptic ERP labeling (`Requires Data Dictionary`), and `Apr–Mar` Fiscal Year / accounting basis propagation |
| **Cross-Format QA & Automated Tests** | **6-format mixed-currency & unit QA gate** (`.pptx`, `.pdf`, `.docx`, `.md`, `.html`, `.xlsx`), programmatic PPTX bounding-box + text-overflow QA, **998 passed / 1 skipped** (`22` third-party warnings, `176.45s`), and passing Vite/TypeScript build (`4.34s`) |

<details>
<summary><strong>Interactive Workspace Walkthrough (4-Step Flow)</strong></summary>

1. **Multi-Format Ingestion:** Queue single files, multi-sheet Excel workbooks, or multi-table folders/archives (`./docs/assets/workflow-01-upload.png`).
2. **Reconciled Overview:** Inspect quality gates, retention, join health, and canonical KPIs (`./docs/assets/workflow-02-pipeline-overview.png`).
3. **Data Model & DuckDB SQL:** Verify table grain, relationship cardinality, and deterministic SQL (`./docs/assets/workflow-03-insights-model.png`).
4. **Deliverables & Ask AI:** Download executive artifacts and query the active run via streamed Ask AI (`./docs/assets/workflow-04-deliverables-ask-ai.png`).

</details>

---

## System Architecture

```mermaid
flowchart LR
  A["Multi-Format Ingestion\n(CSV, Excel, Parquet, JSON)"] --> B["DuckDB Relational Engine\n& Governance / PII Masking"]
  B --> C["LLM Semantic Plan &\nStatistical / Enrichment Analyzers\n(Haversine Geo, TF-IDF Text Mining,\nCash Reconciliation)"]
  C --> D["Consolidated Deliverables\n(executive_insight_report.pdf,\nquality_report.pdf, Excel, Parquet, SQL)"]
  C --> E["SSE Ask AI\n(7-Provider Hedged Router,\nIntent Routing, Currency Guard)"]
  E -.->|"Read-Only Verified SQL"| B
```

---

## Core Capabilities

- **Domain-Agnostic Semantic Layer (`semantic_plan.json`) & Deterministic DuckDB KPIs**
  - Automatically infers industry context, primary entity grain, lifecycle status exclusions (`canceled`, `unavailable`, `void`), and semantic geographic hierarchies (`country`, `state_province`, `city`, `postal_code`, `lat_lng`—never mislabeling state codes as countries).
  - Generates and executes dataset-specific SQL KPIs and deep-dive queries in DuckDB, registering every validated result in `metrics_registry.json`.

- **7-Provider Multi-LLM Router (`Groq`, `Gemini`, `Cloudflare`, `OpenRouter`, `Nemotron`, `FreeLLMAPI`, `Ollama`)**
  - **Health & Circuit Breakers:** Tracks per-provider EWMA latency and status (`HEALTHY`, `DEGRADED`, `OPEN`), runs a 300ms startup/periodic `Ollama` health probe, and trips a **120s cooldown circuit breaker** on `429`, `5xx`, connect errors, or timeouts.
  - **Hedged Parallel Racing & Intent Classification:** Routes greetings (`GREETING_OR_HELP`) and registry lookups (`METADATA_OR_REGISTRY_LOOKUP`) in `<1.5s` without touching DuckDB; races SQL/planning tiers concurrently after a `2.5s` hedge delay with an `8s` per-provider cap.
  - **1-Shot SQL Self-Repair:** Intercepts markdown wrappers or `DESCRIBE`/`SHOW` introspection outputs locally and feeds DuckDB `BinderException`/`CatalogException` diagnostics + schema metadata back for `<1s` automatic SQL repair.

- **Statistical & Enrichment Analyzers**
  - **Geospatial Haversine Enrichment:** Auto-detects coordinate or postal centroid pairs to compute `distance_km` and test statistical correlation/feature importance against freight cost, transit time, and SLA breaches.
  - **Free-Text & Ticket Mining:** Preserves non-identifier text fields (`>25` avg chars, `>=50` non-null rows) even with high null rates, applying scrubbed TF-IDF n-gram extraction and LLM root-cause clustering segmented by low vs. high outcomes.
  - **Cross-Table Ledger Reconciliation:** Audits monetary variance and orphan keys across related financial tables (e.g., item `price + freight` vs. `payment_value`).
  - **Temporal Anomaly Root-Cause Audit:** Pinpoints failing chronology column pairs in `invalid_timestamp_flags.csv` / `future_date_flags.csv` and verifies negative duration exclusions.

- **6-Format QA Gate, PII Protection & Hallucination Guardrails**
  - **Fail-Closed PII Protection:** Detects direct PII (`email`, `phone`, `name`, `ssn`, `address`) and embedded text patterns across all outputs—halting export rather than shipping unmasked data and scrubbing `semantic_plan.json`, `quality_report.json`, `eda.json`, `analysis_summary.json`, `executive_summary.md`, Excel, charts, PDFs, and LLM prompts.
  - **Strict SQL Sandbox & Cross-Format Currency Lock:** AST/read-only validation permits single `SELECT`/`WITH` statements over active run tables only; QA Gate verifies identical values, units, and mixed-currency partitions across `kpi_definitions.csv`, `metrics_registry.json`, `.xlsx`, `.pptx`, `.pdf`, `.docx`, `.md`, and `.html`.

---

## Known Limitations & Verified Scope

- **Single-User Laptop Memory Ceiling (`~500 MB`):** Proven safe multi-table dataset ceiling on a `15.27 GB` Windows laptop is **~500 MB** (`524.81 MB` synthetic benchmark peaked transiently at `2,835.57 MB` RSS during full-table Parquet/CSV export handoff), **not 2 GB**. Avoid running multi-GB inputs or simultaneous heavy DuckDB queries + local Ollama warmup below `5.5 GB` free RAM.
- **Business Definitions & Cryptic ERP Schemas:** Datasets with cryptic headers (`Z_AMT_04`, `KUNNR`, `fld_k9`) refuse to guess business domains (`unclassified_numeric` / `Requires Data Dictionary`) and require uploading or entering a **Data Dictionary / Business Definitions** (`fiscal_year_start_month`, `accounting_basis`, `ambiguous_date_order`, `currency_override`, `column_mappings`).
- **Header-Only Currency Symbols & Currency Glyphs:** `source_currency_text()` intentionally strips bare currency symbols (`€`, `$`, `£`, `R$`) from `.pptx`, `.pdf`, and `.md` prose; when currency appears only inside a column header (e.g., `Umsatz_€` with plain numeric values and no `currency` column / cell symbol / `currency_override`), narrative outputs treat values as currency-neutral unless `currency_override` or explicit values are supplied.
- **Visual PPTX Inspection:** Programmatic geometry QA verifies slide bounding-box overlaps, out-of-bounds clips, and estimated wrapped-text height overflow (`0` overlaps/overflows on tested decks); rasterized PNG visual inspection (`soffice` / `pdftoppm`) is **`NOT VERIFIED`** in this environment because neither binary is installed.
- **Cloud LLMs & Dependencies:** Mocked cloud HTTP failover (`ReadTimeout`, `429`, `500`, `401`) and live local Ollama (`qwen2.5:3b`) are verified; live external cloud API keys are **`NOT VERIFIED`** when excluded cleanly from environment. CI and lockfile audits retain `--ignore-vuln CVE-2026-137940` (`pillow 13.0.0`) solely until an upstream patched Pillow release ships.
- **Legacy Domain Adapter:** Hardcoded runtime branches in generic core modules were centralized into [`agent/domains/legacy_olist_adapter.py`](agent/domains/legacy_olist_adapter.py) (with `country_shares` fallback retained alongside canonical `geo_shares` for backward compatibility with prior saved runs).

---

## Project Structure

```text
.
├── main.py                        # CLI batch orchestrator & --self-test oracle runner
├── requirements.txt               # Core Python dependencies (DuckDB, FastAPI, Scikit-Learn, ReportLab)
├── agent/                         # Core backend engine, FastAPI API, routing, governance & packaging
│   ├── api.py                     # FastAPI endpoints & SSE /api/chat streaming backend
│   ├── multi_pipeline.py          # Multi-table ingestion, cleaning, N:1 join validation & orchestration
│   ├── semantic_plan.py           # Domain-agnostic semantic planner & DuckDB KPI/deep-dive executor
│   ├── enrichment_analytics.py    # Haversine geo, TF-IDF text mining, ledger & temporal analyzers
│   ├── llm_router.py              # 7-provider hedged router, circuit breakers & SQL sanitizer/repair
│   ├── governance.py              # Fail-closed PII detection/redaction, signoff & raw baseline hashing
│   ├── business_definitions.py    # Fiscal calendar, accounting basis, date order & Data Dictionary persistence
│   ├── scd2.py                    # SCD Type 2 effective-date & current-record snapshot filtering
│   ├── domains/                   # Domain plugins (olist_plugin.py & centralized legacy_olist_adapter.py)
│   └── analyst_package/           # Report, DOCX, PPTX, Excel dashboard, HTML, QA gate & metrics registry
├── src/                           # ETL, bronze/silver/gold transforms, marts, quality & visualizations
│   ├── analytics_guardrails.py    # Column classification, cutoff detection & derived-pair guards
│   ├── features.py                # RFM scoring & delivery driver permutation importance
│   ├── etl/ & silver/ & gold/     # Staged cleaning, Data Vault hashing & Hive Parquet partitioning
│   ├── marts/ & quality/          # Reusable analytics marts and quality assertions
│   └── reporting/ & visualization/# Legacy/shared Excel, report & diagnostic chart builders
├── frontend/                      # React 19 + TypeScript + Vite executive dashboard & Ask AI UI
│   ├── package.json               # Vite, Recharts, Tailwind CSS & Vitest setup
│   ├── src/                       # Components, dashboard views, API/SSE client & App.tsx
│   └── tests/                     # AskAiDrawer, ExecutiveDashboard & dashboard-engine Vitest suites
├── scripts/
│   └── verify_production_ready.py # Live end-to-end verification (Olist <45s, unseen INR SaaS, SSE /api/chat)
└── tests/                         # 999-item pytest suite (unit, integration, E2E archetypes, enterprise traps & QA)
```

---

## Quickstart

### 1. Environment Configuration

```bash
git clone https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git
cd Automated-Analytics-Pipeline-Agent
cp .env.example .env
```

Add any optional LLM provider keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, `CLOUDFLARE_*`, `FREELLMAPI_API_KEY`) to `.env`. Deterministic batch pipelines run with zero external keys; `.env` stays local and git-ignored.

### 2. Backend API (FastAPI + DuckDB)

<details open>
<summary><strong>macOS / Linux</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn agent.api:app --host 127.0.0.1 --port 8787
```

</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn agent.api:app --host 127.0.0.1 --port 8787
```

</details>

### 3. Frontend Workspace (React + TypeScript + Vite)

```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173` (Vite proxies `/api` requests directly to `127.0.0.1:8787`). For single-origin production serving, build the frontend and start Uvicorn on port `7860`:

```bash
npm --prefix frontend run build
uvicorn agent.api:app --host 127.0.0.1 --port 7860
```

### 4. CLI Batch Execution

```bash
# Run full pipeline on a folder of CSV/Excel/Parquet files
python main.py --input-dir path/to/data --output-dir outputs/custom_run

# Run synthetic end-to-end self-test with oracle checks
python main.py --self-test
```

---

## Deliverables & Testing

### Key Generated Artifacts

| Artifact | Purpose |
| :--- | :--- |
| `executive_insight_report.pdf` / `.md` | Executive report with reconciled metrics, grain-explicit recommendations, caveats, and charts |
| `quality_report.pdf` / `.json` | Consolidated data-quality scorecard, schema profile, EDA highlights, and cleaning audit |
| `interactive_dashboard.html` | Self-contained offline HTML dashboard with filters and drill-down views |
| `analysis_workbook.xlsx` | Multi-tab analyst workbook (KPIs, segments, RFM, cohorts, hypothesis tests, data dictionary) |
| `excel_interactive_dashboard.xlsx` | Live Excel `SUMIFS` dashboard backed by a compact period × dimension cube |
| `master_analytics.parquet` | Governed, PII-protected columnar analytics table for fast DuckDB querying |
| `analysis_queries.sql` | Portable DuckDB SQL reproducing headline KPIs, segment tables, and cohort metrics |
| `metrics_registry.json` | Single source of truth for headline metrics, currency lock, shares, and reconciliation proofs |
| `semantic_plan.json` | Dynamically inferred domain context, grain, geo hierarchy, custom KPIs, and deep-dive SQL |
| `Privacy_&_PII_Audit.csv` | Column-level PII detection methods, masking actions, and governance disclosures |

### Verification Commands

```bash
# Run the full backend test suite (unit, integration, security, E2E)
python -m pytest -q -n auto -rs --strict-markers

# Verify Python bytecode compilation
python -m compileall -q agent src main.py

# Build & test the React + TypeScript frontend
npm --prefix frontend run build
npm --prefix frontend test

# Run the live end-to-end production gate (with uvicorn running on port 8011)
python scripts/verify_production_ready.py --base-url http://127.0.0.1:8011
```

---

## License

Distributed under the MIT License. See [`LICENSE`](./LICENSE).
