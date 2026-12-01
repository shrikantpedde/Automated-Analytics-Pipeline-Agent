<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:0D9488,100:2563EB&height=200&section=header&text=Automated%20Analytics%20Pipeline%20Agent&fontSize=34&fontColor=ffffff&fontAlignY=38&desc=Schema-Agnostic%20Data%20Engineering%2C%20Reconciliation%20%26%20Executive%20BI%20Engine&descAlignY=58&descSize=15" width="100%" alt="Automated Analytics Pipeline Agent Banner" />

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://duckdb.org/"><img src="https://img.shields.io/badge/Engine-DuckDB%20%2B%20Parquet-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB + Parquet" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React + TypeScript" /></a>
  <a href="#-verification--test-suite"><img src="https://img.shields.io/badge/Pytest-650%20Tests%20Verified-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="650 Tests Verified" /></a>
</p>

<p align="center">
  <a href="#-why-this-is-not-another-chat-with-your-csv-wrapper">Why DataPilot</a> •
  <a href="#-end-to-end-architecture">Architecture</a> •
  <a href="#-complete-output-pack-25-deliverables">25+ Deliverables</a> •
  <a href="#-universal-dataset-coverage">Universal Domains</a> •
  <a href="#-quickstart--commands">Quickstart</a>
</p>

</div>

---

> [!IMPORTANT]
> **Deterministic Computation First, Natural Language Second:** Upload any raw single-file dataset, multi-sheet Excel workbook, or multi-table relational directory—across **Retail, Finance/GL, SaaS, Healthcare, HR, Supply Chain, Telecom Churn, or Messy Surveys**—and generate a fully reconciled, PII-governed **Lead Data Analyst deliverable suite** alongside a guardrailed **Text-to-SQL Q&A workspace** with **zero LLM calls in batch execution**.

---

## ⚡ Why This Is Not Another "Chat With Your CSV" Wrapper

Most AI analytics wrappers dump raw rows into an LLM prompt, hallucinate aggregations, double-count dirty joins, and crash past 50,000 rows. **Automated Analytics Pipeline Agent** isolates **100% deterministic DuckDB computation** from **AST-sandboxed natural-language querying**:

| Capability | ❌ Typical AI CSV Chatbots | ✅ Automated Analytics Pipeline Agent |
| :--- | :--- | :--- |
| **Core Math & Scale** | LLM guesses numbers from tiny row samples | **100% deterministic DuckDB + Python engine** (`0` LLM calls in batch) across 1M+ row datasets |
| **Multi-Sheet & Multi-Table** | Blindly concatenates or crashes on multiple files | Classifies **temporal partitions** (union with lineage) vs. **relational star/snowflake schemas** (`1:1` / `N:1` joins) and **hard-blocks `M:N` fanout** |
| **Accounting & Hygiene** | Ignores duplicates, cancellations, subtotals, and returns | Cross-sheet & within-sheet deduplication, quarantine logs, FIFO/latest-prior-sale return netting, and **penny-exact reconciliation bridges** |
| **Statistical Rigor** | Reports misleading trends on incomplete trailing months | Auto-detects **partial-period cutoffs**, runs like-for-like YoY/MoM, and pairs $p$-values with **effect sizes** ($\epsilon^2$, Cohen's $d$) |
| **Privacy & SQL Safety** | Leaks emails, phone numbers, and IDs into charts/prompts | **Fail-closed PII detection & masking** across sidecars, logs, charts, and reports; AST-validated read-only SQL sandbox |
| **Executive Outputs** | A single plain-text chat box | **25+ boardroom-ready artifacts**: PDF reports, 14-slide PPTX deck, formula-driven Excel dashboard, Power BI DAX/M kit, SQL, and Jupyter Notebook |

---

## 🏗️ End-to-End Architecture

```mermaid
flowchart TB
    A["📂 1. Universal Ingestion & Encoding Engine<br/>CSV (UTF-8/16, CP1252, Latin-1, GBK, Shift-JIS, Auto-Delimiter) • XLSX/XLS • Parquet • JSON • ZIP"]
    B["🧠 2. Semantic Profiler & Multi-Table Relationship Engine<br/>Dynamic Role Inference • Temporal Union vs. 1:1 / N:1 Relational Join • M:N Fanout Blocker"]
    C["🛡️ 3. Accounting Hygiene, Reconciliation & PII Governance<br/>Exact Dedup • Mixed-Date Parser • Business-Rule Quarantine • Return Netting • Fail-Closed PII"]
    D["⚙️ 4. Deterministic DuckDB Analytics & Statistical Engine (0 LLM Calls)<br/>Canonical KPIs • Partial-Period YoY/MoM • Kruskal-Wallis / t-test + Effect Size • RFM • Cohorts • Pareto"]
    E["📊 5A. 25+ Executive & BI Deliverables<br/>PDF & DOCX Reports • 14-Slide PPTX • Live React & Offline HTML • Formula Excel • Power BI Kit • SQL & IPYNB"]
    F["💬 5B. Guardrailed Ask AI (Text-to-SQL)<br/>Multi-Provider LLM Waterfall + Deterministic Fallback • Read-Only AST Sandbox • Numeric Claim Verifier"]

    A --> B --> C --> D
    D --> E
    D --> F

    style A fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    style B fill:#0f172a,stroke:#2dd4bf,stroke-width:2px,color:#f8fafc
    style C fill:#0f172a,stroke:#f59e0b,stroke-width:2px,color:#f8fafc
    style D fill:#0f172a,stroke:#10b981,stroke-width:2px,color:#f8fafc
    style E fill:#1e293b,stroke:#6366f1,stroke-width:2px,color:#f8fafc
    style F fill:#1e293b,stroke:#ec4899,stroke-width:2px,color:#f8fafc
```

---

## 🌐 Universal Dataset Coverage

The semantic profiler infers column roles (`measure`, `dimension`, `event_time`, `entity_id`, `transaction_id`, `status`, `pii`, `geographic`) dynamically—with **zero hardcoded column names** and **zero domain leakage**:

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🛒 Multi-Sheet Retail & E-Commerce</h3>
      <ul>
        <li>Unions overlapping temporal Excel sheets with <code>source_sheet</code> lineage and cross-sheet deduplication.</li>
        <li>Segregates non-merchandise charges (shipping, fees, manual adjustments) and matches customer+SKU returns.</li>
        <li>Generates RFM segmentation, cohort retention matrices, whale concentration, and market basket rules.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🗄️ Multi-Table Star & Snowflake Schemas</h3>
      <ul>
        <li>Discovers single and composite keys across separate CSV, Parquet, or Excel tables.</li>
        <li>Audits orphan foreign-key rates and join coverage percentages before merging.</li>
        <li>Validates <code>1:1</code> and <code>N:1</code> joins while hard-blocking <code>M:N</code> Cartesian fanout.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>💳 Finance, General Ledger & SaaS Billing</h3>
      <ul>
        <li>Preserves signed debits/credits and accounting negatives without corrupting ledger totals.</li>
        <li>Tracks MRR/ARR movements, expansion/contraction bridges, and net dollar retention without SKU assumptions.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🏥 Healthcare, HR, Churn & Dirty Surveys</h3>
      <ul>
        <li>Evaluates churn/attrition/clinical rates with strict non-monetary guards (never attaching currency symbols to counts, rates, or vitals).</li>
        <li>Normalizes mixed date formats (<code>YYYY-MM-DD</code>, <code>DD/MM/YYYY</code>, <code>MM/DD/YYYY</code>), strips Excel subtotal rows, and masks free-text PII.</li>
      </ul>
    </td>
  </tr>
</table>

---

## 📦 Complete Output Pack (25+ Deliverables)

Every completed run writes a self-contained, cross-reconciled bundle where **every chart, slide, PDF table, and Excel formula ties back to the exact same canonical DuckDB metrics**:

<details open>
<summary><b>1. Executive Reports & Boardroom Presentations (5 Artifacts)</b></summary>
<br />

| Artifact | Purpose & Lead-Analyst Standard |
| :--- | :--- |
| `executive_insight_report.pdf` | Comprehensive management report with canonical KPIs, statistical proofs, segment drivers, risk quantification, and prioritized recommendations |
| `executive_summary.pdf` | C-suite 1–2 page decision brief highlighting headline metrics and financial/operational impact |
| `eda.pdf` | Technical Exploratory Data Analysis covering schema profiling, distributions, hypothesis tests, MAD/IQR outlier bounds, and relationship discovery |
| `executive_report.docx` | Editable Microsoft Word executive report mirroring canonical findings and audit caveats |
| `executive_presentation.pptx` | 14-slide executive slide deck with 300-DPI embedded visuals, clean callouts, and data-grounded speaker notes |

</details>

<details open>
<summary><b>2. Interactive Dashboards & Self-Service BI Kits (5 Artifacts)</b></summary>
<br />

| Artifact | Purpose & Lead-Analyst Standard |
| :--- | :--- |
| **Live React Web Workspace** | Multi-tab analytics UI (**Overview**, **Data Quality & Reconciliation**, **Segments & Cohorts**, **Visual Explorer**, **Deliverables**, and **Ask AI**) |
| `interactive_dashboard.html` | Zero-dependency, self-contained offline HTML dashboard powered by a bounded pre-aggregated OLAP cube |
| `excel_interactive_dashboard.xlsx` | Multi-tab workbook with live Excel formulas (`SUMIFS`, `INDEX/MATCH`, dropdown slicers), cached values, reconciliation bridge, and domain sheets |
| `powerbi_connector_kit/` | Ready-to-import Power BI bundle with star-schema metadata, DAX measure definitions, and Power Query M ingestion scripts |
| `visualizations.pdf` & `images/*.png` | Publication-grade, 300-DPI Matplotlib/Seaborn charts (time-series trends with partial-period exclusion, Pareto curves, distributions, cohort heatmaps) |

</details>

<details open>
<summary><b>3. Data Engineering, Audit Governance & Reproducible Code (9 Artifacts)</b></summary>
<br />

| Artifact | Purpose & Lead-Analyst Standard |
| :--- | :--- |
| `reconciliation_report.md` | Line-by-line accounting bridge from raw ingested totals to deduplicated, quarantined, return-netted canonical metrics (`33/33` automated checks) |
| `cleaning_log.csv` | Sequential audit trail of every row removed, normalized, or quarantined with exact rule IDs and pre/post counts |
| `data_issues_register.csv` | Severity-ranked data quality register with affected row counts, quantified metric impact, and remediation owners |
| `data_dictionary.csv` & `kpi_definitions.csv` | Column-level lineage, semantic roles, null rates, additivity rules, and exact KPI formulas/denominators |
| `quality_scorecard.json` & `pii_audit.json` | Machine-readable before/after data quality scorecard, release gate sign-off, and PII masking audit log |
| `analysis.sql` & `analysis_notebook.ipynb` | Pure DuckDB SQL transformation script and executable, markdown-documented Jupyter Notebook reproducing the full run |
| `00_README_deliverables_index.md` | Run manifest and executive index summarizing headline KPIs and linking every generated deliverable |

</details>

---

## 🛡️ Engineering & Statistical Guardrails

- **Multi-Table Join & Fanout Protection:** Distinguishes temporal file partitions from relational dimension tables, verifies key uniqueness prior to joining, and **hard-blocks many-to-many (`M:N`) joins** that would silently inflate sums.
- **Penny-Exact Canonical Bridge:** Separates gross volume, exact duplicates, cancellations, non-positive anomalies, non-merchandise fees, and matched reversals so net metrics never suffer from silent row drops or plug rows.
- **Partial-Period & Effect-Size Discipline:** Trailing incomplete periods (e.g., an incomplete final month) are flagged and excluded from MoM/YoY/trend regressions. Large-sample hypothesis tests pair $p$-values with practical effect sizes ($\epsilon^2$, Cohen's $d$).
- **Zero-Hallucination Numeric Verification:** Both the batch narrative generator and live **Ask AI** endpoint validate every numeric token and currency claim against executed DuckDB query rows and verified run artifacts—failing closed to deterministic evidence if any unverified number appears.

---

## 🚀 Quickstart & Commands

> [!NOTE]
> The core batch analytics, reconciliation, charting, Excel, PDF, and PPTX pipeline runs **100% deterministically with zero API keys**. LLM keys in `.env` are only needed for interactive natural-language querying in **Ask AI**.

```bash
# 1. Clone the repository and enter project directory
git clone [https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git](https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent.git)
cd Automated-Analytics-Pipeline-Agent

# 2. Create & activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install Python dependencies & configure optional LLM keys
pip install -r requirements.txt
cp .env.example .env

# 4. Build the React + TypeScript frontend
cd frontend
npm install
npm run build
cd ..

# 5. Launch the Web Application (open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser)
# Note: Avoid --reload when processing multi-million-row datasets
uvicorn agent.api:app --host 127.0.0.1 --port 8000

# 6. Or run in Headless CLI Batch Mode (no browser required)
python main.py --input path/to/dataset.xlsx --output outputs/custom_run

# 7. Or build & run via Docker
docker build -t automated-analytics-pipeline-agent .
docker run -p 8000:8000 --env-file .env automated-analytics-pipeline-agent

# 8. Run the full 650-test verification suite
pytest -q -p no:cacheprovider
```

---

## ⚙️ Multi-Provider LLM Configuration (`.env`)

Configure one or more hosted providers (with automatic per-model `429`/`503` rotation) or run completely offline via Ollama + local deterministic DuckDB SQL fallback:

```env
# Hosted LLM Providers (Optional — Automatic Model Rotation on Rate Limits)
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
NVIDIA_API_KEY=your_nvidia_nim_key
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key

# Local Offline LLM (Optional)
OLLAMA_BASE_URL=http://localhost:11434
```

---

## 📁 Repository Structure

```text
Automated-Analytics-Pipeline-Agent/
├── agent/                  # FastAPI routes, Ask AI Text-to-SQL sandbox, LLM router, numeric verifier
├── src/                    # Ingestion, semantic profiler, multi-table joiner, reconciler,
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

## ✅ Verification & Test Suite

Validated across **650 automated tests** covering multi-encoding ingestion, mixed date formats, accounting reconciliation bridges, star-schema joins, `M:N` fanout blocking, PII redaction, SQL injection defense, workbook formula integrity, and universal domain generalization (Retail, Finance GL, HR Attrition, SaaS Billing, Supply Chain, Healthcare, Telecom Churn, and Messy Surveys).

---

<div align="center">
  <sub>Built for deterministic accuracy, auditability, and boardroom-ready analytics.</sub>
</div>
