"""Supporting analyst documents: data dictionary, reconciliation, assumptions, KPI definitions,
analysis SQL, lineage, deliverables index and chart images."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .context import PackageContext
from .engine import Analysis, fmt_num, fmt_pct, is_sensitive, label, snake

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#898781", "#e1e0d9"


# ------------------------------------------------------------------------------------------------
# Data dictionary
# ------------------------------------------------------------------------------------------------
def build_dictionary(profiles: dict[str, Any], quality: dict[str, Any], a: Analysis) -> pd.DataFrame:
    f = a.fields
    rows = []
    for t, prof in profiles.items():
        n = max(1, int(prof.get("rows", 0) or 0))
        for c in prof.get("columns", []):
            name, typ = str(c["name"]), str(c.get("type", ""))
            distinct = int(c.get("distinct_count", 0) or 0)
            up = typ.upper()
            nm = snake(name)
            if name == f.metric:
                role, desc = "Measure (primary)", f"Primary measure analysed ({'summed' if f.metric_agg == 'sum' else 'averaged'})."
            elif name == f.date:
                role, desc = "Date (primary time axis)", "Time axis used for trend, seasonality and growth."
            elif name in f.dims:
                role, desc = "Dimension", "Categorical field used to break the measure down."
            elif re.search(r"(^|_)(id|key|uuid|guid)$", nm) or (distinct >= 0.98 * n and n > 50):
                role, desc = "Identifier", "Key / identifier; not analysed as a measure."
            elif any(t in up for t in ("DATE", "TIMESTAMP")):
                role, desc = "Date", "Date/time field."
            elif any(t in up for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL")):
                role, desc = "Measure", "Numeric field."
            elif distinct <= max(20, 0.05 * n):
                role, desc = "Dimension (candidate)", "Low-cardinality text field."
            else:
                role, desc = "Text / attribute", "Free-text or high-cardinality attribute."
            sens = is_sensitive(name)
            if sens:
                desc += " Possible personal data: excluded from samples and dashboard."
            rows.append({"table": t, "column": name, "type": typ, "role": role, "description": desc,
                         "sensitive": "Yes" if sens else "", "rows": n, "null_pct": float(c.get("null_percent", 0) or 0) / 100,
                         "distinct": distinct, "min": c.get("min"), "max": c.get("max"), "mean": c.get("mean")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Reconciliation
# ------------------------------------------------------------------------------------------------
def reconcile(ctx: PackageContext, fact_clean_rows: int | None) -> list[dict[str, Any]]:
    a, f, df = ctx.analysis, ctx.analysis.fields, ctx.frame
    out: list[dict[str, Any]] = []

    def add(check: str, expected: float | None, actual: float | None, note: str, tol: float = 1e-6, info: bool = False) -> None:
        if expected is None or actual is None:
            out.append({"check": check, "expected": expected, "actual": actual, "difference": None, "status": "INFO", "note": note})
            return
        diff = actual - expected
        ok = abs(diff) <= max(0.01, tol * abs(expected))
        out.append({"check": check, "expected": expected, "actual": actual, "difference": diff, "status": "INFO" if info else ("PASS" if ok else "FAIL"), "note": note})

    n = len(df)
    if f.metric:
        total = float(df[f.metric].sum())
        ts = a.timeseries
        if ts.get("available") and f.metric_agg == "sum":
            in_series = float(ts["series"]["value"].sum())
            undated = float(df.loc[df[f.date].isna(), f.metric].sum())
            add("Trend series total = grand total", total, in_series + undated, f"Series {fmt_num(in_series)} + rows with no date {fmt_num(undated)}.")
        for s in a.segments:
            if f.metric_agg == "sum":
                add(f"Segments by {s['dim']} sum to grand total", total, float(s["full"]["value"].sum()), "Includes a '(missing)' segment for NULL values.")
        for k in a.kpis:
            if k["key"] == "metric_total" and f.metric_agg == "sum":
                add("KPI total = recomputed total", total, float(k["value"]), "KPI_Summary vs direct SUM over the analysis table.")
        cu = a.customers
        if cu.get("available"):
            cust_total = float(cu["scores"]["monetary"].sum())
            nocust = float(df.loc[df[f.entity].isna() | df[f.date].isna(), f.metric].sum())
            add("Customer value + unattributed = grand total", total, cust_total + nocust, f"Unattributed (no customer or date): {fmt_num(nocust)}.")
    add("Rows in analysis table = rows reported by pipeline", float(fact_clean_rows) if fact_clean_rows is not None else None, float(n),
        "The analysis table is a LEFT JOIN of the fact to its dimensions; it must not add or drop fact rows.", tol=0.0)
    return out


# ------------------------------------------------------------------------------------------------
# Assumptions
# ------------------------------------------------------------------------------------------------
def build_assumptions(ctx: PackageContext) -> list[str]:
    a, f = ctx.analysis, ctx.analysis.fields
    ml = label(f.metric) if f.metric else "records"
    out = [
        f"Scope: analysis runs on the cleaned analysis table ({a.n_rows:,} rows, {a.n_cols} columns). Source files are never modified; every cleaning step is in cleaning_log.csv.",
        f"Primary measure: '{f.metric}' ({'summed' if f.metric_agg == 'sum' else 'averaged'})" + (f", chosen because its name matches revenue-like measures." if f.metric else "; none was found, so row counts are used.") + " Override by renaming the column or supplying a business-definition file.",
        f"Time axis: '{f.date}' (parsed to calendar dates)." if f.date else "No reliable date column was found, so trend, seasonality and cohort analyses were skipped.",
        "Partial periods (a first or last month that does not cover the full calendar month) are shown but excluded from growth, trend, seasonality and anomaly maths.",
        "Trend: ordinary least-squares line over complete periods; significance at p<0.05. Anomalies: robust z-score (MAD) of the residual from a centred 5-period rolling median, |z|>3.5 AND at least 50% away from that median; a month that is also unusually high/low in the other years is treated as seasonal, not anomalous. Seasonality: classical decomposition (ratio to a centred 12-month moving average), needs >=24 complete months.",
        "Segment tests use Kruskal-Wallis (rank based, robust to skew) with epsilon-squared effect size. With very large samples tiny differences are 'significant' - the effect size is the practical measure.",
        "Correlations are descriptive. They do not establish causation, and |r|>0.98 normally means one column is derived from the other.",
        "Outliers are flagged using 1.5xIQR and retained in every total. They are not removed or capped.",
        "Missing numeric values in the cleaned tables may have been imputed (median for skewed, mean otherwise; mode for categories). Imputed cells are listed in cleaning_log.csv and column_quality.csv; treat results on heavily imputed columns as estimates.",
        "Sign-error correction (negative quantities flipped to positive) is applied only when such values are rare; if negatives are genuine returns/credits, totals are overstated by that amount.",
        "Currency: values are reported in the unit of the source column; no currency conversion or inflation adjustment is applied.",
        "Data-quality score weights (35/25/20/20) are a convention. After cleaning, completeness is measured directly, validity counts columns left as text and future-dated values, uniqueness counts near-unique keys that still contain duplicates, and consistency is enforced by the standardisation rules (not independently re-measured).",
        "Recommendation impact is derived from the share of the measure affected; effort ratings are judgement and should be validated with owners.",
        "Columns that look like personal data (email, phone, address, names, birth date, tokens) are excluded from the workbook sample and the dashboard.",
    ]
    if a.sampled:
        out.insert(1, "LIMITATION: the analysis table exceeded the in-memory limit; only the first rows were analysed, so totals are a lower bound.")
    if ctx.domain:
        out.append(f"Domain: the dataset was recognised as '{ctx.domain}'; domain-specific analyses are listed in the pipeline report.")
    out.extend(a.notes)
    return out


# ------------------------------------------------------------------------------------------------
# KPI definitions CSV, SQL, lineage
# ------------------------------------------------------------------------------------------------
def kpi_definitions(a: Analysis) -> pd.DataFrame:
    return pd.DataFrame([{"kpi": k["name"], "value": k["display"], "unit": k["unit"], "definition": k["definition"], "formula": k["formula"],
                          "source_columns": k["source_columns"], "grain": k["grain"], "owner": "TBC (agree with Finance)"} for k in a.kpis])


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def analysis_sql(ctx: PackageContext, csv_name: str = "master_analytics.csv") -> str:
    a, f = ctx.analysis, ctx.analysis.fields
    src = f"read_csv_auto('{csv_name}', header = true)"
    L = [
        "-- Analysis queries (DuckDB). Run from the folder that contains the cleaned CSVs:",
        "--   duckdb -c \".read analysis_queries.sql\"",
        "-- Each query reproduces a number in analysis_workbook.xlsx so results can be audited independently.", "",
        f"CREATE OR REPLACE VIEW analysis AS SELECT * FROM {src};", "",
    ]
    if not f.metric:
        L.append("-- No measure detected; only row counts are available.\nSELECT COUNT(*) AS rows FROM analysis;")
        return "\n".join(L) + "\n"
    m = _q(f.metric)
    agg = "SUM" if f.metric_agg == "sum" else "AVG"
    rec = f"COUNT(DISTINCT {_q(f.order)})" if f.order else "COUNT(*)"
    L += ["-- 1. Headline KPIs", f"SELECT {rec} AS records, {agg}({m}) AS total_measure,", f"       MEDIAN({m}) AS median_value, quantile_cont({m}, 0.9) AS p90_value,",
          f"       COUNT(*) FILTER (WHERE {m} IS NULL) * 1.0 / COUNT(*) AS missing_share", "FROM analysis;", ""]
    if f.date:
        d = _q(f.date)
        L += [f"-- 2. {a.timeseries.get('grain_name', 'Month')}ly trend (partial last period is flagged in the workbook)",
              f"SELECT date_trunc('month', TRY_CAST({d} AS TIMESTAMP)) AS period, {agg}({m}) AS value, {rec} AS records,",
              f"       {agg}({m}) / NULLIF(LAG({agg}({m})) OVER (ORDER BY date_trunc('month', TRY_CAST({d} AS TIMESTAMP))), 0) - 1 AS change_vs_prior",
              f"FROM analysis WHERE TRY_CAST({d} AS TIMESTAMP) IS NOT NULL", "GROUP BY 1 ORDER BY 1;", ""]
    for i, s in enumerate(a.segments, start=3):
        dim = _q(s["dim"])
        L += [f"-- {i}. {label(s['dim'])} breakdown with share and cumulative share (Pareto)",
              f"WITH t AS (SELECT COALESCE(CAST({dim} AS VARCHAR), '(missing)') AS segment, {agg}({m}) AS value, {rec} AS records FROM analysis GROUP BY 1)",
              "SELECT segment, value, records, value / SUM(value) OVER () AS share,", "       SUM(value) OVER (ORDER BY value DESC) / SUM(value) OVER () AS cumulative_share",
              "FROM t ORDER BY value DESC;", ""]
    if a.customers.get("available"):
        e, d, o = _q(f.entity), _q(f.date), (_q(f.order) if f.order else "*")
        L += ["-- RFM base table (scores are assigned in Python; quintiles of these three columns)",
              f"SELECT {e} AS customer, date_diff('day', MAX(TRY_CAST({d} AS TIMESTAMP)), (SELECT MAX(TRY_CAST({d} AS TIMESTAMP)) FROM analysis) + INTERVAL 1 DAY) AS recency_days,",
              f"       COUNT(DISTINCT {o}) AS frequency, SUM({m}) AS monetary", f"FROM analysis WHERE {e} IS NOT NULL GROUP BY 1;", ""]
    return "\n".join(L)


def lineage_md(ctx: PackageContext, applied: list[dict[str, Any]], files_in: list[str], files_out: list[str]) -> str:
    L = ["# Data lineage", "", f"Run `{ctx.run_id}` generated {ctx.generated_at}.", "", "## Flow", "",
         "```", "raw upload(s) -> isolated raw tables -> cleaned tables -> joined analysis table -> analysis engine -> deliverables", "```", "", "## Sources", ""]
    L += [f"- `{Path(p).name}`" for p in files_in] or ["- (none recorded)"]
    L += ["", "## Cleaned tables", "", "| Table | Raw rows | Clean rows |", "|---|---:|---:|"]
    L += [f"| {t} | {r:,} | {c:,} |" for t, (r, c) in ctx.table_rows.items()]
    L += ["", "## Joins applied", ""]
    L += [f"- `{r['fromTable']}.{r['fromColumn']}` -> `{r['toTable']}.{r['toColumn']}` (FK coverage {float(r.get('fkValueCoverage', 1)):.1%})" for r in applied] or ["- none (single table)"]
    L += ["", "## Derived outputs", ""]
    L += [f"- `{n}`" for n in files_out]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------
# Charts (PNG, for decks/emails)
# ------------------------------------------------------------------------------------------------
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def make_charts(ctx: PackageContext, out_dir: Path) -> list[Path]:
    plt = _mpl()
    from matplotlib.ticker import FuncFormatter
    a, f = ctx.analysis, ctx.analysis.fields
    ml = label(f.metric) if f.metric else "Records"
    fm = FuncFormatter(lambda v, _: fmt_num(v))
    files: list[Path] = []

    # Use 300 DPI and larger figure sizes for publication-quality charts
    CHART_DPI = 300
    MIN_WIDTH_PX = 1200

    def save(fig, name: str) -> None:
        p = out_dir / name
        fig.savefig(p, dpi=CHART_DPI, bbox_inches="tight")
        plt.close(fig)
        files.append(p)

    ts = a.timeseries
    if ts.get("available"):
        s = ts["series"]
        # Calculate figsize to ensure minimum width at 300 DPI
        width_in = max(9, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = plt.subplots(figsize=(width_in, 3.8))
        x = np.arange(len(s))
        comp = ~s["partial"].to_numpy()
        ax.plot(x[comp], s["value"].to_numpy()[comp], color=BLUE, lw=2, marker="o", ms=3, label=ml)
        if (~comp).any():
            lastc = np.where(comp)[0][-1]
            for i in np.where(~comp)[0]:
                ax.plot([lastc, i], [s["value"].iloc[lastc], s["value"].iloc[i]], color=BLUE, lw=2, ls="--")
                ax.scatter([i], [s["value"].iloc[i]], facecolor="white", edgecolor=BLUE, zorder=5, label="Partial period")
        ma = s["ma3"].to_numpy(dtype=float)
        ax.plot(x, ma, color=ORANGE, lw=1.6, ls=":", label="3-period average")
        step = max(1, len(s) // 10)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(p) for p in s.index][::step], rotation=0, fontsize=8)
        ax.yaxis.set_major_formatter(fm)
        ax.set_title(f"{ml} by {ts['grain_name'].lower()}", loc="left", fontweight="bold", color=INK)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
        save(fig, "chart_trend.png")
    for k, seg in enumerate(a.segments[:2], start=1):
        t = seg["table"].iloc[:10]
        height_in = max(0.45 * len(t) + 1.3, MIN_WIDTH_PX / CHART_DPI * 0.6)
        width_in = max(7.5, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        ax.barh([str(i) for i in t.index][::-1], t["value"].to_numpy()[::-1], color=BLUE, height=0.62)
        for yv, v, sh in zip(range(len(t)), t["value"].to_numpy()[::-1], t["share"].to_numpy()[::-1]):
            ax.text(v, yv, f"  {fmt_num(v)}" + (f"  ({sh * 100:.0f}%)" if f.metric_agg == "sum" and pd.notna(sh) else ""), va="center", fontsize=8, color=INK)
        ax.xaxis.set_major_formatter(fm)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, float(t["value"].max()) * 1.25)
        ax.set_title(f"{ml} by {label(seg['dim'])}", loc="left", fontweight="bold", color=INK)
        save(fig, f"chart_segment_{k}_{re.sub(r'[^a-z0-9]+', '_', snake(seg['dim']))[:24]}.png")
    d = a.dist
    if d:
        h = d["hist"]
        width_in = max(7.5, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = plt.subplots(figsize=(width_in, 3.4))
        ax.bar(h["edges"][:-1], h["counts"], width=np.diff(h["edges"]), align="edge", color=BLUE, edgecolor="white", lw=0.5)
        ax.axvline(d["median"], color=ORANGE, lw=1.6, label=f"median {fmt_num(d['median'])}")
        ax.axvline(d["mean"], color=ORANGE, lw=1.6, ls=":", label=f"mean {fmt_num(d['mean'])}")
        ax.xaxis.set_major_formatter(fm)
        ax.set_title(f"Distribution of {ml} ({h['clipped_to']})", loc="left", fontweight="bold", color=INK)
        ax.legend(frameon=False, fontsize=8)
        save(fig, "chart_distribution.png")
    c = a.corr
    if c.get("available") and len(c["columns"]) >= 3:
        p = c["pearson"]
        n = len(p)
        width_in = max(0.7 * n + 2.5, MIN_WIDTH_PX / CHART_DPI)
        height_in = max(0.7 * n + 1.5, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        im = ax.imshow(p.to_numpy(dtype=float), cmap="RdBu", vmin=-1, vmax=1)
        ax.set_xticks(range(len(p)))
        ax.set_xticklabels([label(x) for x in p.columns], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(p)))
        ax.set_yticklabels([label(x) for x in p.index], fontsize=8)
        ax.grid(False)
        for i in range(len(p)):
            for j in range(len(p)):
                v = p.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else INK)
        ax.set_title("Correlation (Pearson)", loc="left", fontweight="bold", color=INK)
        fig.colorbar(im, ax=ax, fraction=0.046)
        save(fig, "chart_correlation.png")
    sc = ctx.scorecard
    if not sc.empty:
        height_in = max(0.5 * len(sc) + 1.4, MIN_WIDTH_PX / CHART_DPI * 0.6)
        width_in = max(7.5, MIN_WIDTH_PX / CHART_DPI)
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        yv = np.arange(len(sc))
        ax.barh(yv + 0.18, sc["dq_score_before"], height=0.34, color="#b7c9e2", label="Before cleaning")
        ax.barh(yv - 0.18, sc["dq_score_after"], height=0.34, color=BLUE, label="After cleaning")
        ax.set_yticks(yv)
        ax.set_yticklabels(sc["table"], fontsize=8)
        ax.set_xlim(0, 105)
        ax.axvline(95, color="#0ca30c", lw=1, ls="--")
        ax.text(95.5, len(sc) - 0.45, "green ≥ 95", fontsize=7, color="#006300")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title("Data-quality score by table", loc="left", fontweight="bold", color=INK)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        save(fig, "chart_data_quality.png")
    return files


# ------------------------------------------------------------------------------------------------
# Deliverables index
# ------------------------------------------------------------------------------------------------
DESCRIPTIONS = [
    ("analysis_workbook.xlsx", "START HERE", "Multi-tab Excel workbook: executive summary, KPIs, trend, segments, correlations, customer analytics, insights, recommendations, data-quality tabs, reconciliation."),
    ("interactive_dashboard.html", "START HERE", "Self-contained interactive dashboard (open in any browser; filters, hover tooltips, table views, light/dark, print)."),
    ("executive_presentation.pptx", "START HERE", "Stakeholder deck: headline, KPIs, trend, segments, data quality, prioritised recommendations, next steps."),
    ("excel_interactive_dashboard.xlsx", "START HERE", "Interactive Excel dashboard: pick period and segments from drop-downs; KPI cards, trend and segment charts recalculate."),
    ("executive_insight_report.pdf", "START HERE", "Written executive report: answer first, key numbers, findings with evidence, charts, ranked recommendations, caveats."),
    ("executive_insight_report.md", "Decisions", "Same executive report as Markdown (editable / paste into email or wiki)."),
    ("analysis_notebook.ipynb", "Technical", "Commented Jupyter notebook that reproduces the analysis; edit and re-run on master_analytics.csv."),
    ("recommendations.csv", "Decisions", "Prioritised action list with impact, effort, owner and KPI to track."),
    ("insights.csv", "Decisions", "Every insight with finding, so-what, evidence tab and confidence."),
    ("kpi_definitions.csv", "Decisions", "KPI dictionary: definition, formula, source columns."),
    ("data_quality_scorecard.csv", "Data quality", "Per-table DQ scores before vs after cleaning."),
    ("column_quality.csv", "Data quality", "Per-column completeness, cardinality, imputation and flags."),
    ("cleaning_log.csv", "Data quality", "Audit trail of every cleaning step with rows affected."),
    ("data_issues_register.csv", "Data quality", "Open issues with severity, owner and recommended follow-up."),
    ("reconciliation_report.csv", "Data quality", "Independent tie-out checks of totals (all should PASS)."),
    ("data_dictionary.csv", "Reference", "Columns, roles, sensitivity flags and profile statistics."),
    ("analysis_queries.sql", "Reproducibility", "DuckDB SQL reproducing the headline numbers."),
    ("data_lineage.md", "Reproducibility", "Sources, cleaning, joins and derived outputs."),
    ("assumptions_and_limitations.md", "Reference", "Method, assumptions and known limitations."),
    ("analysis_summary.json", "Machine readable", "KPIs, insights and recommendations as JSON for BI/API use."),
    ("chart_trend.png", "Charts", "Trend chart for decks and emails."),
    ("chart_distribution.png", "Charts", "Distribution chart."),
    ("chart_correlation.png", "Charts", "Correlation heat-map."),
    ("chart_data_quality.png", "Charts", "Data-quality before/after."),
    ("master_analytics.csv", "Data", "Cleaned, joined analysis table (also .parquet)."),
]


def deliverables_index(ctx: PackageContext, present: set[str]) -> str:
    a = ctx.analysis
    L = ["# Deliverables index", "", f"Run `{ctx.run_id}` - generated {ctx.generated_at}", ""]
    o = ctx.overall_dq
    L += ["## At a glance", ""]
    for k in a.kpis[:6]:
        L.append(f"- **{k['name']}:** {k['display']}")
    if o.get("after") is not None:
        L.append(f"- **Data quality:** {o['after']:.1f}/100 ({o['rag']}), from {o['before']:.1f} before cleaning")
    if not ctx.issues.empty:
        L.append(f"- **Open issues:** {int((ctx.issues['severity'] == 'High').sum())} high, {int((ctx.issues['severity'] == 'Medium').sum())} medium, {int((ctx.issues['severity'] == 'Low').sum())} low")
    fails = [r for r in ctx.reconciliation if r["status"] == "FAIL"]
    L.append(f"- **Reconciliation:** {'ALL CHECKS PASS' if not fails else str(len(fails)) + ' CHECK(S) FAIL - see reconciliation_report.csv'}")
    L += ["", "## Top recommendations", ""]
    L += [f"{r['priority']}. **{r['title']}** ({r['impact']} impact / {r['effort']} effort) - {r['action']}" for r in ctx.recommendations[:5]]
    L += ["", "## Files", "", "| File | Purpose | What it is |", "|---|---|---|"]
    for name, group, desc in DESCRIPTIONS:
        if name in present:
            L.append(f"| `{name}` | {group} | {desc} |")
    seg_charts = sorted(n for n in present if n.startswith("chart_segment_"))
    for n in seg_charts:
        L.append(f"| `{n}` | Charts | Segment breakdown chart. |")
    L += ["", "The pipeline's own outputs (cleaned tables, profile, EDA, methodology, Power BI assets, business report) are listed in the run manifest.", ""]
    return "\n".join(L)
