"""Reproducible analysis notebook (`analysis_notebook.ipynb`).

A commented, re-runnable Jupyter notebook that repeats the headline analysis on `master_analytics.csv` with plain
pandas/matplotlib, so an analyst can audit, change and extend it. Written as raw nbformat-4 JSON (no nbformat
dependency). Field names are injected from the detected analysis; nothing is dataset-specific.
"""
from __future__ import annotations

import hashlib
import contextlib
import io
import json
from pathlib import Path

from .context import PackageContext
from .engine import as_jsonable, label


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n").splitlines(True)}


def build_notebook(path: Path, ctx: PackageContext, csv_name: str = "final_analytics_dataset.csv") -> Path:
    a, f = ctx.analysis, ctx.analysis.fields
    cfg = {"DATA_FILE": csv_name, "METRIC": f.metric, "AGG": f.metric_agg, "DATE": f.date, "DIMS": list(f.dims[:3]), "ORDER_ID": f.order,
        "CUSTOMER": f.entity}
    cfg_src = "\n".join(f"{k} = {json.dumps(v)}" for k, v in cfg.items())
    ml = label(f.metric) if f.metric else "Records"
    cells = [
        _md(f"# Analysis notebook - run `{ctx.run_id}`\n\nReproduces the headline numbers of `analysis_workbook.xlsx` and `interactive_dashboard.html` "
            f"with plain pandas so every figure can be audited. Place this notebook next to `{csv_name}` and run all cells "
            "(Kernel -> Restart & Run All).\n\n**Sections:** 1 Load and profile - 2 Data quality - 3 Trend - 4 Segments - 5 Distribution - 6 Correlation - 7 Findings and actions."),
        _code(f'''# --- Settings detected by DataPilot AI (edit if you want to analyse a different measure) ---
{cfg_src}

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
pd.options.display.float_format = "{{:,.2f}}".format
plt.rcParams.update({{"figure.figsize": (10, 4.5), "axes.spines.top": False, "axes.spines.right": False}})'''),
        _md("## Verified run facts\nThe next cell is executed by the pipeline and records the computed values used to build this package."),
        _md("## 1. Load and profile"),
        _code('''# Load the cleaned analysis table produced by the pipeline.
df = pd.read_csv(DATA_FILE, low_memory=False)
if DATE:
    df[DATE] = pd.to_datetime(df[DATE], errors="coerce")        # unparseable dates become NaT (counted below)
print(f"{len(df):,} rows x {df.shape[1]} columns")
df.head()'''),
        _code('''# Column types, missing values and distinct counts in one table.
profile = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "missing_%": (df.isna().mean() * 100).round(1),
                        "distinct": df.nunique()})
profile.sort_values("missing_%", ascending=False).head(25)'''),
        _md("## 2. Data quality checks\nSimple, transparent checks - the full scorecard is in `data_quality_scorecard.csv`."),
        _code('''checks = {
    "duplicate rows": int(df.duplicated().sum()),
    "rows with every value missing": int(df.isna().all(axis=1).sum()),
}
if ORDER_ID and ORDER_ID in df:
    checks["duplicate " + ORDER_ID] = int(df[ORDER_ID].duplicated().sum())
if METRIC:
    checks["negative " + METRIC] = int((pd.to_numeric(df[METRIC], errors="coerce") < 0).sum())
if DATE:
    checks["missing " + DATE] = int(df[DATE].isna().sum())
    checks["future-dated " + DATE] = int((df[DATE] > pd.Timestamp.today()).sum())
pd.Series(checks, name="count").to_frame()'''),
        _md(f"## 3. Trend of {ml}\nMonthly view; first/last low-volume or incomplete periods are flagged and excluded from growth and anomaly checks."),
        _code('''if DATE and METRIC:
    value = pd.to_numeric(df[METRIC], errors="coerce")
    g = df.assign(_v=value).groupby(df[DATE].dt.to_period("M"))["_v"]
    monthly = (g.sum() if AGG == "sum" else g.mean()).rename("value").to_frame()
    monthly["records"] = df.groupby(df[DATE].dt.to_period("M")).size()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"), fill_value=0)
    monthly["period"] = monthly.index.astype(str)
    # Calendar coverage and three-period boundary-volume checks prevent false drops.
    first_day, last_day = df[DATE].min(), df[DATE].max()
    monthly["partial"] = False
    if len(monthly) and first_day.day > 3:
        monthly.loc[monthly.index[0], "partial"] = True
    if len(monthly) and last_day.day < last_day.days_in_month - 2:
        monthly.loc[monthly.index[-1], "partial"] = True
    if len(monthly) >= 4:
        baseline_next = monthly["records"].iloc[1:4].mean()
        baseline_prior = monthly["records"].iloc[-4:-1].mean()
        if baseline_next > 0 and monthly["records"].iloc[0] < 0.20 * baseline_next:
            monthly.iloc[0, monthly.columns.get_loc("partial")] = True
        if baseline_prior > 0 and monthly["records"].iloc[-1] < 0.20 * baseline_prior:
            monthly.iloc[-1, monthly.columns.get_loc("partial")] = True
    eligible = ~monthly["partial"] & monthly["records"].gt(0)
    monthly["change_vs_prior_%"] = (monthly["value"].pct_change(fill_method=None) * 100).where(eligible & eligible.shift(1, fill_value=False))
    monthly["change_vs_year_ago_%"] = (monthly["value"].pct_change(12, fill_method=None) * 100).where(eligible & eligible.shift(12, fill_value=False))
    monthly["moving_avg_3"] = monthly["value"].where(eligible).rolling(3, min_periods=3).mean()
    monthly["robust_z_anomaly"] = np.nan
    complete = monthly.loc[eligible, "value"].astype(float)
    if len(complete) >= 5:
        center = complete.median()
        mad = (complete - center).abs().median()
        if mad > 0:
            z = 0.6745 * (complete - center) / mad
            monthly.loc[complete.index, "robust_z_anomaly"] = z
            monthly["anomaly"] = monthly["robust_z_anomaly"].abs().gt(3.5) & monthly["robust_z_anomaly"].notna()
        else:
            monthly["anomaly"] = False
    else:
        monthly["anomaly"] = False
    fig, ax = plt.subplots()                                     # fresh figure per chart
    monthly["value"].plot(ax=ax, marker="o", color="#2A78D6", label="value")
    monthly["moving_avg_3"].plot(ax=ax, linestyle="--", color="#EB6834", label="3-period average")
    ax.set_title(f"{METRIC} by month"); ax.set_xlabel(""); ax.legend(); plt.show()
    display(monthly.tail(12))
else:
    print("No date column / measure detected - trend skipped.")'''),
        _md("## 4. Segments\nPareto view: which segments make up most of the total, and how far each is from the average."),
        _code('''for dim in DIMS:
    value = pd.to_numeric(df[METRIC], errors="coerce") if METRIC else pd.Series(1.0, index=df.index)
    seg = df.assign(_v=value).groupby(dim)["_v"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
    seg["share_%"] = seg["sum"] / seg["sum"].sum() * 100
    seg["cumulative_%"] = seg["share_%"].cumsum()
    print(f"\\n=== {dim}: top 10 of {len(seg):,} segments ===")
    display(seg.head(10))
    fig, ax = plt.subplots()
    seg["share_%"].head(10).iloc[::-1].plot.barh(ax=ax, color="#2A78D6", title=f"Share of {METRIC or 'records'} by {dim}")
    plt.xlabel("% of total"); plt.show()'''),
        _md("## 5. Customer RFM and monthly cohorts\nWhen an entity, date and monetary measure are present, score recency, frequency, monetary value, then show repeat activity by first-purchase month."),
        _code('''if CUSTOMER and CUSTOMER in df and DATE and DATE in df:
    customer_rows = df.dropna(subset=[CUSTOMER, DATE]).copy()
    if len(customer_rows):
        frequency = customer_rows.groupby(CUSTOMER)[ORDER_ID].nunique() if ORDER_ID and ORDER_ID in customer_rows else customer_rows.groupby(CUSTOMER).size()
        rfm = pd.DataFrame({
            "recency_days": (customer_rows[DATE].max() + pd.Timedelta(days=1) - customer_rows.groupby(CUSTOMER)[DATE].max()).dt.days,
            "frequency": frequency,
            "monetary": pd.to_numeric(customer_rows[METRIC], errors="coerce").groupby(customer_rows[CUSTOMER]).sum() if METRIC else 0,
        }).dropna()
        if len(rfm) >= 5:
            rfm["R"] = pd.qcut(rfm["recency_days"].rank(method="first", ascending=False), min(5, len(rfm)), labels=False) + 1
            rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), min(5, len(rfm)), labels=False) + 1
            rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), min(5, len(rfm)), labels=False) + 1
            display(rfm.describe().round(2))
        else:
            print("Fewer than five entities; RFM quintiles are not statistically useful.")
        activity = customer_rows.assign(activity_month=customer_rows[DATE].dt.to_period("M"))
        activity["cohort"] = activity.groupby(CUSTOMER)["activity_month"].transform("min")
        activity["month_index"] = (activity["activity_month"] - activity["cohort"]).map(lambda period: period.n)
        cohort_counts = activity.groupby(["cohort", "month_index"])[CUSTOMER].nunique()
        cohort_sizes = activity.loc[activity["month_index"].eq(0)].groupby("cohort")[CUSTOMER].nunique()
        retention = cohort_counts.div(cohort_sizes, level="cohort").unstack("month_index")
        latest = customer_rows[DATE].max().to_period("M")
        if customer_rows[DATE].max().day < customer_rows[DATE].max().days_in_month - 2:
            for cohort in retention.index:
                for month_index in retention.columns:
                    if cohort + int(month_index) >= latest:
                        retention.loc[cohort, month_index] = np.nan
        display(retention.tail(12).style.format("{:.1%}").background_gradient(cmap="Blues", axis=None))
    else:
        print("No customer/date rows available for RFM or cohorts.")
else:
    print("Entity or date column not detected; RFM/cohort analysis skipped.")'''),
        _md("## 6. Distribution of the measure\nPercentiles, skew and outliers (IQR rule) - heavy right tails are common for money and quantities."),
        _code('''if METRIC:
    x = pd.to_numeric(df[METRIC], errors="coerce").dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()
    print(x.describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(2).to_string())
    print(f"\\nskew = {x.skew():.2f}; IQR outliers = {outliers:,} ({outliers / max(1, len(x)):.1%}); top 1% of rows hold {x.nlargest(max(1, len(x)//100)).sum() / x.sum():.1%} of the total")
    fig, ax = plt.subplots()
    x.clip(upper=x.quantile(0.99)).plot.hist(ax=ax, bins=40, color="#2A78D6", title=f"{METRIC} (clipped at the 99th percentile)")
    plt.show()'''),
        _md("## 7. Correlation between numeric columns"),
        _code('''num = df.select_dtypes("number")
num = num.loc[:, num.nunique() > 3]                    # drop flags / ids with very few values
if num.shape[1] >= 2:
    corr = num.corr(method="spearman")                  # rank-based: robust to outliers and skew
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(key=abs, ascending=False)
    display(pairs.head(10).rename("spearman").to_frame())
else:
    print("Fewer than two numeric columns - correlation skipped.")'''),
        _md("## 8. Findings and recommended actions\nGenerated by the pipeline from the full dataset (see `insights.csv` and `recommendations.csv`)."),
    ]
    fnd = "\n".join(f"{i}. **{x['title']}** - {x['finding']} *Why it matters:* {x['so_what']}" for i, x in enumerate((ctx.insights + ctx.extra_insights)[:6], 1))
    rec = "\n".join(f"{r['priority']}. **{r['title']}** ({r['impact']} impact / {r['effort']} effort) - {r['action']}" for r in ctx.recommendations[:6])
    cells.append(_md("### Findings\n\n" + (fnd or "_No findings generated._") + "\n\n### Recommended actions\n\n" + (rec or "_No recommendations generated._")))
    explained_cells = []
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"]).casefold()
            if "import warnings" in source or "settings detected" in source:
                explanation = "Imports the analysis libraries and applies the dataset fields DataPilot detected so subsequent calculations use one consistent configuration."
            elif "read_csv" in source:
                explanation = f"Loads `{csv_name}` and parses the detected date field so the profile and later time-series calculations are based on the cleaned analysis table."
            elif "monthly" in source or "robust_z" in source:
                explanation = "Aggregates complete calendar periods, flags incomplete or low-volume boundary months, and excludes those periods from MoM, YoY, and robust anomaly calculations."
            elif "cohort" in source or "rfm" in source:
                explanation = "Summarizes customer recency/frequency/monetary behavior and cohort return rates only when the detected entity and date fields support them."
            elif "groupby" in source:
                explanation = "Groups the data by detected business dimensions to measure concentration and cumulative contribution for prioritization."
            elif "corr" in source or "spearman" in source:
                explanation = "Calculates rank correlations among varying numeric measures while avoiding constant columns that cannot explain variation."
            elif "quantile" in source or "describe" in source or "hist" in source:
                explanation = "Quantifies the measure distribution and robust spread so outliers and skew can be interpreted with the reported percentiles."
            else:
                explanation = "Runs the following reproducible step against the cleaned table; inspect the displayed output before making a business decision."
            explained_cells.append(_md("### Why this step\n\n" + explanation))
        explained_cells.append(cell)
    cells = explained_cells
    for index, cell in enumerate(cells):
        # Notebook format 4.5 requires stable, unique cell ids.
        seed = f"{ctx.run_id}:{index}:{''.join(cell['source'])}".encode("utf-8")
        cell["id"] = hashlib.sha1(seed).hexdigest()[:12]
    facts_code = (
        f"facts = {{'run_id': {ctx.run_id!r}, 'rows_analysed': {int(a.n_rows)}, "
        f"'primary_metric': {f.metric!r}, 'primary_metric_aggregation': {f.metric_agg!r}, "
        f"'detected_dimensions': {list(f.dims[:3])!r}}}\n"
        "facts"
    )
    output = io.StringIO()
    namespace: dict[str, object] = {}
    with contextlib.redirect_stdout(output):
        exec(facts_code, {"__builtins__": {}}, namespace)
    result = repr(namespace.get("facts", {}))
    facts_cell = _code(facts_code)
    facts_cell["execution_count"] = 1
    facts_cell["outputs"] = [{"output_type": "execute_result", "execution_count": 1,
                             "metadata": {}, "data": {"text/plain": [result]}}]
    facts_cell["id"] = hashlib.sha1(f"{ctx.run_id}:verified-facts:{facts_code}".encode("utf-8")).hexdigest()[:12]
    verified_index = next(index for index, cell in enumerate(cells)
                          if cell["cell_type"] == "markdown" and "Verified run facts" in "".join(cell["source"]))
    cells[verified_index + 1:verified_index + 1] = [
        _md("### Why this step\n\nRecords the values already computed from this run so the report can be traced to the analyzed row count, metric and dimensions."),
        facts_cell,
    ]
    for index, cell in enumerate(cells):
        seed = f"{ctx.run_id}:{index}:{''.join(cell['source'])}".encode("utf-8")
        cell["id"] = hashlib.sha1(seed).hexdigest()[:12]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(as_jsonable(nb), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path
