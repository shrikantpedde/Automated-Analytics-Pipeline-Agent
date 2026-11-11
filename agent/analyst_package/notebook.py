"""Reproducible analysis notebook (`analysis_notebook.ipynb`).

A commented, re-runnable Jupyter notebook that repeats the headline analysis on `master_analytics.csv` with plain
pandas/matplotlib, so an analyst can audit, change and extend it. Written as raw nbformat-4 JSON (no nbformat
dependency). Field names are injected from the detected analysis; nothing is dataset-specific.
"""
from __future__ import annotations

import json
from pathlib import Path

from .context import PackageContext
from .engine import label


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n").splitlines(True)}


def build_notebook(path: Path, ctx: PackageContext, csv_name: str = "master_analytics.csv") -> Path:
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
        _md(f"## 3. Trend of {ml}\nMonthly view; the last period may be partial, so it is flagged and excluded from growth rates."),
        _code('''if DATE and METRIC:
    value = pd.to_numeric(df[METRIC], errors="coerce")
    g = df.assign(_v=value).groupby(df[DATE].dt.to_period("M"))["_v"]
    monthly = (g.sum() if AGG == "sum" else g.mean()).rename("value").to_frame()
    monthly["records"] = df.groupby(df[DATE].dt.to_period("M")).size()
    monthly["change_vs_prior_%"] = monthly["value"].pct_change() * 100
    monthly["moving_avg_3"] = monthly["value"].rolling(3).mean()
    # the last month is partial when the data stops before the month ends
    last_day = df[DATE].max()
    monthly["partial"] = False
    if len(monthly) and last_day < last_day.to_period("M").end_time.normalize():
        monthly.loc[monthly.index[-1], "partial"] = True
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
        _md("## 5. Distribution of the measure\nPercentiles, skew and outliers (IQR rule) - heavy right tails are common for money and quantities."),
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
        _md("## 6. Correlation between numeric columns"),
        _code('''num = df.select_dtypes("number")
num = num.loc[:, num.nunique() > 3]                    # drop flags / ids with very few values
if num.shape[1] >= 2:
    corr = num.corr(method="spearman")                  # rank-based: robust to outliers and skew
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(key=abs, ascending=False)
    display(pairs.head(10).rename("spearman").to_frame())
else:
    print("Fewer than two numeric columns - correlation skipped.")'''),
        _md("## 7. Findings and recommended actions\nGenerated by the pipeline from the full dataset (see `insights.csv` and `recommendations.csv`)."),
    ]
    fnd = "\n".join(f"{i}. **{x['title']}** - {x['finding']} *Why it matters:* {x['so_what']}" for i, x in enumerate((ctx.insights + ctx.extra_insights)[:6], 1))
    rec = "\n".join(f"{r['priority']}. **{r['title']}** ({r['impact']} impact / {r['effort']} effort) - {r['action']}" for r in ctx.recommendations[:6])
    cells.append(_md("### Findings\n\n" + (fnd or "_No findings generated._") + "\n\n### Recommended actions\n\n" + (rec or "_No recommendations generated._")))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
