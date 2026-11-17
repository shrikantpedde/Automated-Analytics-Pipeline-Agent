"""analytics_visualizer.py - publication-grade charts for the DataPilot BI pipeline.

Produces 300 DPI PNGs only. This module never touches CSV/JSON files, so a chart
can never leak image bytes into a tabular export.

Charts
------
* category_revenue.png  - top-N product categories by GMV (share of total labelled)
* monthly_revenue.png   - GMV trend by purchase month
* state_revenue.png     - top-N customer states by GMV

Design rules enforced here
--------------------------
* Backend is forced to Agg *before* pyplot is imported (no GUI, no thread issues).
* Every figure is closed in a ``finally`` block (no leaked figures / memory).
* Files are written to ``<name>.png.tmp`` and atomically renamed, then re-opened with
  Pillow to prove they are valid PNGs with >= 299 DPI metadata.
* ``$`` in labels is escaped for Matplotlib mathtext, so "R$ 1.2M (10%) ... R$ 3M"
  can never be swallowed as a math expression.
* Value labels get head-room on the axis so nothing is clipped.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # must happen before pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from PIL import Image  # noqa: E402

LOG = logging.getLogger("datapilot.visuals")

# ------------------------------------------------------------------ palette
CORP_BLUE = "#1f77b4"   # primary series colour (matplotlib "tab:blue")
NAVY = "#1f3864"        # titles
INK = "#262626"         # axis text
GREY = "#595959"        # subtitles / captions
GRID = "#d9d9d9"
ACCENT = "#ff7f0e"      # highlights (peak marker)

DPI = 300
MIN_DPI_ON_DISK = 299   # Pillow reports 299.9994 for 300 because PNG stores px/metre

_RC = {
    "figure.dpi": 100,
    "savefig.dpi": DPI,
    "font.family": "DejaVu Sans",      # ships with matplotlib: always available
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 11,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.usetex": False,
}


# ------------------------------------------------------------------ result type
@dataclass(frozen=True)
class ChartResult:
    key: str
    path: Path
    title: str
    caption: str
    alt_text: str


# ------------------------------------------------------------------ formatting
def _mpl(text: str) -> str:
    """Escape '$' so Matplotlib mathtext never interprets currency symbols."""
    return str(text).replace("$", r"\$")


def fmt_brl(value: float | int | None, decimals: int = 1) -> str:
    """Compact BRL: 1_234_567 -> 'R$ 1.2M', 1_500 -> 'R$ 1.5K', 12 -> 'R$ 12'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    sign = "-" if value < 0 else ""
    v = abs(float(value))
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= threshold:
            num = f"{v / threshold:.{decimals}f}"
            if "." in num:
                num = num.rstrip("0").rstrip(".")
            return f"{sign}R$ {num}{suffix}"
    return f"{sign}R$ {v:,.0f}"


def pretty_label(raw: object, max_len: int = 34) -> str:
    """'bed_bath_table' -> 'Bed Bath Table'; long labels are ellipsised."""
    text = str(raw).replace("_", " ").strip().title() or "Unknown"
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "\u2026"


# ------------------------------------------------------------------ I/O helpers
def _verify_png(path: Path) -> None:
    with Image.open(path) as img:
        img.verify()  # structural check
    with Image.open(path) as img:  # verify() invalidates the handle; reopen
        width, height = img.size
        dpi = img.info.get("dpi", (0, 0))[0]
    if width < 1200 or height < 600:
        raise ValueError(f"{path.name}: unexpectedly small image {width}x{height}px")
    if dpi < MIN_DPI_ON_DISK:
        raise ValueError(f"{path.name}: DPI metadata is {dpi}, expected >= {MIN_DPI_ON_DISK}")


def _save(fig: plt.Figure, path: Path) -> Path:
    """Atomic, verified PNG save. Always closes the figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        fig.savefig(tmp, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.25, facecolor="white")
        os.replace(tmp, path)
        _verify_png(path)
    finally:
        plt.close(fig)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    LOG.info("wrote %s", path)
    return path


def _require(df: pd.DataFrame, columns: list[str], name: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"{name}: no rows - refusing to draw an empty chart")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}; have {list(df.columns)}")
    out = df.copy()
    for col in columns:
        if col != "category" and col != "month" and col != "customer_state":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=columns)
    if out.empty:
        raise ValueError(f"{name}: all rows were null after numeric coercion")
    return out


def _horizontal_bar(
    df: pd.DataFrame, label_col: str, title: str, subtitle: str, xlabel: str,
    total: float, path: Path, top_n: int,
    stat_suffix: str = "",
) -> Path:
    data = df.sort_values("gmv", ascending=False).head(top_n).iloc[::-1]  # largest on top
    n = len(data)
    labels = [pretty_label(v) for v in data[label_col]]
    values = data["gmv"].to_numpy(dtype=float)
    vmax = float(values.max())

    with sns.axes_style("whitegrid"), plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10.5, max(4.6, 0.46 * n + 2.0)))
        bars = ax.barh(labels, values, color=CORP_BLUE, edgecolor="none", height=0.68)
        ax.set_xlim(0, vmax * 1.30)  # head-room: value labels are never clipped
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _p: _mpl(fmt_brl(x))))
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        ax.set_title(title, loc="left", pad=26)
        # Add n= and stat info to subtitle
        full_subtitle = subtitle
        if stat_suffix:
            full_subtitle += f"  {stat_suffix}"
        ax.text(0, 1.02, full_subtitle, transform=ax.transAxes, fontsize=9.5, color=GREY, va="bottom")
        for bar, val in zip(bars, values):
            share = (val / total) if total else 0.0
            ax.text(
                val + vmax * 0.012, bar.get_y() + bar.get_height() / 2,
                _mpl(f"{fmt_brl(val, 2)}  ({share:.1%})"),
                va="center", ha="left", fontsize=9, color=INK,
            )
        fig.tight_layout()
        return _save(fig, path)


# ------------------------------------------------------------------ charts
def plot_category_revenue(df: pd.DataFrame, out_dir: Path, top_n: int = 15) -> ChartResult:
    data = df.copy()
    if "Category" in data.columns and "category" not in data.columns:
        data["category"] = data["Category"]
    if "Total_Revenue" in data.columns and "gmv" not in data.columns:
        data["gmv"] = data["Total_Revenue"]
    data = _require(data, ["category", "gmv"], "category_revenue")
    total = float(data["gmv"].sum())
    path = _horizontal_bar(
        data, "category",
        title=f"Top {min(top_n, len(data))} Product Categories by Gross Merchandise Value",
        subtitle="Share of total GMV in parentheses. Canceled and unavailable orders excluded; freight excluded.",
        xlabel="Gross Merchandise Value (BRL / R$)", total=total,
        path=Path(out_dir) / "category_revenue.png", top_n=top_n,
    )
    top = data.sort_values("gmv", ascending=False).iloc[0]
    return ChartResult(
        key="category_revenue", path=path,
        title="Top product categories by GMV",
        caption=f"Top {min(top_n, len(data))} product categories by GMV; "
                f"{pretty_label(top['category'])} leads with {top['gmv'] / total:.1%} of total.",
        alt_text="Horizontal bar chart of the top product categories ranked by gross merchandise value.",
    )


def plot_state_revenue(df: pd.DataFrame, out_dir: Path, top_n: int = 10) -> ChartResult:
    data = _require(df, ["customer_state", "gmv"], "state_revenue")
    total = float(data["gmv"].sum())
    path = _horizontal_bar(
        data, "customer_state",
        title=f"Top {min(top_n, len(data))} Customer States by Gross Merchandise Value",
        subtitle="Share of total GMV in parentheses. Canceled and unavailable orders excluded.",
        xlabel="Gross merchandise value (BRL)", total=total,
        path=Path(out_dir) / "state_revenue.png", top_n=top_n,
    )
    top = data.sort_values("gmv", ascending=False).iloc[0]
    return ChartResult(
        key="state_revenue", path=path,
        title="GMV by customer state",
        caption=f"Top {min(top_n, len(data))} customer states by GMV; "
                f"{str(top['customer_state']).upper()} accounts for {top['gmv'] / total:.1%} of total.",
        alt_text="Horizontal bar chart of customer states ranked by gross merchandise value.",
    )


def plot_monthly_revenue(df: pd.DataFrame, out_dir: Path) -> ChartResult:
    data = _require(df, ["month", "gmv"], "monthly_revenue").sort_values("month").reset_index(drop=True)
    x = list(range(len(data)))
    gmv = data["gmv"].to_numpy(dtype=float)
    peak_i = int(gmv.argmax())
    step = max(1, math.ceil(len(data) / 12))  # <= ~12 tick labels, no overlap

    with sns.axes_style("whitegrid"), plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        ax.plot(x, gmv, color=CORP_BLUE, linewidth=2.4, marker="o", markersize=5, zorder=3)
        ax.fill_between(x, gmv, color=CORP_BLUE, alpha=0.10, zorder=2)
        ax.scatter([peak_i], [gmv[peak_i]], color=ACCENT, s=70, zorder=4)
        ax.annotate(
            _mpl(f"Peak: {fmt_brl(gmv[peak_i])}\n{data.loc[peak_i, 'month']}"),
            xy=(peak_i, gmv[peak_i]), xytext=(0, 14), textcoords="offset points",
            ha="center", va="bottom", fontsize=9, color=INK,
        )
        ax.set_ylim(0, float(gmv.max()) * 1.22)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(data["month"].astype(str).tolist()[::step], rotation=45, ha="right")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _p: _mpl(fmt_brl(y))))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
        ax.set_xlabel("Purchase month")
        ax.set_ylabel("Gross merchandise value (BRL)")
        ax.set_title("Monthly Gross Merchandise Value", loc="left", pad=26)
        ax.text(0, 1.02, "Canceled and unavailable orders excluded. First and last months of an extract may be partial.",
                transform=ax.transAxes, fontsize=9.5, color=GREY, va="bottom")
        ax.grid(axis="y", alpha=0.3)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        path = _save(fig, Path(out_dir) / "monthly_revenue.png")

    return ChartResult(
        key="monthly_revenue", path=path,
        title="Monthly GMV trend",
        caption=f"Monthly GMV from {data['month'].iloc[0]} to {data['month'].iloc[-1]}; "
                f"peak month {data.loc[peak_i, 'month']} at {fmt_brl(gmv[peak_i])}.",
        alt_text="Line chart of gross merchandise value by purchase month with the peak month highlighted.",
    )


# ------------------------------------------------------------------ orchestration
def generate_all(frames: Mapping[str, pd.DataFrame], out_dir: Path, strict: bool = True) -> list[ChartResult]:
    """Render every chart whose input frame is present.

    strict=True (default): any failure raises, so a broken chart can never silently
    ship. strict=False logs and skips - only use for exploratory runs.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = (
        ("category_revenue", plot_category_revenue),
        ("monthly_revenue", plot_monthly_revenue),
        ("state_revenue", plot_state_revenue),
    )
    results: list[ChartResult] = []
    for key, fn in plan:
        if key not in frames:
            msg = f"input frame '{key}' not provided"
            if strict:
                raise KeyError(msg)
            LOG.warning("skipping chart: %s", msg)
            continue
        try:
            results.append(fn(frames[key], out_dir))
        except Exception:
            if strict:
                raise
            LOG.exception("chart '%s' failed; continuing (strict=False)", key)
    return results


if __name__ == "__main__":  # tiny smoke test: python analytics_visualizer.py
    logging.basicConfig(level=logging.INFO)
    demo = {
        "category_revenue": pd.DataFrame({"category": ["health_beauty", "watches_gifts", "bed_bath_table"],
                                          "gmv": [1_258_681.34, 1_205_005.68, 1_036_988.12]}),
        "monthly_revenue": pd.DataFrame({"month": ["2017-11", "2017-12", "2018-01"], "gmv": [1.1e6, 8.4e5, 1.0e6]}),
        "state_revenue": pd.DataFrame({"customer_state": ["SP", "RJ", "MG"], "gmv": [5.2e6, 1.8e6, 1.6e6]}),
    }
    for r in generate_all(demo, Path("demo_charts")):
        print(r.path)
