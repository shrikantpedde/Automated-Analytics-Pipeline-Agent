from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd

from .quality import quality_metrics

def profile_frame(frame: pd.DataFrame) -> dict[str, Any]:
    columns = []
    for name in frame.columns:
        s = frame[name]
        item: dict[str, Any] = {"name": str(name), "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
                               "missing": int(s.isna().sum()), "missing_pct": round(float(s.isna().mean() * 100), 2),
                               "unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s):
            numeric = pd.to_numeric(s, errors="coerce").dropna()
            if len(numeric):
                item.update(min=float(numeric.min()), median=float(numeric.median()), max=float(numeric.max()), mean=float(numeric.mean()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            vals = s.dropna()
            if len(vals):
                item.update(min=str(vals.min()), max=str(vals.max()))
        columns.append(item)
    return {"rows_in_profile": int(len(frame)), "columns": columns, "quality": quality_metrics(frame)}

def make_charts(frame: pd.DataFrame, charts_dir: str | Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(charts_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    numeric = list(frame.select_dtypes(include="number").columns[:4])
    if numeric:
        fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 3.5), squeeze=False)
        for ax, col in zip(axes[0], numeric):
            frame[col].dropna().plot(kind="hist", bins=25, ax=ax, color="#4776A8", edgecolor="white")
            ax.set_title(str(col)); ax.set_xlabel(str(col))
        fig.tight_layout()
        path = out / "numeric_distributions.png"
        fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
        paths.append(str(path))
    categories = list(frame.select_dtypes(include=["object", "string", "category"]).columns[:2])
    for col in categories:
        counts = frame[col].astype("string").value_counts(dropna=True).head(12).sort_values()
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(counts) + 1.2)))
        counts.plot(kind="barh", ax=ax, color="#55A868", edgecolor="none")
        max_c = float(counts.max()) if not counts.empty else 1.0
        ax.set_xlim(0, max_c * 1.25)
        ax.set_title(f"Top Categories: {col}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Frequency / Rows")
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", visible=False)
        for p in ax.patches:
            val = p.get_width()
            ax.annotate(f"{int(round(val)):,}",
                        (val + max_c * 0.015, p.get_y() + p.get_height() / 2),
                        va="center", ha="left", fontsize=9)
        fig.tight_layout()
        path = out / f"category_{len(paths)+1}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
        paths.append(str(path))
    return paths
