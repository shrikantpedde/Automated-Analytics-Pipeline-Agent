from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
from src.analytics_guardrails import classify_column_role, is_internal_column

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

def make_charts(
    frame: pd.DataFrame,
    charts_dir: str | Path,
    chart_titles: dict[str, Any] | None = None,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(charts_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    chart_titles = chart_titles or {}
    target_label = str(chart_titles.get("target_metric") or "Primary metric")
    distribution_title = str(chart_titles.get("distribution") or f"Review {target_label} dispersion.")
    numeric = [
        col for col in frame.select_dtypes(include="number").columns
        if not is_internal_column(str(col))
        and classify_column_role(str(col), frame[col].dropna().head(100).tolist(), str(frame[col].dtype)) != "identifier"
    ][:4]
    if numeric:
        fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 3.5), squeeze=False)
        for ax, col in zip(axes[0], numeric):
            frame[col].dropna().plot(kind="hist", bins=25, ax=ax, color="#4776A8", edgecolor="white")
            title = distribution_title if str(col) == target_label.casefold().replace(" ", "_") or str(col).casefold() == target_label.casefold() else f"Review {str(col).replace('_', ' ')} variability."
            ax.set_title(title, fontsize=9); ax.set_xlabel(str(col))
        fig.tight_layout()
        path = out / "numeric_distributions.png"
        fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
        paths.append(str(path))
    dimensions = chart_titles.get("dimensions") or {}
    text_columns = [
        col for col in frame.select_dtypes(include=["object", "string", "category"]).columns
        if not is_internal_column(str(col))
        and classify_column_role(str(col), frame[col].dropna().head(100).tolist(), str(frame[col].dtype))
        not in {"free_text", "identifier", "internal_metadata"}
    ]
    categories = [column for column in text_columns if column in dimensions][:2]
    if not categories:
        categories = [
            column for column in text_columns
            if 1 < frame[column].nunique(dropna=True) <= max(20, int(len(frame) * 0.05))
        ][:2]
    for col in categories:
        grouped = frame[col].astype("string").fillna("(missing)").value_counts(dropna=False)
        counts = grouped.head(12).sort_values()
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(counts) + 1.2)))
        counts.plot(kind="barh", ax=ax, color="#55A868", edgecolor="none")
        max_c = float(counts.max()) if not counts.empty else 1.0
        ax.set_xlim(0, max_c * 1.25)
        total = int(grouped.sum())
        top = str(grouped.index[0])
        share = float(grouped.iloc[0] / total * 100) if total else 0.0
        title = str(dimensions.get(col) or f"Review {col.replace('_', ' ')} mix: {top} accounts for {share:.2f}% of rows.")
        ax.set_title(title, fontsize=10, fontweight="bold")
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
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)
        paths.append(str(path))
    return paths
