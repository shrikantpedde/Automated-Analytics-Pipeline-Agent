"""Reusable chart helpers for statistical diagnostics."""
from __future__ import annotations
from pathlib import Path
from typing import Any

MAX_POINT_VISUAL_ROWS = 25_000


# Enterprise C-suite color palette
NAVY = "#1A365D"  # Primary text, titles, axis labels
SLATE = "#4A5568"  # Secondary text, grid lines, borders
ACCENT_ORANGE = "#DD6B20"  # Primary bars, highlights

# Custom diverging colormap for correlation heatmap: Navy -> White -> Accent Orange
def _create_diverging_colormap():
    """Create custom diverging colormap from Navy to White to Accent Orange."""
    import matplotlib.colors as mcolors
    import numpy as np

    # Define colors at specific points: negative (navy), zero (white), positive (orange)
    colors = [NAVY, "#FFFFFF", ACCENT_ORANGE]
    positions = [0.0, 0.5, 1.0]

    # Create LinearSegmentedColormap for the negative side (navy to white)
    neg_cmap = mcolors.LinearSegmentedColormap.from_list(
        "neg_cmap", [NAVY, "#FFFFFF"], N=256
    )

    # Create LinearSegmentedColormap for the positive side (white to orange)
    pos_cmap = mcolors.LinearSegmentedColormap.from_list(
        "pos_cmap", ["#FFFFFF", ACCENT_ORANGE], N=256
    )

    # Combine using a custom colormap
    return mcolors.LinearSegmentedColormap.from_list(
        "enterprise_diverging", [(0.0, NAVY), (0.5, "#FFFFFF"), (1.0, ACCENT_ORANGE)], N=256
    )


def save_diagnostic_charts(frame: Any, analysis: dict[str, Any], output_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import pandas as pd
    import seaborn as sns

    # Set global Seaborn theme with enterprise palette
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "axes.facecolor": "white",
        "axes.edgecolor": SLATE,
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": NAVY,
        "grid.color": SLATE,
        "grid.alpha": 0.3,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    numeric_cols = [c for c in ("gmv", "freight_value", "item_count", "delivery_days", "delivery_delay_days", "average_review_score") if c in frame.columns]
    if len(numeric_cols) >= 2:
        correlation_frame = frame[numeric_cols]
        sampled_rows = len(correlation_frame) > MAX_POINT_VISUAL_ROWS
        if len(correlation_frame) > MAX_POINT_VISUAL_ROWS:
            correlation_frame = correlation_frame.sample(n=MAX_POINT_VISUAL_ROWS, random_state=42)
        corr = correlation_frame.corr(method="pearson", numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))

        # Use custom diverging colormap for enterprise heatmap
        cmap = _create_diverging_colormap()
        image = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(corr.index)), corr.index)
        sample_note = f" (deterministic sample, n={len(correlation_frame):,})" if sampled_rows else ""
        ax.set_title(f"Order-level numeric correlation (Pearson){sample_note}", color=NAVY, fontsize=14, fontweight="bold")
        ax.set_xlabel("Feature", color=NAVY)
        ax.set_ylabel("Feature", color=NAVY)
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                value = corr.iloc[i, j]
                if pd.notna(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9, color=NAVY)
        cbar = fig.colorbar(image, ax=ax, label="Pearson r", shrink=0.8)
        cbar.ax.tick_params(colors=SLATE)
        cbar.ax.yaxis.label.set_color(NAVY)
        fig.tight_layout()
        path = output_dir / "correlation_heatmap.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(str(path))

    items = analysis.get("feature_importance", [])
    if items:
        selected = items[:12][::-1]
        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.38 * len(selected))))
        ax.barh([x["feature"] for x in selected], [x["mean_roc_auc_drop"] for x in selected], color=ACCENT_ORANGE)
        ax.set(title="SLA breach: permutation feature importance", xlabel="Held-out ROC AUC drop after shuffling", ylabel="Pre-delivery feature")
        ax.set_title("SLA breach: permutation feature importance", color=NAVY, fontsize=12, fontweight="bold")
        ax.set_xlabel("Held-out ROC AUC drop after shuffling", color=NAVY)
        ax.set_ylabel("Pre-delivery feature", color=NAVY)
        ax.axvline(0, color=SLATE, linewidth=0.8)
        ax.grid(axis="x", alpha=.25, color=SLATE)
        for spine in ax.spines.values():
            spine.set_color(SLATE)
        fig.tight_layout()
        path = output_dir / "delivery_feature_importance.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(str(path))
    return paths
