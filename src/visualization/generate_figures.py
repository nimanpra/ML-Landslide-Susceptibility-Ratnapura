"""
Generate publication-quality figures for the manuscript.

Figures:
  1. Study area map with landslide inventory
  2. Conditioning factors (3x3 grid)
  3. Feature importance comparison
  4. ROC curves
  5. Confusion matrices
  6. Landslide susceptibility map
  7. Model performance comparison bar chart

Author: Prasad Nimantha Madusanka Ukwatta Hewage
Contact: pnmadusanka@lincoln.edu.my
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent.parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

DPI = 300

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})


def plot_roc_curves(results_dict, output_path=None):
    """
    Plot ROC curves from model evaluation results.

    Parameters
    ----------
    results_dict : dict
        Model name -> {"roc_curve": {"fpr": [...], "tpr": [...]},
                       "auc_roc": float}
    output_path : Path, optional
        If provided, save figure to this path.
    """
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results_dict)))

    for (name, data), color in zip(
        sorted(results_dict.items(),
               key=lambda x: x[1]["auc_roc"], reverse=True),
        colors
    ):
        fpr = data["roc_curve"]["fpr"]
        tpr = data["roc_curve"]["tpr"]
        auc = data["auc_roc"]
        ax.plot(fpr, tpr, color=color, linewidth=1.8,
                label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for Landslide Susceptibility Models")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    return fig


def plot_confusion_matrices(cm_dict, output_path=None):
    """
    Plot confusion matrices for top models.

    Parameters
    ----------
    cm_dict : dict
        Model name -> 2x2 numpy array
    """
    n = len(cm_dict)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4))
    if n == 1:
        axes = [axes]

    for idx, (name, cm) in enumerate(cm_dict.items()):
        ax = axes[idx]
        total = cm.sum()
        cm_pct = cm / total * 100

        sns.heatmap(cm, annot=False, cmap="Blues", ax=ax,
                    xticklabels=["Non-LS", "Landslide"],
                    yticklabels=["Non-LS", "Landslide"],
                    cbar=False, linewidths=1, linecolor="white")

        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.5,
                        f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                        ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > total * 0.3 else "black")

        acc = (cm[0, 0] + cm[1, 1]) / total * 100
        ax.set_title(f"{name}\nAcc: {acc:.1f}%", fontweight="bold")
        ax.set_ylabel("Actual" if idx == 0 else "")
        ax.set_xlabel("Predicted")

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    return fig


def plot_feature_importance(importance_dict, output_path=None):
    """
    Plot horizontal bar charts of feature importance for multiple models.

    Parameters
    ----------
    importance_dict : dict
        Model name -> DataFrame with "feature" and "importance_pct" columns
    """
    n = len(importance_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5.5), sharey=True)
    if n == 1:
        axes = [axes]

    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    for idx, (name, df) in enumerate(importance_dict.items()):
        ax = axes[idx]
        sorted_df = df.sort_values("importance_pct")
        ax.barh(sorted_df["feature"], sorted_df["importance_pct"],
                color=colors[idx % len(colors)], edgecolor="white")
        ax.set_xlabel("Importance (%)")
        ax.set_title(name, fontweight="bold")

    fig.suptitle("Feature Importance Ranking", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if output_path:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    return fig


def plot_susceptibility_map(susceptibility_array, extent, output_path=None):
    """
    Plot the final susceptibility map with 5-class classification.

    Parameters
    ----------
    susceptibility_array : 2D numpy array
        Continuous probability values [0, 1]
    extent : list
        [lon_min, lon_max, lat_min, lat_max]
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6.5))

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "susc", ["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"], N=256
    )

    im = ax.imshow(susceptibility_array, cmap=cmap, vmin=0, vmax=1,
                   extent=extent, aspect="auto", origin="lower")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, label="Susceptibility Index")
    cbar.set_ticks([0.1, 0.3, 0.5, 0.7, 0.9])
    cbar.set_ticklabels(["Very Low", "Low", "Moderate", "High", "Very High"])

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Landslide Susceptibility Map (Random Forest)")

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    return fig


def main():
    print("Figure Generation Module")
    print("=" * 50)
    print()
    print("This module provides plotting functions.")
    print("Import and call with model results data.")
    print()
    print("Functions:")
    print("  plot_roc_curves()")
    print("  plot_confusion_matrices()")
    print("  plot_feature_importance()")
    print("  plot_susceptibility_map()")


if __name__ == "__main__":
    main()
