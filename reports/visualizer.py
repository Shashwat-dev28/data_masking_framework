"""
Report Generator
Creates comprehensive plots and summary tables from experiment results.
"""

import os
import warnings
from typing import List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from typing import Optional

warnings.filterwarnings("ignore")

# ── Aesthetic config ──────────────────────────────────────────────────────────
PALETTE = {
    "background":  "#0d1117",
    "surface":     "#161b22",
    "border":      "#30363d",
    "text":        "#e6edf3",
    "muted":       "#8b949e",
    "accent_blue": "#58a6ff",
    "accent_green":"#3fb950",
    "accent_orange":"#f0883e",
    "accent_red":  "#ff7b72",
    "accent_purple":"#bc8cff",
}

MODEL_COLORS = {
    "Logistic Regression": PALETTE["accent_blue"],
    "Random Forest":       PALETTE["accent_green"],
    "SVM":                 PALETTE["accent_orange"],
}

MASKER_ORDER = [
    "No Masking",
    "Random Noise (σ=0.05)",
    "Random Noise (σ=0.3)",
    "Generalization (bins=5)",
    "Suppression (rate=0.2)",
    "Pseudonymization",
    "Data Swapping (frac=0.3)",
]


def _apply_dark_style(fig, axes):
    fig.patch.set_facecolor(PALETTE["background"])
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(PALETTE["surface"])
        ax.tick_params(colors=PALETTE["text"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["border"])
        ax.grid(color=PALETTE["border"], linewidth=0.5, alpha=0.6)


def plot_accuracy_heatmap(eval_df: pd.DataFrame,
                           metric: str = "accuracy",
                           output_path: str = "accuracy_heatmap.png"):
    """Heatmap: masker × model, averaged over datasets."""
    pivot = (eval_df.groupby(["masker", "model"])[metric]
             .mean().unstack("model"))
    # Reorder rows
    rows = [r for r in MASKER_ORDER if r in pivot.index]
    pivot = pivot.reindex(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_dark_style(fig, [ax])

    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, annot=True, fmt=".3f",
        linewidths=0.5, linecolor=PALETTE["border"],
        cbar_kws={"label": metric.capitalize()},
        vmin=pivot.values.min() * 0.95,
    )
    ax.set_title(f"{metric.capitalize()} by Masking Technique & Model",
                 fontsize=13, pad=14, color=PALETTE["text"], fontweight="bold")
    ax.set_xlabel("Model", color=PALETTE["text"])
    ax.set_ylabel("Masking Technique", color=PALETTE["text"])
    ax.tick_params(axis="x", rotation=15)
    ax.tick_params(axis="y", rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(PALETTE["text"])
    cbar.ax.tick_params(colors=PALETTE["text"])
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["background"])
    plt.close(fig)
    return output_path


def plot_performance_degradation(eval_df: pd.DataFrame,
                                  metric: str = "accuracy",
                                  output_path: str = "degradation.png"):
    """
    Line chart showing performance degradation vs. baseline (No Masking)
    for each model, averaged across datasets.
    """
    avg = eval_df.groupby(["masker", "model"])[metric].mean().reset_index()

    baseline = avg[avg["masker"] == "No Masking"].set_index("model")[metric]
    avg["delta"] = avg.apply(
        lambda r: r[metric] - baseline.get(r["model"], r[metric]), axis=1)

    models = avg["model"].unique()
    rows = [r for r in MASKER_ORDER if r in avg["masker"].unique()]

    fig, ax = plt.subplots(figsize=(12, 5))
    _apply_dark_style(fig, [ax])

    x = np.arange(len(rows))
    for model in models:
        sub = avg[avg["model"] == model].set_index("masker").reindex(rows)
        color = MODEL_COLORS.get(model, PALETTE["accent_purple"])
        ax.plot(x, sub["delta"].values, marker="o", linewidth=2,
                color=color, label=model, markersize=7, zorder=3)
        ax.fill_between(x, 0, sub["delta"].values,
                        alpha=0.08, color=color)

    ax.axhline(0, color=PALETTE["muted"], linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(rows, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel(f"Δ {metric.capitalize()} vs No Masking", color=PALETTE["text"])
    ax.set_title("Performance Degradation by Masking Technique",
                 fontsize=13, fontweight="bold", color=PALETTE["text"], pad=12)
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["background"])
    plt.close(fig)
    return output_path


def plot_utility_vs_performance(eval_df: pd.DataFrame,
                                 utility_df: pd.DataFrame,
                                 output_path: str = "utility_vs_perf.png"):
    """Scatter: utility score vs accuracy, coloured by masker, shaped by model."""
    merged = (eval_df.groupby(["masker", "model"])["accuracy"]
              .mean().reset_index()
              .merge(utility_df.groupby("masker")["overall_utility_score"]
                     .mean().reset_index(), on="masker"))

    fig, ax = plt.subplots(figsize=(9, 6))
    _apply_dark_style(fig, [ax])

    maskers = merged["masker"].unique()
    cmap = plt.cm.get_cmap("tab10", len(maskers))
    masker_color = {m: cmap(i) for i, m in enumerate(maskers)}

    markers = {"Logistic Regression": "o", "Random Forest": "s", "SVM": "^"}

    for _, row in merged.iterrows():
        ax.scatter(row["overall_utility_score"], row["accuracy"],
                   c=[masker_color[row["masker"]]],
                   marker=markers.get(row["model"], "o"),
                   s=90, edgecolors="white", linewidths=0.5, zorder=4)

    # Legends
    masker_patches = [mpatches.Patch(color=masker_color[m], label=m)
                      for m in maskers]
    model_handles  = [plt.Line2D([0], [0], marker=mk, color="w",
                                  markerfacecolor=PALETTE["muted"],
                                  markersize=9, label=mod)
                      for mod, mk in markers.items()]

    l1 = ax.legend(handles=masker_patches, title="Masker",
                   loc="lower right", fontsize=7.5,
                   facecolor=PALETTE["surface"], edgecolor=PALETTE["border"],
                   labelcolor=PALETTE["text"],
                   title_fontsize=8)
    l1.get_title().set_color(PALETTE["text"])
    ax.add_artist(l1)
    l2 = ax.legend(handles=model_handles, title="Model",
                   loc="lower left", fontsize=7.5,
                   facecolor=PALETTE["surface"], edgecolor=PALETTE["border"],
                   labelcolor=PALETTE["text"],
                   title_fontsize=8)
    l2.get_title().set_color(PALETTE["text"])

    ax.set_xlabel("Utility Score (composite)", color=PALETTE["text"])
    ax.set_ylabel("Accuracy", color=PALETTE["text"])
    ax.set_title("Data Utility vs. Model Accuracy Trade-off",
                 fontsize=13, fontweight="bold", color=PALETTE["text"], pad=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["background"])
    plt.close(fig)
    return output_path


def plot_per_dataset_f1(eval_df: pd.DataFrame,
                         output_path: str = "per_dataset_f1.png"):
    """Grouped bar chart: F1 per dataset × model, for each masker."""
    datasets = eval_df["dataset"].unique()
    maskers  = [m for m in MASKER_ORDER if m in eval_df["masker"].unique()]
    models   = eval_df["model"].unique()

    fig, axes = plt.subplots(1, len(maskers), figsize=(4 * len(maskers), 5),
                              sharey=True)
    _apply_dark_style(fig, axes)
    fig.suptitle("F1 Score per Dataset & Model by Masking Technique",
                 fontsize=13, fontweight="bold", color=PALETTE["text"], y=1.01)

    x     = np.arange(len(datasets))
    width = 0.25

    for ax, masker in zip(axes, maskers):
        sub = eval_df[eval_df["masker"] == masker]
        for i, model in enumerate(models):
            vals = [sub[(sub["dataset"] == d) & (sub["model"] == model)]["f1"]
                    .mean() for d in datasets]
            color = MODEL_COLORS.get(model, PALETTE["accent_purple"])
            ax.bar(x + i * width, vals, width, label=model,
                   color=color, alpha=0.85, edgecolor=PALETTE["border"])

        ax.set_xticks(x + width)
        ax.set_xticklabels(datasets, rotation=25, ha="right", fontsize=8)
        ax.set_title(masker, fontsize=8, color=PALETTE["muted"], pad=4)
        ax.set_ylim(0, 1.05)

    axes[0].set_ylabel("F1 Score", color=PALETTE["text"])
    handles = [mpatches.Patch(color=MODEL_COLORS.get(m, PALETTE["accent_purple"]),
                               label=m) for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               facecolor=PALETTE["surface"], edgecolor=PALETTE["border"],
               labelcolor=PALETTE["text"], fontsize=9, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["background"])
    plt.close(fig)
    return output_path


def plot_utility_breakdown(utility_df: pd.DataFrame,
                            output_path: str = "utility_breakdown.png"):
    """Stacked bar: KS, MI, and correlation components of utility."""
    avg = utility_df.groupby("masker")[
        ["avg_mutual_info", "avg_ks_statistic", "overall_utility_score"]
    ].mean().reset_index()

    rows = [r for r in MASKER_ORDER if r in avg["masker"].values]
    avg = avg.set_index("masker").reindex(rows).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    _apply_dark_style(fig, [ax])

    x = np.arange(len(rows))
    ax.bar(x - 0.25, avg["avg_mutual_info"].clip(0, 1), 0.25,
           label="Avg MI Score", color=PALETTE["accent_blue"], alpha=0.85)
    ax.bar(x,        1 - avg["avg_ks_statistic"].clip(0, 1), 0.25,
           label="1 – Avg KS Stat", color=PALETTE["accent_green"], alpha=0.85)
    ax.bar(x + 0.25, avg["overall_utility_score"], 0.25,
           label="Overall Utility", color=PALETTE["accent_orange"], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(rows, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Score [0–1]", color=PALETTE["text"])
    ax.set_title("Data Utility Component Breakdown by Masking Technique",
                 fontsize=13, fontweight="bold", color=PALETTE["text"], pad=12)
    ax.set_ylim(0, 1.15)
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["background"])
    plt.close(fig)
    return output_path


def generate_summary_table(eval_df: pd.DataFrame,
                            utility_df: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy summary DataFrame."""
    perf = (eval_df.groupby(["masker", "model"])
            .agg(accuracy=("accuracy", "mean"),
                 f1=("f1", "mean"),
                 roc_auc=("roc_auc", "mean"))
            .round(4).reset_index())

    util = (utility_df.groupby("masker")
            .agg(utility_score=("overall_utility_score", "mean"),
                 avg_ks=("avg_ks_statistic", "mean"),
                 corr_delta=("correlation_delta", "mean"))
            .round(4).reset_index())

    return perf.merge(util, on="masker", how="left")


def generate_full_report(eval_df: pd.DataFrame,
                          utility_df: pd.DataFrame,
                          output_dir: str = "reports") -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    paths.append(plot_accuracy_heatmap(
        eval_df, "accuracy",
        os.path.join(output_dir, "1_accuracy_heatmap.png")))
    paths.append(plot_performance_degradation(
        eval_df, "accuracy",
        os.path.join(output_dir, "2_performance_degradation.png")))
    paths.append(plot_utility_vs_performance(
        eval_df, utility_df,
        os.path.join(output_dir, "3_utility_vs_performance.png")))
    paths.append(plot_per_dataset_f1(
        eval_df,
        os.path.join(output_dir, "4_per_dataset_f1.png")))
    paths.append(plot_utility_breakdown(
        utility_df,
        os.path.join(output_dir, "5_utility_breakdown.png")))

    summary = generate_summary_table(eval_df, utility_df)
    csv_path = os.path.join(output_dir, "summary_table.csv")
    summary.to_csv(csv_path, index=False)
    paths.append(csv_path)
    return paths



