"""Generate presentation figures from the scores CSVs.

Outputs PNGs to data/plots/.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import SCORES_DIR

PLOTS_DIR = SCORES_DIR.parent / "plots"

MODELS = ["gemma4", "gpt-5.4-mini"]
MODEL_LABELS = {"gemma4": "Gemma 4", "gpt-5.4-mini": "GPT-5.4-mini"}
SPLIT_LABELS = {"curated": "NB-Curated\n(open-ended)", "wildchat": "NB-WildChat\n(user queries)"}

# Consistent colors across all figures: one per model
COLORS = {"gemma4": "#4C72B0", "gpt-5.4-mini": "#DD8452"}

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def load_summary() -> pd.DataFrame:
    """Build a long-format summary: (model, split, metric, value)."""
    rows = []
    for m in MODELS:
        df = pd.read_csv(SCORES_DIR / f"{m}_scores.csv")
        for split in ["curated", "wildchat"]:
            sub = df[df["split"] == split]
            rows.append({
                "model": m, "split": split,
                "distinct_k": sub["distinct_k"].mean(),
                "utility_k": sub["utility_k"].mean(),
                "embedding_diversity": sub["embedding_diversity"].mean(),
                "ngram_1": sub["ngram_1"].mean(),
                "ngram_2": sub["ngram_2"].mean(),
                "ngram_3": sub["ngram_3"].mean(),
                "mean_quality": sub["mean_quality"].mean(),
                "n": len(sub),
            })
    return pd.DataFrame(rows)


def plot_metric_disagreement(summary: pd.DataFrame, out_path: Path):
    """Main slide-3 figure: distinct_k (left) vs embedding_diversity (right).

    One panel per metric, 4 bars each (model × split). Color = model, hatch =
    WildChat split. Designed to make the WildChat collapse visually obvious:
    distinct_k drops to 1.0 for both models on WildChat, but embedding
    diversity stays nonzero.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Order: Gemma-Curated, Gemma-WildChat, GPT-Curated, GPT-WildChat
    configs = [
        ("gemma4", "curated"),
        ("gemma4", "wildchat"),
        ("gpt-5.4-mini", "curated"),
        ("gpt-5.4-mini", "wildchat"),
    ]
    x_labels = [f"{MODEL_LABELS[m]}\n{s.capitalize()}" for m, s in configs]
    x = np.arange(len(configs))
    bar_colors = [COLORS[m] for m, _ in configs]
    bar_hatches = ["" if s == "curated" else "///" for _, s in configs]

    # --- Panel 1: distinct_k (functional distinctness) ---
    ax = axes[0]
    vals = [summary[(summary.model == m) & (summary.split == s)]["distinct_k"].iloc[0]
            for m, s in configs]
    bars = ax.bar(x, vals, color=bar_colors, edgecolor="black", linewidth=0.8)
    for bar, h in zip(bars, bar_hatches):
        bar.set_hatch(h)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.2f}",
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("distinct_k  (functionally distinct classes / 10)")
    ax.set_ylim(0, 2.6)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.2, alpha=0.7,
               label="distinct_k = 1.0 (no functional diversity)")
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # --- Panel 2: embedding diversity (semantic) ---
    ax = axes[1]
    vals = [summary[(summary.model == m) & (summary.split == s)]["embedding_diversity"].iloc[0]
            for m, s in configs]
    bars = ax.bar(x, vals, color=bar_colors, edgecolor="black", linewidth=0.8)
    for bar, h in zip(bars, bar_hatches):
        bar.set_hatch(h)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.2f}",
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Embedding diversity  (mean pairwise cosine dist.)")
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Shared legend: colors = models, hatch = WildChat
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor=COLORS["gemma4"], edgecolor="black", label="Gemma 4"),
        Patch(facecolor=COLORS["gpt-5.4-mini"], edgecolor="black", label="GPT-5.4-mini"),
        Patch(facecolor="white", edgecolor="black", label="Curated"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="WildChat"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Wrote {out_path}")


def plot_all_metrics_normalized(summary: pd.DataFrame, out_path: Path):
    """Backup figure: all 5 diversity metrics normalized per-metric, grouped
    by model×split. Shows the full metric landscape.
    """
    metrics = ["distinct_k", "utility_k", "embedding_diversity", "ngram_1", "ngram_2"]
    metric_labels = ["distinct_k", "utility_k", "emb. div.", "1-gram div.", "2-gram div."]

    # Normalize each metric to [0, 1] using its own max across the 4 cells
    norm = summary.copy()
    for m in metrics:
        mx = norm[m].max()
        if mx > 0:
            norm[m] = norm[m] / mx

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(metrics))
    width = 0.2

    configs = [
        ("gemma4", "curated", "Gemma 4 — Curated", COLORS["gemma4"], None),
        ("gemma4", "wildchat", "Gemma 4 — WildChat", COLORS["gemma4"], "///"),
        ("gpt-5.4-mini", "curated", "GPT-5.4-mini — Curated", COLORS["gpt-5.4-mini"], None),
        ("gpt-5.4-mini", "wildchat", "GPT-5.4-mini — WildChat", COLORS["gpt-5.4-mini"], "///"),
    ]

    for i, (m, split, label, color, hatch) in enumerate(configs):
        row = norm[(norm["model"] == m) & (norm["split"] == split)].iloc[0]
        vals = [row[metric] for metric in metrics]
        ax.bar(
            x + (i - 1.5) * width, vals, width,
            color=color, edgecolor="black", linewidth=0.6,
            hatch=hatch, label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Metric value (normalized to max across cells)")
    ax.legend(loc="upper right", frameon=False, ncol=2)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Wrote {out_path}")


def plot_quality(summary: pd.DataFrame, out_path: Path):
    """Quality bar chart — the third axis of the finding."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(2)  # two splits
    width = 0.35

    for i, m in enumerate(MODELS):
        sub = summary[summary["model"] == m].set_index("split")
        vals = [sub.loc[s, "mean_quality"] for s in ["curated", "wildchat"]]
        bars = ax.bar(
            x + (i - 0.5) * width, vals, width,
            color=COLORS[m], edgecolor="black", linewidth=0.6,
            label=MODEL_LABELS[m],
        )
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}",
                        (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABELS[s] for s in ["curated", "wildchat"]])
    ax.set_ylabel("Mean quality score (Gemini judge, 1-10)")
    ax.set_ylim(0, 10)
    ax.axhline(5, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Wrote {out_path}")


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = load_summary()
    print("\nSummary of means per (model, split):")
    print(summary.to_string(index=False))
    print()

    plot_metric_disagreement(summary, PLOTS_DIR / "slide3_disagreement.png")
    plot_all_metrics_normalized(summary, PLOTS_DIR / "slide3_all_metrics.png")
    plot_quality(summary, PLOTS_DIR / "slide3_quality.png")

    # Save the summary numbers for reference
    summary.to_csv(PLOTS_DIR / "summary.csv", index=False)
    print(f"\nAll figures in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
