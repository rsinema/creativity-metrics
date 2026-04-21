"""Phase 5: Analysis & Comparison — correlations, model comparisons, visualizations."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR, SCORES_DIR

HUMAN_EVAL_PATH = DATA_DIR / "human_eval" / "human_ratings.csv"
FIGURES_DIR = DATA_DIR / "figures"
MODELS = ["gpt-5.4-mini", "gemma4"]

DIVERSITY_METRICS = [
    "distinct_k", "embedding_diversity", "ngram_1", "ngram_2", "ngram_3", "bertscore_diversity",
]
QUALITY_METRICS = ["mean_quality", "utility_k"]
ALL_METRICS = DIVERSITY_METRICS + QUALITY_METRICS

METRIC_LABELS = {
    "distinct_k": "Distinct$_k$",
    "utility_k": "Utility$_k$",
    "embedding_diversity": "Embedding Div.",
    "ngram_1": "Unigram Div.",
    "ngram_2": "Bigram Div.",
    "ngram_3": "Trigram Div.",
    "bertscore_diversity": "BERTScore Div.",
    "mean_quality": "Mean Quality",
    "human_diversity": "Human Diversity",
    "human_quality": "Human Quality",
}


def load_all_scores() -> pd.DataFrame:
    """Load and combine scores for all models."""
    frames = []
    for model in MODELS:
        path = SCORES_DIR / f"{model}_scores.csv"
        df = pd.read_csv(path)
        df["model"] = model
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_merged() -> pd.DataFrame:
    """Merge automatic scores with human ratings."""
    human = pd.read_csv(HUMAN_EVAL_PATH)
    frames = []
    for model in MODELS:
        scores = pd.read_csv(SCORES_DIR / f"{model}_scores.csv")
        h = human[human["model"] == model][["prompt_id", "human_diversity", "human_quality"]]
        merged = h.merge(scores, on="prompt_id")
        merged["model"] = model
        frames.append(merged)
    return pd.concat(frames, ignore_index=True)


# ── 1. Model Comparison Bar Chart ──────────────────────────────────────


def plot_model_comparison(all_scores: pd.DataFrame):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, metric in enumerate(ALL_METRICS):
        ax = axes[i]
        means = all_scores.groupby("model")[metric].mean()
        sems = all_scores.groupby("model")[metric].sem()

        colors = ["#4C72B0", "#DD8452"]
        bars = ax.bar(range(len(MODELS)), [means[m] for m in MODELS],
                      yerr=[sems[m] for m in MODELS], capsize=5, color=colors)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS, rotation=15, fontsize=9)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.set_ylabel("Score")

    fig.suptitle("Model Comparison Across All Metrics", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved model_comparison.png")


# ── 2. Cross-Metric Correlation Heatmap ────────────────────────────────


def plot_metric_correlation(all_scores: pd.DataFrame):
    corr = all_scores[ALL_METRICS].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(10, 8))
    labels = [METRIC_LABELS.get(m, m) for m in ALL_METRICS]
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        xticklabels=labels, yticklabels=labels,
        vmin=-1, vmax=1, ax=ax,
    )
    ax.set_title("Spearman Correlation Between Automatic Metrics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "metric_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved metric_correlation_heatmap.png")


# ── 3. Human vs Automatic Metric Correlations ─────────────────────────


def compute_human_correlations(merged: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman correlation between each automatic metric and human ratings."""
    rows = []
    for metric in ALL_METRICS:
        for human_col in ["human_diversity", "human_quality"]:
            r, p = stats.spearmanr(merged[metric], merged[human_col])
            rows.append({
                "metric": metric,
                "human_rating": human_col,
                "spearman_r": r,
                "p_value": p,
                "significant": p < 0.05,
            })
    return pd.DataFrame(rows)


def plot_human_correlations(corr_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, human_col, title in zip(
        axes,
        ["human_diversity", "human_quality"],
        ["Correlation with Human Diversity", "Correlation with Human Quality"],
    ):
        subset = corr_df[corr_df["human_rating"] == human_col].copy()
        subset = subset.sort_values("spearman_r", ascending=True)
        labels = [METRIC_LABELS.get(m, m) for m in subset["metric"]]

        colors = ["#2ecc71" if s else "#95a5a6" for s in subset["significant"]]
        ax.barh(range(len(labels)), subset["spearman_r"], color=colors)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Spearman r")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlim(-0.5, 0.8)

    # Legend
    from matplotlib.patches import Patch
    axes[1].legend(
        handles=[Patch(color="#2ecc71", label="p < 0.05"), Patch(color="#95a5a6", label="p >= 0.05")],
        loc="lower right",
    )

    fig.suptitle("How Well Do Automatic Metrics Predict Human Judgment?", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "human_correlations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved human_correlations.png")


# ── 4. Scatter Plots: Best Metrics vs Human Ratings ───────────────────


def plot_scatter_top_metrics(merged: pd.DataFrame, corr_df: pd.DataFrame):
    # Pick top 3 metrics by absolute correlation with human diversity
    div_corrs = corr_df[corr_df["human_rating"] == "human_diversity"]
    top3 = div_corrs.nlargest(3, "spearman_r")["metric"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"gpt-5.4-mini": "#4C72B0", "gemma4": "#DD8452"}

    for ax, metric in zip(axes, top3):
        for model in MODELS:
            subset = merged[merged["model"] == model]
            ax.scatter(
                subset[metric], subset["human_diversity"],
                label=model, alpha=0.6, color=colors[model], s=40,
            )
        r = div_corrs[div_corrs["metric"] == metric]["spearman_r"].iloc[0]
        ax.set_xlabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylabel("Human Diversity Rating")
        ax.set_title(f"{METRIC_LABELS.get(metric, metric)} (r={r:.2f})")
        ax.legend()

    fig.suptitle("Top Metrics vs Human Diversity Judgment", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scatter_top_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved scatter_top_metrics.png")


# ── 5. Split Analysis (Curated vs WildChat) ──────────────────────────


def plot_split_comparison(all_scores: pd.DataFrame):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, metric in enumerate(ALL_METRICS):
        ax = axes[i]
        data = all_scores.pivot_table(values=metric, index="split", columns="model", aggfunc="mean")
        data.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"], rot=0)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)

    fig.suptitle("Metric Scores by Split (Curated vs WildChat)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "split_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved split_comparison.png")


# ── Main ──────────────────────────────────────────────────────────────


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    all_scores = load_all_scores()
    merged = load_merged()
    print(f"  All scores: {len(all_scores)} rows ({all_scores['model'].value_counts().to_dict()})")
    print(f"  Merged with human: {len(merged)} rows")

    print("\n1. Model comparison...")
    plot_model_comparison(all_scores)

    print("\n2. Cross-metric correlations...")
    plot_metric_correlation(all_scores)

    print("\n3. Human judgment correlations...")
    corr_df = compute_human_correlations(merged)
    plot_human_correlations(corr_df)

    print("\n  Correlation table:")
    pivot = corr_df.pivot(index="metric", columns="human_rating", values="spearman_r")
    pivot.index = [METRIC_LABELS.get(m, m) for m in pivot.index]
    print(pivot.round(3).to_string())

    print("\n4. Scatter plots (top metrics vs human diversity)...")
    plot_scatter_top_metrics(merged, corr_df)

    print("\n5. Split comparison...")
    plot_split_comparison(all_scores)

    # Save correlation table as CSV
    corr_df.to_csv(FIGURES_DIR / "human_metric_correlations.csv", index=False)
    print("\n  Saved human_metric_correlations.csv")

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
