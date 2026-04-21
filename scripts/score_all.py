"""Run all metrics on generated responses and save results."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import RESPONSES_DIR, SCORES_DIR

ALL_METRICS = ["quality", "equivalence", "novelty_bench", "embedding", "ngram", "bertscore"]


METRIC_COLUMNS = {
    "quality": ["mean_quality"],
    "equivalence": [],
    "novelty_bench": ["distinct_k", "utility_k"],
    "embedding": ["embedding_diversity"],
    "ngram": ["ngram_1", "ngram_2", "ngram_3"],
    "bertscore": ["bertscore_diversity"],
}


def load_existing_scores(path: Path) -> set[str]:
    if path.exists():
        df = pd.read_csv(path)
        return set(df["prompt_id"].unique())
    return set()


def check_missing_columns(path: Path, metrics: list[str]) -> list[str]:
    """Return metric names whose output columns are missing from the scores file."""
    if not path.exists():
        return metrics
    df = pd.read_csv(path, nrows=0)
    missing = []
    for m in metrics:
        for col in METRIC_COLUMNS.get(m, []):
            if col not in df.columns:
                missing.append(m)
                break
    return missing


def backfill_metrics(model_name: str, response_df: pd.DataFrame, metrics: list[str]):
    """Compute missing metric columns and merge them into the existing scores file."""
    scores_path = SCORES_DIR / f"{model_name}_scores.csv"
    existing = pd.read_csv(scores_path)

    if "bertscore" in metrics:
        from src.metrics.bertscore_diversity import compute_bertscore_diversity
        print(f"  Backfilling bertscore_diversity for {len(existing)} prompts...")
        scores = []
        for prompt_id in tqdm(existing["prompt_id"], desc=f"  {model_name} bertscore"):
            prompt_df = response_df[response_df["prompt_id"] == prompt_id].sort_values("response_idx")
            responses = [str(r) if not pd.isna(r) else "" for r in prompt_df["response"]]
            scores.append(compute_bertscore_diversity(responses))
        existing["bertscore_diversity"] = scores

    existing.to_csv(scores_path, index=False)
    print(f"  Backfill complete.")


def run_metrics(model_name: str, metrics: list[str]):
    response_path = RESPONSES_DIR / f"{model_name}.csv"
    if not response_path.exists():
        print(f"  No response file for {model_name}, skipping.")
        return

    df = pd.read_csv(response_path)
    prompt_ids = df["prompt_id"].unique()

    scores_path = SCORES_DIR / f"{model_name}_scores.csv"
    detail_path = SCORES_DIR / f"{model_name}_detail.csv"

    # Check if we need to backfill missing columns on already-scored prompts
    missing_metrics = check_missing_columns(scores_path, metrics)
    if missing_metrics and scores_path.exists():
        done_ids = load_existing_scores(scores_path)
        if len(done_ids) == len(prompt_ids):
            backfill_metrics(model_name, df, missing_metrics)
            return

    done_ids = load_existing_scores(scores_path)
    remaining_ids = [pid for pid in prompt_ids if pid not in done_ids]
    if not remaining_ids:
        print(f"  {model_name}: all {len(prompt_ids)} prompts already scored, skipping.")
        return

    print(f"  {model_name}: {len(done_ids)} done, {len(remaining_ids)} remaining")

    # Lazy imports to avoid loading heavy models unless needed
    if "quality" in metrics or "novelty_bench" in metrics:
        from src.metrics.quality import score_responses
    if "equivalence" in metrics or "novelty_bench" in metrics:
        from src.metrics.equivalence import partition_responses
    if "novelty_bench" in metrics:
        from src.metrics.novelty_bench import compute_distinct_k, compute_utility_k
    if "embedding" in metrics:
        from src.metrics.embedding_diversity import compute_embedding_diversity
    if "ngram" in metrics:
        from src.metrics.ngram_diversity import compute_ngram_diversity
    if "bertscore" in metrics:
        from src.metrics.bertscore_diversity import compute_bertscore_diversity

    SCORES_DIR.mkdir(parents=True, exist_ok=True)

    for prompt_id in tqdm(remaining_ids, desc=f"  {model_name}"):
        prompt_df = df[df["prompt_id"] == prompt_id].sort_values("response_idx")
        responses = [str(r) if not pd.isna(r) else "" for r in prompt_df["response"]]
        prompt_text = prompt_df["prompt"].iloc[0]
        split = prompt_df["split"].iloc[0]

        row = {"prompt_id": prompt_id, "split": split}
        detail_rows = []

        # Quality scores (needed by utility_k)
        quality_scores = None
        if "quality" in metrics or "novelty_bench" in metrics:
            quality_scores = score_responses(prompt_text, responses, model_name, prompt_id)
            row["mean_quality"] = np.mean(quality_scores)

        # Equivalence partition (needed by distinct_k and utility_k)
        partition = None
        if "equivalence" in metrics or "novelty_bench" in metrics:
            partition = partition_responses(responses)

        # NoveltyBench metrics
        if "novelty_bench" in metrics and partition is not None and quality_scores is not None:
            row["distinct_k"] = compute_distinct_k(partition)
            row["utility_k"] = compute_utility_k(partition, quality_scores)

        # Embedding diversity
        if "embedding" in metrics:
            row["embedding_diversity"] = compute_embedding_diversity(responses)

        # N-gram diversity
        if "ngram" in metrics:
            ngram_result = compute_ngram_diversity(responses)
            row.update(ngram_result)

        # BERTScore diversity
        if "bertscore" in metrics:
            row["bertscore_diversity"] = compute_bertscore_diversity(responses)

        # Per-response detail
        for i, resp in enumerate(responses):
            detail = {"prompt_id": prompt_id, "response_idx": i}
            if quality_scores is not None:
                detail["quality_score"] = quality_scores[i]
            if partition is not None:
                detail["partition_class"] = partition[i]
            detail_rows.append(detail)

        # Append to CSVs
        pd.DataFrame([row]).to_csv(
            scores_path, mode="a", header=not scores_path.exists(), index=False,
        )
        pd.DataFrame(detail_rows).to_csv(
            detail_path, mode="a", header=not detail_path.exists(), index=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Score LLM responses with all metrics")
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Models to score (default: all in data/responses/)",
    )
    parser.add_argument(
        "--metrics", nargs="+", choices=ALL_METRICS, default=ALL_METRICS,
        help="Which metrics to compute (default: all)",
    )
    parser.add_argument(
        "--skip-bertscore", action="store_true",
        help="Skip BERTScore diversity (slowest metric)",
    )
    args = parser.parse_args()

    metrics = [m for m in args.metrics if not (m == "bertscore" and args.skip_bertscore)]

    if args.models is None:
        model_files = list(RESPONSES_DIR.glob("*.csv"))
        models = [f.stem for f in model_files]
    else:
        models = args.models

    if not models:
        print("No response files found. Run generate_responses.py first.")
        sys.exit(1)

    print(f"Models: {models}")
    print(f"Metrics: {metrics}")

    for model_name in models:
        print(f"\n--- {model_name} ---")
        run_metrics(model_name, metrics)

    print("\nDone! Scores saved to", SCORES_DIR)


if __name__ == "__main__":
    main()
