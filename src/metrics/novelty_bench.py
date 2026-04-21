"""NoveltyBench metrics: distinct_k and utility_k."""

import numpy as np

from src.config import K, PATIENCE


def compute_distinct_k(partition: list[int]) -> int:
    """Number of unique equivalence classes."""
    return len(set(partition))


def compute_utility_k(
    partition: list[int],
    quality_scores: list[float],
    patience: float = PATIENCE,
) -> float:
    """Cumulative utility combining diversity and quality.

    Only the first response in each equivalence class contributes its quality
    score. Later duplicates contribute 0. Weighted by geometric patience decay.
    """
    k = len(partition)
    seen_classes = set()
    generation_scores = []

    for i in range(k):
        if partition[i] not in seen_classes:
            seen_classes.add(partition[i])
            generation_scores.append(quality_scores[i])
        else:
            generation_scores.append(0.0)

    weights = patience ** np.arange(k)
    return float(np.average(generation_scores, weights=weights))
