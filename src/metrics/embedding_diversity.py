"""Semantic embedding diversity: mean pairwise cosine distance."""

import functools

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@functools.cache
def load_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def compute_embedding_diversity(responses: list[str]) -> float:
    """Mean pairwise cosine distance across all response pairs."""
    model = load_model()
    embeddings = model.encode(responses, normalize_embeddings=True)

    # Cosine similarity matrix (embeddings are already normalized)
    sim_matrix = embeddings @ embeddings.T

    # Extract upper triangle (excluding diagonal)
    k = len(responses)
    distances = []
    for i in range(k):
        for j in range(i + 1, k):
            distances.append(1.0 - sim_matrix[i, j])

    return float(np.mean(distances))
