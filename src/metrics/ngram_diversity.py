"""N-gram diversity: distinct n-gram ratio across k responses."""

import re


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = re.sub(r"[^\w\s]", "", text.lower())
    return text.split()


def get_ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_ngram_diversity(responses: list[str]) -> dict[str, float]:
    """Compute distinct n-gram ratios for n=1,2,3 across all responses pooled."""
    all_tokens = []
    for r in responses:
        all_tokens.extend(tokenize(r))

    result = {}
    for n in [1, 2, 3]:
        ngrams = get_ngrams(all_tokens, n)
        if not ngrams:
            result[f"ngram_{n}"] = 0.0
        else:
            result[f"ngram_{n}"] = len(set(ngrams)) / len(ngrams)
    return result
