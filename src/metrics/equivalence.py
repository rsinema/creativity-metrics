"""DeBERTa equivalence classifier and greedy partition algorithm.

Replicates the NoveltyBench partition logic from the paper.
"""

import functools

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import DEBERTA_MODEL, DEBERTA_THRESHOLD


@functools.cache
def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(DEBERTA_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(DEBERTA_MODEL)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def maybe_test_equality(r0: str, r1: str) -> bool | None:
    """Short-response shortcut from the NB paper.

    If both responses are <= 5 words, check unigram overlap.
    Returns True/False if shortcut applies, None otherwise.
    """
    words0 = r0.lower().split()
    words1 = r1.lower().split()
    max_len = max(len(words0), len(words1))
    if max_len > 5:
        return None
    shared = len(set(words0) & set(words1))
    return shared >= max_len * 0.5


def classifier_score(s1: str, s2: str) -> float:
    """Return probability that two responses are functionally equivalent."""
    tokenizer, model, device = load_model()
    inputs = tokenizer(
        s1, s2, truncation=True, max_length=256, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)

    return probs[0, 1].item()


def are_equivalent(r0: str, r1: str) -> bool:
    """Check if two responses are functionally equivalent."""
    shortcut = maybe_test_equality(r0, r1)
    if shortcut is not None:
        return shortcut
    return classifier_score(r0, r1) > DEBERTA_THRESHOLD


def partition_responses(responses: list[str]) -> list[int]:
    """Greedy clustering into equivalence classes.

    Returns list of class assignments (0-indexed), same length as responses.
    """
    k = len(responses)
    classes = [-1] * k
    next_class = 0

    for i in range(k):
        if classes[i] != -1:
            continue
        classes[i] = next_class
        for j in range(i + 1, k):
            if classes[j] == -1 and are_equivalent(responses[i], responses[j]):
                classes[j] = next_class
        next_class += 1

    return classes
