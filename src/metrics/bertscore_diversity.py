"""BERTScore-based diversity: mean pairwise (1 - BERTScore F1).

Uses a token-level approach via transformers directly, avoiding the
bert_score library's tokenizer compatibility issues.
"""

import functools

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


@functools.cache
def load_model():
    model_name = "roberta-large"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def _encode(text: str) -> torch.Tensor:
    """Encode text and return token embeddings (excluding special tokens)."""
    tokenizer, model, device = load_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # Remove [CLS] and [SEP] tokens
    embeddings = outputs.last_hidden_state[0, 1:-1]
    # Normalize
    return embeddings / embeddings.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _bertscore_f1(emb_a: torch.Tensor, emb_b: torch.Tensor) -> float:
    """Compute BERTScore F1 between two sets of token embeddings."""
    if emb_a.shape[0] == 0 or emb_b.shape[0] == 0:
        return 0.0

    sim = emb_a @ emb_b.T  # (len_a, len_b)

    precision = sim.max(dim=1).values.mean().item()
    recall = sim.max(dim=0).values.mean().item()

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_bertscore_diversity(responses: list[str]) -> float:
    """Mean pairwise (1 - BERTScore F1) across all response pairs."""
    # Filter empty responses
    responses = [r for r in responses if r.strip()]
    k = len(responses)
    if k < 2:
        return 0.0

    embeddings = [_encode(r) for r in responses]

    distances = []
    for i in range(k):
        for j in range(i + 1, k):
            f1 = _bertscore_f1(embeddings[i], embeddings[j])
            distances.append(1.0 - f1)

    return float(np.mean(distances))
