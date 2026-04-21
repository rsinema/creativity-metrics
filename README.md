# Creativity Metrics Comparison for LLMs

CS 501R final project comparing NoveltyBench's diversity metrics against simpler
alternatives, correlated with human judgment.

See [`docs/report.pdf`](docs/report.pdf) for the writeup.

## Overview

Generates k=10 responses per prompt for multiple LLMs, then scores them with:

- **NoveltyBench**: `distinct_k` (DeBERTa-based equivalence partitioning) and
  `utility_k` (diversity weighted by quality with patience decay)
- **Alternative diversity**: pairwise embedding distance, n-gram diversity (n=1,2,3),
  pairwise BERTScore distance
- **Quality (LLM-as-judge)**: Gemini 3 Flash rates each response 1-10

Results are compared against human Likert ratings (diversity + quality).

## Setup

```bash
uv sync
cp .env.example .env    # fill in OPENAI_API_KEY, GOOGLE_API_KEY
```

For local models, install [Ollama](https://ollama.ai) and run `ollama serve`.

## Pipeline

```bash
# 1. Download NoveltyBench prompts
uv run python scripts/download_data.py

# 2. Verify environment
uv run python scripts/verify_setup.py

# 3. Generate responses (200 prompts x 10 responses per model)
uv run python scripts/generate_responses.py

# 4. Score with all metrics
uv run python scripts/score_all.py

# 5. Human evaluation (interactive, rate 60 response sets)
uv run python scripts/human_eval.py

# 6. Run analysis and generate figures
uv run python scripts/analyze.py
```

## Project Structure

```
src/
    config.py              Model registry, paths, constants
    metrics/
        equivalence.py     DeBERTa partition (NoveltyBench)
        novelty_bench.py   distinct_k, utility_k
        quality.py         LLM-as-judge (Gemini)
        embedding_diversity.py
        ngram_diversity.py
        bertscore_diversity.py

scripts/
    download_data.py       Fetch NoveltyBench from HuggingFace
    verify_setup.py        Environment sanity check
    generate_responses.py  Produce k=10 responses per model
    score_all.py           Compute all metrics per prompt
    human_eval.py          Interactive rating CLI
    analyze.py             Correlations, heatmaps, plots

data/
    prompts/               Downloaded NB-Curated + NB-WildChat sample
    responses/             Per-model CSVs (gitignored, regeneratable)
    scores/                Per-model automatic scores
    human_eval/            Likert ratings
    figures/               PNG outputs used in report
```

## Key Findings

| Metric                      | ρ vs Human Diversity | ρ vs Human Quality |
|-----------------------------|----------------------|--------------------|
| BERTScore diversity         | **0.50**             | 0.24               |
| Trigram diversity           | **0.40**             | 0.13               |
| `utility_k` (NoveltyBench)  | 0.22                 | **0.40**           |
| `distinct_k` (NoveltyBench) | 0.02                 | 0.06               |

Cheap continuous diversity metrics (BERTScore, trigrams) correlate with human
diversity judgment substantially better than NoveltyBench's `distinct_k` in this
sample. NoveltyBench's `utility_k` formulation is still the best predictor of
human quality ratings.
