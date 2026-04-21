# Comparing Creativity Metrics for LLMs: NoveltyBench vs Simpler Alternatives

**Riley Sinema — CS 501R Final Project**
**Code:** https://github.com/rsinema/creativity-metrics

## 1. Motivation

Modern LLMs suffer from *mode collapse*: asked the same prompt ten times, they tend to return ten near-duplicates. This hurts users who want variety — recommendations, story ideas, brainstorming — and it isn't captured by standard single-generation benchmarks. Zhang et al. (COLM 2025) introduced **NoveltyBench** to measure this, proposing two metrics: `distinct_k` (number of functionally unique generations in k samples) and `utility_k` (diversity weighted by quality and user patience). Both metrics are expensive to compute: `distinct_k` requires a fine-tuned DeBERTa-v3-large classifier trained on 1,000 human-annotated equivalence pairs, and `utility_k` relies on a 27B-parameter reward model.

This project asks a simple question: **do the heavyweight NoveltyBench metrics actually correlate with human judgment better than simple, cheap alternatives?** If a pairwise embedding distance or n-gram diversity score captures the same signal, practitioners can skip the fine-tuning pipeline entirely. I also address Prof. Fulda's feedback that "creativity requires novelty *and* utility under constraints" by pairing every diversity metric with an LLM-as-judge quality score.

## 2. Methodology

**Data.** I used the `yimingzhang/novelty-bench` dataset from HuggingFace: all 100 prompts from NB-Curated and a 100-prompt random sample from NB-WildChat (seed=42), totaling 200 prompts.

**Models.** I generated k=10 responses per prompt at temperature=1.0 for two models:
- `gpt-5.4-mini` (OpenAI API)
- `gemma4:e4b` (run locally via Ollama)

Qwen3.5:9b was attempted but dropped due to prohibitive inference time in "thinking" mode.

**Metrics implemented** (7 total):
- **NoveltyBench replication**: `distinct_k` using the paper's published DeBERTa classifier (`yimingzhang/deberta-v3-large-generation-similarity`), and `utility_k` with patience p=0.8. I substituted the 27B Skywork reward model with an LLM-as-judge (Gemini 3 Flash Preview) to score each response 1-10, which doubles as the quality metric requested by Prof. Fulda.
- **Alternative diversity metrics**: mean pairwise cosine distance of `all-MiniLM-L6-v2` embeddings; distinct n-gram ratios for n∈{1,2,3}; mean pairwise (1 - BERTScore F1) using roberta-large.

**Human evaluation.** I rated 30 prompts (15 curated + 15 WildChat) × 2 models = 60 response sets, model-blind and in randomized order, on two 1-5 Likert scales: overall **diversity** and overall **quality**.

## 3. Results

![Model comparison across metrics](../data/figures/model_comparison.png)
*Figure 1: Mean metric scores per model with SEM error bars. Gemma 4 shows higher diversity on all six diversity metrics.*

Consistent with NoveltyBench's finding that smaller models are more diverse, `gemma4:e4b` outperforms `gpt-5.4-mini` on *every* diversity metric and on `utility_k`. Humans agreed: gemma4 was rated higher for both diversity (2.40 vs 1.77) and quality (3.5 vs 3.0).

![Human correlations](../data/figures/human_correlations.png)
*Figure 2: Spearman correlation between each automatic metric and human ratings (green = p < 0.05, n=60).*

The most striking finding concerns which metrics best predict human judgment:

| Metric | ρ vs Human Diversity | ρ vs Human Quality |
|---|---:|---:|
| BERTScore diversity | **0.50** | 0.24 |
| Trigram diversity | **0.40** | 0.13 |
| Bigram diversity | 0.31 | 0.05 |
| Embedding diversity | 0.30 | 0.06 |
| `utility_k` (NoveltyBench) | 0.22 | **0.40** |
| Mean quality (judge) | 0.25 | 0.28 |
| `distinct_k` (NoveltyBench) | 0.02 | 0.06 |

`distinct_k` essentially fails to predict perceived diversity in my sample (ρ=0.02). The cheap alternatives — BERTScore, trigram ratio, embedding distance — all correlate substantially more strongly with human diversity judgment. Meanwhile `utility_k` is the best predictor of human quality judgment (ρ=0.40), validating the paper's argument that weighting diversity by quality matters.

![Cross-metric correlation heatmap](../data/figures/metric_correlation_heatmap.png)
*Figure 3: Spearman correlations between automatic metrics. The continuous diversity metrics (embedding, n-gram, BERTScore) form a tight cluster (ρ = 0.5–0.97), while `distinct_k` is only weakly related to any of them.*

## 4. Discussion

**What works.** Continuous diversity metrics (BERTScore, n-grams, embeddings) are cheap, require no fine-tuning, and predict human diversity ratings better than `distinct_k` in my setting. `utility_k`'s coupling of novelty and quality matches how humans evaluate quality more faithfully than quality or diversity alone — supporting Prof. Fulda's framing that creativity = novelty + utility under constraints.

**Why `distinct_k` underperforms here.** It is a coarse 1-to-k integer whose variance is further compressed on models with severe mode collapse (e.g. `gpt-5.4-mini`'s `distinct_k` was 1 on 174 of 200 prompts). Continuous metrics retain signal even when all responses fall in one equivalence class but vary in how similar they are.

**Limitations.**  (1) Only 2 models and a single rater on 60 sets — larger human studies and multi-model comparisons would strengthen the correlation estimates. (2) The Gemini-based quality judge may disagree with human quality in systematic ways; using it both for `utility_k` and as a quality metric creates some coupling. (3) My prompts are the same NB-Curated and NB-WildChat items the DeBERTa classifier was trained to generalize from; results could differ on out-of-distribution prompts.

**Takeaway for LLM evaluation.** If you want a fast, reproducible diversity signal that aligns with human perception, pairwise BERTScore or trigram diversity is a strong default — no classifier fine-tuning required. If you want to jointly reward diversity *and* quality (the "creativity" side of the equation), NoveltyBench's `utility_k` formulation is worth the extra infrastructure. Most usefully for practitioners: a hybrid pipeline — BERTScore for diversity + an LLM-as-judge for quality, combined via the patience-weighted `utility_k` formula — gives most of NoveltyBench's signal at a fraction of the cost.

## 5. Time Log

See `docs/time_log.csv`.
