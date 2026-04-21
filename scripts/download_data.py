"""Download NoveltyBench prompts from HuggingFace and save as CSVs."""

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import PROMPTS_DIR, RANDOM_SEED

WILDCHAT_SAMPLE_SIZE = 100


def main():
    print("Loading NoveltyBench dataset from HuggingFace...")
    dataset = load_dataset("yimingzhang/novelty-bench")

    # NB-Curated: all 100 prompts
    curated = dataset["curated"].to_pandas()
    curated["split"] = "curated"
    print(f"NB-Curated: {len(curated)} prompts")

    # NB-WildChat: random sample of 100
    wildchat_full = dataset["wildchat"].to_pandas()
    wildchat = wildchat_full.sample(n=WILDCHAT_SAMPLE_SIZE, random_state=RANDOM_SEED)
    wildchat["split"] = "wildchat"
    print(f"NB-WildChat: sampled {len(wildchat)} of {len(wildchat_full)} prompts")

    # Save individual splits
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    curated.to_csv(PROMPTS_DIR / "nb_curated.csv", index=False)
    wildchat.to_csv(PROMPTS_DIR / "nb_wildchat_sample.csv", index=False)

    # Save combined file
    combined = pd.concat([curated, wildchat], ignore_index=True)
    combined.to_csv(PROMPTS_DIR / "all_prompts.csv", index=False)

    print(f"\nSaved to {PROMPTS_DIR}/:")
    print(f"  nb_curated.csv         ({len(curated)} prompts)")
    print(f"  nb_wildchat_sample.csv ({len(wildchat)} prompts)")
    print(f"  all_prompts.csv        ({len(combined)} prompts)")


if __name__ == "__main__":
    main()
