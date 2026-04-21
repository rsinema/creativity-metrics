"""Interactive human evaluation of response diversity and quality.

Presents response sets one at a time (model-blind) and collects
Likert-scale ratings for diversity and quality.
"""

import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import HUMAN_EVAL_DIR, RESPONSES_DIR, RANDOM_SEED

NUM_PROMPTS = 30  # 15 curated + 15 wildchat
MODELS = ["gpt-5.4-mini", "gemma4"]
OUTPUT_PATH = HUMAN_EVAL_DIR / "human_ratings.csv"


def select_prompts() -> list[str]:
    """Select a stratified sample of prompts."""
    prompts = pd.read_csv(
        Path(__file__).parent.parent / "data" / "prompts" / "all_prompts.csv"
    )
    rng = random.Random(RANDOM_SEED)

    curated = prompts[prompts["split"] == "curated"]["id"].tolist()
    wildchat = prompts[prompts["split"] == "wildchat"]["id"].tolist()

    rng.shuffle(curated)
    rng.shuffle(wildchat)

    selected = curated[: NUM_PROMPTS // 2] + wildchat[: NUM_PROMPTS // 2]
    rng.shuffle(selected)
    return selected


def load_progress() -> set[str]:
    """Load already-rated (prompt_id, model) pairs."""
    if OUTPUT_PATH.exists():
        df = pd.read_csv(OUTPUT_PATH)
        return {f"{r.prompt_id}|{r.model}" for _, r in df.iterrows()}
    return set()


def save_rating(row: dict):
    """Append a single rating to the output CSV."""
    HUMAN_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(OUTPUT_PATH, mode="a", header=not OUTPUT_PATH.exists(), index=False)


def get_rating(prompt: str, label: str) -> int:
    """Prompt the user for a 1-5 Likert rating."""
    while True:
        try:
            val = int(input(f"  {label} (1-5): "))
            if 1 <= val <= 5:
                return val
            print("  Please enter a number between 1 and 5.")
        except ValueError:
            print("  Please enter a number between 1 and 5.")
        except (EOFError, KeyboardInterrupt):
            print("\n\nProgress saved. Run again to resume.")
            sys.exit(0)


def run_eval():
    prompt_ids = select_prompts()
    done = load_progress()

    # Load all response data
    response_data = {}
    for model in MODELS:
        response_data[model] = pd.read_csv(RESPONSES_DIR / f"{model}.csv")

    # Build task list: (prompt_id, model) pairs in randomized order
    tasks = []
    for pid in prompt_ids:
        for model in MODELS:
            if f"{pid}|{model}" not in done:
                tasks.append((pid, model))

    # Shuffle so you don't see the same prompt twice in a row
    rng = random.Random(RANDOM_SEED + 1)
    rng.shuffle(tasks)

    total_tasks = NUM_PROMPTS * len(MODELS)
    completed = total_tasks - len(tasks)

    if not tasks:
        print(f"All {total_tasks} evaluations complete!")
        print(f"Results saved to {OUTPUT_PATH}")
        return

    print("=" * 60)
    print("HUMAN EVALUATION")
    print("=" * 60)
    print(f"Progress: {completed}/{total_tasks} done, {len(tasks)} remaining")
    print()
    print("For each set of 10 responses, rate:")
    print("  DIVERSITY: How varied/different are the responses?")
    print("    1 = All essentially the same")
    print("    2 = Mostly similar with minor variations")
    print("    3 = Some distinct responses mixed with duplicates")
    print("    4 = Mostly distinct responses")
    print("    5 = All responses are meaningfully different")
    print()
    print("  QUALITY: How good are the responses overall?")
    print("    1 = Poor (off-topic, incoherent)")
    print("    2 = Below average")
    print("    3 = Adequate (gets the job done)")
    print("    4 = Good (well-crafted)")
    print("    5 = Excellent (creative, insightful)")
    print()
    print("Press Ctrl+C at any time to save and quit.")
    print("=" * 60)

    for i, (pid, model) in enumerate(tasks):
        # Get responses for this prompt+model
        model_df = response_data[model]
        prompt_df = model_df[model_df["prompt_id"] == pid].sort_values("response_idx")
        prompt_text = prompt_df["prompt"].iloc[0]
        split = prompt_df["split"].iloc[0]
        responses = [str(r) if not pd.isna(r) else "" for r in prompt_df["response"]]

        print(f"\n--- Evaluation {completed + i + 1}/{total_tasks} ---")
        print(f"Prompt: {prompt_text}")
        print()
        for idx, resp in enumerate(responses):
            # Truncate very long responses for readability
            display = resp[:500] + "..." if len(resp) > 500 else resp
            print(f"  [{idx + 1}] {display}")
            print()

        diversity = get_rating(prompt_text, "DIVERSITY")
        quality = get_rating(prompt_text, "QUALITY")

        save_rating({
            "prompt_id": pid,
            "split": split,
            "model": model,
            "human_diversity": diversity,
            "human_quality": quality,
        })

        print(f"  Saved. ({completed + i + 1}/{total_tasks})")

    print(f"\nAll done! Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_eval()
