"""Generate K responses per prompt per model and save to CSV."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from openai import APITimeoutError, OpenAI
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    K,
    MAX_TOKENS,
    MODELS,
    OLLAMA_BASE_URL,
    PROMPTS_DIR,
    RESPONSES_DIR,
    TEMPERATURE,
    get_api_key,
)


def ensure_ollama_model(model_id: str):
    """Pull an Ollama model if it isn't already available."""
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if model_id in result.stdout:
        return
    print(f"  Pulling {model_id} (this may take a while)...")
    subprocess.run(["ollama", "pull", model_id], check=True)


def make_client(model_name: str) -> OpenAI:
    """Create an OpenAI client for the given model (works for Ollama too)."""
    cfg = MODELS[model_name]
    if cfg["provider"] == "ollama":
        return OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=600.0)
    return OpenAI(api_key=get_api_key(model_name))


def generate_responses(
    client: OpenAI, model_id: str, prompt: str, k: int, disable_thinking: bool = False,
) -> list[str]:
    content = prompt + " /no_think" if disable_thinking else prompt
    messages = [{"role": "user", "content": content}]

    responses = []
    for _ in range(k):
        completion = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=TEMPERATURE,
            max_completion_tokens=MAX_TOKENS,
        )
        text = completion.choices[0].message.content or ""
        responses.append(text)
    return responses


def load_existing(output_path: Path) -> set[str]:
    """Load prompt IDs already completed in an existing output file."""
    if output_path.exists():
        df = pd.read_csv(output_path)
        return set(df["prompt_id"].unique())
    return set()


def run_model(model_name: str, prompts: pd.DataFrame):
    """Generate responses for all prompts with one model, saving incrementally."""
    cfg = MODELS[model_name]
    output_path = RESPONSES_DIR / f"{model_name}.csv"
    done_ids = load_existing(output_path)

    remaining = prompts[~prompts["id"].isin(done_ids)]
    if remaining.empty:
        print(f"  {model_name}: all {len(prompts)} prompts already done, skipping.")
        return

    print(f"  {model_name}: {len(done_ids)} done, {len(remaining)} remaining")

    if cfg["provider"] == "ollama":
        ensure_ollama_model(cfg["model_id"])

    client = make_client(model_name)
    is_api = cfg["provider"] == "openai"
    disable_thinking = cfg.get("disable_thinking", False)

    for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc=f"  {model_name}"):
        try:
            responses = generate_responses(
                client, cfg["model_id"], row["prompt"], K, disable_thinking,
            )
        except APITimeoutError:
            tqdm.write(f"  TIMEOUT on prompt {row['id']}, skipping")
            continue

        rows = [
            {
                "prompt_id": row["id"],
                "split": row["split"],
                "prompt": row["prompt"],
                "model": model_name,
                "response_idx": i,
                "response": resp,
            }
            for i, resp in enumerate(responses)
        ]
        batch_df = pd.DataFrame(rows)

        # Append to CSV (write header only if file doesn't exist yet)
        batch_df.to_csv(output_path, mode="a", header=not output_path.exists(), index=False)

        # Small delay for API rate limits
        if is_api:
            time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description="Generate LLM responses for NoveltyBench prompts")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()),
                        default=list(MODELS.keys()),
                        help="Which models to run (default: all)")
    parser.add_argument("--prompts", default="all_prompts.csv",
                        help="Prompt file in data/prompts/ (default: all_prompts.csv)")
    args = parser.parse_args()

    prompts = pd.read_csv(PROMPTS_DIR / args.prompts)
    print(f"Loaded {len(prompts)} prompts from {args.prompts}")

    RESPONSES_DIR.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        print(f"\n--- {model_name} ---")
        run_model(model_name, prompts)

    print("\nDone! Responses saved to", RESPONSES_DIR)


if __name__ == "__main__":
    main()
