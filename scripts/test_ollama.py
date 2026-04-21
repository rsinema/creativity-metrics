"""Test a single Ollama prompt with streaming to see all tokens including thinking."""

import argparse
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import MODELS, OLLAMA_BASE_URL

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=600.0)

PROMPT = "Tell me a short joke."


def test_model(model_name: str, disable_thinking: bool):
    cfg = MODELS[model_name]
    model_id = cfg["model_id"]

    extra = {}
    if disable_thinking:
        extra["extra_body"] = {"think": False}

    print(f"Model: {model_id}")
    print(f"Thinking: {'disabled' if disable_thinking else 'enabled'}")
    print(f"Prompt: {PROMPT}")
    print("---")

    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=1.0,
        stream=True,
        **extra,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            print(delta.content, end="", flush=True)
    print("\n---\nDone.")


if __name__ == "__main__":
    ollama_models = [n for n, c in MODELS.items() if c["provider"] == "ollama"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=ollama_models, default=ollama_models[0])
    parser.add_argument("--think", action="store_true", help="Enable thinking mode")
    args = parser.parse_args()

    test_model(args.model, disable_thinking=not args.think)
