"""Verify that the project environment is set up correctly."""

import sys
from pathlib import Path

import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import PROMPTS_DIR, MODELS, OLLAMA_BASE_URL, get_api_key


def check_data():
    print("=== Data ===")
    for name in ["nb_curated.csv", "nb_wildchat_sample.csv", "all_prompts.csv"]:
        path = PROMPTS_DIR / name
        if path.exists():
            import pandas as pd
            df = pd.read_csv(path)
            print(f"  {name}: {len(df)} prompts")
        else:
            print(f"  {name}: MISSING")
            return False
    return True


def check_api_keys():
    print("\n=== API Keys ===")
    all_ok = True
    for model_name, cfg in MODELS.items():
        if cfg["env_key"] is None:
            print(f"  {model_name}: Ollama local model (no key needed)")
            continue
        key = get_api_key(model_name)
        if key:
            print(f"  {model_name}: {cfg['env_key']} is set")
        else:
            print(f"  {model_name}: {cfg['env_key']} MISSING")
            all_ok = False
    return all_ok


def check_ollama():
    print("\n=== Ollama ===")
    ollama_models = [n for n, c in MODELS.items() if c["provider"] == "ollama"]
    if not ollama_models:
        print("  No Ollama models configured, skipping.")
        return True

    # Check if Ollama is running
    base = OLLAMA_BASE_URL.replace("/v1", "")
    try:
        urllib.request.urlopen(f"{base}/api/tags", timeout=5)
        print("  Ollama server: running")
    except (urllib.error.URLError, ConnectionRefusedError):
        print("  Ollama server: NOT RUNNING (start with `ollama serve`)")
        return False

    # Check if required models are pulled
    import json
    resp = urllib.request.urlopen(f"{base}/api/tags", timeout=5)
    tags = json.loads(resp.read())
    available = {m["name"] for m in tags.get("models", [])}

    all_ok = True
    for model_name in ollama_models:
        model_id = MODELS[model_name]["model_id"]
        if model_id in available:
            print(f"  {model_name} ({model_id}): pulled")
        else:
            print(f"  {model_name} ({model_id}): NOT FOUND (run `ollama pull {model_id}`)")
            all_ok = False
    return all_ok


def check_dependencies():
    print("\n=== Dependencies ===")
    required = [
        "openai", "sentence_transformers", "transformers",
        "torch", "numpy", "pandas", "scipy", "datasets", "tqdm",
        "matplotlib", "seaborn", "bert_score", "dotenv",
    ]
    all_ok = True
    for pkg in required:
        try:
            __import__(pkg)
            print(f"  {pkg}: OK")
        except ImportError:
            print(f"  {pkg}: MISSING")
            all_ok = False
    return all_ok


def main():
    data_ok = check_data()
    keys_ok = check_api_keys()
    ollama_ok = check_ollama()
    deps_ok = check_dependencies()

    print("\n=== Summary ===")
    print(f"  Data:         {'OK' if data_ok else 'ISSUES'}")
    print(f"  API Keys:     {'OK' if keys_ok else 'ISSUES'}")
    print(f"  Ollama:       {'OK' if ollama_ok else 'ISSUES'}")
    print(f"  Dependencies: {'OK' if deps_ok else 'ISSUES'}")

    if not (data_ok and keys_ok and ollama_ok and deps_ok):
        print("\nSome checks failed. See above for details.")
        sys.exit(1)
    else:
        print("\nAll checks passed!")


if __name__ == "__main__":
    main()
