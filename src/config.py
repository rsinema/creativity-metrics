import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Generation settings
K = 10  # Number of responses per prompt per model
TEMPERATURE = 1.0
MAX_TOKENS = 1024
RANDOM_SEED = 42

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = DATA_DIR / "prompts"
RESPONSES_DIR = DATA_DIR / "responses"
HUMAN_EVAL_DIR = DATA_DIR / "human_eval"

# Ollama settings
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Model configurations
# Ollama models use the OpenAI-compatible API, so provider is "ollama"
# but we use the openai SDK pointed at OLLAMA_BASE_URL.
MODELS = {
    "gpt-5.4-mini": {
        "provider": "openai",
        "model_id": "gpt-5.4-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "gemma4": {
        "provider": "ollama",
        "model_id": "gemma4:e4b",
        "env_key": None,
        "disable_thinking": True,
    },
}


# Metrics settings
PATIENCE = 0.8  # p for utility_k formula
DEBERTA_MODEL = "yimingzhang/deberta-v3-large-generation-similarity"
DEBERTA_THRESHOLD = 0.102  # equivalence classifier threshold from NB paper
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
JUDGE_MODEL = "gemini-3-flash-preview"
SCORES_DIR = DATA_DIR / "scores"


def get_api_key(model_name: str) -> str | None:
    env_key = MODELS[model_name]["env_key"]
    if env_key is None:
        return None
    return os.environ.get(env_key)
