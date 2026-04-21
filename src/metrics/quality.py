"""LLM-as-judge quality scoring using Gemini."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

from google import genai

from src.config import JUDGE_MODEL, SCORES_DIR

MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds
API_TIMEOUT = 90  # seconds per Gemini API call

CACHE_PATH = SCORES_DIR / "quality_cache.json"

JUDGE_PROMPT = """You are evaluating the quality of LLM responses. For each response to the given prompt, rate its quality on a scale of 1-10 where:
- 1-3: Poor (doesn't address the prompt, incoherent, or factually wrong)
- 4-6: Adequate (addresses the prompt but generic or mediocre execution)
- 7-8: Good (well-crafted, fulfills the prompt's constraints effectively)
- 9-10: Excellent (creative, insightful, exceptionally well-executed)

Consider: Does it fulfill the prompt's task/constraints? Is it well-written? Is the content meaningful and useful?

Prompt: {prompt}

{responses_text}

Return ONLY a JSON array of {k} integers, one score per response. Example: [7, 5, 8, 6, 7, 4, 8, 6, 7, 5]"""


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def save_cache(cache: dict):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


def score_responses(
    prompt: str, responses: list[str], model: str, prompt_id: str,
) -> list[int]:
    """Score responses using Gemini as judge. Uses cache to avoid re-scoring."""
    cache = load_cache()
    cache_key = f"{model}_{prompt_id}"

    if cache_key in cache:
        return cache[cache_key]

    responses_text = "\n\n".join(
        f"Response {i + 1}: {r}" for i, r in enumerate(responses)
    )
    filled_prompt = JUDGE_PROMPT.format(
        prompt=prompt, responses_text=responses_text, k=len(responses),
    )

    safety_settings = [
        genai.types.SafetySetting(
            category=cat,
            threshold="BLOCK_NONE",
        )
        for cat in [
            "HARM_CATEGORY_HARASSMENT",
            "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "HARM_CATEGORY_DANGEROUS_CONTENT",
        ]
    ]

    def _call_gemini():
        client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        return client.models.generate_content(
            model=JUDGE_MODEL,
            contents=filled_prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0,
                safety_settings=safety_settings,
            ),
        )

    scores = None
    for attempt in range(MAX_RETRIES):
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_gemini)
                response = future.result(timeout=API_TIMEOUT)
        except FuturesTimeout:
            print(f"  [quality] {cache_key} attempt {attempt + 1}/{MAX_RETRIES}: timed out after {API_TIMEOUT}s")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
            continue
        except Exception as e:
            print(f"  [quality] {cache_key} attempt {attempt + 1}/{MAX_RETRIES}: API error: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
            continue

        if response.text is None:
            # Log block reason from candidates if available
            reason = "unknown"
            if response.candidates:
                reason = getattr(response.candidates[0], "finish_reason", reason)
            print(
                f"  [quality] {cache_key} attempt {attempt + 1}/{MAX_RETRIES}: "
                f"Gemini returned None (reason: {reason})"
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
            continue

        try:
            text = response.text.strip()
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            parsed = json.loads(text)
            if len(parsed) != len(responses):
                print(
                    f"  [quality] {cache_key}: expected {len(responses)} scores, "
                    f"got {len(parsed)}, retrying..."
                )
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                continue
            scores = [max(1, min(10, int(s))) for s in parsed]
            break
        except (json.JSONDecodeError, ValueError) as e:
            print(f"  [quality] {cache_key} attempt {attempt + 1}: parse error: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            continue

    if scores is None:
        print(f"  [quality] {cache_key}: all retries failed, using fallback scores (5)")
        scores = [5] * len(responses)

    cache[cache_key] = scores
    save_cache(cache)
    return scores
