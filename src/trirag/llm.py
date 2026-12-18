"""One small door to the language models.

  json_call(prompt)  -> dict   (asks for JSON, retries, caches on disk)

Gemini is tried first (better Hindi, reads images); if there is no key, or it keeps failing,
the local Ollama model answers instead. Every response is cached by a hash of
(model, prompt), so re-running the pipeline costs nothing and evals are repeatable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed" / "llm_cache"


def _cache_path(model: str, prompt: str) -> Path:
    h = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:24]
    return CACHE / f"{h}.json"


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # qwen3 thinking blocks
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def _gemini(prompt: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    return resp.text


def _ollama(prompt: str, model: str) -> str:
    import ollama

    resp = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                       format="json", options={"temperature": 0}, think=False)
    return resp["message"]["content"]


def json_call(prompt: str, prefer: str = "gemini", retries: int | None = None) -> dict:
    retries = retries if retries is not None else int(os.getenv("LLM_RETRIES", "4"))
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    order = [("gemini", gemini_model), ("ollama", ollama_model)]
    if prefer == "ollama" or not os.getenv("GOOGLE_API_KEY"):
        order = order[::-1] if os.getenv("GOOGLE_API_KEY") else [("ollama", ollama_model)]
    if os.getenv("OLLAMA_DISABLED") == "1":                  # public demo: no local model
        order = [o for o in order if o[0] != "ollama"]

    CACHE.mkdir(parents=True, exist_ok=True)
    last_error = None
    for backend, model in order:
        path = _cache_path(model, prompt)
        if path.exists():
            return json.loads(path.read_text())
        for attempt in range(retries):
            try:
                raw = _gemini(prompt, model) if backend == "gemini" else _ollama(prompt, model)
                data = _parse_json(raw)
                path.write_text(json.dumps(data, ensure_ascii=False))
                return data
            except Exception as e:  # noqa: BLE001 - rate limits, timeouts, bad JSON
                last_error = e
                wait = min(15 * (attempt + 1), int(os.getenv("LLM_MAX_WAIT", "60"))) if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else 2
                time.sleep(wait)
        print(f"   {backend} failed ({last_error}); trying next backend")
    raise RuntimeError(f"all LLM backends failed: {last_error}")
