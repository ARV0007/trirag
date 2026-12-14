"""Photos as evidence: the opened bearing's raceway, or the grease.

Plain English
-------------
When a bearing is opened, the raceway shows HOW it died, and the SKF / ISO 15243 handbook links
each damage look to a root cause: blue smearing -> lubrication, small dents -> dirt, ripples like
a washboard -> electric current, marks at ball spacing -> vibration at standstill, and so on.

Gemini (vision) looks at the photo and picks ONE outcome from the action's list
(next_action.Action, e.g. act_damage_photo). That outcome then updates the belief through the
same likelihood table as any other evidence. The vision model never names a root cause itself:
it only describes what it sees, and Bayes does the reasoning.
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
ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "processed" / "llm_cache"

LOOKS = {
    "act_damage_photo": {
        "adhesive_wear": "smearing: material torn/transferred, often with blue-brown heat discolouration "
                         "(lubricant failure)",
        "abrasive_indentations": "many small dents or a dull, scratched, abraded track (hard particles)",
        "offset_wear_path": "the running track is offset or oblique / runs at the edge of the raceway "
                            "(misalignment)",
        "true_brinelling": "dents at rolling-element spacing with raised edges, cracks or a fractured ring "
                           "(overload, shock, hammer mounting)",
        "fluting": "regular grey ripples like a washboard across the track, or tiny craters "
                   "(electric current erosion)",
        "false_brinelling": "shiny or brown-red marks at rolling-element spacing without raised edges "
                            "(vibration while standing still)",
        "spalling_unclear": "flaking/spalling or pitting with no other clear sign of the cause",
    },
    "act_grease_photo": {
        "clean": "grease looks normal, clean, even colour",
        "dirty": "dark, gritty, with visible dirt or metal particles",
        "dry": "dried out, hard, cracked, burnt or darkened from heat",
        "water": "milky/emulsified, wet, or with rust (water got in)",
    },
}

PROMPT = """You are inspecting a maintenance photo for a {what}.
Pick exactly ONE label that best matches what is visible:
{options}
If the photo does not show a {what} at all, use "unclear".
Return JSON only: {{"outcome": "<label or unclear>", "confidence": <0..1>, "seen": "<one short sentence>"}}"""

MIN_INTERVAL = float(os.getenv("VISION_MIN_INTERVAL", "4.5"))   # free tier: 15 requests/minute
_last_call = 0.0


def _retry_delay(err: Exception) -> float:
    """Gemini says how long to wait ('retry in 54.5s' / retryDelay '54s'); default 60 s."""
    m = re.search(r"retry in ([0-9.]+)s|'retryDelay': '([0-9.]+)s'", str(err))
    return float(m.group(1) or m.group(2)) + 1 if m else 60.0


WHAT = {"act_damage_photo": "rolling bearing raceway (or rolling element)", "act_grease_photo": "bearing grease sample"}


def build_prompt(action_id: str) -> str:
    options = "\n".join(f'- "{k}": {v}' for k, v in LOOKS[action_id].items())
    return PROMPT.format(what=WHAT[action_id], options=options)


def parse(raw: dict, action_id: str) -> dict:
    """Validate the vision answer; anything off the list becomes 'unclear' (no evidence)."""
    outcome = raw.get("outcome")
    if outcome not in LOOKS[action_id]:
        outcome = None
    return {"outcome": outcome, "confidence": float(raw.get("confidence") or 0), "seen": raw.get("seen", "")}


def classify_photo(image: bytes, action_id: str, mime: str = "image/jpeg") -> dict:
    """-> {"outcome": label | None, "confidence": float, "seen": str}. Cached by image hash."""
    if action_id not in LOOKS:
        raise ValueError(action_id)
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"photo_{action_id}_{hashlib.sha256(image).hexdigest()[:24]}.json"
    if key.exists():
        return parse(json.loads(key.read_text()), action_id)
    from google import genai
    from google.genai import types

    global _last_call
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call)       # stay under the per-minute quota
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")),
                contents=[types.Part.from_bytes(data=image, mime_type=mime), build_prompt(action_id)],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
            )
            break
        except Exception as e:  # noqa: BLE001
            if "429" not in str(e) or attempt == 5:
                raise
            time.sleep(_retry_delay(e))
    raw = json.loads(resp.text)
    key.write_text(json.dumps(raw))
    return parse(raw, action_id)
