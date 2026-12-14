"""Language handling: what language did the technician use, and what is the English search query?

detect_language is a cheap rule (Devanagari letters -> Hindi; common Hinglish words -> Hinglish).
rewrite_query asks the LLM for a short English maintenance query. Retrieval then searches with
BOTH the original text and the rewrite and merges the results (RRF), so a bad rewrite can only
add candidates, never remove good ones.
"""

from __future__ import annotations

import re

from trirag.llm import json_call

HINGLISH_WORDS = {"hai", "nahi", "raha", "rahi", "kya", "kaise", "kyu", "aur", "se", "ko", "ka",
                  "ki", "ke", "me", "mein", "kar", "karu", "kare", "ho", "gaya", "gayi", "bahut",
                  "awaaz", "paani", "garam", "chal", "chalu", "band", "pe", "kitne", "baad"}


def detect_language(text: str) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "hinglish" if len(words & HINGLISH_WORDS) >= 2 else "en"


REWRITE = """A machine technician in an Indian workshop wrote this (it may be Hindi, Hinglish or English):
"{text}"
Rewrite it as one short English search query for maintenance manuals, using standard technical
terms (e.g. bearing, lubrication, cavitation, priming, misalignment, mechanical seal, insulation).
Return JSON only: {{"query": "..."}}"""


def rewrite_query(text: str) -> str:
    try:
        return json_call(REWRITE.format(text=text))["query"].strip()
    except Exception:  # noqa: BLE001 - offline or LLM down: fall back to the original text
        return text
