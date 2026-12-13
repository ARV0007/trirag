"""Shop-floor spelling fixes for Hindi speech-to-text.

Whisper hears Hindi well but spells borrowed English machine words the way they sound:
"मोतर" for मोटर, "बेरिंग" for बेयरिंग. The LLM then copies the wrong spelling into its
answer (seen in the Day 4 smoke test). A tiny, readable word list fixes that at the source.
"""

from __future__ import annotations

import re

FIXES = {
    "मोतर": "मोटर",
    "बेरिंग": "बेयरिंग",
    "बियरिंग": "बेयरिंग",
    "बेअरिंग": "बेयरिंग",
    "कपलींग": "कपलिंग",
    "ग्रीसींग": "ग्रीसिंग",
    "वाइब्रेसन": "वाइब्रेशन",
    "पम्प": "पंप",
}

_PATTERN = re.compile("|".join(map(re.escape, sorted(FIXES, key=len, reverse=True))))


def fix_terms(text: str) -> str:
    """Replace known misspellings. Devanagari has no \\b, so we match the whole word form."""
    return _PATTERN.sub(lambda m: FIXES[m.group(0)], text)
