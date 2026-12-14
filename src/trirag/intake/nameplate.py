"""Read a motor nameplate photo -> speed, power, bearing numbers.

Gemini (vision) reads the photo and returns JSON. The bearing designation then goes to
lookup_bearing(), which gives the geometry the physics needs. If the bearing is not in the
catalogue, TriRAG says so instead of guessing frequencies.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "processed" / "llm_cache"

PROMPT = """This is a photo of an electric motor nameplate. Read it and return JSON only:
{"manufacturer": str|null, "model": str|null, "power_kw": number|null, "power_hp": number|null,
 "rpm": number|null, "voltage": str|null, "frequency_hz": number|null,
 "bearing_de": str|null, "bearing_nde": str|null}
bearing_de = drive-end bearing designation (e.g. 6205-2RS), bearing_nde = non-drive end.
Copy values exactly as printed; use null when a value is not visible."""


def read_nameplate(image: bytes, mime: str = "image/jpeg") -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"nameplate_{hashlib.sha256(image).hexdigest()[:24]}.json"
    if key.exists():
        return json.loads(key.read_text())
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        contents=[types.Part.from_bytes(data=image, mime_type=mime), PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    data = json.loads(resp.text)
    key.write_text(json.dumps(data))
    return data
