"""Hindi / Hinglish / English voice note -> text, on the Mac's own chip (mlx-whisper).

Runs locally: no audio leaves the machine. First use downloads the Whisper model (~1.6 GB).
"""

from __future__ import annotations

import os

MODEL = os.getenv("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")


def transcribe(path: str, language: str | None = None) -> dict:
    import mlx_whisper

    out = mlx_whisper.transcribe(path, path_or_hf_repo=MODEL, language=language)
    return {"text": out["text"].strip(), "language": out.get("language")}
