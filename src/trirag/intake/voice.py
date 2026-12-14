"""Hindi / Hinglish / English voice note -> text.

On the Mac: mlx-whisper on the Apple chip (fast, no audio leaves the machine).
Anywhere else (Linux server, Docker): the same Whisper model through Hugging Face
transformers on the CPU. Slower, but it means the deployed app still accepts voice notes.
First use downloads the model (~1.6 GB).
"""

from __future__ import annotations

import os
from functools import lru_cache

MODEL = os.getenv("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
CPU_MODEL = os.getenv("WHISPER_CPU_MODEL", "openai/whisper-large-v3-turbo")


class VoiceUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _cpu_pipeline():
    try:
        from transformers import pipeline
    except ImportError as e:  # pragma: no cover - depends on install
        raise VoiceUnavailable("no speech-to-text backend installed") from e
    return pipeline("automatic-speech-recognition", model=CPU_MODEL, device="cpu")


def _raw_transcribe(path: str, language: str | None) -> dict:
    try:
        import mlx_whisper
    except ImportError:
        kwargs = {"generate_kwargs": {"language": language}} if language else {}
        out = _cpu_pipeline()(path, **kwargs)
        if language is None:
            from trirag.agent.lang import detect_language
            language = {"hi": "hi"}.get(detect_language(out["text"]), "en")
        return {"text": out["text"], "language": language}
    out = mlx_whisper.transcribe(path, path_or_hf_repo=MODEL, language=language)
    return {"text": out["text"], "language": out.get("language")}


def transcribe(path: str, language: str | None = None) -> dict:
    from trirag.intake.lexicon import fix_terms

    out = _raw_transcribe(path, language)
    return {"text": fix_terms(out["text"].strip()), "language": out.get("language")}
