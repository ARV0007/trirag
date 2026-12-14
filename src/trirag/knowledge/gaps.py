"""Knowledge gaps: questions TriRAG could not answer from its manuals.

The writer reports `covered: false` when the facts and passages don't answer the question.
Every such question is logged here. The knowledge agent (knowledge/extend.py) later reads the
log, groups the gaps, and proposes new manuals to fill them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

GAPS = Path(__file__).resolve().parents[3] / "data" / "processed" / "knowledge_gaps.jsonl"


def log_gap(question: str, query_en: str, lang: str, reason: str, path: Path | None = None) -> dict:
    path = path or GAPS                      # read at call time
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in read_gaps(path):              # same open gap already logged: don't pile up duplicates
        if old["question"] == question and old["reason"] == reason:
            return old
    row = {"t": time.time(), "question": question, "query_en": query_en, "lang": lang,
           "reason": reason, "status": "open"}
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read_gaps(path: Path | None = None, status: str | None = "open") -> list[dict]:
    path = path or GAPS
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if status is None or r.get("status") == status]


def mark(path: Path, predicate, status: str) -> int:
    rows = read_gaps(path, None)
    n = 0
    for r in rows:
        if predicate(r):
            r["status"] = status
            n += 1
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return n
