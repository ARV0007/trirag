"""Troubleshooting tables -> (symptom, cause, remedy) edges for the fault graph.

Plain English: pump and motor manuals have "Trouble / Possible cause / Remedy" tables. They
are already a graph written as a table: each row says "this symptom can be caused by this,
fix it like that". We hand the text of those pages to an LLM and ask it to copy the rows out
as JSON, using only the manual's own words.

LLMs sometimes invent things, so every extracted phrase goes through a grounding check: most
of its words must actually appear on the source page. Rows that fail are dropped and counted.
That count is reported, so the graph's faithfulness is measurable rather than assumed.

Run on the Mac (after parse):  uv run python -m trirag.graph.extract
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from trirag.llm import json_call

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
OUT = PROC / "graph" / "extracted.json"

# Which pages hold troubleshooting tables (1-based PDF pages, found on Day 2).
TARGETS = [
    {"doc_id": "crane_pump_troubleshooting", "machine": "centrifugal_pump", "pages": [1, 2, 3]},
    {"doc_id": "weg_motor_iom", "machine": "induction_motor", "pages": [53, 54]},
    {"doc_id": "pump_om_guyer", "machine": "centrifugal_pump", "pages": list(range(9, 19))},
]

PROMPT = """You are converting a maintenance troubleshooting table into structured data.

Source: "{title}", page {page}. Machine: {machine}.
Rules:
- Copy wording from the text. Do not invent symptoms, causes or remedies.
- One entry per symptom (also called trouble / abnormality / problem).
- Each cause gets the remedy written next to it, or null if the text gives none.
- If the page has no troubleshooting content, return {{"entries": []}}.

Return JSON only:
{{"entries": [{{"symptom": "...", "causes": [{{"cause": "...", "remedy": "..." }}]}}]}}

TEXT:
{text}
"""

STOP = set("a an the of to in on and or is are be by for with not no if at as it its this that from "
           "too than then into out up down".split())


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


def grounded(phrase: str | None, source: str, min_overlap: float = 0.6) -> bool:
    """True if at least min_overlap of the phrase's content words appear in the source."""
    if not phrase:
        return True
    w = words(phrase)
    if not w:
        return False
    src = set(words(source))
    return sum(x in src for x in w) / len(w) >= min_overlap


def page_texts(doc_id: str) -> dict[int, str]:
    """Text per page, assembled from the Docling chunks and tables."""
    pages: dict[int, list[str]] = {}
    for line in (PROC / "chunks" / f"{doc_id}.jsonl").read_text().splitlines():
        ch = json.loads(line)
        for p in ch["pages"] or []:
            pages.setdefault(p, []).append(ch["text"])
    tpath = PROC / "tables" / f"{doc_id}.jsonl"
    if tpath.exists():
        for line in tpath.read_text().splitlines():
            t = json.loads(line)
            rows = [" | ".join(t["header"])] + [" | ".join(r) for r in t["rows"]]
            pages.setdefault(t["page"], []).append("TABLE:\n" + "\n".join(rows))
    return {p: "\n\n".join(v) for p, v in pages.items()}


def extract_page(title: str, machine: str, page: int, text: str) -> dict:
    data = json_call(PROMPT.format(title=title, page=page, machine=machine, text=text[:12000]))
    kept, dropped = [], 0
    for e in data.get("entries", []):
        if not grounded(e.get("symptom"), text):
            dropped += 1 + len(e.get("causes", []))
            continue
        causes = []
        for c in e.get("causes", []):
            if grounded(c.get("cause"), text) and grounded(c.get("remedy"), text):
                causes.append({"cause": c["cause"].strip(), "remedy": (c.get("remedy") or None)})
            else:
                dropped += 1
        if causes:
            kept.append({"symptom": e["symptom"].strip(), "causes": causes})
    return {"entries": kept, "dropped": dropped}


def main() -> int:
    titles = {d["doc_id"]: d["title"] for d in
              json.loads((ROOT / "data" / "manuals.json").read_text())["documents"]}
    results, total_kept, total_dropped = [], 0, 0
    for t in TARGETS:
        texts = page_texts(t["doc_id"])
        for page in t["pages"]:
            text = texts.get(page, "")
            if len(text) < 80:
                continue
            r = extract_page(titles[t["doc_id"]], t["machine"], page, text)
            n = sum(len(e["causes"]) for e in r["entries"])
            total_kept += n
            total_dropped += r["dropped"]
            print(f"{t['doc_id']} p{page}: {len(r['entries'])} symptoms, {n} cause rows, "
                  f"{r['dropped']} dropped by grounding check", flush=True)
            for e in r["entries"]:
                results.append({"doc_id": t["doc_id"], "page": page, "machine": t["machine"], **e})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"entries": results, "kept_cause_rows": total_kept,
                               "dropped_rows": total_dropped}, indent=2, ensure_ascii=False))
    rate = total_kept / max(1, total_kept + total_dropped)
    print(f"EXTRACT_OK kept={total_kept} dropped={total_dropped} grounded_rate={rate:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
