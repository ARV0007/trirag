"""Write the final answer in the technician's language, and check its citations.

The LLM only writes; it does not decide. It receives the facts already worked out
(diagnosis + evidence, most likely cause with its probability, the fix, and the retrieved
manual passages) and must cite sources as [doc_id p.N]. Afterwards every citation is checked
against the sources we actually gave it. Unknown citations are removed and counted.
"""

from __future__ import annotations

import json
import re

from mistri.llm import json_call

LANG_NAME = {"hi": "Hindi (Devanagari script)", "hinglish": "Hinglish (Hindi in Roman script, "
             "the way workshop technicians type on WhatsApp)", "en": "simple English"}

PROMPT = """You are Mistri, a senior maintenance mechanic helping a technician in a small Indian factory.
Reply in {lang}. Keep technical words like bearing, grease, seal, coupling in English.
Be short and practical: what is wrong, why (most likely cause), what to do step by step, and
any safety note. Use ONLY the facts below. After each step that comes from a manual, cite it
exactly as [doc_id p.N] using the sources listed. Never cite anything else.

TECHNICIAN SAID: {question}

FACTS (already worked out, do not change them):
{facts}

MANUAL PASSAGES:
{passages}

Return JSON only: {{"answer": "..."}}"""

CITE = re.compile(r"\[([a-z0-9_]+) p\.?\s?(\d+)\]")


def allowed_citations(sources: list[dict]) -> set[tuple[str, int]]:
    return {(s["doc_id"], int(p)) for s in sources for p in s["pages"]}


def check_citations(answer: str, allowed: set[tuple[str, int]]) -> tuple[str, int, int]:
    """Remove citations that point outside the given sources. Returns (text, kept, removed)."""
    kept = removed = 0

    def repl(m):
        nonlocal kept, removed
        if (m.group(1), int(m.group(2))) in allowed:
            kept += 1
            return m.group(0)
        removed += 1
        return ""

    return CITE.sub(repl, answer), kept, removed


def compose(question: str, lang: str, facts: dict, sources: list[dict]) -> dict:
    passages = "\n\n".join(f"[{s['doc_id']} p.{s['pages'][0] if s['pages'] else '?'}] {s['text'][:900]}"
                           for s in sources)
    prompt = PROMPT.format(lang=LANG_NAME.get(lang, "simple English"), question=question,
                           facts=json.dumps(facts, ensure_ascii=False, indent=1), passages=passages)
    try:
        text = json_call(prompt)["answer"]
    except Exception as e:  # noqa: BLE001
        text = f"(LLM unavailable: {e}) " + facts.get("summary", "")
    text, kept, removed = check_citations(text, allowed_citations(sources))
    return {"answer": text.strip(), "citations_kept": kept, "citations_removed": removed}
