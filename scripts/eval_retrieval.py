"""Retrieval evaluation: does each language find the right manual page?

    uv run python scripts/eval_retrieval.py

For 14 questions x 3 languages (English, Hindi, Hinglish) and 4 retrieval modes
(dense, sparse, hybrid RRF, hybrid + reranker) it reports Hit@5 and MRR@5.
Writes evals/results/retrieval.{json,md}.

Set TRIRAG_EVAL_NAME=retrieval_finetuned (and RERANK_MODEL=<path>) to write a second result
file for the fine-tuned reranker without overwriting the baseline.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent.lang import rewrite_query  # noqa: E402
from trirag.retrieval.search import HybridSearcher  # noqa: E402

MODES = ["dense", "sparse", "hybrid", "hybrid_rerank", "hybrid_rewrite"]
LANGS = ["en", "hi", "hinglish"]
K = 5
NAME = os.getenv("TRIRAG_EVAL_NAME", "retrieval")


def is_hit(hit, expected: dict[str, list[int]]) -> bool:
    pages = expected.get(hit.doc_id)
    return bool(pages) and bool(set(hit.pages) & set(pages))


def main() -> int:
    qs = json.loads((ROOT / "evals" / "retrieval_questions.json").read_text())["questions"]
    searcher = HybridSearcher()
    table = {m: {lang: {"hit": 0, "rr": 0.0} for lang in LANGS} for m in MODES}
    misses = []
    for q in qs:
        for lang in LANGS:
            for mode in MODES:
                if mode == "hybrid_rewrite":   # original + LLM English rewrite, RRF-merged
                    hits = searcher.search(q[lang], k=K, mode="hybrid",
                                           extra_queries=[rewrite_query(q[lang])])
                else:
                    hits = searcher.search(q[lang], k=K, mode=mode)
                rank = next((i for i, h in enumerate(hits, 1) if is_hit(h, q["expected"])), None)
                if rank:
                    table[mode][lang]["hit"] += 1
                    table[mode][lang]["rr"] += 1 / rank
                elif mode == "hybrid_rewrite":
                    misses.append({"id": q["id"], "lang": lang, "question": q[lang],
                                   "got": [(h.doc_id, h.pages) for h in hits[:3]]})
    n = len(qs)
    result = {m: {lang: {"hit@5": round(v["hit"] / n, 3), "mrr@5": round(v["rr"] / n, 3)}
                  for lang, v in langs.items()} for m, langs in table.items()}
    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}.json").write_text(json.dumps({"questions": n, "k": K, "results": result,
                                                         "misses_hybrid_rewrite": misses},
                                                        indent=2, ensure_ascii=False))
    lines = [f"# Retrieval results (reranker: {os.getenv('RERANK_MODEL', 'BAAI/bge-reranker-v2-m3')})", "",
             f"{n} questions, each asked in English, Hindi and Hinglish. Hit@{K} = the right manual "
             f"page is in the top {K}. MRR = how high it ranks (1.0 = always first).", "",
             "| mode | English hit@5 | Hindi hit@5 | Hinglish hit@5 | English MRR | Hindi MRR | Hinglish MRR |",
             "|---|---|---|---|---|---|---|"]
    for m in MODES:
        r = result[m]
        lines.append(f"| {m} | " + " | ".join(f"{r[lang]['hit@5']:.0%}" for lang in LANGS) + " | "
                     + " | ".join(f"{r[lang]['mrr@5']:.2f}" for lang in LANGS) + " |")
    lines += ["", f"Misses with hybrid + rewrite: {len(misses)}", ""]
    lines += [f"- {m['id']} ({m['lang']}): {m['question']} -> got {m['got']}" for m in misses]
    (out / f"{NAME}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("RETRIEVAL_EVAL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
