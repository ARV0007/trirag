"""Download TriRAG's two local models AND prove they work (about 4.5 GB on first run).

Run after `uv sync`, from the trirag folder:
    uv run python scripts/download_models.py

  BAAI/bge-m3              -> embeddings. One model gives a dense vector (meaning) and a sparse
                              vector (important words) for 100+ languages, so a Hindi question
                              can find an English manual page directly.
  BAAI/bge-reranker-v2-m3  -> reranker. Re-reads (question, passage) pairs and scores how well
                              the passage answers the question. Also multilingual.

The models are loaded through FlagEmbedding itself, so it downloads exactly the files it needs
(including the small sparse-head file BGE-M3 uses for keyword weights). Everything lands in the
standard Hugging Face cache (~/.cache/huggingface) and is reused next time.

The smoke test at the end checks the one thing TriRAG depends on most: a Hindi or Hinglish
complaint should sit closer to the matching English manual line than to an unrelated one.
"""

from __future__ import annotations

import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

QUERIES = {
    "Hindi": "मोटर से घर्र-घर्र की आवाज़ आ रही है और बेयरिंग गरम हो रहा है",
    "Hinglish": "motor se ghar ghar awaaz aa rahi hai aur bearing garam ho raha hai",
    "English": "The motor is making a grinding noise and the bearing is running hot",
}
PASSAGES = {
    "match": "Excessive bearing noise and high bearing temperature: check lubrication, "
             "look for contamination, and inspect the bearing races for damage.",
    "unrelated": "Priming the pump: fill the casing and suction pipe with liquid before "
                 "starting, and open the air vent until water flows out.",
}


def main() -> int:
    from FlagEmbedding import BGEM3FlagModel, FlagReranker

    print(f"==> loading {EMBED_MODEL} (first run downloads ~2.3 GB)")
    t0 = time.time()
    embedder = BGEM3FlagModel(EMBED_MODEL, use_fp16=False)
    print(f"    loaded in {time.time() - t0:.0f}s")

    print(f"==> loading {RERANK_MODEL} (first run downloads ~2.3 GB)")
    t0 = time.time()
    reranker = FlagReranker(RERANK_MODEL, use_fp16=False)
    print(f"    loaded in {time.time() - t0:.0f}s")

    print("\n==> smoke test: does each language find the right English manual line?")
    passages = list(PASSAGES.values())
    p_out = embedder.encode(passages, return_dense=True, return_sparse=True)
    q_out = embedder.encode(list(QUERIES.values()), return_dense=True, return_sparse=True)

    all_ok = True
    for i, lang in enumerate(QUERIES):
        dense = [float(q_out["dense_vecs"][i] @ p_out["dense_vecs"][j]) for j in range(2)]
        rerank = reranker.compute_score(
            [[QUERIES[lang], p] for p in passages], normalize=True
        )
        ok = dense[0] > dense[1] and rerank[0] > rerank[1]
        all_ok &= ok
        print(f"    {lang:<9} dense match={dense[0]:.3f} unrelated={dense[1]:.3f} | "
              f"rerank match={rerank[0]:.3f} unrelated={rerank[1]:.3f}  {'OK' if ok else 'CHECK'}")

    top_words = sorted(p_out["lexical_weights"][0].items(), key=lambda kv: -kv[1])[:5]
    print(f"\n    sparse vector sample (top token ids -> weights): {top_words}")

    print("\nAll models ready." if all_ok else "\nModels loaded, but a language check failed. Paste this output to Claude.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
