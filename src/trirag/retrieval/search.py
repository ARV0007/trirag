"""Hybrid search over the manuals: dense + sparse, merged by RRF, then reranked.

  1. dense search  -> top 30 by meaning
  2. sparse search -> top 30 by key words
  3. RRF merge     -> each chunk scores sum(1 / (60 + rank)) over the lists it appears in.
                      Written by hand (10 lines) so it's easy to explain and test.
  4. rerank        -> bge-reranker-v2-m3 reads (question, chunk) pairs and re-orders the top 20

mode lets the evaluation switch parts off: "dense", "sparse", "hybrid", "hybrid_rerank".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property

from dotenv import load_dotenv

from trirag.retrieval.index import COLLECTION, embed_device, qdrant, to_sparse

load_dotenv()
RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. rankings: lists of ids, best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    pages: list[int]
    headings: list[str]
    text: str
    score: float


class HybridSearcher:
    def __init__(self, candidates: int = 30, rerank_top: int = 20):
        self.candidates = candidates
        self.rerank_top = rerank_top
        self.client = qdrant()

    @cached_property
    def embedder(self):
        from FlagEmbedding import BGEM3FlagModel
        return BGEM3FlagModel(os.getenv("EMBED_MODEL", "BAAI/bge-m3"), use_fp16=False, **embed_device())

    @cached_property
    def reranker(self):
        from FlagEmbedding import FlagReranker
        return FlagReranker(os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"), use_fp16=False)

    def _query(self, vector, using: str):
        res = self.client.query_points(COLLECTION, query=vector, using=using,
                                       limit=self.candidates, with_payload=True)
        return res.points

    def _lists(self, question: str, mode: str, lists: list, payloads: dict) -> None:
        from qdrant_client import models

        q = self.embedder.encode([question], return_dense=True, return_sparse=True)
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            pts = self._query(q["dense_vecs"][0].tolist(), "dense")
            lists.append([p.payload["chunk_id"] for p in pts])
            payloads.update({p.payload["chunk_id"]: p.payload for p in pts})
        if mode in ("sparse", "hybrid", "hybrid_rerank"):
            idx, val = to_sparse(q["lexical_weights"][0])
            pts = self._query(models.SparseVector(indices=idx, values=val), "sparse")
            lists.append([p.payload["chunk_id"] for p in pts])
            payloads.update({p.payload["chunk_id"]: p.payload for p in pts})

    def search(self, question: str, k: int = 5, mode: str = "hybrid_rerank",
               extra_queries: list[str] | None = None) -> list[Hit]:
        """extra_queries: e.g. an English rewrite of a Hindi question; all lists are RRF-merged."""
        payloads: dict[str, dict] = {}
        lists: list[list[str]] = []
        for q in [question] + [x for x in (extra_queries or []) if x and x != question]:
            self._lists(q, mode, lists, payloads)

        fused = rrf(lists) if len(lists) > 1 else [(cid, 1.0 / (RRF_K + r))
                                                    for r, cid in enumerate(lists[0], 1)]
        if mode == "hybrid_rerank":
            top = [cid for cid, _ in fused[: self.rerank_top]]
            scores = self.reranker.compute_score(
                [[question, payloads[cid]["text"]] for cid in top], normalize=True)
            fused = sorted(zip(top, scores), key=lambda kv: kv[1], reverse=True)

        return [Hit(cid, payloads[cid]["doc_id"], payloads[cid]["pages"], payloads[cid]["headings"],
                    payloads[cid]["text"], float(s)) for cid, s in fused[:k]]
