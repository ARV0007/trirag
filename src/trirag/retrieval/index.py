"""Put every manual chunk into Qdrant, twice over: by meaning and by key words.

BGE-M3 turns each chunk into
  * a dense vector (1024 numbers): captures meaning, works across Hindi and English
  * a sparse vector: a short list of (token id, weight) for the words that matter most,
    good for exact terms like "6205", "NPSH", "foot valve"
Both live in one Qdrant collection, as two named vectors, so one point = one chunk.

Run on the Mac (after parse):  uv run python -m trirag.retrieval.index
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[3]
CHUNKS = ROOT / "data" / "processed" / "chunks"
COLLECTION = "manuals"
DENSE_DIM = 1024


def embed_device() -> dict:
    """EMBED_DEVICE=cpu pins BGE-M3 to the CPU (the ZeroGPU demo, where CUDA is only emulated)."""
    d = os.getenv("EMBED_DEVICE")
    return {"devices": d} if d else {}


def to_sparse(lexical_weights: dict) -> tuple[list[int], list[float]]:
    """BGE-M3 gives {token_id(str): weight}; Qdrant wants parallel index/value lists."""
    items = sorted((int(k), float(v)) for k, v in lexical_weights.items() if float(v) > 0)
    return [i for i, _ in items], [v for _, v in items]


def load_chunks() -> list[dict]:
    rows = []
    for path in sorted(CHUNKS.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


_LOCAL_CLIENT = None


def qdrant():
    """Qdrant server by URL (local dev: Docker), or an embedded on-disk store when QDRANT_PATH is
    set (the public demo: no server). Embedded mode allows one client per process, so it is shared."""
    global _LOCAL_CLIENT
    from qdrant_client import QdrantClient
    path = os.getenv("QDRANT_PATH")
    if path:
        if _LOCAL_CLIENT is None:
            _LOCAL_CLIENT = QdrantClient(path=path)
        return _LOCAL_CLIENT
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def main() -> int:
    from FlagEmbedding import BGEM3FlagModel
    from qdrant_client import models

    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents")
    model = BGEM3FlagModel(os.getenv("EMBED_MODEL", "BAAI/bge-m3"), use_fp16=False, **embed_device())

    client = qdrant()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )

    batch = 16
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        out = model.encode([c["embed_text"] for c in part], batch_size=batch, max_length=512,
                           return_dense=True, return_sparse=True)
        points = []
        for k, c in enumerate(part):
            idx, val = to_sparse(out["lexical_weights"][k])
            points.append(models.PointStruct(
                id=start + k,
                vector={"dense": out["dense_vecs"][k].tolist(),
                        "sparse": models.SparseVector(indices=idx, values=val)},
                payload={key: c[key] for key in ("chunk_id", "doc_id", "title", "headings", "pages", "text")},
            ))
        client.upsert(COLLECTION, points=points)
        print(f"   indexed {min(start + batch, len(chunks))}/{len(chunks)}", flush=True)
    print(f"INDEX_OK {client.count(COLLECTION).count} points")
    return 0


def index_doc(doc_id: str, chunks: list[dict] | None = None, model=None) -> int:
    """Add (or replace) ONE document in the existing collection, without touching the others.
    Point ids are derived from chunk ids, so re-indexing the same document replaces it."""
    import uuid

    from FlagEmbedding import BGEM3FlagModel
    from qdrant_client import models

    if chunks is None:
        path = CHUNKS / f"{doc_id}.jsonl"
        chunks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    model = model or BGEM3FlagModel(os.getenv("EMBED_MODEL", "BAAI/bge-m3"), use_fp16=False, **embed_device())
    client = qdrant()
    client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))
    for start in range(0, len(chunks), 16):
        part = chunks[start:start + 16]
        out = model.encode([c["embed_text"] for c in part], batch_size=16, max_length=512,
                           return_dense=True, return_sparse=True)
        points = []
        for k, c in enumerate(part):
            idx, val = to_sparse(out["lexical_weights"][k])
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                vector={"dense": out["dense_vecs"][k].tolist(), "sparse": models.SparseVector(indices=idx, values=val)},
                payload={key: c[key] for key in ("chunk_id", "doc_id", "title", "headings", "pages", "text")}))
        client.upsert(COLLECTION, points=points)
    return len(chunks)


if __name__ == "__main__":
    sys.exit(main())
