"""Fine-tune the reranker on Hindi / Hinglish / English maintenance questions.

Why: the Day 3 eval showed the off-the-shelf reranker (bge-reranker-v2-m3) makes Hinglish
retrieval WORSE (hybrid 79% -> hybrid_rerank 71% hit@5). It was never trained on romanised
Hindi or workshop language. So we teach it, with data made from our own manuals.

Plain-English recipe (three stages, each a separate process so memory is freed in between):

  data   For manual chunks that are NOT on any page used by the retrieval eval (held out, so
         the final score can't be cheated), Gemini writes one question per language that the
         chunk answers. Hard negatives = chunks our hybrid search ranks high for that question
         but that are from a different page. (A model learns most from "almost right" answers.)
  train  Show the reranker groups of [right chunk, 3 near-misses] and train it to give the right
         one the highest score (softmax cross-entropy over the group = "listwise" loss).
         Only the top 6 of 24 layers learn; the rest stay frozen. That fits in 16 GB and keeps
         the model from forgetting what it already knew.
  eval   Run the normal retrieval eval with RERANK_MODEL pointing at the new model, written to
         evals/results/retrieval_finetuned.md next to the baseline.

Run on the Mac (databases up):
    uv run python scripts/finetune_reranker.py data
    uv run python scripts/finetune_reranker.py train
    RERANK_MODEL=data/processed/models/reranker-mistri MISTRI_EVAL_NAME=retrieval_finetuned \
        uv run python scripts/eval_retrieval.py
(scripts/day5-run.command does all of this.)
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CHUNKS = ROOT / "data" / "processed" / "chunks"
QUESTIONS = ROOT / "evals" / "retrieval_questions.json"
TRAIN_FILE = ROOT / "data" / "processed" / "reranker_train.jsonl"
OUT_MODEL = ROOT / "data" / "processed" / "models" / "reranker-mistri"
BASE_MODEL = "BAAI/bge-reranker-v2-m3"

CHUNKS_PER_DOC = 60        # cap so the two big manuals don't drown the pump guides
N_NEGATIVES = 3
TRAINABLE_LAYERS = 6
EPOCHS = 2
LR = 1e-5
MAX_LEN = 320
GRAD_ACCUM = 4
SEED = 7

GEN_PROMPT = """You are helping build a search engine for machine technicians in Indian workshops.
Here is a passage from a maintenance manual:
---
{text}
---
Write ONE question a technician might ask that this passage answers, in each of three styles:
- "en": plain English
- "hi": Hindi in Devanagari, the way a technician speaks (English machine words like motor,
  bearing, pump, seal can stay as they are spoken: मोटर, बेयरिंग, पंप, सील)
- "hinglish": romanised Hindi as typed on WhatsApp (e.g. "motor garam ho rahi hai kya karu")
The question must be answerable from the passage, short (under 20 words), and must NOT copy
sentences from it. If the passage has no useful maintenance content (a title page, a
copyright notice, an index), return {{"skip": true}}.
Return JSON only: {{"en": "...", "hi": "...", "hinglish": "..."}}"""


# ---------------------------------------------------------------- pure helpers (unit-tested)

def eval_pages() -> set[tuple[str, int]]:
    """Every (document, page) that any eval question expects. These pages are held out."""
    qs = json.loads(QUESTIONS.read_text())["questions"]
    return {(doc, p) for q in qs for doc, pages in q["expected"].items() for p in pages}


def is_held_out(chunk: dict, held: set[tuple[str, int]]) -> bool:
    return any((chunk["doc_id"], p) in held for p in chunk["pages"])


def usable(chunk: dict) -> bool:
    """Skip tiny chunks (titles, page numbers) that can't answer a question."""
    return len(chunk["text"]) >= 250


def pick_chunks(chunks: list[dict], held: set[tuple[str, int]], per_doc: int,
                seed: int = SEED) -> list[dict]:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        if usable(c) and not is_held_out(c, held):
            by_doc.setdefault(c["doc_id"], []).append(c)
    rng = random.Random(seed)
    picked = []
    for doc in sorted(by_doc):
        rows = by_doc[doc][:]
        rng.shuffle(rows)
        picked += rows[:per_doc]
    return picked


def hard_negatives(positive: dict, ranked: list[dict], n: int,
                   held: set[tuple[str, int]]) -> list[dict]:
    """Highly ranked chunks that are NOT the answer: a different page (or document), and never
    a held-out eval page (so eval pages never appear in training at all)."""
    pos_pages = {(positive["doc_id"], p) for p in positive["pages"]}
    out = []
    for c in ranked:
        pages = {(c["doc_id"], p) for p in c["pages"]}
        if c["chunk_id"] == positive["chunk_id"] or pages & pos_pages or pages & held:
            continue
        out.append(c)
        if len(out) == n:
            break
    return out


def split_by_chunk(rows: list[dict], val_share: float = 0.15, seed: int = SEED):
    """Validation split by source chunk, so the same passage is never in both halves."""
    ids = sorted({r["chunk_id"] for r in rows})
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * val_share))])
    return [r for r in rows if r["chunk_id"] not in val_ids], [r for r in rows if r["chunk_id"] in val_ids]


# ---------------------------------------------------------------- stage 1: data

def stage_data() -> int:
    from mistri.llm import json_call
    from mistri.retrieval.search import HybridSearcher

    chunks = [json.loads(line) for f in sorted(CHUNKS.glob("*.jsonl")) for line in f.open()]
    held = eval_pages()
    picked = pick_chunks(chunks, held, CHUNKS_PER_DOC)
    print(f"{len(chunks)} chunks, {len(held)} held-out eval pages, {len(picked)} chunks picked")

    searcher = HybridSearcher(candidates=30)
    by_id = {c["chunk_id"]: c for c in chunks}
    rows, skipped = [], 0
    for i, c in enumerate(picked, 1):
        try:
            q = json_call(GEN_PROMPT.format(text=c["text"][:1500]))
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}] LLM failed: {e}")
            skipped += 1
            continue
        if q.get("skip") or not all(q.get(k) for k in ("en", "hi", "hinglish")):
            skipped += 1
            continue
        for lang in ("en", "hi", "hinglish"):
            hits = searcher.search(q[lang], k=15, mode="hybrid")
            ranked = [by_id.get(h.chunk_id, {"chunk_id": h.chunk_id, "doc_id": h.doc_id,
                                             "pages": h.pages, "text": h.text}) for h in hits]
            negs = hard_negatives(c, ranked, N_NEGATIVES, held)
            if len(negs) < N_NEGATIVES:
                continue
            rows.append({"chunk_id": c["chunk_id"], "lang": lang, "query": q[lang],
                         "positive": c["text"], "negatives": [n["text"] for n in negs]})
        if i % 20 == 0:
            print(f"  {i}/{len(picked)} chunks, {len(rows)} training groups")

    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRAIN_FILE.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    langs = {lang: sum(r["lang"] == lang for r in rows) for lang in ("en", "hi", "hinglish")}
    print(f"wrote {len(rows)} groups {langs} to {TRAIN_FILE} (skipped {skipped} chunks)")
    print("RERANK_DATA_OK" if len(rows) >= 150 else "RERANK_DATA_TOO_SMALL")
    return 0 if len(rows) >= 150 else 1


# ---------------------------------------------------------------- stage 2: train

def _device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scores(model, tok, query: str, passages: list[str], device):
    batch = tok([query] * len(passages), passages, padding=True, truncation=True,
                max_length=MAX_LEN, return_tensors="pt").to(device)
    return model(**batch).logits.view(-1)


def _val_mrr(model, tok, rows, device) -> float:
    import torch
    model.eval()
    rr = 0.0
    with torch.no_grad():
        for r in rows:
            s = _scores(model, tok, r["query"], [r["positive"]] + r["negatives"], device)
            rank = 1 + int((s[1:] > s[0]).sum())
            rr += 1.0 / rank
    model.train()
    return rr / len(rows)


def stage_train() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [json.loads(line) for line in TRAIN_FILE.open()]
    train, val = split_by_chunk(rows)
    print(f"{len(train)} train groups, {len(val)} validation groups")
    torch.manual_seed(SEED)
    device = _device()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    # "eager" attention: on the Apple GPU the fast (sdpa) kernel can't apply dropout while training
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, attn_implementation="eager").to(device)

    # Freeze everything, then unfreeze the top layers and the scoring head.
    for p in model.parameters():
        p.requires_grad = False
    layers = model.roberta.encoder.layer
    for layer in layers[-TRAINABLE_LAYERS:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"device={device}  trainable params {sum(p.numel() for p in trainable) / 1e6:.0f}M "
          f"of {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

    base_mrr = _val_mrr(model, tok, val, device)
    print(f"validation MRR before training: {base_mrr:.3f}")
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    best, history = base_mrr, [{"epoch": 0, "val_mrr": round(base_mrr, 4)}]
    model.train()
    for epoch in range(1, EPOCHS + 1):
        random.Random(SEED + epoch).shuffle(train)
        t0, running = time.time(), 0.0
        for step, r in enumerate(train, 1):
            s = _scores(model, tok, r["query"], [r["positive"]] + r["negatives"], device)
            loss = loss_fn(s.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
            (loss / GRAD_ACCUM).backward()
            running += loss.item()
            if step % GRAD_ACCUM == 0:
                opt.step()
                opt.zero_grad()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train)} loss {running / 100:.3f} "
                      f"({time.time() - t0:.0f}s)")
                running = 0.0
        opt.step()
        opt.zero_grad()
        mrr = _val_mrr(model, tok, val, device)
        history.append({"epoch": epoch, "val_mrr": round(mrr, 4)})
        print(f"epoch {epoch}: validation MRR {mrr:.3f}")
        if mrr > best:
            best = mrr
            OUT_MODEL.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_MODEL)
            tok.save_pretrained(OUT_MODEL)
            print(f"  saved -> {OUT_MODEL}")

    report = {"base_model": BASE_MODEL, "train_groups": len(train), "val_groups": len(val),
              "trainable_layers": TRAINABLE_LAYERS, "epochs": EPOCHS, "lr": LR,
              "history": history, "improved": best > base_mrr}
    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reranker_training.json").write_text(json.dumps(report, indent=2))
    if best <= base_mrr:
        print("no improvement on validation; keeping the original reranker")
        print("RERANK_TRAIN_NO_GAIN")
        return 0
    print("RERANK_TRAIN_OK")
    return 0


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "data":
        sys.exit(stage_data())
    if stage == "train":
        sys.exit(stage_train())
    print(__doc__)
    sys.exit(2)
