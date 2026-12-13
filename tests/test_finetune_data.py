"""The reranker training data must never touch the pages the retrieval eval tests on."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "finetune_reranker", Path(__file__).resolve().parent.parent / "scripts" / "finetune_reranker.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

LONG = "x" * 300


def chunk(cid, doc, pages, text=LONG):
    return {"chunk_id": cid, "doc_id": doc, "pages": pages, "text": text}


def test_eval_pages_are_held_out():
    held = F.eval_pages()
    assert ("crane_pump_troubleshooting", 1) in held
    chunks = [chunk("a", "crane_pump_troubleshooting", [1]), chunk("b", "weg_motor_iom", [999]),
              chunk("c", "weg_motor_iom", [998], text="short")]
    assert [c["chunk_id"] for c in F.pick_chunks(chunks, held, per_doc=10)] == ["b"]


def test_hard_negatives_skip_same_page_and_eval_pages():
    held = {("skf", 5)}
    pos = chunk("p", "skf", [3])
    ranked = [pos, chunk("same_page", "skf", [3]), chunk("eval", "skf", [5]),
              chunk("n1", "skf", [4]), chunk("n2", "weg", [3]), chunk("n3", "weg", [9])]
    assert [c["chunk_id"] for c in F.hard_negatives(pos, ranked, 2, held)] == ["n1", "n2"]


def test_validation_split_never_shares_a_chunk():
    rows = [{"chunk_id": f"c{i // 3}", "lang": lang} for i, lang in
            enumerate(["en", "hi", "hinglish"] * 20)]
    train, val = F.split_by_chunk(rows)
    assert val and not ({r["chunk_id"] for r in train} & {r["chunk_id"] for r in val})
    assert len(train) + len(val) == len(rows)
