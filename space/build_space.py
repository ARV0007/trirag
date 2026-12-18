"""Build everything the public demo needs, inside the Hugging Face Space image.

    python space/build_space.py

Nothing copyrighted is stored in the repo: the manuals and CWRU recordings are downloaded here,
at image build time, from their original public URLs (exactly what a local user does).
Steps: CWRU recordings -> vibration model -> manuals -> page chunks -> embedded Qdrant index.
Docling is not used here (too slow on a free CPU): pages are chunked from their plain text,
so citations are still by page.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUALS = ROOT / "data" / "raw" / "manuals"
CHUNKS = ROOT / "data" / "processed" / "chunks"
WINDOW, OVERLAP = 1100, 150


def run(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def clean(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_chunks(doc: dict, pdf: Path) -> list[dict]:
    import pypdfium2 as pdfium

    out = []
    pdf_doc = pdfium.PdfDocument(str(pdf))
    for p in range(len(pdf_doc)):
        text = clean(pdf_doc[p].get_textpage().get_text_range())
        if len(text) < 40:
            continue
        start = 0
        while start < len(text):
            piece = text[start:start + WINDOW]
            n = len(out)
            out.append({"chunk_id": f"{doc['doc_id']}#p{p + 1}c{n}", "doc_id": doc["doc_id"], "title": doc["title"],
                        "headings": [], "pages": [p + 1], "text": piece,
                        "embed_text": f"{doc['title']}\n{piece}"})
            if start + WINDOW >= len(text):
                break
            start += WINDOW - OVERLAP
    return out


def main() -> int:
    run(sys.executable, "scripts/download_cwru.py")
    run(sys.executable, "-m", "trirag.vibration.model")          # trains the random-forest second opinion
    run(sys.executable, "scripts/download_manuals.py")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    docs = json.loads((ROOT / "data" / "manuals.json").read_text())["documents"]
    total = 0
    for d in docs:
        pdf = MANUALS / f"{d['doc_id']}.pdf"
        if not pdf.exists():
            print(f"skip {d['doc_id']} (download failed)")
            continue
        rows = page_chunks(d, pdf)
        (CHUNKS / f"{d['doc_id']}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{d['doc_id']}: {len(rows)} chunks")
        total += len(rows)
    if total == 0:
        print("BUILD_FAILED no manuals")
        return 1
    run(sys.executable, "-m", "trirag.retrieval.index")         # QDRANT_PATH is set: embedded store
    print("SPACE_BUILD_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
