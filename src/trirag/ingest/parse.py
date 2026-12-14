"""PDF manuals -> structured text, tables and page-cited chunks (runs Docling).

Plain English: Docling reads each PDF the way a person would. It finds headings,
paragraphs and tables (keeping the rows and columns), and OCRs pages that are only images.
We save three things per document in data/processed/:

  docling/<doc_id>.md      the readable text (for eyeballing)
  tables/<doc_id>.jsonl    every table: page number, header row, rows of cells
  chunks/<doc_id>.jsonl    retrieval chunks: text, heading path, page numbers

Chunks are made with Docling's HybridChunker using the BGE-M3 tokenizer, so a chunk never
exceeds what the embedding model can read, and it never splits across sections.

Run on the Mac:  uv run python -m trirag.ingest.parse
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "manuals"
OUT = ROOT / "data" / "processed"
MAX_TOKENS = 400


def build_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = True                 # needed for the scanned pump tables
    opts.do_table_structure = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def table_records(doc, doc_id: str) -> list[dict]:
    rows_out = []
    for i, table in enumerate(doc.tables):
        try:
            df = table.export_to_dataframe(doc=doc)
        except TypeError:  # older signature
            df = table.export_to_dataframe()
        page = table.prov[0].page_no if table.prov else None
        rows_out.append({
            "doc_id": doc_id, "table_id": f"{doc_id}#t{i}", "page": page,
            "header": [str(c) for c in df.columns],
            "rows": [[str(v) for v in r] for r in df.itertuples(index=False)],
        })
    return rows_out


def chunk_records(doc, doc_id: str, title: str) -> list[dict]:
    from docling.chunking import HybridChunker

    try:
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from transformers import AutoTokenizer
        tok = HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained("BAAI/bge-m3"),
                                   max_tokens=MAX_TOKENS)
        chunker = HybridChunker(tokenizer=tok, merge_peers=True)
    except Exception:  # noqa: BLE001 - fall back to older API
        chunker = HybridChunker(tokenizer="BAAI/bge-m3", max_tokens=MAX_TOKENS, merge_peers=True)

    out = []
    for i, ch in enumerate(chunker.chunk(dl_doc=doc)):
        pages = sorted({p.page_no for item in ch.meta.doc_items for p in (item.prov or [])})
        headings = list(ch.meta.headings or [])
        out.append({
            "chunk_id": f"{doc_id}#c{i}", "doc_id": doc_id, "title": title,
            "headings": headings, "pages": pages,
            "text": ch.text,
            # what gets embedded: heading path gives the chunk its context
            "embed_text": " > ".join(headings + [""]) + ch.text if headings else ch.text,
        })
    return out


def parse_doc(doc_id: str, title: str, conv=None) -> dict:
    """Parse one PDF (data/raw/manuals/<doc_id>.pdf) -> docling markdown, tables, chunks."""
    for sub in ("docling", "tables", "chunks"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    conv = conv or build_converter()
    t0 = time.time()
    doc = conv.convert(RAW / f"{doc_id}.pdf").document
    (OUT / "docling" / f"{doc_id}.md").write_text(doc.export_to_markdown())
    tables = table_records(doc, doc_id)
    chunks = chunk_records(doc, doc_id, title)
    for name, rows in (("tables", tables), ("chunks", chunks)):
        with (OUT / name / f"{doc_id}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"doc_id": doc_id, "tables": len(tables), "chunks": len(chunks), "seconds": round(time.time() - t0, 1)}


def main(only: list[str] | None = None) -> int:
    manifest = json.loads((ROOT / "data" / "manuals.json").read_text())["documents"]
    for sub in ("docling", "tables", "chunks"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    conv = build_converter()
    summary = []
    for d in manifest:
        if only and d["doc_id"] not in only:
            continue
        pdf = RAW / f"{d['doc_id']}.pdf"
        if not pdf.exists():
            print(f"skip {d['doc_id']}: no PDF")
            continue
        t0 = time.time()
        print(f"==> {d['doc_id']} ...", flush=True)
        doc = conv.convert(pdf).document
        (OUT / "docling" / f"{d['doc_id']}.md").write_text(doc.export_to_markdown())
        tables = table_records(doc, d["doc_id"])
        chunks = chunk_records(doc, d["doc_id"], d["title"])
        for name, rows in (("tables", tables), ("chunks", chunks)):
            with (OUT / name / f"{d['doc_id']}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = {"doc_id": d["doc_id"], "tables": len(tables), "chunks": len(chunks),
             "seconds": round(time.time() - t0, 1)}
        summary.append(s)
        print(f"    {s}", flush=True)
    (OUT / "ingest_summary.json").write_text(json.dumps(summary, indent=2))
    print("PARSE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
