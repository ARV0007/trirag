"""Self-extending knowledge: find a manual that fills a gap, and add it, with a human's approval.

Plain English
-------------
When the writer says "the manuals don't cover this" (knowledge/gaps.py), the question is logged.
The knowledge agent then works through the gaps:

  propose   for each gap, ask Gemini with Google Search grounding for a public PDF manual that
            answers it; download each candidate to a staging folder and VET it (really a PDF,
            not too big, not already in the library). Vetted candidates become PROPOSALS.
  approve   a person reads the proposal (title, publisher, link, which questions it answers)
            and approves or rejects it. Nothing enters the library without this step.
  ingest    parse the approved PDF (Docling), SCREEN every chunk for prompt injection (guard.py:
            a downloaded PDF is untrusted), index it into Qdrant next to the others, add it to
            data/manuals.json, then re-ask the gap questions. A gap whose answer now comes from
            the new manual is marked resolved.

CLI:  uv run python -m trirag.knowledge.extend propose | list | approve ID | reject ID | ingest ID
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from trirag.agent import guard
from trirag.knowledge import gaps as G

ROOT = Path(__file__).resolve().parents[3]
PROPOSALS = ROOT / "data" / "processed" / "knowledge_proposals.json"
STAGING = ROOT / "data" / "raw" / "staging"
MANUALS = ROOT / "data" / "raw" / "manuals"
MANIFEST = ROOT / "data" / "manuals.json"
MAX_MB = 40
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) TriRAG-knowledge-agent"

SEARCH_PROMPT = """A maintenance technician asked a question that our manual library cannot answer:
"{question}"
Find up to 3 publicly available PDF documents (manufacturer manuals, maintenance handbooks,
installation/operation guides) that answer it. Prefer manufacturers and standards bodies.
For each give the direct PDF link if you can find one.
Answer as lines: TITLE | PUBLISHER | URL"""


# ----------------------------------------------------------------------------- storage

def load(path: Path | None = None) -> list[dict]:
    path = path or PROPOSALS                 # module setting read at call time (tests redirect it)
    return json.loads(path.read_text()) if path.exists() else []


def save(rows: list[dict], path: Path | None = None) -> None:
    path = path or PROPOSALS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- finding candidates

def _retry_seconds(err: Exception, default: float = 65.0) -> float:
    m = re.search(r"retry(?:Delay)?['\"]?:?\s*['\"]?(\d+(?:\.\d+)?)s", str(err)) or \
        re.search(r"retry in (\d+(?:\.\d+)?)s", str(err))
    return min(float(m.group(1)) + 2, 120.0) if m else default


def _has_retry_hint(err: Exception) -> bool:
    return bool(re.search(r"retry in \d|retryDelay", str(err)))


def _is_quota(err: Exception) -> bool:
    return "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err)


def gemini_search(question: str, tries: int = 3, sleep=time.sleep) -> list[dict]:
    """Gemini + Google Search grounding -> [{title, publisher, url}].

    Free-tier quota: on a 429 wait and retry. If grounded search stays refused, fall back to
    asking the model for public PDF links WITHOUT search; those links are never trusted as such,
    fetch_pdf() downloads and vets every one (must really be a PDF) before it becomes a proposal.
    """
    import os

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    prompt = SEARCH_PROMPT.format(question=question)
    grounded = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0)
    plain = types.GenerateContentConfig(temperature=0)
    last: Exception | None = None
    for config, label in ((grounded, "grounded"), (plain, "ungrounded")):
        for attempt in range(tries):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=config)
            except Exception as e:  # noqa: BLE001
                last = e
                if not _is_quota(e):
                    raise
                if not _has_retry_hint(e):
                    print(f"  search quota hit ({label}): no retry hint, so a daily/feature cap -> next method")
                    break
                wait = _retry_seconds(e)
                print(f"  search quota hit ({label}, try {attempt + 1}/{tries}), waiting {wait:.0f}s")
                sleep(wait)
                continue
            found = parse_search_lines(resp.text or "")
            meta = getattr(resp.candidates[0], "grounding_metadata", None) if resp.candidates else None
            for ch in (getattr(meta, "grounding_chunks", None) or []):
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    found.append({"title": getattr(web, "title", "") or "", "publisher": "", "url": web.uri})
            for f in found:
                f["via"] = label
            return found
    raise SearchUnavailable(f"web search refused after retries: {str(last)[:160]}")


def ddg_search(question: str, timeout: int = 20) -> list[dict]:
    """Keyless backup: DuckDuckGo's HTML results page, restricted to PDFs. Real links from a real
    search engine (no model involved), each still downloaded and vetted by fetch_pdf()."""
    from urllib.parse import quote_plus

    q = quote_plus(f"{question} manual filetype:pdf")
    req = urllib.request.Request(f"https://html.duckduckgo.com/html/?q={q}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read().decode("utf-8", "replace")
    return parse_ddg_html(html)


def parse_ddg_html(html: str) -> list[dict]:
    from html import unescape
    from urllib.parse import parse_qs, unquote

    out, seen = [], set()
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
        href, title = unescape(m.group(1)), re.sub(r"<[^>]+>", "", unescape(m.group(2))).strip()
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
        if href.startswith("//"):
            href = "https:" + href
        if href.startswith("http") and href not in seen:
            seen.add(href)
            out.append({"title": title, "publisher": urlparse(href).netloc, "url": href, "via": "duckduckgo"})
    return out


def search_chain(question: str) -> list[dict]:
    """Grounded Gemini -> DuckDuckGo -> ungrounded Gemini (links vetted either way)."""
    found: list[dict] = []
    try:
        found = gemini_search(question)
    except SearchUnavailable as e:
        print(f"  gemini: {str(e)[:100]}")
    real = [f for f in found if f.get("via") == "grounded"]
    if real:
        return found
    try:
        ddg = ddg_search(question)
        print(f"  duckduckgo: {len(ddg)} result(s)")
        found = ddg + found
    except Exception as e:  # noqa: BLE001
        print(f"  duckduckgo failed: {str(e)[:100]}")
    if not found:
        raise SearchUnavailable("every search method failed")
    return found


class SearchUnavailable(RuntimeError):
    """Search quota exhausted; the gap stays open and propose() can be re-run later."""


def parse_search_lines(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = re.search(r"https?://\S+", line)
        if not m:
            continue
        cells = [c.strip(" -*") for c in line.split("|")]
        out.append({"title": cells[0] if len(cells) > 1 else "", "publisher": cells[1] if len(cells) > 2 else "",
                    "url": m.group(0).rstrip(").,]")})
    return out


def public_address(url: str) -> str | None:
    """None if the URL is safe to fetch, else why not.

    These links come from a model or a search page, and it is OUR machine that follows them: a link
    to http://localhost:6333 or 169.254.169.254 would read our own services. Every address the name
    resolves to must be public.
    """
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return "only http and https links"
    try:
        found = {info[4][0] for info in socket.getaddrinfo(u.hostname, u.port or 443, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError, ValueError):
        return "unknown host"
    for a in found:
        ip = ipaddress.ip_address(a.split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            return "that host is inside a private network"
    return None


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """A public site can redirect to a private one, so each hop is checked like the first."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        why = public_address(newurl)
        if why:
            raise urllib.error.URLError(f"redirect refused: {why}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_pdf(url: str, timeout: int = 60) -> tuple[bytes | None, str]:
    """Download and vet: must be a real PDF under MAX_MB. Returns (bytes, final_url) or (None, reason)."""
    why = public_address(url)
    if why:
        return None, f"refused: {why}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
        with urllib.request.build_opener(_CheckedRedirects).open(req, timeout=timeout) as r:
            final = r.geturl()
            data = r.read(MAX_MB * 1024 * 1024 + 1)
    except Exception as e:  # noqa: BLE001
        return None, f"download failed: {e}"
    if len(data) > MAX_MB * 1024 * 1024:
        return None, f"larger than {MAX_MB} MB"
    if not data.startswith(b"%PDF"):
        return None, "not a PDF"
    return data, final


def doc_id_for(title: str, url: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (title or urlparse(url).path.rsplit("/", 1)[-1]).lower()).strip("_")[:40]
    return f"kb_{base or 'manual'}_{hashlib.sha1(url.encode()).hexdigest()[:6]}"


# ----------------------------------------------------------------------------- the three steps

def propose(gap_rows: list[dict] | None = None, search=None, fetch=fetch_pdf,
            path: Path | None = None, staging: Path | None = None, max_per_gap: int = 2) -> list[dict]:
    search = search or search_chain
    gap_rows = G.read_gaps() if gap_rows is None else gap_rows
    rows = load(path)
    known_urls = {r["url"] for r in rows} | {d.get("url") for d in _manifest_docs()}
    new = []
    for gap in gap_rows:
        q = gap.get("query_en") or gap["question"]
        took = 0
        try:
            cands = search(q)
        except SearchUnavailable as e:
            print(f"  gap {q[:60]!r}: {e} -> left open, re-run later")
            continue
        for cand in cands:
            if took >= max_per_gap or cand["url"] in known_urls:
                continue
            data, final = fetch(cand["url"])
            if data is None:
                print(f"  rejected {cand['url'][:90]} ({cand.get('via', '?')}): {final}")
                continue
            known_urls.add(cand["url"])
            pid = len(rows) + 1
            doc_id = doc_id_for(cand.get("title", ""), final)
            staging = staging or STAGING
            staging.mkdir(parents=True, exist_ok=True)
            pdf = staging / f"{doc_id}.pdf"
            pdf.write_bytes(data)
            row = {"id": pid, "status": "proposed", "doc_id": doc_id, "title": cand.get("title") or doc_id,
                   "publisher": cand.get("publisher", ""), "url": final, "domain": urlparse(final).netloc,
                   "size_mb": round(len(data) / 1e6, 2), "for_questions": [gap["question"]], "query": q, "via": cand.get("via", ""),
                   "staged_pdf": str(pdf), "proposed_at": time.time()}
            rows.append(row)
            new.append(row)
            took += 1
    save(rows, path)
    return new


def decide(pid: int, approve: bool, path: Path | None = None, who: str = "human") -> dict:
    rows = load(path)
    row = next(r for r in rows if r["id"] == pid)
    if row["status"] != "proposed":
        raise ValueError(f"proposal {pid} is {row['status']}, not proposed")
    row["status"] = "approved" if approve else "rejected"
    row["decided_by"], row["decided_at"] = who, time.time()
    save(rows, path)
    return row


def ingest(pid: int, path: Path | None = None, parse=None, index=None, search=None,
           manuals_dir: Path | None = None, manifest: Path | None = None, gaps_path: Path | None = None) -> dict:
    """Only approved proposals. parse/index/search are injectable (tests run without models)."""
    rows = load(path)
    row = next(r for r in rows if r["id"] == pid)
    if row["status"] != "approved":
        raise PermissionError(f"proposal {pid} is {row['status']}: a person must approve it first")
    doc_id = row["doc_id"]
    manuals_dir, manifest, gaps_path = manuals_dir or MANUALS, manifest or MANIFEST, gaps_path or G.GAPS
    manuals_dir.mkdir(parents=True, exist_ok=True)
    (manuals_dir / f"{doc_id}.pdf").write_bytes(Path(row["staged_pdf"]).read_bytes())
    if parse is None:
        from trirag.ingest.parse import parse_doc as parse
    if index is None:
        from trirag.retrieval.index import index_doc as index
    parsed = parse(doc_id, row["title"])
    chunks = _chunks(doc_id)
    kept, dropped = guard.screen_passages(chunks)
    n = index(doc_id, kept)
    _add_to_manifest(row, manifest)
    resolved = _recheck(row, doc_id, search, gaps_path)
    row.update(status="ingested", chunks=len(kept), dropped_chunks=len(dropped), resolved_questions=resolved,
               ingested_at=time.time(), parse=parsed)
    save(rows, path)
    return {"doc_id": doc_id, "indexed": n, "dropped_injection_chunks": len(dropped), "resolved": resolved}


def _chunks(doc_id: str) -> list[dict]:
    p = ROOT / "data" / "processed" / "chunks" / f"{doc_id}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def _manifest_docs(manifest: Path | None = None) -> list[dict]:
    manifest = manifest or MANIFEST          # read the module setting at call time, not import time
    return json.loads(manifest.read_text())["documents"] if manifest.exists() else []


def _add_to_manifest(row: dict, manifest: Path) -> None:
    data = json.loads(manifest.read_text()) if manifest.exists() else {"documents": []}
    if not any(d["doc_id"] == row["doc_id"] for d in data["documents"]):
        data["documents"].append({"doc_id": row["doc_id"], "title": row["title"], "url": row["url"],
                                  "publisher": row.get("publisher", ""), "added_by": "knowledge_agent",
                                  "approved_by": row.get("decided_by"), "for_questions": row["for_questions"]})
        manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _recheck(row: dict, doc_id: str, search, gaps_path: Path) -> list[str]:
    if search is None:
        from trirag.retrieval.search import HybridSearcher
        searcher = HybridSearcher()
        search = lambda q: searcher.search(q, k=5, mode="hybrid")  # noqa: E731
    resolved = []
    for q in row["for_questions"]:
        if any(h.doc_id == doc_id for h in search(q)):
            resolved.append(q)
    if resolved:
        G.mark(gaps_path, lambda g: g["question"] in resolved, "resolved")
    return resolved


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "list"
    if cmd == "propose":
        for r in propose():
            print(f"#{r['id']} {r['title']} ({r['domain']}, {r['size_mb']} MB) for: {r['for_questions'][0]!r}")
        print("PROPOSE_OK")
    elif cmd == "list":
        for r in load():
            print(f"#{r['id']} [{r['status']}] {r['title']} <{r['url']}> for {r['for_questions']}")
    elif cmd in ("approve", "reject"):
        r = decide(int(argv[1]), cmd == "approve")
        print(f"#{r['id']} {r['status']}")
    elif cmd == "ingest":
        print(json.dumps(ingest(int(argv[1])), indent=1, ensure_ascii=False))
        print("INGEST_OK")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
