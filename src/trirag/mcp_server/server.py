"""TriRAG as an MCP server, so other AI agents (Claude, IDE agents...) can use it as a tool.

Tools: diagnose_vibration, search_manuals, explain_fault, ask_trirag, reply_trirag,
       create_work_order, machine_history, record_repair, run_watchdog, knowledge_gaps

Deliberately NOT exposed: approving a new manual for the library, and approving work orders.
The caller here may itself be an AI; those decisions stay with a person (web UI / CLI).
Run (stdio):  uv run python -m trirag.mcp_server.server
"""

from __future__ import annotations

import uuid
from pathlib import Path

from mcp.server.mcpserver import MCPServer  # MCP SDK 2.x (FastMCP was renamed)

ROOT = Path(__file__).resolve().parents[3]
CWRU = ROOT / "data" / "raw" / "cwru"
mcp = MCPServer("trirag")
_sessions: dict = {}


def _recording(file_id: str):
    from trirag.vibration.loader import load_recording, read_manifest
    return load_recording(CWRU, next(r for r in read_manifest(CWRU) if r["file_id"] == file_id))


@mcp.tool()
def diagnose_vibration(cwru_file_id: str, bearing: str = "6205") -> dict:
    """Diagnose a bearing from a CWRU vibration recording. Returns label, certainty and evidence."""
    from trirag.vibration.bearings import lookup_bearing
    from trirag.vibration.model import verdict
    rec = _recording(cwru_file_id)
    b = lookup_bearing(bearing)
    if b is None:
        return {"error": f"bearing {bearing} not in catalogue"}
    v = verdict(rec.signal, rec.fs, rec.rpm, b)
    return {"label": v.label, "certainty": v.certainty, "evidence": v.physics.explain(),
            "defect_frequencies_hz": v.physics.defect_frequencies, "ml_probs": v.ml_probs}


@mcp.tool()
def search_manuals(query: str, k: int = 5) -> list[dict]:
    """Hybrid search (Hindi/Hinglish/English) over the maintenance manuals, with page numbers."""
    from trirag.agent.lang import detect_language, rewrite_query
    from trirag.retrieval.search import HybridSearcher
    extra = [] if detect_language(query) == "en" else [rewrite_query(query)]
    hits = HybridSearcher().search(query, k=k, mode="hybrid", extra_queries=extra)
    return [{"doc_id": h.doc_id, "pages": h.pages, "text": h.text[:800]} for h in hits]


@mcp.tool()
def explain_fault(label: str) -> list[dict]:
    """Root causes for a bearing fault (inner_race / outer_race / ball): prior, check question, fix, pages."""
    from trirag.graph.query import explain_failure
    return [{k: r[k] for k in ("cause", "prior", "question", "question_hi", "fix", "doc_id", "pages")}
            for r in explain_failure(label)]


@mcp.tool()
def ask_trirag(question: str, cwru_file_id: str = "", machine_id: str = "") -> dict:
    """Start a TriRAG conversation with the agent crew. It may ask for evidence (a question, a
    measurement or a photo) or for lockout confirmation; answer with reply_trirag."""
    from trirag.agent.crew import CrewSession
    s = CrewSession()
    rec = _recording(cwru_file_id) if cwru_file_id else None
    out = s.start(question, signal=None if rec is None else rec.signal, rpm=rec.rpm if rec else 1797.0,
                  machine_id=machine_id or None)
    sid = uuid.uuid4().hex[:12]
    _sessions[sid] = s
    return {"session_id": sid, **out}


@mcp.tool()
def reply_trirag(session_id: str, text: str) -> dict:
    """Answer TriRAG's request (evidence, or lockout confirmation)."""
    s = _sessions[session_id]
    out = s.reply(text)
    return {"session_id": session_id, "status": s.state.get("status"), **out}


@mcp.tool()
def machine_history(machine_id: str) -> dict:
    """What TriRAG remembers about a machine: greasing, past diagnoses, confirmed and failed fixes."""
    from trirag.memory import machines as M
    return {"summary": M.summary(machine_id), "events": M.history(machine_id)[-30:]}


@mcp.tool()
def record_repair(case_id: int, cause_id: str, bearing_replaced: bool = True) -> dict:
    """Tell TriRAG which root cause was fixed for a case. It is confirmed only if the fault stays
    away; if it comes back, the watchdog reopens the case with the next most likely cause."""
    from trirag.agent import learning as L
    return L.record_repair(case_id, cause_id, bearing_replaced)


@mcp.tool()
def run_watchdog() -> dict:
    """Run the watchdog now: trends, remaining-life estimates, repair reviews, DRAFT work orders."""
    from trirag.watchdog.watchdog import run
    return run()


@mcp.tool()
def knowledge_gaps() -> dict:
    """Questions TriRAG could not answer from its manuals, and manuals proposed to fill them
    (approval is done by a person, not through this tool)."""
    from trirag.knowledge.extend import load
    from trirag.knowledge.gaps import read_gaps
    return {"gaps": read_gaps(status=None), "proposals": load()}


@mcp.tool()
def create_work_order(machine: str, fault: str, cause: str, steps: list[str],
                      parts: list[str] | None = None) -> dict:
    """Create a DRAFT maintenance work order (a person must approve it)."""
    from trirag.actions import work_orders
    return work_orders.create(machine, fault, cause, steps, parts or [])


if __name__ == "__main__":
    mcp.run()
