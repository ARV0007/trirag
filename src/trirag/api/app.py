"""TriRAG HTTP API (FastAPI).

  POST /api/sessions                 start: text and/or voice note, optional vibration file,
                                     optional nameplate photo
  POST /api/sessions/{id}/reply      answer a follow-up question (text or voice note)
  GET  /api/sessions/{id}            full state: verdict, belief, trace, sources
  GET  /api/stream/{file_id}         live replay of a CWRU recording (Server-Sent Events)
  GET  /api/work-orders              list;  POST to create;  POST /{id}/status to approve
  GET  /                             the web UI

Run:  uv run uvicorn trirag.api.app:app --port 8090
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from trirag.actions import work_orders
from trirag.agent.graph import TriRAGSession

ROOT = Path(__file__).resolve().parents[3]
UI = Path(__file__).with_name("static") / "index.html"
app = FastAPI(title="TriRAG", version="0.4.0")
SESSIONS: dict[str, TriRAGSession] = {}
_tools = None


def tools():
    global _tools
    if _tools is None:
        from trirag.agent.graph import Tools
        _tools = Tools()
    return _tools


def public_state(sid: str, s: TriRAGSession) -> dict:
    st = s.state
    return {"session_id": sid, "status": st.get("status"), "answer": st.get("answer"),
            "lang": st.get("lang"), "verdict": st.get("verdict"),
            "belief": {st["causes"][k]["cause"]: round(v, 3) for k, v in (st.get("belief") or {}).items()},
            "asked": st.get("asked"), "trace": st.get("trace"),
            "sources": [{"doc_id": x["doc_id"], "pages": x["pages"]} for x in st.get("sources", [])],
            "nameplate": st.get("nameplate")}


async def _voice_to_text(audio: UploadFile) -> str:
    from trirag.intake.voice import VoiceUnavailable, transcribe
    suffix = Path(audio.filename or "note.m4a").suffix or ".m4a"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(await audio.read())
    try:
        return transcribe(f.name)["text"]
    except VoiceUnavailable as e:
        raise HTTPException(503, f"voice input is not available on this server: {e}") from e


@app.post("/api/sessions")
async def start(text: str = Form(""), rpm: float = Form(0), bearing: str = Form(""),
                machine: str = Form("induction_motor"),
                vibration: UploadFile | None = File(None), nameplate: UploadFile | None = File(None),
                audio: UploadFile | None = File(None)):
    if audio is not None:
        text = (text + " " + await _voice_to_text(audio)).strip()
    if not text:
        raise HTTPException(400, "send text or a voice note")
    plate = None
    if nameplate is not None:
        from trirag.intake.nameplate import read_nameplate
        plate = read_nameplate(await nameplate.read(), nameplate.content_type or "image/jpeg")
        rpm = rpm or float(plate.get("rpm") or 0)
        bearing = bearing or (plate.get("bearing_de") or "")
    signal = None
    if vibration is not None:
        from trirag.intake.signal_file import load_signal
        signal = load_signal(await vibration.read(), vibration.filename or "signal.csv")
    s = TriRAGSession(tools())
    s.start(text, signal=signal, rpm=rpm or 1797.0, bearing=bearing or "6205", machine=machine)
    s.state["nameplate"] = plate
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = s
    return public_state(sid, s)


@app.post("/api/sessions/{sid}/reply")
async def reply(sid: str, text: str = Form(""), audio: UploadFile | None = File(None)):
    s = SESSIONS.get(sid) or (_ for _ in ()).throw(HTTPException(404, "no such session"))
    if audio is not None:
        text = (text + " " + await _voice_to_text(audio)).strip()
    if s.state.get("status") != "asking":
        raise HTTPException(409, "this session has already answered")
    s.reply(text)
    return public_state(sid, s)


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    if sid not in SESSIONS:
        raise HTTPException(404, "no such session")
    return public_state(sid, SESSIONS[sid])


@app.get("/api/stream/{file_id}")
def stream(file_id: str, realtime: bool = True):
    from trirag.live.stream import monitor
    from trirag.vibration.bearings import lookup_bearing
    from trirag.vibration.loader import load_recording, read_manifest
    cwru = ROOT / "data" / "raw" / "cwru"
    row = next((r for r in read_manifest(cwru) if r["file_id"] == file_id), None)
    if row is None:
        raise HTTPException(404, "unknown CWRU file id")
    rec = load_recording(cwru, row)

    def events():
        for ev in monitor(rec.signal[: 15 * rec.fs], rec.fs, rec.rpm, lookup_bearing("6205"),
                          realtime=realtime):
            yield f"data: {json.dumps(ev)}\n\n"
        yield "data: {\"done\": true}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


class WorkOrderIn(BaseModel):
    machine: str
    fault: str
    cause: str
    steps: list[str]
    parts: list[str] = []
    priority: str = "high"
    sources: list[str] = []


@app.get("/api/work-orders")
def list_orders():
    return work_orders.list_all()


@app.post("/api/work-orders")
def create_order(o: WorkOrderIn):
    return work_orders.create(**o.model_dump())


@app.post("/api/work-orders/{oid}/status")
def order_status(oid: int, status: str = Form(...)):
    return work_orders.set_status(oid, status)


@app.get("/api/demo-files")
def demo_files():
    """CWRU recordings available for the demo (id, truth label)."""
    from trirag.vibration.loader import read_manifest
    return [{"file_id": r["file_id"], "label": r["label"], "size_in": r["fault_size_in"],
             "load_hp": r["load_hp"]} for r in read_manifest(ROOT / "data" / "raw" / "cwru")]


@app.post("/api/sessions/demo")
async def start_demo(text: str = Form(...), file_id: str = Form("")):
    """Start a session with a CWRU recording from disk (handy for the UI demo)."""
    signal, rpm = None, 1797.0
    if file_id:
        from trirag.vibration.loader import load_recording, read_manifest
        cwru = ROOT / "data" / "raw" / "cwru"
        rec = load_recording(cwru, next(r for r in read_manifest(cwru) if r["file_id"] == file_id))
        signal, rpm = rec.signal, rec.rpm
    s = TriRAGSession(tools())
    s.start(text, signal=signal, rpm=rpm)
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = s
    return public_state(sid, s)


@app.get("/")
def ui():
    return FileResponse(UI)


_ = np  # numpy imported for type clarity of signals
