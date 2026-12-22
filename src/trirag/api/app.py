"""TriRAG HTTP API (FastAPI), v2: the agent crew.

  POST /api/sessions                 start: text and/or voice note, optional vibration file,
                                     optional nameplate photo, optional machine_id
  POST /api/sessions/{id}/reply      answer the crew's request: text, voice note and/or photo
  GET  /api/sessions/{id}            full state: verdict, belief, trace, sources, effort, parts
  GET  /api/stream/{file_id}         live replay of a CWRU recording (Server-Sent Events)
  GET  /api/work-orders              list;  POST to create;  POST /{id}/status to approve

  machines + memory   GET/POST /api/machines, GET /api/machines/{id},
                      POST /api/machines/{id}/readings (routine recording), POST .../greasing
  closed loop         GET /api/cases, POST /api/cases/{case_id}/repair (+ after-repair recording)
  watchdog            POST /api/watchdog/run
  knowledge           GET /api/knowledge/gaps, GET /api/knowledge/proposals,
                      POST /api/knowledge/propose, POST /api/knowledge/proposals/{id}/approve|reject,
                      POST /api/knowledge/proposals/{id}/ingest (approved only)
  GET  /                             the web UI

Run:  uv run uvicorn trirag.api.app:app --port 8090
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from trirag.actions import work_orders
from trirag.agent.crew import CrewSession
from trirag.api import security as S
from trirag.memory import machines as M

ROOT = Path(__file__).resolve().parents[3]
UI = Path(__file__).with_name("static") / "index.html"
app = FastAPI(title="TriRAG", version="0.6.0")
app.add_middleware(S.Gate)                 # login, body cap: see security.py
SESSIONS: dict[str, CrewSession] = {}
_tools = None

# ----------------------------------------------------------------------------- public demo mode
# TRIRAG_DEMO=1 (the Hugging Face Space): everyone shares one free Gemini key, so LLM-heavy calls
# are rate-limited, and nothing that downloads from the web or changes the manual library runs.
DEMO = os.getenv("TRIRAG_DEMO") == "1"
PER_IP_PER_HOUR = int(os.getenv("DEMO_PER_IP_PER_HOUR", "12"))
GLOBAL_PER_HOUR = int(os.getenv("DEMO_GLOBAL_PER_HOUR", "60"))
_calls: dict[str, deque] = {}


def _rate_limit(request: Request) -> None:
    """Sliding one-hour window per visitor and overall. Only active in demo mode."""
    if not DEMO:
        return
    now = time.time()
    ip = S.visitor_ip(request.headers.get("x-forwarded-for"), request.client.host if request.client else "?")
    if len(_calls) > 5000:                       # forget visitors with nothing left in the window
        for k in [k for k, q in _calls.items() if not q or now - q[-1] > 3600]:
            del _calls[k]
    for key, cap in ((ip, PER_IP_PER_HOUR), ("*", GLOBAL_PER_HOUR)):
        q = _calls.setdefault(key, deque())
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= cap:
            who = "you have" if key != "*" else "the demo has"
            raise HTTPException(429, f"{who} reached the hourly limit of the free public demo; "
                                     "try again later, or run TriRAG locally (see GitHub)")
    for key in (ip, "*"):
        _calls[key].append(now)
    if len(SESSIONS) > 200:                      # keep memory bounded on a small server
        for sid in list(SESSIONS)[:100]:
            SESSIONS.pop(sid, None)


def _not_in_demo(what: str) -> None:
    if DEMO:
        raise HTTPException(403, f"{what} is switched off in the public demo (it downloads from the web "
                                 "or changes the manual library); it works when you run TriRAG locally")


@app.get("/api/demo-info")
def demo_info():
    return {"demo": DEMO, "per_ip_per_hour": PER_IP_PER_HOUR, "repo": "https://github.com/ARV0007/trirag"}


def tools():
    global _tools
    if _tools is None:
        from trirag.agent.crew import Tools
        from trirag.intake.photo_evidence import classify_photo
        _tools = Tools(classify_photo=classify_photo)
    return _tools


def public_state(sid: str, s: CrewSession) -> dict:
    st = s.state
    causes = st.get("causes") or {}
    return {"session_id": sid, "status": st.get("status"), "answer": st.get("answer"),
            "lang": st.get("lang"), "verdict": st.get("verdict"), "machine_id": st.get("machine_id"),
            "belief": {causes[k]["cause"]: round(v, 3) for k, v in (st.get("belief") or {}).items() if k in causes},
            "pending": st.get("pending"), "evidence": st.get("done"), "effort_spent": st.get("spent"),
            "unavailable": st.get("unavailable"), "parts": st.get("parts"), "case_id": st.get("case_id"),
            "safety_confirmed": st.get("safety_confirmed", False), "trace": st.get("trace"),
            "sources": [{"doc_id": x["doc_id"], "pages": x["pages"]} for x in st.get("sources", [])],
            "dropped_sources": [{"doc_id": x["doc_id"], "pages": x["pages"], "reason": x.get("reason")}
                                for x in st.get("dropped_sources", [])],
            "nameplate": st.get("nameplate")}


async def _bytes(upload: UploadFile, max_mb: int) -> bytes:
    data = await upload.read(max_mb * S.MB + 1)
    if len(data) > max_mb * S.MB:
        raise HTTPException(413, f"that file is over {max_mb} MB")
    return data


async def _photo(upload: UploadFile) -> tuple[bytes, str]:
    data = await _bytes(upload, 10)
    mime = S.image_type(data)
    if mime is None:
        raise HTTPException(415, "send a JPEG, PNG, WebP or HEIC photo")
    return data, mime


async def _recording(upload: UploadFile, default_name: str) -> np.ndarray:
    from trirag.intake.signal_file import load_signal
    data = await _bytes(upload, 25)
    try:
        return load_signal(data, upload.filename or default_name)
    except Exception as e:  # noqa: BLE001 - a file we can't read is the sender's problem, not a crash
        raise HTTPException(400, f"could not read that recording: {str(e)[:160]}") from e


async def _voice_to_text(audio: UploadFile) -> str:
    from trirag.intake.voice import VoiceUnavailable, transcribe
    suffix = Path(audio.filename or "note.m4a").suffix.lower() or ".m4a"
    if suffix not in S.AUDIO_SUFFIXES:
        raise HTTPException(415, "send the voice note as m4a, mp3, wav, ogg, opus, webm, flac or aac")
    data = await _bytes(audio, 20)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
    try:
        return transcribe(f.name)["text"]
    except VoiceUnavailable as e:
        raise HTTPException(503, f"voice input is not available on this server: {e}") from e
    finally:
        os.unlink(f.name)                        # somebody's voice: don't leave it in /tmp


@app.post("/api/sessions")
async def start(request: Request, text: str = Form("", max_length=4000), rpm: float = Form(0), bearing: str = Form(""),
                machine: str = Form("induction_motor"), machine_id: str = Form(""),
                vibration: UploadFile | None = File(None), nameplate: UploadFile | None = File(None),
                audio: UploadFile | None = File(None)):
    if not text.strip() and audio is None:
        raise HTTPException(400, "send text or a voice note")
    _rate_limit(request)                         # before the speech model and the vision model, not after
    if audio is not None:
        text = (text + " " + await _voice_to_text(audio)).strip()
        if not text:
            raise HTTPException(400, "no speech heard in that voice note")
    plate = None
    if nameplate is not None:
        from trirag.intake.nameplate import read_nameplate
        plate = read_nameplate(*await _photo(nameplate))
        rpm = rpm or float(plate.get("rpm") or 0)
        bearing = bearing or (plate.get("bearing_de") or "")
    signal = None
    if vibration is not None:
        signal = await _recording(vibration, "signal.csv")
    if machine_id and M.get(machine_id) is not None:
        m = M.get(machine_id)
        rpm, bearing = rpm or m["rpm"], bearing or m["bearing"]
    s = CrewSession(tools())
    s.start(text, signal=signal, rpm=rpm or 1797.0, bearing=bearing or "6205", machine=machine,
            machine_id=machine_id or None)
    s.state["nameplate"] = plate
    sid = uuid.uuid4().hex
    SESSIONS[sid] = s
    return public_state(sid, s)


@app.post("/api/sessions/{sid}/reply")
async def reply(request: Request, sid: str, text: str = Form("", max_length=4000), audio: UploadFile | None = File(None),
                photo: UploadFile | None = File(None)):
    s = SESSIONS.get(sid) or (_ for _ in ()).throw(HTTPException(404, "no such session"))
    if not s.state.get("pending"):
        raise HTTPException(409, "this session is not waiting for anything")
    _rate_limit(request)
    if audio is not None:
        text = (text + " " + await _voice_to_text(audio)).strip()
    img, mime = await _photo(photo) if photo is not None else (None, "image/jpeg")
    s.reply(text, photo=img, photo_mime=mime)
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
    machine: str = Field(max_length=200)
    fault: str = Field(max_length=200)
    cause: str = Field(max_length=500)
    steps: list[str] = Field(max_length=50)
    parts: list[str] = Field([], max_length=50)
    priority: str = Field("high", max_length=20)
    sources: list[str] = Field([], max_length=50)


@app.get("/api/work-orders")
def list_orders():
    return work_orders.list_all()


@app.post("/api/work-orders")
def create_order(o: WorkOrderIn):
    return work_orders.create(**o.model_dump())


@app.post("/api/work-orders/{oid}/status")
def order_status(oid: int, status: str = Form(...)):
    try:
        return work_orders.set_status(oid, status)
    except KeyError:
        raise HTTPException(404, "no such work order") from None
    except ValueError:
        raise HTTPException(400, "status is draft, approved, done or cancelled") from None


@app.get("/api/demo-files")
def demo_files():
    """CWRU recordings available for the demo (id, truth label)."""
    from trirag.vibration.loader import read_manifest
    return [{"file_id": r["file_id"], "label": r["label"], "size_in": r["fault_size_in"],
             "load_hp": r["load_hp"]} for r in read_manifest(ROOT / "data" / "raw" / "cwru")]


@app.post("/api/sessions/demo")
async def start_demo(request: Request, text: str = Form(..., max_length=4000), file_id: str = Form(""),
                     machine_id: str = Form("")):
    """Start a session with a CWRU recording from disk (handy for the UI demo)."""
    _rate_limit(request)
    signal, rpm = None, 1797.0
    if file_id:
        from trirag.vibration.loader import load_recording, read_manifest
        cwru = ROOT / "data" / "raw" / "cwru"
        row = next((r for r in read_manifest(cwru) if r["file_id"] == file_id), None)
        if row is None:
            raise HTTPException(404, "unknown CWRU file id")
        rec = load_recording(cwru, row)
        signal, rpm = rec.signal, rec.rpm
    s = CrewSession(tools())
    s.start(text, signal=signal, rpm=rpm, machine_id=machine_id or None)
    sid = uuid.uuid4().hex
    SESSIONS[sid] = s
    return public_state(sid, s)


# ----------------------------------------------------------------------------- machines + memory

class MachineIn(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,60}$")
    name: str = Field(max_length=200)
    bearing: str = Field("6205", max_length=60)
    rpm: float = Field(1797.0, gt=0, le=100_000)
    kind: str = Field("induction_motor", max_length=60)


@app.get("/api/machines")
def machines():
    from trirag.watchdog import trend as T
    from trirag.watchdog.watchdog import readings
    out = []
    for m in M.all_machines():
        rs = readings(m["id"])
        out.append({**m, "summary": M.summary(m["id"]), "trend": T.fit(rs).__dict__ if rs else None,
                    "readings": len(rs)})
    return out


@app.post("/api/machines")
def add_machine(m: MachineIn):
    return M.register(m.id, m.name, m.bearing, m.rpm, m.kind)


@app.get("/api/machines/{mid}")
def machine(mid: str):
    if M.get(mid) is None:
        raise HTTPException(404, "unknown machine")
    return {"machine": M.get(mid), "summary": M.summary(mid), "history": M.history(mid)}


@app.post("/api/machines/{mid}/readings")
async def add_reading(mid: str, vibration: UploadFile = File(...)):
    from trirag.vibration.bearings import lookup_bearing
    from trirag.watchdog.watchdog import take_reading
    m = M.get(mid) or (_ for _ in ()).throw(HTTPException(404, "unknown machine"))
    signal = await _recording(vibration, "signal.csv")
    return take_reading(mid, signal, 12000, m["rpm"], lookup_bearing(m["bearing"]) or lookup_bearing("6205"))


@app.post("/api/machines/{mid}/greasing")
def add_greasing(mid: str, grease: str = Form("")):
    if M.get(mid) is None:
        raise HTTPException(404, "unknown machine")
    return {"event_id": M.log(mid, "greasing", {"grease": grease})}


# ----------------------------------------------------------------------------- closed loop

@app.get("/api/cases")
def cases():
    from trirag.agent.learning import open_cases
    return open_cases()


@app.post("/api/cases/{case_id}/repair")
async def repair(case_id: int, cause_id: str = Form(...), bearing_replaced: bool = Form(True),
                 vibration: UploadFile | None = File(None)):
    """The technician did the fix. With an after-repair recording, TriRAG checks the defect is gone
    right away; either way the watchdog confirms (or reopens) after the quiet period."""
    from trirag.agent import learning as L
    check = None
    if vibration is not None:
        from trirag.vibration.bearings import lookup_bearing
        case = next((c for c in L.open_cases() if c["case_id"] == case_id), None)
        if case is None:
            raise HTTPException(404, "no open case with that id")
        m = M.get(case["machine_id"]) or {"rpm": 1797.0, "bearing": "6205"}
        sig = await _recording(vibration, "after.csv")
        check = L.after_repair_check(case["fault"], sig, 12000, m["rpm"],
                                     lookup_bearing(m["bearing"]) or lookup_bearing("6205"))
    try:
        return {"check": check, **L.record_repair(case_id, cause_id, bearing_replaced, check)}
    except KeyError:
        raise HTTPException(404, "no such case") from None


# ----------------------------------------------------------------------------- watchdog

@app.post("/api/watchdog/run")
def watchdog_run():
    from trirag.watchdog.watchdog import run
    return run()


# ----------------------------------------------------------------------------- knowledge

@app.get("/api/knowledge/gaps")
def gaps():
    from trirag.knowledge.gaps import read_gaps
    return read_gaps(status=None)


@app.get("/api/knowledge/proposals")
def proposals():
    from trirag.knowledge.extend import load
    return load()


@app.post("/api/knowledge/propose")
def propose():
    _not_in_demo("Searching the web for manuals")
    from trirag.knowledge.extend import propose as run_propose
    return run_propose()


@app.post("/api/knowledge/proposals/{pid}/{decision}")
def decide_proposal(pid: int, decision: str):
    from trirag.knowledge import extend as E
    _not_in_demo("Approving and adding manuals")
    if not any(r["id"] == pid for r in E.load()):
        raise HTTPException(404, "no such proposal")
    if decision == "ingest":
        try:
            return E.ingest(pid)
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
    if decision not in ("approve", "reject"):
        raise HTTPException(400, "approve, reject or ingest")
    return E.decide(pid, decision == "approve", who="web-ui user")


@app.get("/")
def ui():
    return FileResponse(UI)


_ = np  # numpy imported for type clarity of signals
