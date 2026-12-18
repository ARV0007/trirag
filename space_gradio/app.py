"""TriRAG public demo as a Hugging Face Gradio Space (free ZeroGPU hardware).

On start it clones TriRAG from GitHub, downloads the public manuals and CWRU recordings from their
original sources, trains the vibration model and builds an embedded search index (space/build_space.py).
Everything then runs on the Space's CPU; ZeroGPU requires one @spaces.GPU function, which is a probe
that is never on the answer path, so visitors' GPU quota is not used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import gradio as gr
import spaces

HERE = Path(__file__).resolve().parent
REPO = HERE / "trirag_src"
os.environ.update({"TRIRAG_DEMO": "1", "TRIRAG_GRAPH": "offline", "OLLAMA_DISABLED": "1",
                   "LLM_RETRIES": "2", "LLM_MAX_WAIT": "20",
                   "QDRANT_PATH": str(REPO / "data" / "qdrant_local"), "EMBED_DEVICE": "cpu",
                   "PYTHONPATH": str(REPO / "src")})
if not REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ARV0007/trirag.git", str(REPO)], check=True)
sys.path.insert(0, str(REPO / "src"))

SAMPLES = {"No recording (text only)": None, "Inner-race fault (CWRU 106)": "106",
           "Outer-race fault (CWRU 131)": "131", "Ball fault (CWRU 119)": "119", "Healthy motor (CWRU 97)": "97"}
STATUS = {"ready": False, "msg": "Starting up..."}
SESSIONS: dict[str, object] = {}
TOOLS = None


@spaces.GPU(duration=10)
def gpu_probe() -> bool:
    """ZeroGPU needs one decorated function; TriRAG itself runs on CPU."""
    import torch
    return torch.cuda.is_available()


def _build() -> None:
    global TOOLS
    try:
        if not (REPO / "data" / "qdrant_local").exists():
            STATUS["msg"] = ("First start: downloading the public manuals and bearing recordings and building the "
                             "search index. This takes about 15 minutes; refresh the page later.")
            subprocess.run([sys.executable, "space/build_space.py"], cwd=REPO, check=True)
        STATUS["msg"] = "Loading the models..."
        from trirag.agent.crew import Tools
        TOOLS = Tools()
        TOOLS.searcher.embedder               # load BGE-M3 now, not on the first question
        STATUS.update(ready=True, msg="Ready")
    except Exception as e:  # noqa: BLE001 - shown on the page
        STATUS["msg"] = f"Startup failed: {e}"


threading.Thread(target=_build, daemon=True).start()

KIND = {"question": "Question", "measure": "Measurement", "photo": "Photo", "safety": "Safety check",
        "answer": "Answer"}


def _signal(file_id):
    if not file_id:
        return None, 1797.0
    from trirag.vibration.loader import load_recording, read_manifest
    cwru = REPO / "data" / "raw" / "cwru"
    rec = load_recording(cwru, next(r for r in read_manifest(cwru) if r["file_id"] == file_id))
    return rec.signal[: 10 * rec.fs], rec.rpm


def _details(s) -> str:
    st = s.state
    lines = []
    v = st.get("verdict") or {}
    if v.get("label"):
        lines.append(f"**Vibration verdict:** {v['label'].replace('_', ' ')}"
                     + (f" ({v.get('strength')})" if v.get("strength") else ""))
    causes = st.get("causes") or {}
    belief = sorted(((causes[k]["cause"], p) for k, p in (st.get("belief") or {}).items() if k in causes),
                    key=lambda x: -x[1])
    if belief:
        lines.append("**Likely causes:**\n" + "\n".join(f"- {c}: {p:.0%}" for c, p in belief[:4]))
    if st.get("spent") is not None:
        lines.append(f"**Technician effort used:** {st.get('spent')} / 6")
    srcs = [f"{x['doc_id']} p.{','.join(map(str, x['pages']))}" for x in st.get("sources", [])]
    if srcs:
        lines.append("**Manual pages used:** " + "; ".join(srcs))
    trace = st.get("trace") or []
    if trace:
        lines.append("**Crew trace:**\n```\n" + "\n".join(trace[-40:]) + "\n```")
    return "\n\n".join(lines)


def respond(message, transcript, sid, sample, request: gr.Request):
    message = (message or "").strip()
    if not message:
        return "", transcript, sid, gr.update()
    if not STATUS["ready"]:
        return message, transcript + f"\n\n> {STATUS['msg']}", sid, gr.update()
    from fastapi import HTTPException

    from trirag.agent.crew import CrewSession
    from trirag.api import app as A
    try:
        A._rate_limit(request)
    except HTTPException as e:
        return "", transcript + f"\n\n> {e.detail}", sid, gr.update()
    s = SESSIONS.get(sid) if sid else None
    try:
        if s is not None and s.state.get("pending"):
            out = s.reply(message)
        else:
            s = CrewSession(TOOLS)
            signal, rpm = _signal(SAMPLES.get(sample))
            out = s.start(message, signal=signal, fs=12000, rpm=rpm)
            sid = uuid.uuid4().hex[:12]
            SESSIONS[sid] = s
            if len(SESSIONS) > 200:
                for k in list(SESSIONS)[:100]:
                    SESSIONS.pop(k, None)
    except Exception as e:  # noqa: BLE001
        return "", transcript + f"\n\n**You:** {message}\n\n> Something went wrong: {e}", sid, gr.update()
    kind = KIND.get(out.get("type"), out.get("type") or "Answer")
    transcript += f"\n\n**You:** {message}\n\n**TriRAG ({kind}):** {out.get('answer', '')}"
    if not s.state.get("pending"):
        transcript += "\n\n---\n*Conversation finished. Type a new problem to start again.*"
        sid = None
    return "", transcript, sid, _details(s)


def status_text():
    return f"**Status:** {STATUS['msg']}"


with gr.Blocks(title="TriRAG: maintenance copilot") as demo:
    gr.Markdown("# TriRAG\nA Hindi-first maintenance copilot. Describe a machine problem in Hindi, Hinglish or "
                "English, optionally pick a real bearing recording, and answer the crew's questions. "
                "[Code](https://github.com/ARV0007/trirag) · [Interactive tour](https://arv0007.github.io/demos/trirag/)")
    status = gr.Markdown(status_text)
    sid = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            transcript = gr.Markdown("*Example: `motor se ghar ghar awaaz aa rahi hai aur bearing garam ho raha hai`*")
            msg = gr.Textbox(label="Your message", placeholder="Describe the problem, or answer the crew's question")
            with gr.Row():
                sample = gr.Dropdown(list(SAMPLES), value="Inner-race fault (CWRU 106)",
                                     label="Vibration recording (used when a new conversation starts)")
                send = gr.Button("Send", variant="primary")
        with gr.Column(scale=2):
            details = gr.Markdown("What the crew knows will appear here.")
    gr.Markdown("Free public demo: answers take 20–60 s, each visitor gets 12 questions an hour, and web search "
                "for new manuals is switched off. Repair steps only appear after you confirm lockout.")
    for trig in (send.click, msg.submit):
        trig(respond, [msg, transcript, sid, sample], [msg, transcript, sid, details])
    demo.load(status_text, None, status)
    gr.Timer(10).tick(status_text, None, status)

demo.queue(default_concurrency_limit=2).launch()
