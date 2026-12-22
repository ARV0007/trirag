"""Day 4 end-to-end check with the REAL models, through the real HTTP API.

    uv run python scripts/smoke_day4.py

1. nameplate photo -> Gemini vision -> speed + bearing numbers
2. Hindi voice note (made by macOS's Hindi voice) -> mlx-whisper -> text
3. API session: voice + nameplate + CWRU vibration file upload -> diagnosis -> follow-ups -> answer
4. live stream of an outer-race recording -> alert second
5. work order draft created from the answer
6. MCP server lists its tools
Writes evals/results/day4_smoke.md
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from trirag.api.app import app  # noqa: E402

DEMO = ROOT / "docs" / "demo"
HINDI = "मोटर से घर्र घर्र की आवाज़ आ रही है और बेयरिंग गरम हो रहा है"
out: list[str] = ["# Day 4 smoke test (real models, real API)", ""]


def log(title: str, body) -> None:
    text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False, indent=1)
    out.extend([f"## {title}", "", "```", text[:3000], "```", ""])
    print(f"\n== {title}\n{text[:1500]}")


def make_voice() -> Path:
    wav = DEMO / "voice_hi.wav"
    if not wav.exists():
        aiff = DEMO / "voice_hi.aiff"
        subprocess.run(["say", "-v", "Lekha", "-o", str(aiff), HINDI], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], check=True)
        aiff.unlink()
    return wav


def main() -> int:
    from trirag.intake.nameplate import read_nameplate
    from trirag.intake.voice import transcribe

    plate = read_nameplate((DEMO / "nameplate_demo.jpg").read_bytes())
    log("1. Nameplate read by Gemini vision", plate)

    wav = make_voice()
    tr = transcribe(str(wav))
    log("2. Hindi voice note transcribed on-device", {"spoken": HINDI, "heard": tr})

    c = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    files = {"vibration": ("106.mat", (ROOT / "data/raw/cwru/106.mat").read_bytes()),
             "nameplate": ("nameplate.jpg", (DEMO / "nameplate_demo.jpg").read_bytes(), "image/jpeg"),
             "audio": ("voice_hi.wav", wav.read_bytes(), "audio/wav")}
    r = c.post("/api/sessions", files=files).json()
    convo = [f"TriRAG: {r['answer']['answer']}"]
    replies = ["नहीं, VFD नहीं है", "छह महीने से ग्रीसिंग नहीं हुई", "पता नहीं"]
    for t in replies:
        if r["status"] != "asking":
            break
        r = c.post(f"/api/sessions/{r['session_id']}/reply", data={"text": t}).json()
        convo += [f"Technician: {t}", f"TriRAG: {r['answer']['answer']}"]
    log("3. API conversation (voice + nameplate + vibration upload)", "\n\n".join(convo))
    log("3b. Verdict and belief", {"verdict": {k: v for k, v in r["verdict"].items() if k != "spectrum"},
                                   "belief": r["belief"], "trace": r["trace"]})

    events = []
    with c.stream("GET", "/api/stream/131?realtime=false") as s:
        for line in s.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:]))
    alert = next((e for e in events if e.get("alert")), None)
    log("4. Live stream (outer race, file 131)", {"seconds": len(events) - 1, "alert": alert})

    draft = r["answer"].get("work_order_draft")
    if draft:
        wo = c.post("/api/work-orders", json=draft).json()
        log("5. Work order", wo)

    from trirag.mcp_server.server import mcp
    tools = [t.name for t in asyncio.run(mcp.list_tools())]
    log("6. MCP tools", tools)

    (ROOT / "evals" / "results" / "day4_smoke.md").write_text("\n".join(out))
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
