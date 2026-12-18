"""Export real data for the static showcase site (docs/index.html) -> docs/site/data.js

    uv run python scripts/build_site_data.py

Everything on the site comes from TriRAG's own code and results, nothing is typed by hand:
  * vibration: envelope spectra + physics verdicts of 4 CWRU recordings
  * next action: causes, priors and evidence actions (with likelihood tables) per fault
  * watchdog: a simulated failing bearing and a healthy one, scored and trended day by day
  * conversations: the real-model demo transcripts in evals/results/demo_conversations.md
  * results: the numbers in evals/results/*.json
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent import next_action as N  # noqa: E402
from trirag.graph.query import explain_failure_offline  # noqa: E402
from trirag.memory import machines as M  # noqa: E402
from trirag.vibration.bearings import lookup_bearing  # noqa: E402
from trirag.vibration.diagnose import diagnose  # noqa: E402
from trirag.vibration.envelope import envelope_spectrum  # noqa: E402
from trirag.vibration.loader import load_recording, read_manifest  # noqa: E402
from trirag.watchdog import simulate as S  # noqa: E402
from trirag.watchdog import trend as T  # noqa: E402
from trirag.watchdog import watchdog as W  # noqa: E402

OUT = ROOT / "docs" / "site" / "data.js"
CWRU = ROOT / "data" / "raw" / "cwru"
FILES = {"97": "Healthy motor (0 HP)", "106": "Inner-race fault (0.007 in, 1 HP)",
         "131": "Outer-race fault (0.007 in, 1 HP)", "119": "Ball fault (0.007 in, 1 HP)"}


def vibration() -> list[dict]:
    bearing = lookup_bearing("6205")
    rows = {r["file_id"]: r for r in read_manifest(CWRU)}
    out = []
    for fid, title in FILES.items():
        rec = load_recording(CWRU, rows[fid])
        x = rec.signal[:rec.fs]
        spec = envelope_spectrum(x, rec.fs, max_freq=400)
        d = diagnose(x, rec.fs, rec.rpm, bearing)
        wave = x[: rec.fs // 10]
        out.append({"id": fid, "title": title, "truth": rows[fid]["label"], "rpm": round(rec.rpm),
                    "label": d.label, "scores": {k: round(v, 2) for k, v in d.scores.items()},
                    "lines": {k: round(v, 1) for k, v in d.defect_frequencies.items()},
                    "freqs": [round(float(f), 1) for f in spec.freqs[::2]],
                    "amps": [round(float(a), 5) for a in spec.amps[::2]],
                    "wave": [round(float(v), 3) for v in wave[::4]]})
    return out


def next_action() -> dict:
    acts = N.load_actions()
    out = {}
    for label in ("outer_race", "inner_race", "ball"):
        rows = explain_failure_offline(label)
        causes = [{"id": r["cause_id"], "name": r["cause"], "name_hi": r["cause_hi"], "prior": r["prior"]} for r in rows]
        actions = [{"id": r["check_id"], "kind": "question", "cost": 1.0, "text": r["question"],
                    "text_hinglish": r.get("question_hinglish") or r["question_hi"],
                    "likelihood": N.question_action(r["check_id"], r["cause_id"], r["tp"], r["fp"]).likelihood}
                   for r in rows]
        actions += [{"id": a.id, "kind": a.kind, "cost": a.cost, "text": a.text["en"],
                     "text_hinglish": a.text.get("hinglish") or a.text["en"], "likelihood": a.likelihood}
                    for a in acts]
        out[label] = {"causes": causes, "actions": actions}
    return {"faults": out, "budget": N.EFFORT_BUDGET, "min_gain": N.MIN_GAIN_PER_EFFORT}


def watchdog() -> list[dict]:
    bearing = lookup_bearing("6205")
    rpm, fs, every = 1797.0, 12000, 2
    freqs = bearing.defect_frequencies(rpm)
    tmp = Path(tempfile.mkdtemp())
    db, wo = tmp / "m.sqlite", tmp / "wo.sqlite"
    machines = [{"id": "pump-7", "title": "Pump motor 7: outer race starts to spall on day 30", "onset": 30.0,
                 "growth": 0.055, "fault": "outer_race"},
                {"id": "fan-2", "title": "Fan motor 2: healthy all season", "onset": 1e9, "growth": 0.05,
                 "fault": "inner_race"}]
    out = []
    for i, m in enumerate(machines):
        M.register(m["id"], m["id"], "6205", rpm, db=db)
        fail = S.failure_day(m["onset"], m["growth"]) if m["onset"] < 1e8 else None
        end = int(fail) + 1 if fail else 100
        days = []
        for day, x, _amp in S.degradation_series(end, m["onset"], m["growth"], m["fault"], freqs, fs, seed=11 + i):
            if day % every:
                continue
            r = W.take_reading(m["id"], x, fs, rpm, bearing, t=day * W.DAY, db=db)
            rep = W.check_machine(m["id"], now=day * W.DAY, db=db, wo_db=wo)
            tr = rep["trend"]
            days.append({"day": day, "score": round(max(r["scores"].values()), 3), "status": tr["status"],
                         "fit": tr["current"], "rul": tr["rul_days"], "lo": tr["rul_low"], "hi": tr["rul_high"],
                         "order": bool(rep["work_order"])})
        out.append({"id": m["id"], "title": m["title"], "fail_day": round(fail, 1) if fail else None,
                    "alarm": T.ALARM, "detect": T.DETECT, "lead": W.LEAD_DAYS, "days": days})
    return out


def conversations() -> list[dict]:
    text = (ROOT / "evals" / "results" / "demo_conversations.md").read_text()
    convs = []
    for block in re.split(r"\n## ", "\n" + text)[1:]:
        title, body = block.split("\n", 1)
        trace = re.search(r"```\n(.*?)```", body, re.S)
        turns = [{"who": "tech" if m.group(1) == "Technician" else "trirag", "kind": m.group(2) or "",
                  "text": m.group(3).strip()}
                 for m in re.finditer(r"\*\*(Technician|TriRAG)(?::\*\*|\*\*(?: \((\w+)\))?:) (.+)", body)]
        convs.append({"title": title.strip(), "turns": turns,
                      "trace": trace.group(1).strip().splitlines() if trace else []})
    return convs


def main() -> int:
    data = {"vibration": vibration(), "next_action": next_action(), "watchdog": watchdog(),
            "conversations": conversations()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.TRIRAG = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"SITE_DATA_OK {OUT.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
