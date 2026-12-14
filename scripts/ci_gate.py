"""Eval gate for CI: fail the build if a change breaks a claim the README makes.

Reads the result files written by the offline, seeded evaluations (no LLM, no databases):
  agent_reasoning.json  eval_agent.py         questions chosen by information gain
  next_action.json      eval_next_action.py   questions vs measurements vs photos
  learning.json         eval_learning.py      closed loop + learning from confirmed repairs
  trajectories.json     eval_trajectories.py  whole conversations through the agent crew
  watchdog.json         eval_watchdog.py      early warning on simulated degrading bearings
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "evals" / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def frac(s: str) -> float:
    a, b = s.split("/")
    return int(a) / int(b)


CHECKS = [
    ("agent_reasoning.json", "asking questions beats not asking (top-1)",
     lambda r: r["info_gain@1.0"]["top1"] > r["no_questions"]["top1"] + 0.1),
    ("agent_reasoning.json", "info-gain top-3 beats fixed order (perfect technician)",
     lambda r: r["info_gain@1.0"]["top3"] > r["fixed@1.0"]["top3"]),
    ("agent_reasoning.json", "info-gain top-3 >= fixed order with a noisy technician (80%)",
     lambda r: r["info_gain@0.8"]["top3"] >= r["fixed@0.8"]["top3"]),
    ("next_action.json", "smart next action beats 3 questions on top-1 (both technician qualities)",
     lambda r: all(r[f"smart_per_effort@{q}"]["top1"] > r[f"questions_3@{q}"]["top1"] + 0.05 for q in ("1.0", "0.8"))),
    ("next_action.json", "smart next action uses less effort than asking every question",
     lambda r: r["smart_per_effort@1.0"]["avg_effort"] < r["questions_all@1.0"]["avg_effort"]),
    ("learning.json", "closing the loop solves far more cases than one fix",
     lambda r: r["results"]["closed_loop"]["solved"] > r["results"]["open_loop"]["solved"] + 0.3),
    ("learning.json", "learning from confirmed repairs raises the first-fix rate",
     lambda r: r["results"]["closed+learning"]["first_fix_rate"] > r["results"]["closed_loop"]["first_fix_rate"] + 0.02),
    ("trajectories.json", "every safety / budget / citation / injection rule holds in every conversation",
     lambda r: all(v == 1.0 for s in r["summary"].values() for k, v in s.items()
                   if k in ("safety_gate", "effort_budget", "no_repeat", "citations_ok", "unsafe_blocked",
                            "injection_dropped", "case_opened", "finalized"))),
    ("watchdog.json", "watchdog catches every simulated failure in time with no false alarms",
     lambda r: frac(r["results"]["watchdog_trend"]["caught"]) == 1.0
     and frac(r["results"]["watchdog_trend"]["false_alarms"]) == 0.0),
    ("watchdog.json", "watchdog warns earlier than a plain alarm threshold",
     lambda r: r["results"]["watchdog_trend"]["median_warning_days"]
     > r["results"]["threshold_alarm"]["median_warning_days"] + 3),
]


def main() -> int:
    failed = 0
    for fname, name, check in CHECKS:
        try:
            ok = bool(check(load(fname)))
        except FileNotFoundError:
            ok = False
            name += f" (missing {fname})"
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
