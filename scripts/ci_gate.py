"""Eval gate for CI: fail the build if a change makes the agent's questioning worse.

Reads evals/results/agent_reasoning.json (written by scripts/eval_agent.py, which is
deterministic: seeded, offline, no LLM) and checks the numbers we publish in the README.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "evals" / "results" / "agent_reasoning.json"

CHECKS = [
    ("asking questions beats not asking (top-1)", lambda r: r["info_gain@1.0"]["top1"] > r["no_questions"]["top1"] + 0.1),
    ("info-gain top-3 beats fixed order (perfect technician)", lambda r: r["info_gain@1.0"]["top3"] > r["fixed@1.0"]["top3"]),
    ("info-gain top-3 >= 0.80 (perfect technician)", lambda r: r["info_gain@1.0"]["top3"] >= 0.80),
    ("info-gain top-3 >= fixed order with a noisy technician (80%)", lambda r: r["info_gain@0.8"]["top3"] >= r["fixed@0.8"]["top3"]),
]


def main() -> int:
    r = json.loads(RESULTS.read_text())
    failed = 0
    for name, check in CHECKS:
        ok = check(r)
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
