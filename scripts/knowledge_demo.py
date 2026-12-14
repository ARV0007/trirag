"""Create real knowledge gaps, then let the knowledge agent look for manuals.

    uv run python scripts/knowledge_demo.py [--propose-only]

Asks the crew questions that the 5 manuals do not cover (belts, gearboxes). The writer reports
`covered: false`, each question is logged as a gap, then the knowledge agent searches for public
PDF manuals and lists vetted PROPOSALS. Nothing is added until a person approves one.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent.crew import CrewSession  # noqa: E402
from trirag.knowledge import extend as E  # noqa: E402
from trirag.knowledge.gaps import read_gaps  # noqa: E402

QUESTIONS = [
    "V-belt ka tension kitna rakhna chahiye aur kaise check karein, 5 HP motor ki drive pe?",
    "How often should I change the oil in a worm gearbox, and which oil grade?",
]


def main() -> int:
    propose_only = "--propose-only" in sys.argv  # gaps already logged: skip the questions, save quota
    for q in ([] if propose_only else QUESTIONS):
        s = CrewSession()
        out = s.start(q)
        print(f"Q: {q}\n   covered={s.state.get('draft', {}).get('covered')}  answer: {out['answer'][:160]}\n")
    gaps = read_gaps()
    print(f"{len(gaps)} open knowledge gap(s)")
    new = E.propose(gaps)
    for r in new:
        print(f"#{r['id']} {r['title']} ({r['domain']}, {r['size_mb']} MB) for: {r['for_questions'][0]!r}")
    print(f"KNOWLEDGE_DEMO_OK {len(new)} proposal(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
