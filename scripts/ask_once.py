"""Ask the crew one question and print coverage + citations.   uv run python scripts/ask_once.py "question" """

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trirag.agent.crew import CrewSession  # noqa: E402


def main() -> int:
    q = " ".join(sys.argv[1:]) or "How often should I change the oil in a worm gearbox, and which oil grade?"
    s = CrewSession()
    out = s.start(q)
    print(f"Q: {q}\ncovered={s.state.get('draft', {}).get('covered')}\n\n{out['answer']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
