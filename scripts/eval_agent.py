"""Does asking the most informative question find the root cause faster?

    uv run python scripts/eval_agent.py

Simulation (no LLM, no databases): for every fault type and every true root cause, a simulated
technician answers each check question. With probability `accuracy` the answer is truthful
(positive if the question targets the true cause, negative otherwise), else it is flipped.
We compare three ways of choosing questions:
  * info_gain  - TriRAG: the question with the highest expected information gain
  * fixed      - always the same order (causes by prior, most common first)
  * random     - a random unasked question
Up to 3 questions; stop early once one cause reaches 60%.
Metrics: top-1 / top-3 root-cause accuracy and the average number of questions asked.
Writes evals/results/agent_reasoning.{json,md}.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent import reasoning as R  # noqa: E402
from trirag.graph.query import explain_failure_offline  # noqa: E402

TRIALS = 600
MAX_Q = 3
LABELS = ["inner_race", "outer_race", "ball"]


def run(policy: str, label: str, true_cause: str, accuracy: float, rng: random.Random):
    """accuracy scales how well the real technician matches the stated reliability:
    1.0 = exactly as stated, lower = answers degrade toward coin flips."""
    rows = explain_failure_offline(label)
    belief = R.normalise({r["cause_id"]: r["prior"] for r in rows})
    checks = {r["check_id"]: r["cause_id"] for r in rows}
    likes = {r["check_id"]: (r["tp"], r["fp"]) for r in rows}
    order = [r["check_id"] for r in rows]                       # prior-descending
    asked: set[str] = set()
    while len(asked) < MAX_Q and not R.confident(belief, 0.6):
        if policy == "info_gain":
            k = R.best_check(belief, checks, asked, likes)
        elif policy == "fixed":
            k = R.fixed_order_check(belief, checks, asked, order)
        else:
            left = [x for x in checks if x not in asked]
            k = rng.choice(left) if left else None
        if k is None:
            break
        asked.add(k)
        tp, fp = likes[k]
        tp, fp = 0.5 + (tp - 0.5) * accuracy, 0.5 + (fp - 0.5) * accuracy
        p_yes = tp if checks[k] == true_cause else fp
        answer = rng.random() < p_yes
        belief = R.update(belief, checks[k], answer, likes[k])
    ranked = sorted(belief, key=belief.get, reverse=True)
    return ranked[0] == true_cause, true_cause in ranked[:3], len(asked)


def main() -> int:
    results = {}
    for accuracy in (1.0, 0.8, 0.6):
        for policy in ("info_gain", "fixed", "random"):
            rng = random.Random(42)
            t1 = t3 = qs = n = 0
            for label in LABELS:
                rows = explain_failure_offline(label)
                causes = [r["cause_id"] for r in rows]
                weights = [r["prior"] for r in rows]
                for _ in range(TRIALS):
                    true = rng.choices(causes, weights=weights)[0]   # realistic cause frequencies
                    a, b, q = run(policy, label, true, accuracy, rng)
                    t1 += a
                    t3 += b
                    qs += q
                    n += 1
            results[f"{policy}@{accuracy}"] = {"top1": round(t1 / n, 3), "top3": round(t3 / n, 3),
                                               "avg_questions": round(qs / n, 2), "trials": n}
    # what you get with no questions at all: always guess the most common cause
    rng = random.Random(42)
    hits = n = 0
    for label in LABELS:
        rows = explain_failure_offline(label)
        for _ in range(TRIALS):
            true = rng.choices([r["cause_id"] for r in rows], weights=[r["prior"] for r in rows])[0]
            hits += true == rows[0]["cause_id"]
            n += 1
    results["no_questions"] = {"top1": round(hits / n, 3)}

    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_reasoning.json").write_text(json.dumps(results, indent=2))
    lines = ["# Agent reasoning — choosing the follow-up question", "",
             f"{TRIALS} simulated conversations per fault type (x3), true causes drawn with realistic "
             "frequencies; up to 3 questions, stop early at 60% belief. Each question has a stated reliability "
             "(seed.json); `technician quality` 100% = answers exactly that reliable, lower = noisier "
             "than the agent assumes.", "",
             f"Baseline with no questions (always guess the most common cause): top-1 "
             f"{results['no_questions']['top1']:.0%}", "",
             "| technician quality | strategy | top-1 | top-3 | avg questions |", "|---|---|---|---|---|"]
    for key, v in results.items():
        if "@" in key:
            policy, acc = key.split("@")
            lines.append(f"| {float(acc):.0%} | {policy} | {v['top1']:.1%} | {v['top3']:.1%} | {v['avg_questions']} |")
    (out / "agent_reasoning.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
