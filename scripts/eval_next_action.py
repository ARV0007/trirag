"""Does choosing between questions, measurements and photos find the cause with less effort?

    uv run python scripts/eval_next_action.py

Simulation (offline, seeded). For every fault type, the true root cause is drawn with the textbook
frequencies. The world answers every action by sampling an outcome from its likelihood table,
degraded toward a coin flip by `quality` (so measurements are NOT assumed perfect: the same noise
applies to questions, measurements and photos). Every policy sees the same cases and the same
random numbers.

Policies
  questions_3      Day 3 TriRAG: up to 3 yes/no questions (information gain)
  questions_all    every useful yes/no question, effort budget 6
  smart_gain       all actions, highest raw information gain, budget 6
  smart_per_effort all actions, highest information gain PER UNIT OF EFFORT, budget 6  <- TriRAG v2
Metrics: top-1 / top-3 root-cause accuracy and average effort spent.
Writes evals/results/next_action.{json,md}.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent import next_action as N  # noqa: E402
from trirag.agent import reasoning as R  # noqa: E402
from trirag.graph.query import explain_failure_offline  # noqa: E402

TRIALS = 600
LABELS = ["inner_race", "outer_race", "ball"]
STOP_AT = 0.6


def degraded(action: N.Action, outcome: str, cause: str, quality: float) -> float:
    return quality * action.p(outcome, cause) + (1 - quality) / len(action.likelihood)


def sample(action: N.Action, cause: str, quality: float, rng: random.Random) -> str:
    outs = list(action.likelihood)
    return rng.choices(outs, weights=[degraded(action, o, cause, quality) for o in outs])[0]


def run(policy: str, rows, true: str, quality: float, rng: random.Random):
    belief = R.normalise({r["cause_id"]: r["prior"] for r in rows})
    questions = [N.question_action(r["check_id"], r["cause_id"], r["tp"], r["fp"]) for r in rows]
    actions = questions if policy.startswith("questions") else questions + N.load_actions()
    budget = 3.0 if policy == "questions_3" else N.EFFORT_BUDGET
    done: set[str] = set()
    spent = 0.0
    while not R.confident(belief, STOP_AT):
        pick = N.choose(belief, actions, done, spent, budget, per_effort=(policy != "smart_gain"))
        if pick is None:
            break
        a, _ = pick
        done.add(a.id)
        spent += a.cost
        belief = N.update(belief, a, sample(a, true, quality, rng))
    ranked = sorted(belief, key=belief.get, reverse=True)
    return ranked[0] == true, true in ranked[:3], spent


def main() -> int:
    policies = ["questions_3", "questions_all", "smart_gain", "smart_per_effort"]
    results: dict = {}
    for quality in (1.0, 0.8):
        for policy in policies:
            t1 = t3 = effort = n = 0
            for label in LABELS:
                rows = explain_failure_offline(label)
                causes, weights = [r["cause_id"] for r in rows], [r["prior"] for r in rows]
                for i in range(TRIALS):
                    world = random.Random(f"{label}-{i}")
                    true = world.choices(causes, weights=weights)[0]
                    a, b, e = run(policy, rows, true, quality, random.Random(i * 31 + 7))
                    t1, t3, effort, n = t1 + a, t3 + b, effort + e, n + 1
            results[f"{policy}@{quality}"] = {"top1": round(t1 / n, 3), "top3": round(t3 / n, 3),
                                              "avg_effort": round(effort / n, 2)}
    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "next_action.json").write_text(json.dumps(results, indent=1))
    lines = ["# Smart next action: questions vs measurements vs photos", "",
             f"{TRIALS} simulated cases per fault type (x3). Effort: yes/no question = 1, IR temperature 1.5, "
             "axial recording 2, grease photo 2, shaft voltage 3, raceway photo 4. Budget 6 (3 for questions_3). "
             "`quality` degrades every action's answers toward a coin flip.", "",
             "| quality | policy | top-1 | top-3 | avg effort |", "|---|---|---|---|---|"]
    for k, r in results.items():
        p, q = k.split("@")
        lines.append(f"| {float(q):.0%} | {p} | {r['top1']:.1%} | {r['top3']:.1%} | {r['avg_effort']} |")
    (out / "next_action.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
