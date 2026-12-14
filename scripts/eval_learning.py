"""Does closing the loop, and learning from confirmed repairs, fix machines faster?

    uv run python scripts/eval_learning.py

A simulated plant (offline, seeded, no LLM): its real root causes do NOT follow the textbook.
It is a dusty plant, so contamination is far more common than the SKF priors assume. Cases arrive
one after another. For each case TriRAG asks up to 3 questions (information gain, technician
answers 80% as reliable as stated), proposes the top cause, and the technician fixes it.

  * if the proposed cause is wrong, the fault comes back -> the case reopens with the next cause
  * a correct fix can still be botched (10%) -> it also comes back
  * a fix that holds is a CONFIRMED outcome

Compared:
  open_loop       one fix per case, never re-checked (what most tools do)
  closed_loop     reopen until fixed (max 6 attempts), textbook priors forever
  closed+learning reopen until fixed, and confirmed outcomes update the priors

Metrics: first-fix rate (in blocks of cases, to see learning over time), cases solved,
average repair attempts per case. Writes evals/results/learning.{json,md}.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent import learning as L  # noqa: E402
from trirag.agent import reasoning as R  # noqa: E402
from trirag.graph.query import explain_failure_offline  # noqa: E402

CASES = 300
BLOCK = 50
MAX_ATTEMPTS = 6
BOTCHED = 0.10
QUALITY = 0.8
LABELS = ["inner_race", "outer_race", "ball"]
# The plant's real cause mix (unknown to TriRAG): dusty site, poor seals.
PLANT = {"c_contamination": 0.45, "c_lubrication": 0.25, "c_misalignment": 0.10,
         "c_overload": 0.10, "c_current": 0.05, "c_false_brinelling": 0.05}


def ask_questions(belief, rows, true_cause, rng):
    checks = {r["check_id"]: r["cause_id"] for r in rows}
    likes = {r["check_id"]: (r["tp"], r["fp"]) for r in rows}
    asked: set[str] = set()
    while len(asked) < 3 and not R.confident(belief, 0.6):
        k = R.best_check(belief, checks, asked, likes)
        if k is None:
            break
        asked.add(k)
        tp, fp = likes[k]
        tp, fp = 0.5 + (tp - 0.5) * QUALITY, 0.5 + (fp - 0.5) * QUALITY
        yes = rng.random() < (tp if checks[k] == true_cause else fp)
        belief = R.update(belief, checks[k], yes, likes[k])
    return belief


def simulate(policy: str, seed: int = 7) -> dict:
    """Common random numbers: case i gets the same fault, true cause, technician answers and
    botch luck under every policy, so differences come from the policy, not the dice."""
    world = random.Random(seed)
    confirmed: list[dict] = []
    first_fix, solved, attempts_all = [], [], []
    for i in range(CASES):
        label = world.choice(LABELS)
        rng = random.Random(seed * 100003 + i)
        rows = explain_failure_offline(label)
        causes = [r["cause_id"] for r in rows]
        true = world.choices(list(PLANT), weights=list(PLANT.values()))[0]
        if true not in causes:
            true = causes[0]
        base = {r["cause_id"]: r["prior"] for r in rows}
        prior = L.learned_priors(base, confirmed) if policy == "closed+learning" else R.normalise(base)
        belief = ask_questions(prior, rows, true, rng)
        botch = random.Random(seed * 7919 + i)
        tried, fixed, attempts = [], False, 0
        limit = 1 if policy == "open_loop" else MAX_ATTEMPTS
        while attempts < limit:
            cause = L.next_cause(belief, tried)
            if cause is None:
                break
            attempts += 1
            tried.append(cause)
            if cause == true and botch.random() > BOTCHED:
                fixed = True
                break
            belief = L.reopen(belief, cause)          # fault came back: rule this cause down
        first_fix.append(fixed and attempts == 1)
        solved.append(fixed)
        attempts_all.append(attempts)
        if fixed:
            confirmed.append({"machine_id": "plant", "fault": label, "cause": true})
    blocks = [round(sum(first_fix[i:i + BLOCK]) / BLOCK, 3) for i in range(0, CASES, BLOCK)]
    return {"first_fix_rate": round(sum(first_fix) / CASES, 3), "first_fix_by_block": blocks,
            "solved": round(sum(solved) / CASES, 3),
            "avg_attempts": round(sum(attempts_all) / CASES, 2)}


SEEDS = range(1, 21)


def averaged(policy: str) -> dict:
    runs = [simulate(policy, s) for s in SEEDS]
    mean = lambda k: round(sum(r[k] for r in runs) / len(runs), 3)  # noqa: E731
    blocks = [round(sum(r["first_fix_by_block"][b] for r in runs) / len(runs), 3)
              for b in range(len(runs[0]["first_fix_by_block"]))]
    return {"first_fix_rate": mean("first_fix_rate"), "solved": mean("solved"),
            "avg_attempts": round(mean("avg_attempts"), 2), "first_fix_by_block": blocks}


def main() -> int:
    results = {p: averaged(p) for p in ("open_loop", "closed_loop", "closed+learning")}
    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "learning.json").write_text(json.dumps({"plant": PLANT, "cases": CASES, "results": results}, indent=1))
    blocks = " | ".join(f"cases {i + 1}-{i + BLOCK}" for i in range(0, CASES, BLOCK))
    lines = ["# Closed loop + learning from confirmed repairs", "",
             f"{CASES} simulated cases in a dusty plant whose real causes differ from the textbook priors "
             f"(contamination {PLANT['c_contamination']:.0%}). Technician answers {QUALITY:.0%} as reliable as "
             f"stated; {BOTCHED:.0%} of correct fixes are botched and come back. Averaged over "
             f"{len(SEEDS)} seeds; every policy sees the same cases and answers.", "",
             "| policy | first-fix rate | cases solved | avg repair attempts |", "|---|---|---|---|"]
    lines += [f"| {p} | {r['first_fix_rate']:.1%} | {r['solved']:.1%} | {r['avg_attempts']} |"
              for p, r in results.items()]
    lines += ["", "First-fix rate as cases accumulate (learning needs outcomes to learn from):", "",
              f"| policy | {blocks} |", "|---|" + "---|" * (CASES // BLOCK)]
    lines += [f"| {p} | " + " | ".join(f"{b:.0%}" for b in r["first_fix_by_block"]) + " |"
              for p, r in results.items()]
    (out / "learning.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
