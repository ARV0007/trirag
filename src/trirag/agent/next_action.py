"""Smart next action: question, measurement or photo, chosen by information per unit of effort.

Plain English
-------------
A senior mechanic doesn't only ask questions. Sometimes "point an IR gun at it" or "send me a
photo of the grease" settles in one minute what three questions can't. But a photo of the
opened bearing costs a lot of effort, and a shaft-voltage probe may not even be on site.

So every way of gathering evidence is an ACTION with:
  * a cost (technician effort; a yes/no question = 1)
  * possible outcomes (hot / normal; clean / dirty / dry / watery grease; ...)
  * likelihood[outcome][cause] = how likely that outcome is if that cause is the real one

For each action not yet done, the agent imagines every outcome, computes how much doubt
(entropy) would remain, and takes the expected value: the information gain (IG) in bits.
It then picks the action with the best IG / cost. It stops when one cause is likely enough,
the effort budget is spent, or nothing left is worth its effort (IG per effort too small).

Yes/no questions are just actions with two outcomes: likelihood(yes|cause) = tp for the
targeted cause and fp for the others (exactly the Day 3 model, so nothing is lost).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from trirag.agent import reasoning as R

ACTIONS_FILE = Path(__file__).with_name("actions.json")
EFFORT_BUDGET = 6.0           # total effort we ask of a technician before answering
MIN_GAIN_PER_EFFORT = 0.04    # bits per effort unit below which asking is not worth it


@dataclass
class Action:
    id: str
    kind: str                                  # question | measure | photo
    cost: float
    likelihood: dict[str, dict[str, float]]   # outcome -> cause -> P(outcome | cause)
    text: dict[str, str] = field(default_factory=dict)        # en / hi / hinglish
    keywords: dict[str, str] = field(default_factory=dict)    # outcome -> regex for replies
    target: str | None = None                  # questions: the cause they test

    def p(self, outcome: str, cause: str) -> float:
        return self.likelihood[outcome].get(cause, self.likelihood[outcome].get("_other", 0.0))


def question_action(check_id: str, cause_id: str, tp: float, fp: float, text: dict | None = None) -> Action:
    return Action(id=check_id, kind="question", cost=1.0, target=cause_id, text=text or {},
                  likelihood={"yes": {cause_id: tp, "_other": fp}, "no": {cause_id: 1 - tp, "_other": 1 - fp}})


def load_actions(path: Path = ACTIONS_FILE) -> list[Action]:
    raw = json.loads(path.read_text())["actions"]
    return [Action(id=a["id"], kind=a["kind"], cost=a["cost"], likelihood=a["likelihood"],
                   text={"en": a["text"], "hi": a.get("text_hi"), "hinglish": a.get("text_hinglish")},
                   keywords={o: v["keywords"] for o, v in a["outcomes"].items()}) for a in raw]


def update(belief: dict[str, float], action: Action, outcome: str) -> dict[str, float]:
    return R.normalise({c: p * action.p(outcome, c) for c, p in belief.items()})


def info_gain(belief: dict[str, float], action: Action) -> float:
    h0, expected = R.entropy(belief), 0.0
    for o in action.likelihood:
        p_o = sum(p * action.p(o, c) for c, p in belief.items())
        if p_o > 0:
            expected += p_o * R.entropy(update(belief, action, o))
    return max(0.0, h0 - expected)


def choose(belief: dict[str, float], actions: list[Action], done: set[str], spent: float,
           budget: float = EFFORT_BUDGET, unavailable: set[str] | None = None,
           per_effort: bool = True) -> tuple[Action, float] | None:
    """Best affordable action by IG/cost (or raw IG with per_effort=False). None = stop asking."""
    unavailable = unavailable or set()
    best, best_score, best_gain = None, 0.0, 0.0
    for a in actions:
        if a.id in done or a.id in unavailable or spent + a.cost > budget:
            continue
        if a.target is not None and a.target not in belief:
            continue
        gain = info_gain(belief, a)
        score = gain / a.cost if per_effort else gain
        if score > best_score:
            best, best_score, best_gain = a, score, gain
    if best is None or best_gain / best.cost < MIN_GAIN_PER_EFFORT:
        return None
    return best, best_gain


DECLINE = r"(no (tool|probe|thermometer|gun|camera)|nahi hai|नहीं है|not available|can'?t|cannot|abhi nahi|skip)"


def read_outcome(action: Action, reply: str) -> str | None:
    """Which outcome does the technician's reply describe? None = unclear or declined.
    Questions are handled by reasoning.interpret_reply (it also catches volunteered facts)."""
    t = reply.lower()
    hits = [o for o, rx in action.keywords.items() if re.search(rx, t)]
    return hits[0] if len(hits) == 1 else None


def declined(reply: str) -> bool:
    return bool(re.search(DECLINE, reply.lower()))
