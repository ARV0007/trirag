"""How the trirag decides what to ask next.

Plain English: once the vibration brain says "inner-race defect", the graph lists the possible
root causes (lubrication, dirt, misalignment...) with a starting belief for each. Each cause has
one check question. A good senior mechanic asks the question that clears up the most doubt, so:

  * belief      = probability for each cause (adds up to 1)
  * uncertainty = entropy of the belief (high when many causes are equally likely)
  * for every question not yet asked, imagine both answers, compute how uncertain we would be
    afterwards, weighted by how likely each answer is
  * ask the question with the lowest expected uncertainty (= highest information gain)
  * when one cause passes the confidence bar, or questions run out, stop and answer

Not every question is equally reliable. "Is the motor on a VFD?" is a hard fact; "when was it
last greased?" is often a guess. Each check therefore carries two stated numbers:
  tp = P(answer points to C | C is the real cause),  fp = P(answer points to C | it is not)
A vague question with a common cause can be worth less than a sharp question with a rarer one;
information gain weighs exactly that trade-off.
"""

from __future__ import annotations

import math
import re

DEFAULT_LIKE = (0.8, 0.2)


def normalise(b: dict[str, float]) -> dict[str, float]:
    s = sum(b.values()) or 1.0
    return {k: v / s for k, v in b.items()}


def entropy(b: dict[str, float]) -> float:
    return -sum(p * math.log2(p) for p in b.values() if p > 0)


def update(belief: dict[str, float], target_cause: str, positive: bool,
           like: tuple[float, float] = DEFAULT_LIKE) -> dict[str, float]:
    """Bayes' rule for one answered check. like = (tp, fp) of that check."""
    tp, fp = like
    out = {}
    for c, p in belief.items():
        p_yes = tp if c == target_cause else fp
        out[c] = p * (p_yes if positive else 1 - p_yes)
    return normalise(out)


def expected_entropy(belief: dict[str, float], target_cause: str,
                     like: tuple[float, float] = DEFAULT_LIKE) -> float:
    tp, fp = like
    p_pos = sum(p * (tp if c == target_cause else fp) for c, p in belief.items())
    return (p_pos * entropy(update(belief, target_cause, True, like))
            + (1 - p_pos) * entropy(update(belief, target_cause, False, like)))


def best_check(belief: dict[str, float], checks: dict[str, str], asked: set[str],
               likes: dict[str, tuple[float, float]] | None = None) -> str | None:
    """checks: check_id -> cause_id. Returns the check with the highest information gain."""
    likes = likes or {}
    options = [(k, c) for k, c in checks.items() if k not in asked and c in belief]
    if not options:
        return None
    return min(options, key=lambda kc: expected_entropy(belief, kc[1], likes.get(kc[0], DEFAULT_LIKE)))[0]


def fixed_order_check(belief: dict[str, float], checks: dict[str, str], asked: set[str],
                      order: list[str]) -> str | None:
    """Baseline for the evaluation: ask checks in a fixed list order."""
    return next((k for k in order if k not in asked and checks.get(k) in belief), None)


def confident(belief: dict[str, float], bar: float = 0.6) -> tuple[str, float] | None:
    top = max(belief.items(), key=lambda kv: kv[1])
    return top if top[1] >= bar else None


# Latin words use word boundaries; Devanagari is matched as plain text, because \b does not
# work around Hindi vowel marks (found by the unit tests).
YES = r"\b(yes|yeah|yep|haan|han|ha|hanji|haa|sahi|bilkul)\b|हाँ|हां|जी हाँ|हा\b"
NO = r"\b(no|nope|nahi|nahin|nai|na|never)\b|नहीं|नही|ना\b"
OVERDUE = r"(long|months?|saal|mahine|mahina|pata nahi|don'?t know|not sure|kabhi nahi|never|yaad nahi|महीने|साल|पता नहीं|याद नहीं)"


UNSURE = r"(pata nahi|pata nahin|maloom nahi|malum nahi|don'?t know|not sure|no idea|पता नहीं|मालूम नहीं)"

# Words that show which question a reply is really about. Technicians often answer a
# different question than the one asked ("6 mahine se greasing nahi hui" when asked about
# alignment): that is volunteered evidence and must not be wasted. (Found in the Day 3 demo.)
TOPICS = {
    "chk_greasing": r"(greas|grease|lubric|ग्रीस|tel|oil)",
    "chk_seal_dust": r"(seal|dust|dhool|mitti|geela|geeli|wet|पानी|धूल|सील)",
    "chk_alignment": r"(align|coupling|kapling|अलाइन|कपलिंग)",
    "chk_overload": r"(overload|load|hathoda|hammer|thok|ठोक|लोड)",
    "chk_vfd": r"(vfd|inverter|drive|इन्वर्टर)",
    "chk_standstill": r"(band pad|idle|standstill|बंद पड़ी|band rehti)",
}


def topics_in(text: str) -> set[str]:
    t = text.lower()
    return {k for k, rx in TOPICS.items() if re.search(rx, t)}


def interpret_reply(text: str, asked_check: str) -> dict[str, bool]:
    """Evidence in one reply: {check_id: positive?}. Handles volunteered facts and 'don't know'."""
    mentioned = topics_in(text)
    other = mentioned - {asked_check}
    evidence: dict[str, bool] = {}
    for k in other:                                  # volunteered facts about other checks
        v = classify_reply(text, k)
        if v is not None:
            evidence[k] = v
    if other and asked_check not in mentioned:
        return evidence                              # reply was about something else
    v = classify_reply(text, asked_check)
    if v is not None:
        evidence[asked_check] = v
    return evidence


def classify_reply(text: str, check_id: str) -> bool | None:
    """True = answer points TO the cause, False = away from it, None = unclear.

    Rule-based first (fast, works offline, covers Hindi/Hinglish); the agent falls back to the
    LLM only when this returns None.
    """
    t = text.lower().strip()
    if check_id != "chk_greasing" and re.search(UNSURE, t):
        return None
    if check_id == "chk_greasing":
        if re.search(r"(recent|last week|kal|parso|abhi|haal hi|हाल ही|पिछले हफ्ते|ho gayi thi|kiya tha)", t) \
                and not re.search(OVERDUE, t):
            return False
        if re.search(OVERDUE, t) or re.search(NO, t):
            return True
    if re.search(NO, t):
        return False
    if re.search(YES, t):
        return True
    return None
