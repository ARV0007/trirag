"""Closed loop: check that a repair worked, reopen the case when it didn't, and learn from outcomes.

Plain English
-------------
A diagnosis is only a guess until a repair proves it. TriRAG closes the loop in two steps:

  1. Right after the repair, a new recording must show the defect frequencies are gone.
     If they are still there, the repair was not effective (wrong bearing, bad fitting) and the
     case reopens at once.
  2. Replacing a bearing always removes the defect, even when the ROOT CAUSE was not fixed.
     So the real test is time: if the same fault comes back within RECUR_DAYS, the root-cause fix
     did not hold. TriRAG marks it as failed, rules that cause down, and proposes the next one.
     If the machine stays clean for RECUR_DAYS, the cause is CONFIRMED.

Confirmed causes are the ground truth TriRAG never had. They update the starting belief for the
next case (a Dirichlet / "add the counts" update): a dusty cement plant teaches TriRAG that
contamination is common there, and its first guess gets better with every repair.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from trirag.agent import reasoning as R
from trirag.memory import machines as M

RECUR_DAYS = 90          # a root-cause fix that holds this long counts as confirmed
PRIOR_STRENGTH = 10.0    # how many repairs the textbook priors are "worth"
MACHINE_WEIGHT = 2.0     # a cause confirmed on THIS machine counts double (problems recur)
# A failed fix is strong but not perfect evidence against its cause: the fix may have been
# done badly even when the cause was right.
P_FAIL_IF_CAUSE = 0.15   # P(fault returns | we fixed the true cause)
P_FAIL_IF_NOT = 0.95     # P(fault returns | we fixed the wrong cause)


# ----------------------------------------------------------------------------- learning priors

def outcomes(label: str | None = None, db=None) -> list[dict]:
    """Confirmed repairs from machine memory: [{machine_id, fault, cause}]."""
    out = []
    for e in M.history(None, "repair", db):
        d = e["data"]
        if d.get("verified") is True and (label is None or d.get("fault") == label):
            out.append({"machine_id": e["machine_id"], "fault": d.get("fault"), "cause": d["cause"]})
    return out


def learned_priors(base: dict[str, float], confirmed: list[dict], machine_id: str | None = None,
                   strength: float = PRIOR_STRENGTH, machine_weight: float = MACHINE_WEIGHT) -> dict[str, float]:
    """Textbook priors + counted outcomes.

    posterior(c) ~ strength * base(c) + n_plant(c) + machine_weight * n_machine(c)
    With no outcomes it returns the textbook priors; with many it follows the plant's data.
    """
    base = R.normalise(base)
    plant = Counter(o["cause"] for o in confirmed)
    mine = Counter(o["cause"] for o in confirmed if machine_id and o["machine_id"] == machine_id)
    raw = {c: strength * p + plant.get(c, 0) + machine_weight * mine.get(c, 0) for c, p in base.items()}
    return R.normalise(raw)


# ----------------------------------------------------------------------------- after-repair check

def severity(signal: np.ndarray, fs: int, rpm: float, bearing) -> dict:
    """Fault strength over a recording: per-window physics scores, averaged, plus the vote."""
    from trirag.vibration.diagnose import diagnose
    wins = [signal[i:i + fs] for i in range(0, len(signal) - fs + 1, fs)] or [signal]
    ds = [diagnose(w, fs, rpm, bearing) for w in wins]
    labels = Counter(d.label for d in ds)
    keys = ds[0].scores.keys()
    return {"scores": {k: round(float(np.mean([d.scores[k] for d in ds])), 3) for k in keys},
            "votes": dict(labels), "label": labels.most_common(1)[0][0], "windows": len(ds)}


def after_repair_check(fault: str, signal: np.ndarray, fs: int, rpm: float, bearing,
                       max_fault_share: float = 0.2) -> dict:
    """Step 1 of the loop: is the defect gone right after the repair?"""
    sev = severity(signal, fs, rpm, bearing)
    share = sev["votes"].get(fault, 0) / sev["windows"]
    return {"defect_gone": share <= max_fault_share, "fault_share": round(share, 2),
            "after": sev, "fault": fault}


# ----------------------------------------------------------------------------- reopening

def reopen(belief: dict[str, float], failed_cause: str) -> dict[str, float]:
    """The fix for `failed_cause` did not hold: Bayes update with that evidence."""
    out = {c: p * (P_FAIL_IF_CAUSE if c == failed_cause else P_FAIL_IF_NOT) for c, p in belief.items()}
    return R.normalise(out)


def next_cause(belief: dict[str, float], tried: list[str]) -> str | None:
    left = {c: p for c, p in belief.items() if c not in tried}
    return max(left, key=left.get) if left else None


# ----------------------------------------------------------------------------- the case lifecycle

def open_case(machine_id: str, fault: str, belief: dict[str, float], t: float | None = None, db=None) -> int:
    """Called when TriRAG answers with a diagnosis. The diagnosis event IS the case."""
    top = max(belief, key=belief.get)
    return M.log(machine_id, "diagnosis", {"fault": fault, "belief": belief, "proposed_cause": top,
                                           "tried": [], "status": "open"}, t=t, db=db)


def _case(case_id: int, db=None) -> dict:
    e = next((e for e in M.history(None, "diagnosis", db) if e["id"] == case_id), None)
    if e is None:
        raise KeyError(case_id)
    return e


def _update_case(case: dict, data: dict, db=None) -> None:
    import json
    import sqlite3
    with sqlite3.connect(M.path(db)) as c:
        c.execute("UPDATE events SET data=? WHERE id=?", (json.dumps(data, ensure_ascii=False), case["id"]))


def record_repair(case_id: int, cause: str, bearing_replaced: bool = True, check: dict | None = None,
                  t: float | None = None, db=None) -> dict:
    """The technician fixed `cause`. If the after-repair recording still shows the defect,
    the case reopens immediately; otherwise the fix waits RECUR_DAYS for confirmation."""
    case = _case(case_id, db)
    data = case["data"]
    data["tried"] = data["tried"] + [cause]
    repair = {"case_id": case_id, "fault": data["fault"], "cause": cause,
              "bearing_replaced": bearing_replaced, "verified": None}
    if check is not None and not check["defect_gone"]:
        repair["verified"] = False
        repair["reason"] = f"defect still present right after repair ({check['fault_share']:.0%} of windows)"
    M.log(case["machine_id"], "repair", repair, t=t, db=db)
    if repair["verified"] is False:
        return _reopen_case(case, data, cause, repair["reason"], db)
    data["status"] = "watching"
    _update_case(case, data, db)
    return {"case_id": case_id, "status": "watching", "cause": cause,
            "message": f"fix recorded; watching for {RECUR_DAYS} days before confirming"}


def _reopen_case(case: dict, data: dict, failed: str, reason: str, db) -> dict:
    data["belief"] = reopen(data["belief"], failed)
    nxt = next_cause(data["belief"], data["tried"])
    data["proposed_cause"] = nxt
    data["status"] = "reopened" if nxt else "escalate"
    _update_case(case, data, db)
    return {"case_id": case["id"], "status": data["status"], "failed_cause": failed, "reason": reason,
            "next_cause": nxt, "belief": data["belief"]}


def review_outcomes(machine_id: str, now: float | None = None, db=None) -> list[dict]:
    """Step 2 of the loop, run by the watchdog: did the same fault come back?

    For each repair still waiting (verified None):
      * a diagnosis or reading of the same fault after the repair -> fix failed, reopen the case
      * RECUR_DAYS passed with no recurrence                     -> cause confirmed (a lesson)
    """
    now = time.time() if now is None else now
    events = M.history(machine_id, db=db)
    results = []
    for rep in [e for e in events if e["kind"] == "repair" and e["data"].get("verified") is None]:
        fault = rep["data"]["fault"]
        came_back = any(e["t"] > rep["t"] and e["t"] - rep["t"] <= RECUR_DAYS * 86400 and (
            (e["kind"] == "reading" and e["data"].get("label") == fault) or
            (e["kind"] == "diagnosis" and e["data"].get("fault") == fault and e["id"] != rep["data"]["case_id"]))
            for e in events)
        if came_back:
            _set_verified(rep, False, db)
            case = _case(rep["data"]["case_id"], db)
            results.append(_reopen_case(case, case["data"], rep["data"]["cause"],
                                        f"{fault} came back within {RECUR_DAYS} days", db))
        elif now - rep["t"] >= RECUR_DAYS * 86400:
            _set_verified(rep, True, db)
            case = _case(rep["data"]["case_id"], db)
            case["data"]["status"] = "closed"
            case["data"]["confirmed_cause"] = rep["data"]["cause"]
            _update_case(case, case["data"], db)
            results.append({"case_id": case["id"], "status": "closed", "confirmed_cause": rep["data"]["cause"]})
    return results


def _set_verified(rep: dict, value: bool, db) -> None:
    import json
    import sqlite3
    rep["data"]["verified"] = value
    with sqlite3.connect(M.path(db)) as c:
        c.execute("UPDATE events SET data=? WHERE id=?", (json.dumps(rep["data"], ensure_ascii=False), rep["id"]))


def open_cases(db=None) -> list[dict]:
    return [{"case_id": e["id"], "machine_id": e["machine_id"], **e["data"]}
            for e in M.history(None, "diagnosis", db) if e["data"].get("status") in ("open", "watching", "reopened")]
