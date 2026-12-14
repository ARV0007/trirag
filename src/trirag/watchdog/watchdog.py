"""The watchdog agent: runs on a schedule, looks at every machine, and acts.

Plain English
-------------
Nobody has to ask it anything. Every run (e.g. each morning) it:

  1. takes the newest reading of each machine (or uses readings already logged)
  2. fits the fault trend and estimates the remaining useful life (trend.py)
  3. reviews earlier repairs: did a fixed fault come back? (closed loop, learning.review_outcomes)
     -> confirms the cause (a lesson for the priors) or reopens the case with the next cause
  4. ACTS when it should: if a bearing will cross the alarm level within LEAD_DAYS and nothing is
     already planned, it drafts a work order (with parts and stock check) for a person to approve.
     It never approves or sends anything itself.
  5. writes a short report: what it looked at, what it decided, and why

Run it:  uv run python -m trirag.watchdog.watchdog            (all machines, now)
Schedule it daily with scripts/install_watchdog.command (macOS launchd), if you want.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from trirag.actions import work_orders
from trirag.agent import learning as L
from trirag.memory import machines as M
from trirag.watchdog import trend as T

LEAD_DAYS = 21         # draft a work order when the alarm is this close (parts lead time + planning)
DAY = 86400
REPORTS = Path(__file__).resolve().parents[3] / "data" / "processed" / "watchdog_reports"


def take_reading(machine_id: str, signal, fs: int, rpm: float, bearing, t: float | None = None,
                 db=None) -> dict:
    """Score one routine recording and write it into the machine's notebook."""
    sev = L.severity(signal, fs, rpm, bearing)
    data = {"label": sev["label"], "scores": sev["scores"], "votes": sev["votes"]}
    M.log(machine_id, "reading", data, t=t, db=db)
    return data


def readings(machine_id: str, db=None) -> list[dict]:
    return [{"day": e["t"] / DAY, "scores": e["data"]["scores"], "label": e["data"]["label"]}
            for e in M.history(machine_id, "reading", db)]


def _open_order_for(machine_id: str, wo_db) -> dict | None:
    for o in work_orders.list_all(wo_db):
        if o["machine"] == machine_id and o["status"] in ("draft", "approved"):
            return o
    return None


def check_machine(machine_id: str, now: float | None = None, db=None, wo_db=None,
                  inventory: dict | None = None) -> dict:
    now = time.time() if now is None else now
    m = M.get(machine_id, db)
    rs = readings(machine_id, db)
    tr = T.fit(rs, now_day=now / DAY) if rs else T.fit([])
    loop = L.review_outcomes(machine_id, now=now, db=db)
    decisions, order = [], None
    for r in loop:
        if r["status"] == "closed":
            decisions.append(f"repair confirmed: {r['confirmed_cause']} (fault stayed away {L.RECUR_DAYS} days)")
        else:
            decisions.append(f"repair did NOT hold ({r['reason']}); case {r['case_id']} reopened, "
                             f"next cause to try: {r['next_cause']}")
    due = tr.rul_days is not None and tr.rul_days <= LEAD_DAYS
    if tr.status == "alarm" or (tr.status == "degrading" and due):
        existing = _open_order_for(machine_id, wo_db)
        if existing:
            decisions.append(f"{tr.fault} {tr.status}; work order #{existing['id']} already {existing['status']}")
        else:
            from trirag.actions.parts import plan_parts
            parts = plan_parts((m or {}).get("bearing", "6205"), None, inventory)
            when = "now" if tr.status == "alarm" else f"within {tr.rul_days:.0f} days (range {tr.rul_low}-{tr.rul_high})"
            order = work_orders.create(
                machine_id, tr.fault, "predicted by trend (root cause to be found at inspection)",
                [f"Plan bearing replacement {when}; open TriRAG on this machine to find the root cause"],
                [p["code"] for p in parts["parts"]], priority="high" if tr.status == "alarm" else "medium",
                sources=["watchdog trend"], db=wo_db)
            decisions.append(f"{tr.fault} {tr.status}: drafted work order #{order['id']} ({when})")
    elif tr.status in ("watch", "degrading"):
        decisions.append(f"{tr.fault} {tr.status}: keep watching (RUL {tr.rul_days} days)")
    return {"machine_id": machine_id, "trend": tr.__dict__, "decisions": decisions,
            "work_order": order, "readings": len(rs)}


def run(now: float | None = None, db=None, wo_db=None, write_report: bool = True) -> dict:
    now = time.time() if now is None else now
    report = {"t": now, "machines": [check_machine(m["id"], now, db, wo_db) for m in M.all_machines(db)]}
    if write_report:
        REPORTS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d_%H%M", time.localtime(now))
        (REPORTS / f"{stamp}.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> int:
    rep = run()
    for m in rep["machines"]:
        tr = m["trend"]
        print(f"{m['machine_id']}: {tr['status']} ({tr['fault']}, score {tr['current']}, RUL {tr['rul_days']} days)")
        for d in m["decisions"]:
            print("   ->", d)
    if not rep["machines"]:
        print("no machines registered yet (see trirag.memory.machines.register)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
