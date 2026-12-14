"""How early does the watchdog warn, and how often does it cry wolf?

    uv run python scripts/eval_watchdog.py

SIMULATED bearings (trirag/watchdog/simulate.py): 40 that start to fail on a random day and
degrade at a random rate, 20 that stay healthy, over 120 days, one 2-second reading every 2 days.
The real watchdog code runs on them (machine memory + trend + work-order drafting, temporary
databases). Compared on the very same readings:

  threshold_alarm   alert when one reading crosses the alarm level (a simple vibration monitor)
  threshold_detect  alert when one reading first shows any fault
  watchdog_trend    TriRAG: alert when the fitted trend says the alarm level is <= 21 days away

Metrics: failures caught before they happen, median warning time (days before failure),
false alarms on healthy machines. Writes evals/results/watchdog.{json,md}.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.memory import machines as M  # noqa: E402
from trirag.vibration.bearings import lookup_bearing  # noqa: E402
from trirag.watchdog import simulate as S  # noqa: E402
from trirag.watchdog import trend as T  # noqa: E402
from trirag.watchdog import watchdog as W  # noqa: E402

DAYS, EVERY, FS, RPM = 120, 2, 12000, 1797.0
N_FAIL, N_OK = 40, 20


def main() -> int:
    bearing = lookup_bearing("6205")
    freqs = bearing.defect_frequencies(RPM)
    rng = random.Random(3)
    tmp = Path(tempfile.mkdtemp())
    db, wo = tmp / "machines.sqlite", tmp / "wo.sqlite"
    fleet = []
    for i in range(N_FAIL + N_OK):
        failing = i < N_FAIL
        onset = rng.uniform(5, 60) if failing else 10 ** 9
        growth = rng.uniform(0.035, 0.08)
        fault = rng.choice(["inner_race", "outer_race"])
        fleet.append({"id": f"m{i:02d}", "failing": failing, "onset": onset, "growth": growth, "fault": fault,
                      "fail_day": S.failure_day(onset, growth) if failing else None})
    alerts = {p: {} for p in ("threshold_alarm", "threshold_detect", "watchdog_trend")}
    rul_err = []
    for m in fleet:
        M.register(m["id"], m["id"], "6205", RPM, db=db)
        end = DAYS if not m["failing"] else min(DAYS, int(m["fail_day"]) + 1)
        series = S.degradation_series(end, m["onset"], m["growth"], m["fault"], freqs, FS, seed=int(m["id"][1:]))
        for day, x, _amp in series:
            if day % EVERY:
                continue
            r = W.take_reading(m["id"], x, FS, RPM, bearing, t=day * W.DAY, db=db)
            worst = max(r["scores"].values())
            if worst >= T.ALARM:
                alerts["threshold_alarm"].setdefault(m["id"], day)
            if r["label"] != "normal":
                alerts["threshold_detect"].setdefault(m["id"], day)
            if m["id"] not in alerts["watchdog_trend"]:
                rep = W.check_machine(m["id"], now=day * W.DAY, db=db, wo_db=wo)
                if rep["work_order"]:
                    alerts["watchdog_trend"][m["id"]] = day
                    if m["failing"] and rep["trend"]["rul_days"] is not None:
                        alarm_day = m["onset"] + math.log(S.ALARM_AMP / S.START_AMP) / m["growth"]
                        rul_err.append(abs(rep["trend"]["rul_days"] - (alarm_day - day)))
    results = {}
    for p, hits in alerts.items():
        caught = [m for m in fleet if m["failing"] and m["id"] in hits and hits[m["id"]] < m["fail_day"]]
        leads = [m["fail_day"] - hits[m["id"]] for m in caught]
        false = [m for m in fleet if not m["failing"] and m["id"] in hits]
        results[p] = {"caught": f"{len(caught)}/{N_FAIL}",
                      "median_warning_days": round(statistics.median(leads), 1) if leads else None,
                      "min_warning_days": round(min(leads), 1) if leads else None,
                      "false_alarms": f"{len(false)}/{N_OK}"}
    results["watchdog_trend"]["rul_abs_error_days_median"] = round(statistics.median(rul_err), 1) if rul_err else None
    out = ROOT / "evals" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "watchdog.json").write_text(json.dumps({"fleet": fleet, "results": results}, indent=1))
    lines = ["# Watchdog: early warning on simulated degrading bearings", "",
             f"SIMULATED fleet: {N_FAIL} bearings that start failing on a random day (degradation rate varies "
             f"2x), {N_OK} healthy, {DAYS} days, one 2-second reading every {EVERY} days. Same readings for every "
             "policy. 'Warning' = days between the alert and the simulated failure.", "",
             "| policy | failures caught in time | median warning (days) | shortest warning | false alarms (healthy) |",
             "|---|---|---|---|---|"]
    lines += [f"| {p} | {r['caught']} | {r['median_warning_days']} | {r['min_warning_days']} | {r['false_alarms']} |"
              for p, r in results.items()]
    if rul_err:
        lines += ["", f"Remaining-life estimate at alert time vs true days to the alarm level: median error "
                      f"{results['watchdog_trend']['rul_abs_error_days_median']} days."]
    (out / "watchdog.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
