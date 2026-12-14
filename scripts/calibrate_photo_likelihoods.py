"""Calibrate how much TriRAG trusts a raceway photo, from the measured vision accuracy.

    uv run python scripts/calibrate_photo_likelihoods.py

The first likelihood table for act_damage_photo was a practitioner's guess (the vision model
names the right damage look 45-60% of the time). eval_damage_photos.py then MEASURED it on 61
SKF handbook photos: 28%. Trusting photos more than they deserve would make the agent ask for
an expensive photo (effort 4) and then over-react to it.

For every cause that has labelled test photos:
    P(seen look | cause) = (count(look | cause's photos) + ALPHA * old_guess(look | cause))
                           / (photos of that cause + ALPHA)
i.e. the measurements, smoothed toward the old guess as if it were worth ALPHA photos.
'unclear' answers carry no evidence and are left out. Causes without test photos (misalignment)
keep the guess. Writes the calibrated table back into src/trirag/agent/actions.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = ROOT / "src" / "trirag" / "agent" / "actions.json"
RESULTS = ROOT / "evals" / "results" / "damage_photos.json"
ALPHA = 5.0
CAUSE_OF = {"adhesive_wear": "c_lubrication", "abrasive_indentations": "c_contamination",
            "true_brinelling": "c_overload", "fluting": "c_current", "false_brinelling": "c_false_brinelling"}


def calibrate(likelihood: dict, confusion: dict, alpha: float = ALPHA) -> tuple[dict, dict]:
    outcomes = list(likelihood)
    new = {o: dict(likelihood[o]) for o in outcomes}
    used = {}
    for truth, cause in CAUSE_OF.items():
        row = {o: c for o, c in confusion.get(truth, {}).items() if o in outcomes}
        n = sum(row.values())
        if n == 0:
            continue
        for o in outcomes:
            new[o][cause] = (row.get(o, 0) + alpha * likelihood[o][cause]) / (n + alpha)
        used[cause] = n
    for cause in likelihood[outcomes[0]]:                     # columns must sum to 1
        s = sum(new[o][cause] for o in outcomes)
        for o in outcomes:
            new[o][cause] = round(new[o][cause] / s, 4)
    return new, used


def main() -> int:
    data = json.loads(ACTIONS.read_text())
    confusion = json.loads(RESULTS.read_text())["confusion"]
    act = next(a for a in data["actions"] if a["id"] == "act_damage_photo")
    if "likelihood_guess" not in act:
        act["likelihood_guess"] = act["likelihood"]          # keep the original guess for the record
    act["likelihood"], used = calibrate(act["likelihood_guess"], confusion)
    act["calibration"] = {"from": "evals/results/damage_photos.json", "photos_per_cause": used, "alpha": ALPHA}
    ACTIONS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    for c in ["c_lubrication", "c_contamination", "c_overload", "c_current", "c_false_brinelling"]:
        right = {"c_lubrication": "adhesive_wear", "c_contamination": "abrasive_indentations",
                 "c_overload": "true_brinelling", "c_current": "fluting", "c_false_brinelling": "false_brinelling"}[c]
        print(f"{c:22s} P(own look | cause): guess {act['likelihood_guess'][right][c]:.2f} -> "
              f"calibrated {act['likelihood'][right][c]:.2f}  ({used.get(c, 0)} photos)")
    print("CALIBRATED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
