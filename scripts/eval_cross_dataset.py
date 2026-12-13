"""Cross-dataset test: the CWRU-calibrated physics diagnosis on the MFPT rig, untouched.

Nothing is re-tuned: same envelope code, same threshold (1.3), only the bearing geometry
changes (looked up like a technician would, from the nameplate/catalogue). Each 1-second
window is one test case.

Run:  uv run python scripts/eval_cross_dataset.py
Writes evals/results/cross_dataset.json and evals/results/cross_dataset.md
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mistri.vibration.bearings import lookup_bearing  # noqa: E402
from mistri.vibration.diagnose import diagnose  # noqa: E402
from mistri.vibration.mfpt import load_all, windows  # noqa: E402

MFPT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "mfpt"
OUT = ROOT / "evals" / "results"
LABELS = ["normal", "inner_race", "outer_race"]


def main() -> int:
    bearing = lookup_bearing("MFPT")
    recs = load_all(MFPT_DIR)
    if not recs:
        print("no MFPT files found; run scripts/download_mfpt.py first")
        return 1
    rows, per_file = [], []
    for rec in recs:
        rpm = rec.shaft_hz * 60
        preds = [diagnose(w, rec.fs, rpm, bearing).label for w in windows(rec)]
        votes = Counter(preds)
        per_file.append({"file": rec.file, "truth": rec.label, "fs": rec.fs, "load_lbs": rec.load_lbs,
                         "windows": len(preds), "votes": dict(votes),
                         "file_verdict": votes.most_common(1)[0][0]})
        rows += [(rec.label, p) for p in preds]

    recall = {}
    for lab in LABELS:
        sub = [p for t, p in rows if t == lab]
        if sub:
            recall[lab] = round(sum(p == lab for p in sub) / len(sub), 3)
    acc = round(sum(t == p for t, p in rows) / len(rows), 3)
    file_acc = round(sum(f["truth"] == f["file_verdict"] for f in per_file) / len(per_file), 3)
    confusion = defaultdict(Counter)
    for t, p in rows:
        confusion[t][p] += 1

    result = {"dataset": "MFPT", "bearing": bearing.name, "threshold": 1.3, "windows": len(rows),
              "window_accuracy": acc, "file_accuracy": file_acc, "recall": recall,
              "confusion": {k: dict(v) for k, v in confusion.items()}, "files": per_file}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cross_dataset.json").write_text(json.dumps(result, indent=1))

    lines = ["# Cross-dataset test: CWRU-calibrated physics on MFPT (no re-tuning)", "",
             f"Bearing: {bearing.name} — defect multipliers {({k: round(v, 3) for k, v in bearing.multipliers().items()})}",
             f"Windows: {len(rows)} (1 s each) from {len(per_file)} files", "",
             f"**Window accuracy {acc:.1%} · file accuracy (majority vote) {file_acc:.1%}**", "",
             "| class | recall |", "|---|---|"]
    lines += [f"| {k} | {v:.1%} |" for k, v in recall.items()]
    lines += ["", "| file | truth | fs | load (lbs) | votes | verdict |", "|---|---|---|---|---|---|"]
    lines += [f"| {f['file']} | {f['truth']} | {f['fs']} | {f['load_lbs']:g} | {f['votes']} | {f['file_verdict']} |"
              for f in per_file]
    (OUT / "cross_dataset.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(recall)]))
    print("CROSS_DATASET_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
