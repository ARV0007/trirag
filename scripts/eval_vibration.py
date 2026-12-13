"""Day 1 evaluation of the vibration brain on the CWRU recordings.

Run from the mistri folder:
    uv run python scripts/eval_vibration.py

What it measures (each 1-second window is one test case):
  1. Physics diagnosis (no training). Its single threshold is calibrated on motor load 0 HP
     only, then tested on loads 1-3 HP, so the reported number is on data it never tuned on.
  2. ML comparison (random forest), two honest splits:
       - leave-one-load-out: train on three motor loads, test on the fourth
       - leave-one-size-out: train on two fault sizes, test on the third (much harder)
     each with "stats only" features vs "stats + physics" features.

Outputs: evals/results/vibration_day1.json, evals/results/vibration_day1.md and
         docs/img/envelope_examples.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mistri.vibration.bearings import lookup_bearing  # noqa: E402
from mistri.vibration.diagnose import FAULTS, diagnose  # noqa: E402
from mistri.vibration.features import PHYSICS_NAMES, STAT_NAMES, window_features  # noqa: E402
from mistri.vibration.loader import load_all, windows  # noqa: E402

LABELS = ["normal", "inner_race", "outer_race", "ball"]
CWRU_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "cwru"
OUT = ROOT / "evals" / "results"
IMG = ROOT / "docs" / "img"


def confusion(y_true, y_pred) -> list[list[int]]:
    m = [[0] * len(LABELS) for _ in LABELS]
    for t, p in zip(y_true, y_pred):
        m[LABELS.index(t)][LABELS.index(p)] += 1
    return m


def per_class_recall(y_true, y_pred) -> dict[str, float]:
    out = {}
    for lab in LABELS:
        idx = [i for i, t in enumerate(y_true) if t == lab]
        if idx:
            out[lab] = round(sum(y_pred[i] == lab for i in idx) / len(idx), 3)
    return out


def accuracy(y_true, y_pred) -> float:
    return round(float(np.mean([t == p for t, p in zip(y_true, y_pred)])), 3)


def main() -> int:
    bearing = lookup_bearing("6205")
    recs = load_all(CWRU_DIR)
    print(f"{len(recs)} recordings, bearing {bearing.name}")

    cases = []  # one dict per window
    for r in recs:
        for w in windows(r, 1.0):
            cases.append({"x": w, "fs": r.fs, "rpm": r.rpm, "label": r.label,
                          "load": r.load_hp, "size": r.fault_size_in, "file": r.file_id})
    print(f"{len(cases)} one-second windows: {dict(Counter(c['label'] for c in cases))}")

    # ---------- 1. physics: calibrate threshold on load 0, test on loads 1-3 ----------
    raw = [diagnose(c["x"], c["fs"], c["rpm"], bearing, threshold=-99) for c in cases]

    def decide(d, thr):
        best = max(d.scores, key=d.scores.get)
        return best if d.scores[best] >= thr else "normal"

    calib = [i for i, c in enumerate(cases) if c["load"] == 0]
    test = [i for i, c in enumerate(cases) if c["load"] != 0]
    grid = np.round(np.arange(0.4, 3.01, 0.05), 2)

    def balanced(idx, thr):
        y = [cases[i]["label"] for i in idx]
        p = [decide(raw[i], thr) for i in idx]
        return float(np.mean(list(per_class_recall(y, p).values())))

    thr = float(max(grid, key=lambda t: balanced(calib, t)))
    y_test = [cases[i]["label"] for i in test]
    p_test = [decide(raw[i], thr) for i in test]
    by_size = {}
    for size in sorted({c["size"] for c in cases}):
        idx = [k for k, i in enumerate(test) if cases[i]["size"] == size]
        by_size[str(size)] = accuracy([y_test[k] for k in idx], [p_test[k] for k in idx])

    physics = {
        "threshold_calibrated_on_load0": thr,
        "test_windows": len(test),
        "accuracy": accuracy(y_test, p_test),
        "balanced_accuracy": round(float(np.mean(list(per_class_recall(y_test, p_test).values()))), 3),
        "recall_per_class": per_class_recall(y_test, p_test),
        "accuracy_by_fault_size": by_size,
        "confusion_rows_true_cols_pred": {"labels": LABELS,
                                           "matrix": confusion(y_test, p_test)},
    }
    print("\nPHYSICS", json.dumps(physics, indent=1))

    # ---------- 2. ML comparison ----------
    from sklearn.ensemble import RandomForestClassifier

    feats = [window_features(c["x"], c["fs"], c["rpm"], bearing) for c in cases]
    sets = {"stats_only": STAT_NAMES, "stats_plus_physics": STAT_NAMES + PHYSICS_NAMES}
    y_all = np.array([c["label"] for c in cases])

    def run_split(group_key, groups):
        res = {}
        for name, cols in sets.items():
            X = np.array([[f[k] for k in cols] for f in feats])
            preds = np.empty(len(cases), dtype=object)
            tested = np.zeros(len(cases), dtype=bool)
            for g in groups:
                te = np.array([c[group_key] == g for c in cases])
                if group_key == "size":  # normal windows have size 0: keep them in training,
                    te &= y_all != "normal"  # and test each held-out size on faults only
                tr = ~te if group_key != "size" else (~te & np.array(
                    [c["size"] != g for c in cases]))
                model = RandomForestClassifier(n_estimators=300, random_state=0,
                                               class_weight="balanced")
                model.fit(X[tr], y_all[tr])
                preds[te] = model.predict(X[te])
                tested |= te
            yt, yp = list(y_all[tested]), list(preds[tested])
            res[name] = {"accuracy": accuracy(yt, yp),
                         "recall_per_class": per_class_recall(yt, yp)}
        return res

    ml = {
        "leave_one_load_out": run_split("load", [0, 1, 2, 3]),
        "leave_one_fault_size_out": run_split("size", [0.007, 0.014, 0.021]),
    }
    print("\nML", json.dumps(ml, indent=1))

    # ---------- outputs ----------
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"dataset": "CWRU 12k drive end + normal baseline (resampled 48k->12k)",
              "recordings": len(recs), "windows": len(cases),
              "physics": physics, "ml": ml}
    (OUT / "vibration_day1.json").write_text(json.dumps(result, indent=2))
    (OUT / "vibration_day1.md").write_text(report_md(result))
    plot_examples(cases, raw, bearing)
    print(f"\nWrote {OUT / 'vibration_day1.md'}")
    return 0


def report_md(r: dict) -> str:
    p, ml = r["physics"], r["ml"]
    lines = [
        "# Vibration brain — Day 1 results", "",
        f"Data: {r['dataset']}. {r['recordings']} recordings, {r['windows']} one-second windows.", "",
        "## Physics diagnosis (no training)", "",
        f"Threshold calibrated on 0 HP only (= {p['threshold_calibrated_on_load0']}); "
        f"tested on {p['test_windows']} windows at 1-3 HP.", "",
        f"- Accuracy: **{p['accuracy']:.1%}**  (balanced: {p['balanced_accuracy']:.1%})",
        "- Recall per class: " + ", ".join(f"{k} {v:.0%}" for k, v in p["recall_per_class"].items()),
        "- Accuracy by fault size: " + ", ".join(f"{k} in: {v:.0%}" for k, v in p["accuracy_by_fault_size"].items()),
        "", "Confusion (rows = truth, columns = prediction):", "",
        "| truth \\ pred | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for lab, row in zip(LABELS, p["confusion_rows_true_cols_pred"]["matrix"]):
        lines.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## ML comparison (random forest)", "",
              "| split | features | accuracy | recall per class |", "|---|---|---|---|"]
    for split, res in ml.items():
        for name, v in res.items():
            rec = ", ".join(f"{k} {x:.0%}" for k, x in v["recall_per_class"].items())
            lines.append(f"| {split} | {name} | {v['accuracy']:.1%} | {rec} |")
    lines += ["", "![envelope examples](../../docs/img/envelope_examples.png)", ""]
    return "\n".join(lines)


def plot_examples(cases, raw, bearing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mistri.vibration.envelope import envelope_spectrum

    IMG.mkdir(parents=True, exist_ok=True)
    picks = {}
    for c in cases:
        key = c["label"]
        if key not in picks and (c["size"] in (0.0, 0.007)) and c["load"] == 1:
            picks[key] = c
    colors = {"BPFO": "#d62728", "BPFI": "#1f77b4", "BSF": "#2ca02c"}
    fig, axes = plt.subplots(len(LABELS), 1, figsize=(10, 10), sharex=True)
    for ax, lab in zip(axes, LABELS):
        c = picks[lab]
        s = envelope_spectrum(c["x"], c["fs"])
        ax.plot(s.freqs, s.amps, color="#333", lw=0.8)
        freqs = bearing.defect_frequencies(c["rpm"])
        for key in FAULTS.values():
            for h in (1, 2, 3):
                ax.axvline(h * freqs[key], color=colors[key], ls="--", lw=0.8,
                           label=key if h == 1 else None)
        ax.set_title(f"true: {lab}  (file {c['file']}, {c['rpm']:.0f} rpm, band {s.band[0]:.0f}-{s.band[1]:.0f} Hz)",
                     fontsize=10)
        ax.set_ylabel("envelope amp")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("frequency (Hz)")
    axes[-1].set_xlim(0, 550)
    fig.tight_layout()
    fig.savefig(IMG / "envelope_examples.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
