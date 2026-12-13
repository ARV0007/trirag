"""The combined verdict: physics first, machine learning as a second opinion.

  physics strong      -> trust physics (explainable, generalises)
  physics says normal,
  ML says fault (>=60%) -> report the ML fault but mark it "uncertain": the agent then says so
                           and leans on follow-up questions
  otherwise           -> healthy

train() fits the random forest on every CWRU window (stats + physics features) and saves it to
data/processed/models/vibration_rf.joblib.   uv run python -m mistri.vibration.model
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bearings import BearingGeometry, lookup_bearing
from .diagnose import Diagnosis, diagnose
from .features import PHYSICS_NAMES, STAT_NAMES, window_features
from .loader import load_all, windows

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "data" / "processed" / "models" / "vibration_rf.joblib"
COLS = STAT_NAMES + PHYSICS_NAMES


@dataclass
class Verdict:
    label: str
    certainty: str                  # "strong" (physics), "uncertain" (ML only), "healthy"
    physics: Diagnosis
    ml_probs: dict[str, float]
    windows_used: int

    def summary(self) -> str:
        ml = ", ".join(f"{k} {v:.0%}" for k, v in sorted(self.ml_probs.items(), key=lambda kv: -kv[1]))
        return f"{self.label} ({self.certainty}); physics: {self.physics.explain()} ML vote: {ml}"


def train(cwru_dir: Path | None = None) -> Path:
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    bearing = lookup_bearing("6205")
    X, y = [], []
    for r in load_all(cwru_dir or ROOT / "data" / "raw" / "cwru"):
        for w in windows(r, 1.0):
            f = window_features(w, r.fs, r.rpm, bearing)
            X.append([f[c] for c in COLS])
            y.append(r.label)
    model = RandomForestClassifier(n_estimators=300, random_state=0, class_weight="balanced")
    model.fit(np.array(X), np.array(y))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"MODEL_OK trained on {len(y)} windows -> {MODEL_PATH}")
    return MODEL_PATH


@lru_cache(maxsize=1)
def _model():
    import joblib
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def verdict(signal: np.ndarray, fs: int, rpm: float, bearing: BearingGeometry,
            seconds: float = 1.0) -> Verdict:
    n = int(seconds * fs)
    parts = [signal[i:i + n] for i in range(0, len(signal) - n + 1, n)] or [signal]
    parts = parts[:10]
    diags = [diagnose(p, fs, rpm, bearing) for p in parts]
    labels = [d.label for d in diags]
    top = max(set(labels), key=labels.count)
    best = max((d for d in diags if d.label == top), key=lambda d: d.confidence)

    probs: dict[str, float] = {}
    model = _model()
    if model is not None:
        X = np.array([[window_features(p, fs, rpm, bearing)[c] for c in COLS] for p in parts])
        mean = model.predict_proba(X).mean(axis=0)
        probs = {c: round(float(v), 3) for c, v in zip(model.classes_, mean)}

    if top != "normal":
        return Verdict(top, "strong", best, probs, len(parts))
    ml_top = max(probs, key=probs.get) if probs else "normal"
    if ml_top != "normal" and probs[ml_top] >= 0.6:
        return Verdict(ml_top, "uncertain", best, probs, len(parts))
    return Verdict("normal", "healthy", best, probs, len(parts))


if __name__ == "__main__":
    train()
    sys.exit(0)
