"""Loader for the MFPT bearing fault data set (second, unseen test rig).

Why a second dataset: everything in Day 1 was tuned on CWRU. A recruiter's first question is
"does it only work on the one benchmark?" MFPT is a different rig, a different bearing, a
different sensor and different sample rates (97,656 and 48,828 Hz), so running the physics
diagnosis on it untouched is an honest generalisation test.

Each .mat file holds a struct `bearing` with fields:
  gs   - the acceleration signal
  sr   - sample rate (Hz)
  rate - shaft speed (Hz)   (25 Hz for every file)
  load - radial load (lbs)
The label comes from the file name: baseline -> normal, OuterRace -> outer_race,
InnerRace -> inner_race. MFPT has no ball faults.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass
class MfptRecording:
    file: str
    label: str
    fs: int
    shaft_hz: float
    load_lbs: float
    signal: np.ndarray


def label_from_name(name: str) -> str | None:
    n = name.lower()
    if "baseline" in n:
        return "normal"
    if "outerrace" in n or "outer_race" in n:
        return "outer_race"
    if "innerrace" in n or "inner_race" in n:
        return "inner_race"
    return None          # e.g. the three "real world" example files: no clean label


def _field(struct, name):
    value = struct[name]
    while isinstance(value, np.ndarray) and value.dtype == object or (
            isinstance(value, np.ndarray) and value.size == 1 and value.ndim > 0):
        value = value.ravel()[0]
    return value


def load_file(path: Path) -> MfptRecording | None:
    label = label_from_name(path.stem)
    if label is None:
        return None
    mat = loadmat(path)
    key = "bearing" if "bearing" in mat else next(k for k in mat if not k.startswith("__"))
    s = mat[key][0, 0]
    signal = np.asarray(s["gs"], dtype=float).ravel()
    return MfptRecording(file=path.name, label=label, fs=int(round(float(_field(s, "sr")))),
                         shaft_hz=float(_field(s, "rate")), load_lbs=float(_field(s, "load")),
                         signal=signal)


def load_all(folder: Path) -> list[MfptRecording]:
    recs = [load_file(p) for p in sorted(folder.rglob("*.mat"))]
    return [r for r in recs if r is not None]


def windows(rec: MfptRecording, seconds: float = 1.0) -> list[np.ndarray]:
    n = int(rec.fs * seconds)
    return [rec.signal[i:i + n] for i in range(0, len(rec.signal) - n + 1, n)]
