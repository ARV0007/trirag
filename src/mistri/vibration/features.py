"""Hand-made features for the ML comparison model.

Two families:
  * time-domain statistics every vibration engineer knows (RMS, kurtosis, crest factor...)
  * the physics scores from diagnose.py (how strongly each defect frequency stands out)

Comparing "stats only" vs "stats + physics" shows whether the physics knowledge helps a
model generalise to motor loads and fault sizes it never saw in training.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

from .bearings import BearingGeometry
from .diagnose import FAULTS, score_spectrum
from .envelope import envelope_spectrum

STAT_NAMES = ["rms", "kurtosis", "skewness", "crest", "peak_to_peak", "shape", "impulse",
              "band_kurtosis"]
PHYSICS_NAMES = [f"score_{k}" for k in FAULTS]


def stat_features(x: np.ndarray, band_kurtosis: float) -> list[float]:
    rms = float(np.sqrt(np.mean(x**2)))
    abs_mean = float(np.mean(np.abs(x))) + 1e-12
    peak = float(np.max(np.abs(x)))
    return [rms, float(kurtosis(x, fisher=False)), float(skew(x)), peak / (rms + 1e-12),
            float(np.ptp(x)), rms / abs_mean, peak / abs_mean, band_kurtosis]


def window_features(x: np.ndarray, fs: int, rpm: float, bearing: BearingGeometry) -> dict:
    spec = envelope_spectrum(x, fs)
    scores, _ = score_spectrum(spec, bearing.defect_frequencies(rpm))
    stats = stat_features(x, spec.band_kurtosis)
    return {**dict(zip(STAT_NAMES, stats)),
            **{f"score_{k}": v for k, v in scores.items()}}
