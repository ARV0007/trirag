"""Simulated run-to-failure bearings (for tests, demos and the lead-time evaluation).

There is no public run-to-failure recording small enough to ship with TriRAG, so the watchdog is
evaluated on SIMULATED degradation, and every result says so:

  * background: broadband noise (a healthy machine) with a little day-to-day variation
  * from an onset day, a defect starts: a train of decaying ~3 kHz rings at the defect frequency
    (what an impact on a spall looks like on an accelerometer)
  * its amplitude grows exponentially until the bearing "fails" (amplitude reaches FAIL_AMP)

Optionally the background can be a real CWRU healthy recording (pass `background`).
"""

from __future__ import annotations

import numpy as np

FAIL_AMP = 6.0           # defect ring amplitude (x noise std) at which we call the bearing failed
ALARM_AMP = 3.5         # measured: at this amplitude the fault score reaches trend.ALARM (2.6)
START_AMP = 0.3         # first detectable spall is still well below the noise


def defect_signal(fs: int, seconds: float, defect_hz: float, amp: float, rng: np.random.Generator,
                  ring_hz: float = 3000.0) -> np.ndarray:
    n = int(fs * seconds)
    t_ring = np.arange(int(0.003 * fs)) / fs
    ring = np.exp(-t_ring * 1500) * np.sin(2 * np.pi * ring_hz * t_ring)
    x = np.zeros(n)
    jitter = rng.normal(0, 0.01 / defect_hz, size=int(seconds * defect_hz) + 2)   # ~1% slip: impacts are not perfectly periodic
    for k, j in enumerate(jitter):
        i = int((k / defect_hz + j) * fs)
        if 0 <= i < n - len(ring):
            x[i:i + len(ring)] += amp * ring
    return x


def degradation_series(days: int, onset_day: float, growth_per_day: float, fault: str, freqs: dict[str, float],
                       fs: int = 12000, seconds: float = 2.0, seed: int = 0, background: np.ndarray | None = None):
    """Yield (day, signal, true_amp). The bearing fails on the day amp reaches FAIL_AMP."""
    rng = np.random.default_rng(seed)
    key = {"inner_race": "BPFI", "outer_race": "BPFO", "ball": "BSF"}[fault]
    for d in range(days):
        noise_level = 1.0 + rng.normal(0, 0.05)
        if background is not None:
            start = rng.integers(0, len(background) - int(fs * seconds))
            base = background[start:start + int(fs * seconds)] / (np.std(background) or 1.0)
        else:
            base = rng.standard_normal(int(fs * seconds))
        amp = 0.0 if d < onset_day else START_AMP * np.exp(growth_per_day * (d - onset_day))
        yield d, noise_level * base + defect_signal(fs, seconds, freqs[key], amp, rng), amp


def failure_day(onset_day: float, growth_per_day: float) -> float:
    return onset_day + np.log(FAIL_AMP / START_AMP) / growth_per_day
