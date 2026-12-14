"""Fault trend and remaining useful life (RUL), from routine readings.

Plain English
-------------
Each routine reading gives a fault score per fault type: the weighted log of how far the defect
harmonics stand above the noise (the same number the diagnosis uses). A healthy bearing sits
near zero; TriRAG calls a fault from 1.3 (about 3.7x the noise).

A growing defect makes the vibration grow roughly exponentially, so its LOG (our score) grows
roughly in a straight line over days. Fit a line to the recent readings of the dominant fault,
extend it, and see when it crosses the ALARM level, where a bearing should be changed before it
fails. Days until then = remaining useful life. The scatter of the readings around the line
gives an honest range instead of a single over-confident number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DETECT = 1.3       # fault is present (same threshold as the diagnosis)
ALARM = 2.6        # plan the replacement now: defect harmonics ~13x above noise
MIN_POINTS = 4
WINDOW = 10        # use the most recent readings: degradation speeds up over time


@dataclass
class Trend:
    fault: str | None
    current: float              # fitted score today
    slope_per_day: float
    rul_days: float | None      # None = not degrading (or not enough data)
    rul_low: float | None
    rul_high: float | None
    points: int
    status: str                 # healthy | watch | degrading | alarm


def dominant_fault(readings: list[dict]) -> str | None:
    """The fault type with the highest recent score (ignores 'normal')."""
    recent = readings[-WINDOW:]
    if not recent:
        return None
    keys = recent[-1]["scores"].keys()
    return max(keys, key=lambda k: np.mean([r["scores"][k] for r in recent]))


def fit(readings: list[dict], now_day: float | None = None) -> Trend:
    """readings: [{"day": float, "scores": {fault: score}}] oldest first."""
    fault = dominant_fault(readings)
    if fault is None:
        return Trend(None, 0.0, 0.0, None, None, None, 0, "healthy")
    pts = readings[-WINDOW:]
    days = np.array([r["day"] for r in pts], dtype=float)
    ys = np.array([r["scores"][fault] for r in pts], dtype=float)
    now_day = days[-1] if now_day is None else now_day
    if len(pts) < MIN_POINTS:
        cur = float(ys[-1])
        return Trend(fault, cur, 0.0, None, None, None, len(pts), _status(cur, 0.0, None))
    slope, intercept = np.polyfit(days, ys, 1)
    cur = float(slope * now_day + intercept)
    resid = float(np.std(ys - (slope * days + intercept)))
    rul = rul_lo = rul_hi = None
    if slope > 1e-4 and cur > 0.5 * DETECT:
        rul = max(0.0, (ALARM - cur) / slope)
        rul_lo = max(0.0, (ALARM - (cur + 2 * resid)) / slope)       # pessimistic
        rul_hi = max(0.0, (ALARM - (cur - 2 * resid)) / slope)       # optimistic
    return Trend(fault, round(cur, 3), round(float(slope), 4), _r(rul), _r(rul_lo), _r(rul_hi), len(pts),
                 _status(cur, slope, rul))


def _r(x):
    return None if x is None else round(float(x), 1)


def _status(cur: float, slope: float, rul: float | None) -> str:
    if cur >= ALARM:
        return "alarm"
    if cur >= DETECT and rul is not None:
        return "degrading"
    if cur >= 0.7 * DETECT or (rul is not None and slope > 0):
        return "watch"
    return "healthy"
