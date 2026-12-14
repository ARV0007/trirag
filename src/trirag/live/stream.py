"""Live sensor stream: replay a recording second by second and raise an alert by itself.

In a real workshop a cheap accelerometer would send data every second. Here a CWRU recording is
replayed at that pace. Each second we compute the physics scores; when the same fault stands out
for `confirm` seconds in a row, an alert fires. One noisy second never raises an alarm.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np

from trirag.vibration.bearings import BearingGeometry
from trirag.vibration.diagnose import diagnose


def monitor(signal: np.ndarray, fs: int, rpm: float, bearing: BearingGeometry,
            confirm: int = 3, realtime: bool = False) -> Iterator[dict]:
    streak_label, streak = None, 0
    alerted = False
    for t, start in enumerate(range(0, len(signal) - fs + 1, fs)):
        d = diagnose(signal[start:start + fs], fs, rpm, bearing)
        if d.label != "normal" and d.label == streak_label:
            streak += 1
        else:
            streak_label, streak = (d.label, 1) if d.label != "normal" else (None, 0)
        event = {"t": t, "label": d.label, "scores": d.scores, "streak": streak, "alert": False}
        if streak >= confirm and not alerted:
            event.update(alert=True, message=f"{d.label} confirmed for {streak} s: {d.explain()}")
            alerted = True
        yield event
        if realtime:
            time.sleep(1.0)
