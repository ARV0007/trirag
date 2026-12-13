"""Bearing geometry -> the four "tick" frequencies of a damaged bearing.

Plain English: a rolling bearing has balls running between an inner ring and an outer ring.
If one ring has a crack, every ball that rolls over it makes a tiny impact. Those impacts repeat
at a rate you can calculate exactly from the bearing's dimensions and the shaft speed:

  BPFO  ball pass frequency, outer race  -> crack on the outer ring
  BPFI  ball pass frequency, inner race  -> crack on the inner ring
  BSF   ball spin frequency              -> damaged ball (we use 2 x BSF: a ball defect hits
                                            both rings once per spin, which is the convention
                                            the CWRU dataset uses)
  FTF   fundamental train frequency      -> the cage speed

Formulas (d = ball diameter, D = pitch diameter, a = contact angle, n = number of balls,
fr = shaft frequency in Hz):
  BPFO = n/2 * fr * (1 - d/D cos a)
  BPFI = n/2 * fr * (1 + d/D cos a)
  BSF  = D/(2d) * fr * (1 - (d/D cos a)^2)
  FTF  = 1/2 * fr * (1 - d/D cos a)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).with_name("bearing_catalog.json")


@dataclass(frozen=True)
class BearingGeometry:
    name: str
    n_balls: int
    ball_diameter: float     # any length unit, as long as both diameters use the same one
    pitch_diameter: float
    contact_angle_deg: float = 0.0
    source: str = ""

    def multipliers(self) -> dict[str, float]:
        """Defect frequencies as multiples of shaft speed (speed-independent)."""
        ratio = self.ball_diameter / self.pitch_diameter * math.cos(math.radians(self.contact_angle_deg))
        half_n = self.n_balls / 2
        return {
            "BPFO": half_n * (1 - ratio),
            "BPFI": half_n * (1 + ratio),
            "BSF": 2 * (self.pitch_diameter / (2 * self.ball_diameter)) * (1 - ratio**2),
            "FTF": 0.5 * (1 - ratio),
        }

    def defect_frequencies(self, rpm: float) -> dict[str, float]:
        """Defect frequencies in Hz at a given shaft speed."""
        shaft_hz = rpm / 60.0
        return {k: m * shaft_hz for k, m in self.multipliers().items()}


@lru_cache(maxsize=1)
def _catalog() -> dict:
    data = json.loads(CATALOG_PATH.read_text())
    data.pop("_note", None)
    return data


def lookup_bearing(query: str) -> BearingGeometry | None:
    """Find a bearing by designation, e.g. '6205', '6205-2RS', '6205-2RS JEM SKF'."""
    q = query.strip().upper().replace("  ", " ")
    for name, row in _catalog().items():
        names = [name.upper()] + [a.upper() for a in row.get("aliases", [])]
        if q in names or any(q.startswith(n) for n in names):
            return BearingGeometry(
                name=name,
                n_balls=row["n_balls"],
                ball_diameter=row["ball_diameter_in"],
                pitch_diameter=row["pitch_diameter_in"],
                contact_angle_deg=row.get("contact_angle_deg", 0.0),
                source=row.get("source", ""),
            )
    return None
