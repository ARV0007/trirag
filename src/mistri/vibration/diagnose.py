"""Physics-based bearing diagnosis: no training, every decision explainable.

For each possible fault (outer race, inner race, ball) we know the frequency its impacts
should repeat at. We look in the envelope spectrum at that frequency and its first few
harmonics and ask: "how far does the peak stand above the local noise floor?" (a
signal-to-noise ratio, SNR). The fault whose frequencies stand out most wins, as long as
it stands out clearly enough; otherwise the bearing is called healthy.

The result carries its evidence (which peaks, how strong), so the agent can explain the
diagnosis in words and the UI can draw the lines on the spectrum.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .bearings import BearingGeometry
from .envelope import EnvelopeSpectrum, envelope_spectrum

FAULTS = {"outer_race": "BPFO", "inner_race": "BPFI", "ball": "BSF"}
HARMONICS = (1, 2, 3)
HARMONIC_WEIGHTS = (0.5, 0.3, 0.2)


@dataclass
class PeakEvidence:
    harmonic: int
    expected_hz: float
    found_hz: float
    snr: float


@dataclass
class Diagnosis:
    label: str                              # normal / outer_race / inner_race / ball
    confidence: float                       # 0..1, how clearly the winner beats the rest
    scores: dict[str, float]                # weighted log-SNR per fault type
    defect_frequencies: dict[str, float]    # Hz, from geometry + shaft speed
    evidence: dict[str, list[PeakEvidence]] = field(default_factory=dict)
    band: tuple[float, float] | None = None
    band_kurtosis: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def explain(self) -> str:
        if self.label == "normal":
            return ("No bearing-defect frequency stands out from the noise floor: "
                    "the bearing looks healthy.")
        key = FAULTS[self.label]
        peaks = ", ".join(f"{p.harmonic}x {key} at {p.found_hz:.1f} Hz ({p.snr:.1f}x noise)"
                          for p in self.evidence[self.label])
        return (f"Envelope spectrum shows energy at the {self.label.replace('_', ' ')} "
                f"frequency ({key} = {self.defect_frequencies[key]:.1f} Hz): {peaks}.")


def _peak_snr(spec: EnvelopeSpectrum, target_hz: float) -> tuple[float, float]:
    """Largest amplitude near target_hz divided by the median of the surrounding band."""
    df = spec.freqs[1] - spec.freqs[0]
    tol = max(1.5 * df, 0.015 * target_hz)          # allow ~1.5% speed / slip error
    near = np.abs(spec.freqs - target_hz) <= tol
    ring = (np.abs(spec.freqs - target_hz) <= 12.0) & ~near
    if not near.any() or not ring.any():
        return 0.0, target_hz
    i = np.flatnonzero(near)[np.argmax(spec.amps[near])]
    noise = np.median(spec.amps[ring]) + 1e-12
    return float(spec.amps[i] / noise), float(spec.freqs[i])


def score_spectrum(spec: EnvelopeSpectrum, freqs: dict[str, float]):
    scores, evidence = {}, {}
    for label, key in FAULTS.items():
        peaks = []
        for h in HARMONICS:
            snr, found = _peak_snr(spec, h * freqs[key])
            peaks.append(PeakEvidence(h, h * freqs[key], found, snr))
        scores[label] = float(sum(w * np.log(max(p.snr, 1e-3))
                                  for w, p in zip(HARMONIC_WEIGHTS, peaks)))
        evidence[label] = peaks
    return scores, evidence


def diagnose(x: np.ndarray, fs: int, rpm: float, bearing: BearingGeometry,
             threshold: float = 1.3) -> Diagnosis:
    """Diagnose one window of vibration data.

    threshold: minimum weighted log-SNR for a fault to count. 1.3 means the defect
    harmonics sit roughly 3.7x above the local noise floor on average (e^1.3 ~ 3.7).
    It is calibrated on one motor load only (see scripts/eval_vibration.py).
    """
    freqs = bearing.defect_frequencies(rpm)
    spec = envelope_spectrum(x, fs)
    scores, evidence = score_spectrum(spec, freqs)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, s1), (_, s2) = ranked[0], ranked[1]
    if s1 < threshold:
        label, confidence = "normal", float(min(1.0, (threshold - s1) / threshold + 0.5))
    else:
        label = best
        confidence = float(1 - np.exp(-(s1 - max(s2, 0.0))))  # margin over the runner-up

    return Diagnosis(label=label, confidence=round(confidence, 3),
                     scores={k: round(v, 3) for k, v in scores.items()},
                     defect_frequencies={k: round(v, 2) for k, v in freqs.items()},
                     evidence=evidence, band=spec.band,
                     band_kurtosis=round(spec.band_kurtosis, 2))
