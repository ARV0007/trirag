"""Envelope analysis: pull the bearing's faint "tick-tick" rhythm out of the noise.

Plain English, in four steps:
  1. Every impact rings the machine's structure like a bell, at a high frequency (kHz).
     So first we keep only a high-frequency band where that ringing lives (band-pass filter).
  2. Which band? The one where the signal is most "spiky". Kurtosis measures spikiness:
     a smooth hum has kurtosis ~3, a train of impacts has much more. We try several bands
     and keep the spikiest one (a simple version of the "kurtogram").
  3. The Hilbert transform gives the outline (envelope) of that ringing: one bump per impact.
  4. The spectrum of the envelope shows how often the bumps repeat. A peak at BPFI means
     impacts at the inner-race rate, i.e. an inner-race crack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis


@dataclass
class EnvelopeSpectrum:
    freqs: np.ndarray
    amps: np.ndarray
    band: tuple[float, float]
    band_kurtosis: float


def candidate_bands(fs: int, width: float = 1000.0, step: float = 500.0,
                    low: float = 500.0) -> list[tuple[float, float]]:
    high_limit = 0.45 * fs
    bands, lo = [], low
    while lo + width <= high_limit:
        bands.append((lo, lo + width))
        lo += step
    return bands


def bandpass(x: np.ndarray, fs: int, band: tuple[float, float], order: int = 4) -> np.ndarray:
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def pick_band(x: np.ndarray, fs: int) -> tuple[tuple[float, float], float]:
    """Return the band whose filtered signal is spikiest, and that kurtosis."""
    best, best_k = None, -np.inf
    for band in candidate_bands(fs):
        k = float(kurtosis(bandpass(x, fs, band), fisher=False))
        if k > best_k:
            best, best_k = band, k
    return best, best_k


def envelope_spectrum(x: np.ndarray, fs: int, band: tuple[float, float] | None = None,
                      max_freq: float = 600.0) -> EnvelopeSpectrum:
    if band is None:
        band, k = pick_band(x, fs)
    else:
        k = float(kurtosis(bandpass(x, fs, band), fisher=False))
    env = np.abs(hilbert(bandpass(x, fs, band)))
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) * 2 / len(env)
    freqs = np.fft.rfftfreq(len(env), 1 / fs)
    keep = freqs <= max_freq
    return EnvelopeSpectrum(freqs[keep], spec[keep], band, k)
