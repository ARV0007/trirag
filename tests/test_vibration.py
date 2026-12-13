import numpy as np
import pytest

from mistri.vibration.bearings import lookup_bearing
from mistri.vibration.diagnose import diagnose
from mistri.vibration.envelope import envelope_spectrum

FS = 12_000
RPM = 1797


def test_6205_multipliers_match_cwru_published_values():
    m = lookup_bearing("6205").multipliers()
    assert m["BPFI"] == pytest.approx(5.4152, abs=1e-3)
    assert m["BPFO"] == pytest.approx(3.5848, abs=1e-3)
    assert m["BSF"] == pytest.approx(4.7135, abs=1e-3)
    assert m["FTF"] == pytest.approx(0.39828, abs=1e-3)


def test_lookup_accepts_common_spellings():
    for q in ("6205", "6205-2RS", "6205-2rs jem skf"):
        assert lookup_bearing(q).name == "6205-2RS JEM SKF"
    assert lookup_bearing("6309") is None


def impacts(rate_hz: float, seconds: float = 1.0, resonance: float = 3000.0,
            noise: float = 0.3, seed: int = 0) -> np.ndarray:
    """Synthetic bearing fault: a decaying 3 kHz ring every 1/rate seconds, plus noise."""
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    t = np.arange(n) / FS
    x = np.zeros(n)
    ring_t = np.arange(int(0.004 * FS)) / FS
    ring = np.exp(-1500 * ring_t) * np.sin(2 * np.pi * resonance * ring_t)
    for start in np.arange(0, seconds, 1 / rate_hz):
        i = int(start * FS)
        x[i:i + len(ring)] += ring[: n - i]
    return x + noise * rng.standard_normal(n) * np.std(x) + 0 * t


def test_envelope_finds_the_impact_rate():
    spec = envelope_spectrum(impacts(100.0), FS)
    peak = spec.freqs[np.argmax(spec.amps[1:]) + 1]
    assert peak == pytest.approx(100.0, abs=2.0)


@pytest.mark.parametrize("fault,key", [("outer_race", "BPFO"), ("inner_race", "BPFI")])
def test_diagnose_names_the_right_fault(fault, key):
    bearing = lookup_bearing("6205")
    rate = bearing.defect_frequencies(RPM)[key]
    d = diagnose(impacts(rate), FS, RPM, bearing)
    assert d.label == fault
    assert d.evidence[fault][0].snr > 3


def test_pure_noise_is_called_normal():
    rng = np.random.default_rng(1)
    d = diagnose(rng.standard_normal(FS), FS, RPM, lookup_bearing("6205"))
    assert d.label == "normal"
