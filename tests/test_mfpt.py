"""The MFPT loader and a synthetic outer-race fault at MFPT's sample rate."""

import numpy as np
from scipy.io import savemat

from trirag.vibration.bearings import lookup_bearing
from trirag.vibration.diagnose import diagnose
from trirag.vibration.mfpt import label_from_name, load_all, windows


def _synthetic_outer_race(fs: int, seconds: float, shaft_hz: float) -> np.ndarray:
    bearing = lookup_bearing("MFPT")
    bpfo = bearing.defect_frequencies(shaft_hz * 60)["BPFO"]
    t = np.arange(int(fs * seconds)) / fs
    rng = np.random.default_rng(0)
    x = 0.3 * rng.standard_normal(t.size)
    ring = np.exp(-t[: int(0.002 * fs)] * 3000) * np.sin(2 * np.pi * 9000 * t[: int(0.002 * fs)])
    for k in np.arange(0, seconds, 1 / bpfo):
        i = int(k * fs)
        x[i:i + ring.size] += ring[: max(0, min(ring.size, x.size - i))]
    return x


def test_labels_from_file_names():
    assert label_from_name("baseline_1") == "normal"
    assert label_from_name("OuterRaceFault_vload_3") == "outer_race"
    assert label_from_name("InnerRaceFault_vload_7") == "inner_race"
    assert label_from_name("IntermediateSpeedBearing") is None


def test_mfpt_geometry_matches_published_bpfo():
    # MFPT publishes BPFO = 81.125 Hz and BPFI = 118.875 Hz at 25 Hz shaft speed
    f = lookup_bearing("MFPT").defect_frequencies(25 * 60)
    assert abs(f["BPFO"] - 81.125) < 0.01
    assert abs(f["BPFI"] - 118.875) < 0.01


def test_loader_and_physics_on_synthetic_mfpt_file(tmp_path):
    fs, shaft = 48828, 25.0
    x = _synthetic_outer_race(fs, 3, shaft)
    savemat(tmp_path / "OuterRaceFault_vload_1.mat",
            {"bearing": {"gs": x.reshape(-1, 1), "sr": fs, "rate": shaft, "load": 25}})
    recs = load_all(tmp_path)
    assert len(recs) == 1 and recs[0].fs == fs and recs[0].label == "outer_race"
    w = windows(recs[0])[0]
    assert diagnose(w, fs, shaft * 60, lookup_bearing("MFPT")).label == "outer_race"
