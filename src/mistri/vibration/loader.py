"""Load CWRU bearing recordings into one clean format.

Gotchas this file handles (found on Day 1, see docs/notes.md):
  1. The normal-baseline files (97-100) were recorded at 48 kHz; the fault files at 12 kHz.
     Read naively, the normal files show fake peaks at 1/4 of the real frequencies.
     We resample them down to 12 kHz so every recording is comparable.
  2. Variable names inside the .mat files do not always match the file number
     (99.mat also contains a copy of 98's data), so we pick the key by file id.
  3. Some files carry the measured shaft speed (XnnnRPM); others do not. We use the
     measured value when present, else the nominal speed for that motor load.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

TARGET_FS = 12_000
NATIVE_FS_BY_LABEL = {"normal": 48_000}  # everything else in our subset is 12 kHz drive end


@dataclass
class Recording:
    file_id: int
    signal: np.ndarray          # drive-end accelerometer, in g, mean removed
    fs: int                     # samples per second
    rpm: float                  # shaft speed
    label: str                  # normal / inner_race / ball / outer_race
    fault_size_in: float
    load_hp: int
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.signal) / self.fs


def read_manifest(cwru_dir: Path) -> list[dict]:
    with (Path(cwru_dir) / "manifest.csv").open() as f:
        return list(csv.DictReader(f))


def load_recording(cwru_dir: Path, row: dict) -> Recording:
    file_id = int(row["file_id"])
    mat = sio.loadmat(Path(cwru_dir) / row["filename"])

    de_key = f"X{file_id:03d}_DE_time"
    if de_key not in mat:  # fall back to any drive-end channel in the file
        de_key = next(k for k in mat if k.endswith("_DE_time"))
    x = mat[de_key].ravel().astype(np.float64)

    rpm_key = f"X{file_id:03d}RPM"
    rpm = float(mat[rpm_key].ravel()[0]) if rpm_key in mat else float(row["rpm_nominal"])

    native_fs = NATIVE_FS_BY_LABEL.get(row["label"], TARGET_FS)
    if native_fs != TARGET_FS:
        x = resample_poly(x, up=1, down=native_fs // TARGET_FS)

    return Recording(
        file_id=file_id,
        signal=x - x.mean(),
        fs=TARGET_FS,
        rpm=rpm,
        label=row["label"],
        fault_size_in=float(row["fault_size_in"]),
        load_hp=int(row["load_hp"]),
        meta={"native_fs": native_fs, "rpm_measured": rpm_key in mat},
    )


def load_all(cwru_dir: Path) -> list[Recording]:
    """Every recording listed in the manifest that is present on disk."""
    cwru_dir = Path(cwru_dir)
    return [load_recording(cwru_dir, row) for row in read_manifest(cwru_dir)
            if (cwru_dir / row["filename"]).exists()]


def windows(rec: Recording, seconds: float = 1.0) -> list[np.ndarray]:
    """Split a recording into non-overlapping windows (each one is a separate test case)."""
    n = int(seconds * rec.fs)
    return [rec.signal[i:i + n] for i in range(0, len(rec.signal) - n + 1, n)]
