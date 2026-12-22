"""Uploaded vibration file -> numpy signal. Accepts CWRU-style .mat or a one-column CSV."""

from __future__ import annotations

import io

import numpy as np

MAX_SAMPLES = 10_000_000          # ~14 minutes at 12 kHz; the diagnosis reads the first ten seconds


def load_signal(data: bytes, filename: str) -> np.ndarray:
    name = filename.lower()
    if name.endswith(".mat"):
        import scipy.io as sio
        # A .mat file can be compressed, so a small upload may claim to unpack to gigabytes.
        # Read the sizes it declares first, and refuse before loading anything.
        cells = sum(int(np.prod(shape, dtype=np.float64)) for _, shape, _ in sio.whosmat(io.BytesIO(data)))
        if cells > MAX_SAMPLES:
            raise ValueError(f"recording too long ({cells:,} samples)")
        mat = sio.loadmat(io.BytesIO(data))
        key = next((k for k in mat if k.endswith("_DE_time")), None) or \
            next(k for k in mat if not k.startswith("__") and getattr(mat[k], "size", 0) > 1000)
        x = mat[key].ravel().astype(float)
    else:
        text = data.decode("utf-8", errors="ignore")
        rows = [r.split(",")[-1] for r in text.splitlines() if r.strip()]
        vals = []
        for r in rows:
            try:
                vals.append(float(r))
            except ValueError:
                continue                         # header line
        x = np.array(vals, dtype=float)
    if len(x) > MAX_SAMPLES or not np.isfinite(x).all():
        raise ValueError("signal too long, or contains values that are not numbers")
    if len(x) < 2048:
        raise ValueError(f"signal too short ({len(x)} samples)")
    return x - x.mean()
