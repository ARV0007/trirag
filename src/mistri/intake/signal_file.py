"""Uploaded vibration file -> numpy signal. Accepts CWRU-style .mat or a one-column CSV."""

from __future__ import annotations

import io

import numpy as np


def load_signal(data: bytes, filename: str) -> np.ndarray:
    name = filename.lower()
    if name.endswith(".mat"):
        import scipy.io as sio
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
    if len(x) < 2048:
        raise ValueError(f"signal too short ({len(x)} samples)")
    return x - x.mean()
