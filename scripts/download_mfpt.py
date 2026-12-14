"""Download the MFPT bearing fault data set (~17 MB zip) into data/raw/mfpt.

The original mfpt.org page now redirects to ASNT, so we use the public figshare mirror.
Run on the Mac:  uv run python scripts/download_mfpt.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "mfpt"
URLS = [
    "https://figshare.com/ndownloader/articles/28606802/versions/1",
    "https://figshare.com/ndownloader/articles/28606802",
]


def unzip_all(data: bytes, dest: Path) -> None:
    """figshare wraps the dataset zip inside another zip, so unpack nested zips too."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            blob = z.read(name)
            if name.lower().endswith(".zip"):
                unzip_all(blob, dest)
            elif name.lower().endswith(".mat"):
                target = dest / Path(name).name
                target.write_bytes(blob)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if len(list(OUT.glob("*.mat"))) >= 17:
        print(f"already here: {len(list(OUT.glob('*.mat')))} .mat files")
        print("MFPT_OK")
        return 0
    for url in URLS:
        try:
            print("downloading", url)
            req = urllib.request.Request(url, headers={"User-Agent": "trirag-research/0.1"})
            data = urllib.request.urlopen(req, timeout=120).read()
            unzip_all(data, OUT)
            break
        except Exception as e:  # noqa: BLE001
            print("   failed:", e)
    files = sorted(p.name for p in OUT.glob("*.mat"))
    print(f"{len(files)} .mat files:", ", ".join(files))
    if len(files) < 17:
        print("MFPT_FAILED  (download the zip from https://figshare.com/articles/dataset/MFPT_zip/28606802 "
              "by hand and unzip the .mat files into data/raw/mfpt)")
        return 1
    print("MFPT_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
