"""Download the CWRU bearing dataset subset TriRAG uses, plus a manifest.

Run from the trirag folder (plain Python is enough, no packages needed):
    python3 scripts/download_cwru.py

What it fetches (40 files, roughly 150-250 MB):
  - Normal baseline at 0/1/2/3 HP motor load
  - 12k drive-end faults: inner race, ball, outer race @6:00
    for fault sizes 0.007", 0.014", 0.021" at 0/1/2/3 HP

Source: Case Western Reserve University Bearing Data Center
  https://engineering.case.edu/bearingdatacenter
File links follow https://engineering.case.edu/sites/default/files/<N>.mat

It is safe to run again: files already downloaded are skipped.
"""

from __future__ import annotations

import csv
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://engineering.case.edu/sites/default/files/{n}.mat"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "cwru"

# Nominal shaft speed per motor load (rpm), from the CWRU normal-baseline page.
# The .mat files also carry a measured RPM value for most recordings; Day 1 code prefers that.
RPM_BY_LOAD = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

# file number -> (label, fault size in inches, load in HP, sampling note)
FILES: dict[int, tuple[str, float, int, str]] = {}

for load, n in zip(range(4), [97, 98, 99, 100]):
    FILES[n] = ("normal", 0.0, load, "check sampling rate on Day 1")

FAULT_TABLE = {
    # (label, size): file numbers for 0, 1, 2, 3 HP
    ("inner_race", 0.007): [105, 106, 107, 108],
    ("ball", 0.007): [118, 119, 120, 121],
    ("outer_race", 0.007): [130, 131, 132, 133],
    ("inner_race", 0.014): [169, 170, 171, 172],
    ("ball", 0.014): [185, 186, 187, 188],
    ("outer_race", 0.014): [197, 198, 199, 200],
    ("inner_race", 0.021): [209, 210, 211, 212],
    ("ball", 0.021): [222, 223, 224, 225],
    ("outer_race", 0.021): [234, 235, 236, 237],
}
for (label, size), numbers in FAULT_TABLE.items():
    for load, n in zip(range(4), numbers):
        FILES[n] = (label, size, load, "12k drive end")


def download(n: int, dest: Path, attempts: int = 3) -> bool:
    url = BASE_URL.format(n=n)
    request = urllib.request.Request(url, headers={"User-Agent": "trirag-dataset-fetch/0.1"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) < 10_000:  # a real recording is several MB; tiny means an error page
                raise ValueError(f"suspiciously small file ({len(data)} bytes)")
            dest.write_bytes(data)
            return True
        except Exception as error:  # noqa: BLE001 - report and retry any network problem
            print(f"   attempt {attempt} failed: {error}")
            time.sleep(2 * attempt)
    return False


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed: list[int] = []

    for i, (n, (label, size, load, note)) in enumerate(sorted(FILES.items()), start=1):
        dest = OUT_DIR / f"{n}.mat"
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[{i:02}/{len(FILES)}] {n}.mat already here, skipping")
            continue
        print(f"[{i:02}/{len(FILES)}] downloading {n}.mat  ({label}, {size}\", {load} HP)")
        if not download(n, dest):
            failed.append(n)

    manifest = OUT_DIR / "manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "filename", "label", "fault_size_in", "load_hp",
                         "rpm_nominal", "note", "source_url"])
        for n, (label, size, load, note) in sorted(FILES.items()):
            writer.writerow([n, f"{n}.mat", label, size, load, RPM_BY_LOAD[load], note,
                             BASE_URL.format(n=n)])

    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.mat")) / 1_048_576
    print(f"\nDone. {len(FILES) - len(failed)}/{len(FILES)} files, {total_mb:.0f} MB in {OUT_DIR}")
    print(f"Manifest written to {manifest}")
    if failed:
        print(f"FAILED: {failed}  -> just run the script again")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
