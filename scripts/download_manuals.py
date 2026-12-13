"""Download the public maintenance documents listed in data/manuals.json.

    python3 scripts/download_manuals.py

Files land in data/raw/manuals/<doc_id>.pdf (gitignored). Safe to re-run.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "manuals"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")


def fetch(url: str, dest: Path, attempts: int = 3) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"not a PDF (first bytes {data[:20]!r})")
            dest.write_bytes(data)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"   attempt {attempt} failed: {e}")
            time.sleep(3 * attempt)
    return False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    docs = json.loads((ROOT / "data" / "manuals.json").read_text())["documents"]
    failed = []
    for d in docs:
        dest = OUT / f"{d['doc_id']}.pdf"
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"{d['doc_id']}: already here")
            continue
        print(f"{d['doc_id']}: downloading ...")
        if fetch(d["url"], dest):
            print(f"   ok, {dest.stat().st_size / 1e6:.1f} MB")
        else:
            failed.append(d["doc_id"])
    print("MANUALS_OK" if not failed else f"MANUALS_FAILED {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
