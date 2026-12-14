"""Try the vibration brain on one CWRU recording.

    uv run python scripts/diagnose_file.py 105          # an inner-race fault file
    uv run python scripts/diagnose_file.py 130 6205     # outer race, bearing given explicitly
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.vibration import diagnose, lookup_bearing  # noqa: E402
from trirag.vibration.loader import load_recording, read_manifest, windows  # noqa: E402

file_id = sys.argv[1] if len(sys.argv) > 1 else "105"
bearing = lookup_bearing(sys.argv[2] if len(sys.argv) > 2 else "6205")
import os  # noqa: E402

cwru = Path(os.getenv("TRIRAG_CWRU_DIR", ROOT / "data" / "raw" / "cwru"))
row = next(r for r in read_manifest(cwru) if r["file_id"] == file_id)
rec = load_recording(cwru, row)

results = [diagnose(w, rec.fs, rec.rpm, bearing) for w in windows(rec, 1.0)]
votes = Counter(d.label for d in results)
first = next(d for d in results if d.label == votes.most_common(1)[0][0])

print(f"File {file_id}: truth = {rec.label} ({rec.fault_size_in} in, {rec.load_hp} HP, {rec.rpm:.0f} rpm)")
print(f"Bearing: {bearing.name} -> defect frequencies {first.defect_frequencies}")
print(f"Votes over {len(results)} one-second windows: {dict(votes)}")
print(f"Verdict: {votes.most_common(1)[0][0]}")
print(f"Why: {first.explain()}")
