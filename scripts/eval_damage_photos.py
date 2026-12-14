"""How well does the vision model read bearing damage photos?

    uv run python scripts/eval_damage_photos.py

Test set: the photos embedded in the SKF bearing damage handbook (data/raw/manuals/
skf_bearing_damage.pdf), labelled by the handbook section they appear in. Only the IMAGES are
extracted (no captions, no page text), so the model cannot read the answer.
Caveats, stated in the result file: labels are per section (a page can hold a second, unrelated
photo), and a public handbook may have been seen by the model during training.

Reports: accuracy, confusion, and whether the evidence pushes the belief toward the right cause.
Writes evals/results/damage_photos.{json,md}; extracted images go to data/processed/damage_eval/.
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trirag.agent import next_action as N  # noqa: E402
from trirag.agent import reasoning as R  # noqa: E402

PDF = ROOT / "data" / "raw" / "manuals" / "skf_bearing_damage.pdf"
OUT_IMG = ROOT / "data" / "processed" / "damage_eval"
# handbook section (page) -> damage look, from the handbook's own headings (ISO 15243 chapter 4
# and the "damage and actions" chapter 5)
PAGES = {
    "adhesive_wear": [48, 49],
    "abrasive_indentations": [58, 66, 79],
    "true_brinelling": [56, 57, 77],
    "fluting": [53, 54, 55, 74, 75, 76],
    "false_brinelling": [52, 73],
    "spalling_unclear": [42, 43, 45],
}
CAUSE_OF = {"adhesive_wear": "c_lubrication", "abrasive_indentations": "c_contamination",
            "true_brinelling": "c_overload", "fluting": "c_current", "false_brinelling": "c_false_brinelling"}
MIN_SIDE = 160   # skip logos and icons


def extract() -> list[dict]:
    import pypdfium2 as pdfium
    import pypdfium2.raw as c

    OUT_IMG.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(PDF))
    items = []
    for label, pages in PAGES.items():
        for p in pages:
            page = pdf[p - 1]
            for n, obj in enumerate(page.get_objects(filter=[c.FPDF_PAGEOBJ_IMAGE])):
                try:
                    img = obj.get_bitmap(render=True).to_pil()
                except Exception:  # noqa: BLE001
                    continue
                if min(img.size) < MIN_SIDE:
                    continue
                path = OUT_IMG / f"p{p:03d}_{n}_{label}.jpg"
                img.convert("RGB").save(path, quality=90)
                items.append({"path": path, "label": label, "page": p})
    return items


def main() -> int:
    from trirag.intake.photo_evidence import classify_photo

    items = extract()
    if not items:
        print("no images extracted")
        return 1
    action = next(a for a in N.load_actions() if a.id == "act_damage_photo")
    base = R.normalise({"c_lubrication": 0.3, "c_contamination": 0.2, "c_misalignment": 0.2,
                        "c_overload": 0.15, "c_current": 0.1, "c_false_brinelling": 0.05})
    confusion: dict[str, Counter] = defaultdict(Counter)
    rows, moved_right = [], []
    for it in items:
        buf = io.BytesIO()
        from PIL import Image
        Image.open(it["path"]).save(buf, format="JPEG")
        r = classify_photo(buf.getvalue(), "act_damage_photo")
        got = r["outcome"] or "unclear"
        confusion[it["label"]][got] += 1
        rows.append({"image": it["path"].name, "truth": it["label"], "got": got, "seen": r["seen"]})
        cause = CAUSE_OF.get(it["label"])
        if cause and r["outcome"]:
            after = N.update(base, action, r["outcome"])
            moved_right.append(after[cause] > base[cause])
    n = len(rows)
    acc = sum(r["truth"] == r["got"] for r in rows) / n
    unclear = sum(r["got"] == "unclear" for r in rows) / n
    result = {"images": n, "accuracy": round(acc, 3), "unclear": round(unclear, 3),
              "evidence_moves_toward_true_cause": round(sum(moved_right) / max(1, len(moved_right)), 3),
              "confusion": {k: dict(v) for k, v in confusion.items()}, "rows": rows}
    out = ROOT / "evals" / "results"
    (out / "damage_photos.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    labels = list(PAGES) + ["offset_wear_path", "unclear"]
    lines = ["# Damage photos: vision model vs SKF handbook sections", "",
             f"{n} photos extracted from the SKF bearing damage handbook (images only, no captions), labelled "
             "by handbook section. Caveats: section labels are weak (a page can hold an unrelated photo), and "
             "the public handbook may be in the model's training data.", "",
             f"**Accuracy {acc:.0%}** · unclear {unclear:.0%} · evidence moved the belief toward the true "
             f"cause in {result['evidence_moves_toward_true_cause']:.0%} of cases", "",
             "| truth \\ predicted | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for t in PAGES:
        lines.append(f"| {t} | " + " | ".join(str(confusion[t].get(p, 0)) for p in labels) + " |")
    (out / "damage_photos.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))
    print("DAMAGE_PHOTOS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
