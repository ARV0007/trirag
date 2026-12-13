# Work log

## Day 0 — Sun 13 Dec 2026 — Environment

Done
- Created the project skeleton: `pyproject.toml`, `uv.lock`, `docker-compose.yml`, `.env.example`,
  `.gitignore`, package folders, docs.
- Wrote `scripts/check_env.sh`, `scripts/download_cwru.py`, `scripts/download_models.py`.
- Wrote the design: `docs/architecture.md`.

- Ran `scripts/day0-setup.command` on the Mac: git init + commit, uv sync, .env (Gemini key
  copied from ForgeFlow), Qdrant + Neo4j up, 37/40 CWRU files, qwen3:8b, BGE-M3 + reranker with
  passing language smoke test.

## Day 1 — Sun 13 Dec 2026 — Vibration brain

Done
- `vibration/bearings.py`: geometry -> BPFO/BPFI/BSF/FTF; `bearing_catalog.json` (6205, 6203).
- `vibration/loader.py`: CWRU loader, 48k->12k fix for normal files, RPM handling, windows.
- `vibration/envelope.py`: band picked by kurtosis, Hilbert envelope, envelope spectrum.
- `vibration/diagnose.py`: SNR at defect harmonics -> label, confidence, evidence, explain().
- `vibration/features.py`: stats + physics features for the ML comparison.
- `scripts/eval_vibration.py`: physics eval (threshold tuned on 0 HP only) + random forest
  (leave-one-load-out, leave-one-size-out). Report: `evals/results/vibration_day1.md`.
- `scripts/diagnose_file.py`: diagnose one CWRU file and print the reasoning.
- `tests/test_vibration.py`: 6 tests (published multipliers, synthetic impacts, noise).

Results
- Physics: inner race 100%, normal 100%, outer race 50%, ball 1% (on unseen loads).
- Random forest, unseen load: 92.3% -> 96.4% with physics features.
- Random forest, unseen fault size: 31.5% -> 70.9% with physics features.

Open
- Re-download CWRU 235-237.
- Second dataset for cross-dataset test (MFPT / Paderborn).

Next (Day 2): manuals -> Docling -> fault graph (Neo4j) + BGE-M3 hybrid index (Qdrant).
