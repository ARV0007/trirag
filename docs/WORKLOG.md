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

## Day 2 — Sun 13 Dec 2026 — Manuals, fault graph, search index

Done
- `data/manuals.json` + `scripts/download_manuals.py`: 5 public maintenance documents.
- `ingest/parse.py`: Docling (tables + OCR) -> markdown, tables, page-cited chunks (900).
- `graph/seed.json`: curated core — 3 failure modes, 6 root causes (SKF / ISO 15243), 6 checks
  (EN / HI / Hinglish), 6 fixes, all with page citations.
- `graph/extract.py`: troubleshooting tables -> symptom/cause/remedy via LLM + grounding check.
- `graph/build.py`, `graph/query.py`: Neo4j load, symptom linking, graph walks.
- `retrieval/index.py`, `retrieval/search.py`: BGE-M3 dense + sparse in Qdrant, hand-written RRF,
  reranker. `evals/retrieval_questions.json`: 14 questions x 3 languages.
- `llm.py`: Gemini first, Ollama fallback, disk cache.

Results
- Extraction 97.0% grounded (258 kept / 8 dropped). Retrieval hybrid: EN 93%, HI 79%, Hinglish 79%.

## Day 3 — Sun 13 Dec 2026 — The agent

Done
- `agent/graph.py`: LangGraph agent + `MistriSession` (start / reply).
- `agent/reasoning.py`: belief, Bayes update, information-gain question picker, reply reader
  (Hindi / Hinglish / English, volunteered facts, "don't know").
- `agent/lang.py`: language detection + LLM query rewrite. `agent/compose.py`: answer in the
  user's language + citation check.
- `vibration/model.py`: physics-first verdict with the random forest as second opinion.
- `scripts/chat.py` (CLI + `--demo`), `scripts/eval_agent.py`, `tests/test_agent.py`.

Results
- Retrieval with rewrite: EN 93%, HI 86%, Hinglish 100% hit@5.
- Root cause in top 3: 87% (info gain) vs 80% (fixed order); 30% top-1 with no questions.
- Demo transcripts: `evals/results/demo_conversations.md`. 27 tests passing.

Next (Day 4): nameplate photo -> bearing lookup, Hindi voice (mlx-whisper), live sensor stream +
auto-alert, work-order API, FastAPI, MCP server.
