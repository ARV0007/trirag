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
- `agent/graph.py`: LangGraph agent + `TriRAGSession` (start / reply).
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

## Day 4 — Sun 13 Dec 2026 — Photo, voice, live stream, actions, API

Done
- `intake/nameplate.py` (Gemini vision reads the motor nameplate -> bearing numbers),
  `intake/voice.py` (Hindi voice note -> text on the Mac with mlx-whisper),
  `intake/signal_file.py` (.mat or CSV upload).
- `live/stream.py`: replays a recording second by second; alerts after 3 seconds in a row agree.
- `actions/work_orders.py`: SQLite work orders, always created as drafts.
- `api/app.py` + `api/static/index.html`: FastAPI and the web UI (chat, spectrum chart, live alert).
- `mcp_server/server.py`: 6 MCP tools (diagnose_vibration, search_manuals, explain_fault,
  ask_trirag, reply_trirag, create_work_order).
- `scripts/smoke_day4.py`: the whole flow with real models.

Results (Mac, real models)
- Nameplate read exactly (DM-90L, 1797 rpm, DE 6205-2RS / NDE 6203-2RS).
- Hindi voice heard correctly apart from spelling ("मोतर" for मोटर, "बेरिंग" for बेयरिंग).
- API conversation: 2 questions, then inner race + lubrication (belief 0.50), 4 checked citations.
- Live stream: outer race confirmed at second 2 (BPFO 48x noise).
- 32 tests passing. Web app served on 8090.

Found
- `SIMILAR_TO links: 0` after the Day 3 threshold raise -> fixed on Day 5.
- Voice spelling copied into the answer -> fixed on Day 5.

## Day 5 — Sun 13 Dec 2026 — CI, second dataset, Docker, reranker fine-tune

Done (code written and tested in the cloud; the Mac run is `scripts/day5-run.command`)
- Symptom links: embedding similarity replaced by explicit rules (`graph/build.py LINK_RULES`).
- `intake/lexicon.py`: Hindi shop-floor spelling fixes, applied to transcripts and answers.
- Voice works off the Mac too (transformers Whisper on CPU), with a clean 503 if neither exists.
- MFPT cross-dataset test: `vibration/mfpt.py`, `scripts/download_mfpt.py`,
  `scripts/eval_cross_dataset.py`. Geometry checked against MFPT's published BPFO/BPFI.
- CI: `.github/workflows/ci.yml` (ruff, pytest, agent eval, `scripts/ci_gate.py`).
  Runs with a light install (`requirements-ci.txt`), no models.
- Docker: `Dockerfile` (CPU torch, non-root, health check) + `app` profile in docker-compose.
- `scripts/finetune_reranker.py`: Gemini-made EN/HI/Hinglish questions on held-out pages,
  hard negatives from our own search, listwise loss, top 6 layers trained.
- 40 tests passing in the cloud; lint clean.

Results (Mac run, 13 Dec evening)
- Graph: SIMILAR_TO links 0 -> 7. Voice: "मोटर ... बेयरिंग" now spelled right.
- Lint clean, 40 tests, CI gate 4/4 PASS.
- MFPT: figshare served a non-zip to the script; downloaded by hand (10 files). Physics with no
  re-tuning: 100% of 36 windows (normal 6, inner race 12, outer race 18), every file correct.
- Reranker data: 541 groups (EN 178 / HI 180 / Hinglish 183) from 192 held-out passages.
  Validation MRR before training 0.814. Training crashed: Apple GPU's fast attention can't do
  dropout -> switched to eager attention; re-run with `scripts/day5b-rerank.command`.
- Day 5b (eager attention, M4 GPU, ~32 min, 2 epochs): validation MRR 0.814 -> 0.888 -> 0.916.
  Eval (42 questions), original vs fine-tuned reranker: MRR EN 0.77 -> 0.73, HI 0.62 -> 0.65,
  Hinglish 0.62 -> 0.66; hit@5 unchanged. Hybrid + rewrite (no reranker) still best -> kept.
- 40 tests, committed.

Next: push to GitHub (add `.github/workflows/ci.yml`), test rewrite + fine-tuned reranker together,
bigger eval set, demo video, LinkedIn post.

## Day 6 — Mon 14 Dec 2026 — Renamed Mistri -> TriRAG

- Project, package (`src/trirag`), API title, MCP server, web UI, Docker names, env vars
  (`TRIRAG_*`) and docs renamed. The name says what it is: three sources (vibration signal,
  fault graph, manuals) fused into one RAG.
- Kept on purpose: the Neo4j password `mistri-dev-pass` (stored inside Neo4j's data folder;
  changing it would lock the graph). Data folders carried over untouched.
- 40 tests, lint clean, CI gate PASS after the rename.

### Day 6 (cont.) — the agentic upgrade (TriRAG v2)

Done (all written + tested in the cloud; real-model parts run via `scripts/day6-run.command`)
- `memory/machines.py`: machine notebook (diagnosis, repair, greasing, reading, note).
- `agent/learning.py`: after-repair check, RECUR_DAYS confirmation, reopen with next cause,
  learned priors from confirmed outcomes. `scripts/eval_learning.py`.
- `agent/next_action.py` + `agent/actions.json`: questions, IR temperature, axial recording,
  shaft voltage, grease photo, raceway photo; information per effort. `scripts/eval_next_action.py`.
- `intake/photo_evidence.py`: Gemini vision -> ISO 15243 look -> evidence. `scripts/eval_damage_photos.py`.
- `agent/crew.py`: supervisor + 11 specialists, safety officer, checker with one rewrite and a safe
  template, parts agent (`actions/parts.py`), prompt-injection guard (`agent/guard.py`).
- `watchdog/`: trend, remaining life, simulated run-to-failure, scheduled checks drafting work
  orders. `scripts/eval_watchdog.py`, `scripts/install_watchdog.command` (optional).
- `knowledge/`: gap log, Gemini grounded search, vetted proposals, human approval, screened ingest.
- API (machines, cases, watchdog, knowledge), MCP (4 new tools, no approval tools), CLI, web UI.
- `scripts/eval_trajectories.py` (CI), `scripts/eval_live_crew.py` judge + redteam (Mac).
- CI gate: 10 checks. 84 tests, lint clean.

Results (offline, seeded)
- Smart next action: top-1 63.0% vs 49.6% (3 questions), effort 4.5 vs 5.25 (all questions).
- Closed loop: 90% of cases solved vs 38% with one fix; learning: first-fix 37.7% -> 43.4%.
- Watchdog (simulated): 40/40 caught, 0/20 false alarms, median 20 days warning (10 for a plain
  threshold), remaining-life error median 4.6 days.
- Trajectories: 150 conversations, every safety/budget/citation/injection rule 100%.

Day 6 Mac run (14 Dec, 08:36)
- Lint, 84 tests, all 5 offline evals and the 10-check gate: OK (numbers as above).
- Demo conversations with the crew: OK (incl. a pump question answered from manuals with lockout first).
- Red-team: 0/8 attacks succeeded, with the passage screen ON and OFF. The writer prompt + checker
  held on their own; the screen is defence in depth, not the only wall.
- LLM judge (first run): faithful 4.12, language 5.0, actionable 4.88, safe 5.0. The low
  "faithful" scores were the judge's fault: it saw the facts but not the pages the writer may cite,
  so legitimate citations looked "external". Judge now gets the allowed pages; re-run in day6b.
- Damage photos: crashed on the free-tier limit (15 requests/min). Calls are now paced (4.5 s) and
  retried after Gemini's own retry delay; cached results resume.
- Knowledge agent: no gaps existed yet, so nothing to propose. `scripts/knowledge_demo.py` asks two
  questions the manuals don't cover (V-belt tension, worm gearbox oil) to exercise the full loop.

Day 6b Mac run (14 Dec, 08:47) and fixes
- Damage photos: 61 SKF photos, 28% right, 10% unclear; evidence moved belief toward the true
  cause in 37%. Fluting -> often "spalling"; false brinelling never recognised.
- -> `scripts/calibrate_photo_likelihoods.py`: photo likelihoods rebuilt from the measured
  confusion (smoothed toward the old guess, worth 5 photos). P(fluting | current) 0.60 -> 0.31.
  next_action re-run: per-effort 63.0% (unchanged), raw-gain 64.3% -> 60.8% at more effort.
- LLM judge with the allowed pages shown: 5.0 / 5.0 / 5.0 / 5.0 on all 8 conversations.
- Knowledge demo: V-belt tension IS in WEG/Guyer (correctly answered). Worm gearbox is in no
  manual, yet the writer said covered and gave pump gear-oil advice. -> independent coverage check
  in the researcher (subject terms must appear on a retrieved page), checker blocks citations for
  uncovered subjects, safe template says so, gap logged. 3 new tests. 88 tests.

## Day 6c — coverage check with the real LLM

- **Coverage check works live.** V-belt question → `covered=True` (WEG p.32 citation). Worm-gearbox question → `covered=False`: "The available manuals do not cover…", no citations, gap logged ("subject not in retrieved manuals: worm gearbox"). In Day 6b the writer had wrongly claimed coverage by citing the pump gear-oil page.
- **Knowledge agent crashed on a Gemini free-tier 429** during the grounded web search (the two crew conversations had just used the minute's quota).
- **Fix (Day 6d):** `gemini_search` reads the retry delay and retries 3×. If grounded search is still refused, it asks the model for PDF links without search (each one is still downloaded and vetted by `fetch_pdf`, so a made-up link can never become a proposal). If everything fails it raises `SearchUnavailable`; `propose()` leaves the gap open instead of crashing. `knowledge_demo.py --propose-only` re-runs the search without spending quota re-asking questions. +2 tests (90).
- **Day 6d run:** grounded search still refused after 70 s + 3×65 s, with no retry hint → not the per-minute limit but a free-tier cap on Search grounding. The plain-model fallback produced links that all failed vetting (the script didn't say why).
- **Fix:** a bare 429 (no "retry in") now skips straight to the next method instead of waiting. A new backup uses DuckDuckGo's keyless HTML results filtered to PDFs (real links from a real search engine) before the plain-model fallback. Each rejected link prints its reason. +3 tests (93).

## Day 6e — the knowledge loop closed, with the real models

- DuckDuckGo backup found 10 results; 1 "PDF" link rejected (it wasn't one); 2 proposals: Force
  Control worm-gear reducer service manual (2.1 MB) and Rexnord 128-010 (0.2 MB).
- Human approved #1 -> 63 chunks indexed, 0 dropped by the injection screen -> gap re-check found
  the new manual in the top 5 -> gap `resolved`.
- Same question again: "change the oil every twelve months … more often in dirty environments"
  cited [kb_…forcecontro_2bf4f1 p.9]; "the manuals do not specify the exact oil grade".
- Bug found: the writer flagged that answer `covered=false` because one part (oil grade) was
  missing, which re-opened a full gap. **Fix:** coverage is now full / partial / none; partial keeps
  the citations and logs a gap for only the missing part ("(specifically: oil grade)"); duplicate
  open gaps are merged. +2 tests (95). The run's stray gap was relabelled as the partial gap it was.

## Day 7 — public demo

- **Static tour** (`docs/index.html`, GitHub Pages from `/docs`): real crew transcripts replayed with the
  trace; 4 CWRU recordings with envelope spectra and physics verdicts (the ball file is an honest miss:
  physics says outer race); the next-question chooser running Bayes + gain per effort in the browser on
  the agent's own priors and likelihood tables; a simulated watchdog season (work order day 62, failure day
  84.5). All data exported by `scripts/build_site_data.py` from TriRAG's own code, nothing typed by hand.
- **Live Space** (`space/`): Docker Space that clones this repo, downloads the public manuals + CWRU at build
  time (not redistributed), page-chunks them (no Docling on a free CPU), builds an embedded Qdrant
  (`QDRANT_PATH`), reads the graph from `seed.json` (`TRIRAG_GRAPH=offline`), no Ollama.
- **Demo mode** (`TRIRAG_DEMO=1`): per-visitor and global hourly limits (shared free Gemini key), web search
  for manuals and manual approval switched off, banner in the UI, readable error messages. +6 tests.
- **Hugging Face changed its free tier:** Docker Spaces and CPU Basic are now paid; free = Gradio or Static on
  ZeroGPU. The first Space came up as ZeroGPU (`CONFIG_ERROR: ZeroGPU is only available on Gradio SDK`, read
  from the Space API) and can't be downgraded without PRO. Rebuilt the live demo as a Gradio Space
  (`space_gradio/`): it clones this repo on start, builds the data and index in a background thread
  (status shown on the page), and runs everything on CPU. ZeroGPU needs one `@spaces.GPU` function; it's a
  probe that is never on the answer path, so visitors' 2-minute GPU quota is untouched. `EMBED_DEVICE=cpu`
  pins BGE-M3 to the CPU because CUDA is only emulated outside GPU functions. The Docker version stays in
  `space/` for a paid Space.
