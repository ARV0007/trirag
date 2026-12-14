# Notes

## Day 0 — Sun 13 Dec 2026

- Project chosen after comparing TriRAG, Kadam (knee-rehab coach), Chaukas (scam-call shield) and
  Surya (rooftop solar). TriRAG scored highest on uniqueness, data, evals and personal fit
  (mechanical B.Tech + signals background).
- Lives at `~/Documents/Coding/trirag`, next to forgeflow and transakt.
- Stack: Python 3.12 via uv, Qdrant + Neo4j in Docker, BGE-M3 + bge-reranker-v2-m3 local,
  Gemini for vision and Hindi, Ollama for offline steps, LangGraph for the agent.
- Ports: Qdrant 6333/6334, Neo4j 7474/7687, API 8090.
- Dependency set resolves cleanly: 203 packages in `uv.lock` (torch 2.15, transformers 5.27,
  FlagEmbedding 1.4.2, docling 2.158, langgraph 1.3).
- CWRU file links: `https://engineering.case.edu/sites/default/files/<N>.mat`. Nominal speeds:
  0 HP 1797 rpm, 1 HP 1772, 2 HP 1750, 3 HP 1730.
- To verify on Day 1: sampling rate of the normal-baseline files vs the 12k fault files.

## Day 1 — Sun 13 Dec 2026 (pulled forward)

- Setup script finished on the Mac: uv sync OK, Qdrant + Neo4j up (HTTP 200), qwen3:8b pulled
  (16 GB M4), BGE-M3 + reranker loaded, Hindi/Hinglish/English smoke test all OK.
- CWRU: 37/40 recordings downloaded. 235, 236, 237 (outer race 0.021 in, 1-3 HP) failed with
  server 503 / cut-off transfers. Re-run `python3 scripts/download_cwru.py` later; it skips
  finished files.
- **Gotcha: normal-baseline files (97-100) are 48 kHz, fault files are 12 kHz.** Proven by
  sub-harmonics: read at 12 kHz, normal files show peaks at 1/4, 2/4, 3/4 of shaft speed (SNR
  10-30), fault files do not (SNR ~1-2). Loader resamples them 48k -> 12k.
- Other file quirks: 99.mat also contains 98's channels; not every file has an RPM variable.
- Bearing 6205 multipliers from geometry match CWRU's published values exactly
  (BPFI 5.4152, BPFO 3.5848, BSF 4.7135 [2x convention], FTF 0.3983).
- Physics diagnosis: inner race 100%, normal 100%, outer race 50% (0.014 in outer-race files
  look almost healthy in the envelope), ball 1%. Ball faults are a known weak spot of envelope
  analysis on CWRU; extra evidence (1x spin, cage sidebands) did not separate them either.
- ML: random forest, leave-one-load-out 92.3% (stats) -> 96.4% (stats + physics).
  Leave-one-fault-size-out 31.5% -> 70.9%: **physics features more than double accuracy on a
  fault size the model never saw.** This is the headline result for the README.
- Design consequence for the agent: physics is trusted for race faults; when physics is
  unsure (ball faults, weak outer-race), the agent should use the ML vote + ask a follow-up
  question rather than say "healthy" with confidence.

## Day 2 — Sun 13 Dec 2026 — Manuals, fault graph, search index

- Corpus (data/manuals.json, PDFs gitignored): SKF bearing damage & failure analysis (106 pp),
  WEG M-line motor IOM (59 pp), Guyer water-system pumps O&M (57 pp, troubleshooting tables are
  scanned images -> OCR), Crane pump troubleshooting guide (3 pp), centrifugal pump basics (31 pp).
  SKF's skf.com link 404'd; the SKF media-hub copy works.
- My workspace cannot reach these sites or Hugging Face: downloads, Docling and all model work
  run on the Mac via scripts/*.command; logs come back through logs/.
- Docling: 900 chunks, 60 tables, ~10 min total on the M4 (SKF and WEG ~3.5 min each).
- Extraction: 258 cause rows kept, 8 dropped by the grounding check (97.0% grounded). All 8
  drops were on Crane p1, where the LLM merged the remedy into the cause text.
- Graph: 300+ nodes (145 Cause, 79 Fix, 61 Symptom...), 253 POSSIBLE_CAUSE edges.
- Bug found: SIMILAR_TO linked "Bearing running hot" to "Stator winding becomes very hot"
  (cosine 0.72, both about heat). Fix: threshold 0.78 + must share a key term (bearing, noise...).
- Retrieval: sparse (keyword) search scores 0% on Hindi — the words simply don't occur in English
  manuals; dense handles cross-lingual. Hybrid best overall. Reranker did not help here (slightly
  lower MRR) — worth revisiting with a fine-tuned reranker.

## Day 3 — Sun 13 Dec 2026 — The agent

- LangGraph: intake -> diagnose -> plan -> retrieve -> decide -> ask | answer; follow-ups enter
  at absorb. State is a plain dict, tools injectable (tests run with fakes).
- Query rewrite (LLM -> English query, RRF-merged with the original): Hinglish hit@5 79% -> 100%,
  Hindi 79% -> 86%, English MRR 0.82 -> 0.86. Biggest single retrieval win so far.
- Question picking: with equally reliable questions, information gain == "ask the most common
  cause first". Gave each check a stated reliability (VFD question 0.95/0.10, greasing date
  0.70/0.35...). Then info gain: top-3 87% vs fixed order 80% vs random 84%; top-1 ~50%.
  With very noisy answers fixed order wins slightly on top-1. Limit = answer reliability.
- Also tried "maximise expected top posterior": slightly better top-1 with 4 questions, worse
  top-3. Kept entropy.
- Demo conversations (real models) exposed 3 bugs, all fixed + tested:
  1. volunteered facts ("6 mahine se greasing nahi hui" when asked about alignment) were read as a
     "no" to the asked question -> now used as evidence for the topic actually mentioned
  2. "pata nahi" counted as "no" -> now no evidence
  3. citations like [doc p.1, p.2] skipped the checker -> now checked page by page

## Day 4 — Sun 13 Dec 2026 — Photo, voice, live stream, actions, API

- Nameplate: Gemini vision returns JSON (maker, model, kW, rpm, bearings). The demo plate is a
  fictional "DEMO MOTOR CO." image so no real brand is copied.
- Voice: `say -v Lekha` made a Hindi test clip; whisper-large-v3-turbo on MLX heard it right,
  but spelled borrowed words by sound. The LLM then repeated "मोतर" in the answer.
- Live stream: alert only after 3 agreeing seconds. One noisy second should not page anyone.
- Work orders are drafts. A human approves; the agent never sends anything by itself.
- MCP SDK 2.x renamed FastMCP -> `MCPServer` (`mcp.server.mcpserver`).
- Bug: work order read before commit -> KeyError. Commit first, then read back.
- Graph rebuild printed `SIMILAR_TO links: 0`: the Day 3 threshold (0.78 + key term) was too
  strict. Seed symptoms were cut off from the manual layer.

## Day 5 — Sun 13 Dec 2026 — CI, second dataset, Docker, reranker

- Symptom links: six seed symptoms do not need a similarity model. Two readable regex rules
  ("noise|vibrat" minus "humming"; "bearing|overheats and seizes") link them to 7 manual
  symptoms. Unit test proves "stator winding very hot" is NOT linked to "bearing running hot".
- Spelling lexicon: 8 entries. Devanagari has no `\b`, so whole word forms are matched.
- MFPT: 8 rollers, 0.235 in / 1.245 in, 0 deg. At 25 Hz shaft speed the formula gives
  BPFO 81.125 Hz and BPFI 118.875 Hz, exactly what MFPT publishes. Sample rates 97,656 and
  48,828 Hz (CWRU was 12,000). Nothing re-tuned: same threshold 1.3.
- mfpt.org now redirects to ASNT; the data comes from a public figshare mirror.
- CI must not download torch/BGE-M3 (GBs). The unit tests never need them, so CI installs a
  light list. ruff's newer default rules flagged 41 style items; pinned to E/F/I and ignored
  E501 (long Hindi strings). Renamed variables called `l`.
- CI gate checks the published claims: questions beat no questions; info-gain top-3 beats fixed
  order with a perfect technician and ties-or-beats with an 80% one.
  Honest note: with noisy answers (80%, 60%) fixed order wins on top-1.
- Docker: default Linux torch wheel ships CUDA (~2.5 GB). Installing the CPU wheel first keeps
  the image smaller. Editable install so `data/` is found next to `src/`.
- Reranker: off-the-shelf it made Hinglish worse (79% -> 71%). Fine-tune design:
  questions are generated only for pages the eval never uses, negatives never come from eval
  pages, validation split by chunk, and the model is kept only if validation MRR improves.

- Day 5 run: MFPT physics 100% (36/36 windows, 10 files) with zero re-tuning. Small set, no ball
  faults, but a different bearing and 4-8x higher sample rates: the physics transfers.
- Python buffers print output when piped into `tee`; the screen looked frozen for 10 minutes.
  `PYTHONUNBUFFERED=1` in the runner fixes it.
- `scaled_dot_product_attention` on MPS raises NotImplementedError with dropout during training.
  `attn_implementation="eager"` avoids it (slower, but works).
- Reranker validation MRR before fine-tuning: 0.814 on 79 held-out groups.
- Reranker fine-tune result: big jump on held-out passages (0.81 -> 0.92 MRR) but small, mixed
  change on the real eval. Why: the training questions are Gemini-made and "look like" their
  passage; real technician questions are vaguer. Also 42 questions is tiny: 0.03 MRR is about one
  question moving one rank. Lesson: a validation set built the same way as the training set
  flatters the model. Hybrid + rewrite (no reranker) stays the shipped path.
- Untested combination: rewrite + fine-tuned reranker. Next experiment.

## Day 6 — Mon 14 Dec 2026 — Rename to TriRAG

- A rename touches more than code: package folder, imports, uv.lock, Docker container + project
  names, env var names, the saved model folder name, the web page title, the MCP tool names
  (`ask_trirag`, `reply_trirag`).
- Things that must NOT change: secrets stored inside a database's data (Neo4j password), and
  data folders (bind mounts) — they're just moved with the project.
- Old containers (`mistri-qdrant`, `mistri-neo4j`) must be removed before starting the new ones,
  or the ports clash. The `.venv` stores absolute paths, so it's rebuilt after moving the folder.

## Day 6 — the agentic upgrade

- Common random numbers matter: the first learning run gave noise (each policy saw different
  cases). Same cases + same answers + 20 seeds -> a clean comparison.
- Learning saturates fast: prior strength 10 means ~10-20 confirmed repairs move the priors; the
  ceiling after that is the technician's answer quality, not the priors.
- A replaced bearing always "fixes" the vibration. Root-cause confirmation has to come from time
  (no recurrence for 90 days). That's why the watchdog runs the closed-loop review.
- Next action: smart_gain (raw bits) and smart_per_effort give similar top-1; per-effort spends a
  little less and keeps top-3 higher. Both beat questions-only by ~13 points.
- Simulated defects: my first jitter (2 ms on a 9 ms period) destroyed the periodicity, so
  nothing was ever detected. Real slip is ~1-2%. Detection starts ~1.7x noise amplitude,
  alarm (score 2.6) ~3.5x.
- Watchdog trade-off: alert-on-first-detection warns 5 days earlier but raised 1 false alarm on 20
  healthy machines; the trend needs consistent growth, so 0 false alarms.
- Two default-argument bugs: `def f(db=DB)` freezes the path at import, so tests couldn't redirect
  it (and the knowledge agent ignored the configured manifest). Fixed: resolve at call time.
- A test hung forever: my helper re-asked the lockout question while the fake technician kept
  saying "no". Every test loop now has a hard stop.
- `.github/` can't be written by remote tools: the CI workflow file is sent separately.
- An LLM's self-report ("covered: true") is not evidence. Check claims against something outside
  the LLM: here, do the question's subject words appear on a retrieved page?
- Measure a tool, then trust it accordingly: the photo likelihoods were a guess (0.45-0.60 on the
  diagonal); measured vision accuracy was 28%. Calibrating with a Dirichlet-style mix (data +
  guess worth 5 photos) keeps small classes (2 adhesive-wear photos) from swinging wildly.

## Day 6e notes
- Free-tier Gemini: Google-search grounding can be capped separately from normal calls; a 429 with
  no "retry in" hint means waiting won't help -> move to the next search method.
- Never trust a link because of where it came from; trust it because you downloaded it and it is
  really a PDF, and because a human approved it.
- "Partly answered" is a real state. Forcing it into yes/no either hides the gap or throws away a
  good answer.
