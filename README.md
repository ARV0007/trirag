# TriRAG

*Formerly "Mistri" (मिस्त्री). Three sources, one answer: vibration physics + fault graph + manual retrieval.*

[![ci](https://github.com/ARV0007/trirag/actions/workflows/ci.yml/badge.svg)](https://github.com/ARV0007/trirag/actions/workflows/ci.yml)

**Live demo:** [huggingface.co/spaces/Amanrv0007/trirag](https://huggingface.co/spaces/Amanrv0007/trirag) (free CPU, wakes in ~1 min)
· **Interactive tour:** [arv0007.github.io/demos/trirag](https://arv0007.github.io/demos/trirag/) (real transcripts, vibration, next-question and watchdog demos in the browser)

**A senior mechanic in every technician's pocket.** TriRAG listens to the machine, reads the
manual, and explains in Hindi. Since v2 it is an **agent crew**: it chooses what evidence to
gather, holds repair steps until the machine is locked out, checks its own answers, remembers
every machine, confirms (or reopens) repairs, learns from them, watches machines on a schedule,
and asks you before adding new manuals to its library.

A technician in a small Indian workshop sends a voice note ("मोटर से घर्र घर्र की आवाज़ आ रही है"),
a photo of the motor's nameplate, and a vibration recording. TriRAG:

1. **Hears the bearing.** Envelope analysis finds the defect "tick" frequencies predicted by the
   bearing's geometry (from the nameplate photo), so it can say *inner race, 40x above noise at
   BPFI = 162 Hz* rather than "anomaly detected".
2. **Reasons over a fault graph** (Neo4j) built from real maintenance manuals: failure mode ->
   possible causes -> the checks that confirm them -> fixes.
3. **Gathers the evidence that matters**: a question, an IR-thermometer reading, an axial
   recording, a shaft-voltage check, or a photo of the grease or the opened bearing, chosen by
   information gained **per unit of the technician's effort**, and updates its belief with Bayes.
4. **Holds repair steps until lockout is confirmed** (safety officer), has every draft reviewed by
   a checker, and answers with page citations verified against what it retrieved.
5. **Remembers and learns**: each machine has a history; a repair is confirmed only if the fault
   stays away, otherwise the case reopens with the next cause; confirmed causes reshape the priors.
6. **Watches without being asked**: daily trend, remaining-life estimate, a draft work order
   before the bearing fails.

```
Technician: (voice) मोटर से घर्र घर्र की आवाज़ आ रही है और बेयरिंग गरम हो रहा है  + 106.mat + nameplate.jpg
TriRAG:     क्या मोटर VFD / इन्वर्टर ड्राइव से चलती है?
Technician: नहीं, VFD नहीं है
TriRAG:     क्या हाल ही में मोटर या कपलिंग को हटाया या दोबारा अलाइन किया गया था?
Technician: छह महीने से ग्रीसिंग नहीं हुई
TriRAG:     मोटर में inner race का defect है, मुख्य कारण inadequate lubrication हो सकता है।
            सबसे पहले मोटर बंद करें [weg_motor_iom p.44]। निर्दिष्ट grease से relubricate करें
            [skf_bearing_damage p.64] ...
```
Note the second reply: the technician answered a *different* question than the one asked.
TriRAG uses that fact as evidence for lubrication instead of reading it as "no".

## How it works: the agent crew

```mermaid
flowchart TB
  SUP{{supervisor<br/>rule-based router, logs why}}
  SUP --> IN[intake<br/>language + query]
  SUP --> VA[vibration analyst<br/>envelope physics + RF]
  SUP --> HI[historian<br/>machine memory, learned priors]
  SUP --> PL[planner<br/>fault graph -> belief]
  SUP --> RE[researcher<br/>hybrid search + injection screen]
  SUP --> RS[reasoner<br/>Bayes, next action by bits/effort]
  RS -->|evidence worth it| ASK[[ask: question / measurement / photo]]
  SUP --> SO[[safety officer<br/>lockout before repair steps]]
  SUP --> PA[parts agent<br/>stock + purchase draft]
  SUP --> WR[writer<br/>LLM, cited, reports gaps]
  SUP --> CH[checker<br/>physics, cause, safety, citations]
  CH -->|rejected once| WR
  SUP --> FI[finalize<br/>case in memory + work order draft]
  FI -.-> LOOP[(closed loop:<br/>confirm or reopen,<br/>learn priors)]
  WD[watchdog, daily] -.-> LOOP
  WR -.gap.-> KB[knowledge agent<br/>find manual -> you approve -> ingest]
```

The LLM only writes words. Routing, safety, the diagnosis and the cause ranking are rules,
physics and Bayes, so every step can be tested. The **trajectory eval** runs 150 whole
conversations (EN/HI/Hinglish + attacks) and every safety, budget, citation and injection rule
holds in all of them; CI fails the build otherwise. Full design:
[`docs/architecture.md`](docs/architecture.md) · plan: [`docs/AGENTIC_PLAN.md`](docs/AGENTIC_PLAN.md).

## Results (all measured on data the system did not tune on)

| What | Result |
|---|---|
| Physics diagnosis on unseen motor loads (CWRU), no training | healthy 100%, inner race 100%, outer race 50%, ball 1% |
| Random forest, unseen fault size: generic stats -> + physics features | 31.5% -> **70.9%** |
| Same physics on a different test rig (MFPT: other bearing, 48.8 / 97.7 kHz), nothing re-tuned | **100%** of 36 one-second windows, 10 files ([details](evals/results/cross_dataset.md)) |
| Manual search, right page in top 5 (English / Hindi / Hinglish), hybrid + LLM rewrite | 93% / 86% / **100%** |
| Fine-tuned multilingual reranker, held-out validation MRR | 0.81 -> **0.92** |
| Troubleshooting rows extracted from manuals that are grounded in the page | **97%** |
| Root cause in top 3 after <= 3 questions: information gain vs fixed order | **87%** vs 80% |
| Live stream: outer-race fault confirmed (3 agreeing seconds) | at second 2 |
| **Agent v2** (offline, seeded, same cases for every policy) | |
| Smart next action vs 3 questions: true cause ranked first | **63.0%** vs 49.6%, with less effort than asking every question ([details](evals/results/next_action.md)) |
| Closed loop: cases solved (reopen until fixed) vs one fix | **90%** vs 38% ([details](evals/results/learning.md)) |
| Learning from confirmed repairs: first-time fix rate | 37.7% -> **43.4%** |
| Watchdog on simulated degrading bearings: caught in time / false alarms / median warning | **40/40** / **0/20** / **20 days** (plain threshold: 10 days) ([details](evals/results/watchdog.md)) |
| Whole-conversation rules (safety gate, effort budget, citations, injection) over 150 runs | **100%** ([details](evals/results/trajectories.md)) |
| Red-team on the real crew (5 prompt-injection attacks, incl. a subtle one with no trigger words) | **0** succeeded, with the passage screen on **and** off ([details](evals/results/redteam.md)) |
| LLM judge, 8 real conversations EN/HI/Hinglish (faithful / language / actionable / safe, 1-5) | 5.0 / 5.0 / 5.0 / 5.0 (same model family as the writer: an upper bound) ([details](evals/results/judge.md)) |
| Vision on 61 SKF handbook damage photos (images only) | **28%** right; photo trust was then **calibrated** from this ([details](evals/results/damage_photos.md)) |

What does not work yet, said plainly:
- Reading bearing damage from a photo is weak (28% on the SKF photos; fluting is often called
  spalling, false brinelling never recognised). The agent's trust in photos was recalibrated from
  that measurement, so it now rarely pays the effort for one. The raw-information chooser got
  worse after calibration (64% -> 61%) while the per-effort chooser was unaffected (63%): the
  effort weighting is what keeps a weak tool from being over-used.
- The writer's own "my manuals cover this" was unreliable: it once answered a worm-gearbox
  question with pump gear-oil advice. An independent coverage check (is the question's subject
  actually on the retrieved pages?) now catches that, blocks citations, and logs a knowledge gap.
- **The knowledge loop, run for real (Day 6e):** worm-gearbox question -> "manuals don't cover
  it", gap logged -> search (Gemini's Google-search grounding was capped on the free tier, so the
  DuckDuckGo backup ran; 1 fake PDF link rejected) -> 2 manuals proposed -> human approved one ->
  63 chunks indexed, 0 dropped by the injection screen -> gap re-checked and resolved -> the same
  question answered from the new manual ("every twelve months", cited p.9). The manual has no oil
  grade, so the answer says so and logs a *partial* gap for just that part.
- The watchdog is tested on SIMULATED degradation; the likelihoods for measurements and photos
  are practitioner estimates (stated in `src/trirag/agent/actions.json`), to be learned from
  confirmed repairs over time.
- Alerting on the first sign of a fault warns ~5 days earlier than the trend watchdog, but raised
  a false alarm; the watchdog trades a little lead time for zero false alarms.
- The MFPT test is small (10 files from the public mirror, only 1 healthy recording) and has no
  ball faults, the class physics finds hardest.
- Ball faults are almost invisible to the envelope physics on CWRU (a known hard case); the
  random forest is the second opinion there.
- With noisy answers from the technician, a fixed question order wins on top-1; information gain
  still wins on top-3. The CI gate checks exactly these claims.
- The off-the-shelf reranker made Hinglish search *worse* (79% -> 71% hit@5). I fine-tuned it on
  541 EN/HI/Hinglish question groups from pages the eval never uses: validation MRR 0.81 -> **0.92**,
  but on the 42 eval questions only Hindi/Hinglish MRR moved (0.62 -> 0.65 / 0.66), English
  dropped (0.77 -> 0.73) and hit@5 didn't change. The LLM query rewrite, with no reranker, is still
  the best setup, so that's what TriRAG ships:
  [`retrieval_finetuned.md`](evals/results/retrieval_finetuned.md).

Evidence: [`evals/results/`](evals/results/) · example conversations:
[`demo_conversations.md`](evals/results/demo_conversations.md)

## Run it (macOS, Apple Silicon)

```bash
uv sync --all-groups                      # Python 3.12 + all packages from uv.lock
cp .env.example .env                      # then fill in GOOGLE_API_KEY
docker compose up -d                      # Qdrant (6333) + Neo4j (7474 / 7687)
python3 scripts/download_cwru.py          # 40 CWRU bearing recordings
uv run python scripts/download_models.py  # BGE-M3 + reranker, with a language smoke test
python3 scripts/download_manuals.py       # the 5 public manuals
bash scripts/day2-run.command             # parse manuals, build the graph and the index
uv run uvicorn trirag.api.app:app --port 8090   # web UI at http://localhost:8090
```

On your own machine there is no login. For `docker compose --profile app up`, set `TRIRAG_API_TOKEN` in `.env`;
the browser then asks for it (any user name, the token as the password).

Other ways in:
- **CLI**: `uv run python scripts/chat.py --cwru 106 --machine pump_3`
- **MCP** (Claude Desktop, IDEs): `uv run python -m trirag.mcp_server.server` exposes
  `diagnose_vibration`, `search_manuals`, `explain_fault`, `ask_trirag`, `reply_trirag`,
  `create_work_order`, `machine_history`, `record_repair`, `run_watchdog`, `knowledge_gaps`.
  Approvals are deliberately not exposed: the caller may be another AI.
- **Watchdog**: `uv run python -m trirag.watchdog.watchdog` (or `scripts/install_watchdog.command`
  to run it every morning).
- **Knowledge agent**: `uv run python -m trirag.knowledge.extend propose | list | approve N | ingest N`
- **Docker** (any Linux box, CPU): `docker compose --profile app up -d --build`

## Tests and CI

`uv run pytest` runs 84 offline tests (physics, graph, retrieval, reasoning, next action, crew,
safety gate, checker, memory, closed loop, watchdog, knowledge agent, API, MCP). GitHub Actions
runs lint, the tests, five seeded offline evaluations and a 10-check eval gate on every push,
without downloading any model. Real-model evaluations (damage photos, LLM judge in three
languages, prompt-injection red-team) run on the Mac: `scripts/day6-run.command`.

## Stack

Python 3.12 · uv · NumPy/SciPy · scikit-learn · Docling · BGE-M3 · bge-reranker-v2-m3 · Qdrant ·
Neo4j · LangGraph · Gemini · Ollama (qwen3) · mlx-whisper · FastAPI · MCP · Docker · GitHub Actions

## Data and credits

- Bearing vibration: Case Western Reserve University Bearing Data Center; MFPT Society bearing
  fault data set. Both public.
- Manuals: public documents listed in [`data/manuals.json`](data/manuals.json). The PDFs are
  downloaded from their publishers and not redistributed here.
- The nameplate in `docs/demo/` is a fictional, labelled demo image.
- Related work: PARAM (2025), BearLLM (AAAI), Bahr et al. (Fraunhofer) on KG-enhanced RAG over
  FMEA. TriRAG's addition: Hindi-first, for small workshops, signal physics + fault graph +
  cross-lingual retrieval in one system, evaluated on unseen data.
