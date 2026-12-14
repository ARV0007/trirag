# TriRAG — Architecture & Design

> A senior mechanic in every technician's pocket. It listens to the machine, reads the manual,
> and explains in Hindi.

Status: Day 3 done (13 Dec 2026). Vibration brain, manuals + fault graph + hybrid index, and the
LangGraph agent are built and evaluated (`evals/results/`). Next: photo, voice, live stream, API.

---

## 1. The problem in one paragraph

Small Indian factories (MSMEs) run motors, pumps, fans and compressors every day. When one starts
making a strange noise, the technician on shift usually speaks Hindi or Hinglish, the manuals are
in English, and the one senior mechanic who "just knew" has retired. Large plants buy predictive
maintenance platforms; small workshops get nothing. TriRAG is the open, Hindi-first, voice-friendly
version: give it the machine's vibration data, a photo of the nameplate and a complaint in your own
words, and it tells you what is failing, why, and how to fix it, with every step traced to a manual
page.

## 2. What one session looks like

1. Technician says or types: "motor se ghar-ghar awaaz aa rahi hai".
2. Uploads the vibration recording and a photo of the motor nameplate.
3. TriRAG reads the nameplate, finds the bearing number (for example 6205), looks that bearing up to
   get its geometry, and calculates the bearing's defect frequencies.
4. It runs envelope analysis on the vibration signal and finds energy at the inner-race frequency:
   inner-race defect.
5. It walks the fault graph: inner-race defect -> likely causes (lubrication, misalignment, overload).
6. It asks the one follow-up question that best separates the remaining causes:
   "Pichhle 3 mahine mein greasing hui thi?"
7. It answers in Hindi: what is wrong, the repair steps, the manual page and diagram, the spare part.
   Optionally raises a work order.

## 3. System map

```
  Technician (Hindi / Hinglish / English, text or voice)
        |            |                    |
     voice        nameplate photo     vibration file / live stream
   (Whisper)     (Gemini vision)            |
        \            |                      |
         v           v                      v
   +----------------------------------------------------------+
   |                 LangGraph agent ("the trirag")           |
   |  intake -> diagnose -> retrieve -> enough? -> ask/answer |
   +----------------------------------------------------------+
     |              |                  |               |
     v              v                  v               v
  Vibration     Fault graph        Manual search     Actions
  brain         (Neo4j)            (Qdrant)          (work order API,
  FFT, envelope Machine->Part->    BGE-M3 dense +     spare-part request)
  fault freqs   Fault->Cause->Fix  sparse, RRF merge,
                                   reranker
        \             |                 /
         v            v                v
        Answer composer: Hindi/English, citations, physics check
                         |
                 FastAPI (port 8090)  +  MCP server  +  web UI
```

## 4. Components

### 4.1 Vibration brain (`src/trirag/vibration/`)
- Input: a vibration recording (CWRU `.mat` files for development; CSV for the live stream).
- Steps: load signal -> remove the mean -> band-pass around the bearing's resonance -> envelope
  (Hilbert transform) -> spectrum of the envelope -> look for peaks at the bearing defect
  frequencies and their harmonics.
- Bearing defect frequencies come from geometry (number of balls, ball diameter, pitch diameter,
  contact angle) and shaft speed. Geometry is *retrieved*, not hard-coded: this is the
  "retrieval feeds the physics" idea.
- Output: a diagnosis object with the fault type, confidence, the evidence (which peaks, how strong)
  and a spectrum plot.
- Comparison: a small classic ML classifier on the same features, to show where physics alone is
  enough and where it is not.
- Day 1 results (unseen data): physics alone catches 100% of inner-race and normal windows and
  50% of outer-race; ball faults are the known weak spot. A random forest using stats + physics
  features reaches 96.4% on an unseen motor load and 70.9% on an unseen fault size, against
  92.3% and 31.5% without the physics features.
- How the agent uses it: physics verdict when its evidence is strong; ML vote plus a follow-up
  question when physics is unsure.

### 4.2 Document ingestion (`src/trirag/ingest/`)
- Public maintenance documents: a bearing maintenance handbook, a centrifugal pump manual with a
  "Trouble / Possible cause / Remedy" table, a motor maintenance manual, and bearing catalogue pages.
- Docling parses PDFs and keeps tables as tables. Text is split by section; every chunk keeps
  document, section, page and table id so answers can cite them.

### 4.3 Fault graph (`src/trirag/graph/`, Neo4j)
Nodes:
- `Machine` (motor, centrifugal pump), `Component` (bearing 6205, impeller, seal),
  `FailureMode` (inner-race defect, cavitation), `Symptom` (vibration at BPFI, noise, heat),
  `Cause` (poor lubrication, misalignment), `Check` (a question or test), `Fix` (procedure),
  `SparePart`, `Source` (document + page).

Relationships:
- `(Machine)-[:HAS_COMPONENT]->(Component)`
- `(Component)-[:CAN_FAIL_AS]->(FailureMode)`
- `(FailureMode)-[:SHOWS]->(Symptom)`
- `(FailureMode)-[:CAUSED_BY]->(Cause)`
- `(Cause)-[:CONFIRMED_BY]->(Check)`
- `(FailureMode)-[:FIXED_BY]->(Fix)` and `(Fix)-[:NEEDS]->(SparePart)`
- every node and edge `-[:FROM]->(Source)` so the graph is citable

As built (Day 2): seed layer `(FailureMode)-[:CAUSED_BY {prior}]->(Cause)-[:CONFIRMED_BY]->(Check)`,
`(Cause)-[:REMEDY]->(Fix)`; manual layer `(Machine)-[:HAS_SYMPTOM]->(Symptom)-[:POSSIBLE_CAUSE]->(Cause)-[:REMEDY]->(Fix)`;
the two joined by `(Symptom)-[:SIMILAR_TO]->(Symptom)` (BGE-M3 >= 0.78 and a shared key term).
Checks carry their reliability (tp, fp) used by the question picker.

How it is built: troubleshooting tables become edges almost directly (row = symptom, cells = causes
and remedies). The LLM is only used to normalise wording and label edge types, not to invent facts.
FMEA-style structure (failure mode -> effect -> cause -> action) is the industry standard this
follows.

### 4.4 Manual search (`src/trirag/retrieval/`, Qdrant)
- BGE-M3 gives each chunk a dense vector (meaning) and a sparse vector (important words). Both are
  stored in one Qdrant collection.
- A query runs both searches, merges the ranked lists with Reciprocal Rank Fusion (RRF, written by
  hand), then a multilingual reranker (bge-reranker-v2-m3) re-orders the top candidates.
- Graph expansion: the top chunks point to graph nodes; TriRAG follows 1-2 hops to pull in linked
  causes, checks and fixes that plain similarity search would miss.

### 4.5 The agent (`src/trirag/agent/`, LangGraph)
Day 3 results: query rewrite lifts Hinglish retrieval to 100% hit@5; the information-gain picker
puts the true cause in the top 3 in 87% of simulated conversations (fixed order 80%).

Nodes: `intake` (language, voice, photo, signal) -> `diagnose` (vibration brain) -> `retrieve`
(hybrid + graph) -> `sufficient?` -> either `ask` (pick the follow-up question with the highest
information gain over the remaining candidate causes) or `answer`.
Guards:
- Physics check: if the text-based reasoning disagrees with the signal evidence, say "not sure" and
  ask, rather than guessing.
- Citation check: every repair step must point at a retrieved chunk or graph source.
- The LLM never does arithmetic; frequencies and scores are computed in Python.

### 4.6 Language and voice
- Questions in Hindi, Hinglish or English. BGE-M3 retrieves English pages directly from Hindi
  queries (no translation step); a translate-first baseline is kept for comparison.
- Answers in the user's language. Technical words stay in English where workshops use them
  ("bearing", "grease").
- Voice: mlx-whisper on the Mac (Apple Silicon) turns speech into text; on Linux / Docker the
  same Whisper model runs on CPU through transformers. A small lexicon (`intake/lexicon.py`)
  fixes shop-floor spellings (मोतर -> मोटर) in transcripts and answers.

### 4.7 Live stream and actions
- `live/stream.py` replays a recording second by second as if from a sensor; each second is
  diagnosed and an alert fires after 3 consecutive seconds agree (SSE to the UI).
- `actions/work_orders.py`: SQLite work orders (fault, cause, steps, parts, cited pages), always
  created as **drafts**; a person approves them.

### 4.8 Interfaces
- FastAPI on port 8090.
- MCP server (MCP SDK 2.x `MCPServer`) exposing `diagnose_vibration`, `search_manuals`,
  `explain_fault`, `ask_trirag`, `reply_trirag`, `create_work_order`.
- Docker: `Dockerfile` + `docker compose --profile app up` (CPU torch, non-root, health check).
- Web UI: chat, the envelope spectrum with defect-frequency lines drawn on it, and the graph path the
  agent walked.

## 4.9 v2: the agent crew (Day 6)

`agent/crew.py` replaces the single pipeline with a **supervisor and specialists** (LangGraph).
The supervisor is a deterministic router: each hand-off is a readable rule, logged with its reason.

| Specialist | Job | Module |
|---|---|---|
| intake | language, English query | `agent/lang.py` |
| vibration_analyst | physics + ML verdict | `vibration/` |
| historian | machine notebook, plant-wide confirmed outcomes | `memory/machines.py`, `agent/learning.py` |
| planner | causes + belief (learned priors), answers checks from memory | `graph/query.py` |
| researcher | hybrid search + prompt-injection screen | `retrieval/`, `agent/guard.py` |
| reasoner | Bayes + next action by information per effort | `agent/next_action.py`, `agent/actions.json` |
| safety_officer | lockout before repair steps; warns before live measurements | `agent/crew.py` |
| parts_agent | parts + stock + purchase-request draft | `actions/parts.py` |
| writer | LLM reply, citations verified, reports knowledge gaps | `agent/compose.py`, `knowledge/gaps.py` |
| checker | rejects unsafe/contradicting/leaky drafts; 1 rewrite, then a safe template | `agent/crew.py` |
| finalize | opens a case in memory, drafts the work order | `agent/learning.py` |

Around the crew:
- **Closed loop** (`agent/learning.py`): after-repair recording check, then a RECUR_DAYS quiet period;
  recurrence reopens the case with the next cause, a clean period confirms the cause, and
  confirmed causes update the priors (Dirichlet counts, this machine x2).
- **Watchdog** (`watchdog/`): daily readings -> fault-score trend -> remaining life with a range ->
  DRAFT work order when the alarm is <= 21 days away; also runs the closed-loop review.
- **Knowledge agent** (`knowledge/extend.py`): gaps -> search chain (Gemini grounded search ->
  DuckDuckGo PDF results -> plain Gemini, every link downloaded and checked to be a real PDF) ->
  proposals -> human approval -> parse, screen, index -> gap re-check. The writer reports coverage
  as full / partial / none; a partial answer keeps its citations and logs a gap for only the
  missing part (e.g. "oil grade"), so the next search is narrow. Duplicate open gaps are merged.
- **Photos as evidence** (`intake/photo_evidence.py`): vision picks an outcome label, Bayes reasons.

Human-in-the-loop points (never automated): lockout confirmation, work-order approval,
purchase requests, adding a manual to the library. MCP exposes none of the approvals.

## 5. Models and services

| Piece | Choice | Why |
|---|---|---|
| Embeddings | BAAI/bge-m3 (local) | Dense + sparse from one model, 100+ languages, cross-lingual |
| Reranker | BAAI/bge-reranker-v2-m3 (local) | Multilingual; later fine-tuned on TriRAG's own pairs |
| Vision + Hindi answers | Gemini (`gemini-3.1-flash-lite`) | Reads nameplate photos; strong Hindi |
| Offline / cheap steps | Ollama (local) | No rate limits, works offline |
| Vector store | Qdrant (Docker) | Native dense + sparse vectors in one collection |
| Graph store | Neo4j 5 Community (Docker) | Cypher, the recognised graph standard |
| PDF parsing | Docling | Keeps tables as tables |
| Agent | LangGraph | Explicit state machine, loops, easy to test |
| Voice | mlx-whisper | Fast Whisper on Apple Silicon |

Ports: Qdrant 6333/6334, Neo4j 7474/7687, TriRAG API 8090. (Transakt uses 8080/5432, ForgeFlow
8081/5433, so nothing clashes.)

## 6. Data

| Data | Use |
|---|---|
| CWRU Bearing Data Center: normal + 12k drive-end inner race, ball, outer race @6:00, sizes 0.007/0.014/0.021 in, loads 0-3 HP (40 files) | Build and tune the vibration brain |
| MFPT bearing fault data set (figshare mirror): 3 baseline, 10 outer race, 7 inner race files | Cross-dataset test, no re-tuning |
| 5 public manuals (SKF bearing damage, WEG motor IOM, Guyer pump O&M, Crane troubleshooting, pump basics), listed in `data/manuals.json`; PDFs not redistributed | Manual search + fault graph |
| Hand-written scenarios (EN / HI / Hinglish) with known root causes | End-to-end evaluation |

## 7. Evaluation

1. Fault diagnosis accuracy on held-out CWRU recordings (physics-only vs ML classifier).
2. Cross-dataset accuracy: tuned on CWRU, tested on the second dataset.
3. Retrieval Hit@5 and MRR for English vs Hindi vs Hinglish questions; BGE-M3 cross-lingual vs
   translate-first.
4. End-to-end: correct root cause in top-1 / top-3 on ~30 scenarios.
5. Questions needed to reach a diagnosis: information-gain picker vs fixed order.
6. Ablations: no graph, no signal, no follow-up questions, no reranker.
7. CI runs the fast subset on every push and fails the build if key metrics drop
   (`.github/workflows/ci.yml`, `scripts/ci_gate.py`).
8. Reranker fine-tune: trained only on pages the retrieval eval never uses; compared on the
   same 42 questions (`evals/results/retrieval_finetuned.md`).

## 8. Build plan

| Day | Date | Build |
|---|---|---|
| 0 | Sun 13 Dec | Environment, databases, CWRU data, models, docs |
| 1 | Mon 14 Dec | Vibration brain: load CWRU, defect frequencies from geometry, envelope analysis, diagnosis + accuracy report, ML comparison |
| 2 | Tue 15 Dec | Pick and parse manuals (Docling), troubleshooting tables -> fault graph in Neo4j, BGE-M3 hybrid index in Qdrant, test question set (EN/HI/Hinglish) |
| 3 | Wed 16 Dec | Retrieval pipeline (RRF + reranker + graph hops), LangGraph agent with follow-up picker, physics and citation checks, Hindi answers |
| 4 | Thu 17 Dec | Nameplate photo intake, Hindi voice, live stream + auto-alert, work-order API, MCP server |
| 5 | Fri 18 Dec | Eval harness + ablations + cross-dataset test + CI, web UI, README |
| +  | Sat 19 - Mon 21 | Fine-tuned reranker, deployment, demo video, LinkedIn post, polish |

## 9. Decisions log

- **Python, not Java, for this project.** The signal processing, embedding and graph libraries are
  all Python-first. Transakt and ForgeFlow already show Java/Spring.
- **The LLM never does maths.** Frequencies, scores and thresholds are code.
- **Graph built mostly from tables, cheaply.** No expensive LLM extraction over whole documents.
- **Physics before ML.** Envelope analysis is explainable; the ML classifier is the comparison.
- **uv + lockfile.** `uv.lock` pins all ~200 packages so the setup is reproducible.
- **Seed-to-manual symptom links by explicit rules, not similarity (Day 5).** Similarity at 0.75
  linked "bearing running hot" to "stator winding hot"; at 0.78 + key term it linked nothing.
  Two readable rules give 7 correct links and a unit test.
- **Question reliability per check.** Without it, information gain equals a fixed order.
- **The LLM only writes the final reply.** Diagnosis, ranking and fixes come from physics,
  the graph and Bayes; every citation is checked page by page.
- **Work orders are drafts.** No autonomous actions with side effects.
- **CI without models.** A light install runs the unit tests and the agent eval in minutes.

- **Deterministic supervisor, LLM only writes (Day 6).** Routing, safety and diagnosis are rules
  and Bayes; testable and auditable. The checker is the last gate before the technician.
- **Effort-weighted evidence (Day 6).** Every evidence action has a cost; the agent maximises
  information per unit of the technician's effort, not raw information.
- **Root causes confirmed by time, not by the after-repair recording (Day 6).** A new bearing
  always removes the defect; only a quiet period proves the root cause was fixed.
- **Approvals stay human (Day 6).** Work orders, purchases and new manuals are drafts/proposals.

## 10. Known risks and things to verify

- CWRU normal-baseline files are 48 kHz while fault files are 12 kHz (confirmed Day 1); the
  loader resamples them.
- FlagEmbedding with the latest transformers release: the Day 0 smoke test confirms they load.
- Physics misses most CWRU ball faults (1%) and half the outer-race windows on unseen loads; the
  random forest is the second opinion there. Reported, not hidden.
- With noisy technician answers, fixed question order beats information gain on top-1.
- mfpt.org now redirects to ASNT; MFPT data comes from a figshare mirror.
- Measurement/photo likelihoods in `agent/actions.json` are practitioner estimates; they should be
  learned from confirmed repairs as outcomes accumulate.
- The watchdog is evaluated on SIMULATED degradation (no small public run-to-failure set).
- Damage-photo labels come from handbook sections (weak labels), and the handbook may be in the
  vision model's training data.
- The LLM judge is the same model family as the writer: an upper bound.
- Gemini free-tier rate limits: cache every LLM call; use Ollama for bulk/eval steps.
- Keep all data public or synthetic. Nothing from Stryker.

## 11. Related work (cite in the README)

- PARAM (2025): serialises bearing fault frequencies into text for an LLM and uses RAG over manuals
  for maintenance plans.
- BearLLM (AAAI): combines vibration signals and text in one LLM for bearing health management.
- Bahr et al. (Fraunhofer): knowledge-graph-enhanced RAG over FMEA data.
- TriRAG's addition: open, Hindi-first, for small workshops, with signal physics + fault graph +
  cross-lingual retrieval in one system, and an evaluation that includes unseen data.
