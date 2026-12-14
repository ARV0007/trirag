# TriRAG

*Formerly "Mistri" (मिस्त्री). Three sources, one answer: vibration physics + fault graph + manual retrieval.*

[![ci](https://github.com/ARV0007/trirag/actions/workflows/ci.yml/badge.svg)](https://github.com/ARV0007/trirag/actions/workflows/ci.yml)

**A senior mechanic in every technician's pocket.** TriRAG listens to the machine, reads the
manual, and explains in Hindi.

A technician in a small Indian workshop sends a voice note ("मोटर से घर्र घर्र की आवाज़ आ रही है"),
a photo of the motor's nameplate, and a vibration recording. TriRAG:

1. **Hears the bearing.** Envelope analysis finds the defect "tick" frequencies predicted by the
   bearing's geometry (from the nameplate photo), so it can say *inner race, 40x above noise at
   BPFI = 162 Hz* rather than "anomaly detected".
2. **Reasons over a fault graph** (Neo4j) built from real maintenance manuals: failure mode ->
   possible causes -> the checks that confirm them -> fixes.
3. **Asks the one question that matters** (chosen by information gain, not a script), in Hindi,
   Hinglish or English, and updates its belief with Bayes' rule.
4. **Answers with page citations** that are checked against the pages it actually retrieved, and
   drafts a work order for a person to approve.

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

## How it works

```mermaid
flowchart LR
  V[Voice note<br/>Whisper on-device] --> I[intake]
  P[Nameplate photo<br/>Gemini vision] --> I
  S[Vibration file / live stream] --> D
  I --> D[diagnose<br/>envelope physics + RF 2nd opinion]
  D --> PL[plan<br/>Neo4j fault graph -> belief]
  PL --> R[retrieve<br/>BGE-M3 dense+sparse, RRF,<br/>LLM rewrite, reranker]
  R --> DE{decide<br/>confident or 3 asked?}
  DE -- no --> A[ask<br/>max information gain]
  A -- reply --> AB[absorb<br/>Bayes update] --> DE
  DE -- yes --> AN[answer<br/>LLM writes, citations checked]
  AN --> W[draft work order]
```

The LLM only writes the final reply. The diagnosis, the cause ranking and the fixes come from
physics, the graph and Bayes, so every step can be tested and explained.
Full design: [`docs/architecture.md`](docs/architecture.md).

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

What does not work yet, said plainly:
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

Other ways in:
- **CLI**: `uv run python scripts/chat.py`
- **MCP** (Claude Desktop, IDEs): `uv run python -m trirag.mcp_server.server` exposes
  `diagnose_vibration`, `search_manuals`, `explain_fault`, `ask_trirag`, `reply_trirag`,
  `create_work_order`.
- **Docker** (any Linux box, CPU): `docker compose --profile app up -d --build`

## Tests and CI

`uv run pytest` runs 40 offline tests (physics, graph statements, RRF, reasoning, reply reading,
API, MCP, MFPT loader, fine-tune data rules). GitHub Actions runs lint, the tests, the 600-trial
agent evaluation and an eval gate on every push, without downloading any model.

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
