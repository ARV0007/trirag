# Mistri (मिस्त्री)

**A senior mechanic in every technician's pocket.** Mistri listens to the machine, reads the
manual, and explains in Hindi.

Give it a vibration recording, a photo of the motor's nameplate, and a complaint in Hindi, Hinglish
or English. It works out which part is failing from the physics of the signal, walks a fault graph
built from real maintenance manuals, asks the one follow-up question that matters, and answers with
repair steps traced to the exact manual page.

> Work in progress. See [`docs/architecture.md`](docs/architecture.md) for the design and
> [`docs/WORKLOG.md`](docs/WORKLOG.md) for progress.

## Results so far (all measured on data the system did not tune on)

| What | Result |
|---|---|
| Bearing fault from vibration physics, no training | inner race 100%, healthy 100% |
| ML on an unseen fault size: generic stats -> + physics features | 31.5% -> **70.9%** |
| Manual search, right page in top 5 (English / Hindi / Hinglish) | 93% / 86% / **100%** |
| Troubleshooting rows extracted from manuals that are grounded in the page | **97%** |
| Root cause in top 3 after <= 3 follow-up questions (info gain vs fixed order) | **87%** vs 80% |

Example conversations: [`evals/results/demo_conversations.md`](evals/results/demo_conversations.md)

## Quick start (macOS, Apple Silicon)

```bash
uv sync                                   # install Python 3.12 + all packages from uv.lock
cp .env.example .env                      # then fill in GOOGLE_API_KEY
docker compose up -d                      # Qdrant (6333) + Neo4j (7474 / 7687)
python3 scripts/download_cwru.py          # 40 CWRU bearing recordings
uv run python scripts/download_models.py  # BGE-M3 + reranker, with a language smoke test
```

## Stack

Python 3.12 · uv · Qdrant · Neo4j · BGE-M3 · bge-reranker-v2-m3 · Docling · LangGraph ·
Gemini · Ollama · FastAPI · mlx-whisper

## Data

- Bearing vibration data: Case Western Reserve University Bearing Data Center.
- Maintenance manuals: public documents listed in `docs/architecture.md` once selected.
