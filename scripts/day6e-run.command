#!/bin/bash
# Day 6e: close the knowledge loop. You approve one proposed manual -> it is downloaded, screened for
# prompt injection, parsed, indexed -> the gap is re-checked -> the worm-gearbox question is asked again.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day6e-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && curl -s -o /dev/null localhost:7474 && break; sleep 2; done
echo "== proposals"; uv run python -m trirag.knowledge.extend list
read -r -p "Approve which proposal number? (1 recommended, the full service manual): " PNUM
[ -z "$PNUM" ] && { echo "nothing approved"; exit 0; }
echo "== approve + ingest #$PNUM (parsing can take 1-3 min)"
uv run python -m trirag.knowledge.extend approve "$PNUM" && uv run python -m trirag.knowledge.extend ingest "$PNUM" || { echo INGEST_FAILED; exit 1; }
echo "== gaps now"; cat data/processed/knowledge_gaps.jsonl
echo "== the same question again"
uv run python scripts/ask_once.py "How often should I change the oil in a worm gearbox, and which oil grade?"
echo "== tests"; uv run pytest -q | tail -1
git add -A && git commit -q -m "Day 6e: knowledge loop closed (approved manual ingested, gap re-checked)" && echo COMMITTED
echo DAY6E_FINISHED
