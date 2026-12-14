#!/bin/bash
# Day 6d: the worm-gearbox gap is already logged, so only search for manuals (no questions re-asked).
# Waits 70 s first so the per-minute Gemini quota is fresh. ~2-4 min.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day6d-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
docker compose up -d >/dev/null 2>&1
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && break; sleep 2; done
echo "== lint + tests"; uv run ruff check . -q && echo LINT_OK; uv run pytest -q | tail -1
echo "== waiting 70 s for a fresh Gemini minute"; sleep 70
echo "== knowledge agent: search manuals for the open gap"
uv run python scripts/knowledge_demo.py --propose-only || echo KNOWLEDGE_DEMO_FAILED
uv run python -m trirag.knowledge.extend list
if uv run python -m trirag.knowledge.extend list | grep -q "\[proposed\]"; then
  read -r -p "Open the links above if you like. Approve which proposal number? (Enter to skip): " PNUM
  if [ -n "$PNUM" ]; then
    uv run python -m trirag.knowledge.extend approve "$PNUM" && uv run python -m trirag.knowledge.extend ingest "$PNUM" || echo INGEST_FAILED
  fi
else
  echo "no proposals to approve"
fi
git add -A && git commit -q -m "Day 6d: knowledge agent survives search quota (retry, vetted fallback), propose-only run" && echo COMMITTED
echo DAY6D_FINISHED
