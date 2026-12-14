#!/bin/bash
# Day 6c: the coverage check with the real LLM, then the knowledge agent (you approve). ~3-5 min.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day6c-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && curl -s -o /dev/null localhost:7474 && break; sleep 2; done
echo "== tests"; uv run pytest -q | tail -1
echo "== knowledge gaps -> manual search"
uv run python scripts/knowledge_demo.py || echo KNOWLEDGE_DEMO_FAILED
uv run python -m trirag.knowledge.extend list
if uv run python -m trirag.knowledge.extend list | grep -q "\[proposed\]"; then
  read -r -p "Open the links above if you like. Approve which proposal number? (Enter to skip): " PNUM
  if [ -n "$PNUM" ]; then
    uv run python -m trirag.knowledge.extend approve "$PNUM" && uv run python -m trirag.knowledge.extend ingest "$PNUM" || echo INGEST_FAILED
  fi
else
  echo "no proposals to approve"
fi
git add -A && git commit -q -m "Day 6c: calibrated photo trust, independent coverage check, knowledge agent run" && echo COMMITTED
echo DAY6C_FINISHED
