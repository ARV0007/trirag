#!/bin/bash
# Day 6b: finish the real-model evals. ~10-15 min.
#   damage photos (paced for the free tier, resumes from cache) -> fairer LLM judge
#   -> knowledge gaps + manual search (you approve) -> commit
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day6b-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }
caffeinate -dimsu -w $$ &
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && curl -s -o /dev/null localhost:7474 && break; sleep 2; done

step "1. damage photos (61 SKF photos, ~5 min, paced to 13 requests/min)"
uv run python scripts/eval_damage_photos.py && cat evals/results/damage_photos.md | head -20 || echo DAMAGE_PHOTOS_FAILED

step "2. LLM judge, now shown the pages the writer may cite"
uv run python scripts/eval_live_crew.py judge | tail -3 || echo JUDGE_FAILED

step "3. knowledge gaps -> manual search"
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

step "4. tests + commit"
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Day 6b: damage-photo eval, fairer judge, knowledge gaps demo" && echo COMMITTED
echo DAY6B_FINISHED
