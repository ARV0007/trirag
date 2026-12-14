#!/bin/bash
# Day 6: TriRAG v2, the agentic upgrade. One command, ~20-30 min:
#   tests + lint -> offline evals + CI gate -> damage-photo eval (61 SKF photos, Gemini vision)
#   -> demo conversations with the crew -> LLM judge -> red-team -> knowledge agent (asks YOU to approve)
#   -> commit -> web app
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day6-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }
caffeinate -dimsu -w $$ &
PID=$(lsof -ti tcp:8090 2>/dev/null); [ -n "$PID" ] && kill $PID && echo "stopped web app on 8090"
uv sync --all-groups >/dev/null && echo SYNC_OK || echo SYNC_FAILED
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && curl -s -o /dev/null localhost:7474 && break; sleep 2; done

step "1. lint + tests"
uv run ruff check src tests scripts && echo LINT_OK || echo LINT_FAILED
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED

step "2. offline evals (seeded) + CI gate"
for e in eval_agent eval_next_action eval_learning eval_trajectories eval_watchdog; do
  uv run python scripts/$e.py > logs/$e.out 2>&1 && echo "$e OK" || echo "$e FAILED (see logs/$e.out)"
done
uv run python scripts/ci_gate.py && echo GATE_OK || echo GATE_FAILED
cat evals/results/next_action.md evals/results/learning.md evals/results/watchdog.md | grep -E "^\|" | head -30

step "3. damage photos: Gemini vision on 61 SKF handbook photos"
uv run python scripts/eval_damage_photos.py || echo DAMAGE_PHOTOS_FAILED

step "4. demo conversations with the crew (real models)"
uv run python scripts/chat.py --demo | tail -40 || echo DEMO_FAILED

step "5. LLM judge (EN / HI / Hinglish)"
uv run python scripts/eval_live_crew.py judge | tail -12 || echo JUDGE_FAILED

step "6. red-team: prompt injection, guard on vs off"
uv run python scripts/eval_live_crew.py redteam | tail -12 || echo REDTEAM_FAILED

step "7. knowledge agent: find manuals for the gaps (you approve)"
uv run python -m trirag.knowledge.extend propose || echo PROPOSE_FAILED
uv run python -m trirag.knowledge.extend list
read -r -p "Approve which proposal number? (Enter to skip): " PNUM
if [ -n "$PNUM" ]; then
  uv run python -m trirag.knowledge.extend approve "$PNUM" && uv run python -m trirag.knowledge.extend ingest "$PNUM" || echo INGEST_FAILED
fi

step "8. commit"
git add -A && git commit -q -m "Day 6: agentic upgrade - crew, smart actions, safety officer, memory, closed loop, watchdog, knowledge agent, evals" && echo COMMITTED
echo DAY6_RUN_FINISHED

step "9. web app"
echo "Open http://localhost:8090  (Ctrl+C to stop)"
uv run uvicorn trirag.api.app:app --port 8090
