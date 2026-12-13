#!/bin/bash
# Day 3: rebuild graph (seed changed), train vibration model, evals, demo conversations, commit.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day3-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }

step "0. databases + ollama"
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
step "1. rebuild fault graph"
uv run python -m mistri.graph.build || echo GRAPH_FAILED
step "2. train vibration model"
uv run python -m mistri.vibration.model || echo MODEL_FAILED
step "3. retrieval eval (now with query rewrite)"
uv run python scripts/eval_retrieval.py || echo RETRIEVAL_EVAL_FAILED
step "4. agent reasoning eval"
uv run python scripts/eval_agent.py || echo AGENT_EVAL_FAILED
step "5. demo conversations (real models)"
uv run python scripts/chat.py --demo || echo DEMO_FAILED
step "6. tests + commit"
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Day 3: LangGraph agent, information-gain questions, Hindi/Hinglish answers, evals" && echo COMMITTED
echo DAY3_RUN_FINISHED
