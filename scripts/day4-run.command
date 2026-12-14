#!/bin/bash
# Day 4: install new deps, smoke-test photo + voice + API + live stream + MCP, tests, commit,
# then start the web app on http://localhost:8090
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day4-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }

step "0. deps + services"
uv sync --all-groups && echo SYNC_OK || echo SYNC_FAILED
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
step "1. rebuild graph (reliability fields)"
uv run python -m trirag.graph.build | tail -3
step "2. smoke test (real models)"
uv run python scripts/smoke_day4.py || echo SMOKE_FAILED
step "3. tests + commit"
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Day 4: nameplate vision, Hindi voice, live stream, work orders, API, web UI, MCP server" && echo COMMITTED
echo DAY4_RUN_FINISHED
step "4. web app"
echo "Open http://localhost:8090  (close this window to stop the server)"
(sleep 10; open http://localhost:8090) &
uv run uvicorn trirag.api.app:app --port 8090
