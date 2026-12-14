#!/bin/bash
# Day 2 pipeline: parse manuals -> extract troubleshooting graph -> load Neo4j ->
# index in Qdrant -> retrieval eval -> graph demo -> tests -> git commit.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day2-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }

step "0. databases up"
docker compose up -d >/dev/null 2>&1 || (command -v colima >/dev/null && colima start && docker compose up -d)
sleep 5; curl -s -o /dev/null -w "qdrant %{http_code}\n" http://localhost:6333/healthz

step "1. parse manuals (Docling)"
uv run python -m trirag.ingest.parse || echo PARSE_FAILED

step "2. extract troubleshooting rows (LLM + grounding check)"
uv run python -m trirag.graph.extract || echo EXTRACT_FAILED

step "3. build fault graph (Neo4j)"
uv run python -m trirag.graph.build || echo GRAPH_FAILED

step "4. index chunks (Qdrant, BGE-M3 dense + sparse)"
uv run python -m trirag.retrieval.index || echo INDEX_FAILED

step "5. retrieval eval (EN / HI / Hinglish)"
uv run python scripts/eval_retrieval.py || echo RETRIEVAL_EVAL_FAILED

step "6. graph walk demo"
uv run python -m trirag.graph.query inner_race || echo QUERY_FAILED

step "7. tests + commit"
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Day 2: manuals, fault graph, hybrid index, retrieval eval" && echo COMMITTED

step "DONE"
echo DAY2_RUN_FINISHED
