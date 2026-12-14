#!/bin/bash
# One-time: finish the Mistri -> TriRAG rename on this Mac.
#  1. stop + remove the old Docker containers (data stays in ./data)
#  2. move the folder ~/Documents/Coding/mistri -> ~/Documents/Coding/trirag
#  3. rebuild the Python environment (.venv remembers the old path)
#  4. start the databases under the new names, check the data is still there
#  5. tests + commit
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
OLD="$HOME/Documents/Coding/mistri"; NEW="$HOME/Documents/Coding/trirag"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }

step "1. stop old containers"
PID=$(lsof -ti tcp:8090 2>/dev/null); [ -n "$PID" ] && kill $PID && echo "stopped web app on 8090"
docker rm -f mistri-qdrant mistri-neo4j >/dev/null 2>&1; docker network rm mistri_default >/dev/null 2>&1
docker ps --format '{{.Names}}' | grep -q mistri && echo "OLD_CONTAINERS_STILL_RUNNING" || echo OLD_CONTAINERS_REMOVED

step "2. move folder"
if [ -d "$OLD" ] && [ ! -e "$NEW" ]; then mv "$OLD" "$NEW" && echo "moved -> $NEW"; fi
cd "$NEW" || { echo "RENAME_FAILED: $NEW not found"; exit 1; }
mkdir -p logs

step "3. rebuild Python environment"
rm -rf .venv && uv sync --all-groups && echo SYNC_OK || echo SYNC_FAILED

step "4. databases under the new names"
docker compose up -d
for i in $(seq 1 40); do curl -s -o /dev/null localhost:6333 && curl -s -o /dev/null localhost:7474 && break; sleep 2; done
uv run python - <<'PY'
import os
from dotenv import load_dotenv; load_dotenv()
from qdrant_client import QdrantClient
from neo4j import GraphDatabase
import time
print("qdrant points:", QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333")).count("manuals").count)
for i in range(20):
    try:
        d = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                 auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "mistri-dev-pass")))
        with d.session() as s:
            print("neo4j nodes:", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])
        break
    except Exception as e:
        time.sleep(3)
PY

step "5. tests + commit"
uv run ruff check src tests scripts && uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Rename Mistri -> TriRAG" && echo COMMITTED
echo "RENAME_DONE  ->  project is now at $NEW"
echo "Start the app any time with:  cd $NEW && uv run uvicorn trirag.api.app:app --port 8090"
