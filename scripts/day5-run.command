#!/bin/bash
# Day 5 (one command, ~45-75 min, safe to leave running):
#   graph links fix -> voice spelling check -> MFPT cross-dataset test -> lint + tests + CI gate
#   -> commit -> reranker fine-tune (data, train, eval) -> commit -> restart the web app
# Every step prints an OK / FAILED marker; a failed step does not stop the later ones.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day5-run.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }
caffeinate -dimsu -w $$ &          # keep the Mac awake until this script ends

step "0. deps + services"
# The Day 4 web app holds BGE-M3 in memory; stop it so training has room (restarted at the end).
PID=$(lsof -ti tcp:8090 2>/dev/null); [ -n "$PID" ] && kill $PID && echo "stopped web app on 8090"
uv sync --all-groups && echo SYNC_OK || echo SYNC_FAILED
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 30); do curl -s -o /dev/null localhost:6333 && break; sleep 2; done

step "1. rebuild graph (rule-based symptom links)"
uv run python -m trirag.graph.build | tail -3

step "2. smoke test again (voice spelling fix)"
uv run python scripts/smoke_day4.py 2>&1 | grep -A6 "== 2. Hindi voice" ; echo SMOKE_DONE

step "3. cross-dataset test (MFPT)"
uv run python scripts/download_mfpt.py && uv run python scripts/eval_cross_dataset.py || echo CROSS_DATASET_FAILED

step "4. lint + tests + CI gate"
uv run ruff check src tests scripts && echo LINT_OK || echo LINT_FAILED
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
uv run python scripts/eval_agent.py >/dev/null && uv run python scripts/ci_gate.py && echo GATE_OK || echo GATE_FAILED
git add -A && git commit -q -m "Day 5: CI + eval gate, MFPT cross-dataset test, Docker, symptom links, voice spelling fixes" && echo COMMITTED

step "5. reranker fine-tune: training data (Gemini questions + hard negatives)"
uv run python scripts/finetune_reranker.py data || echo RERANK_DATA_FAILED

step "6. reranker fine-tune: training (Apple GPU)"
[ -s data/processed/reranker_train.jsonl ] && (uv run python scripts/finetune_reranker.py train || echo RERANK_TRAIN_FAILED)

step "7. retrieval eval with the fine-tuned reranker"
if [ -f data/processed/models/reranker-trirag/config.json ]; then
  RERANK_MODEL=data/processed/models/reranker-trirag TRIRAG_EVAL_NAME=retrieval_finetuned \
    uv run python scripts/eval_retrieval.py | head -12
else
  echo "no fine-tuned model saved (training failed or did not beat the original) - skipped"
fi
git add -A && git commit -q -m "Day 5: fine-tuned multilingual reranker + eval" && echo COMMITTED
echo DAY5_RUN_FINISHED

step "8. web app"
echo "Open http://localhost:8090  (close this window to stop the server)"
uv run uvicorn trirag.api.app:app --port 8090
