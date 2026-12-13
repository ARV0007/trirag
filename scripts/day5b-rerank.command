#!/bin/bash
# Day 5b: reranker training (fixed for the Apple GPU) + eval with the new model + commit.
# Training data already exists (data/processed/reranker_train.jsonl). ~20-40 min.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day5b-rerank.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }
caffeinate -dimsu -w $$ &
PID=$(lsof -ti tcp:8090 2>/dev/null); [ -n "$PID" ] && kill $PID && echo "stopped web app on 8090"
docker compose up -d >/dev/null 2>&1; pgrep -x ollama >/dev/null || (open -a Ollama; sleep 5)
for i in $(seq 1 30); do curl -s -o /dev/null localhost:6333 && break; sleep 2; done

step "1. reranker training (Apple GPU)"
uv run python scripts/finetune_reranker.py train || echo RERANK_TRAIN_FAILED

step "2. retrieval eval with the fine-tuned reranker"
if [ -f data/processed/models/reranker-mistri/config.json ]; then
  RERANK_MODEL=data/processed/models/reranker-mistri MISTRI_EVAL_NAME=retrieval_finetuned \
    uv run python scripts/eval_retrieval.py | head -14
else
  echo "no fine-tuned model saved - skipped"
fi

step "3. tests + commit"
uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
git add -A && git commit -q -m "Day 5: MFPT cross-dataset result, fine-tuned multilingual reranker" && echo COMMITTED
echo DAY5B_FINISHED
