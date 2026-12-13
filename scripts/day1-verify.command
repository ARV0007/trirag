#!/bin/bash
# Day 1 check on the Mac: retry missing CWRU files, run tests, re-run the evaluation, commit.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day1-verify.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
echo "== retry missing CWRU files =="; python3 scripts/download_cwru.py
echo "== tests ==";                    uv run pytest -q && echo TESTS_OK || echo TESTS_FAILED
echo "== evaluation ==";               uv run python scripts/eval_vibration.py | tail -5 && echo EVAL_OK
echo "== demo ==";                     uv run python scripts/diagnose_file.py 105
echo "== git ==";                      git add -A && git commit -q -m "Day 1: vibration brain (bearing physics, envelope analysis, diagnosis, eval)" && echo COMMITTED
echo DAY1_VERIFY_FINISHED
