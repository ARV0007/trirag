#!/bin/bash
# Day 2, step 1: parse the manuals with Docling (tables + OCR + page-cited chunks).
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/day2-parse.log) 2>&1
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
date
uv run python -m trirag.ingest.parse || echo PARSE_FAILED
ls -la data/processed/*/ 2>/dev/null
date
echo DAY2_PARSE_FINISHED
