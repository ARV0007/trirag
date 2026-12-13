#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec > >(tee logs/fetch-manuals.log) 2>&1
python3 scripts/download_manuals.py
ls -la data/raw/manuals
echo FETCH_MANUALS_FINISHED
