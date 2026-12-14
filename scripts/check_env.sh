#!/usr/bin/env bash
# Prints everything TriRAG needs to know about this Mac.
# Run from the trirag folder:   bash scripts/check_env.sh
# Then copy the whole output and paste it back to Claude.

echo "== macOS ==";       sw_vers | tr '\n' ' '; echo
echo "== Chip ==";        sysctl -n machdep.cpu.brand_string
echo "== RAM (GB) ==";    echo $(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "== Free disk ==";   df -h ~ | tail -1

echo "== Tools =="
for tool in brew git python3 uv docker ollama; do
  printf "%-8s " "$tool"
  if command -v "$tool" >/dev/null 2>&1; then
    "$tool" --version 2>&1 | head -1
  else
    echo "NOT INSTALLED"
  fi
done

echo "== docker compose =="; docker compose version 2>&1 | head -1
echo "== Docker running? =="
if docker info >/dev/null 2>&1; then echo "yes"; else echo "no  (open Docker Desktop and wait for the whale icon to stop animating)"; fi

echo "== Ollama models =="; ollama list 2>&1 | head -20

echo "== Ports in use (6333 6334 7474 7687 8090) =="
for p in 6333 6334 7474 7687 8090; do
  if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then echo "$p BUSY"; else echo "$p free"; fi
done

echo "== GOOGLE_API_KEY exported in this shell? =="
if [ -n "${GOOGLE_API_KEY:-}" ]; then echo "yes"; else echo "no"; fi
