#!/bin/bash
# TriRAG Day 0 setup. Double-click in Finder; it opens Terminal and runs.
# Everything is logged to logs/day0-setup.log so Claude can read the result.

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
LOG="logs/day0-setup.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
step() { echo; echo "=================== $1 ==================="; date "+%H:%M:%S"; }

step "1. Environment check"
bash scripts/check_env.sh

step "2. git"
if [ ! -d .git ]; then git init -q && echo "git initialised"; fi
git add -A && git commit -q -m "Day 0: project skeleton" && echo "committed" || echo "nothing to commit / commit skipped"

step "3. uv"
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then brew install uv; else curl -LsSf https://astral.sh/uv/install.sh | sh; fi
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

step "4. uv sync (Python 3.12 + packages)"
uv sync --all-groups && echo "UV_SYNC_OK" || echo "UV_SYNC_FAILED"

step "5. .env"
if [ ! -f .env ]; then cp .env.example .env && echo ".env created"; fi
if ! grep -q '^GOOGLE_API_KEY=.\+' .env; then
  SRC=""
  for f in ../forgeflow/.env ../transakt-sentinel/.env "$HOME/Downloads/bima/.env"; do
    if [ -f "$f" ] && grep -q '^GOOGLE_API_KEY=.\+' "$f"; then SRC="$f"; break; fi
  done
  if [ -n "$SRC" ]; then
    KEYLINE=$(grep '^GOOGLE_API_KEY=' "$SRC" | head -1)
    grep -v '^GOOGLE_API_KEY=' .env > .env.tmp && { echo "$KEYLINE"; cat .env.tmp; } > .env && rm -f .env.tmp
    echo "GOOGLE_API_KEY copied from $SRC (value not printed)"
  else
    echo "GOOGLE_API_KEY_MISSING: no existing key found; add it to .env by hand"
  fi
else
  echo "GOOGLE_API_KEY already set (value not printed)"
fi

step "6. Docker"
echo "docker CLI: $(command -v docker || echo none) | colima: $(command -v colima || echo none) | orbstack: $(command -v orb || echo none)"
if ! command -v docker >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
  echo "Installing Colima + Docker CLI via Homebrew"
  brew install colima docker docker-compose
fi
if ! docker info >/dev/null 2>&1; then
  if command -v colima >/dev/null 2>&1; then
    colima start --cpu 4 --memory 6 --disk 40 || colima start
  elif command -v orb >/dev/null 2>&1; then
    orb start
  else
    open -a Docker 2>/dev/null || echo "No Docker runtime found"
  fi
  for i in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 3; done
fi
if docker compose version >/dev/null 2>&1; then DC="docker compose"; else DC="docker-compose"; fi
if docker info >/dev/null 2>&1; then
  $DC up -d && echo "COMPOSE_UP_OK" || echo "COMPOSE_UP_FAILED"
  sleep 20
  curl -s -o /dev/null -w "qdrant http %{http_code}\n" http://localhost:6333/healthz
  curl -s -o /dev/null -w "neo4j  http %{http_code}\n" http://localhost:7474
  $DC ps
else
  echo "DOCKER_NOT_RUNNING"
fi

step "7. CWRU data"
python3 scripts/download_cwru.py && echo "CWRU_OK" || echo "CWRU_FAILED"

step "8. Ollama local model"
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [ "$RAM_GB" -ge 16 ]; then MODEL="qwen3:8b"; else MODEL="qwen3:4b"; fi
if command -v ollama >/dev/null 2>&1; then
  pgrep -x ollama >/dev/null || (open -a Ollama 2>/dev/null || (ollama serve >/dev/null 2>&1 &)); sleep 5
  ollama pull "$MODEL" && sed -i '' "s/^OLLAMA_MODEL=.*/OLLAMA_MODEL=$MODEL/" .env && echo "OLLAMA_OK $MODEL" || echo "OLLAMA_PULL_FAILED"
else
  echo "OLLAMA_NOT_INSTALLED"
fi

step "9. Embedding + reranker models (smoke test)"
uv run python scripts/download_models.py && echo "MODELS_OK" || echo "MODELS_FAILED"

step "DONE"
echo "DAY0_SETUP_FINISHED"
