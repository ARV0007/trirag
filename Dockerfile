# Mistri API + web UI in one container (CPU only). Qdrant and Neo4j run as their own
# containers from docker-compose.yml; start everything with:
#     docker compose --profile app up -d --build      ->  http://localhost:8090
#
# Models (BGE-M3, reranker, Whisper) download on first use into the hf-cache volume,
# so the image itself stays small-ish (~1.5 GB, mostly CPU torch).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/hf-cache
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU wheels of torch first: the default Linux wheel bundles CUDA (~2.5 GB) we don't need.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
# editable install: the code finds data/ next to src/, i.e. /app/data
RUN pip install -e .

COPY scripts ./scripts
COPY data/manuals.json ./data/manuals.json

# Non-root user: the app only needs to write work orders and caches under /app/data
RUN useradd --create-home mistri && mkdir -p /hf-cache && chown -R mistri /app /hf-cache
USER mistri

EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8090/api/demo-files')"
CMD ["uvicorn", "mistri.api.app:app", "--host", "0.0.0.0", "--port", "8090"]
