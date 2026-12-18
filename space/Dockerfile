# TriRAG public demo for a Hugging Face Docker Space (free CPU tier).
# This file and space/README.md are the whole Space repo: the code is cloned from GitHub,
# and the public data (manuals, CWRU recordings) is downloaded at build time.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/hf \
    TRIRAG_DEMO=1 TRIRAG_GRAPH=offline OLLAMA_DISABLED=1 LLM_RETRIES=2 LLM_MAX_WAIT=20 \
    QDRANT_PATH=/home/user/app/data/qdrant_local
WORKDIR /home/user

# CPU-only torch first (the default wheel bundles ~2.5 GB of CUDA)
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu

# Change TRIRAG_REF (or press "Factory rebuild" in the Space settings) to pull new code.
ARG TRIRAG_REF=main
RUN git clone --depth 1 --branch ${TRIRAG_REF} https://github.com/ARV0007/trirag.git app
WORKDIR /home/user/app
RUN pip install --user -e . pypdfium2

# Data + model + index, baked into the image so the app starts in seconds.
RUN python space/build_space.py

EXPOSE 7860
CMD ["uvicorn", "trirag.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
