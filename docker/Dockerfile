ARG CUDA_VERSION=12.1.0
FROM nvidia/cuda:${CUDA_VERSION}-cudnn8-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip git wget curl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

WORKDIR /app

# ── training image ──────────────────────────────────────────────────────────
FROM base AS training

COPY requirements.txt .
RUN pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

COPY . .
CMD ["python", "scripts/run_pipeline.py"]

# ── inference image (lean — no training deps) ────────────────────────────────
FROM base AS inference

RUN pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install \
        vllm==0.4.0 \
        fastapi==0.111.0 \
        uvicorn[standard]==0.29.0 \
        httpx==0.27.0 \
        pydantic==2.7.0 \
        huggingface-hub==0.23.0 \
        autoawq==0.2.5

COPY serving/ serving/
COPY inference/ inference/
COPY utils/ utils/
COPY configs/ configs/

ENV MODEL_PATH="/models/quantized_awq" \
    QUANTIZATION="awq" \
    GPU_MEMORY_UTIL="0.90" \
    MAX_BATCH_SIZE="32" \
    MAX_WAIT_MS="20"

EXPOSE 8000

# --workers 1 is intentional — vllm manages its own async worker pool
# multiple uvicorn workers on a single GPU causes CUDA context conflicts and OOM
CMD ["uvicorn", "serving.api:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--loop", "uvloop"]