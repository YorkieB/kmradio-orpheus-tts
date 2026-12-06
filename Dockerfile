# syntax=docker/dockerfile:1.7
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/tmp/hf_cache" \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    HF_HUB_OFFLINE=1

# System dependencies: Python 3.11, venv, and FFmpeg for audio stitching/DSP
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip ffmpeg git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Isolated venv outside /runpod-volume and decoupled from Debian apt packages
RUN python3.11 -m venv /opt/venv && \
    pip install --no-cache-dir --upgrade pip wheel

# Install vLLM (CanopyAI-pinned baseline) + Orpheus/RunPod runtime in one pass
RUN pip install --no-cache-dir \
    "vllm==0.7.3" \
    "transformers>=4.49.0,<5.0.0" \
    "sentencepiece" \
    "protobuf" \
    "snac" \
    "soundfile" \
    "hf_transfer" \
    "huggingface_hub" \
    "boto3" \
    "runpod"

# Build-time validation: fail CI immediately on CUDA op mismatches or missing wheels
RUN python -c "import torch, torchvision, vllm, transformers, tokenizers, snac, hf_transfer, boto3, runpod; \
    print('torch:', torch.__version__, 'tv:', torchvision.__version__, \
          'vllm:', vllm.__version__, 'transformers:', transformers.__version__, \
          'tokenizers:', tokenizers.__version__)"

# Install gcc/python3.11-dev for Triton runtime kernel compilation (placed after pip install to preserve Docker cache)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY engine.py handler.py /app/

# Clear any inherited entrypoint and start the Serverless Queue worker directly
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
