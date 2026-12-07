# syntax=docker/dockerfile:1.7
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/tmp/hf_cache" \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    HF_HUB_OFFLINE=1 \
    VLLM_USE_V1=0

# System dependencies: curl, gcc/g++ (Triton runtime JIT), FFmpeg for audio stitching/DSP
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates gcc g++ ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# Install uv and Python 3.11.11 (avoids Ubuntu 22.04's buggy Python 3.11.0rc1 that segfaults Triton)
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/usr/local/bin" sh && \
    uv venv /opt/venv --python 3.11.11 --seed

# Install verified vLLM 0.9.1 + transformers 4.51.3 + Orpheus/RunPod runtime in one pass
RUN uv pip install --python /opt/venv/bin/python --no-cache \
    "vllm==0.9.1" \
    "transformers==4.51.3" \
    "sentencepiece" \
    "protobuf" \
    "snac" \
    "soundfile" \
    "hf_transfer" \
    "huggingface_hub" \
    "boto3" \
    "runpod"

# Build-time validation: fail CI immediately on CUDA op mismatches or missing wheels
RUN python -c "import sys, torch, torchvision, triton, vllm, transformers, tokenizers, snac, hf_transfer, boto3, runpod; \
    print('python:', sys.version.split()[0], 'torch:', torch.__version__, 'triton:', triton.__version__, \
          'vllm:', vllm.__version__, 'transformers:', transformers.__version__)"

# Install isolated Python 3.10 RVC v2 environment (rvc-python + fairseq + torch 2.3.1)
RUN uv venv /opt/rvc_venv --python 3.10 --seed && \
    uv pip install --python /opt/rvc_venv/bin/python --no-cache "setuptools<70" wheel "numpy<2" cython && \
    uv pip install --python /opt/rvc_venv/bin/python --no-cache --no-build-isolation fairseq==0.12.2 && \
    uv pip install --python /opt/rvc_venv/bin/python --no-cache rvc-python==0.1.5 torch==2.3.1 torchaudio==2.3.1 \
      --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple && \
    uv pip install --python /opt/rvc_venv/bin/python --no-cache "setuptools<70" && \
    /opt/rvc_venv/bin/python -c "from rvc_python.infer import RVCInference; RVCInference(device='cpu'); print('RVC_BUILD_OK')"

WORKDIR /app
COPY engine.py handler.py rvc_worker.py /app/

# Clear any inherited entrypoint and start the Serverless Queue worker directly
ENTRYPOINT []
CMD ["python", "-u", "/app/handler.py"]
