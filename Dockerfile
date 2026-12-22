FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_CACHE=/app/hf_cache/hub \
    HF_XET_HIGH_PERFORMANCE=1 \
    TORCH_HOME=/app/torch_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        build-essential \
        portaudio19-dev \
        libsndfile1 \
        ffmpeg \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Clone Fish Speech (S2 Pro support) and install into the active conda Python
RUN git clone --depth 1 https://github.com/fishaudio/fish-speech.git /app/fish-speech \
    && pip install --no-cache-dir uv \
    && cd /app/fish-speech \
    && PY=$(which python) \
    && uv pip install --python "$PY" --no-cache -e . \
    && uv pip install --python "$PY" --no-cache runpod soundfile huggingface_hub \
    && pip install --no-cache-dir --no-deps --force-reinstall "protobuf>=6.33.6" \
    && python -c "import torch, google.protobuf; print('Final torch:', torch.__version__, torch.version.cuda, 'protobuf:', google.protobuf.__version__)"

# 2. Fast import smoke test BEFORE downloading 11 GB weights
RUN python - <<'PY'
import sys
sys.path.insert(0, "/app/fish-speech")
import runpod, soundfile
from tools.server.model_manager import ModelManager
from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio
print("[smoke] FISH AUDIO S2 PRO + RUNPOD IMPORTS VERIFIED", flush=True)
PY

# 3. Bake Fish Audio S2 Pro weights (~11 GB) offline for zero-download FlashBoot cold starts
RUN python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("fishaudio/s2-pro", local_dir="/app/models/s2-pro")
for fn in ["config.json", "codec.pth", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]:
    fp = os.path.join(p, fn)
    assert os.path.isfile(fp) and os.path.getsize(fp) > 0, f"Missing baked file: {fp}"
print(f"[bake] fishaudio/s2-pro verified -> {p}", flush=True)
PY

ENV HF_HUB_OFFLINE=1

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
