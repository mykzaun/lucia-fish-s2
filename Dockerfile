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
    && echo "Using python: $PY" \
    && uv pip install --python "$PY" --no-cache -e . \
    && uv pip install --python "$PY" --no-cache --upgrade "protobuf>=6.33.6" runpod soundfile huggingface_hub \
    && python -c "import torch, google.protobuf; print('Final torch:', torch.__version__, torch.version.cuda, 'protobuf:', google.protobuf.__version__)"

# 2. Bake Fish Audio S2 Pro weights (~11 GB) offline for zero-download FlashBoot cold starts
RUN python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("fishaudio/s2-pro", local_dir="/app/models/s2-pro")
print(f"[bake] fishaudio/s2-pro -> {p}", flush=True)
PY

ENV HF_HUB_OFFLINE=1

# 3. Build-time offline import & config smoke test
RUN python - <<'PY'
import os, sys
sys.path.insert(0, "/app/fish-speech")
from tools.server.model_manager import ModelManager
from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio
for fn in ["config.json", "codec.pth", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]:
    p = os.path.join("/app/models/s2-pro", fn)
    assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Missing baked file: {p}"
print("[smoke] FISH AUDIO S2 PRO IMPORTS & WEIGHTS VERIFIED", flush=True)
PY

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
