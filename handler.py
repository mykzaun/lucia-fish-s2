#!/usr/bin/env python3
"""Runpod Serverless Queue Handler for Fish Audio S2 Pro (44.1 kHz Expressive Voice Cloning)."""

from __future__ import annotations

import base64
import io
import os
import sys
import time
import traceback

sys.path.insert(0, "/app/fish-speech")

import numpy as np
import runpod
import soundfile as sf
import torch

from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
from tools.server.model_manager import ModelManager

MODEL_DIR = "/app/models/s2-pro"
CODEC_PATH = "/app/models/s2-pro/codec.pth"
_MODEL_MANAGER: ModelManager | None = None


def _get_manager() -> ModelManager:
    global _MODEL_MANAGER
    if _MODEL_MANAGER is not None:
        return _MODEL_MANAGER
    t0 = time.time()
    print(f"[fish-s2] Loading Fish Audio S2 Pro BF16 (cuda={torch.cuda.is_available()})...", flush=True)
    _MODEL_MANAGER = ModelManager(
        mode="tts",
        device="cuda",
        half=False,
        compile=False,
        llama_checkpoint_path=MODEL_DIR,
        decoder_checkpoint_path=CODEC_PATH,
        decoder_config_name="modded_dac_vq",
    )
    print(f"[fish-s2] Ready in {time.time() - t0:.2f}s", flush=True)
    return _MODEL_MANAGER


def _decode_b64(b64_data: str) -> bytes:
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    return base64.b64decode(b64_data)


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    text = (inp.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "Missing required input field: text"}

    ref_b64 = inp.get("ref_audio_b64")
    ref_text = (inp.get("ref_text") or "").strip()
    temperature = float(inp.get("temperature", 0.85))
    top_p = float(inp.get("top_p", 0.85))
    chunk_length = int(inp.get("chunk_length", 200))
    max_new_tokens = int(inp.get("max_new_tokens", 1024))

    seed = inp.get("seed", None)
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
    else:
        seed = int(seed)

    try:
        t0 = time.time()
        mm = _get_manager()

        references = []
        if ref_b64:
            references.append(
                ServeReferenceAudio(
                    audio=_decode_b64(ref_b64),
                    text=ref_text,
                )
            )

        req = ServeTTSRequest(
            text=text,
            references=references,
            format="wav",
            temperature=temperature,
            top_p=top_p,
            chunk_length=chunk_length,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )

        sr = 44100
        audio = None
        for res in mm.tts_inference_engine.inference(req):
            if res.code == "final":
                sr, audio = res.audio
            elif res.code == "error":
                return {"ok": False, "error": f"Fish S2 inference error: {res.error}"}

        if audio is None or len(audio) == 0:
            return {"ok": False, "error": "Fish S2 returned empty audio"}

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)

        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        if peak > 0.98:
            arr = arr * (0.95 / peak)

        buf = io.BytesIO()
        sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        dur_sec = len(arr) / float(sr)
        elapsed = time.time() - t0

        return {
            "ok": True,
            "engine": "fish_s2_pro_bf16",
            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "sample_rate": int(sr),
            "duration_sec": round(dur_sec, 3),
            "elapsed_sec": round(elapsed, 3),
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
        }
    except Exception as exc:
        traceback.print_exc()
        return {"ok": False, "error": str(exc)}


if __name__ == "__main__":
    # Preload into VRAM at boot so Runpod FlashBoot snapshots the warm model
    _get_manager()
    runpod.serverless.start({"handler": handler})
