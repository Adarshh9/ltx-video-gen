"""RunPod Serverless handler for LTX-2 text/image-to-video.

Event schema (POST /run or /runsync, JSON body, top-level "input" key):

  {
    "input": {
      "prompt":          str,   # required
      "negative_prompt": str,   # optional
      "image":           str,   # optional; base64 data or http(s) URL — enables i2v
      "image_strength":  float, # default 1.0
      "pipeline":        str,   # "distilled" (default) or "two-stages-hq"
      "duration":        float, # seconds. default 5.0
      "frame_rate":      float, # default 24.0
      "height":          int,   # default 704;  must be multiple of 64
      "width":           int,   # default 1280; must be multiple of 64
      "seed":            int,   # default 42
      "no_audio":        bool,  # default True (silent MP4)
      "num_inference_steps": int  # HQ only; defaults to LTX_2_3_HQ_PARAMS.num_inference_steps
    }
  }

Successful response:

  {
    "video_base64":  str,    # base64-encoded MP4
    "size_bytes":    int,
    "num_frames":    int,
    "duration":      float,  # actual (snapped to 8K+1)
    "pipeline":      str,
    "timings": { "load_s": float, "denoise_s": float, "encode_s": float, "total_s": float }
  }
"""

from __future__ import annotations

# PYTORCH_CUDA_ALLOC_CONF must be set before torch imports.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import base64
import logging
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

import runpod
import torch

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.constants import (
    DEFAULT_NEGATIVE_PROMPT,
    LTX_2_3_HQ_PARAMS,
)
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import OffloadMode


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ltx2.handler")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/runpod-volume/ltx2-models"))
DEFAULT_PIPELINE = os.environ.get("LTX2_DEFAULT_PIPELINE", "distilled")

# Filenames the prepare_volume.sh script lays down. If the user renamed
# checkpoints, set these env vars to override.
PATHS = {
    "checkpoint":           os.environ.get("LTX2_CHECKPOINT",           "ltx-2.3-22b-dev.safetensors"),
    "distilled_checkpoint": os.environ.get("LTX2_DISTILLED_CHECKPOINT", "ltx-2.3-22b-distilled-1.1.safetensors"),
    "distilled_lora":       os.environ.get("LTX2_DISTILLED_LORA",       "ltx-2.3-22b-distilled-lora-384-1.1.safetensors"),
    "upsampler":            os.environ.get("LTX2_UPSAMPLER",            "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
    "gemma":                os.environ.get("LTX2_GEMMA_DIR",            "gemma-3-12b-it-qat-q4_0-unquantized"),
}


# --- Pipeline cache (one instance per pipeline, per worker) -----------------

_pipelines: dict[str, object] = {}


def _build_pipeline(name: str):
    if name == "distilled":
        return DistilledPipeline(
            distilled_checkpoint_path=str(MODELS_DIR / PATHS["distilled_checkpoint"]),
            gemma_root=str(MODELS_DIR / PATHS["gemma"]),
            spatial_upsampler_path=str(MODELS_DIR / PATHS["upsampler"]),
            loras=[],
            quantization=None,
            torch_compile=False,
            offload_mode=OffloadMode.NONE,
        )
    if name == "two-stages-hq":
        distilled_lora = [LoraPathStrengthAndSDOps(
            str(MODELS_DIR / PATHS["distilled_lora"]),
            1.0,
            LTXV_LORA_COMFY_RENAMING_MAP,
        )]
        return TI2VidTwoStagesHQPipeline(
            checkpoint_path=str(MODELS_DIR / PATHS["checkpoint"]),
            distilled_lora=distilled_lora,
            distilled_lora_strength_stage_1=0.25,
            distilled_lora_strength_stage_2=0.5,
            spatial_upsampler_path=str(MODELS_DIR / PATHS["upsampler"]),
            gemma_root=str(MODELS_DIR / PATHS["gemma"]),
            loras=(),
            quantization=None,
            torch_compile=False,
            offload_mode=OffloadMode.NONE,
        )
    raise ValueError(f"unknown pipeline: {name!r}")


def get_pipeline(name: str):
    if name not in _pipelines:
        t0 = time.time()
        log.info("Building pipeline %s ...", name)
        _pipelines[name] = _build_pipeline(name)
        log.info("Pipeline %s built in %.2fs", name, time.time() - t0)
    return _pipelines[name]


# --- Helpers ----------------------------------------------------------------

def snap_num_frames(duration_s: float, frame_rate: float) -> int:
    target = duration_s * frame_rate
    k = max(0, round((target - 1) / 8))
    return 8 * k + 1


def fetch_image(src: str | None, dest: str) -> str | None:
    if not src:
        return None
    if src.startswith(("http://", "https://")):
        log.info("Downloading image from URL ...")
        urllib.request.urlretrieve(src, dest)
        return dest
    payload = src.split(",", 1)[1] if "," in src and ";base64" in src else src
    Path(dest).write_bytes(base64.b64decode(payload))
    return dest


# --- Handler ----------------------------------------------------------------

@torch.inference_mode()
def handler(event: dict) -> dict:
    t_total = time.time()
    try:
        inp = event.get("input") or {}
        prompt = inp.get("prompt")
        if not prompt:
            return {"error": "Missing required field 'prompt'"}

        pipeline_name = inp.get("pipeline", DEFAULT_PIPELINE)
        if pipeline_name not in ("distilled", "two-stages-hq"):
            return {"error": f"pipeline must be 'distilled' or 'two-stages-hq', got {pipeline_name!r}"}

        duration = float(inp.get("duration", 5.0))
        frame_rate = float(inp.get("frame_rate", 24.0))
        height = int(inp.get("height", 704))
        width = int(inp.get("width", 1280))
        seed = int(inp.get("seed", 42))
        image_src = inp.get("image")
        image_strength = float(inp.get("image_strength", 1.0))
        no_audio = bool(inp.get("no_audio", True))
        negative_prompt = inp.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT
        steps_override = inp.get("num_inference_steps")

        if height % 64 != 0 or width % 64 != 0:
            return {"error": f"height and width must be multiples of 64 (got {height}x{width})"}

        num_frames = snap_num_frames(duration, frame_rate)
        effective_duration = (num_frames - 1) / frame_rate
        log.info("Request: %s | %dx%d | %d frames @ %.2f fps (%.2fs)",
                 pipeline_name, height, width, num_frames, frame_rate, effective_duration)

        # Build pipeline (first call on this worker is slow; subsequent reuse)
        t0 = time.time()
        pipe = get_pipeline(pipeline_name)
        load_s = time.time() - t0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_path = fetch_image(image_src, str(tmp_dir / "input.jpg"))
            images = []
            if img_path:
                images.append(ImageConditioningInput(
                    path=img_path, frame_idx=0, strength=image_strength,
                ))

            tiling = TilingConfig.default()
            chunks = get_video_chunks_number(num_frames, tiling)

            t_denoise = time.time()
            if pipeline_name == "distilled":
                video, audio = pipe(
                    prompt=prompt,
                    seed=seed,
                    height=height, width=width,
                    num_frames=num_frames, frame_rate=frame_rate,
                    images=images,
                    tiling_config=tiling,
                )
            else:
                steps = int(steps_override) if steps_override else LTX_2_3_HQ_PARAMS.num_inference_steps
                video, audio = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    height=height, width=width,
                    num_frames=num_frames, frame_rate=frame_rate,
                    num_inference_steps=steps,
                    video_guider_params=LTX_2_3_HQ_PARAMS.video_guider_params,
                    audio_guider_params=LTX_2_3_HQ_PARAMS.audio_guider_params,
                    images=images,
                    tiling_config=tiling,
                    max_batch_size=4,
                )
            denoise_s = time.time() - t_denoise

            out_path = str(tmp_dir / "out.mp4")
            t_encode = time.time()
            encode_video(
                video=video, fps=frame_rate,
                audio=audio if not no_audio else None,
                output_path=out_path,
                video_chunks_number=chunks,
            )
            encode_s = time.time() - t_encode

            video_bytes = Path(out_path).read_bytes()
            video_b64 = base64.b64encode(video_bytes).decode()

        total_s = time.time() - t_total
        log.info("Done in %.1fs (load=%.1fs denoise=%.1fs encode=%.1fs) — %d bytes",
                 total_s, load_s, denoise_s, encode_s, len(video_bytes))

        return {
            "video_base64": video_b64,
            "size_bytes": len(video_bytes),
            "num_frames": num_frames,
            "duration": effective_duration,
            "pipeline": pipeline_name,
            "timings": {
                "load_s": round(load_s, 2),
                "denoise_s": round(denoise_s, 2),
                "encode_s": round(encode_s, 2),
                "total_s": round(total_s, 2),
            },
        }

    except Exception as e:
        log.error("Handler error: %s", e)
        log.error(traceback.format_exc())
        return {"error": str(e), "traceback": traceback.format_exc()}


# Optional: pre-warm the default pipeline at module load (cold-start cost is
# spent during container init instead of first request). The 22B weights still
# lazy-load on first inference call.
if os.environ.get("LTX2_PREWARM", "1") == "1":
    try:
        get_pipeline(DEFAULT_PIPELINE)
    except Exception as e:
        log.warning("Pre-warm failed (will retry on first request): %s", e)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
