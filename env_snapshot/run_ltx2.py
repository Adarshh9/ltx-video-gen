"""LTX-2 text/image-to-video runner.

Single entry-point for running LTX-2.3 text-to-video or image-to-video on an
H100 (Hopper) GPU. Tuned defaults: FP8 scaled MM, torch.compile, batched
guidance passes, no offloading.

The most important user-facing arg is `--duration` (seconds). `num_frames` is
derived from `duration * frame_rate` and snapped to the nearest valid `8K+1`
value the model requires.

Quick usage
-----------
Text-to-video (default: best quality, ~4.8s at 25 fps, 1088x1920):

    python scripts/run_ltx2.py \
        --prompt "A neon-lit night street in Tokyo, slow dolly forward, rain on pavement" \
        --duration 4.8 \
        --output out.mp4 \
        --models-dir /workspace/ltx2-models

Image-to-video (image conditions frame 0):

    python scripts/run_ltx2.py \
        --prompt "The subject smiles and turns to the camera" \
        --image input.jpg \
        --duration 5 \
        --output out.mp4 \
        --models-dir /workspace/ltx2-models

Pipeline choices
----------------
- `two-stages-hq` (default): res_2s second-order sampler, ~15 steps, best quality
- `two-stages`:              Euler sampler, ~30 steps, recommended balanced
- `distilled`:               8+4 fixed sigmas, fastest

Model files expected under `--models-dir`:

  ltx-2.3-22b-dev.safetensors                       (full checkpoint)
  ltx-2.3-22b-distilled-1.1.safetensors             (distilled checkpoint; only for --pipeline distilled)
  ltx-2.3-22b-distilled-lora-384-1.1.safetensors    (distilled LoRA; needed for two-stages*)
  ltx-2.3-spatial-upscaler-x2-1.1.safetensors       (spatial upsampler)
  gemma-3-12b-it-qat-q4_0-unquantized/              (Gemma 3 text encoder directory)

Override any of the above with explicit `--checkpoint`, `--distilled-checkpoint`,
`--upsampler`, `--distilled-lora`, `--gemma`.
"""

from __future__ import annotations

import os

# Must be set BEFORE torch / CUDA init. Helps fragmentation with large 22B model
# and is required by the FP8 quantization paths (per ltx-pipelines README).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import logging
import sys
from pathlib import Path

import torch

from ltx_core.components.guiders import MultiModalGuiderParams
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_core.quantization import QuantizationPolicy
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline
from ltx_pipelines.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.constants import (
    DEFAULT_IMAGE_CRF,
    DEFAULT_NEGATIVE_PROMPT,
    LTX_2_3_HQ_PARAMS,
    LTX_2_3_PARAMS,
)
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import OffloadMode


DEFAULT_MODEL_FILES = {
    "checkpoint": "ltx-2.3-22b-dev.safetensors",
    "distilled_checkpoint": "ltx-2.3-22b-distilled-1.1.safetensors",
    "distilled_lora": "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
    "upsampler": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    "gemma": "gemma-3-12b-it-qat-q4_0-unquantized",
}

ASPECT_PRESETS = {
    # (height, width) – both multiples of 64. Chosen close to the model's
    # native HQ resolution budget (1088x1920 ≈ 2.09M px).
    "16:9": (1088, 1920),
    "9:16": (1920, 1088),
    "1:1":  (1408, 1408),
    "4:3":  (1280, 1664),
    "3:4":  (1664, 1280),
}


def snap_num_frames(duration_s: float, frame_rate: float) -> int:
    """Return the closest `8K+1` frame count for `duration_s` at `frame_rate`.

    LTX-2 requires `num_frames = 8K + 1` (K >= 0). We pick K minimising the
    absolute difference to `duration_s * frame_rate - 1`, clamped to >= 0.
    """
    target = duration_s * frame_rate
    k = round((target - 1) / 8)
    k = max(0, k)
    return 8 * k + 1


def resolve_path(value: str | os.PathLike | None) -> str | None:
    if value is None:
        return None
    return str(Path(value).expanduser().resolve().as_posix())


def resolve_models(args: argparse.Namespace) -> dict[str, str | None]:
    """Resolve checkpoint / lora / upsampler / gemma paths, optionally from --models-dir."""
    root = Path(args.models_dir).expanduser().resolve() if args.models_dir else None

    def pick(explicit: str | None, key: str) -> str | None:
        if explicit:
            return resolve_path(explicit)
        if root is None:
            return None
        candidate = root / DEFAULT_MODEL_FILES[key]
        return str(candidate.as_posix()) if candidate.exists() else None

    return {
        "checkpoint": pick(args.checkpoint, "checkpoint"),
        "distilled_checkpoint": pick(args.distilled_checkpoint, "distilled_checkpoint"),
        "distilled_lora": pick(args.distilled_lora, "distilled_lora"),
        "upsampler": pick(args.upsampler, "upsampler"),
        "gemma": pick(args.gemma, "gemma"),
    }


def require(name: str, value: str | None) -> str:
    if not value:
        raise SystemExit(
            f"Missing model path for `{name}`. Provide --models-dir or the explicit "
            f"flag (--{name.replace('_', '-')})."
        )
    return value


def parse_lora_specs(specs: list[list[str]]) -> list[LoraPathStrengthAndSDOps]:
    out: list[LoraPathStrengthAndSDOps] = []
    for spec in specs or []:
        if len(spec) not in (1, 2):
            raise SystemExit(f"--lora expects PATH [STRENGTH], got: {spec!r}")
        path = resolve_path(spec[0])
        strength = float(spec[1]) if len(spec) == 2 else 1.0
        out.append(LoraPathStrengthAndSDOps(path, strength, LTXV_LORA_COMFY_RENAMING_MAP))
    return out


def build_quantization(name: str, checkpoint_path: str) -> QuantizationPolicy | None:
    if name == "none":
        return None
    if name == "fp8-cast":
        return QuantizationPolicy.fp8_cast()
    if name == "fp8-scaled-mm":
        return QuantizationPolicy.fp8_scaled_mm(checkpoint_path)
    raise ValueError(f"unknown quantization: {name}")


def pick_resolution(args: argparse.Namespace, default_h: int, default_w: int) -> tuple[int, int]:
    if args.height and args.width:
        return args.height, args.width
    if args.aspect:
        return ASPECT_PRESETS[args.aspect]
    return default_h, default_w


def make_video_guider(args: argparse.Namespace, base: MultiModalGuiderParams) -> MultiModalGuiderParams:
    return MultiModalGuiderParams(
        cfg_scale=args.cfg_scale if args.cfg_scale is not None else base.cfg_scale,
        stg_scale=args.stg_scale if args.stg_scale is not None else base.stg_scale,
        rescale_scale=base.rescale_scale,
        modality_scale=base.modality_scale,
        skip_step=base.skip_step,
        stg_blocks=base.stg_blocks,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_ltx2",
        description="LTX-2 text/image-to-video runner (duration-driven, H100-tuned).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Prompt / output
    p.add_argument("--prompt", required=True, help="Text prompt describing the desired video.")
    p.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    p.add_argument("--output", "--output-path", dest="output", default="output.mp4",
                   help="Output MP4 path.")
    p.add_argument("--image", default=None,
                   help="Optional path to an input image (enables image-to-video). Conditions frame 0.")
    p.add_argument("--image-strength", type=float, default=1.0)
    p.add_argument("--image-crf", type=int, default=DEFAULT_IMAGE_CRF,
                   help="H.264 CRF used when re-encoding the input image latent (lower = sharper).")
    p.add_argument("--audio", action=argparse.BooleanOptionalAction, default=True,
                   help="Mux the model-generated audio track into the output MP4. "
                        "Use --no-audio for a silent MP4 (audio is still computed by the model — "
                        "it's tightly coupled to video denoising — but is dropped at mux time).")

    # Duration / motion. `--duration` is the primary control.
    p.add_argument("--duration", type=float, default=4.8,
                   help="Output duration in seconds. num_frames is derived and snapped to 8K+1.")
    p.add_argument("--frame-rate", type=float, default=25.0,
                   help="Output frame rate (fps).")
    p.add_argument("--num-frames", type=int, default=None,
                   help="Override the frame count directly (must be 8K+1). If set, --duration is ignored.")

    # Resolution
    p.add_argument("--height", type=int, default=None, help="Output height (divisible by 64).")
    p.add_argument("--width", type=int, default=None, help="Output width (divisible by 64).")
    p.add_argument("--aspect", choices=list(ASPECT_PRESETS.keys()), default=None,
                   help="Aspect-ratio preset, used when --height/--width are not set.")

    # Pipeline
    p.add_argument("--pipeline", choices=["two-stages-hq", "two-stages", "distilled"],
                   default="two-stages-hq",
                   help="two-stages-hq = best quality (res_2s, ~15 steps). "
                        "two-stages = balanced (Euler, ~30 steps). "
                        "distilled = fastest (8+4 fixed sigmas).")

    # Model paths
    p.add_argument("--models-dir", default=None,
                   help="Root dir holding model files; resolves all paths by convention.")
    p.add_argument("--checkpoint", default=None, help="Full LTX-2.3 checkpoint (.safetensors).")
    p.add_argument("--distilled-checkpoint", default=None,
                   help="Distilled LTX-2.3 checkpoint, used by --pipeline distilled.")
    p.add_argument("--distilled-lora", default=None,
                   help="Distilled LoRA (used by two-stage pipelines).")
    p.add_argument("--upsampler", default=None, help="Spatial upsampler checkpoint.")
    p.add_argument("--gemma", default=None, help="Gemma 3 text-encoder directory.")
    p.add_argument("--lora", action="append", nargs="+", metavar=("PATH", "STRENGTH"),
                   default=[], help="Extra LoRA(s). Repeatable. Optional strength after path.")

    # Quality / sampling knobs
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-inference-steps", type=int, default=None,
                   help="Override scheduler step count (full / HQ only). Distilled ignores this.")
    p.add_argument("--cfg-scale", type=float, default=None, help="Override video CFG scale.")
    p.add_argument("--stg-scale", type=float, default=None, help="Override video STG scale.")
    p.add_argument("--enhance-prompt", action="store_true",
                   help="Use Gemma to expand the user prompt before encoding.")
    # HQ-specific knobs
    p.add_argument("--ds1-strength", type=float, default=0.25,
                   help="Distilled-LoRA strength applied to HQ stage 1.")
    p.add_argument("--ds2-strength", type=float, default=0.5,
                   help="Distilled-LoRA strength applied to HQ stage 2.")
    # Distilled-LoRA strength for the non-HQ two-stage pipeline (stage 2 only).
    p.add_argument("--distilled-lora-strength", type=float, default=1.0,
                   help="Distilled-LoRA strength for `two-stages` stage 2.")

    # Optimization (H100 defaults)
    p.add_argument("--quantization", choices=["fp8-scaled-mm", "fp8-cast", "none"],
                   default="fp8-scaled-mm",
                   help="FP8 policy. fp8-scaled-mm is the Hopper-native fast path.")
    p.add_argument("--no-compile", action="store_true",
                   help="Disable torch.compile for transformer blocks (default: enabled).")
    p.add_argument("--max-batch-size", type=int, default=4,
                   help="Max transformer batch size; 4 batches all CFG+STG+modality passes.")
    p.add_argument("--offload", choices=["none", "cpu", "disk"], default="none",
                   help="Weight offloading. H100 has plenty of VRAM so default is none.")
    return p


def build_pipeline(args: argparse.Namespace, paths: dict[str, str | None]):
    """Instantiate the chosen pipeline. Returns (pipeline, defaults_height, defaults_width)."""
    offload = OffloadMode(args.offload)
    extra_loras = parse_lora_specs(args.lora)
    compile_blocks = not args.no_compile

    if args.pipeline == "distilled":
        ckpt = require("distilled_checkpoint", paths["distilled_checkpoint"])
        quant = build_quantization(args.quantization, ckpt)
        pipe = DistilledPipeline(
            distilled_checkpoint_path=ckpt,
            gemma_root=require("gemma", paths["gemma"]),
            spatial_upsampler_path=require("upsampler", paths["upsampler"]),
            loras=extra_loras,
            quantization=quant,
            torch_compile=compile_blocks,
            offload_mode=offload,
        )
        defaults_h, defaults_w = LTX_2_3_PARAMS.stage_2_height, LTX_2_3_PARAMS.stage_2_width
        return pipe, defaults_h, defaults_w

    ckpt = require("checkpoint", paths["checkpoint"])
    quant = build_quantization(args.quantization, ckpt)
    distilled_lora_path = require("distilled_lora", paths["distilled_lora"])

    if args.pipeline == "two-stages-hq":
        distilled_lora = [LoraPathStrengthAndSDOps(
            distilled_lora_path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP,
        )]
        pipe = TI2VidTwoStagesHQPipeline(
            checkpoint_path=ckpt,
            distilled_lora=distilled_lora,
            distilled_lora_strength_stage_1=args.ds1_strength,
            distilled_lora_strength_stage_2=args.ds2_strength,
            spatial_upsampler_path=require("upsampler", paths["upsampler"]),
            gemma_root=require("gemma", paths["gemma"]),
            loras=tuple(extra_loras),
            quantization=quant,
            torch_compile=compile_blocks,
            offload_mode=offload,
        )
        defaults_h, defaults_w = LTX_2_3_HQ_PARAMS.stage_2_height, LTX_2_3_HQ_PARAMS.stage_2_width
        return pipe, defaults_h, defaults_w

    # two-stages (Euler)
    distilled_lora = [LoraPathStrengthAndSDOps(
        distilled_lora_path, args.distilled_lora_strength, LTXV_LORA_COMFY_RENAMING_MAP,
    )]
    pipe = TI2VidTwoStagesPipeline(
        checkpoint_path=ckpt,
        distilled_lora=distilled_lora,
        spatial_upsampler_path=require("upsampler", paths["upsampler"]),
        gemma_root=require("gemma", paths["gemma"]),
        loras=extra_loras,
        quantization=quant,
        torch_compile=compile_blocks,
        offload_mode=offload,
    )
    defaults_h, defaults_w = LTX_2_3_PARAMS.stage_2_height, LTX_2_3_PARAMS.stage_2_width
    return pipe, defaults_h, defaults_w


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("run_ltx2")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This script requires an NVIDIA GPU.")

    # Frame count from duration (or explicit override)
    if args.num_frames is not None:
        num_frames = args.num_frames
        if (num_frames - 1) % 8 != 0:
            raise SystemExit(f"--num-frames must be 8K+1, got {num_frames}.")
    else:
        num_frames = snap_num_frames(args.duration, args.frame_rate)
    effective_duration = (num_frames - 1) / args.frame_rate
    log.info(
        "Frames: %d @ %.3f fps  =>  duration %.3fs (requested %.3fs)",
        num_frames, args.frame_rate, effective_duration, args.duration,
    )

    # Resolve model paths
    paths = resolve_models(args)
    pipe, default_h, default_w = build_pipeline(args, paths)
    height, width = pick_resolution(args, default_h, default_w)
    if height % 64 or width % 64:
        raise SystemExit(f"Two-stage pipelines require H,W divisible by 64 (got {height}x{width}).")
    log.info("Output resolution: %dx%d (HxW)", height, width)

    # Image conditioning
    images: list[ImageConditioningInput] = []
    if args.image:
        images.append(ImageConditioningInput(
            path=resolve_path(args.image),
            frame_idx=0,
            strength=args.image_strength,
            crf=args.image_crf,
        ))

    # Guider params per pipeline default
    if args.pipeline == "two-stages-hq":
        base_v = LTX_2_3_HQ_PARAMS.video_guider_params
        base_a = LTX_2_3_HQ_PARAMS.audio_guider_params
        default_steps = LTX_2_3_HQ_PARAMS.num_inference_steps
    else:
        base_v = LTX_2_3_PARAMS.video_guider_params
        base_a = LTX_2_3_PARAMS.audio_guider_params
        default_steps = LTX_2_3_PARAMS.num_inference_steps
    video_guider = make_video_guider(args, base_v)
    audio_guider = base_a  # untouched; defaults work well

    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(num_frames, tiling_config)

    # Build kwargs differently per pipeline – distilled ignores guider / step args.
    output_path = resolve_path(args.output)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    log.info("Pipeline: %s  | quantization=%s  | compile=%s  | offload=%s  | max_batch_size=%d",
             args.pipeline, args.quantization, not args.no_compile,
             args.offload, args.max_batch_size)

    if args.pipeline == "distilled":
        video, audio = pipe(
            prompt=args.prompt,
            seed=args.seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=args.frame_rate,
            images=images,
            tiling_config=tiling_config,
            enhance_prompt=args.enhance_prompt,
        )
    else:
        num_steps = args.num_inference_steps if args.num_inference_steps is not None else default_steps
        log.info("num_inference_steps: %d", num_steps)
        video, audio = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=args.frame_rate,
            num_inference_steps=num_steps,
            video_guider_params=video_guider,
            audio_guider_params=audio_guider,
            images=images,
            tiling_config=tiling_config,
            enhance_prompt=args.enhance_prompt,
            max_batch_size=args.max_batch_size,
        )

    encode_video(
        video=video,
        fps=args.frame_rate,
        audio=audio if args.audio else None,
        output_path=output_path,
        video_chunks_number=video_chunks_number,
    )
    log.info("Wrote %s%s", output_path, "" if args.audio else " (silent — --no-audio)")


if __name__ == "__main__":
    sys.exit(main())
