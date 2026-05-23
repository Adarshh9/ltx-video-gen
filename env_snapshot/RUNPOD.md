# LTX-2.3 on RunPod — Step-by-Step

Copy-paste guide for spinning up an H100 pod, installing this repo, downloading
the LTX-2.3 weights, and generating a 5-second test clip. Every command block is
self-contained; run them in order from your pod's SSH shell.

---

## 0. Create the pod (web console)

Open <https://runpod.io> → **Pods** → **Deploy**:

| Setting          | Recommended value                                                     |
| ---------------- | --------------------------------------------------------------------- |
| GPU              | **1 × H100 80 GB** (PCIe or SXM)                                      |
| Template         | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (or newer) |
| Container Disk   | **40 GB**                                                             |
| Volume Disk      | **200 GB** mounted at `/workspace`  (persists across pod restarts)    |
| Expose SSH       | ✅                                                                    |

> Why 200 GB volume? Distilled checkpoint 46 GB + Gemma 24 GB + dev checkpoint 46 GB
> + distilled LoRA 7.6 GB + upsampler 1 GB + outputs/cache headroom ≈ 150 GB.

Once it's running, click **Connect → SSH** and copy the `ssh root@... -p NNNNN` line.

---

## 1. Connect

```bash
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519
```

You should land in `/workspace` (the persistent volume).

---

## 2. Get the repo

```bash
cd /workspace
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2
```

If you have local changes (e.g. the `scripts/` folder we just built), push them
to your fork first and clone from there, or `scp` them up after step 3.

---

## 3. Install Python packages

Two options — pick one.

### 3a. With uv (fastest, what the upstream README uses)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

uv sync --frozen
source .venv/bin/activate
```

### 3b. With pip (works in any pre-existing PyTorch container)

The RunPod PyTorch template already ships with a working CUDA torch, so we only
add the LTX packages:

```bash
python -m pip install --upgrade pip
python -m pip install -e packages/ltx-core
python -m pip install -e packages/ltx-pipelines

# CUDA sanity check
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected: 2.4.x True NVIDIA H100 80GB ...
```

### Optional Hopper speedups

```bash
# FP8 scaled matmul (recommended for H100). Needed for --quantization fp8-scaled-mm
python -m pip install tensorrt_llm || echo "tensorrt_llm install skipped — fp8-cast still works"

# Memory-efficient attention
python -m pip install xformers
```

---

## 4. Download the model weights

```bash
python -m pip install -U "huggingface_hub[cli]"

# Put models on the persistent volume so they survive pod restarts
export MODELS_DIR=/workspace/ltx2-models
mkdir -p "$MODELS_DIR"

# --- Required for two-stages-hq (best quality) ---------------------------
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors                       --local-dir "$MODELS_DIR"
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-lora-384-1.1.safetensors    --local-dir "$MODELS_DIR"

# --- Required for the distilled pipeline (fastest) -----------------------
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors             --local-dir "$MODELS_DIR"

# --- Shared (needed by all pipelines) ------------------------------------
huggingface-cli download Lightricks/LTX-2.3 ltx-2.3-spatial-upscaler-x2-1.1.safetensors       --local-dir "$MODELS_DIR"
huggingface-cli download google/gemma-3-12b-it-qat-q4_0-unquantized                           --local-dir "$MODELS_DIR/gemma-3-12b-it-qat-q4_0-unquantized"
```

> You only need the `dev` checkpoint **or** the `distilled` checkpoint depending
> on which pipeline you'll run. Downloading both gives you full flexibility.
> Total disk if you grab everything: ≈ 125 GB.

If your pod was created from a fork that already includes `scripts/setup_models.sh`,
this is all wrapped into one command:

```bash
MODELS_DIR=/workspace/ltx2-models bash scripts/setup_models.sh
```

---

## 5. Sanity check (no model load, just import + arg parsing)

```bash
python scripts/run_ltx2.py --help | head -30
```

If you see the argparse help, all imports work. Good to go.

---

## 6. Generate a 5-second clip

### 6a. Recommended: best quality, two-stage HQ pipeline

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_ltx2.py \
    --prompt "Cinematic dolly forward through a misty pine forest at dawn, golden sunbeams filtering through trees, gentle camera glide, photorealistic, 35mm" \
    --pipeline two-stages-hq \
    --duration 5 \
    --frame-rate 24 \
    --aspect 16:9 \
    --quantization fp8-scaled-mm \
    --max-batch-size 4 \
    --models-dir /workspace/ltx2-models \
    --output /workspace/out_5s.mp4
```

**Notes**
- `--duration 5 --frame-rate 24` → exactly 121 frames (8K+1), 5.00 s.
- 16:9 → 1088 × 1920. Use `--aspect 9:16` for vertical (TikTok / Shorts).
- First run compiles the transformer → expect ~3–6 min of warm-up before
  any progress bar moves. Subsequent runs in the same process are much faster.
- If `tensorrt_llm` wasn't installed, swap to `--quantization fp8-cast`.

### 6b. Fastest: distilled pipeline (no CFG, fixed sigmas)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_ltx2.py \
    --prompt "A small orange tabby cat walks slowly across a sunlit wooden floor, photorealistic" \
    --pipeline distilled \
    --duration 5 \
    --frame-rate 24 \
    --aspect 16:9 \
    --quantization fp8-scaled-mm \
    --models-dir /workspace/ltx2-models \
    --output /workspace/out_5s_fast.mp4
```

### 6c. Image-to-video (single image at frame 0)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_ltx2.py \
    --prompt "The subject smiles and turns toward the camera, gentle breeze in the hair" \
    --image /workspace/input.jpg \
    --image-strength 1.0 \
    --pipeline two-stages-hq \
    --duration 5 \
    --frame-rate 24 \
    --aspect 9:16 \
    --quantization fp8-scaled-mm \
    --max-batch-size 4 \
    --models-dir /workspace/ltx2-models \
    --output /workspace/out_i2v.mp4
```

---

## 7. Pull the result back to your machine

From your **local** shell (not the pod):

```bash
scp -P <PORT> -i ~/.ssh/id_ed25519 root@<POD_IP>:/workspace/out_5s.mp4 ./
```

Or download via the web UI: **My Pods → … → Connect → Web Terminal / File browser**.

---

## 8. Stop or terminate the pod

- **Stop** (keeps volume, pause billing on GPU only): `Pods → ⋯ → Stop`. Next time you start it back up, all weights and code are still in `/workspace`.
- **Terminate** (deletes everything): only after you've pulled your outputs.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `CUDA out of memory` during stage 2 | drop `--aspect` to a smaller preset (e.g. `9:16` → `1:1`) or set `--height/--width` lower (multiples of 64) |
| `tensorrt_llm` import error | use `--quantization fp8-cast` (no extra deps, slightly slower) |
| `No module named ltx_pipelines` | re-run step 3 (`pip install -e packages/ltx-pipelines`) inside the venv you activated |
| `huggingface-cli: command not found` | `python -m pip install -U "huggingface_hub[cli]"` |
| First run is "stuck" with no progress | `torch.compile` is warming up — typical 3–6 min on first stage. Add `--no-compile` to skip compile if you want immediate progress at the cost of slower steps. |
| `Resolution ... is not divisible by 64` | use `--aspect` or pass `--height` / `--width` as multiples of 64 |

---

## Pipeline cheat sheet

| `--pipeline` value | Quality | Speed | Models used |
| --- | --- | --- | --- |
| `two-stages-hq` *(default)* | ★★★★★ | slow (~15 res_2s steps) | dev + distilled-lora + upsampler + gemma |
| `two-stages` | ★★★★☆ | medium (~30 Euler steps) | dev + distilled-lora + upsampler + gemma |
| `distilled` | ★★★★☆ | fast (8+4 fixed sigmas, no CFG) | distilled + upsampler + gemma |

## Key flags

| Flag | Default | Notes |
| --- | --- | --- |
| `--duration` | `4.8` | Seconds. Snaps `num_frames` to nearest valid `8K+1`. |
| `--frame-rate` | `25.0` | Use `24` for clean integer-second clips. |
| `--num-frames` | – | Direct override; must be `8K+1`. |
| `--aspect` | – | `16:9 / 9:16 / 1:1 / 4:3 / 3:4`. Sets H/W close to the model's native ~2 Mpix. |
| `--height / --width` | from `--aspect` or HQ default 1088×1920 | Must be multiples of 64. |
| `--seed` | `42` | Same seed = same output (given identical args + model). |
| `--quantization` | `fp8-scaled-mm` | `fp8-cast` for any-GPU; `none` for max fidelity. |
| `--max-batch-size` | `4` | Batch all guidance passes into one transformer call. |
| `--offload` | `none` | H100 has the VRAM. Use `cpu`/`disk` only on smaller GPUs. |
| `--enhance-prompt` | off | Lets Gemma rewrite/expand your prompt before encoding. |
