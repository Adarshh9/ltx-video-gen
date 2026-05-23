#!/usr/bin/env bash
# One-time: populate the RunPod Network Volume with LTX-2.3 model weights.
#
# Usage:
#   1. Create a Network Volume on RunPod (200 GB recommended).
#   2. Deploy a small CPU/GPU pod with that volume attached at /runpod-volume.
#   3. SSH into the pod, set HF_TOKEN (required for the gated Gemma model),
#      and run this script:
#
#        export HF_TOKEN=hf_xxx_your_read_token
#        bash serverless/prepare_volume.sh
#
#   4. After it finishes, stop the pod. The serverless endpoint will mount
#      the volume read-only and read weights from MODELS_DIR.

set -euo pipefail

# Auto-detect the Network Volume mount point:
#   - On a regular RunPod Pod, the volume mounts at /workspace
#   - On a RunPod Serverless worker, the volume mounts at /runpod-volume
# Override either with VOLUME_ROOT=... or MODELS_DIR=...
if [[ -n "${VOLUME_ROOT:-}" ]]; then
    :   # user-specified, trust it
elif [[ -d /runpod-volume ]]; then
    VOLUME_ROOT=/runpod-volume
elif [[ -d /workspace ]]; then
    VOLUME_ROOT=/workspace
else
    echo "ERROR: no Network Volume mount found (looked for /runpod-volume and /workspace)."
    echo "       Attach a Network Volume to this pod, or pass VOLUME_ROOT=/path explicitly."
    exit 1
fi
MODELS_DIR="${MODELS_DIR:-${VOLUME_ROOT}/ltx2-models}"
echo "[prepare_volume] VOLUME_ROOT=$VOLUME_ROOT"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "ERROR: Set HF_TOKEN (read scope) in your shell env. Gemma is gated."
    exit 1
fi

mkdir -p "$MODELS_DIR"
echo "[prepare_volume] writing to $MODELS_DIR"

# Install the HF CLI if missing
if ! command -v huggingface-cli >/dev/null 2>&1; then
    python -m pip install --upgrade pip
    python -m pip install -U "huggingface_hub[cli]"
fi

# Authenticate
huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true

download_to_root() {
    local repo="$1" file="$2"
    if [[ -f "$MODELS_DIR/$file" ]]; then
        echo "[prepare_volume] already present: $file"
        return 0
    fi
    echo "[prepare_volume] downloading: $file"
    huggingface-cli download "$repo" "$file" --local-dir "$MODELS_DIR"
}

# --- LTX-2.3 weights -------------------------------------------------------
# Full DiT (for two-stages-hq / two-stages pipelines)
download_to_root Lightricks/LTX-2.3 ltx-2.3-22b-dev.safetensors

# Distilled DiT (for the distilled pipeline)
download_to_root Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors

# Distilled LoRA used by stage 2 of two-stages-hq
download_to_root Lightricks/LTX-2.3 ltx-2.3-22b-distilled-lora-384-1.1.safetensors

# 2x spatial upsampler (used by all two-stage pipelines)
download_to_root Lightricks/LTX-2.3 ltx-2.3-spatial-upscaler-x2-1.1.safetensors

# --- Gemma 3 12B text encoder ---------------------------------------------
GEMMA_DIR="${MODELS_DIR}/gemma-3-12b-it-qat-q4_0-unquantized"
if [[ -d "$GEMMA_DIR" ]] && [[ -n "$(ls -A "$GEMMA_DIR" 2>/dev/null)" ]]; then
    echo "[prepare_volume] Gemma already present: $GEMMA_DIR"
else
    echo "[prepare_volume] downloading Gemma 3 12B"
    huggingface-cli download google/gemma-3-12b-it-qat-q4_0-unquantized \
        --local-dir "$GEMMA_DIR"
fi

echo
echo "[prepare_volume] DONE. Inventory:"
ls -lh "$MODELS_DIR"/*.safetensors 2>/dev/null || true
echo
echo "Gemma dir size: $(du -sh "$GEMMA_DIR" | cut -f1)"
echo
echo "Volume is ready. You can stop this pod now and deploy the serverless endpoint."
