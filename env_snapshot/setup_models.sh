#!/usr/bin/env bash
# Setup script for an LTX-2.3 inference environment on RunPod / Linux.
#
# Installs the ltx-core and ltx-pipelines packages from this repo and downloads
# the model files the runner expects under $MODELS_DIR (default: ./models).
#
# Usage:
#   bash scripts/setup_models.sh                              # install pkgs + download all models
#   MODELS_DIR=/workspace/ltx2-models bash scripts/setup_models.sh
#   SKIP_DOWNLOAD=1 bash scripts/setup_models.sh              # only install python deps
#   ONLY_DISTILLED=1 bash scripts/setup_models.sh             # skip the full 22B checkpoint

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
PYTHON="${PYTHON:-python}"

echo "[setup] repo root: ${REPO_ROOT}"
echo "[setup] models dir: ${MODELS_DIR}"
echo "[setup] python:     ${PYTHON}"

# ---- Python packages -------------------------------------------------------
echo "[setup] installing ltx-core and ltx-pipelines (editable)…"
"${PYTHON}" -m pip install --upgrade pip
"${PYTHON}" -m pip install -e "${REPO_ROOT}/packages/ltx-core"
"${PYTHON}" -m pip install -e "${REPO_ROOT}/packages/ltx-pipelines"

# Optional Hopper-specific speedups (best-effort; failures are non-fatal)
if [[ "${INSTALL_ATTN_OPTS:-1}" == "1" ]]; then
    echo "[setup] (optional) installing xformers / tensorrt_llm for Hopper…"
    "${PYTHON}" -m pip install xformers || echo "[setup] xformers install skipped"
    "${PYTHON}" -m pip install tensorrt_llm || \
        echo "[setup] tensorrt_llm install skipped — needed only for --quantization fp8-scaled-mm"
fi

# ---- Model downloads -------------------------------------------------------
if [[ "${SKIP_DOWNLOAD:-0}" == "1" ]]; then
    echo "[setup] SKIP_DOWNLOAD=1 — done."
    exit 0
fi

mkdir -p "${MODELS_DIR}"

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "[setup] installing huggingface_hub[cli]…"
    "${PYTHON}" -m pip install -U "huggingface_hub[cli]"
fi

download() {
    local repo="$1" file="$2"
    if [[ -f "${MODELS_DIR}/${file}" ]]; then
        echo "[setup] already present: ${file}"
        return
    fi
    echo "[setup] downloading ${file} from ${repo}"
    huggingface-cli download "${repo}" "${file}" --local-dir "${MODELS_DIR}" --local-dir-use-symlinks False
}

# Full 22B checkpoint (skip if ONLY_DISTILLED=1)
if [[ "${ONLY_DISTILLED:-0}" != "1" ]]; then
    download "Lightricks/LTX-2.3" "ltx-2.3-22b-dev.safetensors"
fi
# Distilled checkpoint (needed for --pipeline distilled)
download "Lightricks/LTX-2.3" "ltx-2.3-22b-distilled-1.1.safetensors"
# Distilled LoRA used by both two-stage pipelines
download "Lightricks/LTX-2.3" "ltx-2.3-22b-distilled-lora-384-1.1.safetensors"
# 2x spatial upsampler
download "Lightricks/LTX-2.3" "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

# Gemma 3 text encoder (whole repo into a sub-directory)
GEMMA_DIR="${MODELS_DIR}/gemma-3-12b-it-qat-q4_0-unquantized"
if [[ ! -d "${GEMMA_DIR}" ]] || [[ -z "$(ls -A "${GEMMA_DIR}" 2>/dev/null)" ]]; then
    echo "[setup] downloading Gemma 3 text encoder…"
    huggingface-cli download \
        "google/gemma-3-12b-it-qat-q4_0-unquantized" \
        --local-dir "${GEMMA_DIR}" --local-dir-use-symlinks False
else
    echo "[setup] Gemma directory already populated: ${GEMMA_DIR}"
fi

cat <<EOF

[setup] done.

Models in:  ${MODELS_DIR}
Run a test:

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  ${PYTHON} ${REPO_ROOT}/scripts/run_ltx2.py \\
      --prompt "Cinematic dolly shot of a misty forest at dawn, soft sunbeams" \\
      --duration 4.8 \\
      --models-dir "${MODELS_DIR}" \\
      --output out.mp4
EOF
