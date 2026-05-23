# LTX-2 inference image for RunPod Serverless.
#
# Build context = the LTX-2 repo root. Build with:
#   docker build -f serverless/Dockerfile -t ltx2-serverless .
#
# On RunPod, point the endpoint at this repo + Dockerfile path "serverless/Dockerfile".
# Models are NOT baked in; they live on a Network Volume mounted at /runpod-volume.

# Base image: PyTorch 2.4 + CUDA 12.4 on Python 3.11.
# Forward-compatible with host drivers >= 12.4 (covers RunPod A100 / H100 hosts).
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

# ffmpeg is needed by ltx_pipelines.utils.media_io for MP4 encoding/decoding.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Copy the whole repo into the image. .dockerignore strips weight directories,
# trainer package, git history, etc.
COPY . /app/LTX-2

# Apply the upstream multigpu-import bug fix idempotently. If the fork already
# committed the fix, sed leaves the file unchanged.
RUN sed -i \
    -e '/from ltx_pipelines.multigpu.delegating_builder import DelegatingBuilder/d' \
    -e 's/ | DelegatingBuilder\[LTXModel\]//' \
    /app/LTX-2/packages/ltx-pipelines/src/ltx_pipelines/utils/blocks.py

# Python deps. Editable installs of the two LTX packages keep imports identical
# to local dev.
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/LTX-2/serverless/requirements.txt && \
    pip install --no-cache-dir -e /app/LTX-2/packages/ltx-core && \
    pip install --no-cache-dir -e /app/LTX-2/packages/ltx-pipelines

# Runtime config
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/runpod-volume/ltx2-models \
    LTX2_DEFAULT_PIPELINE=distilled \
    HF_HUB_DISABLE_TELEMETRY=1

# RunPod serverless invokes the handler module directly.
CMD ["python", "-u", "/app/LTX-2/serverless/handler.py"]
