# Restoring this LTX-2 environment

Tested on RunPod A100 80GB SXM4. Host driver: CUDA 12.8.

## Pod template
Use a PyTorch template **without** cu130 torch, or be ready to reinstall torch.
Recommended: runpod/pytorch:2.4.x-py3.11-cuda12.4.1-devel-ubuntu22.04

## One-shot restore
1. git clone https://github.com/Lightricks/LTX-2.git /workspace/LTX-2
2. cd /workspace/LTX-2 && git checkout $(cat /workspace/env_snapshot/ltx2-commit.txt)
3. git apply /workspace/env_snapshot/ltx2-patches.diff
4. cp /workspace/env_snapshot/run_ltx2.py scripts/run_ltx2.py
5. cp /workspace/env_snapshot/RUNPOD.md scripts/RUNPOD.md
6. pip install --upgrade pip
7. pip install -r /workspace/env_snapshot/requirements.txt
8. pip install -e packages/ltx-core
9. pip install -e packages/ltx-pipelines
10. python scripts/run_ltx2.py --help | head -10  # verify

## If pip resolves conflicts
pip install --force-reinstall $(cat /workspace/env_snapshot/critical-versions.txt | tr '\n' ' ')

## Models
See models-inventory.txt for paths and sizes. Re-download with:
  huggingface-cli download Lightricks/LTX-2.3 <file> --local-dir /workspace/ltx2-models
