# Distilled, ~1 min on A100 80GB, 720p
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_ltx2.py \
    --prompt "..." \
    --image /workspace/input.jpg --image-strength 1.0 \
    --pipeline distilled \
    --duration 5 --frame-rate 24 \
    --height 1024 --width 1024 \
    --quantization none --offload none --no-audio \
    --models-dir /workspace/ltx2-models \
    --output /workspace/out.mp4

# HQ, ~9 min on A100 80GB, full res
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_ltx2.py \
    --prompt "..." \
    --image /workspace/input.jpg --image-strength 1.0 \
    --pipeline two-stages-hq \
    --duration 5 --frame-rate 24 \
    --height 1536 --width 2752 \
    --quantization none --offload none --no-audio \
    --max-batch-size 4 --num-inference-steps 15 \
    --models-dir /workspace/ltx2-models \
    --output /workspace/out_hq.mp4
