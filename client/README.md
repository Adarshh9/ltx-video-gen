# LTX-2 Endpoint Client

Local test client for the LTX-2 RunPod serverless endpoint defined in
[`../serverless/`](../serverless/README.md).

## Install

```bash
# only dependency — anything Python ≥ 3.9 with requests
pip install requests
```

## Set credentials

Get these from RunPod after you deploy the endpoint (see
[`../serverless/README.md`](../serverless/README.md) §5–6):

```bash
export RUNPOD_API_KEY=rpa_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
export RUNPOD_ENDPOINT_ID=xxxxxxxxxxxxxxxx
```

Persist them to `~/.bashrc` / `~/.zshrc` / your `.env` file if you'll use them often.

## Quick tests

### Text-to-video (distilled, sync)

```bash
python client/call_endpoint.py \
    --prompt "A neon-lit Tokyo street at night, slow dolly forward, light rain on pavement, cinematic" \
    --pipeline distilled \
    --duration 5 --frame-rate 24 \
    --height 704 --width 1280 \
    --output t2v.mp4
```

Expected wall-clock: **~40 s cold** / **~30 s warm** on A100 80GB.

### Image-to-video (distilled, sync)

```bash
python client/call_endpoint.py \
    --prompt "The subject smiles and turns slowly toward the camera, gentle breeze in the hair" \
    --image ./scene4.jpg \
    --image-strength 1.0 \
    --pipeline distilled \
    --duration 5 \
    --height 1024 --width 1024 \
    --output i2v.mp4
```

The script base64-encodes the local image and embeds it in the request. You can
also pass an `http(s)://` URL — the server downloads it directly.

### High-quality run (async — required, takes minutes)

```bash
python client/call_endpoint.py \
    --prompt "..." \
    --image ./scene4.jpg \
    --pipeline two-stages-hq \
    --duration 5 \
    --height 1024 --width 1024 \
    --async-mode \
    --output i2v_hq.mp4
```

The script submits to `/run`, then polls `/status/<id>` every 5 s until the job
completes. You'll see status transitions (`IN_QUEUE → IN_PROGRESS → COMPLETED`)
streamed to stderr.

## CLI reference

| Flag | Default | Purpose |
| --- | --- | --- |
| `--prompt` | **required** | Video description |
| `--negative-prompt` | server default | What to avoid |
| `--image` | – | Local path **or** http(s) URL — enables image-to-video |
| `--image-strength` | `1.0` | How locked frame 0 is to the input image |
| `--pipeline` | `distilled` | `distilled` (fast) or `two-stages-hq` (best quality) |
| `--duration` | `5.0` | Seconds (server snaps to nearest valid 8K+1 frames) |
| `--frame-rate` | `24.0` | fps |
| `--height` / `--width` | `704 / 1280` | Multiples of 64 |
| `--seed` | `42` | Reproducibility |
| `--audio` / `--no-audio` | `--no-audio` | Mux generated audio into MP4 |
| `--num-inference-steps` | server default | HQ-only override |
| `--output` | `output.mp4` | Where to save the MP4 locally |
| `--async-mode` | off | Use `/run` + polling instead of `/runsync` |
| `--poll-every` | `5.0` | Polling interval (s) in async mode |

## Tips

- **Sync vs async:** `/runsync` has a 90-second hard limit. Distilled at ≤1 Mpix
  fits comfortably; HQ rarely does — use `--async-mode` for HQ.
- **Response size:** the handler returns base64-encoded MP4. RunPod caps
  responses at ~20 MB (sync) / ~10 MB (async); typical distilled 720p clips are
  2–7 MB. If you hit "response too large", lower `--height/--width` or
  `--duration`.
- **Concurrent calls:** each worker handles one job at a time. Raise the
  endpoint's "Max Workers" if you want parallelism.
- **Cold-start latency:** first call after a quiet period takes an extra ~30–60 s
  for model load. Set "Min Workers ≥ 1" on RunPod to keep one worker warm.

## Sanity-check with curl

If the Python client misbehaves, isolate to the network layer:

```bash
curl -X POST "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/runsync" \
    -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{"input":{"prompt":"test","pipeline":"distilled","duration":1,"height":256,"width":256}}' \
    | python -c "import sys,json; d=json.load(sys.stdin); o=d.get('output',{}); print({k:v for k,v in o.items() if k!='video_base64'})"
```

This sends the smallest possible request, then strips the base64 video from the
response so you can read the metadata cleanly.
