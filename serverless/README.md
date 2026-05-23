# LTX-2 on RunPod Serverless

End-to-end guide: push the LTX-2 fork to GitHub → populate a Network Volume with
model weights once → deploy a serverless endpoint that builds the Docker image
from GitHub → call it from your laptop.

```
                                +-------------------------+
                                |  GitHub: your fork      |
                                |  - serverless/Dockerfile|
                                |  - serverless/handler.py|
                                |  - packages/ltx-*       |
                                +-----------+-------------+
                                            |
                                            | RunPod fetches + builds
                                            v
                                +-------------------------+
                                |  Serverless workers     |
                                |  (A100/H100, cold-start |
                                |   ~30-60 s, then warm)  |
                                +-----+------------+------+
                                      |            |
                          mount RO    |            |  responds with
                                      v            v
                                +-----+------+   +------------+
                                | /runpod-   |   |  client/   |
                                | volume     |   | call_      |
                                | ltx2-models|   | endpoint.py|
                                | (~70 GB)   |   +------------+
                                +------------+
```

---

## One-time setup

### 1. Fork & push the LTX-2 repo

```bash
# On your laptop, inside the LTX-2 repo you already have
git remote add origin git@github.com:<YOUR_GH_USER>/LTX-2.git
git add serverless/ client/ scripts/ env_snapshot/   # whatever you want to commit
git commit -m "Add serverless handler, Dockerfile, client"
git push -u origin main
```

If the `blocks.py` multigpu patch isn't committed yet, commit it now — the
Dockerfile also sed-patches as a safety net, so either way works.

### 2. Create a Network Volume

RunPod console → **Storage → Network Volumes → Create**:

- **Region:** any with A100/H100 inventory (e.g. CA-MTL-1, US-OR-1)
- **Size:** **200 GB**
- Name it e.g. `ltx2-weights`

### 3. Populate the volume (one-time, ~30 min)

Deploy a small temporary pod just to download weights:

- **Pods → Deploy** → any GPU template (even cheapest works, you just need disk
  + network), 50 GB container disk, **attach the network volume** you just
  created at `/runpod-volume`.
- SSH in:

  ```bash
  export HF_TOKEN=hf_xxx_your_read_token         # gated Gemma needs this
  git clone https://github.com/<YOUR_GH_USER>/LTX-2.git
  cd LTX-2
  bash serverless/prepare_volume.sh
  ```

- Wait for downloads (~70 GB total, 5–30 min depending on RunPod's network).
- **Stop** the pod when done (volume persists).

### 4. Get an HF token (if you didn't already)

<https://huggingface.co/settings/tokens> → New token, **Read** scope. Used both
above (for `prepare_volume.sh`) and in the endpoint settings (optional — only
needed if the handler ever re-downloads).

### 5. Create the serverless endpoint

RunPod console → **Serverless → New Endpoint**:

| Field | Value |
| --- | --- |
| **Source** | GitHub → connect repo `<YOUR_GH_USER>/LTX-2` |
| **Branch** | `main` |
| **Dockerfile Path** | `serverless/Dockerfile` |
| **GPU** | **A100 80GB** (or H100). Minimum 80 GB VRAM for the full model. |
| **Min Workers** | 0 (cheap; cold start on demand) — or 1 if you need sub-30 s latency |
| **Max Workers** | start with 1; scale up later |
| **Idle Timeout** | 60 s |
| **Container Disk** | 30 GB |
| **Volume** | attach the `ltx2-weights` Network Volume at `/runpod-volume` |
| **Environment Variables** | `HF_TOKEN=hf_xxx` (optional), `MODELS_DIR=/runpod-volume/ltx2-models`, `LTX2_PREWARM=1` |

Click **Deploy**. RunPod will fetch your repo, build the Docker image (5–10 min
first time), and bring up the endpoint.

### 6. Grab credentials

- **Endpoint ID** — shown on the endpoint detail page (`<32-hex-chars>`)
- **API Key** — User → Settings → API Keys → New key

Save both as env vars locally:

```bash
export RUNPOD_ENDPOINT_ID=xxxxxxxxxxxxxxxx
export RUNPOD_API_KEY=rpa_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

---

## Test the endpoint

See [`client/README.md`](../client/README.md) for the local test script. Quick
smoke test from any shell:

```bash
curl -X POST "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/runsync" \
    -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{"input":{"prompt":"A neon-lit Tokyo street at night, slow dolly forward, light rain","pipeline":"distilled","duration":3,"height":704,"width":1280}}'
```

For a real test with proper image decoding, use the Python client:

```bash
python client/call_endpoint.py \
    --prompt "A neon-lit Tokyo street at night, slow dolly forward, light rain" \
    --duration 5 --pipeline distilled \
    --height 704 --width 1280 \
    --output out.mp4
```

---

## Endpoint API

### `POST /runsync` — synchronous, ≤ 90 s

Best for distilled pipeline + small resolution. Returns the full result inline.

### `POST /run` — asynchronous

Returns `{"id": "<job_id>", "status": "IN_QUEUE"}`. Poll `GET /status/<job_id>`
until `status == "COMPLETED"`. Use this for HQ runs that exceed 90 s.

### Input schema

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `prompt` | str | **required** | Text description of the video |
| `negative_prompt` | str | sensible default | What to avoid |
| `image` | str | – | base64 data **or** http(s) URL. Enables image-to-video. |
| `image_strength` | float | `1.0` | How locked frame-0 is to the image |
| `pipeline` | str | `"distilled"` | `"distilled"` or `"two-stages-hq"` |
| `duration` | float | `5.0` | Seconds. `num_frames` is snapped to `8K+1`. |
| `frame_rate` | float | `24.0` | fps |
| `height` | int | `704` | Multiple of 64 |
| `width` | int | `1280` | Multiple of 64 |
| `seed` | int | `42` | Reproducibility |
| `no_audio` | bool | `true` | Drop model audio at mux time |
| `num_inference_steps` | int | HQ: 15 | HQ only |

### Output schema

```json
{
  "video_base64": "AAAAFGZ0eXBpc29tA...",
  "size_bytes": 1234567,
  "num_frames": 121,
  "duration": 5.0,
  "pipeline": "distilled",
  "timings": {"load_s": 12.3, "denoise_s": 26.4, "encode_s": 1.1, "total_s": 39.8}
}
```

---

## Performance notes

Measured on A100 80GB, no quantization, no compile:

| Pipeline | Resolution | Cold start | Warm denoise | Notes |
| --- | --- | --- | --- | --- |
| `distilled` | 704×1280 | ~40 s | ~26 s | fits `/runsync` |
| `distilled` | 1024×1024 | ~40 s | ~35 s | fits `/runsync` |
| `two-stages-hq` | 704×1280 | ~40 s | ~110 s | use `/run` (async) |
| `two-stages-hq` | 1536×2752 | ~40 s | ~460 s | use `/run` (async) |

**Cold-start cost** is dominated by loading Gemma-3-12B (~24 GB) + the LTX DiT
(~46 GB). RunPod's Network Volume reads at ~1–2 GB/s, so initial load is
~30–60 s. Set `Min Workers ≥ 1` to keep one worker always warm if you need
faster first-call latency.

---

## Cost tuning

| Setting | Effect |
| --- | --- |
| `Min Workers = 0` | Cheapest. Each call cold-starts (~40 s). |
| `Min Workers = 1` | Always-warm worker. Sub-second first response. ~$1.20/hr on A100 80GB. |
| `Max Workers = 5` | Burst capacity. Idle workers don't bill — only active ones. |
| `Idle Timeout = 30 s` | Aggressive scale-to-zero. Cheaper at the cost of more cold starts. |
| `Idle Timeout = 600 s` | Keeps workers warm between user calls in a session. |

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Build fails on `pip install transformers==4.57.6` | base image may have newer transformers; bump the pin or `--force-reinstall` in Dockerfile |
| `/runpod-volume not mounted` | endpoint config didn't attach the Network Volume |
| Worker OOM on first inference | use a bigger GPU (H100 80GB or A100 80GB), not the 40GB variant |
| Cold start > 5 min | volume region differs from worker region — recreate the endpoint in the volume's region |
| `Access denied` from HF during build | `HF_TOKEN` env var missing on endpoint, **or** you haven't accepted Gemma license |
| `response too large` | response > 20 MB (sync) or 10 MB (async). Lower resolution / shorter duration, or add S3 upload to the handler |
| Repeated cold starts during a session | raise `Idle Timeout` to keep the worker warm longer |

---

## Updating

Push a change to your fork's `main` branch → RunPod auto-rebuilds (depending on
settings) or trigger **Endpoint → ⋯ → Rebuild image**. Old workers drain;
new workers come up on the new image.

To roll back: change the **Branch** or **Tag** in endpoint settings to a known
good commit and rebuild.
