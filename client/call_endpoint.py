"""Local test client for the LTX-2 RunPod Serverless endpoint.

Usage:
    export RUNPOD_API_KEY=rpa_xxx
    export RUNPOD_ENDPOINT_ID=xxxxxxxxxxxxxxxx

    # text-to-video (uses /runsync, distilled pipeline)
    python client/call_endpoint.py \
        --prompt "A neon-lit Tokyo street at night, slow dolly forward" \
        --duration 5 --output t2v.mp4

    # image-to-video (image is base64-encoded and sent inline)
    python client/call_endpoint.py \
        --prompt "The subject smiles and turns toward the camera" \
        --image ./scene4.jpg --duration 5 \
        --output i2v.mp4

    # high-quality run (async — /run + poll, can take many minutes)
    python client/call_endpoint.py \
        --prompt "..." --pipeline two-stages-hq \
        --height 1024 --width 1024 --async-mode \
        --output hq.mp4

Required env vars:
    RUNPOD_API_KEY     — from https://www.runpod.io/console/user/settings (API Keys)
    RUNPOD_ENDPOINT_ID — from the serverless endpoint detail page

Optional:
    RUNPOD_API_BASE    — override the API base URL (default: https://api.runpod.ai/v2)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("`requests` is required. Install it: pip install requests")


API_BASE = os.environ.get("RUNPOD_API_BASE", "https://api.runpod.ai/v2")
API_KEY = os.environ.get("RUNPOD_API_KEY")
ENDPOINT_ID = os.environ.get("RUNPOD_ENDPOINT_ID")


def need_env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        sys.exit(f"Missing env var: {name}")
    return val


def encode_image(path: str) -> str:
    """Read a local image and return raw base64 (no data: prefix)."""
    return base64.b64encode(Path(path).read_bytes()).decode()


def http_post(path: str, payload: dict, timeout: int = 120) -> dict:
    url = f"{API_BASE}/{ENDPOINT_ID}{path}"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    r = requests.post(url, json=payload, headers=headers, timeout=timeout)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code} from {url}\n{r.text[:1000]}")
    return r.json()


def http_get(path: str, timeout: int = 30) -> dict:
    url = f"{API_BASE}/{ENDPOINT_ID}{path}"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    r = requests.get(url, headers=headers, timeout=timeout)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code} from {url}\n{r.text[:1000]}")
    return r.json()


def submit_async(payload: dict) -> str:
    res = http_post("/run", {"input": payload})
    job_id = res.get("id")
    if not job_id:
        sys.exit(f"Unexpected /run response: {res}")
    return job_id


def poll_until_done(job_id: str, poll_every: float = 5.0) -> dict:
    print(f"  job id: {job_id}", file=sys.stderr)
    last_status = None
    started = time.time()
    while True:
        data = http_get(f"/status/{job_id}")
        status = data.get("status")
        if status != last_status:
            elapsed = time.time() - started
            print(f"  [{elapsed:6.1f}s] {status}", file=sys.stderr)
            last_status = status
        if status == "COMPLETED":
            return data
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            sys.exit(f"Job ended with status={status}\n{json.dumps(data, indent=2)[:2000]}")
        time.sleep(poll_every)


def save_output(output: dict, out_path: str) -> None:
    if not isinstance(output, dict):
        sys.exit(f"Unexpected output type: {type(output).__name__}\n{output}")
    if "error" in output:
        sys.exit(f"Handler returned error:\n{json.dumps(output, indent=2)[:2000]}")
    b64 = output.get("video_base64")
    if not b64:
        sys.exit(f"No video_base64 in output:\n{json.dumps(output, indent=2)[:2000]}")
    data = base64.b64decode(b64)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(data)
    timings = output.get("timings") or {}
    print(
        f"Wrote {out_path}  "
        f"({len(data) / (1024*1024):.2f} MB, "
        f"{output.get('num_frames')} frames, "
        f"{output.get('duration'):.2f} s, "
        f"{output.get('pipeline')})",
        file=sys.stderr,
    )
    if timings:
        print(f"  server timings: {timings}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Call an LTX-2 RunPod serverless endpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--prompt", required=True, help="Text description of the video.")
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--image", default=None,
                   help="Local image path (will be base64-encoded) OR an http(s) URL.")
    p.add_argument("--image-strength", type=float, default=1.0)

    p.add_argument("--pipeline", choices=["distilled", "two-stages-hq"], default="distilled")
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--frame-rate", type=float, default=24.0)
    p.add_argument("--height", type=int, default=704)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--audio", action=argparse.BooleanOptionalAction, default=False,
                   help="Mux model-generated audio. Default = silent.")
    p.add_argument("--num-inference-steps", type=int, default=None,
                   help="HQ-only override (default 15).")

    p.add_argument("--output", default="output.mp4")

    p.add_argument("--async-mode", action="store_true",
                   help="Use /run + polling (required for HQ; recommended if total > 90 s).")
    p.add_argument("--poll-every", type=float, default=5.0)
    return p.parse_args()


def main() -> None:
    global API_KEY, ENDPOINT_ID
    API_KEY = need_env("RUNPOD_API_KEY")
    ENDPOINT_ID = need_env("RUNPOD_ENDPOINT_ID")

    args = parse_args()

    payload: dict = {
        "prompt": args.prompt,
        "pipeline": args.pipeline,
        "duration": args.duration,
        "frame_rate": args.frame_rate,
        "height": args.height,
        "width": args.width,
        "seed": args.seed,
        "no_audio": not args.audio,
    }
    if args.negative_prompt:
        payload["negative_prompt"] = args.negative_prompt
    if args.num_inference_steps:
        payload["num_inference_steps"] = args.num_inference_steps

    if args.image:
        if args.image.startswith(("http://", "https://")):
            payload["image"] = args.image  # let the server fetch
        else:
            print(f"  base64-encoding {args.image} ...", file=sys.stderr)
            payload["image"] = encode_image(args.image)
        payload["image_strength"] = args.image_strength

    started = time.time()
    print(f"Submitting to endpoint {ENDPOINT_ID} ({'async' if args.async_mode else 'sync'}) ...",
          file=sys.stderr)

    if args.async_mode:
        job_id = submit_async(payload)
        result = poll_until_done(job_id, poll_every=args.poll_every)
        output = result.get("output") or {}
    else:
        # /runsync has a 90-second limit. Cold starts can eat most of it.
        result = http_post("/runsync", {"input": payload}, timeout=180)
        # Sync returns the output directly in "output", or stays IN_PROGRESS — handle both.
        status = result.get("status")
        if status in ("COMPLETED",):
            output = result.get("output") or {}
        elif status in ("IN_QUEUE", "IN_PROGRESS"):
            print(f"  sync timed out ({status}); switching to polling ...", file=sys.stderr)
            output = (poll_until_done(result["id"], poll_every=args.poll_every).get("output")) or {}
        else:
            sys.exit(f"Unexpected /runsync response:\n{json.dumps(result, indent=2)[:2000]}")

    elapsed = time.time() - started
    print(f"Total wall-clock: {elapsed:.1f} s", file=sys.stderr)
    save_output(output, args.output)


if __name__ == "__main__":
    main()
