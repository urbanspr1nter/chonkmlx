#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Health/smoke checker for a running ChonkMLX HTTP server (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def _get(url: str, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode()


def _post(url: str, obj: dict, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def _stream(url: str, obj: dict, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"})
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode().strip()
            if line.startswith("data: "):
                if line == "data: [DONE]":
                    break
                chunks.append(json.loads(line[6:]))
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="chonkmlx")
    ap.add_argument("--wait", type=float, default=0.0,
                    help="seconds to wait for /health (0 = one attempt)")
    ap.add_argument("--prompt", default="Say hello.")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    deadline = time.time() + max(0.0, args.wait)
    health = None
    while True:
        try:
            st, body = _get(base + "/health")
            health = json.loads(body)
            break
        except Exception:
            if time.time() >= deadline:
                print("FAIL: /health not reachable", file=sys.stderr)
                return 1
            time.sleep(0.5)
    print(f"health ok: active={health.get('active')} queued={health.get('queued')} "
          f"kv_budget_mb={health.get('kv_budget_mb')} "
          f"prefix_entries={health.get('prefix_cache', {}).get('entries')}")

    st, metrics = _get(base + "/metrics")
    if st != 200 or "chonkmlx_up 1" not in metrics or "chonkmlx_kv_budget_mb" not in metrics:
        print("FAIL: /metrics missing expected metrics", file=sys.stderr)
        return 1
    print(f"metrics ok: {len(metrics.splitlines())} lines")

    st, out = _post(base + "/v1/completions", {
        "model": args.model, "prompt": args.prompt,
        "max_tokens": 4, "temperature": 0.0,
    })
    if st != 200 or "usage" not in out:
        print(f"FAIL: non-stream completion status={st}", file=sys.stderr)
        return 1
    print("completion ok:", out["usage"])

    chunks = _stream(base + "/v1/completions", {
        "model": args.model, "prompt": args.prompt,
        "max_tokens": 3, "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    })
    if not chunks or chunks[-1].get("choices") != [] or "usage" not in chunks[-1]:
        print("FAIL: stream_options.include_usage final chunk missing", file=sys.stderr)
        return 1
    print("stream include_usage ok:", chunks[-1]["usage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
