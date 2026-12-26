#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""HTTP concurrency soak/decode benchmark for a running ChonkMLX server.

Warms a shared prompt prefix into the paged prefix cache, then measures waves
of concurrent requests at one or more context lengths and concurrency levels.
Parses the server access log for per-request prefill/decode timing and prints
JSON plus a compact summary.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

LOG_RE = re.compile(
    r"INFO http_request method=(\w+) path=(\S+) status=(\d+) "
    r"duration_ms=([\d.]+)(.*)")
KV_RE = re.compile(r"(\w+)=([^\s]+)")


def _post(url: str, payload: dict, timeout: float):
    req = urllib.request.Request(
        url + "/v1/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode())
        return {"ok": True, "wall": time.perf_counter() - t0, "body": body}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "wall": time.perf_counter() - t0, "error": str(e)}


def _get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {}


def _parse_log(path: Path, start_pos: int):
    if not path.exists():
        return [], 0
    data = path.read_bytes()
    end_pos = len(data)
    chunk = data[start_pos:end_pos].decode(errors="replace")
    recs = []
    for line in chunk.splitlines():
        m = LOG_RE.search(line)
        if not m:
            continue
        method, lpath, status, dur, rest = m.groups()
        if method != "POST" or lpath != "/v1/completions" or int(status) != 200:
            continue
        kv = dict(KV_RE.findall(rest))
        rec = {"duration_ms": float(dur)}
        for k in ("prefill_ms", "decode_ms", "decode_tok_s", "prompt_tokens",
                  "completion_tokens", "cached_tokens"):
            if k in kv:
                try:
                    rec[k] = float(kv[k])
                except ValueError:
                    pass
        recs.append(rec)
    return recs, end_pos


def _build_prompt(words: int) -> str:
    sentence = "The quick brown fox jumps over the lazy dog. "
    # ~9 tokens per sentence; target context is approximate and recorded from
    # the warm request's actual usage.prompt_tokens.
    reps = max(1, int(words / 9))
    return sentence * reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--contexts", default="16000,64000",
                    help="rough target prompt token counts")
    ap.add_argument("--concurrency", default="1,2,4,8,16")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--server-log", default="/tmp/chonkmlx_server.log")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    concurrency = [int(x) for x in args.concurrency.split(",") if x.strip()]
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    log_path = Path(args.server_log)
    summary = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
               "base_url": base, "decode_tokens": args.decode_tokens,
               "temperature": args.temperature, "min_p": args.min_p,
               "waves": []}
    for target in contexts:
        common = _build_prompt(target)
        payload_warm = {
            "model": "NemoChonk-Nano-95B-A7B-Preview", "prompt": common,
            "max_tokens": 1, "temperature": 0.0,
        }
        t0 = time.perf_counter()
        warm = _post(base, payload_warm, args.timeout)
        warm_wall = time.perf_counter() - t0
        if not warm["ok"]:
            raise SystemExit(f"warm request failed: {warm['error']}")
        usage = warm["body"].get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        print(f"context target={target} actual_prompt_tokens={prompt_tokens} "
              f"warm_wall={warm_wall:.2f}s", flush=True)
        for conc in concurrency:
            for rnd in range(args.rounds):
                start_pos = log_path.stat().st_size if log_path.exists() else 0
                health0 = _get_json(base + "/health")
                payloads = []
                for i in range(conc):
                    # Unique suffix prevents identical-prompt fast path while
                    # preserving the shared cached prefix.
                    p = dict(payload_warm)
                    p["prompt"] = common + f" Request {rnd}-{i}:"
                    p["max_tokens"] = args.decode_tokens
                    p["temperature"] = args.temperature
                    p["top_p"] = 1.0
                    p["min_p"] = args.min_p
                    payloads.append(p)
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                    futs = [ex.submit(_post, base, p, args.timeout)
                            for p in payloads]
                    outs = [f.result() for f in futs]
                wall = time.perf_counter() - t0
                time.sleep(0.05)
                recs, _ = _parse_log(log_path, start_pos)
                recs = recs[-conc:] if len(recs) >= conc else recs
                health1 = _get_json(base + "/health")
                completed = sum(1 for o in outs if o["ok"])
                errors = [o["error"] for o in outs if not o["ok"]]
                comp_tokens = sum(
                    int(o["body"].get("usage", {}).get("completion_tokens", 0))
                    for o in outs if o["ok"])
                ds = [r["decode_tok_s"] for r in recs if "decode_tok_s" in r]
                pf = [r["prefill_ms"] for r in recs if "prefill_ms" in r]
                cached = [r.get("cached_tokens", 0) for r in recs]
                rec = {
                    "context_target": target,
                    "prompt_tokens": prompt_tokens,
                    "concurrency": conc,
                    "round": rnd,
                    "completed": completed,
                    "errors": len(errors),
                    "error_samples": errors[:2],
                    "wall_s": round(wall, 3),
                    "wall_agg_tok_s": round(comp_tokens / max(wall, 1e-9), 1),
                    "completion_tokens": comp_tokens,
                    "per_req_decode_median": round(statistics.median(ds), 1) if ds else None,
                    "per_req_decode_min": round(min(ds), 1) if ds else None,
                    "per_req_decode_p90": round(sorted(ds)[int(0.9 * len(ds)) - 1], 1) if ds else None,
                    "prefill_median_ms": round(statistics.median(pf), 1) if pf else None,
                    "prefill_max_ms": round(max(pf), 1) if pf else None,
                    "cached_tokens_min": int(min(cached)) if cached else None,
                    "server_requests_parsed": len(recs),
                    "kv_used_mb_before": health0.get("kv_used_mb"),
                    "kv_used_mb_after": health1.get("kv_used_mb"),
                    "evictions_after": (health1.get("prefix_cache") or {}).get("evictions"),
                    "active_after": health1.get("active"),
                }
                summary["waves"].append(rec)
                print(json.dumps(rec), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
