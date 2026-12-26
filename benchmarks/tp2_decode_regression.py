#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Regression check for paged-pool batched decode speed on TP2.

Run single-node or under mlx.launch for TP2 (see README):
    mlx.launch --hostfile /tmp/hostfile_jaccl.json \
      --python ~/.chonkmlx/venv/bin/python --cwd ~/.chonkmlx/engine \
      benchmarks/tp2_decode_regression.py --pool-mb 42000 --min-c2 150

It warms a cached 4k-token conversation, decodes 66 tokens with two
concurrent stochastic requests (no MTP), reports per-request decode_tok_s and
aggregate throughput, and exits non-zero if below --min-c2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chonkmlx.engine import Engine
from chonkmlx.batching import ContinuousBatchScheduler
from chonkmlx.sampling import SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser(
        "~/.chonkmlx/models/converted"))
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--pool-mb", type=int, default=42000)
    ap.add_argument("--tokens", type=int, default=66)
    ap.add_argument("--min-c2", type=float, default=0.0)
    args = ap.parse_args()

    eng = Engine(args.weights, max_model_len=args.max_model_len,
                 verbose=False, use_mtp=True, kv_pool_mb=args.pool_mb)
    rank = eng.tp_rank
    tok = eng.tokenizer
    text = "The quick brown fox jumps over the lazy dog. " * 400
    ids, _ = tok.encode_chat([{"role": "user", "content": text}])
    sp_stoch = SamplingParams(temperature=0.7, top_p=0.9, min_p=0.005,
                              max_tokens=args.tokens)
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=args.tokens)

    def run(concurrent, sp):
        sch = ContinuousBatchScheduler(eng, max_batch=2, prefix_cache_mb=1024)
        r = sch.submit(ids, SamplingParams(temperature=0.0, max_tokens=2))
        sch.run_until_done()
        reqs = [sch.submit(ids, sp) for _ in range(concurrent)]
        t = time.perf_counter()
        sch.run_until_done()
        wall = time.perf_counter() - t
        dts = [x.result.decode_time for x in reqs]
        toks = [len(x.result.tokens) for x in reqs]
        out = {
            "concurrent": concurrent,
            "wall_s": round(wall, 4),
            "tokens": toks,
            "decode_s": [round(x, 4) for x in dts],
            "per_req_tok_s": [round(tk / max(d, 1e-9), 1)
                              for tk, d in zip(toks, dts)],
            "agg_tok_s": round(sum(toks) / max(wall, 1e-9), 1),
        }
        if rank == 0:
            print(json.dumps(out), flush=True)
        del sch, r, reqs
        return out

    out1 = run(1, sp_stoch)
    out2 = run(2, sp_stoch)
    out_g = run(2, sp_greedy)
    if rank == 0 and args.min_c2 > 0 and out2["agg_tok_s"] < args.min_c2:
        raise SystemExit(
            f"decode regression: c2 agg {out2['agg_tok_s']} < {args.min_c2}")
    if rank == 0:
        print(f"PASS c2 stochastic agg={out2['agg_tok_s']} tok/s "
              f"(greedy c2 agg={out_g['agg_tok_s']})", flush=True)


if __name__ == "__main__":
    main()
