#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Measure T=1 decode latency vs context length without expensive prefills.

Builds a Session with synthetic KV/indexer caches (random idx_k to avoid
degenerate top-k ties) at each target context length, runs a few token forward
passes, and reports ms/token. This isolates decode scaling from prefill time.
Can be run single-node or under mlx.launch for TP2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Allow running directly from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

from chonkmlx.engine import Engine
from chonkmlx.model import Session


def _fill_idx_paged(sess, L: int, key_base: int):
    """Populate paged idx_k storage with random keys for synthetic runs."""
    table = sess.page_table
    if table is None:
        return False
    pool = table.pool
    ps = pool.page_size
    table.prepare_write(0, L)
    page_ids = list(table.page_ids[: (L + ps - 1) // ps])
    for j, c in enumerate(sess.dsa.values()):
        key = mx.random.key(key_base + j)
        vals = mx.random.normal((L, table.pool.idx_dim),
                                dtype=mx.bfloat16, key=key)
        p = 0
        arr = pool.idx[c["slot"]]
        while p < L:
            lp = p // ps
            off = p % ps
            take = min(L - p, ps - off)
            base = page_ids[lp] * ps + off
            arr[base:base + take] = vals[p:p + take]
            p += take
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/.chonkmlx/models/converted"))
    ap.add_argument("--contexts", default="512,2048,4096,16384,65536,262144,900000")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--token", type=int, default=34)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    eng = Engine(args.weights, verbose=False,
                 max_model_len=max(contexts) + 32)
    rank = eng.tp_rank
    tok = eng.model.embed_w[mx.array([args.token], dtype=mx.int32)]
    results = []
    for L in contexts:
        sess = Session(eng.model, L + 16)
        arrs = []
        if L > 2048:
            if sess.page_table is not None:
                _fill_idx_paged(sess, L, 1000 + L)
            else:
                for j, c in enumerate(sess.dsa.values()):
                    key = mx.random.key(1000 + L + j)
                    c["idx_k"][:L] = mx.random.normal(
                        (L, 128), dtype=mx.bfloat16, key=key)
                    arrs.append(c["idx_k"])
                mx.eval(*arrs)
        sess.pos = L
        h = eng.model.forward_chunk(sess, tok)
        logits = eng.model.logits(h[-1:], out_fp32=False)[0]
        mx.eval(logits)
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            sess.pos = L
            h = eng.model.forward_chunk(sess, tok)
            logits = eng.model.logits(h[-1:], out_fp32=False)[0]
            mx.eval(logits)
        dt = (time.perf_counter() - t0) / max(args.repeats, 1)
        rec = {
            "context": L,
            "tp_size": eng.tp_size,
            "ms_per_token": 1000.0 * dt,
            "tok_per_s": 1.0 / max(dt, 1e-9),
            "active_gb": mx.get_active_memory() / 1e9,
            "peak_gb": mx.get_peak_memory() / 1e9,
        }
        if rank == 0:
            print(json.dumps(rec), flush=True)
        results.append(rec)
        del sess, arrs
        mx.clear_cache()
    if rank == 0 and args.out:
        Path(args.out).write_text(json.dumps({
            "script": "benchmarks/long_context_decode_bench.py",
            "repeat": args.repeats,
            "results": results,
        }, indent=2))


if __name__ == "__main__":
    main()
