#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Long-context batched decode benchmark.

Builds synthetic KV/indexer caches at long context lengths, then decodes a
short message (several tokens) through the single-sequence T=1 path and/or
BatchSession (B independent sequences sharing weights). This is the regression
case for batched long-context DSA indexer/top-k performance.

Usage (single node or under mlx.launch for TP2):
    python benchmarks/long_context_batched_decode_bench.py \
        --weights ~/.chonkmlx/models/converted \
        --contexts 16384,262144 --batch-sizes 1,2 --decode-tokens 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

from chonkmlx.engine import Engine
from chonkmlx.model import BatchSession, Session
from chonkmlx.paged_kv import physical_rows, write_pool_rows


def _fill_idx_paged(sess, L: int, key_base: int):
    """Populate paged idx_k storage with random keys for synthetic runs."""
    table = sess.page_table
    if table is None:
        return False
    pool = table.pool
    table.prepare_write(0, L)
    rows = physical_rows(table, 0, L)
    kz = mx.zeros((L, pool.kv_dim), dtype=mx.bfloat16)
    vz = mx.zeros((L, pool.kv_dim), dtype=mx.bfloat16)
    for j, c in enumerate(sess.dsa.values()):
        key = mx.random.key(key_base + j)
        vals = mx.random.normal((L, pool.idx_dim),
                                dtype=mx.bfloat16, key=key)
        tok = write_pool_rows(pool, c["slot"], rows, kz, vz, vals)
        mx.eval(tok)
    return True


def _make_sessions(model, L: int, batch: int, max_len: int):
    sessions = [Session(model, max_len) for _ in range(batch)]
    if L > model.cfg.index_topk:
        arrs = []
        for b, sess in enumerate(sessions):
            if sess.page_table is not None:
                _fill_idx_paged(sess, L, 1000 + L + b * 97)
            else:
                for j, c in enumerate(sess.dsa.values()):
                    key = mx.random.key(1000 + L + j + b * 97)
                    c["idx_k"][:L] = mx.random.normal(
                        (L, model.cfg.index_head_dim), dtype=mx.bfloat16, key=key)
                    arrs.append(c["idx_k"])
        if arrs:
            mx.eval(*arrs)
    for sess in sessions:
        sess.pos = L
    return sessions


def _run_case(eng: Engine, L: int, batch: int, n_tokens: int, single: bool):
    model = eng.model
    max_len = L + n_tokens + 32
    if single:
        sessions = _make_sessions(model, L, 1, max_len)
        state = sessions[0]
        emb = model.embed_w[mx.array([34], dtype=mx.int32)]
    else:
        sessions = _make_sessions(model, L, batch, max_len)
        state = BatchSession(model, sessions)
        emb = model.embed_w[mx.array([34] * batch, dtype=mx.int32)]

    # Warmup decode steps (materialize lazy buffers/kernels and let GPU
    # clocks settle before timing short decode runs).
    for _ in range(32):
        h = model.forward_chunk(state, emb)
        logits = model.logits(h, out_fp32=False)
        mx.eval(logits)
        float(logits[0, 0].item())

    t0 = time.perf_counter()
    for _ in range(n_tokens):
        h = model.forward_chunk(state, emb)
        logits = model.logits(h, out_fp32=False)
        mx.eval(logits)
        float(logits[0, 0].item())
    dt = time.perf_counter() - t0
    rows = 1 if single else batch
    out_tokens = n_tokens * rows
    rec = {
        "context": L,
        "mode": "single" if single else "batched",
        "batch": rows,
        "decode_tokens": n_tokens,
        "tp_size": eng.tp_size,
        "total_tokens": out_tokens,
        "step_ms": 1000.0 * dt / n_tokens,
        "tok_per_s_per_stream": n_tokens / max(dt, 1e-9),
        "tok_per_s_aggregate": out_tokens / max(dt, 1e-9),
        "active_gb": mx.get_active_memory() / 1e9,
        "peak_gb": mx.get_peak_memory() / 1e9,
    }
    del state, sessions, emb, h
    mx.clear_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/.chonkmlx/models/converted"))
    ap.add_argument("--contexts", default="16384,262144")
    ap.add_argument("--batch-sizes", default="1,2")
    ap.add_argument("--decode-tokens", type=int, default=4)
    ap.add_argument("--single", action="store_true", default=True,
                    help="also measure single-sequence T=1 path (default)")
    ap.add_argument("--no-single", dest="single", action="store_false")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    batches = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    eng = Engine(args.weights, verbose=False, max_model_len=max(contexts) + 128)
    rank = eng.tp_rank
    results = []
    for L in contexts:
        if args.single:
            rec = _run_case(eng, L, 1, args.decode_tokens, single=True)
            if rank == 0:
                print(json.dumps(rec), flush=True)
            results.append(rec)
        for B in batches:
            rec = _run_case(eng, L, B, args.decode_tokens, single=False)
            if rank == 0:
                print(json.dumps(rec), flush=True)
            results.append(rec)
    if rank == 0 and args.out:
        Path(args.out).write_text(json.dumps({
            "script": "benchmarks/long_context_batched_decode_bench.py",
            "decode_tokens": args.decode_tokens,
            "results": results,
        }, indent=2))


if __name__ == "__main__":
    main()
