#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Exact suffix prefill benchmark (single-node or TP2 via mlx.launch).

Simulates a prefix-cache hit: paged KV/indexer caches are populated for
``--context`` tokens, then exact prefill runs over ``--suffix-tokens`` new
tokens starting at that position (no grouped approximation). This isolates the
O(T*L) exact-suffix path that causes long-context tool-output prefill spikes.

Usage (single node):
    python benchmarks/exact_suffix_prefill_bench.py \
        --weights ~/.chonkmlx/models/converted \
        --contexts 300000 --suffix-tokens 1024 --repeats 2

TP2 (from mac1, server stopped):
    mlx.launch --hostfile /tmp/hostfile_jaccl.json \
        --python "$HOME/.chonkmlx/venv/bin/python" \
        --cwd "$HOME/.chonkmlx/engine" \
        benchmarks/exact_suffix_prefill_bench.py \
        --contexts 300000 --suffix-tokens 1024 --repeats 2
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
from chonkmlx.model import Session
from chonkmlx.paged_kv import physical_rows, write_pool_rows


def _fill_indexer_prefix(sess: Session, L: int, base_key: int,
                         fill_kv: bool = False) -> None:
    """Fill prefix indexer keys (and optionally KV) with random BF16 values."""
    table = sess.page_table
    model = sess.model
    if table is None:
        # Dense fallback (not used by server) still works for small contexts.
        arrs = []
        for j, c in enumerate(sess.dsa.values()):
            if c.get("idx_k") is not None:
                c["idx_k"][:L] = mx.random.normal(
                    (L, model.cfg.index_head_dim), dtype=mx.bfloat16,
                    key=mx.random.key(base_key + j))
                arrs.append(c["idx_k"])
        if arrs:
            mx.eval(*arrs)
        return
    pool = table.pool
    table.prepare_write(0, L)
    rows = physical_rows(table, 0, L)
    kz = mx.zeros((L, pool.kv_dim), dtype=mx.bfloat16)
    vz = mx.zeros((L, pool.kv_dim), dtype=mx.bfloat16)
    for j, c in enumerate(sess.dsa.values()):
        vals = mx.random.normal((L, pool.idx_dim), dtype=mx.bfloat16,
                                key=mx.random.key(base_key + j))
        if fill_kv:
            kk = mx.random.normal((L, pool.kv_dim), dtype=mx.bfloat16,
                                  key=mx.random.key(base_key + 500 + j))
            vv = mx.random.normal((L, pool.kv_dim), dtype=mx.bfloat16,
                                  key=mx.random.key(base_key + 900 + j))
        else:
            kk, vv = kz, vz
        tok = write_pool_rows(pool, c["slot"], rows, kk, vv, vals)
        mx.eval(tok)


def _run_context(eng: Engine, L: int, suffix_tokens: int, chunk_size: int,
                 repeats: int, warmup: int, mtp: bool,
                 fill_kv: bool = False) -> dict:
    model = eng.model
    max_len = L + suffix_tokens + 64
    sess = Session(model, max_len)
    table = sess.page_table
    if table is not None:
        ps = table.pool.page_size
        need_pages = (max_len + ps - 1) // ps
        if need_pages > table.pool.max_pages:
            raise RuntimeError(
                f"context {L}+{suffix_tokens} needs {need_pages} pool pages, "
                f"only {table.pool.max_pages} available; raise --kv-pool-mb")
        table.prepare_write(0, max_len)
    if eng.mtp is not None:
        sess.mtp = eng.mtp.new_cache(max_len, sess.page_table)
    fill_key = 9000 + (L % 10007) * 17
    _fill_indexer_prefix(sess, L, fill_key, fill_kv=fill_kv)
    sess.pos = L

    n_chunks = max(1, (suffix_tokens + chunk_size - 1) // chunk_size)
    chunks = []
    for i in range(n_chunks):
        n = min(chunk_size, suffix_tokens - i * chunk_size)
        chunks.append(mx.random.normal(
            (n, model.cfg.hidden_size), dtype=mx.bfloat16,
            key=mx.random.key(700 + i + (L % 1000))))

    def run_once():
        sess.pos = L
        for i, x in enumerate(chunks):
            h = model.forward_chunk(sess, x)
            mx.eval(h)
            if mtp and eng.mtp is not None and sess.mtp is not None:
                n = int(x.shape[0])
                nxt = model.embed_w[mx.array([34] * n, dtype=mx.int32)]
                eng.mtp.prefill_cache(sess.mtp, h, nxt, L + i * chunk_size)
                mx.eval(nxt)
        return h

    for _ in range(max(0, warmup)):
        h = run_once()
        mx.eval(h)
        mx.synchronize()

    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        h = run_once()
        mx.eval(h)
        mx.synchronize()
        times.append(time.perf_counter() - t0)
    best = min(times)
    median = sorted(times)[len(times) // 2]
    rec = {
        "context": L,
        "suffix_tokens": suffix_tokens,
        "chunk_size": chunk_size,
        "chunks": n_chunks,
        "repeats": repeats,
        "warmup": warmup,
        "mtp": bool(mtp),
        "fill_kv": bool(fill_kv),
        "tp_size": eng.tp_size,
        "times_s": [round(t, 4) for t in times],
        "best_s": round(best, 4),
        "median_s": round(median, 4),
        "best_tok_per_s": round(suffix_tokens / max(best, 1e-9), 1),
        "median_tok_per_s": round(suffix_tokens / max(median, 1e-9), 1),
        "best_ms_per_chunk": round(1000.0 * best / n_chunks, 1),
        "active_gb": round(mx.get_active_memory() / 1e9, 2),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    del sess, chunks, table
    mx.clear_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser(
        "~/.chonkmlx/models/converted"))
    ap.add_argument("--contexts", default="300000",
                    help="comma-separated cached prefix lengths")
    ap.add_argument("--suffix-tokens", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--kv-pool-mb", type=int, default=8192)
    ap.add_argument("--mtp", action="store_true", default=False,
                    help="also fill MTP cache after each chunk (server path)")
    ap.add_argument("--fill-kv", action="store_true", default=False,
                    help="fill prefix KV with random values instead of zeros")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    max_len = max(contexts) + args.suffix_tokens + 64
    eng = Engine(args.weights, verbose=False, max_model_len=max_len,
                 use_mtp=(True if args.mtp else None),
                 kv_pool_mb=args.kv_pool_mb)
    rank = eng.tp_rank
    results = []
    for L in contexts:
        rec = _run_context(eng, L, args.suffix_tokens, args.chunk_size,
                           args.repeats, args.warmup, args.mtp,
                           fill_kv=args.fill_kv)
        if rank == 0:
            print(json.dumps(rec), flush=True)
        results.append(rec)
    if rank == 0 and args.out:
        Path(args.out).write_text(json.dumps({
            "script": "benchmarks/exact_suffix_prefill_bench.py",
            "results": results,
        }, indent=2))


if __name__ == "__main__":
    main()
