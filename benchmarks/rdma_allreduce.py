#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Measure JACCL/ring all-reduce latency for TP-sized hidden tensors.

Run on the head node with mlx.launch:
  mlx.launch --hostfile /tmp/hostfile_jaccl.json \
    --python ~/.chonkmlx/venv/bin/python \
    --cwd ~/.chonkmlx/engine \
    benchmarks/rdma_allreduce.py --size 3072 --repeat 100 --iters 20
"""
from __future__ import annotations

import argparse
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=3072,
                    help="number of elements per all-reduce (default: 3072)")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--repeat", type=int, default=100,
                    help="all-reduces chained per timed sample")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    import mlx.core as mx
    import numpy as np

    g = mx.distributed.init()
    rank = g.rank()
    size = g.size()
    dt = getattr(mx, args.dtype)
    x = (mx.ones((1, args.size), dtype=dt) * (rank + 1))
    y = mx.distributed.all_sum(x, group=g)
    mx.eval(y)
    expected = sum(range(1, size + 1))
    got = float(y[0, 0].item())
    print(f"[rank {rank}] world={size} dtype={args.dtype} size={args.size} "
          f"all_sum[0,0]={got} expected={expected}", flush=True)

    def chain():
        z = x
        for _ in range(args.repeat):
            z = mx.distributed.all_sum(z, group=g)
        return z

    mx.eval(chain())
    ts = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        z = chain()
        mx.eval(z)
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    mn = float(np.min(ts))
    print(f"[rank {rank}] chained {args.repeat} all-reduces: "
          f"median={med:.3f} ms ({med/args.repeat*1000:.2f} us/op), "
          f"min={mn:.3f} ms ({mn/args.repeat*1000:.2f} us/op)", flush=True)


if __name__ == "__main__":
    main()
