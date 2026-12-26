#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Benchmark the continuous-batching scheduler with staggered request lengths."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams
from chonkmlx.batching import ContinuousBatchScheduler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / ".chonkmlx/models/converted"))
    ap.add_argument("--num-requests", type=int, default=12)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()
    eng = Engine(args.weights, max_model_len=args.max_model_len, verbose=False)
    is0 = eng.tp_rank == 0
    base = eng.tokenizer.encode_text(
        "The quick brown fox jumps over the lazy dog. " * 20, bos=True, eos=False)
    if len(base) >= args.prompt_tokens:
        prompt = base[:args.prompt_tokens]
    else:
        prompt = (base * (args.prompt_tokens // max(1, len(base)) + 1))[:args.prompt_tokens]
    # warmup
    eng.generate(prompt_ids=prompt[:32], params=SamplingParams(max_tokens=2, temperature=0.0))

    # single-request baseline
    t0 = time.perf_counter()
    out = eng.generate(prompt_ids=prompt, params=SamplingParams(max_tokens=args.max_tokens, temperature=0.0))
    single_wall = time.perf_counter() - t0
    single_tok_s = out.completion_tokens / max(out.decode_time, 1e-9)
    if is0:
        print(f"single max_tokens={args.max_tokens} wall={single_wall:.3f}s "
              f"decode={out.decode_time:.3f}s decode_tok_s={single_tok_s:.1f}", flush=True)

    # continuous batching: vary max_tokens so slots free at different times
    sched = ContinuousBatchScheduler(eng, max_batch=args.max_batch)
    reqs = []
    t0 = time.perf_counter()
    for i in range(args.num_requests):
        mt = args.max_tokens - (i % 4) * max(1, args.max_tokens // 4)
        mt = max(8, mt)
        reqs.append(sched.submit(prompt, SamplingParams(max_tokens=mt, temperature=0.0)))
    max_active = 0
    steps = 0
    while sched.has_work():
        sched.step()
        steps += 1
        max_active = max(max_active, sched.active_count())
    wall = time.perf_counter() - t0
    total_comp = 0
    lat = []
    for r in reqs:
        evs = []
        while not r.events.empty():
            evs.append(r.events.get())
        if r.result is not None:
            total_comp += r.result.completion_tokens
        lat.append((r.rid, r.params.max_tokens, r.result.completion_tokens if r.result else 0,
                    r.result.decode_time if r.result else 0.0))
    agg = total_comp / max(wall, 1e-9)
    if is0:
        print(f"continuous B={args.num_requests} max_batch={args.max_batch} steps={steps} "
              f"max_active={max_active} wall={wall:.3f}s total_completion={total_comp} "
              f"agg_tok_s={agg:.1f}", flush=True)
        print("requests (rid,max_tokens,completion,decode_s):", lat, flush=True)


if __name__ == "__main__":
    main()
