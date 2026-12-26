#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Benchmark fixed-batch decode throughput (single node or TP via mlx.launch)."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / ".chonkmlx/models/converted"))
    ap.add_argument("--batch-sizes", default="1,2,4,8")
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()
    eng = Engine(args.weights, max_model_len=args.max_model_len, verbose=False)
    is0 = eng.tp_rank == 0
    if is0:
        print(f"tp={eng.tp_size} prompt_tokens={args.prompt_tokens} "
              f"decode_tokens={args.max_tokens} temp={args.temperature}", flush=True)
    base = eng.tokenizer.encode_text(
        "The quick brown fox jumps over the lazy dog. " * 20, bos=True, eos=False)
    if len(base) >= args.prompt_tokens:
        prompt = base[:args.prompt_tokens]
    else:
        prompt = (base * (args.prompt_tokens // max(1, len(base)) + 1))[:args.prompt_tokens]
    for B in [int(x) for x in args.batch_sizes.split(",") if x.strip()]:
        prompts = [prompt] * B
        sp = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature)
        # warmup
        eng.generate_batch(prompts, params=sp)
        best = None
        for i in range(max(1, args.repeats)):
            t0 = time.perf_counter()
            outs = eng.generate_batch(prompts, params=sp)
            wall = time.perf_counter() - t0
            if is0:
                decode_wall = max(o.decode_time for o in outs)
                toks = sum(o.completion_tokens for o in outs)
                agg = toks / max(decode_wall, 1e-9)
                per = (toks / B) / max(decode_wall, 1e-9)
                prefill = max(o.prompt_time for o in outs)
                print(f"B={B:2d} total={wall:.3f}s prefill_max={prefill:.3f}s "
                      f"decode_wall={decode_wall:.3f}s agg_tok_s={agg:.1f} "
                      f"per_seq_tok_s={per:.1f}", flush=True)
                if best is None or agg > best:
                    best = agg
        if is0 and args.repeats > 1:
            print(f"B={B:2d} best_agg_tok_s={best:.1f}", flush=True)


if __name__ == "__main__":
    main()
