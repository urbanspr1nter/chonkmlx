#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Needle-in-a-haystack evaluation for ChonkMLX."""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams

FILLER = ("The archive contains many pages of notes about weather, history, science, "
          "geography, literature, mathematics, and daily life. ")

def make_prompt(ctx_tokens: int, passkey: str, depth: float, tokenizer) -> str:
    question = f"\nQuestion: What is the secret passkey? Answer with the passkey only.\nAnswer:"
    needle = f"\nThe secret passkey is {passkey}. Remember it carefully.\n"
    target_filler_tokens = max(32, ctx_tokens - len(tokenizer.encode_text(question + needle, bos=False)) - 8)
    # Tokenizing repeated filler is not exactly additive at unit boundaries;
    # measure the marginal tokens per repeated unit so total prompt tokens
    # match ctx_tokens closely (important for 900K/1M tests).
    f2 = len(tokenizer.encode_text(FILLER * 2, bos=False))
    f4 = len(tokenizer.encode_text(FILLER * 4, bos=False))
    fill_units = max(1, (f4 - f2) // 2)
    total_units = max(2, target_filler_tokens // fill_units)
    pre_units = int(total_units * depth)
    pre = FILLER * pre_units
    post = FILLER * (total_units - pre_units)
    return pre + needle + post + question

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / ".chonkmlx/models/converted"))
    ap.add_argument("--contexts", default="2048,4096,8192")
    ap.add_argument("--depths", default="0.25,0.5,0.75")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--approx-prefill", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--approx-threshold", type=int, default=32768)
    ap.add_argument("--approx-group-size", type=int, default=256)
    ap.add_argument("--approx-reps", type=int, default=4)
    ap.add_argument("--approx-tail", type=int, default=32)
    ap.add_argument("--prefill-chunk-size", type=int, default=2048)
    args = ap.parse_args()
    contexts = [int(x) for x in args.contexts.split(",")]
    depths = [float(x) for x in args.depths.split(",")]
    mxlen = args.max_model_len or min(1048576, max(8192, max(contexts) + max(1024, args.max_tokens + 64)))
    eng = Engine(args.weights, max_model_len=mxlen, verbose=False,
                 approx_prefill=args.approx_prefill,
                 approx_threshold=args.approx_threshold,
                 approx_group_size=args.approx_group_size,
                 approx_reps=args.approx_reps,
                 approx_tail=args.approx_tail,
                 prefill_chunk_size=args.prefill_chunk_size)
    is0 = eng.tp_rank == 0
    rng = random.Random(args.seed)
    results = []
    t_all = time.time()
    for ctx in contexts:
        for depth in depths:
            passkey = f"{rng.randint(100000, 999999)}"
            prompt = make_prompt(ctx, passkey, depth, eng.tokenizer)
            msgs = [{"role": "user", "content": prompt}]
            ids, _ = eng.tokenizer.encode_chat(msgs)
            sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
            out = eng.generate(messages=msgs, reasoning_effort=args.reasoning_effort, params=sp)
            if is0:
                combined = (out.reasoning_content or "") + " " + out.text
                ok = passkey in combined
                rec = {"ctx_target": ctx, "prompt_tokens": out.prompt_tokens, "depth": depth,
                       "passkey": passkey, "ok": ok, "text": out.text,
                       "reasoning": out.reasoning_content, "finish": out.finish_reason,
                       "prompt_time": out.prompt_time, "decode_time": out.decode_time,
                       "prefill_tok_s": out.prompt_tokens / max(out.prompt_time, 1e-9),
                       "completion_tokens": out.completion_tokens}
                results.append(rec)
                print(f"ctx={out.prompt_tokens:7d} depth={depth:.3f} {'OK' if ok else 'BAD'} "
                      f"prefill={out.prompt_time:.2f}s ({rec['prefill_tok_s']:.0f} tok/s) "
                      f"decode={out.decode_time:.2f}s "
                      f"({out.completion_tokens/max(out.decode_time,1e-9):.1f} tok/s) "
                      f"text={out.text[:40]!r}", flush=True)
    if is0:
        summary = {"n": len(results), "correct": sum(r["ok"] for r in results),
                   "accuracy": sum(r["ok"] for r in results) / max(len(results), 1),
                   "tp_size": eng.tp_size, "elapsed_s": time.time() - t_all}
        print(json.dumps(summary, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2))

if __name__ == "__main__":
    main()
