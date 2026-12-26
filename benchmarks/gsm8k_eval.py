#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""GSM8K evaluation for ChonkMLX (single or TP via mlx.launch).

Supports multi-sample reporting (e.g. --samples 4 for avg@4), numeric-safe
answer normalization (16.00 == 16), recommended sampling flags, and explicit
MTP control. Note: an explicit --seed causes Engine to use its deterministic
non-MTP path; leave --seed unset for MTP benchmark runs.
"""
from __future__ import annotations
import argparse, json, re, sys, time, urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"

def load_gsm8k(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "gsm8k_test.jsonl"
    if not path.exists():
        data = urllib.request.urlopen(GSM8K_URL, timeout=60).read()
        path.write_bytes(data)
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows

def extract_answer(text: str) -> str | None:
    # prefer explicit #### marker
    m = re.findall(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    # fallback: last number
    nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None

def gold_answer(row: dict) -> str:
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)", row["answer"])
    return m.group(1).replace(",", "").strip() if m else ""

def _as_decimal(s: str | None):
    if s is None:
        return None
    try:
        return Decimal(str(s).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None

def answers_equal(pred: str | None, gold: str | None) -> bool:
    """Numeric-safe comparison so 16.00 matches gold 16."""
    if pred is None or gold is None:
        return False
    pn, gn = _as_decimal(pred), _as_decimal(gold)
    if pn is not None and gn is not None:
        return pn == gn
    return str(pred).strip() == str(gold).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path.home() / ".chonkmlx/models/converted"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1,
                    help="samples per question (e.g. 4 for avg@4)")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed; note explicit seeds bypass MTP in Engine")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--cache-dir", default=str(Path.home() / ".chonkmlx/cache"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    mg = ap.add_mutually_exclusive_group()
    mg.add_argument("--use-mtp", dest="use_mtp", action="store_true", default=None,
                    help="enable MTP (default: env CHONKMLX_MTP / Engine default)")
    mg.add_argument("--no-mtp", dest="use_mtp", action="store_false", default=None,
                    help="disable MTP even if CHONKMLX_MTP is set")
    ap.add_argument("--mtp-depth", type=int, default=3)
    args = ap.parse_args()
    if args.samples < 1:
        raise SystemExit("--samples must be >= 1")

    eng = Engine(args.weights, max_model_len=args.max_model_len, verbose=False,
                 use_mtp=args.use_mtp, mtp_depth=args.mtp_depth)
    is0 = eng.tp_rank == 0
    rows = load_gsm8k(Path(args.cache_dir))[args.offset:args.offset + args.limit]

    correct = total_generations = 0
    row_any_correct = row_all_correct = 0
    finish_counts: dict[str, int] = {}
    total_prompt = total_comp = 0
    total_prompt_time = total_decode_time = 0.0
    results = []
    t_all = time.time()
    for i, row in enumerate(rows):
        gold = gold_answer(row)
        msgs = [
            {"role": "system", "content": "Solve the problem step by step and put the final numeric answer after ####."},
            {"role": "user", "content": row["question"]},
        ]
        row_samples = []
        row_correct = 0
        row_tokens = 0
        for s in range(args.samples):
            seed_i = None
            if args.seed is not None:
                seed_i = int(args.seed) + (args.offset + i) * args.samples + s
            sp = SamplingParams(
                max_tokens=args.max_tokens, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                seed=seed_i)
            out = eng.generate(messages=msgs, reasoning_effort=args.reasoning_effort,
                               params=sp)
            if not is0:
                continue
            pred = extract_answer(out.text)
            ok = answers_equal(pred, gold)
            correct += int(ok)
            total_generations += 1
            row_correct += int(ok)
            row_tokens += out.completion_tokens
            total_prompt += out.prompt_tokens
            total_comp += out.completion_tokens
            total_prompt_time += out.prompt_time
            total_decode_time += out.decode_time
            finish_counts[out.finish_reason] = finish_counts.get(out.finish_reason, 0) + 1
            row_samples.append({
                "sample": s,
                "gold": gold,
                "pred": pred,
                "ok": ok,
                "finish": out.finish_reason,
                "completion_tokens": out.completion_tokens,
                "prompt_time": out.prompt_time,
                "decode_time": out.decode_time,
                "text": out.text if args.show else None,
            })
        if is0:
            if row_correct > 0:
                row_any_correct += 1
            if row_correct == args.samples:
                row_all_correct += 1
            pred0 = row_samples[0]["pred"] if row_samples else None
            finish0 = row_samples[0]["finish"] if row_samples else None
            acc = correct / max(total_generations, 1)
            if args.samples == 1:
                print(f"[{i+1}/{len(rows)}] {'OK' if row_correct else 'BAD'} "
                      f"gold={gold} pred={pred0} tok={row_tokens} finish={finish0} "
                      f"acc={acc:.3f} elapsed={time.time()-t_all:.1f}s", flush=True)
            else:
                print(f"[{i+1}/{len(rows)}] {row_correct}/{args.samples} "
                      f"gold={gold} pred0={pred0} tok={row_tokens} "
                      f"acc={acc:.3f} elapsed={time.time()-t_all:.1f}s", flush=True)
            rec = {
                "i": args.offset + i,
                "gold": gold,
                "sample_correct": row_correct,
                "row_accuracy": row_correct / args.samples,
                "samples": row_samples,
            }
            if args.samples == 1:
                rec.update({
                    "pred": pred0,
                    "ok": bool(row_correct),
                    "finish": finish0,
                    "completion_tokens": row_tokens,
                })
            results.append(rec)

    if is0:
        n = len(rows)
        summary = {
            "n": n,
            "samples_per_question": args.samples,
            "total_generations": total_generations,
            "correct": correct,
            "accuracy": correct / max(total_generations, 1),
            "row_any_correct": row_any_correct,
            "row_all_correct": row_all_correct,
            "finish_counts": finish_counts,
            "length_hits": finish_counts.get("length", 0),
            "tp_size": eng.tp_size,
            "weights": args.weights,
            "max_model_len": args.max_model_len,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "samples": args.samples,
            "seed": args.seed,
            "mtp_enabled": getattr(eng, "mtp", None) is not None,
            "mtp_depth": args.mtp_depth if getattr(eng, "mtp", None) is not None else None,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "avg_completion_tokens": total_comp / max(total_generations, 1),
            "prefill_tok_s": total_prompt / max(total_prompt_time, 1e-9),
            "decode_tok_s": total_comp / max(total_decode_time, 1e-9),
            "elapsed_s": time.time() - t_all,
        }
        print(json.dumps(summary, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2))

if __name__ == "__main__":
    main()
