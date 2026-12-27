# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Command line interface for ChonkMLX."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from .engine import Engine
from .memory import DEFAULT_MLX_CACHE_LIMIT_MB
from .sampling import SamplingParams
from .server_utils import (DEFAULT_MAX_BODY_MB, DEFAULT_MIN_P,
                           DEFAULT_MTP_ROUNDS_PER_STEP)


def _is_converted_dir(p: Path) -> bool:
    return (p / "manifest.json").is_file() and (p / "params.json").is_file()


def _is_hf_model_dir(p: Path) -> bool:
    if not p.is_dir() or _is_converted_dir(p):
        return False
    if not ((p / "params.json").is_file() and (p / "tekken.json").is_file()):
        return False
    return any(p.glob("*.safetensors"))


def _default_convert_dir(hf_dir: Path) -> Path:
    root = os.environ.get("CHONKMLX_MODELS_DIR")
    base = Path(root).expanduser() if root else Path.home() / ".chonkmlx" / "models"
    name = hf_dir.resolve().name or "model"
    return base / f"{name}-converted"


def _prepare_weights(weights_arg: str | None):
    """Resolve converted weights, auto-converting an HF checkpoint if needed."""
    explicit = weights_arg is not None
    if explicit:
        p = Path(weights_arg).expanduser()
    else:
        env = os.environ.get("CHONKMLX_MODEL") or os.environ.get("CHONKMLX_WEIGHTS")
        candidates = []
        if env:
            candidates.append(Path(env).expanduser())
        candidates.append(Path.home() / ".chonkmlx" / "models" / "converted")
        p = next((c for c in candidates if c.exists()), None)
    if p is None or not p.exists():
        if not sys.stdin.isatty():
            if p is not None:
                raise SystemExit(
                    f"weights path not found: {p}\n"
                    "Pass -m/--model <converted-or-HF-checkpoint-dir>.")
            raise SystemExit(
                "No model specified. Pass -m/--model <converted-or-HF-checkpoint-dir> "
                "or run `chonkmlx convert --hf-dir ... --out-dir ...`.")
        if p is not None:
            print(f"[chonkmlx] weights path not found: {p}", file=sys.stderr)
            response = None
        else:
            print("[chonkmlx] No converted model found.", file=sys.stderr)
            response = input(
                "Path to converted weights or HF checkpoint (empty to cancel): ").strip()
            if not response:
                raise SystemExit("cancelled")
        while p is None or not p.exists():
            if response is None:
                response = input(
                    "Path to converted weights or HF checkpoint (empty to cancel): ").strip()
                if not response:
                    raise SystemExit("cancelled")
            p = Path(response).expanduser()
            response = None
            if not p.exists():
                print(f"[chonkmlx] path not found: {p}", file=sys.stderr)
    if p.is_file():
        raise SystemExit(f"weights path must be a directory: {p}")
    if _is_converted_dir(p):
        return str(p)
    if _is_hf_model_dir(p):
        out = _default_convert_dir(p)
        if _is_converted_dir(out):
            print(f"[chonkmlx] using converted weights: {out}", file=sys.stderr)
            return str(out)
        if os.environ.get("CHONKMLX_NO_AUTO_CONVERT", "").strip() in ("1", "true", "yes", "on"):
            raise SystemExit(
                "HF checkpoint needs conversion. Run:\n"
                f"  chonkmlx convert --hf-dir {p} --out-dir {out}")
        print(f"[chonkmlx] converting HF checkpoint {p} -> {out} (one-time, ~56 GB)...",
              file=sys.stderr)
        from .convert import convert
        convert(p, out)
        if not _is_converted_dir(out):
            raise SystemExit(f"conversion failed to produce {out}")
        return str(out)
    raise SystemExit(
        f"not a recognized converted weights dir or HF checkpoint: {p}\n"
        "Expected manifest.json+params.json (converted) or consolidated *.safetensors "
        "plus params.json and tekken.json (HF checkpoint).")


_SUBCOMMANDS = {"generate", "chat", "serve", "bench", "convert", "info"}
_GLOBAL_VALUE_FLAGS = {
    "-m", "--model", "--weights", "--tokenizer", "--max-model-len",
    "--approx-prefill", "--approx-threshold", "--approx-group-size",
    "--approx-reps", "--approx-tail", "--prefill-chunk-size", "--mtp-depth",
    "--debug-log-dir", "--debug-stall-s",
}
_GLOBAL_BOOL_FLAGS = {"--use-mtp", "--strip-reasoning", "--debug"}


def _normalize_argv(argv):
    """Allow global engine flags (e.g. -m/--max-model-len) after the subcommand.

    vLLM/llama-server style: `chonkmlx serve -m weights --max-model-len 1048576`
    is rewritten to argparse's global-before-subcommand form.
    """
    argv = list(argv)
    if not argv:
        return argv
    idx = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok in _SUBCOMMANDS:
            idx = i
            break
        key = tok.split("=", 1)[0]
        if key in _GLOBAL_VALUE_FLAGS:
            i += 1 if "=" in tok else 2
            continue
        if tok.startswith("-m") and not tok.startswith("--") and len(tok) > 2:
            i += 1
            continue
        i += 1
    if idx is None:
        return argv
    before, sub, after = argv[:idx], argv[idx], argv[idx + 1:]
    moved, keep = [], []
    j = 0
    while j < len(after):
        tok = after[j]
        if tok == "--":
            keep.extend(after[j:])
            break
        key, eq, _ = tok.partition("=")
        if key in _GLOBAL_VALUE_FLAGS:
            if eq:
                moved.append(tok)
                j += 1
                continue
            moved.append(tok)
            if j + 1 < len(after):
                moved.append(after[j + 1])
                j += 2
            else:
                j += 1
            continue
        if tok in _GLOBAL_BOOL_FLAGS:
            moved.append(tok)
            j += 1
            continue
        if tok.startswith("-m") and not tok.startswith("--") and len(tok) > 2:
            moved.extend(["-m", tok[2:]])
            j += 1
            continue
        keep.append(tok)
        j += 1
    return before + moved + [sub] + keep


def add_gen_args(p: argparse.ArgumentParser):
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--min-p", type=float, default=DEFAULT_MIN_P)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--frequency-penalty", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--stop", action="append", default=None)
    p.add_argument("--stream", action="store_true", default=False)
    p.add_argument("--logprobs", action="store_true", default=False)


def params_from_args(a) -> SamplingParams:
    return SamplingParams(
        max_tokens=a.max_tokens,
        temperature=a.temperature,
        top_p=a.top_p,
        top_k=a.top_k,
        min_p=a.min_p,
        repetition_penalty=a.repetition_penalty,
        frequency_penalty=a.frequency_penalty,
        presence_penalty=a.presence_penalty,
        seed=a.seed,
        stop=a.stop,
        logprobs=a.logprobs,
    )


def make_engine(args, **kwargs):
    return Engine(
        args.weights, args.tokenizer, max_model_len=args.max_model_len,
        approx_prefill=getattr(args, "approx_prefill", "auto"),
        approx_threshold=getattr(args, "approx_threshold", 32768),
        approx_group_size=getattr(args, "approx_group_size", 256),
        approx_reps=getattr(args, "approx_reps", 4),
        approx_tail=getattr(args, "approx_tail", 32),
        prefill_chunk_size=getattr(args, "prefill_chunk_size", 2048),
        use_mtp=(True if getattr(args, "use_mtp", False) else None),
        mtp_depth=getattr(args, "mtp_depth", 3),
        preserve_reasoning=(False if getattr(args, "strip_reasoning", False) else None),
        **kwargs)


def cmd_generate(args):
    eng = make_engine(args)
    sp = params_from_args(args)
    if args.chat:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        content = args.prompt
        if args.image:
            content = [{"type": "text", "text": args.prompt}]
            for img in args.image:
                content.append({"type": "image_url", "image_url": {"url": img}})
        msgs.append({"role": "user", "content": content})
        if args.stream:
            raw = ""
            for ev in eng.stream(messages=msgs, reasoning_effort=args.reasoning_effort, params=sp):
                if ev["type"] == "token":
                    raw += ev["text"]
                    if eng.tp_rank == 0:
                        print(ev["text"], end="", flush=True)
                elif ev["type"] == "done":
                    res = ev["result"]
            if eng.tp_rank == 0:
                print()
            return
        out = eng.generate(messages=msgs, reasoning_effort=args.reasoning_effort, params=sp)
    else:
        ids = eng.tokenizer.encode_text(args.prompt, bos=True, eos=False)
        if args.stream:
            for ev in eng.stream(prompt_ids=ids, params=sp):
                if ev["type"] == "token" and eng.tp_rank == 0:
                    print(ev["text"], end="", flush=True)
            if eng.tp_rank == 0:
                print()
            return
        out = eng.generate(prompt_ids=ids, params=sp)
    if eng.tp_rank != 0:
        return
    if args.json:
        print(json.dumps({
            "text": out.text,
            "reasoning_content": out.reasoning_content,
            "tokens": out.tokens,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "finish_reason": out.finish_reason,
            "prompt_time": out.prompt_time,
            "decode_time": out.decode_time,
            "logprobs": out.logprobs,
        }, indent=2))
    else:
        if out.reasoning_content:
            print(f"[thinking]\n{out.reasoning_content}\n[/thinking]" if args.show_thinking else "", end="")
        print(out.text)


def cmd_chat(args):
    eng = make_engine(args)
    if eng.tp_size > 1:
        raise SystemExit("interactive chat is not supported with TP; use generate/bench/serve")
    history = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    sp = params_from_args(args)
    while True:
        try:
            line = input("user> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        if line.strip() in ("/exit", "/quit"):
            break
        history.append({"role": "user", "content": line})
        out = eng.generate(messages=history, reasoning_effort=args.reasoning_effort, params=sp)
        if out.reasoning_content and args.show_thinking:
            print(f"[thinking] {out.reasoning_content}")
        print(f"assistant> {out.text}")
        history.append({"role": "assistant", "content": out.text,
                        "reasoning_content": out.reasoning_content})


def _env_int(name, default):
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    try:
        return int(v)
    except ValueError:
        raise SystemExit(f"invalid integer for {name}: {v!r}")


def _env_float(name, default):
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    try:
        return float(v)
    except ValueError:
        raise SystemExit(f"invalid float for {name}: {v!r}")


def _env_bool(name, default=False):
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _parse_mb_auto(v, env_name):
    """None/'auto' -> None (auto), positive int -> MB, 0 -> disabled."""
    if v is None:
        v = os.environ.get(env_name)
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("", "auto"):
        return None
    if s in ("off", "none", "disabled"):
        return 0
    try:
        n = int(s)
    except ValueError:
        raise SystemExit(f"invalid MB value for {env_name}: {v!r} (use auto or integer)")
    if n < 0:
        raise SystemExit(f"{env_name} must be >= 0")
    return n


def cmd_serve(args):
    from .server import serve
    prefix_mb = _parse_mb_auto(getattr(args, "prefix_cache_mb", None),
                               "CHONKMLX_PREFIX_CACHE_MB")
    max_kv_mb = _parse_mb_auto(getattr(args, "max_kv_mb", None),
                               "CHONKMLX_MAX_KV_MB")
    timeout = getattr(args, "request_timeout", None)
    if timeout is None:
        timeout = _env_float("CHONKMLX_REQUEST_TIMEOUT", 0.0)
    max_batch = getattr(args, "max_batch", None)
    if max_batch is None:
        max_batch = _env_int("CHONKMLX_MAX_BATCH", 8)
    prefill_step = getattr(args, "prefill_step_tokens", None)
    if prefill_step is None:
        prefill_step = _env_int("CHONKMLX_PREFILL_STEP_TOKENS", 256)
    cold_prefill = getattr(args, "cold_prefill_step_tokens", None)
    if cold_prefill is None:
        cv = os.environ.get("CHONKMLX_COLD_PREFILL_STEP_TOKENS")
        cold_prefill = (_env_int("CHONKMLX_COLD_PREFILL_STEP_TOKENS", 1024)
                        if cv else None)
    vision_steps = getattr(args, "vision_step_layers", None)
    if vision_steps is None:
        vision_steps = _env_int("CHONKMLX_VISION_STEP_LAYERS", 1)
    mtp_rounds = getattr(args, "mtp_rounds_per_step", None)
    if mtp_rounds is None:
        mtp_rounds = _env_int("CHONKMLX_MTP_ROUNDS_PER_STEP",
                           DEFAULT_MTP_ROUNDS_PER_STEP)
    max_queue = getattr(args, "max_queue", None)
    if max_queue is None:
        max_queue = _env_int("CHONKMLX_MAX_QUEUE", 256)
    max_body_mb = getattr(args, "max_body_mb", None)
    if max_body_mb is None:
        max_body_mb = _env_int("CHONKMLX_MAX_BODY_MB", DEFAULT_MAX_BODY_MB)
    headroom_mb = getattr(args, "memory_headroom_mb", None)
    if headroom_mb is None:
        hv = os.environ.get("CHONKMLX_MEMORY_HEADROOM_MB")
        headroom_mb = _env_int("CHONKMLX_MEMORY_HEADROOM_MB", None) if hv else None
    cache_limit_mb = getattr(args, "mlx_cache_limit_mb", None)
    if cache_limit_mb is None:
        cache_limit_mb = _env_int(
            "CHONKMLX_MLX_CACHE_LIMIT_MB", DEFAULT_MLX_CACHE_LIMIT_MB)
    max_model_len = args.max_model_len
    if max_model_len is None:
        mlenv = os.environ.get("CHONKMLX_MAX_MODEL_LEN")
        if mlenv:
            max_model_len = _env_int("CHONKMLX_MAX_MODEL_LEN", None)
    log_level = getattr(args, "log_level", None) or os.environ.get(
        "CHONKMLX_LOG_LEVEL", "INFO")
    log_json = bool(getattr(args, "log_json", False)) or _env_bool(
        "CHONKMLX_LOG_JSON", False)
    default_reasoning_effort = getattr(args, "default_reasoning_effort", None)
    if default_reasoning_effort is None:
        dv = os.environ.get("CHONKMLX_DEFAULT_REASONING_EFFORT")
        if dv:
            default_reasoning_effort = dv.strip().lower()
            if default_reasoning_effort not in ("low", "high", "max"):
                raise SystemExit(
                    "CHONKMLX_DEFAULT_REASONING_EFFORT must be low, high, or max")
    default_max_tokens = getattr(args, "default_max_tokens", None)
    if default_max_tokens is None:
        dv = os.environ.get("CHONKMLX_DEFAULT_MAX_TOKENS")
        if dv is not None and dv.strip() != "":
            default_max_tokens = _env_int("CHONKMLX_DEFAULT_MAX_TOKENS", 0)
    if default_max_tokens is not None:
        if default_max_tokens == 0:
            default_max_tokens = None
        elif default_max_tokens < 0:
            raise SystemExit("default_max_tokens must be >= 0 (0 = context remainder)")
    default_min_p = getattr(args, "default_min_p", None)
    if default_min_p is None:
        mv = os.environ.get("CHONKMLX_DEFAULT_MIN_P")
        default_min_p = (float(mv) if mv is not None and mv.strip() != ""
                         else DEFAULT_MIN_P)
    if not math.isfinite(default_min_p) or default_min_p < 0.0 or default_min_p > 1.0:
        raise SystemExit("default_min_p must be in [0, 1]")
    sse_keepalive = getattr(args, "sse_keepalive_s", None)
    if sse_keepalive is None:
        sse_keepalive = _env_float("CHONKMLX_SSE_KEEPALIVE_S", 5.0)
    use_mtp = bool(getattr(args, "use_mtp", False)) or _env_bool(
        "CHONKMLX_MTP", False) or _env_bool("CHONKMLX_USE_MTP", False)
    strip_reasoning = bool(getattr(args, "strip_reasoning", False)) or _env_bool(
        "CHONKMLX_STRIP_REASONING", False)
    preserve_reasoning = not strip_reasoning
    from .debug import resolve_debug_config
    dbg = resolve_debug_config(
        debug=bool(getattr(args, "debug", False)),
        log_dir=getattr(args, "debug_log_dir", None),
        stall_s=getattr(args, "debug_stall_s", None))
    serve(args.weights, args.tokenizer, host=args.host, port=args.port,
          max_model_len=max_model_len, max_batch=max_batch,
          prefix_cache_mb=prefix_mb,
          prefix_cache_min_tokens=getattr(args, "prefix_cache_min_tokens", 64),
          prefill_step_tokens=prefill_step,
          max_kv_mb=max_kv_mb,
          max_queue=max_queue,
          request_timeout_s=timeout,
          use_mtp=use_mtp,
          mtp_depth=getattr(args, "mtp_depth", 3),
          max_body_mb=max_body_mb,
          memory_headroom_mb=headroom_mb,
          mlx_cache_limit_mb=cache_limit_mb,
          log_level=log_level,
          log_json=log_json,
          cold_prefill_step_tokens=cold_prefill,
          vision_step_layers=vision_steps,
          mtp_rounds_per_step=mtp_rounds,
          default_reasoning_effort=default_reasoning_effort,
          default_max_tokens=default_max_tokens,
          default_min_p=default_min_p,
          preserve_reasoning=preserve_reasoning,
          sse_keepalive_s=sse_keepalive,
          debug=dbg["enabled"],
          debug_log_dir=dbg["log_dir"],
          debug_stall_s=dbg["stall_s"])


def cmd_bench(args):
    eng = make_engine(args)
    is0 = eng.tp_rank == 0
    prompt = args.prompt or "The quick brown fox jumps over the lazy dog. " * 8
    ids = eng.tokenizer.encode_text(prompt, bos=True, eos=False)
    if args.prompt_tokens:
        base = ids if ids else [1]
        ids = (base * (args.prompt_tokens // len(base) + 1))[:args.prompt_tokens]
    n_prompt = len(ids)
    if is0:
        print(f"prompt tokens: {n_prompt}, decode tokens: {args.max_tokens}, "
              f"max-seq: {eng.max_model_len}, tp: {eng.tp_size}", flush=True)
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    t0 = time.time()
    out = eng.generate(prompt_ids=ids, params=sp)
    if is0:
        print(f"first run (warmup): {time.time()-t0:.2f}s", flush=True)
    times = []
    for i in range(args.repeats):
        t0 = time.time()
        out = eng.generate(prompt_ids=ids, params=sp)
        dt = time.time() - t0
        times.append(dt)
        if is0:
            ptime = max(out.prompt_time, 1e-9)
            dtime = max(out.decode_time, 1e-9)
            print(f"run {i+1}: total={dt:.2f}s prompt={ptime:.2f}s ({n_prompt/ptime:.1f} tok/s prefill) "
                  f"decode={dtime:.2f}s ({out.completion_tokens/dtime:.1f} tok/s)", flush=True)
    if times and is0:
        print(f"median total: {sorted(times)[len(times)//2]:.2f}s", flush=True)


def cmd_convert(args):
    from .convert import convert
    convert(Path(args.hf_dir), Path(args.out_dir), args.skip_vision)


def cmd_info(args):
    eng = make_engine(args, verbose=False)
    cfg = eng.cfg
    print(json.dumps({
        "weights": str(eng.weights_dir),
        "hidden_size": cfg.hidden_size,
        "blocks": cfg.n_blocks,
        "gdp_layers": len(eng.model.gdp_layer_indices),
        "dsa_layers": len(eng.model.dsa_layer_indices),
        "moe_layers": sum(1 for L in cfg.layers if L.ffn == "moe"),
        "dense_layers": sum(1 for L in cfg.layers if L.ffn == "dense"),
        "vocab": cfg.vocab_size,
        "max_context": cfg.max_position_embeddings,
    }, indent=2))


def build_parser():
    ap = argparse.ArgumentParser(
        prog="chonkmlx",
        description="ChonkMLX: fast MLX/Metal inference engine for NemoChonk",
        epilog="Example: chonkmlx serve -m /path/to/converted --max-model-len 1048576")
    ap.add_argument("-m", "--model", "--weights", dest="weights", default=None,
                    help="converted weights directory or raw HF checkpoint dir; "
                         "auto-converts HF dirs, prompts when omitted on a TTY")
    ap.add_argument("--tokenizer", default=None, help="path to tekken.json (default: source dir)")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--strip-reasoning", action="store_true", default=False,
                    help="drop past assistant reasoning_content from prompt history "
                         "(default: preserve it, matching the model's chat template)")
    ap.add_argument("--approx-prefill", default="auto", choices=["auto", "on", "off"],
                    help="long-context grouped sparse prefill: auto (default, >= threshold), on, off")
    ap.add_argument("--approx-threshold", type=int, default=32768)
    ap.add_argument("--approx-group-size", type=int, default=256)
    ap.add_argument("--approx-reps", type=int, default=4)
    ap.add_argument("--use-mtp", action="store_true", default=False,
                    help="enable Mistral 5 Nano MTP speculative decoding")
    ap.add_argument("--mtp-depth", type=int, default=3)
    ap.add_argument("--approx-tail", type=int, default=32,
                    help="final prompt tokens processed with exact T=1 sparse path")
    ap.add_argument("--prefill-chunk-size", type=int, default=2048)
    ap.add_argument("--debug", action="store_true", default=False,
                    help="enable server debug timing ring, persistent debug log, "
                         "and stall diagnostics")
    ap.add_argument("--debug-log-dir", default=None,
                    help="debug log directory (default: ~/.chonkmlx/logs)")
    ap.add_argument("--debug-stall-s", type=float, default=None,
                    help="stall capture threshold seconds (default 30; 0 disables)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate from a prompt")
    add_gen_args(g)
    g.add_argument("--prompt", default="Hello")
    g.add_argument("--chat", action="store_true")
    g.add_argument("--system", default=None)
    g.add_argument("--reasoning-effort", default=None, choices=["low", "high", "max"])
    g.add_argument("--image", action="append", default=None)
    g.add_argument("--json", action="store_true")
    g.add_argument("--show-thinking", action="store_true")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("chat", help="interactive chat")
    add_gen_args(c)
    c.add_argument("--system", default=None)
    c.add_argument("--reasoning-effort", default="high", choices=["low", "high", "max"])
    c.add_argument("--show-thinking", action="store_true")
    c.set_defaults(func=cmd_chat)

    s = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--max-batch", type=int, default=None,
                   help="maximum active batch rows (default: env CHONKMLX_MAX_BATCH or 8)")
    s.add_argument("--prefix-cache-mb", default=None,
                   help="prefix snapshot cache RAM budget: auto (default), MB, or 0 to disable "
                        "(env CHONKMLX_PREFIX_CACHE_MB)")
    s.add_argument("--prefix-cache-min-tokens", type=int, default=64)
    s.add_argument("--prefill-step-tokens", type=int, default=None,
                   help="prefill tokens per scheduler step when interleaved with decode "
                        "(default: env CHONKMLX_PREFILL_STEP_TOKENS or 256)")
    s.add_argument("--cold-prefill-step-tokens", type=int, default=None,
                   help="prefill token budget per scheduler step when no decode rows "
                        "are active (default: env CHONKMLX_COLD_PREFILL_STEP_TOKENS "
                        "or 1024)")
    s.add_argument("--vision-step-layers", type=int, default=None,
                   help="vision transformer layers per scheduler step (default: env "
                        "CHONKMLX_VISION_STEP_LAYERS or 1)")
    s.add_argument("--mtp-rounds-per-step", type=int, default=None,
                   help="MTP speculative rounds per scheduler step (default: env "
                        "CHONKMLX_MTP_ROUNDS_PER_STEP or 1)")
    s.add_argument("--max-kv-mb", default=None,
                   help="KV/state admission budget: auto (default), MB, or 0 to disable "
                        "(env CHONKMLX_MAX_KV_MB)")
    s.add_argument("--memory-headroom-mb", type=int, default=None,
                   help="auto-budget safety headroom in MB (default: env "
                        "CHONKMLX_MEMORY_HEADROOM_MB or max(8192, 20%% of RAM))")
    s.add_argument("--mlx-cache-limit-mb", type=int, default=None,
                   help="MLX allocator recycled-buffer cache limit in MB (default: env "
                        f"CHONKMLX_MLX_CACHE_LIMIT_MB or {DEFAULT_MLX_CACHE_LIMIT_MB}; "
                        "0 disables caching)")
    s.add_argument("--max-body-mb", type=int, default=None,
                   help="maximum HTTP request body size in MB (default: env "
                        f"CHONKMLX_MAX_BODY_MB or {DEFAULT_MAX_BODY_MB})")
    s.add_argument("--max-queue", type=int, default=None,
                   help="maximum queued/prefilling requests (default: env "
                        "CHONKMLX_MAX_QUEUE or 256; 0 disables)")
    s.add_argument("--request-timeout", type=float, default=None,
                   help="per-request wall timeout in seconds (default: env "
                        "CHONKMLX_REQUEST_TIMEOUT or 0=disabled)")
    s.add_argument("--log-level", default=None,
                   help="logging level (default: env CHONKMLX_LOG_LEVEL or INFO)")
    s.add_argument("--log-json", action="store_true", default=False,
                   help="emit structured JSON access logs (or env CHONKMLX_LOG_JSON=1)")
    s.add_argument("--default-reasoning-effort", default=None,
                   choices=["low", "high", "max"],
                   help="reasoning effort for chat requests that omit reasoning_effort "
                        "(default: env CHONKMLX_DEFAULT_REASONING_EFFORT or unset)")
    s.add_argument("--default-max-tokens", type=int, default=None,
                   help="max_tokens for requests that omit max_tokens and "
                        "max_completion_tokens; 0 or unset = no completion cap "
                        "(remaining context window). env CHONKMLX_DEFAULT_MAX_TOKENS")
    s.add_argument("--default-min-p", type=float, default=None,
                   help="min_p for requests that omit min_p (default: env "
                        "CHONKMLX_DEFAULT_MIN_P or 0.005)")
    s.set_defaults(func=cmd_serve)

    b = sub.add_parser("bench", help="benchmark prefill/decode")
    b.add_argument("--prompt", default=None)
    b.add_argument("--prompt-tokens", type=int, default=0)
    b.add_argument("--max-tokens", type=int, default=64)
    b.add_argument("--repeats", type=int, default=2)
    b.set_defaults(func=cmd_bench)

    cv = sub.add_parser("convert", help="convert HF safetensors to MLX shards")
    cv.add_argument("--hf-dir", required=True)
    cv.add_argument("--out-dir", required=True)
    cv.add_argument("--skip-vision", action="store_true")
    cv.set_defaults(func=cmd_convert)

    inf = sub.add_parser("info", help="show model info")
    inf.set_defaults(func=cmd_info)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = _normalize_argv(argv)
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd != "convert":
        args.weights = _prepare_weights(args.weights)
    return args.func(args)


if __name__ == "__main__":
    main()
