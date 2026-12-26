# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Convert the Mistral consolidated HF checkpoint to MLX quantized shards.

Run on a Mac with MLX installed:
    python -m chonkmlx.convert --hf-dir /path/to/model --out-dir /path/to/converted

Layout produced:
  embed.safetensors       tok_embeddings, output, norm, wide readout logit
  layer_00..39.safetensors  per logical block weights (MXFP8 / BF16 / MXFP4)
  vision.safetensors      Pixtral vision tower + projector
  manifest.json
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np

import mlx.core as mx

from .config import ModelConfig, map_hf_name, map_layer_subname, parse_hybrid_layer_pattern
from .safetensors_io import ShardedSafeTensors


def _to_mx(a: np.ndarray) -> mx.array:
    """Convert a numpy array (float32/uint8/etc) to an MLX array."""
    if a.dtype == np.float32:
        return mx.array(a, dtype=mx.float32)
    if a.dtype == np.uint8:
        return mx.array(a, dtype=mx.uint8)
    if a.dtype == np.int32:
        return mx.array(a, dtype=mx.int32)
    return mx.array(a)


def _bf16_to_mx(st: ShardedSafeTensors, name: str) -> mx.array:
    return _to_mx(st.get_f32(name)).astype(mx.bfloat16)


def _quantize_weight(st: ShardedSafeTensors, name: str):
    w = st.get_f32(name)
    wmx = _to_mx(w)
    q, s = mx.quantize(wmx, group_size=32, bits=8, mode="mxfp8")
    mx.eval(q, s)
    # sanity: if qscale_weight exists, verify our e8m0 scales match it
    scale_name = name[: -len(".weight")] + ".qscale_weight"
    if st.has(scale_name):
        qs = st.get_f32(scale_name)
        exp = ((qs.view(np.uint32) >> 23) & 0xFF).astype(np.uint8)
        if exp.shape == tuple(s.shape):
            got = np.array(s)
            if not np.array_equal(exp, got):
                raise RuntimeError(f"scale mismatch for {name}")
    return q, s


def convert_block(st: ShardedSafeTensors, block_idx: int, names: list[str], cfg: ModelConfig,
                  sub_blocks: list[int], out: dict) -> None:
    """Process all HF names belonging to one logical block."""
    exp_prefix = None
    conv_parts = {}
    for name in names:
        if ".experts." in name:
            continue
        if name.endswith(".qscale_weight"):
            continue
        mapped = map_hf_name(name, sub_blocks)
        if mapped is None:
            continue
        prefix = f"layers.{block_idx}."
        if not mapped.startswith(prefix):
            raise RuntimeError(f"mapping mismatch {name} -> {mapped}")
        key = mapped[len(prefix):]
        # conv1d: collect q/k/v and fuse into [conv_dim, 4]
        if key in ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight"):
            part = key.split(".")[1][0]  # q/k/v
            conv_parts[part] = st.get_f32(name)
            continue
        # quantized linear weights
        if key.endswith(".weight") and st.has(name[: -len(".weight")] + ".qscale_weight"):
            q, s = _quantize_weight(st, name)
            base = key[: -len(".weight")]
            out[base + ".weight_q"] = q
            out[base + ".weight_s"] = s
            continue
        # dtype handling
        dt, _ = st.info(name)
        if dt == "BF16":
            out[key] = _bf16_to_mx(st, name)
        else:
            arr = st.raw(name)
            if dt == "F32":
                out[key] = mx.array(arr.astype(np.float32), dtype=mx.float32)
            elif dt == "U8":
                out[key] = mx.array(arr, dtype=mx.uint8)
            else:
                out[key] = _to_mx(arr)
    if conv_parts:
        if set(conv_parts) != {"q", "k", "v"}:
            raise RuntimeError(f"incomplete conv for block {block_idx}")
        cw = np.concatenate([conv_parts["q"], conv_parts["k"], conv_parts["v"]], axis=0)
        out["self_attn.conv1d_weight"] = mx.array(cw, dtype=mx.bfloat16)

    # MoE experts aggregation
    if any(".experts." in n for n in names):
        e0 = "0"
        w1_name = next(n for n in names if n.endswith(f".experts.{e0}.w1.weight"))
        base = w1_name[: -len(f".experts.{e0}.w1.weight")]
        E = cfg.n_experts
        s1 = st.info(f"{base}.experts.0.w1.weight")[1]  # [4096, 384]
        s1s = st.info(f"{base}.experts.0.w1.weight_scale")[1]
        s2 = st.info(f"{base}.experts.0.w2.weight")[1]  # [768, 2048]
        s2s = st.info(f"{base}.experts.0.w2.weight_scale")[1]
        w1 = np.empty((E, *s1), dtype=np.uint8)
        w1s = np.empty((E, *s1s), dtype=np.uint8)
        w2 = np.empty((E, *s2), dtype=np.uint8)
        w2s = np.empty((E, *s2s), dtype=np.uint8)
        for e in range(E):
            p = f"{base}.experts.{e}."
            w1[e] = st.get_u8(p + "w1.weight")
            w1s[e] = st.get_u8(p + "w1.weight_scale")
            w2[e] = st.get_u8(p + "w2.weight")
            w2s[e] = st.get_u8(p + "w2.weight_scale")
            if (e + 1) % 128 == 0:
                print(f"    experts {e+1}/{E}", flush=True)
        # View last dim bytes as uint32 words (little endian); matches MLX packing
        w1_u32 = np.ascontiguousarray(w1).view(np.uint32).reshape(E, s1[0], s1[1] // 4)
        w2_u32 = np.ascontiguousarray(w2).view(np.uint32).reshape(E, s2[0], s2[1] // 4)
        out["mlp.experts.w1_q"] = mx.array(w1_u32, dtype=mx.uint32)
        out["mlp.experts.w1_s"] = mx.array(w1s, dtype=mx.uint8)
        out["mlp.experts.w2_q"] = mx.array(w2_u32, dtype=mx.uint32)
        out["mlp.experts.w2_s"] = mx.array(w2s, dtype=mx.uint8)
        del w1, w1s, w2, w2s, w1_u32, w2_u32
        gc.collect()


def convert_mtp(st: ShardedSafeTensors, out_dir: Path, cfg: ModelConfig) -> None:
    """Convert the checkpoint's single sequential MTP layer + input projection."""
    out: dict = {}
    layer_prefix = "mtp_layers.0."
    # 1) Single MTP decoder layer (DSA SparseMQA + latent shortcut MoE)
    for name in st.weight_map:
        if not name.startswith(layer_prefix):
            continue
        if ".experts." in name:
            continue
        if name.endswith(".qscale_weight"):
            continue
        rest = name[len(layer_prefix):]
        mapped = map_layer_subname(rest)
        if mapped is None:
            continue
        if mapped.endswith(".weight") and st.has(name[: -len(".weight")] + ".qscale_weight"):
            q, s = _quantize_weight(st, name)
            base = mapped[: -len(".weight")]
            out[base + ".weight_q"] = q
            out[base + ".weight_s"] = s
            continue
        dt, _ = st.info(name)
        if dt == "BF16":
            out[mapped] = _bf16_to_mx(st, name)
        elif dt == "F32":
            out[mapped] = mx.array(st.raw(name).astype(np.float32), dtype=mx.float32)
        elif dt == "U8":
            out[mapped] = mx.array(st.raw(name), dtype=mx.uint8)
        else:
            out[mapped] = _to_mx(st.raw(name))
    # fuse MTP attention q/k/v MXFP8 projections (same layout as target DSA)
    q = out.pop("self_attn.wq.weight_q")
    qs = out.pop("self_attn.wq.weight_s")
    k = out.pop("self_attn.wk.weight_q")
    ks = out.pop("self_attn.wk.weight_s")
    v = out.pop("self_attn.wv.weight_q")
    vs = out.pop("self_attn.wv.weight_s")
    out["self_attn.qkv_q"] = mx.concatenate([q, k, v], axis=0)
    out["self_attn.qkv_s"] = mx.concatenate([qs, ks, vs], axis=0)
    # 2) Aggregate routed MXFP4 experts (512)
    base = f"{layer_prefix}experts"
    E = cfg.n_experts
    s1 = st.info(f"{base}.0.w1.weight")[1]
    s1s = st.info(f"{base}.0.w1.weight_scale")[1]
    s2 = st.info(f"{base}.0.w2.weight")[1]
    s2s = st.info(f"{base}.0.w2.weight_scale")[1]
    w1 = np.empty((E, *s1), dtype=np.uint8)
    w1s = np.empty((E, *s1s), dtype=np.uint8)
    w2 = np.empty((E, *s2), dtype=np.uint8)
    w2s = np.empty((E, *s2s), dtype=np.uint8)
    for e in range(E):
        pfx = f"{base}.{e}."
        w1[e] = st.get_u8(pfx + "w1.weight")
        w1s[e] = st.get_u8(pfx + "w1.weight_scale")
        w2[e] = st.get_u8(pfx + "w2.weight")
        w2s[e] = st.get_u8(pfx + "w2.weight_scale")
        if (e + 1) % 128 == 0:
            print(f"    MTP experts {e+1}/{E}", flush=True)
    w1_u32 = np.ascontiguousarray(w1).view(np.uint32).reshape(E, s1[0], s1[1] // 4)
    w2_u32 = np.ascontiguousarray(w2).view(np.uint32).reshape(E, s2[0], s2[1] // 4)
    out["mlp.experts.w1_q"] = mx.array(w1_u32, dtype=mx.uint32)
    out["mlp.experts.w1_s"] = mx.array(w1s, dtype=mx.uint8)
    out["mlp.experts.w2_q"] = mx.array(w2_u32, dtype=mx.uint32)
    out["mlp.experts.w2_s"] = mx.array(w2s, dtype=mx.uint8)
    del w1, w1s, w2, w2s, w1_u32, w2_u32
    gc.collect()
    # 3) MTP global input projection + norms
    for name in st.weight_map:
        if name == "mtp_linear.weight":
            q, s = _quantize_weight(st, name)
            out["mtp_linear.weight_q"] = q
            out["mtp_linear.weight_s"] = s
        elif name in ("mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"):
            out[name] = _bf16_to_mx(st, name)
    mtp_tensors = [k for k in st.weight_map if k.startswith("mtp_layers.0.") and ".experts." not in k]
    expected_bbox = {"self_attn.qkv_q", "self_attn.o_proj.weight_q",
                     "self_attn.indexer.wq_b.weight_q", "mlp.shared_experts.w1.weight_q",
                     "mlp.shared_experts.w2.weight_q", "mlp.experts.w1_q",
                     "mlp.experts.w2_q", "mtp_linear.weight_q",
                     "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"}
    missing = expected_bbox - set(out.keys())
    if missing:
        raise RuntimeError(f"missing MTP converted tensors: {sorted(missing)}")
    path = out_dir / "mtp.safetensors"
    mx.save_safetensors(str(path), out)
    print(f"[convert] mtp saved {len(out)} tensors -> {path}", flush=True)


def convert(hf_dir: Path, out_dir: Path, skip_vision: bool = False):
    t0 = time.time()
    cfg = ModelConfig.from_dir(hf_dir)
    _, _, sub_blocks = parse_hybrid_layer_pattern(cfg.raw["hybrid_layer_pattern"])
    st = ShardedSafeTensors(hf_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[convert] {len(st.weight_map)} tensors, {cfg.n_blocks} blocks")

    # group HF names by logical block
    by_block: list[list[str]] = [[] for _ in range(cfg.n_blocks)]
    global_names, vision_names, mtp_names = [], [], []
    for name in st.weight_map:
        if name.startswith("vision_encoder.") or name.startswith("vision_language_adapter.") \
                or name.startswith("patch_merger.") or name.startswith("pre_mm_projector_norm."):
            vision_names.append(name)
        elif name.startswith("mtp_"):
            mtp_names.append(name)
        elif name.startswith("layers."):
            sub = int(name.split(".", 2)[1])
            by_block[sub_blocks[sub]].append(name)
        else:
            global_names.append(name)

    # global embed / head / norm
    print("[convert] embed/head/norm")
    emb = {}
    for n in global_names:
        mapped = map_hf_name(n, sub_blocks)
        if mapped is None:
            continue
        dt, _ = st.info(n)
        if n == "tok_embeddings.weight":
            mapped = "embed.weight"
        emb[mapped] = _bf16_to_mx(st, n) if dt == "BF16" else _to_mx(st.raw(n))
    mx.save_safetensors(str(out_dir / "embed.safetensors"), emb)
    del emb
    gc.collect()
    print(f"  embed done {time.time()-t0:.1f}s")

    # blocks
    for b in range(cfg.n_blocks):
        tb = time.time()
        out = {}
        convert_block(st, b, by_block[b], cfg, sub_blocks, out)
        spec = cfg.layers[b]
        mx.save_safetensors(str(out_dir / f"layer_{b:02d}.safetensors"), out)
        keys_n = len(out)
        del out
        gc.collect()
        print(f"[convert] layer {b:02d} ({spec.mixer}/{spec.ffn}) {keys_n} tensors {time.time()-tb:.1f}s")
        if b % 4 == 3:
            mx.clear_cache()

    # vision
    if not skip_vision:
        print("[convert] vision tower")
        tv = time.time()
        vis = {}
        for n in vision_names:
            if n.endswith(".qscale_weight"):
                continue
            dt, _ = st.info(n)
            if dt == "BF16":
                vis[n] = _bf16_to_mx(st, n)
            elif dt == "F32":
                vis[n] = mx.array(st.raw(n).astype(np.float32), dtype=mx.float32)
            else:
                vis[n] = _to_mx(st.raw(n))
        mx.save_safetensors(str(out_dir / "vision.safetensors"), vis)
        del vis
        gc.collect()
        print(f"  vision done {time.time()-tv:.1f}s")

    if any(n.startswith("mtp_") for n in st.weight_map):
        print("[convert] MTP layer")
        tm = time.time()
        convert_mtp(st, out_dir, cfg)
        print(f"  mtp done {time.time()-tm:.1f}s", flush=True)

    manifest = {
        "format": "chonkmlx-mlx-v1",
        "source": str(hf_dir),
        "n_blocks": cfg.n_blocks,
        "hidden_size": cfg.hidden_size,
        "n_streams": cfg.n_streams,
        "created": time.time(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # make the converted directory self-contained for tokenizer/config lookup
    for extra in ("params.json", "tekken.json"):
        src = hf_dir / extra
        if src.exists():
            shutil.copyfile(src, out_dir / extra)
    st.close()
    print(f"[convert] complete in {time.time()-t0:.1f}s -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--only-mtp", action="store_true",
                    help="only convert mtp.safetensors (requires existing out dir)")
    args = ap.parse_args()
    if args.only_mtp:
        from .config import ModelConfig
        cfg = ModelConfig.from_dir(Path(args.hf_dir))
        st = ShardedSafeTensors(Path(args.hf_dir))
        convert_mtp(st, Path(args.out_dir), cfg)
        st.close()
        return
    convert(Path(args.hf_dir), Path(args.out_dir), args.skip_vision)


if __name__ == "__main__":
    main()
