# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""MLX implementation of the NemoChonk / Mistral 5 Nano language model."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx

from . import kernels as K
from .config import ModelConfig
from .paged_kv import PageTable, read_pool_range, write_pool_range, write_pool_rows


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def sigmoid(x: mx.array) -> mx.array:
    return mx.sigmoid(x)


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


def layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    return mx.fast.layer_norm(x, weight, bias, eps)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def clamped_relu2_dense(x: mx.array, clamp: float = 16.0) -> mx.array:
    """Dense FFN / shared-expert activation (no intermediate bf16 rounding)."""
    return K.clamped_relu2_dense(x, clamp)


def clamped_relu2_moe(x: mx.array, clamp: float = 16.0) -> mx.array:
    """Routed-expert activation (bf16 rounding of the clamped value)."""
    return K.clamped_relu2_moe(x, clamp)


def mxfp8_mm(x: mx.array, q: mx.array, s: mx.array) -> mx.array:
    return mx.quantized_matmul(x, q, s, transpose=True, group_size=32, bits=8, mode="mxfp8")


def qmm(x: mx.array, kind: str, a, s) -> mx.array:
    if kind == "mxfp8":
        return mx.quantized_matmul(x, a, s, transpose=True, group_size=32, bits=8, mode="mxfp8")
    return bf16_mm(x, a)


def bf16_mm(x: mx.array, w: mx.array) -> mx.array:
    return mx.matmul(x, w.T)


# ---------------------------------------------------------------------------
# Weight preparation
# ---------------------------------------------------------------------------

def _pair(prefix: str, d: dict):
    qk, sk = prefix + ".weight_q", prefix + ".weight_s"
    if qk in d:
        return ("mxfp8", d[qk], d[sk])
    return ("bf16", d[prefix + ".weight"], None)


def _wide_factors(d: dict, prefix: str, max_forget: float):
    """Return (read_factor_f32_rounded_bf16, write_f32, retention_f32).

    For read, the reference kernel casts sigmoid(logit) to the stream dtype (bf16)
    before multiplying; for write, write/retention stay fp32.
    """
    read_logit = d[prefix + ".read_logit"].astype(mx.float32)
    read_factor = mx.sigmoid(read_logit).astype(mx.bfloat16).astype(mx.float32)
    if prefix + ".write_logit" in d:
        write_logit = d[prefix + ".write_logit"].astype(mx.float32)
        write = 2.0 * mx.sigmoid(write_logit)
        ret_logit = d[prefix + ".retention_logit"].astype(mx.float32)
        retention = 1.0 - max_forget * mx.sigmoid(-ret_logit)
    else:
        write = retention = None
    return read_factor, write, retention


def _prep_linear(d: dict, prefix: str):
    kind, a, s = _pair(prefix, d)
    if kind == "mxfp8":
        return (kind, a, s)
    return ("bf16", a, None)


def _fuse_mxfp8(d: dict, prefixes: list[str]):
    qs, ss = [], []
    for p in prefixes:
        kind, a, s = _pair(p, d)
        if kind != "mxfp8":
            raise RuntimeError(f"expected quantized for {p}")
        qs.append(a)
        ss.append(s)
    return mx.concatenate(qs, axis=0), mx.concatenate(ss, axis=0)


def _fuse_bf16(d: dict, prefixes: list[str]):
    ws = []
    for p in prefixes:
        kind, a, s = _pair(p, d)
        if kind != "bf16":
            raise RuntimeError(f"expected bf16 for {p}")
        ws.append(a)
    return mx.concatenate(ws, axis=0)


class Model:
    def __init__(self, weights_dir: str | Path, verbose: bool = True,
                 quantize_gdp: str | bool = "mxfp8", quantize_head: str | bool = "mxfp8",
                 tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        self.quantize_gdp = quantize_gdp
        self.quantize_head = quantize_head
        self.gdp_bits = self._bits(quantize_gdp)
        self.head_bits = self._bits(quantize_head)
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        K.set_wait_fusion(self.tp_size > 1)
        self.tp_group = tp_group
        self.dir = Path(weights_dir)
        self._compiled_dense = {}
        self._compiled_moe = {}
        self._compiled_gdp = {}
        self._compiled_moe_pre = {}
        self._compiled_moe_shared = {}
        manifest = json.loads((self.dir / "manifest.json").read_text())
        params_path = self.dir / "params.json"
        if not params_path.exists():
            params_path = Path(manifest.get("source", "")) / "params.json"
        if params_path.exists():
            self.cfg = ModelConfig.from_params(json.loads(params_path.read_text()))
        else:
            raise FileNotFoundError("params.json not found next to converted weights")
        self.cfg.max_position_embeddings = int(self.cfg.max_position_embeddings)
        self.gdp_heads_local = self.cfg.gdp_heads // self.tp_size
        self.dsa_heads_local = self.cfg.n_heads // self.tp_size
        self.expert_hidden_local = self.cfg.expert_hidden // self.tp_size
        self.dense_intermediate_local = self.cfg.dense_intermediate // self.tp_size
        t0 = time.time()
        self._load(verbose=verbose)
        if verbose:
            print(f"[model] loaded weights in {time.time()-t0:.1f}s", flush=True)

    # --------------------------- loading ---------------------------
    def _allreduce(self, x: mx.array) -> mx.array:
        if self.tp_size <= 1:
            return x
        return mx.distributed.all_sum(x, group=self.tp_group)

    def _materialize_weights(self):
        """Force lazy mx.load weight arrays to be evaluated before compiling.

        Compiling a T=1 subgraph while weight arrays still carry unevaluated
        Load primitives produced a persistent ~50ms/token slow path; normal
        multi-token prefill evaluates weights incidentally, but 1-token prefills
        (and direct T=1 Session forwards) need this guard.
        """
        if getattr(self, "_weights_materialized", False):
            return
        arrs = []
        def collect(o):
            if isinstance(o, mx.array):
                arrs.append(o)
            elif isinstance(o, dict):
                for v in o.values():
                    collect(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    collect(v)
        collect(self.layers)
        for a in (self.embed_w, self.final_norm_w, self.final_read_factor,
                  self.output_w, self.output_q, self.output_s):
            collect(a)
        if arrs:
            mx.eval(*arrs)
        self._weights_materialized = True

    def _shard_rows_q(self, q, s, rank, tp):
        n = q.shape[0] // tp
        return (mx.contiguous(q[rank * n:(rank + 1) * n]),
                mx.contiguous(s[rank * n:(rank + 1) * n]))

    def _shard_cols_q(self, q, s, rank, tp):
        nq = q.shape[-1] // tp
        ns = s.shape[-1] // tp
        return (mx.contiguous(q[..., rank * nq:(rank + 1) * nq]),
                mx.contiguous(s[..., rank * ns:(rank + 1) * ns]))

    @staticmethod
    def _bits(opt) -> int:
        if opt is False or opt is None or opt == 0:
            return 0
        if opt is True or opt == "mxfp8":
            return 8
        raise ValueError(f"unknown quantization option: {opt}")

    def _quant_mxfp8(self, w):
        q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
        mx.eval(q, s)
        return ("mxfp8", q, s)

    def _load(self, verbose=True):
        cfg = self.cfg
        tp, rank = self.tp_size, self.tp_rank
        e = mx.load(str(self.dir / "embed.safetensors"))
        self.embed_w = e["embed.weight"]
        self.final_norm_w = e["final_norm.weight"]
        read = mx.sigmoid(e["wide_residual_readout.read_logit"].astype(mx.float32))
        self.final_read_factor = read.astype(mx.bfloat16).astype(mx.float32)
        self.output_kind = "mxfp8"
        V = cfg.vocab_size
        if tp > 1 and V % tp != 0:
            raise ValueError(f"vocab size {V} is not divisible by tp_size {tp}")
        self.output_vocab_offset = rank * (V // tp) if tp > 1 else 0
        self.output_vocab_size = V // tp if tp > 1 else V
        vo, vn = self.output_vocab_offset, self.output_vocab_size
        self.output_w = None
        self.output_q = self.output_s = None
        if "output.weight_q" in e:
            self.output_kind = "mxfp8"
            self.output_q = mx.contiguous(e["output.weight_q"][vo:vo + vn])
            self.output_s = mx.contiguous(e["output.weight_s"][vo:vo + vn])
        else:
            w = e["output.weight"]
            if tp > 1:
                w = mx.contiguous(w[vo:vo + vn])
            if self.head_bits:
                kind, q, s = self._quant_mxfp8(w)
                self.output_kind = kind
                self.output_q, self.output_s = q, s
            else:
                self.output_kind = "bf16"
                self.output_w = w
        del e

        H_gdp = self.gdp_heads_local
        H_dsa = self.dsa_heads_local
        self.layers = []
        self.dsa_layer_indices = []
        self.gdp_layer_indices = []
        for i, spec in enumerate(cfg.layers):
            fn = self.dir / f"layer_{i:02d}.safetensors"
            d = mx.load(str(fn))
            L = {"spec": spec}
            L["input_norm"] = d["input_layernorm.weight"]
            ar, aw, aret = _wide_factors(d, "attention_wide_residual", cfg.wide_residual_max_forget)
            L["attn_read"], L["attn_write"], L["attn_ret"] = ar, aw, aret
            if spec.mixer == "gdp":
                self.gdp_layer_indices.append(i)
                if tp == 1:
                    wqkv_bf = _fuse_bf16(d, [
                        "self_attn.wq", "self_attn.wk", "self_attn.wv", "self_attn.wo_gate"])
                    wdb = _fuse_bf16(d, ["self_attn.w_decay", "self_attn.w_beta"])
                    conv_src = d["self_attn.conv1d_weight"].astype(mx.float32)
                    o_norm = d["self_attn.o_norm.weight"]
                    A_log = d["self_attn.A_log"].astype(mx.float32)
                    dt_bias = d["self_attn.dt_bias"].astype(mx.float32)
                    o_proj = _prep_linear(d, "self_attn.o_proj")
                    if self.gdp_bits and o_proj[0] == "bf16":
                        o_proj = self._quant_mxfp8(o_proj[1])
                else:
                    # head-wise row slicing for [head][...][dim] layouts
                    def sl(w, per_head):
                        return w[rank * H_gdp * per_head:(rank + 1) * H_gdp * per_head]
                    wq = sl(d["self_attn.wq.weight"], 128)
                    wk = sl(d["self_attn.wk.weight"], 384)
                    wv = sl(d["self_attn.wv.weight"], 192)
                    wg = sl(d["self_attn.wo_gate.weight"], 64)
                    wqkv_bf = mx.contiguous(mx.concatenate([wq, wk, wv, wg], axis=0))
                    wdec = sl(d["self_attn.w_decay.weight"], 1)
                    wbeta = sl(d["self_attn.w_beta.weight"], 3)
                    wdb = mx.contiguous(mx.concatenate([wdec, wbeta], axis=0))
                    cs = d["self_attn.conv1d_weight"]  # [C_total, 4]
                    q0, q1 = rank * H_gdp * 128, (rank + 1) * H_gdp * 128
                    k0, k1 = 3072 + rank * H_gdp * 384, 3072 + (rank + 1) * H_gdp * 384
                    v0, v1 = 12288 + rank * H_gdp * 192, 12288 + (rank + 1) * H_gdp * 192
                    conv_src = mx.concatenate([cs[q0:q1], cs[k0:k1], cs[v0:v1]], axis=0).astype(mx.float32)
                    o0, o1 = rank * H_gdp * 64, (rank + 1) * H_gdp * 64
                    o_norm = d["self_attn.o_norm.weight"][o0:o1]
                    a0, a1 = rank * H_gdp, (rank + 1) * H_gdp
                    A_log = d["self_attn.A_log"][a0:a1].astype(mx.float32)
                    dt_bias = d["self_attn.dt_bias"][a0:a1].astype(mx.float32)
                    o_kind, oa, os_ = _prep_linear(d, "self_attn.o_proj")
                    if o_kind == "mxfp8":
                        oq, oss = self._shard_cols_q(oa, os_, rank, tp)
                        o_proj = (o_kind, oq, oss)
                    else:
                        oc = mx.contiguous(oa[:, rank * (oa.shape[1] // tp):(rank + 1) * (oa.shape[1] // tp)])
                        o_proj = self._quant_mxfp8(oc) if self.gdp_bits else ("bf16", oc, None)
                if self.gdp_bits:
                    L["wqkv_gate"] = self._quant_mxfp8(wqkv_bf)
                else:
                    L["wqkv_gate"] = ("bf16", wqkv_bf, None)
                L["w_decay_beta"] = wdb
                L["o_proj"] = o_proj
                L["o_norm"] = o_norm
                L["conv_w"] = mx.transpose(conv_src)  # [4, C_local]
                L["A_log"] = A_log
                L["dt_bias"] = dt_bias
                L["neg_exp_a"] = -mx.exp(A_log)
                lb = (cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None
                      else -1e30)
                L["lower_bound"] = mx.array([lb], dtype=mx.float32)
            else:
                self.dsa_layer_indices.append(i)
                if tp == 1:
                    qkv_q, qkv_s = _fuse_mxfp8(d, ["self_attn.wq", "self_attn.wk", "self_attn.wv"])
                    L["qkv_q"], L["qkv_s"] = qkv_q, qkv_s
                    L["o_proj"] = _prep_linear(d, "self_attn.o_proj")
                else:
                    _, qq, qs = _pair("self_attn.wq", d)
                    _, kq, ks = _pair("self_attn.wk", d)
                    _, vq, vs = _pair("self_attn.wv", d)
                    qn = qq.shape[0] // tp
                    qq_r = qq[rank * qn:(rank + 1) * qn]
                    qs_r = qs[rank * qn:(rank + 1) * qn]
                    L["qkv_q"] = mx.contiguous(mx.concatenate([qq_r, kq, vq], axis=0))
                    L["qkv_s"] = mx.contiguous(mx.concatenate([qs_r, ks, vs], axis=0))
                    ok, oa, os_ = _prep_linear(d, "self_attn.o_proj")
                    if ok == "mxfp8":
                        oq, oss = self._shard_cols_q(oa, os_, rank, tp)
                        L["o_proj"] = (ok, oq, oss)
                    else:
                        oc = mx.contiguous(oa[:, rank * (oa.shape[1] // tp):(rank + 1) * (oa.shape[1] // tp)])
                        L["o_proj"] = ("bf16", oc, None)
                L["idx_wq_b"] = _prep_linear(d, "self_attn.indexer.wq_b")
                L["idx_wk"] = d["self_attn.indexer.wk.weight"]
                L["idx_weights"] = d["self_attn.indexer.weights_proj.weight"]
                L["idx_qnorm_w"] = d["self_attn.indexer.q_input_norm.weight"]
                L["idx_qnorm_b"] = d["self_attn.indexer.q_input_norm.bias"]
                L["idx_knorm_w"] = d["self_attn.indexer.k_norm.weight"]
                L["idx_knorm_b"] = d["self_attn.indexer.k_norm.bias"]
            if spec.ffn != "none":
                L["post_norm"] = d["post_attention_layernorm.weight"]
                fr, fw, fret = _wide_factors(d, "ffn_wide_residual", cfg.wide_residual_max_forget)
                L["ffn_read"], L["ffn_write"], L["ffn_ret"] = fr, fw, fret
                if spec.ffn == "dense":
                    if tp == 1:
                        L["w1"] = _prep_linear(d, "mlp.w1")
                        L["w2"] = _prep_linear(d, "mlp.w2")
                    else:
                        k1, a1, s1 = _prep_linear(d, "mlp.w1")
                        k2, a2, s2 = _prep_linear(d, "mlp.w2")
                        if k1 == "mxfp8":
                            a1, s1 = self._shard_rows_q(a1, s1, rank, tp)
                        else:
                            n1 = a1.shape[0] // tp
                            a1 = mx.contiguous(a1[rank * n1:(rank + 1) * n1])
                        if k2 == "mxfp8":
                            a2, s2 = self._shard_cols_q(a2, s2, rank, tp)
                        else:
                            n2 = a2.shape[1] // tp
                            a2 = mx.contiguous(a2[:, rank * n2:(rank + 1) * n2])
                        L["w1"] = (k1, a1, s1 if k1 == "mxfp8" else None)
                        L["w2"] = (k2, a2, s2 if k2 == "mxfp8" else None)
                else:
                    sr, _, _ = _wide_factors(d, "mlp.shortcut_wide_residual", cfg.wide_residual_max_forget)
                    L["shortcut_read"] = sr
                    L["shortcut_norm"] = d["mlp.shortcut_norm.weight"]
                    L["gate_w_bf"] = d["mlp.gate.weight"]
                    L["router_bias"] = d["mlp.router_biases"].astype(mx.float32)
                    L["down_w"] = d["mlp.routed_expert_down_proj.weight"]
                    L["up_w"] = d["mlp.routed_expert_up_proj.weight"]
                    L["routed_norm"] = d["mlp.routed_expert_norm.weight"]
                    if tp == 1:
                        L["shared_w1"] = _prep_linear(d, "mlp.shared_experts.w1")
                        L["shared_w2"] = _prep_linear(d, "mlp.shared_experts.w2")
                        L["exp_w1_q"] = d["mlp.experts.w1_q"]
                        L["exp_w1_s"] = d["mlp.experts.w1_s"]
                        L["exp_w2_q"] = d["mlp.experts.w2_q"]
                        L["exp_w2_s"] = d["mlp.experts.w2_s"]
                    else:
                        k1, a1, s1 = _prep_linear(d, "mlp.shared_experts.w1")
                        k2, a2, s2 = _prep_linear(d, "mlp.shared_experts.w2")
                        a1, s1 = self._shard_rows_q(a1, s1, rank, tp)
                        a2, s2 = self._shard_cols_q(a2, s2, rank, tp)
                        L["shared_w1"] = (k1, a1, s1)
                        L["shared_w2"] = (k2, a2, s2)
                        w1q = d["mlp.experts.w1_q"]
                        w1s = d["mlp.experts.w1_s"]
                        w2q = d["mlp.experts.w2_q"]
                        w2s = d["mlp.experts.w2_s"]
                        n1 = w1q.shape[1] // tp
                        n2 = w2q.shape[2] // tp
                        ns2 = w2s.shape[2] // tp
                        L["exp_w1_q"] = mx.contiguous(w1q[:, rank * n1:(rank + 1) * n1, :])
                        L["exp_w1_s"] = mx.contiguous(w1s[:, rank * n1:(rank + 1) * n1, :])
                        L["exp_w2_q"] = mx.contiguous(w2q[:, :, rank * n2:(rank + 1) * n2])
                        L["exp_w2_s"] = mx.contiguous(w2s[:, :, rank * ns2:(rank + 1) * ns2])
            self.layers.append(L)
            del d
            if verbose:
                print(f"[model] loaded layer {i:02d} ({spec.mixer}/{spec.ffn})", flush=True)
        self.vision_loaded = False
        self._vision = None

    def load_vision(self):
        if self.vision_loaded:
            return self._vision
        vd = mx.load(str(self.dir / "vision.safetensors"))
        self._vision = vd
        self.vision_loaded = True
        return vd

    # --------------------------- wide residual ---------------------------
    def _wide_read(self, streams: mx.array, factor: mx.array, norm_w: mx.array, eps: float) -> mx.array:
        return K.wide_read(streams, factor, norm_w, eps)


    # --------------------------- GDP ---------------------------
    def _gdp_forward_impl(self, L, x: mx.array, cache: dict, pos: int) -> mx.array:
        cfg = self.cfg
        T = x.shape[0]
        H = getattr(self, "gdp_heads_local", cfg.gdp_heads)
        batched = cache.get("batched", False)
        wq_kind, wq_a, wq_s = L["wqkv_gate"]
        if (T == 1 and wq_kind == "mxfp8"
                and int(x.shape[1]) % 256 == 0):
            qkv_gate = K.mxfp8_gemv_decode(x, wq_a, wq_s)
        else:
            qkv_gate = qmm(x, wq_kind, wq_a, wq_s)
        if batched:
            state_out, conv_out, core = K.gdp_decode_batched_fused_db(
                qkv_gate, x, L["w_decay_beta"], cache["conv_state"], L["conv_w"],
                L["neg_exp_a"], L["dt_bias"], L["lower_bound"],
                L["o_norm"], cfg.norm_eps, cache["state"], num_heads=H)
            cache["state"] = state_out
            cache["conv_state"] = conv_out
        elif T == 1:
            state_out, conv_out, core = K.gdp_decode_fused_db(
                qkv_gate, x, L["w_decay_beta"], cache["conv_state"], L["conv_w"],
                L["neg_exp_a"], L["dt_bias"], L["lower_bound"],
                L["o_norm"], cfg.norm_eps, cache["state"], num_heads=H)
            cache["state"] = state_out
            cache["conv_state"] = conv_out
        else:
            db = bf16_mm(x, L["w_decay_beta"])
            if cache.get("capture_states", False):
                state_hist, conv_hist, core = K.gdp_prefill_hist(
                    qkv_gate, db, cache["conv_state"], L["conv_w"],
                    L["neg_exp_a"], L["dt_bias"], L["lower_bound"],
                    L["o_norm"], cfg.norm_eps, cache["state"], num_heads=H)
                cache["state_hist"] = state_hist
                cache["conv_hist"] = conv_hist
                cache["state"] = state_hist[-1]
                cache["conv_state"] = conv_hist[-1]
            else:
                state_out, conv_out, core = K.gdp_prefill(
                    qkv_gate, db, cache["conv_state"], L["conv_w"],
                    L["neg_exp_a"], L["dt_bias"], L["lower_bound"],
                    L["o_norm"], cfg.norm_eps, cache["state"], num_heads=H)
                cache["state"] = state_out
                cache["conv_state"] = conv_out
        o_kind, oa, os_ = L["o_proj"]
        return qmm(core, o_kind, oa, os_)

    def _gdp_forward(self, L, x: mx.array, cache: dict, pos: int) -> mx.array:
        if (not cache.get("batched", False) and x.shape[0] == 1):
            key = id(L)
            fn = self._compiled_gdp.get(key)
            if fn is None:
                self._materialize_weights()
                impl = self._gdp_forward_impl
                def _fn(x, state, conv, L=L, impl=impl):
                    c = {"state": state, "conv_state": conv}
                    upd = impl(L, x, c, 0)
                    return c["state"], c["conv_state"], upd
                fn = mx.compile(_fn)
                self._compiled_gdp[key] = fn
            st, cv, upd = fn(x, cache["state"], cache["conv_state"])
            cache["state"] = st
            cache["conv_state"] = cv
            return upd
        return self._gdp_forward_impl(L, x, cache, pos)

    # --------------------------- paged DSA helpers ---------------------------
    @staticmethod
    def _is_paged(cache: dict) -> bool:
        return cache.get("paged") is not None

    def _paged_write(self, cache: dict, pos: int, k: mx.array, v: mx.array,
                     k_idx: mx.array | None):
        table = cache["paged"]
        return write_pool_range(table.pool, cache["slot"], table, pos, k, v, k_idx)

    def _paged_range(self, cache: dict, key: str, start: int, end: int) -> mx.array:
        table = cache["paged"]
        return read_pool_range(table.pool, cache["slot"], table, key, start, end)

    def _prefill_indexer_topk(self, qi_s: mx.array, w_s: mx.array,
                              ki: mx.array, Ltot: int, end_pos: int,
                              kk: int) -> mx.array:
        """Exact prefill indexer scores + top-k, split across TP ranks.

        Indexer projections/keys are replicated across TP ranks, so each rank
        scores half of the query rows and swaps top-k indices. Both ranks get
        identical, per-row sorted [Ts, kk] indices. For odd Ts the second rank
        pads one dummy row which is discarded after gathering.
        """
        Ts = int(qi_s.shape[0])
        nh = self.cfg.index_n_heads
        D = self.cfg.index_head_dim
        if self.tp_size <= 1:
            dots = mx.matmul(qi_s.reshape(Ts * nh, D), ki.T)
            _keys, idx = K.dsa_prefill_keys_topk(
                dots, mx.contiguous(w_s.reshape(Ts * nh)), Ltot, end_pos, kk)
            return idx.astype(mx.int32)
        h = (Ts + 1) // 2
        if self.tp_rank == 0:
            start, count = 0, h
        else:
            start, count = h, Ts - h
        qi_l = qi_s[start:start + count]
        w_l = w_s[start:start + count]
        if count < h:
            pad = h - count
            qi_l = mx.concatenate(
                [qi_l, mx.zeros((pad, nh, D), dtype=qi_s.dtype)], axis=0)
            w_l = mx.concatenate(
                [w_l, mx.zeros((pad, nh), dtype=w_s.dtype)], axis=0)
        dots = mx.matmul(mx.contiguous(qi_l.reshape(h * nh, D)), ki.T)
        _keys, local_idx = K.dsa_prefill_keys_topk(
            dots, mx.contiguous(w_l.reshape(h * nh)), Ltot, end_pos, kk)
        local_idx = local_idx.astype(mx.int32)
        g = mx.distributed.all_gather(
            local_idx.reshape(-1), group=self.tp_group)
        gathered = g.reshape(self.tp_size, h, kk).reshape(
            self.tp_size * h, kk)
        return gathered[:Ts].astype(mx.int32)

    def _paged_gather_kv(self, cache: dict, idx: mx.array):
        table = cache["paged"]
        pool = table.pool
        slot = cache["slot"]
        return K.pool_gather_kv(pool.k[slot], pool.v[slot],
                                table.mx_pages(), idx)

    # --------------------------- DSA sparse attention ---------------------------
    def _dsa_forward(self, L, x: mx.array, cache: dict, pos: int) -> mx.array:
        cfg = self.cfg
        T = x.shape[0]
        H = getattr(self, "dsa_heads_local", cfg.n_heads)
        D = cfg.head_dim  # 256
        qdim = H * D
        kvdim = cfg.n_kv_heads * D
        if T == 1:
            qkv = K.mxfp8_gemv_decode(x, L["qkv_q"], L["qkv_s"])
        else:
            qkv = mxfp8_mm(x, L["qkv_q"], L["qkv_s"])  # [T, qdim+2*kvdim]
        q = qkv[:, :qdim].reshape(T, H, D)
        k = qkv[:, qdim:qdim + kvdim].reshape(T, kvdim)
        v = qkv[:, qdim + kvdim:].reshape(T, kvdim)

        use_indexer = cache.get("use_indexer", True)
        paged = self._is_paged(cache)
        Ltot = pos + T
        k_idx = None
        dense_path = Ltot <= cfg.index_topk
        if use_indexer:
            # indexer K is always cached for future sparse contexts, but the
            # query/weight projections are unused while attention is dense.
            k_raw = bf16_mm(x, L["idx_wk"])
            k_idx = layer_norm(k_raw, L["idx_knorm_w"], L["idx_knorm_b"], cfg.indexer_norm_eps)
            if not dense_path:
                qin = layer_norm(x, L["idx_qnorm_w"], L["idx_qnorm_b"], cfg.indexer_norm_eps)
                wq_kind, wqa, wqs = L["idx_wq_b"]
                q_idx_raw = qmm(qin, wq_kind, wqa, wqs)
                q_idx = q_idx_raw.reshape(T, cfg.index_n_heads, cfg.index_head_dim)
                weights = bf16_mm(x, L["idx_weights"]).astype(mx.float32)
                weights = weights * (1.0 / math.sqrt(cfg.index_head_dim * cfg.index_n_heads))
            else:
                q_idx = weights = None
        else:
            q_idx = weights = None
        if paged:
            write_tok = self._paged_write(cache, pos, k, v, k_idx)
            if write_tok is not None:
                dep = write_tok[0].astype(q.dtype) * 0.0
                q = q + dep
                if q_idx is not None:
                    q_idx = q_idx + dep
        else:
            cache["k"][pos:pos + T] = k
            cache["v"][pos:pos + T] = v
            if use_indexer:
                cache["idx_k"][pos:pos + T] = k_idx

        if dense_path:
            # dense attention over the whole cache prefix (T=1 has no mask needed)
            q_sdpa = q.transpose(1, 0, 2)[None]  # [1,H,T,D]
            if paged:
                kc = self._paged_range(cache, "k", 0, Ltot).reshape(1, 1, Ltot, D)
                vc = self._paged_range(cache, "v", 0, Ltot).reshape(1, 1, Ltot, D)
            else:
                kc = cache["k"][:Ltot].reshape(1, 1, Ltot, D)
                vc = cache["v"][:Ltot].reshape(1, 1, Ltot, D)
            if T == 1:
                out = mx.fast.scaled_dot_product_attention(
                    q_sdpa, kc, vc, scale=1.0 / math.sqrt(D))
            elif pos == 0:
                out = mx.fast.scaled_dot_product_attention(
                    q_sdpa, kc, vc, scale=1.0 / math.sqrt(D), mask="causal")
            else:
                # Causal mask aligned to the query positions in a prefix cache.
                key_pos = mx.arange(Ltot, dtype=mx.int32)[None, :]
                q_pos = (pos + mx.arange(T, dtype=mx.int32))[:, None]
                causal = (key_pos <= q_pos)[None, None, :, :]
                out = mx.fast.scaled_dot_product_attention(
                    q_sdpa, kc, vc, scale=1.0 / math.sqrt(D), mask=causal)
            out = out[0].transpose(1, 0, 2).reshape(T, qdim)
        else:
            if not use_indexer:
                raise RuntimeError("indexer cache was not allocated for sequence longer than index_topk")
            if T > 1 and cache.get("approx_prefill", False):
                out = self._dsa_grouped_prefill(
                    L, q, q_idx, weights, cache, pos, T,
                    cache.get("approx_group_size", 256),
                    cache.get("approx_reps", 4))
                o_kind, oa, os_ = L["o_proj"]
                return qmm(out, o_kind, oa, os_)
            # score indexer keys; exact top-k per query (causal masked).
            # Process queries in small sub-chunks so long prefills keep large
            # weight-amortizing chunks while bounding score/gather memory.
            Ltot_i = Ltot
            if paged:
                kc_all = vc_all = None
                ki = self._paged_range(cache, "idx_k", 0, Ltot_i)
            else:
                kc_all = cache["k"][:Ltot_i]
                vc_all = cache["v"][:Ltot_i]
                ki = cache["idx_k"][:Ltot_i]
            nh = cfg.index_n_heads
            kk = min(cfg.index_topk, Ltot_i)
            out_parts = []
            sub = 128
            for s0 in range(0, T, sub):
                s1 = min(T, s0 + sub)
                Ts = s1 - s0
                q_s = q[s0:s1]
                qi_s = q_idx[s0:s1]
                w_s = weights[s0:s1]
                if T == 1:
                    if paged:
                        table = cache["paged"]
                        pool = table.pool
                        idx = K.dsa_indexer_topk_paged_t1(
                            qi_s[0], pool.idx[cache["slot"]], table.mx_pages(),
                            w_s[0], Ltot_i, kk, pool.page_shift)
                    else:
                        idx = K.dsa_indexer_topk_t1(
                            qi_s[0], cache["idx_k"], w_s[0], Ltot_i, kk)
                    idx = idx.reshape(1, kk).astype(mx.int32)
                elif (paged and Ts == T and 1 < Ts <= 4
                      and pos >= 2 * kk
                      and os.environ.get("CHONKMLX_DSA_MULTI", "1") != "0"):
                    table = cache["paged"]
                    pool = table.pool
                    keys_all = K.dsa_indexer_keys_paged_multi(
                        qi_s, pool.idx[cache["slot"]], table.mx_pages(),
                        w_s, Ltot_i, page_shift=pool.page_shift)
                    idx = mx.stack([
                        K.dsa_topk_coop_t1(
                            keys_all, kk, key_stride=Ts, key_offset=t,
                            n_keys=Ltot_i)
                        for t in range(Ts)
                    ], axis=0).astype(mx.int32)
                else:
                    idx = self._prefill_indexer_topk(
                        qi_s, w_s, ki, Ltot_i, pos + s0, kk)
                if paged:
                    ksel, vsel = self._paged_gather_kv(cache, idx)
                else:
                    ksel = mx.take(kc_all, idx, axis=0)  # [Ts,kk,D]
                    vsel = mx.take(vc_all, idx, axis=0)
                if Ts == 1:
                    qb = q_s.reshape(1, H, 1, D)
                    kb = ksel.reshape(1, 1, kk, D)
                    vb = vsel.reshape(1, 1, kk, D)
                    ob = mx.fast.scaled_dot_product_attention(
                        qb, kb, vb, scale=1.0 / math.sqrt(D))
                    out_parts.append(ob.reshape(1, H * D))
                else:
                    qb = q_s[:, None, :, :].reshape(Ts, H, 1, D)
                    kb = ksel.reshape(Ts, 1, kk, D)
                    vb = vsel.reshape(Ts, 1, kk, D)
                    ob = mx.fast.scaled_dot_product_attention(
                        qb, kb, vb, scale=1.0 / math.sqrt(D))
                    out_parts.append(ob.reshape(Ts, H * D))
            out = out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=0)
        o_kind, oa, os_ = L["o_proj"]
        return qmm(out, o_kind, oa, os_)

    # --------------------------- Batched decode DSA ---------------------------
    def _dsa_forward_batched(self, L, x: mx.array, bdsa: dict,
                             positions: list[int]) -> mx.array:
        """Batched T=1 decode for B independent DSA sequences sharing weights."""
        cfg = self.cfg
        B = int(x.shape[0])
        H = getattr(self, "dsa_heads_local", cfg.n_heads)
        D = cfg.head_dim
        qdim = H * D
        kvdim = cfg.n_kv_heads * D
        qkv = mxfp8_mm(x, L["qkv_q"], L["qkv_s"])
        q = qkv[:, :qdim].reshape(B, H, D)
        k = qkv[:, qdim:qdim + kvdim].reshape(B, kvdim)
        v = qkv[:, qdim + kvdim:].reshape(B, kvdim)

        caches = bdsa["caches"]
        use_indexer_any = any(c.get("use_indexer", True) for c in caches)
        if use_indexer_any:
            qin = layer_norm(x, L["idx_qnorm_w"], L["idx_qnorm_b"], cfg.indexer_norm_eps)
            wq_kind, wqa, wqs = L["idx_wq_b"]
            q_idx_raw = qmm(qin, wq_kind, wqa, wqs)
            q_idx = q_idx_raw.reshape(B, cfg.index_n_heads, cfg.index_head_dim)
            k_raw = bf16_mm(x, L["idx_wk"])
            weights = bf16_mm(x, L["idx_weights"]).astype(mx.float32)
            weights = weights * (1.0 / math.sqrt(cfg.index_head_dim * cfg.index_n_heads))
            k_idx = layer_norm(k_raw, L["idx_knorm_w"], L["idx_knorm_b"], cfg.indexer_norm_eps)
        else:
            q_idx = weights = k_idx = None

        paged_batch = (
            B > 1 and all(self._is_paged(c) for c in caches) and
            all(c.get("use_indexer", True) for c in caches))
        if paged_batch:
            row_list = []
            pool0 = caches[0]["paged"].pool
            slot0 = caches[0]["slot"]
            for bi in range(B):
                table = caches[bi]["paged"]
                pos = int(positions[bi])
                table.prepare_write(pos, 1)
                ps = table.pool.page_size
                lp = pos // ps
                row_list.append(table.page_ids[lp] * ps + (pos % ps))
            wtok = write_pool_rows(pool0, slot0, row_list, k, v, k_idx)
            dep = wtok[0].astype(q.dtype) * 0.0
            q = q + dep
            if q_idx is not None:
                q_idx = q_idx + dep

        out_list = []
        for bi in range(B):
            cache = caches[bi]
            pos = int(positions[bi])
            Ltot = pos + 1
            paged = self._is_paged(cache)
            use_indexer = cache.get("use_indexer", True)
            if paged:
                if not paged_batch:
                    wtok = self._paged_write(
                        cache, pos, k[bi:bi + 1], v[bi:bi + 1],
                        k_idx[bi:bi + 1] if use_indexer else None)
                    if wtok is not None:
                        dep = wtok[0].astype(q.dtype) * 0.0
                        q = q + dep
                        if q_idx is not None:
                            q_idx = q_idx + dep
            else:
                # per-sequence KV / indexer cache write
                cache["k"][pos:pos + 1] = k[bi:bi + 1]
                cache["v"][pos:pos + 1] = v[bi:bi + 1]
                if use_indexer:
                    cache["idx_k"][pos:pos + 1] = k_idx[bi:bi + 1]
            if Ltot <= cfg.index_topk:
                qb = q[bi:bi + 1].transpose(1, 0, 2)[None]  # [1,H,1,D]
                if paged:
                    kc = self._paged_range(cache, "k", 0, Ltot).reshape(1, 1, Ltot, D)
                    vc = self._paged_range(cache, "v", 0, Ltot).reshape(1, 1, Ltot, D)
                else:
                    kc = cache["k"][:Ltot].reshape(1, 1, Ltot, D)
                    vc = cache["v"][:Ltot].reshape(1, 1, Ltot, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qb, kc, vc, scale=1.0 / math.sqrt(D))
                out_b = ob.reshape(1, qdim)
            else:
                if not use_indexer:
                    raise RuntimeError("indexer cache not allocated for long sequence")
                kk = min(cfg.index_topk, Ltot)
                # Use the fused Metal indexer + cooperative radix top-k for
                # each query; mx.argpartition on a 100k+ vector is much slower.
                if paged:
                    table = cache["paged"]
                    pool = table.pool
                    idx = K.dsa_indexer_topk_paged_t1(
                        q_idx[bi], pool.idx[cache["slot"]], table.mx_pages(),
                        weights[bi], Ltot, kk, pool.page_shift)
                    idx = idx.reshape(1, kk).astype(mx.int32)
                    ksel, vsel = self._paged_gather_kv(cache, idx)
                else:
                    kc_all = cache["k"][:Ltot]
                    vc_all = cache["v"][:Ltot]
                    idx = K.dsa_indexer_topk_t1(
                        q_idx[bi], cache["idx_k"], weights[bi], Ltot, kk)
                    idx = idx.reshape(1, kk).astype(mx.int32)
                    ksel = mx.take(kc_all, idx, axis=0)  # [1,kk,D]
                    vsel = mx.take(vc_all, idx, axis=0)
                qb = q[bi:bi + 1].transpose(1, 0, 2)[None]  # [1,H,1,D]
                kb = ksel.reshape(1, 1, kk, D)
                vb = vsel.reshape(1, 1, kk, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qb, kb, vb, scale=1.0 / math.sqrt(D))
                out_b = ob.reshape(1, qdim)
            out_list.append(out_b)
        out = mx.concatenate(out_list, axis=0) if B > 1 else out_list[0]
        o_kind, oa, os_ = L["o_proj"]
        return qmm(out, o_kind, oa, os_)

    # --------------------------- Batched prompt prefill ---------------------------
    def _gdp_forward_batch_prefill(self, layer_idx: int, L, x: mx.array,
                                   spans: list[tuple[int, int]],
                                   sessions: list["Session"]) -> mx.array:
        """Batched GDP projections + one GDP prefill kernel per session span."""
        cfg = self.cfg
        H = getattr(self, "gdp_heads_local", cfg.gdp_heads)
        wq_kind, wq_a, wq_s = L["wqkv_gate"]
        qkv_gate = qmm(x, wq_kind, wq_a, wq_s)
        db = bf16_mm(x, L["w_decay_beta"])
        cores = []
        for (start, end), sess in zip(spans, sessions):
            cache = sess.gdp[layer_idx]
            state_out, conv_out, core = K.gdp_prefill(
                qkv_gate[start:end], db[start:end], cache["conv_state"], L["conv_w"],
                L["neg_exp_a"], L["dt_bias"], L["lower_bound"],
                L["o_norm"], cfg.norm_eps, cache["state"], num_heads=H)
            cache["state"] = state_out
            cache["conv_state"] = conv_out
            cores.append(core)
        core_all = cores[0] if len(cores) == 1 else mx.concatenate(cores, axis=0)
        o_kind, oa, os_ = L["o_proj"]
        return qmm(core_all, o_kind, oa, os_)

    def _dsa_attention_exact(self, q_s: mx.array, q_idx_s: mx.array, weights_s: mx.array,
                             cache: dict, pos: int, T: int) -> mx.array:
        """Exact sparse/dense DSA attention for one span (no approximation)."""
        cfg = self.cfg
        H = getattr(self, "dsa_heads_local", cfg.n_heads)
        D = cfg.head_dim
        qdim = H * D
        Ltot = pos + T
        paged = self._is_paged(cache)
        if Ltot <= cfg.index_topk:
            q_sdpa = q_s.transpose(1, 0, 2)[None]
            if paged:
                kc = self._paged_range(cache, "k", 0, Ltot).reshape(1, 1, Ltot, D)
                vc = self._paged_range(cache, "v", 0, Ltot).reshape(1, 1, Ltot, D)
            else:
                kc = cache["k"][:Ltot].reshape(1, 1, Ltot, D)
                vc = cache["v"][:Ltot].reshape(1, 1, Ltot, D)
            out = mx.fast.scaled_dot_product_attention(
                q_sdpa, kc, vc, scale=1.0 / math.sqrt(D), mask="causal")
            return out[0].transpose(1, 0, 2).reshape(T, qdim)
        if paged:
            kc_all = vc_all = None
            ki = self._paged_range(cache, "idx_k", 0, Ltot)
        else:
            kc_all = cache["k"][:Ltot]
            vc_all = cache["v"][:Ltot]
            ki = cache["idx_k"][:Ltot]
        nh = cfg.index_n_heads
        kk = min(cfg.index_topk, Ltot)
        out_parts = []
        sub = 128
        for s0 in range(0, T, sub):
            s1 = min(T, s0 + sub)
            Ts = s1 - s0
            q_part = q_s[s0:s1]
            qi_s = q_idx_s[s0:s1]
            w_s = weights_s[s0:s1]
            idx = self._prefill_indexer_topk(
                qi_s, w_s, ki, Ltot, pos + s0, kk)
            if paged:
                ksel, vsel = self._paged_gather_kv(cache, idx)
            else:
                ksel = mx.take(kc_all, idx, axis=0)
                vsel = mx.take(vc_all, idx, axis=0)
            if Ts == 1:
                qb = q_part.reshape(1, H, 1, D)
                kb = ksel.reshape(1, 1, kk, D)
                vb = vsel.reshape(1, 1, kk, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qb, kb, vb, scale=1.0 / math.sqrt(D))
                out_parts.append(ob.reshape(1, qdim))
            else:
                qb = q_part[:, None, :, :].reshape(Ts, H, 1, D)
                kb = ksel.reshape(Ts, 1, kk, D)
                vb = vsel.reshape(Ts, 1, kk, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qb, kb, vb, scale=1.0 / math.sqrt(D))
                out_parts.append(ob.reshape(Ts, qdim))
        return out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=0)

    def _dsa_forward_batch_prefill(self, layer_idx: int, L, x: mx.array,
                                   spans: list[tuple[int, int]],
                                   sessions: list["Session"],
                                   positions: list[int]) -> mx.array:
        """Batched DSA projections + per-session exact attention/cache writes."""
        cfg = self.cfg
        H = getattr(self, "dsa_heads_local", cfg.n_heads)
        D = cfg.head_dim
        qdim = H * D
        kvdim = cfg.n_kv_heads * D
        qkv = mxfp8_mm(x, L["qkv_q"], L["qkv_s"])
        q_all = qkv[:, :qdim]
        k_all = qkv[:, qdim:qdim + kvdim]
        v_all = qkv[:, qdim + kvdim:]
        # batched indexer projections for all rows (needed by sparse sessions)
        qin = layer_norm(x, L["idx_qnorm_w"], L["idx_qnorm_b"], cfg.indexer_norm_eps)
        wq_kind, wqa, wqs = L["idx_wq_b"]
        q_idx_raw = qmm(qin, wq_kind, wqa, wqs)
        q_idx_all = q_idx_raw.reshape(-1, cfg.index_n_heads, cfg.index_head_dim)
        k_raw = bf16_mm(x, L["idx_wk"])
        weights_all = bf16_mm(x, L["idx_weights"]).astype(mx.float32)
        weights_all = weights_all * (1.0 / math.sqrt(cfg.index_head_dim * cfg.index_n_heads))
        k_idx_all = layer_norm(k_raw, L["idx_knorm_w"], L["idx_knorm_b"], cfg.indexer_norm_eps)
        outs = []
        for (start, end), sess, pos in zip(spans, sessions, positions):
            Ts = end - start
            cache = sess.dsa[layer_idx]
            q_s = q_all[start:end].reshape(Ts, H, D)
            k_s = k_all[start:end].reshape(Ts, kvdim)
            v_s = v_all[start:end].reshape(Ts, kvdim)
            use_indexer = cache.get("use_indexer", True)
            if self._is_paged(cache):
                wtok = self._paged_write(
                    cache, pos, k_s, v_s,
                    k_idx_all[start:end] if use_indexer else None)
                if wtok is not None:
                    dep = wtok[0].astype(q_s.dtype) * 0.0
                    q_s = q_s + dep
                    qi_s = q_idx_all[start:end] + dep
                else:
                    qi_s = q_idx_all[start:end]
            else:
                cache["k"][pos:pos + Ts] = k_s
                cache["v"][pos:pos + Ts] = v_s
                if use_indexer:
                    cache["idx_k"][pos:pos + Ts] = k_idx_all[start:end]
                qi_s = q_idx_all[start:end]
            out_s = self._dsa_attention_exact(
                q_s, qi_s, weights_all[start:end],
                cache, pos, Ts)
            outs.append(out_s)
        out_all = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        o_kind, oa, os_ = L["o_proj"]
        return qmm(out_all, o_kind, oa, os_)

    def forward_chunk_batched_prefill(self, sessions: list["Session"], embeds: mx.array,
                                      spans: list[tuple[int, int]]):
        """Prefill several independent prompts in one forward (weights read once).

        embeds is the concatenation of per-session prompt embeddings; spans are
        [(start,end)] row ranges. Only exact (non-approx) prompts are supported;
        callers should fall back to per-prompt prefill for approximate long prompts.
        """
        cfg = self.cfg
        T = int(embeds.shape[0])
        positions = [int(s.pos) for s in sessions]
        streams = mx.repeat(embeds[:, :, None], cfg.n_streams, axis=2)
        if cfg.residual_in_fp32:
            streams = streams.astype(mx.float32)
        layers = self.layers
        L = layers[0]
        spec = L["spec"]
        x_norm = self._wide_read(streams, L["attn_read"], L["input_norm"], cfg.norm_eps)
        shortcut_normed = (
            self._wide_read(streams, L["shortcut_read"], L["shortcut_norm"], cfg.norm_eps)
            if spec.ffn == "moe" else None)
        hidden = None
        for i, L in enumerate(layers):
            spec = L["spec"]
            if spec.mixer == "gdp":
                upd = self._gdp_forward_batch_prefill(i, L, x_norm, spans, sessions)
            else:
                upd = self._dsa_forward_batch_prefill(i, L, x_norm, spans, sessions, positions)
            if self.tp_size > 1:
                upd = self._allreduce(upd)
            next_L = layers[i + 1] if i + 1 < len(layers) else None
            if spec.ffn != "none":
                streams, ffn_in = K.wide_write_read1(
                    streams, upd, L["attn_write"], L["attn_ret"],
                    L["ffn_read"], L["post_norm"], cfg.norm_eps)
                if spec.ffn == "dense":
                    upd2 = self._dense_ffn(L, ffn_in)
                    if self.tp_size > 1:
                        upd2 = self._allreduce(upd2)
                else:
                    upd2 = self._moe(L, ffn_in, shortcut_normed)
                if next_L is not None:
                    ns = next_L["spec"]
                    if ns.ffn == "moe":
                        streams, x_norm, shortcut_normed = K.wide_write_read2(
                            streams, upd2, L["ffn_write"], L["ffn_ret"],
                            next_L["attn_read"], next_L["input_norm"],
                            next_L["shortcut_read"], next_L["shortcut_norm"],
                            cfg.norm_eps)
                    else:
                        streams, x_norm = K.wide_write_read1(
                            streams, upd2, L["ffn_write"], L["ffn_ret"],
                            next_L["attn_read"], next_L["input_norm"], cfg.norm_eps)
                        shortcut_normed = None
                else:
                    streams, hidden = K.wide_write_read1(
                        streams, upd2, L["ffn_write"], L["ffn_ret"],
                        self.final_read_factor, self.final_norm_w, cfg.norm_eps)
            else:
                if next_L is not None:
                    ns = next_L["spec"]
                    if ns.ffn == "moe":
                        streams, x_norm, shortcut_normed = K.wide_write_read2(
                            streams, upd, L["attn_write"], L["attn_ret"],
                            next_L["attn_read"], next_L["input_norm"],
                            next_L["shortcut_read"], next_L["shortcut_norm"],
                            cfg.norm_eps)
                    else:
                        streams, x_norm = K.wide_write_read1(
                            streams, upd, L["attn_write"], L["attn_ret"],
                            next_L["attn_read"], next_L["input_norm"], cfg.norm_eps)
                        shortcut_normed = None
                else:
                    streams, hidden = K.wide_write_read1(
                        streams, upd, L["attn_write"], L["attn_ret"],
                        self.final_read_factor, self.final_norm_w, cfg.norm_eps)
        for sess, (start, end) in zip(sessions, spans):
            sess.pos += end - start
        return hidden

    # --------------------------- Approx long-context prefill (DSA) ---------------------------
    def _dsa_grouped_prefill(self, L, q: mx.array, q_idx: mx.array, weights: mx.array,
                             cache: dict, pos: int, T: int, G: int, R: int) -> mx.array:
        """Shared-key grouped sparse prefill for very long prefixes.

        For each group of G queries, all prefix keys before the group are scored
        by R representative queries from the group; the union/max top-K prefix
        keys are shared by the group. All local keys of the group are included
        with a causal mask. This reduces the O(T^2) per-query indexer cost to
        O(T^2 / G * R) while keeping the same 2048-key sparse attention budget
        plus the local group window.
        """
        cfg = self.cfg
        H = getattr(self, "dsa_heads_local", cfg.n_heads)
        D = cfg.head_dim
        kk = cfg.index_topk
        nh = cfg.index_n_heads
        hd = cfg.index_head_dim
        paged = self._is_paged(cache)
        table = cache.get("paged")
        pool = table.pool if paged else None
        kcache = cache.get("k")
        vcache = cache.get("v")
        idx_cache = cache.get("idx_k")
        outs = []
        G = max(1, int(G))
        R = max(1, int(R))
        for g0 in range(0, T, G):
            g1 = min(T, g0 + G)
            gl = g1 - g0
            s = pos + g0
            P = s
            nfar = 0
            kfar = vfar = None
            if P > 0:
                if P <= kk:
                    if paged:
                        kfar = self._paged_range(cache, "k", 0, P)
                        vfar = self._paged_range(cache, "v", 0, P)
                    else:
                        kfar = kcache[:P]
                        vfar = vcache[:P]
                    nfar = P
                else:
                    if R <= 1 or gl <= 1:
                        offs = [gl - 1]
                    else:
                        nr = min(R, gl)
                        offs = sorted(set(int(round(i * (gl - 1) / (nr - 1))) for i in range(nr)))
                    nr = len(offs)
                    off_arr = mx.array([g0 + o for o in offs], dtype=mx.int32)
                    qr = mx.take(q_idx, off_arr, axis=0)  # [nr, nh, hd]
                    wr = mx.take(weights, off_arr, axis=0)
                    if paged:
                        keys = K.dsa_indexer_keys_paged(
                            qr, pool.idx[cache["slot"]], table.mx_pages(), wr,
                            P, page_shift=pool.page_shift)
                        far_idx = K.dsa_topk_coop_t1(keys, kk).astype(mx.int32)
                        kfar, vfar = self._paged_gather_kv(cache, far_idx)
                    else:
                        ki = idx_cache[:P]
                        dots = mx.matmul(qr.reshape(nr * nh, hd), ki.T)
                        dots = mx.maximum(dots.astype(mx.float32), 0.0).reshape(nr, nh, P)
                        sc = mx.sum(dots * wr[:, :, None], axis=1)  # [nr, P]
                        if nr > 1:
                            sc = mx.max(sc, axis=0)
                        else:
                            sc = sc[0]
                        far_idx = mx.argpartition(sc, P - kk)[-kk:]
                        far_idx = far_idx.astype(mx.int32)
                        kfar = mx.take(kcache, far_idx, axis=0)
                        vfar = mx.take(vcache, far_idx, axis=0)
                    nfar = kk
            if paged:
                kloc = self._paged_range(cache, "k", s, s + gl)
                vloc = self._paged_range(cache, "v", s, s + gl)
            else:
                kloc = kcache[s:s + gl]
                vloc = vcache[s:s + gl]
            if kfar is not None:
                kall = mx.concatenate([kfar, kloc], axis=0)  # [nfar+gl, D]
                vall = mx.concatenate([vfar, vloc], axis=0)
                far_mask = mx.ones((gl, nfar), dtype=mx.bool_)
                tri = (mx.arange(gl)[None, :] <= mx.arange(gl)[:, None])
                mask = mx.concatenate([far_mask, tri], axis=1)[None, None, :, :]
                qs = q[g0:g1].transpose(1, 0, 2)[None]  # [1,H,gl,D]
                kb = kall.reshape(1, 1, nfar + gl, D)
                vb = vall.reshape(1, 1, nfar + gl, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qs, kb, vb, scale=1.0 / math.sqrt(D), mask=mask)
            else:
                qs = q[g0:g1].transpose(1, 0, 2)[None]
                kb = kloc.reshape(1, 1, gl, D)
                vb = vloc.reshape(1, 1, gl, D)
                ob = mx.fast.scaled_dot_product_attention(
                    qs, kb, vb, scale=1.0 / math.sqrt(D), mask="causal")
            outg = ob[0].transpose(1, 0, 2).reshape(gl, H * D)
            outs.append(outg)
        if len(outs) == 1:
            return outs[0]
        return mx.concatenate(outs, axis=0)

    # --------------------------- MLP / MoE ---------------------------
    def _dense_ffn_impl(self, L, x: mx.array) -> mx.array:
        k1, a1, s1 = L["w1"]
        k2, a2, s2 = L["w2"]
        if (x.shape[0] == 1 and k1 == "mxfp8" and k2 == "mxfp8"
                and int(x.shape[1]) % 256 == 0):
            h = K.mxfp8_gemv_decode_act(x, a1, s1, self.cfg.clamp_scale)
            return K.mxfp8_gemv_decode(h, a2, s2)
        h = qmm(x, k1, a1, s1)
        h = clamped_relu2_dense(h, self.cfg.clamp_scale)
        return qmm(h, k2, a2, s2)

    def _dense_ffn(self, L, x: mx.array) -> mx.array:
        if x.shape[0] <= 8:
            key = (id(L), int(x.shape[0]))
            fn = self._compiled_dense.get(key)
            if fn is None:
                self._materialize_weights()
                impl = self._dense_ffn_impl
                fn = mx.compile(lambda x, L=L, impl=impl: impl(L, x))
                self._compiled_dense[key] = fn
            return fn(x)
        return self._dense_ffn_impl(L, x)

    def _moe_experts(self, L, x_latent: mx.array, ids: mx.array, wts: mx.array) -> mx.array:
        T, topk = ids.shape
        if (T == 1 and topk == 10 and x_latent.shape[-1] == self.cfg.expert_latent
                and x_latent.size == self.cfg.expert_latent):
            return K.moe_experts_decode(
                x_latent, ids, wts, L["exp_w1_q"], L["exp_w1_s"],
                L["exp_w2_q"], L["exp_w2_s"], self.cfg.clamp_scale)
        if (2 <= T <= 8 and topk == 10 and x_latent.shape[-1] == self.cfg.expert_latent
                and x_latent.size == T * self.cfg.expert_latent):
            return K.moe_experts_decode_batched(
                x_latent, ids, wts, L["exp_w1_q"], L["exp_w1_s"],
                L["exp_w2_q"], L["exp_w2_s"], self.cfg.clamp_scale)
        M = T * topk
        D = x_latent.shape[-1]
        x_rep = mx.broadcast_to(x_latent[:, None, :], (T, topk, D)).reshape(M, D)
        ids_flat = ids.reshape(M).astype(mx.int32)
        w_flat = wts.reshape(M).astype(mx.float32)
        do_sort = M >= 32
        if do_sort:
            order = mx.argsort(ids_flat)
            inv = mx.argsort(order)
            x_in = x_rep[order]
            ids_s = ids_flat[order]
        else:
            x_in = x_rep
            ids_s = ids_flat
        xq = x_in.reshape(M, 1, 1, D)
        y = mx.gather_qmm(
            xq, L["exp_w1_q"], L["exp_w1_s"], rhs_indices=ids_s[:, None],
            transpose=True, group_size=32, bits=4, mode="mxfp4",
            sorted_indices=do_sort)
        E_h = getattr(self, "expert_hidden_local", 4096)
        y = y.reshape(M, E_h)
        y = clamped_relu2_moe(y, self.cfg.clamp_scale)
        yq = y.reshape(M, 1, 1, E_h)
        y2 = mx.gather_qmm(
            yq, L["exp_w2_q"], L["exp_w2_s"], rhs_indices=ids_s[:, None],
            transpose=True, group_size=32, bits=4, mode="mxfp4",
            sorted_indices=do_sort)
        y2 = y2.reshape(M, self.cfg.expert_latent)
        if do_sort:
            y2 = y2[inv]
        y2 = y2.reshape(T, topk, self.cfg.expert_latent).astype(mx.float32)
        y2 = y2 * w_flat.reshape(T, topk, 1)
        return mx.sum(y2, axis=1).astype(mx.bfloat16)

    def _moe_routed_pre_impl(self, L, x_shortcut: mx.array) -> mx.array:
        cfg = self.cfg
        gw = L.get("gate_w")
        if gw is not None:
            logits = qmm(x_shortcut, gw[0], gw[1], gw[2]).astype(mx.float32)
        elif "gate_w_bf" in L:
            if x_shortcut.shape[0] == 1:
                logits = K.bf16_gemv_decode(x_shortcut, L["gate_w_bf"])
            else:
                logits = mx.matmul(x_shortcut, L["gate_w_bf"].T)  # BF16 logits [T,E]
        else:
            logits = mx.matmul(x_shortcut.astype(mx.float32), L["gate_w_f32"].T)
        ids, wts = K.router_topk(logits, L["router_bias"], cfg.routed_scale)
        dw = L["down_w"]
        if isinstance(dw, tuple):
            latent_in = qmm(x_shortcut, dw[0], dw[1], dw[2])
        else:
            latent_in = bf16_mm(x_shortcut, dw)  # [T,768]
        return self._moe_experts(L, latent_in, ids, wts)

    def _moe_shared_impl(self, L, x_ffn: mx.array) -> mx.array:
        cfg = self.cfg
        k1, a1, s1 = L["shared_w1"]
        k2, a2, s2 = L["shared_w2"]
        if (self.tp_size > 1 and x_ffn.shape[0] == 1
                and k1 == "mxfp8" and k2 == "mxfp8"
                and int(x_ffn.shape[1]) % 256 == 0):
            h = K.mxfp8_gemv_decode_act(x_ffn, a1, s1, cfg.clamp_scale)
            return qmm(h, k2, a2, s2)
        h = qmm(x_ffn, k1, a1, s1)
        h = clamped_relu2_dense(h, cfg.clamp_scale)
        return qmm(h, k2, a2, s2)

    def _moe_impl(self, L, x_ffn: mx.array, x_shortcut: mx.array,
                  return_parts: bool = False):
        cfg = self.cfg
        if (self.tp_size > 1 and x_ffn.shape[0] <= 8
                and x_shortcut.shape[0] == x_ffn.shape[0]):
            # Compile the pure pre/post branches separately for small-T decode
            # and speculative verification (T<=8); keeping distributed all_sum
            # outside the compiled graph avoids TP slowdowns and long prefill
            # compile/launch paths.
            key = (id(L), tuple(x_shortcut.shape))
            fn = self._compiled_moe_pre.get(key)
            if fn is None:
                self._materialize_weights()
                impl = self._moe_routed_pre_impl
                fn = mx.compile(lambda x, L=L, impl=impl: impl(L, x))
                self._compiled_moe_pre[key] = fn
            routed = self._allreduce(fn(x_shortcut))
            routed = rms_norm(routed, L["routed_norm"], cfg.norm_eps)
            uw = L["up_w"]
            if isinstance(uw, tuple):
                routed_up = qmm(routed, uw[0], uw[1], uw[2])
            elif routed.shape[0] == 1:
                routed_up = K.bf16_gemv_decode(routed, uw)
            else:
                routed_up = bf16_mm(routed, uw)
            key = (id(L), tuple(x_ffn.shape))
            sfn = self._compiled_moe_shared.get(key)
            if sfn is None:
                self._materialize_weights()
                simpl = self._moe_shared_impl
                sfn = mx.compile(lambda x, L=L, simpl=simpl: simpl(L, x))
                self._compiled_moe_shared[key] = sfn
            shared = self._allreduce(sfn(x_ffn))
        else:
            routed = self._moe_routed_pre_impl(L, x_shortcut)
            if self.tp_size > 1:
                routed = self._allreduce(routed)
            routed = rms_norm(routed, L["routed_norm"], cfg.norm_eps)
            uw = L["up_w"]
            if isinstance(uw, tuple):
                routed_up = qmm(routed, uw[0], uw[1], uw[2])
            else:
                routed_up = bf16_mm(routed, uw)
            shared = self._moe_shared_impl(L, x_ffn)
            if self.tp_size > 1:
                shared = self._allreduce(shared)
        if return_parts:
            return routed_up, shared
        return routed_up + shared

    def _moe(self, L, x_ffn: mx.array, x_shortcut: mx.array,
             return_parts: bool = False):
        # Keep TP MoE uncompiled: putting distributed all_sum in the compiled
        # graph causes large launch overhead on single-stream TP decode.
        if self.tp_size == 1 and x_ffn.shape[0] == 1:
            key = (id(L), return_parts)
            fn = self._compiled_moe.get(key)
            if fn is None:
                self._materialize_weights()
                impl = self._moe_impl
                fn = mx.compile(lambda a, b, L=L, impl=impl, rp=return_parts:
                                impl(L, a, b, rp))
                self._compiled_moe[key] = fn
            return fn(x_ffn, x_shortcut)
        return self._moe_impl(L, x_ffn, x_shortcut, return_parts)

    # --------------------------- trunk ---------------------------
    def forward_chunk(self, session: "Session", embeds: mx.array):
        cfg = self.cfg
        T = embeds.shape[0]
        batched = getattr(session, "batched", False)
        pos = 0 if batched else session.pos
        streams = mx.repeat(embeds[:, :, None], cfg.n_streams, axis=2)
        if cfg.residual_in_fp32:
            streams = streams.astype(mx.float32)
        layers = self.layers
        L = layers[0]
        spec = L["spec"]
        x_norm = self._wide_read(streams, L["attn_read"], L["input_norm"], cfg.norm_eps)
        shortcut_normed = (
            self._wide_read(streams, L["shortcut_read"], L["shortcut_norm"], cfg.norm_eps)
            if spec.ffn == "moe" else None)
        hidden = None
        for i, L in enumerate(layers):
            spec = L["spec"]
            if spec.mixer == "gdp":
                upd = self._gdp_forward(L, x_norm, session.gdp[i], pos)
            else:
                if batched:
                    upd = self._dsa_forward_batched(
                        L, x_norm, session.dsa[i], session.positions)
                else:
                    upd = self._dsa_forward(L, x_norm, session.dsa[i], pos)
            if self.tp_size > 1:
                upd = self._allreduce(upd)
            next_L = layers[i + 1] if i + 1 < len(layers) else None
            if spec.ffn != "none":
                # write attention update and produce FFN input in one kernel
                streams, ffn_in = K.wide_write_read1(
                    streams, upd, L["attn_write"], L["attn_ret"],
                    L["ffn_read"], L["post_norm"], cfg.norm_eps)
                if spec.ffn == "dense":
                    upd2 = self._dense_ffn(L, ffn_in)
                    if self.tp_size > 1:
                        upd2 = self._allreduce(upd2)
                    upd2b = None
                else:
                    upd2, upd2b = self._moe(
                        L, ffn_in, shortcut_normed, return_parts=True)
                if next_L is not None:
                    ns = next_L["spec"]
                    if ns.ffn == "moe":
                        if upd2b is not None:
                            streams, x_norm, shortcut_normed = K.wide_write_read2_sum(
                                streams, upd2, upd2b, L["ffn_write"], L["ffn_ret"],
                                next_L["attn_read"], next_L["input_norm"],
                                next_L["shortcut_read"], next_L["shortcut_norm"],
                                cfg.norm_eps)
                        else:
                            streams, x_norm, shortcut_normed = K.wide_write_read2(
                                streams, upd2, L["ffn_write"], L["ffn_ret"],
                                next_L["attn_read"], next_L["input_norm"],
                                next_L["shortcut_read"], next_L["shortcut_norm"],
                                cfg.norm_eps)
                    else:
                        if upd2b is not None:
                            streams, x_norm = K.wide_write_read1_sum(
                                streams, upd2, upd2b, L["ffn_write"], L["ffn_ret"],
                                next_L["attn_read"], next_L["input_norm"],
                                cfg.norm_eps)
                        else:
                            streams, x_norm = K.wide_write_read1(
                                streams, upd2, L["ffn_write"], L["ffn_ret"],
                                next_L["attn_read"], next_L["input_norm"],
                                cfg.norm_eps)
                        shortcut_normed = None
                else:
                    if upd2b is not None:
                        streams, hidden = K.wide_write_read1_sum(
                            streams, upd2, upd2b, L["ffn_write"], L["ffn_ret"],
                            self.final_read_factor, self.final_norm_w, cfg.norm_eps)
                    else:
                        streams, hidden = K.wide_write_read1(
                            streams, upd2, L["ffn_write"], L["ffn_ret"],
                            self.final_read_factor, self.final_norm_w, cfg.norm_eps)
            else:
                if next_L is not None:
                    ns = next_L["spec"]
                    if ns.ffn == "moe":
                        streams, x_norm, shortcut_normed = K.wide_write_read2(
                            streams, upd, L["attn_write"], L["attn_ret"],
                            next_L["attn_read"], next_L["input_norm"],
                            next_L["shortcut_read"], next_L["shortcut_norm"],
                            cfg.norm_eps)
                    else:
                        streams, x_norm = K.wide_write_read1(
                            streams, upd, L["attn_write"], L["attn_ret"],
                            next_L["attn_read"], next_L["input_norm"],
                            cfg.norm_eps)
                        shortcut_normed = None
                else:
                    streams, hidden = K.wide_write_read1(
                        streams, upd, L["attn_write"], L["attn_ret"],
                        self.final_read_factor, self.final_norm_w, cfg.norm_eps)
        if batched:
            session.advance()
        else:
            session.pos = pos + T
        return hidden

    def logits(self, hidden: mx.array, out_fp32: bool = True) -> mx.array:
        # hidden [T,H] bf16 -> [T,V_local] logits (V_local = full vocab for tp=1)
        if self.output_q is not None:
            out = qmm(hidden, self.output_kind, self.output_q, self.output_s)
        else:
            out = bf16_mm(hidden, self.output_w)
        if out_fp32:
            return out.astype(mx.float32)
        return out


class Session:
    """Per-request state: KV caches + GDP recurrent/conv states.

    When model.kv_pool is configured, DSA (and MTP) KV/indexer state lives in
    the shared paged pool; otherwise the legacy dense per-request arrays are
    used (kept for lightweight direct tests/warmup).
    """

    def __init__(self, model: Model, max_seq_len: int):
        self.model = model
        self.max_seq_len = max_seq_len
        self.pos = 0
        self.batched = False
        self.mtp = None
        cfg = model.cfg
        self.dsa = {}
        self.pool = getattr(model, "kv_pool", None)
        self.page_table = None
        self.use_indexer = True if self.pool is not None else (max_seq_len > cfg.index_topk)
        if self.pool is not None:
            self.page_table = PageTable(self.pool, max_seq_len)
            for i in model.dsa_layer_indices:
                self.dsa[i] = {
                    "paged": self.page_table,
                    "slot": self.pool.layer_slot[i],
                    "use_indexer": True,
                }
        else:
            for i in model.dsa_layer_indices:
                self.dsa[i] = {
                    "k": mx.zeros((max_seq_len, cfg.n_heads // cfg.n_heads * cfg.head_dim), dtype=mx.bfloat16),
                    "v": mx.zeros((max_seq_len, cfg.head_dim), dtype=mx.bfloat16),
                    "idx_k": (mx.zeros((max_seq_len, cfg.index_head_dim), dtype=mx.bfloat16)
                              if self.use_indexer else None),
                    "use_indexer": self.use_indexer,
                }
        self.gdp = {}
        h_loc = getattr(model, "gdp_heads_local", cfg.gdp_heads)
        for i in model.gdp_layer_indices:
            self.gdp[i] = {
                "state": mx.zeros((h_loc, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim), dtype=mx.float32),
                "conv_state": mx.zeros((cfg.gdp_conv_kernel - 1,
                                        h_loc * (cfg.gdp_qk_head_dim * (1 + cfg.gdp_num_householder)
                                                 + cfg.gdp_v_head_dim * cfg.gdp_num_householder)),
                                       dtype=mx.bfloat16),
            }

    def begin_capture_states(self):
        """Enable per-token GDP state snapshots for speculative verification."""
        for c in self.gdp.values():
            c["capture_states"] = True
            c.pop("state_hist", None)
            c.pop("conv_hist", None)

    def commit_gdp_states(self, n_tokens: int):
        """Keep GDP/conv state after the first n_tokens of a verified chunk."""
        for c in self.gdp.values():
            hist = c.pop("state_hist", None)
            chist = c.pop("conv_hist", None)
            c.pop("capture_states", None)
            if hist is not None and chist is not None:
                c["state"] = hist[n_tokens - 1]
                c["conv_state"] = chist[n_tokens - 1]

    def reset(self):
        cfg = self.model.cfg
        self.pos = 0
        if self.page_table is not None:
            self.page_table.reset()
        else:
            for i, c in self.dsa.items():
                c["k"] = mx.zeros_like(c["k"])
                c["v"] = mx.zeros_like(c["v"])
                if c.get("idx_k") is not None:
                    c["idx_k"] = mx.zeros_like(c["idx_k"])
        for i, c in self.gdp.items():
            c["state"] = mx.zeros_like(c["state"])
            c["conv_state"] = mx.zeros_like(c["conv_state"])

    def release(self):
        if self.page_table is not None:
            self.page_table.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def prefetch_alloc(self, seq_len: int):
        """Resize caches if a longer sequence is needed (allocates new buffers)."""
        if seq_len <= self.max_seq_len:
            return
        old_max = int(self.max_seq_len)
        self.max_seq_len = seq_len
        if self.page_table is not None:
            return
        cfg = self.model.cfg
        news = []
        for i, c in self.dsa.items():
            for key in ("k", "v", "idx_k"):
                arr = c[key]
                if key == "idx_k":
                    new = mx.zeros((seq_len, cfg.index_head_dim), dtype=mx.bfloat16)
                else:
                    new = mx.zeros((seq_len, cfg.head_dim), dtype=mx.bfloat16)
                new[:old_max] = arr[:old_max]
                c[key] = new
                news.append(new)
        mx.eval(*news)

    def capture_prefix_snapshot(self, length: int, last_hidden: mx.array) -> dict:
        """Capture DSA/GDP state at a prefix length.

        Paged sessions reference pooled pages (PrefixCache retains refs), so no
        KV copy occurs. Legacy dense sessions copy KV arrays as before.
        """
        length = int(length)
        if length < 0 or length > int(self.max_seq_len):
            raise ValueError(f"invalid snapshot length {length} (capacity {self.max_seq_len})")
        if self.page_table is not None:
            pool = self.pool
            ps = pool.page_size
            npages = (length + ps - 1) // ps
            if len(self.page_table.page_ids) < npages:
                raise RuntimeError(
                    f"page table has {len(self.page_table.page_ids)} pages, need {npages}")
            page_ids = list(self.page_table.page_ids[:npages])
            gdp = {}
            eval_arrays = []
            for i, c in self.gdp.items():
                gdp[i] = {"state": c["state"], "conv_state": c["conv_state"]}
                eval_arrays.extend([c["state"], c["conv_state"]])
            lh = mx.contiguous(last_hidden)
            eval_arrays.append(lh)
            mx.eval(*eval_arrays)
            return {
                "length": length,
                "paged": True,
                "page_ids": page_ids,
                "gdp": gdp,
                "last_hidden": lh,
                "nbytes": int(length * pool.bytes_per_token),
                "has_indexer": True,
                "has_mtp": bool(getattr(self, "mtp", None) is not None),
                "mtp": None,
            }
        dsa = {}
        eval_arrays = []
        for i, c in self.dsa.items():
            d = {
                "k": mx.contiguous(c["k"][:length]),
                "v": mx.contiguous(c["v"][:length]),
            }
            ik = c.get("idx_k")
            d["idx_k"] = mx.contiguous(ik[:length]) if ik is not None else None
            dsa[i] = d
            eval_arrays.extend([d["k"], d["v"]])
            if d["idx_k"] is not None:
                eval_arrays.append(d["idx_k"])
        gdp = {}
        for i, c in self.gdp.items():
            gdp[i] = {"state": c["state"], "conv_state": c["conv_state"]}
            eval_arrays.extend([c["state"], c["conv_state"]])
        mtp_d = None
        has_mtp = False
        mtp_cache = getattr(self, "mtp", None)
        if mtp_cache is not None:
            mtp_d = {
                "k": mx.contiguous(mtp_cache["k"][:length]),
                "v": mx.contiguous(mtp_cache["v"][:length]),
                "idx_k": (mx.contiguous(mtp_cache["idx_k"][:length])
                          if mtp_cache.get("idx_k") is not None else None),
            }
            eval_arrays.extend([mtp_d["k"], mtp_d["v"]])
            if mtp_d["idx_k"] is not None:
                eval_arrays.append(mtp_d["idx_k"])
            has_mtp = True
        lh = mx.contiguous(last_hidden)
        eval_arrays.append(lh)
        mx.eval(*eval_arrays)
        nbytes = sum(a.nbytes for a in eval_arrays)
        return {
            "length": length,
            "dsa": dsa,
            "gdp": gdp,
            "last_hidden": lh,
            "nbytes": nbytes,
            "has_indexer": bool(self.use_indexer),
            "mtp": mtp_d,
            "has_mtp": has_mtp,
        }

    def restore_prefix_snapshot(self, snap: dict) -> None:
        """Restore DSA/GDP state from a snapshot into this session's capacity."""
        length = int(snap["length"])
        if length > int(self.max_seq_len):
            raise ValueError(
                f"snapshot length {length} exceeds session capacity {self.max_seq_len}")
        if self.page_table is not None:
            if not snap.get("paged"):
                raise RuntimeError("paged session cannot restore dense snapshot")
            self.page_table.attach_pages(snap["page_ids"], length)
            for i, c in self.gdp.items():
                s = snap["gdp"][i]
                c["state"] = s["state"]
                c["conv_state"] = s["conv_state"]
            dest_mtp = getattr(self, "mtp", None)
            if dest_mtp is not None and not snap.get("has_mtp", False):
                raise RuntimeError("prefix snapshot has no MTP cache for MTP destination")
            self.pos = length
            return
        news = []
        for i, c in self.dsa.items():
            src = snap["dsa"][i]
            for key in ("k", "v", "idx_k"):
                arr = src.get(key)
                if key == "idx_k" and c.get("idx_k") is None:
                    # Destination is dense-only (capacity <= index_topk).
                    continue
                if arr is None:
                    raise RuntimeError(
                        "prefix snapshot has no indexer cache for sparse destination")
                dim = int(arr.shape[-1])
                cap = int(self.max_seq_len)
                p = int(arr.shape[0])
                if p >= cap:
                    full = mx.contiguous(arr[:cap])
                else:
                    zeros = mx.zeros((cap - p, dim), dtype=arr.dtype)
                    full = mx.concatenate([arr, zeros], axis=0)
                c[key] = full
                news.append(full)
        for i, c in self.gdp.items():
            s = snap["gdp"][i]
            c["state"] = s["state"]
            c["conv_state"] = s["conv_state"]
        dest_mtp = getattr(self, "mtp", None)
        snap_mtp = snap.get("mtp")
        if dest_mtp is not None:
            if snap_mtp is None:
                raise RuntimeError(
                    "prefix snapshot has no MTP cache for MTP destination")
            for key in ("k", "v", "idx_k"):
                arr = snap_mtp.get(key)
                if key == "idx_k" and dest_mtp.get(key) is None:
                    continue
                if arr is None:
                    raise RuntimeError(
                        "prefix snapshot has no MTP indexer cache for sparse destination")
                dim = int(arr.shape[-1])
                cap = int(dest_mtp["k"].shape[0]) if key != "idx_k" else int(dest_mtp["idx_k"].shape[0])
                p = int(arr.shape[0])
                if p >= cap:
                    full = mx.contiguous(arr[:cap])
                else:
                    zeros = mx.zeros((cap - p, dim), dtype=arr.dtype)
                    full = mx.concatenate([arr, zeros], axis=0)
                dest_mtp[key] = full
                news.append(full)
        mx.eval(*news)
        self.pos = length


class BatchSession:
    """Batched decode state: wraps B per-request Sessions.

    GDP recurrent/conv states are stacked as [B, ...] so a single batched Metal
    kernel updates all sequences; DSA KV/indexer caches remain per-sequence and
    are updated by index. Positions are tracked independently per sequence.
    """

    def __init__(self, model: "Model", sessions: list[Session]):
        self.model = model
        self.sessions = list(sessions)
        self.B = len(self.sessions)
        self.batched = True
        self.positions = [int(s.pos) for s in self.sessions]
        self.max_seq_len = max(s.max_seq_len for s in self.sessions)
        self.gdp = {}
        for i in model.gdp_layer_indices:
            states = [s.gdp[i]["state"] for s in self.sessions]
            convs = [s.gdp[i]["conv_state"] for s in self.sessions]
            self.gdp[i] = {
                "state": mx.stack(states, axis=0),          # [B,H,64,128]
                "conv_state": mx.stack(convs, axis=0),      # [B,3,C]
                "batched": True,
            }
        self.dsa = {}
        for i in model.dsa_layer_indices:
            self.dsa[i] = {
                "caches": [s.dsa[i] for s in self.sessions],
                "batched": True,
            }

    def advance(self):
        for b in range(self.B):
            self.positions[b] += 1

    def sync_back(self):
        """Copy final stacked GDP states and positions back to per-request Sessions."""
        for i in self.model.gdp_layer_indices:
            st = self.gdp[i]["state"]     # [B,H,64,128]
            cv = self.gdp[i]["conv_state"]  # [B,3,C]
            for b, sess in enumerate(self.sessions):
                sess.gdp[i]["state"] = st[b]
                sess.gdp[i]["conv_state"] = cv[b]
        for b, sess in enumerate(self.sessions):
            sess.pos = self.positions[b]
