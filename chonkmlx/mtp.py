# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Mistral 5 Nano / NemoChonk sequential MTP draft head.

MTP layer architecture (from checkpoint params + reference):
- shared target embeddings / LM head
- input projection: concat([RMSNorm(emb(next_token)), RMSNorm(target_hidden)])
  -> MXFP8 Linear 2*H -> H (norm_strategy="megatron")
- single residual-stream decoder block:
    DSA sparse MQA attention (indexer top-2048) + latent shortcut MoE
    routed branch on shortcut_norm(pre-attn x), shared branch on post-attn norm
- final RMSNorm (mtp_norm)
Draft depth 3 = the same layer repeated sequentially for 3 draft steps.
"""
from __future__ import annotations

import mlx.core as mx

from .model import rms_norm, layer_norm, qmm, bf16_mm
from .paged_kv import PageTable


class MTPHead:
    def __init__(self, model):
        self.model = model
        self.cfg = model.cfg
        path = model.dir / "mtp.safetensors"
        if not path.exists():
            raise FileNotFoundError(
                f"MTP weights not found: {path} (convert with --only-mtp)")
        d = mx.load(str(path))
        cfg = self.cfg
        tp = int(model.tp_size)
        rank = int(model.tp_rank)
        self.tp_size = tp
        self.tp_rank = rank
        if tp not in (1, 2):
            raise NotImplementedError("MTP TP supports tp_size 1 or 2 currently")
        self.norm_e = d["mtp_norm_e.weight"]
        self.norm_h = d["mtp_norm_h.weight"]
        self.final_norm = d["mtp_norm.weight"]
        if tp == 1:
            self.input_q = d["mtp_linear.weight_q"]
            self.input_s = d["mtp_linear.weight_s"]
            qkv_q = d["self_attn.qkv_q"]
            qkv_s = d["self_attn.qkv_s"]
            o_q, o_s = d["self_attn.o_proj.weight_q"], d["self_attn.o_proj.weight_s"]
            sw1_q, sw1_s = d["mlp.shared_experts.w1.weight_q"], d["mlp.shared_experts.w1.weight_s"]
            sw2_q, sw2_s = d["mlp.shared_experts.w2.weight_q"], d["mlp.shared_experts.w2.weight_s"]
            ew1q, ew1s = d["mlp.experts.w1_q"], d["mlp.experts.w1_s"]
            ew2q, ew2s = d["mlp.experts.w2_q"], d["mlp.experts.w2_s"]
        else:
            # Eagle/input projection is RowParallel: shard input columns (rank0:
            # norm_e(emb), rank1: norm_h(hidden)) and allreduce the partial output.
            self.input_q, self.input_s = model._shard_cols_q(
                d["mtp_linear.weight_q"], d["mtp_linear.weight_s"], rank, tp)
            # Attention: local query heads + replicated K/V, col-sharded o_proj.
            qfull = d["self_attn.qkv_q"]
            sfull = d["self_attn.qkv_s"]
            qdim_full = cfg.n_heads * cfg.head_dim
            qloc = qdim_full // tp
            kvdim = cfg.n_kv_heads * cfg.head_dim
            ksl = slice(qdim_full, qdim_full + kvdim)
            vsl = slice(qdim_full + kvdim, qdim_full + 2 * kvdim)
            qsl = slice(rank * qloc, (rank + 1) * qloc)
            qkv_q = mx.contiguous(mx.concatenate(
                [qfull[qsl], qfull[ksl], qfull[vsl]], axis=0))
            qkv_s = mx.contiguous(mx.concatenate(
                [sfull[qsl], sfull[ksl], sfull[vsl]], axis=0))
            o_q, o_s = model._shard_cols_q(
                d["self_attn.o_proj.weight_q"], d["self_attn.o_proj.weight_s"],
                rank, tp)
            sw1_q, sw1_s = model._shard_rows_q(
                d["mlp.shared_experts.w1.weight_q"], d["mlp.shared_experts.w1.weight_s"],
                rank, tp)
            sw2_q, sw2_s = model._shard_cols_q(
                d["mlp.shared_experts.w2.weight_q"], d["mlp.shared_experts.w2.weight_s"],
                rank, tp)
            w1q = d["mlp.experts.w1_q"]
            w1s = d["mlp.experts.w1_s"]
            w2q = d["mlp.experts.w2_q"]
            w2s = d["mlp.experts.w2_s"]
            n1 = w1q.shape[1] // tp
            n2 = w2q.shape[2] // tp
            ns2 = w2s.shape[2] // tp
            ew1q = mx.contiguous(w1q[:, rank * n1:(rank + 1) * n1, :])
            ew1s = mx.contiguous(w1s[:, rank * n1:(rank + 1) * n1, :])
            ew2q = mx.contiguous(w2q[:, :, rank * n2:(rank + 1) * n2])
            ew2s = mx.contiguous(w2s[:, :, rank * ns2:(rank + 1) * ns2])
        L = {
            "input_norm": d["input_layernorm.weight"],
            "post_norm": d["post_attention_layernorm.weight"],
            "shortcut_norm": d["mlp.shortcut_norm.weight"],
            "qkv_q": qkv_q,
            "qkv_s": qkv_s,
            "o_proj": ("mxfp8", o_q, o_s),
            "idx_wq_b": ("mxfp8", d["self_attn.indexer.wq_b.weight_q"],
                         d["self_attn.indexer.wq_b.weight_s"]),
            "idx_wk": d["self_attn.indexer.wk.weight"],
            "idx_weights": d["self_attn.indexer.weights_proj.weight"],
            "idx_qnorm_w": d["self_attn.indexer.q_input_norm.weight"],
            "idx_qnorm_b": d["self_attn.indexer.q_input_norm.bias"],
            "idx_knorm_w": d["self_attn.indexer.k_norm.weight"],
            "idx_knorm_b": d["self_attn.indexer.k_norm.bias"],
            "gate_w_bf": d["mlp.gate.weight"],
            "router_bias": d["mlp.router_biases"],
            "down_w": d["mlp.routed_expert_down_proj.weight"],
            "up_w": d["mlp.routed_expert_up_proj.weight"],
            "routed_norm": d["mlp.routed_expert_norm.weight"],
            "shared_w1": ("mxfp8", sw1_q, sw1_s),
            "shared_w2": ("mxfp8", sw2_q, sw2_s),
            "exp_w1_q": ew1q,
            "exp_w1_s": ew1s,
            "exp_w2_q": ew2q,
            "exp_w2_s": ew2s,
        }
        self.layer = L
        # K/V-only MXFP8 weight slice for prompt MTP KV-cache fill (skip Q).
        qdim = model.dsa_heads_local * cfg.head_dim
        kvdim2 = 2 * cfg.n_kv_heads * cfg.head_dim
        self.kv_q = mx.contiguous(L["qkv_q"][qdim:qdim + kvdim2])
        self.kv_s = mx.contiguous(L["qkv_s"][qdim:qdim + kvdim2])
        self.kv_q = mx.contiguous(self.kv_q)
        self.kv_s = mx.contiguous(self.kv_s)


    def materialize(self):
        """Force lazy mx.load MTP weights to materialize."""
        arrs = [self.norm_e, self.norm_h, self.final_norm, self.input_q,
                self.input_s, self.kv_q, self.kv_s]
        def collect(o):
            if isinstance(o, mx.array):
                arrs.append(o)
            elif isinstance(o, dict):
                for v in o.values():
                    collect(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    collect(v)
        collect(self.layer)
        mx.eval(*arrs)

    def new_cache(self, max_len: int, table=None) -> dict:
        cfg = self.cfg
        kvdim = cfg.n_kv_heads * cfg.head_dim
        pool = getattr(self.model, "kv_pool", None)
        if table is not None or pool is not None:
            if table is None:
                table = PageTable(pool, max_len)
            if pool is None or pool.mtp_slot is None:
                raise RuntimeError("KV pool has no MTP slot")
            return {
                "paged": table,
                "slot": pool.mtp_slot,
                "use_indexer": True,
                "is_mtp": True,
            }
        use_indexer = max_len > cfg.index_topk
        return {
            "k": mx.zeros((max_len, kvdim), dtype=mx.bfloat16),
            "v": mx.zeros((max_len, kvdim), dtype=mx.bfloat16),
            "idx_k": (mx.zeros((max_len, cfg.index_head_dim), dtype=mx.bfloat16)
                      if use_indexer else None),
            "use_indexer": use_indexer,
        }

    def prefetch_alloc(self, cache: dict, new_len: int) -> None:
        """Grow MTP K/V(+/indexer K) cache capacity, preserving contents."""
        if cache.get("paged") is not None:
            table = cache["paged"]
            table.max_seq_len = max(int(table.max_seq_len), int(new_len))
            return
        old_len = int(cache["k"].shape[0])
        if new_len <= old_len:
            return
        cfg = self.cfg
        kvdim = cfg.n_kv_heads * cfg.head_dim
        nk = mx.zeros((new_len, kvdim), dtype=mx.bfloat16)
        nv = mx.zeros((new_len, kvdim), dtype=mx.bfloat16)
        nk[:old_len] = cache["k"][:old_len]
        nv[:old_len] = cache["v"][:old_len]
        news = [nk, nv]
        nidx = None
        if cache.get("idx_k") is not None:
            nidx = mx.zeros((new_len, cfg.index_head_dim), dtype=mx.bfloat16)
            nidx[:old_len] = cache["idx_k"][:old_len]
            news.append(nidx)
        mx.eval(*news)
        cache["k"] = nk
        cache["v"] = nv
        if nidx is not None:
            cache["idx_k"] = nidx

    def _input_proj(self, hidden: mx.array, embeds: mx.array) -> mx.array:
        eps = self.cfg.norm_eps
        if self.tp_size == 1:
            ne = rms_norm(embeds, self.norm_e, eps)
            nh = rms_norm(hidden, self.norm_h, eps)
            cat = mx.concatenate([ne, nh], axis=-1)
            return qmm(cat, "mxfp8", self.input_q, self.input_s)
        # tp=2: input columns split exactly at hidden_size (embeds on rank0,
        # hidden states on rank1), RowParallel partial + allreduce. Only the
        # rank-local half's norm is needed.
        if self.tp_rank == 0:
            inp = rms_norm(embeds, self.norm_e, eps)
        else:
            inp = rms_norm(hidden, self.norm_h, eps)
        out = qmm(inp, "mxfp8", self.input_q, self.input_s)
        return self.model._allreduce(out)

    def prefill_cache(self, cache: dict, target_hidden: mx.array,
                      input_embeds: mx.array, pos: int) -> None:
        """Fill MTP K/V(+/indexer K) cache for positions pos..pos+T-1.

        Only attention K/V and indexer K are needed for context positions;
        no attention/MoE output is computed.
        """
        T = int(target_hidden.shape[0])
        if T <= 0:
            return
        cfg = self.cfg
        L = self.layer
        x = self._input_proj(target_hidden, input_embeds)
        attn_in = rms_norm(x, L["input_norm"], cfg.norm_eps)
        kv = qmm(attn_in, "mxfp8", self.kv_q, self.kv_s)
        kvdim = cfg.n_kv_heads * cfg.head_dim
        k = kv[:, :kvdim]
        v = kv[:, kvdim:]
        if cache.get("paged") is not None:
            if cache.get("use_indexer", False):
                k_raw = bf16_mm(attn_in, L["idx_wk"])
                k_idx = layer_norm(k_raw, L["idx_knorm_w"], L["idx_knorm_b"],
                                   cfg.indexer_norm_eps)
            else:
                k_idx = None
            tok = self.model._paged_write(cache, pos, k, v, k_idx)
            if tok is not None:
                mx.eval(tok)
        else:
            cache["k"][pos:pos + T] = k
            cache["v"][pos:pos + T] = v
            if cache.get("use_indexer", False):
                k_raw = bf16_mm(attn_in, L["idx_wk"])
                k_idx = layer_norm(k_raw, L["idx_knorm_w"], L["idx_knorm_b"],
                                   cfg.indexer_norm_eps)
                cache["idx_k"][pos:pos + T] = k_idx

    def draft_step(self, cache: dict, hidden: mx.array,
                   input_embeds: mx.array, pos: int) -> mx.array:
        """Run one full MTP decoder step at cache position pos (T=1)."""
        cfg = self.cfg
        L = self.layer
        x = self._input_proj(hidden, input_embeds)
        attn_in = rms_norm(x, L["input_norm"], cfg.norm_eps)
        attn_out = self.model._dsa_forward(L, attn_in, cache, pos)
        if self.tp_size > 1:
            attn_out = self.model._allreduce(attn_out)
        h_mid = x + attn_out
        ffn_in = rms_norm(h_mid, L["post_norm"], cfg.norm_eps)
        routed_in = rms_norm(x, L["shortcut_norm"], cfg.norm_eps)
        routed_up, shared = self.model._moe(L, ffn_in, routed_in, return_parts=True)
        h_out = h_mid + (routed_up + shared)
        return rms_norm(h_out, self.final_norm, cfg.norm_eps)
