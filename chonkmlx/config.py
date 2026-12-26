# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration parsing for Mistral 5 Nano / NemoChonk.

Portions of the hybrid-pattern parsing and checkpoint weight-name mapping in
this file are adapted from the Mistral 5 NemoChonk vLLM fork (Apache-2.0,
Copyright contributors to the vLLM project):
  vllm/models/mistral/common/layer_pattern.py
  vllm/models/mistral/mistral_large5/nvidia/model.py
See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


def resolve_max_model_len(max_model_len, cfg_max_position_embeddings: int) -> int:
    """Resolve an explicit context limit or default to the model maximum."""
    if max_model_len:
        return int(max_model_len)
    return int(cfg_max_position_embeddings)


def parse_hybrid_layer_pattern(pattern: str):
    """Split pattern into (mixer_type, ffn_type) blocks and sublayer->block map."""
    mixers, ffns, blocks = [], [], []
    block = -1
    for i, ch in enumerate(pattern):
        if ch in "M*":
            block += 1
            mixers.append("gdp" if ch == "M" else "dsa")
            ffns.append("none")
            blocks.append(block)
        elif ch in "-E":
            if not ffns or ffns[-1] != "none":
                raise ValueError(f"bad pattern at {i}: {pattern!r}")
            ffns[-1] = "dense" if ch == "-" else "moe"
            blocks.append(block)
        else:
            raise ValueError(f"bad pattern char {ch!r}")
    return mixers, ffns, blocks


@dataclass
class LayerSpec:
    idx: int
    mixer: str  # gdp | dsa
    ffn: str  # none | dense | moe
    has_indexer: bool = False


@dataclass
class ModelConfig:
    hidden_size: int = 3072
    dense_intermediate: int = 12288
    n_layers_sublayers: int = 72
    n_blocks: int = 40
    head_dim: int = 256
    n_heads: int = 16
    n_kv_heads: int = 1
    vocab_size: int = 262144
    norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    # GDP
    gdp_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: float | None = None
    # DSA
    index_topk: int = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    fp8_indexer: bool = True
    fp8_kv_cache: bool = True
    # MoE
    n_experts: int = 512
    top_k: int = 10
    expert_hidden: int = 4096
    expert_latent: int = 768
    n_shared: int = 1
    routed_scale: float = 3.16
    router_bias_space: str = "score"
    # residual streams
    n_streams: int = 3
    wide_residual_max_forget: float = 0.1
    residual_in_fp32: bool = False
    clamp_scale: float = 16.0
    # vision
    vision_hidden: int = 2048
    vision_layers: int = 30
    vision_heads: int = 16
    vision_intermediate: int = 6144
    vision_patch: int = 14
    vision_image_size: int = 1540
    spatial_merge_size: int = 2
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    vision_rope_theta: float = 10000.0
    vision_gelu_tanh: bool = True
    layers: list[LayerSpec] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelConfig":
        d = Path(model_dir)
        p = json.loads((d / "params.json").read_text())
        return cls.from_params(p)

    @classmethod
    def from_params(cls, p: dict) -> "ModelConfig":
        pattern = p["hybrid_layer_pattern"]
        mixers, ffns, _ = parse_hybrid_layer_pattern(pattern)
        dsa = p.get("dsa", {})
        sharing = dsa.get("sharing")
        if sharing:
            sub = sharing.split(",")
            # one entry per sublayer; keep only mixer positions
            sub_mix = [s for s, ch in zip(sub, pattern) if ch in "M*"]
        else:
            sub_mix = ["full" if m == "dsa" else "off" for m in mixers]
        layers = []
        for i, (m, f) in enumerate(zip(mixers, ffns)):
            layers.append(LayerSpec(i, m, f, has_indexer=(m == "dsa" and sub_mix[i] in ("full", "F"))))
        gdp = p.get("gdp", {})
        moe = p.get("moe", {})
        res = p.get("residual", {}).get("wide_residual", {})
        vis = p.get("vision_encoder", {})
        cfg = cls(
            hidden_size=int(p["dim"]),
            dense_intermediate=int(p.get("hidden_dim", 12288)),
            n_layers_sublayers=len(pattern),
            n_blocks=len(layers),
            head_dim=int(p["head_dim"]),
            n_heads=int(p["n_heads"]),
            n_kv_heads=int(p["n_kv_heads"]),
            vocab_size=int(p["vocab_size"]),
            norm_eps=float(p["norm_eps"]),
            max_position_embeddings=int(p.get("max_position_embeddings", 1048576)),
            gdp_heads=int(gdp.get("n_v_heads", 24)),
            gdp_qk_head_dim=int(gdp.get("qk_head_dim", 128)),
            gdp_v_head_dim=int(gdp.get("v_head_dim", 64)),
            gdp_conv_kernel=int(gdp.get("conv_kernel_size", 4)),
            gdp_num_householder=int(gdp.get("num_householder", 3)),
            gdp_decay_lower_bound=(gdp.get("decay") or {}).get("lower_bound"),
            index_topk=int(dsa.get("topk", 2048)),
            index_n_heads=int(dsa.get("n_heads", 4)),
            index_head_dim=int(dsa.get("head_dim", 128)),
            indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            fp8_indexer=bool(dsa.get("fp8_indexer", True)),
            fp8_kv_cache=bool(dsa.get("fp8_kv_cache", True)),
            n_experts=int(moe.get("num_experts", 512)),
            top_k=int(moe.get("num_experts_per_tok", 10)),
            expert_hidden=int(moe.get("expert_hidden_dim", 4096)),
            expert_latent=int(moe.get("expert_latent_dim", 768)),
            n_shared=int(moe.get("num_shared_experts", 1)),
            routed_scale=float(moe.get("routed_scale", 3.16)),
            router_bias_space=moe.get("router_bias_space", "score"),
            n_streams=int(res.get("num_residuals", 3)),
            wide_residual_max_forget=float((res.get("retention") or {}).get("max_forget", 0.1)),
            residual_in_fp32=bool(p.get("residual_in_fp32", False)),
            clamp_scale=float(p.get("squared_relu_tanh_clamp_scale", 16.0)),
            vision_hidden=int(vis.get("hidden_size", 2048)),
            vision_layers=int(vis.get("num_hidden_layers", 30)),
            vision_heads=int(vis.get("num_attention_heads", 16)),
            vision_intermediate=int(vis.get("intermediate_size", 6144)),
            vision_patch=int(vis.get("patch_size", 14)),
            vision_image_size=int(vis.get("image_size", 1540)),
            spatial_merge_size=int(vis.get("spatial_merge_size", 2)),
            image_token_id=int(vis.get("image_token_id", 10)),
            image_break_token_id=int(vis.get("image_break_token_id", 12)),
            image_end_token_id=int(vis.get("image_end_token_id", 13)),
            vision_rope_theta=float(vis.get("rope_theta", 10000.0)),
            vision_gelu_tanh=bool(vis.get("projector_gelu_tanh_approximate", True)),
            layers=layers,
            raw=p,
        )
        return cfg


# ---------------------------------------------------------------------------
# Convert HF (Mistral consolidated) tensor names to our canonical per-block names.
# ---------------------------------------------------------------------------

_CONN_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)


def map_layer_subname(rest: str) -> str:
    m = _CONN_RE.match(rest)
    if m:
        branch, kind = m.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest[len("attention_norm."):]
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest[len("ffn_norm."):]
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest[len("shortcut_moe_pre_norm."):]
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest[len("attention.wo."):]
    if rest.startswith("attention."):
        return "self_attn." + rest[len("attention."):]
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest[len("ffn.ffn."):]
    if rest.startswith(("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")):
        return "mlp." + rest
    return rest


def map_hf_name(name: str, blocks_of_sublayers: list[int]) -> str | None:
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "embed.weight"
    if name == "output.weight":
        return "output.weight"
    if name == "norm.weight":
        return "final_norm.weight"
    if name == "wide_residual_readout.read_logit":
        return "wide_residual_readout.read_logit"
    m = re.match(r"^layers\.(\d+)\.(.+)$", name)
    if m:
        sub = int(m.group(1))
        if sub >= len(blocks_of_sublayers):
            return None
        blk = blocks_of_sublayers[sub]
        return f"layers.{blk}.{map_layer_subname(m.group(2))}"
    return None
