# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Pixtral vision tower + patch merger + adapter for Mistral 5 Nano."""
from __future__ import annotations

import math
import numpy as np
import mlx.core as mx

from .model import bf16_mm, rms_norm, silu


def _rope_2d(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array):
    """Apply 2D RoPE. q,k: [P, H, D]; cos,sin: [P, D/2] float32."""
    def rot(x):
        xf = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
        xr, xi = xf[..., 0], xf[..., 1]
        c = cos[:, None, :]
        s = sin[:, None, :]
        out = mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1)
        return out.reshape(x.shape).astype(x.dtype)
    return rot(q), rot(k)


class VisionEncodeState:
    """Incremental Pixtral vision tower encoder.

    Setup (patchify, pre-norm, 2D RoPE tables) is done in ``__init__``; layers
    are executed in bounded chunks by ``step_layers(n)`` so a scheduler can
    interleave vision work with active decode steps.  ``finish()`` runs the
    final norm, 2x2 patch merger, and vision-language adapter.
    """

    def __init__(self, model, image: np.ndarray):
        self.model = model
        self.vd = model.load_vision()
        self.cfg = cfg = model.cfg
        C, H, W = image.shape
        ps = cfg.vision_patch
        assert H % (ps * cfg.spatial_merge_size) == 0 and W % (ps * cfg.spatial_merge_size) == 0, (H, W)
        ph, pw = H // ps, W // ps
        P = ph * pw
        self.ph, self.pw, self.P = ph, pw, P
        # patchify: [C,H,W] -> [P, C*ps*ps] in (c, kh, kw) order
        x = mx.array(image, dtype=mx.float32)
        x = x.reshape(C, ph, ps, pw, ps).transpose(1, 3, 0, 2, 4).reshape(P, C * ps * ps)
        x = x.astype(mx.bfloat16)
        patch_w = self.vd["vision_encoder.patch_conv.weight"].reshape(cfg.vision_hidden, -1)
        x = bf16_mm(x, patch_w)
        x = rms_norm(x, self.vd["vision_encoder.ln_pre.weight"], 1e-5)
        self.x = x
        D = cfg.vision_hidden // cfg.vision_heads
        self.D = D
        self.Hn = cfg.vision_heads
        self.scale = 1.0 / math.sqrt(D)
        freqs = 1.0 / (cfg.vision_rope_theta ** (mx.arange(0, D, 2, dtype=mx.float32) / D))
        rows = (mx.arange(P, dtype=mx.float32) // pw)
        cols = (mx.arange(P, dtype=mx.float32) % pw)
        ang_h = rows[:, None] * freqs[0::2][None, :]  # [P, D/4]
        ang_w = cols[:, None] * freqs[1::2][None, :]
        angles = mx.concatenate([ang_h, ang_w], axis=-1)  # [P, D/2]
        self.cos = mx.cos(angles)
        self.sin = mx.sin(angles)
        self.total_layers = int(cfg.vision_layers)
        self.layers_done = 0

    @property
    def done(self) -> bool:
        return self.layers_done >= self.total_layers

    def step_layers(self, n_layers: int = 1, evaluate: bool = True) -> bool:
        """Run up to ``n_layers`` vision transformer layers; returns done."""
        end = min(self.total_layers, self.layers_done + max(0, int(n_layers)))
        if end > self.layers_done:
            cfg = self.cfg
            x = self.x
            P, Hn, D, scale = self.P, self.Hn, self.D, self.scale
            cos, sin = self.cos, self.sin
            for i in range(self.layers_done, end):
                pfx = f"vision_encoder.transformer.layers.{i}."
                an = rms_norm(x, self.vd[pfx + "attention_norm.weight"], 1e-5)
                q = bf16_mm(an, self.vd[pfx + "attention.wq.weight"]).reshape(P, Hn, D)
                k = bf16_mm(an, self.vd[pfx + "attention.wk.weight"]).reshape(P, Hn, D)
                v = bf16_mm(an, self.vd[pfx + "attention.wv.weight"]).reshape(P, Hn, D)
                q, k = _rope_2d(q, k, cos, sin)
                qs = q.transpose(1, 0, 2)[None]
                ks = k.transpose(1, 0, 2)[None]
                vs = v.transpose(1, 0, 2)[None]
                o = mx.fast.scaled_dot_product_attention(qs, ks, vs, scale=scale)
                o = o[0].transpose(1, 0, 2).reshape(P, cfg.vision_hidden)
                o = bf16_mm(o, self.vd[pfx + "attention.wo.weight"])
                x = x + o
                fn = rms_norm(x, self.vd[pfx + "ffn_norm.weight"], 1e-5)
                gate = bf16_mm(fn, self.vd[pfx + "feed_forward.w1.weight"]).astype(mx.float32)
                up = bf16_mm(fn, self.vd[pfx + "feed_forward.w3.weight"]).astype(mx.float32)
                h = (silu(gate) * up).astype(mx.bfloat16)
                o = bf16_mm(h, self.vd[pfx + "feed_forward.w2.weight"])
                x = x + o
            self.x = x
            self.layers_done = end
            if evaluate:
                mx.eval(self.x)
        return self.done

    def finish(self) -> mx.array:
        """Final norm, 2x2 merge, and vision-language adapter (lazy output)."""
        if not self.done:
            raise RuntimeError(
                f"vision state not finished: {self.layers_done}/{self.total_layers} layers")
        cfg = self.cfg
        vd = self.vd
        x = rms_norm(self.x, vd["pre_mm_projector_norm.weight"], 1e-5)
        # 2x2 patch merge. PyTorch F.unfold layout (channel, kh, kw) per block.
        bh, bw = self.ph // 2, self.pw // 2
        d = cfg.vision_hidden
        g = x.reshape(bh, 2, bw, 2, d).transpose(0, 2, 4, 1, 3).reshape(bh * bw, d * 4)
        merged = bf16_mm(g, vd["patch_merger.merging_layer.weight"])
        # vision language adapter: w_in -> gelu(tanh approx) -> w_out
        h = bf16_mm(merged, vd["vision_language_adapter.w_in.weight"]).astype(mx.float32)
        if cfg.vision_gelu_tanh:
            k0 = 0.7978845608028654
            gelu = 0.5 * h * (1.0 + mx.tanh(k0 * (h + 0.044715 * h * h * h)))
        else:
            gelu = 0.5 * h * (1.0 + mx.erf(h * 0.7071067811865476))
        h = gelu.astype(mx.bfloat16)
        return bf16_mm(h, vd["vision_language_adapter.w_out.weight"])


def encode_image(model, image: np.ndarray) -> mx.array:
    """Encode a processed image (C,H,W) float32 normalized to [N_tokens, hidden].

    The output tokens correspond to merged 2x2 patch tokens in row-major order.
    """
    state = VisionEncodeState(model, image)
    state.step_layers(state.total_layers, evaluate=False)
    return state.finish()
