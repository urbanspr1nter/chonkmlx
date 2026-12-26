# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Custom fused Metal kernels for NemoChonk hot paths."""
from __future__ import annotations

import math

import mlx.core as mx

_SCALAR_F32 = {}
_WAIT_FUSION_MARKER = "// __MLX_WAIT_FUSION__\n"
_WAIT_FUSION_ENABLED = False


def set_wait_fusion(enabled: bool):
    """Enable MLX fence-wait fusion markers on wide kernels (TP mode only)."""
    global _WAIT_FUSION_ENABLED
    _WAIT_FUSION_ENABLED = bool(enabled)


def _wait_fused_src(src: str) -> str:
    if _WAIT_FUSION_ENABLED:
        return src
    return src.replace(_WAIT_FUSION_MARKER, "")


def _scalar_f32(key: str, val: float) -> mx.array:
    k = (key, float(val))
    a = _SCALAR_F32.get(k)
    if a is None:
        a = mx.array([val], dtype=mx.float32)
        _SCALAR_F32[k] = a
    return a

# ---------------------------------------------------------------------------
# Fused wide-residual read + RMSNorm / write
# ---------------------------------------------------------------------------

_WIDE_READ_SRC = """
  const int row = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);

  threadgroup float sh_row[3072];
  threadgroup float sh_red[256];

  float a = 0.0f;
  for (int c = t; c < 3072; c += 256) {
    const long idx0 = (long)row * 9216 + (long)c * 3 + 0;
    const long idx1 = (long)row * 9216 + (long)c * 3 + 1;
    const long idx2 = (long)row * 9216 + (long)c * 3 + 2;
    float m = float(streams[idx0]) * factor[0]
            + float(streams[idx1]) * factor[1]
            + float(streams[idx2]) * factor[2];
    m = float(bfloat16_t(m));
    sh_row[c] = m;
    a += m * m;
  }
  sh_red[t] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) sh_red[t] += sh_red[t + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float scale = rsqrt(sh_red[0] / 3072.0f + eps[0]);
  for (int c = t; c < 3072; c += 256) {
    out[row * 3072 + c] = bfloat16_t(sh_row[c] * scale * float(norm_w[c]));
  }
"""


# ---------------------------------------------------------------------------
# Shared GDP kernel body pieces (templated by local head count H)
# ---------------------------------------------------------------------------


# Fused GDP decode (one token). Grid: (256, H, 1); group: (256,1,1)
_GDP_DECODE_SRC = r"""
  const int h = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);
  const int C = H * 704;
  const int GOFF = H * 704;
  const int QOFF = 0;
  const int KOFF = H * 128;
  const int VOFF = H * 512;

  threadgroup float sq[128];
  threadgroup float sk[384];
  threadgroup float sv[192];
  threadgroup float red[4 * 256];

  for (int idx = t; idx < 704; idx += 256) {
    int c;
    if (idx < 128) c = QOFF + h * 128 + idx;
    else if (idx < 512) c = KOFF + h * 384 + (idx - 128);
    else c = VOFF + h * 192 + (idx - 512);
    float acc = float(conv_state[0 * C + c]) * conv_w[0 * C + c]
              + float(conv_state[1 * C + c]) * conv_w[1 * C + c]
              + float(conv_state[2 * C + c]) * conv_w[2 * C + c]
              + float(mixed[c]) * conv_w[3 * C + c];
    float y = acc / (1.0f + exp(-acc));
    new_conv_state[0 * C + c] = conv_state[1 * C + c];
    new_conv_state[1 * C + c] = conv_state[2 * C + c];
    new_conv_state[2 * C + c] = mixed[c];
    float yb = float(bfloat16_t(y));
    if (idx < 128) sq[idx] = yb;
    else if (idx < 512) sk[idx - 128] = yb;
    else sv[idx - 512] = yb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < 128) {
    float qv = sq[t];
    red[0 * 256 + t] = qv * qv;
    red[0 * 256 + 128 + t] = 0.0f;
    for (int j = 0; j < 3; ++j) {
      float kv = sk[j * 128 + t];
      red[(j + 1) * 256 + t] = kv * kv;
      red[(j + 1) * 256 + 128 + t] = 0.0f;
    }
  } else {
    for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) {
      for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] += red[ch * 256 + t + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t < 128) {
    float qsc = rsqrt(red[0 * 256] + 1e-6f) * 0.08838834764831845f;
    sq[t] = float(bfloat16_t(sq[t] * qsc));
    for (int j = 0; j < 3; ++j) {
      float ksc = rsqrt(red[(j + 1) * 256] + 1e-6f);
      sk[j * 128 + t] = float(bfloat16_t(sk[j * 128 + t] * ksc));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float decay_logit = float(decay_beta[h]);
  float x = decay_logit + dt_bias[h];
  float sp = (x <= 20.0f) ? log(1.0f + exp(x)) : x;
  float g = neg_exp_a[h] * sp;
  if (g < lower_bound[0]) g = lower_bound[0];
  float alpha = exp(g);
  float beta[3];
  for (int j = 0; j < 3; ++j) {
    float bl = float(decay_beta[H + h * 3 + j]);
    beta[j] = 1.0f / (1.0f + exp(-bl));
  }

  const int r = t >> 2;
  const int lane4 = t & 3;
  const int cbase = lane4 * 32;
  const int row_off = (h * 64 + r) * 128 + cbase;
  float S[32];
  for (int i = 0; i < 32; ++i) S[i] = state_in[row_off + i] * alpha;
  for (int j = 0; j < 3; ++j) {
    float pd = 0.0f;
    for (int i = 0; i < 32; ++i) pd += S[i] * sk[j * 128 + cbase + i];
    float dot = pd + simd_shuffle_xor(pd, ushort(1));
    dot = dot + simd_shuffle_xor(dot, ushort(2));
    float delta = beta[j] * (sv[j * 64 + r] - dot);
    for (int i = 0; i < 32; ++i) S[i] += delta * sk[j * 128 + cbase + i];
  }
  float po = 0.0f;
  for (int i = 0; i < 32; ++i) po += S[i] * sq[cbase + i];
  float o = po + simd_shuffle_xor(po, ushort(1));
  o = o + simd_shuffle_xor(o, ushort(2));
  for (int i = 0; i < 32; ++i) state_out[row_off + i] = S[i];

  {
    float gv = float(mixed[GOFF + h * 64 + r]);
    float sg = gv / (1.0f + exp(-gv));
    float xo = o * sg;
    red[t] = (lane4 == 0) ? (xo * xo) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
      if (t < s) red[t] += red[t + s];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms = rsqrt(red[0] / 64.0f + eps[0]);
    if (lane4 == 0) {
      out[h * 64 + r] = bfloat16_t(xo * rms * float(o_norm_w[h * 64 + r]));
    }
  }
"""


def _make_gdp_decode_fused_db_src():
    # 512-thread fused GDP decode kernel: fused decay/beta projection, warp
    # L2/group reductions, and 8-lane/row state update (16 state floats/lane).
    src = _GDP_DECODE_SRC
    # 1) insertion point for fused db code (before the conv loop)
    conv_marker = "  for (int idx = t; idx < 704; idx += 256) {\n"
    if conv_marker not in src:
        raise RuntimeError("missing GDP conv marker")
    dbcode = r'''  threadgroup float dbv[4];
  if (t < 256) {
    const int b1 = H + h * 3;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k = t; k < 3072; k += 256) {
      const float xv = float(x_in[k]);
      d0 += xv * float(w_db[h * 3072 + k]);
      d1 += xv * float(w_db[(b1 + 0) * 3072 + k]);
      d2 += xv * float(w_db[(b1 + 1) * 3072 + k]);
      d3 += xv * float(w_db[(b1 + 2) * 3072 + k]);
    }
    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
    const int w = t >> 5;
    if ((t & 31) == 0) { red[w] = d0; red[8 + w] = d1; red[16 + w] = d2; red[24 + w] = d3; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < 8; ++i) {
      s0 += red[i]; s1 += red[8 + i]; s2 += red[16 + i]; s3 += red[24 + i];
    }
    dbv[0] = float(bfloat16_t(s0));
    dbv[1] = float(bfloat16_t(s1));
    dbv[2] = float(bfloat16_t(s2));
    dbv[3] = float(bfloat16_t(s3));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
'''
    src = src.replace(conv_marker, dbcode + conv_marker, 1)
    # 2) conv loop stride for 512 threads and else guard
    src = src.replace(
        "  for (int idx = t; idx < 704; idx += 256) {",
        "  for (int idx = t; idx < 704; idx += 512) {", 1)
    src = src.replace(
        "  } else {\n    for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] = 0.0f;\n  }",
        "  } else if (t < 256) {\n    for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] = 0.0f;\n  }", 1)
    # 3) replace decay/beta use with fused dbv
    old_dec = "  float decay_logit = float(decay_beta[h]);"
    if old_dec not in src:
        raise RuntimeError("missing GDP decay line")
    src = src.replace(old_dec, "  float decay_logit = dbv[0];", 1)
    old_b = "    float bl = float(decay_beta[H + h * 3 + j]);"
    if old_b not in src:
        raise RuntimeError("missing GDP beta line")
    src = src.replace(old_b, "    float bl = dbv[1 + j];", 1)
    # 4) optimized warp L2 norm block
    l2_start = src.index("  if (t < 128) {\n    float qv = sq[t];")
    l2_end = src.index("  float decay_logit = dbv[0];", l2_start)
    new_l2 = r'''  {
    if (t < 128) {
      const float qv = sq[t];
      float pq = simd_sum(qv * qv);
      if ((t & 31) == 0) red[t >> 5] = pq;
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        const float kv = sk[j * 128 + t];
        float pk = simd_sum(kv * kv);
        if ((t & 31) == 0) red[4 + j * 4 + (t >> 5)] = pk;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      red[16] = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f) * 0.08838834764831845f;
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        float ksum = red[4 + j * 4] + red[4 + j * 4 + 1] + red[4 + j * 4 + 2] + red[4 + j * 4 + 3];
        red[17 + j] = rsqrt(ksum + 1e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {
      sq[t] = float(bfloat16_t(sq[t] * red[16]));
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        sk[j * 128 + t] = float(bfloat16_t(sk[j * 128 + t] * red[17 + j]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

'''
    src = src[:l2_start] + new_l2 + src[l2_end:]
    # 5) state update + output norm: 8 lanes/row, 16 state floats/lane
    state_start = src.index("  const int r = t >> 2;")
    state_end = len(src)
    new_state = r'''  const int r = t / 8;
  const int lane = t & 7;
  const int cbase = lane * 16;
  const int row_off = (h * 64 + r) * 128 + cbase;
  float S[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) S[i] = state_in[row_off + i] * alpha;
  for (int j = 0; j < 3; ++j) {
    float pd = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) pd += S[i] * sk[j * 128 + cbase + i];
    float dot = pd;
    dot = dot + simd_shuffle_xor(dot, ushort(1));
    dot = dot + simd_shuffle_xor(dot, ushort(2));
    dot = dot + simd_shuffle_xor(dot, ushort(4));
    float delta = beta[j] * (sv[j * 64 + r] - dot);
    #pragma unroll
    for (int i = 0; i < 16; ++i) S[i] += delta * sk[j * 128 + cbase + i];
  }
  float po = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) po += S[i] * sq[cbase + i];
  float o = po;
  o = o + simd_shuffle_xor(o, ushort(1));
  o = o + simd_shuffle_xor(o, ushort(2));
  o = o + simd_shuffle_xor(o, ushort(4));
  #pragma unroll
  for (int i = 0; i < 16; ++i) state_out[row_off + i] = S[i];

  {
    float gv = float(mixed[GOFF + h * 64 + r]);
    float sg = gv / (1.0f + exp(-gv));
    float xo = o * sg;
    const float val = (lane == 0) ? (xo * xo) : 0.0f;
    const float pp = simd_sum(val);
    if ((t & 31) == 0) red[t >> 5] = pp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
      float v = (t < 16) ? red[t] : 0.0f;
      v = simd_sum(v);
      if (t == 0) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = rsqrt(red[0] / 64.0f + eps[0]);
    if (lane == 0) {
      out[h * 64 + r] = bfloat16_t(xo * rms * float(o_norm_w[h * 64 + r]));
    }
  }
'''
    src = src[:state_start] + new_state
    return src


_GDP_DECODE_DB_SRC = _make_gdp_decode_fused_db_src()


def _gdp_decode_db_kernel():
    if "gdp_db" not in _kernels_cache:
        _kernels_cache["gdp_db"] = mx.fast.metal_kernel(
            name="gdp_decode_fused_db",
            input_names=["mixed", "x_in", "w_db", "conv_state", "conv_w",
                         "neg_exp_a", "dt_bias", "lower_bound", "o_norm_w", "eps",
                         "state_in"],
            output_names=["state_out", "new_conv_state", "out"],
            source=_GDP_DECODE_DB_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["gdp_db"]


def gdp_decode_fused_db(mixed: mx.array, x_in: mx.array, w_db: mx.array,
                        conv_state: mx.array, conv_w: mx.array,
                        neg_exp_a: mx.array, dt_bias: mx.array,
                        lower_bound: mx.array, o_norm_w: mx.array, eps: float,
                        state: mx.array, num_heads: int = 24):
    H = int(num_heads)
    eps_arr = _scalar_f32("eps", eps)
    state_out, new_conv, out = _gdp_decode_db_kernel()(
        inputs=[mixed.reshape(-1), x_in.reshape(-1), w_db, conv_state, conv_w,
                neg_exp_a, dt_bias, lower_bound, o_norm_w, eps_arr, state],
        template=[("H", H)],
        grid=(512, H, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(H, 64, 128), (3, H * 704), (1, H * 64)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    return state_out, new_conv, out


def _make_gdp_decode_batched_fused_db_src():
    # T=512 batched variant of the optimized fused-db GDP decode kernel.
    src = _GDP_DECODE_DB_SRC
    anchor = "  const int VOFF = H * 512;\n"
    if anchor not in src:
        raise RuntimeError("missing GDP VOFF anchor")
    src = src.replace(
        anchor,
        anchor +
        "  const int b = int(threadgroup_position_in_grid.z);\n"
        "  const int mixed_base = b * (H * 768);\n"
        "  const int conv_base = b * (3 * C);\n"
        "  const int state_base = b * (H * 64 * 128);\n"
        "  const int out_base = b * (H * 64);\n"
        "  const int x_base = b * 3072;\n",
        1)
    repls = [
        ("conv_state[0 * C + c]", "conv_state[conv_base + 0 * C + c]"),
        ("conv_state[1 * C + c]", "conv_state[conv_base + 1 * C + c]"),
        ("conv_state[2 * C + c]", "conv_state[conv_base + 2 * C + c]"),
        ("float(mixed[c])", "float(mixed[mixed_base + c])"),
        ("= mixed[c];", "= mixed[mixed_base + c];"),
        ("state_in[row_off + i]", "state_in[state_base + row_off + i]"),
        ("state_out[row_off + i]", "state_out[state_base + row_off + i]"),
        ("float(mixed[GOFF + h * 64 + r])", "float(mixed[mixed_base + GOFF + h * 64 + r])"),
        ("out[h * 64 + r]", "out[out_base + h * 64 + r]"),
        ("float(x_in[k])", "float(x_in[x_base + k])"),
    ]
    for old, new in repls:
        if old not in src:
            raise RuntimeError(f"missing pattern in GDP batched fused db source: {old}")
        src = src.replace(old, new)
    return src


_GDP_DECODE_BATCHED_FUSED_DB_SRC = _make_gdp_decode_batched_fused_db_src()


def _gdp_decode_batched_fused_db_kernel():
    if "gdp_bfdb" not in _kernels_cache:
        _kernels_cache["gdp_bfdb"] = mx.fast.metal_kernel(
            name="gdp_decode_batched_fused_db",
            input_names=["mixed", "x_in", "w_db", "conv_state", "conv_w",
                         "neg_exp_a", "dt_bias", "lower_bound", "o_norm_w", "eps",
                         "state_in"],
            output_names=["state_out", "new_conv_state", "out"],
            source=_GDP_DECODE_BATCHED_FUSED_DB_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["gdp_bfdb"]


def gdp_decode_batched_fused_db(mixed: mx.array, x_in: mx.array, w_db: mx.array,
                                conv_state: mx.array, conv_w: mx.array,
                                neg_exp_a: mx.array, dt_bias: mx.array,
                                lower_bound: mx.array, o_norm_w: mx.array,
                                eps: float, state: mx.array, num_heads: int = 24):
    H = int(num_heads)
    B = int(state.shape[0])
    C = H * 704
    eps_arr = _scalar_f32("eps", eps)
    state_out, new_conv, out = _gdp_decode_batched_fused_db_kernel()(
        inputs=[mixed.reshape(B, -1), x_in.reshape(B, -1), w_db,
                conv_state.reshape(B, 3, C), conv_w,
                neg_exp_a, dt_bias, lower_bound, o_norm_w, eps_arr, state],
        template=[("H", H)],
        grid=(512, H, B),
        threadgroup=(512, 1, 1),
        output_shapes=[(B, H, 64, 128), (B, 3, C), (B, H * 64)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    return state_out, new_conv, out


# Fused GDP prefill over T tokens in one kernel. Grid: (256, H, 1)
# State and conv history stay in registers across the full token loop.
_GDP_PREFILL_SRC = r"""
  const int h = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);
  const int n_tokens = int(n_tok[0]);
  const int C = H * 704;
  const int GOFF = H * 704;
  const int ROWS = H * 768;
  const int QOFF = 0;
  const int KOFF = H * 128;
  const int VOFF = H * 512;

  threadgroup float sq[128];
  threadgroup float sk[384];
  threadgroup float sv[192];
  threadgroup float red[4 * 256];

  // Per-thread channel mapping: up to 3 channels per thread (704 / 256)
  int ch_c[3];
  float cw[3][4];
  bfloat16_t cs[3][3];
  for (int k = 0; k < 3; ++k) {
    int idx = t + k * 256;
    ch_c[k] = -1;
    if (idx < 704) {
      int c;
      if (idx < 128) c = QOFF + h * 128 + idx;
      else if (idx < 512) c = KOFF + h * 384 + (idx - 128);
      else c = VOFF + h * 192 + (idx - 512);
      ch_c[k] = c;
      for (int tap = 0; tap < 4; ++tap) cw[k][tap] = conv_w[tap * C + c];
      for (int tap = 0; tap < 3; ++tap) cs[k][tap] = conv_state[tap * C + c];
    }
  }

  const int r = t >> 2;
  const int lane4 = t & 3;
  const int cbase = lane4 * 32;
  const int row_off = (h * 64 + r) * 128 + cbase;
  float S[32];
  for (int i = 0; i < 32; ++i) S[i] = state_in[row_off + i];

  float decay_base = float(decay_beta[h]);
  float dtb = dt_bias[h];
  float nea = neg_exp_a[h];
  float lb = lower_bound[0];
  float epsv = eps[0];

  for (int tok = 0; tok < n_tokens; ++tok) {
    const int mbase = tok * ROWS;
    const int dbase = tok * (H * 4);

    for (int k = 0; k < 3; ++k) {
      int idx = t + k * 256;
      if (idx < 704) {
        int c = ch_c[k];
        bfloat16_t raw = mixed[mbase + c];
        float acc = float(cs[k][0]) * cw[k][0]
                  + float(cs[k][1]) * cw[k][1]
                  + float(cs[k][2]) * cw[k][2]
                  + float(raw) * cw[k][3];
        float y = acc / (1.0f + exp(-acc));
        cs[k][0] = cs[k][1];
        cs[k][1] = cs[k][2];
        cs[k][2] = raw;
        float yb = float(bfloat16_t(y));
        if (idx < 128) sq[idx] = yb;
        else if (idx < 512) sk[idx - 128] = yb;
        else sv[idx - 512] = yb;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t < 128) {
      float qv = sq[t];
      red[0 * 256 + t] = qv * qv;
      red[0 * 256 + 128 + t] = 0.0f;
      for (int j = 0; j < 3; ++j) {
        float kv = sk[j * 128 + t];
        red[(j + 1) * 256 + t] = kv * kv;
        red[(j + 1) * 256 + 128 + t] = 0.0f;
      }
    } else {
      for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
      if (t < s) {
        for (int ch = 0; ch < 4; ++ch) red[ch * 256 + t] += red[ch * 256 + t + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < 128) {
      float qsc = rsqrt(red[0 * 256] + 1e-6f) * 0.08838834764831845f;
      sq[t] = float(bfloat16_t(sq[t] * qsc));
      for (int j = 0; j < 3; ++j) {
        float ksc = rsqrt(red[(j + 1) * 256] + 1e-6f);
        sk[j * 128 + t] = float(bfloat16_t(sk[j * 128 + t] * ksc));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float x = float(decay_beta[dbase + h]) + dtb;
    float sp = (x <= 20.0f) ? log(1.0f + exp(x)) : x;
    float g = nea * sp;
    if (g < lb) g = lb;
    float alpha = exp(g);
    float beta[3];
    for (int j = 0; j < 3; ++j) {
      float bl = float(decay_beta[dbase + H + h * 3 + j]);
      beta[j] = 1.0f / (1.0f + exp(-bl));
    }

    for (int i = 0; i < 32; ++i) S[i] *= alpha;
    for (int j = 0; j < 3; ++j) {
      float pd = 0.0f;
      for (int i = 0; i < 32; ++i) pd += S[i] * sk[j * 128 + cbase + i];
      float dot = pd + simd_shuffle_xor(pd, ushort(1));
      dot = dot + simd_shuffle_xor(dot, ushort(2));
      float delta = beta[j] * (sv[j * 64 + r] - dot);
      for (int i = 0; i < 32; ++i) S[i] += delta * sk[j * 128 + cbase + i];
    }
    float po = 0.0f;
    for (int i = 0; i < 32; ++i) po += S[i] * sq[cbase + i];
    float o = po + simd_shuffle_xor(po, ushort(1));
    o = o + simd_shuffle_xor(o, ushort(2));

    {
      float gv = float(mixed[mbase + GOFF + h * 64 + r]);
      float sg = gv / (1.0f + exp(-gv));
      float xo = o * sg;
      red[t] = (lane4 == 0) ? (xo * xo) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float rms = rsqrt(red[0] / 64.0f + epsv);
      if (lane4 == 0) {
        out[tok * (H * 64) + h * 64 + r] = bfloat16_t(xo * rms * float(o_norm_w[h * 64 + r]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 32; ++i) state_out[row_off + i] = S[i];
  for (int k = 0; k < 3; ++k) {
    int idx = t + k * 256;
    if (idx < 704) {
      int c = ch_c[k];
      for (int tap = 0; tap < 3; ++tap) new_conv_state[tap * C + c] = cs[k][tap];
    }
  }
"""

_kernels_cache = {}


def _wide_read_kernel():
    if "wr" not in _kernels_cache:
        _kernels_cache["wr"] = mx.fast.metal_kernel(
            name="wide_read_rmsnorm",
            input_names=["streams", "factor", "norm_w", "eps"],
            output_names=["out"],
            source=_WIDE_READ_SRC,
        )
    return _kernels_cache["wr"]


def _gdp_prefill_kernel():
    if "gdpp" not in _kernels_cache:
        _kernels_cache["gdpp"] = mx.fast.metal_kernel(
            name="gdp_prefill_fused",
            input_names=["mixed", "decay_beta", "conv_state", "conv_w",
                         "neg_exp_a", "dt_bias", "lower_bound", "o_norm_w", "eps",
                         "state_in", "n_tok"],
            output_names=["state_out", "new_conv_state", "out"],
            source=_GDP_PREFILL_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["gdpp"]


def wide_read(streams: mx.array, factor: mx.array, norm_w: mx.array, eps: float) -> mx.array:
    T = streams.shape[0]
    eps_arr = _scalar_f32("eps", eps)
    out = _wide_read_kernel()(
        inputs=[streams, factor, norm_w, eps_arr],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def gdp_prefill(mixed: mx.array, decay_beta: mx.array, conv_state: mx.array,
                conv_w: mx.array, neg_exp_a: mx.array, dt_bias: mx.array,
                lower_bound: mx.array, o_norm_w: mx.array, eps: float,
                state: mx.array, num_heads: int = 24):
    H = int(num_heads)
    T = int(mixed.shape[0])
    eps_arr = _scalar_f32("eps", eps)
    ntok = mx.array([T], dtype=mx.int32)
    state_out, new_conv, out = _gdp_prefill_kernel()(
        inputs=[mixed.reshape(T, -1), decay_beta.reshape(T, -1), conv_state, conv_w,
                neg_exp_a, dt_bias, lower_bound, o_norm_w, eps_arr, state, ntok],
        template=[("H", H)],
        grid=(256, H, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(H, 64, 128), (3, H * 704), (T, H * 64)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    return state_out, new_conv, out


def _make_gdp_prefill_hist_src() -> str:
    src = _GDP_PREFILL_SRC
    # Strip final-only state/conv writes; per-token history is emitted in the loop.
    final = """  for (int i = 0; i < 32; ++i) state_out[row_off + i] = S[i];
  for (int k = 0; k < 3; ++k) {
    int idx = t + k * 256;
    if (idx < 704) {
      int c = ch_c[k];
      for (int tap = 0; tap < 3; ++tap) new_conv_state[tap * C + c] = cs[k][tap];
    }
  }"""
    if final not in src:
        raise RuntimeError("gdp_prefill final-state block not found")
    src = src.replace(final, "", 1)
    anchor2 = """    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

"""
    hist = """    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const long hbase = ((long)tok * H * 64 + h * 64 + r) * 128 + cbase;
      for (int i = 0; i < 32; i += 4) {
        const float4 sv = float4(S[i], S[i + 1], S[i + 2], S[i + 3]);
        *((device float4*)(state_hist + hbase + i)) = sv;
      }
    }
    for (int k = 0; k < 3; ++k) {
      int idx = t + k * 256;
      if (idx < 704) {
        int c = ch_c[k];
        for (int tap = 0; tap < 3; ++tap) {
          conv_hist[((long)tok * 3 + tap) * C + c] = cs[k][tap];
        }
      }
    }
  }

"""
    # Insert per-token history writes at the end of each token iteration.
    if anchor2 not in src:
        raise RuntimeError("gdp_prefill loop anchor not found")
    src = src.replace(anchor2, hist, 1)
    return src


def _gdp_prefill_hist_kernel():
    if "gdpp_hist" not in _kernels_cache:
        _kernels_cache["gdpp_hist"] = mx.fast.metal_kernel(
            name="gdp_prefill_hist",
            input_names=["mixed", "decay_beta", "conv_state", "conv_w",
                         "neg_exp_a", "dt_bias", "lower_bound", "o_norm_w", "eps",
                         "state_in", "n_tok"],
            output_names=["state_hist", "conv_hist", "out"],
            source=_make_gdp_prefill_hist_src(),
            ensure_row_contiguous=True,
        )
    return _kernels_cache["gdpp_hist"]


def gdp_prefill_hist(mixed: mx.array, decay_beta: mx.array, conv_state: mx.array,
                     conv_w: mx.array, neg_exp_a: mx.array, dt_bias: mx.array,
                     lower_bound: mx.array, o_norm_w: mx.array, eps: float,
                     state: mx.array, num_heads: int = 24):
    """GDP prefill that also returns per-token state/conv snapshots for verify rollback."""
    H = int(num_heads)
    T = int(mixed.shape[0])
    eps_arr = _scalar_f32("eps", eps)
    ntok = mx.array([T], dtype=mx.int32)
    state_hist, conv_hist, out = _gdp_prefill_hist_kernel()(
        inputs=[mixed.reshape(T, -1), decay_beta.reshape(T, -1), conv_state, conv_w,
                neg_exp_a, dt_bias, lower_bound, o_norm_w, eps_arr, state, ntok],
        template=[("H", H)],
        grid=(256, H, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, H, 64, 128), (T, 3, H * 704), (T, H * 64)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16],
    )
    return state_hist, conv_hist, out


# ---------------------------------------------------------------------------
# Fused MoE router top-k (sigmoid + bias-space top-k + renorm * scale)
# ---------------------------------------------------------------------------

_ROUTER_TOPK_SRC = r"""
  const int row = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);
  const int lane = t & 31;
  const int warp = t >> 5;
  threadgroup float sig[512];
  threadgroup float red_v[4];
  threadgroup int red_i[4];
  threadgroup int sel_idx[1];
  int ki[4];
  float kv[4];
  for (int j = 0; j < 4; ++j) {
    const int i = t + j * 128;
    const float x = logits[row * 512 + i];
    const float s = 1.0f / (1.0f + exp(-x));
    sig[i] = s;
    ki[j] = i;
    kv[j] = s + bias[i];
  }
  int ids[10];
  float vals[10];
  float wsum = 0.0f;
  for (int k = 0; k < 10; ++k) {
    float best = -1e30f;
    int bidx = 0;
    for (int j = 0; j < 4; ++j) {
      if (kv[j] > best) { best = kv[j]; bidx = ki[j]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(best, ushort(off));
      const int oi = simd_shuffle_xor(bidx, ushort(off));
      if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { red_v[warp] = best; red_i[warp] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float bv = red_v[0];
      int bi = red_i[0];
      for (int w = 1; w < 4; ++w) {
        if (red_v[w] > bv || (red_v[w] == bv && red_i[w] < bi)) {
          bv = red_v[w]; bi = red_i[w];
        }
      }
      sel_idx[0] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int si = sel_idx[0];
    for (int j = 0; j < 4; ++j) if (ki[j] == si) kv[j] = -1e30f;
    if (t == 0) {
      ids[k] = si;
      vals[k] = sig[si];
      wsum += vals[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    const float inv = scale[0] / (wsum + 1e-20f);
    for (int k = 0; k < 10; ++k) {
      out_ids[row * 10 + k] = ids[k];
      out_w[row * 10 + k] = vals[k] * inv;
    }
  }
"""


def _router_topk_kernel():
    if "router" not in _kernels_cache:
        _kernels_cache["router"] = mx.fast.metal_kernel(
            name="moe_router_topk",
            input_names=["logits", "bias", "scale"],
            output_names=["out_ids", "out_w"],
            source=_ROUTER_TOPK_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["router"]


def router_topk(logits: mx.array, bias: mx.array, scale: float):
    T = int(logits.shape[0])
    scale_arr = _scalar_f32("scale", scale)
    out_ids, out_w = _router_topk_kernel()(
        inputs=[logits, bias, scale_arr],
        grid=(128, T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 10), (T, 10)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return out_ids, out_w

# ---------------------------------------------------------------------------
# Fused clamped squared-ReLU activations (dense/shared and routed MoE)
# ---------------------------------------------------------------------------

_CLAMP_RELU2_DENSE_SRC = r"""
  const int i = int(thread_position_in_grid.x);
  const float c_lim = clamp[0];
  const float xf = float(inp[i]);
  const float c = c_lim * metal::precise::tanh(xf * (1.0f / c_lim));
  const float r = c > 0.0f ? c : 0.0f;
  out[i] = bfloat16_t(r * r);
"""

_CLAMP_RELU2_MOE_SRC = r"""
  const int i = int(thread_position_in_grid.x);
  const float c_lim = clamp[0];
  const float xf = float(inp[i]);
  const float c = c_lim * metal::precise::tanh(xf * (1.0f / c_lim));
  const float cb = float(bfloat16_t(c));
  const float r = cb > 0.0f ? cb : 0.0f;
  out[i] = bfloat16_t(r * r);
"""


def _clamp_relu2_dense_kernel():
    if "cr2d" not in _kernels_cache:
        _kernels_cache["cr2d"] = mx.fast.metal_kernel(
            name="clamped_relu2_dense",
            input_names=["inp", "clamp"],
            output_names=["out"],
            source=_CLAMP_RELU2_DENSE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["cr2d"]


def _clamp_relu2_moe_kernel():
    if "cr2m" not in _kernels_cache:
        _kernels_cache["cr2m"] = mx.fast.metal_kernel(
            name="clamped_relu2_moe",
            input_names=["inp", "clamp"],
            output_names=["out"],
            source=_CLAMP_RELU2_MOE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["cr2m"]


def clamped_relu2_dense(x: mx.array, clamp: float = 16.0) -> mx.array:
    total = int(x.size)
    clamp_arr = _scalar_f32("clamp", clamp)
    out = _clamp_relu2_dense_kernel()(
        inputs=[x, clamp_arr],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def clamped_relu2_moe(x: mx.array, clamp: float = 16.0) -> mx.array:
    total = int(x.size)
    clamp_arr = _scalar_f32("clamp", clamp)
    out = _clamp_relu2_moe_kernel()(
        inputs=[x, clamp_arr],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Fused wide-residual write + next read(s) + RMSNorm
# ---------------------------------------------------------------------------

# 1024 threads per row (one threadgroup) process 3 columns each in registers.
_WIDE_WR_SRC_1 = r"""
  // __MLX_WAIT_FUSION__
  const int row = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);
  threadgroup float red[32];
  float mv[3];
  float acc = 0.0f;
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int c = t + j * 1024;
    const float u = float(update[row * 3072 + c]);
    float m = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
      const long idx = (long)row * 9216 + (long)c * 3 + k;
      const float y = float(streams[idx]) * retention[k] + u * wg[k];
      const bfloat16_t yb = bfloat16_t(y);
      out_streams[idx] = yb;
      m += float(yb) * factor[k];
    }
    const float mb = float(bfloat16_t(m));
    mv[j] = mb;
    acc += mb * mb;
  }
  float p = simd_sum(acc);
  if ((t & 31) == 0) red[t >> 5] = p;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32) {
    float v = simd_sum(red[t]);
    if (t == 0) red[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = rsqrt(red[0] / 3072.0f + eps[0]);
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int c = t + j * 1024;
    out_read[row * 3072 + c] = bfloat16_t(mv[j] * scale * float(norm_w[c]));
  }
"""

_WIDE_WR_SRC_2 = r"""
  // __MLX_WAIT_FUSION__
  const int row = int(threadgroup_position_in_grid.y);
  const int t = int(thread_index_in_threadgroup);
  threadgroup float red1[32];
  threadgroup float red2[32];
  float m1v[3];
  float m2v[3];
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int c = t + j * 1024;
    const float u = float(update[row * 3072 + c]);
    float m1 = 0.0f;
    float m2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
      const long idx = (long)row * 9216 + (long)c * 3 + k;
      const float y = float(streams[idx]) * retention[k] + u * wg[k];
      const bfloat16_t yb = bfloat16_t(y);
      out_streams[idx] = yb;
      const float yf = float(yb);
      m1 += yf * factor1[k];
      m2 += yf * factor2[k];
    }
    const float b1 = float(bfloat16_t(m1));
    const float b2 = float(bfloat16_t(m2));
    m1v[j] = b1;
    m2v[j] = b2;
    acc1 += b1 * b1;
    acc2 += b2 * b2;
  }
  float p1 = simd_sum(acc1);
  float p2 = simd_sum(acc2);
  if ((t & 31) == 0) { red1[t >> 5] = p1; red2[t >> 5] = p2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32) {
    float v1 = simd_sum(red1[t]);
    float v2 = simd_sum(red2[t]);
    if (t == 0) { red1[0] = v1; red2[0] = v2; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale1 = rsqrt(red1[0] / 3072.0f + eps[0]);
  const float scale2 = rsqrt(red2[0] / 3072.0f + eps[0]);
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int c = t + j * 1024;
    out_read1[row * 3072 + c] = bfloat16_t(m1v[j] * scale1 * float(norm1[c]));
    out_read2[row * 3072 + c] = bfloat16_t(m2v[j] * scale2 * float(norm2[c]));
  }
"""


def _wide_wr1_kernel():
    if "wwr1" not in _kernels_cache:
        _kernels_cache["wwr1"] = mx.fast.metal_kernel(
            name="wide_write_read1",
            input_names=["streams", "update", "wg", "retention",
                         "factor", "norm_w", "eps"],
            output_names=["out_streams", "out_read"],
            source=_WIDE_WR_SRC_1,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["wwr1"]


def _wide_wr2_kernel():
    if "wwr2" not in _kernels_cache:
        _kernels_cache["wwr2"] = mx.fast.metal_kernel(
            name="wide_write_read2",
            input_names=["streams", "update", "wg", "retention",
                         "factor1", "norm1", "factor2", "norm2", "eps"],
            output_names=["out_streams", "out_read1", "out_read2"],
            source=_WIDE_WR_SRC_2,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["wwr2"]


def wide_write_read1(streams: mx.array, update: mx.array, wg: mx.array,
                     retention: mx.array, factor: mx.array, norm_w: mx.array,
                     eps: float):
    T = streams.shape[0]
    eps_arr = _scalar_f32("eps", eps)
    out_streams, out_read = _wide_wr1_kernel()(
        inputs=[streams, update, wg, retention, factor, norm_w, eps_arr],
        grid=(1024, T, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(T, 3072, 3), (T, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return out_streams, out_read


def wide_write_read2(streams: mx.array, update: mx.array, wg: mx.array,
                     retention: mx.array, factor1: mx.array, norm1: mx.array,
                     factor2: mx.array, norm2: mx.array, eps: float):
    T = streams.shape[0]
    eps_arr = _scalar_f32("eps", eps)
    out_streams, out_read1, out_read2 = _wide_wr2_kernel()(
        inputs=[streams, update, wg, retention,
                factor1, norm1, factor2, norm2, eps_arr],
        grid=(1024, T, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(T, 3072, 3), (T, 3072), (T, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return out_streams, out_read1, out_read2


# ---------------------------------------------------------------------------
# Wide-residual write + next read(s) fused with MoE output add (routed + shared)
# ---------------------------------------------------------------------------
def _make_wide_sum_src(src: str) -> str:
    old = "    const float u = float(update[row * 3072 + c]);\n"
    new = ("    const float u = float(bfloat16_t(float(update[row * 3072 + c])\n"
           "                                    + float(update2[row * 3072 + c])));\n")
    if old not in src:
        raise RuntimeError("missing wide update line")
    return src.replace(old, new, 1)


_WIDE_WR_SUM_SRC_1 = _make_wide_sum_src(_WIDE_WR_SRC_1)
_WIDE_WR_SUM_SRC_2 = _make_wide_sum_src(_WIDE_WR_SRC_2)


def _wide_wr1_sum_kernel():
    key = "wwr1s_f" if _WAIT_FUSION_ENABLED else "wwr1s"
    if key not in _kernels_cache:
        _kernels_cache[key] = mx.fast.metal_kernel(
            name="wide_write_read1_sum",
            input_names=["streams", "update", "update2", "wg", "retention",
                         "factor", "norm_w", "eps"],
            output_names=["out_streams", "out_read"],
            source=_wait_fused_src(_WIDE_WR_SUM_SRC_1),
            ensure_row_contiguous=True,
        )
    return _kernels_cache[key]


def _wide_wr2_sum_kernel():
    key = "wwr2s_f" if _WAIT_FUSION_ENABLED else "wwr2s"
    if key not in _kernels_cache:
        _kernels_cache[key] = mx.fast.metal_kernel(
            name="wide_write_read2_sum",
            input_names=["streams", "update", "update2", "wg", "retention",
                         "factor1", "norm1", "factor2", "norm2", "eps"],
            output_names=["out_streams", "out_read1", "out_read2"],
            source=_wait_fused_src(_WIDE_WR_SUM_SRC_2),
            ensure_row_contiguous=True,
        )
    return _kernels_cache[key]


def wide_write_read1_sum(streams: mx.array, update: mx.array, update2: mx.array,
                         wg: mx.array, retention: mx.array, factor: mx.array,
                         norm_w: mx.array, eps: float):
    T = streams.shape[0]
    eps_arr = _scalar_f32("eps", eps)
    out_streams, out_read = _wide_wr1_sum_kernel()(
        inputs=[streams, update, update2, wg, retention, factor, norm_w, eps_arr],
        grid=(1024, T, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(T, 3072, 3), (T, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return out_streams, out_read


def wide_write_read2_sum(streams: mx.array, update: mx.array, update2: mx.array,
                         wg: mx.array, retention: mx.array,
                         factor1: mx.array, norm1: mx.array,
                         factor2: mx.array, norm2: mx.array, eps: float):
    T = streams.shape[0]
    eps_arr = _scalar_f32("eps", eps)
    out_streams, out_read1, out_read2 = _wide_wr2_sum_kernel()(
        inputs=[streams, update, update2, wg, retention,
                factor1, norm1, factor2, norm2, eps_arr],
        grid=(1024, T, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(T, 3072, 3), (T, 3072), (T, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return out_streams, out_read1, out_read2


# ---------------------------------------------------------------------------
# Custom MXFP8 GEMV for T=1 decode (warp per row, 64 threads/group)
# ---------------------------------------------------------------------------
_MXFP8_GEMV_DECODE_SRC = r'''
  const int row = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int K = KVAL;
  const long wbase = (long)row * (K / 4);
  const long sbase = (long)row * (K / 32);
  threadgroup float sh[8];
  float acc = 0.0f;
  for (int base = tid * 8; base < K; base += 64 * 8) {
    const int wordoff = base >> 2;
    const uint32_t w0 = q[wbase + wordoff];
    const uint32_t w1 = q[wbase + wordoff + 1];
    const uint8_t sb = s[sbase + (base >> 5)];
    const float scale = (sb == 0) ? as_type<float>(0x400000u)
        : (sb == 0xFF ? as_type<float>(0x7FC00000u)
                      : as_type<float>(uint32_t(sb) << 23));
    float a = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t word = (k < 4) ? w0 : w1;
      const uint32_t b = (word >> ((k & 3) * 8)) & 0xFFu;
      const uint16_t v = (uint16_t)(b & 127u);
      const uint16_t sign_bit = ((uint16_t)((b >> 7) & 1u)) << 15;
      const uint16_t u = (uint16_t)((v << 7) | (((v + 1) >> 7) << 14) | sign_bit);
      const half h = as_type<half>(u);
      a += float(x[base + k]) * (float(h) * 256.0f);
    }
    acc += a * scale;
  }
  acc = simd_sum(acc);
  if (lane == 0) sh[warp] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 2; ++i) total += sh[i];
    out[row] = bfloat16_t(total);
  }
'''


def _mxfp8_gemv_decode_kernel():
    if "mxgv" not in _kernels_cache:
        _kernels_cache["mxgv"] = mx.fast.metal_kernel(
            name="mxfp8_gemv_decode",
            input_names=["x", "q", "s"],
            output_names=["out"],
            source=_MXFP8_GEMV_DECODE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["mxgv"]


def mxfp8_gemv_decode(x: mx.array, q: mx.array, s: mx.array) -> mx.array:
    # T=1 MXFP8 GEMV (x [1,K], q [N,K/4] uint32, s [N,K/32] uint8).
    K = int(x.shape[1])
    N = int(q.shape[0])
    out = _mxfp8_gemv_decode_kernel()(
        inputs=[x.reshape(-1), q, s],
        template=[("KVAL", K)],
        grid=(N * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# Fused MXFP8 GEMV + dense clamped-ReLU² activation (for shared expert w1)
_MXFP8_GEMV_DECODE_ACT_SRC = _MXFP8_GEMV_DECODE_SRC.replace(
    """  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 2; ++i) total += sh[i];
    out[row] = bfloat16_t(total);
  }""",
    """  if (tid == 0) {
    float total = 0.0f;
    for (int i = 0; i < 2; ++i) total += sh[i];
    const float c_lim = clamp[0];
    const float c = c_lim * metal::precise::tanh(total * (1.0f / c_lim));
    const float rr = c > 0.0f ? c : 0.0f;
    out[row] = bfloat16_t(rr * rr);
  }""",
    1,
)


def _mxfp8_gemv_decode_act_kernel():
    if "mxgv_act" not in _kernels_cache:
        _kernels_cache["mxgv_act"] = mx.fast.metal_kernel(
            name="mxfp8_gemv_decode_act",
            input_names=["x", "q", "s", "clamp"],
            output_names=["out"],
            source=_MXFP8_GEMV_DECODE_ACT_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["mxgv_act"]


def mxfp8_gemv_decode_act(x: mx.array, q: mx.array, s: mx.array,
                          clamp: float = 16.0) -> mx.array:
    Kdim = int(x.shape[1])
    N = int(q.shape[0])
    out = _mxfp8_gemv_decode_act_kernel()(
        inputs=[x.reshape(-1), q, s, _scalar_f32("clamp", clamp)],
        template=[("KVAL", Kdim)],
        grid=(N * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# BF16 GEMV decode (T=1): one warp per output row, vectorized 8xBF16 loads
# ---------------------------------------------------------------------------
_BF16_GEMV_DECODE_SRC = r"""
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int row = int(threadgroup_position_in_grid.x);
  const int K = KVAL;
  if (row >= NVAL) return;
  const device bfloat16_t* wrow = w + (long)row * K;
  float acc = 0.0f;
  for (int base = lane * 8; base < K; base += 256) {
    const uint4 x4 = *(const device uint4*)(x + base);
    const uint4 w4 = *(const device uint4*)(wrow + base);
    const uint32_t xs[4] = {x4.x, x4.y, x4.z, x4.w};
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float xlo = as_type<float>(xs[u] << 16);
      const float xhi = as_type<float>(xs[u] & 0xFFFF0000u);
      const float wlo = as_type<float>(ws[u] << 16);
      const float whi = as_type<float>(ws[u] & 0xFFFF0000u);
      acc += xlo * wlo;
      acc += xhi * whi;
    }
  }
  acc = simd_sum(acc);
  if (lane == 0) out[row] = bfloat16_t(acc);
"""


def _bf16_gemv_decode_kernel():
    if "bfgv" not in _kernels_cache:
        _kernels_cache["bfgv"] = mx.fast.metal_kernel(
            name="bf16_gemv_decode",
            input_names=["x", "w"],
            output_names=["out"],
            source=_BF16_GEMV_DECODE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["bfgv"]


def bf16_gemv_decode(x: mx.array, w: mx.array) -> mx.array:
    """T=1 BF16 GEMV: x [1,K] @ w [N,K].T -> [1,N] BF16.

    Uses one warp per output row with 16-byte vector loads; K must be a
    multiple of 8 (all target shapes are multiples of 256). Bit-exact with
    MX matmul on the model's gate projection path.
    """
    Kdim = int(x.shape[1])
    N = int(w.shape[0])
    if Kdim % 8 != 0:
        return mx.matmul(x, w.T)
    out = _bf16_gemv_decode_kernel()(
        inputs=[x.reshape(-1), w],
        template=[("KVAL", Kdim), ("NVAL", N)],
        grid=(N * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Fused MoE expert decode (T=1): MXFP4 w1 GEMV + activation + weighted w2 GEMV
# ---------------------------------------------------------------------------

_MOE_W1_DECODE_SRC = r"""
  const int gid = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int sg = tid >> 5;
  const int row0 = gid * 4 + sg * 2;
  const int e = row0 / EL;
  const int n0 = row0 - e * EL;
  const int expert = ids[e];
  const long row_base = (long)expert * EL + n0;

  float acc[2] = {0.0f, 0.0f};
  float xv[8];

  for (int b = 0; b < 3; ++b) {
    const int xbase = b * 256 + lane * 8;
    const uint4 x4 = *(const device uint4*)(x_in + xbase);
    const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      xv[u * 2] = as_type<float>(xw[u] << 16);
      xv[u * 2 + 1] = as_type<float>(xw[u] & 0xFFFF0000u);
    }
    const int wi = b * 32 + lane;
    const int si = wi >> 2;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const long row_index = row_base + r;
      const uint32_t w = w1_q[row_index * 96 + wi];
      const uint8_t sb = w1_s[row_index * 24 + si];
      const float scale = (sb == 0) ? as_type<float>(0x400000u)
          : (sb == 0xFF ? as_type<float>(0x7FC00000u)
                        : as_type<float>(uint32_t(sb) << 23));
      half2 v0 = as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
      half2 v1 = as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8));
      half2 v2 = as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4));
      half2 v3 = as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u));
      float dot = xv[0] * float(v0.x) + xv[4] * float(v0.y)
                + xv[1] * float(v1.x) + xv[5] * float(v1.y)
                + xv[2] * float(v2.x) + xv[6] * float(v2.y)
                + xv[3] * float(v3.x) + xv[7] * float(v3.y);
      acc[r] += dot * (scale * 16384.0f);
    }
  }

  const float c_lim = clamp[0];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = simd_sum(acc[r]);
    if (lane == 0) {
      const float c = c_lim * metal::precise::tanh(a * (1.0f / c_lim));
      const float cb = float(bfloat16_t(c));
      const float rr = cb > 0.0f ? cb : 0.0f;
      tmp[row0 + r] = bfloat16_t(rr * rr);
    }
  }
"""

_MOE_W2_DECODE_SRC = r"""
  const int gid = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int k = tid >> 5;
  const int d0 = gid * 4;
  const int expert = ids[k];
  const float wts_k = wts[k];

  threadgroup float partial[4][10];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float xv[16];
  const int n_blocks = EL / 512;
  const long row_base = (long)expert * 768 + d0;

  for (int b = 0; b < n_blocks; ++b) {
    const int xbase = k * EL + b * 512 + lane * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) xv[j] = float(tmp[xbase + j]);
    const int wi_base = b * 64 + lane * 2;
    const int si = b * 16 + (lane >> 1);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const long row_index = row_base + r;
      const uint32_t w0 = w2_q[row_index * P2 + wi_base];
      const uint32_t w1 = w2_q[row_index * P2 + wi_base + 1];
      const uint8_t sb = w2_s[row_index * G2 + si];
      const float scale = (sb == 0) ? as_type<float>(0x400000u)
          : (sb == 0xFF ? as_type<float>(0x7FC00000u)
                        : as_type<float>(uint32_t(sb) << 23));
      const half2 a0 = as_type<half2>(((w0 & 0x00070007u) << 9) | ((w0 & 0x00080008u) << 12));
      const half2 a1 = as_type<half2>(((w0 & 0x00700070u) << 5) | ((w0 & 0x00800080u) << 8));
      const half2 a2 = as_type<half2>(((w0 & 0x07000700u) << 1) | ((w0 & 0x08000800u) << 4));
      const half2 a3 = as_type<half2>(((w0 & 0x70007000u) >> 3) | (w0 & 0x80008000u));
      const half2 b0 = as_type<half2>(((w1 & 0x00070007u) << 9) | ((w1 & 0x00080008u) << 12));
      const half2 b1 = as_type<half2>(((w1 & 0x00700070u) << 5) | ((w1 & 0x00800080u) << 8));
      const half2 b2 = as_type<half2>(((w1 & 0x07000700u) << 1) | ((w1 & 0x08000800u) << 4));
      const half2 b3 = as_type<half2>(((w1 & 0x70007000u) >> 3) | (w1 & 0x80008000u));
      float dot = 0.0f;
      dot += xv[0] * (float(a0.x) * 16384.0f);
      dot += xv[1] * (float(a1.x) * 16384.0f);
      dot += xv[2] * (float(a2.x) * 16384.0f);
      dot += xv[3] * (float(a3.x) * 16384.0f);
      dot += xv[4] * (float(a0.y) * 16384.0f);
      dot += xv[5] * (float(a1.y) * 16384.0f);
      dot += xv[6] * (float(a2.y) * 16384.0f);
      dot += xv[7] * (float(a3.y) * 16384.0f);
      dot += xv[8] * (float(b0.x) * 16384.0f);
      dot += xv[9] * (float(b1.x) * 16384.0f);
      dot += xv[10] * (float(b2.x) * 16384.0f);
      dot += xv[11] * (float(b3.x) * 16384.0f);
      dot += xv[12] * (float(b0.y) * 16384.0f);
      dot += xv[13] * (float(b1.y) * 16384.0f);
      dot += xv[14] * (float(b2.y) * 16384.0f);
      dot += xv[15] * (float(b3.y) * 16384.0f);
      acc[r] += dot * scale;
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float a = simd_sum(acc[r]);
    if (lane == 0) partial[r][k] = wts_k * a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 4) {
    float s = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 10; ++kk) s += partial[tid][kk];
    out[d0 + tid] = bfloat16_t(s);
  }
"""


def _moe_w1_decode_kernel():
    if "moew1" not in _kernels_cache:
        _kernels_cache["moew1"] = mx.fast.metal_kernel(
            name="moe_w1_decode",
            input_names=["x_in", "ids", "w1_q", "w1_s", "clamp"],
            output_names=["tmp"],
            source=_MOE_W1_DECODE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["moew1"]


def _moe_w2_decode_kernel():
    if "moew2" not in _kernels_cache:
        _kernels_cache["moew2"] = mx.fast.metal_kernel(
            name="moe_w2_decode",
            input_names=["tmp", "ids", "wts", "w2_q", "w2_s"],
            output_names=["out"],
            source=_MOE_W2_DECODE_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["moew2"]


def moe_experts_decode(x_latent: mx.array, ids: mx.array, wts: mx.array,
                       w1_q: mx.array, w1_s: mx.array,
                       w2_q: mx.array, w2_s: mx.array,
                       clamp: float = 16.0) -> mx.array:
    """Fused T=1 MoE expert path: w1 MXFP4 GEMV -> activation -> w2 -> weighted sum."""
    EL = int(w1_q.shape[1])
    K2_packed = int(w2_q.shape[2])
    S2_groups = int(w2_s.shape[2])
    ids_flat = ids.reshape(-1).astype(mx.int32)
    wts_flat = wts.reshape(-1).astype(mx.float32)
    x_flat = x_latent.reshape(-1)
    clamp_arr = _scalar_f32("clamp", clamp)
    tmp = _moe_w1_decode_kernel()(
        inputs=[x_flat, ids_flat, w1_q, w1_s, clamp_arr],
        template=[("EL", EL)],
        grid=((10 * EL // 4) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(10, EL)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out = _moe_w2_decode_kernel()(
        inputs=[tmp, ids_flat, wts_flat, w2_q, w2_s],
        template=[("EL", EL), ("P2", K2_packed), ("G2", S2_groups)],
        grid=(192 * 320, 1, 1),
        threadgroup=(320, 1, 1),
        output_shapes=[(1, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Fused MoE expert decode (batched B>=2): IDs are flattened [B*10]
# ---------------------------------------------------------------------------

_MOE_W1_DECODE_BATCHED_SRC = r"""
  const int gid = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int sg = tid >> 5;
  const int row0 = gid * 4 + sg * 2;
  const int assignment = row0 / EL;
  const int n0 = row0 - assignment * EL;
  const int token = assignment / 10;
  const int expert = ids[assignment];
  const long row_base = (long)expert * EL + n0;
  const int xoff = token * 768;

  float acc[2] = {0.0f, 0.0f};
  float xv[8];

  for (int b = 0; b < 3; ++b) {
    const int xbase = xoff + b * 256 + lane * 8;
    const uint4 x4 = *(const device uint4*)(x_in + xbase);
    const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      xv[u * 2] = as_type<float>(xw[u] << 16);
      xv[u * 2 + 1] = as_type<float>(xw[u] & 0xFFFF0000u);
    }
    const int wi = b * 32 + lane;
    const int si = wi >> 2;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const long row_index = row_base + r;
      const uint32_t w = w1_q[row_index * 96 + wi];
      const uint8_t sb = w1_s[row_index * 24 + si];
      const float scale = (sb == 0) ? as_type<float>(0x400000u)
          : (sb == 0xFF ? as_type<float>(0x7FC00000u)
                        : as_type<float>(uint32_t(sb) << 23));
      half2 v0 = as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12));
      half2 v1 = as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8));
      half2 v2 = as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4));
      half2 v3 = as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u));
      float dot = xv[0] * float(v0.x) + xv[4] * float(v0.y)
                + xv[1] * float(v1.x) + xv[5] * float(v1.y)
                + xv[2] * float(v2.x) + xv[6] * float(v2.y)
                + xv[3] * float(v3.x) + xv[7] * float(v3.y);
      acc[r] += dot * (scale * 16384.0f);
    }
  }

  const float c_lim = clamp[0];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = simd_sum(acc[r]);
    if (lane == 0) {
      const float c = c_lim * metal::precise::tanh(a * (1.0f / c_lim));
      const float cb = float(bfloat16_t(c));
      const float rr = cb > 0.0f ? cb : 0.0f;
      tmp[row0 + r] = bfloat16_t(rr * rr);
    }
  }
"""

_MOE_W2_DECODE_BATCHED_SRC = r"""
  const int gid = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int k = tid >> 5;
  const int token = gid / 192;
  const int d0 = (gid - token * 192) * 4;
  const int idx = token * 10 + k;
  const int expert = ids[idx];
  const float wts_k = wts[idx];

  threadgroup float partial[4][10];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float xv[16];
  const int n_blocks = EL / 512;
  const long row_base = (long)expert * 768 + d0;
  const int tmp_row = idx * EL;

  for (int b = 0; b < n_blocks; ++b) {
    const int xbase = tmp_row + b * 512 + lane * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) xv[j] = float(tmp[xbase + j]);
    const int wi_base = b * 64 + lane * 2;
    const int si = b * 16 + (lane >> 1);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const long row_index = row_base + r;
      const uint32_t w0 = w2_q[row_index * P2 + wi_base];
      const uint32_t w1 = w2_q[row_index * P2 + wi_base + 1];
      const uint8_t sb = w2_s[row_index * G2 + si];
      const float scale = (sb == 0) ? as_type<float>(0x400000u)
          : (sb == 0xFF ? as_type<float>(0x7FC00000u)
                        : as_type<float>(uint32_t(sb) << 23));
      const half2 a0 = as_type<half2>(((w0 & 0x00070007u) << 9) | ((w0 & 0x00080008u) << 12));
      const half2 a1 = as_type<half2>(((w0 & 0x00700070u) << 5) | ((w0 & 0x00800080u) << 8));
      const half2 a2 = as_type<half2>(((w0 & 0x07000700u) << 1) | ((w0 & 0x08000800u) << 4));
      const half2 a3 = as_type<half2>(((w0 & 0x70007000u) >> 3) | (w0 & 0x80008000u));
      const half2 b0 = as_type<half2>(((w1 & 0x00070007u) << 9) | ((w1 & 0x00080008u) << 12));
      const half2 b1 = as_type<half2>(((w1 & 0x00700070u) << 5) | ((w1 & 0x00800080u) << 8));
      const half2 b2 = as_type<half2>(((w1 & 0x07000700u) << 1) | ((w1 & 0x08000800u) << 4));
      const half2 b3 = as_type<half2>(((w1 & 0x70007000u) >> 3) | (w1 & 0x80008000u));
      float dot = 0.0f;
      dot += xv[0] * (float(a0.x) * 16384.0f);
      dot += xv[1] * (float(a1.x) * 16384.0f);
      dot += xv[2] * (float(a2.x) * 16384.0f);
      dot += xv[3] * (float(a3.x) * 16384.0f);
      dot += xv[4] * (float(a0.y) * 16384.0f);
      dot += xv[5] * (float(a1.y) * 16384.0f);
      dot += xv[6] * (float(a2.y) * 16384.0f);
      dot += xv[7] * (float(a3.y) * 16384.0f);
      dot += xv[8] * (float(b0.x) * 16384.0f);
      dot += xv[9] * (float(b1.x) * 16384.0f);
      dot += xv[10] * (float(b2.x) * 16384.0f);
      dot += xv[11] * (float(b3.x) * 16384.0f);
      dot += xv[12] * (float(b0.y) * 16384.0f);
      dot += xv[13] * (float(b1.y) * 16384.0f);
      dot += xv[14] * (float(b2.y) * 16384.0f);
      dot += xv[15] * (float(b3.y) * 16384.0f);
      acc[r] += dot * scale;
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float a = simd_sum(acc[r]);
    if (lane == 0) partial[r][k] = wts_k * a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 4) {
    float s = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 10; ++kk) s += partial[tid][kk];
    out[token * 768 + d0 + tid] = bfloat16_t(s);
  }
"""


def _moe_w1_decode_batched_kernel():
    if "moew1b" not in _kernels_cache:
        _kernels_cache["moew1b"] = mx.fast.metal_kernel(
            name="moe_w1_decode_batched",
            input_names=["x_in", "ids", "w1_q", "w1_s", "clamp"],
            output_names=["tmp"],
            source=_MOE_W1_DECODE_BATCHED_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["moew1b"]


def _moe_w2_decode_batched_kernel():
    if "moew2b" not in _kernels_cache:
        _kernels_cache["moew2b"] = mx.fast.metal_kernel(
            name="moe_w2_decode_batched",
            input_names=["tmp", "ids", "wts", "w2_q", "w2_s"],
            output_names=["out"],
            source=_MOE_W2_DECODE_BATCHED_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["moew2b"]


def moe_experts_decode_batched(x_latent: mx.array, ids: mx.array, wts: mx.array,
                               w1_q: mx.array, w1_s: mx.array,
                               w2_q: mx.array, w2_s: mx.array,
                               clamp: float = 16.0) -> mx.array:
    """Fused batched MoE expert path for B=2..8 (ids/wts shapes [B,10])."""
    B = int(ids.shape[0])
    EL = int(w1_q.shape[1])
    K2_packed = int(w2_q.shape[2])
    S2_groups = int(w2_s.shape[2])
    ids_flat = ids.reshape(-1).astype(mx.int32)
    wts_flat = wts.reshape(-1).astype(mx.float32)
    x_flat = x_latent.reshape(-1)
    clamp_arr = _scalar_f32("clamp", clamp)
    tmp = _moe_w1_decode_batched_kernel()(
        inputs=[x_flat, ids_flat, w1_q, w1_s, clamp_arr],
        template=[("EL", EL)],
        grid=((B * 10 * EL // 4) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(B * 10, EL)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out = _moe_w2_decode_batched_kernel()(
        inputs=[tmp, ids_flat, wts_flat, w2_q, w2_s],
        template=[("EL", EL), ("P2", K2_packed), ("G2", S2_groups)],
        grid=(B * 192 * 320, 1, 1),
        threadgroup=(320, 1, 1),
        output_shapes=[(B, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# T=1 sparse DSA indexer keys + cooperative radix top-k selection
# ---------------------------------------------------------------------------
_DSA_INDEXER_KEYS_SRC = r"""
  const int tg = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  threadgroup float sq[512];
  for (int i = tid; i < 512; i += 256) sq[i] = float(q_idx[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float qv[4][4];
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) qv[h][j] = sq[h * 128 + lane * 4 + j];
  }

  const int gwarp = tg * 8 + warp;
  const int row0 = gwarp * RPVAL;
  const int limit = n_keys[0];
  #pragma unroll
  for (int rr = 0; rr < RPVAL; ++rr) {
    const int row = row0 + rr;
    if (row >= limit) break;
    const device uint2* prow =
        (const device uint2*)(idx_k + (long)row * 128 + lane * 4);
    const uint2 packed = *prow;
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    const float x0 = as_type<float>((w0 & 0xFFFFu) << 16);
    const float x1 = as_type<float>(w0 & 0xFFFF0000u);
    const float x2 = as_type<float>((w1 & 0xFFFFu) << 16);
    const float x3 = as_type<float>(w1 & 0xFFFF0000u);

    float p0 = x0 * qv[0][0] + x1 * qv[0][1] + x2 * qv[0][2] + x3 * qv[0][3];
    float p1 = x0 * qv[1][0] + x1 * qv[1][1] + x2 * qv[1][2] + x3 * qv[1][3];
    float p2 = x0 * qv[2][0] + x1 * qv[2][1] + x2 * qv[2][2] + x3 * qv[2][3];
    float p3 = x0 * qv[3][0] + x1 * qv[3][1] + x2 * qv[3][2] + x3 * qv[3][3];
    p0 = simd_sum(p0);
    p1 = simd_sum(p1);
    p2 = simd_sum(p2);
    p3 = simd_sum(p3);
    if (lane == 0) {
      // Match the BF16 matmul -> F32 cast score path of the reference graph.
      const float d0 = max(float(bfloat16_t(p0)), 0.0f);
      const float d1 = max(float(bfloat16_t(p1)), 0.0f);
      const float d2 = max(float(bfloat16_t(p2)), 0.0f);
      const float d3 = max(float(bfloat16_t(p3)), 0.0f);
      const float score = d0 * weights[0] + d1 * weights[1]
                        + d2 * weights[2] + d3 * weights[3];
      const uint32_t bits = as_type<uint32_t>(score);
      out[row] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }
  }
"""


def _dsa_indexer_keys_kernel():
    if "dsa_idx_keys" not in _kernels_cache:
        _kernels_cache["dsa_idx_keys"] = mx.fast.metal_kernel(
            name="dsa_indexer_keys_t1",
            input_names=["q_idx", "idx_k", "weights", "n_keys"],
            output_names=["out"],
            source=_DSA_INDEXER_KEYS_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["dsa_idx_keys"]


def dsa_indexer_keys_t1(q_idx: mx.array, idx_k: mx.array,
                        weights: mx.array, n_keys: int,
                        rows_per_warp: int = 8) -> mx.array:
    """T=1 indexer sortable score keys over the first n_keys cache rows."""
    n_keys = int(n_keys)
    rpw = int(rows_per_warp)
    qi = mx.contiguous(mx.reshape(q_idx, (4, 128)))
    w = mx.contiguous(mx.reshape(weights, (4,)))
    nk = mx.array([n_keys], dtype=mx.int32)
    rows_per_group = 8 * rpw
    groups = (n_keys + rows_per_group - 1) // rows_per_group
    return _dsa_indexer_keys_kernel()(
        inputs=[qi, idx_k, w, nk],
        template=[("RPVAL", rpw)],
        grid=(groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_keys,)],
        output_dtypes=[mx.uint32],
    )[0]


_DSA_TOPK_COOP_SRC = r"""
  const int tg = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int G = NGROUPS;
  device uint* sc = (device uint*)scratch;
  threadgroup uint sh[256];
  threadgroup uint s_prefix;
  threadgroup uint s_rem;
  threadgroup uint s_eq;
  threadgroup uint s_peq;
  threadgroup uint s_take;
  threadgroup uint flags[256];
  threadgroup uint slots[256];

  // Histogram/EQ counters are device-scope atomics read across threadgroups:
  // use device barriers/fences around the group barrier so writes are visible
  // before release/EQ reads (missing ordering caused rare invalid indices).
  const int BC = 1024;
  const int EP = 1025;
  const int GT = 1026;
  const int EQ = 1028;

  const long L = (long)n_keys[0];
  const long KBOFF = (long)KEY_OFFSET;
  const uint K = (uint)kk[0];
  const long chunk = (L + G - 1) / G;
  const long cstart = (long)tg * chunk;
  const long cend = (cstart + chunk < L) ? (cstart + chunk) : L;

  uint prefix = 0u;
  uint rem = K;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const int ho = pass * 256;

    sh[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (long i = cstart + tid; i < cend; i += 256) {
      const uint key = keys[(long)i * KEY_STRIDE + KBOFF];
      if (pass == 0 || ((key >> (shift + 8)) == prefix)) {
        const uint bin = (key >> shift) & 255u;
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&sh[bin], 1u,
                                  memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_lane = sh[tid];
    if (c_lane != 0u) {
      atomic_fetch_add_explicit((device atomic_uint*)&sc[ho + tid], c_lane,
                                memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) {
      const uint target = atomic_load_explicit(
          (device atomic_uint*)&sc[EP], memory_order_relaxed) + 1u;
      uint prev = atomic_fetch_add_explicit(
          (device atomic_uint*)&sc[BC], 1u, memory_order_acq_rel,
          mem_flags::mem_device);
      if (prev == (uint)(G - 1)) {
        atomic_store_explicit((device atomic_uint*)&sc[BC], 0u,
                              memory_order_release, mem_flags::mem_device);
        atomic_thread_fence(mem_flags::mem_device, memory_order_release);
        atomic_fetch_add_explicit(
            (device atomic_uint*)&sc[EP], 1u, memory_order_acq_rel,
            mem_flags::mem_device);
      } else {
        while (atomic_load_explicit((device atomic_uint*)&sc[EP],
                                    memory_order_acquire,
                                    mem_flags::mem_device) < target) {}
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire);
      uint above = 0u;
      int bucket = 0;
      uint newrem = rem;
      for (int b = 255; b >= 0; --b) {
        const uint c = sc[ho + b];
        if (above + c >= rem) {
          bucket = b;
          newrem = rem - above;
          break;
        }
        above += c;
      }
      s_prefix = (pass == 0) ? (uint)bucket
                             : ((prefix << 8) | (uint)bucket);
      s_rem = newrem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = s_prefix;
    rem = s_rem;
  }

  const uint expected_gt = K - rem;
  if (tid == 0) s_eq = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (long i = cstart + tid; i < cend; i += 256) {
    const uint key = keys[(long)i * KEY_STRIDE + KBOFF];
    if (key > prefix) {
      const uint slot = atomic_fetch_add_explicit(
          (device atomic_uint*)&sc[GT], 1u, memory_order_relaxed);
      if (slot < expected_gt) out[slot] = (int)i;
    } else if (key == prefix) {
      atomic_fetch_add_explicit((threadgroup atomic_uint*)&s_eq, 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    atomic_store_explicit((device atomic_uint*)&sc[EQ + tg], s_eq,
                          memory_order_release, mem_flags::mem_device);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid == 0) {
    const uint target = atomic_load_explicit(
        (device atomic_uint*)&sc[EP], memory_order_relaxed) + 1u;
    uint prev = atomic_fetch_add_explicit(
        (device atomic_uint*)&sc[BC], 1u, memory_order_acq_rel,
        mem_flags::mem_device);
    if (prev == (uint)(G - 1)) {
      atomic_store_explicit((device atomic_uint*)&sc[BC], 0u,
                            memory_order_release, mem_flags::mem_device);
      atomic_thread_fence(mem_flags::mem_device, memory_order_release);
      atomic_fetch_add_explicit(
          (device atomic_uint*)&sc[EP], 1u, memory_order_acq_rel,
          mem_flags::mem_device);
    } else {
      while (atomic_load_explicit((device atomic_uint*)&sc[EP],
                                  memory_order_acquire,
                                  mem_flags::mem_device) < target) {}
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire);
    uint peq = 0u;
    for (int g = 0; g < tg; ++g) {
      peq += atomic_load_explicit((device atomic_uint*)&sc[EQ + g],
                                  memory_order_acquire,
                                  mem_flags::mem_device);
    }
    const uint local_eq = s_eq;
    uint take = 0u;
    if (rem > peq) {
      const uint left = rem - peq;
      take = (left < local_eq) ? left : local_eq;
    }
    s_peq = peq;
    s_take = take;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint peq = s_peq;
  const uint take = s_take;
  const uint local_eq = s_eq;
  if (take == 0u) return;

  const uint base = expected_gt + peq;
  if (take >= local_eq) {
    if (tid == 0) s_eq = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (long i = cstart + tid; i < cend; i += 256) {
      if (keys[(long)i * KEY_STRIDE + KBOFF] == prefix) {
        const uint slot = atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&s_eq, 1u, memory_order_relaxed);
        if (slot < take) out[base + slot] = (int)i;
      }
    }
  } else {
    uint written = 0u;
    for (long b = cstart; b < cend && written < take; b += 256) {
      const long idx = b + tid;
      const uint is_eq = (idx < cend && keys[(long)idx * KEY_STRIDE + KBOFF] == prefix) ? 1u : 0u;
      flags[tid] = is_eq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint run = 0u;
        for (int t = 0; t < 256; ++t) {
          slots[t] = run;
          run += flags[t];
        }
        s_eq = run;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (is_eq) {
        const uint local = slots[tid];
        if (written + local < take) out[base + written + local] = (int)idx;
      }
      written += s_eq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
"""


def _dsa_topk_coop_kernel():
    if "dsa_topk_coop" not in _kernels_cache:
        _kernels_cache["dsa_topk_coop"] = mx.fast.metal_kernel(
            name="dsa_topk_coop_t1",
            input_names=["keys", "scratch", "n_keys", "kk"],
            output_names=["out"],
            source=_DSA_TOPK_COOP_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["dsa_topk_coop"]


def dsa_topk_coop_t1(keys: mx.array, kk: int, key_stride: int = 1,
                     key_offset: int = 0, n_keys: int | None = None) -> mx.array:
    """Exact top-kk indices (unsorted, int32) for sortable uint32 keys.

    ``key_stride``/``key_offset`` allow selecting top-k from one interleaved
    query row of a multi-query score buffer without copying the row.
    """
    L = int(keys.shape[0]) if n_keys is None else int(n_keys)
    kk = int(kk)
    scratch = mx.zeros((1100,), dtype=mx.uint32)
    nk = mx.array([L], dtype=mx.int32)
    kk_arr = mx.array([kk], dtype=mx.int32)
    out = _dsa_topk_coop_kernel()(
        inputs=[keys, scratch, nk, kk_arr],
        template=[("NGROUPS", 64), ("KEY_STRIDE", int(key_stride)),
                  ("KEY_OFFSET", int(key_offset))],
        grid=(64 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(kk,)],
        output_dtypes=[mx.int32],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Non-spinning multi-row prefill top-k (one threadgroup per query row)
# ---------------------------------------------------------------------------
_DSA_PREFILL_TOPK_SRC = r"""
  const int b = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int L = int(n_keys[0]);
  const int K = int(kk[0]);
  const int CAP = 7136;
  const device uint* row = keys + (long)b * L;
  // 32KB shared: 4096-bin histogram for pass 0; afterwards bins [0..1023]
  // and up to 7136 candidate indices [1024..8159] from the pass-0 bucket.
  threadgroup uint sh[8160];
  threadgroup uint s_prefix;
  threadgroup uint s_rem;
  threadgroup uint s_bucket_count;
  threadgroup uint s_cand_ok;
  threadgroup uint s_cand_count;
  threadgroup uint s_above_count;
  threadgroup uint s_gt_count;
  threadgroup uint s_eq_count;
  threadgroup uint s_eq_total;
  threadgroup uint s_idx_hi;
  threadgroup uint s_idx_rem;
  threadgroup uint s_cutoff;

  uint prefix = 0u;
  uint rem = (uint)K;

  // Pass 0: top 12 bits over all keys.
  for (int i = tid; i < 4096; i += 1024) sh[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int base = tid * 4; base < L; base += 4096) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int i = base + q;
      if (i < L) {
        const uint key = row[i];
        atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&sh[(key >> 20) & 4095u], 1u,
            memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint above = 0u, bucket = 0u, newrem = rem;
    for (int j = 4095; j >= 0; --j) {
      const uint c = sh[j];
      if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
      above += c;
    }
    s_prefix = bucket;
    s_rem = newrem;
    s_bucket_count = sh[bucket];
    s_cand_ok = (sh[bucket] <= (uint)CAP) ? 1u : 0u;
    s_cand_count = 0u;
    s_above_count = 0u;
    s_gt_count = 0u;
    s_eq_count = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  prefix = s_prefix;
  rem = s_rem;
  const uint bucket_count = s_bucket_count;
  const bool cand_ok = (s_cand_ok != 0u);
  const uint above_bucket = (uint)K - rem;
  const uint bucket_rem = rem;
  const long out_base = (long)b * K;

  // Pass 1: next 10 bits among pass-0 bucket keys. In the common case the
  // bucket fits in shared memory: store candidate indices in sh[1024..] and
  // write keys strictly above the bucket directly to their final output slots.
  if (tid < 1024) sh[tid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int base = tid * 4; base < L; base += 4096) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int i = base + q;
      if (i < L) {
        const uint key = row[i];
        const uint top = key >> 20;
        if (top > prefix) {
          if (cand_ok) {
            const uint slot = atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&s_above_count, 1u,
                memory_order_relaxed);
            if (slot < above_bucket) out[out_base + slot] = i;
          }
        } else if (top == prefix) {
          atomic_fetch_add_explicit(
              (threadgroup atomic_uint*)&sh[(key >> 10) & 1023u], 1u,
              memory_order_relaxed);
          if (cand_ok) {
            const uint slot = atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&s_cand_count, 1u,
                memory_order_relaxed);
            if (slot < (uint)CAP) sh[1024u + slot] = (uint)i;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint above = 0u, bucket = 0u, newrem = rem;
    for (int j = 1023; j >= 0; --j) {
      const uint c = sh[j];
      if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
      above += c;
    }
    s_prefix = (prefix << 10) | bucket;
    s_rem = newrem;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  prefix = s_prefix;
  rem = s_rem;

  if (tid < 1024) sh[tid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cand_ok) {
    // Pass 2 over the shared candidate list only.
    for (int j = tid; j < (int)bucket_count; j += 1024) {
      const int i = (int)sh[1024u + j];
      const uint key = row[i];
      if ((key >> 10) == prefix) {
        atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&sh[key & 1023u], 1u,
            memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint above = 0u, bucket = 0u, newrem = rem;
      for (int j = 1023; j >= 0; --j) {
        const uint c = sh[j];
        if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
        above += c;
      }
      s_prefix = (prefix << 10) | bucket;
      s_rem = newrem;
      s_eq_total = sh[bucket];
      s_cutoff = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = s_prefix;
    rem = s_rem;
    uint cutoff = s_cutoff;
    if (s_eq_total > rem) {
      // Deterministic tie-break: choose the lowest `rem` indices among equal
      // threshold keys by a 20-bit radix select on the index.
      if (tid < 1024) sh[tid] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int j = tid; j < (int)bucket_count; j += 1024) {
        const int i = (int)sh[1024u + j];
        if (row[i] == prefix)
          atomic_fetch_add_explicit(
              (threadgroup atomic_uint*)&sh[(i >> 10) & 1023u], 1u,
              memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint above = 0u, bucket = 0u, newrem = rem;
        for (int j = 0; j < 1024; ++j) {
          const uint c = sh[j];
          if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
          above += c;
        }
        s_idx_hi = bucket;
        s_idx_rem = newrem;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint hi = s_idx_hi;
      const uint rem_low = s_idx_rem;
      if (tid < 1024) sh[tid] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int j = tid; j < (int)bucket_count; j += 1024) {
        const int i = (int)sh[1024u + j];
        if (row[i] == prefix && (((uint)i >> 10) & 1023u) == hi)
          atomic_fetch_add_explicit(
              (threadgroup atomic_uint*)&sh[(uint)i & 1023u], 1u,
              memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint above = 0u, bucket = 0u;
        for (int j = 0; j < 1024; ++j) {
          const uint c = sh[j];
          if (above + c >= rem_low) { bucket = (uint)j; break; }
          above += c;
        }
        s_cutoff = (hi << 10) | bucket;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cutoff = s_cutoff;
    }
    const uint selected_gt = bucket_rem - rem;
    for (int j = tid; j < (int)bucket_count; j += 1024) {
      const int i = (int)sh[1024u + j];
      const uint key = row[i];
      if (key > prefix) {
        const uint slot = atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&s_gt_count, 1u,
            memory_order_relaxed);
        if (slot < selected_gt)
          out[out_base + above_bucket + slot] = i;
      } else if (key == prefix && (uint)i <= cutoff) {
        const uint slot = atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&s_eq_count, 1u,
            memory_order_relaxed);
        if (slot < rem)
          out[out_base + above_bucket + selected_gt + slot] = i;
      }
    }
  } else {
    // Bucket exceeded shared capacity: scan all keys for the remaining passes.
    for (int base = tid * 4; base < L; base += 4096) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        if (i < L) {
          const uint key = row[i];
          if ((key >> 10) == prefix) {
            atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&sh[key & 1023u], 1u,
                memory_order_relaxed);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint above = 0u, bucket = 0u, newrem = rem;
      for (int j = 1023; j >= 0; --j) {
        const uint c = sh[j];
        if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
        above += c;
      }
      s_prefix = (prefix << 10) | bucket;
      s_rem = newrem;
      s_eq_total = sh[bucket];
      s_cutoff = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = s_prefix;
    rem = s_rem;
    uint cutoff = s_cutoff;
    if (s_eq_total > rem) {
      if (tid < 1024) sh[tid] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int base = tid * 4; base < L; base += 4096) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int i = base + q;
          if (i < L && row[i] == prefix)
            atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&sh[(i >> 10) & 1023u], 1u,
                memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint above = 0u, bucket = 0u, newrem = rem;
        for (int j = 0; j < 1024; ++j) {
          const uint c = sh[j];
          if (above + c >= rem) { bucket = (uint)j; newrem = rem - above; break; }
          above += c;
        }
        s_idx_hi = bucket;
        s_idx_rem = newrem;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint hi = s_idx_hi;
      const uint rem_low = s_idx_rem;
      if (tid < 1024) sh[tid] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int base = tid * 4; base < L; base += 4096) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int i = base + q;
          if (i < L && row[i] == prefix && (((uint)i >> 10) & 1023u) == hi)
            atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&sh[(uint)i & 1023u], 1u,
                memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint above = 0u, bucket = 0u;
        for (int j = 0; j < 1024; ++j) {
          const uint c = sh[j];
          if (above + c >= rem_low) { bucket = (uint)j; break; }
          above += c;
        }
        s_cutoff = (hi << 10) | bucket;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cutoff = s_cutoff;
    }
    const uint expected_gt = (uint)K - rem;
    for (int base = tid * 4; base < L; base += 4096) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i = base + q;
        if (i < L) {
          const uint key = row[i];
          if (key > prefix) {
            const uint slot = atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&s_gt_count, 1u,
                memory_order_relaxed);
            if (slot < expected_gt) out[out_base + slot] = i;
          } else if (key == prefix && (uint)i <= cutoff) {
            const uint slot = atomic_fetch_add_explicit(
                (threadgroup atomic_uint*)&s_eq_count, 1u,
                memory_order_relaxed);
            if (slot < rem) out[out_base + expected_gt + slot] = i;
          }
        }
      }
    }
  }

  // Deterministic ascending index order via in-shared bitonic sort (K <= 2048).
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  int NP = 1;
  while (NP < K) NP <<= 1;
  for (int i = tid; i < NP; i += 1024) {
    sh[i] = (i < K) ? (uint)out[out_base + i] : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kk2 = 2; kk2 <= NP; kk2 <<= 1) {
    for (int jj = kk2 >> 1; jj > 0; jj >>= 1) {
      for (int idx = tid; idx < NP; idx += 1024) {
        const int ixj = idx ^ jj;
        if (ixj > idx) {
          const bool asc = ((idx & kk2) == 0);
          const uint a = sh[idx];
          const uint b = sh[ixj];
          if ((asc && a > b) || (!asc && a < b)) {
            sh[idx] = b;
            sh[ixj] = a;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (int i = tid; i < K; i += 1024) out[out_base + i] = (int)sh[i];
"""


def _make_fused_prefill_keys_topk_src(topk_src: str) -> str:
    """Adapt the multi-row top-k kernel to compute indexer keys from dots."""
    old_head = """  const int b = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int L = int(n_keys[0]);
  const int K = int(kk[0]);
  const int CAP = 7136;
  const device uint* row = keys + (long)b * L;"""
    new_head = """  const int b = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int L = int(n_keys[0]);
  const int K = int(kk[0]);
  const int CAP = 7136;
  const long rowbase = (long)b * L;
  device uint* row = keys + rowbase;
  const long dotbase = (long)b * 4 * L;
  const float wf0 = weights[b * 4];
  const float wf1 = weights[b * 4 + 1];
  const float wf2 = weights[b * 4 + 2];
  const float wf3 = weights[b * 4 + 3];
  const int endp = int(end_pos[0]) + b;"""
    if old_head not in topk_src:
        raise RuntimeError("fused topk header marker missing")
    src = topk_src.replace(old_head, new_head, 1)
    old_scan = """  // Pass 0: top 12 bits over all keys.
  for (int i = tid; i < 4096; i += 1024) sh[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int base = tid * 4; base < L; base += 4096) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int i = base + q;
      if (i < L) {
        const uint key = row[i];
        atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&sh[(key >> 20) & 4095u], 1u,
            memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);"""
    new_scan = """  // Pass 0: compute fused indexer keys from four BF16 head-dot rows and
  // accumulate the top-12-bit histogram in the same scan.
  for (int i = tid; i < 4096; i += 1024) sh[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int base = tid * 4; base < L; base += 4096) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int i = base + q;
      if (i < L) {
        float x0 = float(dots[dotbase + i]);
        float x1 = float(dots[dotbase + L + i]);
        float x2 = float(dots[dotbase + 2 * L + i]);
        float x3 = float(dots[dotbase + 3 * L + i]);
        x0 = x0 > 0.0f ? x0 : 0.0f;
        x1 = x1 > 0.0f ? x1 : 0.0f;
        x2 = x2 > 0.0f ? x2 : 0.0f;
        x3 = x3 > 0.0f ? x3 : 0.0f;
        volatile float p0 = x0 * wf0;
        volatile float p1 = x1 * wf1;
        volatile float p2 = x2 * wf2;
        volatile float p3 = x3 * wf3;
        volatile float s0 = p0 + p1;
        volatile float s1 = s0 + p2;
        float score = s1 + p3;
        if (i > endp) score = -3.402823466e+38f;
        const uint32_t bits = as_type<uint32_t>(score);
        const uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        row[i] = key;
        atomic_fetch_add_explicit(
            (threadgroup atomic_uint*)&sh[(key >> 20) & 4095u], 1u,
            memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"""
    if old_scan not in src:
        raise RuntimeError("fused topk scan marker missing")
    src = src.replace(old_scan, new_scan, 1)
    return src


_DSA_PREFILL_KEYS_TOPK_SRC = _make_fused_prefill_keys_topk_src(
    _DSA_PREFILL_TOPK_SRC)


def _dsa_prefill_keys_topk_kernel():
    if "dsa_prefill_keys_topk" not in _kernels_cache:
        _kernels_cache["dsa_prefill_keys_topk"] = mx.fast.metal_kernel(
            name="dsa_prefill_keys_topk",
            input_names=["dots", "weights", "n_keys", "end_pos", "kk"],
            output_names=["keys", "out"],
            source=_DSA_PREFILL_KEYS_TOPK_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["dsa_prefill_keys_topk"]


def dsa_prefill_keys_topk(dots: mx.array, weights: mx.array, n_keys: int,
                          end_pos: int, kk: int):
    """Fused exact prefill indexer keys + top-k selection.

    Returns (keys_scratch [rows * n_keys] uint32, idx [rows, kk] int32).
    Keys are bitwise identical to ``dsa_prefill_keys(dots, weights, ...)``;
    idx selection is deterministic (lowest-index tie-break). Caller sorts idx
    if deterministic output order is required.
    """
    L = int(n_keys)
    rows = int(weights.shape[0]) // 4
    w = mx.contiguous(weights.reshape(-1))
    nk = mx.array([L], dtype=mx.int32)
    ep = mx.array([int(end_pos)], dtype=mx.int32)
    kka = mx.array([int(kk)], dtype=mx.int32)
    outs = _dsa_prefill_keys_topk_kernel()(
        inputs=[dots, w, nk, ep, kka],
        grid=(rows * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(rows * L,), (rows * int(kk),)],
        output_dtypes=[mx.uint32, mx.int32],
    )
    return outs[0], outs[1].reshape(rows, int(kk))


def _dsa_prefill_topk_kernel():
    if "dsa_prefill_topk" not in _kernels_cache:
        _kernels_cache["dsa_prefill_topk"] = mx.fast.metal_kernel(
            name="dsa_prefill_topk",
            input_names=["keys", "n_keys", "kk"],
            output_names=["out"],
            source=_DSA_PREFILL_TOPK_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["dsa_prefill_topk"]


def dsa_prefill_topk(keys: mx.array, n_keys: int, kk: int) -> mx.array:
    """Deadlock-free multi-row radix top-k for exact prefill keys.

    keys: [rows * n_keys] sortable uint32 (one contiguous row per query).
    Returns [rows, kk] int32 indices sorted ascending per row (deterministic
    tie-break selects lowest indices).
    """
    flat = mx.contiguous(keys.reshape(-1))
    rows = int(flat.shape[0]) // int(n_keys)
    hk = mx.array([int(n_keys)], dtype=mx.int32)
    kka = mx.array([int(kk)], dtype=mx.int32)
    out = _dsa_prefill_topk_kernel()(
        inputs=[flat, hk, kka],
        grid=(rows * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(rows * int(kk),)],
        output_dtypes=[mx.int32],
    )[0]
    return out.reshape(rows, int(kk))


def dsa_indexer_topk_t1(q_idx: mx.array, idx_k: mx.array,
                        weights: mx.array, n_keys: int, kk: int) -> mx.array:
    keys = dsa_indexer_keys_t1(q_idx, idx_k, weights, n_keys)
    return dsa_topk_coop_t1(keys, kk)

# ---------------------------------------------------------------------------
# Exact prefill indexer: fused relu/weight/reduction + sortable uint32 keys
# ---------------------------------------------------------------------------
_DSA_PREFILL_KEYS_SRC = r"""
  const int t = int(threadgroup_position_in_grid.y);
  const int grp = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int j = grp * 256 + tid;
  const int L = int(n_keys[0]);
  if (j >= L) return;
  const long rowbase = (long)t * 4 * L + j;
  float x0 = float(dots[rowbase]);
  float x1 = float(dots[rowbase + L]);
  float x2 = float(dots[rowbase + 2 * L]);
  float x3 = float(dots[rowbase + 3 * L]);
  x0 = x0 > 0.0f ? x0 : 0.0f;
  x1 = x1 > 0.0f ? x1 : 0.0f;
  x2 = x2 > 0.0f ? x2 : 0.0f;
  x3 = x3 > 0.0f ? x3 : 0.0f;
  const int wi = t * 4;
  volatile float p0 = x0 * weights[wi];
  volatile float p1 = x1 * weights[wi + 1];
  volatile float p2 = x2 * weights[wi + 2];
  volatile float p3 = x3 * weights[wi + 3];
  volatile float s0 = p0 + p1;
  volatile float s1 = s0 + p2;
  float score = s1 + p3;
  if (j > end_pos[0] + t) score = -3.402823466e+38f;
  const uint32_t bits = as_type<uint32_t>(score);
  keys[(long)t * L + j] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
"""


def _dsa_prefill_keys_kernel():
    if "dsa_prefill_keys" not in _kernels_cache:
        _kernels_cache["dsa_prefill_keys"] = mx.fast.metal_kernel(
            name="dsa_prefill_keys",
            input_names=["dots", "weights", "n_keys", "end_pos"],
            output_names=["keys"],
            source=_DSA_PREFILL_KEYS_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["dsa_prefill_keys"]


def dsa_prefill_keys(dots: mx.array, weights: mx.array, n_keys: int,
                     end_pos: int) -> mx.array:
    """Fused relu/weights/sum -> sortable uint32 keys for T0 query rows.

    dots is [Ts * 4, n_keys] BF16/FP16 (matmul output); weights is [Ts * 4]
    FP32; keys are [Ts * n_keys] uint32 with positions after each query's
    causal end_pos (end_pos + t) masked to -inf.
    """
    L = int(dots.shape[1])
    Ts = int(weights.shape[0]) // 4
    nk = mx.array([L], dtype=mx.int32)
    ep = mx.array([int(end_pos)], dtype=mx.int32)
    out = _dsa_prefill_keys_kernel()(
        inputs=[dots, weights, nk, ep],
        grid=(((L + 255) // 256) * 256, Ts, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(Ts * L,)],
        output_dtypes=[mx.uint32],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Paged sparse DSA indexer scoring (unified KV page table)
# ---------------------------------------------------------------------------
_DSA_INDEXER_KEYS_PAGED_SRC = r"""
  const int tg = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int shift = PAGESHIFT;
  const int psize = 1 << PAGESHIFT;
  const int pmask = psize - 1;

  float qv[NR][4][4];
  float wv[NR][4];
  #pragma unroll
  for (int r = 0; r < NR; ++r) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      wv[r][h] = weights[r * 4 + h];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qv[r][h][j] = float(q_idx[(r * 4 + h) * 128 + lane * 4 + j]);
      }
    }
  }

  const int gwarp = tg * 8 + warp;
  const int row0 = gwarp * RPVAL;
  const int limit = n_keys[0];
  #pragma unroll
  for (int rr = 0; rr < RPVAL; ++rr) {
    const int row = row0 + rr;
    if (row >= limit) break;
    const int lp = row >> shift;
    const int off = row & pmask;
    const int phys = page_table[lp];
    const long prow_base = (long)(phys * psize + off) * 128 + lane * 4;
    const device uint2* prow =
        (const device uint2*)(idx_k_pool + prow_base);
    const uint2 packed = *prow;
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    const float x0 = as_type<float>((w0 & 0xFFFFu) << 16);
    const float x1 = as_type<float>(w0 & 0xFFFF0000u);
    const float x2 = as_type<float>((w1 & 0xFFFFu) << 16);
    const float x3 = as_type<float>(w1 & 0xFFFF0000u);

    float best = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
      float p0 = x0 * qv[r][0][0] + x1 * qv[r][0][1]
               + x2 * qv[r][0][2] + x3 * qv[r][0][3];
      float p1 = x0 * qv[r][1][0] + x1 * qv[r][1][1]
               + x2 * qv[r][1][2] + x3 * qv[r][1][3];
      float p2 = x0 * qv[r][2][0] + x1 * qv[r][2][1]
               + x2 * qv[r][2][2] + x3 * qv[r][2][3];
      float p3 = x0 * qv[r][3][0] + x1 * qv[r][3][1]
               + x2 * qv[r][3][2] + x3 * qv[r][3][3];
      p0 = simd_sum(p0);
      p1 = simd_sum(p1);
      p2 = simd_sum(p2);
      p3 = simd_sum(p3);
      if (lane == 0) {
        const float d0 = max(float(bfloat16_t(p0)), 0.0f);
        const float d1 = max(float(bfloat16_t(p1)), 0.0f);
        const float d2 = max(float(bfloat16_t(p2)), 0.0f);
        const float d3 = max(float(bfloat16_t(p3)), 0.0f);
        const float score = d0 * wv[r][0] + d1 * wv[r][1]
                          + d2 * wv[r][2] + d3 * wv[r][3];
        if (score > best) best = score;
      }
    }
    if (lane == 0) {
      const uint32_t bits = as_type<uint32_t>(best);
      out[row] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }
  }
"""


_DSA_INDEXER_KEYS_PAGED_MULTI_SRC = r"""
  const int tg = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int shift = PAGESHIFT;
  const int psize = 1 << PAGESHIFT;
  const int pmask = psize - 1;

  float qv[NT][4][4];
  float wv[NT][4];
  #pragma unroll
  for (int r = 0; r < NT; ++r) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      wv[r][h] = weights[r * 4 + h];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        qv[r][h][j] = float(q_idx[(r * 4 + h) * 128 + lane * 4 + j]);
      }
    }
  }

  const int gwarp = tg * 8 + warp;
  const int row0 = gwarp * RPVAL;
  const int limit = n_keys[0];
  #pragma unroll
  for (int rr = 0; rr < RPVAL; ++rr) {
    const int row = row0 + rr;
    if (row >= limit) break;
    const int lp = row >> shift;
    const int off = row & pmask;
    const int phys = page_table[lp];
    const long prow_base = (long)(phys * psize + off) * 128 + lane * 4;
    const device uint2* prow = (const device uint2*)(idx_k_pool + prow_base);
    const uint2 packed = *prow;
    const float x0 = as_type<float>((packed.x & 0xFFFFu) << 16);
    const float x1 = as_type<float>(packed.x & 0xFFFF0000u);
    const float x2 = as_type<float>((packed.y & 0xFFFFu) << 16);
    const float x3 = as_type<float>(packed.y & 0xFFFF0000u);

    #pragma unroll
    for (int r = 0; r < NT; ++r) {
      float p0 = x0 * qv[r][0][0] + x1 * qv[r][0][1]
               + x2 * qv[r][0][2] + x3 * qv[r][0][3];
      float p1 = x0 * qv[r][1][0] + x1 * qv[r][1][1]
               + x2 * qv[r][1][2] + x3 * qv[r][1][3];
      float p2 = x0 * qv[r][2][0] + x1 * qv[r][2][1]
               + x2 * qv[r][2][2] + x3 * qv[r][2][3];
      float p3 = x0 * qv[r][3][0] + x1 * qv[r][3][1]
               + x2 * qv[r][3][2] + x3 * qv[r][3][3];
      p0 = simd_sum(p0);
      p1 = simd_sum(p1);
      p2 = simd_sum(p2);
      p3 = simd_sum(p3);
      if (lane == 0) {
        uint32_t key = 0u;
        const int nvalid = limit - (NT - 1 - r);
        if (row < nvalid) {
          const float d0 = max(float(bfloat16_t(p0)), 0.0f);
          const float d1 = max(float(bfloat16_t(p1)), 0.0f);
          const float d2 = max(float(bfloat16_t(p2)), 0.0f);
          const float d3 = max(float(bfloat16_t(p3)), 0.0f);
          const float score = d0 * wv[r][0] + d1 * wv[r][1]
                            + d2 * wv[r][2] + d3 * wv[r][3];
          const uint32_t bits = as_type<uint32_t>(score);
          key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        }
        out[row * NT + r] = key;
      }
    }
  }
"""


def _dsa_indexer_keys_paged_multi_kernel(nt: int, rpv: int = 8):
    key = ("dsa_idx_keys_paged_multi", int(nt), int(rpv))
    if key not in _kernels_cache:
        _kernels_cache[key] = mx.fast.metal_kernel(
            name=f"dsa_indexer_keys_paged_multi_t{nt}_{rpv}",
            input_names=["q_idx", "idx_k_pool", "page_table", "weights",
                         "n_keys"],
            output_names=["out"],
            source=_DSA_INDEXER_KEYS_PAGED_MULTI_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache[key]


def dsa_indexer_keys_paged_multi(q_idx: mx.array, idx_k_pool: mx.array,
                                 page_table: mx.array, weights: mx.array,
                                 n_keys: int, page_shift: int = 11,
                                 rows_per_warp: int = 8) -> mx.array:
    """Score paged indexer keys for T=2..4 causal queries in one scan.

    Output is interleaved ``[n_keys, T]`` uint32 sortable score keys; rows
    past each query's causal limit receive sentinel key 0.
    """
    nt = int(q_idx.shape[0])
    if nt < 2 or nt > 4:
        raise ValueError(f"multi indexer keys supports T=2..4, got {nt}")
    qi = mx.contiguous(q_idx.reshape(nt * 4 * 128))
    w = mx.contiguous(weights.reshape(nt * 4))
    nk = mx.array([int(n_keys)], dtype=mx.int32)
    pt = page_table.astype(mx.int32) if page_table.dtype != mx.int32 else page_table
    rpw = int(rows_per_warp)
    groups = (int(n_keys) + 8 * rpw - 1) // (8 * rpw)
    return _dsa_indexer_keys_paged_multi_kernel(nt, rpw)(
        inputs=[qi, idx_k_pool, pt, w, nk],
        template=[("NT", nt), ("PAGESHIFT", int(page_shift)),
                  ("RPVAL", rpw)],
        grid=(groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(int(n_keys) * nt,)],
        output_dtypes=[mx.uint32],
    )[0]


def _dsa_indexer_keys_paged_kernel(nr: int, rpv: int = 8):
    key = ("dsa_idx_keys_paged", int(nr), int(rpv))
    if key not in _kernels_cache:
        _kernels_cache[key] = mx.fast.metal_kernel(
            name=f"dsa_indexer_keys_paged_t1_{nr}_{rpv}",
            input_names=["q_idx", "idx_k_pool", "page_table", "weights",
                         "n_keys"],
            output_names=["out"],
            source=_DSA_INDEXER_KEYS_PAGED_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache[key]


def dsa_indexer_keys_paged(q_idx: mx.array, idx_k_pool: mx.array,
                           page_table: mx.array, weights: mx.array,
                           n_keys: int, page_shift: int = 11,
                           rows_per_warp: int = 8) -> mx.array:
    """Score paged indexer keys for NR query reps (max score across reps)."""
    if q_idx.ndim == 2:
        q_idx = q_idx.reshape(1, 4, 128)
    nr = int(q_idx.shape[0])
    qi = mx.contiguous(q_idx.reshape(nr * 4 * 128))
    w = mx.contiguous(weights.reshape(nr * 4))
    nk = mx.array([int(n_keys)], dtype=mx.int32)
    pt = page_table.astype(mx.int32) if page_table.dtype != mx.int32 else page_table
    rpw = int(rows_per_warp)
    groups = (int(n_keys) + 8 * rpw - 1) // (8 * rpw)
    return _dsa_indexer_keys_paged_kernel(nr, rpw)(
        inputs=[qi, idx_k_pool, pt, w, nk],
        template=[("NR", nr), ("PAGESHIFT", int(page_shift)),
                  ("RPVAL", rpw)],
        grid=(groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(int(n_keys),)],
        output_dtypes=[mx.uint32],
    )[0]


def dsa_indexer_topk_paged_t1(q_idx: mx.array, idx_k_pool: mx.array,
                              page_table: mx.array, weights: mx.array,
                              n_keys: int, kk: int,
                              page_shift: int = 11) -> mx.array:
    keys = dsa_indexer_keys_paged(
        q_idx, idx_k_pool, page_table, weights, n_keys,
        page_shift=page_shift)
    return dsa_topk_coop_t1(keys, kk)


# ---------------------------------------------------------------------------
# GPU min-p support compaction for full-vocab logits (MTP stochastic sampling)
# ---------------------------------------------------------------------------
_MINP_SUPPORT_SRC = r"""
  const int row = int(threadgroup_position_in_grid.y);
  const int tg = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_index_in_threadgroup);
  const int gid = tg * THREADS + tid;
  const int stride = NG * THREADS;
  const float thr_val = thr[row];
  device int* sc = (device int*)scratch;
  device atomic_int* cnt = (device atomic_int*)(sc + row);
  device atomic_int* ovf = (device atomic_int*)(sc + MAXT + row);
  const long base = (long)row * V;
  for (int j = gid; j < V; j += stride) {
    const float x = float(logits[base + j]);
    if (x >= thr_val) {
      if (atomic_load_explicit(ovf, memory_order_relaxed) == 0) {
        const int slot = atomic_fetch_add_explicit(
            cnt, 1, memory_order_relaxed);
        if (slot < CAP) {
          out_idx[(long)row * CAP + slot] = j;
          out_val[(long)row * CAP + slot] = x;
        } else {
          atomic_store_explicit(ovf, 1, memory_order_relaxed);
        }
      }
    }
  }
"""


def _minp_support_kernel():
    if "minp_support" not in _kernels_cache:
        _kernels_cache["minp_support"] = mx.fast.metal_kernel(
            name="minp_support",
            input_names=["logits", "thr", "scratch"],
            output_names=["out_idx", "out_val"],
            source=_MINP_SUPPORT_SRC,
            ensure_row_contiguous=True,
        )
    return _kernels_cache["minp_support"]


def minp_support_rows(logits: mx.array, temp: float, min_p: float,
                      cap: int = 1024, groups: int = 16) -> tuple:
    """Scan GPU logits [T,V] (bf16/f32) and compact min-p support rows.

    Returns (idx, vals, scratch) lazily; idx/vals are [T,cap], scratch[0:T]
    holds support counts and scratch[16:16+T] overflow flags.  Caller must
    eval the outputs together with upstream logits to keep one GPU graph.
    """
    T, V = int(logits.shape[0]), int(logits.shape[1])
    assert T <= 16
    maxs = mx.max(logits, axis=-1).astype(mx.float32)
    thr = maxs + _scalar_f32("minp_log", float(temp) * math.log(float(min_p)))
    if T < 16:
        thr_pad = mx.concatenate([thr, mx.zeros((16 - T,), dtype=mx.float32)], axis=0)
    else:
        thr_pad = thr
    scratch = mx.zeros((32,), dtype=mx.int32)
    idx, vals = _minp_support_kernel()(
        inputs=[logits, thr_pad, scratch],
        template=[("V", V), ("CAP", int(cap)), ("NG", int(groups)),
                  ("THREADS", 256), ("MAXT", 16)],
        grid=(int(groups) * 256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, int(cap)), (T, int(cap))],
        output_dtypes=[mx.int32, mx.float32],
    )
    return idx, vals, scratch


# ---------------------------------------------------------------------------
# In-place paged KV pool writes/copies (avoid MLX whole-tensor copies)
# ---------------------------------------------------------------------------
_POOL_WRITE_SRC = r"""
  const int gid = int(thread_position_in_grid.x);
  const int r = gid / 640;
  if (r >= nrows[0]) return;
  const int c = gid - r * 640;
  const int phys = rows[r];
  if (c < 256) {
    ((device bfloat16_t*)pool_k)[(long)phys * 256 + c] =
        k[(long)r * 256 + c];
  } else if (c < 512) {
    const int j = c - 256;
    ((device bfloat16_t*)pool_v)[(long)phys * 256 + j] =
        v[(long)r * 256 + j];
  } else {
    const int j = c - 512;
    ((device bfloat16_t*)pool_idx)[(long)phys * 128 + j] =
        idx[(long)r * 128 + j];
  }
  if (gid == 0) dummy[0] = 1;
"""

_POOL_COPY_SRC = r"""
  const int gid = int(thread_position_in_grid.x);
  const int r = gid / 640;
  if (r >= nrows[0]) return;
  const int c = gid - r * 640;
  const long o = (long)old_pid[0] * 640 + 0;
  const long n = (long)new_pid[0] * 640 + 0;
  if (c < 256) {
    const long off = (long)r * 256 + c;
    ((device bfloat16_t*)pool_k)[(long)new_pid[0] * 2048 * 256 + (long)r * 256 + c] =
        pool_k[(long)old_pid[0] * 2048 * 256 + (long)r * 256 + c];
  } else if (c < 512) {
    const int j = c - 256;
    ((device bfloat16_t*)pool_v)[(long)new_pid[0] * 2048 * 256 + (long)r * 256 + j] =
        pool_v[(long)old_pid[0] * 2048 * 256 + (long)r * 256 + j];
  } else {
    const int j = c - 512;
    ((device bfloat16_t*)pool_idx)[(long)new_pid[0] * 2048 * 128 + (long)r * 128 + j] =
        pool_idx[(long)old_pid[0] * 2048 * 128 + (long)r * 128 + j];
  }
  if (gid == 0) dummy[0] = 1;
"""


def _pool_write_kernel():
    if "pool_write_rows" not in _kernels_cache:
        _kernels_cache["pool_write_rows"] = mx.fast.metal_kernel(
            name="pool_write_rows",
            input_names=["pool_k", "pool_v", "pool_idx", "rows", "nrows",
                         "k", "v", "idx"],
            output_names=["dummy"],
            source=_POOL_WRITE_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["pool_write_rows"]


def pool_write_rows(pool_k: mx.array, pool_v: mx.array,
                    pool_idx: mx.array, rows: mx.array,
                    k: mx.array, v: mx.array, idx: mx.array) -> mx.array:
    """Write scattered rows into flat pool buffers in place.

    Returns a tiny dependency token; callers must chain it into the next
    graph output (or eval it) so the write executes before pool reads.
    """
    n = int(k.shape[0])
    rows = mx.contiguous(rows.astype(mx.int32))
    nrows = mx.array([n], dtype=mx.int32)
    k = mx.contiguous(k.reshape(n, 256))
    v = mx.contiguous(v.reshape(n, 256))
    idx = mx.contiguous(idx.reshape(n, 128))
    return _pool_write_kernel()(
        inputs=[pool_k, pool_v, pool_idx, rows, nrows, k, v, idx],
        grid=(n * 640, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def _pool_copy_kernel():
    if "pool_copy_page" not in _kernels_cache:
        _kernels_cache["pool_copy_page"] = mx.fast.metal_kernel(
            name="pool_copy_page",
            input_names=["pool_k", "pool_v", "pool_idx", "old_pid",
                         "new_pid", "nrows"],
            output_names=["dummy"],
            source=_POOL_COPY_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["pool_copy_page"]


def pool_copy_page(pool_k: mx.array, pool_v: mx.array, pool_idx: mx.array,
                   old_pid: int, new_pid: int, nrows: int) -> mx.array:
    rows = mx.array([int(nrows)], dtype=mx.int32)
    old = mx.array([int(old_pid)], dtype=mx.int32)
    new = mx.array([int(new_pid)], dtype=mx.int32)
    return _pool_copy_kernel()(
        inputs=[pool_k, pool_v, pool_idx, old, new, rows],
        grid=(int(nrows) * 640, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


# ---------------------------------------------------------------------------
# Paged K/V gather for sparse attention (logical idx + page table -> dense)
# ---------------------------------------------------------------------------
_POOL_GATHER_KV_SRC = r"""
  const int gid = int(thread_position_in_grid.x);
  if (gid >= NWORK) return;
  const int r = gid >> 8;
  const int c = gid & 255;
  const int logical = idx[r];
  const int lp = logical >> 11;
  const int off = logical & 2047;
  const int phys = page_table[lp] * 2048 + off;
  const long row = (long)phys * 256 + c;
  out_k[gid] = pool_k[row];
  out_v[gid] = pool_v[row];
"""


def _pool_gather_kv_kernel():
    if "pool_gather_kv" not in _kernels_cache:
        _kernels_cache["pool_gather_kv"] = mx.fast.metal_kernel(
            name="pool_gather_kv",
            input_names=["pool_k", "pool_v", "page_table", "idx"],
            output_names=["out_k", "out_v"],
            source=_POOL_GATHER_KV_SRC,
            ensure_row_contiguous=False,
        )
    return _kernels_cache["pool_gather_kv"]


def pool_gather_kv(pool_k: mx.array, pool_v: mx.array,
                   page_table: mx.array, idx: mx.array):
    """Gather logical sparse indices into dense K/V [..., 256] tensors."""
    shape = tuple(int(x) for x in idx.shape)
    flat = mx.contiguous(idx.reshape(-1).astype(mx.int32))
    n = int(flat.size)
    pt = mx.contiguous(page_table.astype(mx.int32))
    nwork = mx.array([n * 256], dtype=mx.int32)
    outs = _pool_gather_kv_kernel()(
        inputs=[pool_k, pool_v, pt, flat],
        template=[("NWORK", n * 256)],
        grid=(n * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n * 256,), (n * 256,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    # NWORK template length can be large; use nwork only if needed
    return outs[0].reshape(shape + (256,)), outs[1].reshape(shape + (256,))
