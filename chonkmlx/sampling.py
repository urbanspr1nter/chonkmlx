# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Token sampling with OpenAI-style generation options."""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass

import numpy as np
import mlx.core as mx

from .server_utils import DEFAULT_MIN_P


@dataclass
class SamplingParams:
    max_tokens: int | None = 512
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = DEFAULT_MIN_P
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int | None = None
    stop: list[str] | None = None
    stop_token_ids: list[int] | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    n: int = 1


def _cpu_logits_to_f32(logits: mx.array) -> np.ndarray:
    """Convert a CPU-resident BF16/F32 MLX logits vector to NumPy F32."""
    if logits.dtype == mx.bfloat16:
        u = np.array(logits.view(mx.uint16), dtype=np.uint16).reshape(-1).astype(np.uint32)
        u <<= 16
        return u.view(np.float32)
    return np.array(logits, dtype=np.float32).reshape(-1)


class Sampler:
    def __init__(self, params: SamplingParams, vocab_size: int):
        self.p = params
        self.V = vocab_size
        self.rng = np.random.default_rng(params.seed)
        # Independent MLX PRNG key for the GPU fast path. If a seed was given,
        # preserve deterministic behavior; otherwise seed from OS entropy.
        seed = (int(params.seed) & 0xFFFFFFFF) if params.seed is not None else \
            int.from_bytes(os.urandom(4), "little")
        self._mx_key = mx.random.key(seed)

    def adopt_numpy_rng_state(self, state):
        """Continue the numpy RNG stream from an MTP handoff.

        Regular GPU sampling uses ``_mx_key``; derive it deterministically from
        the transferred numpy state so handoff entropy is carried over rather
        than restarting the original seed stream.
        """
        if state is None:
            return
        self.rng.bit_generator.state = state
        raw = repr(state).encode()
        seed = int.from_bytes(
            hashlib.blake2b(raw, digest_size=8).digest(), "little")
        self._mx_key = mx.random.key(seed & 0xFFFFFFFF)

    def sample(self, logits: mx.array, generated_ids: list[int], from_cpu: bool = False,
               extra_eval=None):
        """Return (token_id, logprob, top_logprobs_list).

        from_cpu=True indicates logits is a CPU-resident array (e.g. the output
        of a TP all_gather). For the common recommended sampling settings we
        sample directly from CPU memory, avoiding a GPU round trip and keeping
        the GPU busy across TP decode steps.
        """
        p = self.p
        extra = tuple(extra_eval or ())
        logits = logits.reshape(-1)
        need_pen = (p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0
                    or p.presence_penalty != 0.0)
        if p.temperature <= 0 and not need_pen:
            # Fast greedy path: argmax directly on BF16 logits (values are
            # produced in BF16 by the quantized LM head anyway).
            if from_cpu and not p.logprobs and logits.dtype == mx.bfloat16:
                arr = _cpu_logits_to_f32(logits)
                return int(np.argmax(arr)), None, None
            if extra:
                arg = mx.argmax(logits)
                mx.eval(arg, *extra)
                idx = int(arg.item())
            else:
                idx = int(mx.argmax(logits).item())
            if not p.logprobs:
                return idx, None, None
            if from_cpu and logits.dtype == mx.bfloat16:
                arr = _cpu_logits_to_f32(logits)
            else:
                mx.eval(logits, *extra)
                arr = np.array(logits, dtype=np.float32)
            m = arr.max()
            lse = m + math.log(np.exp(arr - m).sum())
            lp = float(arr[idx] - lse)
            top = self._top_logprobs(arr, lse)
            return idx, lp, top
        # CPU fast path for TP all_gather logits: decode BF16 -> F32 on CPU and
        # select the min_p candidate set (typically only a handful of tokens at
        # the recommended min_p=0.005). This avoids touching the GPU between
        # decode steps, which on TP2 otherwise leaves an idle gap that slows
        # the next forward pass.
        if (from_cpu and not need_pen and p.min_p > 0.0
                and p.temperature > 0.0):
            arr = _cpu_logits_to_f32(logits)
            m = float(arr.max())
            temp = float(p.temperature)
            thr = m + temp * math.log(float(p.min_p))
            cand = np.flatnonzero(arr >= thr)
            if cand.size == 0:
                cand = np.array([int(np.argmax(arr))], dtype=np.int64)
            if cand.size == 1:
                tok = int(cand[0])
            else:
                vals = (arr[cand] - m) / temp
                ex = np.exp(vals)
                need_sort_cpu = ((p.top_p < 1.0)
                                 or (p.top_k and p.top_k < self.V))
                if need_sort_cpu:
                    order = np.argsort(-vals, kind="stable")
                    ids = cand[order]
                    probs = ex[order] / float(ex.sum())
                    if p.top_k and p.top_k < self.V:
                        kk = min(int(p.top_k), probs.size)
                        probs[kk:] = 0.0
                    if p.top_p < 1.0:
                        cum = np.cumsum(probs)
                        prev = cum - probs
                        keep = prev < float(p.top_p)
                        keep[0] = True
                        probs = np.where(keep, probs, 0.0)
                    cdf = np.cumsum(probs)
                    if cdf[-1] <= 0.0:
                        tok = int(ids[0])
                    else:
                        r = self.rng.random() * float(cdf[-1])
                        k = int(np.searchsorted(cdf, r, side="right"))
                        if k >= ids.size:
                            k = ids.size - 1
                        tok = int(ids[k])
                else:
                    cdf = np.cumsum(ex)
                    r = self.rng.random() * float(cdf[-1])
                    k = int(np.searchsorted(cdf, r, side="right"))
                    if k >= cand.size:
                        k = cand.size - 1
                    tok = int(cand[k])
            if tok >= self.V:
                raise RuntimeError(f"sampled token {tok} out of range {self.V}")
            if p.logprobs:
                xa = arr / temp
                msc = m / temp
                ex_full = np.exp(xa - msc)
                sm = float(ex_full.sum())
                lse = msc + math.log(sm)
                lp = float(xa[tok] - lse)
                top = self._top_logprobs(xa, lse)
                return tok, lp, top
            return tok, None, None

        if logits.dtype != mx.float32:
            logits = logits.astype(mx.float32)
        logprob_vals = None
        if need_pen and generated_ids:
            mx.eval(logits, *extra)
            arr = np.array(logits, dtype=np.float32)
            counts = {}
            for t in generated_ids:
                counts[t] = counts.get(t, 0) + 1
            ids = np.fromiter(counts.keys(), dtype=np.int64)
            cnt = np.fromiter(counts.values(), dtype=np.float32)
            vals = arr[ids]
            if p.repetition_penalty != 1.0:
                vals = np.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
            if p.frequency_penalty:
                vals = vals - p.frequency_penalty * cnt
            if p.presence_penalty:
                vals = vals - p.presence_penalty
            arr[ids] = vals
            logits = mx.array(arr)
            if p.temperature <= 0:
                idx = int(np.argmax(arr))
                return idx, None, None

        greedy = p.temperature <= 0
        if greedy:
            if extra:
                arg = mx.argmax(logits)
                mx.eval(arg, *extra)
                idx = int(arg.item())
            else:
                idx = int(mx.argmax(logits).item())
            if p.logprobs:
                mx.eval(logits, *extra)
                arr = np.array(logits, dtype=np.float32)
                m = arr.max()
                lse = m + math.log(np.exp(arr - m).sum())
                lp = float(arr[idx] - lse)
                top = self._top_logprobs(arr, lse)
                return idx, lp, top
            return idx, None, None

        # GPU fast path for standard non-greedy sampling (temperature/min_p/
        # top_k/top_p, no penalties/logprobs).
        if not need_pen and not p.logprobs:
            x = logits.reshape(-1).astype(mx.float32)
            if p.temperature != 1.0:
                x = x / float(p.temperature)
            if p.min_p > 0.0:
                mx_max = mx.max(x)
                thr = mx_max + math.log(p.min_p)
                x = mx.where(x >= thr, x, mx.array(-1e30, dtype=mx.float32))
            need_sort = ((p.top_p < 1.0) or (p.top_k and p.top_k < self.V))
            if need_sort:
                order = mx.argsort(-x, axis=-1).astype(mx.int32)
                sx = mx.take(x, order, axis=-1)
                probs = mx.softmax(sx, axis=-1)
                keep = None
                if p.top_k and p.top_k < self.V:
                    keep = mx.arange(self.V, dtype=mx.int32) < int(p.top_k)
                    probs = mx.where(keep, probs, mx.array(0.0, dtype=mx.float32))
                if p.top_p < 1.0:
                    cum = mx.cumsum(probs, axis=-1)
                    prev = cum - probs
                    kp = (prev < p.top_p) | (mx.arange(self.V, dtype=mx.int32) == 0)
                    keep = kp if keep is None else (keep & kp)
                    probs = mx.where(kp, probs, mx.array(0.0, dtype=mx.float32))
                if keep is not None:
                    sx = mx.where(keep, sx, mx.array(-1e30, dtype=mx.float32))
                key, sub = mx.random.split(self._mx_key)
                self._mx_key = key
                out = mx.random.categorical(sx, axis=-1, key=sub)
                mx.eval(out, self._mx_key, *extra)
                pos = int(out.item())
                token = int(mx.take(order, mx.array(pos, dtype=mx.int32)).item())
                return token, None, None
            key, sub = mx.random.split(self._mx_key)
            self._mx_key = key
            out = mx.random.categorical(x, axis=-1, key=sub)
            mx.eval(out, self._mx_key, *extra)
            return int(out.item()), None, None

        # CPU path for penalties/logprobs: temperature scaling
        x = logits / float(p.temperature)
        # min_p mask: threshold on probability relative to max
        if p.min_p > 0.0:
            # logit >= max_logit + log(min_p)
            mx_max = mx.max(x)
            thr = mx_max + math.log(p.min_p)
            x = mx.where(x >= thr, x, mx.array(-1e30, dtype=mx.float32))
        # top_k via full sort if needed (and we can reuse for top_p)
        need_sort = (p.top_p < 1.0) or (p.top_k and p.top_k < self.V)
        if need_sort:
            order = mx.argsort(-x, axis=-1)
            sx = x[order]
            probs = mx.softmax(sx, axis=-1)
            if p.top_k and p.top_k < self.V:
                mask = mx.arange(self.V) < p.top_k
                probs = mx.where(mask, probs, mx.array(0.0, dtype=mx.float32))
            if p.top_p < 1.0:
                cum = mx.cumsum(probs, axis=-1)
                # keep tokens until previous cum >= top_p
                prev = cum - probs
                keep = prev < p.top_p
                # always keep at least the first token
                keep = keep | (mx.arange(self.V) == 0)
                probs = mx.where(keep, probs, mx.array(0.0, dtype=mx.float32))
            s = mx.sum(probs)
            probs = probs / s
            mx.eval(probs, *extra)
            pr = np.array(probs, dtype=np.float64)
            cdf = np.cumsum(pr)
            r = self.rng.random()
            k = int(np.searchsorted(cdf, r, side="right"))
            if k >= len(pr):
                k = len(pr) - 1
            token = int(np.array(order[k].astype(mx.int32)))
        else:
            mx.eval(x, *extra)
            xa = np.array(x, dtype=np.float32)
            m = xa.max()
            ex = np.exp(xa - m)
            sm = ex.sum()
            probs = ex / sm
            cdf = np.cumsum(probs)
            r = self.rng.random()
            token = int(np.searchsorted(cdf, r, side="right"))
            if token >= self.V:
                token = self.V - 1
            if p.logprobs:
                lse = m + math.log(sm)
                lp = float(xa[token] - lse)
                top = self._top_logprobs(xa, lse)
                return token, lp, top
            return token, None, None

        if p.logprobs:
            # approximate logprob under filtered distribution; recompute from full logits
            mx.eval(logits, *extra)
            xa = np.array(logits, dtype=np.float32) / max(p.temperature, 1e-6)
            m = xa.max()
            lse = m + math.log(np.exp(xa - m).sum())
            lp = float(xa[token] - lse)
            top = self._top_logprobs(xa, lse)
            return token, lp, top
        return token, None, None

    def _top_logprobs(self, xa: np.ndarray, lse: float):
        k = max(self.p.top_logprobs, 1)
        if k >= len(xa):
            idx = np.argsort(-xa)
        else:
            idx = np.argpartition(-xa, k)[:k]
            idx = idx[np.argsort(-xa[idx])]
        return [(int(i), float(xa[i] - lse)) for i in idx[:k]]
