# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Inference engine: prefill, decode, streaming, image injection."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import mlx.core as mx

from .config import resolve_max_model_len
from .model import Model, Session, BatchSession
from .sampling import Sampler, SamplingParams
from .tokenizer import Tokenizer, EOS_ID
from . import vision as vision_mod
from . import kernels as K
from .paged_kv import PagePool


@dataclass
class GenerationOutput:
    text: str
    tokens: list[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    reasoning_content: str | None = None
    logprobs: list | None = None
    prompt_time: float = 0.0
    decode_time: float = 0.0
    cached_tokens: int = 0


def _extract_thinking(text: str):
    """Split [THINK]...[/THINK] into reasoning_content and content."""
    marker = "[THINK]"
    pos = text.find(marker)
    if pos >= 0:
        end = text.find("[/THINK]", pos + len(marker))
        if end >= 0:
            think = text[pos + len(marker):end]
            rest = text[:pos] + text[end + len("[/THINK]"):]
            if rest.startswith("\n"):
                rest = rest[1:]
            return rest, think
        # unclosed thinking block
        think = text[pos + len(marker):]
        rest = text[:pos]
        return rest, think
    return text, None


def _mtp_choose_depth(rounds, last_probe, p_est, max_depth, probe_every=8,
                      threshold=0.6):
    """Choose speculative draft depth with backoff probing.

    p_est[di] tracks acceptance of draft position di; stuck depth-1 states
    recover via probes at full depth. Failed probes exponentially back off so
    permanently low-acceptance traffic does not pay frequent full-depth cost.
    """
    kdyn = 1
    for di in range(1, int(max_depth)):
        if p_est[di] >= threshold:
            kdyn += 1
        else:
            break
    probed = False
    if rounds < 4 or rounds - last_probe >= probe_every:
        kdyn = int(max_depth)
        last_probe = rounds
        probed = True
    return kdyn, last_probe, probed


def _np_logits_f32(logits: mx.array) -> np.ndarray:
    """Copy MLX BF16/F32 logits to NumPy F32 (works for CPU/GPU arrays)."""
    if logits.dtype == mx.bfloat16:
        raw = np.array(logits.view(mx.uint16))
        u = np.empty(raw.shape, dtype=np.uint32)
        u[:] = raw
        u <<= 16
        return u.view(np.float32)
    return np.array(logits, dtype=np.float32)


def _np_filtered_probs(x: np.ndarray, min_p: float, temp: float = 1.0):
    """Min-p filtered softmax over logits, avoiding a full x/temp copy."""
    x = x.astype(np.float32, copy=False)
    m = float(x.max())
    if not math.isfinite(m):
        raise RuntimeError("non-finite logits (max is NaN/Inf)")
    if min_p > 0.0:
        thr = m + float(temp) * math.log(float(min_p))
        idx = np.nonzero(x >= thr)[0]
    else:
        idx = np.arange(x.size, dtype=np.int64)
    vals = x[idx]
    if temp == 1.0:
        ex = np.exp(vals - m)
    else:
        ex = np.exp((vals - m) / float(temp))
    sm = float(ex.sum())
    if sm <= 0.0:
        idx = np.array([int(np.argmax(x))], dtype=np.int64)
        return idx, np.array([1.0], dtype=np.float32)
    return idx, (ex / sm).astype(np.float32)


def _np_logits_row_f32(raw_rows: np.ndarray | None, logits: mx.array,
                       row: int) -> np.ndarray:
    """Convert one verify-logits row lazily (skip unused rows)."""
    if raw_rows is not None:
        r = raw_rows[row]
        u = np.empty(r.shape, dtype=np.uint32)
        u[:] = r
        u <<= 16
        return u.view(np.float32)
    return np.array(logits[row], dtype=np.float32)


def _np_sample(idx: np.ndarray, probs: np.ndarray, rng: np.random.Generator) -> int:
    if idx.size == 1:
        return int(idx[0])
    cdf = np.cumsum(probs)
    r = rng.random() * float(cdf[-1])
    k = int(np.searchsorted(cdf, r, side="right"))
    if k >= idx.size:
        k = idx.size - 1
    return int(idx[k])


def _np_prob_of(idx: np.ndarray, probs: np.ndarray, tok: int) -> float:
    pos = int(np.searchsorted(idx, tok))
    if pos < idx.size and int(idx[pos]) == tok:
        return float(probs[pos])
    return 0.0


def _np_sample_residual(p_idx, p_probs, q_idx, q_probs, rng) -> int:
    union = np.union1d(p_idx, q_idx)
    pv = np.zeros(union.size, dtype=np.float32)
    qv = np.zeros(union.size, dtype=np.float32)
    pv[np.searchsorted(union, p_idx)] = p_probs
    qv[np.searchsorted(union, q_idx)] = q_probs
    resid = np.maximum(pv - qv, 0.0)
    s = float(resid.sum())
    if s <= 0.0:
        resid = pv
        s = float(resid.sum())
    if s <= 0.0:
        return int(union[0])
    resid /= s
    return _np_sample(union, resid, rng)


class _MTPGreedyState:
    """Stepwise greedy MTP decoder state for one prefilled request.

    ``step_round`` performs at most one speculative draft+verify round (after
    sampling the next token) and returns the newly emitted token ids.  The
    scheduler calls it between scheduler steps so new requests, cancellation,
    and TP control exchanges can preempt/hand off MTP transparently.  The
    target Session/MTP cache remain fully committed between rounds.
    """

    def __init__(self, engine, session, hidden, params, max_tokens,
                 work_len, stop_ids):
        self.engine = engine
        self.session = session
        self.params = params
        self.work_len = int(work_len)
        self.max_tokens = int(max_tokens)
        self.stop_ids = set(stop_ids or ())
        self.target_hidden = hidden[-1:]
        self.target_logits = engine._mtp_logits(self.target_hidden)[0]
        self.sampler = Sampler(params, engine.cfg.vocab_size)
        self.max_depth = max(1, int(engine.mtp_depth))
        self.p_est = [0.75, 0.65, 0.55][:self.max_depth]
        while len(self.p_est) < self.max_depth:
            self.p_est.append(0.4)
        self.depth_counts = [0] * self.max_depth
        self.last_probe = -100
        self.probe_every = 8
        self.rounds = 0
        self.proposed = 0
        self.accepted = 0
        self.produced_total = 0
        self.done = False

    def stats(self):
        return {
            "rounds": self.rounds,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "depth_counts": list(self.depth_counts),
        }

    def handoff_forced_token(self):
        return None

    def handoff_rng_state(self):
        return None

    def step_round(self):
        if self.done:
            return []
        engine = self.engine
        session = self.session
        token, _lp, _top = self.sampler.sample(self.target_logits, [])
        tokens = [token]
        if token in self.stop_ids or self.produced_total + 1 >= self.max_tokens:
            self.produced_total += 1
            self.done = True
            return tokens
        p = session.pos
        engine._ensure_capacity(
            session, min(self.work_len, p + self.max_depth + 2), self.work_len)
        kdyn, self.last_probe, probed = _mtp_choose_depth(
            self.rounds, self.last_probe, self.p_est, self.max_depth,
            self.probe_every)
        k = min(kdyn, self.work_len - p - 1)
        if k <= 0:
            emb = engine.model.embed_w[mx.array([token], dtype=mx.int32)]
            h1 = engine.model.forward_chunk(session, emb)
            self.target_hidden = h1[-1:]
            self.target_logits = engine._mtp_logits(h1[-1:])[0]
            self.rounds += 1
            self.produced_total += 1
            if self.produced_total >= self.max_tokens:
                self.done = True
            return tokens
        # Draft k tokens sequentially with the shared MTP layer.
        drafts: list[int] = []
        prev_h = self.target_hidden
        seed_tok = token
        for j in range(k):
            emb = engine.model.embed_w[mx.array([seed_tok], dtype=mx.int32)]
            dh = engine.mtp.draft_step(session.mtp, prev_h, emb, p - 1 + j)
            dlog = engine._mtp_logits(dh)[0]
            darg = mx.argmax(dlog)
            mx.eval(dh, dlog, darg, *engine._idx_cache_arrays(session))
            dtok = int(darg.item())
            drafts.append(dtok)
            prev_h = dh
            seed_tok = dtok
        verify_tokens = [token] + drafts
        vemb = engine.model.embed_w[mx.array(verify_tokens, dtype=mx.int32)]
        session.begin_capture_states()
        h_ver = engine.model.forward_chunk(session, vemb)
        logits_ver = engine._mtp_logits(h_ver)
        ids_ver = mx.argmax(logits_ver, axis=-1)
        mx.eval(h_ver, logits_ver, ids_ver)
        pred_ids = [int(x) for x in ids_ver.tolist()]
        acc = 0
        while acc < k and pred_ids[acc] == drafts[acc]:
            acc += 1
        for di in range(k):
            if di < acc:
                self.p_est[di] = 0.75 * self.p_est[di] + 0.25 * 1.0
            elif di == acc:
                self.p_est[di] = 0.75 * self.p_est[di] + 0.25 * 0.0
            else:
                break
        if probed:
            self.probe_every = 8 if acc >= 1 else min(64, self.probe_every * 2)
        self.depth_counts[k - 1] += 1
        accepted_count = acc + 1
        session.commit_gdp_states(accepted_count)
        session.pos = p + accepted_count
        last_idx = accepted_count - 1
        self.target_hidden = h_ver[last_idx:last_idx + 1]
        self.target_logits = logits_ver[last_idx]
        if acc > 0:
            next_ids = verify_tokens[1:1 + acc]
            next_emb = engine.model.embed_w[
                mx.array(next_ids, dtype=mx.int32)]
            engine.mtp.prefill_cache(session.mtp, h_ver[:acc], next_emb, p)
        self.rounds += 1
        self.proposed += k
        self.accepted += acc
        tokens.extend(drafts[:acc])
        self.produced_total += len(tokens)
        if self.produced_total >= self.max_tokens:
            self.done = True
        return tokens


class _MTPStochasticState:
    """Stepwise stochastic (min-p rejection sampling) MTP decoder state."""

    def __init__(self, engine, session, hidden, params, max_tokens,
                 work_len, stop_ids):
        self.engine = engine
        self.session = session
        self.params = params
        self.work_len = int(work_len)
        self.max_tokens = int(max_tokens)
        self.stop_ids = set(stop_ids or ())
        self.target_hidden = hidden[-1:]
        self.target_logits = engine._mtp_logits(self.target_hidden)[0]
        seed = params.seed
        if seed is None:
            seed_guess = (int(np.random.default_rng().integers(0, 2**31 - 1))
                          if engine.tp_rank == 0 else 0)
            if engine.tp_size > 1:
                seed = engine._dist_code(seed_guess)
            else:
                seed = seed_guess
        self.rng = np.random.default_rng(int(seed))
        self.temp = float(params.temperature)
        self.min_p = float(params.min_p)
        self.max_depth = max(1, int(engine.mtp_depth))
        self.p_est = [0.75, 0.65, 0.55][:self.max_depth]
        while len(self.p_est) < self.max_depth:
            self.p_est.append(0.4)
        self.depth_counts = [0] * self.max_depth
        self.last_probe = -100
        self.probe_every = 8
        self.rounds = 0
        self.proposed = 0
        self.accepted = 0
        self.produced_total = 0
        self.done = False
        self.pending_token: int | None = None
        self.gpu_sup = os.environ.get("CHONKMLX_GPU_SUPPORT", "1").lower() not in (
            "0", "false", "off", "no")
        self.gpu_cap = int(os.environ.get("CHONKMLX_GPU_SUPPORT_CAP", "1024"))

    def stats(self):
        return {
            "rounds": self.rounds,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "depth_counts": list(self.depth_counts),
        }

    def handoff_forced_token(self):
        return self.pending_token

    def handoff_rng_state(self):
        return self.rng.bit_generator.state

    def _support_from_logits(self, logits_row):
        arr = _np_logits_f32(logits_row)
        return _np_filtered_probs(arr, self.min_p, self.temp)

    def step_round(self):
        if self.done:
            return []
        engine = self.engine
        session = self.session
        temp, min_p = self.temp, self.min_p
        rng = self.rng
        gpu_sup, gpu_cap = self.gpu_sup, self.gpu_cap
        if self.pending_token is not None:
            token = self.pending_token
            self.pending_token = None
        else:
            t_row = _np_logits_f32(self.target_logits)
            t_idx, t_probs = _np_filtered_probs(t_row, min_p, temp)
            token = _np_sample(t_idx, t_probs, rng)
        tokens = [token]
        if token in self.stop_ids or self.produced_total + 1 >= self.max_tokens:
            self.produced_total += 1
            self.done = True
            return tokens
        p = session.pos
        engine._ensure_capacity(
            session, min(self.work_len, p + self.max_depth + 2), self.work_len)
        kdyn, self.last_probe, probed = _mtp_choose_depth(
            self.rounds, self.last_probe, self.p_est, self.max_depth,
            self.probe_every)
        k = min(kdyn, self.work_len - p - 1)
        if k <= 0:
            emb = engine.model.embed_w[mx.array([token], dtype=mx.int32)]
            h1 = engine.model.forward_chunk(session, emb)
            self.target_hidden = h1[-1:]
            self.target_logits = engine._mtp_logits(h1[-1:])[0]
            self.rounds += 1
            self.produced_total += 1
            if self.produced_total >= self.max_tokens:
                self.done = True
            return tokens
        drafts: list[int] = []
        q_supports = []
        prev_h = self.target_hidden
        seed_tok = token
        for j in range(k):
            emb = engine.model.embed_w[mx.array([seed_tok], dtype=mx.int32)]
            dh = engine.mtp.draft_step(session.mtp, prev_h, emb, p - 1 + j)
            if gpu_sup:
                dlog = engine._mtp_logits_gpu(dh)
                didx, dvals, dscr = K.minp_support_rows(
                    dlog, temp, min_p, cap=gpu_cap)
                mx.eval(dh, dlog, didx, dvals, dscr,
                        *engine._idx_cache_arrays(session))
                q_idx, q_probs = engine._supports_from_gpu(
                    didx, dvals, dscr, dlog, temp, min_p)[0]
            else:
                dlog = engine._mtp_logits(dh)[0]
                mx.eval(dh, dlog, *engine._idx_cache_arrays(session))
                q_idx, q_probs = self._support_from_logits(dlog)
            q_supports.append((q_idx, q_probs))
            dtok = _np_sample(q_idx, q_probs, rng)
            drafts.append(dtok)
            prev_h = dh
            seed_tok = dtok
        verify_tokens = [token] + drafts
        vemb = engine.model.embed_w[mx.array(verify_tokens, dtype=mx.int32)]
        session.begin_capture_states()
        h_ver = engine.model.forward_chunk(session, vemb)
        if gpu_sup:
            logits_ver = engine._mtp_logits_gpu(h_ver)
            vidx, vvals, vscr = K.minp_support_rows(
                logits_ver, temp, min_p, cap=gpu_cap)
            mx.eval(h_ver, logits_ver, vidx, vvals, vscr)
            p_supports = engine._supports_from_gpu(
                vidx, vvals, vscr, logits_ver, temp, min_p)
            raw_p = None
        else:
            logits_ver = engine._mtp_logits(h_ver)
            mx.eval(h_ver, logits_ver)
            raw_p = None
            if logits_ver.dtype == mx.bfloat16:
                raw_p = np.array(logits_ver.view(mx.uint16))
            p_supports = []
        acc = 0
        rejected = False
        for i in range(k):
            if gpu_sup:
                p_idx, p_probs = p_supports[i]
            else:
                p_row = _np_logits_row_f32(raw_p, logits_ver, i)
                p_idx, p_probs = _np_filtered_probs(p_row, min_p, temp)
                p_supports.append((p_idx, p_probs))
            q_idx, q_probs = q_supports[i]
            q_val = _np_prob_of(q_idx, q_probs, drafts[i])
            p_val = _np_prob_of(p_idx, p_probs, drafts[i])
            ratio = (p_val / q_val) if q_val > 0.0 else 0.0
            accept_prob = 1.0 if ratio >= 1.0 else max(0.0, ratio)
            if rng.random() < accept_prob:
                acc += 1
            else:
                rejected = True
                break
        for di in range(k):
            if di < acc:
                self.p_est[di] = 0.75 * self.p_est[di] + 0.25 * 1.0
            elif di == acc:
                self.p_est[di] = 0.75 * self.p_est[di] + 0.25 * 0.0
            else:
                break
        if probed:
            self.probe_every = 8 if acc >= 1 else min(64, self.probe_every * 2)
        self.depth_counts[k - 1] += 1
        accepted_count = acc + 1
        last_idx = accepted_count - 1
        session.commit_gdp_states(accepted_count)
        session.pos = p + accepted_count
        self.target_hidden = h_ver[last_idx:last_idx + 1]
        self.rounds += 1
        self.proposed += k
        self.accepted += acc
        if acc > 0:
            next_ids = verify_tokens[1:1 + acc]
            next_emb = engine.model.embed_w[
                mx.array(next_ids, dtype=mx.int32)]
            engine.mtp.prefill_cache(session.mtp, h_ver[:acc], next_emb, p)
        tokens.extend(drafts[:acc])
        if rejected:
            p_idx, p_probs = p_supports[acc]
            q_idx, q_probs = q_supports[acc]
            self.pending_token = _np_sample_residual(
                p_idx, p_probs, q_idx, q_probs, rng)
        else:
            if gpu_sup:
                pk_idx, pk_probs = p_supports[last_idx]
            else:
                pk_row = _np_logits_row_f32(raw_p, logits_ver, last_idx)
                pk_idx, pk_probs = _np_filtered_probs(pk_row, min_p, temp)
            self.pending_token = _np_sample(pk_idx, pk_probs, rng)
        self.produced_total += len(tokens)
        if self.produced_total >= self.max_tokens:
            self.done = True
        return tokens


class Engine:
    def __init__(self, weights_dir: str | Path, tokenizer_path: str | Path | None = None,
                 max_model_len: int | None = None, verbose: bool = True,
                 tp_group=None, quantize_gdp: str | bool = "mxfp8",
                 quantize_head: str | bool = "mxfp8",
                 approx_prefill: str = "auto",
                 approx_threshold: int = 32768,
                 approx_group_size: int = 256,
                 approx_reps: int = 4,
                 approx_tail: int = 32,
                 prefill_chunk_size: int = 2048,
                 warmup: bool = True,
                 use_mtp: bool | None = None,
                 mtp_depth: int = 3,
                 preserve_reasoning: bool | None = None,
                 kv_pool_mb: int | None = None,
                 defer_kv_pool: bool = False):
        self.weights_dir = Path(weights_dir)
        if tp_group is None:
            try:
                g = mx.distributed.init(strict=False)
                if g is not None and g.size() > 1:
                    tp_group = g
            except Exception:
                tp_group = None
        tp_size = int(tp_group.size()) if tp_group is not None else 1
        tp_rank = int(tp_group.rank()) if tp_group is not None else 0
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.model = Model(weights_dir, verbose=verbose, tp_size=tp_size,
                           tp_rank=tp_rank, tp_group=tp_group,
                           quantize_gdp=quantize_gdp, quantize_head=quantize_head)
        cfg = self.model.cfg
        self.cfg = cfg
        if tokenizer_path is None:
            if (self.weights_dir / "tekken.json").exists():
                tokenizer_path = self.weights_dir / "tekken.json"
            else:
                manifest = json.loads((self.weights_dir / "manifest.json").read_text())
                src = Path(manifest.get("source", ""))
                tokenizer_path = src / "tekken.json"
        if preserve_reasoning is None:
            strip = os.environ.get(
                "CHONKMLX_STRIP_REASONING", "").strip().lower() in (
                    "1", "true", "yes", "on")
            preserve_reasoning = not strip
        self.preserve_reasoning = bool(preserve_reasoning)
        self.tokenizer = Tokenizer(tokenizer_path,
                                   preserve_reasoning=self.preserve_reasoning)
        self.max_model_len = resolve_max_model_len(
            max_model_len, cfg.max_position_embeddings)
        self.approx_prefill = approx_prefill
        self.approx_threshold = int(approx_threshold)
        self.approx_group_size = int(approx_group_size)
        self.approx_reps = int(approx_reps)
        self.approx_tail = int(approx_tail)
        self.prefill_chunk_size = max(2048, int(prefill_chunk_size))
        self.mtp = None
        self.mtp_depth = int(mtp_depth)
        if use_mtp is None:
            use_mtp = os.environ.get("CHONKMLX_MTP", "").lower() in (
                "1", "true", "yes", "on")
        if use_mtp:
            from .mtp import MTPHead
            self.mtp = MTPHead(self.model)
        if warmup:
            t_warm = time.perf_counter()
            self._warmup()
            if verbose:
                print(f"[engine] warmed up in {time.perf_counter() - t_warm:.2f}s", flush=True)
        self.kv_pool_mb = None
        if not defer_kv_pool:
            self.init_kv_pool(kv_pool_mb)

    def init_kv_pool(self, budget_mb: int | None = None):
        if getattr(self.model, "kv_pool", None) is not None:
            return
        cfg = self.cfg
        include_mtp = self.mtp is not None
        slots = len(self.model.dsa_layer_indices) + (1 if include_mtp else 0)
        bpt = slots * (2 * int(cfg.n_kv_heads) * int(cfg.head_dim)
                       + int(cfg.index_head_dim)) * 2
        if budget_mb is None:
            want = int(self.max_model_len) * bpt * 6
            try:
                from .memory import resolve_budgets, MB
                plan = resolve_budgets(self, self.max_model_len)
                avail = int(plan["available_mb"]) * MB
            except Exception:
                avail = want
            budget = max(2 * bpt * 2048, min(want, avail))
        else:
            budget = int(budget_mb) * 1024 * 1024
        self.model.kv_pool = PagePool(
            self.model, budget, include_mtp=include_mtp)
        self.kv_pool_mb = round(budget / (1024 * 1024), 1)

    def _warmup(self):
        """Materialize lazy weights and JIT-compile the main prefill/decode
        kernels once at startup, so the first request's prompt_time is real
        prefill compute rather than cold disk load + kernel compilation."""
        from .model import Session
        cfg = self.cfg
        max_len = max(2, min(self.max_model_len, 256))
        warm_idx_len = max_len
        if self.max_model_len > cfg.index_topk:
            # Need capacity > index_topk so indexer caches exist and their
            # slice_update kernels compile before the first request.
            warm_idx_len = min(self.max_model_len, cfg.index_topk + 4)
        # Warm MTP before target compile paths (TP target warmup followed by
        # MTP warmup can trigger a JACCL collective ordering issue).
        if self.mtp is not None:
            self.mtp.materialize()
            # Warm MTP cache fill + draft step (compiles MTP MoE/T1 paths).
            mc = self.mtp.new_cache(warm_idx_len)
            emb2 = self.model.embed_w[mx.array([0, 0], dtype=mx.int32)]
            hid2 = mx.zeros((2, cfg.hidden_size), dtype=mx.bfloat16)
            self.mtp.prefill_cache(mc, hid2, emb2, 0)
            mx.eval(mc["k"], mc["v"])
            hd = self.mtp.draft_step(mc, hid2[:1], emb2[:1], 2)
            dl = self._mtp_logits_gpu(hd)
            widx, wvals, wscr = K.minp_support_rows(dl, 1.0, 0.005, cap=1024)
            mc_idx = [mc["idx_k"]] if mc.get("idx_k") is not None else []
            mx.eval(hd, dl, widx, wvals, wscr, *mc_idx)
            del widx, wvals, wscr, mc_idx
            # Warm GDP state-history kernel and compiled small-T MoE/dense
            # paths used by speculative verification (T=2 and max verify T).
            t_verify = min(4, max(2, self.mtp_depth + 1), max_len)
            verify_Ts = sorted({2, t_verify}) if max_len >= 2 else []
            verify_Ts = [tv for tv in verify_Ts if tv <= max_len]
            for tv in verify_Ts:
                vs = Session(self.model, warm_idx_len)
                vs.begin_capture_states()
                vemb = self.model.embed_w[mx.array([0] * tv, dtype=mx.int32)]
                vh = self.model.forward_chunk(vs, vemb)
                vl = self.model.logits(vh, out_fp32=False)
                mx.eval(vh, vl, *self._idx_cache_arrays(vs))
                vs.commit_gdp_states(min(tv, self.mtp_depth + 1))
                del vs, vemb, vh, vl
            if self.max_model_len > cfg.index_topk:
                # Compile sparse DSA/indexer paths before the first request so
                # crossing context=index_topk does not trigger JIT latency.
                sp_pos = cfg.index_topk - 1
                sp_sess = Session(self.model, warm_idx_len)
                sp_sess.pos = sp_pos
                sp_sess.begin_capture_states()
                sp_emb = self.model.embed_w[mx.array([0, 0], dtype=mx.int32)]
                sp_h = self.model.forward_chunk(sp_sess, sp_emb)
                sp_l = self.model.logits(sp_h, out_fp32=False)
                mx.eval(sp_h, sp_l, *self._idx_cache_arrays(sp_sess))
                sp_sess.commit_gdp_states(2)
                del sp_sess, sp_emb, sp_h, sp_l
                sp_mc = self.mtp.new_cache(warm_idx_len)
                sp_h0 = mx.zeros((1, cfg.hidden_size), dtype=mx.bfloat16)
                sp_e1 = self.model.embed_w[mx.array([0], dtype=mx.int32)]
                sp_dh = self.mtp.draft_step(sp_mc, sp_h0, sp_e1, cfg.index_topk)
                sp_dl = self._mtp_logits_gpu(sp_dh)
                sp_idx = [sp_mc["idx_k"]] if sp_mc.get("idx_k") is not None else []
                mx.eval(sp_dh, sp_dl, *sp_idx)
                del sp_mc, sp_h0, sp_e1, sp_dh, sp_dl, sp_idx
            del mc, emb2, hid2, hd, dl
        sess = Session(self.model, max_len)
        nt = min(16, max_len - 1)
        toks = [0] * nt
        emb = self.model.embed_w[mx.array(toks, dtype=mx.int32)]
        h = self.model.forward_chunk(sess, emb)
        mx.eval(h)
        del sess, emb, h
        # T=1 decode path (also covers LM head and T=1 custom kernels).
        sess1 = Session(self.model, max_len)
        sess1.pos = nt
        emb1 = self.model.embed_w[mx.array([0], dtype=mx.int32)]
        h1 = self.model.forward_chunk(sess1, emb1)
        logits = self.model.logits(h1, out_fp32=False)
        mx.eval(logits)
        del sess1, emb1, h1, logits

    # --------------------------- embedding input ---------------------------
    def _prepare_features(self, images):
        """Encode all images into one concatenated feature table [N_img_tokens, H]."""
        if not images:
            return None
        feats = []
        for img in images:
            f = vision_mod.encode_image(self.model, img)
            mx.eval(f)
            feats.append(f)
        if not feats:
            return None
        return mx.concatenate(feats, axis=0)

    def _embed_chunk(self, ids: list[int], feat_table, feat_row: np.ndarray | None, start: int):
        ids_arr = mx.array(np.asarray(ids, dtype=np.int32))
        emb = self.model.embed_w[ids_arr]
        if feat_table is not None and feat_row is not None:
            sl = feat_row[start:start + len(ids)]
            img_mask = sl >= 0
            if img_mask.any():
                rows = mx.array(np.maximum(sl, 0).astype(np.int32))
                f_emb = mx.take(feat_table, rows, axis=0)
                mask = mx.array(img_mask)[:, None]
                emb = mx.where(mask, f_emb, emb)
        return emb

    def _init_vision_rows(self, ids: list[int], images):
        if not images:
            return None, None
        feat_table = self._prepare_features(images)
        n_img_tokens = int(feat_table.shape[0])
        img_positions = np.array([i for i, t in enumerate(ids) if t == self.cfg.image_token_id], dtype=np.int64)
        if len(img_positions) != n_img_tokens:
            raise ValueError(f"image token count mismatch: prompt has {len(img_positions)} IMG tokens, "
                             f"vision encoder produced {n_img_tokens} embeddings")
        feat_row = np.full(len(ids), -1, dtype=np.int32)
        feat_row[img_positions] = np.arange(n_img_tokens, dtype=np.int32)
        return feat_table, feat_row

    # --------------------------- generation ---------------------------
    def generate(self, prompt_ids: list[int] | None = None, images=None,
                 messages: list[dict] | None = None, tools=None,
                 reasoning_effort: str | None = None, response_format=None,
                 params: SamplingParams | None = None, stream: bool = False):
        params = params or SamplingParams()
        prompt_images = images
        if messages is not None:
            prompt_ids, prompt_images = self.tokenizer.encode_chat(
                messages, tools=tools, reasoning_effort=reasoning_effort,
                response_format=response_format)
        if prompt_ids is None:
            raise ValueError("provide prompt_ids or messages")
        gen = (self._run_tp(prompt_ids, prompt_images, params, stream)
               if self.tp_size > 1 else self._run(prompt_ids, prompt_images, params, stream))
        if stream:
            return gen
        result = None
        for ev in gen:
            if ev["type"] == "done":
                result = ev["result"]
        return result

    def _chunk_plan(self, total_len: int):
        if total_len <= self.cfg.index_topk:
            return [total_len]
        chunks = []
        first = min(total_len, self.cfg.index_topk)
        chunks.append(first)
        pos = first
        sparse_chunk = 2048
        while pos < total_len:
            n = min(sparse_chunk, total_len - pos)
            chunks.append(n)
            pos += n
        return chunks

    def _alloc_len(self, n_prompt: int, params: SamplingParams) -> int:
        if n_prompt > self.max_model_len:
            raise ValueError(f"prompt length {n_prompt} exceeds max_model_len {self.max_model_len}")
        mt = params.max_tokens
        if mt is None or mt < 0:
            return self.max_model_len
        need = n_prompt + max(1, mt)
        return max(n_prompt + 1, min(self.max_model_len, need))

    _CACHE_INIT_LEN = 65536

    def _initial_cache_len(self, n_prompt: int, max_len: int) -> int:
        """Initial cache capacity: avoid allocating huge max_model_len KV
        buffers for short/medium generations; grow on demand."""
        if max_len <= n_prompt:
            return max_len
        cap = min(max_len, max(self._CACHE_INIT_LEN, n_prompt + 2048))
        return min(max_len, max(n_prompt + 1, cap))

    def _ensure_capacity(self, session, need: int, max_len: int) -> None:
        if need <= session.max_seq_len:
            return
        new_cap = min(max_len, max(int(need), int(session.max_seq_len) * 2))
        if new_cap <= session.max_seq_len:
            return
        session.prefetch_alloc(new_cap)
        mtp_cache = getattr(session, "mtp", None)
        if mtp_cache is not None and self.mtp is not None:
            self.mtp.prefetch_alloc(mtp_cache, new_cap)

    def _use_approx_prefill(self, n_prompt: int) -> bool:
        mode = str(self.approx_prefill).lower()
        if mode == "off":
            return False
        if mode == "on":
            return n_prompt > max(self.approx_tail, 2048)
        # auto: only for long prompts where exact O(T^2) indexer prefill gets costly
        return n_prompt >= self.approx_threshold and n_prompt > self.approx_tail

    def _mtp_prefill_chunk(self, session, hidden, global_pos: int, n_prompt: int,
                           prompt_ids: list[int], feat_table, feat_row):
        if getattr(session, "mtp", None) is None or self.mtp is None:
            return
        T = int(hidden.shape[0])
        end = global_pos + T
        if end < n_prompt:
            n_fill = T
            next_ids = prompt_ids[global_pos + 1:end + 1]
        elif end == n_prompt:
            n_fill = T - 1
            next_ids = prompt_ids[global_pos + 1:n_prompt]
        else:
            n_fill = 0
            next_ids = []
        if n_fill > 0:
            nxt_emb = self._embed_chunk(next_ids, feat_table, feat_row, global_pos + 1)
            self.mtp.prefill_cache(session.mtp, hidden[:n_fill], nxt_emb, global_pos)
            cache = session.mtp
            if cache.get("paged") is None:
                mx.eval(cache["k"], cache["v"])

    def _prefill(self, session: Session, prompt_ids: list[int],
                 feat_table, feat_row):
        """Run prompt prefill, splitting a long prompt into approximate bulk +
        exact tail decode steps."""
        n_prompt = len(prompt_ids)
        hidden = None
        pos = 0
        if self._use_approx_prefill(n_prompt):
            bulk_n = n_prompt - max(0, self.approx_tail)
            for c in session.dsa.values():
                c["approx_prefill"] = True
                c["approx_group_size"] = self.approx_group_size
                c["approx_reps"] = self.approx_reps
            plan = []
            p0 = 0
            while p0 < bulk_n:
                csz = min(self.prefill_chunk_size, bulk_n - p0)
                plan.append(csz)
                p0 += csz
            for csz in plan:
                ids_chunk = prompt_ids[pos:pos + csz]
                emb = self._embed_chunk(ids_chunk, feat_table, feat_row, pos)
                hidden = self.model.forward_chunk(session, emb)
                mx.eval(hidden)
                self._mtp_prefill_chunk(session, hidden, pos, n_prompt,
                                        prompt_ids, feat_table, feat_row)
                pos += csz
            for c in session.dsa.values():
                c["approx_prefill"] = False
            # Process the final tail tokens exactly (T=1 decode path) so the
            # last prompt token uses the exact indexer/top-k and the question
            # tokens are not approximated.
            for idx_global in range(bulk_n, n_prompt):
                emb = self._embed_chunk([prompt_ids[idx_global]], feat_table, feat_row, idx_global)
                hidden = self.model.forward_chunk(session, emb)
                mx.eval(hidden)
                self._mtp_prefill_chunk(session, hidden, idx_global, n_prompt,
                                        prompt_ids, feat_table, feat_row)
            return hidden
        for csz in self._chunk_plan(n_prompt):
            ids_chunk = prompt_ids[pos:pos + csz]
            emb = self._embed_chunk(ids_chunk, feat_table, feat_row, pos)
            hidden = self.model.forward_chunk(session, emb)
            mx.eval(hidden)
            self._mtp_prefill_chunk(session, hidden, pos, n_prompt,
                                    prompt_ids, feat_table, feat_row)
            pos += csz
        return hidden

    def _prefill_suffix(self, session: Session, prompt_ids: list[int],
                        start: int, feat_table, feat_row):
        """Prefill prompt_ids[start:] into a session whose state is restored at start."""
        n_prompt = len(prompt_ids)
        start = int(start)
        if start < 0 or start > n_prompt:
            raise ValueError(f"invalid prefill suffix start {start}/{n_prompt}")
        if start == n_prompt:
            return None
        hidden = None
        if self._use_approx_prefill(n_prompt):
            tail = max(0, min(int(self.approx_tail), n_prompt - start))
            bulk_n = n_prompt - tail
            pos = start
            if bulk_n > pos:
                for c in session.dsa.values():
                    c["approx_prefill"] = True
                    c["approx_group_size"] = self.approx_group_size
                    c["approx_reps"] = self.approx_reps
                while pos < bulk_n:
                    csz = min(self.prefill_chunk_size, bulk_n - pos)
                    ids_chunk = prompt_ids[pos:pos + csz]
                    emb = self._embed_chunk(ids_chunk, feat_table, feat_row, pos)
                    hidden = self.model.forward_chunk(session, emb)
                    mx.eval(hidden)
                    self._mtp_prefill_chunk(session, hidden, pos, n_prompt,
                                            prompt_ids, feat_table, feat_row)
                    pos += csz
                for c in session.dsa.values():
                    c["approx_prefill"] = False
            for idx_global in range(pos, n_prompt):
                emb = self._embed_chunk([prompt_ids[idx_global]], feat_table, feat_row, idx_global)
                hidden = self.model.forward_chunk(session, emb)
                mx.eval(hidden)
                self._mtp_prefill_chunk(session, hidden, idx_global, n_prompt,
                                        prompt_ids, feat_table, feat_row)
            return hidden
        pos = start
        while pos < n_prompt:
            csz = min(int(self.prefill_chunk_size), n_prompt - pos)
            ids_chunk = prompt_ids[pos:pos + csz]
            emb = self._embed_chunk(ids_chunk, feat_table, feat_row, pos)
            hidden = self.model.forward_chunk(session, emb)
            mx.eval(hidden)
            self._mtp_prefill_chunk(session, hidden, pos, n_prompt,
                                    prompt_ids, feat_table, feat_row)
            pos += csz
        return hidden

    def _mtp_prefill_with_prefix(self, prompt_ids, images, params, prefix_cache):
        """Shared MTP prefill with optional prefix-cache restore/capture."""
        cfg = self.cfg
        n_prompt = len(prompt_ids)
        base_alloc = self._alloc_len(n_prompt, params)
        work_len = min(cfg.max_position_embeddings,
                       base_alloc + self.mtp_depth + 2)
        init_len = self._initial_cache_len(n_prompt, work_len)
        session = Session(self.model, init_len)
        session.mtp = self.mtp.new_cache(init_len, session.page_table)
        feat_table, feat_row = self._init_vision_rows(prompt_ids, images)
        t0 = time.perf_counter()
        prefix_match = 0
        entry = None
        if prefix_cache is not None and not images:
            use_idx = base_alloc > cfg.index_topk
            match_len, entry = prefix_cache.lookup(
                prompt_ids, require_indexer=use_idx, require_mtp=True)
            if match_len > 0 and entry is not None:
                if hasattr(entry, "page_ids"):
                    snap = {
                        "length": entry.length, "paged": True,
                        "page_ids": entry.page_ids, "gdp": entry.gdp,
                        "last_hidden": entry.last_hidden,
                        "has_mtp": entry.has_mtp,
                    }
                else:
                    snap = {
                        "length": entry.length, "dsa": entry.dsa,
                        "gdp": entry.gdp, "last_hidden": entry.last_hidden,
                        "mtp": entry.mtp, "has_mtp": entry.has_mtp,
                    }
                session.restore_prefix_snapshot(snap)
                prefix_match = match_len
                if match_len == n_prompt:
                    hidden = entry.last_hidden
                else:
                    first_ids = prompt_ids[match_len:match_len + 1]
                    first_emb = self._embed_chunk(
                        first_ids, feat_table, feat_row, match_len)
                    self.mtp.prefill_cache(
                        session.mtp, entry.last_hidden, first_emb, match_len - 1)
                    if session.mtp.get("paged") is None:
                        mc_idx = ([session.mtp["idx_k"]]
                                  if session.mtp.get("idx_k") is not None else [])
                        mx.eval(session.mtp["k"], session.mtp["v"], *mc_idx)
                    hidden = self._prefill_suffix(
                        session, prompt_ids, match_len, feat_table, feat_row)
            else:
                hidden = self._prefill(session, prompt_ids, feat_table, feat_row)
        else:
            hidden = self._prefill(session, prompt_ids, feat_table, feat_row)
        prompt_time = time.perf_counter() - t0
        if (prefix_cache is not None and not images and
                prefix_match < n_prompt and prefix_cache.enabled and
                n_prompt >= prefix_cache.min_tokens):
            try:
                snap = session.capture_prefix_snapshot(n_prompt, hidden[-1:])
                if snap.get("paged"):
                    prefix_cache.insert_paged(prompt_ids, snap)
                else:
                    prefix_cache.insert(
                        prompt_ids, snap["dsa"], snap["gdp"], snap["last_hidden"],
                        snap["nbytes"], snap["has_indexer"],
                        mtp=snap.get("mtp"), has_mtp=snap.get("has_mtp", False))
            except Exception as e:
                print(f"[prefix-cache] MTP snapshot failed: {e}", flush=True)
        return session, hidden, work_len, base_alloc, prompt_time, prefix_match

    def _mtp_logits(self, hidden: mx.array) -> mx.array:
        """Full-vocab logits [T,V] (single-node or TP gathered), evaluated."""
        local = self.model.logits(hidden, out_fp32=False)
        if self.tp_size <= 1:
            return local
        if local.shape[0] == 1:
            full = mx.distributed.all_gather(local[0], group=self.tp_group)
            mx.eval(full)
            return full.reshape(1, -1)
        lt = mx.contiguous(local.T)
        full_t = mx.distributed.all_gather(lt, group=self.tp_group)
        full = mx.contiguous(full_t.T)
        mx.eval(full)
        return full

    def _mtp_logits_gpu(self, hidden: mx.array) -> mx.array:
        """Lazy full-vocab logits [T,V] on GPU (no internal eval).

        Keeping logits on GPU lets the min-p support kernel run in the same
        eval graph as the forward pass, avoiding extra GPU idle gaps that
        trigger macOS GPU clock decay in long TP decode loops.
        """
        local = self.model.logits(hidden, out_fp32=False)
        if self.tp_size <= 1:
            return local
        if local.shape[0] == 1:
            full_t = mx.distributed.all_gather(local[0], group=self.tp_group)
            return mx.contiguous(full_t.reshape(1, -1))
        lt = mx.contiguous(local.T)
        full_t = mx.distributed.all_gather(lt, group=self.tp_group)
        return mx.contiguous(full_t.T)

    @staticmethod
    def _support_from_compact_gpu(idx_np, vals_np, count, overflow, row,
                                  full, temp, min_p):
        if overflow or count <= 0:
            # Rare overflow when >cap tokens pass min_p: exact CPU fallback.
            return _np_filtered_probs(_np_logits_f32(full[row]), min_p, temp)
        ii = idx_np[row, :count].astype(np.int64)
        vv = vals_np[row, :count]
        if not np.isfinite(vv).all():
            raise RuntimeError("non-finite logits in GPU min-p support")
        order = np.argsort(ii)
        ii = ii[order]
        vv = vv[order]
        m = float(vv.max())
        if temp == 1.0:
            ex = np.exp(vv - m)
        else:
            ex = np.exp((vv - m) / float(temp))
        sm = float(ex.sum())
        return ii, (ex / sm).astype(np.float32)

    def _supports_from_gpu(self, idx, vals, scratch, full, temp, min_p):
        idx_np = np.array(idx)
        vals_np = np.array(vals)
        sc = np.array(scratch)
        T = int(idx_np.shape[0])
        return [
            self._support_from_compact_gpu(
                idx_np, vals_np, int(sc[r]), int(sc[16 + r]), r,
                full, temp, min_p)
            for r in range(T)
        ]

    @staticmethod
    def _idx_cache_arrays(session) -> list:
        """Pending dense-phase indexer-K cache writes.

        Dense DSA attention does not read idx_k, so its lazy slice_update chain
        would otherwise accumulate until the first sparse step (~90ms hitch at
        context 2048).  Including these arrays in the next existing draft eval
        materializes them incrementally in the same GPU eval graph (no extra
        sync).
        """
        out = []
        for c in session.dsa.values():
            ik = c.get("idx_k")
            if ik is not None:
                out.append(ik)
        mtp_c = getattr(session, "mtp", None)
        if mtp_c is not None:
            ik = mtp_c.get("idx_k")
            if ik is not None:
                out.append(ik)
        return out

    def _new_mtp_state(self, session, hidden, params, *, max_tokens,
                       work_len, base_alloc=0, stop_ids=None):
        """Create a stepwise MTP decoder state for a prefilled request."""
        if params.temperature <= 0.0:
            return _MTPGreedyState(
                self, session, hidden, params, max_tokens, work_len, stop_ids)
        return _MTPStochasticState(
            self, session, hidden, params, max_tokens, work_len, stop_ids)

    def _run_mtp_greedy(self, prompt_ids: list[int], images, params: SamplingParams,
                        stream: bool = False, prefix_cache=None):
        cfg = self.cfg
        n_prompt = len(prompt_ids)
        session, hidden, work_len, base_alloc, prompt_time, prefix_match = \
            self._mtp_prefill_with_prefix(prompt_ids, images, params, prefix_cache)
        target_hidden = hidden[-1:]
        target_logits = self._mtp_logits(hidden[-1:])[0]
        sampler = Sampler(params, cfg.vocab_size)
        stop_ids = {EOS_ID}
        if params.stop_token_ids:
            stop_ids.update(params.stop_token_ids)
        max_tokens = params.max_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = max(1, base_alloc - n_prompt)
        max_tokens = int(max_tokens)
        stop_strs = params.stop or []
        max_stop_len = max((len(st) for st in stop_strs), default=0)
        inc = self.tokenizer.incremental_decoder() if (stream or stop_strs) else None
        emitted_len = 0
        emitted_text = ""
        allow_event = (self.tp_size <= 1 or self.tp_rank == 0)

        def emit_decoded(tok):
            nonlocal emitted_len, emitted_text
            hit_stop = None
            ev = None
            new_text = inc.add(tok)
            for st in stop_strs:
                idx = new_text.find(st)
                if idx >= 0:
                    hit_stop = idx if hit_stop is None else min(hit_stop, idx)
            if stream and allow_event:
                safe_len = hit_stop if hit_stop is not None else len(new_text)
                if hit_stop is None:
                    if new_text.endswith("\ufffd"):
                        safe_len = max(emitted_len, len(new_text) - 1)
                    if max_stop_len > 1:
                        safe_len = max(emitted_len, min(safe_len, len(new_text) - (max_stop_len - 1)))
                safe_len = max(safe_len, emitted_len)
                if safe_len > emitted_len:
                    chunk = new_text[emitted_len:safe_len]
                    emitted_text += chunk
                    emitted_len = safe_len
                    ev = {"type": "token", "id": tok, "text": chunk,
                          "t": time.perf_counter()}
            return hit_stop, ev
        generated: list[int] = []
        finish_reason = "length"
        rounds = 0
        proposed = 0
        accepted = 0
        max_depth = max(1, int(self.mtp_depth))
        p_est = [0.75, 0.65, 0.55][:max_depth]
        while len(p_est) < max_depth:
            p_est.append(0.4)
        depth_counts = [0] * max_depth
        last_probe = -100
        probe_every = 8
        decode_start = time.perf_counter()
        while len(generated) < max_tokens:
            token, _lp, _top = sampler.sample(target_logits, generated)
            if token in stop_ids:
                finish_reason = "stop"
                break
            generated.append(token)
            if inc is not None:
                hit_stop, ev = emit_decoded(token)
                if ev is not None:
                    yield ev
                if hit_stop is not None:
                    finish_reason = "stop"
                    break
            if len(generated) >= max_tokens:
                finish_reason = "length"
                break
            p = session.pos
            self._ensure_capacity(
                session, min(work_len, p + max_depth + 2), work_len)
            kdyn, last_probe, probed = _mtp_choose_depth(
                rounds, last_probe, p_est, max_depth, probe_every)
            k = min(kdyn, work_len - p - 1)
            if k <= 0:
                emb = self.model.embed_w[mx.array([token], dtype=mx.int32)]
                h1 = self.model.forward_chunk(session, emb)
                target_hidden = h1[-1:]
                target_logits = self._mtp_logits(h1[-1:])[0]
                continue
            # Draft k tokens sequentially with the shared MTP layer.
            drafts: list[int] = []
            prev_h = target_hidden
            seed = token
            for j in range(k):
                emb = self.model.embed_w[mx.array([seed], dtype=mx.int32)]
                dh = self.mtp.draft_step(session.mtp, prev_h, emb, p - 1 + j)
                dlog = self._mtp_logits(dh)[0]
                darg = mx.argmax(dlog)
                mx.eval(dh, dlog, darg, *self._idx_cache_arrays(session))
                dtok = int(darg.item())
                drafts.append(dtok)
                prev_h = dh
                seed = dtok
            verify_tokens = [token] + drafts
            vemb = self.model.embed_w[mx.array(verify_tokens, dtype=mx.int32)]
            session.begin_capture_states()
            h_ver = self.model.forward_chunk(session, vemb)
            logits_ver = self._mtp_logits(h_ver)
            ids_ver = mx.argmax(logits_ver, axis=-1)
            mx.eval(h_ver, logits_ver, ids_ver)
            pred_ids = [int(x) for x in ids_ver.tolist()]
            acc = 0
            while acc < k and pred_ids[acc] == drafts[acc]:
                acc += 1
            for di in range(k):
                if di < acc:
                    p_est[di] = 0.75 * p_est[di] + 0.25 * 1.0
                elif di == acc:
                    p_est[di] = 0.75 * p_est[di] + 0.25 * 0.0
                else:
                    break
            if probed:
                probe_every = 8 if acc >= 1 else min(64, probe_every * 2)
            depth_counts[k - 1] += 1
            accepted_count = acc + 1
            session.commit_gdp_states(accepted_count)
            session.pos = p + accepted_count
            last_idx = accepted_count - 1
            target_hidden = h_ver[last_idx:last_idx + 1]
            target_logits = logits_ver[last_idx]
            if acc > 0:
                next_ids = verify_tokens[1:1 + acc]
                next_emb = self.model.embed_w[mx.array(next_ids, dtype=mx.int32)]
                self.mtp.prefill_cache(session.mtp, h_ver[:acc], next_emb, p)
            rounds += 1
            proposed += k
            accepted += acc
            stop_hit = False
            for dt in drafts[:acc]:
                if dt in stop_ids:
                    finish_reason = "stop"
                    stop_hit = True
                    break
                generated.append(dt)
                if inc is not None:
                    hit_stop, ev = emit_decoded(dt)
                    if ev is not None:
                        yield ev
                    if hit_stop is not None:
                        finish_reason = "stop"
                        stop_hit = True
                        break
                if len(generated) >= max_tokens:
                    finish_reason = "length"
                    stop_hit = True
                    break
            if stop_hit:
                break
        decode_time = time.perf_counter() - decode_start
        self.last_mtp_stats = {
            "rounds": rounds,
            "proposed": proposed,
            "accepted": accepted,
            "depth_counts": depth_counts,
        }
        full_text = self.tokenizer.decode(generated)
        for st in stop_strs:
            idx = full_text.find(st)
            if idx >= 0:
                full_text = full_text[:idx]
                finish_reason = "stop"
                break
        if stream and allow_event and len(full_text) > emitted_len:
            chunk = full_text[emitted_len:]
            emitted_len = len(full_text)
            emitted_text += chunk
            yield {"type": "token", "id": generated[-1] if generated else -1,
                   "text": chunk, "t": time.perf_counter()}
        if self.tp_size > 1 and self.tp_rank != 0:
            result = GenerationOutput(
                text="", tokens=[], prompt_tokens=n_prompt,
                completion_tokens=0, finish_reason="stop",
                prompt_time=prompt_time, decode_time=decode_time,
                cached_tokens=prefix_match,
            )
        else:
            content, reasoning = _extract_thinking(full_text)
            result = GenerationOutput(
                text=content,
                tokens=generated,
                prompt_tokens=n_prompt,
                completion_tokens=len(generated),
                finish_reason=finish_reason,
                reasoning_content=reasoning,
                logprobs=None,
                prompt_time=prompt_time,
                decode_time=decode_time,
                cached_tokens=prefix_match,
            )
        yield {"type": "done", "result": result}

    def _run_mtp_stochastic(self, prompt_ids: list[int], images, params: SamplingParams,
                            stream: bool = False, prefix_cache=None):
        cfg = self.cfg
        n_prompt = len(prompt_ids)
        session, hidden, work_len, base_alloc, prompt_time, prefix_match = \
            self._mtp_prefill_with_prefix(prompt_ids, images, params, prefix_cache)
        target_hidden = hidden[-1:]
        target_logits = self._mtp_logits(hidden[-1:])[0]
        stop_ids = {EOS_ID}
        if params.stop_token_ids:
            stop_ids.update(params.stop_token_ids)
        max_tokens = params.max_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = max(1, base_alloc - n_prompt)
        max_tokens = int(max_tokens)
        seed = params.seed
        if seed is None:
            seed_guess = (int(np.random.default_rng().integers(0, 2**31 - 1))
                          if self.tp_rank == 0 else 0)
            if self.tp_size > 1:
                seed = self._dist_code(seed_guess)
            else:
                seed = seed_guess
        rng = np.random.default_rng(int(seed))
        temp = float(params.temperature)
        min_p = float(params.min_p)

        def support_from_logits(logits_row):
            arr = _np_logits_f32(logits_row)
            return _np_filtered_probs(arr, min_p, temp)

        stop_strs = params.stop or []
        max_stop_len = max((len(st) for st in stop_strs), default=0)
        inc = self.tokenizer.incremental_decoder() if (stream or stop_strs) else None
        emitted_len = 0
        emitted_text = ""
        allow_event = (self.tp_size <= 1 or self.tp_rank == 0)

        def emit_decoded(tok):
            nonlocal emitted_len, emitted_text
            hit_stop = None
            ev = None
            new_text = inc.add(tok)
            for st in stop_strs:
                idx = new_text.find(st)
                if idx >= 0:
                    hit_stop = idx if hit_stop is None else min(hit_stop, idx)
            if stream and allow_event:
                safe_len = hit_stop if hit_stop is not None else len(new_text)
                if hit_stop is None:
                    if new_text.endswith("\ufffd"):
                        safe_len = max(emitted_len, len(new_text) - 1)
                    if max_stop_len > 1:
                        safe_len = max(emitted_len, min(safe_len, len(new_text) - (max_stop_len - 1)))
                safe_len = max(safe_len, emitted_len)
                if safe_len > emitted_len:
                    chunk = new_text[emitted_len:safe_len]
                    emitted_text += chunk
                    emitted_len = safe_len
                    ev = {"type": "token", "id": tok, "text": chunk,
                          "t": time.perf_counter()}
            return hit_stop, ev
        generated: list[int] = []
        finish_reason = "length"
        rounds = proposed = accepted = 0
        max_depth = max(1, int(self.mtp_depth))
        p_est = [0.75, 0.65, 0.55][:max_depth]
        while len(p_est) < max_depth:
            p_est.append(0.4)
        depth_counts = [0] * max_depth
        last_probe = -100
        probe_every = 8
        pending_token: int | None = None
        gpu_sup = os.environ.get("CHONKMLX_GPU_SUPPORT", "1").lower() not in (
            "0", "false", "off", "no")
        gpu_cap = int(os.environ.get("CHONKMLX_GPU_SUPPORT_CAP", "1024"))
        decode_start = time.perf_counter()
        while len(generated) < max_tokens:
            if pending_token is not None:
                token = pending_token
                pending_token = None
            else:
                t_row = _np_logits_f32(target_logits)
                t_idx, t_probs = _np_filtered_probs(t_row, min_p, temp)
                token = _np_sample(t_idx, t_probs, rng)
            if token in stop_ids:
                finish_reason = "stop"
                break
            generated.append(token)
            if inc is not None:
                hit_stop, ev = emit_decoded(token)
                if ev is not None:
                    yield ev
                if hit_stop is not None:
                    finish_reason = "stop"
                    break
            if len(generated) >= max_tokens:
                finish_reason = "length"
                break
            p = session.pos
            self._ensure_capacity(
                session, min(work_len, p + max_depth + 2), work_len)
            kdyn, last_probe, probed = _mtp_choose_depth(
                rounds, last_probe, p_est, max_depth, probe_every)
            k = min(kdyn, work_len - p - 1)
            if k <= 0:
                emb = self.model.embed_w[mx.array([token], dtype=mx.int32)]
                h1 = self.model.forward_chunk(session, emb)
                target_hidden = h1[-1:]
                target_logits = self._mtp_logits(h1[-1:])[0]
                continue
            drafts: list[int] = []
            q_supports = []
            prev_h = target_hidden
            seed_tok = token
            for j in range(k):
                emb = self.model.embed_w[mx.array([seed_tok], dtype=mx.int32)]
                dh = self.mtp.draft_step(session.mtp, prev_h, emb, p - 1 + j)
                if gpu_sup:
                    dlog = self._mtp_logits_gpu(dh)
                    didx, dvals, dscr = K.minp_support_rows(
                        dlog, temp, min_p, cap=gpu_cap)
                    mx.eval(dh, dlog, didx, dvals, dscr,
                            *self._idx_cache_arrays(session))
                    q_idx, q_probs = self._supports_from_gpu(
                        didx, dvals, dscr, dlog, temp, min_p)[0]
                else:
                    dlog = self._mtp_logits(dh)[0]
                    mx.eval(dh, dlog, *self._idx_cache_arrays(session))
                    q_idx, q_probs = support_from_logits(dlog)
                q_supports.append((q_idx, q_probs))
                dtok = _np_sample(q_idx, q_probs, rng)
                drafts.append(dtok)
                prev_h = dh
                seed_tok = dtok
            verify_tokens = [token] + drafts
            vemb = self.model.embed_w[mx.array(verify_tokens, dtype=mx.int32)]
            session.begin_capture_states()
            h_ver = self.model.forward_chunk(session, vemb)
            if gpu_sup:
                logits_ver = self._mtp_logits_gpu(h_ver)
                vidx, vvals, vscr = K.minp_support_rows(
                    logits_ver, temp, min_p, cap=gpu_cap)
                mx.eval(h_ver, logits_ver, vidx, vvals, vscr)
                p_supports = self._supports_from_gpu(
                    vidx, vvals, vscr, logits_ver, temp, min_p)
                raw_p = None
            else:
                logits_ver = self._mtp_logits(h_ver)
                mx.eval(h_ver, logits_ver)
                raw_p = None
                if logits_ver.dtype == mx.bfloat16:
                    raw_p = np.array(logits_ver.view(mx.uint16))
                p_supports = []
            acc = 0
            rejected = False
            for i in range(k):
                if gpu_sup:
                    p_idx, p_probs = p_supports[i]
                else:
                    p_row = _np_logits_row_f32(raw_p, logits_ver, i)
                    p_idx, p_probs = _np_filtered_probs(p_row, min_p, temp)
                    p_supports.append((p_idx, p_probs))
                q_idx, q_probs = q_supports[i]
                q_val = _np_prob_of(q_idx, q_probs, drafts[i])
                p_val = _np_prob_of(p_idx, p_probs, drafts[i])
                ratio = (p_val / q_val) if q_val > 0.0 else 0.0
                accept_prob = 1.0 if ratio >= 1.0 else max(0.0, ratio)
                if rng.random() < accept_prob:
                    acc += 1
                else:
                    rejected = True
                    break
            for di in range(k):
                if di < acc:
                    p_est[di] = 0.75 * p_est[di] + 0.25 * 1.0
                elif di == acc:
                    p_est[di] = 0.75 * p_est[di] + 0.25 * 0.0
                else:
                    break
            if probed:
                probe_every = 8 if acc >= 1 else min(64, probe_every * 2)
            depth_counts[k - 1] += 1
            accepted_count = acc + 1
            last_idx = accepted_count - 1
            session.commit_gdp_states(accepted_count)
            session.pos = p + accepted_count
            target_hidden = h_ver[last_idx:last_idx + 1]
            rounds += 1
            proposed += k
            accepted += acc
            if acc > 0:
                next_ids = verify_tokens[1:1 + acc]
                next_emb = self.model.embed_w[mx.array(next_ids, dtype=mx.int32)]
                self.mtp.prefill_cache(session.mtp, h_ver[:acc], next_emb, p)
            stopped = False
            for dt in drafts[:acc]:
                if dt in stop_ids:
                    finish_reason = "stop"
                    stopped = True
                    break
                generated.append(dt)
                if inc is not None:
                    hit_stop, ev = emit_decoded(dt)
                    if ev is not None:
                        yield ev
                    if hit_stop is not None:
                        finish_reason = "stop"
                        stopped = True
                        break
                if len(generated) >= max_tokens:
                    finish_reason = "length"
                    stopped = True
                    break
            if stopped:
                break
            if rejected:
                p_idx, p_probs = p_supports[acc]
                q_idx, q_probs = q_supports[acc]
                pending_token = _np_sample_residual(
                    p_idx, p_probs, q_idx, q_probs, rng)
            else:
                # All drafts accepted: sample bonus from target row k.
                if gpu_sup:
                    pk_idx, pk_probs = p_supports[last_idx]
                else:
                    pk_row = _np_logits_row_f32(raw_p, logits_ver, last_idx)
                    pk_idx, pk_probs = _np_filtered_probs(pk_row, min_p, temp)
                pending_token = _np_sample(pk_idx, pk_probs, rng)
        decode_time = time.perf_counter() - decode_start
        self.last_mtp_stats = {
            "rounds": rounds,
            "proposed": proposed,
            "accepted": accepted,
            "depth_counts": depth_counts,
        }
        full_text = self.tokenizer.decode(generated)
        for st in stop_strs:
            idx = full_text.find(st)
            if idx >= 0:
                full_text = full_text[:idx]
                finish_reason = "stop"
                break
        if stream and allow_event and len(full_text) > emitted_len:
            chunk = full_text[emitted_len:]
            emitted_len = len(full_text)
            emitted_text += chunk
            yield {"type": "token", "id": generated[-1] if generated else -1,
                   "text": chunk, "t": time.perf_counter()}
        if self.tp_size > 1 and self.tp_rank != 0:
            result = GenerationOutput(
                text="", tokens=[], prompt_tokens=n_prompt,
                completion_tokens=0, finish_reason="stop",
                prompt_time=prompt_time, decode_time=decode_time,
                cached_tokens=prefix_match,
            )
        else:
            content, reasoning = _extract_thinking(full_text)
            result = GenerationOutput(
                text=content,
                tokens=generated,
                prompt_tokens=n_prompt,
                completion_tokens=len(generated),
                finish_reason=finish_reason,
                reasoning_content=reasoning,
                logprobs=None,
                prompt_time=prompt_time,
                decode_time=decode_time,
                cached_tokens=prefix_match,
            )
        yield {"type": "done", "result": result}

    def _run(self, prompt_ids: list[int], images, params: SamplingParams, stream: bool):
        cfg = self.cfg
        n_prompt = len(prompt_ids)
        if n_prompt == 0:
            raise ValueError("empty prompt")
        if (self.mtp is not None
                and params.repetition_penalty == 1.0
                and params.frequency_penalty == 0.0
                and params.presence_penalty == 0.0
                and not params.logprobs
                and not (params.temperature > 0.0 and params.seed is not None)):
            if params.temperature <= 0:
                yield from self._run_mtp_greedy(prompt_ids, images, params, stream)
                return
            if (params.temperature > 0 and params.min_p > 0.0
                    and params.top_p >= 1.0
                    and not (params.top_k and params.top_k < cfg.vocab_size)):
                yield from self._run_mtp_stochastic(prompt_ids, images, params, stream)
                return
        max_len = self._alloc_len(n_prompt, params)
        init_len = self._initial_cache_len(n_prompt, max_len)
        session = Session(self.model, init_len)
        feat_table, feat_row = self._init_vision_rows(prompt_ids, images)

        t0 = time.perf_counter()
        hidden = self._prefill(session, prompt_ids, feat_table, feat_row)
        prompt_time = time.perf_counter() - t0
        logits = self.model.logits(hidden[-1:], out_fp32=False)[0]

        sampler = Sampler(params, cfg.vocab_size)
        stop_ids = set([EOS_ID])
        if params.stop_token_ids:
            stop_ids.update(params.stop_token_ids)
        stop_strs = params.stop or []
        max_stop_len = max((len(s) for s in stop_strs), default=0)

        generated: list[int] = []
        logprob_list = [] if params.logprobs else None
        finish_reason = "length"
        decode_start = time.perf_counter()
        max_tokens = params.max_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = max(1, max_len - n_prompt)
        emitted_len = 0
        emitted_text = ""
        inc = self.tokenizer.incremental_decoder() if (stream or stop_strs) else None
        while len(generated) < max_tokens:
            token, lp, top = sampler.sample(logits, generated)
            if token in stop_ids:
                finish_reason = "stop"
                break
            generated.append(token)
            if params.logprobs:
                logprob_list.append({
                    "token": self.tokenizer.decode([token]),
                    "token_id": token,
                    "logprob": lp,
                    "top_logprobs": [
                        {"token": self.tokenizer.decode([tid]), "token_id": tid, "logprob": lv}
                        for tid, lv in (top or [])
                    ],
                })
            hit_stop = None
            new_text = None
            if inc is not None:
                new_text = inc.add(token)
                for s in stop_strs:
                    idx = new_text.find(s)
                    if idx >= 0:
                        hit_stop = idx if hit_stop is None else min(hit_stop, idx)
            if stream:
                if new_text is None:
                    new_text = self.tokenizer.decode(generated)
                if hit_stop is not None:
                    safe_len = hit_stop
                else:
                    safe_len = len(new_text)
                    # hold back partial utf-8 replacement and potential stop suffix
                    if new_text.endswith("\ufffd"):
                        safe_len = max(emitted_len, len(new_text) - 1)
                    if max_stop_len > 1:
                        safe_len = max(emitted_len, min(safe_len, len(new_text) - (max_stop_len - 1)))
                    safe_len = max(safe_len, emitted_len)
                if safe_len > emitted_len:
                    chunk = new_text[emitted_len:safe_len]
                    emitted_text += chunk
                    emitted_len = safe_len
                    yield {"type": "token", "id": token, "text": chunk,
                           "t": time.perf_counter()}
            if hit_stop is not None:
                finish_reason = "stop"
                break
            if len(generated) >= max_tokens:
                finish_reason = "length"
                break
            self._ensure_capacity(session, session.pos + 1, max_len)
            emb = self.model.embed_w[mx.array([token], dtype=mx.int32)]
            h = self.model.forward_chunk(session, emb)
            logits = self.model.logits(h[-1:], out_fp32=False)[0]

        decode_time = time.perf_counter() - decode_start
        full_text = self.tokenizer.decode(generated)
        for s in stop_strs:
            idx = full_text.find(s)
            if idx >= 0:
                full_text = full_text[:idx]
                finish_reason = "stop"
                break
        if stream:
            if len(full_text) > emitted_len:
                chunk = full_text[emitted_len:]
                emitted_text += chunk
                emitted_len = len(full_text)
                yield {"type": "token", "id": generated[-1] if generated else -1,
                       "text": chunk, "t": time.perf_counter()}
        content, reasoning = _extract_thinking(full_text)
        result = GenerationOutput(
            text=content,
            tokens=generated,
            prompt_tokens=n_prompt,
            completion_tokens=len(generated),
            finish_reason=finish_reason,
            reasoning_content=reasoning,
            logprobs=logprob_list,
            prompt_time=prompt_time,
            decode_time=decode_time,
        )
        yield {"type": "done", "result": result}

    def _dist_code(self, val: int) -> int:
        arr = mx.array([int(val)], dtype=mx.int32)
        gathered = mx.distributed.all_gather(arr, group=self.tp_group)
        mx.eval(gathered)
        return int(gathered[0].item())

    def _run_tp(self, prompt_ids, images, params: SamplingParams, stream: bool):
        cfg = self.cfg
        rank = self.tp_rank
        n_prompt = len(prompt_ids)
        if n_prompt == 0:
            raise ValueError("empty prompt")
        if (self.mtp is not None
                and params.repetition_penalty == 1.0
                and params.frequency_penalty == 0.0
                and params.presence_penalty == 0.0
                and not params.logprobs
                and not (params.temperature > 0.0 and params.seed is not None)):
            if params.temperature <= 0:
                yield from self._run_mtp_greedy(prompt_ids, images, params, stream)
                return
            if (params.temperature > 0 and params.min_p > 0.0
                    and params.top_p >= 1.0
                    and not (params.top_k and params.top_k < cfg.vocab_size)):
                yield from self._run_mtp_stochastic(prompt_ids, images, params, stream)
                return
        max_len = self._alloc_len(n_prompt, params)
        # all ranks allocate identical caches (grow on demand up to max_len)
        init_len = self._initial_cache_len(n_prompt, max_len)
        session = Session(self.model, init_len)
        feat_table, feat_row = self._init_vision_rows(prompt_ids, images)
        t0 = time.perf_counter()
        hidden = self._prefill(session, prompt_ids, feat_table, feat_row)
        prompt_time = time.perf_counter() - t0
        # Every rank owns a shard of the LM head and produces local logits.
        # They are gathered (BF16) each step so rank 0 can sample over the full vocab.
        logits_local = self.model.logits(hidden[-1:], out_fp32=False)[0]
        sampler = Sampler(params, cfg.vocab_size) if rank == 0 else None
        stop_ids = set([EOS_ID])
        if params.stop_token_ids:
            stop_ids.update(params.stop_token_ids)
        stop_strs = params.stop or []
        max_stop_len = max((len(st) for st in stop_strs), default=0)
        generated = []
        logprob_list = [] if (rank == 0 and params.logprobs) else None
        finish_reason = "length"
        decode_start = time.perf_counter()
        max_tokens = params.max_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = max(1, max_len - n_prompt)
        emitted_len = 0
        emitted_text = ""

        def gather_logits(local):
            full = mx.distributed.all_gather(local, group=self.tp_group)
            mx.eval(full)
            return full

        need_pen = (params.repetition_penalty != 1.0 or params.frequency_penalty != 0.0
                    or params.presence_penalty != 0.0)
        simple_greedy = params.temperature <= 0 and not need_pen
        simple_cpu = (params.temperature > 0 and params.min_p > 0.0
                      and not need_pen)
        # Independent deterministic sampling on both ranks avoids the second
        # tiny all_gather (_dist_code) after every token; the per-token GPU idle
        # gap caused by that broadcast noticeably slowed TP2 decode. Both ranks
        # see identical full logits and RNG state, so they pick identical tokens.
        if (simple_greedy or simple_cpu) and not stop_strs:
            if simple_cpu and params.seed is None:
                seed_guess = (int(np.random.default_rng().integers(0, 2**31 - 1))
                              if rank == 0 else 0)
                seed = self._dist_code(seed_guess)
                params = replace(params, seed=seed)
            sampler2 = Sampler(params, cfg.vocab_size)
            inc2 = self.tokenizer.incremental_decoder() if (rank == 0 and stream) else None
            while True:
                full_logits = gather_logits(logits_local)
                token, lp, top = sampler2.sample(
                    full_logits, generated, from_cpu=True)
                if token in stop_ids:
                    finish_reason = "stop"
                    break
                generated.append(token)
                if rank == 0 and params.logprobs:
                    logprob_list.append({
                        "token": self.tokenizer.decode([token]),
                        "token_id": token,
                        "logprob": lp,
                        "top_logprobs": [
                            {"token": self.tokenizer.decode([tid]), "token_id": tid, "logprob": lv}
                            for tid, lv in (top or [])
                        ],
                    })
                if rank == 0 and stream:
                    new_text = inc2.add(token)
                    safe_len = len(new_text)
                    if new_text.endswith("\ufffd"):
                        safe_len = max(emitted_len, len(new_text) - 1)
                    safe_len = max(safe_len, emitted_len)
                    if safe_len > emitted_len:
                        chunk = new_text[emitted_len:safe_len]
                        emitted_text += chunk
                        emitted_len = safe_len
                        yield {"type": "token", "id": token, "text": chunk,
                               "t": time.perf_counter()}
                if len(generated) >= max_tokens:
                    finish_reason = "length"
                    break
                self._ensure_capacity(session, session.pos + 1, max_len)
                emb = self.model.embed_w[mx.array([token], dtype=mx.int32)]
                h = self.model.forward_chunk(session, emb)
                logits_local = self.model.logits(h[-1:], out_fp32=False)[0]
            decode_time = time.perf_counter() - decode_start
            if rank == 0:
                full_text = self.tokenizer.decode(generated)
                if stream and len(full_text) > emitted_len:
                    chunk = full_text[emitted_len:]
                    emitted_len = len(full_text)
                    yield {"type": "token", "id": generated[-1] if generated else -1,
                           "text": chunk, "t": time.perf_counter()}
                content, reasoning = _extract_thinking(full_text)
                result = GenerationOutput(
                    text=content, tokens=generated, prompt_tokens=n_prompt,
                    completion_tokens=len(generated), finish_reason=finish_reason,
                    reasoning_content=reasoning, logprobs=logprob_list,
                    prompt_time=prompt_time, decode_time=decode_time,
                )
            else:
                result = GenerationOutput(
                    text="", tokens=[], prompt_tokens=n_prompt,
                    completion_tokens=0, finish_reason="stop",
                    prompt_time=prompt_time, decode_time=decode_time,
                )
            yield {"type": "done", "result": result}
            return

        if rank == 0:
            inc_fb = self.tokenizer.incremental_decoder() if (stream or stop_strs) else None
            while True:
                full_logits = gather_logits(logits_local)
                token, lp, top = sampler.sample(full_logits, generated, from_cpu=True)
                if token in stop_ids:
                    finish_reason = "stop"
                    self._dist_code(0)
                    break
                generated.append(token)
                if params.logprobs:
                    logprob_list.append({
                        "token": self.tokenizer.decode([token]),
                        "token_id": token,
                        "logprob": lp,
                        "top_logprobs": [
                            {"token": self.tokenizer.decode([tid]), "token_id": tid, "logprob": lv}
                            for tid, lv in (top or [])
                        ],
                    })
                hit_stop = None
                new_text = None
                if inc_fb is not None:
                    new_text = inc_fb.add(token)
                    for st in stop_strs:
                        idx = new_text.find(st)
                        if idx >= 0:
                            hit_stop = idx if hit_stop is None else min(hit_stop, idx)
                if stream:
                    if new_text is None:
                        new_text = self.tokenizer.decode(generated)
                    safe_len = hit_stop if hit_stop is not None else len(new_text)
                    if new_text.endswith("\ufffd"):
                        safe_len = max(emitted_len, len(new_text) - 1)
                    if max_stop_len > 1 and hit_stop is None:
                        safe_len = max(emitted_len, min(safe_len, len(new_text) - (max_stop_len - 1)))
                    safe_len = max(safe_len, emitted_len)
                    if safe_len > emitted_len:
                        chunk = new_text[emitted_len:safe_len]
                        emitted_text += chunk
                        emitted_len = safe_len
                        yield {"type": "token", "id": token, "text": chunk,
                               "t": time.perf_counter()}
                if hit_stop is not None or len(generated) >= max_tokens:
                    finish_reason = "stop" if hit_stop is not None else "length"
                    self._dist_code(0)
                    break
                self._dist_code(token + 1)
                self._ensure_capacity(session, session.pos + 1, max_len)
                emb = self.model.embed_w[mx.array([token], dtype=mx.int32)]
                h = self.model.forward_chunk(session, emb)
                logits_local = self.model.logits(h[-1:], out_fp32=False)[0]
            decode_time = time.perf_counter() - decode_start
            full_text = self.tokenizer.decode(generated)
            for st in stop_strs:
                idx = full_text.find(st)
                if idx >= 0:
                    full_text = full_text[:idx]
                    finish_reason = "stop"
                    break
            if stream and len(full_text) > emitted_len:
                chunk = full_text[emitted_len:]
                emitted_len = len(full_text)
                yield {"type": "token", "id": generated[-1] if generated else -1,
                       "text": chunk, "t": time.perf_counter()}
            content, reasoning = _extract_thinking(full_text)
            result = GenerationOutput(
                text=content, tokens=generated, prompt_tokens=n_prompt,
                completion_tokens=len(generated), finish_reason=finish_reason,
                reasoning_content=reasoning, logprobs=logprob_list,
                prompt_time=prompt_time, decode_time=decode_time,
            )
            yield {"type": "done", "result": result}
        else:
            while True:
                _full = gather_logits(logits_local)
                del _full
                code = self._dist_code(0)
                if code == 0:
                    break
                token = code - 1
                self._ensure_capacity(session, session.pos + 1, max_len)
                emb = self.model.embed_w[mx.array(np.array([token], dtype=np.int32))]
                h = self.model.forward_chunk(session, emb)
                logits_local = self.model.logits(h[-1:], out_fp32=False)[0]
            decode_time = time.perf_counter() - decode_start
            result = GenerationOutput(
                text="", tokens=[], prompt_tokens=n_prompt,
                completion_tokens=0, finish_reason="stop",
                prompt_time=prompt_time, decode_time=decode_time,
            )
            yield {"type": "done", "result": result}

    # --------------------------- batched decode ---------------------------
    def generate_batch(self, prompts: list[list[int]],
                       params: SamplingParams | list[SamplingParams] | None = None):
        """Fixed-batch decode for B independent prompt token lists.

        Returns one GenerationOutput per prompt on rank 0 (empty placeholders on
        other TP ranks). All sequences stay in a fixed B-row batch until every
        sequence finishes or reaches max_tokens (finished rows are fed dummy
        token 0 while others continue). Prefill is sequential per sequence;
        TP collectives inside prefill and batched decode remain in lockstep.
        """
        if not prompts:
            return []
        B = len(prompts)
        if params is None:
            params_list = [SamplingParams() for _ in range(B)]
        elif isinstance(params, SamplingParams):
            params_list = [SamplingParams(**vars(params)) for _ in range(B)]
        else:
            params_list = list(params)
            if len(params_list) != B:
                raise ValueError("params list length must match prompts")
        cfg = self.cfg
        rank = self.tp_rank
        n_prompts = [len(p) for p in prompts]
        for n in n_prompts:
            if n == 0:
                raise ValueError("empty prompt in batch")
            if n > self.max_model_len:
                raise ValueError(f"prompt length {n} exceeds max_model_len {self.max_model_len}")
        # Resolve max_tokens per request and allocate a common cache length.
        max_tokens_list = []
        need_lens = []
        for p_ids, sp in zip(prompts, params_list):
            mt = sp.max_tokens
            if mt is None or mt < 0:
                mt = max(1, self.max_model_len - len(p_ids))
            mt = int(mt)
            max_tokens_list.append(mt)
            need_lens.append(len(p_ids) + max(1, mt))
        common_max_len = max(need_lens)
        if common_max_len > self.max_model_len:
            common_max_len = self.max_model_len
        if max(need_lens) > self.max_model_len:
            raise ValueError("prompt + max_tokens exceeds max_model_len in batch")
        # Allocate sessions with common cache length. Prefill all prompts in one
        # batched forward when they are exact/non-approx and fit the token budget
        # (weights are read once instead of B times); otherwise prefills sequentially.
        sessions = [Session(self.model, common_max_len) for _ in range(B)]
        total_prompt = sum(len(p) for p in prompts)
        can_batch_prefill = (
            B > 1 and total_prompt <= 2048 and
            all(not self._use_approx_prefill(len(p)) for p in prompts))
        if can_batch_prefill:
            embeds_list = []
            spans = []
            total = 0
            for p in prompts:
                n = len(p)
                embeds_list.append(self._embed_chunk(p, None, None, 0))
                spans.append((total, total + n))
                total += n
            embeds = embeds_list[0] if len(embeds_list) == 1 else mx.concatenate(embeds_list, axis=0)
            t0 = time.perf_counter()
            hidden = self.model.forward_chunk_batched_prefill(sessions, embeds, spans)
            mx.eval(hidden)
            elapsed = time.perf_counter() - t0
            last_hiddens = [hidden[end - 1:end] for (start, end) in spans]
            prefill_times = [elapsed] * B
        else:
            last_hiddens = []
            prefill_times = []
            for b in range(B):
                t0 = time.perf_counter()
                h = self._prefill(sessions[b], prompts[b], None, None)
                last_hiddens.append(h[-1:])
                prefill_times.append(time.perf_counter() - t0)
        h_stack = last_hiddens[0] if B == 1 else mx.concatenate(last_hiddens, axis=0)
        logits_local = self.model.logits(h_stack, out_fp32=False)
        full_logits = self._combine_batch_logits(logits_local)
        decode_start = time.perf_counter()
        # Per-request generation state (used on rank 0; rank 1 stays in lockstep
        # through collectives and receives its feed codes from rank 0).
        stop_ids_list = []
        stop_strs_list = []
        for sp in params_list:
            sid = {EOS_ID}
            if sp.stop_token_ids:
                sid.update(sp.stop_token_ids)
            stop_ids_list.append(sid)
            ss = sp.stop or []
            stop_strs_list.append(ss)

        if rank == 0:
            generated = [[] for _ in range(B)]
            logprob_lists = [[] if sp.logprobs else None for sp in params_list]
            finish_reasons = ["length"] * B
            samplers = [Sampler(sp, cfg.vocab_size) for sp in params_list]
            all_greedy = all(
                (sp.temperature <= 0.0 and not sp.logprobs and
                 sp.repetition_penalty == 1.0 and sp.frequency_penalty == 0.0 and
                 sp.presence_penalty == 0.0)
                for sp in params_list)

            def sample_stage(active_mask):
                # Returns feed_code[b]: 0 if sequence is finished, else next token+1.
                if not any(active_mask):
                    return [0] * B
                idxs = [0] * B
                lps = [None] * B
                tops = [None] * B
                if all_greedy:
                    idxs = mx.argmax(full_logits, axis=-1).tolist()
                else:
                    mx.eval(full_logits)
                    for b in range(B):
                        if active_mask[b]:
                            tok, lp, top = samplers[b].sample(full_logits[b], generated[b])
                            idxs[b] = tok
                            lps[b] = lp
                            tops[b] = top
                feed_code = [0] * B
                for b in range(B):
                    if not active_mask[b]:
                        continue
                    token = int(idxs[b])
                    if token in stop_ids_list[b]:
                        finish_reasons[b] = "stop"
                        continue
                    generated[b].append(token)
                    sp = params_list[b]
                    if sp.logprobs:
                        lp = lps[b]
                        top = tops[b]
                        if lp is None:
                            import math as _m
                            mx.eval(full_logits)
                            arr = np.array(full_logits[b], dtype=np.float32)
                            m = float(arr.max())
                            lse = m + _m.log(np.exp(arr - m).sum())
                            lp = float(arr[token] - lse)
                            top = samplers[b]._top_logprobs(arr, lse)
                        logprob_lists[b].append({
                            "token": self.tokenizer.decode([token]),
                            "token_id": token,
                            "logprob": lp,
                            "top_logprobs": [
                                {"token": self.tokenizer.decode([tid]), "token_id": tid,
                                 "logprob": lv} for tid, lv in (top or [])],
                        })
                    hit_stop = None
                    if stop_strs_list[b]:
                        new_text = self.tokenizer.decode(generated[b])
                        for st in stop_strs_list[b]:
                            pos = new_text.find(st)
                            if pos >= 0:
                                hit_stop = pos if hit_stop is None else min(hit_stop, pos)
                    if hit_stop is not None:
                        finish_reasons[b] = "stop"
                        continue
                    if len(generated[b]) >= max_tokens_list[b]:
                        finish_reasons[b] = "length"
                        continue
                    feed_code[b] = token + 1
                return feed_code

            initial_active = [max_tokens_list[b] > 0 for b in range(B)]
            # A sequence with max_tokens == 0 is immediately length-finished.
            feed_code = sample_stage(initial_active) if any(initial_active) else [0] * B
            batch_session = None
            if any(feed_code):
                batch_session = BatchSession(self.model, sessions)
        else:
            feed_code = [0] * B
            batch_session = None
            samplers = None
            logprob_lists = None
            finish_reasons = None
            generated = None

        if self.tp_size > 1:
            feed_code = self._broadcast_int_vector(feed_code)
        if any(feed_code):
            if batch_session is None:
                batch_session = BatchSession(self.model, sessions)
            while any(feed_code):
                feed_tokens = np.array(
                    [c - 1 if c > 0 else 0 for c in feed_code], dtype=np.int32)
                emb = self.model.embed_w[mx.array(feed_tokens)]
                hidden = self.model.forward_chunk(batch_session, emb)
                logits_local = self.model.logits(hidden, out_fp32=False)
                full_logits = self._combine_batch_logits(logits_local)
                active_mask = [c > 0 for c in feed_code]
                if rank == 0:
                    feed_code = sample_stage(active_mask)
                else:
                    feed_code = [0] * B
                if self.tp_size > 1:
                    feed_code = self._broadcast_int_vector(feed_code)
            batch_session.sync_back()
        decode_time = time.perf_counter() - decode_start
        if rank != 0:
            return [GenerationOutput(text="", tokens=[], prompt_tokens=n_prompts[b],
                                     completion_tokens=0, finish_reason="stop",
                                     prompt_time=prefill_times[b], decode_time=decode_time)
                    for b in range(B)]
        outs = []
        for b in range(B):
            full_text = self.tokenizer.decode(generated[b])
            finish = finish_reasons[b]
            for st in stop_strs_list[b]:
                pos = full_text.find(st)
                if pos >= 0:
                    full_text = full_text[:pos]
                    finish = "stop"
                    break
            content, reasoning = _extract_thinking(full_text)
            outs.append(GenerationOutput(
                text=content,
                tokens=generated[b],
                prompt_tokens=n_prompts[b],
                completion_tokens=len(generated[b]),
                finish_reason=finish,
                reasoning_content=reasoning,
                logprobs=logprob_lists[b],
                prompt_time=prefill_times[b],
                decode_time=decode_time,
            ))
        return outs

    def _combine_batch_logits(self, logits_local: mx.array,
                              extra_eval=None) -> mx.array:
        """Combine local vocab-shard logits [B,V_local] into full [B,V]."""
        extra = tuple(extra_eval or ())
        if self.tp_size <= 1:
            if extra:
                mx.eval(logits_local, *extra)
            return logits_local
        tp = self.tp_size
        B = int(logits_local.shape[0])
        nv = int(logits_local.shape[1])
        gathered = mx.distributed.all_gather(logits_local, group=self.tp_group)
        if extra:
            mx.eval(gathered, *extra)
        else:
            mx.eval(gathered)
        tp = int(tp)
        # all_gather concatenates along axis 0: [tp*B, nv] in rank-major order.
        full = gathered.reshape(tp, B, nv).transpose(1, 0, 2).reshape(B, tp * nv)
        return full

    def _broadcast_int_vector(self, vec: list[int]) -> list[int]:
        """Broadcast rank 0's int vector to all ranks via one all_gather."""
        if self.tp_size <= 1:
            return list(vec)
        B = len(vec)
        local = mx.array(np.asarray(vec if self.tp_rank == 0 else [0] * B, dtype=np.int32))
        gathered = mx.distributed.all_gather(local, group=self.tp_group)
        mx.eval(gathered)
        return [int(x) for x in gathered[:B].tolist()]

    def stream(self, prompt_ids=None, images=None, messages=None, tools=None,
               reasoning_effort=None, response_format=None, params=None):
        params = params or SamplingParams()
        if messages is not None:
            ids, imgs = self.tokenizer.encode_chat(
                messages, tools=tools, reasoning_effort=reasoning_effort,
                response_format=response_format)
            return self._run(ids, imgs, params, stream=True)
        return self._run(prompt_ids, images, params, stream=True)
