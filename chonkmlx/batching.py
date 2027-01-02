# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Continuous-batching scheduler built on the fixed-batch decode engine.

The scheduler owns all MLX calls and is intended to run on one dedicated worker
thread. Multiple HTTP/CLI callers submit requests and consume events from a
per-request queue. Active sequences are refilled as others finish so the fixed
B-row decode kernel stays full.

Production features:
- Cold single/batch prefill fast path when no decodes are active.
- Incremental fair chunked/interleaved prefill when decodes are active, with a
  bounded token budget per scheduler step (`prefill_step_tokens`).
- Prefix caching of compact DSA/KV+GDP snapshots (incl. MTP caches for the MTP
  path) with LRU byte budget; cold snapshots captured at completed prompts.
- KV/state memory admission budget (`max_kv_mb`), queue bound (`max_queue`),
  wall-clock request timeout and cancellation.
- Single-request MTP speculative fast path when Engine has MTP enabled and the
  batch/queue otherwise contains one eligible request; multi-request batches
  fall back to the regular continuous-batching path.
"""
from __future__ import annotations

import hashlib
import logging
import queue
import time
from collections import deque
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from .debug import DecodeAccumulator, TimingRing
from .engine import Engine, GenerationOutput, _extract_thinking
from .memory import DEFAULT_PREFIX_METADATA_FRAC
from .model import BatchSession, Session
from .prefix_cache import PrefixCache
from .paged_kv import PagedPrefixCache
from .sampling import Sampler, SamplingParams
from .tokenizer import EOS_ID
from .vision import VisionEncodeState

log = logging.getLogger("chonkmlx.batching")


def _hash_images(images) -> tuple:
    """Stable content fingerprints for processed vision inputs."""
    if not images:
        return ()
    out = []
    for img in images:
        arr = np.asarray(img)
        h = hashlib.blake2b(digest_size=16)
        h.update(repr((tuple(arr.shape), str(arr.dtype))).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
        out.append(h.hexdigest())
    return tuple(out)


@dataclass
class ScheduledRequest:
    rid: int
    prompt_ids: list[int]
    params: SamplingParams
    events: queue.Queue = field(default_factory=queue.Queue)
    images: list = field(default_factory=list)
    image_hashes: tuple = ()
    sampler: Sampler | None = None
    cancelled: bool = False
    cancel_reason: str = "cancelled"
    # generation state
    session: Session | None = None
    logits_row: mx.array | None = None
    generated: list[int] = field(default_factory=list)
    logprobs: list | None = None
    finish_reason: str = "length"
    max_tokens: int = 0
    stop_ids: set[int] = field(default_factory=set)
    stop_strs: list[str] = field(default_factory=list)
    max_stop_len: int = 0
    streaming: bool = False
    emitted_len: int = 0
    emitted_text: str = ""
    decoder: object | None = None
    prompt_time: float = 0.0
    decode_start_time: float = 0.0
    done: bool = False
    result: GenerationOutput | None = None
    feed_token: int = 0
    prefix_tokens_reused: int = 0
    # request lifecycle / accounting
    created_at: float = field(default_factory=time.monotonic)
    kv_bytes_est: int = 0
    # incremental prefill state
    prefill_started: bool = False
    prefill_start_time: float = 0.0
    prefill_pos: int = 0
    prefill_bulk_end: int = 0
    prefill_approx: bool = False
    prefill_approx_flags: bool = False
    prefill_elapsed: float = 0.0
    prefill_last_hidden: object | None = None
    prefill_feat_table: object | None = None
    prefill_feat_row: object | None = None
    prefill_vision_states: list | None = None
    prefill_vision_feats: list | None = None
    prefill_vision_idx: int = 0
    prefill_vision_done: bool = True
    prefill_vision_start: int = 0
    prefill_work_len: int = 0
    prefill_base_alloc: int = 0
    # MTP / forced-token handoff state
    mtp_mode: bool = False
    mtp_state: object | None = None
    mtp_resume: bool = False
    mtp_started_once: bool = False
    last_hidden: object | None = None
    forced_next_token: int | None = None
    # Explicit-seed stochastic requests use a canonical, schedule-independent path.
    seed_canonical: bool = False


class ContinuousBatchScheduler:
    """Dynamic fixed-width-ish continuous batching scheduler (single-node)."""

    def __init__(self, engine: Engine, max_batch: int = 8,
                 prefill_batch_tokens: int = 2048,
                 prefix_cache_mb: int = 4096,
                 prefix_cache_min_tokens: int = 64,
                 prefill_step_tokens: int = 256,
                 max_kv_mb: int = 16384,
                 max_queue: int = 256,
                 request_timeout_s: float = 0.0,
                 vision_step_layers: int = 1,
                 mtp_rounds_per_step: int = 1,
                 cold_prefill_step_tokens: int | None = None,
                 prefix_metadata_mb: int | None = None,
                 timing: TimingRing | None = None,
                 debug: bool = False):
        self.engine = engine
        self.timing = timing if timing is not None else TimingRing()
        self._decode_acc = DecodeAccumulator(1.0)
        self._decode_tokens_step = 0
        self._decode_active_step = 0
        self.debug = bool(debug)
        self.max_batch = max(1, int(max_batch))
        self.prefill_batch_tokens = max(1, int(prefill_batch_tokens))
        self.prefill_step_tokens = max(1, int(prefill_step_tokens))
        if cold_prefill_step_tokens is None:
            # Bound cold-prefill admission/cancel latency (~0.35s at 1024
            # tokens) while preserving batched-prefill throughput; callers
            # that pass a smaller prefill_batch_tokens keep that bound.
            self.cold_prefill_step_tokens = min(self.prefill_batch_tokens, 1024)
        else:
            self.cold_prefill_step_tokens = max(1, int(cold_prefill_step_tokens))
        self.max_kv_bytes = max(0, int(max_kv_mb)) * 1024 * 1024
        self.max_queue = max(0, int(max_queue))
        self.request_timeout_s = max(0.0, float(request_timeout_s or 0.0))
        self.vision_step_layers = max(1, int(vision_step_layers))
        self.mtp_rounds_per_step = max(1, int(mtp_rounds_per_step))
        self._vision_rr = 0
        pool = getattr(engine.model, "kv_pool", None)
        if pool is not None:
            if int(prefix_cache_mb) > 0:
                pool_mb = max(1, int(round(
                    pool.max_pages * pool.bytes_per_page / (1024 * 1024))))
                if prefix_metadata_mb is None:
                    prefix_metadata_mb = max(
                        64, int(round(int(prefix_cache_mb) *
                                      DEFAULT_PREFIX_METADATA_FRAC)))
                prefix_metadata_mb = max(0, int(prefix_metadata_mb))
            else:
                pool_mb = 0
                prefix_metadata_mb = 0
            self.prefix_metadata_mb = int(prefix_metadata_mb or 0)
            self.prefix_cache = PagedPrefixCache(
                pool, pool_mb, prefix_cache_min_tokens,
                metadata_budget_mb=self.prefix_metadata_mb)
        else:
            self.prefix_metadata_mb = 0
            self.prefix_cache = PrefixCache(prefix_cache_mb, prefix_cache_min_tokens)
        self.pending: deque[ScheduledRequest] = deque()
        self.active: list[ScheduledRequest] = []
        self.prefilling: list[ScheduledRequest] = []
        self.batch_session: BatchSession | None = None
        self._last_logits = None
        self._last_logits_reqs: list[ScheduledRequest] | None = None
        self._next_rid = 1
        self.mtp_solo_requests = 0
        self.mtp_solo_tokens = 0
        self.mtp_resume_requests = 0
        self.seed_batch_width = max(8, self.max_batch)
        self.seed_prefill_chunk_tokens = 256
        self._dummy_session = None
        self._batch_reqs: list[ScheduledRequest | None] | None = None
        cfg = engine.cfg
        model = engine.model
        n_dsa = len(model.dsa_layer_indices)
        self._dsa_base_bpt = n_dsa * (2 * int(cfg.head_dim) * 2)
        self._dsa_idx_bpt = n_dsa * int(cfg.index_head_dim) * 2
        self._mtp_enabled = getattr(engine, "mtp", None) is not None
        kv_dim = int(cfg.n_kv_heads) * int(cfg.head_dim)
        self._mtp_base_bpt = (2 * kv_dim * 2) if self._mtp_enabled else 0
        self._mtp_idx_bpt = (int(cfg.index_head_dim) * 2) if self._mtp_enabled else 0
        h_loc = getattr(model, "gdp_heads_local", cfg.gdp_heads)
        n_gdp = len(model.gdp_layer_indices)
        state_b = int(h_loc * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4)
        conv_b = int((cfg.gdp_conv_kernel - 1) * h_loc * (
            cfg.gdp_qk_head_dim * (1 + cfg.gdp_num_householder)
            + cfg.gdp_v_head_dim * cfg.gdp_num_householder) * 2)
        self._gdp_fixed_b = n_gdp * (state_b + conv_b)

    def _timing_event(self, event: str, **fields):
        self.timing.record(event, **fields)
        if not self.debug:
            return
        if event in ("submit", "step_start", "step", "mem"):
            if event == "step" and (fields.get("duration_ms") or 0.0) < 500.0:
                return
        phase = fields.get("phase")
        if (event == "phase" and phase == "mtp_round" and
                (fields.get("duration_ms") or 0.0) < 50.0):
            return
        if event == "phase_start" and phase == "mtp_round":
            return
        parts = []
        for k, v in fields.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.2f}")
            else:
                parts.append(f"{k}={v}")
        log.debug("timing %s %s", event, " ".join(parts))

    def _estimate_kv_bytes(self, n_prompt: int, params: SamplingParams) -> int:
        alloc = self.engine._alloc_len(n_prompt, params)
        per_tok = self._dsa_base_bpt + self._mtp_base_bpt
        if alloc > self.engine.cfg.index_topk:
            per_tok += self._dsa_idx_bpt + self._mtp_idx_bpt
        return int(self._gdp_fixed_b + alloc * per_tok)

    def _kv_used_bytes(self) -> int:
        return sum(r.kv_bytes_est for r in self.active + self.prefilling if not r.done)

    def _kv_fits(self, req: ScheduledRequest) -> bool:
        if self.max_kv_bytes <= 0:
            return True
        return self._kv_used_bytes() + int(req.kv_bytes_est) <= self.max_kv_bytes

    # --------------------------- public API ---------------------------
    def has_work(self) -> bool:
        return bool(self.pending or self.active or self.prefilling)

    def active_count(self) -> int:
        return len(self.active)

    def queued_count(self) -> int:
        return len(self.pending)

    def submit(self, prompt_ids: list[int], params: SamplingParams | None = None,
               images: list | None = None, streaming: bool = False) -> ScheduledRequest:
        params = params or SamplingParams()
        n_prompt = len(prompt_ids)
        if n_prompt == 0:
            raise ValueError("empty prompt")
        if n_prompt > self.engine.max_model_len:
            raise ValueError(f"prompt length {n_prompt} exceeds max_model_len {self.engine.max_model_len}")
        if self.max_queue and len(self.pending) + len(self.prefilling) >= self.max_queue:
            raise RuntimeError("server queue is full; retry later")
        max_tokens = params.max_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = max(1, self.engine.max_model_len - n_prompt)
        max_tokens = int(max_tokens)
        rid = self._next_rid
        self._next_rid += 1
        stop_ids = {EOS_ID}
        if params.stop_token_ids:
            stop_ids.update(params.stop_token_ids)
        stop_strs = list(params.stop or [])
        seed_canonical = bool(params.temperature > 0.0 and params.seed is not None)
        req = ScheduledRequest(
            rid=rid,
            prompt_ids=list(prompt_ids),
            params=params,
            images=list(images or []),
            image_hashes=_hash_images(images),
            seed_canonical=seed_canonical,
            max_tokens=max_tokens,
            stop_ids=stop_ids,
            stop_strs=stop_strs,
            max_stop_len=max((len(s) for s in stop_strs), default=0),
            streaming=bool(streaming),
            logprobs=[] if params.logprobs else None,
        )
        req.kv_bytes_est = self._estimate_kv_bytes(n_prompt, params)
        if self.max_kv_bytes > 0 and req.kv_bytes_est > self.max_kv_bytes:
            raise ValueError(
                f"request KV estimate {req.kv_bytes_est / (1024 * 1024):.1f} MB exceeds "
                f"max_kv_mb {self.max_kv_bytes / (1024 * 1024):.0f}")
        self._timing_event("submit", rid=rid, prompt_tokens=n_prompt,
                           images=len(req.images), streaming=bool(streaming))
        self.pending.append(req)
        return req

    # --------------------------- internal helpers ---------------------------
    def _store_prefix_snapshot(self, req: ScheduledRequest, sess: Session,
                               last_hidden: mx.array) -> None:
        if (not self.prefix_cache.enabled or
                len(req.prompt_ids) < self.prefix_cache.min_tokens):
            return
        try:
            snap = sess.capture_prefix_snapshot(len(req.prompt_ids), last_hidden)
            if snap.get("paged"):
                self.prefix_cache.insert_paged(
                    req.prompt_ids, snap, image_hashes=req.image_hashes)
            else:
                self.prefix_cache.insert(
                    req.prompt_ids, snap["dsa"], snap["gdp"], snap["last_hidden"],
                    snap["nbytes"], snap["has_indexer"],
                    mtp=snap.get("mtp"), has_mtp=snap.get("has_mtp", False),
                    image_hashes=req.image_hashes)
        except Exception as e:
            print(f"[prefix-cache] snapshot failed: {e}", flush=True)

    def _set_approx_flags(self, session: Session, on: bool):
        for c in session.dsa.values():
            if on:
                c["approx_prefill"] = True
                c["approx_group_size"] = self.engine.approx_group_size
                c["approx_reps"] = self.engine.approx_reps
            else:
                c["approx_prefill"] = False

    def _timed_out(self, req: ScheduledRequest) -> bool:
        return (self.request_timeout_s > 0.0 and
                time.monotonic() - req.created_at >= self.request_timeout_s)

    def _finish_local(self, req: ScheduledRequest, reason: str | None = None):
        if self.engine.tp_size > 1 and self.engine.tp_rank != 0:
            self._finish_placeholder(req, reason or "stop")
        else:
            self._finish(req, reason)

    def _abort_prefill(self, req: ScheduledRequest, reason: str):
        req.prefill_feat_table = None
        req.prefill_feat_row = None
        req.prefill_last_hidden = None
        req.prefill_vision_states = None
        req.prefill_vision_feats = None
        req.prefill_vision_done = True
        req.mtp_mode = False
        req.mtp_resume = False
        req.last_hidden = None
        if req.session is not None:
            req.session.mtp = None
            req.session.release()
        req.session = None
        req.done or self._finish_local(req, reason)

    def _vision_tokens_for_image(self, img) -> int:
        arr = np.asarray(img)
        if arr.ndim < 2:
            return 0
        h, w = int(arr.shape[-2]), int(arr.shape[-1])
        ps = int(self.engine.cfg.vision_patch)
        merge = int(self.engine.cfg.spatial_merge_size)
        side = ps * merge
        return (h // side) * (w // side)

    def _init_vision_state(self, req: ScheduledRequest, covered_images: int = 0):
        req.prefill_feat_table = None
        req.prefill_feat_row = None
        req.prefill_vision_idx = 0
        req.prefill_vision_feats = []
        if not req.images:
            req.prefill_vision_states = None
            req.prefill_vision_feats = None
            req.prefill_vision_done = True
            return
        new_images = req.images[covered_images:]
        self._timing_event("image_init", rid=req.rid,
                           images=len(req.images), new_images=len(new_images),
                           covered_images=covered_images,
                           prompt_tokens=len(req.prompt_ids))
        if not new_images:
            req.prefill_vision_states = None
            req.prefill_vision_feats = None
            req.prefill_vision_done = True
            return
        req.prefill_vision_states = [
            VisionEncodeState(self.engine.model, img) for img in new_images]
        req.prefill_vision_done = False

    def _start_prefill(self, req: ScheduledRequest) -> bool:
        """Create session / restore prefix and set up incremental prefill.

        Returns True if the request is already complete (full-prefix hit or
        max_tokens==0); otherwise advances on subsequent scheduler steps.
        """
        engine = self.engine
        cfg = engine.cfg
        n = len(req.prompt_ids)
        base_alloc = engine._alloc_len(n, req.params)
        if req.mtp_mode and engine.mtp is not None:
            work_len = min(int(cfg.max_position_embeddings),
                           base_alloc + int(engine.mtp_depth) + 2)
        else:
            work_len = base_alloc
        req.prefill_work_len = int(work_len)
        req.prefill_base_alloc = int(base_alloc)
        alloc = int(work_len)
        req.prefill_started = True
        req.prefill_start_time = time.perf_counter()

        # Prefix lookup happens before setting up vision encoding so a cache
        # hit can skip encoding covered images entirely.  Image content hashes
        # distinguish same-token-pattern images (all 224x224 images produce the
        # same 64 [IMG] placeholders).
        match_len, entry = 0, None
        if self.prefix_cache.enabled and not req.seed_canonical:
            use_idx = alloc > cfg.index_topk
            match_len, entry = self.prefix_cache.lookup(
                req.prompt_ids, require_indexer=use_idx,
                require_mtp=bool(req.mtp_mode),
                image_hashes=req.image_hashes)
            if match_len == 0 and req.mtp_mode:
                # No MTP-bearing snapshot: fall back to the target KV prefix
                # and disable MTP for this request rather than re-prefilling
                # the entire prompt from scratch.
                ml, me = self.prefix_cache.lookup(
                    req.prompt_ids, require_indexer=use_idx,
                    require_mtp=False, image_hashes=req.image_hashes)
                if ml > 0:
                    match_len, entry = ml, me
                    req.mtp_mode = False
            if match_len > 0 and entry is not None:
                if req.images:
                    covered = len(getattr(entry, "image_hashes", ()))
                    if covered > len(req.images):
                        match_len, entry = 0, None
                    else:
                        total_img = sum(1 for t in req.prompt_ids
                                        if t == cfg.image_token_id)
                        covered_tokens = sum(
                            self._vision_tokens_for_image(img)
                            for img in req.images[:covered])
                        suffix_img = sum(
                            1 for t in req.prompt_ids[match_len:]
                            if t == cfg.image_token_id)
                        expected_new = sum(
                            self._vision_tokens_for_image(img)
                            for img in req.images[covered:])
                        if (total_img != covered_tokens + expected_new or
                                suffix_img != expected_new):
                            match_len, entry = 0, None
                # For MTP + image partial hit, the MTP cache gap fill needs
                # the first suffix token embedding; if that token is an IMG
                # feature we must encode vision first, so fall back to a cold
                # MTP prefill in that rare case.
                if (match_len > 0 and entry is not None and
                        match_len < n and req.mtp_mode and engine.mtp is not None
                        and req.prompt_ids[match_len] == cfg.image_token_id):
                    match_len, entry = 0, None
        start = match_len if (match_len > 0 and entry is not None) else 0
        covered = (len(getattr(entry, "image_hashes", ()))
                   if (match_len > 0 and entry is not None and req.images)
                   else 0)
        req.prefill_vision_start = start
        self._init_vision_state(req, covered)

        attach_mtp = (
            engine.mtp is not None and not req.seed_canonical and
            not (match_len > 0 and entry is not None and
                 not getattr(entry, "has_mtp", False)))
        if not attach_mtp:
            req.mtp_mode = False
        session = Session(engine.model, alloc)
        if attach_mtp:
            session.mtp = engine.mtp.new_cache(alloc, session.page_table)
        req.session = session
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
            req.prefix_tokens_reused = match_len
            if (engine.mtp is not None and session.mtp is not None and
                    match_len < n and match_len > 0):
                first_emb = engine._embed_chunk(
                    [req.prompt_ids[match_len]],
                    req.prefill_feat_table, req.prefill_feat_row, match_len)
                engine.mtp.prefill_cache(
                    session.mtp, entry.last_hidden, first_emb, match_len - 1)
                if session.mtp.get("paged") is None:
                    mc_idx = ([session.mtp["idx_k"]]
                              if session.mtp.get("idx_k") is not None else [])
                    mx.eval(session.mtp["k"], session.mtp["v"], *mc_idx)
            if match_len == n:
                req.prefill_pos = n
                req.prefill_last_hidden = entry.last_hidden
                self._timing_event(
                    "prefill_start", rid=req.rid, prompt_tokens=n,
                    prefix_reused=n, approx=False, images=len(req.images))
                self._complete_prefill(req, entry.last_hidden)
                return True
        # Approximate grouped prefill is only justified for a long *unprefilled*
        # span.  With prefix-cache hits, the suffix is small even when the total
        # prompt is long; approximating that suffix corrupts the new context and
        # every snapshot derived from it.
        approx = engine._use_approx_prefill(n - start)
        req.prefill_approx = approx
        self._timing_event(
            "prefill_start", rid=req.rid, prompt_tokens=n,
            prefix_reused=match_len, approx=bool(approx),
            images=len(req.images),
            vision_pending=bool(req.prefill_vision_states))
        if approx:
            tail = max(0, min(int(engine.approx_tail), n - start))
            req.prefill_bulk_end = n - tail
            if start < req.prefill_bulk_end:
                self._set_approx_flags(session, True)
                req.prefill_approx_flags = True
        else:
            req.prefill_bulk_end = n
        req.prefill_pos = start
        return False

    def _canonical_head_logits(self, hidden: mx.array) -> mx.array:
        """Fixed-width padded head computation for explicit-seed decoding."""
        W = self.seed_batch_width
        if W > 1 and int(hidden.shape[0]) == 1:
            hidden = mx.concatenate([
                hidden,
                mx.zeros((W - 1, hidden.shape[1]), dtype=hidden.dtype),
            ], axis=0)
        return self.engine.model.logits(hidden, out_fp32=False)[0]

    def _complete_prefill(self, req: ScheduledRequest, hidden: mx.array):
        if req.prefill_approx_flags:
            self._set_approx_flags(req.session, False)
            req.prefill_approx_flags = False
        req.prefill_feat_table = None
        req.prefill_feat_row = None
        req.prefill_vision_states = None
        req.prefill_vision_feats = None
        req.prefill_vision_done = True
        if hidden is not None and int(hidden.shape[0]) > 1:
            hidden = hidden[-1:]
        if hidden is None:
            raise RuntimeError("prefill completed without hidden state")
        req.prefill_last_hidden = hidden
        if req.prefix_tokens_reused < len(req.prompt_ids):
            self._store_prefix_snapshot(req, req.session, hidden)
        if req.prefill_elapsed > 0.0:
            req.prompt_time = req.prefill_elapsed
        elif req.prefill_start_time:
            req.prompt_time = time.perf_counter() - req.prefill_start_time
        req.decode_start_time = time.perf_counter()
        self._timing_event(
            "prefill_done", rid=req.rid,
            prompt_tokens=len(req.prompt_ids),
            cached_tokens=int(req.prefix_tokens_reused),
            prompt_ms=round(float(req.prompt_time) * 1000.0, 2),
            approx=bool(req.prefill_approx),
            images=len(req.images))
        if req.max_tokens <= 0:
            self._finish_local(req, "length")
            return
        if req.mtp_mode and getattr(req.session, "mtp", None) is not None:
            # MTP state computes full logits when it starts; regular fallback
            # computes the local head row lazily if concurrency arrives.  Keep
            # the MTP cache synchronized even through regular batch decode so
            # we can resume speculation once the batch drains back to one.
            req.mtp_mode = False
            req.mtp_resume = True
            req.last_hidden = hidden
            req.logits_row = None
        elif req.seed_canonical:
            req.mtp_resume = False
            req.logits_row = self._canonical_head_logits(hidden)
        else:
            req.mtp_resume = False
            req.logits_row = self.engine.model.logits(hidden, out_fp32=False)[0]
        self.active.append(req)

    def _advance_vision(self, req: ScheduledRequest, layer_budget: int) -> tuple[int, bool]:
        """Advance incremental vision encoding for this request.

        Returns (layers_used, vision_completed). When the last image's adapter
        finishes, builds the concatenated feature table and IMG-token row map.
        """
        states = req.prefill_vision_states
        if states is None:
            req.prefill_vision_done = True
            return 0, True
        used = 0
        engine = self.engine
        t0 = time.perf_counter()
        layer_start = None
        total_layers = None
        try:
            st0 = states[req.prefill_vision_idx]
            layer_start = int(getattr(st0, "layers_done", 0))
            total_layers = int(getattr(st0, "total_layers", 0))
        except Exception:
            pass
        self._timing_event(
            "phase_start", phase="vision", rid=req.rid,
            image_idx=req.prefill_vision_idx, images=len(states),
            layer=layer_start, total_layers=total_layers,
            prompt_tokens=len(req.prompt_ids))
        while layer_budget > 0 and req.prefill_vision_idx < len(states):
            st = states[req.prefill_vision_idx]
            remaining = st.total_layers - st.layers_done
            if remaining > 0:
                take = min(layer_budget, remaining)
                st.step_layers(take, evaluate=True)
                used += take
                layer_budget -= take
                if not st.done:
                    break
            if st.done:
                out = st.finish()
                mx.eval(out)
                req.prefill_vision_feats.append(out)
                states[req.prefill_vision_idx] = None
                req.prefill_vision_idx += 1
        if req.prefill_vision_idx >= len(states):
            feats = req.prefill_vision_feats or []
            if feats:
                feat_table = feats[0] if len(feats) == 1 else mx.concatenate(feats, axis=0)
                if len(feats) > 1:
                    mx.eval(feat_table)
            else:
                feat_table = None
            n_img_tokens = int(feat_table.shape[0]) if feat_table is not None else 0
            cfg = engine.cfg
            vstart = int(getattr(req, "prefill_vision_start", 0))
            img_positions = np.array(
                [i for i, t in enumerate(req.prompt_ids)
                 if i >= vstart and t == cfg.image_token_id],
                dtype=np.int64)
            if len(img_positions) != n_img_tokens:
                raise ValueError(
                    f"image token count mismatch: suffix has {len(img_positions)} IMG tokens, "
                    f"vision encoder produced {n_img_tokens} embeddings")
            feat_row = np.full(len(req.prompt_ids), -1, dtype=np.int32)
            if n_img_tokens:
                feat_row[img_positions] = np.arange(n_img_tokens, dtype=np.int32)
            req.prefill_feat_table = feat_table
            req.prefill_feat_row = feat_row
            req.prefill_vision_states = None
            req.prefill_vision_feats = None
            req.prefill_vision_done = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._timing_event(
            "phase", phase="vision", rid=req.rid,
            duration_ms=round(elapsed_ms, 2), layers=used,
            image_idx=req.prefill_vision_idx, images=len(states),
            done=bool(req.prefill_vision_done),
            prompt_tokens=len(req.prompt_ids), slow=elapsed_ms >= 1000.0)
        if used > 0:
            self.timing.mark_progress()
        return used, req.prefill_vision_done

    def _advance_prefill(self, req: ScheduledRequest, budget: int):
        """Advance one incremental prefill by at most `budget` prompt tokens.

        Returns (remaining_budget, completed).
        """
        engine = self.engine
        cfg = engine.cfg
        n = len(req.prompt_ids)
        session = req.session
        feat_table, feat_row = req.prefill_feat_table, req.prefill_feat_row
        t_adv = time.perf_counter()
        start_pos = int(req.prefill_pos)
        self._timing_event(
            "phase_start", phase="prefill", rid=req.rid,
            pos=start_pos, prompt_tokens=n,
            approx=bool(req.prefill_approx), images=len(req.images))
        while budget > 0 and req.prefill_pos < n:
            pos = req.prefill_pos
            if req.prefill_approx and pos < req.prefill_bulk_end:
                if not req.prefill_approx_flags:
                    self._set_approx_flags(session, True)
                    req.prefill_approx_flags = True
                csz = min(budget, req.prefill_bulk_end - pos,
                          int(engine.prefill_chunk_size))
                ids_chunk = req.prompt_ids[pos:pos + csz]
                emb = engine._embed_chunk(ids_chunk, feat_table, feat_row, pos)
                hidden = engine.model.forward_chunk(session, emb)
                mx.eval(hidden)
                if getattr(session, "mtp", None) is not None:
                    engine._mtp_prefill_chunk(
                        session, hidden, pos, n, req.prompt_ids,
                        feat_table, feat_row)
                req.prefill_last_hidden = hidden[-1:]
                req.prefill_pos = pos + csz
                budget -= csz
                if req.prefill_pos >= req.prefill_bulk_end:
                    self._set_approx_flags(session, False)
                    req.prefill_approx_flags = False
            elif req.prefill_approx and pos >= req.prefill_bulk_end:
                if req.prefill_approx_flags:
                    self._set_approx_flags(session, False)
                    req.prefill_approx_flags = False
                emb = engine._embed_chunk(
                    [req.prompt_ids[pos]], feat_table, feat_row, pos)
                hidden = engine.model.forward_chunk(session, emb)
                mx.eval(hidden)
                if getattr(session, "mtp", None) is not None:
                    engine._mtp_prefill_chunk(
                        session, hidden, pos, n, req.prompt_ids,
                        feat_table, feat_row)
                req.prefill_last_hidden = hidden[-1:]
                req.prefill_pos = pos + 1
                budget -= 1
            else:
                csz = min(budget, n - pos, int(engine.prefill_chunk_size))
                ids_chunk = req.prompt_ids[pos:pos + csz]
                emb = engine._embed_chunk(ids_chunk, feat_table, feat_row, pos)
                hidden = engine.model.forward_chunk(session, emb)
                mx.eval(hidden)
                if getattr(session, "mtp", None) is not None:
                    engine._mtp_prefill_chunk(
                        session, hidden, pos, n, req.prompt_ids,
                        feat_table, feat_row)
                req.prefill_last_hidden = hidden[-1:]
                req.prefill_pos = pos + csz
                budget -= csz
            if req.prefill_pos >= n:
                if req.prefill_approx_flags:
                    self._set_approx_flags(session, False)
                    req.prefill_approx_flags = False
                elapsed = time.perf_counter() - t_adv
                req.prefill_elapsed += elapsed
                self._timing_event(
                    "phase", phase="prefill", rid=req.rid,
                    duration_ms=round(elapsed * 1000.0, 2),
                    tokens=int(req.prefill_pos - start_pos),
                    pos=int(req.prefill_pos), prompt_tokens=n,
                    approx=bool(req.prefill_approx), images=len(req.images),
                    slow=elapsed >= 1.0)
                if req.prefill_pos > start_pos:
                    self.timing.mark_progress()
                self._complete_prefill(req, req.prefill_last_hidden)
                return budget, True
        elapsed = time.perf_counter() - t_adv
        req.prefill_elapsed += elapsed
        self._timing_event(
            "phase", phase="prefill", rid=req.rid,
            duration_ms=round(elapsed * 1000.0, 2),
            tokens=int(req.prefill_pos - start_pos),
            pos=int(req.prefill_pos), prompt_tokens=n,
            approx=bool(req.prefill_approx), images=len(req.images),
            slow=elapsed >= 1.0)
        if req.prefill_pos > start_pos:
            self.timing.mark_progress()
        return budget, False

    def _advance_prefilling_batched(self, reqs: list[ScheduledRequest],
                                    budget: int) -> set[int]:
        """Batch-prefill cold exact requests in one forward when idle.

        Yields between scheduler steps at the bounded token budget, but avoids
        paying B separate forward passes for simultaneous cold requests (the
        common case for parallel subagents).  Only used when no decode rows are
        active; active-decode interleaving continues through the fair per-request
        incremental path.
        """
        engine = self.engine
        t0 = time.perf_counter()
        share = max(1, budget // max(1, len(reqs)))
        sessions: list[Session] = []
        embeds_list = []
        spans = []
        chunks = []
        total = 0
        for req in reqs:
            pos = req.prefill_pos
            n = len(req.prompt_ids)
            csz = min(share, n - pos, int(engine.prefill_chunk_size))
            if csz <= 0:
                continue
            ids_chunk = req.prompt_ids[pos:pos + csz]
            emb = engine._embed_chunk(
                ids_chunk, req.prefill_feat_table, req.prefill_feat_row, pos)
            spans.append((total, total + csz))
            total += csz
            sessions.append(req.session)
            embeds_list.append(emb)
            chunks.append((req, pos, csz))
        completed: set[int] = set()
        if not chunks:
            return completed
        embeds = (embeds_list[0] if len(embeds_list) == 1
                  else mx.concatenate(embeds_list, axis=0))
        hidden = engine.model.forward_chunk_batched_prefill(
            sessions, embeds, spans)
        mx.eval(hidden)
        elapsed = time.perf_counter() - t0
        self._timing_event(
            "phase", phase="prefill_batch", duration_ms=round(elapsed * 1000.0, 2),
            tokens=int(total), requests=len(chunks), slow=elapsed >= 1.0)
        if total > 0:
            self.timing.mark_progress()
        for (req, pos, csz), (start, end) in zip(chunks, spans):
            req.prefill_last_hidden = hidden[end - 1:end]
            if getattr(req.session, "mtp", None) is not None:
                engine._mtp_prefill_chunk(
                    req.session, hidden[start:end], pos, len(req.prompt_ids),
                    req.prompt_ids, req.prefill_feat_table,
                    req.prefill_feat_row)
            req.prefill_pos = pos + csz
            req.prefill_elapsed += elapsed
            if req.prefill_pos >= len(req.prompt_ids):
                self._complete_prefill(req, req.prefill_last_hidden)
                completed.add(id(req))
        return completed

    def _advance_prefilling(self, budget: int):
        if not self.prefilling:
            return
        live = [r for r in self.prefilling if not r.done]
        if not live:
            self.prefilling = []
            return
        # Cancellation / timeout checks happen at scheduler boundaries.
        remaining: list[ScheduledRequest] = []
        for req in live:
            if req.cancelled:
                self._abort_prefill(req, req.cancel_reason)
                continue
            if self.engine.tp_size <= 1 and self._timed_out(req):
                self._abort_prefill(req, "timeout")
                continue
            remaining.append(req)
        live = remaining
        if not live:
            self.prefilling = []
            return
        # Explicit-seed requests use a canonical vision path: one layer per
        # scheduler step per request regardless of other traffic/config.
        for req in live:
            if (req.seed_canonical and not req.done and
                    req.prefill_vision_states is not None and
                    not req.prefill_vision_done):
                if req.cancelled:
                    self._abort_prefill(req, req.cancel_reason)
                    continue
                if self.engine.tp_size <= 1 and self._timed_out(req):
                    self._abort_prefill(req, "timeout")
                    continue
                self._advance_vision(req, 1)
        # Advance normal incremental vision encoding with a global per-step
        # layer budget, rotating fairly across requests that still have images.
        vision_pending = [
            r for r in live
            if (not r.seed_canonical and not r.done and
                r.prefill_vision_states is not None and
                not r.prefill_vision_done)
        ]
        if vision_pending:
            vl = self.vision_step_layers
            start = self._vision_rr % max(1, len(live))
            candidates = [live[(start + i) % len(live)] for i in range(len(live))]
            consumed = 0
            for req in candidates:
                if consumed >= vl:
                    break
                if req.seed_canonical:
                    continue
                if req.prefill_vision_states is None or req.prefill_vision_done:
                    continue
                if req.cancelled:
                    self._abort_prefill(req, req.cancel_reason)
                    continue
                if self.engine.tp_size <= 1 and self._timed_out(req):
                    self._abort_prefill(req, "timeout")
                    continue
                used, _done = self._advance_vision(req, vl - consumed)
                consumed += used
            self._vision_rr = (start + 1) % max(1, len(live))
        live = [r for r in live if not r.done]
        completed_ids: set[int] = set()
        # Canonical seeded token prefill: fixed chunk per scheduler step,
        # independent of shared budgets / concurrency membership.
        for req in live:
            if not req.seed_canonical or not req.prefill_vision_done:
                continue
            if req.done:
                completed_ids.add(id(req))
                continue
            if req.cancelled:
                self._abort_prefill(req, req.cancel_reason)
                completed_ids.add(id(req))
                continue
            if self.engine.tp_size <= 1 and self._timed_out(req):
                self._abort_prefill(req, "timeout")
                completed_ids.add(id(req))
                continue
            _left, done = self._advance_prefill(
                req, self.seed_prefill_chunk_tokens)
            if done:
                completed_ids.add(id(req))
        token_live = [
            r for r in live
            if not r.seed_canonical and r.prefill_vision_done and not r.done]
        if token_live and budget > 0:
            can_batch = (
                not self.active and len(token_live) >= 2 and
                all((req.prefill_vision_done and not req.prefill_approx and
                     not req.mtp_mode and not req.cancelled and
                     (self.engine.tp_size > 1 or not self._timed_out(req)))
                    for req in token_live))
            if can_batch:
                completed_ids.update(
                    self._advance_prefilling_batched(token_live, budget))
            else:
                share = max(1, budget // len(token_live))
                for req in token_live:
                    if req.done:
                        completed_ids.add(id(req))
                        continue
                    if req.cancelled:
                        self._abort_prefill(req, req.cancel_reason)
                        completed_ids.add(id(req))
                        continue
                    if self.engine.tp_size <= 1 and self._timed_out(req):
                        self._abort_prefill(req, "timeout")
                        completed_ids.add(id(req))
                        continue
                    if budget <= 0:
                        break
                    allot = min(share, budget)
                    left, done = self._advance_prefill(req, allot)
                    budget -= (allot - left)
                    if done:
                        completed_ids.add(id(req))
        self.prefilling = [
            r for r in self.prefilling
            if not r.done and id(r) not in completed_ids]

    def _prune_pending(self, check_timeout: bool):
        if not self.pending:
            return
        keep = deque()
        while self.pending:
            req = self.pending.popleft()
            if req.cancelled:
                self._finish_local(req, req.cancel_reason)
                continue
            if check_timeout and self._timed_out(req):
                self._finish_local(req, "timeout")
                continue
            keep.append(req)
        self.pending = keep

    def _prune_active(self, timeout_check: bool = True):
        changed = False
        keep: list[ScheduledRequest] = []
        for req in self.active:
            if req.cancelled:
                reason = req.cancel_reason
            elif timeout_check and self._timed_out(req):
                reason = "timeout"
            else:
                keep.append(req)
                continue
            if req.mtp_state is not None:
                self._mark_mtp_stats(req.mtp_state)
                req.mtp_state = None
            req.mtp_mode = False
            req.mtp_resume = False
            req.forced_next_token = None
            req.last_hidden = None
            if req.session is not None:
                req.session.mtp = None
            self._finish_local(req, reason)
            changed = True
        if changed:
            self.active = keep
            if self.batch_session is not None:
                self.batch_session.sync_back()
                self.batch_session = None
            self._batch_reqs = None
            self._last_logits = None
            self._last_logits_reqs = None


    def _get_dummy_session(self) -> Session:
        if self._dummy_session is None:
            # Minimal valid per-row state for fixed-width canonical decode
            # padding. GPU ops are row-independent, so dummy rows do not
            # perturb real rows; only kernel shape matters.
            self._dummy_session = Session(self.engine.model, 1)
        return self._dummy_session

    def _desired_batch_rows(self):
        active = list(self.active)
        if any(r.seed_canonical for r in active):
            W = self.seed_batch_width
            if len(active) > W:
                raise RuntimeError(
                    f"seeded canonical batch active rows {len(active)} exceeds width {W}")
            dummy = self._get_dummy_session()
            dummy.pos = 0
            sessions = [r.session for r in active] + [dummy] * (W - len(active))
            row_reqs = list(active) + [None] * (W - len(active))
            return sessions, row_reqs, True
        return [r.session for r in active], list(active), False

    def _ensure_batch_session(self):
        sessions, row_reqs, padded = self._desired_batch_rows()
        if self.batch_session is not None:
            old_reqs = self._batch_reqs
            same = (old_reqs is not None and len(old_reqs) == len(row_reqs)
                    and all(a is b for a, b in zip(old_reqs, row_reqs)))
            if not same:
                self.batch_session.sync_back()
                self.batch_session = None
                self._batch_reqs = None
        if self.batch_session is None:
            self.batch_session = BatchSession(self.engine.model, sessions)
            self._batch_reqs = row_reqs
        return row_reqs, padded

    def _emit_token_text(self, req: ScheduledRequest, token: int, finished: bool = False,
                         emit: bool = True):
        """Decode generated tokens and enqueue a safe streaming chunk if any."""
        if not finished and not req.streaming:
            if not req.stop_strs:
                return None
        if not emit and not req.stop_strs and not finished:
            return None
        if req.decoder is None:
            req.decoder = self.engine.tokenizer.incremental_decoder()
        new_text = req.decoder.add(token) if not finished else self.engine.tokenizer.decode(req.generated)
        hit_stop = None
        for s in req.stop_strs:
            idx = new_text.find(s)
            if idx >= 0:
                hit_stop = idx if hit_stop is None else min(hit_stop, idx)
        if finished:
            if hit_stop is not None:
                new_text = new_text[:hit_stop]
            safe_len = len(new_text)
        else:
            if hit_stop is not None:
                safe_len = hit_stop
            else:
                safe_len = len(new_text)
                if new_text.endswith("\ufffd"):
                    safe_len = max(req.emitted_len, len(new_text) - 1)
                if req.max_stop_len > 1:
                    safe_len = max(req.emitted_len,
                                   min(safe_len, len(new_text) - (req.max_stop_len - 1)))
            safe_len = max(safe_len, req.emitted_len)
        if safe_len > req.emitted_len:
            chunk = new_text[req.emitted_len:safe_len]
            req.emitted_text += chunk
            req.emitted_len = safe_len
            if emit:
                req.events.put({"type": "token", "id": token, "text": chunk,
                                "t": time.perf_counter()})
        return hit_stop

    def _finish(self, req: ScheduledRequest, finish_reason: str | None = None):
        if req.done:
            return
        req.mtp_state = None
        req.mtp_mode = False
        req.mtp_resume = False
        req.last_hidden = None
        req.forced_next_token = None
        if req.session is not None:
            req.session.mtp = None
        if finish_reason is not None:
            req.finish_reason = finish_reason
        full_text = self.engine.tokenizer.decode(req.generated)
        for s in req.stop_strs:
            idx = full_text.find(s)
            if idx >= 0:
                full_text = full_text[:idx]
                req.finish_reason = "stop"
                break
        if len(full_text) > req.emitted_len:
            chunk = full_text[req.emitted_len:]
            req.emitted_text += chunk
            req.emitted_len = len(full_text)
            req.events.put({"type": "token", "id": req.generated[-1] if req.generated else -1,
                            "text": chunk, "t": time.perf_counter()})
        content, reasoning = _extract_thinking(full_text)
        decode_time = max(0.0, time.perf_counter() - req.decode_start_time) if req.decode_start_time else 0.0
        result = GenerationOutput(
            text=content,
            tokens=list(req.generated),
            prompt_tokens=len(req.prompt_ids),
            completion_tokens=len(req.generated),
            finish_reason=req.finish_reason,
            reasoning_content=reasoning,
            logprobs=req.logprobs,
            prompt_time=req.prompt_time,
            decode_time=decode_time,
            cached_tokens=req.prefix_tokens_reused,
        )
        req.result = result
        req.done = True
        if req.session is not None:
            req.session.mtp = None
            req.session.release()
            req.session = None
        req.events.put({"type": "done", "result": result})

    def _sample_active(self, reqs: list[ScheduledRequest], rows: list[mx.array] | None,
                       full_logits: mx.array | None = None, forced=None):
        """Sample one token per active request. Returns (tokens, lps, tops)."""
        if not reqs:
            return [], [], []
        if full_logits is None and rows is not None and len(rows) > 1:
            full_logits = mx.concatenate([r[None] for r in rows], axis=0)
        elif full_logits is None and rows is not None and len(rows) == 1:
            full_logits = rows[0][None]
        if forced is None:
            forced = [None] * len(reqs)
        nf = [i for i, f in enumerate(forced) if f is None]
        if not nf:
            return [int(f) for f in forced], [None] * len(reqs), [None] * len(reqs)
        all_greedy = all(
            (reqs[i].params.temperature <= 0.0 and not reqs[i].params.logprobs and
             reqs[i].params.repetition_penalty == 1.0 and reqs[i].params.frequency_penalty == 0.0 and
             reqs[i].params.presence_penalty == 0.0)
            for i in nf)
        extra = [ik for r in reqs for ik in self.engine._idx_cache_arrays(r.session)]
        extra.extend(self._resume_mtp_arrays(reqs))
        idxs: list[int] = [0] * len(reqs)
        lps: list = [None] * len(reqs)
        tops: list = [None] * len(reqs)
        if all_greedy:
            arg = mx.argmax(full_logits, axis=-1)
            if extra:
                mx.eval(arg, *extra)
                arr = [int(t) for t in arg.tolist()]
            else:
                arr = [int(t) for t in arg.tolist()]
            for i in nf:
                idxs[i] = arr[i]
        else:
            for i in nf:
                tok, lp, top = reqs[i].sampler.sample(
                    full_logits[i], reqs[i].generated,
                    extra_eval=(extra or None))
                idxs[i] = int(tok)
                lps[i] = lp
                tops[i] = top
        for i, f in enumerate(forced):
            if f is not None:
                idxs[i] = int(f)
        return idxs, lps, tops

    def _ensure_sampler(self, req: ScheduledRequest):
        if req.sampler is None:
            req.sampler = Sampler(req.params, self.engine.cfg.vocab_size)
        return req.sampler

    # --------------------------- solo MTP fast path ---------------------------
    def _mtp_eligible(self, req: ScheduledRequest) -> bool:
        if req.seed_canonical:
            return False
        mtp = getattr(self.engine, "mtp", None)
        if mtp is None or req.max_tokens <= 0:
            return False
        p = req.params
        if (p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0 or
                p.presence_penalty != 0.0 or p.logprobs):
            return False
        cfg = self.engine.cfg
        if p.temperature <= 0.0:
            return True
        return (p.temperature > 0.0 and p.min_p > 0.0 and
                p.top_p >= 1.0 and not (p.top_k and p.top_k < cfg.vocab_size))

    def _mark_mtp_stats(self, state):
        try:
            self.engine.last_mtp_stats = state.stats()
        except Exception:
            pass

    def _resume_mtp_arrays(self, reqs: list[ScheduledRequest]) -> list:
        out = []
        for req in reqs:
            if not req.mtp_resume or req.session is None:
                continue
            mtp = getattr(req.session, "mtp", None)
            if mtp is None or mtp.get("paged") is not None:
                continue
            out.append(mtp["k"])
            out.append(mtp["v"])
            ik = mtp.get("idx_k")
            if ik is not None:
                out.append(ik)
        return out

    def _prepare_mtp_resume(self, req: ScheduledRequest):
        """Finalize pending state/MTP cache writes before resuming MTP."""
        if self.batch_session is not None:
            self.batch_session.sync_back()
            self.batch_session = None
        self._batch_reqs = None
        self._last_logits = None
        self._last_logits_reqs = None
        sess = req.session
        arrays = []
        if req.last_hidden is not None:
            arrays.append(req.last_hidden)
        mtp = getattr(sess, "mtp", None)
        if mtp is not None and mtp.get("paged") is None:
            arrays.extend([mtp["k"], mtp["v"]])
            if mtp.get("idx_k") is not None:
                arrays.append(mtp["idx_k"])
        if sess is not None:
            for c in sess.gdp.values():
                arrays.extend([c["state"], c["conv_state"]])
        if arrays:
            mx.eval(*arrays)
        if req.last_hidden is None:
            raise RuntimeError("MTP resume missing last hidden state")

    def _resume_mtp_prefill_step(self, reqs: list[ScheduledRequest]):
        """Keep handed-off MTP caches synchronized during regular decode."""
        engine = self.engine
        for req in reqs:
            if not req.mtp_resume or req.session is None:
                continue
            mtp = getattr(req.session, "mtp", None)
            if mtp is None or req.last_hidden is None:
                continue
            pos = len(req.prompt_ids) + len(req.generated) - 2
            if pos < 0:
                continue
            emb = engine.model.embed_w[mx.array([req.feed_token], dtype=mx.int32)]
            engine.mtp.prefill_cache(mtp, req.last_hidden, emb, pos)

    def _start_mtp_request(self, req: ScheduledRequest):
        """Create the stepwise MTP decoder state for a prefilled request."""
        hidden = req.last_hidden if req.last_hidden is not None else req.prefill_last_hidden
        state = self.engine._new_mtp_state(
            req.session, hidden, req.params,
            max_tokens=req.max_tokens,
            work_len=req.prefill_work_len,
            base_alloc=req.prefill_base_alloc,
            stop_ids=req.stop_ids)
        req.mtp_state = state
        req.mtp_mode = False
        req.mtp_resume = False
        req.logits_row = None
        if req.mtp_started_once:
            self.mtp_resume_requests += 1
        else:
            req.mtp_started_once = True
        self.mtp_solo_requests += 1
        self.batch_session = None
        self._batch_reqs = None
        self._last_logits = None
        self._last_logits_reqs = None

    def _handoff_mtp(self, req: ScheduledRequest):
        """Stop speculating and convert an MTP request into a regular active row."""
        state = req.mtp_state
        if state is None:
            return
        self._mark_mtp_stats(state)
        hidden = state.target_hidden
        forced = state.handoff_forced_token()
        rng_state = state.handoff_rng_state()
        req.mtp_state = None
        req.mtp_mode = False
        req.mtp_resume = True
        req.last_hidden = hidden
        req.forced_next_token = int(forced) if forced is not None else None
        req.logits_row = self.engine.model.logits(hidden, out_fp32=False)[0]
        req.prefill_last_hidden = hidden
        if rng_state is not None:
            self._ensure_sampler(req).adopt_numpy_rng_state(rng_state)
        self.batch_session = None
        self._batch_reqs = None
        self._last_logits = None
        self._last_logits_reqs = None

    def _process_mtp_tokens(self, req: ScheduledRequest, tokens: list[int]) -> bool:
        """Append/emit scheduler-visible tokens from one MTP round.

        All ranks execute the same deterministic stop/max decisions; only rank
        0 enqueues streaming events (rank 1 emits none but updates its local
        request state for handoff/stop parity).
        """
        emit = (self.engine.tp_size <= 1 or self.engine.tp_rank == 0)
        for token in tokens:
            token = int(token)
            if token in req.stop_ids:
                req.finish_reason = "stop"
                self._finish_local(req, "stop")
                return True
            req.generated.append(token)
            self.mtp_solo_tokens += 1
            hit_stop = self._emit_token_text(
                req, token, finished=False, emit=emit)
            if hit_stop is not None:
                req.finish_reason = "stop"
                self._finish_local(req, "stop")
                return True
            if len(req.generated) >= req.max_tokens:
                req.finish_reason = "length"
                self._finish_local(req, "length")
                return True
        return False

    def _step_mtp_round(self, req: ScheduledRequest) -> bool:
        """Run one bounded MTP round and process its tokens. Returns finished."""
        state = req.mtp_state
        if state is None:
            return True
        t0 = time.perf_counter()
        self._timing_event("phase_start", phase="mtp_round", rid=req.rid,
                           generated=len(req.generated))
        tokens = state.step_round()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._timing_event(
            "phase", phase="mtp_round", rid=req.rid,
            duration_ms=round(elapsed_ms, 2), tokens=len(tokens),
            generated=len(req.generated), slow=elapsed_ms >= 1000.0)
        if tokens:
            self.timing.mark_progress()
        finished = self._process_mtp_tokens(req, tokens)
        if finished or state.done:
            if not finished:
                # Guard: state ended at a limit the request processor should
                # normally have hit; finish without issuing another round.
                self._finish_local(req, "length")
            self._mark_mtp_stats(state)
            req.mtp_state = None
            req.mtp_mode = False
            req.mtp_resume = False
            req.last_hidden = None
            req.prefill_last_hidden = None
            if req.session is not None:
                req.session.mtp = None
            if req in self.active:
                self.active.remove(req)
            self.batch_session = None
            self._batch_reqs = None
            self._last_logits = None
            self._last_logits_reqs = None
            return True
        return False

    def _disable_mtp_prefill(self):
        """New work arrived while MTP was prefilling: drop speculative start."""
        for req in self.prefilling:
            if req.mtp_mode and req.mtp_state is None:
                req.mtp_mode = False
                req.mtp_resume = False
                req.last_hidden = None

    # --------------------------- one scheduler step ---------------------------
    def step(self):
        """Admit queued requests, advance all active sequences by one token, run one batch forward.

        Returns the number of active requests after the step. Works single-node or
        TP lockstep (both ranks must call step() with identical submissions).
        """
        t0 = time.perf_counter()
        self.timing.set_busy(True)
        self._decode_tokens_step = 0
        self._decode_active_step = 0
        self.timing.record(
            "step_start", active=len(self.active), queued=len(self.pending),
            prefilling=len(self.prefilling))
        n = 0
        try:
            if self.engine.tp_size > 1:
                n = self._step_tp()
            else:
                n = self._step_single()
            return n
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._timing_event(
                "step", duration_ms=round(elapsed_ms, 2), active_after=n,
                active=len(self.active), queued=len(self.pending),
                prefilling=len(self.prefilling), slow=elapsed_ms >= 1000.0)
            now = time.perf_counter()
            dec_ev = None
            if self._decode_tokens_step > 0:
                dec_ev = self._decode_acc.add(
                    now, self._decode_tokens_step,
                    self._decode_active_step or max(1, n))
            elif self._decode_acc.pending:
                dec_ev = self._decode_acc.flush(now)
            if dec_ev is not None:
                self._timing_event("decode", **dec_ev)
            self.timing.mark_progress()
            self.timing.set_busy(bool(self.has_work()))

    def _step_single(self):
        """Single-node scheduler step: chunked prefill + interleaved decode/MTP."""
        self._prune_pending(check_timeout=True)
        self._prune_active(timeout_check=True)
        mtp_req = next((r for r in self.active if r.mtp_state is not None), None)
        if mtp_req is not None:
            if self.pending or self.prefilling or len(self.active) > 1:
                # Cooperative handoff: no full-generation blocking.  The
                # request joins the regular batch on this same step.
                self._handoff_mtp(mtp_req)
            else:
                for _ in range(self.mtp_rounds_per_step):
                    if self.pending or self.prefilling or len(self.active) > 1:
                        break
                    if self._step_mtp_round(mtp_req):
                        break
                return len(self.active)
        if self.pending and self.prefilling:
            # Another request is waiting while an MTP request prefills: drop
            # MTP cache filling and use the normal concurrent path.
            self._disable_mtp_prefill()
        solo_mtp_candidate = (
            not self.active and not self.prefilling and len(self.pending) == 1 and
            self._mtp_eligible(self.pending[0]))
        admitted = 0
        while (self.pending and
               len(self.active) + len(self.prefilling) < self.max_batch):
            req = self.pending[0]
            if not self._kv_fits(req):
                break
            self.pending.popleft()
            self._ensure_sampler(req)
            req.mtp_mode = bool(solo_mtp_candidate and admitted == 0)
            admitted += 1
            completed = self._start_prefill(req)
            if not completed:
                self.prefilling.append(req)
        if self.prefilling:
            budget = (self.prefill_step_tokens if self.active
                      else max(self.prefill_step_tokens,
                               self.cold_prefill_step_tokens))
            self._advance_prefilling(budget)
        if not self.active:
            return 0
        if len(self.active) == 1 and not self.prefilling and not self.pending:
            req = self.active[0]
            if (req.mtp_state is None and req.mtp_resume and
                    req.session is not None and
                    getattr(req.session, "mtp", None) is not None and
                    self._mtp_eligible(req)):
                self._prepare_mtp_resume(req)
                self._start_mtp_request(req)
                for _ in range(self.mtp_rounds_per_step):
                    if self.pending or self.prefilling or len(self.active) > 1:
                        break
                    if self._step_mtp_round(req):
                        break
                return len(self.active)
        for req in self.active:
            if req.logits_row is None:
                hidden = (req.last_hidden if req.last_hidden is not None
                          else req.prefill_last_hidden)
                if hidden is None:
                    raise RuntimeError("missing hidden state before decode")
                req.logits_row = self.engine.model.logits(hidden, out_fp32=False)[0]

        reqs = list(self.active)
        self._decode_active_step = max(self._decode_active_step, len(reqs))
        cached_full = (
            self._last_logits
            if (self._last_logits is not None and self._last_logits_reqs is not None
                and len(self._last_logits_reqs) == len(reqs)
                and all(a is b for a, b in zip(self._last_logits_reqs, reqs)))
            else None)
        if cached_full is not None:
            rows = None
        else:
            rows = [r.logits_row for r in reqs]
        forced = [r.forced_next_token for r in reqs]
        idxs, lps, tops = self._sample_active(reqs, rows, cached_full, forced=forced)
        remaining: list[ScheduledRequest] = []
        for req, token, lp, top in zip(reqs, idxs, lps, tops):
            req.forced_next_token = None
            if req.cancelled:
                self._finish(req, req.cancel_reason)
                continue
            if token in req.stop_ids:
                req.finish_reason = "stop"
                self._finish(req)
                continue
            req.generated.append(token)
            self._decode_tokens_step += 1
            if req.params.logprobs:
                req.logprobs.append({
                    "token": self.engine.tokenizer.decode([token]),
                    "token_id": token,
                    "logprob": lp,
                    "top_logprobs": [
                        {"token": self.engine.tokenizer.decode([tid]), "token_id": tid, "logprob": lv}
                        for tid, lv in (top or [])
                    ],
                })
            hit_stop = self._emit_token_text(req, token, finished=False)
            if hit_stop is not None:
                req.finish_reason = "stop"
                self._finish(req)
                continue
            if len(req.generated) >= req.max_tokens:
                req.finish_reason = "length"
                self._finish(req)
                continue
            req.feed_token = token
            remaining.append(req)

        self.active = remaining
        if not self.active:
            if self.batch_session is not None:
                self.batch_session.sync_back()
                self.batch_session = None
            self._batch_reqs = None
            self._last_logits = None
            self._last_logits_reqs = None
            return 0

        self._resume_mtp_prefill_step(self.active)
        row_reqs, padded = self._ensure_batch_session()
        n_real = len(self.active)
        W = len(row_reqs)
        if W > n_real:
            for i in range(n_real, W):
                self.batch_session.positions[i] = 0
        feed = np.array(
            [r.feed_token if r is not None else 0 for r in row_reqs],
            dtype=np.int32)
        emb = self.engine.model.embed_w[mx.array(feed)]
        hidden = self.engine.model.forward_chunk(self.batch_session, emb)
        if padded:
            h_head = hidden[:n_real]
            if n_real < W:
                h_head = mx.concatenate([
                    h_head,
                    mx.zeros((W - n_real, hidden.shape[1]), dtype=hidden.dtype),
                ], axis=0)
            logits_all = self.engine.model.logits(h_head, out_fp32=False)
        else:
            logits_all = self.engine.model.logits(hidden, out_fp32=False)
        for i, req in enumerate(self.active):
            req.logits_row = logits_all[i]
            if (req.mtp_resume and req.session is not None and
                    getattr(req.session, "mtp", None) is not None):
                req.last_hidden = hidden[i:i + 1]
        self._last_logits = logits_all[:n_real] if padded else logits_all
        self._last_logits_reqs = list(self.active)
        return len(self.active)

    def _sample_from_full(self, reqs: list[ScheduledRequest], full_logits: mx.array,
                          forced=None):
        """Sample one token per active request from full logits [B,V] (rank 0 only)."""
        if forced is None:
            forced = [None] * len(reqs)
        nf = [i for i, f in enumerate(forced) if f is None]
        idxs: list[int] = [0] * len(reqs)
        lps: list = [None] * len(reqs)
        tops: list = [None] * len(reqs)
        if nf:
            all_greedy = all(
                (reqs[i].params.temperature <= 0.0 and not reqs[i].params.logprobs and
                 reqs[i].params.repetition_penalty == 1.0 and reqs[i].params.frequency_penalty == 0.0 and
                 reqs[i].params.presence_penalty == 0.0)
                for i in nf)
            if all_greedy:
                arr = [int(t) for t in mx.argmax(full_logits, axis=-1).tolist()]
                for i in nf:
                    idxs[i] = arr[i]
            else:
                mx.eval(full_logits)
                from_cpu = self.engine.tp_size > 1
                for i in nf:
                    tok, lp, top = self._ensure_sampler(reqs[i]).sample(
                        full_logits[i], reqs[i].generated, from_cpu=from_cpu)
                    idxs[i] = int(tok)
                    lps[i] = lp
                    tops[i] = top
        for i, f in enumerate(forced):
            if f is not None:
                idxs[i] = int(f)
        return idxs, lps, tops

    def _finish_placeholder(self, req: ScheduledRequest, finish_reason: str = "stop"):
        """Rank-1 placeholder done event (no sampling/tokenization work needed)."""
        if req.done:
            return
        req.mtp_state = None
        req.mtp_mode = False
        req.mtp_resume = False
        req.last_hidden = None
        req.forced_next_token = None
        if req.session is not None:
            req.session.mtp = None
        req.finish_reason = finish_reason
        req.done = True
        decode_time = max(0.0, time.perf_counter() - req.decode_start_time) if req.decode_start_time else 0.0
        req.result = GenerationOutput(
            text="", tokens=[], prompt_tokens=len(req.prompt_ids), completion_tokens=0,
            finish_reason=finish_reason, reasoning_content=None, logprobs=None,
            prompt_time=req.prompt_time, decode_time=decode_time,
        )
        if req.session is not None:
            req.session.mtp = None
            req.session.release()
            req.session = None
        req.events.put({"type": "done", "result": req.result})

    def _step_tp(self):
        """TP lockstep scheduler step. Both ranks submit identical requests."""
        engine = self.engine
        rank = engine.tp_rank
        self._prune_pending(check_timeout=False)
        self._prune_active(timeout_check=False)
        mtp_req = next((r for r in self.active if r.mtp_state is not None), None)
        if mtp_req is not None:
            if self.pending or self.prefilling or len(self.active) > 1:
                self._handoff_mtp(mtp_req)
            else:
                for _ in range(self.mtp_rounds_per_step):
                    if self._step_mtp_round(mtp_req):
                        break
                return len(self.active)
        if self.pending and self.prefilling:
            self._disable_mtp_prefill()
        solo_mtp_candidate = (
            not self.active and not self.prefilling and len(self.pending) == 1 and
            self._mtp_eligible(self.pending[0]))
        admitted = 0
        while (self.pending and
               len(self.active) + len(self.prefilling) < self.max_batch):
            req = self.pending[0]
            if not self._kv_fits(req):
                break
            self.pending.popleft()
            self._ensure_sampler(req)
            req.mtp_mode = bool(solo_mtp_candidate and admitted == 0)
            admitted += 1
            completed = self._start_prefill(req)
            if not completed:
                self.prefilling.append(req)
        if self.prefilling:
            budget = (self.prefill_step_tokens if self.active
                      else max(self.prefill_step_tokens,
                               self.cold_prefill_step_tokens))
            self._advance_prefilling(budget)
        if not self.active:
            return 0
        if len(self.active) == 1 and not self.prefilling and not self.pending:
            req = self.active[0]
            if (req.mtp_state is None and req.mtp_resume and
                    req.session is not None and
                    getattr(req.session, "mtp", None) is not None and
                    self._mtp_eligible(req)):
                self._prepare_mtp_resume(req)
                self._start_mtp_request(req)
                for _ in range(self.mtp_rounds_per_step):
                    if self._step_mtp_round(req):
                        break
                return len(self.active)
        for req in self.active:
            if req.logits_row is None:
                hidden = (req.last_hidden if req.last_hidden is not None
                          else req.prefill_last_hidden)
                if hidden is None:
                    raise RuntimeError("missing hidden state before decode")
                req.logits_row = engine.model.logits(hidden, out_fp32=False)[0]
        reqs = list(self.active)
        self._decode_active_step = max(self._decode_active_step, len(reqs))
        if (self._last_logits is not None
                and self._last_logits_reqs is not None
                and len(self._last_logits_reqs) == len(reqs)
                and all(a is b for a, b in zip(self._last_logits_reqs, reqs))):
            local_logits = self._last_logits
        else:
            rows = [r.logits_row for r in reqs]
            if len(rows) == 1:
                local_logits = rows[0][None]
            else:
                local_logits = mx.concatenate([r[None] for r in rows], axis=0)
        extra_idx = [ik for r in reqs for ik in engine._idx_cache_arrays(r.session)]
        extra_idx.extend(self._resume_mtp_arrays(reqs))
        full_logits = engine._combine_batch_logits(local_logits, extra_idx or None)  # collective on both ranks
        forced = [r.forced_next_token for r in reqs]
        if rank == 0:
            idxs, lps, tops = self._sample_from_full(reqs, full_logits, forced=forced)
            codes = [0] * len(reqs)
            remaining: list[ScheduledRequest] = []
            for i, (req, token, lp, top) in enumerate(zip(reqs, idxs, lps, tops)):
                req.forced_next_token = None
                if req.cancelled:
                    self._finish(req, req.cancel_reason)
                    codes[i] = 0
                    continue
                if token in req.stop_ids:
                    req.finish_reason = "stop"
                    self._finish(req)
                    codes[i] = 0
                    continue
                req.generated.append(token)
                self._decode_tokens_step += 1
                if req.params.logprobs:
                    req.logprobs.append({
                        "token": engine.tokenizer.decode([token]),
                        "token_id": token,
                        "logprob": lp,
                        "top_logprobs": [
                            {"token": engine.tokenizer.decode([tid]), "token_id": tid, "logprob": lv}
                            for tid, lv in (top or [])
                        ],
                    })
                hit_stop = self._emit_token_text(req, token, finished=False)
                if hit_stop is not None:
                    req.finish_reason = "stop"
                    self._finish(req)
                    codes[i] = 0
                    continue
                if len(req.generated) >= req.max_tokens:
                    req.finish_reason = "length"
                    self._finish(req)
                    codes[i] = 0
                    continue
                req.feed_token = token
                codes[i] = token + 1
                remaining.append(req)
        else:
            idxs = [0] * len(reqs)
            codes = [0] * len(reqs)
            remaining = []
        codes = engine._broadcast_int_vector(codes)
        if rank != 0:
            remaining = []
            for req, code in zip(reqs, codes):
                req.forced_next_token = None
                if code == 0:
                    self._finish_placeholder(req)
                else:
                    req.feed_token = code - 1
                    req.generated.append(code - 1)
                    self._decode_tokens_step += 1
                    remaining.append(req)
        self.active = remaining
        if not self.active:
            if self.batch_session is not None:
                self.batch_session.sync_back()
                self.batch_session = None
            self._batch_reqs = None
            self._last_logits = None
            self._last_logits_reqs = None
            return 0
        self._resume_mtp_prefill_step(self.active)
        row_reqs, padded = self._ensure_batch_session()
        n_real = len(self.active)
        W = len(row_reqs)
        if W > n_real:
            for i in range(n_real, W):
                self.batch_session.positions[i] = 0
        feed = np.array(
            [r.feed_token if r is not None else 0 for r in row_reqs],
            dtype=np.int32)
        emb = engine.model.embed_w[mx.array(feed)]
        hidden = engine.model.forward_chunk(self.batch_session, emb)
        if padded:
            h_head = hidden[:n_real]
            if n_real < W:
                h_head = mx.concatenate([
                    h_head,
                    mx.zeros((W - n_real, hidden.shape[1]), dtype=hidden.dtype),
                ], axis=0)
            logits_all = engine.model.logits(h_head, out_fp32=False)
        else:
            logits_all = engine.model.logits(hidden, out_fp32=False)
        for i, req in enumerate(self.active):
            req.logits_row = logits_all[i]
            if (req.mtp_resume and req.session is not None and
                    getattr(req.session, "mtp", None) is not None):
                req.last_hidden = hidden[i:i + 1]
        self._last_logits = logits_all[:n_real] if padded else logits_all
        self._last_logits_reqs = list(self.active)
        return len(self.active)

    @staticmethod
    def _prefill_progress(r: ScheduledRequest) -> dict:
        states = getattr(r, "prefill_vision_states", None)
        vision_phase = bool(states is not None and
                            not getattr(r, "prefill_vision_done", True))
        vl_done = None
        vl_total = None
        if vision_phase:
            try:
                live = [st for st in states if st is not None]
                vl_done = sum(int(getattr(st, "layers_done", 0)) for st in live)
                vl_total = sum(int(getattr(st, "total_layers", 0)) for st in live)
            except Exception:
                pass
        out = {
            "prompt_tokens": len(r.prompt_ids),
            "position": int(getattr(r, "prefill_pos", 0)),
            "approx": bool(getattr(r, "prefill_approx", False)),
            "phase": "vision" if vision_phase else "prefill",
            "images": len(getattr(r, "images", ()) or ()),
            "elapsed_s": round(
                max(0.0, time.perf_counter() - r.prefill_start_time), 1)
            if getattr(r, "prefill_start_time", None) else None,
        }
        if vl_done is not None:
            out["vision_layers_done"] = vl_done
            out["vision_layers_total"] = vl_total
        return out

    def stats(self) -> dict:
        return {
            "active": self.active_count(),
            "queued": self.queued_count(),
            "prefilling": len([r for r in self.prefilling if not r.done]),
            "prefill_progress": [
                self._prefill_progress(r) for r in self.prefilling if not r.done
            ],
            "kv_used_mb": round(self._kv_used_bytes() / (1024 * 1024), 2),
            "kv_budget_mb": round(self.max_kv_bytes / (1024 * 1024), 1) if self.max_kv_bytes else 0.0,
            "max_queue": self.max_queue,
            "request_timeout_s": self.request_timeout_s,
            "prefill_step_tokens": self.prefill_step_tokens,
            "cold_prefill_step_tokens": self.cold_prefill_step_tokens,
            "vision_step_layers": self.vision_step_layers,
            "mtp_rounds_per_step": self.mtp_rounds_per_step,
            "mtp": {
                "enabled": bool(getattr(self.engine, "mtp", None) is not None),
                "solo_requests": self.mtp_solo_requests,
                "resume_requests": self.mtp_resume_requests,
                "solo_tokens": self.mtp_solo_tokens,
                "last_stats": getattr(self.engine, "last_mtp_stats", None),
            },
            "prefix_cache": self.prefix_cache.stats(),
            "kv_pool": (self.engine.model.kv_pool.stats()
                        if getattr(self.engine.model, "kv_pool", None) is not None
                        else None),
        }

    def run_until_done(self, max_steps: int = 1_000_000):
        steps = 0
        while self.has_work() and steps < max_steps:
            self.step()
            steps += 1
        return steps
