# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""OpenAI-compatible HTTP server (stdlib only) with continuous batching."""
from __future__ import annotations

import json
import logging
import math
import os
import pickle
import queue
import signal
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import mlx.core as mx
import numpy as np

from .batching import ContinuousBatchScheduler
from .dashboard import DASHBOARD_HTML
from .debug import (TimingRing, capture_diagnostics, configure_logging,
                    default_debug_log_dir, resolve_debug_config,
                    start_debug_watcher)
from .engine import Engine
from .memory import (DEFAULT_MLX_CACHE_LIMIT_MB, format_budget_line,
                      mlx_memory_report, resolve_budgets)
from .metrics import ServerMetrics
from .sampling import SamplingParams
from .server_utils import (DEFAULT_MAX_BODY_MB, DEFAULT_MIN_P,
                           DEFAULT_MTP_ROUNDS_PER_STEP, access_log_fields,
                           clamp_max_tokens, pack_tp_payload,
                           unpack_tp_words)
from .streaming import (TOOL_PREFIX, partial_marker_suffix_len,
                        tool_calls_partial)

log = logging.getLogger("chonkmlx")


def _tool_call_parse(text: str):
    """Parse Mistral [TOOL_CALLS]name[ARGS]{json} ... into OpenAI tool_calls."""
    calls = []
    pos = 0
    while True:
        i = text.find(TOOL_PREFIX, pos)
        if i < 0:
            break
        j = text.find("[ARGS]", i)
        if j < 0:
            break
        name = text[i + len(TOOL_PREFIX):j].strip()
        k = text.find("{", j)
        if k < 0:
            break
        depth = 0
        in_str = False
        esc = False
        end = None
        for m in range(k, len(text)):
            ch = text[m]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = m + 1
                        break
        if end is None:
            break
        args = text[k:end]
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
        pos = end
    return calls


def _parse_think_stream(raw: str):
    """Return (content, reasoning, pending) from raw text so far."""
    marker = "[THINK]"
    if raw.startswith("[THINK]") or raw.startswith(marker[:min(len(marker), len(raw))]):
        if not raw.startswith(marker):
            return "", "", True
        end = raw.find("[/THINK]", len(marker))
        if end >= 0:
            think = raw[len(marker):end]
            rest = raw[end + len("[/THINK]"):]
            if rest.startswith("\n"):
                rest = rest[1:]
            return rest, think, False
        return "", raw[len(marker):], False
    return raw, None, False


class SchedulerClient:
    """Owns MLX Engine/scheduler on a dedicated worker thread for ThreadingHTTPServer."""

    def __init__(self, weights_dir, tokenizer_path, max_model_len, verbose, max_batch,
                 prefix_cache_mb=None, prefix_cache_min_tokens=64,
                 prefill_step_tokens=256, max_kv_mb=None, max_queue=256,
                 request_timeout_s=0.0, use_mtp=False, mtp_depth=3,
                 memory_headroom_mb=None, mlx_cache_limit_mb=None,
                 log_json=False, cold_prefill_step_tokens=None,
                 vision_step_layers=1,
                 mtp_rounds_per_step=DEFAULT_MTP_ROUNDS_PER_STEP,
                 preserve_reasoning=True, debug=False, debug_log_path=None,
                 debug_log_dir=None, debug_stall_s=0.0):
        self.weights_dir = weights_dir
        self.tokenizer_path = tokenizer_path
        self.max_model_len = max_model_len
        self.verbose = verbose
        self.max_batch = max_batch
        # None means auto; 0 means disabled; positive int is explicit MB.
        self.prefix_cache_mb = prefix_cache_mb
        self.prefix_cache_min_tokens = int(prefix_cache_min_tokens)
        self.prefill_step_tokens = int(prefill_step_tokens)
        self.cold_prefill_step_tokens = (
            None if cold_prefill_step_tokens is None
            else int(cold_prefill_step_tokens))
        self.vision_step_layers = max(1, int(vision_step_layers))
        self.mtp_rounds_per_step = max(1, int(mtp_rounds_per_step))
        self.max_kv_mb = max_kv_mb
        self.max_queue = int(max_queue)
        self.request_timeout_s = float(request_timeout_s)
        self.use_mtp = bool(use_mtp)
        self.mtp_depth = int(mtp_depth)
        self.memory_headroom_mb = memory_headroom_mb
        self.mlx_cache_limit_mb = (
            DEFAULT_MLX_CACHE_LIMIT_MB if mlx_cache_limit_mb is None
            else max(0, int(mlx_cache_limit_mb)))
        self.log_json = bool(log_json)
        self.preserve_reasoning = bool(preserve_reasoning)
        self.debug_enabled = bool(debug)
        self.debug_log_path = debug_log_path
        self.debug_log_dir = (str(debug_log_dir) if debug_log_dir
                              else str(default_debug_log_dir()))
        self.debug_stall_s = float(debug_stall_s or 0.0)
        self.timing = TimingRing()
        self.metrics = ServerMetrics()
        self.memory_report = {}
        self.resolved_budget = {}
        self._last_mem_refresh = 0.0
        self.ready = threading.Event()
        self.stop_event = threading.Event()
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.engine = None
        self.tokenizer = None
        self.scheduler = None
        self.error = None
        self._tp_cmds = queue.Queue()
        self._tp_rank = 0
        self._tp_size = 1
        self.thread = threading.Thread(target=self._worker, name="chonkmlx-scheduler", daemon=True)
        self.thread.start()

    def _worker(self):
        try:
            # Cap the MLX buffer cache BEFORE loading weights so warmup and
            # long-running servers cannot accumulate tens of GiB of recycled
            # Metal buffers above the active working set.
            try:
                set_limit = getattr(mx, "set_cache_limit", None)
                if set_limit is None:
                    set_limit = mx.metal.set_cache_limit
                clear_cache = getattr(mx, "clear_cache", None)
                if clear_cache is None:
                    clear_cache = mx.metal.clear_cache
                set_limit(int(self.mlx_cache_limit_mb) * 1024 * 1024)
                clear_cache()
            except Exception:
                pass
            eng = Engine(self.weights_dir, self.tokenizer_path,
                         max_model_len=self.max_model_len, verbose=self.verbose,
                         use_mtp=(True if self.use_mtp else None),
                         mtp_depth=self.mtp_depth,
                         preserve_reasoning=self.preserve_reasoning,
                         defer_kv_pool=True)
            # Resolve the effective context limit (e.g. model's 1M default when
            # serve() was called with max_model_len=None) before exposing the
            # client to HTTP handlers.
            self.max_model_len = int(eng.max_model_len)
            budget = resolve_budgets(
                eng, eng.max_model_len,
                requested_prefix_mb=self.prefix_cache_mb,
                requested_kv_mb=self.max_kv_mb,
                headroom_mb=self.memory_headroom_mb)
            self.resolved_budget = budget
            self.prefix_cache_mb = int(budget["prefix_cache_mb"])
            self.prefix_metadata_mb = int(budget.get("prefix_metadata_mb", 0) or 0)
            self.max_kv_mb = int(budget["max_kv_mb"])
            budget["mlx_cache_limit_mb"] = int(self.mlx_cache_limit_mb)
            self.memory_report = dict(budget)
            if eng.tp_size <= 1 or eng.tp_rank == 0:
                print(format_budget_line(budget), flush=True)
            eng.init_kv_pool(int(budget["max_kv_mb"]) + int(budget["prefix_cache_mb"]))
            if eng.tp_size <= 1 or eng.tp_rank == 0:
                print(f"[kv_pool] {eng.model.kv_pool.stats()}", flush=True)
            sch = ContinuousBatchScheduler(
                eng, max_batch=self.max_batch,
                prefix_cache_mb=self.prefix_cache_mb,
                prefix_metadata_mb=self.prefix_metadata_mb,
                prefix_cache_min_tokens=self.prefix_cache_min_tokens,
                prefill_step_tokens=self.prefill_step_tokens,
                max_kv_mb=self.max_kv_mb,
                max_queue=self.max_queue,
                request_timeout_s=self.request_timeout_s,
                cold_prefill_step_tokens=self.cold_prefill_step_tokens,
                vision_step_layers=self.vision_step_layers,
                mtp_rounds_per_step=self.mtp_rounds_per_step,
                timing=self.timing, debug=self.debug_enabled)
            self.engine = eng
            self.tokenizer = eng.tokenizer
            self.scheduler = sch
            self._tp_rank = eng.tp_rank
            self._tp_size = eng.tp_size
            self.timing.record(
                "server_ready", rank=int(eng.tp_rank),
                tp_size=int(eng.tp_size),
                max_model_len=int(eng.max_model_len))
            self._refresh_memory()
            self.ready.set()
            if eng.tp_size > 1:
                self._tp_control_loop(sch)
                return
            while not self.stop_event.is_set():
                if sch.has_work():
                    try:
                        sch.step()
                    except Exception as e:
                        traceback.print_exc()
                        self._fail_all(sch, e)
                else:
                    time.sleep(0.001)
                if time.monotonic() - self._last_mem_refresh > 2.0:
                    self._refresh_memory()
        except BaseException as e:
            self.error = e
            try:
                log.exception("scheduler worker failed: %s", e)
            except Exception:
                traceback.print_exc()
            self.ready.set()

    def _refresh_memory(self):
        try:
            mem = mlx_memory_report()
            rep = dict(self.memory_report or {})
            rep.update({
                "active_mb": mem["active_bytes"] // (1024 * 1024),
                "peak_mb": mem["peak_bytes"] // (1024 * 1024),
                "cache_mb": mem["cache_bytes"] // (1024 * 1024),
            })
            self.memory_report = rep
            self._last_mem_refresh = time.monotonic()
        except Exception:
            pass

    def log_access(self, method, path, status, duration_ms, usage=None,
                   error=None, timings=None):
        fields = access_log_fields(
            method, path, status, duration_ms, usage=usage, error=error,
            timings=timings, ts=time.time())
        if self.log_json:
            log.info(json.dumps(fields, separators=(",", ":")))
        else:
            parts = [f"{k}={v}" for k, v in fields.items() if k not in ("ts", "event")]
            log.info("http_request " + " ".join(parts))

    def _tp_exchange(self, payload: bytes, stop: bool):
        """Exchange a control payload from rank0 to rank1 via distributed group."""
        eng = self.engine
        rank = self._tp_rank
        if rank == 0:
            hvals = [len(payload), 1 if stop else 0]
        else:
            hvals = [0, 0]
        h = mx.array(hvals, dtype=mx.int32)
        gh = mx.distributed.all_gather(h, group=eng.tp_group)
        mx.eval(gh)
        hv = gh.tolist()
        plen = int(hv[0])
        stop_flag = bool(hv[1])
        data = payload if rank == 0 else None
        if plen > 0:
            nwords = (plen + 3) // 4
            if rank == 0:
                words, _ = pack_tp_payload(payload)
            else:
                words = np.zeros((nwords,), dtype=np.uint32)
            arr = mx.array(words)
            ga = mx.distributed.all_gather(arr, group=eng.tp_group)
            mx.eval(ga)
            if rank != 0:
                # Direct NumPy bytes: never ga.tolist() on image payloads.
                data = unpack_tp_words(ga, nwords, plen)
        return data, stop_flag

    def _apply_tp_wire(self, sch, wire, records):
        rec_i = 0
        for cmd in wire:
            if cmd[0] == "submit":
                _, pids, params, images, streaming = cmd
                rec = records[rec_i] if self._tp_rank == 0 else None
                rec_i += 1
                try:
                    req = sch.submit(pids, params, images=images, streaming=streaming)
                    if rec is not None:
                        rec["req"] = req
                except Exception as e:
                    if rec is not None:
                        rec["error"] = e
                finally:
                    if rec is not None:
                        rec["event"].set()
            elif cmd[0] == "cancel":
                rid = cmd[1]
                reason = cmd[2] if len(cmd) > 2 else "cancelled"
                for r in list(sch.pending) + list(sch.active) + list(sch.prefilling):
                    if r.rid == rid:
                        r.cancelled = True
                        r.cancel_reason = reason

    def _tp_control_loop(self, sch):
        rank = self._tp_rank
        while True:
            local = []
            if rank == 0:
                while True:
                    try:
                        local.append(self._tp_cmds.get_nowait())
                    except queue.Empty:
                        break
            wire = []
            records = []
            for item in local:
                if item[0] == "submit":
                    _, pids, params, images, streaming, rec = item
                    wire.append(("submit", pids, params, images, streaming))
                    records.append(rec)
                elif item[0] == "cancel":
                    wire.append(("cancel", item[1]))
            if rank == 0 and sch.request_timeout_s > 0.0:
                now = time.monotonic()
                for r in list(sch.pending) + list(sch.active) + list(sch.prefilling):
                    if (not r.done and not r.cancelled and
                            now - r.created_at >= sch.request_timeout_s):
                        wire.append(("cancel", r.rid, "timeout"))
            stop = bool(self.stop_event.is_set()) if rank == 0 else False
            payload = pickle.dumps(wire, protocol=pickle.HIGHEST_PROTOCOL) if wire else b""
            data, stop_flag = self._tp_exchange(payload, stop)
            if rank != 0:
                wire = pickle.loads(data) if data else []
                records = []
            if wire:
                self._apply_tp_wire(sch, wire, records)
            if stop_flag:
                break
            if sch.has_work():
                try:
                    sch.step()
                except Exception as e:
                    traceback.print_exc()
                    self._fail_all(sch, e)
                    # Surface the failure instead of silently spinning on a
                    # dead peer/stream; main thread exits nonzero.
                    self.error = e
                    self.stop_event.set()
                    break
            else:
                time.sleep(0.001)
            if time.monotonic() - self._last_mem_refresh > 2.0:
                self._refresh_memory()
        if rank == 0:
            for rec in records:
                if not rec["event"].is_set():
                    rec["error"] = RuntimeError("server stopping")
                    rec["event"].set()

    @staticmethod
    def _fail_all(sch, err):
        msg = str(err)
        for req in list(sch.pending) + list(sch.active) + list(sch.prefilling):
            if not req.done:
                req.done = True
                req.events.put({"type": "error", "message": msg})
        sch.pending.clear()
        sch.active = []
        sch.prefilling = []
        sch.batch_session = None

    def wait_ready(self):
        self.ready.wait()
        if self.error is not None:
            raise self.error

    def encode_chat(self, *args, **kwargs):
        with self.lock:
            return self.tokenizer.encode_chat(*args, **kwargs)

    def encode_text(self, *args, **kwargs):
        with self.lock:
            return self.tokenizer.encode_text(*args, **kwargs)

    def submit(self, prompt_ids, params, images=None, streaming=False):
        self.wait_ready()
        if self._tp_size > 1:
            if not prompt_ids:
                raise ValueError("empty prompt")
            if len(prompt_ids) > self.engine.max_model_len:
                raise ValueError(
                    f"prompt length {len(prompt_ids)} exceeds max_model_len "
                    f"{self.engine.max_model_len}")
            rec = {"event": threading.Event(), "req": None, "error": None}
            self._tp_cmds.put(("submit", prompt_ids, params, images, streaming, rec))
            while not rec["event"].wait(timeout=0.5):
                if not self.thread.is_alive():
                    raise RuntimeError("scheduler worker stopped")
            if rec["error"] is not None:
                raise rec["error"]
            return rec["req"]
        with self.lock:
            return self.scheduler.submit(prompt_ids, params, images=images,
                                         streaming=streaming)

    def cancel(self, req):
        if self._tp_size > 1:
            self._tp_cmds.put(("cancel", req.rid))
        else:
            req.cancelled = True

    def stats(self):
        sch = self.scheduler
        if sch is None:
            st = {"active": 0, "queued": 0}
        else:
            st = sch.stats()
        if self.memory_report:
            st["memory"] = dict(self.memory_report)
        st["tp_size"] = self._tp_size
        st["tp_rank"] = self._tp_rank
        st["uptime_s"] = round(max(0.0, time.time() - self.started_at), 1)
        st["pid"] = os.getpid()
        st["max_model_len"] = self.max_model_len
        st["debug"] = {
            "enabled": bool(self.debug_enabled),
            "log_path": self.debug_log_path,
            "log_dir": self.debug_log_dir,
            "stall_s": self.debug_stall_s,
            "timing": self.timing.summary(),
        }
        return st

    def debug_recent(self, limit: int = 200):
        return {
            "debug": bool(self.debug_enabled),
            "log_path": self.debug_log_path,
            "log_dir": self.debug_log_dir,
            "events": self.timing.recent(limit),
            "timing": self.timing.summary(),
        }

    def diagnostics_snapshot(self, limit: int = 500):
        health = {"status": "ok"}
        health.update(self.stats())
        return {
            "captured_at": time.time(),
            "health": health,
            "recent": self.timing.recent(limit),
        }

    def capture_debug_snapshot(self, tag: str = "manual", extra=None):
        if not self.debug_enabled:
            return None
        try:
            st = self.stats()
            info = capture_diagnostics(
                self.debug_log_dir, tag=tag, client_stats=st,
                recent=self.timing.recent(), pid=os.getpid(),
                sample=True, extra=extra)
            self.timing.record(
                "debug_snapshot", tag=tag, dir=info["dir"], slow=False)
            log.warning("debug snapshot tag=%s dir=%s", tag, info["dir"])
            return info
        except Exception:
            log.exception("debug snapshot failed")
            return None

    def stop(self):
        self.stop_event.set()


def make_handler(client: SchedulerClient, model_name: str,
                 max_body_bytes: int = DEFAULT_MAX_BODY_MB * 1024 * 1024,
                 default_reasoning_effort: str | None = None,
                 default_max_tokens: int | None = None,
                 default_min_p: float = DEFAULT_MIN_P,
                 sse_keepalive_s: float = 5.0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if getattr(self.server, "verbose", False):
                super().log_message(fmt, *args)

        def handle_one_request(self):
            # Idle keep-alive clients often reset their sockets normally; do
            # not let socketserver print a traceback for benign disconnects.
            try:
                super().handle_one_request()
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def _begin_req(self):
            self._req_start = time.perf_counter()
            self._req_method = getattr(self, "command", "")
            self._req_path = getattr(self, "path", "")
            self._logged = False

        def _finish_access(self, status, usage=None, error=None, timings=None):
            if getattr(self, "_logged", True):
                return
            self._logged = True
            dur_ms = (time.perf_counter() - getattr(self, "_req_start", time.perf_counter())) * 1000.0
            path = getattr(self, "_req_path", getattr(self, "path", ""))
            method = getattr(self, "_req_method", getattr(self, "command", ""))
            client.metrics.inc("chonkmlx_http_requests_total",
                               labels={"method": method, "path": path, "status": str(status)})
            if usage:
                pt = int(usage.get("prompt_tokens", 0) or 0)
                ct = int(usage.get("completion_tokens", 0) or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                if pt:
                    client.metrics.inc("chonkmlx_prompt_tokens_total", pt)
                if ct:
                    client.metrics.inc("chonkmlx_completion_tokens_total", ct)
                if cached:
                    client.metrics.inc("chonkmlx_cached_tokens_total", cached)
            client.log_access(method, path, status, dur_ms, usage=usage,
                              error=error, timings=timings)

        def _send_json(self, obj, status=200, usage=None, timings=None):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            if getattr(self, "close_connection", False):
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self._finish_access(status, usage=usage, timings=timings)

        def _send_text(self, text, status=200, content_type="text/plain; version=0.0.4"):
            data = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            if getattr(self, "close_connection", False):
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self._finish_access(status)

        def _send_sse(self, obj):
            data = f"data: {json.dumps(obj)}\n\n".encode()
            self.wfile.write(data)
            self.wfile.flush()

        def _sse_headers(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.flush()

        def _next_stream_event(self, req):
            """Get next request event, emitting SSE keepalive comments."""
            if sse_keepalive_s <= 0.0:
                return req.events.get()
            while True:
                try:
                    return req.events.get(timeout=sse_keepalive_s)
                except queue.Empty:
                    # Long prefills can leave clients without bytes for tens
                    # of seconds; comments are ignored by SSE clients.
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()

        def do_OPTIONS(self):
            self._begin_req()
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()
            self._finish_access(204)

        def do_GET(self):
            self._begin_req()
            req_path = urlparse(self.path).path
            if req_path in ("/health", "/v1/health", "/healthz", "/readyz"):
                body = {"status": "ok"}
                body.update(client.stats())
                self._send_json(body)
            elif req_path == "/metrics":
                self._send_text(client.metrics.render(client))
            elif req_path in ("/ui", "/ui/", "/dashboard", "/dashboard/", "/debug/ui"):
                self._send_text(DASHBOARD_HTML,
                                content_type="text/html; charset=utf-8")
            elif req_path in ("/debug/recent", "/debug/recent/"):
                qs = parse_qs(urlparse(self.path).query)
                try:
                    limit = int(qs.get("limit", ["200"])[0])
                except Exception:
                    limit = 200
                self._send_json(client.debug_recent(limit=max(1, min(limit, 2000))))
            elif req_path in ("/diagnostics.json", "/diagnostics"):
                qs = parse_qs(urlparse(self.path).query)
                try:
                    limit = int(qs.get("limit", ["500"])[0])
                except Exception:
                    limit = 500
                self._send_json(client.diagnostics_snapshot(
                    limit=max(1, min(limit, 2000))))
            elif req_path in ("/debug/snapshot", "/debug/snapshot/"):
                if not getattr(client, "debug_enabled", False):
                    self._send_json({"error": {"message": "debug mode is not enabled",
                                               "type": "invalid_request_error"}}, 404)
                    return
                info = client.capture_debug_snapshot(tag="manual")
                if info is None:
                    self._send_json({"error": {"message": "snapshot failed",
                                               "type": "server_error"}}, 500)
                else:
                    self._send_json({"ok": True, "snapshot": info})
            elif req_path in ("/v1/models", "/models"):
                self._send_json({"object": "list", "data": [{
                    "id": model_name, "object": "model", "created": int(time.time()),
                    "owned_by": "chonkmlx",
                }]})
            elif req_path == "/":
                self._send_json({"service": "chonkmlx", "model": model_name,
                                 "ui": "/ui"})
            else:
                self._send_json({"error": {"message": "not found",
                                           "type": "invalid_request_error"}}, 404)

        def do_POST(self):
            self._begin_req()
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except Exception:
                self._send_json({"error": {"message": "invalid Content-Length",
                                           "type": "invalid_request_error"}}, 400)
                return
            if length < 0:
                self._send_json({"error": {"message": "invalid Content-Length",
                                           "type": "invalid_request_error"}}, 400)
                return
            if length > max_body_bytes:
                self.close_connection = True
                self._send_json({"error": {
                    "message": f"request body too large ({length} bytes > {max_body_bytes})",
                    "type": "invalid_request_error"}}, 413)
                return
            try:
                body = json.loads(self.rfile.read(length)) if length else {}
            except Exception as e:
                self._send_json({"error": {"message": f"invalid JSON: {e}",
                                           "type": "invalid_request_error"}}, 400)
                return
            if not isinstance(body, dict):
                self._send_json({"error": {"message": "request body must be a JSON object",
                                           "type": "invalid_request_error"}}, 400)
                return
            try:
                if self.path in ("/v1/chat/completions", "/chat/completions"):
                    self._handle_chat(body)
                elif self.path in ("/v1/completions", "/completions"):
                    self._handle_completions(body)
                else:
                    self._send_json({"error": {"message": "not found",
                                               "type": "invalid_request_error"}}, 404)
            except Exception as e:
                traceback.print_exc()
                if not getattr(self, "_logged", False):
                    self._send_json({"error": {"message": str(e),
                                               "type": "server_error"}}, 500)
                else:
                    client.log_access(self._req_method, self._req_path, 500, 0,
                                      error=str(e))

        def _send_submit_error(self, e):
            msg = str(e)
            if isinstance(e, ValueError):
                code, typ = 400, "invalid_request_error"
            elif "queue is full" in msg.lower():
                code, typ = 429, "rate_limit_error"
            else:
                code, typ = 500, "server_error"
            self._send_json({"error": {"message": msg, "type": typ}}, code)

        def _params(self, body):
            stream = bool(body.get("stream", False))
            stop = body.get("stop")
            if isinstance(stop, str):
                stop = [stop]
            elif stop is not None:
                if not isinstance(stop, list):
                    raise ValueError("stop must be a string or list of strings")
                stop = [str(s) for s in stop]
            mt_raw = body.get("max_tokens")
            if mt_raw is None:
                mt_raw = body.get("max_completion_tokens")
            if mt_raw is None:
                mt_raw = default_max_tokens
            try:
                max_tokens = None if mt_raw is None else int(mt_raw)
                temperature = float(body.get("temperature", 1.0))
                top_p = float(body.get("top_p", 1.0))
                top_k = int(body.get("top_k", 0) or 0)
                mp_raw = body.get("min_p")
                min_p = float(default_min_p if mp_raw is None else mp_raw)
                rep_pen = float(body.get("repetition_penalty", 1.0))
                freq_pen = float(body.get("frequency_penalty", 0.0))
                pres_pen = float(body.get("presence_penalty", 0.0))
                top_logprobs = int(body.get("top_logprobs", 0) or 0)
                seed = body.get("seed")
                seed = int(seed) if seed is not None else None
            except (TypeError, ValueError) as e:
                raise ValueError(f"invalid sampling parameter: {e}") from e
            if max_tokens is not None and max_tokens < 0:
                raise ValueError("max_tokens must be >= 0")
            if not math.isfinite(temperature) or temperature < 0:
                raise ValueError("temperature must be a finite value >= 0")
            if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
                raise ValueError("top_p must be in (0, 1]")
            if top_k < 0:
                raise ValueError("top_k must be >= 0")
            if not math.isfinite(min_p) or min_p < 0.0 or min_p > 1.0:
                raise ValueError("min_p must be in [0, 1]")
            if not math.isfinite(rep_pen) or rep_pen <= 0.0:
                raise ValueError("repetition_penalty must be > 0")
            if not math.isfinite(freq_pen) or not math.isfinite(pres_pen):
                raise ValueError("penalties must be finite")
            if top_logprobs < 0:
                raise ValueError("top_logprobs must be >= 0")
            return SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=rep_pen,
                frequency_penalty=freq_pen,
                presence_penalty=pres_pen,
                seed=seed,
                stop=stop,
                logprobs=bool(body.get("logprobs", False)),
                top_logprobs=top_logprobs,
            ), stream

        @staticmethod
        def _usage_obj(prompt_tokens, completion_tokens, cached_tokens=0):
            u = {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens + completion_tokens),
            }
            if cached_tokens:
                u["prompt_tokens_details"] = {"cached_tokens": int(cached_tokens)}
            return u

        @staticmethod
        def _n_param(body):
            try:
                n = int(body.get("n", 1) or 1)
            except (TypeError, ValueError):
                raise ValueError("n must be an integer")
            if n < 1:
                raise ValueError("n must be >= 1")
            return n

        def _wait_result(self, req):
            while True:
                ev = req.events.get()
                if ev["type"] == "done":
                    return ev["result"]
                if ev["type"] == "error":
                    raise RuntimeError(ev.get("message", "generation failed"))
                # ignore token events for non-streaming requests

        def _handle_chat(self, body):
            try:
                sp, stream = self._params(body)
            except ValueError as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
                return
            messages = body.get("messages", [])
            tools = body.get("tools")
            rf = body.get("response_format")
            effort = body.get("reasoning_effort")
            if effort is None:
                effort = default_reasoning_effort
            try:
                ids, images = client.encode_chat(
                    messages, tools=tools, reasoning_effort=effort, response_format=rf)
            except Exception as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
                return
            clamp_max_tokens(sp, len(ids), client.max_model_len)
            if stream:
                try:
                    n = self._n_param(body)
                except ValueError as e:
                    self._send_json({"error": {"message": str(e),
                                               "type": "invalid_request_error"}}, 400)
                    return
                if n > 1:
                    self._send_json({"error": {"message": "streaming with n>1 is not supported",
                                               "type": "invalid_request_error"}}, 400)
                    return
                try:
                    req = client.submit(ids, sp, images=images, streaming=True)
                except Exception as e:
                    self._send_submit_error(e)
                    return
                self._chat_stream_req(req, body, sp)
                return
            try:
                n = self._n_param(body)
            except ValueError as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
                return
            reqs = []
            try:
                for i in range(n):
                    sp_i = SamplingParams(**{**sp.__dict__})
                    if n > 1 and sp_i.seed is not None:
                        sp_i.seed = sp_i.seed + i
                    reqs.append(client.submit(ids, sp_i, images=images, streaming=False))
            except Exception as e:
                for r in reqs:
                    client.cancel(r)
                self._send_submit_error(e)
                return
            try:
                outs = [self._wait_result(r) for r in reqs]
            except Exception as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "server_error"}}, 500)
                return
            self._send_chat_response(outs, body, sp)

        def _send_chat_response(self, outs, body, sp):
            if not isinstance(outs, list):
                outs = [outs]
            choices = []
            for ci, out in enumerate(outs):
                content = out.text
                tool_calls = _tool_call_parse(content) if body.get("tools") else []
                if tool_calls:
                    i = content.find(TOOL_PREFIX)
                    content = content[:i].rstrip() if i >= 0 else ""
                msg = {"role": "assistant", "content": content}
                if out.reasoning_content is not None:
                    msg["reasoning_content"] = out.reasoning_content
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                finish = "tool_calls" if tool_calls else out.finish_reason
                choice = {"index": ci, "message": msg,
                          "logprobs": None, "finish_reason": finish}
                if out.logprobs:
                    choice["logprobs"] = {"content": out.logprobs}
                choices.append(choice)
            out0 = outs[0]
            total_comp = sum(o.completion_tokens for o in outs)
            usage = self._usage_obj(out0.prompt_tokens, total_comp,
                                    getattr(out0, "cached_tokens", 0))
            resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", model_name),
                "choices": choices,
                "usage": usage,
            }
            self._send_json(resp, usage=usage, timings={
                "prompt_time": getattr(out0, "prompt_time", 0.0),
                "decode_time": getattr(out0, "decode_time", 0.0),
            })

        def _chat_stream_req(self, req, body, sp):
            self._sse_headers()
            timings = None
            cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model = body.get("model", model_name)
            emitted_content = ""
            emitted_reasoning = ""
            tool_mode = bool(body.get("tools"))
            so = body.get("stream_options")
            include_usage = bool(so.get("include_usage", False)) if isinstance(so, dict) else False
            tool_states: list[dict] = []

            def send_chunk(delta=None, finish_reason=None, usage=None, empty_choices=False):
                obj = {"id": cid, "object": "chat.completion.chunk",
                       "created": created, "model": model}
                if empty_choices:
                    obj["choices"] = []
                else:
                    obj["choices"] = [{"index": 0, "delta": delta or {},
                                       "finish_reason": finish_reason}]
                if usage is not None:
                    obj["usage"] = usage
                self._send_sse(obj)

            def emit_tool_deltas(calls):
                for idx, call in enumerate(calls):
                    name = call.get("name", "")
                    args = call.get("args", "")
                    if idx >= len(tool_states):
                        tc_id = f"call_{uuid.uuid4().hex[:24]}"
                        tool_states.append({"id": tc_id, "name": name, "args_sent": args})
                        send_chunk({"tool_calls": [{
                            "index": idx, "id": tc_id, "type": "function",
                            "function": {"name": name, "arguments": args},
                        }]})
                    else:
                        st = tool_states[idx]
                        sent = st["args_sent"]
                        if args.startswith(sent) and len(args) > len(sent):
                            delta = args[len(sent):]
                            st["args_sent"] = args
                            send_chunk({"tool_calls": [{
                                "index": idx,
                                "function": {"arguments": delta},
                            }]})

            send_chunk({"role": "assistant", "content": ""})
            usage_obj = None
            try:
                raw = ""
                while True:
                    ev = self._next_stream_event(req)
                    if ev["type"] == "token":
                        raw += ev["text"]
                        content, reasoning, pending = _parse_think_stream(raw)
                        if pending:
                            continue
                        d_reason = ""
                        d_content = ""
                        if reasoning is not None:
                            if len(reasoning) > len(emitted_reasoning):
                                d_reason = reasoning[len(emitted_reasoning):]
                                emitted_reasoning = reasoning
                        if tool_mode:
                            ti = content.find(TOOL_PREFIX)
                            if ti >= 0:
                                visible = content[:ti]
                                tool_text = content[ti:]
                                emit_tool_deltas(tool_calls_partial(tool_text))
                            else:
                                hold = partial_marker_suffix_len(content, TOOL_PREFIX)
                                visible = content[:-hold] if hold else content
                        else:
                            visible = content
                        if len(visible) > len(emitted_content):
                            d_content = visible[len(emitted_content):]
                            emitted_content = visible
                        delta = {}
                        if d_reason:
                            delta["reasoning_content"] = d_reason
                        if d_content:
                            delta["content"] = d_content
                        if delta:
                            send_chunk(delta)
                    elif ev["type"] == "done":
                        res = ev["result"]
                        finish = res.finish_reason
                        final_text = res.text or ""
                        if tool_mode:
                            ti = final_text.find(TOOL_PREFIX)
                            visible_final = final_text[:ti].rstrip() if ti >= 0 else final_text
                        else:
                            visible_final = final_text
                        d_content = ""
                        if len(visible_final) > len(emitted_content):
                            d_content = visible_final[len(emitted_content):]
                            emitted_content = visible_final
                        d_reason = ""
                        if res.reasoning_content and len(res.reasoning_content) > len(emitted_reasoning):
                            d_reason = res.reasoning_content[len(emitted_reasoning):]
                            emitted_reasoning = res.reasoning_content
                        delta = {}
                        if d_reason:
                            delta["reasoning_content"] = d_reason
                        if d_content:
                            delta["content"] = d_content
                        if delta:
                            send_chunk(delta)
                        if tool_mode:
                            tcs = _tool_call_parse(final_text)
                            if tcs:
                                finish = "tool_calls"
                                emit_tool_deltas([{
                                    "name": tc["function"]["name"],
                                    "args": tc["function"]["arguments"],
                                } for tc in tcs])
                        usage_obj = self._usage_obj(
                            res.prompt_tokens, res.completion_tokens,
                            getattr(res, "cached_tokens", 0))
                        if include_usage:
                            send_chunk(finish_reason=finish)
                            send_chunk(empty_choices=True, usage=usage_obj)
                        else:
                            send_chunk(finish_reason=finish, usage=usage_obj)
                        timings = {
                            "prompt_time": getattr(res, "prompt_time", 0.0),
                            "decode_time": getattr(res, "decode_time", 0.0),
                        }
                        break
                    elif ev["type"] == "error":
                        raise RuntimeError(ev.get("message", "generation failed"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self._finish_access(200, usage=usage_obj, timings=timings)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                client.cancel(req)
                self._finish_access(499, error="client_disconnect")
            except Exception as e:
                client.cancel(req)
                try:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                self._finish_access(500, error=str(e))

        def _handle_completions(self, body):
            try:
                sp, stream = self._params(body)
            except ValueError as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
                return
            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            try:
                ids = client.encode_text(prompt, bos=True, eos=False)
            except Exception as e:
                self._send_json({"error": {"message": str(e),
                                           "type": "invalid_request_error"}}, 400)
                return
            clamp_max_tokens(sp, len(ids), client.max_model_len)
            if stream:
                try:
                    req = client.submit(ids, sp, streaming=True)
                except Exception as e:
                    self._send_submit_error(e)
                    return
                self._completions_stream_req(req, body)
            else:
                try:
                    req = client.submit(ids, sp, streaming=False)
                except Exception as e:
                    self._send_submit_error(e)
                    return
                try:
                    out = self._wait_result(req)
                except Exception as e:
                    self._send_json({"error": {"message": str(e),
                                               "type": "server_error"}}, 500)
                    return
                usage = self._usage_obj(out.prompt_tokens, out.completion_tokens,
                                        getattr(out, "cached_tokens", 0))
                self._send_json({
                    "id": f"cmpl-{uuid.uuid4().hex[:24]}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": body.get("model", model_name),
                    "choices": [{"text": out.text, "index": 0,
                                 "logprobs": None, "finish_reason": out.finish_reason}],
                    "usage": usage,
                }, usage=usage, timings={
                    "prompt_time": getattr(out, "prompt_time", 0.0),
                    "decode_time": getattr(out, "decode_time", 0.0),
                })

        def _completions_stream_req(self, req, body):
            self._sse_headers()
            timings = None
            cid = f"cmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model = body.get("model", model_name)
            so = body.get("stream_options")
            include_usage = bool(so.get("include_usage", False)) if isinstance(so, dict) else False
            usage_obj = None
            try:
                while True:
                    ev = self._next_stream_event(req)
                    if ev["type"] == "token":
                        self._send_sse({
                            "id": cid, "object": "text_completion",
                            "created": created, "model": model,
                            "choices": [{"text": ev["text"], "index": 0,
                                         "logprobs": None, "finish_reason": None}]})
                    elif ev["type"] == "done":
                        res = ev["result"]
                        usage_obj = self._usage_obj(
                            res.prompt_tokens, res.completion_tokens,
                            getattr(res, "cached_tokens", 0))
                        if include_usage:
                            self._send_sse({
                                "id": cid, "object": "text_completion",
                                "created": created, "model": model,
                                "choices": [{"text": "", "index": 0, "logprobs": None,
                                             "finish_reason": res.finish_reason}]})
                            self._send_sse({
                                "id": cid, "object": "text_completion",
                                "created": created, "model": model,
                                "choices": [], "usage": usage_obj})
                        else:
                            self._send_sse({
                                "id": cid, "object": "text_completion",
                                "created": created, "model": model,
                                "choices": [{"text": "", "index": 0, "logprobs": None,
                                             "finish_reason": res.finish_reason}],
                                "usage": usage_obj})
                        timings = {
                            "prompt_time": getattr(res, "prompt_time", 0.0),
                            "decode_time": getattr(res, "decode_time", 0.0),
                        }
                        break
                    elif ev["type"] == "error":
                        raise RuntimeError(ev.get("message", "generation failed"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self._finish_access(200, usage=usage_obj, timings=timings)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                client.cancel(req)
                self._finish_access(499, error="client_disconnect")
            except Exception as e:
                client.cancel(req)
                try:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                self._finish_access(500, error=str(e))
    return Handler


class ChonkHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server that stays quiet on normal client resets/timeouts."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def serve(weights_dir, tokenizer_path=None, host="127.0.0.1", port=8000,
          max_model_len=None, verbose=False, max_batch=8,
          prefix_cache_mb=None, prefix_cache_min_tokens=64,
          prefill_step_tokens=256, max_kv_mb=None, max_queue=256,
          request_timeout_s=0.0, use_mtp=False, mtp_depth=3,
          max_body_mb=DEFAULT_MAX_BODY_MB, memory_headroom_mb=None,
          mlx_cache_limit_mb=None,
          log_level="INFO", log_json=False, cold_prefill_step_tokens=None,
          vision_step_layers=1,
          mtp_rounds_per_step=DEFAULT_MTP_ROUNDS_PER_STEP,
          default_reasoning_effort=None, default_max_tokens=None,
          default_min_p=DEFAULT_MIN_P, preserve_reasoning=True, sse_keepalive_s=5.0,
          debug=False, debug_log_dir=None, debug_stall_s=None):
    dbg_cfg = resolve_debug_config(
        debug=debug, log_dir=debug_log_dir, stall_s=debug_stall_s)
    rank_hint = os.environ.get("MLX_RANK")
    rank_hint = int(rank_hint) if (rank_hint or "").isdigit() else None
    debug_log_path = configure_logging(
        dbg_cfg["enabled"], dbg_cfg["log_dir"], level_name=log_level,
        rank=rank_hint)
    client = SchedulerClient(
        weights_dir, tokenizer_path, max_model_len, verbose, max_batch,
        prefix_cache_mb=prefix_cache_mb,
        prefix_cache_min_tokens=prefix_cache_min_tokens,
        prefill_step_tokens=prefill_step_tokens,
        max_kv_mb=max_kv_mb,
        max_queue=max_queue,
        request_timeout_s=request_timeout_s,
        use_mtp=use_mtp, mtp_depth=mtp_depth,
        memory_headroom_mb=memory_headroom_mb,
        mlx_cache_limit_mb=mlx_cache_limit_mb,
        log_json=log_json,
        cold_prefill_step_tokens=cold_prefill_step_tokens,
        vision_step_layers=vision_step_layers,
        mtp_rounds_per_step=mtp_rounds_per_step,
        preserve_reasoning=preserve_reasoning,
        debug=dbg_cfg["enabled"],
        debug_log_path=debug_log_path,
        debug_log_dir=dbg_cfg["log_dir"],
        debug_stall_s=dbg_cfg["stall_s"])
    client.wait_ready()
    if dbg_cfg["enabled"] and dbg_cfg["stall_s"] > 0:
        start_debug_watcher(client, dbg_cfg["stall_s"], client.stop_event)
    if client._tp_size > 1 and client._tp_rank != 0:
        if debug_log_path:
            print(f"🔧 debug logging enabled: {debug_log_path} "
                  f"(stall capture after {dbg_cfg['stall_s']:.0f}s)",
                  flush=True)
        try:
            while client.thread.is_alive():
                client.thread.join(timeout=1.0)
        except KeyboardInterrupt:
            pass
        finally:
            client.stop()
            client.thread.join(timeout=5.0)
        if client.error is not None:
            log.error("rank %s scheduler failed: %s",
                      client._tp_rank, client.error, exc_info=client.error)
            raise client.error
        return
    model_name = os.environ.get("CHONKMLX_MODEL_NAME", "NemoChonk-Nano-95B-A7B-Preview")
    if threading.current_thread() is threading.main_thread():
        def _stop_signal(signum, frame):
            raise KeyboardInterrupt()
        try:
            signal.signal(signal.SIGTERM, _stop_signal)
        except Exception:
            pass
    handler = make_handler(client, model_name,
                           max_body_bytes=int(max_body_mb) * 1024 * 1024,
                           default_reasoning_effort=default_reasoning_effort,
                           default_max_tokens=default_max_tokens,
                           default_min_p=default_min_p,
                           sse_keepalive_s=sse_keepalive_s)
    httpd = ChonkHTTPServer((host, port), handler)
    httpd.verbose = verbose
    print(f"[server] listening on http://{host}:{port} model={model_name} "
          f"max_batch={max_batch} prefix_cache_mb={client.prefix_cache_mb} "
          f"max_kv_mb={client.max_kv_mb} prefill_step_tokens={prefill_step_tokens} "
          f"max_queue={max_queue} request_timeout_s={request_timeout_s} "
          f"max_body_mb={max_body_mb} mtp={use_mtp} "
          f"default_reasoning_effort={default_reasoning_effort} "
          f"default_max_tokens={'context' if default_max_tokens is None else default_max_tokens} "
          f"default_min_p={default_min_p} preserve_reasoning={preserve_reasoning} "
          f"sse_keepalive_s={sse_keepalive_s}", flush=True)
    if debug_log_path:
        print(f"🔧 debug logging enabled: {debug_log_path} "
              f"(stall capture after {dbg_cfg['stall_s']:.0f}s; "
              f"/debug/recent, /debug/snapshot)", flush=True)
    print(f"📊 diagnostics UI: http://{host}:{port}/ui", flush=True)
    print(f"✅ ChonkMLX server ready to receive requests at http://{host}:{port} "
          f"(model={model_name})", flush=True)

    def _watch_worker():
        client.thread.join()
        if client.error is not None:
            try:
                log.error("scheduler worker failed: %s", client.error,
                          exc_info=client.error)
            except Exception:
                traceback.print_exc()
            try:
                httpd.shutdown()
            except Exception:
                pass

    threading.Thread(target=_watch_worker, name="chonkmlx-worker-watch",
                     daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        client.stop()
        client.thread.join(timeout=5)
        httpd.server_close()
    if client.error is not None:
        raise client.error
