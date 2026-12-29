# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""SSE keepalive regression test using a fake scheduler client (no weights)."""
import json
import os
import queue
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import mlx.core as mx  # noqa: F401
    from chonkmlx.engine import GenerationOutput
    from chonkmlx.metrics import ServerMetrics
    from chonkmlx.server import make_handler
except Exception:
    make_handler = None


@unittest.skipIf(make_handler is None, "MLX not available")
class SSEKeepaliveTest(unittest.TestCase):
    def test_scheduler_client_resolves_default_max_model_len(self):
        import chonkmlx.server as srv
        from chonkmlx.config import resolve_max_model_len

        class FakePool:
            def stats(self):
                return {"pages_total": 1}

        class FakeEngine:
            def __init__(self, weights_dir, tokenizer_path=None,
                         max_model_len=None, **kwargs):
                self.max_model_len = resolve_max_model_len(max_model_len, 1048576)
                self.tp_size = 1
                self.tp_rank = 0
                self.tokenizer = object()
                self.model = types.SimpleNamespace(kv_pool=FakePool())
                self.mtp = None

            def init_kv_pool(self, budget_mb=None):
                pass

        class FakeScheduler:
            def __init__(self, *args, **kwargs):
                pass

            def has_work(self):
                return False

        saved = (srv.Engine, srv.ContinuousBatchScheduler,
                 srv.resolve_budgets, srv.format_budget_line,
                 srv.mlx_memory_report)
        try:
            srv.Engine = FakeEngine
            srv.ContinuousBatchScheduler = FakeScheduler
            srv.resolve_budgets = lambda *a, **k: {
                "prefix_cache_mb": 1, "max_kv_mb": 1}
            srv.format_budget_line = lambda budget: ""
            srv.mlx_memory_report = lambda: {
                "active_bytes": 0, "peak_bytes": 0, "cache_bytes": 0}
            client = srv.SchedulerClient(
                "dummy", None, None, False, 1,
                prefix_cache_mb=0, max_kv_mb=0)
            client.wait_ready()
            self.assertEqual(client.max_model_len, 1048576)
        finally:
            if 'client' in locals():
                client.stop()
                client.thread.join(timeout=2)
            (srv.Engine, srv.ContinuousBatchScheduler,
             srv.resolve_budgets, srv.format_budget_line,
             srv.mlx_memory_report) = saved

    def test_scheduler_client_applies_mlx_cache_limit_before_engine(self):
        import chonkmlx.server as srv
        from chonkmlx.config import resolve_max_model_len
        from chonkmlx.memory import DEFAULT_MLX_CACHE_LIMIT_MB

        order = []

        class FakeMx:
            def set_cache_limit(self, n):
                order.append(("set_cache_limit", int(n)))

            def clear_cache(self):
                order.append(("clear_cache", None))

        class FakePool:
            def stats(self):
                return {"pages_total": 1}

        class FakeEngine:
            def __init__(self, weights_dir, tokenizer_path=None,
                         max_model_len=None, **kwargs):
                order.append(("engine", None))
                self.max_model_len = resolve_max_model_len(max_model_len, 1048576)
                self.tp_size = 1
                self.tp_rank = 0
                self.tokenizer = object()
                self.model = types.SimpleNamespace(kv_pool=FakePool())
                self.mtp = None

            def init_kv_pool(self, budget_mb=None):
                pass

        class FakeScheduler:
            def __init__(self, *args, **kwargs):
                pass

            def has_work(self):
                return False

        saved = (srv.mx, srv.Engine, srv.ContinuousBatchScheduler,
                 srv.resolve_budgets, srv.format_budget_line,
                 srv.mlx_memory_report)
        try:
            srv.mx = FakeMx()
            srv.Engine = FakeEngine
            srv.ContinuousBatchScheduler = FakeScheduler
            srv.resolve_budgets = lambda *a, **k: {
                "prefix_cache_mb": 1, "max_kv_mb": 1}
            srv.format_budget_line = lambda budget: ""
            srv.mlx_memory_report = lambda: {
                "active_bytes": 0, "peak_bytes": 0, "cache_bytes": 0}
            client = srv.SchedulerClient(
                "dummy", None, None, False, 1,
                prefix_cache_mb=0, max_kv_mb=0)
            client.wait_ready()
            expected = DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024
            self.assertEqual(order[:3], [
                ("set_cache_limit", expected),
                ("clear_cache", None),
                ("engine", None)])
            self.assertEqual(
                client.memory_report.get("mlx_cache_limit_mb"),
                DEFAULT_MLX_CACHE_LIMIT_MB)
        finally:
            if 'client' in locals():
                client.stop()
                client.thread.join(timeout=2)
            (srv.mx, srv.Engine, srv.ContinuousBatchScheduler,
             srv.resolve_budgets, srv.format_budget_line,
             srv.mlx_memory_report) = saved

    def test_scheduler_worker_failure_is_logged(self):
        import chonkmlx.server as srv

        class BoomEngine:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("engine boom")

        saved = (srv.Engine, srv.apply_mlx_cache_limit)
        try:
            srv.Engine = BoomEngine
            srv.apply_mlx_cache_limit = lambda *a, **k: True
            with self.assertLogs("chonkmlx", level="ERROR") as cm:
                client = srv.SchedulerClient(
                    "dummy", None, None, False, 1,
                    prefix_cache_mb=0, max_kv_mb=0)
                with self.assertRaises(RuntimeError):
                    client.wait_ready()
                client.stop()
                client.thread.join(timeout=2)
            self.assertTrue(any("engine boom" in line for line in cm.output))
            self.assertIsInstance(client.error, RuntimeError)
        finally:
            srv.Engine, srv.apply_mlx_cache_limit = saved

    def test_benign_disconnect_errors_are_quiet(self):
        from chonkmlx.server import ChonkHTTPServer
        srv = ChonkHTTPServer.__new__(ChonkHTTPServer)
        for exc in (ConnectionResetError(), BrokenPipeError(),
                    ConnectionAbortedError(), TimeoutError()):
            try:
                raise exc
            except BaseException:
                srv.handle_error(None, ("127.0.0.1", 0))

    def test_streaming_emits_keepalive_while_prefilling(self):
        class FakeReq:
            def __init__(self, stream_text):
                self.events = queue.Queue()

                def later():
                    time.sleep(0.25)
                    self.events.put({"type": "token", "id": 1, "text": stream_text,
                                     "t": 0.0})
                    self.events.put({"type": "done", "result": GenerationOutput(
                        text=stream_text, tokens=[1], prompt_tokens=3,
                        completion_tokens=1, finish_reason="stop",
                        reasoning_content=None)})
                threading.Thread(target=later, daemon=True).start()

        class FakeClient:
            max_model_len = 8192
            metrics = ServerMetrics()

            def encode_chat(self, messages, tools=None, reasoning_effort=None,
                            response_format=None):
                return [1, 2, 3], []

            def encode_text(self, text, bos=True, eos=False):
                return [1, 2, 3]

            def submit(self, ids, params, images=None, streaming=False):
                return FakeReq("OK")

            def cancel(self, req):
                pass

            def log_access(self, *args, **kwargs):
                pass

            def stats(self):
                return {"active": 0, "queued": 0, "prefilling": 0}

        handler = make_handler(FakeClient(), "test-model", sse_keepalive_s=0.05)
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            cases = [
                ("/v1/chat/completions", {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 2, "temperature": 0.0, "stream": True,
                }),
                ("/v1/completions", {
                    "model": "test-model", "prompt": "Hi",
                    "max_tokens": 2, "temperature": 0.0, "stream": True,
                }),
            ]
            for path, payload in cases:
                req = urllib.request.Request(
                    base + path, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"})
                lines = []
                with urllib.request.urlopen(req, timeout=10) as r:
                    while True:
                        raw = r.readline()
                        if not raw:
                            break
                        line = raw.decode().strip()
                        lines.append(line)
                        if line == "data: [DONE]":
                            break
                self.assertTrue(any(line.startswith(": keepalive") for line in lines),
                                f"{path}: no keepalive lines in {lines!r}")
                data_lines = [line[6:] for line in lines if line.startswith("data: ")]
                self.assertEqual(data_lines[-1], "[DONE]")
                self.assertTrue(any("OK" in d for d in data_lines[:-1]),
                                f"{path}: token missing in {lines!r}")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)

    def test_debug_endpoints_and_startup_metadata(self):
        from chonkmlx.debug import TimingRing
        from chonkmlx.metrics import ServerMetrics

        class FakeClient:
            max_model_len = 8192
            debug_enabled = True
            debug_log_path = "/tmp/chonkmlx-debug-test.log"
            debug_log_dir = "/tmp"

            def __init__(self):
                self.metrics = ServerMetrics()
                self.timing = TimingRing()
                self.timing.record("phase", phase="vision",
                                   duration_ms=123.0, layers=1)
                self.captured = None

            def stats(self):
                return {"active": 0, "queued": 0, "prefilling": 0,
                        "status": "ok", "tp_size": 2, "tp_rank": 0,
                        "pid": 1234, "uptime_s": 5.0,
                        "prefill_progress": [],
                        "debug": {"enabled": self.debug_enabled,
                                  "log_path": self.debug_log_path,
                                  "timing": self.timing.summary()}}

            def debug_recent(self, limit=200):
                return {"debug": self.debug_enabled,
                        "events": self.timing.recent(limit),
                        "timing": self.timing.summary()}

            def diagnostics_snapshot(self, limit=500):
                return {"captured_at": 1.0, "health": self.stats(),
                        "recent": self.timing.recent(limit)}

            def capture_debug_snapshot(self, tag="manual", extra=None):
                self.captured = tag
                return {"dir": "/tmp/snap", "files": ["meta.json"]}

            def log_access(self, *args, **kwargs):
                pass

        client = FakeClient()
        handler = make_handler(client, "test-model", sse_keepalive_s=0.05)
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                health = json.loads(r.read())
            self.assertTrue(health["debug"]["enabled"])
            self.assertEqual(health["debug"]["log_path"],
                             "/tmp/chonkmlx-debug-test.log")
            self.assertIn("vision", health["debug"]["timing"]["phases"])
            with urllib.request.urlopen(
                    base + "/debug/recent?limit=5", timeout=5) as r:
                recent = json.loads(r.read())
            self.assertTrue(recent["debug"])
            self.assertTrue(recent["events"])
            with urllib.request.urlopen(base + "/debug/snapshot", timeout=5) as r:
                snap = json.loads(r.read())
            self.assertTrue(snap["ok"])
            self.assertEqual(client.captured, "manual")
            with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
                metrics = r.read().decode()
            self.assertIn("chonkmlx_debug_enabled 1", metrics)
            self.assertIn('chonkmlx_phase_ms_last{phase="vision"} 123.0',
                          metrics)
            with urllib.request.urlopen(base + "/ui", timeout=5) as r:
                ui = r.read().decode()
            self.assertIn("ChonkMLX diagnostics", ui)
            self.assertIn('id="evbody"', ui)
            with urllib.request.urlopen(base + "/diagnostics.json", timeout=5) as r:
                diag = json.loads(r.read())
            self.assertEqual(diag["health"]["status"], "ok")
            self.assertTrue(diag["recent"])
            # Recent ring is always available; snapshot capture is debug-only.
            client.debug_enabled = False
            with urllib.request.urlopen(
                    base + "/debug/recent?limit=3", timeout=5) as r:
                recent_off = json.loads(r.read())
            self.assertFalse(recent_off["debug"])
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(base + "/debug/snapshot", timeout=5)
            self.assertEqual(cm.exception.code, 404)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
