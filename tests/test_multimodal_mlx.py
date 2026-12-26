# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""End-to-end multimodal regressions: visual fidelity, layout, HTTP API."""
import base64
import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import mlx.core as mx  # noqa: F401
    from PIL import Image
    from chonkmlx.engine import Engine, GenerationOutput
    from chonkmlx.metrics import ServerMetrics
    from chonkmlx.sampling import SamplingParams
    from chonkmlx.server import make_handler
except Exception:
    Engine = None
    Image = None

WEIGHTS = os.environ.get(
    "CHONKMLX_WEIGHTS",
    str(Path.home() / ".chonkmlx" / "models" / "converted"))
FIXTURE = Path(__file__).parent / "fixtures" / "images" / "unicorn_bunny_dalia.png"


def _data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _quadrant_image():
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:112, :112] = (0, 0, 255)      # top-left blue
    arr[:112, 112:] = (255, 0, 0)      # top-right red
    arr[112:, :112] = (0, 220, 0)      # bottom-left green
    arr[112:, 112:] = (255, 220, 0)    # bottom-right yellow
    return Image.fromarray(arr, "RGB")


def _red_square_image():
    arr = np.full((224, 224, 3), 255, dtype=np.uint8)
    arr[72:152, 72:152] = (255, 0, 0)
    return Image.fromarray(arr, "RGB")


@unittest.skipIf(Engine is None or not Path(WEIGHTS).exists() or not FIXTURE.exists(),
                 "MLX, converted weights, or multimodal fixture not available")
class MultimodalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Engine(WEIGHTS, max_model_len=8192, verbose=False)
        cls.tok = cls.eng.tokenizer

    def _ask(self, image_url: str, prompt: str, max_tokens: int = 32) -> str:
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt},
        ]}]
        out = self.eng.generate(
            messages=msgs, reasoning_effort="low",
            params=SamplingParams(temperature=0.0, max_tokens=max_tokens))
        self.assertEqual(out.finish_reason, "stop")
        return (out.text or "").strip()

    def test_fixture_visual_text_dalia(self):
        answer = self._ask(
            str(FIXTURE),
            "What word is written on the bunny's purple dress? "
            "Answer with just the word.")
        self.assertIn("DALIA", answer.upper())

    def test_colored_quadrant_spatial_orientation(self):
        answer = self._ask(
            _data_url(_quadrant_image()),
            "What color is the top-left quadrant? Answer with one color word.")
        self.assertIn("BLUE", answer.upper())

    def test_red_square_color(self):
        answer = self._ask(
            _data_url(_red_square_image()),
            "What color is the square in the middle? Answer with one color word.")
        self.assertIn("RED", answer.upper())

    def test_multi_image_resolution_layout(self):
        img1 = Image.fromarray(np.zeros((60, 100, 3), dtype=np.uint8), "RGB")
        img2 = Image.fromarray(np.zeros((2000, 200, 3), dtype=np.uint8), "RGB")
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Compare these images:"},
            {"type": "image_url", "image_url": {"url": _data_url(img1)}},
            {"type": "text", "text": "and:"},
            {"type": "image_url", "image_url": {"url": _data_url(img2)}},
            {"type": "text", "text": "Briefly."},
        ]}]
        ids, imgs = self.tok.encode_chat(msgs)
        self.assertEqual(len(imgs), 2)
        image_id = self.eng.cfg.image_token_id
        break_id = self.tok.inner.get_special_token("[IMG_BREAK]")
        end_id = self.tok.inner.get_special_token("[IMG_END]")
        expected_special = []
        total_imgs = 0
        total_breaks = 0
        for img in imgs:
            self.assertEqual(img.ndim, 3)
            _, h, w = img.shape
            self.assertEqual(h % 28, 0)
            self.assertEqual(w % 28, 0)
            self.assertLessEqual(max(h, w), 1540)
            rows, cols = h // 28, w // 28
            total_imgs += rows * cols
            total_breaks += max(0, rows - 1)
            for r in range(rows):
                expected_special.extend([image_id] * cols)
                expected_special.append(end_id if r == rows - 1 else break_id)
        got_special = [t for t in ids if t in (image_id, break_id, end_id)]
        self.assertEqual(got_special, expected_special)
        self.assertEqual(ids.count(image_id), total_imgs)
        self.assertEqual(ids.count(break_id), total_breaks)
        self.assertEqual(ids.count(end_id), len(imgs))

    def test_data_url_and_file_path_match(self):
        with Image.open(FIXTURE) as im:
            url = _data_url(im.convert("RGB"))
        msgs_path = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": str(FIXTURE)}},
            {"type": "text", "text": "Hi"}]}]
        msgs_url = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Hi"}]}]
        ids_p, imgs_p = self.tok.encode_chat(msgs_path)
        ids_u, imgs_u = self.tok.encode_chat(msgs_url)
        self.assertEqual(ids_p, ids_u)
        self.assertEqual(len(imgs_p), len(imgs_u))
        self.assertTrue(np.array_equal(imgs_p[0], imgs_u[0]))

    def test_server_http_multimodal(self):
        tokenizer = self.tok
        captures = []

        class FakeReq:
            def __init__(self, result, streaming):
                import queue
                self.events = queue.Queue()
                if streaming:
                    self.events.put({"type": "token", "id": 1, "text": result.text,
                                     "t": 0.0})
                self.events.put({"type": "done", "result": result})

        class FakeClient:
            max_model_len = 8192
            metrics = ServerMetrics()

            def encode_chat(self, messages, tools=None, reasoning_effort=None,
                            response_format=None):
                return tokenizer.encode_chat(
                    messages, tools=tools, reasoning_effort=reasoning_effort,
                    response_format=response_format)

            def submit(self, ids, params, images=None, streaming=False):
                captures.append({"ids": list(ids), "params": params,
                                 "images": list(images or []),
                                 "streaming": streaming})
                res = GenerationOutput(
                    text="Blue", tokens=[1], prompt_tokens=len(ids),
                    completion_tokens=1, finish_reason="stop",
                    reasoning_content="thinking")
                return FakeReq(res, streaming)

            def cancel(self, req):
                pass

            def log_access(self, *args, **kwargs):
                pass

            def stats(self):
                return {"active": 0, "queued": 0, "prefilling": 0,
                        "kv_used_mb": 0.0, "kv_budget_mb": 1.0}

        handler = make_handler(FakeClient(), "test-model")
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            img_url = _data_url(_quadrant_image())
            payload = {
                "model": "test-model",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "What color?"}]}],
                "max_tokens": 4, "temperature": 0.0,
            }
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                body = json.loads(r.read().decode())
            self.assertEqual(r.status, 200)
            self.assertEqual(body["choices"][0]["message"]["content"], "Blue")
            self.assertEqual(len(captures), 1)
            cap = captures[-1]
            self.assertFalse(cap["streaming"])
            self.assertEqual(len(cap["images"]), 1)
            self.assertEqual(cap["images"][0].ndim, 3)
            self.assertEqual(cap["ids"].count(self.eng.cfg.image_token_id), 64)
            self.assertEqual(body["usage"]["prompt_tokens"], len(cap["ids"]))

            # Streaming multimodal request.
            spayload = dict(payload)
            spayload["stream"] = True
            spayload["stream_options"] = {"include_usage": True}
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(spayload).encode(),
                headers={"Content-Type": "application/json"})
            lines = []
            with urllib.request.urlopen(req, timeout=10) as r:
                while True:
                    raw = r.readline()
                    if not raw:
                        break
                    line = raw.decode().strip()
                    if line.startswith("data: "):
                        payload_line = line[6:]
                        if payload_line == "[DONE]":
                            break
                        lines.append(payload_line)
            self.assertTrue(lines)
            chunks = [json.loads(x) for x in lines]
            self.assertTrue(any(c.get("choices") and
                                c["choices"][0].get("delta", {}).get("content")
                                for c in chunks))
            self.assertTrue(captures[-1]["streaming"])
            self.assertEqual(len(captures[-1]["images"]), 1)

            # Invalid image data must produce a 400 invalid_request_error.
            bad = dict(payload)
            bad["messages"] = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,bm90YW5pbWFnZQ=="}},
                {"type": "text", "text": "What?"}]}]
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(bad).encode(),
                headers={"Content-Type": "application/json"})
            before = len(captures)
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(cm.exception.code, 400)
            err = json.loads(cm.exception.read().decode())
            self.assertEqual(err["error"]["type"], "invalid_request_error")
            self.assertEqual(len(captures), before)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
