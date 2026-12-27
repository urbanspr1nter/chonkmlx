# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for pure server helpers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.config import resolve_max_model_len
from chonkmlx.memory import DEFAULT_MLX_CACHE_LIMIT_MB
from chonkmlx.server_utils import (DEFAULT_MAX_BODY_MB, DEFAULT_MIN_P,
                                   DEFAULT_MTP_ROUNDS_PER_STEP,
                                   access_log_fields, clamp_max_tokens,
                                   pack_tp_payload, unpack_tp_words)


class _SP:
    def __init__(self, max_tokens):
        self.max_tokens = max_tokens


class ServerUtilsTest(unittest.TestCase):
    def test_clamp_max_tokens(self):
        sp = _SP(None)
        clamp_max_tokens(sp, 100, 150)
        self.assertEqual(sp.max_tokens, 50)
        sp = _SP(1000)
        clamp_max_tokens(sp, 150, 150)
        self.assertEqual(sp.max_tokens, 1)  # at least one token
        sp = _SP(20)
        clamp_max_tokens(sp, 10, 1000)
        self.assertEqual(sp.max_tokens, 20)
        sp = _SP(20)
        clamp_max_tokens(sp, 100, 100)
        self.assertEqual(sp.max_tokens, 1)

    def test_default_mtp_rounds_per_step(self):
        # TP control exchange runs per scheduler step; solo MTP must batch
        # enough rounds to amortize it (regression at 1 caused ~1.3 ms/round).
        self.assertGreaterEqual(DEFAULT_MTP_ROUNDS_PER_STEP, 8)
        root = os.path.join(os.path.dirname(__file__), "..")
        env_path = os.path.join(root, "scripts", "server.env.example")
        with open(env_path, encoding="utf-8") as fh:
            env_example = fh.read()
        self.assertIn(
            f"CHONKMLX_MTP_ROUNDS_PER_STEP={DEFAULT_MTP_ROUNDS_PER_STEP}",
            env_example)

    def test_default_context_and_min_p(self):
        self.assertEqual(DEFAULT_MIN_P, 0.005)
        self.assertEqual(resolve_max_model_len(None, 1048576), 1048576)
        self.assertEqual(resolve_max_model_len(131072, 1048576), 131072)
        root = os.path.join(os.path.dirname(__file__), "..")
        env_path = os.path.join(root, "scripts", "server.env.example")
        with open(env_path, encoding="utf-8") as fh:
            env_example = fh.read()
        self.assertIn("CHONKMLX_MAX_MODEL_LEN=1048576", env_example)
        self.assertIn("CHONKMLX_DEFAULT_MIN_P=0.005", env_example)
        try:
            from chonkmlx.sampling import SamplingParams
        except Exception:
            SamplingParams = None
        if SamplingParams is not None:
            self.assertEqual(SamplingParams().min_p, 0.005)

    def test_default_max_body_mb(self):
        self.assertEqual(DEFAULT_MAX_BODY_MB, 1024)
        root = os.path.join(os.path.dirname(__file__), "..")
        env_path = os.path.join(root, "scripts", "server.env.example")
        with open(env_path, encoding="utf-8") as fh:
            env_example = fh.read()
        self.assertIn(f"CHONKMLX_MAX_BODY_MB={DEFAULT_MAX_BODY_MB}", env_example)

    def test_tp_payload_pack_unpack_roundtrip(self):
        for payload in (b"", b"a", b"ab", b"abc", b"abcd", b"abcde",
                        bytes(range(256))):
            words, plen = pack_tp_payload(payload)
            self.assertEqual(plen, len(payload))
            self.assertEqual(len(words), (len(payload) + 3) // 4)
            # all_gather puts rank0's words first; rank1's follow.
            gathered = np.concatenate([words, np.zeros_like(words)])
            self.assertEqual(
                unpack_tp_words(gathered, len(words), plen), payload)

    def test_tp_unpack_never_calls_tolist(self):
        payload = b"image-bytes-0123456789"
        words, plen = pack_tp_payload(payload)
        phrase = words.copy()

        class NoToList:
            def __array__(self, dtype=None, copy=None):
                return np.asarray(phrase, dtype=dtype)

            def tolist(self):
                raise AssertionError("unpack_tp_words called tolist()")

        combined = np.concatenate([phrase, np.zeros_like(phrase)])
        no_tolist = NoToList()
        no_tolist.__array__ = lambda dtype=None, copy=None: (
            np.asarray(combined, dtype=dtype))
        self.assertEqual(unpack_tp_words(no_tolist, len(phrase), plen), payload)

    def test_default_mlx_cache_limit(self):
        self.assertEqual(DEFAULT_MLX_CACHE_LIMIT_MB, 2048)
        root = os.path.join(os.path.dirname(__file__), "..")
        env_path = os.path.join(root, "scripts", "server.env.example")
        with open(env_path, encoding="utf-8") as fh:
            env_example = fh.read()
        self.assertIn(
            f"CHONKMLX_MLX_CACHE_LIMIT_MB={DEFAULT_MLX_CACHE_LIMIT_MB}",
            env_example)

    def test_access_log_timing_fields(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 50,
                 "prompt_tokens_details": {"cached_tokens": 80}}
        f = access_log_fields(
            "POST", "/v1/chat/completions", 200, 1234.5,
            usage=usage,
            timings={"prompt_time": 0.25, "decode_time": 0.5},
            ts=10.0)
        self.assertEqual(f["prefill_ms"], 250.0)
        self.assertEqual(f["decode_ms"], 500.0)
        self.assertEqual(f["decode_tok_s"], 100.0)
        self.assertEqual(f["cached_tokens"], 80)
        self.assertEqual(f["prompt_tokens"], 100)
        self.assertEqual(f["completion_tokens"], 50)

    def test_access_log_error_and_missing_timing(self):
        f = access_log_fields("GET", "/health", 500, 12.0, error="boom",
                              ts=1.0)
        self.assertEqual(f["error"], "boom")
        self.assertNotIn("prefill_ms", f)
        self.assertNotIn("decode_tok_s", f)


if __name__ == "__main__":
    unittest.main()
