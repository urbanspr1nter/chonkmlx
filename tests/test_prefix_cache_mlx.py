# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Scheduler-level prefix-cache test (requires MLX + converted weights)."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import mlx.core as mx  # noqa: F401
    from chonkmlx.engine import Engine
    from chonkmlx.batching import ContinuousBatchScheduler
    from chonkmlx.sampling import SamplingParams
    from chonkmlx.tokenizer import Tokenizer
except Exception:
    Engine = None

WEIGHTS = os.environ.get(
    "CHONKMLX_WEIGHTS",
    str(Path.home() / ".chonkmlx" / "models" / "converted"))


@unittest.skipIf(Engine is None or not Path(WEIGHTS).exists(),
                 "MLX or converted NemoChonk weights not available")
class PrefixCacheSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Engine(WEIGHTS, max_model_len=8192, verbose=False)
        cls.tok = cls.eng.tokenizer
        txt = cls.tok.encode_text(
            "The quick brown fox jumps over the lazy dog. ", bos=False, eos=False)
        cls.A = (txt * ((2300 // len(txt)) + 1))[:2300]
        cls.suffix = cls.tok.encode_text(
            " New tool result: repository files inspected successfully.",
            bos=False, eos=False)
        cls.B = cls.A + cls.suffix

    def _run(self, sch, ids, mt=8):
        req = sch.submit(ids, SamplingParams(temperature=0.0, max_tokens=mt),
                         streaming=False)
        sch.run_until_done()
        return req.result

    def test_prefix_reuse_and_parity(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=1024)
        a = self._run(sch, self.A)
        b = self._run(sch, self.B)
        a2 = self._run(sch, self.A)
        sch0 = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=0)
        b0 = self._run(sch0, self.B)
        self.assertEqual(b.tokens, b0.tokens)
        self.assertEqual(a2.tokens, a.tokens)
        self.assertEqual(b.cached_tokens, len(self.A))
        self.assertLess(b.prompt_time, a.prompt_time * 0.5)
        st = sch.prefix_cache.stats()
        self.assertEqual(st["hits"], 2)
        self.assertEqual(st["reused_tokens"], 2 * len(self.A))
        self.assertGreater(st["used_mb"], 0)

    def test_disabled_cache(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=0)
        r = self._run(sch, self.A, mt=2)
        self.assertEqual(r.cached_tokens, 0)
        self.assertFalse(sch.prefix_cache.stats()["enabled"])

    def test_shared_pages_billed_once(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=1024)
        self._run(sch, self.A, mt=2)
        self._run(sch, self.B, mt=2)
        st = sch.prefix_cache.stats()
        pool = st["pool"]
        # Shared full pages are billed once and metadata is separately tracked.
        self.assertLessEqual(st["page_used_mb"], pool["used_mb"] + 0.1)
        self.assertEqual(st["page_budget_mb"], pool["budget_mb"])
        self.assertGreater(st["metadata_used_mb"], 0.0)
        self.assertAlmostEqual(
            st["used_mb"],
            st["page_used_mb"] + st["metadata_used_mb"], delta=0.1)
        self.assertAlmostEqual(
            st["budget_mb"],
            st["page_budget_mb"] + st["metadata_budget_mb"], delta=0.2)
        self.assertGreaterEqual(st["entries"], 2)

    def test_prefix_hit_suffix_prefill_is_not_approximated(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=1024)
        self._run(sch, self.A, mt=2)
        old = self.eng.approx_threshold
        self.eng.approx_threshold = 2048
        try:
            # Full prompt would trigger approximate prefill...
            self.assertTrue(self.eng._use_approx_prefill(len(self.B)))
            req = sch.submit(self.B, SamplingParams(temperature=0.0, max_tokens=2))
            sch.step()
            # ...but the cache-hit suffix is short, so it must stay exact.
            self.assertFalse(req.prefill_approx)
            while not req.done:
                sch.step()
            self.assertEqual(req.result.cached_tokens, len(self.A))
        finally:
            self.eng.approx_threshold = old

    def test_multi_query_verify_matches_dense_indexer(self):
        import numpy as np
        from chonkmlx.model import Session
        from chonkmlx.paged_kv import write_pool_range
        model = self.eng.model
        cfg = model.cfg
        li = model.dsa_layer_indices[0]
        layer = model.layers[li]
        L = 2 * cfg.index_topk  # threshold where multi-query path activates
        T = 4
        sess = Session(model, L + T + 8)
        cache = sess.dsa[li]
        table = cache["paged"]
        table.prepare_write(0, L + T)
        rows_n = L + T
        k = mx.random.normal((rows_n, 256), dtype=mx.bfloat16,
                             key=mx.random.key(71))
        v = mx.random.normal((rows_n, 256), dtype=mx.bfloat16,
                             key=mx.random.key(72))
        ki = mx.random.normal((rows_n, 128), dtype=mx.bfloat16,
                              key=mx.random.key(73))
        tok = write_pool_range(cache["paged"].pool, cache["slot"], table,
                               0, k, v, ki)
        mx.eval(tok)
        x = mx.random.normal((T, cfg.hidden_size), dtype=mx.bfloat16,
                             key=mx.random.key(74))
        old = os.environ.get("CHONKMLX_DSA_MULTI")
        os.environ["CHONKMLX_DSA_MULTI"] = "0"
        sess.pos = L
        y_old = model._dsa_forward(layer, x, cache, L)
        os.environ["CHONKMLX_DSA_MULTI"] = "1"
        sess.pos = L
        y_new = model._dsa_forward(layer, x, cache, L)
        mx.eval(y_old, y_new)
        if old is None:
            os.environ.pop("CHONKMLX_DSA_MULTI", None)
        else:
            os.environ["CHONKMLX_DSA_MULTI"] = old
        diff = np.abs(np.array(y_new.astype(mx.float32))
                      - np.array(y_old.astype(mx.float32)))
        self.assertLess(float(diff.max()), 0.05)

    def test_reasoning_history_default_preserved(self):
        tekken = Path(WEIGHTS) / "tekken.json"
        if not tekken.exists():
            self.skipTest("tekken.json not available")
        default = Tokenizer(tekken)
        strip = Tokenizer(tekken, preserve_reasoning=False)
        self.assertTrue(default.preserve_reasoning)
        self.assertTrue(self.eng.preserve_reasoning)
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Answer.",
             "reasoning_content": "reasoning trace " * 40},
            {"role": "user", "content": "Next?"},
        ]
        a, _ = default.encode_chat(msgs)
        b, _ = strip.encode_chat(msgs)
        self.assertGreater(len(a), len(b))
        # Explicit per-call strip overrides the preserve default.
        c, _ = default.encode_chat(msgs, preserve_reasoning=False)
        self.assertEqual(b, c)
        # The API "reasoning" alias is preserved too.
        msgs2 = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Answer.",
             "reasoning": "trace alias " * 40},
            {"role": "user", "content": "Next?"},
        ]
        d, _ = default.encode_chat(msgs2)
        e, _ = strip.encode_chat(msgs2)
        self.assertGreater(len(d), len(e))


if __name__ == "__main__":
    unittest.main()
