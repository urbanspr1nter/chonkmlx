# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Scheduler hardening tests: interleaved prefill, KV budget, queue, timeout/cancel.

Requires MLX + converted weights; skipped otherwise.
"""
import math
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import mlx.core as mx  # noqa: F401
    from chonkmlx.engine import Engine
    from chonkmlx.batching import ContinuousBatchScheduler
    from chonkmlx.sampling import SamplingParams
    from chonkmlx.vision import VisionEncodeState, encode_image
except Exception:
    Engine = None

WEIGHTS = os.environ.get(
    "CHONKMLX_WEIGHTS",
    str(Path.home() / ".chonkmlx" / "models" / "converted"))


@unittest.skipIf(Engine is None or not Path(WEIGHTS).exists(),
                 "MLX or converted NemoChonk weights not available")
class SchedulerHardeningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Engine(WEIGHTS, max_model_len=8192, verbose=False)
        cls.tok = cls.eng.tokenizer
        filler = cls.tok.encode_text(
            "The quick brown fox jumps over the lazy dog. ", bos=False, eos=False)
        cls.long_ids = (filler * ((1024 // len(filler)) + 1))[:1024]
        cls.anchor = cls.tok.encode_text("Hello", bos=True, eos=False)
        cls.short = cls.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        cls.P = staticmethod(lambda mt=4: SamplingParams(temperature=0.0, max_tokens=mt))
        cls.img = np.zeros((3, 224, 224), dtype=np.float32)
        # 224x224 Pixtral image -> 64 merged [IMG] tokens.
        cls.img_ids = cls.tok.encode_text(
            "Describe this image:", bos=True, eos=False) + [
                cls.eng.cfg.image_token_id] * 64 + cls.tok.encode_text(
                    " Done:", bos=False, eos=False)

    def _seq_baseline(self, items):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=0,
                                       max_kv_mb=0)
        reqs = [sch.submit(ids, self.P(mt)) for ids, mt in items]
        sch.run_until_done()
        return [r.result.tokens for r in reqs]

    def test_interleaved_prefill_correctness(self):
        base = self._seq_baseline([(self.anchor, 4), (self.long_ids, 4), (self.short, 4)])
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=3, prefix_cache_mb=0, max_kv_mb=0,
            prefill_step_tokens=128)
        ra = sch.submit(self.anchor, self.P(4))
        sch.step()
        rl = sch.submit(self.long_ids, self.P(4))
        rs = sch.submit(self.short, self.P(4))
        prefilling_steps = 0
        short_done_at = None
        long_done_at = None
        steps = 0
        while sch.has_work() and steps < 500:
            sch.step()
            if rl in sch.prefilling:
                prefilling_steps += 1
            if rs.done and short_done_at is None:
                short_done_at = steps
            if rl.done and long_done_at is None:
                long_done_at = steps
            steps += 1
        self.assertFalse(sch.has_work())
        self.assertEqual(ra.result.tokens, base[0])
        self.assertEqual(rl.result.tokens, base[1])
        self.assertEqual(rs.result.tokens, base[2])
        self.assertGreater(prefilling_steps, 0)
        self.assertIsNotNone(short_done_at)
        self.assertLess(short_done_at, long_done_at)

    def test_kv_budget_queue_reject_and_sampling(self):
        base = self._seq_baseline([(self.long_ids, 4)])
        probe = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=0,
                                         max_kv_mb=0)
        est = probe._estimate_kv_bytes(len(self.long_ids), self.P(4))
        budget_mb = max(1, int(math.ceil(est * 1.5 / (1024 * 1024))))
        sch = ContinuousBatchScheduler(self.eng, max_batch=4, prefix_cache_mb=0,
                                       max_kv_mb=budget_mb, prefill_step_tokens=256)
        r1 = sch.submit(self.long_ids, self.P(4))
        r2 = sch.submit(self.long_ids, self.P(4))
        sch.step()
        st = sch.stats()
        self.assertEqual(st["active"], 1)
        self.assertGreaterEqual(st["queued"], 1)
        self.assertLessEqual(st["kv_used_mb"], float(budget_mb))
        sch.run_until_done()
        self.assertEqual(r1.result.tokens, base[0])
        self.assertEqual(r2.result.tokens, base[0])
        self.assertEqual(sch.queued_count(), 0)
        with self.assertRaises(ValueError):
            ContinuousBatchScheduler(self.eng, max_kv_mb=10).submit(
                self.long_ids, self.P(4))
        q = ContinuousBatchScheduler(self.eng, max_kv_mb=0, max_queue=1)
        q.submit(self.short, self.P(2))
        with self.assertRaises(RuntimeError):
            q.submit(self.short, self.P(2))

    def test_timeout_and_cancel(self):
        sch = ContinuousBatchScheduler(self.eng, max_kv_mb=0, request_timeout_s=0.2)
        rt = sch.submit(self.short, self.P(100))
        sch.step()
        time.sleep(0.25)
        sch.step()
        self.assertTrue(rt.done)
        self.assertIsNotNone(rt.result)
        self.assertEqual(rt.result.finish_reason, "timeout")

        sch2 = ContinuousBatchScheduler(
            self.eng, max_batch=3, max_kv_mb=0, prefill_step_tokens=64)
        sch2.submit(self.anchor, self.P(4))
        sch2.step()
        rc = sch2.submit(self.long_ids, self.P(4))
        sch2.step()
        self.assertIn(rc, sch2.prefilling)
        rc.cancelled = True
        sch2.run_until_done()
        self.assertTrue(rc.done)
        self.assertEqual(rc.result.finish_reason, "cancelled")

        # Cancel while incremental vision encoding is still in progress.
        sch3 = ContinuousBatchScheduler(
            self.eng, max_batch=4, max_kv_mb=0, prefix_cache_mb=0,
            vision_step_layers=1)
        rv = sch3.submit(self.img_ids, self.P(2), images=[self.img])
        sch3.step()
        self.assertTrue(rv.prefill_vision_states is not None)
        rv.cancelled = True
        rv.cancel_reason = "cancelled"
        sch3.step()
        self.assertTrue(rv.done)
        self.assertEqual(rv.result.finish_reason, "cancelled")

        # Timeout while a long cold prefill is chunked in progress.
        sch4 = ContinuousBatchScheduler(
            self.eng, max_batch=2, max_kv_mb=0, prefix_cache_mb=0,
            prefill_batch_tokens=128, request_timeout_s=0.2)
        rp = sch4.submit(self.long_ids, self.P(100))
        sch4.step()
        self.assertIn(rp, sch4.prefilling)
        time.sleep(0.25)
        sch4.step()
        self.assertTrue(rp.done)
        self.assertEqual(rp.result.finish_reason, "timeout")

    def test_incremental_vision_matches_monolithic(self):
        full = encode_image(self.eng.model, self.img)
        mx.eval(full)
        st = VisionEncodeState(self.eng.model, self.img)
        while not st.done:
            st.step_layers(7, evaluate=True)
        inc = st.finish()
        mx.eval(inc)
        self.assertEqual(tuple(full.shape), tuple(inc.shape))
        maxdiff = float(mx.max(mx.abs(
            full.astype(mx.float32) - inc.astype(mx.float32))).item())
        self.assertLessEqual(maxdiff, 1e-3)

    def test_image_vision_interleaves_with_active_decode(self):
        base_text = self._seq_baseline([(self.short, 14)])[0]
        schb = ContinuousBatchScheduler(
            self.eng, max_batch=1, prefix_cache_mb=0, max_kv_mb=0)
        rb = schb.submit(self.img_ids, self.P(2), images=[self.img])
        schb.run_until_done()
        base_img = rb.result.tokens

        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0,
            vision_step_layers=1)
        rt = sch.submit(self.short, self.P(14))
        sch.step()
        self.assertIn(rt, sch.active)
        ri = sch.submit(self.img_ids, self.P(2), images=[self.img])
        steps = 0
        saw_vision = False
        progressed_during_vision = False
        while sch.has_work() and steps < 300:
            before = len(rt.generated)
            sch.step()
            steps += 1
            if (ri.prefill_vision_states is not None and
                    not ri.prefill_vision_done and not ri.done):
                saw_vision = True
                if len(rt.generated) > before:
                    progressed_during_vision = True
        self.assertTrue(saw_vision)
        self.assertTrue(progressed_during_vision)
        self.assertFalse(sch.has_work())
        self.assertTrue(rt.done and ri.done)
        self.assertEqual(rt.result.tokens, base_text)
        self.assertEqual(ri.result.tokens, base_img)

    def test_seeded_stochastic_deterministic_across_concurrency(self):
        sp = SamplingParams(temperature=1.0, max_tokens=16, min_p=0.005,
                            top_p=1.0, seed=42)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=1, prefix_cache_mb=0, max_kv_mb=0)
        r = sch.submit(self.short, sp)
        sch.run_until_done()
        base = r.result.tokens

        # Concurrent from the start: seeded row is padded to fixed width.
        sch2 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch2.submit(self.short, sp)
        sch2.submit(self.long_ids, self.P(4))
        sch2.run_until_done()
        self.assertEqual(r1.result.tokens, base)

        # Another request arrives mid-generation.
        sch3 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r3 = sch3.submit(self.short, sp)
        sch3.step()
        sch3.step()
        sch3.submit(self.long_ids, self.P(4))
        sch3.run_until_done()
        self.assertEqual(r3.result.tokens, base)

        # A warm prefix cache must not perturb explicit-seed output.
        sch4 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=256, max_kv_mb=0)
        sch4.submit(self.short, self.P(2))
        sch4.run_until_done()
        r4 = sch4.submit(self.short, sp)
        sch4.run_until_done()
        self.assertEqual(r4.result.tokens, base)
        self.assertEqual(r4.result.cached_tokens, 0)

    def test_image_prefix_cache_reuse_and_different_image(self):
        other = np.ones_like(self.img)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=2, prefix_cache_mb=256, max_kv_mb=0)
        r1 = sch.submit(self.img_ids, self.P(2), images=[self.img])
        sch.run_until_done()
        self.assertTrue(r1.done)
        r2 = sch.submit(self.img_ids, self.P(2), images=[self.img])
        sch.run_until_done()
        self.assertTrue(r2.done)
        self.assertEqual(r2.result.cached_tokens, len(self.img_ids))
        self.assertEqual(r2.result.tokens, r1.result.tokens)
        # Different image pixels with identical token IDs must not hit.
        rd = sch.submit(self.img_ids, self.P(2), images=[other])
        sch.run_until_done()
        self.assertTrue(rd.done)
        self.assertEqual(rd.result.cached_tokens, 0)
        self.assertGreaterEqual(
            sch.prefix_cache.stats()["image_entries"], 2)

        # Same image plus text suffix: reuse prefix and skip vision encode.
        suffix = self.tok.encode_text(
            " Follow-up question:", bos=False, eos=False)
        ids_b = self.img_ids + suffix
        rb = sch.submit(ids_b, self.P(2), images=[self.img])
        sch.run_until_done()
        self.assertTrue(rb.done)
        self.assertEqual(rb.result.cached_tokens, len(self.img_ids))
        sch0 = ContinuousBatchScheduler(
            self.eng, max_batch=1, prefix_cache_mb=0, max_kv_mb=0)
        rb0 = sch0.submit(ids_b, self.P(2), images=[self.img])
        sch0.run_until_done()
        self.assertEqual(rb.result.tokens, rb0.result.tokens)

    def test_image_cancel_releases_paged_pool_pages(self):
        pool = getattr(self.eng.model, "kv_pool", None)
        if pool is None:
            self.skipTest("paged KV pool not enabled")
        base = pool.used_pages
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=1, prefix_cache_mb=0, max_kv_mb=0,
            vision_step_layers=30, prefill_step_tokens=8,
            cold_prefill_step_tokens=8)
        rv = sch.submit(self.img_ids, self.P(4), images=[self.img])
        steps = 0
        while not rv.done and steps < 40:
            sch.step()
            steps += 1
            if rv.prefill_pos > 0 and pool.used_pages > base:
                break
        self.assertGreater(rv.prefill_pos, 0)
        self.assertGreater(pool.used_pages, base)
        rv.cancelled = True
        rv.cancel_reason = "cancelled"
        sch.run_until_done()
        self.assertTrue(rv.done)
        self.assertEqual(rv.result.finish_reason, "cancelled")
        self.assertEqual(pool.used_pages, base)

    def test_cold_long_prefill_yields_to_new_request(self):
        base_long = self._seq_baseline([(self.long_ids, 2)])[0]
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=3, prefix_cache_mb=0, max_kv_mb=0,
            prefill_batch_tokens=256, prefill_step_tokens=128)
        rlong = sch.submit(self.long_ids, self.P(2))
        sch.step()
        self.assertIn(rlong, sch.prefilling)
        self.assertFalse(rlong.done)
        rshort = sch.submit(self.short, self.P(2))
        steps = 0
        short_done_at = None
        long_done_at = None
        while sch.has_work() and steps < 400:
            sch.step()
            steps += 1
            if rshort.done and short_done_at is None:
                short_done_at = steps
            if rlong.done and long_done_at is None:
                long_done_at = steps
        self.assertIsNotNone(short_done_at)
        self.assertIsNotNone(long_done_at)
        self.assertLess(short_done_at, long_done_at)
        self.assertEqual(rlong.result.tokens, base_long)
        self.assertTrue(rshort.done)


if __name__ == "__main__":
    unittest.main()
