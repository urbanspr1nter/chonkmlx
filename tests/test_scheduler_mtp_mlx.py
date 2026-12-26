# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""MTP solo scheduler + prefix-cache reuse test (requires weights + mtp.safetensors)."""
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from chonkmlx.engine import Engine
    from chonkmlx.batching import ContinuousBatchScheduler
    from chonkmlx.sampling import SamplingParams
except Exception:
    Engine = None

WEIGHTS = os.environ.get(
    "CHONKMLX_WEIGHTS",
    str(Path.home() / ".chonkmlx" / "models" / "converted"))
HAS_MTP = Path(WEIGHTS).exists() and (Path(WEIGHTS) / "mtp.safetensors").exists()


@unittest.skipIf(Engine is None or not HAS_MTP,
                 "MLX, converted weights, or MTP shard not available")
class MTPPrefixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Engine(WEIGHTS, max_model_len=8192, verbose=False,
                         use_mtp=True, mtp_depth=3)
        cls.tok = cls.eng.tokenizer
        filler = cls.tok.encode_text(
            "The quick brown fox jumps over the lazy dog. ", bos=False, eos=False)
        cls.A = (filler * ((700 // len(filler)) + 1))[:700]
        cls.suf = cls.tok.encode_text(
            " New tool result: files inspected. Answer briefly.",
            bos=False, eos=False)
        cls.B = cls.A + cls.suf
        cls.P = staticmethod(lambda mt=12, temp=0.0, seed=None: SamplingParams(
            temperature=temp, max_tokens=mt,
            min_p=0.005 if temp > 0 else 0.0, seed=seed))

    def _run_one(self, sch, ids, params):
        req = sch.submit(ids, params)
        while sch.has_work():
            sch.step()
        return req

    def test_mtp_prefix_reuse_and_stream(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=256,
                                       max_kv_mb=0)
        a = self._run_one(sch, self.A, self.P()).result
        b = self._run_one(sch, self.B, self.P()).result
        a2 = self._run_one(sch, self.A, self.P()).result
        sch0 = ContinuousBatchScheduler(self.eng, max_batch=1, prefix_cache_mb=0,
                                        max_kv_mb=0)
        b0 = self._run_one(sch0, self.B, self.P()).result
        self.assertEqual(b.cached_tokens, len(self.A))
        self.assertEqual(a2.cached_tokens, len(self.A))
        self.assertEqual(b.tokens, b0.tokens)
        self.assertEqual(a2.tokens, a.tokens)
        st = sch.stats()
        self.assertEqual(st["mtp"]["solo_requests"], 3)
        self.assertGreater(st["mtp"]["solo_tokens"], 0)
        self.assertGreaterEqual(st["prefix_cache"]["mtp_entries"], 1)

        req = sch.submit(self.B, self.P(8, temp=1.0), streaming=True)
        evs = []
        while sch.has_work():
            sch.step()
            while not req.events.empty():
                evs.append(req.events.get_nowait())
        self.assertTrue(req.done)
        self.assertTrue(any(e["type"] == "token" for e in evs))
        self.assertEqual(evs[-1]["type"], "done")
        self.assertEqual(req.result.cached_tokens, len(self.B))

    def test_mtp_handoff_to_concurrent_batch(self):
        prompt = self.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        sp = SamplingParams(temperature=0.0, max_tokens=60)
        base = self.eng.generate(prompt_ids=prompt, params=sp)
        other = self.tok.encode_text(
            "Write one short sentence about the ocean:", bos=True, eos=False)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch.submit(prompt, sp)
        steps = 0
        while r1.mtp_state is None and not r1.done and steps < 80:
            sch.step()
            steps += 1
        self.assertIsNotNone(r1.mtp_state)
        r2 = sch.submit(other, SamplingParams(temperature=0.0, max_tokens=4))
        gen_before = len(r1.generated)
        handoff_steps = 0
        while not r2.done and steps < 300:
            sch.step()
            steps += 1
            handoff_steps += 1
            if handoff_steps == 1:
                self.assertIsNone(r1.mtp_state)
        self.assertTrue(r2.done)
        self.assertLess(handoff_steps, 30)
        self.assertFalse(r1.done)
        self.assertGreater(len(r1.generated), gen_before)
        while sch.has_work() and steps < 500:
            sch.step()
            steps += 1
        self.assertTrue(r1.done)
        self.assertEqual(r1.result.tokens, base.tokens)
        st = sch.stats()["mtp"]
        self.assertGreaterEqual(st["solo_requests"], 1)
        self.assertGreaterEqual(st["resume_requests"], 1)
        self.assertEqual(r2.result.finish_reason, "length")

    def test_mtp_stochastic_handoff_finishes(self):
        prompt = self.tok.encode_text(
            "Write a short sentence about the ocean:", bos=True, eos=False)
        other = self.tok.encode_text("Hello", bos=True, eos=False)
        sp = SamplingParams(temperature=1.0, max_tokens=20, min_p=0.005,
                            top_p=1.0)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch.submit(prompt, sp)
        steps = 0
        while r1.mtp_state is None and not r1.done and steps < 80:
            sch.step()
            steps += 1
        self.assertIsNotNone(r1.mtp_state)
        r2 = sch.submit(other, SamplingParams(temperature=0.0, max_tokens=3))
        while r2.result is None and steps < 300:
            sch.step()
            steps += 1
        self.assertTrue(r2.done)
        self.assertIsNone(r1.mtp_state)
        while sch.has_work() and steps < 600:
            sch.step()
            steps += 1
        self.assertTrue(r1.done)
        self.assertIsNotNone(r1.result)
        self.assertGreater(len(r1.result.tokens), 0)
        self.assertLessEqual(len(r1.result.tokens), 20)

    def test_mtp_handoff_with_concurrent_image_request(self):
        prompt = self.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        sp = SamplingParams(temperature=0.0, max_tokens=20)
        base = self.eng.generate(prompt_ids=prompt, params=sp)
        img = np.zeros((3, 224, 224), dtype=np.float32)
        img_ids = self.tok.encode_text(
            "Describe this image:", bos=True, eos=False) + [
                self.eng.cfg.image_token_id] * 64 + self.tok.encode_text(
                    " Done:", bos=False, eos=False)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch.submit(prompt, sp)
        steps = 0
        while r1.mtp_state is None and not r1.done and steps < 80:
            sch.step()
            steps += 1
        self.assertIsNotNone(r1.mtp_state)
        ri = sch.submit(img_ids, SamplingParams(temperature=0.0, max_tokens=2),
                        images=[img])
        saw_vision = False
        while sch.has_work() and steps < 500:
            sch.step()
            steps += 1
            if (ri.prefill_vision_states is not None and
                    not ri.prefill_vision_done):
                saw_vision = True
        self.assertTrue(saw_vision)
        self.assertTrue(r1.done and ri.done)
        self.assertEqual(r1.result.tokens, base.tokens)

    def test_mtp_vision_solo_and_prefix_cache(self):
        img = np.zeros((3, 224, 224), dtype=np.float32)
        img_ids = self.tok.encode_text(
            "Describe this image:", bos=True, eos=False) + [
                self.eng.cfg.image_token_id] * 64 + self.tok.encode_text(
                    " Done:", bos=False, eos=False)
        sp = SamplingParams(temperature=0.0, max_tokens=4)
        # Baseline with MTP disabled (target greedy).
        saved = self.eng.mtp
        self.eng.mtp = None
        try:
            sch0 = ContinuousBatchScheduler(
                self.eng, max_batch=1, prefix_cache_mb=0, max_kv_mb=0)
            r0 = sch0.submit(img_ids, sp, images=[img])
            sch0.run_until_done()
            base = r0.result.tokens
        finally:
            self.eng.mtp = saved
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=2, prefix_cache_mb=256, max_kv_mb=0)
        r1 = sch.submit(img_ids, sp, images=[img])
        sch.run_until_done()
        self.assertTrue(r1.done)
        self.assertEqual(r1.result.tokens, base)
        self.assertGreaterEqual(sch.stats()["mtp"]["solo_requests"], 1)
        r2 = sch.submit(img_ids, sp, images=[img])
        sch.run_until_done()
        self.assertTrue(r2.done)
        self.assertEqual(r2.result.cached_tokens, len(img_ids))
        self.assertEqual(r2.result.tokens, base)
        self.assertGreaterEqual(sch.prefix_cache.stats()["image_entries"], 1)

    def test_seeded_stochastic_is_canonical_not_mtp(self):
        prompt = self.tok.encode_text(
            "Write a short sentence about the ocean:", bos=True, eos=False)
        sp = SamplingParams(temperature=1.0, max_tokens=16, min_p=0.005,
                            top_p=1.0, seed=123)
        other = self.tok.encode_text("Hello", bos=True, eos=False)

        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch.submit(prompt, sp)
        sch.run_until_done()
        base = r1.result.tokens
        st = sch.stats()["mtp"]
        self.assertEqual(st["solo_requests"], 0)
        self.assertEqual(st["resume_requests"], 0)

        sch2 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        ra = sch2.submit(prompt, sp)
        sch2.submit(other, SamplingParams(temperature=0.0, max_tokens=3))
        sch2.run_until_done()
        self.assertEqual(ra.result.tokens, base)
        self.assertEqual(sch2.stats()["mtp"]["solo_requests"], 0)

        # Direct Engine.generate seeded stochastic is deterministic too.
        d1 = self.eng.generate(prompt_ids=prompt, params=sp).tokens
        d2 = self.eng.generate(prompt_ids=prompt, params=sp).tokens
        self.assertEqual(d1, d2)

    def test_low_p_est_still_speculates(self):
        prompt = self.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        for temp in (0.0, 1.0):
            sp = SamplingParams(
                temperature=temp, max_tokens=1000,
                min_p=0.005 if temp > 0 else 0.0, top_p=1.0)
            sch = ContinuousBatchScheduler(
                self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
            r = sch.submit(prompt, sp)
            steps = 0
            while r.mtp_state is None and not r.done and steps < 40:
                sch.step()
                steps += 1
            self.assertIsNotNone(r.mtp_state)
            st = r.mtp_state
            st.p_est = [0.1, 0.1, 0.1]
            # Force the non-probe path: old no-spec fallback set kdyn=0 here.
            st.rounds = max(4, st.rounds)
            st.last_probe = st.rounds
            st.probe_every = 64
            before = st.proposed
            counts_before = sum(st.depth_counts)
            sch.step()
            if not r.done and r.mtp_state is st:
                self.assertGreater(st.proposed, before,
                                   f"temp={temp}: low p_est skipped speculation")
                self.assertGreater(sum(st.depth_counts), counts_before)
            r.cancelled = True
            r.cancel_reason = "cancelled"
            sch.run_until_done()
            self.assertTrue(r.done)

    def test_mtp_stochastic_image_solo_and_handoff(self):
        img = np.zeros((3, 224, 224), dtype=np.float32)
        img_ids = self.tok.encode_text(
            "Describe this image:", bos=True, eos=False) + [
                self.eng.cfg.image_token_id] * 64 + self.tok.encode_text(
                    " Done:", bos=False, eos=False)
        sp = SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005,
                            max_tokens=8)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=2, prefix_cache_mb=0, max_kv_mb=0)
        r1 = sch.submit(img_ids, sp, images=[img])
        sch.run_until_done()
        self.assertTrue(r1.done)
        self.assertGreaterEqual(len(r1.result.tokens), 1)
        self.assertLessEqual(len(r1.result.tokens), 8)
        st = sch.stats()["mtp"]
        self.assertGreaterEqual(st["solo_requests"], 1)
        self.assertGreater(st["solo_tokens"], 0)
        self.assertIn(r1.result.finish_reason, ("stop", "length"))

        # Stochastic MTP solo turn hands off cleanly when an image request
        # arrives concurrently.
        prompt = self.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        sch2 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r2 = sch2.submit(prompt, sp)
        steps = 0
        while r2.mtp_state is None and not r2.done and steps < 80:
            sch2.step()
            steps += 1
        self.assertIsNotNone(r2.mtp_state)
        ri = sch2.submit(img_ids, SamplingParams(temperature=0.0, max_tokens=2),
                         images=[img])
        while sch2.has_work() and steps < 500:
            sch2.step()
            steps += 1
        self.assertTrue(r2.done and ri.done)
        self.assertGreaterEqual(len(r2.result.tokens), 1)
        self.assertIn(r2.result.finish_reason, ("stop", "length"))

    def test_mtp_cancel_and_timeout_between_rounds(self):
        prompt = self.tok.encode_text(
            "Question: what is 2+2? Answer:", bos=True, eos=False)
        sch = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0)
        r = sch.submit(prompt, SamplingParams(temperature=0.0, max_tokens=1000))
        sch.step()
        self.assertIsNotNone(r.mtp_state)
        r.cancelled = True
        r.cancel_reason = "cancelled"
        sch.step()
        self.assertTrue(r.done)
        self.assertEqual(r.result.finish_reason, "cancelled")
        self.assertFalse(sch.has_work())

        sch2 = ContinuousBatchScheduler(
            self.eng, max_batch=4, prefix_cache_mb=0, max_kv_mb=0,
            request_timeout_s=0.2)
        rt = sch2.submit(prompt, SamplingParams(temperature=0.0, max_tokens=1000))
        sch2.step()
        self.assertIsNotNone(rt.mtp_state)
        time.sleep(0.25)
        sch2.step()
        self.assertTrue(rt.done)
        self.assertEqual(rt.result.finish_reason, "timeout")
        self.assertFalse(sch2.has_work())


    def test_concurrent_prefill_snapshots_are_mtp_capable(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=2,
                                       prefix_cache_mb=1024, max_kv_mb=0)
        other = self.tok.encode_text(
            "Write a short sentence about the ocean and the moon. " * 12,
            bos=True, eos=False)
        r1 = sch.submit(self.A, self.P())
        r2 = sch.submit(other, self.P())
        while sch.has_work():
            sch.step()
        self.assertTrue(r1.done and r2.done)
        st = sch.prefix_cache.stats()
        self.assertGreaterEqual(st["entries"], 2)
        self.assertEqual(st["mtp_entries"], st["entries"])
        # A later solo MTP turn must reuse the concurrent-turn snapshot.
        b = self._run_one(sch, self.B, self.P()).result
        self.assertEqual(b.cached_tokens, len(self.A))
        sch0 = ContinuousBatchScheduler(self.eng, max_batch=1,
                                        prefix_cache_mb=0, max_kv_mb=0)
        b0 = self._run_one(sch0, self.B, self.P()).result
        self.assertEqual(b.tokens, b0.tokens)
        self.assertGreaterEqual(sch.stats()["mtp"]["solo_requests"], 1)

    def test_target_only_snapshot_fallback_disables_mtp(self):
        sch = ContinuousBatchScheduler(self.eng, max_batch=1,
                                       prefix_cache_mb=256, max_kv_mb=0)
        self._run_one(sch, self.A, self.P())
        self.assertTrue(sch.prefix_cache.entries)
        # Simulate an older/concurrent target-only snapshot without MTP rows.
        for e in sch.prefix_cache.entries:
            e.has_mtp = False
        solo_before = sch.stats()["mtp"]["solo_requests"]
        b = self._run_one(sch, self.B, self.P()).result
        self.assertEqual(b.cached_tokens, len(self.A))
        self.assertEqual(sch.stats()["mtp"]["solo_requests"], solo_before)
        sch0 = ContinuousBatchScheduler(self.eng, max_batch=1,
                                        prefix_cache_mb=0, max_kv_mb=0)
        b0 = self._run_one(sch0, self.B, self.P()).result
        self.assertEqual(b.tokens, b0.tokens)


    def test_mtp_adaptive_depth_probes_after_backoff(self):
        from chonkmlx.engine import _mtp_choose_depth
        p = [0.1, 0.1, 0.1]
        # Initial exploration at full depth.
        k, lp, probed = _mtp_choose_depth(0, -100, p, 3, probe_every=8)
        self.assertEqual(k, 3)
        self.assertTrue(probed)
        # Stuck at depth 1 between probes (after initial rounds<4 window).
        k, lp2, probed = _mtp_choose_depth(4, lp, p, 3, probe_every=8)
        self.assertEqual(k, 1)
        self.assertFalse(probed)
        # Periodic probe restores full-depth exploration.
        k, lp3, probed = _mtp_choose_depth(lp + 8, lp, p, 3, probe_every=8)
        self.assertEqual(k, 3)
        self.assertTrue(probed)
        # Accepting depths raises the chosen depth without a probe.
        p2 = [0.8, 0.7, 0.65]
        k, _, probed = _mtp_choose_depth(lp + 4, lp, p2, 3, probe_every=8)
        self.assertEqual(k, 3)
        self.assertFalse(probed)


if __name__ == "__main__":
    unittest.main()
