# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for memory accounting / auto KV+prefix budget planning (no MLX)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.memory import (DEFAULT_MLX_CACHE_LIMIT_MB, GB,
                              apply_mlx_cache_limit, compute_budget_plan,
                              estimate_session_bytes, format_budget_line,
                              normalize_mlx_cache_limit_mb)


def _fake_engine(gdp_heads_local=24, has_mtp=False):
    cfg = types.SimpleNamespace(
        head_dim=256, n_kv_heads=1, n_heads=16,
        index_topk=2048, index_head_dim=128,
        gdp_heads=24, gdp_qk_head_dim=128, gdp_v_head_dim=64,
        gdp_conv_kernel=4, gdp_num_householder=3,
    )
    model = types.SimpleNamespace(
        dsa_layer_indices=list(range(8)),
        gdp_layer_indices=list(range(32)),
        gdp_heads_local=gdp_heads_local,
    )
    return types.SimpleNamespace(cfg=cfg, model=model,
                                 mtp=object() if has_mtp else None)


class MemoryBudgetTest(unittest.TestCase):
    def test_session_estimate_single_tp_mtp(self):
        eng = _fake_engine(24, has_mtp=False)
        est = estimate_session_bytes(eng, 1048576, include_mtp=True)
        # 8 DSA layers * (k+v+idx) = 10240 B/token => 10 GiB at 1M.
        self.assertAlmostEqual(est / GB, 10.0 + 28.4 / 1024, places=1)
        eng_mtp = _fake_engine(24, has_mtp=True)
        est_mtp = estimate_session_bytes(eng_mtp, 1048576, include_mtp=True)
        self.assertAlmostEqual((est_mtp - est) / GB, 1.25, places=2)
        # TP2 local GDP state fixed cost is halved; per-token caches unchanged.
        eng_tp = _fake_engine(12, has_mtp=False)
        est_tp = estimate_session_bytes(eng_tp, 1048576, include_mtp=True)
        fixed_single = est - 10 * GB
        fixed_tp = est_tp - 10 * GB
        self.assertAlmostEqual(fixed_tp * 2, fixed_single, delta=64 * 1024)

    def test_mlx_cache_limit_normalize_and_apply(self):
        self.assertEqual(normalize_mlx_cache_limit_mb(None),
                         DEFAULT_MLX_CACHE_LIMIT_MB)
        self.assertEqual(normalize_mlx_cache_limit_mb(0), 0)
        self.assertEqual(normalize_mlx_cache_limit_mb(4096), 4096)
        self.assertEqual(normalize_mlx_cache_limit_mb(-10), 0)

        class FakeMx:
            def __init__(self):
                self.calls = []

            def set_cache_limit(self, n):
                self.calls.append(("set", int(n)))

            def clear_cache(self):
                self.calls.append(("clear", None))

        mx = FakeMx()
        self.assertTrue(apply_mlx_cache_limit(mx, None))
        self.assertEqual(mx.calls, [
            ("set", DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024),
            ("clear", None)])

        mx0 = FakeMx()
        self.assertTrue(apply_mlx_cache_limit(mx0, 0))
        self.assertEqual(mx0.calls[0], ("set", 0))

        class FakeMetal:
            def __init__(self):
                self.calls = []

            def set_cache_limit(self, n):
                self.calls.append(("set", int(n)))

            def clear_cache(self):
                self.calls.append(("clear", None))

        class OldMx:
            def __init__(self):
                self.metal = FakeMetal()

        old = OldMx()
        self.assertTrue(apply_mlx_cache_limit(old, 512))
        self.assertEqual(old.metal.calls, [
            ("set", 512 * 1024 * 1024), ("clear", None)])

        class BrokenMx:
            def set_cache_limit(self, n):
                raise RuntimeError("boom")

        self.assertFalse(apply_mlx_cache_limit(BrokenMx(), 2048))

    def test_budget_line_shows_cache_limit(self):
        p = compute_budget_plan(
            96 * GB, 32 * GB, 3 * GB, 19 * GB, 11 * GB, None, None)
        p.update({"active_mb": 0, "peak_mb": 0, "cache_mb": 0,
                  "mlx_cache_limit_mb": DEFAULT_MLX_CACHE_LIMIT_MB})
        line = format_budget_line(p)
        self.assertIn(f"cache_limit_mb={DEFAULT_MLX_CACHE_LIMIT_MB}", line)

    def test_auto_plan_split_and_stability(self):
        total = 96 * GB
        base = int(50.62 * GB)
        vision = int(3.1 * GB)
        headroom = int(0.20 * total)
        one = estimate_session_bytes(_fake_engine(24, True), 131072)
        p = compute_budget_plan(total, base, vision, headroom, one, None, None)
        self.assertEqual(p["kv_source"], "auto")
        self.assertEqual(p["prefix_source"], "auto")
        self.assertGreater(p["available_mb"], 20000)
        self.assertAlmostEqual(p["max_kv_mb"] / p["available_mb"], 0.75, places=2)
        self.assertEqual(p["max_kv_mb"] + p["prefix_cache_mb"], p["available_mb"])
        self.assertGreater(p["max_kv_mb"], p["one_session_mb"])
        self.assertEqual(p["warnings"], [])

    def test_floor_explicit_and_overbudget(self):
        total = 96 * GB
        avail = int(20 * GB)
        base = total - int(3.1 * GB) - int(20 * GB) - avail
        one = int(19 * GB)  # bigger than 75% of available, fits alone
        p = compute_budget_plan(total, base, int(3.1 * GB), int(20 * GB),
                                one, None, None)
        self.assertEqual(p["max_kv_mb"], 19 * 1024)
        self.assertEqual(p["prefix_cache_mb"], 1 * 1024)
        self.assertTrue(p["warnings"])

        # Explicit values are honored; over-budget is reported.
        p2 = compute_budget_plan(total, base, int(3.1 * GB), int(20 * GB),
                                 one, 25 * 1024, 5 * 1024)
        self.assertEqual((p2["max_kv_mb"], p2["prefix_cache_mb"]), (25 * 1024, 5 * 1024))
        self.assertEqual(p2["kv_source"], "explicit")
        self.assertEqual(p2["prefix_source"], "explicit")
        self.assertGreater(p2["over_budget_mb"], 0)

        # Disabled explicit 0 is respected, not treated as auto/None.
        p3 = compute_budget_plan(total, base, int(3.1 * GB), int(20 * GB),
                                 one, 0, None)
        self.assertEqual(p3["max_kv_mb"], 0)
        self.assertEqual(p3["kv_source"], "explicit")
        self.assertEqual(p3["prefix_source"], "auto")

    def test_working_set_cap_and_metadata_reserve(self):
        total = 96 * GB
        base = int(32.2 * GB)
        vision = int(3.1 * GB)
        headroom = int(19.2 * GB)
        one = estimate_session_bytes(_fake_engine(24, True), 1048576)
        ws = int(77.76 * GB)
        p = compute_budget_plan(
            total, base, vision, headroom, one, None, None,
            working_set_bytes=ws, metadata_frac=0.15)
        self.assertGreater(p["prefix_metadata_mb"], 0)
        self.assertEqual(
            p["planned_budget_mb"],
            p["max_kv_mb"] + p["prefix_cache_mb"] + p["prefix_metadata_mb"])
        self.assertLessEqual(p["planned_budget_mb"], p["available_mb"])
        gc_limit = int(0.95 * ws)
        safe_active = int(0.85 * gc_limit)
        # base + vision reserves + planned pool + metadata stay under safe cap.
        planned_bytes = (p["base_model_mb"] + p["vision_reserve_mb"] +
                         p["planned_budget_mb"]) * (1024 * 1024)
        self.assertLessEqual(planned_bytes, safe_active + 2 * 1024 * 1024)
        self.assertAlmostEqual(
            p["prefix_metadata_mb"] / p["pool_budget_mb"], 0.15, delta=0.01)
        self.assertEqual(
            p["pool_budget_mb"], p["max_kv_mb"] + p["prefix_cache_mb"])

        # Explicit oversize request is capped under the working-set limit.
        q = compute_budget_plan(
            total, base, vision, headroom, one, 24000, 18000,
            working_set_bytes=ws, metadata_frac=0.15)
        self.assertLess(q["pool_budget_mb"], 24000 + 18000)
        self.assertGreaterEqual(q["max_kv_mb"], q["one_session_mb"])
        self.assertLessEqual(q["planned_budget_mb"], q["available_mb"])
        self.assertTrue(any("capped" in w for w in q["warnings"]))
        # Small explicit request is preserved and still reserves metadata.
        r = compute_budget_plan(
            total, base, vision, headroom, one, 4096, 2048,
            working_set_bytes=ws, metadata_frac=0.15)
        self.assertEqual((r["max_kv_mb"], r["prefix_cache_mb"]), (4096, 2048))
        self.assertGreater(r["prefix_metadata_mb"], 0)
        self.assertLessEqual(r["planned_budget_mb"], r["available_mb"])


if __name__ == "__main__":
    unittest.main()
