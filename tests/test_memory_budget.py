# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for memory accounting / auto KV+prefix budget planning (no MLX)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.memory import (GB, compute_budget_plan,
                              estimate_session_bytes)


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


if __name__ == "__main__":
    unittest.main()
