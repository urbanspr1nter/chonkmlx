# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Unit tests for Prometheus metrics rendering."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.metrics import ServerMetrics


class MetricsTest(unittest.TestCase):
    def test_render(self):
        m = ServerMetrics()
        m.inc("chonkmlx_http_requests_total", labels={"method": "POST", "status": "200"})
        m.inc("chonkmlx_prompt_tokens_total", 10)
        client = types.SimpleNamespace(stats=lambda: {
            "active": 1, "queued": 2, "prefilling": 0,
            "kv_used_mb": 12.5, "kv_budget_mb": 16000.0,
            "prefix_cache": {"entries": 2, "mtp_entries": 1, "used_mb": 3.0,
                             "budget_mb": 4000.0, "page_used_mb": 2.0,
                             "metadata_used_mb": 1.0, "metadata_budget_mb": 600.0,
                             "hits": 4, "misses": 1,
                             "evictions": 0, "reused_tokens": 100},
            "mtp": {"enabled": True, "solo_requests": 2, "solo_tokens": 8,
                    "last_stats": {"rounds": 1, "proposed": 3, "accepted": 2}},
            "memory": {"total_ram_mb": 96000, "max_kv_mb": 16000},
            "debug": {"enabled": True, "timing": {
                "ring_entries": 12, "ring_capacity": 512, "busy": False,
                "last_progress_age_s": 0.1, "slow_events": 2,
                "step_ms": {"count": 3, "last_ms": 9.0, "p50_ms": 8.0,
                            "p90_ms": 9.0, "p99_ms": 9.0, "max_ms": 9.5},
                "phases": {"vision": {"count": 2, "last_ms": 120.0,
                                      "p90_ms": 120.0, "max_ms": 120.0}},
                "counts": {"image_init": 2},
            }},
        })
        out = m.render(client)
        self.assertIn('chonkmlx_http_requests_total{method="POST",status="200"} 1', out)
        self.assertIn("chonkmlx_prompt_tokens_total 10", out)
        self.assertIn("chonkmlx_active_requests 1", out)
        self.assertIn("chonkmlx_prefix_cache_hits_total 4", out)
        self.assertIn("chonkmlx_mtp_enabled 1", out)
        self.assertIn("chonkmlx_mtp_last_accepted 2", out)
        self.assertIn("chonkmlx_memory_total_ram_mb 96000", out)
        self.assertIn("chonkmlx_prefix_cache_metadata_used_mb 1.0", out)
        self.assertIn("chonkmlx_prefix_cache_metadata_budget_mb 600.0", out)
        self.assertIn("chonkmlx_debug_enabled 1", out)
        self.assertIn("chonkmlx_scheduler_step_ms_p90 9.0", out)
        self.assertIn('chonkmlx_phase_ms_last{phase="vision"} 120.0', out)
        self.assertIn("chonkmlx_image_requests_total 2", out)


if __name__ == "__main__":
    unittest.main()
