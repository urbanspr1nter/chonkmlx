# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Pure checks for the built-in diagnostics dashboard HTML."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.dashboard import DASHBOARD_HTML


class DashboardTest(unittest.TestCase):
    def test_dashboard_is_self_contained_dense_page(self):
        html = DASHBOARD_HTML
        self.assertIn("<!doctype html>", html)
        self.assertIn("ChonkMLX diagnostics", html)
        for marker in ('id="mem"', 'id="activity"', 'id="timing"',
                       'id="debug"', 'id="evbody"', 'id="copy"',
                       'id="snap"', 'id="evkind"', 'id="evslow"',
                       'id="decode_rate"', 'option value="decode"'):
            self.assertIn(marker, html)
        self.assertIn("event==='decode'", html)
        self.assertIn("fetchJSON('/health')", html)
        self.assertIn("fetchJSON('/debug/recent?limit=300')", html)
        self.assertIn("/diagnostics.json", html)
        self.assertIn("/debug/snapshot", html)
        # No external resources: self-contained inline CSS/JS only.
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("<script src", html)
        self.assertNotIn("<link ", html)


if __name__ == "__main__":
    unittest.main()
