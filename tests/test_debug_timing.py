# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Pure tests for debug timing ring, logging, and diagnostics capture."""
import logging
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chonkmlx.debug import (DecodeAccumulator, TimingRing, capture_diagnostics,
                            configure_logging, resolve_debug_config)


class DebugTimingTest(unittest.TestCase):
    def test_timing_ring_summary_and_recent(self):
        r = TimingRing(maxlen=4)
        r.set_busy(True)
        for i, ms in enumerate([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]):
            r.record("step", duration_ms=ms, active=i, slow=ms >= 50.0)
        r.record("phase", phase="vision", duration_ms=120.0,
                 layers=2, slow=False)
        r.record("phase", phase="vision", duration_ms=180.0,
                 layers=1, slow=False)
        r.record("phase", phase="mtp_round", duration_ms=12.0, tokens=2,
                 slow=True)
        recent = r.recent(3)
        self.assertEqual(len(recent), 3)
        self.assertEqual(recent[-1]["phase"], "mtp_round")
        self.assertEqual(r.recent()[-1]["event"], "phase")
        summ = r.summary()
        self.assertEqual(summ["ring_capacity"], 4)
        self.assertEqual(summ["ring_entries"], 4)
        self.assertTrue(summ["busy"])
        self.assertEqual(summ["slow_events"], 3)
        self.assertEqual(summ["counts"]["step"], 6)
        self.assertEqual(summ["phase_counts"]["vision"], 2)
        self.assertGreaterEqual(summ["step_ms"]["count"], 1)
        self.assertGreaterEqual(summ["step_ms"]["max_ms"], 30.0)
        self.assertEqual(summ["phases"]["vision"]["max_ms"], 180.0)
        self.assertEqual(summ["phases"]["vision"]["last_ms"], 180.0)
        self.assertTrue(summ["recent_slow"])
        r.mark_progress()
        self.assertLess(r.summary()["last_progress_age_s"], 1.0)
        r.set_busy(False)
        self.assertFalse(r.summary()["busy"])

    def test_decode_accumulator_windows_and_flush(self):
        acc = DecodeAccumulator(1.0)
        self.assertIsNone(acc.add(0.0, 4, 4))
        self.assertIsNone(acc.add(0.4, 4, 4))
        ev = acc.add(1.0, 4, 4)
        self.assertIsNotNone(ev)
        self.assertEqual(ev["window_ms"], 1000.0)
        self.assertEqual(ev["tokens"], 12)
        self.assertEqual(ev["steps"], 3)
        self.assertEqual(ev["active"], 4)
        self.assertEqual(ev["tok_s"], 12.0)
        self.assertEqual(ev["per_req_tok_s"], 3.0)
        self.assertEqual(ev["ms_per_step"], 333.33)
        self.assertFalse(acc.pending)
        self.assertIsNone(acc.flush(1.1))
        acc.add(2.0, 2, 2)
        ev2 = acc.flush(2.5)
        self.assertEqual(ev2["tokens"], 2)
        self.assertEqual(ev2["window_ms"], 500.0)
        self.assertEqual(ev2["tok_s"], 4.0)
        self.assertFalse(acc.pending)

    def test_resolve_debug_config_env_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = resolve_debug_config(env={
                "CHONKMLX_DEBUG": "1",
                "CHONKMLX_DEBUG_LOG_DIR": td,
                "CHONKMLX_DEBUG_STALL_S": "12.5",
            })
            self.assertTrue(cfg["enabled"])
            self.assertEqual(Path(cfg["log_dir"]), Path(td))
            self.assertEqual(cfg["stall_s"], 12.5)
            cfg2 = resolve_debug_config(
                debug=True, log_dir=td, stall_s=0, env={})
            self.assertTrue(cfg2["enabled"])
            self.assertEqual(cfg2["stall_s"], 0.0)
            cfg3 = resolve_debug_config(debug=False, env={
                "CHONKMLX_ROOT": td,
            })
            self.assertFalse(cfg3["enabled"])
            self.assertEqual(Path(cfg3["log_dir"]), Path(td) / "logs")

    def test_configure_logging_file_and_console_levels(self):
        root = logging.getLogger()
        saved_handlers = list(root.handlers)
        saved_level = root.level
        try:
            with tempfile.TemporaryDirectory() as td:
                path = configure_logging(True, td, level_name="INFO", rank=1)
                self.assertIsNotNone(path)
                self.assertTrue(Path(path).is_file())
                self.assertIn("r1-", Path(path).name)
                logging.getLogger("chonkmlx.test").debug("debug-line-xyz")
                logging.getLogger("chonkmlx.test").info("info-line-xyz")
                for h in root.handlers:
                    try:
                        h.flush()
                    except Exception:
                        pass
                text = Path(path).read_text(encoding="utf-8")
                self.assertIn("debug-line-xyz", text)
                self.assertIn("info-line-xyz", text)
                root_debug = root.level
                self.assertEqual(root_debug, logging.DEBUG)
                console_levels = [
                    h.level for h in root.handlers
                    if not isinstance(h, logging.FileHandler)]
                self.assertTrue(all(lv == logging.INFO for lv in console_levels))
            with tempfile.TemporaryDirectory() as td:
                self.assertIsNone(configure_logging(False, td, "INFO"))
                self.assertEqual(os.listdir(td), [])
        finally:
            for h in list(root.handlers):
                root.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
            for h in saved_handlers:
                root.addHandler(h)
            root.setLevel(saved_level)

    def test_capture_diagnostics_writes_files(self):
        with tempfile.TemporaryDirectory() as td:
            info = capture_diagnostics(
                td, tag="stall", client_stats={"active": 1},
                recent=[{"event": "step", "duration_ms": 9.0}],
                sample=False, extra={"note": "x"})
            d = Path(info["dir"])
            self.assertTrue(d.is_dir())
            self.assertIn("meta.json", info["files"])
            self.assertIn("health.json", info["files"])
            self.assertIn("timing.json", info["files"])
            self.assertIn("system.txt", info["files"])
            self.assertIn("stall-", d.name)
            # A second capture must not overwrite the first directory.
            info2 = capture_diagnostics(td, tag="stall", sample=False)
            self.assertNotEqual(info["dir"], info2["dir"])
            time.sleep(0.01)


if __name__ == "__main__":
    unittest.main()
