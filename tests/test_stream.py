"""Default compiled RTL path. No prediction fixture drives the controller."""

import json
import os
import time
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_hmi import Window, QApplication  # noqa: E402
from stream_runner import verify_build, StreamRunner  # noqa: E402
from rtl_runtime import parse_trace  # noqa: E402


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.expected = json.loads(
            (ROOT / "docs/multi/validation/live_405/frame.json").read_text("utf8")
        )

    def setUp(self):
        if not (ROOT / "fpga/accelerated/bin/stream_worker.exe").is_file():
            self.skipTest("Deprecated Verilator stream_worker binary not bundled")
        self.w = w = Window(True, backend="verilator")
        self.addCleanup(w.close)
        w.timer.stop()
        self.assertIsInstance(w.runner, StreamRunner)
        hit = next(x for x in w.upstream if x.endswith("/nailong_0799.jpg"))
        w.upstream = (hit,)
        for _ in range(90):
            w.animate()
        w.start.click()

    def wait_result(self):
        w = self.w
        end = time.monotonic() + 5
        while not w.error and w.job.result is None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertFalse(w.error)
        self.assertIsNotNone(w.job.result)
        r = w.job.result
        self.assertEqual(r["request_id"], w.job.number)
        self.assertTrue(r["fresh"])
        for k in (
            "scores",
            "margin",
            "plc_code",
            "pixel_key",
            "raw_top1",
            "low_conf_reject",
            "trace",
        ):
            self.assertEqual(json.loads(json.dumps(r[k])), self.expected[k])
        self.assertEqual(r["time_ns"], 126855 * 20)
        return r

    def test_repeat_frame_reexecutes_worker(self):
        w = self.w
        w.animate()
        self.assertIsNone(w.line.last)
        self.assertIsNone(w.job.result)
        r = self.wait_result()
        p = w.runner.process
        w.animate()
        self.assertEqual(w.line.last.id, 1)
        for _ in range(200):
            w.animate()
            if w.job:
                break
        self.assertIs(w.runner.process, p)
        self.assertEqual(w.runner.pending[0], 2)
        self.assertIsNone(w.job.result)
        w.done(r)
        self.assertIsNone(w.job.result)
        self.wait_result()
        w.animate()
        self.assertEqual(w.line.last.id, 2)

    def test_cancel_and_restart(self):
        w = self.w
        w.animate()
        old = w.runner.process
        w.auto.setChecked(False)
        self.assertIsNone(w.runner.process)
        self.assertIsNone(w.job)
        w.auto.setChecked(True)
        w.animate()
        self.assertIsNot(w.runner.process, old)
        self.assertEqual(self.wait_result()["request_id"], 2)
        self.assertIsNone(w.line.last)

    def test_estop_while_waiting(self):
        w = self.w
        w.animate()
        self.assertIsNotNone(w.runner.pending)
        w.estop.click()
        self.app.processEvents()
        self.assertIsNone(w.runner.pending)
        self.assertIsNone(w.job)
        self.assertIsNone(w.line.last)
        self.assertTrue(w.line.alarm)

    def test_stale_build_does_not_feed(self):
        verify_build()
        w = self.w
        with patch("stream_runner.hashes", return_value={}):
            w.animate()
        self.assertTrue(w.error)
        self.assertTrue(w.line.rtl_failed)
        self.assertFalse(w.auto.isChecked())
        self.assertIsNone(w.line.last)
        self.assertIsNone(w.runner.pending)

    def test_busy_and_modified_frame(self):
        w = self.w
        w.animate()
        with self.assertRaises(RuntimeError):
            w.runner.submit(w.runner.frame, request_id=2)
        w.runner.frame[0, 0] ^= 1
        end = time.monotonic() + 5
        while not w.error and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertIn("image changed", w.error)
        self.assertIsNone(w.line.last)

    def test_project_log_matches_worker(self):
        log = (ROOT / "docs/multi/validation/accel/xpr_simulation.txt").read_text(
            "utf8"
        )
        self.w.animate()
        r = self.wait_result()
        for k, v in parse_trace(log).items():
            self.assertEqual(r[k], v)
