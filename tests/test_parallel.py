"""Queue and cancellation tests. Real XSim uses scripts/parallel/live.py."""

import sys
import os
from pathlib import Path
from concurrent.futures import Future
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from vivado_line import QApplication, VivadoWindow  # noqa: E402
from rtl_runtime import parse_trace, pixel_key  # noqa: E402
from xsim_pool import Pool  # noqa: E402


class ManualPool:
    def __init__(self):
        self.jobs = {}
        self.workers = [SimpleNamespace(proc=SimpleNamespace(poll=lambda: None))]

    def submit(self, i, px, num):
        f = Future()
        f.set_running_or_notify_cancel()
        self.jobs[num] = (f, pixel_key(px))
        return f

    def complete(self, num, **overrides):
        future, key = self.jobs[num]
        trace = (ROOT / "docs/multi/validation/accel/xpr_simulation.txt").read_text(
            "utf8"
        )
        result = dict(
            parse_trace(trace), request_id=num, pixel_key=key, fresh=True, origin="test"
        )
        result.update(overrides)
        future.set_result(result)

    def keep_alive(self):
        pass

    def close(self):
        pass


class Parallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch("line_hmi.StreamRunner", side_effect=AssertionError):
            w = self.w = VivadoWindow(True, workers=2)
        w.timer.stop()
        self.addCleanup(w.close)
        for i in range(90):
            w.animate()
        w.start.click()
        self.pool = w.bank.pool = ManualPool()
        for i in range(80):
            w.animate()
        self.assertEqual(w.arrivals, 2)
        self.assertFalse(w.line.active)

    def test_order(self):
        w = self.w
        self.pool.complete(2)
        for i in range(50):
            w.animate()
        self.assertIsNone(w.line.last)
        self.assertEqual(w.arrivals, 2)
        self.pool.complete(1)
        w.animate()
        self.assertEqual(w.line.last.result["request_id"], 1)
        for i in range(150):
            w.animate()
        self.assertEqual(w.line.last.result["request_id"], 2)

    def test_cancel_rejects_late_result(self):
        w = self.w
        w.auto.setChecked(False)
        w.auto.setChecked(True)
        self.pool.complete(2)
        self.pool.complete(1)
        w.animate()
        self.assertEqual(w.discarded, 2)
        self.assertEqual(w.job.number, 3)
        self.assertIsNone(w.job.result)
        self.assertIsNone(w.line.last)

    def test_fault_cancels_all(self):
        w = self.w
        w.estop.click()
        self.pool.complete(1)
        self.pool.complete(2)
        w.animate()
        self.assertFalse(w.queue)
        self.assertTrue(w.line.alarm)
        self.assertIsNone(w.line.last)

    def test_mismatch_stops_entrance(self):
        w = self.w
        self.pool.complete(1, request_id=2)
        w.animate()
        self.assertTrue(w.line.rtl_failed)
        self.assertFalse(w.auto.isChecked())
        self.assertIsNone(w.line.last)

    def test_worker_failure(self):
        w = self.w
        self.pool.jobs[1][0].set_exception(RuntimeError("no XSim"))
        w.animate()
        self.assertTrue(w.line.rtl_failed)
        self.assertFalse(w.queue)
        self.assertFalse(w.line.active)

    def test_pause(self):
        w = self.w
        w.pause.click()
        self.pool.complete(1)
        w.animate()
        self.assertIsNone(w.line.last)
        w.pause.click()
        w.animate()
        self.assertEqual(w.line.last.result["request_id"], 1)

    def test_limits(self):
        for n in (0, 9):
            with self.assertRaises(ValueError):
                Pool(n)
