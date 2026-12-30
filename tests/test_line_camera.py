"""Current-item integrity at the camera, process boundary and PLC entrance."""

import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hmi"))
from line_hmi import QApplication, Window  # noqa: E402
from line_test_source import stub_process, simulator_output  # noqa: E402
from rtl_runtime import FIXTURES  # noqa: E402


class Camera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Check that the normal constructor never even tests for an index.
        original = Path.is_file

        def forbid_index(path):
            if path == FIXTURES / "index.json":
                raise AssertionError("camera opened the offline replay index")
            return original(path)

        with patch.object(Path, "is_file", forbid_index):
            self.w = w = Window(True, backend="icarus")
        self.addCleanup(w.close)
        w.timer.stop()
        for _ in range(90):
            w.animate()
        self.assertEqual(len(w.upstream), 937)
        self.assertEqual(len(set(w.upstream)), 937)
        self.assertFalse(w.arrivals or w.runner.cache or w.runner.use_cache)
        w.start.click()

    def test_no_new_image_until_admission_allowed(self):
        w = self.w
        with (
            patch("line_hmi.random.choice", return_value=w.upstream[-1]) as draw,
            patch.object(w.runner, "launch") as launch,
        ):
            w.pause.click()
            for _ in range(12):
                w.animate()
            draw.assert_not_called()
            w.pause.click()
            for _ in range(120):
                w.animate()
            draw.assert_called_once_with(w.upstream)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(w.job.path, w.upstream[-1])
            self.assertFalse(w.line.s.busy or w.line.active)
            self.assertEqual(
                w.line.db.execute("SELECT count(*) FROM parts").fetchone()[0], 0
            )

    def test_reject_wrong_pixels_or_non_live_result(self):
        w = self.w
        stub_process(self, w, False)
        for fresh in (True, False):
            w.animate()
            item = w.job
            w.done(
                dict(
                    fresh=fresh,
                    pixel_key="wrong" if fresh else item.key,
                    request_id=item.number,
                )
            )
            self.assertFalse(w.auto.isChecked() or w.job or w.line.s.busy)
            self.assertTrue(w.line.rtl_failed)
            self.assertIsNone(w.line.last)
            w.auto.setChecked(True)

    def test_pending_result_discarded_by_estop(self):
        w = self.w
        stub_process(self, w, False)
        w.animate()
        w.pause.click()
        simulator_output(w)
        self.assertIsNotNone(w.job.result)
        w.estop.click()
        self.assertIsNone(w.job)
        self.assertIsNone(w.line.last)
        self.assertEqual(w.line.alarm[0], "E01")

    def test_duplicate_callback_cannot_replace_result(self):
        w = self.w
        stub_process(self, w)
        w.animate()
        expected = w.job.result
        w.done(dict(expected, plc_code=3))
        self.assertIs(w.job.result, expected)
        w.animate()
        self.assertIs(w.line.last.result, expected)

    def test_live_processes_start_and_cancel_on_same_known_image(self):
        # Exercise actual compilation, two vvp launches, and process cancellation.
        # Do not wait for convolution here. verify_line_live.py checks a full run.
        from rtl_runtime import BIN as ICARUS_BIN

        if not (ICARUS_BIN / "iverilog.exe").is_file():
            self.skipTest("Deprecated Icarus Verilog binary not bundled")
        w = self.w
        path = next(p for p in w.upstream if p.endswith("/nailong_0590.jpg"))
        first = None
        with patch("line_hmi.random.choice", return_value=path):
            for number in (1, 2):
                w.animate()
                end = time.monotonic() + 20
                while time.monotonic() < end:
                    self.app.processEvents()
                    process = w.runner.process
                    if process and w.runner.compiled and process.processId() > 0:
                        break
                    self.assertFalse(w.error, w.error)
                    time.sleep(0.01)
                else:
                    self.fail("Icarus did not start")
                self.assertEqual(Path(process.program()).stem, "vvp")
                self.assertEqual(w.job.number, number)
                if first is not None:
                    self.assertIsNot(first, process)
                first = process
                self.assertEqual(
                    len((w.runner.directory / "frame.mem").read_text().split()), 3136
                )
                self.assertFalse(w.line.s.busy or w.line.last or w.job.result)
                w.auto.setChecked(False)
                self.assertIsNone(w.job)
                self.assertIsNone(w.runner.process)
                self.assertFalse(w.error or w.line.last)
                w.auto.setChecked(True)
