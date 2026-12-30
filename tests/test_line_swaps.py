"""Automatic bin service through the same inputs as a manual reset and restart."""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hmi"))
from line_plant import Line  # noqa: E402


def step(line, n):
    for _ in range(n):
        line.tick()


class BinService(unittest.TestCase):
    def running(self, pv=1, review=2, **kwargs):
        line = Line(pv=pv, review=review, **kwargs)
        self.addCleanup(line.close)
        step(line, 90)
        line.pulse("I0.0")
        return line

    def full(self, **options):
        line = self.running(**options)
        self.assertTrue(line.feed("item", dict(plc_code=0)))
        step(line, 63)
        self.assertEqual(line.full_bins, "S1")
        return line

    def test_warning_uses_confirmed_count_and_rounds_up(self):
        line = self.running(pv=6)
        for n in range(1, 7):
            self.assertTrue(line.feed("item", dict(plc_code=0)))
            step(line, 62)
            self.assertEqual(line.bin_warnings, {0} if n == 6 else set())
            line.tick()
            self.assertEqual(line.bin_warnings, {0} if n == 5 else set())
        self.assertEqual(
            line.db.execute(
                "SELECT COUNT(*) FROM events WHERE code='B1' AND cleared_ms IS NOT NULL"
            ).fetchone()[0],
            1,
        )

    def test_change_starts_after_drain_and_keeps_partial_bin(self):
        line = self.running()
        self.assertTrue(line.feed("far", dict(plc_code=4)))
        step(line, 50)
        self.assertTrue(line.feed("near", dict(plc_code=0)))
        step(line, 70)
        self.assertFalse(line.ready)
        self.assertEqual(line.full_bins, "S1")
        self.assertIsNone(line.swap_deadline)
        for _ in range(180):
            line.tick()
            if line.alarm:
                break
        self.assertEqual(line.swap_deadline, line.now + 3000)
        self.assertFalse(line.active)
        step(line, 149)
        self.assertFalse(line.can_reset or line.ready)
        self.assertEqual(line.p.C[0].cv, 1)
        line.tick()
        self.assertTrue(line.ready)
        self.assertEqual([c.cv for c in line.p.C], [0, 0, 0, 0, 1])
        self.assertEqual(line.completed, [1, 0, 0, 0, 1])
        self.assertEqual(line.swap_count, 1)
        self.assertTrue(line.feed("next", dict(plc_code=0)))

    def test_manual_wait_is_indefinite_and_needs_new_start(self):
        line = self.full(auto_swap=False)
        step(line, 380)
        self.assertTrue(line.can_reset)
        self.assertEqual(line.full_bins, "S1")
        line.pulse("I0.3")
        self.assertFalse(line.alarm or line.p.M["M0.5"])
        self.assertEqual(line.p.C[0].cv, 0)
        self.assertEqual(line.swap_count, 0)
        line.pulse("I0.0")
        self.assertTrue(line.ready)

    def test_cancel_does_not_rearm(self):
        line = self.full()
        step(line, 90)
        line.set_auto_swap(False)
        line.set_auto_swap(True)
        step(line, 250)
        self.assertTrue(line.alarm and line.full_bins)
        self.assertFalse(line.swap_count or line.p.M["M0.5"])
        self.assertIsNone(line.swap_deadline)

    def test_last_scan_interrupt_prevents_restart_after_release(self):
        for addr in ("I0.1", "I0.2", "I1.2", "I0.4", "I1.3"):
            with self.subTest(addr=addr):
                line = self.full()
                step(line, 149)
                line.p.I[addr] = True
                line.tick()
                line.p.I[addr] = False
                step(line, 180)
                self.assertTrue(line.alarm)
                self.assertFalse(line.swap_count or line.p.M["M0.5"])
                self.assertEqual(line.p.C[0].cv, 1)

    def test_transient_link_or_heartbeat_loss_requires_operator(self):
        for flag in ("link_up", "hb_enabled"):
            with self.subTest(flag=flag):
                line = self.full()
                step(line, 55)
                setattr(line.s, flag, False)
                line.tick()
                setattr(line.s, flag, True)
                step(line, 190)
                self.assertEqual(line.full_bins, "S1")
                self.assertTrue(line.alarm)
                self.assertIsNone(line.swap_deadline)

    def test_fault_during_drain_never_promotes_to_auto_change(self):
        line = self.running()
        self.assertTrue(line.feed("far", dict(plc_code=4)))
        step(line, 50)
        self.assertTrue(line.feed("near", dict(plc_code=0)))
        step(line, 70)
        line.pulse("I0.2")
        step(line, 250)
        self.assertEqual(set(line.alarm_causes), {"E01", "E03"})
        self.assertEqual(line.aborted, 1)
        self.assertFalse(line.swap_count or line.p.M["M0.5"])


class Console(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from line_hmi import Window

        w = self.w = Window(True, backend="icarus")
        w.timer.stop()
        self.addCleanup(w.close)
        step(w.line, 90)
        w.render_state()
        self.assertEqual((w.pv.value(), w.review.value()), (100, 50))
        self.assertEqual((w.line.p.mem["VW90"], w.line.p.mem["VW92"]), (100, 50))
        self.assertTrue(w.swap.isChecked())
        from line_test_source import stub_process

        self.launch = stub_process(self, w)
        w.pv.setValue(1)
        w.review.setValue(1)
        w.capacity()
        w.start.click()
        for _ in range(320):
            w.animate()
            if w.line.swap_deadline:
                break
        w.render_state()
        self.assertTrue(w.line.swap_deadline)
        self.assertFalse(w.reset.isEnabled())
        self.assertTrue(w.stop.isEnabled())

    def test_camera_resumes_only_after_automatic_change(self):
        w = self.w
        self.assertEqual(self.launch.call_count, 1)
        for _ in range(149):
            w.animate()
        self.assertEqual(self.launch.call_count, 1)
        self.assertIsNone(w.job)
        w.animate()
        self.assertEqual(self.launch.call_count, 2)
        w.animate()
        self.assertEqual(w.line.last.id, 2)
        self.assertEqual(w.line.swap_count, 1)

    def test_stop_button_cancels_countdown(self):
        w = self.w
        w.stop.click()
        step(w.line, 180)
        w.render_state()
        self.assertTrue(w.reset.isEnabled())
        self.assertFalse(w.line.swap_count or w.job)

    def test_rtl_failure_cancels_countdown(self):
        w = self.w
        w.failed("test")
        step(w.line, 200)
        self.assertTrue(w.line.alarm)
        self.assertFalse(w.line.swap_count or w.line.p.M["M0.5"])

    def test_switch_to_manual_confirmation_and_back(self):
        w = self.w
        w.swap.click()
        step(w.line, 180)
        w.render_state()
        self.assertTrue(w.reset.isEnabled())
        w.reset.click()
        self.assertFalse(w.line.alarm or w.line.p.M["M0.5"])
        w.swap.click()
        w.start.click()
        self.assertTrue(w.line.ready)
