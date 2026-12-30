"""Regression tests for offline 269-network line, HMI controls and Icarus frames."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line  # noqa: E402
from rtl_runtime import RtlRunner, FIXTURES, parse_trace  # noqa: E402


class Interlocks(unittest.TestCase):
    def setUp(self):
        self.line = Line()
        self.addCleanup(self.line.close)
        self.p = self.line.p
        self.step(90)

    def step(self, n):
        for _ in range(n):
            self.line.tick()

    def test_invalid_delta_does_not_change_rx_or_slots(self):
        line = self.line
        line.pulse("I0.0")
        self.assertTrue(line.feed("first", dict(plc_code=4)))
        self.step(51)
        self.assertTrue(line.feed("second", dict(plc_code=1)))
        self.step(10)
        before = [(a.id, a.pos) for a in line.active]
        pitch = self.p.mem["VW32"]
        line.jump = True
        self.step(1)
        self.assertEqual(line.alarm[0], "E05")
        self.assertEqual([(a.id, a.pos) for a in line.frozen], before)
        self.assertEqual(self.p.mem["VW32"], pitch)
        self.assertFalse(any(self.p.Q[f"Q0.{i}"] for i in range(7)))
        for ident, pos in before:
            self.assertEqual(
                line.db.execute(
                    "SELECT pos_mm,state FROM parts WHERE id=?", (ident,)
                ).fetchone(),
                (pos / 10, "Interrupted"),
            )

    def test_post_fault_heartbeat_required(self):
        self.line.pulse("I0.0")
        self.step(10)
        self.line.pulse("I0.2")
        self.line.s.hb_enabled = False
        self.step(27)
        self.assertTrue(self.p.hb_ok.q and self.p.T40.q)
        self.assertFalse(self.line.can_reset)
        self.line.pulse("I0.3")
        self.assertTrue(self.line.alarm)
        self.line.s.hb_enabled = True
        self.step(122)
        self.assertTrue(self.line.can_reset)
        self.line.pulse("I0.3")
        self.assertFalse(self.line.alarm)
        self.assertFalse(self.p.Q["Q0.0"])

    def test_start_rejects_old_heartbeat(self):
        self.step(10)
        self.line.s.hb_enabled = False
        self.step(26)
        self.assertTrue(self.p.hb_ok.q)
        self.line.pulse("I0.0")
        self.assertFalse(self.p.Q["Q0.0"])

    def test_no_reset_while_stop_is_held(self):
        self.line.pulse("I0.2")
        self.step(35)
        self.p.I["I0.1"] = True
        self.line.pulse("I0.3")
        self.assertTrue(self.line.alarm)
        self.p.I["I0.1"] = False
        self.line.pulse("I0.3")
        self.assertFalse(self.line.alarm)

    def test_no_jog_during_return_or_automatic_restart(self):
        p = self.p
        p.I["I1.2"] = True
        self.line.s.code(0)
        self.line.pulse("I0.0")
        p.I["I1.3"] = True
        self.step(9)
        self.assertTrue(p.Q["Q0.1"])
        p.I["I1.3"] = False
        self.step(1)
        self.line.s.code(1)
        self.line.pulse("I0.0")
        p.I["I1.3"] = True
        self.step(1)
        self.assertGreater(self.line.rams[0], 0)
        self.assertFalse(p.Q["Q0.2"])
        self.step(10)
        self.assertFalse(p.Q["Q0.2"])
        p.I["I1.3"] = False
        self.step(1)
        p.I["I1.3"] = True
        self.step(1)
        self.assertTrue(p.Q["Q0.2"])
        p.I["I0.4"] = True
        self.step(1)
        self.assertFalse(p.Q["Q0.2"])
        self.assertFalse(p.M["M0.6"])


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from line_hmi import Window

        self.w = Window(True, backend="icarus")
        self.addCleanup(self.w.close)
        self.w.timer.stop()
        for _ in range(90):
            self.w.animate()
        self.w.manual.click()

    def test_no_start_after_leaving_manual(self):
        w = self.w
        self.assertTrue(w.confirm.isEnabled())
        w.manual.click()
        self.assertFalse(w.confirm.isEnabled())
        w.confirm.click()
        w.confirm_selection()
        self.assertFalse(w.line.p.M["M0.5"])

    def test_release_jog_emergency_without_mouse_up(self):
        w = self.w
        w.confirm.click()
        w.jog.pressed.emit()
        for _ in range(10):
            w.animate()
        self.assertTrue(w.line.p.Q["Q0.1"])
        w.estop.click()
        self.assertFalse(w.line.p.I["I1.3"])
        w.estop.click()
        for _ in range(40):
            w.animate()
        w.reset.click()
        self.assertFalse(w.line.alarm)
        self.assertFalse(w.jog.isEnabled())

    def test_release_on_deactivation(self):
        from PySide6.QtCore import QEvent

        w = self.w
        w.confirm.click()
        w.jog.pressed.emit()
        self.assertTrue(w.line.p.I["I1.3"])
        self.app.sendEvent(w, QEvent(QEvent.Type.WindowDeactivate))
        self.assertFalse(w.line.p.I["I1.3"])
        self.assertFalse(w.line.p.Q["Q0.1"])

    def test_failed_new_frame_stays_retryable(self):
        w = self.w
        w.manual.click()
        w.start.click()
        path = w.upstream[-1]
        count = len(w.upstream)
        with (
            patch("line_hmi.random.choice", return_value=path),
            patch("line_hmi.preprocess_rgb565", side_effect=OSError("read error")),
        ):
            w.animate()
        self.assertFalse(w.auto.isChecked())
        self.assertIsNone(w.job)
        self.assertEqual(len(w.upstream), count)
        self.assertIn(path, w.upstream)
        self.assertIsNone(w.line.last)


class Frames(unittest.TestCase):
    def test_full_waveform_and_decision_consistency(self):
        text = (FIXTURES / "nailong_0590.txt").read_text("utf8")
        self.assertEqual(parse_trace(text)["plc_code"], 0)
        for a, b in [
            ("B 13 1 0", "B 13 0 0"),
            ("S 1 -56976", "S 1 150000"),
            ("R 0 164169", "R 0 164170"),
            ("R 0 164169 0", "R 0 164169 1"),
            ("B 50 0 7", "B 50 0 0"),
        ]:
            with self.subTest(a=a):
                self.assertIn(a, text)
                with self.assertRaises(ValueError):
                    parse_trace(text.replace(a, b))

    def test_corrupt_index_ignored(self):
        with tempfile.TemporaryDirectory() as d, patch("rtl_runtime.FIXTURES", Path(d)):
            Path(d, "index.json").write_text("{", "utf8")
            r = RtlRunner(None, use_cache=True)
            try:
                self.assertFalse(r.cache)
                self.assertTrue(r.cache_errors)
            finally:
                r.close()


class RepeatedCycles(unittest.TestCase):
    def setUp(self):
        self.line = Line()
        self.addCleanup(self.line.close)
        self.step(90)

    def step(self, n):
        for _ in range(n):
            self.line.tick()

    def feed(self, i):
        self.assertTrue(self.line.feed("part", {"plc_code": i}))

    def test_full_during_drain_then_estop(self):
        line = self.line
        self.assertTrue(line.p.set_counter_presets(1, 2))
        line.pulse("I0.0")
        self.feed(4)
        self.step(50)
        self.feed(0)
        self.step(70)
        self.assertTrue(line.p.C[0].q)
        self.assertFalse(line.alarm)
        self.assertFalse(line.ready)
        line.pulse("I0.2")
        self.step(45)
        self.assertEqual(line.alarm[0], "E01")
        self.assertEqual(line.full_bins, "S1")
        self.assertEqual(set(line.alarm_causes), {"E01", "E03"})
        self.assertEqual(line.aborted, 1)
        self.assertEqual(line.completed, [1, 0, 0, 0, 0])
        self.assertTrue(line.can_reset)
        line.pulse("I0.3")
        self.assertFalse(line.alarm_causes)
        self.assertFalse(line.full_bins)
        self.assertEqual(
            line.db.execute(
                "select code,cleared_ms from events order by id"
            ).fetchall(),
            [("E01", line.now), ("E03", line.now)],
        )
        line.pulse("I0.0")
        self.feed(0)
        self.step(70)
        self.assertEqual(line.completed, [2, 0, 0, 0, 0])
        self.assertEqual(line.alarm[0], "E03")
        self.assertEqual(line.faults, 2)

    def test_multiple_trips_one_stop(self):
        line = self.line
        line.pulse("I0.0")
        self.feed(3)
        self.step(30)
        line.jam = True
        self.step(35)
        line.p.I["I0.2"] = True
        self.step(10)
        line.s.link_up = False
        self.step(120)
        self.assertEqual(line.alarm[0], "E04")
        self.assertEqual(line.faults, 1)
        self.assertEqual(line.aborted, 1)
        self.assertEqual(
            line.db.execute("SELECT code FROM events ORDER BY id").fetchall(),
            [("E04",), ("E01",), ("E02",)],
        )
        line.p.I["I0.2"] = False
        line.jam = False
        line.s.link_up = True
        self.step(96)
        self.assertTrue(line.can_reset)
        line.pulse("I0.3")
        self.assertFalse(line.alarm)
        self.assertEqual(
            line.db.execute(
                "SELECT COUNT(*) FROM events WHERE cleared_ms IS NULL"
            ).fetchone()[0],
            0,
        )

    def test_two_actuators_stuck_together(self):
        line = self.line
        line.pulse("I0.0")
        line.stick_out.update([0, 1])
        self.feed(1)
        self.step(50)
        self.feed(0)
        self.step(84)
        self.assertEqual(set(line.alarm_causes), {"X1", "X2"})
        self.assertEqual(line.aborted, 2)
        self.assertEqual(sum(line.completed), 0)
        self.assertEqual(
            line.db.execute("select code,network from events order by id").fetchall(),
            [("X1", 175), ("X2", 181)],
        )

    def test_csv_during_motion_and_return(self):
        line = self.line
        line.pulse("I0.0")
        self.feed(4)
        self.step(50)
        self.feed(0)
        self.step(58)
        self.assertTrue(line.cycles)
        import csv

        with tempfile.TemporaryDirectory() as folder:
            line.export(folder)
            with Path(folder, "parts.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["pos_mm"] for r in rows], ["200.0", "100.0"])
        self.assertEqual(rows[1]["extend_ms"], "140")
        self.assertTrue(
            all(
                r["state"] == "In transit" and not r["station"] and not r["finish_ms"]
                for r in rows
            )
        )
        self.step(210)
        self.assertEqual(line.completed, [1, 0, 0, 0, 1])
        self.assertEqual(
            line.db.execute("select count(*) from parts where state='Completed'").fetchone()[
                0
            ],
            2,
        )
