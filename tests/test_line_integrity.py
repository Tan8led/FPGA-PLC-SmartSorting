"""Boundaries between a completed scan, operator controls and durable history."""

import csv
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hmi"))
from line_plant import Line  # noqa: E402
from line_test_source import stub_process, simulator_output  # noqa: E402


def advance(line, n):
    for _ in range(n):
        line.tick()


def start(path=":memory:"):
    line = Line(path)
    advance(line, 90)
    line.pulse("I0.0")
    return line


class Persistence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "plant.sqlite3"
        self.line = start(self.path)
        self.addCleanup(self.line.close)
        self.other = sqlite3.connect(self.path)
        self.addCleanup(self.other.close)

    def test_locked_entry_never_arms_sensor(self):
        line = self.line
        self.other.execute("BEGIN IMMEDIATE")
        self.assertFalse(line.feed("sample", dict(plc_code=0)))
        self.assertFalse(line.p.I["I0.4"] or line.s.busy or line.ready)
        advance(line, 90)
        self.assertEqual(line.p.C[0].cv, 0)
        self.assertIsNone(line.last)
        self.other.rollback()
        advance(line, 50)
        self.assertTrue(line.feed("sample", dict(plc_code=0)))
        advance(line, 80)
        self.assertEqual(line.completed, [1, 0, 0, 0, 0])
        self.assertEqual(
            line.db.execute("SELECT sample,state FROM parts").fetchall(),
            [("sample", "Completed")],
        )
        self.assertEqual(
            line.db.execute("SELECT code,ms,cleared_ms FROM events").fetchall(),
            [("H03", 1800, 4000)],
        )

    def test_locked_confirmation_and_estop_recover_exactly_once(self):
        line = self.line
        self.assertTrue(line.feed("first", dict(plc_code=0)))
        advance(line, 50)
        self.other.execute("BEGIN IMMEDIATE")
        advance(line, 16)
        self.assertEqual(line.completed[0], line.p.C[0].cv)
        self.assertEqual(line.completed[0], 1)
        self.assertFalse(line.ready)
        self.assertEqual(
            line.db.execute("SELECT state FROM part_history").fetchone(), ("Write pending",)
        )
        line.pulse("I0.2")
        self.assertEqual(line.alarm[0], "E01")
        with self.assertRaises(sqlite3.Error):
            line.export(self.folder)
        self.assertFalse((self.folder / "parts.csv").exists())
        advance(line, 45)
        self.assertTrue(line.can_reset)
        line.pulse("I0.3")
        self.other.rollback()
        advance(line, 55)
        self.assertFalse(line.pending_writes or line.storage_error or line.alarm)
        self.assertEqual(
            line.db.execute("SELECT station,state,finish_ms FROM parts").fetchall(),
            [(1, "Completed", 3060)],
        )
        self.assertEqual(
            line.db.execute(
                "SELECT code,cleared_ms FROM events ORDER BY code"
            ).fetchall(),
            [("E01", 3120 + 900), ("H03", 5000)],
        )

    def test_failed_close_can_be_retried_without_false_abort(self):
        line = self.line
        line.feed("running", dict(plc_code=2))
        advance(line, 30)
        self.other.execute("BEGIN IMMEDIATE")
        with self.assertRaises(sqlite3.Error):
            line.close()
        self.assertEqual((line.aborted, line.last.end), (0, 0))
        self.other.rollback()
        advance(line, 200)
        self.assertEqual(line.completed[2], 1)
        self.assertEqual(
            line.db.execute("SELECT state FROM parts").fetchone(), ("Completed",)
        )

    def test_unfinished_other_session_never_becomes_current_work(self):
        line = self.line
        line.feed("local", dict(plc_code=2))
        another = start(self.path)
        another.feed("other", dict(plc_code=1))
        try:
            line.export(self.folder)
            with (self.folder / "parts.csv").open(
                encoding="utf-8-sig", newline=""
            ) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["state"] for r in rows], ["In transit", "Open in prior session"])
            self.assertFalse(rows[1]["finish_ms"] or rows[1]["station"])
            self.assertEqual(
                another.db.execute(
                    "SELECT sample FROM part_history WHERE state='In transit'"
                ).fetchall(),
                [("other",)],
            )
            advance(another, 130)
        finally:
            another.close()
        self.assertEqual(
            line.db.execute(
                "SELECT state FROM part_history WHERE sample='other'"
            ).fetchone(),
            ("Completed",),
        )

    def test_failed_batch_rolls_back_before_replay(self):
        line = self.line
        self.other.execute("BEGIN IMMEDIATE")
        line.record("A", "first", "")
        line.record("B", "second", "")
        self.other.rollback()
        line.db.execute(
            "CREATE TEMP TRIGGER reject BEFORE INSERT ON events WHEN NEW.code='B' BEGIN SELECT RAISE(ABORT,'test'); END;"
        )
        self.assertFalse(line.flush())
        self.assertEqual(
            line.db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 0
        )
        line.db.execute("DROP TRIGGER reject")
        self.assertTrue(line.flush())
        self.assertEqual(
            line.db.execute("SELECT code FROM events ORDER BY id").fetchall(),
            [("A",), ("B",), ("H03",)],
        )


class Stroke(unittest.TestCase):
    def test_estop_at_each_scan_through_confirmation(self):
        for lane in range(5):
            for offset in range(14):
                with self.subTest(lane=lane, offset=offset):
                    line = start()
                    try:
                        line.speed = 150
                        self.assertTrue(line.feed("stroke", dict(plc_code=lane)))
                        a = line.last
                        for _ in range(180):
                            line.tick()
                            if a.hit:
                                break
                        self.assertTrue(a.hit)
                        advance(line, offset)
                        line.pulse("I0.2")
                        self.assertFalse(any(line.p.Q[f"Q0.{i}"] for i in range(7)))
                        advance(line, 20)
                        self.assertEqual(line.rams[lane], 0)
                        self.assertAlmostEqual(a.push, min(1, offset / 7))
                        confirmed = int(offset == 13)
                        self.assertEqual(sum(line.completed), confirmed)
                        self.assertEqual(line.p.C[lane].cv, confirmed)
                        self.assertEqual(line.aborted, 1 - confirmed)
                        self.assertEqual(
                            line.db.execute(
                                "SELECT state,station FROM parts"
                            ).fetchone(),
                            ("Completed", lane + 1) if confirmed else ("Interrupted", None),
                        )
                    finally:
                        line.close()


class Upstream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from line_hmi import Window

        self.w = w = Window(True, backend="icarus")
        self.addCleanup(w.close)
        w.timer.stop()
        advance(w.line, 90)
        w.render_state()

    def test_failure_inside_submit_does_not_dispatch_replay(self):
        w = self.w
        w.start.click()
        with patch.object(
            w.runner, "submit", side_effect=lambda px, **kw: w.runner.failed.emit("bad")
        ):
            w.animate()
        self.assertFalse(w.auto.isChecked() or w.job or w.line.s.busy)
        self.assertIsNone(w.line.last)
        self.assertEqual(
            w.line.db.execute("SELECT code FROM events").fetchall(), [("H01",)]
        )

    def test_pause_holds_one_physical_item_and_no_extra_inference(self):
        w = self.w
        launch = stub_process(self, w, False)
        w.start.click()
        w.line.pause(True)
        w.animate()
        self.assertIsNone(w.job)
        w.line.pause(False)
        w.animate()
        item = w.job
        w.line.pause(True)
        simulator_output(w)
        for _ in range(100):
            w.animate()
        self.assertIs(w.job, item)
        self.assertIsNotNone(item.result)
        self.assertEqual(launch.call_count, 1)
        self.assertIsNone(w.line.last)
        w.line.pause(False)
        w.animate()
        self.assertEqual(w.line.last.sample, item.path)
        self.assertIsNone(w.job)

    def test_same_image_forces_second_run_even_with_cached_result(self):
        w = self.w
        self.assertFalse(w.runner.use_cache or w.runner.cache or w.runner.warm_paths)
        launch = stub_process(self, w)
        w.start.click()
        w.animate()
        first = w.job
        self.assertFalse(w.runner.cache)
        w.runner.cache[first.key] = first.result
        for _ in range(90):
            w.animate()
            if w.arrivals == 2:
                break
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(w.job.key, first.key)
        self.assertEqual(w.job.result["request_id"], 2)
        self.assertIsNot(w.job.result, first.result)
        self.assertTrue(w.job.result["fresh"])

    def test_change_tab_releases_jog(self):
        w = self.w
        w.tabs.setCurrentIndex(3)
        w.manual.click()
        w.confirm.click()
        w.jog.pressed.emit()
        self.assertTrue(w.line.p.Q["Q0.1"])
        w.tabs.setCurrentIndex(0)
        self.assertFalse(w.line.p.I["I1.3"] or w.line.p.Q["Q0.1"])

    def test_accepted_process_output_goes_to_plant_once(self):
        w = self.w
        stub_process(self, w, False)
        w.start.click()
        w.animate()
        item = w.job
        simulator_output(w)
        w.animate()
        self.assertTrue(w.line.last.result["fresh"])
        self.assertNotIn(item.key, w.runner.cache)
        self.assertEqual(w.line.last.sample, item.path)
        w.done(item.result)
        self.assertIsNone(w.job)
        advance(w.line, 80)
        self.assertEqual(w.line.completed, [1, 0, 0, 0, 0])
