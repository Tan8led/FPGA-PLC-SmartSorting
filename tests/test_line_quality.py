"""Production defaults, controlled drain and asynchronous fault boundaries."""

import unittest
from pathlib import Path
import sys
import os
import tempfile
import shutil
from unittest.mock import patch
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "hmi")]
from test_parallel import ManualPool  # noqa: E402
from line_hmi import Window, QApplication  # noqa: E402
from line_plant import Line  # noqa: E402
from rtl_runtime import parse_trace, FIXTURES  # noqa: E402
import xsim_pool  # noqa: E402


def wait(step, predicate, limit=1000):
    for _ in range(limit):
        if predicate():
            return
        step()
    raise AssertionError("deadline")


class Quality(unittest.TestCase):
    def setup_line(self, review=10, armed=True):
        line = Line(review=review)
        self.addCleanup(line.close)
        self.assertTrue(line.quality_mode(armed))
        for _ in range(90):
            line.tick()
        line.pulse("I0.0")
        line.speed = 150
        return line

    def send(self, line, *codes):
        for k in codes:
            wait(line.tick, lambda: line.ready)
            self.assertTrue(line.feed("test", dict(plc_code=k)))
            wait(line.tick, lambda: not line.rx)

    def test_hold_and_recovery(self):
        line = self.setup_line(3)
        self.send(line, 4, 4, 4)
        self.assertEqual(list(line.review_ids), [1, 2, 3])
        self.assertTrue(line.p.M["M17.0"] and line.active and not line.alarm)
        self.assertFalse(line.quality_mode(False))
        line.pause(True)
        for _ in range(90):
            line.tick()
        self.assertFalse(line.ready or line.alarm)
        line.pause(False)
        while not line.alarm and line.now < 16000:
            self.assertFalse(line.ready)
            line.tick()
        self.assertEqual(set(line.alarm_causes), {"E03", "E12"})
        self.assertEqual(line.completed, [0, 0, 0, 0, 3])
        self.assertFalse(line.aborted or line.active or line.swap_deadline)
        for _ in range(180):
            line.tick()
        self.assertTrue(line.can_reset)
        self.assertFalse(line.swap_count)
        line.pulse("I0.3")
        self.assertFalse(
            line.alarm
            or line.p.M["M0.5"]
            or line.p.M["M17.0"]
            or line.p.mem["VW110"]
            or line.review_ids
        )
        line.pulse("I0.0")
        self.send(line, 4)
        self.assertEqual(list(line.review_ids), [4])

    def test_clean_swap_does_not_break_streak(self):
        line = self.setup_line(2)
        self.send(line, 4, 4, 4)
        self.assertEqual(line.swap_count, 1)
        wait(line.tick, lambda: line.alarm)
        self.assertEqual(set(line.alarm_causes), {"E12"})
        self.assertEqual(list(line.review_ids), [1, 2, 3])
        self.assertEqual(line.completed[4], 3)
        self.assertEqual(line.p.C[4].cv, 1)

    def test_validate_in_entry_order(self):
        line = self.setup_line()
        self.send(line, 4, 4, 0, 4, 4)
        wait(line.tick, lambda: not line.active)
        self.assertEqual(line.completed, [1, 0, 0, 0, 4])
        self.assertEqual(list(line.review_ids), [4, 5])
        self.assertFalse(line.alarm)
        self.assertEqual(line.p.mem["VW110"], 2)
        self.assertEqual(
            line.db.execute(
                "SELECT id FROM parts ORDER BY finish_ms LIMIT 1"
            ).fetchone()[0],
            3,
        )

    def test_estop_overrides_drain(self):
        line = self.setup_line()
        self.send(line, 4, 4, 4)
        line.p.I["I0.2"] = True
        line.tick()
        self.assertEqual(set(line.alarm_causes), {"E01", "E12"})
        self.assertTrue(line.p.Q["Q0.7"])
        self.assertFalse(any(line.p.Q[f"Q0.{n}"] for n in range(7)))
        self.assertEqual(line.aborted, 3)
        self.assertFalse(line.can_reset)

    def test_bad_frame_not_counted(self):
        line = self.setup_line()
        self.send(line, 4, 4)
        wait(line.tick, lambda: line.ready)
        line.s.drop_result = True
        self.assertTrue(line.feed("lost", dict(plc_code=4)))
        wait(line.tick, lambda: line.alarm)
        self.assertNotIn("E12", line.alarm_causes)
        self.assertEqual(line.p.mem["VW110"], 2)

    def test_optional(self):
        line = self.setup_line(armed=False)
        self.send(line, 4, 4, 4, 4)
        wait(line.tick, lambda: not line.active)
        self.assertFalse(line.alarm or line.p.mem["VW110"])
        self.assertEqual(line.completed[4], 4)


class Six(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.by_lane = {
            r["plc_code"]: r
            for r in [parse_trace(f.read_text("utf8")) for f in FIXTURES.glob("*.txt")]
        }

    def start(self, cap=1, qc=False):
        with (
            patch("line_hmi.StreamRunner", side_effect=AssertionError),
            patch("line_hmi.RtlRunner", side_effect=AssertionError),
        ):
            w = Window(True)
        self.addCleanup(w.close)
        w.timer.stop()
        self.assertEqual((w.bank.count, w.bank.profile), (6, "fast"))
        self.assertTrue(w.line.p.set_counter_presets(cap, cap))
        w.qc.setChecked(qc)
        for _ in range(90):
            w.animate()
        w.start.click()
        self.pool = w.bank.pool = ManualPool()
        w.limit = 6
        wait(w.animate, lambda: w.arrivals == 6)
        return w

    def test_reverse_all_and_preserve_over_swaps(self):
        w = self.start()
        codes = [4, 1, 3, 0, 2, 4]
        for i in range(6, 0, -1):
            self.assertFalse(w.line.active)
            self.pool.complete(i, **self.by_lane[codes[i - 1]])
            w.animate()
        line = w.line
        wait(w.animate, lambda: line.swap_count == 6, 3600)
        self.assertEqual(line.completed, [1, 1, 1, 1, 2])
        self.assertFalse(w.queue or w.discarded or line.aborted)
        for i, (src, a, b) in enumerate(
            line.db.execute("select source,expected,station from parts order by id")
        ):
            self.assertIn(f"#{i + 1}", src)
            self.assertEqual((a, b), (codes[i] + 1,) * 2)

    def test_worker_dies_on_last_swap_scan(self):
        w = self.start()
        line = w.line
        self.pool.complete(1)
        wait(
            w.animate,
            lambda: line.swap_deadline and line.now + 20 == line.swap_deadline,
        )
        self.pool.workers[0].proc.poll = lambda: 1
        w.animate()
        self.assertTrue(line.rtl_failed and line.alarm)
        self.assertFalse(
            w.queue
            or w.bank.inflight
            or w.job
            or line.swap_count
            or line.swap_deadline
            or w.auto.isChecked()
        )
        self.assertEqual(w.discarded, 5)
        wait(w.animate, lambda: line.can_reset)
        w.ack()
        w.auto.setChecked(True)
        w.limit = 7
        w.bank.pool = ManualPool()
        w.start.click()
        wait(w.animate, lambda: w.arrivals == 7)
        w.bank.pool.complete(7)
        wait(w.animate, lambda: line.last.result["request_id"] == 7)
        self.assertFalse(line.rtl_failed)

    def test_drain_invalidates_futures_and_prevents_reentry(self):
        w = self.start(10, True)
        line = w.line
        for n in [4, 2, 1, 3]:
            self.pool.complete(n, **self.by_lane[4])
        wait(w.animate, lambda: line.p.M["M17.0"])
        w.render_state()
        self.assertIn("Draining", w.state.text())
        self.assertIn("Infeed disabled", w.up.text())
        self.assertEqual(w.discarded, 3)
        for n in (5, 6):
            self.pool.complete(n)
        wait(w.animate, lambda: line.alarm)
        self.assertEqual(line.completed[4], 3)
        self.assertEqual(line.last.id, 3)
        self.assertFalse(w.queue or w.bank.inflight)
        self.assertIn("E12", line.alarm_causes)

    def test_bad_non_head_names_its_worker(self):
        w = self.start()
        self.pool.jobs[5][0].set_exception(RuntimeError("exit"))
        w.animate()
        self.assertTrue(w.line.rtl_failed)
        self.assertIn(
            "#5",
            w.line.db.execute("SELECT reason FROM events WHERE code='H01'").fetchone()[
                0
            ],
        )

    def test_wrong_image_after_wait(self):
        w = self.start()
        self.pool.complete(2)
        w.animate()
        w.queue[1].result["pixel_key"] = "wrong"
        self.pool.complete(1)
        wait(w.animate, lambda: w.line.rtl_failed)
        self.assertEqual(w.line.last.id, 1)

    def test_heartbeat_toggle_between_scans(self):
        w = self.start()
        w.inject("hb", True)
        w.inject("hb", False)
        for i in range(1, 7):
            self.pool.complete(i)
        w.animate()
        self.assertFalse(w.queue or w.line.last)
        self.assertEqual(w.discarded, 6)

    def test_storage_failure_no_new_submission(self):
        w = self.start()
        self.pool.complete(1)
        w.animate()
        wait(w.animate, lambda: w.line.ready)
        self.pool.complete(2)
        w.limit = 7
        w.next_arrival = 0
        w.line.db.execute("pragma query_only=1")
        w.animate()
        w.line.db.execute("pragma query_only=0")
        self.assertTrue(w.line.storage_error)
        self.assertEqual(w.arrivals, 6)
        self.assertEqual(w.job.number, 2)


class Guard(unittest.TestCase):
    def test_pixel_echo(self):
        data = (ROOT / "docs/multi/validation/accel/xpr_simulation.txt").read_text(
            "utf8"
        )
        px = np.arange(3136, dtype=np.uint16).reshape(56, 56)
        body = "\n".join(
            s for s in data.splitlines() if s.startswith(("S ", "B ", "R ", "DONE"))
        )
        trace = "FRAME 5\nPIX " + px.astype(">u2").tobytes().hex() + "\n" + body
        self.assertEqual(xsim_pool.decode_reply(trace, 5, px)["plc_code"], 0)
        for f, r in [
            (trace, 4),
            (trace.replace("00010002", "00010003", 1), 5),
            (trace[:-5], 5),
        ]:
            with self.assertRaises(ValueError):
                xsim_pool.decode_reply(f, r, px)

    def test_bad_rom(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            shutil.copytree(xsim_pool.RTL / "fast/mem", t / "fast/mem")
            shutil.copyfile(xsim_pool.RTL / "v4.sha256", t / "v4.sha256")
            (t / "fast/mem/s0w.mem").write_text("00", "ascii")
            with (
                patch.object(xsim_pool, "RTL", t),
                self.assertRaisesRegex(ValueError, "V4"),
            ):
                xsim_pool.compile_snapshot(t, "fast")
