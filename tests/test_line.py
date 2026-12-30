import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line  # noqa: E402
from line_test_source import stub_process  # noqa: E402


class Motion(unittest.TestCase):
    def setUp(self):
        self.line = Line(pv=999, review=999)
        self.addCleanup(self.line.close)
        self.p = self.line.p
        self.step(90)
        self.line.pulse("I0.0")
        self.assertTrue(self.line.ready)

    def step(self, n):
        for _ in range(n):
            self.line.tick()

    def feed(self, c):
        self.assertTrue(self.line.feed(str(c), dict(plc_code=c)))

    def test_overtake(self):
        self.feed(4)
        self.step(50)
        self.feed(1)
        self.step(115)
        self.assertEqual(self.line.completed, [0, 1, 0, 0, 0])
        self.step(120)
        self.assertEqual(self.line.completed, [0, 1, 0, 0, 1])

    def test_five_concurrent(self):
        for c in reversed(range(5)):
            self.feed(c)
            self.step(50)
        self.assertTrue(all(self.p.Q[f"Q0.{j}"] for j in range(1, 6)))
        self.assertFalse(self.p.Q["Q0.0"])
        self.step(12)
        self.assertEqual(sum(self.line.completed), 0)
        self.step(1)
        self.assertEqual(self.line.completed, [1] * 5)
        self.assertEqual(self.line.trend, [[(140, 120)]] * 5)

    def test_pitch_and_slots(self):
        self.line.speed = 50
        for _ in range(5):
            self.feed(4)
            self.step(94)
            self.assertFalse(self.line.ready)
            self.step(1)
        self.feed(4)
        self.step(24)
        self.assertEqual(len(self.line.slots), 6)
        self.assertFalse(self.p.M["M14.4"])
        self.assertFalse(self.line.feed("extra", dict(plc_code=0)))
        self.step(650)
        self.assertEqual(self.line.completed, [0, 0, 0, 0, 6])

    def test_reserve_then_drain(self):
        self.line.pulse("I0.1")
        self.assertTrue(self.p.set_counter_presets(1, 2))
        self.line.pulse("I0.0")
        self.feed(4)
        self.step(50)
        self.feed(0)
        self.step(70)
        self.assertFalse(self.line.ready)
        self.assertTrue(self.p.M["M14.6"])
        self.assertFalse(self.line.alarm)
        self.step(165)
        self.assertEqual(self.line.alarm[0], "E03")
        self.assertEqual(self.line.completed, [1, 0, 0, 0, 1])
        self.step(32)
        self.line.pulse("I0.3")
        self.assertFalse(self.line.alarm)
        self.assertEqual([c.cv for c in self.p.C], [0, 0, 0, 0, 1])
        self.assertEqual(self.p.mem["VW100"], 0)
        self.assertEqual(self.p.mem["VW108"], 1)

    def test_pause_and_resume(self):
        self.feed(1)
        self.step(35)
        self.line.pause(True)
        self.step(350)
        self.assertFalse(self.line.alarm)
        self.assertEqual(self.line.active[0].pos, 700)
        self.line.speed = 150
        self.line.pause(False)
        self.step(60)
        self.assertEqual(self.line.completed[1], 1)

    def test_late_frame_before_first_station(self):
        self.feed(0)
        self.line.s.pending = (0, 7, -340)
        self.line.speed = 150
        self.step(100)
        self.assertEqual(self.line.alarm[0], "E11")
        self.assertEqual(self.line.frozen[0].pos, 960)
        self.assertEqual(sum(self.line.completed), 0)

    def test_stall_then_recover(self):
        self.feed(3)
        self.step(50)
        self.feed(0)
        self.line.jam = True
        self.step(29)
        self.assertFalse(self.line.alarm)
        self.step(1)
        self.assertEqual(self.line.alarm[0], "E04")
        self.assertEqual(self.line.aborted, 2)
        self.line.jam = False
        self.step(40)
        self.line.pulse("I0.3")
        self.line.pulse("I0.0")
        self.feed(1)
        self.step(350)
        self.assertEqual(self.line.completed, [0, 1, 0, 0, 0])
        with tempfile.TemporaryDirectory() as d:
            self.line.export(d)
            for table, n in [("parts", 4), ("events", 2)]:
                with open(Path(d, table + ".csv"), encoding="utf-8-sig") as f:
                    self.assertEqual(len(list(csv.reader(f))), n)

    def test_encoder_range(self):
        self.line.jump = True
        self.step(1)
        self.assertEqual(self.line.alarm[0], "E05")

    def test_no_count_on_incomplete_return(self):
        self.line.stick_in.add(2)
        self.feed(2)
        self.step(200)
        self.assertEqual(self.line.alarm[0], "R3")
        self.assertEqual(self.p.C[2].cv, 0)
        self.step(45)
        self.line.pulse("I0.3")
        self.assertTrue(self.line.alarm)
        self.line.stick_in.clear()
        self.step(10)
        self.line.pulse("I0.3")
        self.assertFalse(self.line.alarm)

    def test_no_count_on_stuck_extension(self):
        self.line.stick_out.add(1)
        self.feed(1)
        self.step(140)
        self.assertEqual(self.line.alarm[0], "X2")
        self.assertFalse(self.p.Q["Q0.2"])
        self.assertEqual(self.p.C[1].cv, 0)

    def test_trend_and_service(self):
        self.line.aging.add(0)
        for i in range(6):
            self.feed(0)
            self.step(100)
            self.assertEqual(0 in self.line.warn, i >= 4)
        self.assertFalse(self.line.service(0))
        self.line.pulse("I0.1")
        self.assertTrue(self.line.service(0))
        self.assertFalse(self.line.warn)
        self.assertEqual(self.line.wear[0], 0)

    def test_loss_of_link(self):
        self.feed(4)
        self.step(80)
        self.line.s.link_up = False
        self.step(1)
        self.assertEqual(self.line.alarm[0], "E02")
        self.assertFalse(self.p.Q["Q0.0"])

    def test_drop_frame(self):
        self.line.s.drop_result = True
        self.feed(1)
        self.step(45)
        self.assertEqual(self.line.alarm[0], "E07")

    def test_heartbeat_freeze(self):
        self.feed(4)
        self.step(70)
        self.line.s.hb_enabled = False
        self.step(45)
        self.assertEqual(self.line.alarm[0], "E02")

    def test_estop_on_return(self):
        self.feed(0)
        self.step(58)
        self.p.I["I0.2"] = True
        self.step(1)
        self.assertEqual(self.line.alarm[0], "E01")
        self.assertEqual(self.p.C[0].cv, 0)
        self.assertFalse(any(self.p.Q[f"Q0.{i}"] for i in range(7)))

    def test_random_250(self):
        rng = random.Random(85)
        line = self.line
        n = peak = 0
        for tick in range(16000):
            if tick % 11 == 0:
                line.speed = rng.randint(50, 150)
            if line.ready and n < 250:
                self.feed(rng.randrange(5))
                n += 1
            line.tick()
            peak = max(peak, len(line.active))
            self.assertFalse(line.alarm)
            for a in line.active:
                self.assertEqual(a.pos, line.distance - a.entry)
            if n == 250 and not line.active:
                break
        self.assertEqual(peak, 6)
        self.assertEqual(sum(line.completed), 250)
        self.assertEqual([c.cv for c in self.p.C], line.completed)
        rows = line.db.execute("SELECT expected,station,pos_mm FROM parts").fetchall()
        self.assertEqual(len(rows), 250)
        for expected, actual, pos in rows:
            self.assertEqual(actual, expected)
            self.assertTrue(0 <= pos - 100 * actual < 3)


class Console(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from line_hmi import Window

        self.w = w = Window(True, backend="icarus")
        self.addCleanup(w.close)
        w.timer.stop()
        self.line = w.line
        for _ in range(90):
            self.line.tick()
        w.render_state()

    def test_repeated_inference_and_emergency(self):
        w = self.w
        calls = stub_process(self, w)
        w.start.click()
        for _ in range(850):
            w.animate()
        self.assertFalse(self.line.alarm)
        self.assertGreaterEqual(sum(self.line.completed), 8)
        self.assertGreaterEqual(calls.call_count, 8)
        self.assertEqual(calls.call_count, w.arrivals)
        self.assertGreater(len(self.line.active), 0)
        w.estop.click()
        w.animate()
        self.assertIsNone(w.job)
        self.assertEqual(self.line.alarm[0], "E01")
        w.estop.click()
        for _ in range(40):
            w.animate()
        w.reset.click()
        self.assertFalse(self.line.alarm)
        self.assertFalse(self.line.active)

    def test_manual_and_halt(self):
        w = self.w
        w.manual.click()
        w.choose.setCurrentIndex(3)
        w.render_state()
        w.confirm.click()
        w.render_state()
        w.jog.pressed.emit()
        for _ in range(10):
            w.animate()
        self.assertTrue(self.line.p.sensors["V22.3"])
        w.jog.released.emit()
        for _ in range(10):
            w.animate()
        self.assertTrue(self.line.p.sensors["V23.3"])
        self.assertFalse(sum(self.line.completed))

    def test_waiting_no_synthetic_result(self):
        w = self.w
        calls = stub_process(self, w, False)
        w.start.click()
        for _ in range(120):
            w.animate()
        self.assertEqual(calls.call_count, 1)
        self.assertIsNone(w.job.result)
        self.assertFalse(self.line.s.busy or self.line.last)

    def test_halt_isolates_old_inference_even_for_same_image(self):
        w = self.w
        stub_process(self, w, False)
        w.start.click()
        w.animate()
        old = w.job
        w.stop.click()
        self.assertIsNone(w.job)
        self.assertFalse(w.line.alarm)
        w.start.click()
        w.animate()
        self.assertEqual(w.job.key, old.key)
        self.assertNotEqual(w.job.number, old.number)
        w.done(dict(request_id=old.number, pixel_key=old.key, fresh=True))
        self.assertIsNone(w.job.result)
        self.assertIsNone(w.line.last)

    def test_feedback_and_history_tabs(self):
        w = self.w
        stub_process(self, w)
        w.start.click()
        for _ in range(400):
            w.animate()
        for tab in (1, 2, 3):
            w.tabs.setCurrentIndex(tab)
            w.render_state()
        self.assertTrue(w.log.rowCount())
        self.assertEqual(w.maint.rowCount(), 5)
        self.assertEqual(len(w.bus.trace), 57)
        self.assertEqual(w.io.rowCount(), 12)
