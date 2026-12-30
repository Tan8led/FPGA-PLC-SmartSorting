"""PLC-only checks, in-window interruption and operator console integration."""
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from fpga_inputs import SimulatedSource
from plc_st20_engine import SiemensST20Engine
from rtl_runtime import parse_trace, FIXTURES
from smart_sorting_hmi import QApplication, SmartSortingMainWindow


class Inputs(unittest.TestCase):
    def setUp(self):
        self.p = SiemensST20Engine()
        self.s = SimulatedSource(self.p)
        self.advance(2000)

    def advance(self, ms):
        for _ in range(ms//20):
            self.s.tick()

    def pulse(self, k):
        for v in (True,False):
            self.p.I[k] = v
            self.s.tick(0)

    def test_manual_requires_selection_after_reset_and_bus_change(self):
        p,s = self.p,self.s
        p.I["I1.2"] = True
        s.tick()
        for c in range(5):
            s.code(c)
            p.I["I1.3"] = True
            s.tick()
            self.assertFalse(any(p.Q.values()))
            p.I["I1.3"] = False
            s.tick()
            self.pulse("I0.0")
            self.assertEqual(p.VB12,c)
            p.I["I1.3"] = True
            s.tick()
            self.assertTrue(p.Q[f"Q0.{c+1}"])
            p.I["I1.3"] = False
            s.tick()
        self.pulse("I0.2")
        self.advance(600)
        self.pulse("I0.3")
        s.tick()
        self.assertTrue(p.M["M0.6"])
        p.I["I1.3"] = True
        s.tick()
        self.assertEqual(p.VB12,255)
        self.assertFalse(any(p.Q.values()))

    def test_heartbeat_lost_in_transit(self):
        self.pulse("I0.0")
        self.s.feed(2)
        self.advance(500)
        self.assertTrue(self.p.M["M0.7"])
        self.s.hb_enabled = False
        self.advance(900)
        self.assertTrue(self.p.Q["Q0.7"])
        self.assertFalse(self.p.M["M0.7"])
        self.assertEqual(self.p.trip_network,33)

    def test_inverse_lost_on_fall_without_link_flag(self):
        self.pulse("I0.0")
        self.s.feed(0)
        self.advance(420)
        self.s.code(0)
        self.p.I["I1.0"] = False
        self.p.scan(0)
        self.assertEqual(self.p.trip_network,51)
        self.assertTrue(self.p.Q["Q0.7"])
        self.assertEqual(self.p.VB10,255)

    def test_reject_partial_trace(self):
        text = (FIXTURES/"nailong_0590.txt").read_text("utf8")
        self.assertEqual(len(parse_trace(text)["trace"]),57)
        with self.assertRaises(ValueError):
            parse_trace(text.split("B 46 ")[0])


class Operator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def launch(self,auto=False,db=":memory:"):
        w = SmartSortingMainWindow(automatic=auto,database=db)
        self.addCleanup(w.close)
        w.sim_timer.stop()
        w.fast_forward_ms(2000)
        w.press_start()
        return w

    def test_drop_on_second_phase_does_not_poison_next_start(self):
        w = self.launch()
        for i in (0,1):
            w.feed_golden_sample(i)
            w.fast_forward_ms(440)
            w.btn_drop.setChecked(True)
            w.fast_forward_ms(100)
            w.btn_drop.setChecked(False)
            w.fast_forward_ms(5600)
            w.press_stop()
            w.press_start()
            self.assertTrue(w.plc.Q["Q0.0"])
            self.assertEqual(w.plc.C[i].cv,1)

    def test_link_loss_never_commits_or_starts_cylinder(self):
        w = self.launch()
        for c,t in ((0,400),(1,440),(2,500),(3,540),(4,560)):
            w.feed_golden_sample(c)
            w.fast_forward_ms(t)
            w.btn_disconnect.setChecked(True)
            self.assertTrue(w.plc.Q["Q0.7"])
            self.assertEqual(w.plc.VB10,255)
            w.fast_forward_ms(3500)
            w.btn_disconnect.setChecked(False)
            w.fast_forward_ms(2600)
            w.press_reset()
            w.press_start()
            self.assertTrue(w.plc.Q["Q0.0"])
        self.assertEqual(sum(w.journal.totals),0)
        self.assertEqual(w.journal.errors,5)

    def test_random_queue_and_sqlite(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"test.db"
            w = self.launch(True,f)
            w.fast_forward_ms(20)
            self.assertEqual(len(w.arrivals),936)
            self.assertEqual(len(set(w.arrivals)),936)
            self.assertEqual(len(w.source.trace),57)
            w.fast_forward_ms(6100)
            self.assertEqual(sum(w.journal.totals),1)
            w.btn_estop.setChecked(True)
            w.close()
            self._check_history(f)

    def _check_history(self,f):
        db = sqlite3.connect(f)
        try:
            self.assertEqual(db.execute("SELECT state,duration,target=actual FROM items").fetchall(),
                             [("Done",500,1)])
            self.assertEqual(db.execute("SELECT code FROM faults").fetchall(),[("E02",)])
        finally:
            db.close()

    def test_cancel_live_request(self):
        from rtl_runtime import BIN as ICARUS_BIN

        if not (ICARUS_BIN / "iverilog.exe").is_file():
            self.skipTest("Deprecated Icarus Verilog binary not bundled")
        w = self.launch()
        w.rtl.cache.clear()
        w.feed_golden_sample(0)
        self.assertIsNotNone(w.rtl.process)
        self.assertFalse(w.plc.M["M0.1"])
        w.btn_estop.setChecked(True)
        self.assertIsNone(w.rtl.process)
        self.assertIsNone(w.waiting)
        self.assertFalse(w.source.busy)

    def test_missing_file_stops_without_synthetic_result(self):
        w = self.launch()
        w.process_image(ROOT/"missing_frame_for_test.png")
        self.assertFalse(w.plc.Q["Q0.0"])
        self.assertFalse(w.source.busy)
        self.assertEqual(w.journal.errors,1)
