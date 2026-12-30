"""Regression tests for the actual AWL file with the project's offline scan model."""

import os
import re
import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from plc_st20_engine import SiemensST20Engine


class Controls(unittest.TestCase):
    def setUp(self):
        self.init_running()

    def init_running(self):
        self.p = SiemensST20Engine(bin_pv=5)
        self.elapsed = 0
        self.advance(2000)
        self.pulse("I0.0")
        self.assertTrue(self.p.Q["Q0.0"])

    def scan(self, dt=0):
        self.p.scan(dt)
        q = self.p.Q
        self.assertEqual(q["Q0.0"], q["Q0.6"])
        self.assertLessEqual(sum(q[f"Q0.{k}"] for k in range(1, 6)), 1)
        if q["Q0.7"]:
            self.assertFalse(any(q[f"Q0.{k}"] for k in range(7)))
            self.assertFalse(self.p.M["M0.5"] or self.p.M["M0.6"])

    def advance(self, ms, hb=True):
        self.assertEqual(ms % 20, 0)
        for _ in range(ms // 20):
            self.elapsed += 20
            if hb and self.elapsed % 500 == 0:
                self.p.I["I1.1"] = not self.p.I["I1.1"]
            self.scan(20)

    def pulse(self, *keys):
        for level in [True, False]:
            for k in keys:
                self.p.I[k] = level
            self.scan()

    def acknowledge(self):
        # Emulate the two FPGA purge phases with VALID low.
        self.code(6)
        self.advance(200)
        self.code(7)
        self.advance(300)
        self.pulse("I0.3")
        self.assertFalse(self.p.Q["Q0.7"])
        self.code(4)
        self.scan()

    def code(self, c):
        for bit in range(3):
            self.p.I[f"I0.{5 + bit}"] = bool(c & (1 << bit))

    def strobe(self, code, width=160):
        self.code(code)
        self.p.I["I1.0"] = True
        self.scan()
        self.advance(width)
        self.p.I["I1.0"] = False
        self.scan()

    def item(self, c, delay=0, inv=None):
        self.pulse("I0.4")
        self.advance(delay)
        self.strobe(c)
        self.assertEqual(self.p.VB10, 255)
        self.advance(100)
        self.strobe(c ^ 7 if inv is None else inv)

    def counts(self):
        return [c.cv for c in self.p.C]

    def test_logged_full_rtl_decisions_to_five_coils(self):
        results = (ROOT / "fpga/sim/full/results.txt").read_text("utf8")
        codes = [int(c) for c in re.findall(r"PASS RGB565 .*?code=(\d)", results)]
        self.assertEqual(codes, [0, 1, 2, 3, 4, 4])
        inverses = [int(v) for v in re.findall(r"^inverse=(\d)$", results, re.M)]
        self.assertEqual(inverses, [7, 6, 5, 4, 3, 3])
        for c, inv in zip(codes, inverses):
            before = self.counts()
            self.item(c, 60, inv)
            self.assertEqual(self.p.VB10, c)
            q = f"Q0.{1 + c}"
            self.advance(500 + 1000 * c)
            self.assertFalse(self.p.Q[q])
            for _ in range(25):
                self.advance(20)
                self.assertTrue(self.p.Q[q])
                self.assertEqual(self.counts(), before)
            self.advance(20)
            self.assertFalse(self.p.Q[q])
            before[c] += 1
            self.assertEqual(self.counts(), before)
            self.advance(4520 - 1000 * c)
            self.assertFalse(self.p.M["M0.1"])
            self.assertEqual(self.p.VB10, 255)
        self.assertEqual(self.counts(), [1, 1, 1, 1, 2])

    def test_no_reuse_if_missing_or_1700ms_late(self):
        self.item(0)
        self.advance(6020)
        self.pulse("I0.4")
        self.advance(780)
        self.assertFalse(self.p.Q["Q0.7"])
        self.advance(20)
        self.assertTrue(self.p.Q["Q0.7"])
        self.advance(900)
        self.code(3)
        self.pulse("I1.0")
        self.advance(4200)
        self.assertEqual(self.counts(), [1, 0, 0, 0, 0])
        self.assertEqual(self.p.VB10, 255)
        self.assertTrue(self.p.Q["Q0.7"])

    def test_invalid_codes_after_valid_item(self):
        for c in (5, 6, 7):
            self.item(0)
            self.advance(6020)
            self.item(c)
            self.assertTrue(self.p.Q["Q0.7"])
            self.assertEqual(self.p.VB10, 255)
            self.acknowledge()
            self.pulse("I0.0")
        self.assertEqual(self.counts(), [3, 0, 0, 0, 0])

    def test_orphan_result(self):
        self.pulse("I1.0")
        self.assertTrue(self.p.M["M3.6"] and self.p.Q["Q0.7"])

    def test_last_valid_tick_and_lock(self):
        self.item(0, 360)
        self.assertEqual(self.p.VB10, 0)
        self.code(3)
        self.advance(900)
        self.assertEqual(self.p.VB10, 0)
        self.pulse("I1.0")
        self.assertTrue(self.p.Q["Q0.7"])
        self.advance(4320)
        self.assertEqual(self.counts(), [1, 0, 0, 0, 0])

    def test_timeout_wins_at_800ms(self):
        self.pulse("I0.4")
        self.advance(780)
        self.p.I["I1.0"] = True
        self.advance(20)
        self.assertTrue(self.p.Q["Q0.7"])

    def test_busy_overlap_at_500ms(self):
        self.item(4)
        self.advance(80)
        self.item(1)
        self.assertTrue(self.p.Q["Q0.7"])
        self.advance(5600)
        self.assertEqual(sum(self.counts()), 0)

    def test_full_after_complete_push_reset_preserves_other_bins(self):
        self.item(1)
        self.advance(6020)
        for _ in range(4):
            self.item(0)
            self.advance(6020)
        self.item(0)
        self.advance(560)
        for _ in range(25):
            self.advance(20)
            self.assertTrue(self.p.Q["Q0.1"])
            self.assertEqual(self.p.C[0].cv, 4)
        self.advance(20)
        self.assertEqual(self.p.C[0].cv, 5)
        self.assertTrue(self.p.Q["Q0.7"])
        self.p.I["I1.2"] = True
        self.pulse("I1.3")
        self.assertFalse(self.p.M["M0.6"])
        self.acknowledge()
        self.assertEqual(self.counts(), [0, 1, 0, 0, 0])
        self.assertFalse(any(self.p.Q.values()))

    def test_interrupt_mid_stroke(self):
        for addr in ("I0.1", "I0.2", "I1.2"):
            self.item(0)
            self.advance(780)
            self.assertTrue(self.p.Q["Q0.1"])
            self.pulse(addr)
            self.advance(400)
            self.assertTrue(self.p.Q["Q0.7"])
            self.assertEqual(sum(self.counts()), 0)
            self.acknowledge()
            self.assertFalse(self.p.Q["Q0.0"])
            self.pulse("I0.0")

    def test_watchdog_active_cause_dominates_held_reset(self):
        for level in [True, False]:
            self.p.I["I1.1"] = level
            self.p.I["I0.3"] = True
            self.advance(3000, hb=False)
            self.assertTrue(self.p.Q["Q0.7"])
            self.p.I["I1.1"] = not level
            self.scan()
            self.assertTrue(self.p.Q["Q0.7"])
            self.p.I["I0.3"] = False
            self.scan()
            self.advance(2200)
            self.acknowledge()
            self.assertFalse(any(self.p.Q.values()))
            self.pulse("I0.0")
            self.assertTrue(self.p.Q["Q0.0"])

    def test_jog_no_retarget_no_restart(self):
        self.p.I["I1.2"] = True
        self.scan()
        self.code(3)
        self.pulse("I0.0")
        self.p.I["I1.3"] = True
        self.scan()
        self.code(2)
        self.scan()
        self.assertTrue(self.p.Q["Q0.4"])
        self.pulse("I0.2")
        self.pulse("I0.3")
        self.assertTrue(self.p.Q["Q0.7"])
        self.p.I["I1.3"] = False
        self.scan()
        self.acknowledge()
        self.assertFalse(any(self.p.Q.values()))
        self.code(2)  # purge handshake replaced the old manual code
        self.pulse("I0.0")
        self.p.I["I1.3"] = True
        self.scan()
        self.assertTrue(self.p.Q["Q0.3"])
        self.pulse("I0.1")
        self.assertFalse(any(self.p.Q.values()))
        self.advance(3020, hb=False)
        self.assertTrue(self.p.Q["Q0.7"])
        self.assertEqual(sum(self.counts()), 0)

    def test_no_reset_by_glitch_or_high_ack_only(self):
        self.advance(3020, hb=False)
        self.p.I["I1.1"] = True
        self.advance(20, hb=False)
        self.p.I["I1.1"] = False
        self.code(6)
        self.advance(200, hb=False)
        self.code(7)
        self.advance(320, hb=False)
        self.assertTrue(self.p.T40.q)
        self.pulse("I0.3")
        self.pulse("I0.0")
        self.assertTrue(self.p.Q["Q0.7"])
        self.advance(2400)
        self.acknowledge()
        self.pulse("I0.2")
        self.code(7)
        self.advance(800)
        self.pulse("I0.3")
        self.assertTrue(self.p.Q["Q0.7"])

    def test_wrong_heartbeat_rate_without_stuck_level(self):
        for _ in range(34):
            self.advance(100, hb=False)
            self.p.I["I1.1"] = not self.p.I["I1.1"]
            self.scan()
        self.assertTrue(self.p.Q["Q0.7"] and self.p.T44.q)
        self.assertFalse(self.p.T38.q or self.p.T39.q)
        self.code(6)
        self.advance(200, hb=False)
        self.code(7)
        self.advance(300, hb=False)
        for n in range(1, 4):
            self.p.I["I1.1"] = not self.p.I["I1.1"]
            self.scan()
            self.assertEqual(self.p.hb_ok.cv, n)
            self.pulse("I0.3")
            self.assertEqual(self.p.Q["Q0.7"], n < 3)
            if n < 3:
                self.advance(500, hb=False)
        self.assertFalse(self.p.Q["Q0.0"])

    def test_stuck_inputs(self):
        self.p.I["I0.4"] = True
        self.scan()
        self.strobe(0)
        self.advance(100)
        self.strobe(7)
        self.advance(160)
        self.assertFalse(self.p.Q["Q0.7"])
        self.advance(20)
        self.assertTrue(self.p.Q["Q0.7"])
        self.p.I["I0.4"] = False
        self.acknowledge()
        self.pulse("I0.0")
        self.pulse("I0.4")
        self.p.I["I1.0"] = True
        self.scan()
        self.advance(500)
        self.assertTrue(self.p.Q["Q0.7"] and self.p.T42.q)
        self.assertFalse(sum(self.counts()))
        self.p.I["I1.0"] = False
        self.acknowledge()

    def test_old_result_cannot_cross_reset(self):
        from fpga_inputs import SimulatedSource

        src = SimulatedSource(self.p)

        def wait(t):
            for _ in range(t // 20):
                src.tick()

        self.assertTrue(src.feed(0, 1700))
        wait(900)
        self.pulse("I0.3")
        wait(100)
        self.pulse("I0.0")
        wait(200)
        self.assertFalse(src.feed(3, 340))
        self.assertTrue(self.p.Q["Q0.7"])
        wait(120)
        self.assertIsNone(src.pending)
        self.pulse("I0.3")
        src.tick()
        self.pulse("I0.0")
        self.assertTrue(src.feed(3, 340))
        wait(1000)
        self.assertEqual(self.p.VB10, 3)
        self.assertFalse(self.p.Q["Q0.1"])
        wait(3500)
        self.assertEqual(self.counts(), [0, 0, 0, 1, 0])

    def test_all_window_edges(self):
        for c in range(5):
            for delay in range(0, 821, 20):
                self.init_running()
                self.p.I["I0.4"] = True
                on = []
                for t in range(0, 6040, 20):
                    u = t - delay
                    self.code(c if u < 210 else c ^ 7)
                    self.p.I["I0.4"] = t < 260
                    self.p.I["I1.0"] = 0 <= u < 160 or 260 <= u < 420
                    self.advance(20) if t else self.scan()
                    if u < 420:
                        self.assertEqual(self.p.VB10, 255)
                    on.extend((t, k) for k in range(5) if self.p.Q[f"Q0.{k + 1}"])
                good = delay + 420 < 800
                self.assertEqual(
                    on,
                    [(t, c) for t in range((c + 1) * 1000, (c + 1) * 1000 + 500, 20)]
                    if good
                    else [],
                )
                self.assertEqual(sum(self.counts()), int(good))
                self.assertEqual(self.p.Q["Q0.7"], not good)

    def assert_blocked(self):
        self.assertTrue(self.p.Q["Q0.7"])
        self.assertEqual(self.p.VB10, 255)
        self.assertEqual(sum(self.counts()), 0)
        self.assertFalse(any(self.p.Q[f"Q0.{i}"] for i in range(6)))

    def test_all_stuck_class_wires(self):
        for c in range(5):
            for bit in [1, 2, 4]:
                for level in [0, bit]:
                    self.init_running()
                    self.item((c & ~bit) | level, 40, ((c ^ 7) & ~bit) | level)
                    self.assert_blocked()

    def test_spike_then_real_result(self):
        self.pulse("I0.4")
        self.advance(40)
        self.strobe(0, 20)
        self.assert_blocked()
        self.advance(140)
        self.strobe(4, 240)
        self.advance(5600)
        self.assert_blocked()

    def test_change_during_either_high(self):
        for phase in [0, 1]:
            for offset in range(20, 160, 20):
                self.init_running()
                self.pulse("I0.4")
                if phase:
                    self.strobe(0)
                    self.advance(100)
                self.code(7 if phase else 0)
                self.p.I["I1.0"] = True
                self.advance(offset)
                self.code(3 if phase else 4)
                self.advance(20)
                self.assert_blocked()

    def test_width_gap_and_missing_inverse(self):
        for a, gap, b in [
            (80, 100, 160),
            (220, 100, 160),
            (160, 20, 160),
            (160, 160, 160),
            (160, 100, 20),
            (160, 100, 220),
            (160, 100, 0),
        ]:
            self.init_running()
            self.pulse("I0.4")
            self.strobe(0, a)
            self.advance(gap)
            if b:
                self.strobe(7, b)
            self.advance(800)
            self.assert_blocked()

    def test_late_stuck_either_phase_no_partial_push(self):
        for phase in [0, 1]:
            self.init_running()
            self.pulse("I0.4")
            if phase:
                self.advance(500)
                self.strobe(0)
                self.advance(100)
            else:
                self.advance(760)
            self.code(7 if phase else 0)
            self.p.I["I1.0"] = True
            self.scan()
            for _ in range(265):
                self.advance(20)
                self.assertFalse(any(self.p.Q[f"Q0.{i}"] for i in range(1, 6)))
            self.assert_blocked()

    def test_entire_code_space(self):
        for raw in range(8):
            for inv in range(8):
                self.init_running()
                self.item(raw, 40, inv)
                if raw < 5 and raw ^ inv == 7:
                    self.assertEqual(self.p.VB10, raw)
                    self.assertFalse(self.p.Q["Q0.7"])
                else:
                    self.assert_blocked()


class Hmi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        import smart_sorting_hmi as ui

        cls.app = ui.QApplication.instance() or ui.QApplication([])
        cls.ui = ui

    def setUp(self):
        self.win = self.ui.SmartSortingMainWindow()
        self.win.sim_timer.stop()
        self.win.fast_forward_ms(1600)
        self.win.press_start()
        self.addCleanup(self.win.close)

    def test_repeat_feed_does_not_rewind(self):
        w = self.win
        w.feed_golden_sample(4)
        w.fast_forward_ms(100)
        w.feed_golden_sample(1)
        self.assertEqual(w.plc.T37.et_ms, 100)
        self.assertEqual(w.plc.VB10, 255)
        self.assertEqual(w.plc.VB11, 4)
        w.fast_forward_ms(5000)
        self.assertTrue(w.plc.Q["Q0.5"])

    def test_direct_reject_below_threshold(self):
        w = self.win
        w.process_image(ROOT / "dataset/splits_10cls/test/nailong/nailong_0716.jpg")
        txt = w.lbl_fpga_decision.text()
        self.assertIn("Foreign object detected", txt)
        self.assertIn("11293", txt)
        self.assertNotIn("≥", txt)

    def test_class_station_mapping(self):
        d = ROOT / "model/cnn5_int8"
        rows = json.loads((d / "splits_5cls.json").read_text("utf8"))
        classes = json.loads((d / "classes_5.json").read_text("utf8"))
        self.assertEqual(sum(r["split"] == "test" for r in rows), 937)
        for r in rows:
            c = r["class_id"]
            for k in ("plc_lane", "station_name", "plc_output", "class_name"):
                self.assertEqual(r[k], classes[c][k])
            self.assertTrue(r["plc_lane"].startswith(f"lane{c + 1}_"))
            self.assertEqual(r["plc_output"], self.ui.STATIONS[c]["q"])

    def test_frozen_animation(self):
        w = self.win
        w.feed_golden_sample(0)
        w.fast_forward_ms(1040)
        where = w.canvas.item_y_drop
        w.btn_estop.setChecked(True)
        w.fast_forward_ms(600)
        self.assertTrue(w.canvas.item_interrupted)
        self.assertEqual(w.canvas.item_y_drop, where)
        self.assertLess(where, 1)
        self.assertEqual(w.plc.C[0].cv, 0)

    def test_no_classification_when_link_down(self):
        w = self.win
        w.btn_disconnect.setChecked(True)
        w.feed_golden_sample(0)
        w.fast_forward_ms(1520)
        self.assertTrue(w.plc.Q["Q0.7"])
        self.assertEqual(w.plc.C[0].cv, 0)
        self.assertFalse(w.plc.T40.q)
        w.press_reset()
        self.assertTrue(w.plc.Q["Q0.7"])
