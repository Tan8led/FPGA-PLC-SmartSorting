"""Dual warehouse, batch dispatch, feedback and display regressions."""

from pathlib import Path
import unittest
import sys
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin import TwinLine, SLOTS, LOT  # noqa:E402
from twin_hmi import TwinWindow  # noqa:E402
from PySide6.QtWidgets import QApplication  # noqa:E402
from test_parallel import ManualPool  # noqa:E402


class TwinControl(unittest.TestCase):
    def setUp(self):
        self.f = f = TwinLine()
        self.addCleanup(f.close)
        for i in range(90):
            f.tick()

    def run_to(self, fn, limit=6000):
        f = self.f
        for k in range(limit):
            if fn():
                break
            f.tick()
            if k % 100 == 0:
                self.assertTrue(f.audit())
        else:
            self.fail((f.now, f.alarm, f.hopper, f.table, f.cars))
        self.assertTrue(f.audit())

    def test_inventory(self):
        f = self.f
        self.assertEqual((f.raw.count, len(f.stock())), (28, 24))
        self.assertEqual((len(f.raw.rack), len(f.rack), f.capacity_slots), (40, 40, 40))
        self.assertFalse(f.resize(5, 80))
        self.assertTrue(f.resize(5, SLOTS))
        self.assertEqual(sum(f.completed), 0)
        self.assertEqual(f.db.execute("select count(*) from parts").fetchone()[0], 0)
        self.assertTrue(f.audit())
        f.pulse("I0.0")
        self.run_to(lambda: f.saved)
        self.assertFalse(f.resize(1, SLOTS))
        self.assertEqual(len(f.plcs), 6)
        self.assertEqual(len(f.cars), 5)

    def test_both_trucks(self):
        f = self.f
        f.pulse("I0.0")
        self.run_to(
            lambda: (
                f.delivery and f.delivery_ms == 0 and f.trucks[0] and f.trucks[0].docked
            ),
            150,
        )
        self.assertEqual(f.delivery, 8)
        self.assertEqual(sum(f.trucks[0].need), 6)
        self.run_to(
            lambda: (
                f.shipped
                and f.empties
                and not f.topup
                and not f.raw.job
                and not any(f.raw.infeed)
                and not any(c.task for c in f.cars)
            )
        )
        self.assertEqual(len(f.shipped[0].cargo), 6)
        self.assertEqual(len(f.hopper), 12)
        self.assertEqual(f.raw.count, 36)
        self.assertEqual(len(f.stock()), 18)
        self.assertEqual(sum(f.completed), 0)

    def test_crane_handoffs(self):
        from campus import Campus

        f = self.f
        f.pulse("I0.0")
        seen = set()
        for _ in range(1900):
            for machine in (f, f.raw):
                j = machine.job
                if not j:
                    continue
                col, y, z = machine.xyz
                cx, fy, level = Campus.fork_pose(0, machine.xyz)
                q = f.plcs[2 if machine is f else 4].Q
                if q["Q0.3"] or q["Q0.4"]:
                    at_port = j.putaway == q["Q0.3"]
                    self.assertEqual(z, -1 if at_port else 1)
                    self.assertTrue(j.picked)
                    self.assertEqual(j.placed, q["Q0.4"])
                if z == 1:
                    self.assertEqual(
                        (cx, fy, level),
                        (18 + 36 * (j.rack % 8), 40, 32 + 22 * (j.rack // 8)),
                    )
                if z == -1:
                    self.assertEqual(
                        (cx, fy, level),
                        ((18 if j.putaway else 234) + 36 * j.port, 132, 10),
                    )
                if abs(z) == 1:
                    seen.add((machine is f, j.putaway, z))
                if z:
                    self.assertFalse(f.plcs[2 if machine is f else 4].Q["Q0.0"])
            f.tick()
        for kind in [(True, False), (False, False), (False, True)]:
            for direction in (-1, 1):
                self.assertIn((*kind, direction), seen)

    def test_freeze_mid_pickup(self):
        f = self.f
        f.pulse("I0.0")
        self.run_to(
            lambda: any(c.handling >= 160 and not c.task.loaded for c in f.cars)
        )
        car = next(c for c in f.cars if c.handling >= 160 and not c.task.loaded)
        trip = car.task
        before = (car.handling, car.xy, car.goal)
        f.fault_car(car.id, True)
        for _ in range(50):
            f.tick()
        self.assertIs(car.task, trip)
        self.assertEqual((car.handling, car.xy, car.goal), before)
        self.assertFalse(trip.loaded)
        f.fault_car(car.id, False)
        self.run_to(lambda: trip.loaded)
        self.assertIn((trip.token, False), f.acked)
        self.run_to(lambda: (trip.token, True) in f.acked)

    def test_failed_tipper_and_stop(self):
        f = self.f
        f.pulse("I0.0")
        self.run_to(lambda: f.tilt > 0.3)
        pos = f.tilt
        f.feeder_fault = True
        for i in range(60):
            f.tick()
        self.assertEqual(pos, f.tilt)
        self.assertFalse(any(f.plcs[5].Q.values()))
        f.feeder_fault = False
        f.p.I["I0.2"] = True
        f.tick(0)
        for i in range(25):
            f.tick()
        self.assertEqual(pos, f.tilt)
        self.assertFalse(f.permitted)
        self.assertFalse(f.hopper)
        self.assertTrue(f.audit())

    def test_links_frozen_and_resumed(self):
        f = self.f
        f.pulse("I0.0")
        self.run_to(lambda: bool(f.raw.job and f.raw.xyz[2]))
        for i in (4, 5):
            f.change_link(i, False)
            self.assertFalse(f.permitted)
            before = f.raw.xyz.copy()
            for j in range(20):
                f.tick()
            self.assertEqual(before, f.raw.xyz)
            f.change_link(i, True)
        self.run_to(lambda: len(f.hopper) == LOT)
        self.assertGreaterEqual(f.raw.count, 27)

    def test_cancel_requeues_same_item(self):
        f = self.f
        f.paths = ("one",)
        f.pulse("I0.0")
        f.gate_request = True
        self.run_to(lambda: f.plcs[5].Q["Q0.6"])
        unit = f.claim(1)
        self.assertIsNotNone(unit)
        self.assertIsNone(f.claim(1))
        f.return_gate([1])
        self.assertEqual(f.hopper[0], unit)
        self.assertFalse(f.feed("one", dict(request_id=1, plc_code=0)))
        f.gate_request = True
        self.run_to(lambda: f.plcs[5].Q["Q0.6"] and f.now > f.last_gate)
        self.assertEqual(f.claim(2), unit)
        self.assertFalse(f.feed("bad", dict(request_id=2, plc_code=0)))
        self.assertTrue(f.feed("one", dict(request_id=2, plc_code=0)))
        self.run_to(lambda: sum(f.completed) == 1)
        self.assertEqual(len(f.hopper), 11)
        self.assertEqual(f.source_by_part[f.last.id], unit)
        with tempfile.TemporaryDirectory() as d:
            f.export(d)
            self.assertIn(
                "Returned for recapture",
                (Path(d) / "sources.csv").read_text("utf-8-sig"),
            )

    def test_dispatch_reservation(self):
        f = self.f
        f.order([1, 0, 0, 0])
        f.pulse("I0.0")
        self.run_to(lambda: all(f.trucks))
        self.assertEqual([len(t.reserved) for t in f.trucks], [1, 6])
        self.assertTrue(f.trucks[0].reserved.isdisjoint(f.trucks[1].reserved))
        self.assertEqual(f.completed, [0] * 5)

    def test_manual_dispatch(self):
        f = self.f
        f.auto_orders = False
        f.order([1, 0, 1, 1])
        f.pulse("I0.0")
        self.run_to(lambda: len(f.shipped) == 1)
        self.assertEqual(len(f.shipped[0].cargo), 3)
        self.assertEqual(len(f.stock()), 21)
        self.assertEqual(sum(f.completed), 0)
        self.assertTrue(all(b.opening_qty for b in f.shipped[0].cargo))


class TwinUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        w = self.w = TwinWindow(True)
        w.timer.stop()
        self.addCleanup(w.close)
        self.pool = w.bank.pool = ManualPool()

    def test_concurrent_faults_and_fullscreen(self):
        w = self.w
        w.show()
        w.raw_stop.setChecked(True)
        w.tip_stop.setChecked(True)
        w.render_state()
        self.assertIn("Faults: 2", w.state.text())
        for name in ("Raw crane fault", "Tipper fault"):
            self.assertIn(name, w.note.text())
        w.estop.click()
        w.render_state()
        self.assertIn("E-Stop", w.state.text())
        for label in ("Exit full screen", "Full screen"):
            w.fullscreen()
            self.app.processEvents()
            self.assertEqual(w.full.text(), label)

    def test_raw_box_trace(self):
        w = self.w
        w.show()
        for _ in range(90):
            w.line.tick()
        w.line.pulse("I0.0")
        w.line.tick()
        self.assertTrue(w.line.saved)
        w.tabs.setCurrentIndex(6)
        w.history_tabs.setCurrentWidget(w.ledger)
        w.render_state()
        row = next(
            j
            for j in range(w.moves.rowCount())
            if w.moves.item(j, 1).text().startswith("R")
        )
        box = w.moves.item(row, 1).text()
        w.lookup.setValue(w.lookup.valueFromText(box))
        w.render_state()
        self.assertEqual(w.moves.rowCount(), 1)
        self.assertEqual(w.lookup.text(), box)
        w.box_row(0, 1)
        self.assertEqual(w.chosen, ("box", 10000000 + int(box[1:])))

    def test_widgets(self):
        w = self.w
        w.resize(1100, 700)
        w.show()
        self.app.processEvents()
        for dark in range(2):
            w.appearance()
            for j in range(7):
                w.tabs.setCurrentIndex(j)
                self.app.processEvents()
                w.render_state()
                self.assertTrue(w.estop.isVisible())
            w.tabs.setCurrentIndex(4)
            for j in range(6):
                w.scope.setCurrentIndex(j)
                w.render_state()
                if j:
                    self.assertGreater(w.scope_table.rowCount(), 30)
            w.tabs.setCurrentIndex(0)
            for k in range(1, 14):
                w.locate(k)
                self.assertTrue(w.chosen)
                w.scene.advance()
                self.app.processEvents()
                w.fit()
        self.assertFalse(hasattr(w, "scenario"))
        self.assertEqual(w.slots_count.value(), 40)
        self.assertEqual(len(w.upstream), 814)
        self.assertEqual(
            set(w.upstream),
            set(
                (ROOT / "dataset/production/images.txt").read_text("utf8").splitlines()
            ),
        )
        self.assertFalse(any("non_target_0061." in p for p in w.upstream))
        self.assertEqual(
            [
                sum(k[0] == name for k in w.scene.points)
                for name in ("rawslot", "stockslot")
            ],
            [40, 40],
        )

    def test_live_order_retry_and_trace(self):
        w = self.w
        f = w.line
        for i in range(90):
            w.animate()
        w.start.click()
        for j in range(900):
            w.animate()
            if w.arrivals == 6:
                break
        self.assertEqual(len(w.queue), 6)
        seq = list(f.claimed.values())
        w.auto.setChecked(False)
        self.assertEqual(list(f.hopper)[:6], seq)
        for n in range(1, 7):
            self.pool.complete(n)
        w.auto.setChecked(True)
        for j in range(600):
            w.animate()
            if w.arrivals == 12:
                break
        self.assertEqual(list(f.claimed.values()), seq)
        w.limit = 12
        for n in range(12, 6, -1):
            self.pool.complete(n)
        for j in range(1200):
            w.animate()
            if sum(f.completed) == 6:
                break
        self.assertEqual(sum(f.completed), 6)
        self.assertEqual(list(f.source_by_part.values()), seq)
        self.assertTrue(f.audit())
        w.track(1)
        self.assertTrue(w.following)
        self.assertEqual(w.chosen, ("part", 1))
        self.assertIn("Raw tote", w.info.text())
        w.fit()
        self.assertIsNone(w.chosen)
