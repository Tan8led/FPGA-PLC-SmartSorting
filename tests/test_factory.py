"""Factory interlocks. Synthetic frames here never enter the production input path."""

import os
import sys
import csv
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from factory import FactoryLine, Box, route, HOME, PICK  # noqa: E402
from factory_hmi import FactoryWindow, QApplication  # noqa: E402


class FactoryTest(unittest.TestCase):
    def setUp(self):
        self.f = f = FactoryLine(pv=1, review=1)
        self.addCleanup(f.close)
        self.step(90)

    def step(self, n):
        for _ in range(n):
            self.f.tick()
        self.f.audit()

    def until(self, condition, limit=3500):
        for i in range(limit):
            if condition():
                self.f.audit()
                return
            self.f.tick()
            if i % 10 == 0:
                self.f.audit()
        self.fail((self.f.alarm, self.f.cars, self.f.job, self.f.trucks))

    def start(self):
        self.f.pulse("I0.0")
        self.assertTrue(self.f.permitted)

    def feed(self, lane):
        self.until(lambda: self.f.ready)
        self.assertTrue(self.f.feed("control", dict(plc_code=lane)))

    def trip(self):
        f = self.f
        f.p.I["I0.2"] = True
        f.tick(0)
        self.assertFalse(f.permitted)
        self.assertFalse(f.can_reset)
        for p in f.plcs:
            self.assertFalse(any(p.Q[f"Q0.{k}"] for k in range(6)))
        f.p.I["I0.2"] = False
        self.until(lambda: f.can_reset)
        f.pulse("I0.3")
        self.assertFalse(f.permitted)

    def test_same_lane_dual_full_and_manual_estop(self):
        f = self.f
        f.car_speed = 1
        f.set_auto_swap(False)
        self.start()
        self.feed(0)
        self.until(lambda: f.can_reset)
        f.pulse("I0.3")
        self.start()
        self.feed(0)
        self.until(lambda: f.full_wait and f.alarm)
        self.assertFalse(f.can_reset)
        self.trip()
        self.until(lambda: f.can_drain)
        self.assertTrue(f.resume_logistics())
        self.assertFalse(f.p.Q["Q0.0"])
        self.until(lambda: f.can_reset)
        f.pulse("I0.3")
        self.assertFalse(f.alarm)
        self.start()
        self.until(lambda: len(f.shipped) == 2)
        self.assertEqual([b.bay for b in f.boxes.values()], [0, 1])

    def test_auto_full_estop_keeps_counts(self):
        f = self.f
        f.car_speed = 1
        self.start()
        self.feed(0)
        self.feed(0)
        self.until(lambda: f.full_wait)
        self.trip()
        self.assertFalse(f.alarm)
        self.start()
        self.until(lambda: len(f.shipped) == 2)
        self.assertEqual(f.completed[0], 2)

    def test_loaded_car_fault_and_dropped_request(self):
        f = self.f
        f.lost = True
        self.start()
        self.feed(4)
        self.until(lambda: any(c.task and c.task.loaded and c.fraction for c in f.cars))
        c = next(c for c in f.cars if c.task)
        f.fault_car(c.id, True)
        xy = c.xy
        self.step(60)
        self.assertEqual(c.xy, xy)
        self.assertTrue(c.task.loaded)
        f.fault_car(c.id, False)
        self.until(lambda: f.reviewed)
        self.assertEqual((f.commits, f.retries, len(f.shipped)), (2, 1, 0))
        self.assertFalse(f.stock())

    def test_parking_spurs_are_not_shortcuts_to_pickup(self):
        from factory import QC, INLET, OUTLET, DOCK
        from twin import RAW_IN, RAW_OUT, SUPPLIER, FEEDER

        ports = PICK + [QC, INLET, OUTLET, RAW_IN, RAW_OUT, SUPPLIER, FEEDER] + DOCK
        self.assertEqual(len(set(HOME + ports)), len(HOME) + len(ports))
        for home, pickup in zip(HOME, PICK, strict=True):
            for a, b in ((home, pickup), (pickup, home)):
                path = route(a, b, set())
                self.assertEqual(path, [(a[0], 1), (b[0], 1), b])
                self.assertFalse(route(a, b, {(a[0], 1)}))

    def test_pick_and_deposit_on_input_only_scans(self):
        f = self.f
        self.start()
        self.feed(0)
        for signal in ("Q0.3", "Q0.4"):
            self.until(lambda: f.job is not None and abs(f.xyz[2]) == 1
                       and f.job.picked == (signal == "Q0.4"))
            position = tuple(f.xyz)
            job = f.job
            f.tick(0)
            self.assertTrue(f.plcs[2].Q[signal])
            self.assertTrue(job.picked)
            self.assertEqual(job.placed, signal == "Q0.4")
            if job.placed:
                self.assertIs(f.rack[job.rack], job.box)
            f.tick(0)
            self.assertFalse(f.plcs[2].Q[signal])
            self.assertEqual(tuple(f.xyz), position)
            self.assertTrue(f.audit())
            self.until(lambda: not f.xyz[2])

    def test_empty_car_reassign_and_charge(self):
        f = self.f
        f.cars[0].battery = 20
        self.start()
        self.step(6)
        self.assertTrue(f.cars[0].charging)
        self.feed(2)
        self.until(lambda: any(c.task for c in f.cars))
        c = next(c for c in f.cars if c.task)
        f.fault_car(c.id, True)
        self.assertIsNone(c.task)
        self.until(lambda: len(f.shipped) == 1)
        self.assertEqual(c.trips, 0)
        self.assertEqual(f.cars[0].charges, 1)

    def test_crane_pause_link_estop_and_zero_scans(self):
        f = self.f
        self.start()
        self.feed(1)
        self.until(lambda: f.job and f.job.picked and f.xyz[2])
        xyz = f.xyz.copy()
        f.change_link(2, False)
        self.step(45)
        self.assertEqual(f.xyz, xyz)
        self.assertFalse(f.ready)
        self.assertTrue(f.plcs[2].Q["Q0.7"])
        f.change_link(2, True)
        f.jammed = True
        self.step(45)
        self.assertEqual(f.xyz, xyz)
        f.jammed = False
        self.trip()
        self.start()
        self.until(lambda: f.job and f.job.placed and not f.xyz[2])
        f.tick(0)
        self.assertIsNone(f.job)
        self.until(lambda: f.trucks[0] and f.trucks[0].progress)
        self.trip()
        self.start()
        self.until(lambda: len(f.shipped) == 1)
        self.assertEqual(f.commits, 4)

    def test_fifo_manual_order_and_history(self):
        f = self.f
        f.auto_orders = False
        self.start()
        for k in [0, 1, 0]:
            self.feed(k)
        self.until(lambda: len(f.stock()) == 3 and not f.job)
        ids = sorted((b.stored, b.id) for b in f.stock() if b.lane == 0)
        i = f.order([1, 1, 0, 0])
        self.until(lambda: f.shipped)
        self.assertEqual(f.shipped[0].id, i)
        self.assertEqual(sorted(b.lane for b in f.shipped[0].cargo), [0, 1])
        self.assertEqual(f.stock()[0].id, ids[1][1])
        with TemporaryDirectory() as d:
            f.export(d)
            with (Path(d) / "logistics.csv").open(encoding="utf-8-sig") as src:
                rows = list(csv.DictReader(src))
            self.assertEqual(
                len([v for v in rows if v["location"].startswith("Shipped")]), 2
            )
            self.assertTrue(all(v["parts"] for v in rows))

    def test_short_order_split_and_remainder(self):
        f = self.f
        f.resize(2, 1)
        f.order([0, 0, 0, 1])
        f.order([0, 0, 0, 1])
        i = f.order([1, 1, 0, 0])
        self.start()
        self.feed(0)
        self.until(lambda: f.trucks[0])
        self.assertEqual(f.trucks[0].id, i)
        orig, tail = f.split_order(0)
        self.assertEqual(i, orig)
        self.assertIsNone(f.split_order(0))
        self.feed(1)
        self.until(lambda: len(f.shipped) == 2)
        self.assertEqual({t.id for t in f.shipped}, {i, tail})
        self.assertEqual(len(f.orders), 2)
        for values in ([0] * 4, [1] * 5, [-1, 1, 1, 1], [13, 0, 0, 0]):
            with self.assertRaises(ValueError):
                f.order(values)

    def test_repeated_sku_does_not_create_opposite_wait(self):
        from factory import INLET, Trip

        f = self.f
        outgoing, incoming = f.cars[:2]
        outgoing.pos = PICK[1]
        outgoing.goal = INLET
        outgoing.task = Trip(
            Box(1, 1, (1,), 0, 0), PICK[1], INLET, "Putaway", 1, loaded=True
        )
        incoming.pos = INLET
        f.buffers[1][1] = Box(2, 1, (2,), 0, 1)
        f.plan()
        self.assertIsNone(incoming.task)
        self.assertEqual(incoming.goal, HOME[1])
        self.assertTrue(incoming.path)

    def test_blocked_route_and_hot_slot(self):
        self.assertFalse(route(HOME[0], PICK[1], {PICK[1]}))
        self.assertNotIn((0, 3), route(HOME[1], PICK[0], {(0, 3)}))
        f = self.f
        f.freq[0] = 2
        f.infeed[0] = Box(1, 0, (1,), 0, 0)
        f.select_job()
        self.assertEqual(f.job.rack, 7)

    def test_backpressure_and_speed(self):
        f = self.f
        self.start()
        f.demand = 5
        self.step(100)
        self.assertEqual(f.speed, 150)
        f.change_link(3, False)
        self.step(60)
        self.assertFalse(f.ready)
        self.assertEqual(f.speed, 50)
        f.change_link(3, True)
        f.auto_flow = False
        f.ref = 105
        self.step(60)
        self.assertEqual(f.speed, 105)
        self.assertTrue(f.ready)

    def test_wrong_dock_or_fork_signals(self):
        f = self.f
        for p in f.plcs[2:]:
            p.I.update({"I0.0": True, "I0.1": False, "I0.2": True})
            p.sensors.update({"V30.0": True, "V30.1": True, "V30.5": True})
        crane, dock = f.plcs[2:]
        crane.sensors.update({"V30.2": True, "V30.3": True})
        for p in [crane, dock]:
            p.scan(20)
            self.assertTrue(p.Q["Q0.6"])
            self.assertFalse(any(p.Q[f"Q0.{k}"] for k in range(6)))

    def test_windows_lock_no_duplicate_rtl_request(self):
        from xsim_pool import Worker
        import numpy as np
        from unittest.mock import patch

        with TemporaryDirectory() as d:
            w = object.__new__(Worker)
            w.dir = Path(d)
            w.slot = 0
            result = w.dir / "response"
            result.write_text("valid")
            px = np.zeros((56, 56), dtype=np.uint16)
            with (
                patch.object(Worker, "wait", return_value=result) as wait,
                patch.object(
                    Path, "read_text", side_effect=[PermissionError(), "valid"]
                ) as read,
                patch("xsim_pool.decode_reply", return_value={}) as decode,
            ):
                self.assertEqual(w._infer(px, 123)["request_id"], 123)
                self.assertEqual(read.call_count, 2)
                wait.assert_called_once_with("response")
                decode.assert_called_once()
                self.assertFalse(result.exists())
            self.assertEqual((w.dir / "request").read_text().strip(), "123")

    def test_persistent_lock_stops_and_corruption_is_not_retried(self):
        from xsim_pool import file_operation
        from unittest.mock import Mock, patch

        blocked = Mock(side_effect=PermissionError())
        with (
            patch("xsim_pool.time.monotonic", side_effect=[1, 3]),
            self.assertRaises(PermissionError),
        ):
            file_operation(blocked)
        bad = Mock(side_effect=ValueError("wrong frame"))
        with self.assertRaises(ValueError):
            file_operation(bad)
        bad.assert_called_once()

    def test_grants_do_not_overwrite_vision_bus(self):
        p = self.f.p
        p.sensors["V26.1"] = p.sensors["V27.1"] = True
        p.I["I0.5"], p.I["I0.6"], p.I["I0.7"] = True, False, True
        p.scan(0)
        self.assertEqual([p.M[f"M8.{i}"] for i in range(3)], [True, False, True])
        self.assertEqual([p.M[f"M18.{i}"] for i in range(3)], [False, True, False])
        p.I["I0.2"] = True
        p.scan(0)
        self.assertFalse(p.M["M18.1"])

    def test_tabs_controls(self):
        app = QApplication.instance() or QApplication([])
        w = FactoryWindow(True)
        w.timer.stop()
        try:
            self.assertEqual(w.tabs.count(), 7)
            for k in range(7):
                w.tabs.setCurrentIndex(k)
                w.render_state()
                app.processEvents()
            w.vehicles.setValue(1)
            w.apply_config()
            w.render_state()
            self.assertEqual(w.line.count, 1)
            self.assertFalse(w.car_fault[1].isEnabled())
            w.request_order()
            self.assertEqual(len(w.line.orders), 1)
            w.withdraw()
            self.assertFalse(w.line.orders)
            w.freeze.click()
            self.assertFalse(w.line.accepting)
            w.repair()
            self.assertFalse(w.line.jammed)
        finally:
            w.close()
