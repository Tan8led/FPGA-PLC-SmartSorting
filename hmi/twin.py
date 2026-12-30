"""Dual warehouse plant. The two cranes execute separate ST20 programs."""

from collections import deque, Counter
from pathlib import Path
import random
import csv
from factory import FactoryLine, Box, Job, approach

SUPPLIER = (-1, 1)
RAW_IN = (-1, 3)
RAW_OUT = (0, 4)
FEEDER = (0, 0)
SLOTS = 40
REORDER = 30
RESTOCK = 36
LOT = 12


class RawStore:
    single_row = True
    asrs = FactoryLine.asrs

    def __init__(self, owner):
        self.owner = owner
        self.rack = [None] * SLOTS
        self.infeed = [None, None]
        self.outfeed = [None, None]
        self.job = None
        self.jammed = False
        self.prefer_out = True
        self.xyz = [1.0, 0.0, 0.0]
        self.ms = 0

    @property
    def now(self):
        return self.owner.now

    @property
    def crane_speed(self):
        return self.owner.crane_speed

    @property
    def count(self):
        return sum(bool(b) for b in self.rack)

    def record_box(self, b, s):
        self.owner.record_box(b, "Raw " + s)

    def select_job(self):
        p = self.owner.plcs[4]
        go = p.M["M3.3"] and not any(self.outfeed)
        can = any(self.infeed) and None in self.rack
        if go and self.count and (self.prefer_out or not can):
            i, b = min(
                ((i, b) for i, b in enumerate(self.rack) if b),
                key=lambda x: (x[1].stored, x[1].id),
            )
            self.job = Job(b, i, 0, False)
            self.prefer_out = False
        elif can:
            i, b = min(
                ((i, b) for i, b in enumerate(self.infeed) if b), key=lambda x: x[1].id
            )
            self.job = Job(b, self.rack.index(None), i, True)
            self.prefer_out = True


class TwinLine(FactoryLine):
    program_folder = "twin"
    fleet_size = 5
    cycles_ms = (20, 40, 20, 60, 20, 20)
    safety_stock = 16
    auto_batch = 6
    single_row = True

    def prepare(self):
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS sources(session TEXT,ms INT,raw INT,unit INT,path TEXT,request INT,part INT,event TEXT)"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS shifts(session TEXT PRIMARY KEY,scenario TEXT,raw INT,finished INT)"""
        )
        self.paths = ()
        self.saved = False
        self.source_by_part = {}
        self.gate_request = False
        self.loading = True
        self.near_raw = self.near_stock = False
        self.feeder_fault = False
        self.last_gate = -1000
        self.last_dump = -1000
        self.claimed = {}
        self.released = set()
        self.scene = "Single-row AS/RS"
        self.open_raw, self.open_product = 28, 24
        self.capacity_slots = SLOTS
        self.raw = RawStore(self)
        self.raw_boxes = {}
        self.empties = []
        self.dock = None
        self.delivery = 0
        self.delivery_ms = 0
        self.unloading = 0
        self.deliveries = 0
        self.topup = False
        self.raw_paths = {}
        self.boxes.clear()
        self.rack = [None] * SLOTS
        self.hopper = deque()
        self.table = None
        self.clamp = self.lift = self.tilt = self.recycle = 0.0
        self.dumped = False
        for i in range(self.open_raw):
            self.raw.rack[(i * 37 + 28) % SLOTS] = self.new_raw()
        for i in range(self.open_product):
            b = Box(i + 1, i % 4, (), 0, -1, opening_qty=4)
            self.boxes[b.id] = b
            self.rack[(i * 27 + 34) % SLOTS] = b

    def resize(self, count, slots):
        if (
            not 1 <= count <= 5
            or slots != SLOTS
            or self.saved
            or self.clock
            or self.active
            or any(c.failed for c in self.fleet)
        ):
            return False
        self.count = count
        return True

    def new_raw(self):
        i = len(self.raw_boxes) + 1
        b = Box(
            10000000 + i, -1, tuple(range(LOT * (i - 1) + 1, LOT * i + 1)), self.now, -1
        )
        self.raw_boxes[b.id] = b
        if self.paths:
            self.raw_paths.update(zip(b.parts, random.choices(self.paths, k=LOT)))
        return b

    def commit_opening(self):
        self.saved = True
        self.persist(
            "INSERT INTO shifts VALUES (?,?,?,?)",
            (self.session, self.scene, self.open_raw, self.open_product),
        )
        for rack, prefix in [(self.raw.rack, "Raw"), (self.rack, "Finished goods")]:
            for i, b in enumerate(rack):
                if b:
                    self.record_box(b, f"Opening {prefix.lower()} · Slot {i + 1:02}")
                    if b.lane < 0 and self.paths:
                        self.raw_paths.update(
                            zip(b.parts, random.choices(self.paths, k=LOT))
                        )

    def handlers(self):
        return (*super().handlers(), self.receiving, self.tipper)

    def tick(self, ms=20):
        if self.permitted and not self.saved:
            self.commit_opening()
        super().tick(ms)
        if self.permitted and not self.saved:
            self.commit_opening()
        if self.saved and ms and self.now % 200 == 0:
            for flag, condition, code, label, tip in (
                (
                    "near_raw",
                    self.raw.count < 10,
                    "RAW",
                    "Raw stock below 10 boxes",
                    "Await replenishment",
                ),
                (
                    "near_stock",
                    len(self.stock()) >= 32,
                    "FG",
                    "Finished stock at 32 boxes",
                    "Schedule dispatch",
                ),
            ):
                if getattr(self, flag) != condition:
                    setattr(self, flag, condition)
                    if condition:
                        self.record(code, label, tip)
                    else:
                        self.clear_event(code)

    def receiving(self, p, dt):
        r = self.raw
        n = r.count
        need = (
            self.loading
            and len(self.hopper) <= 8
            and self.table is None
            and not any(c.task and c.task.kind == "Feeding" for c in self.cars)
        )
        for i, v in enumerate(
            (
                n < REORDER,
                n < 10,
                self.delivery > 0 and self.delivery_ms == 0,
                self.dock is None,
                self.topup,
                n > 0,
                need,
            )
        ):
            p.sensors[f"V36.{i}"] = v
        r.asrs(p, dt)
        if not dt or r.jammed:
            return
        if r.job:
            r.ms += dt
        if p.M["M3.0"]:
            self.topup = True
        if self.delivery_ms < 0:
            self.delivery_ms = min(0, self.delivery_ms + dt)
        elif self.delivery_ms > 0:
            self.delivery_ms += dt
            if self.delivery_ms >= 1600:
                self.delivery_ms = 0
        elif self.delivery:
            if p.M["M3.1"]:
                self.unloading += dt
                if self.unloading >= 960:
                    self.unloading = 0
                    self.dock = self.new_raw()
                    self.record_box(
                        self.dock, f"Receiving dock · Supply truck {self.deliveries:02}"
                    )
                    self.delivery -= 1
                    if not self.delivery:
                        self.delivery_ms = dt
        elif self.topup:
            pending = (
                len(self.raw_boxes) - len(self.empties) - int(self.table is not None)
            )
            if pending >= RESTOCK:
                self.topup = False
            else:
                self.delivery = min(12, RESTOCK - pending)
                self.delivery_ms = -1600
                self.deliveries += 1

    def tipper(self, p, dt):
        for i, v in enumerate(
            (
                self.table is not None,
                self.clamp == 1,
                self.lift == 1,
                self.tilt == 1,
                self.dumped,
                self.lift == 0,
                bool(self.hopper),
                self.gate_request
                and self.loading
                and self.accepting
                and self.p.M["M0.5"]
                and self.now - self.last_gate >= 300,
            )
        ):
            p.sensors[f"V30.{i}"] = bool(v)
        for i, v in enumerate(
            (
                self.tilt == 0,
                self.feeder_fault,
                len(self.hopper) + len(self.claimed) <= LOT,
                self.clamp == 0,
            )
        ):
            p.sensors[f"V31.{i}"] = v
        p.scan(dt)
        if not dt or self.feeder_fault:
            return
        q = p.Q
        self.clamp = approach(self.clamp, int(q["Q0.0"]), dt / 320)
        self.lift = approach(
            self.lift, 1 if q["Q0.1"] else 0 if q["Q0.4"] else self.lift, dt / 640
        )
        self.tilt = approach(
            self.tilt, 1 if q["Q0.2"] else 0 if q["Q0.3"] else self.tilt, dt / 640
        )
        if p.M["M3.0"]:
            self.hopper.extend(self.table.parts)
            self.dumped = True
            self.last_dump = self.now
            self.record_box(self.table, "Feeder · Discharge to hopper")
        if q["Q0.5"]:
            self.recycle = approach(self.recycle, 1, dt / 480)
            if self.recycle == 1:
                self.empties.append(self.table)
                self.record_box(self.table, "Empty tote return")
                self.table = None
                self.dumped = False
                self.recycle = 0.0

    def close(self):
        self.return_gate(list(self.claimed))
        super().close()

    def trace(self, unit, req, part, state):
        self.persist(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)",
            (
                self.session,
                self.now,
                10000001 + (unit - 1) // LOT,
                unit,
                self.raw_paths.get(unit, ""),
                req,
                part,
                state,
            ),
        )

    def claim(self, request):
        if not (
            self.gate_request
            and self.permitted
            and self.loading
            and self.accepting
            and self.plcs[5].Q["Q0.6"]
            and self.hopper
            and self.last_gate != self.now
        ):
            return
        self.last_gate = self.now
        self.gate_request = False
        unit = self.hopper.popleft()
        assert unit not in self.claimed.values() and request not in self.claimed
        self.claimed[request] = unit
        self.trace(unit, request, None, "Capture")
        return unit

    def return_gate(self, requests):
        for request in reversed(requests):
            unit = self.claimed.pop(request, None)
            if unit is not None:
                self.hopper.appendleft(unit)
                self.trace(unit, request, None, "Returned for recapture")
        self.gate_request = False

    def feed(self, sample, r):
        req = r.get("request_id")
        unit = self.claimed.get(req)
        if (
            unit is None
            or self.raw_paths.get(unit, sample) != sample
            or not self.accepting
        ):
            return False
        if not super().feed(sample, r):
            return False
        self.claimed.pop(req)
        self.source_by_part[self.last.id] = unit
        self.released.add(unit)
        self.trace(unit, req, self.last.id, "Released")
        return True

    def tasks(self):
        yield from super().tasks()
        kinds = [c.task.kind for c in self.cars if c.task]
        r = self.raw
        if (
            self.dock
            and None in r.infeed
            and "Replenishment" not in kinds
            and not r.jammed
        ):
            yield self.dock, SUPPLIER, RAW_IN, "Replenishment", -1
        b = r.outfeed[0]
        if (
            b
            and not self.table
            and "Feeding" not in kinds
            and (not r.job or r.job.box is not b)
            and not self.feeder_fault
            and self.loading
        ):
            yield b, RAW_OUT, FEEDER, "Feeding", -1

    def transfer_ok(self, t):
        if t.kind == "Replenishment":
            return not self.raw.jammed and (
                None in self.raw.infeed if t.loaded else self.dock is t.box
            )
        if t.kind == "Feeding":
            return not self.feeder_fault and (
                self.table is None if t.loaded else self.raw.outfeed[0] is t.box
            )
        return super().transfer_ok(t)

    def transfer(self, c):
        t = c.task
        if t.box.lane >= 0:
            return super().transfer(c)
        key = t.token, t.loaded
        if key in self.acked or not self.transfer_ok(t):
            return
        self.acked.add(key)
        self.commits += 1
        self.mail[c.id] = None
        c.handling = 0
        if not t.loaded:
            if t.kind == "Replenishment":
                self.dock = None
            else:
                self.raw.outfeed[0] = None
            t.loaded = True
            c.goal = t.dst
            self.record_box(t.box, f"AGV {c.id + 1} · {t.kind}")
        else:
            if t.kind == "Replenishment":
                self.raw.infeed[t.inbound_port(self.raw.infeed)] = t.box
                self.record_box(t.box, "Raw inbound buffer")
            else:
                self.table = t.box
                self.record_box(t.box, "Bin tipper")
            c.trips += 1
            c.task = c.goal = None

    def export(self, path):
        super().export(path)
        for name in ("sources", "shifts"):
            with (Path(path) / (name + ".csv")).open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                cur = self.db.execute("SELECT * FROM " + name + " ORDER BY rowid")
                w = csv.writer(f)
                w.writerow([c[0] for c in cur.description])
                w.writerows(cur)

    def audit(self):
        super().audit()
        r = self.raw
        boxes = [*r.rack, *r.infeed, *r.outfeed, self.dock, self.table, *self.empties]
        if r.job and r.job.picked and not r.job.placed:
            boxes.append(r.job.box)
        boxes.extend(
            c.task.box
            for c in self.cars
            if c.task and c.task.loaded and c.task.box.lane < 0
        )
        assert Counter(b.id for b in boxes if b) == Counter(self.raw_boxes.keys())
        units = [u for b in self.empties for u in b.parts]
        if self.dumped:
            units.extend(self.table.parts)
        assert len(self.hopper) + len(self.claimed) <= 2 * LOT
        assert Counter(units) == Counter(
            [*self.hopper, *self.claimed.values(), *self.released]
        )
        assert len(self.source_by_part) == len(self.released)
        assert not (r.xyz[2] and self.plcs[4].Q["Q0.0"])
        assert not self.tilt or (self.clamp == 1 and self.lift == 1)
        return True
