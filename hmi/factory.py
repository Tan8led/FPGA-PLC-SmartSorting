"""Deterministic factory plant. Actuation is gated by four independent AWL scans."""

from dataclasses import dataclass, field
from collections import deque, Counter
from pathlib import Path
import csv
import heapq
from plc_st20_engine import SiemensST20Engine
from line_plant import Line, LANES

PICK = [(x, 0) for x in (1, 3, 5, 7, 9)]
QC = (11, 0)
INLET, OUTLET = (3, 4), (6, 4)
DOCK = [(8, 4), (10, 4)]
# Dedicated return/charge spurs between the pickup ports and inspection.
# Keep them outside the three through lanes used by route().
HOME = [(x, 0) for x in (2, 4, 6, 8, 10)]
PORTS = set(PICK + [QC, INLET, OUTLET] + DOCK + HOME)


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def route(start, end, taken):
    """A* on aisles, terminals are never used as through roads."""
    if end in taken:
        return []
    q = [(distance(start, end), 0, start, [])]
    seen = set()
    while q:
        _, g, p, path = heapq.heappop(q)
        if p == end:
            return path
        if p in seen:
            continue
        seen.add(p)
        x, y = p
        for z in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
            if z in taken or z in seen:
                continue
            # Adjacent terminals have separate mouths onto the aisle.
            # A car cannot cross a bay divider, even for the last step.
            if not (0 <= z[0] <= 12 and 1 <= z[1] <= 3):
                if z != end or not (0 <= x <= 12 and 1 <= y <= 3):
                    continue
            heapq.heappush(q, (g + 1 + distance(z, end), g + 1, z, path + [z]))
    return []


def box_id(value):
    return f"R{value - 10000000:03}" if value > 10000000 else f"B{value:03}"


@dataclass
class Box:
    id: int
    lane: int
    parts: tuple
    born: int
    bay: int
    place: str = ""
    order: int = 0
    stored: int = 0
    opening_qty: int = 0

    @property
    def qty(self):
        return self.opening_qty or len(self.parts)


@dataclass
class Trip:
    box: Box
    src: tuple
    dst: tuple
    kind: str
    token: int
    dock: int = -1
    loaded: bool = False
    port: int | None = None

    def inbound_port(self, buffers):
        # Keep the destination stable even if another port opens mid-stroke.
        return buffers.index(None) if self.port is None else self.port


@dataclass
class Vehicle:
    id: int
    pos: tuple
    battery: float = 100
    task: Trip | None = None
    goal: tuple | None = None
    path: list = field(default_factory=list)
    fraction: float = 0
    handling: int = 0
    failed: bool = False
    waiting: int = 0
    wait_ms: int = 0
    work: int = 0
    trips: int = 0
    metres: int = 0
    charges: int = 0
    charging: bool = False

    def footprint(self):
        return {self.pos, *self.path}

    @property
    def xy(self):
        if not self.path:
            return self.pos
        return tuple(
            a + (b - a) * self.fraction for a, b in zip(self.pos, self.path[0])
        )

    @property
    def state(self):
        if self.failed:
            return "Faulted"
        if self.charging:
            return "Charging"
        if self.waiting:
            return "Waiting for clearance"
        if self.handling:
            return "Unloading" if self.task and self.task.loaded else "Picking"
        if self.task:
            return "Loaded" if self.task.loaded else "Picking up"
        return "Returning" if self.goal else "Idle"


@dataclass
class Truck:
    id: int
    need: list
    reserved: set = field(default_factory=set)
    cargo: list = field(default_factory=list)
    belt: Box | None = None
    progress: int = 0
    belt_since: int = -1
    at: int = -1200
    departing: bool = False

    @property
    def done(self):
        return len(self.cargo) == sum(self.need)

    @property
    def docked(self):
        return self.at == 0 and not self.departing


@dataclass
class Job:
    box: Box
    rack: int
    port: int
    putaway: bool
    shipping: int = -1
    picked: bool = False
    placed: bool = False

    def target(self, single_row):
        # Putaway starts at the infeed. Retrieval ends at the outfeed.
        if self.putaway != self.picked:
            if single_row:
                return (1.0 if self.putaway else 7.0) + self.port, 0.0, -1
            return (1.0 + 7 * self.port, 0.0, 1)
        return (
            1.0 + self.rack % 8,
            1.0 + (self.rack // 8) % 5,
            1 if self.rack < 40 else -1,
        )


def approach(a, b, d):
    return min(b, a + d) if b >= a else max(b, a - d)


class FactoryLine(Line):
    program_folder = "factory"
    fleet_size = 3
    cycles_ms = (20, 40, 20, 60)
    auto_batch = 1
    single_row = False
    safety_stock = 0

    def __init__(self, db=":memory:", pv=4, review=3):
        super().__init__(db, pv, review, cell=1)
        self.db.execute("""CREATE TABLE IF NOT EXISTS logistics(
          session TEXT,ms INTEGER,box INTEGER,lane INTEGER,qty INTEGER,location TEXT,order_id INTEGER,parts TEXT)""")
        self.plcs = [self.p] + [
            SiemensST20Engine(multi=True, cell=i, folder=self.program_folder)
            for i in range(2, len(self.cycles_ms) + 1)
        ]
        self.links = [True] * len(self.cycles_ms)
        self.periods = list(self.cycles_ms)
        self.fleet = [Vehicle(i, HOME[i]) for i in range(self.fleet_size)]
        self.count = self.fleet_size
        self.car_speed = 4
        self.crane_speed = 4
        self.arrival = 100
        self.auto_flow = True
        self.ref = 100
        self.rate = 100
        self.level = 0
        self.relax = 0
        self.demand = 0
        self.boxes = {}
        self.buffers = [[None, None] for _ in LANES]
        self.side = [0] * 5
        self.partial = [[] for _ in LANES]
        self.last_switch = [-1000] * 5
        self.infeed = [None, None]
        self.outfeed = [None, None]
        self.rack = [None] * 80
        self.capacity_slots = 80
        self.xyz = [1.0, 0.0, 0.0]
        self.job = None
        self.jammed = False
        self.prefer_out = False
        self.auto_orders = True
        self.next_order = 0
        self.orders = deque()
        self.trucks = [None, None]
        self.shipped = []
        self.reviewed = []
        self.freq = Counter()
        self.log = deque(maxlen=100)
        self.series = deque(maxlen=120)
        self.token = 0
        self.acked = set()
        self.commits = 0
        self.mail = [None] * self.fleet_size
        self.bus_delay = 80
        self.lost = False
        self.retries = 0
        self.clock = 0
        self.crane_ms = self.load_ms = self.hold_ms = self.sort_ms = 0
        self.p.mem["VW112"] = self.ref
        self.p.sensors["V25.1"] = True
        self.stopped = True
        self.prepare()
        self.tick(0)

    def prepare(self):
        pass

    def handlers(self):
        return self.transport, self.asrs, self.shipping

    @property
    def cars(self):
        return self.fleet[: self.count]

    @property
    def spare(self):
        return [self.buffers[i][1 - self.side[i]] is None for i in LANES]

    @property
    def full_wait(self):
        return any(c.q and not self.spare[i] for i, c in enumerate(self.p.C))

    @property
    def link_ok(self):
        return all(self.links)

    @property
    def reset_block(self):
        if not self.link_ok:
            return "Restore controller communication"
        if reason := super().reset_block:
            return reason
        # Acknowledge an independent fault even when both bins are occupied.
        # N237 holds the manual full alarm until a spare is actually available.
        if self.full_wait and self.full_only:
            return (
                "Waiting for AGV Free the standby bin"
                if self.permitted
                else "Resume logistics, Waiting for a spare bin"
            )
        return ""

    @property
    def full_only(self):
        return set(self.alarm_causes) == {"E03"}

    @property
    def can_drain(self):
        return (
            self.full_only
            and self.full_wait
            and (self.stopped or self.paused)
            and self.link_ok
            and not self.p.I["I1.2"]
            and not super().reset_block
            and self.p.T40.q
        )

    def resume_logistics(self):
        if not self.can_drain:
            return False
        self.stopped = False
        self.pause(False)
        return True

    @property
    def permitted(self):
        return (
            not self.stopped
            and not self.p.I["I0.2"]
            and not self.p.I["I1.2"]
            and not self.paused
            and self.link_ok
            and (self.p.M["M0.5"] or self.full_only)
        )

    def resize(self, count, slots):
        if (
            self.p.M["M0.5"]
            or self.active
            or self.boxes
            or self.alarm
            or any(v.failed or v.path or v.charging for v in self.fleet)
        ):
            return False
        if not (1 <= count <= 3 and 1 <= slots <= 80):
            return False
        self.count = count
        self.capacity_slots = slots
        return True

    def record_box(self, b, place):
        if b.place == place:
            return
        b.place = place
        self.log.appendleft((self.now, b.id, b.lane, b.qty, place, b.order))
        self.persist(
            "INSERT INTO logistics VALUES (?,?,?,?,?,?,?,?)",
            (
                self.session,
                self.now,
                b.id,
                b.lane + 1,
                b.qty,
                place,
                b.order,
                ",".join(map(str, b.parts)),
            ),
        )

    def export(self, path):
        super().export(path)
        with Path(path, "logistics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            cur = self.db.execute("SELECT * FROM logistics ORDER BY rowid")
            w = csv.writer(f)
            w.writerow([c[0] for c in cur.description])
            w.writerows(cur)

    def finish(self, a, state):
        super().finish(a, state)
        if state == "Completed":
            self.partial[a.target].append(a.id)

    def update_bins(self, was_running):
        self.swap_deadline = None
        for i, c in enumerate(self.p.C):
            if self.p.M[f"M5.{i + 1}"]:
                bay = self.side[i]
                assert self.buffers[i][bay] is None and self.spare[i]
                assert len(self.partial[i]) == c.pv
                b = Box(len(self.boxes) + 1, i, tuple(self.partial[i]), self.now, bay)
                self.boxes[b.id] = b
                self.partial[i].clear()
                self.buffers[i][bay] = b
                self.side[i] = 1 - bay
                self.swap_count += 1
                self.last_switch[i] = self.now
                self.record_box(b, f"S{i + 1} · {'AB'[bay]} bin ready")
            near = not c.q and c.cv * 5 >= c.pv * 4
            if near and i not in self.bin_warnings:
                self.bin_warnings.add(i)
                self.record(
                    f"B{i + 1}", f"S{i + 1} near capacity", "Prepare a spare bin"
                )
            if not near and i in self.bin_warnings:
                self.bin_warnings.remove(i)
                self.clear_event(f"B{i + 1}")

    def pulse(self, addr):
        if addr == "I0.1":
            self.stopped = True
        super().pulse(addr)
        if addr == "I0.0" and self.p.M["M0.5"]:
            self.stopped = False

    def pending(self):
        return [b for row in self.buffers for b in row if b is not None]

    def stock(self):
        return [b for b in self.rack if b]

    def change_link(self, i, up):
        self.links[i] = up
        if up:
            self.clear_event(f"LNK{i + 1}")
        else:
            self.record(
                f"LNK{i + 1}",
                f"PLC {i + 1} Offline",
                "Pause transfers and inhibit infeed, Restore communication",
            )
        self.tick(0)

    def flow(self, ms):
        n = len(self.pending())
        demand = (
            3
            if self.full_wait
            or not self.link_ok
            or n >= 4
            or (all(self.infeed) and n > 0)
            else 2
            if n >= 2 or any(c.waiting > 800 for c in self.cars)
            else 0
            if self.demand >= 3 and not n
            else 1
        )
        if demand > self.level:
            self.level = demand
            self.relax = 0
        elif demand < self.level:
            self.relax += ms
            if self.relax >= 1200:
                self.level = demand
                self.relax = 0
        else:
            self.relax = 0
        self.rate = [125, 100, 70, 40][self.level] if self.auto_flow else 100
        p = self.p
        p.mem["VW112"] = self.ref
        blocked = not self.link_ok or self.jammed or all(c.failed for c in self.cars)
        for i, v in enumerate(
            [
                blocked,
                self.auto_swap,
                self.auto_flow,
                self.level == 3,
                self.level >= 2,
                self.level == 0,
            ]
        ):
            p.sensors[f"V25.{i}"] = v
        for i, v in enumerate(self.spare):
            p.sensors[f"V24.{i}"] = v
        if ms:
            self.speed = int(approach(self.speed, max(50, min(150, p.mem["VW114"])), 2))

    @property
    def accepting(self):
        return not (self.p.sensors["V25.0"] or self.full_wait or self.p.M["M14.6"])

    def exchange(self):
        # Hold each request through at least one scan of its addressed peer.
        for peer in self.plcs:
            base = 26 if peer is self.p else 34
            for i in range(self.fleet_size):
                peer.sensors[f"V{base}.{i}"] = peer.sensors[f"V{base + 1}.{i}"] = False
        for c in self.cars:
            t = c.task
            if not t or c.failed or c.pos != c.goal or c.path or not self.link_ok:
                self.mail[c.id] = None
                continue
            dest = (
                {"Loading": 2, "Replenishment": 4, "Feeding": 4}.get(t.kind, 0)
                if not t.loaded
                else {
                    "Putaway": 2,
                    "Inspection": 0,
                    "Loading": 3,
                    "Replenishment": 4,
                    "Feeding": 5,
                }[t.kind]
            )
            key = (t.token, t.loaded, dest)
            msg = self.mail[c.id]
            if not msg or msg[0] != key:
                self.mail[c.id] = (key, self.now, self.lost)
                self.lost = False
                continue
            elapsed = self.now - msg[1]
            if msg[2]:
                if elapsed >= 600:
                    self.retries += 1
                    self.mail[c.id] = (key, self.now, False)
                continue
            if elapsed >= self.bus_delay:
                peer = self.plcs[dest]
                base = 26 if dest == 0 else 34
                peer.sensors[f"V{base}.{c.id}"] = True
                peer.sensors[f"V{base + 1}.{c.id}"] = bool(self.transfer_ok(t))

    def grant(self, c):
        msg = self.mail[c.id]
        if not msg or msg[2] or self.now - msg[1] < 2 * self.bus_delay + 60:
            return False
        (token, loaded, dest) = msg[0]
        return (
            c.task
            and (c.task.token, c.task.loaded) == (token, loaded)
            and self.plcs[dest].M[f"M{18 if dest == 0 else 8}.{c.id}"]
            and self.transfer_ok(c.task)
        )

    def tick(self, ms=20):
        self.exchange()
        self.flow(ms)
        super().tick(ms)
        if self.p.I["I0.2"] or (self.alarm and not self.full_only):
            self.stopped = True
        run = self.permitted
        if ms and run:
            self.clock += ms
            self.sort_ms += ms * bool(self.active)
            self.hold_ms += ms * (not self.accepting)
            self.load_ms += ms * any(t and t.belt for t in self.trucks)
            self.crane_ms += ms * bool(self.job)
        for i, p in enumerate(self.plcs[1:], 1):
            period = self.periods[i]
            if ms and run and self.now % period:
                continue
            p.I.update(
                {
                    "I0.0": run,
                    "I0.1": self.p.I["I0.2"],
                    "I0.2": self.links[i] and self.links[0],
                }
            )
            dt = period if ms and run else 0
            self.handlers()[i - 1](p, dt)
        if ms and self.now % 1000 == 0:
            self.series.append(
                (
                    self.speed if self.p.Q["Q0.0"] else 0,
                    len(self.pending()),
                    len(self.stock()),
                    sum(c.task is not None for c in self.cars),
                )
            )

    def order(self, need):
        if (
            len(need) != 4
            or not 0 < sum(need) <= 12
            or any(type(q) is not int or q < 0 for q in need)
        ):
            raise ValueError("Truck capacity 1 to 12 boxes")
        self.next_order += 1
        t = Truck(self.next_order, list(need))
        self.orders.append(t)
        return t.id

    def split_order(self, index):
        """Release the allocated portion and queue every outstanding unit."""
        t = self.trucks[index]
        if not t or t.departing:
            return
        used = Counter(self.boxes[k].lane for k in t.reserved)
        used.update(b.lane for b in t.cargo)
        missing = [q - used[i] for i, q in enumerate(t.need)]
        if not used or not any(missing):
            return
        next_id = self.order(missing)
        t.need = [used[i] for i in range(4)]
        return (t.id, next_id)

    def allocate(self):
        available = sorted(
            (
                b
                for b in self.stock()
                if not b.order and (not self.job or self.job.box is not b)
            ),
            key=lambda b: (b.stored, b.id),
        )

        def reserve(t):
            used = Counter(self.boxes[k].lane for k in t.reserved)
            used.update(b.lane for b in t.cargo)
            for b in available:
                if not b.order and used[b.lane] < t.need[b.lane]:
                    b.order = t.id
                    t.reserved.add(b.id)
                    used[b.lane] += 1
                    self.record_box(b, f"Slot {self.rack.index(b) + 1:02} · Reserved")

        # Existing trucks first. An unavailable SKU cannot monopolise a free dock.
        for t in sorted((t for t in self.trucks if t), key=lambda v: v.id):
            reserve(t)
        for i, t in enumerate(self.trucks):
            if t:
                continue
            free = [b for b in available if not b.order]
            if not free:
                break
            t = next(
                (v for v in self.orders if any(v.need[b.lane] for b in free)), None
            )
            if t:
                self.orders.remove(t)
            elif self.auto_orders and len(free) >= self.auto_batch + self.safety_stock:
                self.next_order += 1
                mix = Counter(b.lane for b in free[: self.auto_batch])
                t = Truck(self.next_order, [mix[j] for j in range(4)])
            else:
                break
            self.trucks[i] = t
            reserve(t)

    def shipping(self, p, dt):
        if dt:
            self.allocate()
        for i, t in enumerate(self.trucks):
            b = t.belt if t else None
            match = bool(
                b
                and b.order == t.id
                and b.id in t.reserved
                and b.lane < 4
                and sum(v.lane == b.lane for v in t.cargo) < t.need[b.lane]
            )
            for j, v in enumerate(
                [
                    t and t.docked,
                    b,
                    match,
                    t and t.progress >= 780,
                    t and t.done,
                    t and t.reserved,
                ]
            ):
                p.sensors[f"V{30 + i}.{j}"] = bool(v)
        p.scan(dt)
        if not dt:
            return
        for i, t in enumerate(self.trucks):
            if not t:
                continue
            if t.at < 0:
                t.at = min(0, t.at + dt)
            if p.Q[f"Q0.{3 * i}"]:
                # Do not credit conveyor travel before the AGV released this box.
                t.progress += min(dt, self.now - t.belt_since)
            if p.Q[f"Q0.{3 * i + 1}"]:
                b = t.belt
                t.reserved.remove(b.id)
                t.cargo.append(b)
                t.belt = None
                t.progress = 0
                self.freq[b.lane] += 1
                self.record_box(b, f"Loading {i + 1} · T{t.id:03}")
            if p.Q[f"Q0.{3 * i + 2}"]:
                t.departing = True
            if t.departing:
                t.at += dt
                if t.at >= 1200:
                    self.shipped.append(t)
                    for b in t.cargo:
                        self.record_box(b, f"Shipped · T{t.id:03}")
                    self.trucks[i] = None

    def select_job(self):
        inbound = [(b.born, i, b) for i, b in enumerate(self.infeed) if b]
        empty = [i for i in range(self.capacity_slots) if not self.rack[i]]
        can_in = bool(inbound and empty)
        out = [(b.stored, b.id, k, b) for k, b in enumerate(self.rack) if b and b.order]
        if out and None in self.outfeed and (self.prefer_out or not can_in):
            _, _, k, b = min(out)
            dock = next(i for i, t in enumerate(self.trucks) if t and t.id == b.order)
            self.job = Job(b, k, self.outfeed.index(None), False, dock)
            self.prefer_out = False
        elif can_in:
            _, i, b = min(inbound)
            hot = self.freq[b.lane] >= max(self.freq.values(), default=1)

            def cost(k):
                return abs((k % 8) - (7 if hot else 0)) + 1.3 * ((k // 8) % 5)

            self.job = Job(b, min(empty, key=cost), i, True)
            self.prefer_out = True

    def asrs(self, p, dt):
        if dt and not self.job:
            self.select_job()
        j = self.job
        x, y, z = self.xyz
        tx, ty, sign = j.target(self.single_row) if j else (1, 0, 1)
        src = (self.infeed[j.port] if j.putaway else self.rack[j.rack]) if j else None
        dst = (self.rack[j.rack] if j.putaway else self.outfeed[j.port]) if j else None
        for k, v in enumerate(
            [
                j,
                (x, y) == (tx, ty),
                abs(z) == 1,
                z == 0,
                j and j.picked and not j.placed,
                j and dst is None,
                self.jammed,
                j and src is j.box,
            ]
        ):
            p.sensors[f"V30.{k}"] = bool(v)
        p.scan(dt)
        # A zero-time scan cannot advance the axes, but pickup, deposit and
        # release are discrete handshakes. Apply them on the asserting scan.
        if not j:
            return
        q = p.Q
        if q["Q0.0"]:
            assert z == 0
            x = approach(x, tx, dt * self.crane_speed / 1000)
            y = approach(y, ty, dt * self.crane_speed / 1000)
        if q["Q0.1"]:
            z = approach(z, sign, dt / 300)
        if q["Q0.2"]:
            z = approach(z, 0, dt / 300)
        self.xyz = [x, y, z]
        if q["Q0.3"] or q["Q0.4"]:
            assert (x, y, z) == (tx, ty, sign), (j, self.xyz)
        if q["Q0.3"]:
            assert src is j.box and not j.picked and abs(z) == 1
            if j.putaway:
                self.infeed[j.port] = None
            else:
                self.rack[j.rack] = None
            j.picked = True
            self.record_box(
                j.box,
                "Stacker crane · Putaway" if j.putaway else "Stacker crane · Retrieval",
            )
        if q["Q0.4"]:
            assert j.picked and not j.placed and dst is None and abs(z) == 1
            j.placed = True
            if j.putaway:
                self.rack[j.rack] = j.box
                j.box.stored = self.now
                self.record_box(j.box, f"Slot {j.rack + 1:02}")
            else:
                self.outfeed[j.port] = j.box
                self.record_box(j.box, f"Outbound buffer {j.port + 1}")
        if q["Q0.5"]:
            assert j.placed and z == 0
            self.job = None

    def tasks(self):
        active = [c.task for c in self.cars if c.task]
        taken = {a.box.id for a in active}
        docks = {a.dock for a in active if a.dock >= 0}
        inbound = sum(t.kind == "Putaway" for t in active)
        waiting = sum(bool(b) for b in self.infeed)
        reserved = int(
            bool(
                self.job
                and self.job.putaway
                and self.job.picked
                and not self.job.placed
            )
        )
        space = min(
            2 - waiting - inbound,
            self.capacity_slots - len(self.stock()) - waiting - inbound - reserved,
        )
        for b in self.outfeed:
            if not b or b.id in taken or (self.job and self.job.box is b):
                continue
            for i, t in enumerate(self.trucks):
                if t and t.id == b.order and t.docked and not t.belt and i not in docks:
                    yield b, OUTLET, DOCK[i], "Loading", i
        for b in self.pending():
            if b.id in taken:
                continue
            if b.lane == 4:
                yield b, PICK[4], QC, "Inspection", -1
            elif space > 0:
                yield b, PICK[b.lane], INLET, "Putaway", -1

    def fault_car(self, i, failed):
        c = self.cars[i]
        if failed == c.failed:
            return
        c.failed = failed
        if failed:
            if c.task and not c.task.loaded and not c.handling:
                c.task = None
                c.handling = 0
            # Keep the current edge occupied until recovery. A loaded box stays on the car.
            c.path = c.path[:1] if c.fraction else []
            c.goal = (
                (c.task.dst if c.task.loaded else c.task.src) if c.task else HOME[i]
            )
            self.record(
                f"AG{i + 1}",
                "AGV fault",
                "Unstarted pickups reassigned. In-progress transfers held until recovery.",
            )
        else:
            self.clear_event(f"AG{i + 1}")
        self.tick(0)

    def plan(self):
        for c in self.cars:
            if c.failed or c.task or c.charging:
                continue
            if c.battery <= 25 and c.pos == HOME[c.id] and not c.path:
                c.charging = True
                c.charges += 1
                c.goal = None
        idle = [
            c
            for c in self.cars
            if not c.failed
            and not c.task
            and not c.charging
            and not c.path
            and c.battery > 25
        ]
        while idle:
            options = [
                (
                    int(
                        kind not in ("Loading", "Feeding") and self.now - b.born < 15000
                    ),
                    distance(c.pos, src) - (self.now - b.born) / 3000 - c.battery / 100,
                    c.id,
                    b.id,
                    c,
                    (b, src, dst, kind, dock),
                )
                for b, src, dst, kind, dock in self.tasks()
                for c in idle
                # Never park an empty car on a loaded car's destination
                # while waiting for that same car to vacate the pickup point.
                if not any(
                    v is not c and (src in v.footprint() or (v.task and v.goal == src))
                    for v in self.cars
                )
            ]
            if not options:
                break
            *_, c, (b, src, dst, kind, dock) = min(options, key=lambda x: x[:4])
            self.token += 1
            c.task = Trip(b, src, dst, kind, self.token, dock)
            c.goal = src
            idle.remove(c)
        for c in sorted(self.cars, key=lambda c: -c.waiting):
            if c.failed or c.charging or c.path:
                continue
            if not c.task:
                c.goal = HOME[c.id] if c.pos != HOME[c.id] else None
            if c.goal is None or c.pos == c.goal:
                c.waiting = 0
                continue
            occupied = set().union(*(v.footprint() for v in self.cars if v != c))
            c.path = route(c.pos, c.goal, occupied)
            if c.path:
                c.waiting = 0

    def transfer_ok(self, t):
        b = t.box
        if not t.loaded:
            if t.kind == "Loading":
                return b in self.outfeed
            return self.buffers[b.lane][b.bay] is b
        if t.kind == "Putaway":
            return None in self.infeed
        if t.kind == "Inspection":
            return b.lane == 4
        d = self.trucks[t.dock]
        return d and d.docked and not d.belt and d.id == b.order and b.id in d.reserved

    def transfer(self, c):
        t = c.task
        b = t.box
        key = (t.token, t.loaded)
        if key in self.acked or not self.transfer_ok(t):
            return
        self.acked.add(key)
        self.mail[c.id] = None
        self.commits += 1
        c.handling = 0
        if not t.loaded:
            if t.kind == "Loading":
                self.outfeed[self.outfeed.index(b)] = None
            else:
                self.buffers[b.lane][b.bay] = None
            t.loaded = True
            c.goal = t.dst
            self.record_box(b, f"AGV {c.id + 1} · {t.kind}")
        else:
            if t.kind == "Loading":
                self.trucks[t.dock].belt = b
                self.trucks[t.dock].belt_since = self.now
                self.record_box(b, f"Loading conveyor {t.dock + 1}")
            elif t.kind == "Inspection":
                self.reviewed.append(b)
                self.record_box(b, "Quarantine")
            else:
                port = t.inbound_port(self.infeed)
                self.infeed[port] = b
                self.record_box(b, f"Inbound buffer {port + 1}")
            c.trips += 1
            c.task = c.goal = None

    def transport(self, p, dt):
        if dt:
            self.plan()
        for c in self.cars:
            ready = self.grant(c)
            on_target = c.pos == c.goal and not c.path
            for k, v in enumerate(
                [
                    c.goal and not on_target,
                    c.path,
                    c.failed,
                    on_target or c.charging,
                    c.task and on_target,
                    c.battery > 0,
                    c.charging,
                    ready,
                ]
            ):
                p.sensors[f"V{30 + c.id}.{k}"] = bool(v)
        p.scan(dt)
        if not dt:
            return
        for c in self.cars:
            i = c.id
            if p.M[f"M1.{i}"]:
                c.battery = min(100, c.battery + dt * 0.009)
                if c.battery >= 98:
                    c.charging = False
            if p.M[f"M2.{i}"]:
                c.waiting += dt
                c.wait_ms += dt
            if p.Q[f"Q0.{i}"] if i < 3 else p.M[f"M3.{i}"]:
                c.work += dt
                c.fraction += self.car_speed * dt / 1000
                if c.fraction >= 1 - 1e-8:
                    c.pos = c.path.pop(0)
                    c.metres += 1
                    c.battery = max(0, c.battery - 0.34)
                    c.fraction = 0
            if p.Q[f"Q0.{i + 3}"] if i < 3 else p.M[f"M4.{i}"]:
                c.work += dt
                t = c.task
                if (
                    not c.handling
                    and t.loaded
                    and t.kind in ("Putaway", "Replenishment")
                ):
                    buffers = self.infeed if t.kind == "Putaway" else self.raw.infeed
                    t.port = t.inbound_port(buffers)
                c.handling += dt
                if c.handling >= 360:
                    self.transfer(c)

    def audit(self):
        """Every sealed box has exactly one physical holder, including moving loads."""
        owners = [
            *self.pending(),
            *self.stock(),
            *self.reviewed,
            *self.infeed,
            *self.outfeed,
        ]
        if self.job and self.job.picked and not self.job.placed:
            owners.append(self.job.box)
        for c in self.cars:
            for d in self.cars:
                if c.id < d.id:
                    assert c.footprint().isdisjoint(d.footprint()), (c, d)
            if c.task and c.task.loaded and c.task.box.lane >= 0:
                owners.append(c.task.box)
        reserved = set()
        for t in [*self.trucks, *self.shipped]:
            if not t:
                continue
            assert not reserved.intersection(t.reserved)
            reserved.update(t.reserved)
            assert all(
                self.boxes[k].order == t.id and self.boxes[k].lane < 4
                for k in t.reserved
            )
            owners.extend(t.cargo)
            if t.belt:
                owners.append(t.belt)
            assert all(b.lane != 4 and b.order == t.id for b in t.cargo)
            for k, n in enumerate(t.need):
                n1 = sum(b.lane == k for b in t.cargo) + sum(
                    self.boxes[b].lane == k for b in t.reserved
                )
                assert n1 <= n
                if t.departing:
                    assert n1 == n
        assert Counter(b.id for b in owners if b) == Counter(self.boxes.keys())
        parts = [k for b in self.boxes.values() for k in b.parts] + [
            k for lane in self.partial for k in lane
        ]
        assert len(set(parts)) == len(parts) == sum(self.completed)
        assert len(self.stock()) <= self.capacity_slots
        assert len(self.acked) == self.commits
        for i in LANES:
            assert self.buffers[i][self.side[i]] is None
            assert self.p.C[i].cv == len(self.partial[i])
            assert self.completed[i] == len(self.partial[i]) + sum(
                len(b.parts) for b in self.boxes.values() if b.lane == i
            )
        assert all(b.lane != 4 for b in self.stock())
        assert all(b.lane == 4 for b in self.reviewed)
        assert not (self.xyz[2] and self.plcs[2].Q["Q0.0"])
        return True
