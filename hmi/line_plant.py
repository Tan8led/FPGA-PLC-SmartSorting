"""Closed-loop 20 ms plant. Only inputs and virtual sensor registers are driven here."""

from collections import deque
import csv
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from fpga_inputs import SimulatedSource
from plc_st20_engine import SiemensST20Engine

LANES = range(5)
NAMES = ["奶龙", "奶蛙", "奶蛋", "奶鼠", "Reject / review"]
LIMIT = 250
SWAP_MS = 3000


@dataclass
class Part:
    id: int
    sample: str
    result: dict
    start: int
    entry: int
    slot: int = -1
    target: int = -1
    pos: int = 0
    hit: int = 0
    out: int = 0
    end: int = 0
    phase: str = "Validating"
    push: float = 0.0


class Line:
    def __init__(self, db=":memory:", pv=100, review=50, *, auto_swap=True, cell=0):
        self.p = SiemensST20Engine(
            pv,
            review,
            multi=True,
            cell=cell,
            folder=getattr(self, "program_folder", "factory"),
        )
        self.s = SimulatedSource(self.p)
        self.now = self.distance = self.fraction = self.run_ms = 0
        self.speed = 100
        self.jam = self.jump = False
        self.measured = 0
        self.stick_out = set()
        self.stick_in = set()
        self.aging = set()
        self.wear = [0] * 5
        self.rams = [0.0] * 5
        self.trend = [[] for _ in LANES]
        self.warn = set()
        self.bin_warnings = set()
        self.auto_swap = auto_swap
        self.rtl_failed = False
        self.review_ids = deque(maxlen=3)
        self.swap_deadline = None
        self.swap_count = 0
        self.rx = None
        self.slots = {}
        self.cycles = {}
        self.frozen = []
        self.completed = [0] * 5
        self.aborted = self.faults = self.revision = 0
        self.alarm = None
        self.alarm_causes = {}
        self.last = None
        self.session = datetime.now().isoformat(timespec="microseconds")
        self.pending_writes = deque()
        self.pending_parts = set()
        self.storage_since = 0
        self.storage_error = ""
        self.db = sqlite3.connect(db, timeout=0.05)
        from history_text import english
        self.db.create_function("english", 1, english)
        self.db.create_function("local_session", 0, lambda sid=self.session: sid)
        self.db.create_function("awaits_write", 1, self.pending_parts.__contains__)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS parts(id INTEGER PRIMARY KEY,session TEXT,ms INT,sample TEXT,source TEXT,
        top1 INT,margin INT,expected INT,station INT,pos_mm REAL,extend_ms INT,return_ms INT,state TEXT,finish_ms INT,scores TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,session TEXT,ms INT,code TEXT,reason TEXT,advice TEXT,network INT,cleared_ms INT);
        CREATE TEMP VIEW part_history AS
        SELECT id,session,ms,sample,source,top1,margin,expected,station,pos_mm,extend_ms,return_ms,
          CASE WHEN english(state)='In transit' AND session<>local_session() THEN 'Open in prior session'
               WHEN english(state)='In transit' AND awaits_write(id) THEN 'Write pending' ELSE english(state) END AS state,
          finish_ms,scores FROM parts;
        """)

    @property
    def active(self):
        return (
            ([self.rx] if self.rx else [])
            + list(self.slots.values())
            + list(self.cycles.values())
        )

    @property
    def ready(self):
        return (
            self.p.M["M14.1"]
            and self.s.can_feed
            and not self.rx
            and not self.alarm
            and not self.storage_error
        )

    @property
    def paused(self):
        return self.p.sensors["V13.1"]

    @property
    def reset_block(self):
        p = self.p
        if p.I["I0.2"]:
            return "Release E-stop first"
        if not self.s.link_up or not self.s.hb_enabled:
            return "Restore communications and heartbeat"
        if (
            self.stick_in
            or self.stick_out
            or self.jam
            or self.jump
            or self.s.drop_result
        ):
            return "Clear injected faults in Diagnostics"
        if p.I["I1.3"] or p.I["I0.0"] or p.I["I0.1"]:
            return "Release Jog, Start and Stop"
        if not p.M["M14.5"]:
            return "Wait for all cylinders to retract"
        if not p.hb_ok.q or p.T43.cv >= 5 or p.M["M0.3"]:
            return "Wait for stable heartbeat"
        if p.I["I1.0"] or p.I["I0.4"]:
            return "Clear the infeed sensor"
        return ""

    @property
    def reset_reason(self):
        if reason := self.reset_block:
            return reason
        if not self.p.T40.q:
            return "Wait for purge acknowledgment"
        return ""

    @property
    def can_reset(self):
        return bool(self.alarm and self.swap_deadline is None and not self.reset_reason)

    def quality_mode(self, enabled):
        p = self.p
        if (
            self.active
            or self.alarm
            or self.paused
            or p.M["M0.5"]
            or p.I["I1.2"]
            or not p.M["M14.5"]
            or p.M["M17.0"]
        ):
            return False
        p.sensors["V13.2"] = bool(enabled)
        self.tick(0)
        return True

    def set_auto_swap(self, enabled):
        self.auto_swap = enabled
        if not enabled:
            self.swap_deadline = None

    def update_bins(self, was_running):
        # Warning threshold is based on confirmed strokes, not slot reservations.
        for i, counter in enumerate(self.p.C):
            near = not counter.q and counter.cv * 5 >= counter.pv * 4
            if near and i not in self.bin_warnings:
                self.bin_warnings.add(i)
                self.record(f"B{i + 1}", f"S{i + 1} bin at 80% warning threshold", "Stage an empty bin")
            elif not near and i in self.bin_warnings:
                self.bin_warnings.remove(i)
                self.clear_event(f"B{i + 1}")

        # Only the transition from normal production to an isolated full-bin
        # stop can arm a change. A cancellation cannot rearm on fault release.
        p = self.p
        if not self.alarm or not self.auto_swap:
            self.swap_deadline = None
            return
        if self.swap_deadline is None and not was_running:
            return
        if (
            set(self.alarm_causes) != {"E03"}
            or not self.full_bins
            or self.frozen
            or self.active
            or self.paused
            or self.storage_error
            or p.M["M3.6"]
            or self.rtl_failed
            or self.reset_block
            or p.I["I0.3"]
            or p.I["I1.2"]
        ):
            self.swap_deadline = None
            return
        if self.swap_deadline is None:
            self.swap_deadline = self.now + SWAP_MS
        if self.now < self.swap_deadline:
            return
        self.swap_deadline = None
        if not self.can_reset:
            return
        names = self.full_bins
        # Use normal input edges and the AWL reset/start interlocks. Never write C or Q.
        self.pulse("I0.3")
        if self.alarm or self.full_bins:
            return
        self.swap_count += 1
        self.record("BX", f"{names} Automatic changeover complete", "Empty bin installed, Shift count retained")
        self.clear_event("BX")
        if not self.storage_error:
            self.pulse("I0.0")

    def pause(self, flag):
        self.p.sensors["V13.1"] = flag
        self.tick(0)

    def pulse(self, addr):
        self.p.I[addr] = True
        self.tick(0)
        self.p.I[addr] = False
        self.tick(0)

    def persist(self, sql, args):
        # PLC scans and the in-memory part lifecycle must continue during a write lock.
        self.pending_writes.append((sql, args))
        self.revision += 1
        if not self.storage_error:
            self.flush()

    def flush(self):
        if not self.pending_writes and not self.storage_error:
            return True
        try:
            with self.db:
                for sql, args in self.pending_writes:
                    self.db.execute(sql, args)
                if self.storage_error:
                    self.db.execute(
                        "INSERT INTO events(session,ms,code,reason,advice,cleared_ms) VALUES(?,?,'H03',?,?,?)",
                        (
                            self.session,
                            self.storage_since,
                            "Trace write failed",
                            "Writes restored, Check file locks, permissions and free space",
                            self.now,
                        ),
                    )
        except sqlite3.Error as e:
            if not self.storage_error:
                self.storage_since = self.now
            self.storage_error = str(e)
            return False
        self.pending_writes.clear()
        self.pending_parts.clear()
        self.storage_error = ""
        self.revision += 1
        return True

    def feed(self, sample, r):
        if not self.ready:
            return False
        # Reserve the ID durably before emitting the photo edge. No event loop
        # runs between the readiness check and arming the simulated input.
        try:
            with self.db:
                k = self.db.execute(
                    """INSERT INTO parts(session,ms,sample,source,top1,margin,expected,state,scores)
            VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        self.session,
                        self.now,
                        sample,
                        r.get("origin", "Test"),
                        r.get("raw_top1"),
                        r.get("margin"),
                        r["plc_code"] + 1,
                        "In transit",
                        str(r.get("scores", [])),
                    ),
                ).lastrowid
        except sqlite3.Error as e:
            self.storage_error = str(e)
            self.storage_since = self.now
            self.revision += 1
            return False
        if not self.s.feed(r["plc_code"], trace=r.get("trace")):
            self.pending_parts.add(k)
            self.persist(
                "UPDATE parts SET state='Not released',finish_ms=? WHERE id=?", (self.now, k)
            )
            return False
        self.last = self.rx = Part(k, sample, r, self.now, self.distance)
        self.revision += 1
        self.tick(0)
        return True

    def record(self, code, text, advice, net=None):
        self.persist(
            "INSERT INTO events(session,ms,code,reason,advice,network) VALUES(?,?,?,?,?,?)",
            (self.session, self.now, code, text, advice, net),
        )

    def clear_event(self, code):
        self.persist(
            "UPDATE events SET cleared_ms=? WHERE session=? AND code=? AND cleared_ms IS NULL",
            (self.now, self.session, code),
        )

    def service(self, i):
        if (
            self.p.M["M0.0"]
            or any(self.rams)
            or self.p.I["I1.3"]
            or not self.p.M["M14.5"]
            or self.alarm
        ):
            return False
        self.aging.discard(i)
        self.trend[i].clear()
        self.wear[i] = 0
        self.warn.discard(i)
        self.clear_event(f"W{i + 1}")
        self.record("PM", f"S{i + 1} Serviced", "Establish a new stroke time baseline")
        self.clear_event("PM")
        return True

    def finish(self, a, state):
        a.end = self.now
        i = a.target
        ok = state == "Completed"
        ext = a.out - a.hit if a.out else None
        ret = self.now - a.out if ok else None
        self.pending_parts.add(a.id)
        self.persist(
            "UPDATE parts SET station=?,pos_mm=?,extend_ms=?,return_ms=?,state=?,finish_ms=? WHERE id=?",
            (i + 1 if ok else None, a.pos / 10, ext, ret, state, self.now, a.id),
        )
        if not ok:
            self.aborted += 1
            return
        self.completed[i] += 1
        if i in self.aging:
            self.wear[i] = min(340, self.wear[i] + 40)
        history = self.trend[i]
        history.append((ext, ret))
        del history[:-24]
        if (
            i not in self.warn
            and len(history) >= 3
            and max(map(sum, zip(*history[-3:]))) >= LIMIT * 3
        ):
            self.warn.add(i)
            self.record(
                f"W{i + 1}",
                f"S{i + 1} Slow stroke",
                f"Mean of last three strokes ≥ {LIMIT} ms, Stop and check air pressure and guides",
            )

    @property
    def full_bins(self):
        return ", ".join(f"S{i + 1}" for i, counter in enumerate(self.p.C) if counter.q)

    def observed_causes(self):
        """Keep every direct fault in this stop, including faults after the initial trip."""
        p = self.p
        net = p.trip_network
        if p.I["I0.2"]:
            yield "E01", "E-Stop", "Release E-Stop, Verify home position and clear the line"
        if p.link_lost or p.M["M0.3"] or net == 33:
            yield "E02", "Link or heartbeat fault", "Restore link, Wait for three valid heartbeat intervals"
        if p.M["M17.0"]:
            ids = ", ".join(f"#{n}" for n in self.review_ids)
            yield "E12", f"Three consecutive inspections {ids}", "Check incoming parts, lighting and camera, Confirm and reset"
        if p.M["M0.4"] or any(c.q for c in p.C):
            yield "E03", "Bin full", f"Replace {self.full_bins} bin"
        if p.T45.q or net == 71:
            yield "E04", "Conveyor jam", "Check drive and encoder, Clear jam and purge line"
        if net in (68, 69):
            yield "E05", "Encoder fault, Last valid position retained", "Check direction and range, Clear line and reset"
        for i in LANES:
            if getattr(p, f"T{46 + i}").q:
                yield f"X{i + 1}", f"S{i + 1} Extension timeout", "Clear obstruction, Check extended switch"
            if getattr(p, f"T{51 + i}").q:
                yield f"R{i + 1}", f"S{i + 1} Retraction timeout", "Clear jam, Wait for home feedback"
            if p.sensors[f"V22.{i}"] and p.sensors[f"V23.{i}"]:
                yield f"L{i + 1}", f"S{i + 1} Conflicting limits", "Check both limit switches"

    def tracking_cause(self):
        p = self.p
        net = p.trip_network
        if net == 31:
            return "E06", "Tracking interrupted", "Inspect and remove parts in transit"
        if net == 77:
            return "E11", "Frame validated too late", "Check link latency, Check parts before S1"
        if net == 37:
            return "E07", "Vision timeout", "Check VALID or dropped frame simulation"
        if net == 11:
            return "E08", "Photoeye blocked" if p.T41.q else "VALID stuck high", "Clear stuck input"
        if net == 32:
            return "E09", "Infeed overlap", "Check infeed permit and part spacing"
        return "E10", "Reception or routing fault", "Check both pulses, complement and free slots"

    def motion(self, ms):
        p = self.p
        delta = 0
        if p.M["M0.5"] and not self.paused:
            self.run_ms += ms
        if p.Q["Q0.0"] and not self.jam:
            delta, self.fraction = divmod(self.fraction + self.speed * ms, 100)
            if not self.jump:
                self.distance += delta
        if ms:
            self.measured = 0 if self.jump else delta * 5
        p.mem["VW20"] = 31 if self.jump and ms and p.Q["Q0.0"] else delta
        for i, h in enumerate(self.rams):
            if p.Q[f"Q0.{i + 1}"]:
                if i not in self.stick_out:
                    h += ms / (140 + self.wear[i])
            elif i not in self.stick_in:
                h -= ms / (120 + self.wear[i] // 2)
            self.rams[i] = 1.0 if h >= 1 - 1e-7 else 0.0 if h <= 1e-7 else h
            p.sensors[f"V22.{i}"] = h >= 1 - 1e-7
            p.sensors[f"V23.{i}"] = h <= 1e-7

    def tick(self, ms=20):
        assert ms in (0, 20)
        self.now += ms
        if self.storage_error and ms and self.now % 1000 == 0:
            self.flush()
        p = self.p
        was_running = p.M["M0.5"]
        self.motion(ms)
        self.s.tick(ms)
        if not p.mem["VW110"]:
            self.review_ids.clear()
        elif p.M["M7.2"] and p.VB10 == 4 and self.rx:
            self.review_ids.append(self.rx.id)
        if p.M["M3.5"] and self.alarm:
            for code in self.alarm_causes:
                self.clear_event(code)
            self.alarm_causes.clear()
            self.alarm = None
            self.frozen.clear()
        if self.rx:
            self.rx.pos = p.mem["VW30"]
            for k in range(6):
                if p.M[f"M10.{k}"]:
                    a = self.rx
                    a.slot = k
                    a.target = p.mem[f"VB{40 + k}"]
                    a.phase = "Conveying"
                    self.slots[k] = a
                    self.rx = None
                    break
        for k, a in list(self.slots.items()):
            a.pos = p.mem[f"VW{50 + 2 * k}"]
            if p.M[f"M13.{k}"]:
                a.phase = "Extend"
                a.hit = self.now
                self.cycles[a.target] = self.slots.pop(k)
        for i, a in list(self.cycles.items()):
            a.push = max(a.push, self.rams[i])
            if not a.out and p.M[f"M11.{i}"]:
                a.out = self.now
                a.phase = "Retract"
            if p.M[f"M15.{i}"]:
                self.finish(self.cycles.pop(i), "Completed")
        if p.Q["Q0.7"]:
            causes = list(self.observed_causes())
            # N31 can be a downstream effect of a trip, not a second stop.
            if not self.alarm and (
                not causes
                or p.trip_network in (11, 32, 37, 77)
                or (p.trip_network == 31 and (p.I["I0.1"] or p.I["I1.2"]))
            ):
                causes.insert(0, self.tracking_cause())
            for cause in causes:
                code = cause[0]
                if code not in self.alarm_causes:
                    self.alarm_causes[code] = cause
                    network = {
                        "E01": 238,
                        "E02": 33 if p.trip_network == 33 else 20,
                        "E03": 237,
                        "E04": 71,
                        "E12": 274,
                    }.get(code, p.trip_network)
                    if code[0] in "XRL":
                        network = (
                            174
                            + (int(code[1:]) - 1) * 6
                            + {"X": 1, "R": 2, "L": 0}[code[0]]
                        )
                    self.record(*cause, network)
        if p.Q["Q0.7"] and not self.alarm:
            self.alarm = next(iter(self.alarm_causes.values()))
            self.faults += 1
            self.frozen = self.active
            for a in self.frozen:
                a.phase = "Purge required"
                self.finish(a, "Interrupted")
            self.rx = None
            self.cycles.clear()
            self.slots.clear()
        self.update_bins(was_running)

    def export(self, path):
        if not self.flush():
            raise sqlite3.OperationalError(self.storage_error)
        # The database records the terminal position only at finish. Overlay a
        # snapshot of moving items without changing their completion status.
        snapshot = {
            a.id: (a.pos / 10, a.out - a.hit if a.out else None) for a in self.active
        }
        for tab in ("parts", "events"):
            table = "part_history" if tab == "parts" else "events"
            cur = self.db.execute(f"SELECT * FROM {table} ORDER BY id")
            with Path(path, f"{tab}.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                w = csv.writer(f)
                w.writerow([c[0] for c in cur.description])
                if tab == "events":
                    w.writerows(cur)
                else:
                    columns = {d[0]: i for i, d in enumerate(cur.description)}
                    for row in cur:
                        if row[0] in snapshot:
                            row = list(row)
                            row[columns["pos_mm"]], row[columns["extend_ms"]] = (
                                snapshot[row[0]]
                            )
                        w.writerow(row)

    def close(self):
        if not self.flush():
            raise sqlite3.OperationalError(self.storage_error)
        # A failed close must leave the running session unchanged and retryable.
        with self.db:
            for a in self.active:
                self.db.execute(
                    "UPDATE parts SET pos_mm=?,extend_ms=?,state='Interrupted on exit',finish_ms=? WHERE id=?",
                    (a.pos / 10, a.out - a.hit if a.out else None, self.now, a.id),
                )
        self.aborted += len(self.active)
        for a in self.active:
            a.end = self.now
        self.db.close()
