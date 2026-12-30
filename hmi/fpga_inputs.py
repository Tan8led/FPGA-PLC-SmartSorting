"""Simulated FPGA and photo sensor. Only drive the ST20's inputs."""


class SimulatedSource:
    def __init__(self, plc):
        self.plc = plc
        self.clock_ms = 0
        self.hb_enabled = True
        self.link_up = True
        self.drop_result = False
        self.pending = None
        self.trace = None
        self.photo_ms = 0
        self.purge_ms = None

    def code(self, value):
        for i in range(3):
            self.plc.I[f"I0.{5 + i}"] = bool(value & (1 << i))

    @property
    def busy(self):
        return bool(self.pending or self.photo_ms or self.purge_ms is not None)

    @property
    def can_feed(self):
        return not (
            self.busy
            or self.plc.Q["Q0.7"]
            or not self.plc.M["M0.5"]
            or self.plc.M["M0.1"]
            or self.plc.T37.cv
        )

    def feed(self, value, delay_ms=60, inverse=None, trace=None):
        if not self.can_feed:
            return False
        self.photo_ms = 260
        self.plc.I["I0.4"] = True
        if self.link_up and not self.drop_result:
            self.trace = trace
            self.pending = (value, value ^ 7 if inverse is None else inverse, -delay_ms)
        return True

    def before_scan(self, ms):
        p = self.plc
        p.link_lost = not self.link_up
        if self.link_up and self.hb_enabled:
            self.clock_ms += ms
            if self.clock_ms >= 500:
                self.clock_ms -= 500
                p.I["I1.1"] = not p.I["I1.1"]
        if not self.link_up or p.Q["Q0.7"]:
            self.pending = self.trace = None
            p.I["I1.0"] = False
            if self.link_up:
                age = self.purge_ms or 0
                self.code(6 if age < 200 else 7)
                self.purge_ms = (age + ms) % 2000
            else:
                self.purge_ms = None
                self.code(0)
        elif self.purge_ms is not None:
            self.purge_ms = None
            self.code(4)
        elif self.pending:
            # Times are relative to the first VALID rise. Data precedes it by 40 ms.
            value, inv, age = self.pending
            age += ms
            if self.trace is not None:
                # Sample the actual accelerated bridge output at the PLC scan instant.
                if age >= -40:
                    index = min(int((age + 40) // 10), len(self.trace) - 1)
                    p.I["I1.0"], data = self.trace[index]
                    self.code(data)
            else:
                # Direct-drive fixtures for independent PLC protocol tests.
                if age >= -40:
                    self.code(inv if 210 <= age < 470 else value)
                p.I["I1.0"] = 0 <= age < 160 or 260 <= age < 420
            self.pending = None if age >= 520 else (value, inv, age)

    def after_scan(self, ms):
        if self.photo_ms:
            self.photo_ms = max(0, self.photo_ms - ms)
            if not self.photo_ms:
                self.plc.I["I0.4"] = False

    def tick(self, ms=20):
        self.before_scan(ms)
        events = self.plc.scan(ms)
        self.after_scan(ms)
        return events
