"""Offline simulator for the instruction subset in the ST20 sorting program.
The AWL is the single source of network order. Time advances in simulated ms.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict


@dataclass
class TonTimer:
    pt: int
    base_ms: int = 100
    cv: int = 0  # Current value in base_ms ticks
    et_ms: float = 0.0
    q: bool = False

    def update(self, enable: bool, dt_ms: float) -> bool:
        if enable:
            self.et_ms = min(self.et_ms + dt_ms, 32767 * self.base_ms)
            self.cv = int(self.et_ms // self.base_ms)
            self.q = self.cv >= self.pt
        else:
            self.et_ms = 0.0
            self.cv = 0
            self.q = False
        return self.q


@dataclass
class CtuCounter:
    pv: int
    cv: int = 0
    prev_cu: bool = False
    q: bool = False

    def update(self, cu: bool, reset: bool) -> bool:
        if reset:
            self.cv = 0
            self.q = False
        elif cu and not self.prev_cu:
            self.cv = min(self.cv + 1, 32767)
            self.q = self.cv >= self.pv
        else:
            self.q = self.cv >= self.pv
        self.prev_cu = cu
        return self.q


class SiemensST20Engine:
    """Offline network interpreter for smart_sorting_st20.awl (CPU ST20: 12 DI / 8 DQ)."""

    def __init__(
        self,
        bin_pv: int | None = None,
        reject_pv: int | None = None,
        *,
        multi=False,
        cell=0,
        folder="factory",
    ):
        self.cell = cell
        if cell not in range(7 if folder == "twin" else 5) or (cell and not multi):
            raise ValueError("factory PLC requires multi mode")
        self.multi = multi
        self.mem = {}
        self.sensors = {}
        if multi:
            self.mem = {f"VW{i}": 0 for i in range(20, 112, 2)}
            self.mem.update({f"VB{i}": 0 for i in range(40, 46)})
            self.sensors = {
                "V13.1": False,
                "V13.2": False,
                **{f"V{b}.{i}": b == 23 for i in range(5) for b in (22, 23)},
            }
            for i in range(45, 56):
                setattr(self, f"T{i}", TonTimer(6))
        self.I: Dict[str, bool] = {
            "I0.0": False,  # BTN_START
            "I0.1": False,  # BTN_STOP
            "I0.2": False,  # BTN_ESTOP
            "I0.3": False,  # BTN_RESET
            "I0.4": False,  # SENSOR_PHOTO
            "I0.5": False,  # FPGA_CODE_B0
            "I0.6": False,  # FPGA_CODE_B1
            "I0.7": False,  # FPGA_CODE_B2
            "I1.0": False,  # FPGA_VALID
            "I1.1": False,  # FPGA_HEARTBEAT
            "I1.2": False,  # SW_MANUAL
            "I1.3": False,  # BTN_MAN_TEST
        }
        self.Q: Dict[str, bool] = {f"Q0.{i}": False for i in range(8)}
        self.M = {
            f"M{i}.{j}": False for i in range(20 if multi else 10) for j in range(8)
        }
        self.VB10 = self.VB11 = self.VB12 = 255
        self.trip_network = None
        self.link_lost = (
            False  # V13.0 is supplied by the simulated communication layer.
        )
        self.T33, self.T34 = TonTimer(10, 10), TonTimer(5, 10)
        self.T37, self.T38, self.T39 = TonTimer(60), TonTimer(30), TonTimer(30)
        self.T40, self.T41, self.T42 = TonTimer(3), TonTimer(6), TonTimer(5)
        self.T43, self.T44 = TonTimer(8), TonTimer(30)
        self.elapsed_ms = 0.0
        self.scan_count = 0
        self._edges = {}
        self.program = []
        awl = (
            Path(__file__).resolve().parents[1]
            / "plc"
            / ("line_st20.awl" if multi else "smart_sorting_st20.awl")
        )
        if cell:
            awl = awl.parent / folder / f"cell{cell}.awl"
            self.sensors.update(
                {
                    f"V{b}.{i}": False
                    for b in (
                        (24, 25, 26, 27) if cell == 1 else (30, 31, 32, 33, 34, 35, 36)
                    )
                    for i in range(8)
                }
            )
            self.mem.update(VW112=100, VW114=100)
        network = 0
        for raw in awl.read_text("ascii").splitlines():
            tokens = raw.partition("//")[0].replace(",", " ").split()
            if not tokens or tokens[0].upper().startswith("TITLE"):
                continue
            op, *args = tokens
            if op.upper() == "NETWORK":
                network = int(args[0])
            elif network and op != "END_ORGANIZATION_BLOCK":
                self.program.append((network, op, *args, *([None] * (2 - len(args)))))
        # Counter defaults come from AWL. Overrides are for the empty-bin demo only.
        initial = {
            y: int(x)
            for _, op, x, y in self.program
            if op == "MOVW" and y in ("VW90", "VW92")
        }
        presets = {
            addr: initial[pv] if pv in initial else int(pv)
            for _, op, addr, pv in self.program
            if op == "CTU"
        }
        self.C = []
        if cell > 1:
            self.hb_ok = CtuCounter(3)
            self.scan(0)
            return
        for i in range(5):
            override = bin_pv if i < 4 else reject_pv
            pv = presets[f"C{i}"] if override is None else override
            self.C.append(CtuCounter(pv))
        self.hb_ok = CtuCounter(presets["C5"])
        # Execute the mandatory first scan with idle inputs before accepting commands.
        self.scan(0)
        if multi:
            self.set_counter_presets(bin_pv or self.C[0].pv, reject_pv or self.C[4].pv)

    def set_counter_presets(self, bin_pv, reject_pv):
        if self.M["M0.0"] or self.M["M0.2"] or any(c.cv for c in self.C):
            return False
        for c in self.C[:4]:
            c.pv = bin_pv
        self.C[4].pv = reject_pv
        if self.multi:
            self.mem.update(VW90=bin_pv, VW92=reject_pv)
        return True

    def scan(self, dt_ms=20.0):
        if not 0 <= dt_ms <= 100:
            raise ValueError("scan step must be 0..100 ms")
        self.elapsed_ms += dt_ms
        prev = self.M.copy()
        counts = [c.cv for c in self.C]
        b = {
            **self.sensors,
            **self.Q,
            "SM0.0": True,
            **self.I,
            **self.M,
            "V13.0": self.link_lost,
            "SM0.1": self.scan_count == 0,
        }
        timers = {
            f"T{i}": getattr(self, f"T{i}") for i in range(37, 56 if self.multi else 45)
        }
        timers.update(T33=self.T33, T34=self.T34)
        counters = [*self.C, self.hb_ok]
        b.update({k: t.q for k, t in timers.items()})
        b.update({f"C{i}": c.q for i, c in enumerate(counters)})
        self.scan_count += 1

        def read_byte(addr):
            if addr.startswith("MB"):
                return sum(1 << bit for bit in range(8) if b[f"M{addr[2:]}.{bit}"])
            if addr in ("VB10", "VB11", "VB12"):
                return getattr(self, addr)
            if addr in self.mem:
                return self.mem[addr]
            return int(addr)

        def word(addr):
            if addr in timers:
                return timers[addr].cv
            if addr.startswith("C"):
                return counters[int(addr[1:])].cv
            return read_byte(addr)

        acc = old = False
        for net, op, x, y in self.program:
            if op in ("LD", "LDN"):
                old, acc = acc, b[x] if op == "LD" else not b[x]
            elif op == "A":
                acc = acc and b[x]
            elif op == "AN":
                acc = acc and not b[x]
            elif op == "O":
                acc = acc or b[x]
            elif op == "ON":
                acc = acc or not b[x]
            elif op == "EU":
                self._edges[net], acc = (
                    acc,
                    acc and not self._edges.get(net, False) and not b["SM0.1"],
                )
            elif op == "=":
                b[x] = acc
            elif op in ("S", "R"):
                if acc:
                    if x == "M3.6" and (op == "R" or not b[x]):
                        self.trip_network = net if op == "S" else None
                    byte, bit = map(int, x[1:].split("."))
                    for offset in range(int(y)):
                        b[f"M{byte + (bit + offset) // 8}.{(bit + offset) % 8}"] = (
                            op == "S"
                        )
            elif op == "TON":
                timers[x].pt = int(y)
                b[x] = timers[x].update(acc, dt_ms)
            elif op == "CTU":
                # CTU uses two successive LD results (CU and reset).
                counter = counters[int(x[1:])]
                if y in self.mem:
                    counter.pv = word(y)
                b[x] = counter.update(old, acc)
            elif op in ("MOVW", "MOVB", "+I") and y in self.mem:
                if acc:
                    v = word(x)
                    self.mem[y] = (
                        v if op != "+I" else (self.mem[y] + v + 32768) % 65536 - 32768
                    )
            elif op == "AW=":
                acc = acc and word(x) == word(y)
            elif op == "MOVB" and y in ("VB10", "VB11", "VB12"):
                if acc:
                    setattr(self, y, read_byte(x))
            elif op == "AB=":
                acc = acc and read_byte(x) == read_byte(y)
            elif op == "AB<":
                acc = acc and read_byte(x) < read_byte(y)
            elif op == "AB<>":
                acc = acc and read_byte(x) != read_byte(y)
            elif op == "AB>=":
                acc = acc and read_byte(x) >= read_byte(y)
            elif op == "AW>=":
                acc = acc and word(x) >= word(y)
            elif op == "AW<":
                acc = acc and word(x) < word(y)
            else:
                raise ValueError((net, op, x, y))
        self.M.update({k: b[k] for k in self.M})
        self.Q.update({k: b[k] for k in self.Q})
        if self.multi:
            return []
        out = []
        if b["M3.5"]:
            out.append("[Reset] Line clear confirmed, Reset full bins, Await start or jog. ")
        if b["M0.1"] and not prev["M0.1"]:
            out.append("[Photoeye] Tracking started, T37 Timer. ")
        if b["M0.7"] and not prev["M0.7"]:
            out.append(
                f"[Vision] Code and complement verified, Part locked VB10={self.VB10}, Target Q0.{self.VB10 + 1}"
            )
        for i, c in enumerate(self.C):
            key = f"M1.{i}"
            if b[key] and not prev[key]:
                out.append(
                    f"[Eject] T37={self.T37.cv / 10:.1f} s, Q0.{i + 1} Extend 0.5 s. "
                )
            if c.cv > counts[i]:
                out.append(f"[Count] Ejection complete, C{i}={c.cv}/{c.pv}")
        if b["T41"] and not prev["M3.6"]:
            out.append("[Photoeye] Photoeye blocked for 600 ms. ")
        if b["T42"] and not prev["M3.6"]:
            out.append("[Communication] VALID High for 500 ms. ")
        if b["M0.3"] and not prev["M0.3"]:
            out.append("[Link loss] Link or heartbeat fault, Stopped. Wait for stable transitions before reset. ")
        if b["M0.4"] and not prev["M0.4"]:
            out.append("[Bin full] Part complete, Change bin and reset. ")
        if b["M3.6"] and not prev["M3.6"]:
            out.append(
                "[Tracking aborted] Heartbeat unstable, Overlap, Frame validation failed, Timeout or stop. Clear line and reset. "
            )
        if b["I0.2"] and not prev["M0.2"]:
            out.append("[E-Stop] Motion inhibited, Release E-stop and verify line clear. ")
        return out
