"""Upstream image -> Icarus NPU and PLC bridge -> timed bus samples."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import time
import numpy as np
from PySide6.QtCore import QObject, QProcess, QTimer, Signal

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "fpga/rtl"
ROM = RTL / "npu_full/mem"
BIN = ROOT / "tools/iverilog/bin"
FILES = [
    *sorted((RTL / "npu_full").glob("*.sv")),
    RTL / "fpga_plc_bridge.v",
    ROOT / "fpga/tb/tb_hmi.sv",
]
FIXTURES = ROOT / "docs/validation/rtl_frames"


def fingerprint():
    h = hashlib.sha256()
    for f in [*FILES, *sorted(ROM.glob("*.mem"))]:
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def pixel_key(px):
    return hashlib.sha256(np.ascontiguousarray(px, dtype="<u2")).hexdigest()


def parse_trace(text):
    scores, bus, decision = [], [], None
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "S":
            i, val = map(int, fields[1:])
            if (
                i != len(scores)
                or not -(1 << 31) <= val < (1 << 31)
                or decision is not None
            ):
                raise ValueError("Invalid score order")
            scores.append(val)
        elif fields[0] == "B":
            i, valid, code = map(int, fields[1:])
            if i != len(bus) or valid not in (0, 1) or not 0 <= code <= 7:
                raise ValueError("Invalid waveform samples")
            bus.append((bool(valid), code))
        elif fields[0] == "R":
            if decision is not None or len(scores) != 5 or bus:
                raise ValueError("RTL Invalid decision order")
            decision = tuple(map(int, fields[1:]))
    if (
        len(scores) != 5
        or len(bus) != 57
        or decision is None
        or "DONE" not in text.splitlines()
        or "ERROR:" in text
    ):
        raise ValueError("RTL Incomplete data")
    raw, margin, rejected, lane, time_ns = decision
    if not (0 <= lane <= 4 and 0 <= raw <= 4 and rejected in (0, 1) and margin >= 0):
        raise ValueError("RTL Output out of range")
    # Validate the declared decision and every bridge sample, including the
    # 10 ms samples between PLC scans. Never substitute a computed result.
    first, second = sorted(range(5), key=scores.__getitem__, reverse=True)[:2]
    reject = first != 4 and margin < 11500
    if (
        raw != first
        or margin != scores[first] - scores[second]
        or rejected != reject
        or lane != (4 if reject else first)
        or time_ns <= 0
    ):
        raise ValueError("RTL Scores, Invalid station or reject flag")
    if any(
        sample != (4 <= i < 20 or 30 <= i < 46, lane ^ 7 if 25 <= i < 51 else lane)
        for i, sample in enumerate(bus)
    ):
        raise ValueError("RTL Decision and bus mismatch")
    return dict(
        scores=scores,
        raw_top1=raw,
        margin=margin,
        low_conf_reject=bool(rejected),
        plc_code=lane,
        trace=bus,
        time_ns=time_ns,
    )


class RtlRunner(QObject):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, parent, *, use_cache=False):
        super().__init__(parent)
        self.process = None
        self.folder = TemporaryDirectory(prefix="sorting-")
        self.directory = Path(self.folder.name)
        self.use_cache = use_cache
        self.request_id = None
        self.version = fingerprint()
        self.cache = {}
        self.warm_paths = set()
        index = FIXTURES / "index.json"
        self.cache_errors = []
        if self.use_cache and index.is_file():
            try:
                obj = json.loads(index.read_text("utf8"))
                records = obj["frames"].items() if obj["rtl"] == self.version else ()
            except (ValueError, KeyError, TypeError, AttributeError, OSError):
                self.cache_errors.append(index.name)
                records = ()
            for key, rec in records:
                try:
                    f = FIXTURES / rec["log"]
                    data = f.read_bytes()
                    if hashlib.sha256(data).hexdigest() != rec["sha256"]:
                        raise ValueError("Waveform validation failed")
                    result = parse_trace(data.decode("utf8"))
                    if not isinstance(rec["rel_path"], str):
                        raise ValueError("Invalid image path")
                    self.warm_paths.add(rec["rel_path"])
                    self.cache[key] = result
                except (OSError, ValueError, KeyError, TypeError):
                    self.cache_errors.append(key)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.fail("RTL Simulation timeout"))
        self.compiled = False

    def submit(self, px, *, request_id=None):
        if self.process is not None:
            raise RuntimeError("RTL busy")
        self.key = pixel_key(px)
        self.request_id = request_id
        if self.use_cache and self.key in self.cache:
            self.completed.emit(
                dict(self.cache[self.key], origin="RTL Waveform replay", fresh=False)
            )
            return
        self.started = time.monotonic()
        np.savetxt(self.directory / "frame.mem", px.ravel(), fmt="%04x")
        self.launch(not self.compiled)

    def launch(self, compile_first):
        p = self.process = QProcess(self)
        p.setWorkingDirectory(str(ROM))
        p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.errorOccurred.connect(
            lambda e: self.fail(p.errorString()) if self.process is p else None
        )
        p.finished.connect(lambda code, status: self.finish(p, compile_first, code))
        self.timer.start(60_000 if compile_first else 2_100_000)
        out = str(self.directory / "sim.vvp")
        if compile_first:
            p.start(
                str(BIN / "iverilog.exe"),
                ["-g2012", "-s", "tb_hmi", "-o", out, *map(str, FILES)],
            )
        else:
            p.start(
                str(BIN / "vvp.exe"),
                [out, "+FRAME=" + (self.directory / "frame.mem").as_posix()],
            )

    def finish(self, p, compile_first, code):
        if self.process is not p:
            return
        self.timer.stop()
        msg = bytes(p.readAllStandardOutput()).decode("utf8", "replace")
        self.process = None
        p.deleteLater()
        if code:
            self.fail(msg[-350:] or f"Icarus Exit code {code}")
            return
        if compile_first:
            self.compiled = True
            self.launch(False)
            return
        try:
            result = parse_trace(msg)
        except ValueError as exc:
            self.fail(str(exc))
            return
        if self.use_cache:
            self.cache[self.key] = result
        self.completed.emit(
            dict(
                result,
                origin=f"full RTL · {time.monotonic() - self.started:.1f} s",
                fresh=True,
                request_id=self.request_id,
                pixel_key=self.key,
            )
        )

    def cancel(self):
        self.timer.stop()
        p, self.process = self.process, None
        if p is not None:
            p.kill()
            p.waitForFinished(1500)
            p.deleteLater()

    def fail(self, message):
        self.cancel()
        self.failed.emit(message)

    def close(self):
        self.cancel()
        self.folder.cleanup()
