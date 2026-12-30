"""Windows Verilator worker. One outstanding camera request, no image cache."""

import hashlib
import json
import mmap
import time
import uuid
import numpy as np
from PySide6.QtCore import QObject, QProcess, QTimer, Signal
from rtl_runtime import ROOT, parse_trace, pixel_key

ACCEL = ROOT / "fpga/accelerated"
ROM = ROOT / "fpga/rtl/stream/mem"
EXE = ACCEL / "bin/stream_worker.exe"
MANIFEST = ACCEL / "bin/build.json"


def hashes():
    files = [
        ACCEL / "driver.cpp",
        ACCEL / "compile.cmd",
        ROOT / "fpga/rtl/fpga_plc_bridge.v",
        ROM.parent / "cnn_stage.sv",
        ROM.parent / "stream_sort.sv",
        *sorted(ROM.glob("*.mem")),
        *sorted((ROOT / "fpga/rtl/npu_full/mem").glob("*.mem")),
        EXE,
    ]
    return {
        f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }


def verify_build():
    if hashes() != json.loads(MANIFEST.read_text("utf8"))["files"]:
        raise ValueError("RTL or weights changed, Run scripts/build_stream.py")


class StreamRunner(QObject):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.process = None
        self.pending = None
        self.name = "Local\\Sorter_" + uuid.uuid4().hex
        self.shm = mmap.mmap(-1, 56 * 56 * 2, tagname=self.name)
        self.frame = np.ndarray((56, 56), dtype="<u2", buffer=self.shm)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.fail("Verilator Simulation timeout"))

    def submit(self, px, *, request_id):
        if self.pending is not None:
            raise RuntimeError("Camera busy")
        if px.shape != self.frame.shape or px.dtype != self.frame.dtype:
            raise ValueError("Requires 56×56 RGB565")
        if px is not self.frame:
            np.copyto(self.frame, px)
        self.pending = (request_id, pixel_key(self.frame), time.monotonic())
        self.output = bytearray()
        self.timer.start(15000)
        if self.process is None:
            verify_build()
            p = self.process = QProcess(self)
            p.setWorkingDirectory(str(ROM))
            p.setProcessChannelMode(QProcess.MergedChannels)
            p.readyReadStandardOutput.connect(lambda: self.receive(p))
            p.errorOccurred.connect(
                lambda *_: self.fail(p.errorString()) if self.process is p else None
            )
            p.finished.connect(
                lambda code, *_: (
                    self.fail(f"Verilator Exit {code}") if self.process is p else None
                )
            )
            p.start(str(EXE), ["--shm", self.name])
        if (
            self.process is not None
            and self.process.write(f"{request_id}\n".encode("ascii")) < 0
        ):
            self.fail("Failed to send frame ID")

    def receive(self, p):
        if self.process is not p:
            return
        if self.pending is None:
            self.fail("Orphan result")
            return
        self.output.extend(bytes(p.readAllStandardOutput()))
        if len(self.output) > 16384:
            self.fail("RTL Invalid response length")
            return
        if not self.output.endswith(b"DONE\r\n") and not self.output.endswith(
            b"DONE\n"
        ):
            return
        number, key, start = self.pending
        try:
            lines = self.output.decode("ascii").splitlines()
            if lines[0] != f"FRAME {number}" or key != pixel_key(self.frame):
                raise ValueError("Request ID or image changed")
            result = parse_trace("\n".join(lines))
        except (ValueError, IndexError) as exc:
            self.fail(str(exc))
            return
        self.timer.stop()
        self.pending = None
        elapsed = (time.monotonic() - start) * 1000
        self.completed.emit(
            dict(
                result,
                origin=f"Verilator · {elapsed:.1f} ms",
                fresh=True,
                pixel_key=key,
                request_id=number,
                elapsed_ms=elapsed,
            )
        )

    def cancel(self):
        self.timer.stop()
        self.pending = None
        p, self.process = self.process, None
        if p is not None:
            p.kill()
            p.waitForFinished(1500)
            p.deleteLater()

    def fail(self, reason):
        self.cancel()
        self.failed.emit(reason)

    def close(self):
        self.cancel()
        self.frame = None
        self.shm.close()
