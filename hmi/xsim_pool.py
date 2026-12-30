"""One private XSim snapshot per worker. Requests contain only camera pixels."""

import os
from pathlib import Path
import hashlib
import subprocess
import time
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rtl_runtime import ROOT, parse_trace, pixel_key

RTL = ROOT / "fpga/parallel"
BIN = Path(os.environ.get("VIVADO_BIN", "E:/Vivado/2018.3/bin"))
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def compile_snapshot(folder, profile):
    src = RTL / profile if profile != "original" else ROOT / "fpga/rtl/stream"
    roms = sorted((src / "mem").glob("*.mem"))
    if {f.name for f in roms} != {f"s{i}{k}.mem" for i in range(5) for k in "wb"}:
        raise ValueError("XSim Missing weights")
    for file in roms:
        shutil.copyfile(file, folder / file.name)
    if profile == "fast":
        expected = (RTL / "v4.sha256").read_text("ascii").splitlines()
        check = [
            hashlib.sha256(
                (folder / f.name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            + "  "
            + f.name
            for f in roms
        ]
        if expected != check:
            raise ValueError("XSim Weights differ from approved V4 build")
    shutil.copyfile(RTL / "server.tcl", folder / "server.tcl")
    files = [
        ROOT / "fpga/rtl/fpga_plc_bridge.v",
        src / "cnn_stage.sv",
        src / "stream_sort.sv",
        RTL / "tb_server.sv",
    ]
    for tool, args in [
        ("xvlog", ["-sv", *map(str, files)]),
        ("xelab", ["--O2", "-timescale", "1ns/1ps", "work.tb_server", "-s", "line"]),
    ]:
        r = subprocess.run(
            [BIN / (tool + ".bat"), *args],
            cwd=folder,
            timeout=180,
            capture_output=True,
            creationflags=FLAGS,
        )
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr).decode(errors="replace")[-1600:])


def decode_reply(trace, rid, px):
    lines = trace.splitlines()
    if len(lines) != 66 or lines[0] != f"FRAME {rid}" or lines[-1] != "DONE":
        raise ValueError("XSim Invalid request ID or response length")
    if lines[1].lower() != "pix " + px.astype(">u2").tobytes().hex():
        raise ValueError("XSim Received RGB565 pixel mismatch")
    return parse_trace("\n".join(lines[2:]))


def file_operation(operation, *args, **kwargs):
    """Retry only a sharing/permission conflict on one IPC operation, never a frame."""
    until = time.monotonic() + 1.5
    while True:
        try:
            return operation(*args, **kwargs)
        except PermissionError as exc:
            if time.monotonic() >= until:
                filename = Path(exc.filename).name if exc.filename else "IPC"
                raise PermissionError(
                    f"XSim {filename} File busy or access denied"
                ) from exc
            time.sleep(0.015)


class Worker:
    def __init__(self, base, slot):
        self.dir = base.parent / str(slot)
        shutil.copytree(base, self.dir)
        self.slot = slot
        self.guard = threading.Lock()
        with (self.dir / "output.txt").open("wb") as f:
            self.proc = subprocess.Popen(
                [BIN / "xsim.bat", "line", "-tclbatch", "server.tcl"],
                cwd=self.dir,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=FLAGS,
            )

    def wait(self, name, limit=110):
        until = time.monotonic() + limit
        while time.monotonic() < until:
            if (self.dir / name).exists():
                return self.dir / name
            if self.proc.poll() is not None:
                raise RuntimeError(
                    (self.dir / "output.txt").read_text(errors="replace")[-900:]
                )
            time.sleep(0.005)
        raise TimeoutError(f"XSim {self.slot} Timeout {name}")

    def infer(self, px, rid):
        with self.guard:
            return self._infer(px, rid)

    def _infer(self, px, rid):
        if px.shape != (56, 56) or px.dtype != np.uint16:
            raise ValueError("RGB565")
        key = pixel_key(px)
        start = time.monotonic()
        file_operation(np.savetxt, self.dir / "frame.mem", px.ravel(), fmt="%04x")
        if not 0 <= rid < 2**31:
            raise ValueError("request_id")
        file_operation((self.dir / "publish").write_text, str(rid) + "\n", "ascii")
        file_operation((self.dir / "publish").rename, self.dir / "request")
        f = self.wait("response")
        trace = file_operation(f.read_text, "ascii")
        file_operation(f.unlink)
        if pixel_key(px) != key:
            raise ValueError("XSim Input pixels changed")
        r = decode_reply(trace, rid, px)
        ms = (time.monotonic() - start) * 1000
        return dict(
            r,
            request_id=rid,
            elapsed_ms=ms,
            fresh=True,
            pixel_key=key,
            origin=f"Vivado XSim {self.slot + 1} · {ms / 1000:.2f} s",
        )

    def close(self):
        (self.dir / "exit.flag").touch()
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if self.proc.poll() is None:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                    capture_output=True,
                    creationflags=FLAGS,
                )


class Pool:
    def __init__(self, n, profile="fast"):
        if profile not in ("original", "fast", "tiny") or not 1 <= n <= 8:
            raise ValueError(profile)
        self.workers = []
        self.renew_at = 0
        (ROOT / "runtime").mkdir(exist_ok=True)
        self.dir = Path(tempfile.mkdtemp(prefix="xs_", dir=ROOT / "runtime"))
        base = self.dir / "base"
        base.mkdir()
        self.executor = ThreadPoolExecutor(max_workers=n)
        try:
            compile_snapshot(base, profile)
            for slot in range(n):
                self.workers.append(Worker(base, slot))
            for w in self.workers:
                w.wait("ready", 80)
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.dir.exists():
            return
        for w in self.workers:
            (w.dir / "exit.flag").touch()
        for w in self.workers:
            w.close()
        self.executor.shutdown(wait=True, cancel_futures=True)
        if (
            self.dir.parent == ROOT / "runtime"
            and self.dir.name.startswith("xs_")
            and all(w.proc.poll() is not None for w in self.workers)
        ):
            shutil.rmtree(self.dir, ignore_errors=True)

    def keep_alive(self):
        now = time.monotonic()
        if now >= self.renew_at:
            for w in self.workers:
                (w.dir / "lease").touch()
            self.renew_at = now + 60

    def submit(self, slot, px, rid):
        return self.executor.submit(self.workers[slot].infer, px, rid)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
