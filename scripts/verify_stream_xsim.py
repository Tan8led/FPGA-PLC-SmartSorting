"""Use both XSim snapshots to check one identical raw frame."""

import sys
import time
import subprocess
import shutil
import json
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from rtl_runtime import parse_trace, pixel_key, FILES, ROM  # noqa: E402
from smart_sorting_hmi import preprocess_rgb565  # noqa: E402

bin_dir = Path(
    next((v for v in sys.argv[1:] if v != "--reset-only"), "E:/Vivado/2018.3/bin")
)
out = ROOT / "docs/multi/validation/accel"
out.mkdir(parents=True, exist_ok=True)
rtl = ROOT / "fpga/rtl"
fast = [
    rtl / "fpga_plc_bridge.v",
    rtl / "stream/cnn_stage.sv",
    rtl / "stream/stream_sort.sv",
    ROOT / "fpga/tb/tb_stream.sv",
]
px = preprocess_rgb565(ROOT / "dataset/splits_10cls/test/nailong/nailong_0799.jpg")[2]
assert np.array_equal(
    px.ravel(),
    np.array(
        [int(x, 16) for x in (ROOT / "fpga/accelerated/frame.mem").read_text().split()]
    ),
)
ref = json.loads((out.parent / "live_405/frame.json").read_text("utf8"))
assert pixel_key(px) == ref["pixel_key"]
stats = {}
for name, files, mem, top in [
    ("original", FILES, ROM, "tb_hmi"),
    ("stream", fast, rtl / "stream/mem", "tb_stream"),
    (
        "reset",
        fast[:-1] + [ROOT / "fpga/tb/tb_stream_reset.sv"],
        rtl / "stream/mem",
        "tb_stream_reset",
    ),
]:
    if "--reset-only" in sys.argv and name != "reset":
        continue
    with tempfile.TemporaryDirectory(dir=ROOT / "runtime") as tmp:
        p = Path(tmp)
        np.savetxt(p / "frame.mem", px.ravel(), fmt="%04x")
        for f in mem.glob("*.mem"):
            shutil.copyfile(f, p / f.name)
        (p / "args.txt").write_text("-testplusarg FRAME=frame.mem\n-R\n", "ascii")
        stats[name] = {}
        for app, args in [
            ("xvlog", ["-sv", *map(str, files)]),
            ("xelab", ["-timescale", "1ns/1ps", "work." + top, "-s", "sorter_test"]),
            ("xsim", ["sorter_test", "-f", "args.txt"]),
        ]:
            start = time.perf_counter()
            run = subprocess.run(
                [bin_dir / (app + ".bat"), *args],
                cwd=p,
                capture_output=True,
                timeout=480,
            )
            stats[name][app] = round(time.perf_counter() - start, 3)
            log = (run.stdout + run.stderr).decode("utf8", "replace")
            if run.returncode:
                raise RuntimeError(log[-1500:])
        if name == "reset":
            assert (
                "PASS partial frame" in log
                and "Fatal:" not in log
                and "ERROR:" not in log
            ), log[-1000:]
            (out / "xsim_reset.txt").write_text(log, "utf8")
            print("Reset PASS", flush=True)
            continue
        result = parse_trace(log)
        for k, v in result.items():
            if k != "time_ns":
                assert json.loads(json.dumps(v)) == ref[k], k
        stats[name]["time_ns"] = result["time_ns"]
        (out / ("xsim_" + name + ".txt")).write_text(log, "utf8")
        print(name, stats[name], flush=True)
if "--reset-only" not in sys.argv:
    (out / "xsim.json").write_text(json.dumps(stats, indent=2), "utf8")
