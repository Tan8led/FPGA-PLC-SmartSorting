"""Contrast single-circuit threading with the separate per-item pool."""

from check_rtl import build, preprocess_rgb565, parse_trace, run_fpga_int8_inference
from rtl import ROOT, DIR, REPORT
import numpy as np
import json
import time
import subprocess
import tempfile

src = ROOT / "model/cnn5_int8"
samples = [
    s
    for s in json.loads((src / "splits_5cls.json").read_text("utf8"))
    if s["split"] == "test"
][:12]
frames = [preprocess_rgb565(ROOT / "dataset" / s["rel_path"])[2] for s in samples]
with np.load(src / "integer_model.npz") as z:
    model = dict(z)
summary = []
binaries = {n: build("fast", n) for n in (1, 2, 4)}
with tempfile.TemporaryDirectory() as tmp:
    pixels = ROOT / tmp / "test.rgb"
    pixels.write_bytes(b"".join(x.tobytes() for x in frames))
    for n, exe in binaries.items():
        start = time.perf_counter()
        run = subprocess.run(
            [exe, "--batch", pixels],
            cwd=DIR / "fast/mem",
            capture_output=True,
            timeout=90,
            check=True,
        )
        seconds = time.perf_counter() - start
        rows = run.stdout.decode().split("FRAME ")[1:]
        assert len(rows) == len(frames)
        for frame, trace in zip(frames, rows):
            r = parse_trace(trace)
            assert r["scores"] == run_fpga_int8_inference(frame, model)["scores"]
        summary.append(
            dict(
                threads=n,
                frames=len(rows),
                seconds=seconds,
                ms_per_frame=seconds * 1000 / len(rows),
            )
        )
        print(summary[-1], flush=True)
        (REPORT / "threads.json").write_text(json.dumps(summary, indent=2))
