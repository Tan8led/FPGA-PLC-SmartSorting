"""Replay original pixels through each candidate's synthesized-source RTL using
multiple independent Verilator CPU processes, then verify the PLC dispatch."""

import sys
from pathlib import Path
import json
import csv
import tempfile
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rtl import DIR, ROOT, REPORT

sys.path.insert(0, str(ROOT / "hmi"))
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference
from rtl_runtime import parse_trace
from line_plant import Line


def build(tag, threads=1):
    label = tag if threads == 1 else f"{tag}_t{threads}"
    exe = ROOT / "runtime" / ("parallel_" + label) / "sorter.exe"
    cmd = (ROOT / "fpga/accelerated/compile.cmd").read_text()
    cmd = (
        cmd.replace(r'cd /d "%~dp0..\.."', f'cd /d "{ROOT}"')
        .replace("build_stream", "parallel_" + label)
        .replace("fpga/rtl/stream/", "fpga/parallel/" + tag + "/")
        .replace("/MP6", "/MP3")
    )
    with tempfile.TemporaryDirectory(dir=ROOT / "runtime") as tmp:
        f = ROOT / "runtime" / tmp / "build.cmd"
        if threads > 1:
            driver = Path(tmp) / "driver.cpp"
            driver.write_text(
                (ROOT / "fpga/accelerated/driver.cpp")
                .read_text()
                .replace("c.threads(1)", f"c.threads({threads})")
            )
            cmd = cmd.replace("--cc -O3", f"--cc --threads {threads} -O3").replace(
                r"..\..\fpga\accelerated\driver.cpp", f'"{driver}"'
            )
        f.write_text(cmd)
        subprocess.run([f], cwd=ROOT, check=True)
    return exe


def check(tag, workers=6):
    exe = build(tag)
    with np.load(
        ROOT
        / "model"
        / ("cnn5_int8" if tag == "fast" else "cnn5_tiny")
        / "integer_model.npz"
    ) as data:
        model = dict(data)
    samples = [
        x
        for x in json.loads(
            (ROOT / "model/cnn5_int8/splits_5cls.json").read_text("utf8")
        )
        if x["split"] == "test"
    ]
    assert len(samples) == 937
    pix = [preprocess_rgb565(ROOT / "dataset" / s["rel_path"])[2] for s in samples]

    def infer(chunk):
        with tempfile.TemporaryDirectory(dir=ROOT / "runtime") as tmp:
            f = ROOT / "runtime" / tmp / "frames.rgb"
            f.write_bytes(b"".join(px.tobytes() for px in chunk))
            p = subprocess.run(
                [exe, "--batch", f],
                cwd=DIR / tag / "mem",
                capture_output=True,
                check=True,
                timeout=90,
            )
            frames = p.stdout.decode().split("FRAME ")[1:]
            assert len(chunk) == len(frames)
            assert all(
                int(frame.splitlines()[0]) == i + 1 for i, frame in enumerate(frames)
            )
            return [parse_trace(r) for r in frames]

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [
            r
            for part in pool.map(
                infer, [pix[i : i + 32] for i in range(0, len(pix), 32)]
            )
            for r in part
        ]
    seconds = time.perf_counter() - start
    line = Line(pv=999, review=999)
    for _ in range(90):
        line.tick()
    line.pulse("I0.0")
    coils = {}

    def step():
        line.tick()
        assert not line.alarm
        for k, p in line.cycles.items():
            if p.hit == line.now:
                assert line.p.Q[f"Q0.{k + 1}"] and p.id not in coils
                coils[p.id] = k

    for sample, px, r in zip(samples, pix, results):
        ref = run_fpga_int8_inference(px, model)
        assert all(ref[k] == r[k] for k in ref), (sample, r, ref)
        while not line.ready:
            step()
        assert line.feed(sample["sample_id"], dict(r, origin=tag))
    for _ in range(500):
        step()
    assert len(coils) == sum(line.completed) == len(results) == 937 and not line.active
    with (REPORT / (tag + "_937.csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow("sample truth s0 s1 s2 s3 s4 top1 margin target coil cycles".split())
        for j, (s, r) in enumerate(zip(samples, results), 1):
            assert coils[j] == r["plc_code"]
            w.writerow(
                [
                    s["sample_id"],
                    s["class_id"],
                    *r["scores"],
                    r["raw_top1"],
                    r["margin"],
                    r["plc_code"],
                    f"Q0.{coils[j] + 1}",
                    r["time_ns"] // 20,
                ]
            )
    stats = dict(
        frames=937,
        score_matches=4685,
        workers=workers,
        batch_seconds=seconds,
        completed=line.completed,
        cycles=results[0]["time_ns"] // 20,
        accuracy=sum(s["class_id"] == r["raw_top1"] for s, r in zip(samples, results))
        / 937,
    )
    print(stats, flush=True)
    (REPORT / (tag + "_937.json")).write_text(json.dumps(stats, indent=2))
    line.close()


if __name__ == "__main__":
    for tag in ("fast", "tiny"):
        check(tag)
