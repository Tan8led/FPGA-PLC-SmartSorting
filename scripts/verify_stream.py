"""Every original test frame through compiled RTL, then dispatch through AWL."""

import json
import csv
import time
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference  # noqa: E402
from rtl_runtime import parse_trace  # noqa: E402
from line_plant import Line  # noqa: E402

OUT = ROOT / "docs/multi/validation/accel"


def main():
    md = ROOT / "model/cnn5_int8"
    with np.load(md / "integer_model.npz") as data:
        model = dict(data)
    samples = [
        x
        for x in json.loads((md / "splits_5cls.json").read_text("utf8"))
        if x["split"] == "test"
    ]
    assert len(samples) == len({x["sample_id"] for x in samples}) == 937
    t = 0
    records = []
    line = Line(pv=999, review=999)
    for _ in range(90):
        line.tick()
    line.pulse("I0.0")
    jobs = {}

    def step():
        line.tick()
        assert not line.alarm, line.alarm
        for i, p in line.cycles.items():
            if p.hit == line.now:
                assert line.p.Q[f"Q0.{i + 1}"] and p.id not in jobs
                jobs[p.id] = i

    with tempfile.TemporaryDirectory() as d:
        batch = Path(d) / "input.rgb565"
        for i in range(0, len(samples), 64):
            items = samples[i : i + 64]
            pixels = [
                preprocess_rgb565(ROOT / "dataset" / x["rel_path"])[2] for x in items
            ]
            batch.write_bytes(b"".join(px.tobytes() for px in pixels))
            start = time.perf_counter()
            run = subprocess.run(
                [ROOT / "fpga/accelerated/bin/stream_worker.exe", "--batch", batch],
                cwd=ROOT / "fpga/rtl/stream/mem",
                capture_output=True,
                timeout=120,
                check=True,
            )
            t += time.perf_counter() - start
            frames = run.stdout.decode().split("FRAME ")[1:]
            assert len(frames) == len(items)
            for j, (x, px, frame) in enumerate(zip(items, pixels, frames)):
                assert int(frame.splitlines()[0]) == j + 1
                res = parse_trace(frame)
                ref = run_fpga_int8_inference(px, model)
                for k in (
                    "scores",
                    "margin",
                    "raw_top1",
                    "low_conf_reject",
                    "plc_code",
                ):
                    assert res[k] == ref[k], (x["sample_id"], k, res[k], ref[k])
                while not line.ready:
                    step()
                assert line.feed(x["sample_id"], dict(res, origin="Verilator"))
                records.append(
                    [
                        x["sample_id"],
                        *res["scores"],
                        res["raw_top1"],
                        res["margin"],
                        res["plc_code"],
                        res["time_ns"] // 20,
                    ]
                )
            print(len(records), "verified", flush=True)
    for _ in range(500):
        step()
    assert not line.active and len(jobs) == 937 and sum(line.completed) == 937
    assert (
        line.db.execute(
            "SELECT count(*) FROM parts WHERE state='Completed' AND expected=station"
        ).fetchone()[0]
        == 937
    )
    with (OUT / "rtl_937.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow("sample s0 s1 s2 s3 s4 top1 margin lane cycles coil".split())
        for i, r in enumerate(records, 1):
            assert r[8] == jobs[i]
            w.writerow([*r, f"Q0.{jobs[i] + 1}"])
    print(
        json.dumps(
            dict(
                frames=len(records),
                score_matches=5 * len(records),
                valid_bus_frames=len(records),
                confirmed=line.completed,
                cycles=sorted({r[-1] for r in records}),
                batch_seconds=round(t, 3),
                batch_ms_per_frame=round(t * 1000 / len(records), 3),
            )
        )
    )
    line.close()


if __name__ == "__main__":
    main()
