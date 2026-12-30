"""Warm pool sweep. Two back-to-back waves; originals chosen before each wave."""

import sys
import json
import time
import random
from rtl import ROOT, REPORT
import numpy as np

sys.path.insert(0, str(ROOT / "hmi"))
from xsim_pool import Pool
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference

profile = sys.argv[1]
counts = list(map(int, sys.argv[2:] or [1, 2, 4, 6, 8]))
src = ROOT / "model/cnn5_int8"
samples = [
    r["rel_path"]
    for r in json.loads((src / "splits_5cls.json").read_text("utf8"))
    if r["split"] == "test"
]
with np.load(
    (ROOT / "model/cnn5_tiny" if profile == "tiny" else src) / "integer_model.npz"
) as data:
    model = dict(data)
rows = []
start = time.monotonic()
with Pool(max(counts), profile) as pool:
    print("ready", pool.dir, round(time.monotonic() - start, 2), flush=True)
    for n in counts:
        rng = random.Random(402)
        details = []
        for wave in range(2):
            paths = rng.sample(samples, n)
            frames = [preprocess_rgb565(ROOT / "dataset" / path)[2] for path in paths]
            t = time.monotonic()
            jobs = [pool.submit(i, px, i + wave * n) for i, px in enumerate(frames)]
            results = [f.result() for f in jobs]
            duration = time.monotonic() - t
            for px, r in zip(frames, results):
                ref = run_fpga_int8_inference(px, model)
                for k in ref:
                    assert ref[k] == r[k], (k, ref[k], r[k])
            details.append(
                dict(
                    wall=duration,
                    paths=paths,
                    ms=[round(r["elapsed_ms"], 2) for r in results],
                    scores=[r["scores"] for r in results],
                    ns=[r["time_ns"] for r in results],
                )
            )
        elapsed = sum(d["wall"] for d in details)
        item = dict(
            workers=n,
            frames=2 * n,
            seconds=round(elapsed, 3),
            interval=round(elapsed / (2 * n), 3),
            per_frame_ms=round(float(np.mean([d["ms"] for d in details])), 2),
        )
        print(item, flush=True)
        rows.append(dict(item, waves=details))
        (REPORT / (profile + "_pool.json")).write_text(json.dumps(rows, indent=2))
