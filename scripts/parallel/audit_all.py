"""Six real XSim slots, rolling submission. Only the PLC clock runs accelerated."""

import csv
import json
import random
import sys
import time
import numpy as np
from rtl import ROOT, REPORT

sys.path.insert(0, str(ROOT / "hmi"))
from xsim_pool import Pool
from line_plant import Line
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference
from rtl_runtime import pixel_key


def audit():
    m = ROOT / "model/cnn5_int8"
    records = [
        s
        for s in json.loads((m / "splits_5cls.json").read_text("utf8"))
        if s["split"] == "test"
    ]
    assert len(set(s["sample_id"] for s in records)) == len(records) == 937
    random.Random(626).shuffle(records)
    with np.load(m / "integer_model.npz") as weights:
        model = dict(weights)
    line = Line(pv=17, review=11)
    for _ in range(90):
        line.tick()
    line.pulse("I0.0")
    q = {}
    coils = {}
    peak = 0

    def step():
        nonlocal peak
        line.tick()
        peak = max(peak, len(line.active))
        assert not line.alarm or line.swap_deadline is not None, line.alarm
        for station, part in line.cycles.items():
            if part.hit == line.now:
                assert line.p.Q[f"Q0.{station + 1}"] and part.id not in coils
                assert part.target == part.result["plc_code"] == station
                assert 0 <= part.pos - 1000 * (station + 1) < 31
                coils[part.id] = station
        assert all(c.cv <= c.pv for c in line.p.C)

    csv_path = REPORT / "xsim6_937.csv"
    t = time.monotonic()
    with Pool(6) as pool, csv_path.open("w", newline="", encoding="utf8") as f:

        def submit(j):
            if j > len(records):
                return
            item = records[j - 1]
            px = preprocess_rgb565(ROOT / "dataset" / item["rel_path"])[2]
            q[j] = (px, pool.submit((j - 1) % 6, px, j))

        for j in range(1, 7):
            submit(j)
        w = csv.writer(f)
        w.writerow("id sample truth s0 s1 s2 s3 s4 top1 margin lane cycles ms".split())
        for j, item in enumerate(records, 1):
            px, future = q.pop(j)
            r = future.result()
            assert (
                r["request_id"] == j and r["pixel_key"] == pixel_key(px) and r["fresh"]
            )
            assert r["time_ns"] == 2537200
            ref = run_fpga_int8_inference(px, model)
            assert all(ref[k] == r[k] for k in ref), item
            line.speed = (50, 97, 101, 150, 139)[j % 5]
            for _ in range(900):
                if line.ready:
                    break
                step()
            assert line.feed(item["sample_id"], r) and line.last.id == j
            submit(j + 6)
            w.writerow(
                [
                    j,
                    item["sample_id"],
                    item["class_id"],
                    *r["scores"],
                    r["raw_top1"],
                    r["margin"],
                    r["plc_code"],
                    r["time_ns"] // 20,
                    round(r["elapsed_ms"], 1),
                ]
            )
            if j % 25 == 0 or j < 3:
                f.flush()
                print(
                    j,
                    round(time.monotonic() - t, 1),
                    line.completed,
                    line.swap_count,
                    flush=True,
                )
    for _ in range(900):
        if not line.active and not line.alarm:
            break
        step()
    assert (
        not line.active
        and not line.alarm
        and len(coils) == sum(line.completed) == 937
        and line.aborted == 0
    )
    rows = line.db.execute(
        "SELECT id,sample,expected,station,state,pos_mm FROM parts ORDER BY id"
    ).fetchall()
    assert len(rows) == 937
    for j, sample, expected, station, state, pos in rows:
        assert (
            records[j - 1]["sample_id"] == sample
            and coils[j] + 1 == station == expected
            and state == "Completed"
        )
    with (REPORT / "xsim6_coils.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow("id sample expected station state mm".split())
        w.writerows(rows)
    stats = dict(
        frames=937,
        score_matches=4685,
        coils=len(coils),
        completed=line.completed,
        automatic_swaps=line.swap_count,
        aborted=line.aborted,
        peak=peak,
        wall_seconds=round(time.monotonic() - t, 2),
    )
    print(stats)
    (REPORT / "xsim6_summary.json").write_text(json.dumps(stats, indent=2), "utf8")
    line.close()


if __name__ == "__main__":
    audit()
