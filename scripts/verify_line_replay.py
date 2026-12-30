"""Replay saved decisions at varying belt speeds. No CNN inference in this test."""

import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line  # noqa: E402
from rtl_runtime import RtlRunner  # noqa: E402


def run():
    rng = random.Random(402)
    with (ROOT / "docs/validation/routing_937.csv").open(encoding="utf-8-sig") as f:
        jobs = list(csv.DictReader(f))
    assert len(jobs) == 937
    rng.shuffle(jobs)
    r = RtlRunner(None, use_cache=True)
    traces = {v["plc_code"]: v["trace"] for v in r.cache.values()}
    r.close()
    assert len(traces) == 5
    line = Line(pv=999, review=999)
    p = line.p
    for _ in range(100):
        line.tick()
    line.pulse("I0.0")
    reference = {}
    shots = {}
    prior = set()
    results = []
    peak = 0
    for step in range(130000):
        if step % 23 == 0:
            line.speed = rng.randint(50, 150)
        if step % 1301 == 0:
            line.pause(True)
        if step % 1301 == 48:
            line.pause(False)
        if line.ready and jobs:
            j = jobs.pop()
            c = int(j["rtl_code"])
            assert int(j["rtl_inverse"]) == c ^ 7
            assert line.feed(j["sample_id"], dict(plc_code=c, trace=traces[c]))
            reference[line.last.id] = j
        line.tick()
        assert not line.alarm, line.alarm
        peak = max(peak, len(line.active))
        for a in line.active:
            assert a.pos == line.distance - a.entry
        on = {i for i in range(5) if p.Q[f"Q0.{i + 1}"]}
        for i in on - prior:
            a = line.cycles[i]
            assert a.id not in shots and a.hit == line.now
            assert int(reference[a.id]["rtl_code"]) == i
            assert 0 <= a.pos - (i + 1) * 1000 < 30
            shots[a.id] = (i, a.pos, a.hit)
        prior = on
        for i in range(5):
            if not p.M[f"M15.{i}"]:
                continue
            assert p.sensors[f"V23.{i}"] and not p.Q[f"Q0.{i + 1}"]
            part = line.db.execute(
                "SELECT id,station,extend_ms,return_ms FROM parts WHERE finish_ms=? AND station=?",
                (line.now, i + 1),
            ).fetchone()
            id_, station, ext, ret = part
            lane, pos, hit = shots[id_]
            row = reference[id_]
            assert lane == i and station == i + 1 and ext + ret == line.now - hit
            results.append(
                (
                    id_,
                    row["sample_id"],
                    row["truth"],
                    lane,
                    f"Q0.{station}",
                    hit,
                    pos / 10,
                    round(pos / 10 - 100 * station, 1),
                    ext,
                    ret,
                    line.now,
                )
            )
        if not jobs and not line.active:
            break
    expected = Counter(int(j["rtl_code"]) for j in reference.values())
    assert [expected[i] for i in range(5)] == line.completed == [c.cv for c in p.C]
    assert len(set(row[0] for row in results)) == len(results) == len(shots) == 937
    with (ROOT / "docs/multi/validation/dispatch_937.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        out = csv.writer(f)
        out.writerow(
            "id sample truth rtl_code coil trigger_ms position_mm overshoot_mm extend_ms return_ms confirmed_ms".split()
        )
        out.writerows(results)
    print(
        "PASS 937 archived decisions + matching per-code RTL bus samples -> 269 AWL networks"
    )
    print(
        "Counts",
        line.completed,
        "peak parts",
        peak,
        "max overshoot (mm)",
        max(row[7] for row in results),
        "simulated seconds",
        line.run_ms / 1000,
    )
    line.close()


if __name__ == "__main__":
    run()
