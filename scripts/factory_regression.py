"""Offline control regression against archived XSim outputs. Never used by the HMI."""

import csv
import json
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from factory import FactoryLine  # noqa: E402


def run():
    path = ROOT / "docs/multi/validation/parallel/xsim6_937.csv"
    with path.open(encoding="utf-8-sig") as fp:
        cases = list(csv.DictReader(fp))
    assert len(cases) == 937
    f = FactoryLine()
    f.resize(3, 80)
    n = 0
    peak = 0
    try:
        for _ in range(100):
            f.tick()
        f.pulse("I0.0")
        for step in range(400000):
            f.demand = 6 if step % 3000 < 2000 else 1
            if f.ready and n < len(cases):
                r = cases[n]
                assert f.feed(r["sample"], dict(plc_code=int(r["lane"])))
                n += 1
            f.tick()
            peak = max(peak, len(f.active))
            assert not f.alarm and not f.aborted
            if step % 50 == 0:
                f.audit()
            if (
                n == len(cases)
                and not f.active
                and not f.job
                and not any(c.q for c in f.p.C)
                and len(f.shipped) + len(f.reviewed) == len(f.boxes)
            ):
                break
        else:
            raise TimeoutError((n, f.pending(), f.job, f.cars))
        assert f.audit()
        rows = f.db.execute(
            "select id,sample,station,pos_mm,state from parts order by id"
        ).fetchall()
        for (k, name, station, pos, state), r in zip(rows, cases, strict=True):
            assert (
                name == r["sample"]
                and station == int(r["lane"]) + 1
                and state == "Completed"
            )
            assert 0 <= pos - 100 * station < 3.01
        result = {v + 1: int(x["lane"]) for v, x in enumerate(cases)}
        routed = {i: b.lane for b in f.boxes.values() for i in b.parts}
        routed.update({i: k for k, parts in enumerate(f.partial) for i in parts})
        assert routed == result
        counts = Counter(result.values())
        assert len(f.shipped) == sum(counts[k] // 4 for k in range(4))
        assert len(f.reviewed) == counts[4] // 3
        report = dict(
            mode="Archived decisions, controls only",
            cases=n,
            completed=f.completed,
            peak_active=peak,
            shipped=len(f.shipped),
            review=len(f.reviewed),
            partial=[len(p) for p in f.partial],
            aborted=f.aborted,
            commits=f.commits,
        )
        print(report)
        (ROOT / "docs/factory/control937.json").write_text(
            json.dumps(report, indent=2), "utf8"
        )
    finally:
        f.close()


if __name__ == "__main__":
    run()
