"""Independent PLC-only stress test using the six-worker acceptance log. No production imports this."""

import csv
import hashlib
import json
import sys
from itertools import groupby
from rtl import ROOT, REPORT

sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line
from rtl_runtime import FIXTURES, parse_trace


def run(rows, frames, enable):
    line = Line(pv=17, review=11)
    assert line.quality_mode(enable)
    for _ in range(90):
        line.tick()
    line.pulse("I0.0")
    holds = []
    fired = {}
    streak = []
    peak = 0

    def advance():
        nonlocal peak
        line.tick()
        peak = max(peak, len(line.active))
        for station, part in line.cycles.items():
            if part.hit == line.now:
                assert line.p.Q[f"Q0.{station + 1}"] and part.id not in fired
                assert (
                    int(rows[part.id - 1]["lane"]) == station
                    and 0 <= part.pos - 1000 * (station + 1) < 31
                )
                fired[part.id] = station
        assert all(c.cv <= c.pv for c in line.p.C)
        if line.p.M["M17.0"]:
            assert not line.ready
        if line.alarm:
            assert not line.active and not line.aborted
            if "E12" in line.alarm_causes:
                assert (
                    enable
                    and not line.swap_deadline
                    and list(line.review_ids) == streak
                )
                if line.can_reset:
                    assert len(streak) == 3 and line.last.id == streak[-1]
                    holds.append(streak.copy())
                    streak.clear()
                    line.pulse("I0.3")
                    assert not line.p.M["M0.5"] and not line.alarm
                    line.pulse("I0.0")
            else:
                assert line.swap_deadline

    for i, row in enumerate(rows, 1):
        lane = int(row["lane"])
        line.speed = (50, 97, 101, 150, 139)[i % 5]
        for _ in range(950):
            if line.ready:
                break
            advance()
        if lane == 4:
            streak.append(i)
        else:
            streak.clear()
        assert line.feed(row["sample"], frames[lane]) and line.last.id == i
    for _ in range(950):
        if not line.active and not line.alarm:
            break
        advance()
    assert not line.alarm and not line.active and not line.aborted
    assert len(fired) == sum(line.completed) == len(rows) == 937
    assert (
        line.db.execute(
            "select count(*) from parts where state='Completed' and station=expected"
        ).fetchone()[0]
        == 937
    )
    expected = sum(
        len(list(g)) // 3 for k, g in groupby(rows, lambda r: r["lane"]) if k == "4"
    )
    assert len(holds) == (expected if enable else 0)
    result = dict(
        armed=enable,
        confirmed=line.completed,
        peak=peak,
        aborted=line.aborted,
        automatic_swaps=line.swap_count,
        quality_holds=len(holds),
        ids=holds,
    )
    print(result)
    line.close()
    return result


if __name__ == "__main__":
    path = REPORT / "xsim6_937.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    frames = {
        r["plc_code"]: r
        for r in [parse_trace(f.read_text("utf8")) for f in FIXTURES.glob("*.txt")]
    }
    assert {int(r["id"]) for r in rows} == set(range(1, 938))
    data = dict(
        awl=hashlib.sha256((ROOT / "plc/line_st20.awl").read_bytes()).hexdigest(),
        decisions=hashlib.sha256(path.read_bytes()).hexdigest(),
        runs=[run(rows, frames, v) for v in (False, True)],
    )
    (REPORT / "quality_check.json").write_text(json.dumps(data, indent=2), "utf8")
