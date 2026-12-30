"""Seeded closed-loop endurance check, using archived bus waveforms only."""

import sys
import random
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line  # noqa: E402
from rtl_runtime import RtlRunner  # noqa: E402


def main():
    rng = random.Random(786)
    run = RtlRunner(None, use_cache=True)
    fixtures = list(run.cache.items())
    run.close()
    assert {result["plc_code"] for _, result in fixtures} == set(range(5))
    line = Line(pv=4, review=3, auto_swap=False)
    p = line.p
    line.aging.update([0, 2, 4])
    for _ in range(90):
        line.tick()
    line.pulse("I0.0")
    bins = [0] * 5
    totals = [0] * 5
    dest = {}
    shot = {}
    prior = set()
    events = Counter()
    resets = peak = pauses = 0
    pause_left = 0
    for k in range(180000):
        if line.alarm:
            assert (
                line.alarm[0] == "E03" and not line.active and any(c.q for c in p.C)
            ), line.alarm
            assert not any(p.Q[f"Q0.{i}"] for i in range(7))
            if line.can_reset:
                for i, c in enumerate(p.C):
                    if c.q:
                        assert bins[i] == c.pv
                        bins[i] = 0
                        events[i] += 1
                line.pulse("I0.3")
                assert not line.alarm and [c.cv for c in p.C] == bins
                resets += 1
                line.pause(False)
                pause_left = 0
                line.pulse("I0.0")
                assert p.M["M0.5"]
        if k % 19 == 0:
            line.speed = rng.randint(50, 150)
        if pause_left:
            pause_left -= 1
            if not pause_left:
                line.pause(False)
        elif not line.alarm and rng.random() < 0.006:
            line.pause(True)
            pause_left = rng.randint(2, 80)
            pauses += 1
        if line.ready and len(dest) < 1000:
            name, result = rng.choice(fixtures)
            assert line.feed(name, result)
            dest[line.last.id] = result["plc_code"]
        before = line.distance
        line.tick()
        if line.paused:
            assert line.distance == before
        active = line.active
        peak = max(peak, len(active))
        assert len(active) == len({a.id for a in active})
        assert all(a.pos == line.distance - a.entry for a in active)
        assert len(active) + sum(totals) + sum(
            int(p.M[f"M15.{j}"]) for j in range(5)
        ) == len(dest)
        on = {j for j in range(5) if p.Q[f"Q0.{j + 1}"]}
        if on or line.cycles:
            assert not p.Q["Q0.0"]
        for j in on - prior:
            a = line.cycles[j]
            assert a.id not in shot and dest[a.id] == j
            assert 0 <= a.pos - (j + 1) * 1000 < 30
            shot[a.id] = j
        prior = on
        for j, c in enumerate(p.C):
            if p.M[f"M15.{j}"]:
                assert p.sensors[f"V23.{j}"] and not p.sensors[f"V22.{j}"]
                bins[j] += 1
                totals[j] += 1
            assert bins[j] == c.cv <= c.pv
            assert (
                p.mem[f"VW{100 + 2 * j}"]
                == bins[j] + sum(a.target == j for a in active)
                <= c.pv
            )
        if len(dest) == 1000 and not active and not line.alarm:
            break
    assert (
        len(shot) == sum(totals) == 1000
        and totals == line.completed
        and not line.aborted
        and shot == dest
    )
    assert (
        line.db.execute(
            "SELECT COUNT(*) FROM parts WHERE state='Completed' AND expected=station AND extend_ms>0 AND return_ms>0"
        ).fetchone()[0]
        == 1000
    )
    assert (
        line.db.execute(
            "SELECT COUNT(*) FROM events WHERE code='E03' AND cleared_ms IS NOT NULL"
        ).fetchone()[0]
        == resets
    )
    print(
        json.dumps(
            dict(
                seed=786,
                frames=len(fixtures),
                completed=totals,
                aborted=line.aborted,
                pauses=pauses,
                resets=resets,
                boxes=[events[i] for i in range(5)],
                max_active=peak,
                simulated_seconds=line.now / 1000,
                steps=k + 1,
            )
        )
    )
    line.close()


if __name__ == "__main__":
    main()
