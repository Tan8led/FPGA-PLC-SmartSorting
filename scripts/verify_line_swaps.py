"""Exercise automatic changes at the production console's default setpoints."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_plant import Line  # noqa: E402
from rtl_runtime import RtlRunner  # noqa: E402


def main():
    rng = random.Random(785)
    runner = RtlRunner(None, use_cache=True)
    pool = list(runner.cache.items())
    runner.close()
    assert len(pool) == 8
    line = Line()
    try:
        for _ in range(90):
            line.tick()
        line.pulse("I0.0")
        bag = []
        sent = 0
        replaced = [0] * 5
        deadline = None
        swaps = 0
        for step in range(210000):
            if not step % 29:
                line.speed = rng.randint(50, 150)
            if line.ready and sent < 1000:
                if not bag:
                    bag = pool.copy()
                    rng.shuffle(bag)
                assert line.feed(*bag.pop())
                sent += 1
            line.tick()
            if line.alarm:
                assert not line.active and not line.frozen and not line.ready
                assert set(line.alarm_causes) == {"E03"}
                assert not any(line.p.Q[f"Q0.{i}"] for i in range(7))
                if deadline is None:
                    deadline = line.now + 3000
                    previous = [c.cv for c in line.p.C]
                    full = [c.q for c in line.p.C]
                    assert any(full)
                assert line.now < deadline == line.swap_deadline
                assert previous == [c.cv for c in line.p.C]
            elif deadline is not None:
                assert line.now == deadline and line.p.M["M0.5"]
                for i, c in enumerate(line.p.C):
                    if full[i]:
                        replaced[i] += 1
                    assert c.cv == (0 if full[i] else previous[i])
                swaps += 1
                deadline = None
            for i, c in enumerate(line.p.C):
                assert c.cv <= c.pv and replaced[i] * c.pv + c.cv == line.completed[i]
                assert (i in line.bin_warnings) == (0.8 * c.pv <= c.cv < c.pv)
            if sent == 1000 and not line.active and not line.alarm:
                break
        assert swaps == line.swap_count and swaps > 0 and not line.aborted
        assert sent == sum(line.completed) == 1000
        assert (
            line.db.execute(
                "SELECT COUNT(*) FROM parts WHERE state='Completed' AND station=expected"
            ).fetchone()[0]
            == 1000
        )
        assert (
            line.db.execute("SELECT COUNT(*) FROM events WHERE code='BX'").fetchone()[0]
            == swaps
        )
        assert (
            line.db.execute(
                "SELECT COUNT(*) FROM events WHERE code='E03' AND cleared_ms-ms=3000"
            ).fetchone()[0]
            == swaps
        )
        print(
            json.dumps(
                dict(
                    seed=785,
                    frames=len(pool),
                    capacity=[c.pv for c in line.p.C],
                    completed=line.completed,
                    aborted=line.aborted,
                    swaps=swaps,
                    boxes=replaced,
                    remaining=[c.cv for c in line.p.C],
                    swap_ms=3000,
                    simulated_seconds=line.now / 1000,
                )
            )
        )
    finally:
        line.close()


if __name__ == "__main__":
    main()
