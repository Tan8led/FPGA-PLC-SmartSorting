"""Synthetic decisions exercise only the production control layer. No predictions are read."""

import random
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from factory import FactoryLine  # noqa: E402


def run(n, capacity, seed):
    rng = random.Random(seed)
    f = FactoryLine(pv=1, review=1)
    assert f.resize(n, capacity)
    f.car_speed = 6
    f.crane_speed = 6
    f.lost = True
    for i in range(90):
        f.tick()
    f.pulse("I0.0")
    codes = [rng.choice([0, 1, 1, 2, 3, 4]) for _ in range(60)]
    a = 0
    for k in range(80000):
        if f.ready and a < len(codes):
            assert f.feed(str(a), dict(plc_code=codes[a]))
            a += 1
        if k % 1200 == 250:
            f.change_link(2, False)
        if k % 1200 == 280:
            f.change_link(2, True)
        if k % 2100 == 620:
            f.fault_car(0, True)
        if k % 2100 == 840:
            f.fault_car(0, False)
        if k % 1700 == 315:
            f.pause(True)
        if k % 1700 == 385:
            f.pause(False)
        if k % 400 == 0:
            f.demand = rng.randrange(7)
        f.tick()
        if k % 10 == 0:
            f.audit()
        assert not f.alarm, f.alarm
        if len(f.reviewed) + sum(len(t.cargo) for t in f.shipped) == len(codes):
            break
    else:
        print(
            a,
            [b.place for b in f.boxes.values() if not b.place.startswith(("Shipped", "Quarantine"))],
            f.fleet,
            f.job,
            f.trucks,
        )
        raise RuntimeError("Timeout")
    assert f.retries == 1 and not f.aborted and f.audit()
    assert [codes.count(i) for i in range(5)] == f.completed
    assert sorted(i for b in f.boxes.values() for i in b.parts) == list(
        range(1, len(codes) + 1)
    )
    stats = dict(
        vehicles=n,
        slots=capacity,
        seconds=f.now / 1000,
        boxes=len(f.boxes),
        shipped=len(f.shipped),
        review=len(f.reviewed),
        transfers=f.commits,
        charges=sum(c.charges for c in f.cars),
        wait_ms=sum(c.wait_ms for c in f.cars),
        retries=f.retries,
    )
    print(stats, flush=True)
    f.close()
    return stats


if __name__ == "__main__":
    r = [run(*config) for config in [(3, 80, 42), (1, 3, 515), (2, 1, 402)]]
    (ROOT / "docs/factory/stress.json").write_text(json.dumps(r, indent=2), "utf8")
