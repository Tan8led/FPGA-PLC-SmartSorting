"""Control-only exercise. No replay is available through the application."""

from pathlib import Path
import sys
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin import SLOTS, TwinLine  # noqa: E402


def run(cases, count):
    f = TwinLine()
    assert f.resize(count, SLOTS)
    for i in range(100):
        f.tick()
    f.pulse("I0.0")
    f.lost = True
    n = 0
    for step in range(len(cases) * 360 + 150000):
        f.gate_request = n < len(cases) and f.ready
        f.tick()
        if f.ready and f.claim(n + 1):
            row = cases[n]
            n += 1
            assert f.feed(row["sample"], dict(plc_code=int(row["lane"]), request_id=n))
        if step % 300 == 0:
            assert f.audit()
            assert not f.alarm and not f.aborted
        if (
            n == len(cases)
            and not f.active
            and not f.job
            and not f.pending()
            and not any(f.infeed + f.outfeed + f.trucks)
            and len(f.stock()) < f.auto_batch + f.safety_stock
            and not any(c.task for c in f.cars)
            and not f.delivery
            and not f.dock
            and not f.topup
            and not f.raw.job
            and not any(f.raw.infeed)
            and not f.table
            and not f.delivery_ms
        ):
            break
    else:
        raise TimeoutError((n, f.cars, f.trucks, f.pending(), f.raw.job))
    assert f.audit() and f.retries == 1
    actual = {k: b.lane for b in f.boxes.values() for k in b.parts}
    actual.update({k: i for i, a in enumerate(f.partial) for k in a})
    assert actual == {i + 1: int(row["lane"]) for i, row in enumerate(cases)}
    assert all(len(t.cargo) == f.auto_batch for t in f.shipped)
    assert len(f.stock()) + len(f.shipped) * f.auto_batch == len(f.boxes) - len(
        f.reviewed
    )
    assert len(f.released) == sum(f.completed) == n
    result = dict(
        scenario=f.scene,
        cars=count,
        parts=n,
        raw=f.raw.count,
        opening=f.open_product,
        stock=len(f.stock()),
        shipped=f.auto_batch * len(f.shipped),
        review=len(f.reviewed),
        supply=f.deliveries,
        commits=f.commits,
        retries=f.retries,
    )
    f.close()
    print(result, flush=True)
    return result


if __name__ == "__main__":
    with (ROOT / "docs/multi/validation/parallel/xsim6_937.csv").open(
        encoding="utf-8-sig"
    ) as fp:
        cases = list(csv.DictReader(fp))
    out = [run(cases, 5), run(cases[:120], 1)]
    (ROOT / "docs/twin/control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), "utf8"
    )
