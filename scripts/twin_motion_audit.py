"""Check box ownership and projected cargo centers on a 40 ms display cadence.
Uses controlled PLC input codes, independent of the separate XSim acceptance run.
"""

from pathlib import Path
import sys
import json
from collections import Counter
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QImage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin_hmi import TwinWindow  # noqa: E402

if not __debug__:
    raise RuntimeError("Assertions required")
app = QApplication([])
w = TwinWindow(True)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1366, 768)
w.show()
w.timer.stop()
app.processEvents()
s = w.scene
f = w.line
w.pv.setValue(2)
w.review.setValue(2)
w.capacity()
for i in range(100):
    f.tick()
f.pulse("I0.0")
im = QImage(4, 4, QImage.Format_ARGB32)
q = QPainter(im)

last = {}
lastpos = {}
peak = 0
checks = 0
n = 0
covered = set()
signals = Counter()
try:
    for step in range(6400):
        f.gate_request = n < 128 and f.ready
        f.tick()
        if f.ready and f.claim(n + 1):
            n += 1
            unit = f.claimed[n]
            assert f.feed(
                f.raw_paths[unit],
                dict(
                    plc_code=[4, 4, 0, 0, 1, 1, 4, 4, 4, 4, 4, 4][n % 12], request_id=n
                ),
            )
        for store, plc in ((f, 2), (f.raw, 4)):
            job = store.job
            if not job:
                continue
            for output in ("Q0.3", "Q0.4"):
                if not f.plcs[plc].Q[output]:
                    continue
                picking = output == "Q0.3"
                port = job.putaway == picking
                expected = (
                    ((18 if job.putaway else 234) + 36 * job.port, 132, 10)
                    if port
                    else (18 + 36 * (job.rack % 8), 40, 32 + 22 * (job.rack // 8))
                )
                assert s.fork_pose(0, store.xyz) == expected, (
                    f.now,
                    job,
                    output,
                    store.xyz,
                )
                assert job.picked and job.placed != picking
                if not picking:
                    assert (
                        store.rack[job.rack] if job.putaway else store.outfeed[job.port]
                    ) is job.box
                covered.add((plc, job.putaway, picking))
                signals[f"PLC{plc + 1} {output}"] += 1
        if step % 2:
            continue
        if step % 80 == 0:
            assert f.audit()
        s.g = q
        s.render(q)
        for lane, part in f.cycles.items():
            assert abs(part.pos - 1000 * (lane + 1)) <= 40
            assert part.target == part.result["plc_code"] == lane
            assert ("part", part.id) in s.points
        keys = Counter(k for rect, (what, k) in s.hits if what == "box")
        allboxes = {**f.boxes, **f.raw_boxes}
        expected_ids = (
            set(allboxes)
            - {b.id for b in f.empties}
            - {b.id for b in f.reviewed[:-32]}
            - {b.id for t in f.shipped for b in t.cargo}
        )
        assert keys == Counter(expected_ids), (
            f.now,
            keys - Counter(expected_ids),
            Counter(expected_ids) - keys,
        )
        for key in expected_ids:
            pt = s.points["box", key]
            b = allboxes[key]
            if key in last:
                d = (pt - last[key]).manhattanLength()
                # PLC4 moves the loading conveyor in 60 ms increments.
                limit = (
                    44 if "Loading conveyor" in (lastpos[key] + " " + b.place) else 36
                )
                assert d <= limit, (f.now, key, d, lastpos[key], b.place)
                peak = max(peak, d)
                checks += 1
            last[key] = pt
            lastpos[key] = b.place
    assert len(covered) == 8 and len(f.reviewed) > 8 and f.shipped and f.audit()
    result = dict(
        frames=3200,
        cadence_ms=40,
        tracked_intervals=checks,
        parts=n,
        shipped_trucks=len(f.shipped),
        quarantine_boxes=len(f.reviewed),
        max_manhattan_scene_units=round(peak, 2),
        transfer_states=len(covered),
        output_samples=signals,
    )
    print(result)
    (ROOT / "docs/twin/motion.json").write_text(
        json.dumps(result, indent=2) + "\n", "utf8"
    )
finally:
    q.end()
    w.close()
