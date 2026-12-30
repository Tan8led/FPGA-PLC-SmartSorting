"""Exercise the actual desktop console with an isolated in-memory shift and live RTL."""

from pathlib import Path
import sys
import time
import json
import random
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin_hmi import TwinWindow  # noqa: E402

out = ROOT / "docs/studio"
app = QApplication([])
random.seed(626)
w = TwinWindow(True)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1500, 900)
w.pv.setValue(2)
w.review.setValue(2)
w.capacity()
w.motion_speed.setValue(6)
w.lift_speed.setValue(6)
w.cadence.setValue(180)
w.limit = 36
w.show()
f = w.line
u = w.studio


def snap(n):
    w.render_state()
    app.processEvents()
    assert w.grab().save(str(out / (n + ".png")))
    print(n, w.width(), w.height(), len(u.records), f.now, flush=True)


try:
    while f.now < 1800:
        app.processEvents()
        time.sleep(0.002)
    snap("idle")
    if "--idle" in sys.argv:
        sys.exit(0)
    w.start.click()
    start = time.monotonic()
    workers = set()
    taken = set()
    last = 0
    while time.monotonic() - start < 230:
        app.processEvents()
        time.sleep(0.002)
        if w.error or f.alarm:
            raise RuntimeError((w.error, f.alarm))
        if f.last:
            if f.last.id != last:
                last = f.last.id
                assert f.last.result["fresh"]
                workers.add(f.last.result["origin"].split()[2])
                print("released", last, workers, flush=True)
        if f.delivery and any(f.trucks) and "docks" not in taken:
            snap("docks")
            taken.add("docks")
        if len(u.records) >= 12 and "running" not in taken:
            snap("running")
            taken.add("running")
        if (
            len(u.records) >= 23
            and w.tabs.currentIndex() == 0
            and "flow" not in taken
            and f.active
        ):
            snap("flow")
            taken.add("flow")
        if (
            len(u.records) >= 36
            and sum(f.completed) >= 36
            and f.shipped
            and not f.active
        ):
            break
    assert len(workers) == 6 and f.audit() and sum(f.completed) >= 36
    w.timer.stop()
    snap("plant")
    for i, p in enumerate(u.records.values()):
        assert p.station == p.expected
        group = (
            "foreign"
            if p.top == 4
            else "review"
            if p.expected == 5
            else "part"
            if p.id in w.packed and f.boxes[w.packed[p.id]].place.startswith("Slot ")
            else ""
        )
        if group and group not in taken:
            u.browse(0, p.id)
            snap(group)
            taken.add(group)
            if group == "review":
                u.locate()
                snap("located")
    w.fit()
    w.tabs.setCurrentIndex(0)
    for width, height in [(1280, 720), (1366, 768), (1600, 970), (1024, 768)]:
        w.resize(width, height)
        app.processEvents()
        snap(str(width) + "plant")
        u.browse(0, 2)
        snap(str(width) + "trace")
        w.tabs.setCurrentIndex(0)
    summary = dict(
        workers=sorted(workers),
        parts=len(u.records),
        stations=f.completed,
        counts=u.counts,
        shipped=sum(len(t.cargo) for t in f.shipped),
        received=len(f.raw_boxes) - f.open_raw,
        elapsed=time.monotonic() - start,
    )
    print(summary)
    (out / "live.json").write_text(json.dumps(summary, indent=2), "utf8")
finally:
    w.close()
