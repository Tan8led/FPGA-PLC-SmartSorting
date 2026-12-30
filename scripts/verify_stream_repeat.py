"""Repeat the baseline raw image with identical pixels and distinct request IDs."""

import json
import sys
import time
from pathlib import Path
from PySide6.QtCore import Qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_hmi import Window, QApplication  # noqa: E402

out = ROOT / "docs/multi/validation/accel"
app = QApplication([])
w = Window(True, backend="verilator")
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1730, 980)
w.show()
w.upstream = tuple(path for path in w.upstream if path.endswith("/nailong_0799.jpg"))
assert len(w.upstream) == 1
records = []


def received(r):
    records.append(
        dict(r, arrival_ms=round((time.monotonic() - w.job.started) * 1000, 2))
    )


w.runner.completed.connect(received)
try:
    begin = time.monotonic()
    while w.line.now < 1800:
        app.processEvents()
        time.sleep(0.001)
    w.start.click()
    while time.monotonic() - begin < 25:
        app.processEvents()
        assert not w.error and not w.line.alarm
        if w.line.last and w.line.last.id == 3:
            w.auto.setChecked(False)
        if w.line.completed[0] == 3:
            break
        time.sleep(0.001)
    assert w.line.completed == [3, 0, 0, 0, 0]
    assert w.arrivals == len(records) == 3
    ref = json.loads((out.parent / "live_405/frame.json").read_text("utf8"))
    for i, r in enumerate(records, 1):
        assert r["request_id"] == i and r["fresh"]
        for k in (
            "scores",
            "margin",
            "raw_top1",
            "low_conf_reject",
            "plc_code",
            "trace",
            "pixel_key",
        ):
            assert json.loads(json.dumps(r[k])) == ref[k]
        print(i, r["origin"], r["arrival_ms"])
    (out / "repeat.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), "utf8"
    )
finally:
    w.close()
