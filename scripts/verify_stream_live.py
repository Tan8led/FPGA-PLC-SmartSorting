"""Check the default Qt timer, camera and actuator path with an isolated DB."""

import sys
import time
import random
import json
from pathlib import Path
import numpy as np

from PySide6.QtCore import Qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_hmi import Window, QApplication  # noqa: E402
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference  # noqa: E402
from rtl_runtime import pixel_key  # noqa: E402

out = ROOT / "docs/multi/validation/accel"
out.mkdir(parents=True, exist_ok=True)
random.seed(402)
app = QApplication([])
w = Window(True, backend="verilator")
w.speed.setValue(150)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1730, 980)
w.show()
line = w.line
parts = []
peak = 0
seen = {}
try:
    t = time.monotonic()
    while line.now < 1800:
        app.processEvents()
        time.sleep(0.002)
    w.start.click()
    started = time.monotonic()
    while time.monotonic() - t < 95:
        app.processEvents()
        assert not w.error and not line.alarm, (w.error, line.alarm)
        if w.job and w.job.number not in seen:
            seen[w.job.number] = w.job.started
        if line.last and line.last.id > len(parts):
            p = line.last
            r = p.result
            assert (
                p.id == len(parts) + 1 == r["request_id"]
                and r["fresh"]
                and "Verilator" in r["origin"]
            )
            parts.append(
                dict(
                    id=p.id,
                    path=p.sample,
                    ms=round(r["elapsed_ms"], 2),
                    release_ms=round((time.monotonic() - seen[p.id]) * 1000, 2),
                    scores=r["scores"],
                    key=r["pixel_key"],
                    lane=r["plc_code"],
                )
            )
            if len(parts) == 20:
                w.auto.setChecked(False)
        if len(line.active) > peak:
            peak = len(line.active)
            w.render_state()
            assert w.grab().save(str(out / "live.png"))
        if sum(line.completed) == 20 and not line.active:
            break
        time.sleep(0.002)
    seconds = time.monotonic() - started
    w.timer.stop()
    assert (
        w.arrivals == len(parts) == 20 == sum(line.completed)
        and line.aborted == 0
        and peak >= 2
    )
    assert (
        line.db.execute(
            "SELECT count(*) FROM parts WHERE state='Completed' AND expected=station"
        ).fetchone()[0]
        == 20
    )
    with np.load(ROOT / "model/cnn5_int8/integer_model.npz") as data:
        model = dict(data)
    for p in parts:
        px = preprocess_rgb565(ROOT / "dataset" / p["path"])[2]
        ref = run_fpga_int8_inference(px, model)
        assert (
            pixel_key(px) == p["key"]
            and p["scores"] == ref["scores"]
            and p["lane"] == ref["plc_code"]
        )
    stats = dict(
        seconds=round(seconds, 3),
        completed=line.completed,
        peak=peak,
        aborted=line.aborted,
    )
    for k in ("ms", "release_ms"):
        stats[k] = dict(
            zip(
                ["median", "p95", "max"],
                np.percentile([x[k] for x in parts], [50, 95, 100]).round(2).tolist(),
            )
        )
    print(stats, flush=True)
    (out / "live.json").write_text(
        json.dumps(dict(stats=stats, parts=parts), indent=2), "utf8"
    )
finally:
    w.close()
