"""Exercise the real Qt timer and XSim pool, including cancellation and restart."""

import random
import time
import sys
import json
from PySide6.QtCore import Qt
from rtl import REPORT, ROOT
import numpy as np

sys.path.insert(0, str(ROOT / "hmi"))
from vivado_line import VivadoWindow, QApplication
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference
from rtl_runtime import pixel_key

random.seed(402)
app = QApplication([])
profile = sys.argv[1] if len(sys.argv) > 1 else "fast"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
release = "--release" in sys.argv
if release:
    from line_hmi import Window

    assert n == 6 and profile == "fast"
    w = Window(True)
    assert w.bank.profile == "fast" and w.bank.count == 6
    w.pv.setValue(3)
    w.review.setValue(2)
    w.capacity()
else:
    w = VivadoWindow(True, profile=profile, workers=n)
tag = "release" if release else profile
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1730, 980)
w.speed.setValue(150)
w.show()
line = w.line


def wait(condition, timeout):
    end = time.monotonic() + timeout
    while not condition():
        app.processEvents()
        assert not w.error, (w.error, line.alarm)
        assert time.monotonic() < end, (w.arrivals, line.completed, line.alarm)
        time.sleep(0.002)


try:
    wait(lambda: line.now >= 1800, 10)
    w.start.click()
    drop = min(n, 2)
    wait(lambda: w.arrivals == drop, 100)
    w.auto.setChecked(False)
    assert w.discarded == drop and not w.queue and not line.active
    w.auto.setChecked(True)
    w.limit = 20 + drop
    began = time.monotonic()
    peak = 0
    records = []
    swapped = paused = False
    pause_until = 0
    fired = {}
    while time.monotonic() - began < 200:
        app.processEvents()
        assert not w.error, w.error
        if line.alarm:
            assert release and set(line.alarm_causes) == {"E03"} and line.swap_deadline
            if not swapped:
                w.render_state()
                assert w.grab().save(str(REPORT / "release_swap.png"))
                swapped = True
        if release and not paused and line.active and not line.alarm:
            w.pause.click()
            paused = True
            pause_until = line.now + 480
            stop_at = line.distance
        if pause_until:
            assert stop_at == line.distance
            if line.now >= pause_until:
                w.pause.click()
                pause_until = 0
        for lane, a in line.cycles.items():
            if a.id not in fired:
                assert line.p.Q[f"Q0.{lane + 1}"] and a.result["plc_code"] == lane
                fired[a.id] = lane
        if len(line.active) > peak:
            peak = len(line.active)
            w.render_state()
            assert w.grab().save(str(REPORT / (tag + "_line.png")))
        if line.last and line.last.id > len(records):
            p = line.last
            r = p.result
            assert (
                r["request_id"] == len(records) + 1 + drop
                and r["fresh"]
                and "Vivado XSim" in r["origin"]
            )
            records.append(
                dict(
                    at=round(time.monotonic() - began, 3),
                    file=p.sample,
                    request=r["request_id"],
                    worker=r["origin"],
                    ms=r["elapsed_ms"],
                    sha=r["pixel_key"],
                    scores=r["scores"],
                    lane=r["plc_code"],
                )
            )
        if sum(line.completed) == 20 and not line.alarm:
            break
        time.sleep(0.002)
    elapsed = time.monotonic() - began
    w.timer.stop()
    assert (
        len(records) == sum(line.completed) == 20
        and not line.active
        and not w.queue
        and not line.aborted
    )
    assert (
        line.db.execute(
            "SELECT count(*) FROM parts WHERE state='Completed' AND expected=station"
        ).fetchone()[0]
        == 20
    )
    with np.load(
        ROOT
        / "model"
        / ("cnn5_int8" if profile == "fast" else "cnn5_tiny")
        / "integer_model.npz"
    ) as m:
        model = dict(m)
    for r in records:
        px = preprocess_rgb565(ROOT / "dataset" / r["file"])[2]
        ref = run_fpga_int8_inference(px, model)
        assert (
            pixel_key(px) == r["sha"]
            and ref["scores"] == r["scores"]
            and ref["plc_code"] == r["lane"]
        )
    if release:
        assert (
            paused
            and swapped
            and line.swap_count
            and w.discarded == drop
            and len(fired) == 20
        )
        assert all(fired[k + 1] == r["lane"] for k, r in enumerate(records))
    stats = dict(
        swaps=line.swap_count,
        fired=len(fired),
        paused=paused,
        workers=n,
        seconds=round(elapsed, 3),
        peak=peak,
        completed=line.completed,
        discarded=w.discarded,
        median_ms=round(float(np.median([r["ms"] for r in records])), 1),
        interval=round((records[-1]["at"] - records[0]["at"]) / 19, 3),
    )
    print(stats)
    (REPORT / (tag + "_live.json")).write_text(
        json.dumps(dict(stats=stats, frames=records), indent=2, ensure_ascii=False),
        "utf8",
    )
finally:
    w.close()
