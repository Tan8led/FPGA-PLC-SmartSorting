"""Qt/XSim factory acceptance. Only app-generated GUI events and fresh images drive this test."""

import os
import hashlib
import tempfile
import shutil
import time
import sys
import random
import json
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from factory_hmi import FactoryWindow, QApplication  # noqa: E402
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference  # noqa: E402
from rtl_runtime import pixel_key  # noqa: E402

REPORT = ROOT / "docs/factory"


def main():
    # Do not mix screenshots from an interrupted trial with a preceding pass.
    with tempfile.TemporaryDirectory() as d:
        run(Path(d))
        for item in Path(d).iterdir():
            shutil.copyfile(item, REPORT / item.name)


def run(OUT):
    programs = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "plc/factory").glob("cell*.awl"))
    }
    assert len(programs) == 4
    random.seed(626)
    # Windows offscreen plugin has no Chinese font fallback. Keep the native
    # renderer and suppress the test window using WA_DontShowOnScreen.
    if sys.platform == "win32":
        os.environ["QT_QPA_PLATFORM"] = "windows"
    app = QApplication([])
    w = FactoryWindow(True)
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.resize(1760, 1010)
    w.pv.setValue(2)
    w.review.setValue(2)
    w.capacity()
    w.motion_speed.setValue(6)
    w.lift_speed.setValue(6)
    w.auto_ship.setChecked(False)
    w.limit = 48
    w.show()
    f = w.line

    def snap(name, k=0):
        w.tabs.setCurrentIndex(k)
        w.render_state()
        w.scene.repaint()
        assert w.grab().save(str(OUT / (name + ".png")))

    start = time.monotonic()
    arrivals = []
    workers = set()
    high = 0
    peak_stock = 0
    try:
        while f.now < 1800:
            app.processEvents()
            time.sleep(0.002)
        w.start.click()
        w.drop()
        while time.monotonic() - start < 420:
            app.processEvents()
            assert not w.error and not f.alarm, (w.error, f.alarm)
            if f.last and f.last.id > len(arrivals):
                a = f.last
                r = a.result
                assert (
                    a.id == r["request_id"] == len(arrivals) + 1
                    and r["fresh"]
                    and "Vivado XSim" in r["origin"]
                )
                workers.add(r["origin"].split()[2])
                arrivals.append(
                    dict(
                        id=a.id,
                        path=a.sample,
                        source=r["origin"],
                        key=r["pixel_key"],
                        scores=r["scores"],
                        code=r["plc_code"],
                    )
                )
                if len(arrivals) % 8 == 0:
                    print(
                        len(arrivals), f.now, len(f.boxes), len(f.shipped), flush=True
                    )
            peak_stock = max(peak_stock, len(f.stock()))
            if not w.auto_ship.isChecked() and peak_stock >= 4:
                snap("storage")
                w.auto_ship.setChecked(True)
            busy = sum(bool(c.task) for c in f.cars)
            score = (
                busy * 5
                + len(f.pending())
                + int(bool(f.job)) * 2
                + sum(bool(t) for t in f.trucks) * 3
                + 3 * any(t and t.belt for t in f.trucks)
                + len(f.stock())
                + min(3, len(f.active))
            )
            if score > high:
                high = score
                snap("overview")
                snap("dispatch", 5)
                w.tabs.setCurrentIndex(0)
            if f.now % 200 == 0:
                f.audit()
            if (
                sum(f.completed) == w.limit
                and not f.active
                and all(not c.q for c in f.p.C)
                and not f.job
                and len(f.boxes)
                == len(f.reviewed) + sum(len(t.cargo) for t in f.shipped)
                and not any(f.trucks)
            ):
                break
            time.sleep(0.003)
        else:
            raise RuntimeError((f.completed, f.pending(), f.job, f.cars))
        w.timer.stop()
        snap("history", 6)
        snap("delivered")
        assert (
            f.audit()
            and f.retries == 1
            and not f.aborted
            and len(workers) == 6
            and w.discarded == 0
        )
        assert len(arrivals) == 48 and len(f.shipped) > 0 and f.reviewed
        with np.load(ROOT / "model/cnn5_int8/integer_model.npz") as weights:
            model = dict(weights)
        for a in arrivals:
            px = preprocess_rgb565(ROOT / "dataset" / a["path"])[2]
            ref = run_fpga_int8_inference(px, model)
            assert (
                a["key"] == pixel_key(px)
                and a["scores"] == ref["scores"]
                and a["code"] == ref["plc_code"]
            )
        assert (
            f.db.execute(
                "SELECT count(*) FROM parts WHERE expected=station and state='Completed'"
            ).fetchone()[0]
            == 48
        )
        f.export(OUT)
        stats = dict(
            workers=sorted(workers),
            count=48,
            awl_sha256=programs,
            wall_seconds=round(time.monotonic() - start, 2),
            completed=f.completed,
            boxes=len(f.boxes),
            shipped=len(f.shipped),
            review=len(f.reviewed),
            partial=[len(v) for v in f.partial],
            peak_stock=peak_stock,
            retries=f.retries,
            commits=f.commits,
            aborted=f.aborted,
        )
        assert all(
            hashlib.sha256((ROOT / "plc/factory" / name).read_bytes()).hexdigest()
            == digest
            for name, digest in programs.items()
        )
        print(stats)
        (OUT / "live.json").write_text(
            json.dumps(
                dict(stats=stats, arrivals=arrivals), indent=2, ensure_ascii=False
            ),
            "utf8",
        )
    finally:
        w.close()


if __name__ == "__main__":
    main()
