"""Run a single randomly arriving raw image through a new Icarus process and ST20."""

import csv
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from line_hmi import QApplication, Window, Qt  # noqa: E402


def verify(seed):
    app = QApplication.instance() or QApplication([])
    out = ROOT / "docs/multi/validation" / f"live_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    w = Window(True, backend="icarus")
    w.timer.stop()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    line = w.line

    def screenshot(name):
        w.render_state()
        app.processEvents()
        assert w.grab().save(str(out / f"{name}.png"))

    try:
        for _ in range(100):
            w.animate()
        w.start.click()
        w.animate()
        item = w.job
        assert (
            item and w.runner.process and not w.runner.use_cache and not w.runner.cache
        )
        assert not line.s.busy and not line.last
        print(
            "Arrival",
            item.number,
            item.path,
            "RGB565",
            item.key,
            "pool",
            len(w.upstream),
            flush=True,
        )
        screenshot("arrival")
        waiting = 0
        while item.result is None and time.monotonic() - item.started < 2200:
            app.processEvents()
            assert w.job is item and not w.error, w.error
            if item.result is not None:
                break
            line.tick()
            w.upstream_step()
            assert (
                not line.alarm and not line.s.busy and not line.last and not line.active
            )
            assert not any(line.p.Q[f"Q0.{i}"] for i in range(1, 6))
            waiting += 1
            if waiting == 250:
                screenshot("waiting")
            if not waiting % 3000:
                print(
                    "waiting scans",
                    waiting,
                    "released",
                    line.last is not None,
                    flush=True,
                )
            time.sleep(0.02)
        assert item.result is not None and item.result["fresh"]
        assert item.result["pixel_key"] == item.key and len(item.result["trace"]) == 57
        assert line.db.execute("SELECT count(*) FROM parts").fetchone()[0] == 0
        print(
            "Fresh inference",
            item.result["origin"],
            "waiting scans",
            waiting,
            flush=True,
        )
        screenshot("recognized")
        w.animate()
        assert w.job is None and line.last.sample == item.path
        w.auto.setChecked(False)
        part = line.last
        assert part.result["request_id"] == item.number
        for _ in range(450):
            line.tick()
            if line.cycles:
                break
        assert line.cycles
        screenshot("dispatch")
        for _ in range(50):
            line.tick()
        assert not line.active and not line.alarm and sum(line.completed) == 1
        assert (
            line.completed == [c.cv for c in line.p.C]
            and line.completed[part.target] == 1
        )
        assert line.db.execute(
            "SELECT state,expected,station FROM parts"
        ).fetchall() == [("Completed", part.target + 1, part.target + 1)]
        w.tabs.setCurrentIndex(2)
        screenshot("history")
        line.export(out)
        (out / "frame.json").write_text(
            json.dumps(
                {k: v for k, v in item.result.items() if k != "icon"},
                ensure_ascii=False,
                indent=2,
            ),
            "utf8",
        )
        # Read the reference only after the part has been physically routed.
        with (ROOT / "docs/validation/routing_937.csv").open(encoding="utf-8-sig") as f:
            ref = next(
                row
                for row in csv.DictReader(f)
                if row["sample_id"] == Path(item.path).stem
            )
        assert (
            part.target == int(ref["rtl_code"])
            and item.result["margin"] == int(ref["margin"])
            and item.result["raw_top1"] == int(ref["cnn_top1"])
        )
        print(
            "PASS fresh RTL",
            item.path,
            item.result["scores"],
            "margin",
            item.result["margin"],
            "coil",
            f"Q0.{part.target + 1}",
            "position",
            part.pos / 10,
            "mm",
            line.completed,
            flush=True,
        )
    finally:
        w.close()


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 405)
