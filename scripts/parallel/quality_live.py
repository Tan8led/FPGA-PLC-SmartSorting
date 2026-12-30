"""Opt-in quality control on fresh, randomly sampled frames, with six real XSim workers."""

import json
import random
import sys
import time
from PySide6.QtCore import Qt
from rtl import ROOT, REPORT

sys.path.insert(0, str(ROOT / "hmi"))
from line_hmi import QApplication, Window

random.seed(626)
app = QApplication([])
w = Window(True)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1730, 980)
w.show()
w.speed.setValue(150)
line = w.line
w.qc.setChecked(True)
assert line.p.sensors["V13.2"]
t = time.monotonic()
hold = None


def photo(name):
    w.render_state()
    assert w.grab().save(str(REPORT / (name + ".png")))


try:
    while line.now < 1800:
        app.processEvents()
        time.sleep(0.002)
    w.start.click()
    while time.monotonic() - t < 330:
        app.processEvents()
        assert not w.error, w.error
        if line.p.M["M17.0"] and not hold:
            hold = (line.last.id, line.now, len(line.active), w.discarded)
            assert not line.ready and not w.queue
            photo("quality_drain")
        if line.alarm and not line.swap_deadline:
            assert set(line.alarm_causes) == {"E12"}, line.alarm
            assert hold and not line.active and not line.aborted
            if line.can_reset:
                break
        time.sleep(0.002)
    else:
        raise AssertionError(("no hold", line.completed))
    w.timer.stop()
    w.tabs.setCurrentIndex(3)
    photo("quality_hold")
    rows = line.db.execute(
        "select id,sample,source,expected,station,state from parts order by id"
    ).fetchall()
    assert all(x[3] == x[4] and x[5] == "Completed" and "Vivado XSim" in x[2] for x in rows)
    assert [x[0] for x in rows[-3:]] == list(line.review_ids)
    assert [x[3] for x in rows[-3:]] == [5, 5, 5]
    assert len(rows) == hold[0] == sum(line.completed)
    w.ack()
    assert not line.alarm and not line.p.M["M0.5"] and not line.p.M["M17.0"]
    stats = dict(
        seed=626,
        workers=6,
        frames=len(rows),
        active_at_hold=hold[2],
        cancelled=hold[3],
        drain_to_ack_ms=line.now - hold[1],
        completed=line.completed,
        aborted=line.aborted,
        manual_ack=True,
    )
    print(stats)
    (REPORT / "quality_live.json").write_text(
        json.dumps(dict(stats=stats, parts=rows), indent=2, ensure_ascii=False), "utf8"
    )
finally:
    w.close()
