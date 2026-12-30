"""Read-only Windows Qt checks. Uses a private in-memory shift."""

from pathlib import Path
import sys
import json
import time
import statistics
import re
from PySide6.QtWidgets import (
    QApplication,
    QScrollArea,
    QLabel,
    QAbstractButton,
    QComboBox,
    QTableWidget,
)
from PySide6.QtCore import Qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin_hmi import TwinWindow  # noqa: E402

if not __debug__:
    raise RuntimeError("Assertions required")
app = QApplication([])
w = TwinWindow(True)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1280, 720)
w.show()
w.timer.stop()
out = ROOT / "docs/studio"
out.mkdir(exist_ok=True)
summary = {}


def check(s):
    s = re.sub("奶龙|奶蛙|奶蛋|奶鼠", "", s)
    assert not re.search(r"[\u3400-\u9fff\uff01-\uff5f]", s), s


try:
    for i in range(90):
        w.line.tick()
    w.line.pulse("I0.0")
    for i in range(150):
        w.line.tick()
    for dark in (False,):
        if w.dark != dark:
            w.appearance()
        for j in range(w.tabs.count()):
            w.tabs.setCurrentIndex(j)
            app.processEvents()
            w.render_state()
            app.processEvents()
            a = w.tabs.currentWidget()
            assert w.width() == 1280 and w.height() == 720, (w.width(), w.height())
            assert w.estop.isVisible() and w.estop.geometry().right() < w.width()
            if isinstance(a, QScrollArea):
                assert a.horizontalScrollBar().maximum() == 0, j
            check(w.tabs.tabText(j))
            for wid in w.findChildren((QLabel)):
                if wid.isVisible():
                    check(wid.text())
            for wid in w.findChildren(QAbstractButton):
                if wid.isVisible():
                    check(wid.text())
            for wid in w.findChildren(QComboBox):
                if wid.isVisible():
                    for i in range(wid.count()):
                        check(wid.itemText(i))
            for wid in w.findChildren(QTableWidget):
                if wid.isVisible():
                    for col in range(wid.columnCount()):
                        if wid.horizontalHeaderItem(col):
                            check(wid.horizontalHeaderItem(col).text())
                        for row in range(wid.rowCount()):
                            item = wid.item(row, col)
                            if item:
                                check(item.text())
            assert w.tabs.tabBar().isHidden()
            if j == 3:
                assert w.grab().save(
                    str(
                        out
                        / ("logistics_720_dark.png" if dark else "logistics_720.png")
                    )
                )
        w.tabs.setCurrentIndex(0)
        w.fit()
        app.processEvents()
        readings = []
        for i in range(65):
            w.line.tick()
            w.line.tick()
            w.scene.advance()
            t = time.perf_counter()
            frame = w.scene.grab()
            if i >= 5:
                readings.append((time.perf_counter() - t) * 1000)
        summary["dark" if dark else "light"] = dict(
            width=w.scene.width(),
            height=w.scene.height(),
            pages=w.tabs.count(),
            samples=len(readings),
            median_ms=round(statistics.median(readings), 2),
            p95_ms=round(sorted(readings)[56], 2),
        )
    w.raw_stop.setChecked(True)
    w.tip_stop.setChecked(True)
    w.render_state()
    app.processEvents()
    assert "Faults: 2" in w.state.text()
    assert w.grab().save(str(out / "two_faults.png"))
    w.estop.click()
    w.render_state()
    app.processEvents()
    assert w.estop.width() >= w.estop.sizeHint().width()
    assert "E-Stop" in w.state.text()
    assert w.grab().save(str(out / "estop.png"))
    print(summary)
    (out / "ui_audit.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
finally:
    w.close()
