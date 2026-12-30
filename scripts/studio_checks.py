"""Native UI regression using controlled PLC input frames, in memory only."""

from pathlib import Path
import json
import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from twin_hmi import TwinWindow  # noqa: E402

app = QApplication([])
w = TwinWindow(True)
w.setAttribute(Qt.WA_DontShowOnScreen)
w.resize(1280, 720)
w.show()
w.timer.stop()
u = w.studio
f = w.line


def flush():
    w.render_state()
    for _ in range(3):
        app.processEvents()
    w.grab()


try:
    for i in range(100):
        f.tick()
    f.pulse("I0.0")
    u.nav[1].click()
    flush()
    assert u.play_timer.isActive() and u.current is None
    n = 0
    seen = 0
    pinned = None
    for step in range(4400):
        f.gate_request = n < 18 and f.ready
        f.tick()
        if f.ready and f.claim(n + 1):
            n += 1
            unit = f.claimed[n]
            top = n % 5
            scores = [-5000] * 5
            scores[top] = 6499 if n % 3 == 0 else 12803
            result = dict(
                origin="Control test",
                request_id=n,
                plc_code=4 if n % 3 == 0 else top,
                raw_top1=top,
                scores=scores,
                margin=scores[top] + 5000,
            )
            assert f.feed(f.raw_paths[unit], result)
        if step % 50 == 0:
            flush()
            if len(u.records) > seen:
                seen = len(u.records)
                if pinned is None:
                    assert u.play_timer.isActive() and u.current.id == max(u.records)
                    if seen >= 4:
                        u.prev.click()
                        pinned = u.current.id
                else:
                    assert not u.play_timer.isActive() and u.current.id == pinned
        if sum(f.completed) == 18:
            break
    flush()
    assert f.audit() and n == sum(f.completed) == len(u.records) == 18
    assert u.counts == [10, 3, 5], u.counts
    assert pinned is not None and seen > 4
    u.nav[0].click()
    assert not u.play_timer.isActive()
    u.nav[1].click()
    flush()
    assert u.play_timer.isActive() and u.play_timer.interval() == 2000
    start_row = u.list.currentRow()
    QTest.qWait(2250)
    assert u.list.currentRow() == (start_row + 1) % u.list.count()
    assert u.current.id == u.list.currentItem().data(Qt.UserRole)
    u.play.click()
    assert not u.play_timer.isActive()
    u.play.click()
    assert u.play_timer.isActive()
    u.select_row(u.list.count() - 1)
    u.advance_trace()
    flush()
    assert u.list.currentRow() == 0 and u.list.verticalScrollBar().value() == 0
    QTest.keyClick(u.list, Qt.Key_Down)
    assert not u.play_timer.isActive() and u.list.currentRow() == 1
    u.play.click()
    for k in range(9):
        u.browse(k)
        flush()
        assert u.list.count() == ([18] + u.counts + f.completed)[k]
        assert u.current and u.match(u.current)
        u.advance_trace()
        assert u.play_timer.isActive() and u.match(u.current)
    u.browse(8)
    flush()
    u.prev.setFocus()
    u.prev.click()
    flush()
    ident = u.current.id
    assert u.current.station == 5 and u.filters.currentIndex() == 8
    assert not u.play_timer.isActive()
    u.jump.click()
    flush()
    assert w.scene.located == (ident, 4)
    assert u.log.currentItem().data(Qt.UserRole) == ("part", ident)
    u.back()
    flush()
    assert u.current.id == ident and u.filters.currentIndex() == 8
    assert u.play_timer.isActive()
    assert u.prev.isEnabled()
    u.prev.setFocus()
    assert w.focusWidget() == u.prev
    QTest.keyClick(u.prev, Qt.Key_Space)
    flush()
    assert w.focusWidget() == u.prev and ident != u.current.id
    w.tabs.setCurrentIndex(0)
    w.fit()
    flush()
    assert not w.scene.located
    for width, height in [(1024, 768), (1280, 720), (1366, 768), (1600, 970)]:
        w.resize(width, height)
        for tab in (7, 0):
            w.tabs.setCurrentIndex(tab)
            flush()
            assert w.width() == width and w.height() == height, (
                tab,
                width,
                height,
                w.size(),
            )
            assert w.estop.isVisible() and w.estop.geometry().right() < width
            if tab == 0:
                tags = w.scene.label_boxes
                assert all(
                    not a.intersects(b)
                    for j, (_, a) in enumerate(tags)
                    for _, b in tags[j + 1 :]
                )
                assert (
                    len([s for s, _ in tags if s[:1] == "S" and s[1:2].isdigit()]) == 5
                ), tags
    w.select(("stock", 0))
    flush()
    assert w.aside.isVisible() and not u.panel.isVisible()
    w.fit()
    flush()
    assert u.panel.isVisible()
    print(
        "PASS - autoplay, live follow, pause, counts, filters, stored selection, location, keyboard, label bounds and layout"
    )
    (ROOT / "docs/studio/checks.json").write_text(
        json.dumps(
            dict(
                parts=n,
                stations=f.completed,
                counts=u.counts,
                checks="passed",
                input="controlled PLC test frames",
            ),
            indent=2,
        ),
        "utf8",
    )
finally:
    w.close()
