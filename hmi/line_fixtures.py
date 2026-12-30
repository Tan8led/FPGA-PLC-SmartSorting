"""Explicit --capture-stages PLC evidence only. Never loaded by the live console."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from rtl_runtime import RtlRunner, pixel_key
from smart_sorting_hmi import ROOT, DATASET_DIR, preprocess_rgb565, pil_to_qpixmap


def examples():
    runner = RtlRunner(None, use_cache=True)
    try:
        for path in sorted(runner.warm_paths):
            _, pic, px = preprocess_rgb565(DATASET_DIR / path)
            r = runner.cache[pixel_key(px)]
            yield (
                r["plc_code"],
                (path, dict(r, origin="Test waveform", icon=pil_to_qpixmap(pic, 56))),
            )
    finally:
        runner.close()


def capture(w):
    w.timer.stop()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    line = w.line
    dest = ROOT / "docs/multi"
    dest.mkdir(parents=True, exist_ok=True)

    def shot(name, tab=0):
        w.tabs.setCurrentIndex(tab)
        w.render_state()
        w.up.setText("Control verification  /  Replay test fixtures")
        w.route.setText(f"Offline test  /  Auto changeover {line.swap_count} cycles")
        QApplication.processEvents()
        assert w.grab().save(str(dest / f"{name}.png"))

    def step(n):
        for _ in range(n):
            line.tick()

    sample = dict(examples())
    assert len(sample) == 5
    w.auto.setChecked(False)
    w.auto.setText("Offline control test · Recorded waveform")
    w.auto.setEnabled(False)

    def send(*codes):
        for c in codes:
            for _ in range(400):
                if line.ready:
                    break
                line.tick()
            assert line.feed(*sample[c]), line.alarm
            step(50)

    step(90)
    w.begin()
    send(4, 3, 2, 1)
    assert line.feed(*sample[0])
    step(32)
    shot("01_tracking")
    shot("02_bus", 3)
    step(23)
    assert len(line.cycles) == 5
    shot("03_dispatch")
    step(20)
    assert line.completed == [1] * 5
    w.fault["aging"].setChecked(True)
    send(*([0] * 8))
    step(60)
    assert 0 in line.warn
    shot("04_trend", 1)
    send(3, 4)
    w.fault["jam"].setChecked(True)
    step(31)
    assert line.alarm[0] == "E04"
    shot("05_jam")
    w.clear()
    step(40)
    w.ack()
    assert not line.alarm
    shot("06_history", 2)
    w.tabs.setCurrentIndex(3)
    w.render_state()
    w.manual.click()
    w.choose.setCurrentIndex(3)
    w.render_state()
    w.confirm.click()
    w.render_state()
    w.jog.pressed.emit()
    step(10)
    assert line.p.Q["Q0.4"]
    shot("08_manual", 3)
    assert line.p.Q["Q0.4"] and line.p.I["I1.3"]
    w.jog.released.emit()
    step(10)
    w.render_state()
    w.manual.click()
    w.service()
    w.begin()
    send(*([4] * 39))
    step(340)
    assert line.bin_warnings == {4} and line.p.C[4].cv == 40
    shot("11_bin_warning")
    send(*([4] * 10))
    for _ in range(400):
        if line.swap_deadline is not None:
            break
        line.tick()
    assert line.swap_deadline == line.now + 3000
    step(50)
    shot("12_auto_swap")
    step(100)
    assert line.swap_count == 1 and line.ready and line.completed[4] == 50
    assert line.p.C[4].cv == 0 and line.p.C[0].cv == 9
    shot("13_after_swap")
    w.swap.setChecked(False)
    send(*([4] * 50))
    step(420)
    assert line.alarm[0] == "E03" and line.completed[4] == 100
    shot("09_full")
    w.estop.click()
    assert "E01" in line.alarm_causes
    shot("10_combined", 1)
    w.estop.click()
    for _ in range(120):
        if line.can_reset:
            break
        line.tick()
    assert line.can_reset
    w.ack()
    assert not line.alarm and line.p.C[4].cv == 0
    w.close()
