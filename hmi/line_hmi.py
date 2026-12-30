"""BSAS402 • encoder sorter operator console. Run with --capture-stages for repeatable UI fixtures."""

import json
import random
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow,
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QCheckBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QPushButton,
    QTabWidget,
    QSpinBox,
    QComboBox,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QScrollArea,
)
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QFont
from history_text import english
from line_plant import LANES, NAMES, Line, LIMIT
from smart_sorting_hmi import (
    preprocess_rgb565,
    pil_to_qpixmap,
    MODEL_DIR,
    DATASET_DIR,
    ROOT,
)
from rtl_runtime import RtlRunner, pixel_key
from stream_runner import StreamRunner
from operator_console import BusPlot

TEAL = "#4de7ca"
AMBER = "#ffc267"
BLUE = "#72b9ff"
MUTE = "#9db3ca"
WHITE = "#eff7ff"
RED = "#ff808d"
COLORS = [AMBER, TEAL, "#d7b4ff", BLUE, "#ff9199"]
STYLE = """
QWidget{background:#091421;color:#dce9f8;font:14px "Segoe UI"}
QLabel#title{font-size:22px;font-weight:bold;color:#ecf6ff}
QLabel#card{background:#13273c;border-radius:8px;padding:8px 13px}
QLabel#info{padding:7px 10px;border-radius:5px;background:#122338;color:#a8c7e3}
QTabWidget::pane{border:none}
QTabBar::tab{background:#0e1c2c;padding:9px 27px;color:#91aac5;border-bottom:2px solid #24374b}
QTabBar::tab:selected{background:#142a41;color:#59e6d3;border-bottom:2px solid #59e6d3}
QPushButton,QSpinBox,QComboBox,QLineEdit{border-radius:5px;background:#19314b;padding:7px 12px;border:1px solid #324b65}
QPushButton:hover{border-color:#81baf2} QPushButton:pressed,QPushButton:checked{color:#091421;background:#ffc267}
QPushButton#go{background:#35dac0;color:#082426;font-weight:bold}
QPushButton#estop{background:#bc354a;color:white;font-weight:bold}
QPushButton#estop:checked{background:#ff6377}
QPushButton:disabled,QSpinBox:disabled,QPushButton#go:disabled{color:#778ba1;background:#142238}
QTableWidget{background:#0d1e30;alternate-background-color:#102338;border:0;selection-background-color:#235071}
QHeaderView::section{background:#19314a;color:#aec8e2;border:0;padding:6px}
QSlider::groove:horizontal{height:5px;background:#273e57}
QSlider::handle:horizontal{width:14px;margin:-5px 0;border-radius:7px;background:#48e1c8}
QSlider::sub-page:horizontal{background:#35b8a8}
QCheckBox::indicator{width:16px;height:16px}
QScrollArea{border:none}
"""


def row(parent, *items):
    h = QHBoxLayout()
    parent.addLayout(h)
    for w in items:
        if w is None:
            h.addStretch()
        else:
            h.addWidget(QLabel(w) if isinstance(w, str) else w)
    return h


def label(s="", name="info"):
    a = QLabel(s)
    a.setObjectName(name)
    return a


def btn(text, func, name=""):
    b = QPushButton(text)
    b.setObjectName(name)
    b.clicked.connect(lambda: func())
    return b


def check(text, flag=False):
    c = QCheckBox(text)
    c.setChecked(flag)
    return c


def grid(headers):
    keys = headers.split("|") if "|" in headers else headers.split()
    t = QTableWidget(0, len(keys))
    t.setHorizontalHeaderLabels(keys)
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(28)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return t


def fill(t, rows):
    t.setRowCount(len(rows))
    for y, r in enumerate(rows):
        for x, v in enumerate(r):
            if v is None:
                v = "—"
            item = t.item(y, x)
            if item is None:
                item = QTableWidgetItem()
                item.setTextAlignment(Qt.AlignCenter)
                t.setItem(y, x, item)
            if item.text() != str(v):
                item.setText(str(v))
                item.setToolTip(str(v))
                if t.property("nativeColors"):
                    continue
                item.setForeground(
                    QColor(
                        TEAL
                        if v in ("Completed", "Home", "Acknowledged")
                        else AMBER
                        if v
                        in ("Interrupted", "Purge required", "Service due", "Active")
                        else WHITE
                    )
                )


class Drawing(QWidget):
    def begin(self):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.setRenderHint(QPainter.SmoothPixmapTransform)
        g.fillRect(self.rect(), QColor("white" if self.property("studioLight") else "#0f2032"))
        return g

    @staticmethod
    def text(g, x, y, s, color=WHITE, size=14, bold=False):
        f = QFont("Segoe UI")
        f.setPixelSize(size)
        f.setBold(bold)
        g.setFont(f)
        g.setPen(QColor(color))
        g.drawText(QRectF(x - 140, y - 15, 280, 30), Qt.AlignCenter, str(s))

    @staticmethod
    def box(g, x, y, w, h, color, r=4):
        g.setPen(Qt.NoPen)
        g.setBrush(QColor(color))
        g.drawRoundedRect(QRectF(x, y, w, h), r, r)


class Belt(Drawing):
    def __init__(self, line):
        super().__init__()
        self.line = line
        self.setMinimumHeight(308)

    def paintEvent(self, e):
        g = self.begin()
        w = self.width()
        g.scale(1, self.height() / 320)
        line = self.line
        p = line.p
        text, box = self.text, self.box
        if self.property("studioLight"):
            palette = {MUTE:"#425c74",TEAL:"#087366",BLUE:"#1264b0",AMBER:"#985007",WHITE:"#182d43",RED:"#b12433","#ff9199":"#b12433","#d7b4ff":"#6b45a1","#132a42":"#d5e2ec","#203a55":"#b5c6d6","#324e69":"#e0eaf4","#502935":"#ffebed","#514020":"#fff1da","#1a334b":"#eff5fa","#38536e":"#ccdae6"}
            def text(g,x,y,s,color=WHITE,size=14,bold=False):
                self.text(g,x,y,s,palette.get(color,color),size,bold)
            def box(g,x,y,w,h,color,r=4):
                self.box(g,x,y,w,h,palette.get(color,color),r)
        start = 100
        pitch = (w - start - 126) / 5
        text(g, start, 25, "01    /    Photoeye", MUTE, 14, True)
        text(
            g,
            start,
            57,
            "●  Blocked" if p.I["I0.4"] else "○  Clear",
            AMBER if p.I["I0.4"] else TEAL,
        )
        box(g, 28, 91, w - 56, 114, "#486582", 36)
        box(g, 31, 95, w - 62, 106, "#132a42", 35)
        for j in range(int((w - 95) / 40)):
            x = 46 + j * 40 + (line.distance * pitch / 1000) % 40
            box(g, x, 101, 3, 94, "#203a55", 1)
        for x in (49, w - 49):
            box(g, x - 13, 135, 26, 26, "#637f98", 13)
            box(g, x - 6, 142, 12, 12, "#162236", 6)
        box(g, start - 3, 82, 6, 131, AMBER if p.I["I0.4"] else "#2ca297")
        text(g, start, 246, "Encoder total", MUTE)
        text(g, start, 273, f"{line.distance / 10:.1f} mm", TEAL, 17, True)
        for i in LANES:
            x = start + pitch * (i + 1)
            c = COLORS[i]
            h = line.rams[i]
            q = p.Q[f"Q0.{i + 1}"]
            text(g, x, 20, f"Q0.{i + 1}    ·    {(i + 1) * 100} mm", c, 14, True)
            box(g, x - 8, 62, 16, 21 + 68 * h, "#91adc7")
            box(g, x - 41, 77 + 68 * h, 82, 10, c if h or q else "#54718b")
            box(g, x - 47, 39, 94, 29, "#324e69")
            text(
                g,
                x,
                53,
                "Extend" if q else "Retract" if h > 1e-7 else "Home",
                c if h or q else MUTE,
                13,
            )
            b = p.C[i]
            book = p.mem[f"VW{100 + 2 * i}"] - b.cv
            bw = min(195, pitch - 16)
            near = i in line.bin_warnings
            color = RED if b.q else AMBER if near else c
            box(
                g,
                x - bw / 2,
                222,
                bw,
                85,
                "#502935" if b.q else "#514020" if near else "#1a334b",
                9,
            )
            text(g, x, 242, f"S{i + 1}    {NAMES[i]}", c, 16, True)
            detail = (
                ("Changing" if line.swap_deadline else "Full")
                if b.q
                else f"Reserved {max(0, book)}"
            )
            text(
                g,
                x,
                269,
                f"{'Warning' if near else 'Binned'} {b.cv} / {b.pv}    {detail}",
                AMBER if near else WHITE,
                13,
            )
            box(g, x - bw / 2 + 15, 289, bw - 30, 5, "#38536e", 2)
            box(g, x - bw / 2 + 15, 289, (bw - 30) * b.cv / b.pv, 5, color, 2)
        for a in line.active + line.frozen:
            x = start + pitch * a.pos / 1000
            y = 146 + 46 * a.push
            c = RED if line.alarm else COLORS[a.target] if a.target >= 0 else WHITE
            box(g, x - 42, y - 44, 84, 89, c, 9)
            box(g, x - 40, y - 42, 80, 85, "#0a1a2c", 7)
            if "icon" in a.result:
                g.drawPixmap(int(x) - 26, int(y) - 37, 52, 52, a.result["icon"])
            text(
                g,
                x,
                y + 28,
                f"#{a.id}  " + (f"S{a.target + 1}" if a.target >= 0 else "RX"),
                c,
                13,
                True,
            )
        g.end()


class Trend(Drawing):
    def __init__(self, line, lane):
        super().__init__()
        self.line = line
        self.lane = lane
        self.setMinimumHeight(166)

    def paintEvent(self, e):
        g = self.begin()
        w, h = self.width(), self.height()
        hist = self.line.trend[self.lane.currentIndex()]
        sub,warn,extend,retract=("#46627b","#995605","#087366","#1264b0") if self.property("studioLight") else (MUTE,AMBER,TEAL,BLUE)
        for y in (0, 120, LIMIT, 400, 600):
            z = h - 25 - (h - 43) * y / 600
            self.text(g, 42, z, str(y) + " ms", warn if y == LIMIT else sub, 12)
            g.setPen(QPen(QColor(warn if y == LIMIT else "#8ba2b7"), 1, Qt.DashLine))
            g.drawLine(QPointF(86, z), QPointF(w - 32, z))
        if not hist:
            self.text(g, w / 2, h / 2 - 14, "Waiting for the first cycle", sub)
        for j, c in enumerate([extend, retract]):
            prev = None
            for k, pair in enumerate(hist):
                x = 100 + (w - 150) * k / max(len(hist) - 1, 5)
                y = h - 25 - (h - 43) * pair[j] / 600
                pt = QPointF(x, y)
                g.setPen(QPen(QColor(c), 2))
                if prev:
                    g.drawLine(prev, pt)
                g.setBrush(QColor(c))
                g.drawEllipse(pt, 3, 3)
                if not j:
                    self.text(g, x, h - 12, str(k + 1), sub, 12)
                prev = pt
        g.end()


@dataclass
class Arrival:
    number: int
    path: str
    icon: object
    key: str
    started: float
    result: dict | None = None


class LineWindowBase(QMainWindow):
    line_class = Line

    def __init__(self, demo=False, *, backend):
        super().__init__()
        if backend not in ("icarus", "verilator", "vivado"):
            raise ValueError(backend)
        self.engine = {
            "vivado": "Vivado XSim",
            "verilator": "Verilator · Retired",
            "icarus": "Icarus · Retired",
        }[backend]
        self.setWindowTitle(
            f"BSAS402   /   Smart Sorting     ·     ST20 Co-simulation     ·     Per-part RTL · {self.engine}"
        )
        self.resize(1480, 925)
        self.setStyleSheet(STYLE)
        if not demo:
            (ROOT / "runtime").mkdir(exist_ok=True)
        self.line = self.line_class(
            ":memory:" if demo else ROOT / "runtime/line.sqlite3"
        )
        self.setup_runner(backend)
        self.job = None
        self.arrivals = 0
        self.error = ""
        self.revision = -1
        # Sample paths only. No labels, decisions or past predictions are read.
        self.upstream = tuple(
            r["rel_path"]
            for r in json.loads((MODEL_DIR / "splits_5cls.json").read_text("utf8"))
            if r["split"] == "test"
        )
        content = QWidget()
        content.setMinimumSize(1170, 804)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(content)
        self.setCentralWidget(area)
        main = QVBoxLayout(content)
        main.setContentsMargins(18, 12, 18, 12)
        main.setSpacing(10)
        self.state = label()
        self.clock = label()
        row(
            main,
            label("Five-Station Sorting   /   Operator Console", "title"),
            None,
            "S7-200 SMART   ·   ST20    /    Offline simulation",
            self.clock,
            self.state,
            btn("Snapshot", self.save_view),
        )
        self.start = btn("Start", self.begin, "go")
        self.pause = btn("Pause", lambda: self.line.pause(not self.line.paused))
        self.stop = btn("Stop", self.stop_line)
        self.estop = btn("E-Stop", self.emergency, "estop")
        self.estop.setCheckable(True)
        self.reset = btn("Clear line / Reset bins", self.ack)
        self.swap = check("Auto changeover · 3 s", self.line.auto_swap)
        self.swap.setToolTip(
            "Change bins only when full and cylinders are home. Uncheck for manual acknowledgment, Re-enable for the next full bin. "
        )
        self.swap.toggled.connect(self.swap_mode)
        self.auto = check("Random infeed", True)
        self.auto.toggled.connect(self.toggle)
        self.auto.setToolTip(
            f"Select a random image when the camera and infeed are ready, Each part runs the full {self.engine} RTL. Turning off cancels unreleased requests. "
        )
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(50, 150)
        self.speed.setValue(100)
        self.speed.setMaximumWidth(190)
        self.speed.valueChanged.connect(
            lambda v: setattr(
                self.line, "ref" if hasattr(self.line, "ref") else "speed", v
            )
        )
        self.velocity = QLabel()
        row(
            main,
            self.start,
            self.pause,
            self.stop,
            self.estop,
            self.reset,
            None,
            self.swap,
            self.auto,
            "    Belt setpoint",
            self.speed,
            self.velocity,
        )
        self.msg = label()
        self.msg.setTextFormat(Qt.RichText)
        main.addWidget(self.msg)
        self.cards = [label("", "card") for _ in range(6)]
        cards = row(main, *self.cards)
        for i in range(6):
            cards.setStretch(i, 1)
        self.tabs = QTabWidget()
        main.addWidget(self.tabs, 1)
        line = self.tab("01    Line Tracking")
        self.belt = Belt(self.line)
        line.addWidget(self.belt, 4)
        self.up = label()
        self.camera = QLabel()
        self.camera.setFixedSize(60, 60)
        self.camera.setAlignment(Qt.AlignCenter)
        self.camera.setStyleSheet(
            "background:#15283c;border:1px solid #38536e;border-radius:6px"
        )
        self.camera.setText("Camera")
        self.route = label()
        row(line, self.camera, self.up, None, self.route)
        self.live = grid(
            "Part ID|Slot|Sample|Station|Position/mm|Target/mm|Status|Margin|Elapsed/s"
        )
        self.live.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeToContents
        )
        line.addWidget(self.live, 3)
        service = self.tab("02    Diagnostics")
        self.lane = QComboBox()
        self.lane.addItems([f"S{i + 1}   {n}" for i, n in enumerate(NAMES)])
        self.lane.currentIndexChanged.connect(self.sync)
        self.fault = {}
        for k, n in [
            ("jam", "Jam"),
            ("jump", "Encoder jump"),
            ("link", "Link loss"),
            ("hb", "Freeze heartbeat"),
            ("drop", "Drop frame"),
            ("stick_out", "Extension jam"),
            ("stick_in", "Retraction jam"),
            ("aging", "Simulate wear"),
        ]:
            a = check(n)
            a.toggled.connect(lambda v, k=k: self.inject(k, v))
            self.fault[k] = a
        row(
            service,
            "Line faults",
            *list(self.fault.values())[:5],
            None,
            "Station",
            self.lane,
            *list(self.fault.values())[5:],
            btn("Clear faults", self.clear),
        )
        self.maint = grid(
            "Station|Coil|Extended|Home switch|Stroke|Last extend/ms|Last retract/ms|Last 3 peak mean/ms|Service"
        )
        service.addWidget(self.maint, 2)
        self.legend = label(
            "Teal: extension    Blue: retraction    Last 24 cycles    Warning: 250 ms (3 cycles)    Timeout: 600 ms"
        )
        row(
            service,
            self.legend,
            None,
            btn("Service selected station while stopped", self.service),
        )
        self.plot = Trend(self.line, self.lane)
        service.addWidget(self.plot, 2)
        self.events = grid("Session|Time/s|Code|Cause|Network|Action|Cleared")
        self.events.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeToContents
        )
        service.addWidget(self.events, 2)
        hist = self.tab("03    Traceability")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by ID or sample")
        self.search.textChanged.connect(self.history)
        self.filter = QComboBox()
        self.filter.addItems(
            [
                "All states",
                "In transit",
                "Completed",
                "Interrupted",
                "Interrupted on exit",
                "Open in prior session",
                "Not released",
                "Write pending",
            ]
        )
        self.filter.currentIndexChanged.connect(self.history)
        self.current = check("This shift only", True)
        self.current.toggled.connect(self.history)
        row(
            hist,
            "Last 300 records",
            self.search,
            self.filter,
            self.current,
            None,
            btn("Export all CSV", self.export),
        )
        self.log = grid(
            "ID|Released/s|Sample|Source|Top1|Margin|RTL Target|Actual|Position/mm|Extend/ms|Retract/ms|Status"
        )
        for i in (2, 3):
            self.log.horizontalHeader().setSectionResizeMode(
                i, QHeaderView.ResizeToContents
            )
        hist.addWidget(self.log)
        self.detail = label()
        hist.addWidget(self.detail)
        self.log.itemSelectionChanged.connect(self.inspect)
        io = self.tab("04    PLC and Bus")
        self.qc = check("Inspection interlock")
        self.qc.setToolTip(
            "Set with line stopped and clear. Three consecutive valid S5 frames lock the infeed, Reset manually after draining. "
        )
        self.qc.toggled.connect(self.quality_mode)
        self.qc_status = label()
        row(io, self.qc, self.qc_status, None)
        self.latest = label()
        self.bus = BusPlot()
        io.addWidget(self.latest)
        io.addWidget(self.bus)
        self.io = grid("Input|Address|Value|Output|Address|Value|Monitor|Value")
        io.addWidget(self.io)
        self.manual = check("Manual I1.2")
        self.manual.toggled.connect(self.mode)
        self.choose = QComboBox()
        self.choose.addItems(NAMES)
        self.choose.currentIndexChanged.connect(self.selection)
        self.confirm = btn("Select", self.confirm_selection)
        self.jog = QPushButton("Hold to jog")
        self.jog.pressed.connect(self.start_jog)
        self.tabs.currentChanged.connect(lambda _: self.release_jog())
        self.jog.released.connect(lambda: self.input("I1.3", False))
        self.pv = QSpinBox()
        self.review = QSpinBox()
        for c, v in [
            (self.pv, self.line.p.C[0].pv),
            (self.review, self.line.p.C[4].pv),
        ]:
            c.setRange(1, 999)
            c.setValue(v)
        row(
            io,
            self.manual,
            self.choose,
            self.confirm,
            self.jog,
            None,
            "Product bin",
            self.pv,
            "Inspection bin",
            self.review,
            btn("Apply when empty", self.capacity),
        )
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.animate)
        self.timer.start(20)
        self.render_state()

    def setup_runner(self, backend):
        self.runner = (
            StreamRunner(self)
            if backend == "verilator"
            else RtlRunner(self, use_cache=False)
        )
        self.runner.completed.connect(self.done)
        self.runner.failed.connect(self.failed)

    def tab(self, name):
        a = QWidget()
        self.tabs.addTab(a, name)
        v = QVBoxLayout(a)
        v.setContentsMargins(0, 9, 0, 0)
        return v

    def input(self, k, v):
        self.line.p.I[k] = v
        self.line.tick(0)

    def release_jog(self):
        if self.line.p.I["I1.3"]:
            self.jog.setDown(False)
            self.input("I1.3", False)

    def confirm_selection(self):
        p = self.line.p
        if (
            self.manual.isChecked()
            and p.I["I1.2"]
            and p.M["M0.6"]
            and not p.I["I1.3"]
            and p.M["M14.5"]
        ):
            self.line.pulse("I0.0")
        self.render_state()

    def start_jog(self):
        p = self.line.p
        if (
            p.M["M0.6"]
            and p.M["M14.5"]
            and self.manual.isChecked()
            and p.VB12 == self.choose.currentIndex()
        ):
            self.input("I1.3", True)
            self.render_state()

    def stop_line(self):
        self.line.pulse("I0.1")
        self.release_jog()
        self.isolate()
        self.render_state()

    def isolate(self):
        if self.job is not None:
            self.job = None
            self.runner.cancel()

    def begin(self):
        if self.line.p.I["I1.2"] or self.line.alarm:
            return
        self.line.pause(False)
        self.line.pulse("I0.0")
        self.render_state()

    def emergency(self):
        self.input("I0.2", self.estop.isChecked())
        if self.line.alarm:
            self.isolate()
        self.estop.setText("Release E-Stop" if self.estop.isChecked() else "E-Stop")
        self.render_state()

    def ack(self):
        if not self.line.can_reset:
            return
        self.line.pulse("I0.3")
        if not self.line.alarm:
            self.line.pause(False)
            self.selection()
        self.render_state()

    def mode(self, v):
        self.release_jog()
        self.input("I1.2", v)
        self.selection()

    def selection(self):
        if self.manual.isChecked() and not self.line.alarm:
            self.line.s.code(self.choose.currentIndex())
            self.line.tick(0)
        self.render_state()

    def swap_mode(self, checked):
        self.line.set_auto_swap(checked)
        if self.line.alarm and not checked:
            self.isolate()
        self.render_state()

    def quality_mode(self, enabled):
        if not self.line.quality_mode(enabled):
            self.statusBar().showMessage(
                "Stop and clear the line in automatic mode first", 4000
            )
        self.render_state()

    def capacity(self):
        if not self.line.p.set_counter_presets(self.pv.value(), self.review.value()):
            self.statusBar().showMessage("Stop the line and empty all bins first", 4000)
        else:
            self.statusBar().showMessage("Capacity updated VW90 / VW92", 3000)

    def service(self):
        if not self.line.service(self.lane.currentIndex()):
            self.statusBar().showMessage(
                "Disable infeed first, Drain and stop the line, then service", 5000
            )
        self.sync()

    def sync(self):
        for k in ("stick_out", "stick_in", "aging"):
            box = self.fault[k]
            box.blockSignals(True)
            box.setChecked(self.lane.currentIndex() in getattr(self.line, k))
            box.blockSignals(False)

    def inject(self, k, v):
        line = self.line
        if k == "jam":
            line.jam = v
        elif k == "jump":
            line.jump = v
        elif k == "link":
            line.s.link_up = not v
        elif k == "hb":
            line.s.hb_enabled = not v
        elif k == "drop":
            line.s.drop_result = v
        else:
            s = getattr(line, k)
            (s.add if v else s.discard)(self.lane.currentIndex())
        line.tick(0)
        if line.alarm:
            self.isolate()
        self.render_state()

    def clear(self):
        for s in (self.line.stick_in, self.line.stick_out, self.line.aging):
            s.clear()
        for b in self.fault.values():
            b.setChecked(False)

    def save_view(self):
        dest = ROOT / "docs/multi/manual"
        dest.mkdir(exist_ok=True)
        path = dest / f"page{self.tabs.currentIndex() + 1}_{time.time_ns()}.png"
        success = self.grab().save(str(path))
        self.statusBar().showMessage(
            f"Saved {path}" if success else "Capture failed", 4000
        )

    def export(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Export production and alarm records"
        )
        if folder:
            try:
                out = Path(folder) / f"line_{time.time_ns()}"
                out.mkdir()
                self.line.export(out)
                self.statusBar().showMessage(f"Exported to {out}", 6000)
            except (OSError, sqlite3.Error) as e:
                self.statusBar().showMessage(f"Export failed {e}", 6000)

    def toggle(self, v):
        if not v:
            self.isolate()
        else:
            self.error = ""
            self.line.rtl_failed = False
            self.line.clear_event("H01")

    def done(self, res):
        item = self.job
        if not item or item.result is not None or res.get("request_id") != item.number:
            return
        if not res.get("fresh") or res.get("pixel_key") != item.key:
            self.failed("Current part and RTL result mismatch")
            return
        if not self.auto.isChecked() or (
            self.line.swap_deadline is None
            and (not self.line.p.M["M0.5"] or self.line.alarm)
        ):
            self.isolate()
            return
        item.result = dict(
            res, icon=item.icon, origin=f"{res['origin']} · Infeed #{item.number}"
        )

    def failed(self, msg, *, source=None):
        path = (
            source
            if source is not None
            else (Path(self.job.path).name if self.job else "")
        )
        self.isolate()
        self.error = " ".join(str(msg).split())[:70].replace("<", "&lt;")
        self.auto.setChecked(False)
        self.line.rtl_failed = True
        self.line.tick(0)
        self.line.record(
            "H01",
            f"RTL Computation failed {path}",
            f"Check {self.engine} and image, Re-enable infeed",
        )

    def upstream_step(self):
        line = self.line
        if line.swap_deadline is not None:
            return
        if not line.p.M["M0.5"] or not self.auto.isChecked():
            self.isolate()
            return
        if line.paused or not line.ready:
            return
        if self.job:
            if self.job.result is not None and line.feed(
                self.job.path, self.job.result
            ):
                self.job = None
            return
        # A single camera position holds the physical item until its own
        # inference finishes. Only then does the downstream photoeye fire.
        try:
            started = time.monotonic()
            path = random.choice(self.upstream)
            self.arrivals += 1
            _, pic, px = preprocess_rgb565(
                DATASET_DIR / path, out=getattr(self.runner, "frame", None)
            )
            self.job = Arrival(
                self.arrivals,
                path,
                pil_to_qpixmap(pic, 56),
                pixel_key(px),
                started,
            )
            self.runner.submit(px, request_id=self.job.number)
        except Exception as e:
            self.failed(e)

    def animate(self):
        self.line.tick()
        self.upstream_step()
        if self.line.now % 100 == 0:
            self.render_state()
        self.belt.update()

    def history(self):
        try:
            self.refresh_history()
        except sqlite3.Error as e:
            self.statusBar().showMessage(f"History refresh failed {e}", 2000)
            return False
        return True

    def refresh_history(self):
        line = self.line
        term = "%" + self.search.text().strip() + "%"
        state = self.filter.currentText() if self.filter.currentIndex() else "%"
        self.records = list(
            line.db.execute(
                """SELECT * FROM part_history WHERE session LIKE ? AND (sample LIKE ? OR CAST(id AS TEXT) LIKE ?) AND state LIKE ? ORDER BY id DESC LIMIT 300""",
                (line.session if self.current.isChecked() else "%", term, term, state),
            )
        )

        def view(r):
            a = next((a for a in line.active if a.id == r[0]), None)
            return [
                r[0],
                f"{r[2] / 1000:.2f}",
                Path(r[3]).stem,
                english(r[4]),
                ("Foreign object" if r[5] == 4 else NAMES[r[5]])
                if r[5] is not None
                else "—",
                r[6],
                f"S{r[7]}",
                f"S{r[8]}" if r[8] else "—",
                a.pos / 10 if a else r[9],
                r[10],
                r[11],
                r[12],
            ]

        selected = self.log.currentRow()
        old = self.log.item(selected, 0) if selected >= 0 else None
        ident = old.text() if old else None
        fill(
            self.log,
            [[v if v is not None else "—" for v in view(r)] for r in self.records],
        )
        if self.records:
            self.log.selectRow(
                next((i for i, r in enumerate(self.records) if str(r[0]) == ident), 0)
                if selected > 0
                else 0
            )
        self.inspect()
        fill(
            self.events,
            [
                [
                    dt[5:19].replace("T", " "),
                    f"{t / 1000:.2f}",
                    code,
                    english(reason),
                    net or "—",
                    english(adv),
                    f"{end / 1000:.2f}" if end is not None else "Active",
                ]
                for _, dt, t, code, reason, adv, net, end in line.db.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT 100"
                )
            ],
        )

    def inspect(self):
        j = self.log.currentRow()
        if 0 <= j < len(self.records):
            r = self.records[j]
            self.detail.setText(
                f"#{r[0]}    /    Session {r[1][:19]}       INT32   {r[14]}       "
                + (
                    "Foreign object"
                    if r[5] == 4
                    else "Low margin"
                    if r[7] == 5
                    else "Product lane"
                )
                + "       "
                + (
                    f"Elapsed {r[13] - r[2]} ms"
                    if r[13] is not None
                    else "Write pending"
                    if r[12] == "Write pending"
                    else "Incomplete"
                )
            )
        else:
            self.detail.setText("Select a record to inspect scores and routing")

    def render_state(self):
        line = self.line
        p = line.p
        if p.I["I1.3"] and (not p.M["M0.6"] or p.VB12 != self.choose.currentIndex()):
            self.release_jog()
        run = p.M["M0.5"]
        armed = p.sensors["V13.2"]
        self.qc.blockSignals(True)
        self.qc.setChecked(armed)
        self.qc.blockSignals(False)
        self.qc.setEnabled(
            not (run or line.active or line.alarm or line.paused or p.I["I1.2"])
            and p.M["M14.5"]
        )
        ids = ", ".join(f"#{i}" for i in line.review_ids)
        self.qc_status.setText(
            f"V13.2  {int(armed)}  / VW110  {p.mem['VW110']} / 3  / M17.0  {int(p.M['M17.0'])} "
            + (
                f"Consecutive arrivals at S5 {ids}"
                if ids
                else "In frame order, Three consecutive parts sent to S5 trigger a controlled stop"
            )
        )
        ok = p.hb_ok.q and p.T43.cv < 5
        self.start.setEnabled(
            not run
            and ok
            and not line.alarm
            and not self.manual.isChecked()
            and p.M["M14.5"]
        )
        swapping = line.swap_deadline is not None
        self.stop.setEnabled(run or self.manual.isChecked() or swapping)
        self.stop.setText("Cancel restart" if swapping else "Stop")
        self.pause.setEnabled(run)
        self.pause.setText("Resume" if line.paused else "Pause")
        self.confirm.setEnabled(p.M["M0.6"] and p.M["M14.5"] and not p.I["I1.3"])
        self.jog.setEnabled(
            p.M["M0.6"]
            and p.VB12 == self.choose.currentIndex()
            and (p.I["I1.3"] or p.M["M14.5"])
        )
        self.choose.setEnabled(not p.I["I1.3"])
        self.manual.setEnabled(not run and not p.I["I1.3"])
        self.velocity.setText(f"{line.speed:3d} mm/s")
        self.clock.setText(f"Sim {line.now / 1000:7.1f} s   ·   20 ms / Scan")
        self.reset.setText(
            f"Confirm replacement {line.full_bins} and reset"
            if line.alarm and line.full_bins
            else "Clear line / Reset bins"
        )
        self.reset.setEnabled(line.can_reset)
        if swapping:
            self.reset.setText("Changing")
        status = (
            "Auto changeover"
            if swapping
            else "Tripped"
            if line.alarm
            else "Manual"
            if p.I["I1.2"]
            else "Checking heartbeat"
            if not ok
            else "Ready"
            if not run
            else "Paused"
            if line.paused
            else "Draining"
            if p.M["M17.0"]
            else "Ejecting"
            if line.cycles
            else "Running"
        )
        self.state.setText(
            f'<b style="color:{AMBER if swapping or (run and p.M["M17.0"]) else RED if line.alarm else TEAL}">● {status}</b>'
        )
        desc = (
            " ".join(line.alarm)
            + "".join(
                f" · {code} {reason}"
                for code, reason, _ in line.alarm_causes.values()
                if code != line.alarm[0]
            )
            + (
                " · Reset enabled"
                if self.reset.isEnabled()
                else " · " + line.reset_reason
            )
            if line.alarm
            else (
                "H01 " + self.error
                if self.error
                else "All capacity reserved, Waiting for cylinders to return"
                if p.M["M14.6"]
                else "Manual mode Confirm station selection, then hold Jog. Release to retract, Auto count disabled. "
                if p.I["I1.2"]
                else ("Infeed enabled" if line.ready else "Infeed locked")
                + "  /  Min. spacing 95 mm  ·  Disable infeed to drain the line, Stopping interrupts tracking. "
                if run
                else "Wait for heartbeat then press Start. Vision first, Route by encoder position after validation. "
            )
        )
        if self.job and run and not line.paused and not line.alarm:
            if self.job.result is None:
                desc = f"Image captured  /  Running {self.engine} full CNN, Release after inference. Pause to delay release. "
            else:
                desc = "Inference complete  /  Waiting for PLC Infeed permit"
        if not line.alarm and p.M["M17.0"]:
            desc = f"Quality interlock {ids} Consecutive inspections, Infeed locked. {'Resume conveyor, ' if line.paused else ''} Stop when line is clear. "
        elif armed and not line.alarm and run:
            desc = f"Consecutive inspections {p.mem['VW110']}/3 · " + desc
        if swapping:
            remaining = (line.swap_deadline - line.now) / 1000
            desc = f"{line.full_bins} Bin full · Changing bins · {remaining:.1f} s until restart / Press Cancel restart for manual reset"
        elif line.alarm and line.full_bins and self.reset.isEnabled():
            desc += " · Manual changeover required, Reset and restart"
        if line.storage_error:
            storage = f"H03 Trace write failed, Infeed inhibited, Retry pending · Staged {len(line.pending_writes)} operations"
            desc = desc + " " + storage if line.alarm else storage
        msg_color = (
            AMBER
            if swapping
            else RED
            if line.alarm or self.error or line.storage_error
            else WHITE
        )
        self.msg.setText(
            f'<font color="{msg_color}">{desc}</font>'
            + (
                f'<font color="{AMBER}"> bin ≥ 80% '
                + ", ".join(f"S{i + 1}" for i in sorted(line.bin_warnings))
                + "</font>"
                if line.bin_warnings
                else ""
            )
            + (
                '<font color="#ffc267"> Service due '
                + " / ".join(f"S{i + 1}" for i in sorted(line.warn))
                + "</font>"
                if line.warn
                else ""
            )
        )
        n = sum(line.completed)
        for a, (title, value, color) in zip(
            self.cards,
            [
                ("Belt speed · mm/s", line.measured if p.Q["Q0.0"] else 0, TEAL),
                (
                    "In transit / Purge required",
                    f"{len(line.active)} / {len(line.frozen)}",
                    BLUE,
                ),
                ("Completed · parts", n, WHITE),
                ("Reject / Inspection", line.completed[4], AMBER),
                (
                    "Sim · parts/min",
                    f"{60000 * n / line.run_ms:.1f}" if line.run_ms else "—",
                    TEAL,
                ),
                (
                    "Tripped / Aborted",
                    f"{line.faults} / {line.aborted}",
                    RED if line.faults else WHITE,
                ),
            ],
        ):
            a.setText(
                f'<font color="{MUTE}">{title}</font><br><b style="font-size:22px;color:{color}">{value}</b>'
            )
        if self.job:
            item = self.job
            self.camera.setPixmap(item.icon)
            elapsed = time.monotonic() - item.started
            stage = (
                "Classified · Awaiting release"
                if item.result is not None
                else f"full RTL Inferring {elapsed:.1f} s · Part at camera"
            )
            self.up.setText(f"Upstream #{item.number}  /  RGB565 56 × 56<br>{stage}")
        else:
            self.camera.setText("Camera")
            self.up.setText(
                "Camera  /  Quality interlock, Infeed disabled"
                if p.M["M17.0"]
                else "Camera  /  Infeed off"
                if not self.auto.isChecked()
                else "Camera  /  Awaiting start or resume"
                if not run or line.paused or line.storage_error or line.alarm
                else "Camera  /  Waiting for bin change"
                if p.M["M14.6"]
                else "Camera  /  Awaiting material"
            )
        self.route.setText(
            f"{self.engine} Per-part inference · {len(self.upstream)} images  /  Auto changeover {line.swap_count} cycles"
        )
        fill(
            self.live,
            [
                [
                    f"#{a.id}",
                    a.slot + 1 if a.slot >= 0 and not a.hit else "—",
                    Path(a.sample).stem + " · " + a.result["origin"],
                    "S" + str(a.target + 1) if a.target >= 0 else "—",
                    a.pos / 10,
                    (a.target + 1) * 100 if a.target >= 0 else "—",
                    a.phase,
                    a.result.get("margin", "—"),
                    f"{((a.end or line.now) - a.start) / 1000:.2f}",
                ]
                for a in sorted(line.active + line.frozen, key=lambda a: a.id)
            ],
        )
        if line.revision != self.revision and self.history():
            self.revision = line.revision
        if self.maint.parentWidget().isVisibleTo(self.tabs):
            rows = []
            for i, h in enumerate(line.trend):
                rows.append(
                    [
                        f"S{i + 1} {NAMES[i]}",
                        int(p.Q[f"Q0.{i + 1}"]),
                        int(p.sensors[f"V22.{i}"]),
                        int(p.sensors[f"V23.{i}"]),
                        f"{line.rams[i]:.0%}",
                        *(h[-1] if h else ("—", "—")),
                        round(max(map(sum, zip(*h[-3:]))) / 3) if len(h) >= 3 else "—",
                        "Service due" if i in line.warn else "Monitoring",
                    ]
                )
            fill(self.maint, rows)
            self.plot.update()
        if self.log.parentWidget().isVisibleTo(self.tabs):
            for j, r in enumerate(self.records):
                if r[12] == "In transit":
                    for a in line.active:
                        if a.id == r[0]:
                            self.log.item(j, 8).setText(str(a.pos / 10))
        if self.io.parentWidget().isVisibleTo(self.tabs):
            a = line.last
            self.latest.setText(
                f"Last release #{a.id} {Path(a.sample).stem} {a.result['origin']} / TX waveform · ms / INT32 {a.result['scores']}"
                if a
                else "Waiting for parts  / Transmitter VALID, 3-bit code and complement  / Time axis ms"
            )
            self.bus.trace = a.result["trace"] if a else []
            self.bus.update()
            extra = [
                ("VW20", p.mem["VW20"]),
                ("VW32", p.mem["VW32"]),
                ("VB12", p.VB12),
                ("C5", p.hb_ok.cv),
                ("T37", p.T37.cv),
                ("T45", p.T45.cv),
            ] + [(f"M14.{i}", int(p.M[f"M14.{i}"])) for i in range(6)]
            rows = []
            for i, (addr, v) in enumerate(p.I.items()):
                out = f"Q0.{i}"
                rows.append(
                    [
                        "Start Stop E-Stop Reset Photoeye B0 B1 B2 VALID Heartbeat Manual Jog".split()[
                            i
                        ],
                        addr,
                        int(v),
                        *(
                            [
                                ["Conveying", *NAMES, "Run lamp", "Alarm"][i],
                                out,
                                int(p.Q[out]),
                            ]
                            if i < 8
                            else [""] * 3
                        ),
                        *extra[i],
                    ]
                )
            fill(self.io, rows)
        self.belt.update()

    def event(self, event):
        if event.type() == event.Type.WindowDeactivate and hasattr(self, "jog"):
            self.release_jog()
        return super().event(event)

    def closeEvent(self, event):
        self.timer.stop()
        self.release_jog()
        try:
            self.line.close()
        except sqlite3.Error as exc:
            self.auto.setChecked(False)
            answer = QMessageBox.warning(
                self,
                "Unsaved history",
                f"{exc}\n Keep open to retry after recovery. Discard unsaved records and exit??",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.timer.start()
                event.ignore()
                return
            self.line.db.close()
        self.runner.close()
        event.accept()


def Window(demo=False, *, backend="vivado"):
    """Default to the six-instance line. Older backends are explicit regression fixtures."""
    if backend == "vivado":
        if not demo:
            from twin_hmi import TwinWindow as FactoryWindow

            return FactoryWindow()
        from vivado_line import VivadoWindow

        return VivadoWindow(demo)
    return LineWindowBase(demo, backend=backend)


if __name__ == "__main__":
    sys.modules.setdefault("line_hmi", sys.modules[__name__])
    if not any(
        arg in sys.argv for arg in ("--icarus", "--verilator", "--capture-stages")
    ):
        from vivado_line import main

        main()
        sys.exit()
    print("[DEPRECATED] Offline regression only. Use vivado_line.py for production.")
    app = QApplication(sys.argv)
    demo = "--capture-stages" in sys.argv
    w = Window(demo, backend="icarus" if "--icarus" in sys.argv else "verilator")
    if demo:
        from line_fixtures import capture

        capture(w)
    else:
        w.showMaximized()
        sys.exit(app.exec())
