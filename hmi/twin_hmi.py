"""Interactive factory console. Presentation never drives the simulation clock."""

from PySide6.QtCore import Qt, QPointF, QEvent
from PySide6.QtGui import (
    QPainter,
    QPen,
    QColor,
    QFont,
    QShortcut,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QSizePolicy,
    QScrollArea,
    QTabWidget,
)
from factory_hmi import FactoryWindow
from line_hmi import row, btn, check, NAMES, grid, fill
from floor_art import ModelFloor as Campus
from factory import box_id
from twin import TwinLine, SLOTS, REORDER, RESTOCK


def style(dark):
    bg, card, text, sub, line, accent, sel = (
        ("#14171C", "#212832", "#F5F6F8", "#BAC9DA", "#394555", "#75B6FF", "#243B59")
        if dark
        else (
            "#F5F6F8",
            "#FFFFFF",
            "#191C21",
            "#586579",
            "#D9E0E9",
            "#005DC6",
            "#E5EFFF",
        )
    )
    return f"""
    QWidget {{color:{text};font:14px 'Segoe UI';}}
    QMainWindow,QWidget#body,QScrollArea,QWidget#surface,QScrollArea > QWidget,QTabBar,QTabWidget,QTabWidget::pane {{background:{bg};border:none;}}
    QLabel#title {{font-size:21px;font-weight:700;}}
    QLabel#meta {{font-size:13px;color:{sub};}}
    QLabel#stat {{font-size:18px;font-weight:600;padding:0 12px;}}
    QLabel#info {{background:{card};padding:6px 9px;border-radius:7px;}}
    QWidget#bar,QWidget#aside {{background:{card};border-radius:14px;}}
    QPushButton,QComboBox,QLineEdit {{border:1px solid {line};border-radius:8px;background:{card};padding:5px 10px;min-height:21px;}}
    QComboBox {{padding-right:20px;}}
    QSpinBox {{background:{card};color:{text};min-height:27px;}}
    QLabel#detail {{background:{card};}}
    QPushButton:focus,QComboBox:focus,QSpinBox:focus,QLineEdit:focus,QCheckBox:focus,QTabBar::tab:focus{{border:2px solid {accent};}}
    QPushButton:hover,QPushButton:checked {{background:{sel};color:{accent};border-color:{accent};}}
    QPushButton#go {{background:#0969DA;color:white;border-color:#0969DA;font-weight:600;padding:5px 19px;}}
    QPushButton#estop {{background:#BD2736;color:white;border-color:#BD2736;font-weight:700;padding:5px 18px;}}
    QPushButton:disabled,QPushButton#go:disabled,QSpinBox:disabled,QCheckBox:disabled {{color:{sub};background:{bg};border-color:{line};}}
    QTabBar::tab {{border:none;color:{sub};padding:8px 17px;margin:2px;border-radius:9px;}}
    QTabBar::tab:selected {{background:{sel};color:{accent};font-weight:700;}}
    QTabBar::tab:hover{{color:{accent};}}
    QTableWidget{{background:{card};alternate-background-color:{bg};border:none;selection-background-color:{sel};selection-color:{accent};border-radius:11px;}}
    QHeaderView::section{{background:{card};padding:7px;color:{sub};border:0;border-bottom:1px solid {line};}}
    QCheckBox::indicator {{width:16px;height:16px;}}
    QSlider::groove:horizontal{{background:{line};height:5px;}}
    QSlider::handle:horizontal{{width:15px;background:{accent};margin:-5px 0;border-radius:7px;}}
    QSlider::sub-page:horizontal{{background:{accent};}}
    QStatusBar{{color:{sub};background:{bg}}}
    """


def text(s="", kind="meta"):
    w = QLabel(s)
    w.setObjectName(kind)
    return w


class Chart(QWidget):
    def __init__(self, h):
        super().__init__()
        self.h = h
        self.setMinimumHeight(237)
        self.setAccessibleName("Throughput and utilization")

    def paintEvent(self, e):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        f = self.h.line
        w = self.width()
        height = self.height()
        sub = "#B6C5D7" if self.h.dark else "#55657A"
        muted = "#394555" if self.h.dark else "#DEE6ED"
        fg = "#E6EDFA" if self.h.dark else "#243954"

        def title(x, y, s, c=fg, size=16):
            a = QFont("Segoe UI")
            a.setPixelSize(size)
            g.setFont(a)
            g.setPen(QColor(c))
            g.drawText(QPointF(x, y), s)

        def seg(x, y, X, Y, c, d):
            g.setPen(QPen(QColor(c), d, Qt.SolidLine, Qt.RoundCap))
            g.drawLine(QPointF(x, y), QPointF(X, Y))

        left = w * 0.55
        title(12, 26, "Conveyor speed   ·   mm/s")
        title(left - 152, 26, "Last 120 Time/s", sub, 13)
        for i in range(4):
            y = 55 + i * (height - 89) / 3
            title(12, y + 4, str(150 - i * 50), sub, 13)
            seg(54, y, left - 30, y, muted, 1)
        history = list(f.series)
        for i in range(1, len(history)):

            def px(j):
                return 54 + (left - 84) * j / 119

            def py(j):
                return height - 34 - history[j][0] * (height - 89) / 150

            seg(px(i - 1), py(i - 1), px(i), py(i), "#3988F7", 2.5)
        if not history:
            title(85, height * 0.55, "Speed history starts with production", sub, 14)
        title(left + 4, 26, "Utilization and infeed restriction")
        loads = self.h.loads() + [("Raw crane", f.raw.ms / max(1, f.clock))]
        for i, (name, n) in enumerate(loads):
            y = 56 + i * (height - 86) / 5
            title(left + 6, y + 4, name, sub, 14)
            x = left + 95
            seg(x, y, w - 78, y, muted, 8)
            if n:
                seg(
                    x,
                    y,
                    x + (w - 78 - x) * n,
                    y,
                    ("#219C87" if self.h.dark else "#007866")
                    if i != 4
                    else ("#E19B32" if self.h.dark else "#995400"),
                    8,
                )
            title(w - 62, y + 4, f"{n:.0%}", fg, 13)
        g.end()


class TwinWindow(FactoryWindow):
    line_class = TwinLine

    def __init__(self, demo=False):
        super().__init__(demo)
        f = self.line
        from pathlib import Path

        manifest = Path(__file__).resolve().parents[1] / "dataset/production/images.txt"
        paths = tuple(manifest.read_text("utf8").splitlines())
        if (
            not paths
            or len(paths) != len(set(paths))
            or not set(paths).issubset(self.upstream)
        ):
            raise ValueError("Missing infeed manifest, duplicate or invalid paths")
        self.upstream = f.paths = paths
        self.chosen = None
        self.following = False
        self.packed = {}
        self.last_box = 0
        self.last_draw = -100
        self.dark = False
        self.setWindowTitle(
            "Smart Factory    ·    Warehousing and Vision Sorting    /    BSAS402"
        )
        old = self.takeCentralWidget()
        body = QWidget()
        body.setObjectName("body")
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 8)
        layout.setSpacing(6)
        self.state.setObjectName("meta")
        self.clock.setObjectName("meta")
        self.full = btn("Full screen", self.fullscreen)
        self.full.setToolTip("F11 Full screen, Esc Back")
        self.theme = btn("Theme", self.appearance)
        self.title = text("Smart Factory", "title")
        self.top = row(
            layout,
            self.title,
            self.state,
            None,
            self.start,
            self.pause,
            self.stop,
            self.reset,
            self.estop,
            self.theme,
            self.full,
        )
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)
        layout.addWidget(self.tabs, 1)
        pages = [self.tabs.widget(i) for i in range(7)]
        for i in reversed(range(7)):
            self.tabs.removeTab(i)
        self.home = QWidget()
        home = QVBoxLayout(self.home)
        home.setContentsMargins(0, 5, 0, 0)
        home.setSpacing(7)
        ribbon = QWidget()
        ribbon.setObjectName("bar")
        bar = QHBoxLayout(ribbon)
        bar.setContentsMargins(10, 8, 10, 8)
        self.stats = []
        for i, s in enumerate(
            (
                "Raw stock  /  boxes",
                "Hopper  /  parts",
                "Sorted  /  parts",
                "Finished stock  /  boxes",
                "Shipped  /  boxes",
                "Quarantine  /  parts",
            )
        ):
            v = QVBoxLayout()
            v.setSpacing(1)
            tag = text(s)
            tag.setContentsMargins(12, 0, 0, 0)
            v.addWidget(tag)
            a = text("0", "stat")
            self.stats.append(a)
            v.addWidget(a)
            bar.addLayout(v, 1)
        home.addWidget(ribbon)
        self.tour = btn("Auto tour", self.touring)
        self.tour.setCheckable(True)
        self.batch_info = text(f"Demo  ·  {len(paths)} images")
        self.batch_info.setToolTip(
            "Filtered by V4 classification history. Not for accuracy evaluation. "
        )
        self.quiet = check("Reduce motion")
        self.auto.setText("Auto feed")
        self.auto.setToolTip(
            "When disabled, unreleased parts return to the hopper. A new capture is required. "
        )
        self.auto.toggled.connect(lambda v: setattr(f, "loading", v))
        self.auto_ship.setToolTip(
            "Available 22 boxes trigger dispatch of 6 boxes, retain 16 boxes. Manual orders take priority"
        )
        self.scene = Campus(self)
        self.scene.setStyleSheet("border-radius:14px")
        self.quiet.toggled.connect(lambda v: setattr(self.scene, "motion", not v))
        field = QHBoxLayout()
        field.addWidget(self.scene, 1)
        self.aside = QWidget()
        self.aside.setObjectName("aside")
        self.aside.setFixedWidth(264)
        detail = QVBoxLayout(self.aside)
        detail.setContentsMargins(14, 14, 14, 12)
        self.obj = text("Device", "title")
        row(detail, self.obj, None, btn("Close", lambda: self.select(None)))
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignCenter)
        detail.addWidget(self.picture)
        self.info = QLabel()
        self.info.setObjectName("detail")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.PlainText)
        self.info.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.info)
        self.info.setMinimumWidth(186)
        detail.addWidget(scroll, 1)
        self.follow = btn("Follow", self.lock, "go")
        detail.addWidget(self.follow)
        self.aside.hide()
        field.addWidget(self.aside)
        home.addLayout(field, 1)
        self.fit_btn = btn("Fit", self.fit)
        self.pick = QComboBox()
        self.pick.addItems(
            [
                "Locate",
                "Raw store",
                "Bin tipper",
                "Vision camera",
                "Finished store",
                "Quarantine",
                "AGV 01",
                "AGV 02",
                "AGV 03",
                "AGV 04",
                "AGV 05",
                "Loading A",
                "Loading B",
                "Supply truck",
            ]
        )
        self.pick.activated.connect(self.locate)
        self.tools = row(
            home,
            self.batch_info,
            self.auto,
            self.auto_ship,
            self.quiet,
            None,
            self.pick,
            self.tour,
            btn("-", lambda: self.zoom(0.8)),
            self.fit_btn,
            btn("+", lambda: self.zoom(1.25)),
        )
        self.note = text()
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.note.setMinimumHeight(24)
        foot = row(layout, self.note, self.clock, btn("Snapshot", self.save_view))
        foot.setStretch(0, 1)
        self.tabs.addTab(self.home, "Plant")
        vision = pages[1].layout()
        self.workers = [text("", "info") for i in range(6)]
        worker_row = QHBoxLayout()
        for w in self.workers:
            w.setAlignment(Qt.AlignCenter)
            worker_row.addWidget(w, 1)
        vision.insertLayout(0, worker_row)
        self.result = text("", "info")
        vision.addWidget(self.result)
        vision.addWidget(btn("Track selected part", self.track_live))
        self.vision_page = pages[1]
        self.visual_page(pages[1], "Vision")
        analysis = self.tab("Analytics")
        self.chart = Chart(self)
        self.report = text("", "info")
        analysis.addWidget(self.report)
        analysis.addWidget(self.chart, 3)
        self.kpis = grid(
            "Station|Class|Sorted|Share|Bin|Sealed|Stock/boxes|Reserved/boxes|Shipped/boxes"
        )
        analysis.addWidget(self.kpis, 2)
        self.detail_board = self.chart.parentWidget()
        self.slots_count.setRange(SLOTS, SLOTS)
        self.slots_count.setEnabled(False)
        self.raw_stop = check("Raw crane fault")
        self.tip_stop = check("Tipper fault")
        self.freeze.setText("Product crane fault")
        self.raw_stop.toggled.connect(lambda v: self.fault_unit(True, v))
        self.tip_stop.toggled.connect(lambda v: self.fault_unit(False, v))
        row(
            self.dispatch.layout(),
            self.raw_stop,
            self.tip_stop,
            self.flowbox,
            self.swap,
            None,
            "Speed",
            self.speed,
            self.velocity,
        )
        self.visual_page(self.dispatch, "Logistics", 1170)
        plc = pages[4].layout()
        self.scope = QComboBox()
        self.scope.addItems(
            [
                "PLC 1   Sorting",
                "PLC 2   Fleet",
                "PLC 3   Finished store",
                "PLC 4   Loading",
                "PLC 5   Raw store",
                "PLC 6   Feeding",
            ]
        )
        self.scope_info = text()
        row(plc, self.scope, self.scope_info, None)
        self.scope_table = grid("Address|Symbol|Signal|Value")
        plc.addWidget(self.scope_table, 2)
        self.scope_table.hide()
        self.symbols = [
            (Path(__file__).resolve().parents[1] / f"plc/twin/cell{k}.tsv")
            .read_text("utf8")
            .splitlines()
            for k in range(1, 7)
        ]
        self.visual_page(pages[4], "PLC and Bus")
        self.visual_page(pages[2], "Diagnostics")
        self.history_tabs = QTabWidget()
        self.history_tabs.addTab(pages[3], "Parts")
        self.history_tabs.addTab(self.ledger, "Transfers")
        self.sources = grid("Time (s)|Raw tote|Unit|Capture|Part ID|Stage")
        self.history_tabs.addTab(self.sources, "Material origin")
        self.visual_page(self.history_tabs, "Traceability")
        row(pages[3].layout(), btn("Locate selected part", self.trace_row))
        self.moves.cellDoubleClicked.connect(self.box_row)
        self.live.cellDoubleClicked.connect(lambda *_: self.track_live())
        self.log.cellDoubleClicked.connect(lambda *_: self.trace_row())
        self.tabs.currentChanged.connect(self.tab_change)
        self.tabs.setCurrentIndex(0)
        self.legacy = old
        old.setParent(self)
        old.hide()
        pages[0].setParent(old)
        pages[0].hide()
        self.shortcuts = []
        for key, action in [
            ("F11", self.fullscreen),
            ("Escape", self.escape),
            ("Ctrl+0", self.fit),
            ("Ctrl+=", lambda: self.zoom(1.25)),
            ("Ctrl+-", lambda: self.zoom(0.8)),
        ]:
            s = QShortcut(QKeySequence(key), self)
            s.activated.connect(action)
            self.shortcuts.append(s)
        from PySide6.QtWidgets import QTableWidget

        for table in self.tabs.findChildren(QTableWidget):
            table.setProperty("nativeColors", True)
        from line_hmi import Drawing

        for drawing in self.tabs.findChildren(Drawing) + [self.bus]:
            drawing.setProperty("studioLight", True)
        self.camera.setStyleSheet("background:#e3edf6;color:#193149;border-radius:8px")
        self.clock.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.apply_theme()
        self.resize(1600, 970)
        from studio import Studio

        self.studio = Studio(self, home, field, ribbon)
        self.ready_ui = True
        self.render_state()

    def visual_page(self, page, title, width=1130):
        area = QScrollArea()
        area.setWidgetResizable(True)
        page.setObjectName("surface")
        page.setMinimumSize(width, 510)
        area.setWidget(page)
        area.setFrameShape(QScrollArea.NoFrame)
        self.tabs.addTab(area, title)

    def visible_page(self, page):
        return page.isVisibleTo(self.tabs)

    def tab_change(self):
        if hasattr(self, "studio"):
            self.studio.sync()
        self.release_jog()
        self.render_state()

    def repair(self):
        super().repair()
        self.raw_stop.setChecked(False)
        self.tip_stop.setChecked(False)

    def fault_unit(self, raw, v):
        f = self.line
        if raw:
            f.raw.jammed = v
        else:
            f.feeder_fault = v
        key = "R05" if raw else "R06"
        if v:
            f.record(
                key,
                "Raw crane fault" if raw else "Tipper fault",
                "Restore handling equipment",
            )
        else:
            f.clear_event(key)
        f.tick(0)

    def appearance(self):
        self.dark = False
        self.apply_theme()

    def apply_theme(self):
        from studio import CSS

        self.setStyleSheet(style(False) + CSS)
        self.theme.setText("Light" if self.dark else "Dark")
        self.scene.update()

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and hasattr(self, "full"):
            self.full.setText(
                "Exit full screen" if self.isFullScreen() else "Full screen"
            )

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "ready_ui"):
            self.studio.sizes()
            compact = self.width() < 1030
            self.quiet.setText("Motion off" if compact else "Reduce motion")
            self.title.setText("Plant" if compact else "Smart Factory")
            self.pick.setMaximumWidth(84 if compact else 160)

    def escape(self):
        if hasattr(self, "studio") and self.tabs.currentIndex() != 0:
            self.studio.back()
            return
        if self.isFullScreen():
            self.fullscreen()
        self.fit()

    def touring(self):
        self.scene.next_cut = 0
        self.following = False
        self.aside.hide()
        if not self.tour.isChecked():
            self.fit()

    def manual_view(self):
        self.scene.located = None
        self.tour.setChecked(False)
        self.following = False

    def zoom(self, k):
        self.manual_view()
        self.scene.zoom_at(k)

    def fit(self):
        self.manual_view()
        self.scene.fit()
        self.select(None)

    def select(self, key):
        self.manual_view()
        self.chosen = key
        self.aside.setVisible(bool(key))
        if key:
            self.describe()
        self.scene.update()

    def locate(self, i):
        options = [
            None,
            ("raw", 0),
            ("feed", 0),
            ("camera", 0),
            ("stock", 0),
            ("qc", 0),
            *(("car", j) for j in range(5)),
            ("truck", 0),
            ("truck", 1),
            ("truck", -1),
        ]
        key = options[i]
        if key and key[0] == "car" and key[1] >= self.line.count:
            key = None
        self.pick.setCurrentIndex(0)
        self.select(key)
        if key:
            self.lock()

    def lock(self):
        self.following = not self.following
        self.scene.advance()
        self.describe()

    def track_live(self):
        j = max(0, self.live.currentRow())
        item = self.live.item(j, 0)
        if item:
            self.track(int(item.text().strip("#")))
        else:
            self.statusBar().showMessage("No parts in transit", 2500)

    def trace_row(self):
        j = self.log.currentRow()
        if j >= 0 and self.records[j][1] == self.line.session:
            self.track(self.records[j][0])
        else:
            self.statusBar().showMessage("Select a record from this shift", 2000)

    def track(self, k):
        self.tabs.setCurrentIndex(0)
        self.select(("part", k))
        self.lock()

    def box_row(self, j, _):
        label = self.moves.item(j, 1).text()
        k = self.lookup.valueFromText(label)
        self.tabs.setCurrentIndex(0)
        self.select(("box", k))
        self.lock()

    def describe(self):
        if not self.chosen:
            return
        k, i = self.chosen
        f = self.line
        self.picture.hide()
        title = ""
        lines = []
        box = None
        if k == "car":
            c = f.cars[i]
            title = f"AGV  {i + 1:02}"
            lines = [
                c.state,
                f"Battery   {c.battery:.1f} %",
                f"Distance   {c.metres} m",
                f"Blocked   {c.waiting / 1000:.1f} s",
            ]
            if c.task:
                lines += [
                    c.task.kind + f"   {box_id(c.task.box.id)}",
                    f"Route   {len(c.path)} steps",
                ]
        elif k == "truck":
            title = "Supplier" if i < 0 else "Dock " + "AB"[i]
            if i < 0:
                lines = [
                    f"Dispatched   {f.deliveries} trucks",
                    f"To unload   {f.delivery} boxes",
                    f"Below {REORDER} boxes, replenish to {RESTOCK} boxes",
                    "Replenishing" if f.topup else "Idle",
                ]
            else:
                t = f.trucks[i]
                lines = (
                    [
                        f"T{t.id:03}",
                        f"Loading   {len(t.cargo)} / {sum(t.need)} boxes",
                        f"Reserved   {len(t.reserved)} boxes",
                        *(f"{NAMES[j]}   {n} boxes" for j, n in enumerate(t.need)),
                    ]
                    if t
                    else [
                        "Awaiting stock",
                        "Available stock threshold 22 boxes",
                        "Auto load 6 boxes",
                    ]
                )
        elif k == "part":
            title = f"Part  #{i}"
            unit = f.source_by_part.get(i)
            if unit:
                lines += [f"Raw tote   R{(unit - 1) // 12 + 1:03}  ·  Unit {unit}"]
            a = next((v for v in f.active + f.frozen if v.id == i), None)
            if a and a.result.get("icon"):
                self.picture.setPixmap(a.result["icon"])
                self.picture.show()
            record = f.db.execute(
                "SELECT top1,margin,expected,state FROM parts WHERE id=? AND session=?",
                (i, f.session),
            ).fetchone()
            if record:
                top, margin, lane, state = record
                lines += [
                    f"Top 1   {NAMES[top] if top is not None and top < 4 else 'Foreign object'}",
                    f"Margin   {margin}   ·   S{lane}",
                    state if not a else a.phase,
                ]
            if i in self.packed:
                box = f.boxes[self.packed[i]]
            elif any(i in p for p in f.partial):
                lines += ["Waiting for a full bin"]
        elif k == "box":
            box = f.boxes.get(i) or f.raw_boxes.get(i)
            title = box_id(i)
        elif k in ("stockslot", "rawslot"):
            title = (
                "Raw" if k == "rawslot" else "Finished goods"
            ) + f" slot {i + 1:02}"
            lines = [f"Level {i // 8 + 1}    Bay {i % 8 + 1}"]
            box = (f.raw if k == "rawslot" else f).rack[i]
            if not box:
                lines += ["Vacant"]
        elif k == "station":
            title = f"S{i + 1}   {NAMES[i]}"
            lines = [
                f"Output Q0.{i + 1}   {int(f.p.Q[f'Q0.{i + 1}'])}",
                f"Extend   {f.rams[i]:.0%}",
                f"Active bin   {'AB'[f.side[i]]}",
                f"Count   {len(f.partial[i])} / {f.p.C[i].pv}",
                f"Total   {f.completed[i]} parts",
            ]
        elif k == "feed":
            title = "Feeder"
            lines = [
                f"Clamp   {f.clamp:.0%}",
                f"Lift   {f.lift:.0%}",
                f"Tilt   {f.tilt:.0%}",
                f"Hopper   {len(f.hopper)} parts",
                f"Recovered   {len(f.empties)} boxes",
                "Fault" if f.feeder_fault else "PLC 6",
            ]
        elif k == "camera":
            title = "Vision"
            lines = [self.result.text(), *(w.text() for w in self.workers)]
            if self.job:
                self.picture.setPixmap(self.job.icon)
                self.picture.show()
        elif k == "qc":
            title = "Quarantine"
            lines = [
                f"Isolated   {len(f.reviewed)} boxes",
                f"Inspection items   {f.completed[4]}",
                "Foreign object or margin below 11500",
                "Excluded from dispatch",
            ]
        else:
            raw = k == "raw" or k == "crane" and not i
            r = f.raw if raw else f
            title = "Raw store" if raw else "Finished store"
            lines = [
                f"Opening   {f.open_raw if raw else f.open_product} boxes",
                f"Current   {sum(bool(b) for b in r.rack)} / {SLOTS} boxes",
                "Stacker crane   "
                + (
                    "Fault"
                    if r.jammed
                    else "Putaway"
                    if r.job and r.job.putaway
                    else "Retrieval"
                    if r.job
                    else "Idle"
                ),
                "X   %.1f    Y   %.1f    Z   %.1f" % tuple(r.xyz),
            ]
            if r.job:
                lines += [f"Target   {r.job.rack + 1:02} slot"]
            if not raw:
                lines.extend(
                    f"{NAMES[j]}   {sum(b.lane == j for b in f.stock())} boxes"
                    for j in range(4)
                )
        if box:
            lines += [
                f"{box_id(box.id)}    {box.qty} parts"
                + ("   Opening finished goods" if box.opening_qty else ""),
                box.place,
            ]
            events = f.db.execute(
                "SELECT ms,location FROM logistics WHERE session=? AND box=? ORDER BY rowid DESC LIMIT 5",
                (f.session, box.id),
            ).fetchall()
            lines.extend(
                f"{ms / 1000:.1f}s   {where}" for ms, where in reversed(events)
            )
        self.info.setText(("\n" if len(lines) > 8 else "\n\n").join(lines))
        self.obj.setText(title)
        self.info.setMinimumHeight(self.info.heightForWidth(194) + 18)
        self.follow.setText("Unfollow" if self.following else "Follow")

    def upstream_step(self):
        self.line.gate_request = False
        super().upstream_step()

    def animate(self):
        # Keep the 20 ms scans independent from the 25 fps scene refresh.
        from vivado_line import VivadoWindow

        VivadoWindow.animate(self)
        if self.scene.isVisible() and self.line.now - self.last_draw >= 40:
            self.scene.advance()
            self.last_draw = self.line.now

    def render_state(self):
        super().render_state()
        if not hasattr(self, "ready_ui"):
            return
        f = self.line
        for n in range(self.last_box + 1, len(f.boxes) + 1):
            for j in f.boxes[n].parts:
                self.packed[j] = n
        self.last_box = len(f.boxes)
        for w, n in zip(
            self.stats,
            (
                f.raw.count,
                len(f.hopper),
                sum(f.completed),
                len(f.stock()),
                sum(len(t.cargo) for t in f.shipped),
                f.completed[4],
            ),
        ):
            w.setText(str(n))
        for i, w in enumerate(self.workers):
            task = self.bank.inflight.get(i)
            s = (
                (
                    "Starting"
                    if self.bank.starting
                    else "Idle"
                    if self.bank.pool
                    else "Ready"
                )
                if not task
                else f"Processing #{task[0].number}"
                if task[0]
                else "Cancelling"
            )
            w.setText(f"XSim {i + 1:02}   {s}")
        a = f.last
        self.result.setText(
            f"Last part #{a.id}   ·   Top 1  {(NAMES[a.result['raw_top1']] if a.result.get('raw_top1', 4) < 4 else 'Foreign object')}   ·   Margin {a.result.get('margin', '—')}   ·   Threshold 11500   ·   S{a.result['plc_code'] + 1}   ·   {a.result.get('scores')}"
            if a
            else "Awaiting capture    ·    V4 INT8    ·    Reject threshold 11500"
        )
        from PySide6.QtGui import QTextDocumentFragment

        def plain(w):
            return QTextDocumentFragment.fromHtml(w.text()).toPlainText()

        status = plain(self.state)
        faults = [
            name
            for name, active in (
                ("E-Stop", self.estop.isChecked()),
                ("Raw crane fault", f.raw.jammed),
                ("Tipper fault", f.feeder_fault),
                ("Product crane fault", f.jammed),
            )
            if active
        ]
        faults.extend(f"PLC {i + 1} offline" for i, up in enumerate(f.links) if not up)
        faults.extend(f"AGV {c.id + 1} disabled" for c in f.cars if c.failed)
        if self.estop.isChecked():
            status = "E-Stop active"
        elif faults and not f.alarm:
            status = f"Faults: {len(faults)}"
        self.state.setText("   " + status)
        self.state.setStyleSheet(
            "color:" + ("#FC828A" if self.dark else "#B42325")
            if f.alarm or faults or self.error or f.storage_error
            else "color:" + ("#55DDB1" if self.dark else "#006D53")
        )
        msg = plain(self.msg)
        if not (self.error or f.alarm or f.storage_error or f.p.M["M17.0"]):
            msg = (
                "Raw crane fault"
                if f.raw.jammed
                else "Tipper fault"
                if f.feeder_fault
                else "Raw stock below 10 boxes, Awaiting supply"
                if f.near_raw
                else "High finished stock"
                if f.near_stock
                else "Starting Vivado"
                if self.bank.starting
                else self.reason()
            )
            msg += f"    ·    {f.measured} mm/s    ·    Vision queue {len(self.queue)}/6    ·    Empty tote return {len(f.empties)}    ·    6 × ST20"
            if self.tour.isChecked() and self.chosen:
                msg = "Auto tour    ·    " + msg
        if faults:
            if self.error or f.alarm or f.storage_error:
                faults.append(msg)
            msg = "   ·   ".join(faults)
        self.note.setStyleSheet(
            ("color:#FC828A" if self.dark else "color:#B42325")
            if (faults or f.alarm or self.error or f.storage_error)
            else ""
        )
        self.note.setText(msg)
        self.note.setToolTip(msg)
        self.studio.refresh(bool(faults or f.alarm or self.error or f.storage_error))
        if self.aside.isVisible():
            self.describe()
        if self.tabs.currentIndex() == 2:
            self.chart.update()
            self.report.setText(
                f"Shift {sum(f.completed)} parts     /     Opening finished goods {f.open_product} boxes     /     Sealed {len(f.boxes) - f.open_product}     /     Dispatched {len(f.shipped)} trucks     /     Replenishment {f.deliveries} trucks     /     Alarms {f.faults}     /     Interrupted {f.aborted} parts"
            )
            fill(
                self.kpis,
                [
                    [
                        f"S{i + 1}",
                        NAMES[i],
                        n,
                        f"{n / max(1, sum(f.completed)):.1%}",
                        f"{len(f.partial[i])}/{f.p.C[i].pv}",
                        sum(
                            b.lane == i and not b.opening_qty for b in f.boxes.values()
                        ),
                        sum(b.lane == i for b in f.stock()),
                        sum(b.lane == i and bool(b.order) for b in f.stock()),
                        sum(b.lane == i for t in f.shipped for b in t.cargo),
                    ]
                    for i, n in enumerate(f.completed)
                ],
            )
        if self.tabs.currentIndex() == 4:
            k = self.scope.currentIndex()
            p = f.plcs[k]
            self.io.setVisible(not k)
            self.bus.setVisible(not k)
            self.latest.setVisible(not k)
            self.scope_table.setVisible(bool(k))
            self.scope_info.setText(
                f"{f.periods[k]} ms    ·    {p.scan_count} scans    ·    "
                + ("Connected" if f.links[k] else "Disconnected")
            )
            if k:
                signals = {**p.M, **p.I, **p.Q, **p.sensors}
                fill(
                    self.scope_table,
                    [
                        [addr, name, desc, int(signals[addr])]
                        for name, addr, desc in (r.split("\t") for r in self.symbols[k])
                    ],
                )
        if self.sources.isVisible():
            fill(
                self.sources,
                list(
                    f.db.execute(
                        "SELECT printf('%.2f',ms/1000.),printf('R%03d',raw-10000000),unit,request,part,event FROM sources WHERE session=? ORDER BY rowid DESC LIMIT 200",
                        (f.session,),
                    )
                ),
            )
