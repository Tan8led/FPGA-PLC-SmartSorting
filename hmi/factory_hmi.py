"""Live factory mimic. No animation advances without the corresponding plant state."""

import sys
import sqlite3
from PySide6.QtWidgets import QWidget, QSpinBox, QLabel, QHeaderView
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QValidator, QColor, QFont, QPainter, QPen
from factory import box_id, FactoryLine, PICK, QC, INLET, OUTLET, DOCK, HOME
from line_hmi import (
    QApplication,
    btn,
    check,
    grid,
    fill,
    row,
    label,
    NAMES,
    COLORS,
    TEAL,
    WHITE,
    BLUE,
    AMBER,
    RED,
    MUTE,
)
from vivado_line import VivadoWindow

INK = "#091421"
PANEL = "#102437"
EDGE = "#24435a"
SLATE = "#51718c"


class BoxFilter(QSpinBox):
    """Use the same public identifiers as the transfer log."""

    def textFromValue(self, n):
        return box_id(n) if n else "All boxes"

    def valueFromText(self, text):
        text = text.strip().upper()
        if text == "ALL BOXES":
            return 0
        number = text[1:] if text.startswith(("R", "B")) else text
        return (10000000 if text.startswith("R") else 0) + int(number or "0")

    def validate(self, text, pos):
        if text in ("All boxes", "0"):
            return QValidator.Acceptable, text, pos
        label = text.strip().upper()
        digits = label[1:] if label.startswith(("R", "B")) else label
        if not digits or (
            digits.isascii() and digits.isdigit() and not digits.strip("0")
        ):
            return QValidator.Intermediate, text, pos
        if (
            not digits.isascii()
            or not digits.isdigit()
            or len(digits) > 8
            or self.valueFromText(label) > self.maximum()
        ):
            return QValidator.Invalid, text, pos
        return QValidator.Acceptable, text, pos


class FactoryMap(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setMinimumHeight(395)

    def paintEvent(self, event):
        h = self.host
        f = h.line
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        s = min(self.width() / 1440, self.height() / 552)
        g.translate((self.width() - 1440 * s) / 2, (self.height() - 552 * s) / 2)
        g.scale(s, s)

        def rect(x, y, w, d, col, r=5, edge=None):
            g.setPen(QPen(QColor(edge), 1) if edge else Qt.NoPen)
            g.setBrush(QColor(col))
            g.drawRoundedRect(QRectF(x, y, w, d), r, r)

        def line(x, y, X, Y, c=SLATE, w=1, dash=False):
            pen = QPen(QColor(c), w)
            if dash:
                pen.setStyle(Qt.DashLine)
            g.setPen(pen)
            g.drawLine(QPointF(x, y), QPointF(X, Y))

        def txt(x, y, v, col=WHITE, size=14, bold=False, width=0):
            font = QFont("Segoe UI")
            font.setPixelSize(size)
            font.setBold(bold)
            g.setFont(font)
            g.setPen(QColor(col))
            if width:
                g.drawText(QRectF(x, y - size, width, size + 5), Qt.AlignCenter, str(v))
            else:
                g.drawText(QPointF(x, y), str(v))

        def crate(x, y, b, w=26, d=20):
            col = COLORS[b.lane]
            rect(x, y, w, d, col, 2)
            rect(x + 2, y + 2, w - 4, 3, "#e9f9ff", 1)
            if w >= 25:
                txt(x, y + d - 3, str(b.id), INK, 10, True, w)

        def xy(pt):
            return (54 + 82 * pt[0], 124 + 48 * pt[1])

        rect(0, 0, 1092, 351, PANEL, 10)
        txt(18, 25, "01   Sort buffers", TEAL, 16, True)
        txt(
            164,
            25,
            "A / B Dual bins    ·    White numbers show part counts    /    Colored boxes show pending IDs",
            MUTE,
            13,
        )
        txt(
            816,
            25,
            f"Sealed   {len(f.boxes)}      Quarantine   {len(f.reviewed)}",
            WHITE,
            14,
            True,
        )
        for i, port in enumerate(PICK):
            x, y = xy(port)
            x -= 73
            rect(x, 38, 146, 72, "#162f45", 6, EDGE)
            txt(x + 10, 58, f"S{i + 1}    {NAMES[i]}", COLORS[i], 14, True)
            for j in range(2):
                u = x + 7 + j * 68
                b = f.buffers[i][j]
                active = j == f.side[i]
                rect(u, 67, 63, 31, INK, 4, TEAL if active else EDGE)
                txt(u + 5, 87, "AB"[j], TEAL if active else MUTE, 12, True)
                if b:
                    crate(u + 22, 72, b, 35, 21)
                else:
                    txt(
                        u + 18,
                        88,
                        f"{f.p.C[i].cv}/{f.p.C[i].pv}" if active else "Empty",
                        WHITE if active else MUTE,
                        12,
                        False,
                        43,
                    )
            line(x + 73, 110, x + 73, 120, SLATE, 2)
        rect(884, 38, 177, 72, "#302638", 7, "#643747")
        txt(884, 65, "S5   Inspection", RED, 15, True, 177)
        txt(
            884,
            91,
            f"Received {len(f.reviewed)} boxes   ·   Dispatch blocked",
            WHITE,
            13,
            False,
            177,
        )
        for a in range(3):
            Y = xy((0, a + 1))[1]
            line(54, Y, 1038, Y, "#233f53", 20)
            line(54, Y, 1038, Y, SLATE, 1, True)
        for i in range(13):
            X = xy((i, 1))[0]
            lo = 124 if (i, 0) in PICK + [QC] + HOME else 172
            hi = 316 if (i, 4) in [INLET, OUTLET] + DOCK else 268
            line(X, lo, X, hi, "#233f53", 18)
            line(X, lo, X, hi, SLATE, 1, True)
            for k in range(1, 4):
                rect(X - 3, xy((i, k))[1] - 3, 6, 6, "#7a9bb2", 2)
        for pt in PICK + [QC, INLET, OUTLET] + HOME + DOCK:
            x, y = xy(pt)
            rect(x - 14, y - 6, 28, 12, "#19364b", 3, SLATE)
        for pt, name in zip(
            [INLET, OUTLET, *DOCK],
            [
                "Inbound queue",
                "Outbound queue",
                "Loading A",
                "Loading B",
            ],
        ):
            x, y = xy(pt)
            txt(x - 55, 342, name, WHITE, 13, True, 110)
        for c in f.cars:
            col = (
                RED
                if c.failed
                else AMBER
                if c.waiting
                else [TEAL, BLUE, "#daaafa"][c.id]
            )
            x, y = xy(c.xy)
            u, v = x, y
            for point in c.path:
                a, b = xy(point)
                line(u, v, a, b, col, 3, True)
                u, v = a, b
            for dx in (-16, 6):
                for dy in (-14, 9):
                    rect(x + dx, y + dy, 10, 5, "#030b12", 1)
            rect(x - 20, y - 11, 40, 22, col, 5)
            rect(x - 16, y - 8, 32, 16, INK, 3)
            txt(x - 16, y + 5, "A" + str(c.id + 1), col, 13, True, 32)
            rect(x - 14, y + 13, 28 * c.battery / 100, 3, col, 1)
            if c.task and c.task.loaded:
                crate(x + 10, y - 21, c.task.box, 28, 20)
        rect(0, 361, 624, 191, PANEL, 10)
        txt(16, 385, "03   Double-sided AS/RS", TEAL, 16, True)
        txt(
            204,
            385,
            f"Stock  {len(f.stock())} / {f.capacity_slots}     ·     Inbound buffer {sum(map(bool, f.infeed))}/2     ·     Outbound buffer {sum(map(bool, f.outfeed))}/2",
            MUTE,
            13,
        )
        j = f.job
        for side in range(2):
            x = 17 + side * 300
            for a in range(40):
                idx = side * 40 + a
                u = x + (a % 8) * 36
                v = 397 + (4 - a // 8) * 21
                b = f.rack[idx]
                rect(
                    u,
                    v,
                    32,
                    18,
                    "#1b364b" if idx < f.capacity_slots else INK,
                    2,
                    AMBER if j and idx == j.rack else EDGE,
                )
                if b:
                    crate(u, v, b, 32, 18)
                elif idx < f.capacity_slots:
                    txt(u, v + 14, str(idx + 1).zfill(2), SLATE, 10, False, 32)
            line(x, 512, x + 284, 512, SLATE, 3)
        cx, cy, z = f.xyz
        side = j.rack // 40 if j and (not j.putaway or j.picked) else 0
        if z:
            side = int(z < 0)
        X = 33 + 300 * side + 36 * (cx - 1)
        Y = 509 - 15 * min(cy, 1) - max(0, cy - 1) * 21
        rect(X - 4, 395, 8, 119, "#689aae", 2)
        rect(X - 15, Y - 8, 30, 15, TEAL, 3)
        line(X, Y, X + z * 22, Y, AMBER, 5)
        if j and j.picked and not j.placed:
            crate(X - 13 + z * 16, Y - 19, j.box, 26, 18)
        txt(
            16,
            539,
            f"Stacker crane   X {cx:.1f}    Y {cy:.1f}    Z {z:+.1f}",
            WHITE,
            13,
            True,
        )
        msg = (
            "Drive inhibited"
            if f.jammed
            else (
                f"{'Putaway' if j.putaway else 'Retrieval'}    B{j.box.id:03}    /    Slot {j.rack + 1:02}"
                if j
                else "Awaiting task"
            )
        )
        txt(325, 539, msg, RED if f.jammed else TEAL, 13, True)
        rect(634, 361, 458, 191, PANEL, 10)
        txt(651, 385, "04   Shipping", TEAL, 16, True)
        txt(
            904,
            385,
            f"Departed   {len(f.shipped)}    /    Queued   {len(f.orders)}",
            MUTE,
            13,
        )
        for i, t in enumerate(f.trucks):
            y = 398 + 73 * i
            rect(650, y, 424, 68, "#152f44", 6)
            txt(663, y + 23, "AB"[i] + " Port", WHITE, 14, True)
            if not t:
                txt(720, y + 23, "Pending", MUTE, 13)
                line(720, y + 46, 1058, y + 46, SLATE, 1, True)
                continue
            stage = (
                "Leaving"
                if t.departing
                else "Arriving"
                if t.at < 0
                else "Loading"
                if t.belt
                else "Awaiting cargo"
            )
            txt(
                718,
                y + 23,
                f"T{t.id:03}   ·   {stage}   {len(t.cargo)}/{sum(t.need)}",
                AMBER,
                13,
                True,
            )
            rect(665, y + 34, 151, 20, INK, 3)
            for k in range(12):
                line(670 + 12 * k, y + 36, 670 + 12 * k, y + 51, EDGE, 3)
            if t.belt:
                crate(667 + t.progress / 780 * 126, y + 33, t.belt)
            g.save()
            g.setClipRect(QRectF(818, y, 252, 68))
            u = 825 + abs(t.at) * 0.21
            rect(u, y + 28, 175, 28, "#294f66", 4, SLATE)
            rect(u + 178, y + 31, 36, 25, BLUE, 5)
            rect(u + 193, y + 34, 16, 9, INK, 2)
            for dx in (9, 140, 187):
                rect(u + dx, y + 51, 14, 12, "#030c19", 5, SLATE)
            for k, b in enumerate(t.cargo):
                crate(u + 4 + k * 14, y + 32, b, 12, 17)
            g.restore()
            txt(
                895,
                y + 21,
                "  ".join(f"{NAMES[k]}×{n}" for k, n in enumerate(t.need) if n),
                WHITE,
                11,
            )
        rect(1104, 0, 336, 552, PANEL, 10)
        txt(1123, 28, "02   Fleet and routing", TEAL, 16, True)
        txt(1322, 28, f"ACK   {f.commits}", MUTE, 13)
        for i in range(3):
            y = 42 + i * 69
            rect(1120, y, 303, 62, "#162f45", 6)
            if i >= f.count:
                txt(1134, y + 34, "Inactive", MUTE)
                continue
            c = f.cars[i]
            txt(1134, y + 23, f"AGV 0{i + 1}", [TEAL, BLUE, "#daaafa"][i], 14, True)
            txt(1212, y + 23, c.state, RED if c.failed else WHITE, 14, True)
            txt(
                1363, y + 23, f"{c.battery:.0f}%", TEAL if c.battery > 25 else AMBER, 13
            )
            item = f"{c.task.kind} B{c.task.box.id:03}" if c.task else "Empty"
            txt(
                1134,
                y + 46,
                f"{item}    /    {c.metres} m    /    {c.trips} trips",
                MUTE,
                13,
            )
            rect(1358, y + 37, 45, 6, INK, 2)
            rect(1358, y + 37, 45 * c.battery / 100, 6, TEAL, 2)
        txt(1123, 276, "Throughput and load", TEAL, 15, True)
        txt(
            1250,
            276,
            f"{'Adaptive' if f.auto_flow else 'Manual'}    {f.speed} mm/s",
            WHITE,
            13,
            True,
        )
        for i in range(4):
            line(1123, 298 + 24 * i, 1420, 298 + 24 * i, EDGE)
        for k, maximum, color in [
            (0, 150, TEAL),
            (1, 5, AMBER),
            (2, f.capacity_slots, BLUE),
        ]:
            series = list(f.series)
            for i in range(1, len(series)):
                line(
                    1420 - (len(series) - i) * 2.45,
                    370 - series[i - 1][k] * 72 / maximum,
                    1420 - (len(series) - i - 1) * 2.45,
                    370 - series[i][k] * 72 / maximum,
                    color,
                    1.8,
                )
        for i, (name, col) in enumerate(
            [("Speed", TEAL), ("Awaiting pickup", AMBER), ("Capacity", BLUE)]
        ):
            txt(1124 + i * 94, 394, "● " + name, col, 12)
        txt(1123, 427, "Constraint", WHITE, 14, True)
        txt(1214, 427, h.reason(), AMBER, 14, True)
        for i, (name, value) in enumerate(h.loads()):
            y = 449 + 21 * i
            txt(1124, y, name, MUTE, 12)
            rect(1204, y - 8, 155, 6, INK, 2)
            rect(1204, y - 8, 155 * value, 6, TEAL if value < 0.85 else AMBER, 2)
            txt(1370, y, f"{100 * value:.0f}%", WHITE, 12)
        g.end()


class FactoryWindow(VivadoWindow):
    line_class = FactoryLine

    def __init__(self, demo=False):
        super().__init__(demo)
        f = self.line
        self.setWindowTitle(
            "BSAS402   /   Warehouse Control    ·    4 × ST20    ·    Vivado XSim V4 × 6"
        )
        self.findChild(QLabel, "title").setText("Warehouse Control")
        self.swap.setText("Auto bin change")
        self.swap.setToolTip(
            "Switch to a spare bin when full, AGV Collect sealed boxes. Manual reset required after draining. "
        )
        self.flowbox = check("Adaptive speed", True)
        self.flowbox.toggled.connect(lambda v: setattr(f, "auto_flow", v))
        self.auto_ship = check("Auto dispatch", True)
        self.auto_ship.toggled.connect(lambda v: setattr(f, "auto_orders", v))
        self.setStyleSheet(
            self.styleSheet()
            + " QTabBar::tab{padding:8px 16px} QLabel#card{padding:6px 12px}"
        )
        factory = self.tab("Plant overview")
        self.banner = label()
        self.auto_ship.setToolTip(
            "Dispatch unreserved boxes automatically. Disable for manual orders and assigned loads only. "
        )
        row(
            factory,
            self.flowbox,
            self.auto_ship,
            self.banner,
            None,
            btn(
                "Dispatch and faults", lambda: self.tabs.setCurrentWidget(self.dispatch)
            ),
            btn("Find box", lambda: self.tabs.setCurrentWidget(self.ledger)),
        )
        self.scene = FactoryMap(self)
        factory.addWidget(self.scene, 1)
        panel = self.tab("Logistics")
        self.dispatch = panel.parentWidget()

        def spin(lo, hi, value):
            a = QSpinBox()
            a.setRange(lo, hi)
            a.setValue(value)
            return a

        self.vehicles = spin(1, f.fleet_size, f.count)
        self.slots_count = spin(1, 80, 80)
        self.motion_speed = spin(1, 8, 4)
        self.motion_speed.valueChanged.connect(lambda v: setattr(f, "car_speed", v))
        self.lift_speed = spin(1, 10, 4)
        self.lift_speed.valueChanged.connect(lambda v: setattr(f, "crane_speed", v))
        self.cadence = spin(20, 200, 100)
        self.cadence.valueChanged.connect(lambda v: setattr(f, "arrival", v))
        row(
            panel,
            "AGV count",
            self.vehicles,
            "Slots",
            self.slots_count,
            btn("Apply offline", self.apply_config),
            None,
            "AGV speed m/s",
            self.motion_speed,
            "Crane steps/s",
            self.lift_speed,
            "Infeed %",
            self.cadence,
        )
        self.needs = [spin(0, 12, int(i == 1)) for i in range(4)]
        line = []
        for i, n in enumerate(self.needs):
            line.extend([NAMES[i], n])
        row(
            panel,
            "Order · boxes",
            *line,
            btn("Queue order", self.request_order, "go"),
            btn("Cancel first", self.withdraw),
            btn("Split A", lambda: self.split(0)),
            btn("Split B", lambda: self.split(1)),
            None,
        )
        self.orders_view = label()
        self.orders_view.setToolTip(
            "Allocate a dock only when stock is available. Ship allocated stock first, Queue the balance as a new order. "
        )
        panel.addWidget(self.orders_view)
        self.link_btn = []
        for i in range(len(f.plcs)):
            d = check(f"PLC {i + 1} Link loss")
            d.toggled.connect(lambda v, k=i: f.change_link(k, not v))
            self.link_btn.append(d)
        self.freeze = check("Crane fault")
        self.freeze.toggled.connect(self.crane_stop)
        row(
            panel,
            *self.link_btn,
            self.freeze,
            btn("Drop next request", self.drop),
            None,
            btn("Restore handling equipment", self.repair),
        )
        self.car_fault = []
        for i in range(f.fleet_size):
            a = check(f"Disable AGV {i + 1}")
            a.toggled.connect(lambda v, k=i: f.fault_car(k, v))
            self.car_fault.append(a)
        self.traffic = label()
        row(panel, *self.car_fault, None, self.traffic)
        self.cells = grid("Cell|Cycle|Scans|Link|Task|Outputs")
        self.cells.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeToContents
        )
        panel.addWidget(self.cells, 1)
        self.cars = grid(
            "AGV|Status|Task|Box|Battery|Steps|Wait (s)|Trips|Charges|Distance (m)"
        )
        panel.addWidget(self.cars, 1)
        ledger = self.tab("Box history")
        self.ledger = ledger.parentWidget()
        self.lookup = BoxFilter()
        self.lookup.setRange(0, 99999999)
        self.lookup.setSpecialValueText("All boxes")
        self.lookup.setMinimumWidth(130)
        self.lookup.setToolTip("Enter B001 for a finished box or R001 for a raw tote.")
        self.overview = label()
        row(
            ledger,
            "Filter by box ID",
            self.lookup,
            btn("All", lambda: self.lookup.setValue(0)),
            self.overview,
            None,
            btn("Export CSV", self.export),
        )
        self.moves = grid("Time (s)|Box ID|Class|Qty|Location|Truck|Part IDs")
        self.moves.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeToContents
        )
        self.moves.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        ledger.addWidget(self.moves)
        self.tabs.tabBar().moveTab(4, 0)
        self.tabs.setCurrentIndex(0)
        self.resize(1640, 960)
        self.render_state()

    def repair(self):
        for w in [*self.car_fault, *self.link_btn, self.freeze]:
            w.setChecked(False)
        self.line.lost = False

    def drop(self):
        self.line.lost = True
        self.statusBar().showMessage(
            "Dropping next transfer request, 600 ms until retry", 4000
        )

    def crane_stop(self, v):
        self.line.jammed = v
        self.line.tick(0)

    def apply_config(self):
        ok = self.line.resize(self.vehicles.value(), self.slots_count.value())
        self.statusBar().showMessage(
            "Settings applied" if ok else "Configure before starting the shift", 4000
        )
        self.vehicles.setValue(self.line.count)
        self.slots_count.setValue(self.line.capacity_slots)

    def request_order(self):
        try:
            i = self.line.order([s.value() for s in self.needs])
            self.statusBar().showMessage(
                f"T{i:03} Queued, Allocate by availability", 4000
            )
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 4000)

    def begin(self):
        if self.line.can_drain:
            self.line.resume_logistics()
            self.render_state()
            return
        super().begin()

    def split(self, index):
        ids = self.line.split_order(index)
        self.statusBar().showMessage(
            f"T{ids[0]:03} Ship allocated boxes, Balance assigned to T{ids[1]:03}"
            if ids
            else "Only partially filled orders can be split",
            5000,
        )
        self.render_state()

    def withdraw(self):
        f = self.line
        if f.orders:
            self.statusBar().showMessage(f"Cancelled T{f.orders.popleft().id:03}", 3000)
        else:
            self.statusBar().showMessage("No pending orders", 3000)

    def upstream_step(self):
        self.line.demand = len(self.queue)
        super().upstream_step()

    def animate(self):
        super().animate()
        if self.scene.isVisible():
            self.scene.update()

    def reason(self):
        f = self.line
        if not f.link_ok:
            return "Link down"
        if f.jammed:
            return "Crane fault"
        if f.alarm:
            return f.alarm[1][:12]
        if not f.permitted:
            return "Paused" if f.paused else "Ready"
        if all(c.failed for c in f.cars):
            return "Fleet disabled"
        if len(f.stock()) >= f.capacity_slots:
            return "Store full"
        if f.full_wait:
            return "Both bins full · Awaiting pickup"
        if any(c.waiting > 800 for c in f.cars):
            return "Blocked"
        if all(f.infeed) and f.pending():
            return "Inbound queue"
        if all(c.task or c.failed or c.charging for c in f.cars) and f.pending():
            return "No AGV available"
        if not f.active and self.queue:
            return "Awaiting vision"
        return "Normal"

    def loads(self):
        f = self.line
        total = max(1, f.clock)
        return [
            ("Sorting", f.sort_ms / total),
            ("Fleet", min(1, sum(c.work for c in f.cars) / (total * f.count))),
            ("Product crane", f.crane_ms / total),
            ("Loading", f.load_ms / total),
            ("Infeed blocked", f.hold_ms / total),
        ]

    def render_state(self):
        super().render_state()
        if not hasattr(self, "moves"):
            return
        f = self.line
        self.start.setText("Start logistics" if f.can_drain else "Start")
        if f.can_drain:
            self.start.setEnabled(True)
        if f.full_only and f.permitted:
            self.stop.setEnabled(True)
        if f.alarm and not f.p.I["I1.2"]:
            self.manual.setEnabled(False)
        if f.alarm and f.full_wait and not f.full_only:
            self.reset.setText("Acknowledge / Hold full bins")
        self.speed.setEnabled(not f.auto_flow)
        self.speed.setToolTip("Disable adaptive mode to adjust, Speed ramps gradually")
        self.swap.setEnabled(not (f.p.M["M0.5"] or f.alarm))
        if not f.link_ok or f.jammed or f.full_wait or all(c.failed for c in f.cars):
            if not f.alarm and not f.storage_error and not self.error:
                self.msg.setText(
                    f'<font color="{AMBER}">{self.reason()} · Infeed restricted, Check handling equipment and storage</font>'
                )
        self.banner.setText(
            f"4 × ST20  / XSim ×6 Staged {len(self.queue)}  / Shipped {sum(len(t.cargo) for t in f.shipped)} boxes  / Pending {len(f.pending())} boxes  / Retries {f.retries}"
        )
        for i, box in enumerate(self.car_fault):
            box.setEnabled(i < f.count)
        if self.dispatch.isVisibleTo(self.tabs):

            def order(t):
                if not t:
                    return "Vacant"
                return (
                    f"T{t.id:03}  "
                    + " ".join(f"{NAMES[i]}×{n}" for i, n in enumerate(t.need) if n)
                    + f"  Loaded {len(t.cargo)}  Reserved {len(t.reserved)}"
                )

            self.orders_view.setText(
                "A "
                + order(f.trucks[0])
                + "   B "
                + order(f.trucks[1])
                + f"   Queued {len(f.orders)}"
                + (f" Next {order(f.orders[0])}" if f.orders else "")
            )
            self.traffic.setText(
                f"Request {f.token} Transfers {f.commits} Retries {f.retries} Link delay {f.bus_delay} ms"
            )
            tasks = [
                f"Speed {f.p.mem['VW114']} mm/s",
                f"Busy {sum(bool(c.task) for c in f.cars)} AGVs",
                (f"B{f.job.box.id:03} " + ("Putaway" if f.job.putaway else "Retrieval"))
                if f.job
                else "Idle",
                f"Pending {len(f.orders)}",
            ]
            if hasattr(f, "raw"):
                tasks.extend(
                    [
                        f"Raw {f.raw.count} boxes · {'Replenishing' if f.topup else 'Normal'}",
                        f"Hopper {len(f.hopper)} parts",
                    ]
                )
            fill(
                self.cells,
                [
                    [
                        s,
                        f"{f.periods[i]} ms",
                        p.scan_count,
                        "Online" if f.links[i] else "Offline",
                        tasks[i],
                        " ".join(f"Q0.{k}" for k in range(8) if p.Q[f"Q0.{k}"]) or "—",
                    ]
                    for i, (p, s) in enumerate(
                        zip(
                            f.plcs,
                            [
                                "PLC 1 Sorting",
                                "PLC 2 Fleet",
                                "PLC 3 AS/RS",
                                "PLC 4 Shipping",
                                "PLC 5 Raw",
                                "PLC 6 Feeding",
                            ],
                        )
                    )
                ],
            )
            fill(
                self.cars,
                [
                    [
                        f"AGV {c.id + 1}",
                        c.state,
                        c.task.kind if c.task else "—",
                        box_id(c.task.box.id) if c.task else "—",
                        f"{c.battery:.0f}%",
                        len(c.path),
                        f"{c.wait_ms / 1000:.1f}",
                        c.trips,
                        c.charges,
                        c.metres,
                    ]
                    for c in f.cars
                ],
            )
        if self.ledger.isVisibleTo(self.tabs):
            self.overview.setText(
                f"Sealed {len(f.boxes) - getattr(f, 'open_product', 0)} Departed {len(f.shipped)} Last 200 transfers"
            )
            sql = "SELECT ms,box,lane,qty,location,order_id,parts FROM logistics WHERE session=? AND (?=0 OR box=?) ORDER BY rowid DESC LIMIT 200"
            k = self.lookup.value()
            try:
                rows = list(f.db.execute(sql, (f.session, k, k)))
            except sqlite3.Error as exc:
                self.overview.setText(f"History unavailable · {exc}")
                rows = []
            fill(
                self.moves,
                [
                    [
                        f"{a / 1000:.2f}",
                        box_id(b),
                        NAMES[c - 1] if c else "Raw",
                        d,
                        e,
                        f"T{t:03}" if t else "—",
                        ids,
                    ]
                    for a, b, c, d, e, t, ids in rows
                ],
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = FactoryWindow()
    w.showMaximized()
    sys.exit(app.exec())
