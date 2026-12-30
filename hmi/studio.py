"""Plant monitor and shift trace for the six-worker PySide6 console."""

import ast
from pathlib import Path
from functools import lru_cache
from collections import namedtuple
from PySide6.QtCore import Qt, QRectF, QSize, QPointF, QSignalBlocker, QTimer
from PySide6.QtGui import (
    QColor,
    QPainter,
    QPen,
    QFont,
    QPixmap,
    QIcon,
    QShortcut,
    QKeySequence,
    QImageReader,
)
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QSizePolicy,
    QAbstractItemView,
)
from line_hmi import btn, NAMES, DATASET_DIR
from factory import box_id
from campus import TONES

INK = "#192f45"
SUB = "#486178"
BLUE = "#125fb5"
GREEN = "#117766"
AMBER = "#a4560d"
LINE = "#d6e2ed"
WHITE = "#ffffff"
CLASSES = NAMES[:4] + ["Foreign object"]
LEFT = Qt.AlignLeft | Qt.AlignVCenter
RIGHT = Qt.AlignRight | Qt.AlignVCenter
MID = Qt.AlignCenter
PART = namedtuple(
    "PART", "id ms sample source top margin expected station pos state finish scores"
)
TITLES = ["Vision", "Sorting", "Storage", "Receiving & shipping"]
CSS = """
QMainWindow,QWidget#body {background:#f0f5f9}
QWidget#sheet,QListWidget {background:#ffffff;border:1px solid #d4e1ed;border-radius:12px}
QListWidget{outline:0;padding:5px;show-decoration-selected:1;font-size:13px}
QListWidget::item{border-radius:7px;padding:4px 6px;border-bottom:1px solid #ebf0f6}
QListWidget::item:selected{background:#deeeff;color:#064f9d}
QListWidget::item:hover:!selected{background:#f1f6fb}
QListWidget:focus{border:1px solid #276ab5}
QPushButton#page {font-weight:600;color:#3e5870;background:transparent;border:1px solid transparent;padding:6px 13px;}
QPushButton#page:checked{background:#dcecff;color:#085caa;border-color:#c6defa;}
QPushButton#page:focus{border-color:#327bce;}
QPushButton#go{background:#1165bd;border-color:#1165bd;padding:5px 14px}
QPushButton#estop{background:#b92235;padding:5px 13px}
QPushButton#estop:checked{background:#89182b;color:white;border:2px solid #f38087}
QPushButton#menuButton{padding-right:18px}
QLabel#meta{font-size:13px;color:#455f75}
QLabel#title{font-size:19px;font-weight:700;color:#142e49}
QLabel#flag{font-weight:600;color:#145994;background:#e0efff;border-radius:6px;padding:5px}
QMenu{background:white;border:1px solid #b8cfe2;padding:6px}
QPushButton::menu-indicator{ subcontrol-origin:padding;subcontrol-position:center right;right:5px;} QComboBox::drop-down{border:none;width:24px} QComboBox{background:#f7fafe;selection-color:#08569c;selection-background-color:#deecfa} QComboBox QAbstractItemView{background:white;color:#17324a} QMenu::item{padding:8px 28px 8px 12px}
QMenu::item:selected{color:#075eac;background:#e6f1fd}
QScrollBar:vertical{background:#eef3f7;width:9px;border:none}
QScrollBar::handle:vertical{min-height:30px;background:#a0baca;border-radius:4px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
"""


CSS += (
    'QComboBox::down-arrow {image:url("'
    + Path(__file__).with_name("studio_chevron.svg").as_posix()
    + '");width:11px;height:8px;}'
)


def name(i):
    return CLASSES[i] if i is not None and 0 <= i < 5 else "Pending"


def category(p):
    return 1 if p.top == 4 else 2 if p.expected == 5 else 0


def caption(c):
    return ("Product", "Foreign object", "Low margin")[c]


def seconds(ms):
    return f"{ms / 1000:.2f} s"


@lru_cache(maxsize=80)
def picture(sample, large=False):
    reader = QImageReader(str(DATASET_DIR / sample))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(
            size.scaled(
                QSize(1024, 760) if large else QSize(80, 80), Qt.KeepAspectRatio
            )
        )
    return QPixmap.fromImage(reader.read())


def sheet():
    w = QWidget()
    w.setObjectName("sheet")
    w.setAttribute(Qt.WA_StyledBackground)
    w.setMinimumWidth(0)
    return w


def flow(w, vertical=True, pad=8, gap=8):
    layout_row = (QVBoxLayout if vertical else QHBoxLayout)(w)
    layout_row.setContentsMargins(pad, pad, pad, pad)
    layout_row.setSpacing(gap)
    return layout_row


def combo(options):
    w = QComboBox()
    w.addItems(options)
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(4)
    return w


def listing():
    w = QListWidget()
    w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    w.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    w.setUniformItemSizes(True)
    w.setMinimumSize(80, 65)
    return w


def font(size, bold=False):
    f = QFont("Segoe UI")
    f.setPixelSize(int(size))
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


class Painted(QWidget):
    def paintEvent(self, e):
        self.g = QPainter(self)
        try:
            self.g.setRenderHint(QPainter.Antialiasing)
            self.g.setRenderHint(QPainter.SmoothPixmapTransform)
            self.W, self.H = self.width(), self.height()
            self.draw()
        finally:
            self.g.end()

    def tile(self, x, y, w, h, c=WHITE, r=10, border=None):
        g = self.g
        g.setBrush(QColor(c))
        g.setPen(QPen(QColor(border), 1) if border else Qt.NoPen)
        g.drawRoundedRect(QRectF(x, y, w, h), r, r)

    def text(self, x, y, w, h, s, size=13, c=INK, bold=False, align=LEFT):
        g = self.g
        g.setFont(font(size, bold))
        g.setPen(QColor(c))
        g.drawText(
            QRectF(x, y, w, h),
            align,
            g.fontMetrics().elidedText(str(s), Qt.ElideRight, max(1, int(w))),
        )

    def segment(self, x, y, u, v, c=LINE, width=1):
        self.g.setPen(QPen(QColor(c), width))
        self.g.drawLine(QPointF(x, y), QPointF(u, v))

    def frame(self, x, y, w, h):
        self.tile(x + 0.5, y + 0.5, w - 1, h - 1, WHITE, 12, LINE)

    def slots(self, x, y, w, h, slots, sel=-1, numbered=False, accent=GREEN):
        dx, dy = w / 8, h / 5
        for i, n in enumerate(slots):
            u, v = x + (i % 8) * dx, y + (4 - i // 8) * dy
            self.tile(
                u + 2,
                v + 2,
                dx - 4,
                dy - 4,
                BLUE
                if i == sel
                else ("#ccece4" if numbered else accent)
                if n
                else WHITE,
                3,
                None if n else "#8499aa",
            )
            if i == sel:
                self.tile(u + 0.5, v + 0.5, dx - 1, dy - 1, "transparent", 4, BLUE)
            if numbered:
                if n and i != sel:
                    self.tile(u + 5, v + dy * 0.3, 3, dy * 0.4, GREEN, 1)
                self.text(
                    u,
                    v,
                    dx,
                    dy,
                    f"{i + 1:02}",
                    12,
                    WHITE if i == sel else INK,
                    i == sel,
                    MID,
                )


class Gauge(Painted):
    def __init__(self, ui, k):
        super().__init__()
        self.ui = ui
        self.k = k
        self.setMinimumHeight(152)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(TITLES[k])
        self.setToolTip("Filter the event stream or select a data row")

    def draw(self):
        ui = self.ui
        f = ui.w.line
        w, h = self.W, self.H
        k = self.k
        n = sum(f.completed)
        sm = w < 270
        self.frame(0, 0, w, h)
        if ui.events.currentIndex() == k + 1:
            self.tile(1, 1, w - 2, h - 2, "transparent", 11, BLUE)
        self.text(13, 2, w - 26, 34, TITLES[k], 14 if sm else 15, INK, True)
        total = [len(ui.records), n, None, None][k]
        if total is not None:
            self.text(w - 90, 0, 76, 38, f"{total:,}", 20, BLUE, True, RIGHT)
        self.segment(13, 38, w - 13, 38)
        y = 44
        hh = h - y - 7
        if k == 0:
            size = min(w * 0.31 if sm else w * 0.36, hh - 10)
            cy = y + hh / 2
            rr = QRectF(17, cy - size / 2, size, size).adjusted(4, 4, -4, -4)
            self.g.setBrush(Qt.NoBrush)
            self.g.setPen(QPen(QColor("#e6eef4"), size * 0.114))
            self.g.drawEllipse(rr)
            start = 90 * 16
            colors = (BLUE, "#118474", AMBER)
            for i, count in enumerate(ui.counts):
                span = round(5760 * count / max(1, total))
                if span:
                    self.g.setPen(QPen(QColor(colors[i]), size * 0.114))
                    self.g.setBrush(Qt.NoBrush)
                    self.g.drawArc(
                        rr, start, -max(1, span - (30 if span < 5760 else 0))
                    )
                    start -= span
                yy = y + (i + 0.5) * hh / 3
                tx = size + (20 if sm else 29)
                self.tile(tx, yy - 4, 8, 8, colors[i], 4)
                self.text(
                    tx + 13, yy - 13, w - tx - 46, 26, caption(i), 12 if sm else 13
                )
                self.text(w - 42, yy - 13, 31, 26, count, 13, INK, True, RIGHT)
            self.text(
                rr.x(),
                cy - 14,
                rr.width(),
                28,
                f"{len(ui.w.queue)}/6",
                16,
                INK,
                True,
                MID,
            )
            self.text(rr.x(), cy + 6, rr.width(), 17, "Staged", 11, SUB, False, MID)
        elif k == 1:
            for i, count in enumerate(f.completed):
                cy = y + (i + 0.5) * hh / 5
                pct = count / max(n, 1)
                length = w - 188
                self.tile(12, cy - 5, 4, 11, TONES[i], 2)
                self.text(
                    22,
                    cy - 11,
                    90,
                    22,
                    f"S{i + 1}   " + (NAMES[i] if i < 4 else "Review"),
                    13,
                    INK,
                    True,
                )
                self.text(w - 99, cy - 11, 34, 22, count, 13, INK, True, RIGHT)
                self.text(
                    w - 62,
                    cy - 11,
                    50,
                    22,
                    f"{pct:.1%}" if n else "—",
                    12,
                    SUB,
                    False,
                    RIGHT,
                )
                x, by, bh = (
                    (98, cy - 3.5, 7) if length >= 80 else (13, cy + hh / 10 - 3, 2.5)
                )
                if length < 80:
                    length = w - 26
                self.tile(x, by, length, bh, "#e4edf6", bh / 2)
                if count:
                    self.tile(x, by, length * pct, bh, BLUE if i < 4 else AMBER, bh / 2)
        elif k == 2:
            for i, bank in enumerate([f.raw.rack, f.rack]):
                x = 11 + w * i / 2
                ww = w / 2 - 22
                self.text(x, y, ww - 35, 25, "Finished" if i else "Raw", 12, SUB)
                self.text(
                    x + ww - 45,
                    y,
                    45,
                    25,
                    f"{sum(bool(b) for b in bank)}/40",
                    13,
                    INK,
                    True,
                    RIGHT,
                )
                self.slots(
                    x - 2,
                    y + 29,
                    ww + 4,
                    min(hh - 29, 105),
                    bank,
                    ui.slot if i else -1,
                    accent=GREEN if i else "#a26222",
                )
        else:
            for i, (qty, trucks) in enumerate(
                [
                    (len(f.raw_boxes) - f.open_raw, f.deliveries),
                    (sum(len(t.cargo) for t in f.shipped), len(f.shipped)),
                ]
            ):
                cy = y + hh * (0.25 + i * 0.5)
                self.tile(13, cy - 16, 32, 32, "#e6f1fd" if i else "#dcf4ee", 10)
                self.text(
                    13,
                    cy - 16,
                    32,
                    32,
                    "↑" if i else "↓",
                    20,
                    BLUE if i else GREEN,
                    True,
                    MID,
                )
                self.text(
                    54,
                    cy - 15,
                    w - 130,
                    30,
                    "Shipped" if i else "Received",
                    13,
                    INK,
                    True,
                )
                self.text(
                    w - 111,
                    cy - 23,
                    97,
                    26,
                    f"{qty} " + ("boxes" if i else "totes"),
                    16,
                    INK,
                    True,
                    RIGHT,
                )
                self.text(
                    w - 106,
                    cy + 2,
                    92,
                    21,
                    f"{trucks} truck" + ("s" if trucks != 1 else ""),
                    12,
                    SUB,
                    False,
                    RIGHT,
                )
            self.segment(13, y + hh / 2, w - 13, y + hh / 2)

    def mousePressEvent(self, e):
        ui = self.ui
        k = self.k
        v = e.position().y()
        if v < 42 or k == 3:
            ui.events.setCurrentIndex(0 if ui.events.currentIndex() == k + 1 else k + 1)
        elif k == 2:
            ui.w.select(("raw" if e.position().x() < self.width() / 2 else "stock", 0))
        else:
            i = min(
                (3 if k == 0 else 5) - 1,
                int(max(0, v - 44) * (3 if k == 0 else 5) / (self.height() - 51)),
            )
            ui.browse(
                0
                if k == 0 and e.position().x() < self.width() * 0.44
                else i + (1 if k == 0 else 4)
            )


class Evidence(Painted):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui

    def draw(self):
        ui = self.ui
        p = ui.current
        w, h = self.W, self.H
        self.frame(0, 0, w, h)
        if not p:
            q = ui.w.queue
            if q:
                icon = q[0].icon
                self.g.drawPixmap((w - 112) // 2, h // 2 - 100, 112, 112, icon)
            self.text(
                0,
                h / 2 + 20,
                w,
                28,
                "Awaiting RTL result" if q else "Awaiting a captured part",
                16,
                SUB,
                True,
                MID,
            )
            return
        px = picture(p.sample, True)
        base = h - 268 if h >= 520 else h - 239
        self.tile(10, 10, w - 20, base - 10, "#edf3f8", 8)
        if not px.isNull():
            scaled = px.size().scaled(w - 20, base - 10, Qt.KeepAspectRatio)
            self.g.drawPixmap(
                QRectF(
                    (w - scaled.width()) / 2,
                    10 + (base - 10 - scaled.height()) / 2,
                    scaled.width(),
                    scaled.height(),
                ),
                px,
                QRectF(px.rect()),
            )
        else:
            self.text(0, 12, w, base - 12, "Image unavailable", 14, SUB, False, MID)
        y = base + 8
        c = category(p)
        self.tile(12, y, w - 24, 42, "#fff3df" if c else "#e4f5ef", 9)
        title = ("Accepted", "Foreign object", "Low margin")[c]
        if p.margin is None:
            title = "Pending"
        self.text(21, y, 108, 42, title, 13, AMBER if c else GREEN, True)
        eq = (
            f"{p.margin:,} {'<' if p.margin < 11500 else '≥'} 11,500"
            if p.margin is not None
            else "—"
        )
        if c == 1:
            eq = "Direct reject"
        self.text(110, y, w - 200, 42, eq, 18 if w >= 415 else 14, INK, True, MID)
        self.text(w - 96, y, 70, 42, f"→ S{p.expected}", 20, INK, True, RIGHT)
        self.text(15, y + 45, w * 0.55, 25, f"Top 1   {name(p.top)}", 14, INK, True)
        self.text(
            w * 0.44,
            y + 45,
            w * 0.56 - 16,
            25,
            f"Code {p.expected - 1:03b}     "
            + (f"Q0.{p.station}" if p.station else p.state),
            12,
            SUB,
            False,
            RIGHT,
        )
        try:
            s = ast.literal_eval(p.scores or "[]")
        except (ValueError, SyntaxError):
            s = []
        if not isinstance(s, (list, tuple)) or len(s) != 5:
            return
        maxval = max(1, max(abs(v) for v in s))
        step = 10 ** max(0, len(str(int(maxval))) - 2)
        limit = ((maxval + step - 1) // step) * step
        x = 119
        end = w - 81
        mid = (x + end) / 2
        hh = (h - y - 96) / 5
        for j, i in enumerate(sorted(range(5), key=lambda a: -s[a])):
            cy = y + 74 + (j + 0.5) * hh
            self.text(16, cy - 11, 100, 22, CLASSES[i], 13, INK, j == 0)
            self.tile(x, cy - 4, end - x, 8, "#edf2f6", 4)
            d = s[i] / limit * (mid - x)
            if d:
                self.tile(
                    min(mid, mid + d),
                    cy - 4,
                    abs(d),
                    8,
                    (BLUE, "#087b77", "#5f7891")[min(2, j)],
                    2,
                )
            self.text(end + 3, cy - 11, 63, 22, f"{s[i]:,}", 13, INK, j < 2, RIGHT)
        self.segment(mid, y + 75, mid, h - 22, SUB)
        self.text(x, h - 22, 68, 18, f"−{limit:,}", 11, SUB)
        self.text(end - 68, h - 22, 68, 18, f"+{limit:,}", 11, SUB, False, RIGHT)
        self.text(mid - 12, h - 22, 24, 18, "0", 11, SUB, False, MID)


class Route(Painted):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui

    def draw(self):
        ui = self.ui
        p = ui.current
        w, h = self.W, self.H
        self.frame(0, 0, w, h)
        if not p:
            self.text(0, 17, w, 30, "Vivado XSim", 16, INK, True, MID)
            for i, t in enumerate(ui.w.workers):
                self.tile(24, 66 + 49 * i, w - 48, 40, "#edf4fb", 7)
                self.text(24, 66 + 49 * i, w - 48, 40, t.text(), 13, BLUE, True, MID)
            return
        steps = ui.steps
        slot = ui.lastslot
        available = h - (167 if slot >= 0 else 53)
        height = min(45, (available - 12) / max(len(steps), 1))
        if height < 28:
            steps = (
                steps[:2]
                + [(None, "Earlier transfers", str(len(steps) - 10))]
                + steps[-8:]
            )
            height = (available - 12) / len(steps)
        top = 10
        end = top + height * len(steps)
        self.segment(92, top + 0.5 * height, 92, end - 0.5 * height, "#c5d8e9", 2)
        for i, (ms, k, v) in enumerate(steps):
            y = top + i * height
            cy = y + height / 2
            focus = k.startswith("S") and "confirmed" in k
            final = i == len(steps) - 1
            c = (
                GREEN
                if final and p.station and p.station != 5
                else AMBER
                if final and p.station == 5
                else BLUE
            )
            if focus:
                self.tile(108, y + 1, w - 120, height - 2, "#e9f3ff", 7)
            self.text(
                4,
                y,
                70,
                height,
                seconds(ms) if ms is not None else "…",
                13,
                SUB,
                False,
                RIGHT,
            )
            r = 10 if final or focus else 7
            self.tile(
                92 - r, cy - r, r * 2, r * 2, c if final or focus else "#e6f1ff", r, c
            )
            if final or focus:
                self.text(
                    80, cy - 10, 24, 20, "✓" if p.station else "•", 12, WHITE, True, MID
                )
            split = max(211, min(w * 0.6, w - 110))
            self.text(116, y, split - 116, height, k, 13, INK, focus or final)
            self.text(
                split,
                y,
                w - split - 17,
                height,
                v,
                13,
                c if focus else INK,
                True,
                RIGHT,
            )
        self.segment(16, end + 5, w - 16, end + 5)
        self.text(16, end + 6, w - 110, 38, ui.destination, 14, BLUE, True)
        if ui.last_ms is not None:
            self.text(
                w - 110, end + 6, 90, 38, seconds(ui.last_ms), 13, SUB, True, RIGHT
            )
        if slot < 0 and p.finish and h - end >= 116:
            start = end + 52
            stages = []
            if ui.capture is not None:
                stages.append(("Capture → Release", p.ms - ui.capture, BLUE))
            stages.append(("Release → Sort", p.finish - p.ms, GREEN))
            if ui.last_ms and ui.last_ms >= p.finish:
                stages.append(("Sort → Transfer", ui.last_ms - p.finish, AMBER))
            if h - start < 26 * len(stages):
                return
            max_duration = max(1, max(d for _, d, _ in stages))
            for i, (title, duration, color) in enumerate(stages):
                y = start + i * min(38, (h - start - 3) / len(stages))
                self.text(17, y, 130, 25, title, 13, SUB)
                self.tile(154, y + 9, w - 250, 6, "#e4edf6", 3)
                if duration > 0:
                    self.tile(
                        154, y + 9, (w - 250) * duration / max_duration, 6, color, 3
                    )
                self.text(w - 87, y, 70, 25, seconds(duration), 13, INK, True, RIGHT)
        if slot >= 0:
            self.slots(
                13, end + 45, w - 26, min(134, h - end - 55), ui.occupied, slot, True
            )


@lru_cache(maxsize=5)
def icon_for(k):
    pm = QPixmap(44, 44)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.transparent)
    g = QPainter(pm)
    g.setRenderHint(QPainter.Antialiasing)
    color = QColor([INK, BLUE, "#6552ae", GREEN, AMBER][k])
    fill = QColor(color)
    fill.setAlpha(25)
    g.setBrush(fill)
    g.setPen(Qt.NoPen)
    g.drawRoundedRect(QRectF(0, 0, 22, 22), 6, 6)
    g.setBrush(Qt.NoBrush)
    g.setPen(QPen(color, 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if k == 1:
        g.drawRoundedRect(QRectF(4, 6, 14, 11), 2, 2)
        g.drawEllipse(QPointF(11, 11), 3, 3)
        g.drawLine(9, 4, 13, 4)
    elif k == 2:
        for i in (6, 11, 16):
            g.drawLine(5, i, 9 + (i % 3) * 3, i)
            g.drawPoint(18, i)
    elif k == 3:
        g.drawRect(QRectF(5, 5, 12, 12))
        for y in (9, 13):
            g.drawLine(5, y, 17, y)
        g.drawLine(11, 5, 11, 17)
    else:
        g.drawRect(QRectF(3, 7, 10, 7))
        g.drawRect(QRectF(13, 9, 5, 5))
        for x in (6, 15):
            g.drawEllipse(QPointF(x, 16), 1.6, 1.6)
    g.end()
    return QIcon(pm)


class Studio:
    def __init__(self, w, home, field, ribbon):
        self.w = w
        self.records = {}
        self.current = None
        self.steps = []
        self.slot = -1
        self.lastslot = -1
        self.counts = [0, 0, 0]
        self.pending = set()
        self.cursor = 0
        self.last_id = 0
        self.changed = False
        self.actions = []
        self.event_rows = []
        self.items = {}
        self.queue_key = None
        self.frame_key = None
        self.loaded = False
        ribbon.hide()
        w.theme.hide()
        w.tabs.tabBar().hide()
        w.batch_info.hide()
        w.title.setText("Smart Factory")
        w.top.setSpacing(7)
        w.statusBar().setSizeGripEnabled(False)
        w.statusBar().setVisible(bool(w.statusBar().currentMessage()))
        w.statusBar().messageChanged.connect(
            lambda message: w.statusBar().setVisible(bool(message))
        )
        w.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        w.top.setStretch(1, 1)
        w.top.setStretch(2, 0)
        self.nav = []
        for i, (k, n) in enumerate([(0, "Plant monitor"), (7, "Vision && trace")]):
            b = btn(n, lambda j=k: w.tabs.setCurrentIndex(j), "page")
            b.setCheckable(True)
            w.top.insertWidget(i + 1, b)
            self.nav.append(b)
        self.menu = QMenu(w)
        for i, name in enumerate(
            [
                "Vision stations",
                "Shift statistics",
                "Logistics & orders",
                "PLC & bus",
                "Diagnostics",
                "History & export",
            ],
            1,
        ):
            a = self.menu.addAction(name)
            a.triggered.connect(lambda _, j=i: w.tabs.setCurrentIndex(j))
        self.menu.addSeparator()
        self.menu.addAction("Full screen     F11", w.fullscreen)
        self.more = QPushButton("Tools")
        self.more.setObjectName("menuButton")
        self.more.setMenu(self.menu)
        w.top.insertWidget(3, self.more)
        w.top.insertSpacing(w.top.indexOf(w.estop), 11)
        self.panel = sheet()
        self.panel.setFixedWidth(304)
        layout_row = flow(self.panel)
        self.events = combo(["All events"] + TITLES)
        self.events.setAccessibleName("Event stream")
        layout_row.addWidget(self.events)
        self.log = listing()
        self.log.setIconSize(QSize(22, 22))
        self.log.setAccessibleName("Shift events")
        layout_row.addWidget(self.log, 1)
        self.log.itemActivated.connect(self.open_event)
        self.log.itemClicked.connect(self.open_event)
        self.events.currentIndexChanged.connect(self.redraw_log)
        field.insertWidget(1, self.panel)
        field.setSpacing(10)
        self.gauges = [Gauge(self, i) for i in range(4)]
        self.strip = QWidget()
        z = flow(self.strip, False, 0, 10)
        for g, weight in zip(self.gauges, [103, 111, 98, 104]):
            z.addWidget(g, weight)
        home.addWidget(self.strip)
        self.trace = QWidget()
        body = flow(self.trace, False, 0, 10)
        side = sheet()
        self.side = side
        layout = flow(side)
        self.filters = combo(
            ["All parts", "Product", "Foreign object", "Low margin"]
            + [f"S{i + 1}  {NAMES[i]}" for i in range(5)]
        )
        self.filters.setAccessibleName("Filter by decision or confirmed station")
        layout.addWidget(self.filters)
        self.list = listing()
        self.list.setIconSize(QSize(35, 35))
        layout.addWidget(self.list, 1)
        self.list.currentItemChanged.connect(self.pick_part)
        self.list.itemPressed.connect(self.pause_trace)
        self.list.verticalScrollBar().sliderPressed.connect(self.pause_trace)
        self.filters.currentIndexChanged.connect(self.choose_filter)
        body.addWidget(side)
        main = QVBoxLayout()
        main.setSpacing(10)
        body.addLayout(main, 1)
        tool = sheet()
        tools = flow(tool, False, 7, 7)
        self.info = QLabel()
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.prev = btn("‹", lambda: self.move(1))
        self.nxt = btn("›", lambda: self.move(-1))
        for b, n in [(self.prev, "Previous part"), (self.nxt, "Next part")]:
            b.setFixedWidth(37)
            b.setAccessibleName(n)
            b.setStyleSheet("font-size:19px")
        self.play_timer = QTimer(self.trace)
        self.play_timer.setInterval(2000)
        self.play_timer.timeout.connect(self.advance_trace)
        self.play = btn("Play trace", lambda: self.play_trace(not self.play_timer.isActive()))
        self.play.setFixedWidth(108)
        self.play.setToolTip("Follow new results and cycle through matching parts. Production is unaffected.")
        self.jump = btn("Show on Floor", self.locate, "go")
        self.piece = QLabel()
        self.piece.setObjectName("flag")
        for b in (self.prev, self.piece, self.nxt, self.play, self.info, self.jump):
            tools.addWidget(b, 1 if b == self.info else 0)
        main.addWidget(tool)
        self.evidence = Evidence(self)
        self.journey = Route(self)
        area = QHBoxLayout()
        area.setSpacing(10)
        area.addWidget(self.evidence, 10)
        area.addWidget(self.journey, 11)
        main.addLayout(area, 1)
        w.tabs.addTab(self.trace, "Vision && trace")
        for key, op in [
            ("Alt+Left", self.back),
            ("Left", lambda: self.move(1)),
            ("Right", lambda: self.move(-1)),
        ]:
            shortcut = QShortcut(
                QKeySequence(key), self.trace if key != "Alt+Left" else w
            )
            if key != "Alt+Left":
                shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(op)
            self.actions.append(shortcut)
        self.sync()

    def sync(self):
        k = self.w.tabs.currentIndex()
        for button, i in zip(self.nav, (0, 7)):
            button.setChecked(i == k)
        self.more.setText("Tools" if k in (0, 7) else self.w.tabs.tabText(k))
        self.more.setMaximumWidth(135)
        self.play_trace(self.w.tabs.currentWidget() is self.trace)

    def back(self):
        self.w.tabs.setCurrentIndex(7 if self.w.tabs.currentIndex() == 0 else 0)

    def sizes(self):
        w = self.w
        dims = w.width(), w.height()
        if self.frame_key == dims:
            return
        self.frame_key = dims
        self.strip.setFixedHeight(max(157, min(228, round(w.height() * 0.235))))
        self.panel.setFixedWidth(max(254, min(370, int(w.width() * 0.236))))
        self.side.setFixedWidth(max(246, min(310, int(w.width() * 0.21))))
        w.full.setText("Exit full screen" if w.isFullScreen() else "Full screen")
        w.full.setVisible(w.width() >= 1170)
        w.title.setVisible(w.width() >= 1180)
        w.state.setVisible(True)
        self.nav[0].setText("Plant monitor" if w.width() >= 1130 else "Plant")
        self.nav[1].setText("Vision && trace" if w.width() >= 1130 else "Trace")

    def add_event(self, t, k, s, reference):
        self.event_rows.insert(0, (t, k, s, reference))
        del self.event_rows[350:]
        self.changed = True

    def redraw_log(self, *_):
        idx = self.events.currentIndex()
        rows = [r for r in self.event_rows if idx in (0, r[1])][:80]
        prev = self.log.currentItem()
        ref = prev.data(Qt.UserRole) if prev else None
        scroll = self.log.verticalScrollBar()
        position = scroll.value()
        self.log.clear()
        for t, k, s, r in rows:
            item = QListWidgetItem(f"{t / 1000:6.2f} s    {s}")
            item.setSizeHint(QSize(1, 37))
            item.setToolTip(item.text())
            item.setData(Qt.UserRole, r)
            item.setForeground(QColor(INK))
            item.setIcon(icon_for(k))
            self.log.addItem(item)
            if ref is not None and r == ref:
                self.log.setCurrentItem(item)
        if not rows:
            self.log.addItem("Awaiting shift activity")
        scroll.setValue(position)
        for g in self.gauges:
            g.update()

    def open_event(self, item):
        ref = item.data(Qt.UserRole)
        if not ref:
            return
        if ref[0] == "part":
            self.browse(0, ref[1])
        else:
            self.w.select(tuple(ref))

    def read_shift(self):
        f = self.w.line
        sql = "SELECT id,ms,sample,source,top1,margin,expected,station,pos_mm,state,finish_ms,scores FROM part_history WHERE session=? AND "
        new_match = False
        pending = tuple(self.pending)
        tail = (
            "id>?"
            if not pending
            else "(id>? OR id IN (" + ",".join("?" for _ in pending) + "))"
        )
        for row in f.db.execute(
            sql + tail + " ORDER BY id", (f.session, self.last_id, *pending)
        ):
            p = PART(*row)
            if p == self.records.get(p.id):
                continue
            first = p.id not in self.records
            self.records[p.id] = p
            if first:
                self.last_id = p.id
                self.counts[category(p)] += 1
                self.add_event(p.ms, 1, f"#{p.id:03}  ·  {name(p.top)}", ("part", p.id))
            if p.state in ("In transit", "Write pending"):
                self.pending.add(p.id)
            else:
                self.pending.discard(p.id)
                self.add_event(
                    p.finish or p.ms,
                    2,
                    f"#{p.id:03} → S{p.station}"
                    if p.station
                    else f"#{p.id:03}  {p.state}",
                    ("part", p.id),
                )
            if self.match(p):
                new_match |= p.id not in self.items
                self.put_item(p)
        for row, t, b, s in f.db.execute(
            "SELECT rowid,ms,box,location FROM logistics WHERE session=? AND rowid>? ORDER BY rowid",
            (f.session, self.cursor),
        ):
            self.cursor = row
            if s.startswith("Opening"):
                continue
            k = (
                4
                if s.startswith(("Receiving", "Shipped", "Loading", "Truck", "Dock"))
                else 3
            )
            txt = (
                s.replace("Receiving dock · Supply truck", "Supply")
                .replace("Raw Stacker crane", "Raw crane")
                .replace("Stacker crane", "Crane")
            )
            self.add_event(t, k, box_id(b) + " · " + txt, ("box", b))
        if self.changed:
            self.event_rows.sort(key=lambda r: r[0], reverse=True)
            self.redraw_log()
            self.changed = False
            if new_match and self.play_timer.isActive():
                self.select_row(0)
                self.play_timer.start()
            elif self.current:
                self.show_record(self.records[self.current.id])
            elif self.list.count():
                self.select_row(0)

    def match(self, p):
        k = self.filters.currentIndex()
        return (
            k == 0
            or (k <= 3 and category(p) == k - 1)
            or (k >= 4 and p.station == k - 3)
        )

    def put_item(self, p):
        item = self.items.get(p.id)
        if item is None:
            item = QListWidgetItem()
            item.setSizeHint(QSize(1, 48))
            item.setData(Qt.UserRole, p.id)
            self.items[p.id] = item
            item.setIcon(QIcon(picture(p.sample)))
            self.list.insertItem(0, item)
        station = (
            f"S{p.station}" if p.station else ("…" if p.state == "In transit" else "—")
        )
        item.setText(
            f"#{p.id:03}  {name(p.top)}  {station}"
            if p.top != 4
            else f"#{p.id:03} {name(p.top)} {station}"
        )
        item.setToolTip(
            f"#{p.id:03} · {name(p.top)} · {caption(category(p))} · {p.state}"
        )
        item.setForeground(QColor(AMBER if p.expected == 5 else INK))

    def choose_filter(self, *_):
        key = self.current.id if self.current else None
        with QSignalBlocker(self.list):
            self.list.clear()
            self.items.clear()
            for p in self.records.values():
                if self.match(p):
                    self.put_item(p)
        self.select_row(self.list.row(self.items[key]) if key in self.items else 0)
        if self.play_timer.isActive():
            self.play_timer.start()

    def play_trace(self, enabled):
        if enabled:
            self.play_timer.start()
        else:
            self.play_timer.stop()
        self.play.setText("Pause trace" if enabled else "Play trace")

    def pause_trace(self, *_):
        self.play_trace(False)

    def select_row(self, row):
        # Only user-driven selection changes should pause playback.
        item = self.list.item(row)
        if item is None:
            self.show_record(None)
            return
        with QSignalBlocker(self.list):
            self.list.setCurrentRow(row)
        self.list.scrollToItem(item, QAbstractItemView.PositionAtCenter)
        self.show_record(self.records[item.data(Qt.UserRole)])

    def advance_trace(self):
        count = self.list.count()
        if count > 1 and self.play_timer.isActive():
            self.select_row((self.list.currentRow() + 1) % count)

    def move(self, delta):
        self.pause_trace()
        if self.list.count():
            self.select_row((self.list.currentRow() + delta) % self.list.count())

    def pick_part(self, item, *_):
        if item:
            self.pause_trace()
            self.show_record(self.records[item.data(Qt.UserRole)])

    def browse(self, k, pid=None):
        self.filters.setCurrentIndex(k)
        self.select_row(self.list.row(self.items[pid]) if pid in self.items else 0)
        self.w.tabs.setCurrentWidget(self.trace)
        self.list.setFocus()

    def show_record(self, p):
        self.current = p
        self.piece.setText(f"#{p.id:03}" if p else "—")
        self.jump.setEnabled(bool(p and (p.station or p.state == "In transit")))
        if not p:
            self.info.setText(
                "No matching parts" if self.records else "Waiting for a release"
            )
        else:
            f = self.w.line
            self.steps = []
            self.lastslot = -1
            self.capture = self.last_ms = None

            def add(t, a, b):
                self.steps.append((t, a, b))

            meta = f.db.execute(
                "SELECT raw,unit,request FROM sources WHERE session=? AND part=? AND event='Released'",
                (f.session, p.id),
            ).fetchone()
            if meta:
                raw, unit, req = meta
                origin = f.db.execute(
                    "SELECT ms FROM sources WHERE session=? AND request=? AND event='Capture' ORDER BY rowid DESC LIMIT 1",
                    (f.session, req),
                ).fetchone()
                for t, s in f.db.execute(
                    "SELECT ms,location FROM logistics WHERE session=? AND box=? AND ms<=? ORDER BY rowid",
                    (f.session, raw, p.ms),
                ):
                    if "Retrieval" in s:
                        add(t, "Raw retrieval", box_id(raw))
                    elif "Feeding" in s:
                        add(t, s.split(" · ")[0], "Feeding")
                    elif s == "Bin tipper":
                        add(t, "Bin tipper", f"Unit {unit}")
                if origin:
                    self.capture = origin[0]
                    add(
                        origin[0],
                        "Image captured",
                        p.source.split(" · ")[0].replace("Vivado ", ""),
                    )
            source = p.source.split(" · Infeed")[0].replace("Vivado ", "")
            self.info.setText(
                ("  " + box_id(meta[0]) + f"   /   Unit {meta[1]}     " if meta else "")
                + source
            )
            self.info.setToolTip(p.source + "\n" + p.sample)
            add(p.ms, "Released to sorter", f"{name(p.top)} → S{p.expected}")
            if p.station:
                add(
                    p.finish,
                    f"S{p.station} confirmed",
                    f"Q0.{p.station}  ·  {p.pos:.1f} mm",
                )
            elif p.finish:
                add(p.finish, p.state, "—")
            self.destination = f"S{p.station}   ·   Open bin" if p.station else p.state
            box = self.w.packed.get(p.id)
            if box:
                last = ""
                for t, s in f.db.execute(
                    "SELECT ms,location FROM logistics WHERE session=? AND box=? ORDER BY rowid",
                    (f.session, box),
                ):
                    self.last_ms = t
                    a, _, b = s.partition(" · ")
                    if a.startswith("Slot "):
                        continue
                    if "bin ready" in s:
                        a, b = f"Bin {b[0]} sealed", box_id(box)
                    elif not b:
                        b = box_id(box)
                    add(t, a, b)
                last = f.boxes[box].place
                if last.startswith("Slot "):
                    self.lastslot = int(last.split()[1]) - 1
                    self.occupied = list(f.rack)
                self.destination = f"{box_id(box)}    →    {last}"
                if self.steps and self.steps[-1][1] == last:
                    self.steps.pop()
        self.evidence.update()
        self.journey.update()

    def locate(self):
        p = self.current
        if not p:
            return
        w = self.w
        w.tabs.setCurrentIndex(0)
        w.fit()
        if p.station:
            w.scene.located = (p.id, p.station - 1)
            self.events.setCurrentIndex(2)
            self.slot = self.lastslot
            for i in range(self.log.count()):
                if self.log.item(i).data(Qt.UserRole) == ("part", p.id):
                    self.log.setCurrentRow(i)
                    self.log.scrollToItem(self.log.item(i))
                    break
            else:
                it = QListWidgetItem(f"{seconds(p.finish)}   #{p.id:03} → S{p.station}")
                it.setData(Qt.UserRole, ("part", p.id))
                self.log.insertItem(0, it)
                self.log.setCurrentRow(0)
            w.scene.update()
        elif p.state == "In transit":
            w.track(p.id)

    def refresh(self, fault):
        w = self.w
        f = w.line
        self.sizes()
        self.panel.setVisible(w.aside.isHidden())
        if not w.scene.located:
            self.slot = -1
        elif (
            self.current
            and self.slot >= 0
            and (
                not f.rack[self.slot] or self.current.id not in f.rack[self.slot].parts
            )
        ):
            self.slot = -1
        if fault:
            w.note.setStyleSheet(
                "background:#ffdfdf;color:#96202d;font-weight:600;padding:3px;border-radius:6px"
            )
        key = (f.db.total_changes, f.revision, w.last_box)
        if self.queue_key != key:
            self.queue_key = key
            self.read_shift()
        if not self.loaded:
            self.loaded = True
            self.redraw_log()
            self.show_record(self.current)
        if self.trace.isVisible() and not self.current:
            self.journey.update()
            self.evidence.update()
        for g in self.gauges:
            g.update()
