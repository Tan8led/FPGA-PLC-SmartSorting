"""Materials and screen-space labels for the live PLC floor."""

from math import cos, sin, radians
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QFont,
    QPainter,
    QLinearGradient,
    QPen,
    QColor,
    QPolygonF,
    QPixmap,
)
from campus import (
    CampusBase,
    BLUE,
    P,
    rgb,
    EDGE,
    MINT,
    INK,
    SILVER,
    GOLD,
    RED,
    TONES,
    xy,
)
from line_plant import NAMES


class ModelFloor(CampusBase):
    def __init__(self, host):
        super().__init__(host)
        self.labels = []
        self.setMinimumSize(310, 208)
        self.base_layer = None
        self.located = None

    def view(self):
        t = super().view()
        # Fit the slab tightly, keeping picking in the same affine coordinates.
        ratio = min(self.width() / 1428, self.height() / 698) / t.m11() * self.zoom
        t.translate(self.center.x(), self.center.y())
        t.scale(ratio, ratio * 0.88)
        t.translate(-self.center.x(), -self.center.y())
        return t

    def shadow(self, x, y, z, w, d, alpha=40):
        for grow, a in ((8, alpha // 6), (4, alpha // 4), (1, alpha)):
            self.pad(
                x - grow + 3,
                y - grow + 5,
                z,
                w + grow * 2,
                d + grow * 2,
                QColor(18, 41, 62, a),
            )

    def block(self, x, y, z, w, d, h, c, edge=None):
        if w < 14 or d < 8 or h < 4:
            return super().block(x, y, z, w, d, h, c, edge)
        top = P(x, y, z + h)
        bottom = P(x + w, y + d, z)
        gradient = QLinearGradient(top, bottom)
        gradient.setColorAt(0, rgb(c).lighter(118))
        gradient.setColorAt(1, rgb(c).darker(107))
        side = [P(x, y, z), P(x, y + d, z), P(x, y + d, z + h), top]
        front = [P(x, y + d, z), bottom, P(x + w, y + d, z + h), P(x, y + d, z + h)]
        self.poly(side, rgb(edge or c, 163))
        paint = QLinearGradient(front[-1], front[0])
        paint.setColorAt(0, rgb(edge or c, 110))
        paint.setColorAt(1, rgb(edge or c, 135))
        g = self.g
        g.setBrush(paint)
        g.drawPolygon(QPolygonF(front))
        g.setBrush(gradient)
        g.drawPolygon(QPolygonF([top, P(x + w, y, z + h), front[2], front[3]]))
        self.line(front[2], front[3], "#91FFFFFF", 1)

    def floor_plate(self):
        if self.base_layer is None:
            g = self.g
            pm = QPixmap(2856, 1590)
            pm.setDevicePixelRatio(2)
            pm.fill(Qt.transparent)
            self.g = QPainter(pm)
            try:
                self.g.setRenderHint(QPainter.Antialiasing)
                self.shadow(0, 0, -8, 1172, 576, 43)
                self.block(0, 0, -10, 1172, 576, 10, "#ecf2f6", "#afbecb")
                for x in range(28, 1170, 55):
                    self.line(P(x, 0), P(x, 576), "#cedce6", 0.75)
                for y in range(30, 576, 55):
                    self.line(P(0, y), P(1170, y), "#cedce6", 0.75)
                for x in (28, 421):
                    self.shadow(x, 28, 0, 299, 128)
                self.shadow(195, 409, 0, 732, 82)
                self.shadow(46, 366, 0, 139, 85)
                for x in (314, 448, 582, 716, 850):
                    self.shadow(x - 29, 478, 0, 60, 36)
                for y in (17, 92):
                    for x in range(955, 1150, 17):
                        self.line(P(x, y), P(x + 10, y), "#e3a13a", 3)
                for x in range(198, 926, 55):
                    self.block(x, 440, 0, 7, 27, 20, "#718ba0")
                    self.pad(x - 3, 464, 1, 13, 7, EDGE)
                for j in (0, 1):
                    self.pad(953, 366 + j * 100, 1, 169, 4, "#e5a752")
            finally:
                self.g.end()
                self.g = g
            self.base_layer = pm
        self.g.drawPixmap(0, 0, self.base_layer)

    def carton(self, x, y, z, b, w=24, d=15, height=17):
        c = "#e0a568" if b.lane < 0 else TONES[b.lane]
        self.block(x, y, z, w, d, height, c)
        self.pad(x + w * 0.43, y, z + height, w * 0.14, d, "#ffeccb")
        self.line(
            P(x + w * 0.5, y + d, z + height),
            P(x + w * 0.5, y + d, z + height * 0.72),
            "#ffecca",
            max(1, w * 0.11),
        )
        self.block(
            x + w * 0.55,
            y + d,
            z + height * 0.17,
            w * 0.36,
            0.3,
            height * 0.42,
            "#f8fbfe",
        )
        for i in [0, 1.4, 3.6, 5.3]:
            u = x + w * (0.59 + i * 0.04)
            self.line(
                P(u, y + d + 0.4, z + height * 0.26),
                P(u, y + d + 0.4, z + height * 0.5),
                INK,
                0.65,
            )
        self.marker(
            ("box", b.id),
            P(x + w / 2, y + d * 0.65, z + height * 0.5),
            w + 4,
            height + 7,
        )

    def draw_bank(self, x, r, key, accent):
        self.block(x, 30, 6, 290, 23, 132, "#536d80", "#354b60")
        for j in range(5):
            z = 32 + j * 22
            self.block(x, 31, z - 4, 290, 30, 4, "#c1d0db")
            self.line(P(x, 61, z), P(x + 290, 61, z), "#ffffff", 1.4)
            for i in range(8):
                sx = x + 36 * i
                slot = j * 8 + i
                self.pad(sx + 1, 35, z, 34, 22, "#536778")
                if r.rack[slot]:
                    self.carton(sx + 6, 40, z, r.rack[slot])
                self.marker((key + "slot", slot), P(sx + 18, 55, z + 8), 35, 22)
        for i in range(9):
            a = x + 36 * i
            self.block(a, 56, 4, 3, 5, 136, "#acc0cf")
            self.line(P(a + 3, 61, 6), P(a + 3, 61, 140), "#edf6fc", 1.1)
            self.block(a - 1, 55, 5, 5, 8, 10, accent)
        self.block(x - 1, 27, 139, 294, 37, 5, "#cedce6")
        for i in range(1, 16):
            self.line(P(x + 18 * i, 28, 144), P(x + 18 * i, 63, 144), "#8fa8ba", 1)
        self.block(x, 64, 139, 292, 1, 4, accent)

    def rack(self, x, raw):
        super().rack(x, raw)
        r = self.f.raw if raw else self.f
        cx, fy, z = self.fork_pose(x, r.xyz)
        self.block(cx - 22, 101, 6, 44, 9, 9, "#384e60")
        for dx in (-18, 12):
            self.block(cx + dx, 105, 8, 6, 6, 7, GOLD)
        self.line(P(cx - 13, 96, z + 4), P(cx - 13, 96, 148), "#2e4657", 1.5)
        self.line(P(cx + 12, 96, z + 4), P(cx + 12, 96, 148), "#2e4657", 1.5)
        self.block(cx - 20, 101, 148, 40, 4, 5, RED if r.jammed else "#ffae2d")
        for k in range(4):
            self.line(
                P(cx - 18 + k * 10, 106, 148), P(cx - 14 + k * 10, 106, 153), EDGE, 3
            )
        self.block(cx + 13, 95, 155, 5, 6, 6, RED if r.jammed else MINT)

    def truck_trim(self, x, y, index):
        for i in (6, 25, 44, 63, 82, 101):
            self.block(x + i, y + 40, 14, 11, 1, 2, SILVER)
            self.block(x + i + 11, y + 40, 14, 7, 1, 2, "#ef6447")
        self.block(x + 120, y + 40, 11, 36, 2, 5, EDGE)
        self.block(x + 122, y + 40, 29, 30, 1, 11, "#23435b")
        self.line(P(x + 128, y + 42, 29), P(x + 135, y + 42, 40), "#7da9c3", 3)
        self.block(x + 142, y + 41, 29, 2, 1, 12, SILVER)
        self.block(x + 152, y + 40, 19, 4, 3, 5, "#fff2b4")
        self.block(x + 123, y + 7, 45, 22, 26, 3, "#dce7ee")
        for off in (10, 31, 103, 141):
            p = P(x + off, y + 43, 8)
            for radius, c in ((9, "#172737"), (5.4, "#afc4d2"), (2.5, EDGE)):
                self.g.setBrush(rgb(c))
                self.g.setPen(Qt.NoPen)
                self.g.drawEllipse(p, radius, radius)
        for k in (36, 43, 50):
            self.line(P(x + k, y + 41, 16), P(x + k + 5, y + 41, 22), EDGE, 1.6)

    def road_detail(self):
        self.pad(47, 160, 0, 1119, 2, "#f1bd64")
        self.pad(185, 327, 0, 981, 2, "#f1bd64")
        for x in (237, 484, 733, 978):
            for y, d in [(208, 1), (305, -1)]:
                for shift in [0, 9]:
                    a = x + shift
                    self.line(P(a, y - 7), P(a + 8 * d, y), SILVER, 2.8)
                    self.line(P(a, y + 7), P(a + 8 * d, y), SILVER, 2.8)

    def vehicle(self, c, x, y, tone):
        self.shadow(x - 18, y - 14, 0, 38, 28)
        self.block(x - 18, y - 13, 2, 36, 26, 8, "#263c4e")
        self.block(x - 19, y - 14, 8, 38, 28, 7, "#ffbb45")
        self.block(x - 15, y - 12, 15, 30, 24, 2, "#354958")
        self.block(x - 11, y + 14, 10, 22, 1, 3, tone)
        for u in (-17, 12):
            self.block(x + u, y + 14, 10, 5, 1, 3, "#fff6c0")
        if not (c.task and c.task.loaded):
            self.label(P(x, y, 17), f"A{c.id + 1}", SILVER, 13)
        if c.path:
            u, v = xy(c.path[0])
            dx, dy = u - x, v - y
            m = max(0.01, (dx * dx + dy * dy) ** 0.5)
            dx /= m
            dy /= m
            self.poly(
                [
                    P(x + dx * a - dy * b, y + dy * a + dx * b, 18)
                    for a, b in [(23, 0), (15, -5), (15, 5)]
                ],
                SILVER,
            )

    def machine_detail(self, x, i):
        for u in (-22, 17):
            self.block(x + u, 481, 0, 6, 28, 30, EDGE)
            self.block(x + u, 509, 5, 5, 2, 17, "#a7bdce")
        self.block(x - 13, 510, 6, 26, 1, 16, "#405a71")
        for u in (-8, -4, 0, 4, 8):
            self.line(P(x + u, 512, 9), P(x + u, 512, 18), "#92acbb", 1.6)
        self.block(x - 21, 510, 35, 43, 1, 4, TONES[i])
        for u in (-14, 14):
            self.pad(x + u - 2, 492, 48, 4, 4, EDGE)
        self.block(x - 22, 478, 42, 4, 6, 7, MINT if self.f.rams[i] else "#436279")

    def tilt_crate(self, f, z):
        # Rotate around the tipper's physical hinge in XZ before projection.
        angle = radians(122 * f.tilt)

        def pt(a, b, c):
            u = a - 56 - 79 * f.recycle
            return P(
                129 + u * cos(angle) + c * sin(angle),
                390 + b,
                z + 6 - u * sin(angle) + c * cos(angle),
            )

        faces = []
        for axis, limit in enumerate((55, 39, 34)):
            for pos in (0, limit):
                pts = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    co = [0, 0, 0]
                    co[axis] = pos
                    for j, t in zip([k for k in range(3) if k != axis], (a, b)):
                        co[j] = t * (55, 39, 34)[j]
                    pts.append(co)
                depth = sum(
                    t[1]
                    - 0.38 * (t[0] * cos(angle) + t[2] * sin(angle))
                    + 0.96 * (-t[0] * sin(angle) + t[2] * cos(angle))
                    for t in pts
                )
                faces.append((depth, pts, ["#a86a31", "#d49049", "#f0bd7e"][axis]))
        for _, points, c in sorted(faces):
            self.poly([pt(*v) for v in points], c)
        self.line(pt(4, 39, 27), pt(51, 39, 27), "#ffe1b9", 3)
        self.marker(("box", f.table.id), pt(27.5, 20, 17), 58, 42)

    def feed_trim(self):
        self.block(49, 443, 10, 111, 9, 13, "#50677e")
        for i in range(9):
            x = 50 + 12 * i
            self.line(P(x, 453, 11), P(x + 6, 453, 20), "#ffc14c", 5)
        for x in (45, 148):
            self.block(x - 1, 375, 86, 15, 72, 5, "#d2e0ed")
            self.block(x - 1, 443, 17, 13, 4, 65, EDGE)
            self.block(x + 3, 447, 21, 5, 2, 59, GOLD)
        self.block(156, 447, 12, 19, 14, 41, "#7a98b0")
        for i, c in enumerate((MINT, GOLD, RED)):
            self.block(
                160 + i * 4,
                462,
                45,
                3,
                1,
                4,
                c if i != 2 or self.f.feeder_fault else INK,
            )

    def camera_trim(self):
        self.block(225, 461, 0, 10, 9, 98, EDGE)
        self.block(224, 465, 56, 12, 4, 29, "#4da8eb")
        self.block(225, 411, 98, 43, 55, 6, "#f0f5fa")
        self.block(235, 413, 104, 24, 43, 6, "#7b94ad")
        for i in range(5):
            self.line(
                P(239 + i * 4, 417, 110), P(239 + i * 4, 453, 110), "#d2e2ee", 1.3
            )
        self.block(222, 462, 24, 17, 8, 35, "#294861")
        self.block(224, 469, 32, 13, 1, 20, BLUE)
        self.block(228, 469, 55, 3, 1, 27, "#84eeff")
        self.pad(230, 416, 34, 36, 50, "#5730c2e9")
        self.line(P(246, 419, 35), P(246, 464, 35), "#78f2ff", 2)

    def station_label(self, x, i):
        focus = self.located
        selected = focus and focus[1] == i
        name = NAMES[i] if i < 4 else "Review"
        caption = f"#{focus[0]:03} → S{i + 1}" if selected else f"S{i + 1}  {name}"
        if selected:
            p = P(x, 490, 27)
            g = self.g
            g.setBrush(Qt.NoBrush)
            for color, w in [("#ffffff", 9), ("#075db5", 5)]:
                g.setPen(QPen(rgb(color), w))
                g.drawRoundedRect(QRectF(p.x() - 38, p.y() - 45, 76, 96), 11, 11)
        self.label(
            P(x, 550),
            caption,
            SILVER if selected else INK,
            18,
            "#075db5" if selected else "#ffffff",
        )
        if self.zoom > 1.35:
            self.label(
                P(x, 585),
                f"{'AB'[self.f.side[i]]}  {len(self.f.partial[i])}/{self.f.p.C[i].pv}",
                INK,
                14,
                SILVER,
            )

    def label(self, p, s, color=INK, sz=14, bg=None, bold=True):
        # Small physical markings stay on the equipment. Names are composed
        # in display coordinates after the last moving object is drawn.
        if s in ("A", "B") or sz <= 13 and not bg:
            return super().label(p, s, color, sz, bg, bold)
        if s.startswith("A") and sz == 12 and self.zoom < 1.55 and "×" not in s:
            return QRectF()
        if s.startswith("IN  ") and "OUT" in s and self.zoom < 1.35:
            return QRectF()
        if (
            " · " in s
            and ("Picking" in s or "Carry" in s or "Retract" in s)
            and self.zoom < 1.4
        ):
            s = s.split(" · ")[0]
        s = s.replace("  ·  Idle", "").replace("Replenishment · left", "Receiving")
        if s.startswith(("Finished store", "Raw store")):
            s = s.split("   ")[0]
        if bg == INK and not s.startswith("#"):
            color = INK
            bg = SILVER
        if bg == RED:
            bg = "#ae2541"
        if not bg:
            color = INK
            bg = SILVER
        self.labels.append((p, s, color, sz, bg))
        return QRectF(p.x() - 84, p.y() - 15, 168, 30)

    def finish_labels(self):
        g = self.g
        t = g.worldTransform()
        g.save()
        g.resetTransform()
        bounds = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        taken = []
        self.label_boxes = []
        for p, s, c, sz, bg in sorted(
            self.labels, key=lambda r: (r[4] == "#ae2541", r[3]), reverse=True
        ):
            a = t.map(p)
            if not bounds.adjusted(-8, -10, 8, 10).contains(a):
                continue
            size = (14 if self.width() > 1020 else 13) if sz >= 15 else 12
            if sz == 18 and self.width() < 760 and not s.startswith("#"):
                s = s.split()[0]
            font = QFont("Segoe UI")
            font.setPixelSize(size)
            font.setWeight(QFont.DemiBold)
            g.setFont(font)
            w = g.fontMetrics().horizontalAdvance(s) + 14
            h = size + 9
            for dy in [0, -h - 3, h + 3, -2 * h - 5, 2 * h + 5]:
                r = QRectF(
                    max(5, min(a.x() - w / 2, bounds.right() - w - 1)),
                    max(5, min(a.y() + dy - h / 2, bounds.bottom() - h - 1)),
                    w,
                    h,
                )
                if any(rect.intersects(r) for rect in taken):
                    continue
                taken.append(r.adjusted(-2, -1, 2, 1))
                self.label_boxes.append((s, r))
                if dy:
                    g.setPen(QPen(rgb("#67849d"), 1))
                    g.drawLine(a, r.center())
                g.setBrush(rgb(bg))
                g.setPen(
                    QPen(rgb("#d0dfe9" if bg in (SILVER, "#ffffff") else "#ffffff"), 1)
                )
                g.drawRoundedRect(r, 6, 6)
                g.setPen(rgb(c))
                g.drawText(r, Qt.AlignCenter, s)
                if sz == 18:
                    idx = next((i for i in range(5) if "S" + str(i + 1) in s), None)
                    if idx is not None:
                        self.hits.append((t.inverted()[0].mapRect(r), ("station", idx)))
                break
        g.restore()
