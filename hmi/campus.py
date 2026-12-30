"""A live, orthographically projected PySide6 floor. Coordinates are plant units."""

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QFont, QPolygonF, QTransform, QPixmap
from PySide6.QtWidgets import QWidget
from factory import HOME, PICK, INLET, OUTLET, QC, DOCK
from twin import RAW_IN, RAW_OUT, FEEDER

INK = "#263952"
BLUE = "#1975EF"
MINT = "#13AE96"
METAL = "#D6E2EE"
SILVER = "#F5F9FF"
STEEL = "#7891AA"
EDGE = "#425A73"
GOLD = "#F6B34B"
RED = "#DF495D"
TONES = ["#FFA747", "#22C1A0", "#A08CF5", "#49A8FA", "#F26979"]


def xy(pt):
    x, y = pt
    # The left spur ends beside the first raw infeed roller.
    if x < 0 and y == 3:
        return 263 + 195 * x, 212
    return (263 + 67 * x, 350 - 46 * y + 12 * max(0, y - 3))


def P(x, y, z=0):
    return QPointF(27 + x + 0.38 * y, 215 - 0.102 * x + y - z)


def rgb(c, factor=100):
    color = QColor(c)
    return color.darker(factor) if factor != 100 else color


class CampusBase(QWidget):
    def __init__(self, host):
        super().__init__()
        self.h = host
        self.f = host.line
        self.setMinimumSize(340, 245)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(
            "Plant view. Scroll to zoom, Drag to pan, Click a device. Arrow keys to pan, Home Reset. "
        )
        self.zoom = 1.0
        self.center = QPointF(714, 396)
        self.target = None
        self.press = None
        self.hits = []
        self.points = {}
        self.motion = True
        self.next_cut = 0
        self.last_shot = None
        self.turn = 0
        self.fonts = {}
        self.layers = {}

    def fit(self):
        self.zoom = 1
        self.center = QPointF(714, 396)
        self.target = None
        self.h.following = False
        self.update()

    def view(self):
        s = min(self.width() / 1428, self.height() / 795) * self.zoom
        t = QTransform()
        t.translate(self.width() / 2, self.height() / 2)
        t.scale(s, s)
        t.translate(-self.center.x(), -self.center.y())
        return t

    def zoom_at(self, factor, pt=None):
        if pt is None:
            pt = QPointF(self.width() / 2, self.height() / 2)
        a = self.local(pt)
        self.zoom = max(0.82, min(4.5, self.zoom * factor))
        self.center += a - self.local(pt)
        self.update()

    def local(self, pt):
        return self.view().inverted()[0].map(pt)

    def hit(self, pt):
        p = self.local(pt)
        return next(
            (key for rect, key in reversed(self.hits) if rect.contains(p)), None
        )

    def wheelEvent(self, e):
        self.h.manual_view()
        self.zoom_at(1.16 ** (e.angleDelta().y() / 120), e.position())
        e.accept()

    def mousePressEvent(self, e):
        self.press = self.prev = e.position()

    def mouseMoveEvent(self, e):
        if self.press is None:
            self.setCursor(
                Qt.PointingHandCursor if self.hit(e.position()) else Qt.OpenHandCursor
            )
        else:
            self.setCursor(Qt.ClosedHandCursor)
            self.h.manual_view()
            self.center += self.local(self.prev) - self.local(e.position())
            self.prev = e.position()
            self.clamp()
            self.update()

    def clamp(self):
        scale = self.view().m11()
        dx = min(714, self.width() / (2 * scale))
        dy = min(397.5, self.height() / (2 * scale))
        self.center = QPointF(
            max(dx, min(1428 - dx, self.center.x())),
            max(dy, min(795 - dy, self.center.y())),
        )

    def mouseReleaseEvent(self, e):
        if self.press is not None and (e.position() - self.press).manhattanLength() < 6:
            self.h.select(self.hit(e.position()))
        self.press = None

    def mouseDoubleClickEvent(self, e):
        self.h.manual_view()
        self.center = self.local(e.position())
        self.zoom = 2.1
        self.update()

    def keyPressEvent(self, e):
        moves = {
            Qt.Key_Left: (-54, 0),
            Qt.Key_Right: (54, 0),
            Qt.Key_Up: (0, -54),
            Qt.Key_Down: (0, 54),
        }
        if e.key() in moves:
            self.h.manual_view()
            self.center += QPointF(*moves[e.key()]) / self.zoom
            self.clamp()
        elif e.key() == Qt.Key_Home:
            self.h.manual_view()
            self.fit()
        elif e.key() in (Qt.Key_Minus, Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_at(0.8 if e.key() == Qt.Key_Minus else 1.25)
        else:
            super().keyPressEvent(e)
        self.update()

    def marker(self, key, pt, w=58, h=48):
        self.points[key] = pt
        self.hits.append((QRectF(pt.x() - w / 2, pt.y() - h / 2, w, h), key))

    def poly(self, pts, c):
        self.g.setPen(Qt.NoPen)
        self.g.setBrush(rgb(c))
        self.g.drawPolygon(QPolygonF(pts))

    def line(self, a, b, c, w=1, dashed=False):
        pen = QPen(rgb(c), w, Qt.DashLine if dashed else Qt.SolidLine, Qt.RoundCap)
        self.g.setPen(pen)
        self.g.drawLine(a, b)

    def pad(self, x, y, z, w, d, c):
        self.poly([P(x, y, z), P(x + w, y, z), P(x + w, y + d, z), P(x, y + d, z)], c)

    def block(self, x, y, z, w, d, h, c, edge=None):
        front = rgb(edge or c, 118)
        side = rgb(edge or c, 151)
        self.poly(
            [P(x, y, z), P(x, y + d, z), P(x, y + d, z + h), P(x, y, z + h)], side
        )
        self.poly(
            [
                P(x, y + d, z),
                P(x + w, y + d, z),
                P(x + w, y + d, z + h),
                P(x, y + d, z + h),
            ],
            front,
        )
        self.pad(x, y, z + h, w, d, c)

    def label(self, p, s, color=INK, sz=14, bg=None, bold=True):
        key = sz, bold
        if key not in self.fonts:
            font = QFont("Segoe UI")
            font.setPixelSize(sz)
            font.setBold(bold)
            self.fonts[key] = font
        self.g.setFont(self.fonts[key])
        w = self.g.fontMetrics().horizontalAdvance(s) + 18
        r = QRectF(p.x() - w / 2, p.y() - sz / 2 - 5, w, sz + 10)
        if bg:
            self.g.setPen(Qt.NoPen)
            self.g.setBrush(rgb(bg))
            self.g.drawRoundedRect(r, 7, 7)
        self.g.setPen(rgb(color))
        self.g.drawText(r, Qt.AlignCenter, s)
        return r

    def carton(self, x, y, z, b, w=24, d=15, height=17):
        c = GOLD if b.lane < 0 else TONES[b.lane]
        self.block(x, y, z, w, d, height, c)
        self.pad(x + w * 0.42, y, z + height, w * 0.16, d, "#FFF4D5")
        self.line(
            P(x + 4, y + d, z + height * 0.47),
            P(x + w * 0.5, y + d, z + height * 0.47),
            SILVER,
            2,
        )
        self.marker(
            ("box", b.id),
            P(x + w / 2, y + d * 0.65, z + height * 0.5),
            w + 4,
            height + 7,
        )

    @staticmethod
    def fork_pose(x, xyz):
        col, level, extension = xyz
        return (x + 18 + (col - 1) * 36, 86 - extension * 46, 10 + level * 22)

    def rack(self, x, raw):
        r = self.f.raw if raw else self.f
        key = "raw" if raw else "stock"
        accent = GOLD if raw else BLUE
        self.marker((key, 0), P(x + 145, 76, 61), 326, 191)
        self.pad(x - 8, 37, 0, 305, 99, "#2F354866")
        self.block(x - 2, 27, 0, 293, 98, 6, STEEL)
        # Only the single stationary bank is cached. The mast and cargo
        # travel in front of it on the same coordinates as the PLC sensors.
        version = tuple(b.id if b else None for b in r.rack)
        cached = self.layers.get(key)
        origin = P(x - 7, -11, 130)
        if cached is None or cached[0] != version:
            pm = QPixmap(688, 432)
            pm.setDevicePixelRatio(2)
            pm.fill(Qt.transparent)
            outer = self.g
            hits, points = self.hits, self.points
            self.g = QPainter(pm)
            self.g.setRenderHint(QPainter.Antialiasing)
            self.g.translate(-origin)
            self.hits, self.points = [], {}
            try:
                self.draw_bank(x, r, key, accent)
                cached = (version, pm, self.hits, self.points)
                self.layers[key] = cached
            finally:
                self.g.end()
                self.g = outer
                self.hits, self.points = hits, points
        self.g.drawPixmap(origin, cached[1])
        self.hits.extend(cached[2])
        self.points.update(cached[3])

        for j, buf in enumerate((r.infeed, r.outfeed)):
            px = x + 216 * j
            self.block(px, 128, 0, 72, 25, 8, EDGE)
            for k in range(9):
                self.block(px + 2 + k * 8, 128, 8, 4, 24, 2, METAL)
            for i, b in enumerate(buf):
                if b and b.id not in self.moving:
                    self.carton(px + 6 + i * 36, 132, 10, b)
            self.line(P(px, 153, 8), P(px + 72, 153, 8), MINT if j == 0 else BLUE, 3)

        cx, fy, z = self.fork_pose(x, r.xyz)
        cy = 94
        self.line(P(x, cy, 7), P(x + 288, cy, 7), EDGE, 7)
        self.line(P(x, cy, 8), P(x + 288, cy, 8), SILVER, 2)
        self.block(cx - 20, cy - 10, 5, 40, 20, 4, INK)
        for offset in (-19, 14):
            self.block(cx + offset, cy - 5, 9, 5, 10, 143, EDGE)
            self.block(cx + offset + 1, cy + 5, 9, 3, 1, 142, accent)
        self.block(cx - 20, cy - 7, 148, 40, 14, 6, EDGE)
        self.block(cx - 12, cy - 7, 150, 24, 14, 5, RED if r.jammed else accent)
        self.block(cx - 16, cy - 9, z - 5, 32, 18, 4, RED if r.jammed else accent)
        for delta in (-10, 7):
            self.block(cx + delta, min(fy, 86), z - 2, 3, 16 + abs(fy - 86), 2, SILVER)
        self.marker(("crane", int(not raw)), P(cx, cy, z + 7), 40, 43)
        if r.job and r.job.picked and not r.job.placed:
            self.carton(cx - 12, fy, z, r.job.box)
        n = r.count if raw else len(self.f.stock())
        title = ("Raw store" if raw else "Finished store") + f"    {n} / {len(r.rack)}"
        self.hits.append(
            (self.label(P(x + 144, 44, 168), title, SILVER, 17, INK), (key, 0))
        )
        if r.jammed:
            self.label(P(x + 145, 142, 14), "Crane fault", SILVER, 14, RED)
        elif r.job:
            j = r.job
            phase = "Retract" if j.placed else "Carry" if j.picked else "Picking"
            self.label(
                P(x + 144, 142, 14),
                ("IN" if j.putaway else "OUT") + f"  {j.rack + 1:02} · {phase}",
                SILVER,
                13,
                "#1260A9",
            )
        else:
            self.label(
                P(x + 144, 142, 14), "IN                OUT", self.sub, 13, self.badge
            )

    def draw_bank(self, x, r, key, accent):
        self.block(x, 31, 6, 289, 22, 132, "#9BAFC4", EDGE)
        for slot, b in enumerate(r.rack):
            row, col = divmod(slot, 8)
            sx = x + 36 * col
            z = 32 + 22 * row
            self.block(sx, 31, z - 3, 36, 27, 3, METAL)
            if b:
                self.carton(sx + 6, 40, z, b)
            self.marker((key + "slot", slot), P(sx + 18, 55, z + 8), 35, 22)
        for col in range(9):
            self.block(x + 36 * col, 55, 5, 2.5, 4, 134, STEEL)
        self.block(x, 31, 138, 291, 28, 4, SILVER)
        self.block(x, 57, 138, 291, 2, 4, accent)

    @staticmethod
    def qc_slot(i):
        # Eight stack bases. Subsequent layers retain the original XY position.
        return (972 + i % 4 * 36, 382 + (i // 4 % 2) * 32, 2 + (i // 8 % 4) * 12)

    def transfers(self):
        # Match the car's 360 ms handoff with the physical buffer position.
        moving = {}
        for c in self.f.cars:
            t = c.task
            if not t or not c.handling:
                continue
            x, y = xy(c.xy)
            car = (x - 12, y - 8, 17)
            raw = t.box.lane < 0
            r = self.f.raw if raw else self.f
            base = 28 if raw else 421
            if t.loaded and t.kind in ("Putaway", "Replenishment") and None in r.infeed:
                p, q = car, (base + 6 + 36 * t.inbound_port(r.infeed), 132, 10)
            elif (
                not t.loaded and t.kind in ("Loading", "Feeding") and t.box in r.outfeed
            ):
                p, q = (base + 222 + 36 * r.outfeed.index(t.box), 132, 10), car
            elif not t.loaded and t.kind == "Replenishment":
                p, q = (176, 292, 4), car
            elif t.loaded and t.kind == "Inspection":
                p, q = car, self.qc_slot(len(self.f.reviewed))
            elif t.loaded and t.kind == "Feeding":
                p, q = car, (89, 402, 19)
            elif t.loaded and t.kind == "Loading":
                p, q = car, (xy(DOCK[t.dock])[0] - 12, 143, 12)
            elif not t.loaded and t.kind in ("Putaway", "Inspection"):
                p, q = (xy(PICK[t.box.lane])[0] - 34 + 42 * t.box.bay, 378, 17), car
            else:
                continue
            progress = min(1, c.handling / 360)
            moving[t.box.id] = (
                t.box,
                tuple(a + (b - a) * progress for a, b in zip(p, q)),
            )
        return moving

    def truck(self, x, y, index):
        f = self.f
        supply = index < 0
        t = None if supply else f.trucks[index]
        c = "#F5AA36" if supply else "#3388ED"
        self.pad(x - 8, y - 8, 0, 176, 56, self.bay)
        self.line(P(x - 7, y - 8), P(x + 163, y - 8), SILVER, 2, True)
        self.marker(("truck", index), P(x + 79, y + 16, 15), 185, 61)
        if (supply and not (f.delivery_ms or f.delivery)) or (not supply and not t):
            self.label(
                P(x + 75, y + 19),
                "Receiving  ·  Idle" if supply else "Dock " + "AB"[index] + "  ·  Idle",
                self.sub,
                14,
            )
            return
        offset = f.delivery_ms / 1600 if supply else t.at / 1200
        x += abs(offset) * 225 * (-1 if supply else 1)
        self.block(x, y, 9, 156, 40, 8, EDGE)
        self.block(x, y, 17, 116, 40, 9, SILVER)
        self.block(x + 121, y, 17, 33, 39, 26, c)
        self.block(x + 125, y + 1, 28, 25, 39, 12, INK)
        self.block(x + 120, y, 41, 34, 41, 4, SILVER)
        self.truck_trim(x, y, index)
        n = f.delivery if supply else len(t.cargo)
        for j in range(n):
            xx = x + 3 + (j % 6) * 18
            yy = y + 2 + (j // 6) * 18
            if supply:
                a = f.unloading / 960 if j == n - 1 else 0
                self.block(
                    xx + (176 - xx) * a,
                    yy + (292 - yy) * a,
                    26 - 22 * a,
                    16 + 8 * a,
                    16,
                    16,
                    GOLD,
                )
            else:
                self.carton(xx, yy, 26, t.cargo[j], 16, 16, 16)
        self.label(
            P(x + 74, y, 56),
            f"Replenishment · left {n}"
            if supply
            else f"T{t.id:03}    {n}/{sum(t.need)}",
            SILVER,
            13,
            INK,
        )
        self.marker(("truck", index), P(x + 79, y + 16, 20), 174, 52)

    def road(self):
        f = self.f
        # Paint the traffic lanes and terminal aprons in floor coordinates.
        # A wide round-capped stroke leaves a bulb at the end of each spur.
        self.pad(181, 157, 0, 989, 213, self.road_color)
        self.pad(44, 157, 0, 140, 78, self.road_color)
        for y in (235, 281):
            self.line(P(185, y), P(1164, y), self.stripe, 2, True)
        self.road_detail()
        for pt in [RAW_IN, RAW_OUT, INLET, OUTLET] + DOCK:
            x, _ = xy(pt)
            self.pad(x - 21, 158, 0, 42, 6, self.road_color)
            self.pad(x - 17, 160, 0, 34, 3, self.stripe)
        for pt in [FEEDER, QC] + PICK:
            x, _ = xy(pt)
            self.pad(x - 18, 364, 0, 36, 3, self.stripe)
        for pt in HOME:
            x, y = xy(pt)
            for edge in (x - 27, x + 24):
                self.pad(edge, y - 21, 0, 3, 38, self.stripe)
            self.pad(x - 27, y + 15, 0, 54, 2, self.stripe)
        # The transfer animation already identifies the two handoff endpoints.
        # Only show a route when the operator is inspecting that vehicle.
        for c in f.cars:
            if self.h.chosen != ("car", c.id):
                continue
            color = RED if c.failed else BLUE
            a = P(*xy(c.xy))
            for pt in c.path:
                b = P(*xy(pt))
                self.line(a, b, color, 3, True)
                a = b
        for c in sorted(f.cars, key=lambda c: -c.xy[1]):
            x, y = xy(c.xy)
            tone = (
                RED if c.failed else GOLD if c.waiting else MINT if c.charging else BLUE
            )
            self.vehicle(c, x, y, tone)
            if c.task and c.task.loaded and c.task.box.id not in self.moving:
                self.carton(x - 12, y - 8, 17, c.task.box)
            label = f"A{c.id + 1}" + (
                " ×"
                if c.failed
                else " · charging"
                if c.charging
                else " · wait"
                if c.waiting
                else ""
            )
            self.label(
                P(x, y, 45 if c.task and c.task.loaded else 30),
                label,
                SILVER,
                12,
                tone if c.failed else INK,
            )
            self.line(
                P(x - 14, y + 16, 13),
                P(x - 14 + 0.28 * c.battery, y + 16, 13),
                MINT if c.battery > 25 else GOLD,
                3,
            )
            self.marker(("car", c.id), P(x, y, 15), 49, 56)

    def feed_zone(self):
        f = self.f
        self.block(43, 367, 0, 139, 84, 10, STEEL)
        self.feed_trim()
        self.block(45, 378, 10, 12, 65, 77, METAL)
        self.block(148, 378, 10, 12, 65, 77, METAL)
        z = 13 + f.lift * 49
        self.block(54, 384, z, 98, 47, 5, EDGE)
        for k in (55 + f.clamp * 12, 141 - f.clamp * 12):
            self.block(k, 391, z + 4, 6, 32, 15, BLUE)
        if f.table:
            self.tilt_crate(f, z)
        self.block(161, 405, 0, 45, 54, 50, STEEL)
        self.block(151, 395, 49, 68, 63, 14, METAL)
        self.pad(157, 402, 64, 55, 50, EDGE)
        for j in range(min(20, len(f.hopper))):
            self.block(160 + 10 * (j % 5), 405 + 11 * (j // 5), 64, 8, 9, 5, GOLD)
        self.block(207, 421, 22, 4, 35, 20 if f.now - f.last_gate >= 160 else 4, BLUE)
        self.marker(("feed", 0), P(130, 420, 50), 179, 121)
        if f.table:
            phase = (
                "Empty tote return"
                if f.recycle
                else "Return"
                if f.dumped
                else "Dump"
                if f.tilt
                else "Lift"
                if f.lift
                else "Clamp"
            )
            if not f.feeder_fault:
                self.label(P(103, 390, 104), phase, SILVER, 14, INK)
        if 0 <= f.now - f.last_dump < 360 and f.permitted:
            for j in range(5):
                a = max(0, min(1, (f.now - f.last_dump - j * 25) / 260))
                self.block(137 + 39 * a, 410 + j * 4, 106 - 35 * a * a, 9, 8, 8, GOLD)
        self.label(
            P(117, 484), f"Feeder    {len(f.hopper)} parts", self.ink, 16, self.badge
        )
        if f.feeder_fault:
            self.label(P(109, 409, 87), "Feeder fault", SILVER, 14, RED)

    def sort(self):
        f = self.f
        for i in range(5):
            x = xy(PICK[i])[0]
            self.pad(x - 45, 360, 0, 90, 47, self.bay)
            for k, b in enumerate(f.buffers[i]):
                bx = x - 41 + 42 * k
                c = TONES[i] if f.side[i] == k else STEEL
                self.block(bx, 372, 0, 38, 26, 24, c)
                self.pad(bx + 3, 375, 24, 32, 20, EDGE)
                if b and b.id not in self.moving:
                    self.carton(bx + 2, 373, 17, b, 34, 24, 16)
                elif f.side[i] == k and f.partial[i]:
                    self.block(
                        bx + 3, 375, 22, 32, 20, 11 * len(f.partial[i]) / f.p.C[i].pv, c
                    )
                if self.zoom > 1.35:
                    self.label(P(bx + 18, 382, 32), "AB"[k], SILVER, 12, INK)
            self.marker(("station", i), P(x, 385, 18), 86, 45)
        for x in range(219, 931, 88):
            self.block(x, 422, 0, 8, 44, 21, STEEL)
        self.block(193, 416, 20, 735, 52, 11, METAL)
        self.block(194, 418, 30, 733, 47, 3, INK)
        for k in range(26):
            x = 194 + k * 27 + (f.distance * 0.134) % 27
            self.line(P(x, 419, 34), P(x, 464, 34), EDGE, 3)
        self.block(194, 465, 31, 731, 3, 4, SILVER)
        self.block(225, 409, 0, 9, 9, 99, EDGE)
        self.block(225, 410, 94, 40, 57, 6, SILVER)
        self.block(231, 427, 77, 25, 27, 16, BLUE)
        self.block(237, 433, 70, 14, 15, 7, INK)
        self.pad(233, 423, 35, 24, 38, "#661CBFFF" if self.h.queue else "#335FBBFF")
        for i in range(6):
            self.block(
                228 + i * 6,
                466,
                95,
                4,
                3,
                4,
                MINT if i in self.h.bank.inflight else STEEL,
            )
        self.camera_trim()
        self.marker(("camera", 0), P(244, 435, 78), 68, 88)
        self.label(
            P(235, 417, 118),
            "Vision" + (f"  ×{len(self.h.queue)}" if self.h.queue else ""),
            self.ink,
            15,
            self.badge,
        )
        if self.h.job:
            p = P(242, 438, 46)
            self.g.drawPixmap(int(p.x() - 12), int(p.y() - 12), 24, 24, self.h.job.icon)
        for a in f.active + f.frozen:
            x = 196 + 0.134 * a.pos
            y = 442 - a.push * 59
            c = TONES[a.target] if a.target >= 0 else METAL
            self.block(x - 15, y - 14, 34, 30, 28, 12, c)
            p = P(x, y, 48)
            if a.result.get("icon"):
                self.g.drawPixmap(
                    int(p.x() - 13), int(p.y() - 13), 26, 26, a.result["icon"]
                )
            self.label(p + QPointF(0, -25), f"#{a.id}", SILVER, 12, INK)
            self.marker(("part", a.id), p, 42, 48)
        for i in range(5):
            x = xy(PICK[i])[0]
            h = f.rams[i]
            self.block(x - 18, 476, 0, 36, 34, 34, STEEL)
            self.block(x - 26, 475, 31, 52, 34, 11, METAL)
            self.block(x - 18, 477, 42, 36, 29, 6, TONES[i])
            self.block(x - 5, 467 - 54 * h, 36, 10, 18 + 54 * h, 7, SILVER)
            self.block(x - 22, 464 - 54 * h, 33, 44, 5, 15, BLUE if h else EDGE)
            self.line(P(x - 40, 519), P(x + 40, 519), TONES[i], 5)
            self.machine_detail(x, i)
            self.station_label(x, i)
            self.marker(("station", i), P(x, 512), 114, 114)

    def focus_point(self):
        h = self.h
        f = self.f
        focus = h.chosen
        if focus and focus[0] == "part":
            pid = focus[1]
            if pid in h.packed:
                focus = ("box", h.packed[pid])
            else:
                for i, group in enumerate(f.partial):
                    if pid in group:
                        focus = ("station", i)
        if focus and focus[0] == "box":
            b = f.boxes.get(focus[1])
            if b:
                if b.lane == 4 and b.place == "Quarantine":
                    return self.points.get(focus, self.points.get(("qc", 0)))
                if b.place.startswith("Shipped"):
                    return None
            elif any(v.id == focus[1] for v in f.empties):
                return self.points.get(("feed", 0))
        return self.points.get(focus)

    def advance(self):
        h = self.h
        f = self.f
        if h.tour.isChecked() and self.next_cut <= f.clock and f.permitted:
            keys = []
            if f.delivery_ms or f.delivery:
                keys.append(("truck", -1))
            if f.raw.job:
                keys.append(("crane", 0))
            if f.table:
                keys.append(("feed", 0))
            if h.queue:
                keys.append(("camera", 0))
            keys.extend(("part", a.id) for a in f.active)
            keys.extend(("car", c.id) for c in f.cars if c.task)
            if f.job:
                keys.append(("crane", 1))
            keys.extend(("truck", i) for i, t in enumerate(f.trucks) if t)
            candidates = [k for k in keys if k in self.points]
            if self.last_shot in candidates and len(candidates) > 1:
                candidates.remove(self.last_shot)
            k = candidates[self.turn % len(candidates)] if candidates else None
            self.turn += 1
            if k is not None:
                self.last_shot = h.chosen = k
                h.following = True
            else:
                h.chosen = None
                self.fit()
            self.next_cut = f.clock + 4000
        if h.following:
            pt = self.focus_point()
            if pt is not None:
                a = 0.12 if self.motion else 1.0
                self.center += (pt - self.center) * a
                self.zoom += (2.05 - self.zoom) * a
                self.clamp()
        self.update()

    def paintEvent(self, e):
        g = self.g = QPainter(self)
        try:
            self.render(g)
        finally:
            g.end()

    def render(self, g):
        h = self.h
        f = self.f
        dark = h.dark
        self.ink = "#ECF2FF" if dark else INK
        self.sub = "#B7CBE0" if dark else "#4F647D"
        self.badge = "#273748" if dark else "#FFFFFF"
        self.road_color = "#abbccd"
        self.stripe = "#687A90" if dark else "#F5F8FC"
        self.bay = "#cfdee8"
        self.hits = []
        self.points = {}
        self.labels = []
        g.setRenderHints(
            QPainter.Antialiasing
            | QPainter.TextAntialiasing
            | QPainter.SmoothPixmapTransform
        )
        g.fillRect(self.rect(), rgb("#151C28" if dark else "#EEF2F6"))
        g.setTransform(self.view())
        self.floor_plate()
        self.moving = self.transfers()
        self.rack(28, True)
        self.rack(421, False)
        for i in range(2):
            x = xy(DOCK[i])[0]
            y = 24 + i * 75
            self.block(x - 14, y + 15, 0, 29, 142 - y, 8, EDGE)
            for j in range(y + 20, 156, 9):
                self.block(x - 13, j, 8, 27, 4, 3, METAL)
            t = f.trucks[i]

            self.line(P(x, y + 15), P(974, y + 15), EDGE, 17)
            self.line(P(x, y + 15), P(974, y + 15), METAL, 11, True)
            self.truck(974, y, i)
            if t and t.belt:
                # Conveyor elbow and the actual next free truck slot. Finish
                # at the same coordinates and scale used by truck().
                j = len(t.cargo)
                u = min(1, t.progress / 780)
                end_x = 977 + (j % 6) * 18
                end_y = y + 2 + (j // 6) * 18
                corner = y + 10
                distance = 143 - corner + end_x - x + 12
                along = u * distance
                load = max(0, (u - 0.70) / 0.30)
                self.carton(
                    x - 12 + max(0, along - (143 - corner)),
                    max(corner, 143 - along) + (end_y - corner) * load,
                    12 + 14 * load,
                    t.belt,
                    24 - 8 * load,
                    15 + load,
                    17 - load,
                )
        self.truck(13, 290, -1)
        if f.dock and f.dock.id not in self.moving:
            self.carton(176, 292, 4, f.dock)

        self.road()
        self.feed_zone()
        self.sort()
        for box, pt in self.moving.values():
            self.carton(*pt, box)
        self.pad(960, 371, 0, 162, 101, self.bay)
        for i in range(max(0, len(f.reviewed) - 32), len(f.reviewed)):
            self.carton(*self.qc_slot(i), f.reviewed[i], 24, 15, 12)
        self.marker(("qc", 0), P(1040, 415), 166, 105)
        self.label(
            P(1040, 500),
            f"Quarantine    {len(f.reviewed)} boxes",
            self.ink,
            16,
            self.badge,
        )
        p = self.focus_point()
        if p:
            g.setBrush(Qt.NoBrush)
            g.setPen(QPen(rgb("#FEFEFF"), 5))
            g.drawEllipse(p, 28, 28)
            g.setPen(QPen(rgb(BLUE), 3))
            g.drawEllipse(p, 28, 28)
        self.finish_labels()
        g.resetTransform()
        if self.hasFocus():
            g.setPen(QPen(rgb(BLUE), 2))
            g.setBrush(Qt.NoBrush)
            g.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)


def __getattr__(name):
    if name == "Campus":
        from floor_art import ModelFloor

        return ModelFloor
    raise AttributeError(name)
