"""
PySide6 Industrial SCADA & 5-Station Animated Sorting Line HMI
Course: BSAS402 Programmable Logic Controllers
Integrates:
  1. Icarus Verilog full RGB565 NPU and verified trace cache
  2. FPGA margin decision simulation (MARGIN_TH = 11500 -> Lane 5 Reject)
  3. Offline Siemens S7-200 SMART (CPU ST20) Soft-Scan PLC Engine (I0.0-I1.3, Q0.0-Q0.7, T33/T34/T37-T44, C0-C5)
  4. Real-time 50 FPS animated 5-station conveyor & pneumatic cylinder visualization
  5. One-click high-DPI screenshot export (and --capture-stages automated batch capture)
"""
import argparse
import random
from rtl_runtime import RtlRunner
from operator_console import Console, Journal, cause
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QBrush, QPixmap, QImage
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QPushButton, QProgressBar, QTextBrowser, QFileDialog,
    QCheckBox, QFrame, QSizePolicy, QSplitter, QSpinBox,
)

from plc_st20_engine import SiemensST20Engine
from fpga_inputs import SimulatedSource

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model" / "cnn5_int8"
DATASET_DIR = ROOT / "dataset"
SHOTS_DIR = ROOT / "docs" / "screenshots"
SHOTS_DIR.mkdir(parents=True, exist_ok=True)

STATIONS = [
    {"id": 0, "name": "Nailong", "en": "nailong", "q": "Q0.1", "c": "C0", "t_win": (1.0, 1.5), "color": "#f4a261"},
    {"id": 1, "name": "Naiwa", "en": "naiwa", "q": "Q0.2", "c": "C1", "t_win": (2.0, 2.5), "color": "#2a9d8f"},
    {"id": 2, "name": "Naidan", "en": "naidan", "q": "Q0.3", "c": "C2", "t_win": (3.0, 3.5), "color": "#e9c46a"},
    {"id": 3, "name": "Naishu", "en": "naishu", "q": "Q0.4", "c": "C3", "t_win": (4.0, 4.5), "color": "#4ea8de"},
    {"id": 4, "name": "Reject/Inspection", "en": "non_target", "q": "Q0.5", "c": "C4", "t_win": (5.0, 5.5), "color": "#e63946"},
]


def load_fpga_int8_model():
    model = dict(np.load(MODEL_DIR / "integer_model.npz"))
    report = json.loads((MODEL_DIR / "evaluation_report.json").read_text("utf-8"))
    manifest = json.loads((MODEL_DIR / "golden_vectors" / "golden_manifest.json").read_text("utf-8"))
    return model, report, manifest


def preprocess_rgb565(path: Path, *, out=None):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        orig_copy = im.copy()
        w, h = im.size
        scale = 52.0 / max(w, h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (56, 56), (255, 255, 255))
        canvas.paste(resized, ((56 - nw) // 2, (56 - nh) // 2))
        arr = np.asarray(canvas, dtype=np.uint16)
        rg = ((arr[:, :, 0] >> 3) << 11) | ((arr[:, :, 1] >> 2) << 5)
        px16 = np.bitwise_or(rg, arr[:, :, 2] >> 3, out=out)
        return orig_copy, canvas, px16


def run_fpga_int8_inference(px16: np.ndarray, model: dict, margin_th: int = 11500):
    r = (px16 >> 11) & 31
    g = (px16 >> 5) & 63
    b = px16 & 31
    x = np.stack([(r << 2) | (r >> 3), (g << 1) | (g >> 5), (b << 2) | (b >> 3)], axis=0).astype(np.int32)
    for i, shift in enumerate(model["shifts"].tolist()):
        w = model[f"w{i}"].astype(np.int32)
        bi = model[f"b{i}"].astype(np.int32)
        win = sliding_window_view(x, (3, 3), axis=(1, 2))
        sums = np.einsum("cyxij,ocij->oyx", win, w, dtype=np.int32, optimize=False)
        x = ((sums + bi[:, None, None]) >> int(shift)).clip(0, 127).astype(np.int32)
        if i < 3:
            half = x.shape[1] // 2
            x = x[:, : 2 * half, : 2 * half].reshape(len(x), half, 2, half, 2).max(axis=(2, 4))
    scores = (model["wf"].astype(np.int32) @ x.ravel().astype(np.int32) + model["bf"].astype(np.int32)).astype(np.int32)
    order = np.argsort(-scores, kind="stable")
    raw_top1 = int(order[0])
    margin = int(scores[order[0]] - scores[order[1]])
    low_conf = (raw_top1 != 4) and (margin < margin_th)
    plc_code = 4 if low_conf else raw_top1
    return {
        "scores": [int(v) for v in scores],
        "raw_top1": raw_top1,
        "margin": margin,
        "low_conf_reject": low_conf,
        "plc_code": plc_code,
    }


def pil_to_qpixmap(img: Image.Image, size: int = 110) -> QPixmap:
    im = img.convert("RGBA").resize((size, size), Image.Resampling.BILINEAR)
    data = im.tobytes("raw", "RGBA")
    qim = QImage(data, im.width, im.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qim.copy())


class SortingLineCanvas(QWidget):
    """50 FPS animated 5-station industrial sorting line synchronized with Siemens ST20 PLC engine."""

    def __init__(self, plc: SiemensST20Engine, parent=None):
        super().__init__(parent)
        self.plc = plc
        self.setMinimumSize(680, 410)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.belt_offset = 0.0
        self.cyl_ext = [0.0] * 5  # 0.0 retracted .. 1.0 extended
        self.blink_phase = False

        # Active item animation state
        self.item_interrupted = False
        self.item_active = False
        self.item_pixmap: Optional[QPixmap] = None
        self.item_label = ""
        self.item_target_lane = 0
        self.item_low_conf = False
        self.item_x_norm = 0.0   # 0.0 (camera/photo) .. 1.0 (end of belt)
        self.item_y_drop = 0.0   # 0.0 (on belt) .. 1.0 (inside bin)
        self.item_pushed_lane: Optional[int] = None

    def spawn_item(self, pixmap: QPixmap, label: str, target_lane: int, low_conf: bool):
        self.item_interrupted = False
        self.item_active = True
        self.item_pixmap = pixmap
        self.item_label = label
        self.item_target_lane = target_lane
        self.item_low_conf = low_conf
        self.item_x_norm = 0.02
        self.item_y_drop = 0.0
        self.item_pushed_lane = None
        self.update()

    def clear_item(self):
        self.item_active = False
        self.item_pushed_lane = None
        self.item_y_drop = 0.0
        self.update()

    def step_animation(self, dt_s: float):
        self.blink_phase = (int(time.time() * 4) % 2) == 0

        # Scroll conveyor belt when Q0.0 is energized
        if self.plc.Q["Q0.0"]:
            self.belt_offset = (self.belt_offset + dt_s * 75.0) % 28.0

        # Smooth pneumatic cylinder extension/retraction driven directly by Q0.1..Q0.5!
        for i in range(5):
            q_on = self.plc.Q[f"Q0.{i+1}"]
            target = 1.0 if q_on else 0.0
            speed = 7.5 * dt_s
            if self.cyl_ext[i] < target:
                self.cyl_ext[i] = min(target, self.cyl_ext[i] + speed)
            else:
                self.cyl_ext[i] = max(target, self.cyl_ext[i] - speed)

        # Synchronize item position on belt with ST20 T37 elapsed time (0.0s .. 6.0s)!
        if self.item_active:
            lane = self.item_pushed_lane
            if self.plc.Q["Q0.7"] and self.item_y_drop < 1 and (lane is None or self.plc.C[lane].cv == self.start_count):
                self.item_interrupted = True
            if self.item_interrupted:
                self.update()
                return
            if lane is not None:
                if self.plc.C[lane].cv > self.start_count:
                    self.item_y_drop = 1.0
                elif self.plc.Q[f"Q0.{lane+1}"]:
                    self.item_y_drop = min(0.90, self.item_y_drop + dt_s * 1.9)
            elif self.plc.M["M0.1"]:
                # Map T37 elapsed time (0..6.0s) cleanly across stations at 1.25s, 2.25s, 3.25s, 4.25s, 5.25s
                t_sec = self.plc.T37.et_ms / 1000.0
                self.item_x_norm = min(0.96, 0.06 + (t_sec / 6.0) * 0.88)
                # If the target cylinder fires, push the item into that bin!
                for i in range(5):
                    if self.plc.Q[f"Q0.{i+1}"] and abs(t_sec - (i+1.25)) <= 0.26:
                        self.item_pushed_lane = i
                        self.start_count = self.plc.C[i].cv
                        break
            elif self.item_pushed_lane is None and self.plc.Q["Q0.0"] and self.item_x_norm > 0.85:
                self.item_active = False

        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()

        # Background panel
        p.fillRect(0, 0, W, H, QColor("#0f172a"))

        # Subtle industrial grid
        p.setPen(QPen(QColor("#1e293b"), 1))
        for gx in range(0, W, 32):
            p.drawLine(gx, 0, gx, H)
        for gy in range(0, H, 32):
            p.drawLine(0, gy, W, gy)

        # Coordinates
        belt_x1, belt_x2 = 34, W - 34
        belt_w = belt_x2 - belt_x1
        belt_y = int(H * 0.44)
        belt_h = 56
        station_fracs = [0.24, 0.39, 0.54, 0.69, 0.84]  # matches T37=1.25, 2.25, 3.25, 4.25, 5.25s!

        # 1. FPGA Vision Camera Gantry & Photoelectric Sensor at entry (left)
        cam_x = int(belt_x1 + belt_w * 0.08)
        p.setPen(QPen(QColor("#38bdf8"), 2))
        p.setBrush(QBrush(QColor("#1e293b")))
        p.drawRoundedRect(cam_x - 36, 18, 72, 46, 6, 6)
        p.setPen(QColor("#38bdf8"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(cam_x - 36, 20, 72, 22), Qt.AlignmentFlag.AlignCenter, "FPGA NPU")
        p.setPen(QColor("#cbd5e1"))
        p.setFont(QFont("Segoe UI", 7))
        p.drawText(QRectF(cam_x - 36, 40, 72, 20), Qt.AlignmentFlag.AlignCenter, "56×56 Vision")

        # Camera FOV cone
        p.setPen(QPen(QColor(56, 189, 248, 90), 1, Qt.PenStyle.DashLine))
        p.setBrush(QBrush(QColor(56, 189, 248, 22)))
        p.drawPolygon([QPointF(cam_x - 14, 64), QPointF(cam_x + 14, 64), QPointF(cam_x + 32, belt_y), QPointF(cam_x - 32, belt_y)])

        # Photoelectric sensor beam (I0.4)
        photo_on = self.plc.I["I0.4"]
        p.setPen(QPen(QColor("#ef4444" if photo_on else "#64748b"), 2, Qt.PenStyle.DotLine))
        p.drawLine(cam_x + 34, belt_y - 26, cam_x + 34, belt_y + belt_h + 10)
        p.setPen(QColor("#f87171" if photo_on else "#94a3b8"))
        p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        p.drawText(cam_x + 16, belt_y - 30, "Photoeye I0.4")

        # 2. Signal Tower (Top Right: Q0.6 Run Green / Q0.7 Fault Red)
        tx = W - 92
        p.setPen(QPen(QColor("#475569"), 1.5))
        p.setBrush(QBrush(QColor("#1e293b")))
        p.drawRoundedRect(tx, 14, 74, 76, 8, 8)
        run_on = self.plc.Q["Q0.6"]
        fault_on = self.plc.Q["Q0.7"]
        p.setBrush(QBrush(QColor("#22c55e" if run_on else "#14532d")))
        p.setPen(QPen(QColor("#86efac" if run_on else "#334155"), 1.5))
        p.drawEllipse(tx + 10, 24, 18, 18)
        p.setPen(QColor("#e2e8f0"))
        p.setFont(QFont("Segoe UI", 7.5))
        p.drawText(tx + 34, 37, "Q0.6 Run")

        red_col = "#ef4444" if (fault_on and self.blink_phase) else ("#b91c1c" if fault_on else "#450a0a")
        p.setBrush(QBrush(QColor(red_col)))
        p.setPen(QPen(QColor("#fca5a5" if fault_on else "#334155"), 1.5))
        p.drawEllipse(tx + 10, 52, 18, 18)
        p.setPen(QColor("#fca5a5" if fault_on else "#94a3b8"))
        p.drawText(tx + 34, 65, "Q0.7 Alarm")

        # 3. Main Conveyor Belt (Q0.0)
        grad = QLinearGradient(0, belt_y, 0, belt_y + belt_h)
        grad.setColorAt(0.0, QColor("#334155"))
        grad.setColorAt(0.5, QColor("#1e293b"))
        grad.setColorAt(1.0, QColor("#0f172a"))
        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor("#22c55e" if self.plc.Q["Q0.0"] else "#64748b"), 2.2))
        p.drawRoundedRect(belt_x1, belt_y, belt_w, belt_h, 12, 12)

        # Animated chevrons/stripes on belt
        p.setPen(QPen(QColor("#475569"), 2))
        sx = belt_x1 + 14 + int(self.belt_offset)
        while sx < belt_x2 - 14:
            p.drawLine(sx, belt_y + 8, sx + 8, belt_y + belt_h // 2)
            p.drawLine(sx + 8, belt_y + belt_h // 2, sx, belt_y + belt_h - 8)
            sx += 28

        # Belt motor badge
        p.setPen(QColor("#86efac" if self.plc.Q["Q0.0"] else "#94a3b8"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        motor_txt = "Conveyor Q0.0: RUN" if self.plc.Q["Q0.0"] else "Conveyor Q0.0: STOP"
        p.drawText(belt_x1 + 8, belt_y + belt_h + 18, motor_txt)

        # 4. Five Pneumatic Cylinders (above belt) & Five Sorting Bins (below belt)
        for i, st in enumerate(STATIONS):
            cx = int(belt_x1 + belt_w * station_fracs[i])
            col = QColor(st["color"])
            q_on = self.plc.Q[st["q"]]

            # Cylinder body above belt
            cyl_top = belt_y - 96
            p.setPen(QPen(col if q_on else QColor("#64748b"), 2))
            p.setBrush(QBrush(QColor("#1e293b")))
            p.drawRoundedRect(cx - 22, cyl_top, 44, 52, 5, 5)
            p.setPen(QColor("#f8fafc" if q_on else "#cbd5e1"))
            p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
            p.drawText(QRectF(cx - 22, cyl_top + 4, 44, 18), Qt.AlignmentFlag.AlignCenter, st["q"])
            p.setFont(QFont("Segoe UI", 6.8))
            p.setPen(col)
            p.drawText(QRectF(cx - 24, cyl_top + 24, 48, 22), Qt.AlignmentFlag.AlignCenter, f"{st['t_win'][0]}~{st['t_win'][1]}s")

            # Piston rod extending into belt when energized
            ext_px = int(self.cyl_ext[i] * 54)
            p.setPen(QPen(QColor("#cbd5e1"), 4))
            p.drawLine(cx, cyl_top + 52, cx, cyl_top + 58 + ext_px)
            p.setBrush(QBrush(col if q_on else QColor("#94a3b8")))
            p.setPen(QPen(QColor("#ffffff"), 1))
            p.drawRect(cx - 14, cyl_top + 58 + ext_px, 28, 7)

            # Sorting Bin below belt
            bin_top = belt_y + belt_h + 32
            bin_h = min(132, H - bin_top - 10)
            bin_w = min(102, int(belt_w * 0.14))
            cnt_obj = self.plc.C[i]
            full = cnt_obj.q
            border_c = QColor("#ef4444") if full else col
            p.setPen(QPen(border_c, 2.4 if (q_on or full) else 1.6))
            p.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 45 if q_on else 22)))
            p.drawRoundedRect(cx - bin_w // 2, bin_top, bin_w, bin_h, 8, 8)

            # Chute guide lines
            p.setPen(QPen(QColor("#475569"), 1.2, Qt.PenStyle.DashLine))
            p.drawLine(cx - 20, belt_y + belt_h, cx - bin_w // 2 + 8, bin_top)
            p.drawLine(cx + 20, belt_y + belt_h, cx + bin_w // 2 - 8, bin_top)

            # Bin text & live counter
            p.setPen(QColor("#f8fafc"))
            p.setFont(QFont("Segoe UI", 8.5, QFont.Weight.Bold))
            p.drawText(QRectF(cx - bin_w // 2, bin_top + 6, bin_w, 22), Qt.AlignmentFlag.AlignCenter, f"{i+1} bin:{st['name']}")
            p.setPen(QColor("#fde047" if full else "#e2e8f0"))
            p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            p.drawText(QRectF(cx - bin_w // 2, bin_top + 30, bin_w, 24), Qt.AlignmentFlag.AlignCenter, f"{st['c']}: {cnt_obj.cv}/{cnt_obj.pv}")
            if full:
                p.setPen(QColor("#f87171"))
                p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
                p.drawText(QRectF(cx - bin_w // 2, bin_top + 56, bin_w, 18), Qt.AlignmentFlag.AlignCenter, "Bin full/Exceeded!")

        # 5. Moving Item on Conveyor / Dropping into bottom half of Bin (unobstructed counter!)
        if self.item_active and self.item_pixmap is not None:
            bin_top = belt_y + belt_h + 32
            if self.item_pushed_lane is not None:
                ix = int(belt_x1 + belt_w * station_fracs[self.item_pushed_lane])
                target_y = bin_top + 84
                iy = int((belt_y + belt_h // 2) + self.item_y_drop * (target_y - (belt_y + belt_h // 2)))
            else:
                ix = int(belt_x1 + belt_w * self.item_x_norm)
                iy = belt_y + belt_h // 2

            box = 42
            ring_col = QColor("#ef4444" if self.item_low_conf else STATIONS[self.item_target_lane]["color"])
            p.setPen(QPen(ring_col, 2.5))
            p.setBrush(QBrush(QColor("#ffffff")))
            p.drawRoundedRect(ix - box // 2 - 2, iy - box // 2 - 2, box + 4, box + 4, 6, 6)
            p.drawPixmap(ix - box // 2, iy - box // 2, box, box, self.item_pixmap)

            # Only draw floating tag while traveling on belt (bin already shows label cleanly!)
            if self.item_interrupted:
                p.setPen(QColor("#fca5a5"))
                p.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                p.drawText(QRectF(0, H-38, W, 32), Qt.AlignmentFlag.AlignCenter, "Ejection unconfirmed  ·  Clear line and reset")
            elif self.item_pushed_lane is None:
                p.setPen(QColor("#fef08a" if self.item_low_conf else "#f8fafc"))
                p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
                p.drawText(ix - 38, iy - box // 2 - 7, self.item_label)


class LedBadge(QLabel):
    def __init__(self, text: str):
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(22)
        self.set_state(False)

    def set_state(self, on: bool, color_on: str = "#22c55e"):
        if on:
            self.setStyleSheet(
                f"background:{color_on}; color:#0f172a; font-weight:bold; border-radius:4px; font-size:11px; padding:1px 4px;"
            )
        else:
            self.setStyleSheet(
                "background:#1e293b; color:#64748b; border:1px solid #334155; border-radius:4px; font-size:11px; padding:1px 4px;"
            )


class SmartSortingMainWindow(QMainWindow):
    def __init__(self, automatic=False, database=":memory:"):
        super().__init__()
        self.setWindowTitle("Retired · Single-part · FPGA Vision inference + Siemens S7-200 SMART (CPU ST20) Sorting Monitor")
        self.resize(1420, 860)

        self.report = json.loads((MODEL_DIR / "evaluation_report.json").read_text("utf8"))
        self.manifest = json.loads((MODEL_DIR / "golden_vectors/golden_manifest.json").read_text("utf8"))
        self.rtl = RtlRunner(self, use_cache=True)  # Legacy single-item demo only.
        self.rtl.completed.connect(self._recognized)
        self.rtl.failed.connect(self._vision_error)
        self.waiting = None
        self.arrivals = []
        self.sample_paths = [r["rel_path"] for r in json.loads(
            (MODEL_DIR / "splits_5cls.json").read_text("utf8")) if r["split"] == "test"]
        self.margin_th = int(self.report["recommended_fpga_margin_th"])
        self.plc = SiemensST20Engine()

        self.source = SimulatedSource(self.plc)
        self.manual_choice = None
        self.journal = Journal(database)
        self.console = None
        self.auto_feed_enabled = automatic
        self.auto_feed_cooldown_ms = 0.0

        self._apply_qss()
        self._build_ui()

        # 50 Hz PLC scan & animation loop (20 ms cycle)
        self.sim_timer = QTimer(self)
        self.sim_timer.timeout.connect(self._on_tick)
        self.sim_timer.start(20)

        self.log("Upstream ready · Icarus Full network and verified waveforms · Threshold " + str(self.margin_th))
        self.log("PLC Scan engine configured for smart_sorting_st20.awl (CPU ST20: 12 DI / 8 DQ) Initialization complete. ")

    def _apply_qss(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0b1120; color: #e2e8f0; font-family: "Segoe UI"; }
            QGroupBox {
                border: 1px solid #334155; border-radius: 8px; margin-top: 10px;
                font-weight: bold; color: #38bdf8; padding: 8px; background-color: #111827;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton {
                background-color: #1e293b; color: #f1f5f9; border: 1px solid #475569;
                border-radius: 5px; padding: 5px 9px; font-size: 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
            QPushButton:pressed { background-color: #0284c7; }
            QProgressBar {
                border: 1px solid #334155; border-radius: 4px; text-align: center;
                background-color: #0f172a; color: #f8fafc; font-size: 11px; height: 18px;
            }
            QProgressBar::chunk { background-color: #0ea5e9; border-radius: 3px; }
            QTextBrowser {
                background-color: #0f172a; color: #94a3b8; border: 1px solid #334155;
                border-radius: 6px; font-family: "Consolas", "Segoe UI"; font-size: 11px;
            }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setSpacing(6)
        root_lay.setContentsMargins(8, 8, 8, 8)

        # Top header bar
        top_bar = QHBoxLayout()
        title = QLabel("🏭 FPGA INT8 Vision inference + Siemens S7-200 SMART (CPU ST20) 5 Station simulation")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #f8fafc;")
        self.status_pill = QLabel("● Standby (STOP)")
        self.status_pill.setStyleSheet("background:#334155; color:#e2e8f0; border-radius:10px; padding:4px 12px; font-weight:bold;")
        btn_shot = QPushButton("📸 Capture current view")
        btn_shot.setStyleSheet("background:#0369a1; border-color:#38bdf8;")
        btn_shot.clicked.connect(lambda: self.save_screenshot("manual_capture"))
        top_bar.addWidget(title)
        top_bar.addStretch()
        top_bar.addWidget(self.status_pill)
        dashboard = QPushButton("Production and diagnostics")
        dashboard.clicked.connect(self.show_console)
        top_bar.addWidget(dashboard)
        top_bar.addWidget(btn_shot)
        root_lay.addLayout(top_bar)

        # Main 3-column body
        body = QHBoxLayout()
        body.setSpacing(8)
        root_lay.addLayout(body, stretch=5)

        # === LEFT PANEL: FPGA Vision & INT8 CNN ===
        left_box = QGroupBox("FPGA Vision · Icarus RTL")
        left_box.setFixedWidth(315)
        left_lay = QVBoxLayout(left_box)
        left_lay.setSpacing(6)

        img_row = QHBoxLayout()
        self.lbl_orig_img = QLabel("Awaiting image")
        self.lbl_orig_img.setFixedSize(128, 128)
        self.lbl_orig_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orig_img.setStyleSheet("border:1px solid #475569; background:#0f172a; border-radius:6px;")
        self.lbl_fpga_img = QLabel("56×56 RGB565")
        self.lbl_fpga_img.setFixedSize(128, 128)
        self.lbl_fpga_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_fpga_img.setStyleSheet("border:1px solid #475569; background:#0f172a; border-radius:6px;")
        img_row.addWidget(self.lbl_orig_img)
        img_row.addWidget(self.lbl_fpga_img)
        left_lay.addLayout(img_row)

        # Quick test buttons for all 6 golden samples + custom file
        btn_grid = QGridLayout()
        btn_grid.setSpacing(4)
        quick_labels = [
            ("① Test Nailong", 0), ("② Test Naiwa", 1), ("③ Test Naidan", 2),
            ("④ Test Naishu", 3), ("⑤ Foreign object test", 4), ("⚠ Low-margin test", 5),
        ]
        for idx, (txt, m_idx) in enumerate(quick_labels):
            b = QPushButton(txt)
            if m_idx == 5:
                b.setStyleSheet("background:#7f1d1d; border-color:#f87171;")
            b.clicked.connect(lambda _=False, mi=m_idx: self.feed_golden_sample(mi))
            btn_grid.addWidget(b, idx // 2, idx % 2)
        left_lay.addLayout(btn_grid)

        row_custom = QHBoxLayout()
        btn_load = QPushButton("📂 Import image")
        btn_load.clicked.connect(self.feed_custom_image)
        self.chk_autofeed = QCheckBox("Random arrival")
        self.chk_autofeed.setChecked(self.auto_feed_enabled)
        self.chk_autofeed.setToolTip("Replay verified RTL frame, then process new images. Simulation may take minutes. ")
        self.chk_autofeed.toggled.connect(self._toggle_autofeed)
        row_custom.addWidget(btn_load)
        row_custom.addWidget(self.chk_autofeed)
        left_lay.addLayout(row_custom)

        # 5-class INT32 Score bars
        score_grp = QGroupBox("FC level 5 classes INT32 Scores")
        score_lay = QGridLayout(score_grp)
        score_lay.setSpacing(4)
        self.score_bars = []
        self.score_vals = []
        for i, st in enumerate(STATIONS):
            lbl = QLabel(f"{st['id']}:{st['name']}")
            lbl.setStyleSheet(f"color:{st['color']}; font-weight:bold; font-size:11px;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(13)
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {st['color']}; }}")
            val = QLabel("0")
            val.setFixedWidth(56)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setStyleSheet("font-family:Consolas; font-size:11px;")
            score_lay.addWidget(lbl, i, 0)
            score_lay.addWidget(bar, i, 1)
            score_lay.addWidget(val, i, 2)
            self.score_bars.append(bar)
            self.score_vals.append(val)
        left_lay.addWidget(score_grp)

        # FPGA Bridge Decision Box
        self.lbl_fpga_decision = QLabel("Awaiting trigger...")
        self.lbl_fpga_decision.setWordWrap(True)
        self.lbl_fpga_decision.setStyleSheet(
            "background:#0f172a; border:1px solid #334155; border-radius:6px; padding:6px; font-size:11.5px; color:#cbd5e1;"
        )
        left_lay.addWidget(self.lbl_fpga_decision)
        body.addWidget(left_box)

        # === CENTER PANEL: 5-Station Animated Conveyor & Cylinders ===
        center_box = QGroupBox("Single-part simulation  |  Station 5 · Rejects and low-margin inspection")
        center_lay = QVBoxLayout(center_box)
        self.canvas = SortingLineCanvas(self.plc)
        center_lay.addWidget(self.canvas)
        body.addWidget(center_box, stretch=1)

        # === RIGHT PANEL: Siemens S7-200 SMART ST20 Control & Live I/O ===
        right_box = QGroupBox("Siemens S7-200 SMART (CPU ST20) Controls and status")
        right_box.setFixedWidth(345)
        right_lay = QVBoxLayout(right_box)
        right_lay.setSpacing(6)

        # Control desk buttons
        ctrl_grid = QGridLayout()
        ctrl_grid.setSpacing(5)
        btn_start = QPushButton("▶ Start (I0.0)")
        btn_start.setStyleSheet("background:#15803d; border-color:#4ade80;")
        btn_start.clicked.connect(self.press_start)

        btn_stop = QPushButton("⏹ Stop (I0.1)")
        btn_stop.setStyleSheet("background:#b45309; border-color:#fbbf24;")
        btn_stop.clicked.connect(self.press_stop)

        self.btn_estop = QPushButton("🛑 E-Stop (I0.2)")
        self.btn_estop.setCheckable(True)
        self.btn_estop.setStyleSheet("background:#991b1b; border-color:#f87171;")
        self.btn_estop.toggled.connect(self.toggle_estop)

        btn_reset = QPushButton("🔄 Reset/Change bin (I0.3)")
        btn_reset.clicked.connect(self.press_reset)

        self.btn_manual = QPushButton("🔧 Mode: Auto (I1.2=0)")
        self.btn_manual.setCheckable(True)
        self.btn_manual.toggled.connect(self.toggle_manual_mode)

        self.btn_man_test = QPushButton("✋ Manual jog (I1.3)")
        self.btn_man_test.pressed.connect(lambda: self._set_input("I1.3", True))
        self.btn_man_test.released.connect(lambda: self._set_input("I1.3", False))

        ctrl_grid.addWidget(btn_start, 0, 0)
        ctrl_grid.addWidget(btn_stop, 0, 1)
        ctrl_grid.addWidget(self.btn_estop, 1, 0)
        ctrl_grid.addWidget(btn_reset, 1, 1)
        ctrl_grid.addWidget(self.btn_manual, 2, 0)
        ctrl_grid.addWidget(self.btn_man_test, 2, 1)
        right_lay.addLayout(ctrl_grid)

        # Fault injection & Demo PV row
        fault_row = QHBoxLayout()
        self.btn_hb_fault = QPushButton("Freeze heartbeat")
        self.btn_hb_fault.setCheckable(True)
        self.btn_hb_fault.setStyleSheet("QPushButton {background:#1e293b; border-color:#475569;}")
        self.btn_hb_fault.toggled.connect(self.toggle_hb_fault)
        lbl_pv = QLabel("Bin full PV:")
        self.spin_pv = QSpinBox()
        self.spin_pv.setRange(2, 100)
        self.spin_pv.setValue(self.plc.C[0].pv)
        self.spin_pv.valueChanged.connect(self._set_demo_pv)
        self.spin_pv.setToolTip("Change only at idle with empty bins, Actual AWL Fixed 50/10")
        fault_row.addWidget(self.btn_hb_fault)
        fault_row.addWidget(lbl_pv)
        fault_row.addWidget(self.spin_pv)
        right_lay.addLayout(fault_row)
        faults = QHBoxLayout()
        self.btn_drop = QPushButton("Drop incoming frames")
        self.btn_disconnect = QPushButton("Disconnected")
        for btn in (self.btn_drop,self.btn_disconnect):
            btn.setCheckable(True)
            btn.setStyleSheet("QPushButton:checked {background:#b91c1c; color:white;}")
            faults.addWidget(btn)
        self.btn_drop.toggled.connect(self._drop_changed)
        self.btn_disconnect.toggled.connect(self._link_changed)
        right_lay.addLayout(faults)
        self.line_status = QLabel("Checking heartbeat")
        self.line_status.setStyleSheet("color:#67e8f9; font-size:11px")
        right_lay.addWidget(self.line_status)

        # Live DI LEDs (12 points)
        di_grp = QGroupBox("Inputs PII (12 DI: I0.0 – I1.3)")
        di_grid = QGridLayout(di_grp)
        di_grid.setSpacing(3)
        di_names = [
            ("I0.0", "I0.0 Start"), ("I0.1", "I0.1 Stop"), ("I0.2", "I0.2 E-Stop"), ("I0.3", "I0.3 Reset"),
            ("I0.4", "I0.4 Photoeye"), ("I0.5", "I0.5 B0"), ("I0.6", "I0.6 B1"), ("I0.7", "I0.7 B2"),
            ("I1.0", "I1.0 Valid"), ("I1.1", "I1.1 Heartbeat"), ("I1.2", "I1.2 Manual"), ("I1.3", "I1.3 Jog"),
        ]
        self.di_leds = {}
        for idx, (addr, txt) in enumerate(di_names):
            led = LedBadge(txt)
            self.di_leds[addr] = led
            di_grid.addWidget(led, idx // 4, idx % 4)
        right_lay.addWidget(di_grp)

        # Live DQ LEDs (8 points)
        dq_grp = QGroupBox("Outputs PIQ (8 DQ: Q0.0 – Q0.7)")
        dq_grid = QGridLayout(dq_grp)
        dq_grid.setSpacing(3)
        dq_names = [
            ("Q0.0", "Q0.0 Belt"), ("Q0.1", "Q0.1 Nailong"), ("Q0.2", "Q0.2 Naiwa"), ("Q0.3", "Q0.3 Naidan"),
            ("Q0.4", "Q0.4 Naishu"), ("Q0.5", "Q0.5 Reject"), ("Q0.6", "Q0.6 Run lamp"), ("Q0.7", "Q0.7 Alarm"),
        ]
        self.dq_leds = {}
        for idx, (addr, txt) in enumerate(dq_names):
            led = LedBadge(txt)
            self.dq_leds[addr] = led
            dq_grid.addWidget(led, idx // 4, idx % 4)
        right_lay.addWidget(dq_grp)

        # Timers & Registers
        reg_grp = QGroupBox("PLC status (VB10 / T37 / T38-T39 / M)")
        reg_lay = QGridLayout(reg_grp)
        reg_lay.setSpacing(4)
        self.lbl_vb10 = QLabel("VB10 = -- | M0.0=0 M0.1=0 M0.2=0")
        self.lbl_vb10.setStyleSheet("font-family:Consolas; font-size:11.5px; color:#38bdf8; font-weight:bold;")
        reg_lay.addWidget(self.lbl_vb10, 0, 0, 1, 2)

        reg_lay.addWidget(QLabel("T37 Sequence:"), 1, 0)
        self.bar_t37 = QProgressBar()
        self.bar_t37.setRange(0, 60)
        self.bar_t37.setFormat("%v / 60 (×100ms)")
        reg_lay.addWidget(self.bar_t37, 1, 1)

        reg_lay.addWidget(QLabel("T38/39 Watchdog:"), 2, 0)
        self.bar_wd = QProgressBar()
        self.bar_wd.setRange(0, 30)
        self.bar_wd.setFormat("%v / 30 (×100ms)")
        self.bar_wd.setStyleSheet("QProgressBar::chunk { background-color: #f59e0b; }")
        reg_lay.addWidget(self.bar_wd, 2, 1)
        right_lay.addWidget(reg_grp)

        body.addWidget(right_box)

        # === BOTTOM PANEL: Live Log ===
        log_box = QGroupBox("FPGA ↔ Siemens S7-200 SMART Event log (Sim time)")
        log_box.setMaximumHeight(145)
        log_lay = QVBoxLayout(log_box)
        self.txt_log = QTextBrowser()
        self.txt_log.document().setMaximumBlockCount(1000)
        log_lay.addWidget(self.txt_log)
        root_lay.addWidget(log_box, stretch=1)

    def show_console(self):
        if self.console is None:
            self.console = Console(self)
        self.console.show()
        self.console.raise_()

    def log(self, msg: str):
        ts = f"{self.plc.elapsed_ms/1000:07.3f} s"
        self.txt_log.append(f"[{ts}] {msg}")

    def _set_demo_pv(self, v):
        if not self.plc.set_counter_presets(v, max(2, v // 5)):
            self.spin_pv.blockSignals(True)
            self.spin_pv.setValue(self.plc.C[0].pv)
            self.spin_pv.blockSignals(False)
            self.log("[Notice] Edit threshold only while idle with empty bins. ")

    def _scan_event(self):
        # Button actions update the input image without advancing simulated time.
        for event in self.source.tick(0):
            self.log(event)
        self._refresh_io_ui()

    def _set_input(self, addr, val):
        if addr == "I1.3" and val and (self.manual_choice is None or self.plc.VB12 != self.manual_choice or not self.source.link_up or not self.plc.M["M0.6"]):
            self.log("[Jog] Reselect in manual mode and check communications. ")
            return
        self.plc.I[addr] = val
        self._scan_event()

    def _pulse(self, addr):
        self._set_input(addr, True)
        self._set_input(addr, False)

    def press_start(self):
        if self.plc.I["I1.2"]:
            self.log("[Manual] Select a station and hold Jog. ")
            return
        if self.plc.M["M0.0"]:
            return
        self._pulse("I0.0")
        self.log("[Control] Auto started. " if self.plc.M["M0.5"] else "[Control] Start inhibited. Check mode, alarms and photoeye. ")

    def press_stop(self):
        self.chk_autofeed.setChecked(False)
        self._cancel_vision()
        self._pulse("I0.1")
        self.log("[Control] Stopped, Partial strokes excluded. ")

    def toggle_estop(self, checked: bool):
        self._set_input("I0.2", checked)
        if checked:
            self.chk_autofeed.setChecked(False)
        if checked:
            self.btn_estop.setText("E-stop latched (I0.2)")
            self.btn_estop.setStyleSheet("background:#dc2626; border:2px solid #fef08a; color:#ffffff;")
        else:
            self.btn_estop.setText("🛑 E-Stop (I0.2)")
            self.btn_estop.setStyleSheet("background:#991b1b; border-color:#f87171;")
            self.log("[Control panel] E-stop button I0.2 released, Click[Reset (I0.3)]Reset fault latch. ")

    def press_reset(self):
        if not self.plc.M["M0.2"]:
            self.log("[Notice] No alarm, Counts and part retained. ")
            return
        self._pulse("I0.3")
        if self.plc.M["M0.2"]:
            self.log("[Reset inhibited] Wait for stable heartbeat, Purge ACK and release of E-stop and Jog. ")
        else:
            self.canvas.clear_item()
            self.lbl_fpga_decision.setText("Line cleared, Previous scores retained. <br>Awaiting sample, No dispatch. ")
            self.chk_autofeed.setChecked(False)

    def toggle_manual_mode(self, checked: bool):
        self.chk_autofeed.setChecked(False)
        self.manual_choice = None
        self._cancel_vision()
        self._set_input("I1.2", checked)
        if checked:
            self.btn_manual.setText("🔧 Mode: Manual (I1.2=1)")
            self.btn_manual.setStyleSheet("background:#0369a1; border-color:#7dd3fc;")
            self.log("[Control panel] Manual mode (I1.2=1), Hold[Manual jog I1.3]to test selected cylinder. ")
        else:
            self.btn_manual.setText("🔧 Mode: Auto (I1.2=0)")
            self.btn_manual.setStyleSheet("")
            self.log("[Control panel] Auto mode (I1.2=0). ")

    def toggle_hb_fault(self, checked: bool):
        self.source.hb_enabled = not checked
        if checked:
            self.btn_hb_fault.setText("Heartbeat frozen")
            self.btn_hb_fault.setStyleSheet("background:#b91c1c; border-color:#fca5a5;")
            self.log("[Fault injection] Frozen FPGA Heartbeat I1.1, Waiting for PLC Watchdog T38/T39 Full 3.0s Link protection active...")
        else:
            self.btn_hb_fault.setText("Freeze heartbeat")
            self.btn_hb_fault.setStyleSheet("QPushButton {background:#1e293b; border-color:#475569;}")
            self.log("[Recovery] Restored FPGA Heartbeat clock I1.1. ")

    def _drop_changed(self, checked):
        self.source.drop_result = checked
        # Snapshot loss at feed time only. Never cut off an in-flight strobe or idle restore.
        self.log("[Simulate] Applies from next part, Sending current frame. " if checked else "[Simulate] Resume results. ")

    def _link_changed(self, checked):
        self.manual_choice = None
        self.plc.I["I1.3"] = False
        self.source.link_up = not checked
        self._scan_event()
        self.log("[Simulate] Heartbeat, Results and purge ACK offline. " if checked else "[Simulate] Link restored, Await heartbeat and purge ACK. ")

    def _toggle_autofeed(self, checked: bool):
        if checked and (not self.plc.hb_ok.q or self.plc.M["M0.2"] or self.plc.I["I1.2"]):
            self.chk_autofeed.setChecked(False)
            self.log("[Feeding] Wait for stable heartbeat, Reset alarm and select Auto. ")
            return
        self.auto_feed_enabled = checked
        if not checked and self.waiting and self.waiting[2]:
            self._cancel_vision()
        if checked and not self.plc.M["M0.0"]:
            self.press_start()

    def feed_golden_sample(self, manifest_idx: int):
        item = self.manifest[manifest_idx]
        img_path = DATASET_DIR / item["image_rel_path"]
        self.process_image(img_path, true_hint=item["cn_name"])

    def feed_custom_image(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select image (Nailong/Naiwa/Naidan/Naishu/Unknown object)", str(DATASET_DIR / "splits_10cls" / "test"),
            "Images (*.jpg *.jpeg *.png *.webp *.bmp)"
        )
        if fname:
            self.process_image(Path(fname), true_hint=Path(fname).stem)

    def process_image(self, img_path: Path, true_hint: str = "", upstream=False):
        if self.waiting:
            self.log("[Upstream] Running RTL, Wait for inference. ")
            return
        if self.plc.M["M0.2"] or self.plc.I["I0.2"]:
            self.log("[Feed inhibited] Alarm active. ")
            return
        if self.plc.M["M0.1"] or self.plc.T37.cv or self.source.busy or self.plc.I["I1.3"]:
            self.log("[Feed inhibited] Tracking or jogging, Target retained. ")
            return
        if not (self.plc.M["M0.5"] or self.plc.M["M0.6"]):
            self.log("[Standby] Press Start, or select Manual. ")
            return
        if not self.plc.hb_ok.q:
            self.log("[Waiting for] Heartbeat unstable. ")
            return
        try:
            orig_img, fpga_img, px16 = preprocess_rgb565(img_path)
        except (OSError, ValueError) as exc:
            self._vision_error(str(exc))
            return
        self.lbl_orig_img.setPixmap(pil_to_qpixmap(orig_img, 124))
        self.lbl_fpga_img.setPixmap(pil_to_qpixmap(fpga_img, 124))
        self.waiting = (orig_img, true_hint, upstream, time.monotonic(), img_path.stem)
        self.canvas.clear_item()
        for bar, val in zip(self.score_bars, self.score_vals):
            bar.setValue(0)
            val.setText("—")
        self.log(f"[Upstream] {img_path.name} Entered vision zone, Await full RTL result. ")
        try:
            self.rtl.submit(px16)
        except (OSError, ValueError, RuntimeError) as exc:
            self._vision_error(str(exc))

    def _cancel_vision(self):
        if self.waiting:
            self.waiting = None
            self.rtl.cancel()
            self.lbl_fpga_decision.setText("Request cancelled, Unreleased parts. ")
            self.log("[Upstream] Cancel inference, Discard pending result. ")

    def _vision_error(self, message):
        self._cancel_vision()
        self.press_stop()
        self.lbl_fpga_decision.setText("RTL Input or execution error, Feed stopped. ")
        self.journal.errors += 1
        self.journal.execute("INSERT INTO faults(session,t,code,reason,advice) VALUES(?,?,?,?,?)", (self.journal.session,self.plc.elapsed_ms,"E09","Vision error","Check image, RTL file and Icarus log"))
        self.log(f"[E09] {message}")

    def closeEvent(self, event):
        self.sim_timer.stop()
        self._cancel_vision()
        self.rtl.close()
        if self.console:
            self.console.close()
        self.journal.close()
        super().closeEvent(event)

    def _recognized(self, res):
        if not self.waiting:
            return
        orig_img, true_hint, _, _, sample_id = self.waiting
        self.waiting = None
        if (self.plc.M["M0.2"] or not self.plc.hb_ok.q or not self.source.link_up
                or not (self.plc.M["M0.5"] or self.plc.M["M0.6"]) or self.source.busy
                or self.plc.I["I1.3"] or self.plc.M["M0.1"] or self.plc.T37.cv):
            self.lbl_fpga_decision.setText("Interlock changed, Result discarded. ")
            self.log("[Upstream] Interlock changed, Unreleased parts. ")
            return
        self.log(f"[{res['origin']}] Bridge decision {res['time_ns']/1e6:.3f} ms (Sim)")
        # Update 5 score bars
        scores = res["scores"]
        s_min, s_max = min(scores), max(scores)
        span = max(1, s_max - s_min)
        for i, sc in enumerate(scores):
            self.score_bars[i].setValue(int(round((sc - s_min) * 100 / span)))
            self.score_vals[i].setText(f"{sc:+d}")

        raw_name = STATIONS[res["raw_top1"]]["name"]
        plc_code = res["plc_code"]
        lane_name = STATIONS[plc_code]["name"]
        q_addr = STATIONS[plc_code]["q"]

        missing = not self.source.link_up or self.source.drop_result
        if self.plc.M["M0.6"]:
            if not self.source.link_up:
                self.log("[Manual] Link down, Selection unavailable. ")
                self.lbl_fpga_decision.setText("Link down, No station selected. ")
                return
            dec_html = f"<b>Manual target {q_addr}</b><br>Code {plc_code:03b} · {lane_name}<br>Hold to jog, Release to stop, No count. "
        elif missing:
            dec_html = "<b style='color:#fbbf24;'>Not sent VALID</b><br>Local scores only, Station not locked. "
            self.log("[Communication] Photoeye edge, Result missing. ")
        elif res["raw_top1"] == 4:
            dec_html = (
                f"<b style='color:#fbbf24;'>Foreign object detected</b><br>"
                f"Original Top1: Foreign object | Margin {res['margin']}<br>"
                "Code 100 (4) → Q0.5 Reject/Inspection"
            )
            self.log(f"[Foreign object] Predicted class 4, Margin {res['margin']}, Route to S5. ")
        elif res["low_conf_reject"]:
            dec_html = (
                f"<b style='color:#f87171;'>⚠ FPGA Low margin, Send for inspection!</b><br>"
                f"Original Top1: {raw_name} | Δscore = <b>{res['margin']}</b> &lt; {self.margin_th}<br>"
                f"Override code: <b>{plc_code:03b} ({plc_code}) → {q_addr} ({lane_name})</b>"
            )
            self.log(f"[FPGA Reject] Sample({true_hint}) Original={raw_name} but Δscore={res['margin']} < {self.margin_th} -> Override to 100(4) Reject!")
        else:
            dec_html = (
                f"<b style='color:#4ade80;'>✔ Margin accepted</b><br>"
                f"Class: <b>{raw_name}</b> | Δscore = <b>{res['margin']}</b> ≥ {self.margin_th}<br>"
                f"FPGA Target code: <b>{plc_code:03b} ({plc_code}) → {q_addr} ({lane_name})</b>"
            )
            self.log(f"[FPGA Inference] Sample({true_hint}) -> Vision:{raw_name} (Δscore={res['margin']}) -> TX code {plc_code:03b} to ST20 (I0.5-I0.7)")

        self.lbl_fpga_decision.setText("<b>" + res["origin"] + "</b><br>" + dec_html)

        if self.plc.M["M0.6"]:
            self.source.code(plc_code)
            self._pulse("I0.0")  # PLC manual station confirmation, never starts the belt
            if self.plc.VB12 != plc_code:
                self.log("[Manual] PLC Selection unconfirmed, Reselect. ")
                return
            self.manual_choice = plc_code
            self.log(f"[Manual] Selected {q_addr}, Hold Jog to test, Tracking disabled. ")
            self._refresh_io_ui()
            return
        if not self.source.feed(plc_code, trace=res["trace"]):
            return
        self.journal.enter(self.plc, sample_id, dict(res, dropped=missing))
        tag = "Awaiting result" if missing else ("Low margin" if res["low_conf_reject"] else f"{lane_name}({q_addr})")
        self.canvas.spawn_item(pil_to_qpixmap(orig_img, 44), tag, plc_code, res["low_conf_reject"])

    def _on_tick(self):
        dt_ms = 20.0
        if self.waiting:
            elapsed = int(time.monotonic() - self.waiting[3])
            self.lbl_fpga_decision.setText(f"Inferring · {elapsed} s<br>full CNN RTL May take minutes<br>Awaiting release, Tracking pending")
        elif (self.auto_feed_enabled and self.plc.hb_ok.q and self.plc.M["M0.5"]
              and not self.plc.M["M0.1"] and not self.plc.T37.cv and not self.source.busy):
            self.auto_feed_cooldown_ms -= dt_ms
            if self.auto_feed_cooldown_ms <= 0:
                if not self.arrivals:
                    warm = [r for r in self.sample_paths if r in self.rtl.warm_paths]
                    cold = [r for r in self.sample_paths if r not in self.rtl.warm_paths]
                    random.shuffle(warm)
                    random.shuffle(cold)
                    self.arrivals = cold + warm
                path = DATASET_DIR / self.arrivals.pop()
                self.process_image(path, path.stem, upstream=True)
                self.auto_feed_cooldown_ms = random.randrange(400, 1501, 20)

        # 3. Interpret the project AWL for one simulated scan
        events = self.source.tick(dt_ms)
        for ev in events:
            self.log(ev)

        # 5. Update 50 FPS conveyor animation & UI LEDs
        self.canvas.step_animation(dt_ms / 1000.0)
        self._refresh_io_ui()

    def _refresh_io_ui(self):
        if self.plc.Q["Q0.7"] and self.journal.fault is None and not self.journal.error:
            code, reason, tip = cause(self.plc)
            self.log(f"[{code}] {reason} · {tip}")
        self.journal.observe(self.plc)
        if self.plc.Q["Q0.7"] or not self.plc.hb_ok.q:
            self._cancel_vision()
        hb = "Stable" if self.plc.hb_ok.q else f"Confirm {min(3,self.plc.hb_ok.cv)}/3"
        ready = self.plc.T40.q and self.plc.hb_ok.q and not self.plc.I["I0.2"] and not self.plc.I["I1.3"]
        state = ("Reset permitted" if ready else "Await purge ACK or fault clearance") if self.plc.M["M0.2"] else ("Tracking" if self.plc.M["M0.1"] else "Idle")
        if not self.source.link_up:
            hb = "Disconnected"
        elif not self.source.hb_enabled:
            hb = "Frozen"
        bus = sum(int(self.plc.I[f"I0.{5+i}"]) << i for i in range(3))
        if self.plc.Q["Q0.7"]:
            msg = "Await purge" if self.plc.I["I1.0"] else {6:"Purging", 7:"Purge ACK"}.get(bus,"Await purge")
        else:
            if self.plc.M["M0.7"]:
                msg = f"Verified → Q0.{self.plc.VB10+1}"
            elif self.plc.M["M7.0"]:
                msg = "Check complement" if self.plc.I["I1.0"] else "Await complement"
            else:
                msg = "Code buffered" if self.plc.I["I1.0"] else "No valid pulse"
        self.line_status.setText(f"Heartbeat {hb}  |  {state}\n Bus {bus:03b}  ·  {msg}")
        for addr, led in self.di_leds.items():
            col = "#ef4444" if addr == "I0.2" else ("#38bdf8" if addr in ("I0.5", "I0.6", "I0.7", "I1.0", "I1.1") else "#22c55e")
            led.set_state(self.plc.I[addr], col)
        for addr, led in self.dq_leds.items():
            col = "#ef4444" if addr in ("Q0.5", "Q0.7") else ("#facc15" if addr in ("Q0.1", "Q0.2", "Q0.3", "Q0.4") else "#22c55e")
            led.set_state(self.plc.Q[addr], col)

        vb_txt = str(self.plc.VB10) if self.plc.VB10 <= 4 else "--"
        self.lbl_vb10.setText(
            f"VB10={vb_txt} | M0.0={int(self.plc.M['M0.0'])} M0.1={int(self.plc.M['M0.1'])} "
            f"M0.2={int(self.plc.M['M0.2'])} M0.3={int(self.plc.M['M0.3'])}"
        )
        self.bar_t37.setValue(min(60, self.plc.T37.cv))
        self.bar_wd.setValue(min(30, max(self.plc.T38.cv, self.plc.T39.cv)))

        self.spin_pv.setEnabled(not self.plc.M["M0.0"] and not self.plc.M["M0.2"] and not any(c.cv for c in self.plc.C))
        if self.plc.VB12 == 255:
            self.manual_choice = None
        if self.plc.Q["Q0.7"]:
            reason = ("Disconnected" if self.plc.link_lost else "E-stop latched" if self.plc.I["I0.2"] else "Heartbeat timeout" if self.plc.M["M0.3"] else "Change full bin" if self.plc.M["M0.4"] else "Tracking fault" if self.plc.M["M3.6"] else "Await reset")
            self.status_pill.setText(f"● {reason} (Q0.7=1)")
            self.status_pill.setStyleSheet("background:#dc2626; color:#ffffff; border-radius:10px; padding:4px 12px; font-weight:bold;")
        elif self.plc.M["M0.6"]:
            self.status_pill.setText("● Manual mode (I1.2=1)")
            self.status_pill.setStyleSheet("background:#0284c7; color:#ffffff; border-radius:10px; padding:4px 12px; font-weight:bold;")
        elif self.plc.M["M0.5"]:
            self.status_pill.setText("● Auto running (Q0.0=1)")
            self.status_pill.setStyleSheet("background:#16a34a; color:#ffffff; border-radius:10px; padding:4px 12px; font-weight:bold;")
        else:
            self.status_pill.setText("● Standby (STOP)")
            self.status_pill.setStyleSheet("background:#334155; color:#e2e8f0; border-radius:10px; padding:4px 12px; font-weight:bold;")

    def save_screenshot(self, tag: str) -> Path:
        ts = datetime.now().strftime("%H%M%S")
        out = SHOTS_DIR / f"{tag}.png" if tag.startswith("stage") else SHOTS_DIR / f"{tag}_{ts}.png"
        image = QPixmap(self.size() * 1.5)
        image.setDevicePixelRatio(1.5)
        self.render(image)
        if not image.save(str(out)):
            raise OSError(f"Cannot save image {out}")
        if not tag.startswith("stage"):
            self.log(f"[Snapshot saved] {out}")
        return out

    def fast_forward_ms(self, total_ms: int):
        steps = total_ms // 20
        for _ in range(steps):
            self._on_tick()
        QApplication.processEvents()


def run_automated_stage_capture(win: SmartSortingMainWindow):
    """Automatically run 13 representative industrial scenarios and capture crisp report PNGs."""
    win.sim_timer.stop()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.show()
    QApplication.processEvents()

    win.fast_forward_ms(2100)  # Stage 4 freezes the high phase to exercise T38.
    # Stage 1: Nailong recognized -> T37=1.2s -> Cylinder 1 (Q0.1) extending & pushing!
    win.press_start()
    win.feed_golden_sample(0)  # Nailong
    win.fast_forward_ms(140)
    assert win.plc.VB11==0 and win.plc.VB10==255 and win.plc.I["I1.0"]
    win.save_screenshot("stage10_candidate")
    win.fast_forward_ms(240)
    assert win.plc.M["M7.0"] and win.plc.VB10==255 and win.plc.I["I1.0"]
    win.save_screenshot("stage11_inverse")
    win.fast_forward_ms(880)
    assert win.plc.Q["Q0.1"]
    win.save_screenshot("stage1_nailong_cyl1_Q01")

    # Let Nailong finish dropping into bin 1
    win.fast_forward_ms(4900)

    # Stage 2: Naiwa recognized -> T37=2.2s -> Cylinder 2 (Q0.2) extending & pushing!
    win.feed_golden_sample(1)  # Naiwa
    win.fast_forward_ms(2260)
    assert win.plc.Q["Q0.2"]
    win.save_screenshot("stage2_naiwa_cyl2_Q02")
    win.fast_forward_ms(3900)

    # Stage 3: Low-confidence ambiguous image -> FPGA MARGIN_TH rejection -> Cylinder 5 (Q0.5) Reject!
    win.feed_golden_sample(5)  # Ambiguous low-margin sample (margin=8846 < 11500)
    win.fast_forward_ms(5260)
    assert win.plc.Q["Q0.5"]
    win.save_screenshot("stage3_low_conf_fpga_reject_Q05")
    win.fast_forward_ms(1000)

    # Stage 4: FPGA Heartbeat freeze fault -> PLC T38/T39 3.0s Watchdog trips Q0.7 Alarm!
    win.btn_hb_fault.setChecked(True)
    win.fast_forward_ms(3200)
    assert win.plc.Q["Q0.7"] and win.plc.T38.q and not win.plc.T39.q
    win.save_screenshot("stage4_fpga_watchdog_fault_T38_Q07")

    # Recover & Stage 5: Reset then E-Stop Safety Interlock!
    win.btn_hb_fault.setChecked(False)
    win.fast_forward_ms(2780)
    win.press_reset()
    assert not win.plc.Q["Q0.7"]
    win.press_start()
    win.feed_golden_sample(2)  # Naidan moving on belt
    win.fast_forward_ms(3040)
    win.btn_estop.setChecked(True)
    win.fast_forward_ms(100)
    win.save_screenshot("stage5_estop_interlock_I02")

    assert win.plc.I["I0.2"] and win.plc.Q["Q0.7"]
    assert win.canvas.item_interrupted and win.plc.C[2].cv==0
    win.btn_estop.setChecked(False)
    win.fast_forward_ms(600)
    win.press_reset()
    win.btn_manual.setChecked(True)
    win.feed_golden_sample(3)
    win.btn_man_test.setDown(True)
    win.btn_man_test.pressed.emit()
    win.fast_forward_ms(300)
    assert win.plc.Q["Q0.4"] and not win.plc.Q["Q0.0"]
    win.save_screenshot("stage6_manual_Q04")
    win.btn_man_test.setDown(False)
    win.btn_man_test.released.emit()
    win.btn_manual.setChecked(False)
    win.btn_drop.setChecked(True)
    win.press_start()
    win.feed_golden_sample(0)
    win.fast_forward_ms(900)
    assert win.plc.Q["Q0.7"] and win.plc.M["M3.6"]
    win.save_screenshot("stage8_missing_result")
    win.btn_drop.setChecked(False)
    win.fast_forward_ms(600)
    win.press_reset()
    assert not win.plc.Q["Q0.7"]
    win.btn_disconnect.setChecked(True)
    win.fast_forward_ms(3100)
    assert win.plc.M["M0.3"] and not win.plc.T40.q
    win.save_screenshot("stage9_link_down")
    win.console = Console(win)
    win.console.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.console.show()
    QApplication.processEvents()
    for page, name in enumerate(("stage13_production", "stage14_faults")):
        win.console.tabs.setCurrentIndex(page)
        win.console.refresh()
        QApplication.processEvents()
        assert win.console.tables[page].rowCount() >= 3
        image = QPixmap(win.console.size() * 1.5)
        image.setDevicePixelRatio(1.5)
        win.console.render(image)
        if not image.save(str(SHOTS_DIR / f"{name}.png")):
            raise OSError("Capture failed")
    win.close()
    # Start the PV=5 demonstration in a new, empty simulation.
    demo = SmartSortingMainWindow()
    demo.sim_timer.stop()
    demo.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    demo.show()
    QApplication.processEvents()
    demo.fast_forward_ms(1600)
    demo.spin_pv.setValue(5)
    demo.press_start()
    for n in range(5):
        demo.feed_golden_sample(0)
        demo.fast_forward_ms(1480)
        assert demo.plc.Q["Q0.1"] and demo.plc.C[0].cv == n
        demo.fast_forward_ms(20)
        assert not demo.plc.Q["Q0.1"] and demo.plc.C[0].cv == n+1
        if n < 4:
            demo.fast_forward_ms(4700)
    assert demo.plc.Q["Q0.7"] and not demo.plc.Q["Q0.0"]
    demo.fast_forward_ms(300)
    demo.save_screenshot("stage7_binfull_PV5")
    demo.close()
    print("Verified 13 HMI stages:", SHOTS_DIR, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-stages", action="store_true", help="Auto-capture 13 stage screenshots for report and exit")
    args = parser.parse_args()

    if args.capture_stages and sys.platform == "win32":
        # Native Windows Qt fonts are required for the Chinese labels.
        import os
        os.environ["QT_QPA_PLATFORM"] = "windows"
    app = QApplication(sys.argv)
    db = ":memory:"
    if not args.capture_stages:
        (ROOT / "runtime").mkdir(exist_ok=True)
        db = ROOT / "runtime/sorting.sqlite3"
    win = SmartSortingMainWindow(automatic=not args.capture_stages, database=db)
    if args.capture_stages:
        run_automated_stage_capture(win)
        sys.exit(0)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
