# -*- coding: utf-8 -*-
"""Pixel Converter - Retro Pixel Art Generator (PyQt6 desktop app).

A desktop clone of https://pixel-converter.ameniwa.com/ with the same
conversion pipeline, palettes, FX and Win95 look.

Run:  python main.py
"""
from __future__ import annotations

import math
import random
import sys
from datetime import datetime

import numpy as np
from PIL import Image
from PyQt6.QtCore import (QRect, QSize, Qt, QTimer, pyqtSignal)
from PyQt6.QtGui import (QAction, QColor, QFont, QIcon, QImage, QKeySequence,
                         QPainter, QPixmap, QShortcut, QLinearGradient,
                         QPolygon)
from PyQt6.QtWidgets import (QApplication, QScrollArea, QButtonGroup, QCheckBox, QComboBox,
                             QColorDialog, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QLineEdit, QMainWindow, QMessageBox,
                             QPushButton, QSizePolicy, QSlider, QVBoxLayout,
                             QWidget)
from PyQt6.QtCore import QPoint

import core
from dithering import (CROSS_PATTERN_5X5, MATRIX_PRESETS, DitherMode,
                       DitherSettings, PaletteRamp, palette_endpoints,
                       process_1bit, process_palette_dither)
from matrix_io import MatrixLoadError, load_threshold_matrix
from matrix_editor import MatrixEditorDialog
from palettes import PALETTES, get_palette

APP_QSS = """
QMainWindow, QWidget#desktop { background: #008080; }
QFrame#panel {
    background: #c0c0c0;
    border-top: 2px solid #dfdfdf; border-left: 2px solid #dfdfdf;
    border-bottom: 2px solid #404040; border-right: 2px solid #404040;
}
QFrame#panelBody {
    background: #c0c0c0;
    border-top: 2px solid #ffffff; border-left: 2px solid #ffffff;
    border-bottom: 2px solid #808080; border-right: 2px solid #808080;
}
QLabel#titleBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #000080, stop:1 #1084d0);
    color: white; font-weight: bold; padding: 3px 6px;
}
QPushButton {
    background: #c0c0c0; color: black; padding: 4px 10px;
    border-top: 2px solid #ffffff; border-left: 2px solid #ffffff;
    border-bottom: 2px solid #404040; border-right: 2px solid #404040;
}
QPushButton:pressed, QPushButton:checked {
    border-top: 2px solid #404040; border-left: 2px solid #404040;
    border-bottom: 2px solid #ffffff; border-right: 2px solid #ffffff;
    background: #b8b8b8;
}
QPushButton:checked { font-weight: bold; }
QPushButton#download {
    background: #008000; color: white; font-weight: bold; padding: 8px;
}
QFrame#sunken {
    background: #404040;
    border-top: 2px solid #808080; border-left: 2px solid #808080;
    border-bottom: 2px solid #ffffff; border-right: 2px solid #ffffff;
}
QLineEdit, QComboBox {
    background: white; color: black; padding: 3px;
    border-top: 2px solid #808080; border-left: 2px solid #808080;
    border-bottom: 2px solid #ffffff; border-right: 2px solid #ffffff;
}
QComboBox QAbstractItemView {
    background: white; color: black;
    selection-background-color: #000080; selection-color: white;
    border: 1px solid #808080;
}
QSlider::groove:horizontal {
    height: 6px; background: #808080;
    border-top: 1px solid #404040; border-left: 1px solid #404040;
    border-bottom: 1px solid #ffffff; border-right: 1px solid #ffffff;
}
QSlider::handle:horizontal {
    width: 14px; height: 18px; margin: -7px 0; background: #c0c0c0;
    border-top: 2px solid #ffffff; border-left: 2px solid #ffffff;
    border-bottom: 2px solid #404040; border-right: 2px solid #404040;
}
QCheckBox { spacing: 6px; }
QFrame#taskbar {
    background: #c0c0c0;
    border-top: 2px solid #dfdfdf;
}
QLabel#badge {
    background: #000000; color: #00ff00; padding: 2px 8px;
    font-family: "Courier New";
}
"""

DIALOG_STYLE_NAMES = ["8bit风", "16bit风", "复古RPG", "Win95", "终端"]
NO_PALETTE = "原色（无调色板）"
DEFAULT_CUSTOM_MATRIX = MATRIX_PRESETS[0]
PROCESS_MODES = [
    ("彩色像素", None),
    ("Threshold / Quantize", DitherMode.THRESHOLD.value),
    ("Bayer 2×2", DitherMode.BAYER_2X2.value),
    ("Bayer 4×4", DitherMode.BAYER_4X4.value),
    ("Bayer 8×8", DitherMode.BAYER_8X8.value),
    ("Custom Matrix", DitherMode.ORDERED_CUSTOM.value),
    ("Cross 5×5（1-bit）", DitherMode.PATTERN.value),
]


def np_to_qpixmap(arr: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def _bevel_ring(p: QPainter, r: QRect, th: int, tl: str, br: str) -> None:
    p.fillRect(r.left(), r.top(), r.width(), th, QColor(tl))
    p.fillRect(r.left(), r.top(), th, r.height(), QColor(tl))
    p.fillRect(r.left(), r.bottom() - th + 1, r.width(), th, QColor(br))
    p.fillRect(r.right() - th + 1, r.top(), th, r.height(), QColor(br))


def draw_bevel(p: QPainter, r: QRect, th: int, raised: bool) -> None:
    """Win95 double bevel, like the site's Ie() helper."""
    half = max(1, th // 2)
    if raised:
        _bevel_ring(p, r, half, "#dfdfdf", "#000000")
        inner = r.adjusted(half, half, -half, -half)
        _bevel_ring(p, inner, th - half, "#ffffff", "#808080")
    else:
        _bevel_ring(p, r, half, "#000000", "#dfdfdf")
        inner = r.adjusted(half, half, -half, -half)
        _bevel_ring(p, inner, th - half, "#808080", "#ffffff")


def draw_dialog(p: QPainter, img_rect: QRect, scale: float, style: int,
                name: str, text: str, position: str, arrow_on: bool) -> None:
    """RPG style dialog box drawn over the image (preview & export)."""
    if not text and not name:
        return
    mx = max(4, round(img_rect.width() * 0.03))
    bh = max(round(img_rect.height() * 0.24), round(28 * scale))
    box = QRect(img_rect.left() + mx,
                (img_rect.top() + mx) if position == "上"
                else (img_rect.bottom() - mx - bh),
                img_rect.width() - 2 * mx, bh)
    bw = max(1, round(1.5 * scale))
    fs = max(9, round(8 * scale))
    pad = max(4, round(4 * scale))

    fill, border, fg = QColor(16, 16, 140), QColor("white"), QColor("white")
    font = QFont("Microsoft YaHei UI", fs)
    if style == 0:      # 8bit (DQ)
        p.fillRect(box, fill)
        p.setPen(border)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(2):
            p.drawRect(box.adjusted(i * bw, i * bw, -i * bw, -i * bw))
    elif style == 1:    # 16bit (FF)
        grad = QLinearGradient(0.0, float(box.top()), 0.0, float(box.bottom()))
        grad.setColorAt(0, QColor(24, 24, 96))
        grad.setColorAt(1, QColor(8, 8, 48))
        p.fillRect(box, grad)
        p.setPen(QColor(208, 176, 96))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(2):
            p.drawRect(box.adjusted(i * bw, i * bw, -i * bw, -i * bw))
        fg = QColor("white")
    elif style == 2:    # retro RPG
        p.fillRect(box, QColor(0, 0, 0))
        p.setPen(QColor("white"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
        p.drawRect(box.adjusted(3 * bw, 3 * bw, -3 * bw, -3 * bw))
        fg = QColor("white")
    elif style == 3:    # Win95
        p.fillRect(box, QColor("#c0c0c0"))
        draw_bevel(p, box, 2 * bw, raised=True)
        fg = QColor("black")
    else:               # terminal
        p.fillRect(box, QColor(0, 0, 0))
        p.setPen(QColor(51, 255, 51))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box)
        fg = QColor(51, 255, 51)
        font = QFont("Courier New", fs)

    # name tag
    if name:
        font.setBold(True)
        p.setFont(font)
        tw = p.fontMetrics().horizontalAdvance(name) + 2 * pad
        th = int(fs * 1.7)
        tag = QRect(box.left() + pad, box.top() - th // 2, tw, th)
        p.fillRect(tag, fill if style != 3 else QColor("#c0c0c0"))
        p.setPen(border if style != 3 else QColor("black"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(tag)
        p.setPen(fg)
        p.drawText(tag, Qt.AlignmentFlag.AlignCenter, name)
        font.setBold(False)

    p.setFont(font)
    p.setPen(fg)
    inner = box.adjusted(pad * 2, pad, -pad * 2, -pad)
    p.drawText(inner, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
               | Qt.TextFlag.TextWordWrap, text)

    if arrow_on:
        s = max(4, round(3 * scale))
        cx, cy = box.right() - pad - s, box.bottom() - pad - s // 2
        tri = QPolygon([QPoint(cx - s, cy - s // 2), QPoint(cx + s, cy - s // 2),
                        QPoint(cx, cy + s // 2)])
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(tri)


class PreviewArea(QWidget):
    """Drop / click target showing the converted image + dialog overlay."""
    open_requested = pyqtSignal()
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(430, 430)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.pixmap: QPixmap | None = None
        self.dialog_cfg: dict | None = None
        self.arrow_on = True
        self._checker = self._make_checker()

    @staticmethod
    def _make_checker() -> QPixmap:
        pm = QPixmap(16, 16)
        pm.fill(QColor("#ffffff"))
        qp = QPainter(pm)
        qp.fillRect(0, 0, 8, 8, QColor("#c8c8c8"))
        qp.fillRect(8, 8, 8, 8, QColor("#c8c8c8"))
        qp.end()
        return pm

    def _target_rect(self) -> QRect:
        if not self.pixmap:
            return self.rect().adjusted(8, 8, -8, -8)
        pw, ph = self.pixmap.width(), self.pixmap.height()
        s = min((self.width() - 16) / pw, (self.height() - 16) / ph)
        w, h = max(1, int(pw * s)), max(1, int(ph * s))
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#202020"))
        if not self.pixmap:
            p.setPen(QColor("#aaaaaa"))
            p.setFont(QFont("Microsoft YaHei UI", 13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "拖放图片到这里\n或点击选择文件\n（也支持 Ctrl+V 粘贴）")
            p.end()
            return
        r = self._target_rect()
        p.drawTiledPixmap(r, self._checker)
        scaled = self.pixmap.scaled(r.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                    Qt.TransformationMode.FastTransformation)
        p.drawPixmap(r, scaled)
        if self.dialog_cfg and self.dialog_cfg.get("enabled"):
            scale = r.width() / max(1, self.pixmap.width())
            draw_dialog(p, r, scale * 3, self.dialog_cfg["style"],
                        self.dialog_cfg["name"], self.dialog_cfg["text"],
                        self.dialog_cfg["position"], self.arrow_on)
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.open_requested.emit()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path:
                self.file_dropped.emit(path)
                break


class Panel(QFrame):
    """Win95-style floating window: title bar + body."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)
        outer.setSpacing(0)
        body = QFrame()
        body.setObjectName("panelBody")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(2, 2, 2, 2)
        bl.setSpacing(6)
        bar = QLabel(title)
        bar.setObjectName("titleBar")
        bl.addWidget(bar)
        self.body_layout = bl
        outer.addWidget(body)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pixel Converter - Retro Pixel Art Generator")
        self.resize(1180, 820)

        self.src_image: Image.Image | None = None
        self.base: np.ndarray | None = None
        self.frame = 0
        self.rnd = random.Random()

        self.pixel_size = 3
        self.palette_name = "Sora"
        self.dither_mode: DitherMode | None = None
        self.bit_threshold = 50
        self.bit_gamma = 100
        self.bit_strength = 100
        self.bit_invert = False
        self.bit_output_levels: int | None = 2
        self.active_output_color_count = 2
        self.bit_palette_name: str | None = None
        self.bit_custom_dark_color = (0, 0, 0)
        self.bit_custom_light_color = (255, 255, 255)
        self.bit_dark_color = (0, 0, 0)
        self.bit_light_color = (255, 255, 255)
        self.custom_matrix = DEFAULT_CUSTOM_MATRIX
        self.loaded_custom_matrix = None
        self.brightness = 0
        self.contrast = 0
        self.saturation = 0          # slider -100..100 -> 1 + v/100
        self.dither = 0              # slider 0..100 -> v/100
        self.erode_k = 0
        self.fx = {"glitch": False, "crt": False, "cycle": False,
                   "ghost": False, "dither": False}
        self.dlg_enabled = False
        self.dlg_name = ""
        self.dlg_text = ""
        self.dlg_style = 0
        self.crt_spacing = 2
        self.crt_width = 1
        self.crt_shift = 1
        self.dlg_position = "下"

        self._build_ui()

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self._recompute)

        self.fx_timer = QTimer(self)
        self.fx_timer.timeout.connect(self._tick)
        self.fx_timer.start(120)  # site animates at 120 ms per frame

        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self._update_clock)
        self.clock_timer.start(1000)
        self._update_clock()

        QShortcut(QKeySequence.StandardKey.Paste, self, self._paste)

    # ------------------------------------------------------------ UI building

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("desktop")
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 0)
        root.setSpacing(8)

        desktop = QWidget()
        desktop.setObjectName("desktop")
        grid = QGridLayout(desktop)
        self.desktop_grid = grid
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)

        # --- Pixel.exe panel (size / adjust / fx)
        px = Panel("Pixel.exe")
        bl = px.body_layout
        bl.setSpacing(3)
        bl.addWidget(QLabel("SIZE"))
        size_row = QHBoxLayout()
        self.size_group = QButtonGroup(self)
        for n in (1, 2, 3, 4, 5):
            b = QPushButton(f"{n}px")
            b.setCheckable(True)
            b.setChecked(n == self.pixel_size)
            b.clicked.connect(lambda _=False, v=n: self._set_size(v))
            self.size_group.addButton(b)
            size_row.addWidget(b)
        bl.addLayout(size_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("MODE"))
        self.mode_combo = QComboBox()
        for label, value in PROCESS_MODES:
            self.mode_combo.addItem(label, value)
        self.mode_combo.currentIndexChanged.connect(self._set_processing_mode)
        mode_row.addWidget(self.mode_combo, 1)
        bl.addLayout(mode_row)

        self.adjust_btn = QPushButton("ADJUST  ▾")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setChecked(True)
        self.adjust_btn.toggled.connect(self._toggle_adjust)
        bl.addWidget(self.adjust_btn)

        self.adjust_body = QWidget()
        al = QVBoxLayout(self.adjust_body)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(4)
        self.brightness_slider = self._slider(
            al, "亮度", -100, 100, 0, self._set_brightness)
        self.contrast_slider = self._slider(
            al, "对比度", -100, 100, 0, self._set_contrast)
        self.saturation_slider = self._slider(
            al, "饱和度", -100, 100, 0, self._set_saturation)
        self.palette_dither_slider = self._slider(
            al, "抖动", 0, 100, 0, self._set_dither)
        self.erode_slider = self._slider(
            al, "侵蚀", 0, 10, 0, self._set_erode)

        self.bit_body = QWidget()
        bit_layout = QVBoxLayout(self.bit_body)
        bit_layout.setContentsMargins(0, 4, 0, 0)
        bit_layout.setSpacing(2)
        bit_layout.addWidget(QLabel("DITHER / QUANTIZE"))
        self.bit_threshold_slider = self._slider(
            bit_layout, "阈值", 0, 100, self.bit_threshold,
            self._set_bit_threshold, lambda v: f"{v / 100:.2f}")
        self.bit_gamma_slider = self._slider(
            bit_layout, "Gamma", 25, 300, self.bit_gamma,
            self._set_bit_gamma, lambda v: f"{v / 100:.2f}")
        self.bit_strength_slider = self._slider(
            bit_layout, "强度", 0, 100, self.bit_strength,
            self._set_bit_strength, lambda v: f"{v / 100:.2f}")
        self.bit_invert_check = QCheckBox("反相（黑 ↔ 白）")
        self.bit_invert_check.toggled.connect(self._set_bit_invert)
        bit_layout.addWidget(self.bit_invert_check)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("双色来源"))
        self.bit_palette_combo = QComboBox()
        self.bit_palette_combo.addItem("自定义双色", None)
        for name, _colors in PALETTES:
            self.bit_palette_combo.addItem(name, name)
        self.bit_palette_combo.currentIndexChanged.connect(
            self._set_bit_palette)
        source_row.addWidget(self.bit_palette_combo, 1)
        bit_layout.addLayout(source_row)

        levels_row = QHBoxLayout()
        levels_row.addWidget(QLabel("输出色阶"))
        self.output_levels_combo = QComboBox()
        self.output_levels_combo.addItem("2 色（1-bit）", 2)
        self.output_levels_combo.addItem("4 色", 4)
        self.output_levels_combo.addItem("8 色", 8)
        self.output_levels_combo.addItem("完整调色板", "all")
        self.output_levels_combo.currentIndexChanged.connect(
            self._set_output_levels)
        self.output_levels_combo.setEnabled(False)
        levels_row.addWidget(self.output_levels_combo, 1)
        bit_layout.addLayout(levels_row)

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("端点色"))
        self.bit_dark_btn = QPushButton()
        self.bit_dark_btn.clicked.connect(
            lambda: self._choose_bit_color("dark"))
        color_row.addWidget(self.bit_dark_btn, 1)
        self.bit_light_btn = QPushButton()
        self.bit_light_btn.clicked.connect(
            lambda: self._choose_bit_color("light"))
        color_row.addWidget(self.bit_light_btn, 1)
        bit_layout.addLayout(color_row)
        self._refresh_bit_color_buttons()

        self.matrix_body = QWidget()
        matrix_layout = QVBoxLayout(self.matrix_body)
        matrix_layout.setContentsMargins(0, 0, 0, 0)
        matrix_layout.setSpacing(2)
        self.matrix_preset_combo = QComboBox()
        for index, matrix in enumerate(MATRIX_PRESETS):
            self.matrix_preset_combo.addItem(matrix.name, index)
        self.matrix_preset_combo.currentIndexChanged.connect(
            self._set_matrix_preset)
        matrix_layout.addWidget(self.matrix_preset_combo)
        matrix_info_row = QHBoxLayout()
        self.matrix_name_label = QLabel()
        self.matrix_name_label.setWordWrap(True)
        matrix_info_row.addWidget(self.matrix_name_label, 1)
        self.matrix_edit_btn = QPushButton("编辑…")
        self.matrix_edit_btn.clicked.connect(self._open_matrix_editor)
        matrix_info_row.addWidget(self.matrix_edit_btn)
        self.matrix_load_btn = QPushButton("加载…")
        self.matrix_load_btn.clicked.connect(self._load_custom_matrix)
        matrix_info_row.addWidget(self.matrix_load_btn)
        matrix_layout.addLayout(matrix_info_row)
        self._refresh_custom_matrix_label()
        self.matrix_body.setVisible(False)
        bit_layout.addWidget(self.matrix_body)
        self.bit_body.setVisible(False)
        al.addWidget(self.bit_body)
        bl.addWidget(self.adjust_body)

        bl.addWidget(QLabel("FX"))
        fx_grid = QGridLayout()
        fx_items = [("故障", "glitch"), ("CRT", "crt"), ("色循环", "cycle"),
                    ("残影", "ghost"), ("抖动", "dither")]
        for i, (label, key) in enumerate(fx_items):
            b = QPushButton(label)
            b.setCheckable(True)
            b.toggled.connect(lambda on, k=key: self._set_fx(k, on))
            fx_grid.addWidget(b, i // 3, i % 3)
        bl.addLayout(fx_grid)
        bl.addWidget(QLabel("CRT"))
        crtr = QHBoxLayout()
        l1 = QLabel("间距"); l1.setFixedWidth(36); crtr.addWidget(l1)
        s1 = QSlider(Qt.Orientation.Horizontal); s1.setRange(1, 10); s1.setValue(self.crt_spacing); s1.valueChanged.connect(self._set_crt_spacing); crtr.addWidget(s1, 1)
        vl1 = QLabel(str(self.crt_spacing)); vl1.setFixedWidth(28); vl1.setAlignment(Qt.AlignmentFlag.AlignRight); s1.valueChanged.connect(lambda v, l=vl1: l.setText(str(v))); crtr.addWidget(vl1)
        l2 = QLabel("线宽"); l2.setFixedWidth(36); crtr.addWidget(l2)
        s2 = QSlider(Qt.Orientation.Horizontal); s2.setRange(1, 10); s2.setValue(self.crt_width); s2.valueChanged.connect(self._set_crt_width); crtr.addWidget(s2, 1)
        vl2 = QLabel(str(self.crt_width)); vl2.setFixedWidth(28); vl2.setAlignment(Qt.AlignmentFlag.AlignRight); s2.valueChanged.connect(lambda v, l=vl2: l.setText(str(v))); crtr.addWidget(vl2)
        l3 = QLabel("色偏"); l3.setFixedWidth(36); crtr.addWidget(l3)
        s3 = QSlider(Qt.Orientation.Horizontal); s3.setRange(0, 20); s3.setValue(self.crt_shift); s3.valueChanged.connect(self._set_crt_shift); crtr.addWidget(s3, 1)
        vl3 = QLabel(str(self.crt_shift)); vl3.setFixedWidth(28); vl3.setAlignment(Qt.AlignmentFlag.AlignRight); s3.valueChanged.connect(lambda v, l=vl3: l.setText(str(v))); crtr.addWidget(vl3)
        bl.addLayout(crtr)
        grid.addWidget(px, 0, 0)

        # --- palette panel
        pal = Panel("调色板")
        self.palette_panel = pal
        pl = pal.body_layout
        pal_grid = QGridLayout()
        self.pal_group = QButtonGroup(self)
        original_btn = QPushButton(NO_PALETTE)
        original_btn.setCheckable(True)
        original_btn.setChecked(self.palette_name == NO_PALETTE)
        original_btn.setIcon(QIcon(self._palette_icon([
            (220, 48, 48), (240, 152, 48), (236, 220, 56),
            (64, 184, 88), (48, 144, 220), (132, 80, 200),
        ])))
        original_btn.setIconSize(QSize(72, 12))
        original_btn.setStyleSheet("text-align: left; padding-left: 6px;")
        original_btn.clicked.connect(
            lambda _=False: self._set_palette(NO_PALETTE))
        self.pal_group.addButton(original_btn)
        pal_grid.addWidget(original_btn, 0, 0, 1, 2)
        for i, (name, colors) in enumerate(PALETTES):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setChecked(name == self.palette_name)
            b.setIcon(QIcon(self._palette_icon(colors)))
            b.setIconSize(QSize(72, 12))
            b.setStyleSheet("text-align: left; padding-left: 6px;")
            b.clicked.connect(lambda _=False, n=name: self._set_palette(n))
            self.pal_group.addButton(b)
            pal_grid.addWidget(b, i // 2 + 1, i % 2)
        ps = QScrollArea(); ps.setWidgetResizable(True); ps.setFixedHeight(170); pw = QWidget(); pw.setLayout(pal_grid); ps.setWidget(pw); pl.addWidget(ps)
        grid.addWidget(pal, 1, 0)

        # --- dialog panel
        dlg = Panel("对话框")
        self.dialog_panel = dlg
        dl = dlg.body_layout
        self.dlg_check = QCheckBox("ON / OFF")
        self.dlg_check.toggled.connect(self._set_dlg_enabled)
        dl.addWidget(self.dlg_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("NAME"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("角色名（可选）")
        self.name_edit.textChanged.connect(self._set_dlg_name)
        row.addWidget(self.name_edit)
        dl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("TEXT"))
        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("输入台词...")
        self.text_edit.textChanged.connect(self._set_dlg_text)
        row.addWidget(self.text_edit)
        dl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("STYLE"))
        self.style_combo = QComboBox()
        self.style_combo.addItems(DIALOG_STYLE_NAMES)
        self.style_combo.currentIndexChanged.connect(self._set_dlg_style)
        row.addWidget(self.style_combo)
        row.addWidget(QLabel("POSITION"))
        self.pos_combo = QComboBox()
        self.pos_combo.addItems(["下", "上"])
        self.pos_combo.currentTextChanged.connect(self._set_dlg_position)
        row.addWidget(self.pos_combo)
        dl.addLayout(row)
        grid.addWidget(dlg, 2, 0)

        # --- preview panel
        prev = Panel("预览")
        self.preview_panel = prev
        vl = prev.body_layout
        self.preview = PreviewArea()
        self.preview.open_requested.connect(self._open_file)
        self.preview.file_dropped.connect(self._load_path)
        vl.addWidget(self.preview, 1)
        bottom = QHBoxLayout()
        self.badge = QLabel("3px / Sora")
        self.badge.setObjectName("badge")
        bottom.addWidget(self.badge)
        bottom.addStretch(1)
        self.dl_btn = QPushButton("▼ DOWNLOAD PNG")
        self.dl_btn.setObjectName("download")
        self.dl_btn.clicked.connect(self._export)
        bottom.addWidget(self.dl_btn)
        self.raw_btn = QPushButton("▼ PNG (无框)")
        self.raw_btn.setObjectName("download")
        self.raw_btn.setStyleSheet("background: #0060a0;")
        self.raw_btn.clicked.connect(self._export_raw)
        bottom.addWidget(self.raw_btn)
        vl.addLayout(bottom)
        grid.addWidget(prev, 0, 1, 3, 1)
        grid.setColumnStretch(1, 1)

        root.addWidget(desktop, 1)

        # --- taskbar
        taskbar = QFrame()
        taskbar.setObjectName("taskbar")
        tl = QHBoxLayout(taskbar)
        tl.setContentsMargins(6, 4, 6, 4)
        start = QPushButton("⊞ 开始")
        start.clicked.connect(self._about)
        tl.addWidget(start)
        tl.addStretch(1)
        self.clock = QLabel()
        self.clock.setObjectName("badge")
        tl.addWidget(self.clock)
        root.addWidget(taskbar)

        self.setCentralWidget(central)

    def _slider(self, layout, label, lo, hi, val, slot, display=None):
        display = display or str
        row = QHBoxLayout()
        lab = QLabel(label)
        lab.setFixedWidth(46)
        row.addWidget(lab)
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        row.addWidget(s, 1)
        val_lab = QLabel(display(val))
        val_lab.setFixedWidth(34)
        val_lab.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(val_lab)
        s.valueChanged.connect(
            lambda v, vl=val_lab, fmt=display: vl.setText(fmt(v)))
        s.valueChanged.connect(slot)
        layout.addLayout(row)
        return s

    @staticmethod
    def _palette_icon(colors) -> QPixmap:
        n = min(8, len(colors))
        pm = QPixmap(72, 12)
        pm.fill(Qt.GlobalColor.black)
        p = QPainter(pm)
        w = 72 / n
        for i in range(n):
            p.fillRect(int(i * w), 0, int(w) + 1, 12, QColor(*colors[i]))
        p.end()
        return pm

    # ------------------------------------------------------------ param setters

    def _set_size(self, v):
        self.pixel_size = v
        self._schedule()

    def _set_palette(self, name):
        self.palette_name = name
        self._schedule()

    def _set_processing_mode(self, index):
        value = self.mode_combo.itemData(index)
        self.dither_mode = DitherMode(value) if value else None
        one_bit = self.dither_mode is not None
        self.bit_body.setVisible(one_bit)
        self.matrix_body.setVisible(
            self.dither_mode == DitherMode.ORDERED_CUSTOM)
        self._refresh_output_level_state()
        self.saturation_slider.setEnabled(not one_bit)
        self.palette_dither_slider.setEnabled(not one_bit)
        self.erode_slider.setEnabled(not one_bit)
        self.palette_panel.setVisible(not one_bit)
        self.desktop_grid.removeWidget(self.dialog_panel)
        self.desktop_grid.removeWidget(self.preview_panel)
        if one_bit:
            self.desktop_grid.addWidget(self.dialog_panel, 1, 0)
            self.desktop_grid.addWidget(self.preview_panel, 0, 1, 2, 1)
        else:
            self.desktop_grid.addWidget(self.dialog_panel, 2, 0)
            self.desktop_grid.addWidget(self.preview_panel, 0, 1, 3, 1)
        self._schedule()

    def _active_palette(self):
        if self.dither_mode is not None or self.palette_name == NO_PALETTE:
            return None
        return get_palette(self.palette_name)

    def _set_brightness(self, v):
        self.brightness = v
        self._schedule()

    def _set_contrast(self, v):
        self.contrast = v
        self._schedule()

    def _set_saturation(self, v):
        self.saturation = v
        self._schedule()

    def _set_dither(self, v):
        self.dither = v
        self._schedule()

    def _set_erode(self, v):
        self.erode_k = v
        self._schedule()

    def _set_bit_threshold(self, v):
        self.bit_threshold = v
        self._schedule()

    def _set_bit_gamma(self, v):
        self.bit_gamma = v
        self._schedule()

    def _set_bit_strength(self, v):
        self.bit_strength = v
        self._schedule()

    def _set_bit_invert(self, on):
        self.bit_invert = on
        self._schedule()

    @staticmethod
    def _color_hex(color):
        return "#%02X%02X%02X" % color

    def _refresh_bit_color_buttons(self):
        for button, label, color in (
                (self.bit_dark_btn, "深", self.bit_dark_color),
                (self.bit_light_btn, "浅", self.bit_light_color)):
            bg = self._color_hex(color)
            luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            fg = "#ffffff" if luminance < 128 else "#000000"
            button.setText(f"{label} {bg}")
            button.setStyleSheet(f"background: {bg}; color: {fg};")

    def _set_bit_palette(self, index):
        self.bit_palette_name = self.bit_palette_combo.itemData(index)
        if self.bit_palette_name is None:
            self.bit_dark_color = self.bit_custom_dark_color
            self.bit_light_color = self.bit_custom_light_color
        else:
            self.bit_dark_color, self.bit_light_color = palette_endpoints(
                get_palette(self.bit_palette_name))
        self._refresh_output_level_state()
        self._refresh_bit_color_buttons()
        self._schedule()

    def _set_output_levels(self, index):
        value = self.output_levels_combo.itemData(index)
        self.bit_output_levels = None if value == "all" else int(value)
        self._schedule()

    def _refresh_output_level_state(self):
        enabled = (self.bit_palette_name is not None
                   and self.dither_mode != DitherMode.PATTERN)
        self.output_levels_combo.setEnabled(enabled)
        if not enabled and self.bit_output_levels != 2:
            self.bit_output_levels = 2
            self.output_levels_combo.blockSignals(True)
            self.output_levels_combo.setCurrentIndex(0)
            self.output_levels_combo.blockSignals(False)

    def _choose_bit_color(self, target):
        current = (self.bit_dark_color if target == "dark"
                   else self.bit_light_color)
        title = "选择深色" if target == "dark" else "选择浅色"
        color = QColorDialog.getColor(QColor(*current), self, title)
        if not color.isValid():
            return
        value = (color.red(), color.green(), color.blue())
        if self.bit_palette_name is not None:
            self.bit_custom_dark_color = self.bit_dark_color
            self.bit_custom_light_color = self.bit_light_color
            self.bit_palette_name = None
            self.bit_palette_combo.blockSignals(True)
            self.bit_palette_combo.setCurrentIndex(0)
            self.bit_palette_combo.blockSignals(False)
            self._refresh_output_level_state()
        if target == "dark":
            self.bit_custom_dark_color = value
        else:
            self.bit_custom_light_color = value
        self.bit_dark_color = self.bit_custom_dark_color
        self.bit_light_color = self.bit_custom_light_color
        self._refresh_bit_color_buttons()
        self._schedule()

    def _set_matrix_preset(self, index):
        data = self.matrix_preset_combo.itemData(index)
        if isinstance(data, int):
            self.custom_matrix = MATRIX_PRESETS[data]
        elif data == "loaded" and self.loaded_custom_matrix is not None:
            self.custom_matrix = self.loaded_custom_matrix
        else:
            return
        self._refresh_custom_matrix_label()
        self._schedule()

    def _refresh_custom_matrix_label(self):
        matrix = self.custom_matrix
        self.matrix_name_label.setText(
            f"{matrix.name} · {matrix.width}×{matrix.height}")

    def _load_custom_matrix(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载 Threshold Matrix", "", "JSON 文件 (*.json)")
        if not path:
            return
        try:
            matrix = load_threshold_matrix(path)
        except MatrixLoadError as exc:
            QMessageBox.warning(
                self, "Matrix 格式错误", f"无法加载 Threshold Matrix：\n{exc}")
            return
        self._activate_custom_matrix(matrix, "已加载")

    def _activate_custom_matrix(self, matrix, prefix="已编辑"):
        self.loaded_custom_matrix = matrix
        self.custom_matrix = matrix
        loaded_index = self.matrix_preset_combo.findData("loaded")
        label = f"{prefix}：{matrix.name}"
        self.matrix_preset_combo.blockSignals(True)
        if loaded_index < 0:
            self.matrix_preset_combo.addItem(label, "loaded")
            loaded_index = self.matrix_preset_combo.count() - 1
        else:
            self.matrix_preset_combo.setItemText(loaded_index, label)
        self.matrix_preset_combo.setCurrentIndex(loaded_index)
        self.matrix_preset_combo.blockSignals(False)
        self._refresh_custom_matrix_label()
        self._schedule()

    def _open_matrix_editor(self):
        original_matrix = self.custom_matrix
        original_loaded = self.loaded_custom_matrix
        original_index = self.matrix_preset_combo.currentIndex()
        original_label = self.matrix_preset_combo.itemText(original_index)
        dialog = MatrixEditorDialog(original_matrix, self)
        dialog.matrix_changed.connect(self._activate_custom_matrix)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        if accepted:
            return
        self.custom_matrix = original_matrix
        self.loaded_custom_matrix = original_loaded
        self.matrix_preset_combo.blockSignals(True)
        loaded_index = self.matrix_preset_combo.findData("loaded")
        if original_loaded is None and loaded_index >= 0:
            self.matrix_preset_combo.removeItem(loaded_index)
        elif original_loaded is not None and loaded_index >= 0:
            self.matrix_preset_combo.setItemText(loaded_index, original_label)
        self.matrix_preset_combo.setCurrentIndex(original_index)
        self.matrix_preset_combo.blockSignals(False)
        self._refresh_custom_matrix_label()
        self._schedule()

    def _set_fx(self, key, on):
        self.fx[key] = on
        if not on:
            self._show_base()

    def _set_dlg_enabled(self, on):
        self.dlg_enabled = on
        self._sync_dialog()

    def _set_dlg_name(self, t):
        self.dlg_name = t
        self._sync_dialog()

    def _set_dlg_text(self, t):
        self.dlg_text = t
        self._sync_dialog()

    def _set_dlg_style(self, i):
        self.dlg_style = i
        self._sync_dialog()

    def _set_crt_spacing(self, v):
        self.crt_spacing = v

    def _set_crt_width(self, v):
        self.crt_width = v

    def _set_crt_shift(self, v):
        self.crt_shift = v

    def _set_dlg_position(self, t):
        self.dlg_position = t
        self._sync_dialog()

    def _toggle_adjust(self, on):
        self.adjust_body.setVisible(on)
        self.adjust_btn.setText("ADJUST  ▾" if on else "ADJUST  ▸")

    def _sync_dialog(self):
        self.preview.dialog_cfg = {
            "enabled": self.dlg_enabled,
            "name": self.dlg_name,
            "text": self.dlg_text,
            "style": self.dlg_style,
            "position": self.dlg_position,
        }
        self.preview.update()

    # ------------------------------------------------------------ pipeline

    def _schedule(self):
        self.debounce.start(150)

    def _recompute(self):
        if self.src_image is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.dither_mode is None:
                pal = self._active_palette()
                self.base = core.convert(
                    self.src_image, self.pixel_size, pal,
                    brightness=self.brightness, contrast=self.contrast,
                    saturation=1 + self.saturation / 100.0,
                    dither=self.dither / 100.0, erode_k=self.erode_k)
            else:
                contrast = (
                    1 + self.contrast / 100.0
                    if self.contrast < 0
                    else 1 + 3 * self.contrast / 100.0
                )
                settings = DitherSettings(
                    mode=self.dither_mode,
                    pixel_size=self.pixel_size,
                    threshold=self.bit_threshold / 100.0,
                    brightness=self.brightness / 100.0,
                    contrast=contrast,
                    gamma=self.bit_gamma / 100.0,
                    dither_strength=self.bit_strength / 100.0,
                    invert=self.bit_invert,
                    dark_color=self.bit_dark_color,
                    light_color=self.bit_light_color,
                    threshold_matrix=(
                        self.custom_matrix
                        if self.dither_mode == DitherMode.ORDERED_CUSTOM
                        else None
                    ),
                    pattern_set=(CROSS_PATTERN_5X5
                                 if self.dither_mode == DitherMode.PATTERN
                                 else None),
                )
                palette_ramp = None
                if self.bit_palette_name is not None:
                    palette_ramp = PaletteRamp.from_palette(
                        self.bit_palette_name,
                        get_palette(self.bit_palette_name),
                        self.bit_output_levels,
                    )
                self.active_output_color_count = (
                    palette_ramp.count if palette_ramp is not None else 2)
                if palette_ramp is not None and palette_ramp.count > 2:
                    self.base = process_palette_dither(
                        self.src_image, settings, palette_ramp)
                else:
                    self.base = process_1bit(self.src_image, settings)
            self.frame = 0
            self._show_base()
        finally:
            QApplication.restoreOverrideCursor()
        mode = (
            self.palette_name
            if self.dither_mode is None
            else (
                CROSS_PATTERN_5X5.name
                if self.dither_mode == DitherMode.PATTERN
                else (self.custom_matrix.name
                      if self.dither_mode == DitherMode.ORDERED_CUSTOM
                      else self.dither_mode.value.replace("_", " "))
            )
        )
        if self.dither_mode is not None and self.bit_palette_name is not None:
            mode += (f" / {self.bit_palette_name} "
                     f"{self.active_output_color_count}色")
        self.badge.setText(f"{self.pixel_size}px / {mode}")

    def _show_base(self):
        if self.base is not None:
            self.preview.pixmap = np_to_qpixmap(self.base)
            self.preview.update()

    def _tick(self):
        if self.base is None:
            return
        self.preview.arrow_on = (self.frame // 4) % 2 == 0
        active = [k for k, v in self.fx.items() if v]
        if not active:
            if self.dlg_enabled:
                self.preview.update()
            return
        self.frame += 1
        arr = self.base
        if self.fx["crt"]:
            arr = core.fx_crt(arr, self.crt_spacing, self.crt_width, self.crt_shift)
        if self.fx["cycle"]:
            pal = self._active_palette()
            if pal is not None:
                arr = core.fx_palette_cycle(arr, pal, self.frame)
        if self.fx["ghost"]:
            arr = core.fx_ghost(arr, self.frame)
        if self.fx["dither"]:
            arr = core.fx_dither_fade(arr, self.frame)
        if self.fx["glitch"]:
            arr = core.fx_glitch(arr, self.pixel_size, self.rnd)
        self.preview.pixmap = np_to_qpixmap(arr)
        self.preview.update()

    # ------------------------------------------------------------ io

    def _export_tag(self):
        if self.dither_mode is not None:
            if self.dither_mode == DitherMode.PATTERN:
                base = "pattern_cross_5x5"
            elif self.dither_mode == DitherMode.ORDERED_CUSTOM:
                safe_name = "".join(
                    char.lower() if char.isalnum() else "_"
                    for char in self.custom_matrix.name
                ).strip("_")
                base = f"custom_{safe_name or 'matrix'}"
            else:
                base = self.dither_mode.value
            if self.bit_palette_name is not None:
                palette_name = "".join(
                    char.lower() if char.isalnum() else "_"
                    for char in self.bit_palette_name
                ).strip("_")
                count = PaletteRamp.from_palette(
                    self.bit_palette_name,
                    get_palette(self.bit_palette_name),
                    self.bit_output_levels,
                ).count
                base += f"_{palette_name}_{count}c"
            return base
        return ("original" if self.palette_name == NO_PALETTE
                else self.palette_name.replace(" ", "_"))

    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif *.webp)")
        if path:
            self._load_path(path)

    def _load_path(self, path):
        try:
            self.src_image = Image.open(path)
            self.src_image.load()
        except Exception as exc:
            QMessageBox.warning(self, "错误", f"无法打开图片:\n{exc}")
            return
        self._recompute()

    def _paste(self):
        qimg = QApplication.clipboard().image()
        if qimg.isNull():
            return
        qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(w * h * 4)
        arr = np.frombuffer(ptr, np.uint8).reshape(h, w, 4).copy()
        self.src_image = Image.fromarray(arr, "RGBA")
        self._recompute()

    def _export(self):
        if self.base is None:
            QMessageBox.information(self, "提示", "请先拖入一张图片")
            return
        default = f"pixel_{self.pixel_size}px_{self._export_tag()}.png"
        path, _ = QFileDialog.getSaveFileName(self, "保存 PNG", default,
                                              "PNG 图片 (*.png)")
        if not path:
            return
        img = self._compose_export()
        img.save(path, "PNG")

    def _compose_export(self) -> QImage:
        """Port of the site's An(): Win95-framed composition at ~1200px."""
        h, w = self.base.shape[:2]
        k = max(1, math.ceil(1200 / max(w, h)))
        w2, h2 = w * k, h * k
        zt = ce = he = 2 * k
        mt, vt = 18 * k, 8 * k
        gt = zt + ce + vt + he
        me = zt + ce + mt + vt + he
        lt, pn = w2 + 2 * gt, h2 + me + gt
        img = QImage(lt, pn, QImage.Format.Format_RGBA8888)
        img.fill(QColor("#c0c0c0"))
        p = QPainter(img)
        draw_bevel(p, QRect(0, 0, lt, pn), zt + ce, raised=True)
        # title bar
        tb = QRect(zt + ce, zt + ce, lt - 2 * (zt + ce), mt)
        grad = QLinearGradient(float(tb.left()), 0.0, float(tb.right()), 0.0)
        grad.setColorAt(0, QColor("#000080"))
        grad.setColorAt(1, QColor("#1084d0"))
        p.fillRect(tb, grad)
        p.setPen(QColor("white"))
        p.setFont(QFont("Tahoma", 9 * k, QFont.Weight.Bold))
        p.drawText(tb.adjusted(4 * k, 0, 0, 0),
                   Qt.AlignmentFlag.AlignVCenter, "Pixel.exe")
        cb = QRect(tb.right() - mt + 2 * k, tb.top() + 2 * k,
                   mt - 4 * k, mt - 4 * k)
        p.fillRect(cb, QColor("#c0c0c0"))
        draw_bevel(p, cb, max(1, k), raised=True)
        p.setPen(QColor("black"))
        p.drawText(cb, Qt.AlignmentFlag.AlignCenter, "×")
        # image with sunken frame
        frame = QRect(gt - he, me - he, w2 + 2 * he, h2 + 2 * he)
        p.fillRect(frame, QColor("#202020"))
        draw_bevel(p, frame, he, raised=False)
        scaled = np_to_qpixmap(self.base).scaled(
            w2, h2, Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation)
        p.drawPixmap(QRect(gt, me, w2, h2), scaled)
        if self.dlg_enabled:
            draw_dialog(p, QRect(gt, me, w2, h2), 3 * k, self.dlg_style,
                        self.dlg_name, self.dlg_text, self.dlg_position, True)
        p.end()
        return img

    # ------------------------------------------------------------ misc

    def _export_raw(self):
        if self.base is None:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "提示", "请先拖入一张图片")
            return
        default = f"pixel_{self.pixel_size}px_{self._export_tag()}_raw.png"
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(self, "保存 PNG", default,
                                              "PNG 图片 (*.png)")
        if not path:
            return
        from PyQt6.QtCore import QFileInfo
        img = np_to_qpixmap(self.base)
        img.save(path, "PNG")

    def _update_clock(self):
        self.clock.setText(datetime.now().strftime("%H:%M"))

    def _about(self):
        QMessageBox.about(
            self, "Pixel Converter",
            "Pixel Converter - Retro Pixel Art Generator\n\n"
            "复刻自 pixel-converter.ameniwa.com\n\n"
            "拖放图片到预览区开始转换。")


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 9))
    app.setStyleSheet(APP_QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
