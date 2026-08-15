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
                             QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QLineEdit, QMainWindow, QMessageBox,
                             QPushButton, QSizePolicy, QSlider, QVBoxLayout,
                             QWidget)
from PyQt6.QtCore import QPoint

import core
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
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)

        # --- Pixel.exe panel (size / adjust / fx)
        px = Panel("Pixel.exe")
        bl = px.body_layout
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

        self.adjust_btn = QPushButton("ADJUST  ▾")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setChecked(True)
        self.adjust_btn.toggled.connect(self._toggle_adjust)
        bl.addWidget(self.adjust_btn)

        self.adjust_body = QWidget()
        al = QVBoxLayout(self.adjust_body)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(4)
        self._slider(al, "亮度", -100, 100, 0, self._set_brightness)
        self._slider(al, "对比度", -100, 100, 0, self._set_contrast)
        self._slider(al, "饱和度", -100, 100, 0, self._set_saturation)
        self._slider(al, "抖动", 0, 100, 0, self._set_dither)
        self._slider(al, "侵蚀", 0, 10, 0, self._set_erode)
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

    def _slider(self, layout, label, lo, hi, val, slot):
        row = QHBoxLayout()
        lab = QLabel(label)
        lab.setFixedWidth(46)
        row.addWidget(lab)
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        row.addWidget(s, 1)
        val_lab = QLabel(str(val))
        val_lab.setFixedWidth(34)
        val_lab.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(val_lab)
        s.valueChanged.connect(lambda v, vl=val_lab: vl.setText(str(v)))
        s.valueChanged.connect(slot)
        layout.addLayout(row)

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

    def _active_palette(self):
        if self.palette_name == NO_PALETTE:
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
            pal = self._active_palette()
            self.base = core.convert(
                self.src_image, self.pixel_size, pal,
                brightness=self.brightness, contrast=self.contrast,
                saturation=1 + self.saturation / 100.0,
                dither=self.dither / 100.0, erode_k=self.erode_k)
            self.frame = 0
            self._show_base()
        finally:
            QApplication.restoreOverrideCursor()
        self.badge.setText(f"{self.pixel_size}px / {self.palette_name}")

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
        palette_tag = ("original" if self.palette_name == NO_PALETTE
                       else self.palette_name.replace(" ", "_"))
        default = f"pixel_{self.pixel_size}px_{palette_tag}.png"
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
        palette_tag = ("original" if self.palette_name == NO_PALETTE
                       else self.palette_name.replace(" ", "_"))
        default = f"pixel_{self.pixel_size}px_{palette_tag}_raw.png"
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
