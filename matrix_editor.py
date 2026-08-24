# -*- coding: utf-8 -*-
"""Visual editor for ThresholdMatrix assets."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog,
                             QGridLayout, QHeaderView, QHBoxLayout, QLabel,
                             QLineEdit, QMessageBox, QPushButton, QSpinBox,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from dithering import ThresholdMatrix, normalize_threshold_matrix
from matrix_io import (MatrixLoadError, MatrixSaveError,
                       load_threshold_matrix, save_threshold_matrix)


def rank_matrix(values: np.ndarray) -> np.ndarray:
    """Replace arbitrary values with stable ranks from 0 to N-1."""
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array.ravel(), kind="stable")
    ranks = np.empty(array.size, dtype=np.int32)
    ranks[order] = np.arange(array.size, dtype=np.int32)
    return ranks.reshape(array.shape)


def shuffle_matrix(values: np.ndarray,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Return a random rank permutation with the same dimensions."""
    array = np.asarray(values)
    rng = rng or np.random.default_rng()
    return rng.permutation(array.size).reshape(array.shape)


def rotate_matrix(values: np.ndarray) -> np.ndarray:
    return np.rot90(np.asarray(values), k=-1)


def flip_matrix_horizontal(values: np.ndarray) -> np.ndarray:
    return np.fliplr(np.asarray(values))


def flip_matrix_vertical(values: np.ndarray) -> np.ndarray:
    return np.flipud(np.asarray(values))


class MatrixEditorDialog(QDialog):
    """Edit a matrix while emitting every valid state for live preview."""

    matrix_changed = pyqtSignal(object)

    def __init__(self, matrix: ThresholdMatrix, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Threshold Matrix 编辑器")
        self.resize(760, 620)
        self._original = matrix
        self._last_valid = matrix
        self._updating = False
        self._build_ui()
        self._set_matrix(matrix, emit=False)

    @property
    def current_matrix(self) -> ThresholdMatrix:
        return self._last_valid

    def _build_ui(self):
        root = QVBoxLayout(self)

        settings = QHBoxLayout()
        settings.addWidget(QLabel("名称"))
        self.name_edit = QLineEdit()
        self.name_edit.textChanged.connect(self._on_edited)
        settings.addWidget(self.name_edit, 1)
        settings.addWidget(QLabel("宽"))
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 16)
        self.width_spin.valueChanged.connect(self._resize_from_controls)
        settings.addWidget(self.width_spin)
        settings.addWidget(QLabel("高"))
        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, 16)
        self.height_spin.valueChanged.connect(self._resize_from_controls)
        settings.addWidget(self.height_spin)
        root.addLayout(settings)

        content = QGridLayout()
        self.table = QTableWidget()
        self.table.cellChanged.connect(self._on_edited)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumSize(430, 360)
        content.addWidget(self.table, 0, 0)

        preview_col = QVBoxLayout()
        preview_col.addWidget(QLabel("Matrix 阈值预览"))
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(240, 240)
        self.preview.setStyleSheet("background: #202020; border: 1px solid #808080;")
        preview_col.addWidget(self.preview, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        preview_col.addWidget(self.status)
        content.addLayout(preview_col, 0, 1)
        root.addLayout(content, 1)

        operations = QHBoxLayout()
        for label, slot in (
                ("自动排序", self._rank),
                ("随机排列", self._shuffle),
                ("旋转 90°", self._rotate),
                ("水平翻转", self._flip_horizontal),
                ("垂直翻转", self._flip_vertical),
                ("清空", self._clear),
                ("复原", self._reset)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            operations.addWidget(button)
        root.addLayout(operations)

        files = QHBoxLayout()
        load_button = QPushButton("加载 JSON…")
        load_button.clicked.connect(self._load)
        files.addWidget(load_button)
        save_button = QPushButton("保存 JSON…")
        save_button.clicked.connect(self._save)
        files.addWidget(save_button)
        files.addStretch(1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        files.addWidget(buttons)
        root.addLayout(files)

    @staticmethod
    def _format_value(value: float) -> str:
        return str(int(value)) if float(value).is_integer() else f"{value:g}"

    def _set_matrix(self, matrix: ThresholdMatrix, emit: bool = True):
        self._updating = True
        self.name_edit.setText(matrix.name)
        self.width_spin.setValue(matrix.width)
        self.height_spin.setValue(matrix.height)
        self.table.setRowCount(matrix.height)
        self.table.setColumnCount(matrix.width)
        self.table.setHorizontalHeaderLabels(
            [str(index) for index in range(matrix.width)])
        self.table.setVerticalHeaderLabels(
            [str(index) for index in range(matrix.height)])
        for y, row in enumerate(matrix.values):
            for x, value in enumerate(row):
                item = QTableWidgetItem(self._format_value(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(y, x, item)
        self._updating = False
        self._last_valid = matrix
        self._show_preview(matrix)
        self._show_status(
            f"有效 · {matrix.width}×{matrix.height} · {matrix.width * matrix.height} 格",
            valid=True,
        )
        if emit:
            self.matrix_changed.emit(matrix)

    def _matrix_from_ui(self) -> ThresholdMatrix:
        rows = []
        for y in range(self.table.rowCount()):
            row = []
            for x in range(self.table.columnCount()):
                item = self.table.item(y, x)
                text = item.text().strip() if item else ""
                if not text:
                    raise ValueError(f"单元格 ({x}, {y}) 不能为空")
                try:
                    row.append(float(text))
                except ValueError as exc:
                    raise ValueError(
                        f"单元格 ({x}, {y}) 不是有效数字") from exc
            rows.append(tuple(row))
        return ThresholdMatrix(self.name_edit.text(), tuple(rows))

    def _on_edited(self, *_args):
        if self._updating:
            return
        try:
            matrix = self._matrix_from_ui()
        except ValueError as exc:
            self._show_status(str(exc), valid=False)
            return
        self._last_valid = matrix
        self._show_preview(matrix)
        self._show_status(
            f"有效 · {matrix.width}×{matrix.height} · 实时预览已更新",
            valid=True,
        )
        self.matrix_changed.emit(matrix)

    def _resize_from_controls(self, *_args):
        if self._updating:
            return
        old = np.asarray(self._last_valid.values, dtype=np.float64)
        new_h, new_w = self.height_spin.value(), self.width_spin.value()
        values = np.arange(new_h * new_w, dtype=np.float64).reshape(new_h, new_w)
        copy_h, copy_w = min(old.shape[0], new_h), min(old.shape[1], new_w)
        values[:copy_h, :copy_w] = old[:copy_h, :copy_w]
        name = self.name_edit.text().strip() or self._last_valid.name
        self._set_matrix(ThresholdMatrix.from_array(name, values))

    def _show_preview(self, matrix: ThresholdMatrix):
        normalized = normalize_threshold_matrix(matrix)
        cell = max(6, min(30, 240 // max(matrix.width, matrix.height)))
        pixmap = QPixmap(matrix.width * cell, matrix.height * cell)
        painter = QPainter(pixmap)
        for y in range(matrix.height):
            for x in range(matrix.width):
                gray = int(round(float(normalized[y, x]) * 255))
                painter.fillRect(x * cell, y * cell, cell, cell,
                                 QColor(gray, gray, gray))
                painter.setPen(QColor(64, 64, 64))
                painter.drawRect(x * cell, y * cell, cell - 1, cell - 1)
        painter.end()
        self.preview.setPixmap(pixmap)

    def _show_status(self, message: str, valid: bool):
        color = "#008000" if valid else "#c00000"
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(message)

    def _apply_array(self, values: np.ndarray):
        try:
            matrix = ThresholdMatrix.from_array(
                self.name_edit.text().strip() or self._last_valid.name,
                values,
            )
        except ValueError as exc:
            self._show_status(str(exc), valid=False)
            return
        self._set_matrix(matrix)

    def _rank(self):
        self._apply_array(rank_matrix(np.asarray(self._last_valid.values)))

    def _shuffle(self):
        self._apply_array(shuffle_matrix(np.asarray(self._last_valid.values)))

    def _rotate(self):
        self._apply_array(rotate_matrix(np.asarray(self._last_valid.values)))

    def _flip_horizontal(self):
        self._apply_array(
            flip_matrix_horizontal(np.asarray(self._last_valid.values)))

    def _flip_vertical(self):
        self._apply_array(
            flip_matrix_vertical(np.asarray(self._last_valid.values)))

    def _clear(self):
        self._apply_array(np.zeros(
            (self.height_spin.value(), self.width_spin.value()),
            dtype=np.int32,
        ))

    def _reset(self):
        self._set_matrix(self._original)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载 Threshold Matrix", "", "JSON 文件 (*.json)")
        if not path:
            return
        try:
            matrix = load_threshold_matrix(path)
        except MatrixLoadError as exc:
            QMessageBox.warning(self, "Matrix 格式错误", str(exc))
            return
        if matrix.width > 16 or matrix.height > 16:
            QMessageBox.warning(self, "Matrix 过大", "编辑器最大支持 16×16。")
            return
        self._set_matrix(matrix)

    def _save(self):
        try:
            matrix = self._matrix_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "无法保存", str(exc))
            return
        default = matrix.name.replace(" ", "_") + ".json"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 Threshold Matrix", default, "JSON 文件 (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            save_threshold_matrix(path, matrix)
        except MatrixSaveError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self._show_status(f"已保存：{path}", valid=True)

    def accept(self):
        try:
            matrix = self._matrix_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "Matrix 无效", str(exc))
            return
        self._last_valid = matrix
        self.matrix_changed.emit(matrix)
        super().accept()

    def reject(self):
        self.matrix_changed.emit(self._original)
        super().reject()
