# -*- coding: utf-8 -*-
"""JSON file IO for custom ordered-dithering matrices.

Keeping this module separate prevents the image-processing algorithms from
depending on file paths or a particular serialization format.
"""
from __future__ import annotations

import json
from pathlib import Path

from dithering import ThresholdMatrix


class MatrixLoadError(ValueError):
    """A user-facing validation error raised while reading a matrix file."""


class MatrixSaveError(OSError):
    """A user-facing error raised while saving a matrix file."""


def _declared_dimension(data: dict, key: str) -> int | None:
    if key not in data:
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MatrixLoadError(f"{key} must be a positive integer")
    return value


def load_threshold_matrix(path: str | Path) -> ThresholdMatrix:
    """Read and validate a ThresholdMatrix from a UTF-8 JSON file."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise MatrixLoadError(f"Cannot read matrix file: {exc}") from exc
    except UnicodeError as exc:
        raise MatrixLoadError("Matrix file must use UTF-8 encoding") from exc
    except json.JSONDecodeError as exc:
        raise MatrixLoadError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}") from exc

    if not isinstance(data, dict):
        raise MatrixLoadError("Matrix JSON root must be an object")
    raw_matrix = data.get("matrix")
    if not isinstance(raw_matrix, list) or not raw_matrix:
        raise MatrixLoadError("matrix must be a non-empty array of rows")
    if any(not isinstance(row, list) or not row for row in raw_matrix):
        raise MatrixLoadError("Every matrix row must be a non-empty array")

    name = data.get("name", source.stem)
    if not isinstance(name, str):
        raise MatrixLoadError("name must be a string")
    try:
        matrix = ThresholdMatrix(
            name=name,
            values=tuple(tuple(row) for row in raw_matrix),
        )
    except ValueError as exc:
        raise MatrixLoadError(str(exc)) from exc

    declared_width = _declared_dimension(data, "width")
    declared_height = _declared_dimension(data, "height")
    if declared_width is not None and declared_width != matrix.width:
        raise MatrixLoadError(
            f"Declared width {declared_width} does not match {matrix.width}")
    if declared_height is not None and declared_height != matrix.height:
        raise MatrixLoadError(
            f"Declared height {declared_height} does not match {matrix.height}")
    return matrix


def save_threshold_matrix(path: str | Path,
                          matrix: ThresholdMatrix) -> None:
    """Save a ThresholdMatrix as a reusable UTF-8 JSON document."""
    destination = Path(path)
    rows = []
    for row in matrix.values:
        rows.append([
            int(value) if float(value).is_integer() else float(value)
            for value in row
        ])
    document = {
        "name": matrix.name,
        "width": matrix.width,
        "height": matrix.height,
        "matrix": rows,
    }
    try:
        destination.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, UnicodeError) as exc:
        raise MatrixSaveError(f"Cannot save matrix file: {exc}") from exc
