# -*- coding: utf-8 -*-
"""Reusable CPU algorithms for deterministic 1-bit image processing.

The functions in this module do not know about Qt, files, previews, or export.
They accept Pillow images / numpy arrays and return an RGBA numpy array, so the
same processing result can be shared by the preview and export paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from PIL import Image


class DitherMode(str, Enum):
    """The first set of supported 1-bit conversion algorithms."""

    THRESHOLD = "threshold"
    BAYER_2X2 = "bayer_2x2"
    BAYER_4X4 = "bayer_4x4"
    BAYER_8X8 = "bayer_8x8"
    ORDERED_CUSTOM = "ordered_custom"
    PATTERN = "pattern"


@dataclass(frozen=True)
class ThresholdMatrix:
    """Named, immutable threshold matrix shared by Bayer and custom modes."""

    name: str
    values: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Threshold matrix name cannot be empty")
        if not self.values or isinstance(self.values, (str, bytes)):
            raise ValueError("Threshold matrix must contain at least one row")
        normalized_rows = []
        width = None
        for row in self.values:
            if not row or isinstance(row, (str, bytes)):
                raise ValueError("Threshold matrix rows cannot be empty")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("Threshold matrix rows must have equal length")
            normalized_row = []
            for value in row:
                if isinstance(value, bool):
                    raise ValueError("Threshold matrix values must be numbers")
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Threshold matrix values must be numbers") from exc
                if not np.isfinite(number):
                    raise ValueError(
                        "Threshold matrix cannot contain NaN or infinity")
                normalized_row.append(number)
            normalized_rows.append(tuple(normalized_row))
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "values", tuple(normalized_rows))

    @property
    def width(self) -> int:
        return len(self.values[0])

    @property
    def height(self) -> int:
        return len(self.values)

    @classmethod
    def from_array(cls, name: str, values: np.ndarray) -> "ThresholdMatrix":
        array = np.asarray(values)
        if array.ndim != 2:
            raise ValueError("Threshold matrix must be a 2D array")
        return cls(name, tuple(tuple(row) for row in array.tolist()))


@dataclass(frozen=True)
class PatternSet:
    """A monotonic set of bitmap levels used to express luminance.

    Every level must have the same dimensions. Pixels may turn on as the level
    increases, but cannot turn off again; that makes the set convertible to a
    stable per-coordinate threshold map.
    """

    name: str
    levels: tuple[tuple[tuple[int, ...], ...], ...]

    def __post_init__(self):
        if len(self.levels) < 2:
            raise ValueError("PatternSet requires at least two levels")
        arrays = [np.asarray(level, dtype=bool) for level in self.levels]
        shape = arrays[0].shape
        if len(shape) != 2 or 0 in shape:
            raise ValueError("Pattern levels must be non-empty 2D bitmaps")
        if any(level.shape != shape for level in arrays):
            raise ValueError("All pattern levels must have identical dimensions")
        if arrays[0].any() or not arrays[-1].all():
            raise ValueError("Pattern levels must start empty and end full")
        for previous, current in zip(arrays, arrays[1:]):
            if np.any(previous & ~current):
                raise ValueError("Pattern levels must grow monotonically")

    @property
    def width(self) -> int:
        return len(self.levels[0][0])

    @property
    def height(self) -> int:
        return len(self.levels[0])

    def threshold_matrix(self) -> np.ndarray:
        """Return the brightness at which each bitmap coordinate turns on."""
        arrays = np.asarray(self.levels, dtype=bool)
        first_on = np.argmax(arrays, axis=0)
        steps = len(self.levels) - 1
        return (first_on.astype(np.float32) - 0.5) / steps


def _cross_level(radius: int, size: int = 5) -> tuple[tuple[int, ...], ...]:
    center = size // 2
    return tuple(
        tuple(int(abs(x - center) + abs(y - center) <= radius)
              for x in range(size))
        for y in range(size)
    )


CROSS_PATTERN_5X5 = PatternSet(
    name="Cross 5x5",
    levels=(
        tuple(tuple(0 for _ in range(5)) for _ in range(5)),
        _cross_level(0),
        _cross_level(1),
        _cross_level(2),
        _cross_level(3),
        _cross_level(4),
    ),
)


@dataclass(frozen=True)
class DitherSettings:
    """UI-independent settings consumed by :func:`process_1bit`."""

    mode: DitherMode = DitherMode.THRESHOLD
    pixel_size: int = 1
    threshold: float = 0.5
    brightness: float = 0.0
    contrast: float = 1.0
    gamma: float = 1.0
    dither_strength: float = 1.0
    invert: bool = False
    dark_color: tuple[int, int, int] = (0, 0, 0)
    light_color: tuple[int, int, int] = (255, 255, 255)
    threshold_matrix: ThresholdMatrix | None = None
    pattern_set: PatternSet | None = None


def generate_bayer_matrix(size: int) -> np.ndarray:
    """Generate the classic Bayer index matrix for a power-of-two size."""
    if size < 2 or size & (size - 1):
        raise ValueError("Bayer matrix size must be a power of two >= 2")
    matrix = np.array([[0]], dtype=np.int32)
    while matrix.shape[0] < size:
        matrix = np.block([
            [4 * matrix, 4 * matrix + 2],
            [4 * matrix + 3, 4 * matrix + 1],
        ])
    return matrix


BAYER_MATRICES: dict[DitherMode, ThresholdMatrix] = {
    DitherMode.BAYER_2X2: ThresholdMatrix.from_array(
        "Bayer 2x2", generate_bayer_matrix(2)),
    DitherMode.BAYER_4X4: ThresholdMatrix.from_array(
        "Bayer 4x4", generate_bayer_matrix(4)),
    DitherMode.BAYER_8X8: ThresholdMatrix.from_array(
        "Bayer 8x8", generate_bayer_matrix(8)),
}

MATRIX_PRESETS = (
    ThresholdMatrix("Diagonal 3x3", (
        (0, 6, 3),
        (4, 1, 7),
        (8, 5, 2),
    )),
    ThresholdMatrix("Checker 2x2", (
        (0, 1),
        (1, 0),
    )),
    ThresholdMatrix("Grid 4x4", (
        (0, 2, 0, 2),
        (2, 3, 2, 3),
        (0, 2, 0, 2),
        (2, 3, 2, 3),
    )),
    ThresholdMatrix("Clustered Dot 4x4", (
        (12, 5, 6, 13),
        (4, 0, 1, 7),
        (11, 3, 2, 8),
        (15, 10, 9, 14),
    )),
)


def luminance_rec601(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 array to normalized Rec.601 luminance."""
    values = rgb.astype(np.float32) / 255.0
    return (values[..., 0] * 0.299
            + values[..., 1] * 0.587
            + values[..., 2] * 0.114)


def palette_endpoints(colors) -> tuple[tuple[int, int, int],
                                       tuple[int, int, int]]:
    """Return the perceptually darkest and lightest colours in a palette."""
    values = np.asarray(colors, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 3:
        raise ValueError("Palette must be a non-empty Nx3 colour array")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 255):
        raise ValueError("Palette colour channels must be within 0..255")
    luminance = (values[:, 0] * 0.299
                 + values[:, 1] * 0.587
                 + values[:, 2] * 0.114)
    dark = tuple(
        int(value) for value in
        np.rint(values[int(luminance.argmin())]).astype(np.uint8)
    )
    light = tuple(
        int(value) for value in
        np.rint(values[int(luminance.argmax())]).astype(np.uint8)
    )
    return dark, light


@dataclass(frozen=True)
class PaletteRamp:
    """A palette ordered from darkest to lightest for tone quantization."""

    name: str
    colors: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Palette ramp name cannot be empty")
        values = np.asarray(self.colors, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
            raise ValueError("Palette ramp requires at least two RGB colours")
        if (not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values > 255)):
            raise ValueError("Palette colour channels must be within 0..255")
        luminance = (values[:, 0] * 0.299
                     + values[:, 1] * 0.587
                     + values[:, 2] * 0.114)
        if np.any(np.diff(luminance) < 0):
            raise ValueError("Palette ramp colours must be ordered by luminance")
        normalized = tuple(
            tuple(int(channel) for channel in np.rint(color))
            for color in values
        )
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "colors", normalized)

    @classmethod
    def from_palette(cls, name: str, colors,
                     max_colors: int | None = None) -> "PaletteRamp":
        values = np.asarray(colors, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
            raise ValueError("Palette must contain at least two RGB colours")
        if (not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values > 255)):
            raise ValueError("Palette colour channels must be within 0..255")
        luminance = (values[:, 0] * 0.299
                     + values[:, 1] * 0.587
                     + values[:, 2] * 0.114)
        ordered = values[np.argsort(luminance, kind="stable")]
        if max_colors is not None:
            if max_colors < 2:
                raise ValueError("Palette ramp needs at least two colours")
            count = min(int(max_colors), len(ordered))
            indices = np.rint(
                np.linspace(0, len(ordered) - 1, count)
            ).astype(np.int64)
            ordered = ordered[indices]
        return cls(name, tuple(tuple(row) for row in ordered.tolist()))

    @property
    def count(self) -> int:
        return len(self.colors)


def adjust_luminance(luminance: np.ndarray, brightness: float = 0.0,
                     contrast: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """Apply brightness, contrast, then gamma to normalized luminance."""
    brightness = float(np.clip(brightness, -1.0, 1.0))
    contrast = float(np.clip(contrast, 0.0, 4.0))
    gamma = max(0.01, float(gamma))
    adjusted = luminance + brightness
    adjusted = (adjusted - 0.5) * contrast + 0.5
    adjusted = np.clip(adjusted, 0.0, 1.0)
    # Gamma values above one lift mid-tones; values below one darken them.
    adjusted = np.power(adjusted, 1.0 / gamma)
    return np.clip(adjusted, 0.0, 1.0)


def normalize_threshold_matrix(
        matrix: ThresholdMatrix | np.ndarray) -> np.ndarray:
    """Normalize an ordered index matrix to thresholds strictly inside 0..1."""
    source = matrix.values if isinstance(matrix, ThresholdMatrix) else matrix
    values = np.asarray(source, dtype=np.float32)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Threshold matrix must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError("Threshold matrix cannot contain NaN or infinity")
    lo = float(values.min())
    hi = float(values.max())
    if hi == lo:
        return np.full(values.shape, 0.5, dtype=np.float32)
    normalized = (values - lo) / (hi - lo)
    # Half-step thresholds make pure black stay black and pure white stay white.
    return (normalized * (values.size - 1) + 0.5) / values.size


def ordered_dither(luminance: np.ndarray,
                   matrix: ThresholdMatrix | np.ndarray,
                   threshold: float = 0.5,
                   strength: float = 1.0) -> np.ndarray:
    """Return a boolean 1-bit plane using a tiled threshold matrix.

    ``strength=0`` is equivalent to simple thresholding. At full strength the
    matrix varies the threshold around the requested global threshold.
    """
    if luminance.ndim != 2:
        raise ValueError("Luminance input must be a 2D array")
    threshold = float(np.clip(threshold, 0.0, 1.0))
    strength = float(np.clip(strength, 0.0, 1.0))
    normalized = normalize_threshold_matrix(matrix)
    h, w = luminance.shape
    tiled = np.tile(
        normalized,
        (h // normalized.shape[0] + 1, w // normalized.shape[1] + 1),
    )[:h, :w]
    local_threshold = np.clip(
        threshold + (tiled - 0.5) * strength, 0.0, 1.0)
    return luminance >= local_threshold


def ordered_quantize_indices(luminance: np.ndarray,
                             matrix: ThresholdMatrix | np.ndarray,
                             color_count: int,
                             threshold: float = 0.5,
                             strength: float = 1.0) -> np.ndarray:
    """Quantize luminance into ordered palette levels using a matrix.

    With two colours this is mathematically equivalent to ``ordered_dither``.
    Higher counts apply the same matrix threshold between every adjacent pair
    of palette tones.
    """
    if luminance.ndim != 2:
        raise ValueError("Luminance input must be a 2D array")
    if color_count < 2:
        raise ValueError("Ordered quantization requires at least two colours")
    if color_count == 2:
        return ordered_dither(
            luminance, matrix, threshold, strength).astype(np.int32)
    threshold = float(np.clip(threshold, 0.0, 1.0))
    strength = float(np.clip(strength, 0.0, 1.0))
    normalized = normalize_threshold_matrix(matrix)
    h, w = luminance.shape
    tiled = np.tile(
        normalized,
        (h // normalized.shape[0] + 1, w // normalized.shape[1] + 1),
    )[:h, :w]
    # Shift the tonal range so threshold keeps its familiar 1-bit meaning.
    tone = np.clip(luminance + 0.5 - threshold, 0.0, 1.0)
    scaled = tone * (color_count - 1)
    lower = np.floor(scaled).astype(np.int32)
    fraction = scaled - lower
    decision = 0.5 + (tiled - 0.5) * strength
    step_up = (fraction >= decision) & (lower < color_count - 1)
    return lower + step_up.astype(np.int32)


def pattern_dither(luminance: np.ndarray, pattern_set: PatternSet,
                   threshold: float = 0.5,
                   strength: float = 1.0) -> np.ndarray:
    """Express block-average luminance using a repeating bitmap PatternSet.

    Pattern cells are anchored at image coordinate ``(0, 0)``. At zero strength
    the function becomes ordinary per-pixel thresholding; at full strength each
    pattern cell uses its average luminance to select a stable bitmap level.
    """
    if luminance.ndim != 2:
        raise ValueError("Luminance input must be a 2D array")
    threshold = float(np.clip(threshold, 0.0, 1.0))
    strength = float(np.clip(strength, 0.0, 1.0))
    h, w = luminance.shape
    ph, pw = pattern_set.height, pattern_set.width
    padded_h = ((h + ph - 1) // ph) * ph
    padded_w = ((w + pw - 1) // pw) * pw
    padded = np.pad(
        luminance,
        ((0, padded_h - h), (0, padded_w - w)),
        mode="edge",
    )
    cell_means = padded.reshape(
        padded_h // ph, ph, padded_w // pw, pw
    ).mean(axis=(1, 3))
    expanded_means = np.repeat(
        np.repeat(cell_means, ph, axis=0), pw, axis=1
    )[:h, :w]
    pattern_thresholds = np.tile(
        pattern_set.threshold_matrix(),
        (padded_h // ph, padded_w // pw),
    )[:h, :w]
    comparison = luminance * (1.0 - strength) + expanded_means * strength
    local_threshold = np.clip(
        threshold + (pattern_thresholds - 0.5) * strength, 0.0, 1.0)
    return comparison >= local_threshold


def _logical_rgb(rgb: np.ndarray, pixel_size: int) -> np.ndarray:
    """Create the logical-pixel image with deterministic nearest sampling."""
    if pixel_size <= 1:
        return rgb.copy()
    h, w = rgb.shape[:2]
    logical_w = max(1, (w + pixel_size - 1) // pixel_size)
    logical_h = max(1, (h + pixel_size - 1) // pixel_size)
    xs = np.minimum(np.arange(logical_w) * pixel_size + pixel_size // 2, w - 1)
    ys = np.minimum(np.arange(logical_h) * pixel_size + pixel_size // 2, h - 1)
    return rgb[ys[:, None], xs[None, :]].copy()


def _expand_rgb(rgb: np.ndarray, size: tuple[int, int],
                pixel_size: int) -> np.ndarray:
    if (rgb.shape[1], rgb.shape[0]) == size:
        return rgb
    width, height = size
    return np.repeat(
        np.repeat(rgb, pixel_size, axis=0), pixel_size, axis=1
    )[:height, :width].copy()


def _prepare_luminance(image: Image.Image, settings: DitherSettings
                       ) -> tuple[np.ndarray, int, np.ndarray]:
    rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
    pixel_size = max(1, int(settings.pixel_size))
    logical = _logical_rgb(rgba[..., :3], pixel_size)
    luminance = adjust_luminance(
        luminance_rec601(logical),
        settings.brightness,
        settings.contrast,
        settings.gamma,
    )
    return rgba, pixel_size, luminance


def _compose_rgba(logical_rgb: np.ndarray, rgba: np.ndarray,
                  pixel_size: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    output_rgb = _expand_rgb(logical_rgb, (w, h), pixel_size)
    return np.dstack((output_rgb, rgba[..., 3])).astype(np.uint8)


def process_1bit(image: Image.Image,
                 settings: DitherSettings = DitherSettings()) -> np.ndarray:
    """Convert a Pillow image to a two-colour RGBA uint8 array.

    The returned image always keeps the input width, height, and original alpha.
    ``pixel_size`` only changes the size of the visual logical pixels.
    """
    rgba, pixel_size, lum = _prepare_luminance(image, settings)

    threshold = float(np.clip(settings.threshold, 0.0, 1.0))
    if settings.mode == DitherMode.THRESHOLD:
        bits = lum >= threshold
    elif settings.mode in BAYER_MATRICES:
        matrix = BAYER_MATRICES[settings.mode]
        bits = ordered_dither(
            lum, matrix, threshold, settings.dither_strength)
    elif settings.mode == DitherMode.ORDERED_CUSTOM:
        if settings.threshold_matrix is None:
            raise ValueError("Custom ordered mode requires a threshold matrix")
        bits = ordered_dither(
            lum,
            settings.threshold_matrix,
            threshold,
            settings.dither_strength,
        )
    elif settings.mode == DitherMode.PATTERN:
        bits = pattern_dither(
            lum,
            settings.pattern_set or CROSS_PATTERN_5X5,
            threshold,
            settings.dither_strength,
        )
    else:
        raise ValueError(f"Unsupported dither mode: {settings.mode}")

    if settings.invert:
        bits = ~bits
    dark = np.asarray(settings.dark_color, dtype=np.uint8)
    light = np.asarray(settings.light_color, dtype=np.uint8)
    if dark.shape != (3,) or light.shape != (3,):
        raise ValueError("Dark and light colours must each contain three channels")
    logical_rgb = np.where(bits[..., None], light, dark).astype(np.uint8)
    return _compose_rgba(logical_rgb, rgba, pixel_size)


def process_palette_dither(image: Image.Image, settings: DitherSettings,
                           palette: PaletteRamp) -> np.ndarray:
    """Apply ordered multi-level quantization using a luminance-sorted palette.

    Pattern mode intentionally remains a 1-bit operation because its bitmap
    levels describe the two-colour visual structure directly.
    """
    if settings.mode == DitherMode.PATTERN:
        raise ValueError("Pattern mode only supports two-colour output")
    rgba, pixel_size, luminance = _prepare_luminance(image, settings)
    if settings.mode == DitherMode.THRESHOLD:
        matrix: ThresholdMatrix | np.ndarray = np.array([[0]], dtype=np.int32)
    elif settings.mode in BAYER_MATRICES:
        matrix = BAYER_MATRICES[settings.mode]
    elif settings.mode == DitherMode.ORDERED_CUSTOM:
        if settings.threshold_matrix is None:
            raise ValueError("Custom ordered mode requires a threshold matrix")
        matrix = settings.threshold_matrix
    else:
        raise ValueError(f"Unsupported palette dither mode: {settings.mode}")
    indices = ordered_quantize_indices(
        luminance,
        matrix,
        palette.count,
        settings.threshold,
        0.0 if settings.mode == DitherMode.THRESHOLD
        else settings.dither_strength,
    )
    if settings.invert:
        indices = palette.count - 1 - indices
    colors = np.asarray(palette.colors, dtype=np.uint8)
    logical_rgb = colors[indices]
    return _compose_rgba(logical_rgb, rgba, pixel_size)
