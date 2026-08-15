# -*- coding: utf-8 -*-
"""Pixel conversion engine.

Faithful Python/numpy port of the algorithms used by
https://pixel-converter.ameniwa.com/ (extracted from its JS bundle):

* fit to 600px, downscale w/ smoothing -> adjust -> palette quantize
  (nearest squared-RGB, or Floyd-Steinberg when dither > 0) -> upscale nearest
* adjust(): brightness add -> contrast (259 formula) -> saturation (Rec.709)
* erode(): morphological darkest-of-4-neighbours, run on a 1280px fit
* FX: glitch / CRT / palette cycle / ghost / bayer dither-fade, all operating
  on the upscaled image; alpha < 30 treated as transparent throughout.
"""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image

ALPHA_CUT = 30
PREVIEW_FIT = 600
ERODE_FIT = 1280

BAYER4 = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
    dtype=np.int32,
)


def fit_dims(w: int, h: int, limit: int) -> tuple[int, int]:
    if w > limit or h > limit:
        s = min(limit / w, limit / h)
        w = int(math.floor(w * s))
        h = int(math.floor(h * s))
    return max(1, w), max(1, h)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def adjust(arr: np.ndarray, brightness: float, contrast: float,
           saturation: float) -> np.ndarray:
    """Port of I1(). In-place on an HxWx4 uint8 array."""
    if brightness == 0 and contrast == 0 and saturation == 1:
        return arr
    z = 259.0 * (contrast + 255.0) / (255.0 * (259.0 - contrast))
    rgb = arr[..., :3]
    mask = arr[..., 3] >= ALPHA_CUT
    v = rgb[mask].astype(np.float64)
    v += brightness
    v = z * (v - 128.0) + 128.0
    p = _luminance(v)
    v = p[:, None] + saturation * (v - p[:, None])
    rgb[mask] = np.clip(v + 0.5, 0, 255).astype(np.uint8)
    return arr


def erode(arr: np.ndarray, iterations: int) -> np.ndarray:
    """Port of $1(): each pixel takes the darkest of its 4 neighbours."""
    for _ in range(iterations):
        a = arr[..., 3]
        lum = _luminance(arr[..., :3].astype(np.float64))
        lum = np.where(a >= ALPHA_CUT, lum, np.inf)
        h, w = lum.shape
        pad_l = np.pad(lum, 1, mode="constant", constant_values=np.inf)
        pad_c = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="constant")
        best_l = lum
        best = arr.copy()
        for oy, ox in ((0, 1), (2, 1), (1, 0), (1, 2)):  # up/down/left/right
            nl = pad_l[oy:oy + h, ox:ox + w]
            nb = pad_c[oy:oy + h, ox:ox + w]
            take = nl < best_l
            best_l = np.where(take, nl, best_l)
            best[take] = nb[take]
        best[a < ALPHA_CUT] = arr[a < ALPHA_CUT]
        arr = best
    return arr


def quantize_indices(rgb: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """Port of W1(): nearest palette index by squared RGB distance."""
    flat = rgb.reshape(-1, 3).astype(np.int32)
    p = pal.astype(np.int32)
    out = np.empty(flat.shape[0], dtype=np.int64)
    step = 65536
    for i in range(0, flat.shape[0], step):
        c = flat[i:i + step]
        d = ((c[:, None, :] - p[None, :, :]) ** 2).sum(axis=-1)
        out[i:i + step] = d.argmin(axis=1)
    return out.reshape(rgb.shape[:2])


def fs_dither(arr: np.ndarray, pal: np.ndarray, strength: float) -> np.ndarray:
    """Port of F1(): Floyd-Steinberg error diffusion toward the palette."""
    h, w = arr.shape[:2]
    buf = arr[..., :3].astype(np.float64)
    alpha = arr[..., 3]
    rgb = arr[..., :3]
    p = pal.astype(np.float64)
    for y in range(h):
        for x in range(w):
            if alpha[y, x] < ALPHA_CUT:
                continue
            r = min(255.0, max(0.0, buf[y, x, 0]))
            g = min(255.0, max(0.0, buf[y, x, 1]))
            b = min(255.0, max(0.0, buf[y, x, 2]))
            d = (p[:, 0] - r) ** 2 + (p[:, 1] - g) ** 2 + (p[:, 2] - b) ** 2
            i = int(d.argmin())
            nr, ng, nb = p[i]
            rgb[y, x] = (nr, ng, nb)
            er = (r - nr) * strength
            eg = (g - ng) * strength
            eb = (b - nb) * strength
            if x + 1 < w:
                buf[y, x + 1] += (er * 7 / 16, eg * 7 / 16, eb * 7 / 16)
            if y + 1 < h:
                if x > 0:
                    buf[y + 1, x - 1] += (er * 3 / 16, eg * 3 / 16, eb * 3 / 16)
                buf[y + 1, x] += (er * 5 / 16, eg * 5 / 16, eb * 5 / 16)
                if x + 1 < w:
                    buf[y + 1, x + 1] += (er / 16, eg / 16, eb / 16)
    return arr




def convert(image: Image.Image, pixel_size: int, palette: np.ndarray | None,
            brightness: float = 0, contrast: float = 0, saturation: float = 1.0,
            dither: float = 0.0, erode_k: int = 0) -> np.ndarray:
    """Full pipeline (port of Ta()). Returns an RGBA uint8 array of (rt, k)."""
    iw, ih = image.size
    rt, k = fit_dims(iw, ih, PREVIEW_FIT)
    src = image.convert("RGBA")
    if erode_k > 0:
        ew, eh = fit_dims(iw, ih, ERODE_FIT)
        big = np.array(src.resize((ew, eh), Image.LANCZOS), dtype=np.uint8)
        src = Image.fromarray(erode(big, erode_k), "RGBA")
    w = max(1, rt // pixel_size)
    ut = max(1, k // pixel_size)
    small = src.resize((w, ut), Image.BILINEAR)
    arr = np.array(small, dtype=np.uint8)
    adjust(arr, brightness, contrast, saturation)
    if palette is not None:
        if dither > 0:
            fs_dither(arr, palette, dither)
        else:
            idx = quantize_indices(arr[..., :3], palette)
            mask = arr[..., 3] >= ALPHA_CUT
            arr[..., :3][mask] = palette[idx[mask]]
    base = Image.fromarray(arr, "RGBA").resize((rt, k), Image.NEAREST)
    return np.array(base, dtype=np.uint8)


# --------------------------------------------------------------- FX (per frame)

def fx_crt(a: np.ndarray, spacing: int = 2, width: int = 1,
           shift: int = 1) -> np.ndarray:
    """Port of j0(), enhanced: configurable scanlines + chroma shift.

    spacing: rows between scanline group starts (default 2 = every 2nd row)
    width:   consecutive dimmed rows per group   (default 1)
    shift:   horizontal pixel offset for R/B channels  (default 1)
    """
    h, w = a.shape[:2]
    spacing = max(1, min(16, int(spacing)))
    width = max(1, min(16, int(width)))
    shift = max(0, min(w // 2, int(shift)))
    mask = (np.arange(h) % spacing) < width
    fac = np.where(mask, 0.65, 1.0)[:, None]
    # R shifted left  (column - shift), B shifted right (column + shift)
    r = np.empty_like(a[..., 0])
    b = np.empty_like(a[..., 2])
    if shift == 0:
        r[:] = a[..., 0]
        b[:] = a[..., 2]
    else:
        r[:, shift:] = a[:, :-shift, 0]
        r[:, :shift] = a[:, :1, 0]
        b[:, :-shift] = a[:, shift:, 2]
        b[:, -shift:] = a[:, -1:, 2]
    out = a.copy()
    out[..., 0] = np.clip(np.rint(r * fac), 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(np.rint(a[..., 1] * fac), 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(np.rint(b * fac), 0, 255).astype(np.uint8)
    return out


def fx_palette_cycle(a: np.ndarray, pal: np.ndarray, frame: int) -> np.ndarray:
    """Port of M0(): shift exact palette colours by frame % len."""
    n = len(pal)
    c = frame % n
    out = a.copy()
    if c == 0:
        return out
    p32 = pal.astype(np.uint32)
    keys = (p32[:, 0] << 16) | (p32[:, 1] << 8) | p32[:, 2]
    akey = (a[..., 0].astype(np.uint32) << 16) | \
           (a[..., 1].astype(np.uint32) << 8) | a[..., 2].astype(np.uint32)
    for i in range(n):
        m = akey == keys[i]
        if m.any():
            out[..., :3][m] = pal[(i + c) % n]
    return out


def fx_ghost(a: np.ndarray, frame: int) -> np.ndarray:
    """Port of D0(): blend 0.7*current + 0.3*offset image."""
    t = (frame * 0.12) % (2 * math.pi)
    dx = round(math.cos(t) * 3)
    dy = round(math.sin(t) * 2)
    h, w = a.shape[:2]
    out = a.copy()
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    if x1 > x0 and y1 > y0:
        dst = a[y0:y1, x0:x1, :3].astype(np.float64)
        src = a[y0 - dy:y1 - dy, x0 - dx:x1 - dx, :3].astype(np.float64)
        out[y0:y1, x0:x1, :3] = np.clip(
            np.rint(dst * 0.7 + src * 0.3), 0, 255).astype(np.uint8)
    return out


def fx_dither_fade(a: np.ndarray, frame: int) -> np.ndarray:
    """Port of O0(): darken bayer-pattern pixels above animated threshold."""
    c = 8 + math.sin(frame * 0.15) * 6
    h, w = a.shape[:2]
    tiled = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    m = tiled > c
    out = a.copy()
    rgb = out[..., :3].astype(np.float64)
    rgb[m] *= 0.3
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return out


def fx_glitch(a: np.ndarray, pixel_size: int,
              rnd: random.Random | None = None) -> np.ndarray:
    """Port of z0(): horizontal RGB split + random displaced slices."""
    rnd = rnd or random
    h, w = a.shape[:2]
    o = pixel_size
    c = max(o, round(o * 1.5))
    out = a.copy()
    idx_r = np.clip(np.arange(w) + c, 0, w - 1)
    idx_b = np.clip(np.arange(w) - c, 0, w - 1)
    out[..., 0] = a[..., 0][:, idx_r]
    out[..., 2] = a[..., 2][:, idx_b]
    snap = out.copy()
    for _ in range(8 + rnd.randrange(8)):
        p = rnd.random() < 0.5
        m = int(rnd.random() * h / o) * o
        bh = ((1 + rnd.randrange(2)) if p else (3 + rnd.randrange(4))) * o
        nt = o * 6 if p else o * 2
        z = round((rnd.random() - 0.5) * 2 * nt)
        y0, y1 = m, min(h, m + bh)
        if y1 <= y0:
            continue
        row = snap[y0:y1]
        shifted = np.zeros_like(row)
        if z >= 0:
            shifted[:, z:, :] = row[:, :w - z, :]
            if z > 0:
                shifted[:, :z, 3] = row[:, :z, 3]
        else:
            shifted[:, :w + z, :] = row[:, -z:, :]
            shifted[:, w + z:, 3] = row[:, w + z:, 3]
        out[y0:y1] = shifted
    return out
