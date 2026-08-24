# Soul-Convert

A retro pixel art converter desktop app built with Python and PyQt6.

Soul-Convert turns ordinary images into pixel art with adjustable pixel size,
classic color palettes, dithering, CRT effects, glitch effects, and RPG-style
dialog overlays.

## Features

- Original-color mode with no palette quantization, plus 18 retro palettes
- 1-bit Threshold, ordered Bayer dithering (2x2, 4x4, and 8x8),
  loadable custom threshold matrices, and Cross pattern dithering
- Adjustable 1–5 px pixel size, brightness, contrast, saturation, dithering, and erosion
- 1-bit threshold, gamma, dither strength, invert, custom dark/light colours,
  original-size output, and alpha preservation
- 1-bit two-colour output derived from any of the 18 built-in palettes
- Diagonal, Checker, Grid, and Clustered Dot ordered-matrix presets
- Ordered 2-, 4-, 8-, or full-palette quantization for Threshold, Bayer,
  and Custom Matrix modes
- Visual 1x1–16x16 Matrix editor with live image preview, threshold thumbnail,
  rank, shuffle, rotate, flip, reset, and JSON load/save operations
- CRT, glitch, palette-cycle, ghost, and dither-fade effects
- Drag-and-drop image loading
- Framed and raw PNG export
- macOS-friendly launcher

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Run the algorithm tests with:

```bash
python -m unittest discover -s tests -v
```

## Custom threshold matrices

Choose `Custom Matrix`, then load a UTF-8 JSON file. Square and
non-square matrices are supported; `width` and `height` are optional but are
validated when present.

The Custom Matrix panel also includes Diagonal, Checker, Grid, and Clustered
Dot presets. In every 1-bit mode, `双色来源` can use custom colours or derive
the perceptually darkest and lightest colours from any built-in palette.

When a built-in palette is selected, `输出色阶` can produce 2, 4, 8, or all
available palette colours. A palette with fewer colours automatically uses its
actual count. Cross Pattern remains a strict two-colour 1-bit mode.

```json
{
  "name": "Diagonal 3x3",
  "width": 3,
  "height": 3,
  "matrix": [
    [0, 6, 3],
    [4, 1, 7],
    [8, 5, 2]
  ]
}
```

A ready-to-load example is available at
`examples/matrices/diagonal_3x3.json`.

The `编辑…` button opens the visual Matrix editor. Every valid cell change is
applied to the main image preview immediately. Cancel restores the Matrix that
was active when the editor opened; OK keeps the edited Matrix. JSON files saved
from the editor can be loaded again without losing name, dimensions, or values.

For PyCharm and macOS setup details, see [README_MACOS.md](README_MACOS.md).
