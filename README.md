# Soul-Convert

A retro pixel art converter desktop app built with Python and PyQt6.

Soul-Convert turns ordinary images into pixel art with adjustable pixel size,
classic color palettes, dithering, CRT effects, glitch effects, and RPG-style
dialog overlays.

## Features

- Original-color mode with no palette quantization, plus 18 retro palettes
- Adjustable 1–5 px pixel size, brightness, contrast, saturation, dithering, and erosion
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

For PyCharm and macOS setup details, see [README_MACOS.md](README_MACOS.md).
