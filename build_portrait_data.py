"""Create the canvas data used by the Living ASCII Portrait page.

The source image is composited onto a 1024 x 576 black canvas first, so input
images do not need to have the same dimensions as the animation canvas.
"""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent
IMG_PATH = Path(r"C:\Users\saipe\OneDrive\Desktop\profile.png")
OUT_JS = PROJECT_DIR / "portrait-data.js"

COLS, ROWS = 220, 92
W, H = 1024, 576
CELL_W, CELL_H = W / COLS, H / ROWS
RAMP = " .,:;-~=+*!?#%@08&$"

R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BINDI, R_HAND, R_BODY = range(1, 8)

# These are broad, natural eye/face anchors for the supplied centred portrait.
# They are metadata for the animation; the original image pixels remain intact.
FACE_CENTER = (0.49, 0.43)
EYES = {
    "left": {"cx": 0.447, "cy": 0.365, "rx": 0.043, "ry": 0.025},
    "right": {"cx": 0.539, "cy": 0.378, "rx": 0.041, "ry": 0.025},
}


def clamp(value, low, high):
    return max(low, min(high, value))


def load_on_canvas(path):
    """Fit an RGBA image inside the portrait canvas without stretching it."""
    if not path.is_file():
        raise FileNotFoundError(f"Portrait image was not found: {path}")

    with Image.open(path) as source:
        rgba = source.convert("RGBA")

    scale = min(W / rgba.width, H / rgba.height)
    size = (round(rgba.width * scale), round(rgba.height * scale))
    resized = rgba.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    position = ((W - size[0]) // 2, (H - size[1]) // 2)
    canvas.alpha_composite(resized, position)
    alpha = Image.new("L", (W, H), 0)
    alpha.paste(resized.getchannel("A"), position)
    return canvas.convert("RGB"), alpha


def cell_bounds(column, row):
    x0 = int(column * CELL_W)
    x1 = max(x0 + 1, int((column + 1) * CELL_W))
    y0 = int(row * CELL_H)
    y1 = max(y0 + 1, int((row + 1) * CELL_H))
    return x0, x1, y0, y1


def classify_region(cx, cy, luminance, alpha):
    """Use gentle generic regions, preserving the supplied image's likeness."""
    if cy > H * 0.64:
        return R_BODY

    # Dark opaque detail above the shoulders is usually hair. It receives the
    # lightest animation treatment while all skin stays stable as the face.
    if alpha > 28 and luminance < 72 and cy < H * 0.68:
        return R_HAIR
    return R_FACE


def hair_metadata(cx, cy, alpha_array, row, column):
    face_x = FACE_CENTER[0] * W
    face_y = FACE_CENTER[1] * H
    distance = math.hypot(cx - face_x, (cy - face_y) * 0.86)
    weight = clamp((distance - 38) / 205, 0.12, 0.72)
    if cy > H * 0.48:
        weight = min(0.9, weight * 1.15)

    if cy < H * 0.25:
        zone = 0
    elif cx < face_x:
        zone = 1 if cy < H * 0.62 else 3
    else:
        zone = 2 if cy < H * 0.62 else 4

    strand = int((cx + math.sin(cy * 0.015) * 22) / 30) % 16
    neighbor = max(0, column - 2) if cx < face_x else min(COLS - 1, column + 2)
    nx0, nx1, ny0, ny1 = cell_bounds(neighbor, row)
    edge = int(alpha_array[ny0:ny1, nx0:nx1].mean() < 14)
    return round(weight * 100), strand, zone, edge


def build_cells(rgb, alpha_image):
    grayscale = rgb.convert("L")
    smooth = grayscale.filter(ImageFilter.GaussianBlur(radius=1.7))
    raw = np.asarray(grayscale, dtype=float)
    softened = np.asarray(smooth, dtype=float)
    alpha = np.asarray(alpha_image, dtype=float)
    cells = []

    for row in range(ROWS):
        for column in range(COLS):
            x0, x1, y0, y1 = cell_bounds(column, row)
            raw_tile = raw[y0:y1, x0:x1]
            alpha_tile = alpha[y0:y1, x0:x1]
            coverage = alpha_tile.mean()
            if coverage < 7:
                continue

            value = 0.50 * softened[y0:y1, x0:x1].mean()
            value += 0.35 * raw_tile.mean() + 0.15 * np.percentile(raw_tile, 90)
            value *= coverage / 255
            cx, cy = (column + 0.5) * CELL_W, (row + 0.5) * CELL_H
            region = classify_region(cx, cy, value, coverage)

            if value < 8:
                continue

            # Preserve deep shadows while giving mid-tones enough density for a
            # recognizable ASCII portrait on a black background.
            shaped = min(255, max(0, (value - 3) * 1.28))
            if shaped < 10:
                continue

            glyph = clamp(int((shaped / 255) ** 0.9 * (len(RAMP) - 1)), 1, len(RAMP) - 1)
            luminance = int(clamp(46 + shaped * 0.82, 0, 255))
            hair_weight = strand = zone = edge = 0
            if region == R_HAIR:
                hair_weight, strand, zone, edge = hair_metadata(cx, cy, alpha, row, column)

            # Packed as [column, row, glyph, luminance, region, hair weight,
            # strand, zone, edge, reserved], matching wallpaper.js.
            cells.append([
                column, row, glyph, luminance, region, hair_weight,
                strand, zone, edge, 0,
            ])
    return cells


def save_preview(cells, rgb):
    preview = Image.new("RGB", (1280, 720), "black")
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 9)
    except OSError:
        font = ImageFont.load_default()

    for column, row, glyph, lum, *_ in cells:
        draw.text((column * 1280 / COLS, row * 720 / ROWS), RAMP[glyph], fill=(lum,) * 3, font=font)




def main():
    rgb, alpha = load_on_canvas(IMG_PATH)
    cells = build_cells(rgb, alpha)
    payload = {
        "cols": COLS,
        "rows": ROWS,
        "srcW": W,
        "srcH": H,
        "ramp": RAMP,
        "faceCenter": FACE_CENTER,
        "eyes": EYES,
        "cells": cells,
    }
    OUT_JS.write_text(
        "// Auto-generated from the configured portrait image.\n"
        f"window.PORTRAIT_DATA = {json.dumps(payload, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    save_preview(cells, rgb)
    print(f"Exported {len(cells)} cells from {IMG_PATH.name}")
    print(f"Wrote {OUT_JS.name} ({OUT_JS.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
