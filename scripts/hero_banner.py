#!/usr/bin/env python3
"""Render the 1600x520 SPLAT-GS README banner."""

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, S = 1600, 520, 2
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "banner.png"

BG = (8, 10, 15)
INK = (244, 245, 247)
MUTED = (140, 150, 168)
BLUE = (76, 141, 255)
TEAL = (127, 224, 195)
RED = (230, 57, 70)

F_XB = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-ExtraBold.ttf"
F_B = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf"
F_SB = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-SemiBold.ttf"
F_R = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"

_f = {}


def font(path, size):
    key = (path, size)
    if key not in _f:
        _f[key] = ImageFont.truetype(path, int(size * S))
    return _f[key]


def T(d, x, y, text, fpath, size, fill, anchor="la"):
    d.text((int(x * S), int(y * S)), text, font=font(fpath, size), fill=fill, anchor=anchor)


def line(d, pts, fill, width=1):
    d.line([(int(x * S), int(y * S)) for x, y in pts], fill=fill, width=max(1, int(width * S)))


def ring(d, cx, cy, r, fill, width=1, start=0, end=360):
    box = [int((cx - r) * S), int((cy - r) * S), int((cx + r) * S), int((cy + r) * S)]
    d.arc(box, start=start, end=end, fill=fill, width=max(1, int(width * S)))


def held_out_emblem(size):
    """A real held-out render from the study (orchids, B650) cropped to a circle."""
    src = Image.open(ROOT / "results" / "fig_paper_qual.png").convert("RGB")
    # orchids B650 held-out render panel (top row, 4th column) in the 2048x1620 figure
    tile = src.crop((1542, 46, 2037, 416))
    side = min(tile.size)
    left = (tile.width - side) // 2
    top = (tile.height - side) // 2
    tile = tile.crop((left, top, left + side, top + side)).resize((size * S, size * S), Image.Resampling.LANCZOS)
    mask = Image.new("L", tile.size, 0)
    ImageDraw.Draw(mask).ellipse([0, 0, tile.width - 1, tile.height - 1], fill=255)
    out = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    out.paste(tile, (0, 0), mask)
    # faint inner rim so the render reads as a lens, not a sticker
    rim = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    rd = ImageDraw.Draw(rim)
    rd.ellipse([10, 10, tile.width - 11, tile.height - 11], outline=(10, 16, 30, 170), width=int(6 * S))
    out = Image.alpha_composite(out, rim)
    return out


def render():
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    # grid
    for x in range(0, W + 1, 40):
        line(d, [(x, 0), (x, H)], (13, 16, 23) if (x // 40) % 4 else (17, 21, 29))
    for y in range(0, H + 1, 40):
        line(d, [(0, y), (W, y)], (13, 16, 23) if (y // 40) % 4 else (17, 21, 29))

    # blue glow behind the emblem
    glow = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cx, cy = 1310, 258
    for r in range(420, 0, -12):
        t = 1 - r / 420
        gd.ellipse([cx * S - int(r * S), cy * S - int(r * S), cx * S + int(r * S), cy * S + int(r * S)],
                   fill=(int(14 * t * 0.55), int(30 * t * 0.55), int(72 * t * 0.55)))
    img = Image.blend(img, glow, 0.75)
    d = ImageDraw.Draw(img)

    # rings
    ring(d, cx, cy, 190, (42, 48, 62), 1)
    ring(d, cx, cy, 168, (28, 40, 66), 2)
    ring(d, cx, cy, 168, BLUE, 3, 208, 268)
    ring(d, cx, cy, 202, (26, 31, 42), 1)
    for ang in range(0, 360, 45):
        a = math.radians(ang)
        line(d, [(cx + math.cos(a) * 194, cy + math.sin(a) * 194), (cx + math.cos(a) * 202, cy + math.sin(a) * 202)],
             (40, 66, 118) if ang % 90 else BLUE, 1)

    # emblem
    size = 300
    e = held_out_emblem(size)
    img.paste(e, (int(cx * S - e.width / 2), int(cy * S - e.height / 2)), e)
    d = ImageDraw.Draw(img)

    # top micro
    d.rectangle([72 * S, 56 * S, 80 * S, 64 * S], fill=BLUE)
    T(d, 94, 52, "SPARSE-VIEW 3DGS / PAIRED EMPIRICAL STUDY", F_SB, 19, (160, 170, 188))

    # wordmark
    big = 118
    T(d, 68, 124, "SPLAT", F_XB, big, BLUE)
    off = font(F_XB, big).getlength("SPLAT") / S
    T(d, 68 + off + 6, 124, "-GS", F_XB, big, INK)

    # tagline + copy
    T(d, 76, 296, "Splat budget vs sparse views.", F_B, 35, INK)
    T(d, 78, 350, "What one densification threshold (150k vs 650k Gaussians) changes", F_R, 22, (158, 168, 186))
    T(d, 78, 382, "across 144 paired cells on the eight LLFF scenes.", F_R, 22, (158, 168, 186))

    # bottom proof row
    line(d, [(76, 438), (1010, 438)], (30, 46, 76), 1)
    line(d, [(76, 438), (300, 438)], BLUE, 2)
    T(d, 76, 466, "144 PAIRED CELLS", F_SB, 19, BLUE)
    T(d, 292, 466, "/ 3 VIEW COUNTS", F_SB, 19, INK)
    T(d, 512, 466, "/ ONE 4 GB GPU", F_SB, 19, TEAL)
    T(d, 1528, 464, "github.com/lw-xiong/splat-gs", F_R, 20, (148, 158, 176), "ra")

    out = img.resize((W, H), Image.Resampling.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.save(OUT, optimize=True)
    print("wrote", OUT, OUT.stat().st_size, out.size)


if __name__ == "__main__":
    render()
