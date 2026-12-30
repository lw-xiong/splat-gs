#!/usr/bin/env python3
"""Render the SPLAT-GS hero film: 1280x720, 60 fps, 20 s, silent.

Beats
-----
01 0.0-3.2   title lockup + held-out render emblem
02 3.2-6.7   headline: B150 vs B650 at 3, 6 and 9 views
03 6.7-10.2  the exception: fortress reverses sign with view count
04 10.2-13.7 controls: strict cap and exposure-corrected 3DGS
05 13.7-17.2 check it: scripts/check_results.py passes
06 17.2-20.0 close: no new method, no state-of-the-art claim

Rendered with Pillow only, encoded with ffmpeg libx264.
"""

import math
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DURATION = 1280, 720, 60, 20.0
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "assets"
MP4 = OUT_DIR / "hero-film.mp4"
STILL = OUT_DIR / "hero-film-still.png"

BG = (9, 11, 16)
PANEL = (15, 18, 25)
PANEL_2 = (20, 24, 33)
RULE = (35, 41, 53)
INK = (244, 245, 247)
MUTED = (136, 146, 164)
BLUE = (76, 141, 255)
BLUE_DARK = (60, 86, 140)
TEAL = (127, 224, 195)
RED = (230, 57, 70)
RED_DARK = (109, 30, 43)

F_MONO_B = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf"
F_MONO_R = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"
F_MONO_XB = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-ExtraBold.ttf"
F_MONO_SB = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-SemiBold.ttf"

_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


def ease_out(t):
    return 1 - (1 - max(0.0, min(1.0, t))) ** 3


def ease_in_out(t):
    t = max(0.0, min(1.0, t))
    return 3 * t * t - 2 * t * t * t


def ramp(t, start, dur):
    return ease_out((t - start) / dur) if dur else float(t >= start)


def mix(c1, c2, p):
    p = max(0.0, min(1.0, p))
    return tuple(int(c1[i] + (c2[i] - c1[i]) * p) for i in range(3))


def fade(col, p):
    return mix(BG, col, p)


def text(d, xy, s, f, fill=INK, anchor="la"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def typed(s, t, start, cps=42):
    n = int(max(0.0, t - start) * cps)
    return s[: max(0, min(len(s), n))]


def backdrop():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    for x in range(0, W + 1, 64):
        d.line([(x, 0), (x, H)], fill=(14, 17, 24) if (x // 64) % 4 else (18, 22, 31))
    for y in range(0, H + 1, 64):
        d.line([(0, y), (W, y)], fill=(14, 17, 24) if (y // 64) % 4 else (18, 22, 31))
    return img, d


def topbar(d, num, label, accent=BLUE):
    text(d, (56, 46), num, font(F_MONO_B, 16), accent, "lm")
    text(d, (86, 46), label, font(F_MONO_SB, 16), MUTED, "lm")
    d.line([(56, 66), (W - 56, 66)], fill=RULE, width=1)


def bottom_url(d):
    text(d, (W - 56, H - 40), "github.com/lw-xiong/splat-gs", font(F_MONO_R, 15), (122, 132, 150), "rm")
    text(d, (56, H - 40), "SPLAT-GS", font(F_MONO_SB, 15), (122, 132, 150), "lm")


def slot(d, x, y, w, h, t, start, fill=PANEL, outline=RULE):
    p = ramp(t, start, 0.35)
    if p <= 0:
        return
    off = int((1 - p) * 18)
    d.rounded_rectangle([x, y + off, x + w, y + off + h], radius=10, fill=fill, outline=outline, width=1)


def check_p(d, cx, cy, r, p, color=TEAL, width=5):
    p = max(0.0, min(1.0, p))
    if p <= 0:
        return
    a = (cx - r * 0.55, cy)
    b = (cx - r * 0.1, cy + r * 0.45)
    c = (cx + r * 0.6, cy - r * 0.5)
    if p <= 0.45:
        q = p / 0.45
        d.line([a, (a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q)], fill=color, width=width)
    else:
        q = (p - 0.45) / 0.55
        d.line([a, b, (b[0] + (c[0] - b[0]) * q, b[1] + (c[1] - b[1]) * q)], fill=color, width=width, joint="curve")


def render_emblem(diameter):
    src = Image.open(ROOT / "results" / "fig_paper_qual.png").convert("RGB")
    tile = src.crop((1542, 46, 2037, 416))
    side = min(tile.size)
    left, top = (tile.width - side) // 2, (tile.height - side) // 2
    tile = tile.crop((left, top, left + side, top + side)).resize((diameter, diameter), Image.Resampling.LANCZOS)
    mask = Image.new("L", tile.size, 0)
    ImageDraw.Draw(mask).ellipse([0, 0, diameter - 1, diameter - 1], fill=255)
    out = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    out.paste(tile, (0, 0), mask)
    return out


EMBLEM = None


def beat1(img, d, t):
    topbar(d, "01", "SPARSE-VIEW 3DGS / PAIRED EMPIRICAL STUDY")
    p = ramp(t, 0.08, 0.7)
    if p > 0:
        off = int((1 - p) * 26)
        big = font(F_MONO_XB, 128)
        text(d, (56, 138 + off), "SPLAT", big, fade(BLUE, p))
        text(d, (56 + big.getlength("SPLAT") + 6, 138 + off), "-GS", big, fade(INK, p))
    p2 = ramp(t, 0.42, 0.55)
    if p2 > 0:
        off = int((1 - p2) * 16)
        text(d, (60, 332 + off), "Splat budget vs sparse views.", font(F_MONO_B, 34), fade(INK, p2))
    p3 = ramp(t, 0.70, 0.55)
    if p3 > 0:
        off = int((1 - p3) * 14)
        text(d, (60, 392 + off), "One densification threshold, 144 paired cells.", font(F_MONO_R, 21), fade(MUTED, p3))
    if t > 1.0:
        q = ease_in_out(min(1, (t - 1.0) / 1.8))
        text(d, (60, 600), "REVISION 5", font(F_MONO_SB, 15), fade(MUTED, ramp(t, 1.0, 0.4)), "lm")
        wdt = int(240 * q)
        d.rectangle([60, 616, 60 + wdt, 622], fill=BLUE_DARK)
        d.rectangle([60, 616, 60 + wdt, 619], fill=BLUE)
    pe = ramp(t, 0.35, 0.7)
    if pe > 0 and EMBLEM is not None:
        cx, cy = 1010, 330
        for r, col, w in [(178, (42, 48, 62), 1), (156, (28, 40, 66), 2), (190, (26, 31, 42), 1)]:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)
        d.arc([cx - 156, cy - 156, cx + 156, cy + 156], 208, 268, fill=BLUE, width=3)
        e = EMBLEM.resize((280, 280), Image.Resampling.LANCZOS)
        img.paste(e, (cx - 140, cy - 140), e)


def beat2(img, d, t):
    topbar(d, "02", "HEADLINE")
    text(d, (56, 92), "Raise the budget: gains at every view count", font(F_MONO_B, 28), fade(INK, ramp(t, 0.05, 0.4)))
    text(d, (56, 132), "8-scene mean held-out PSNR, 3 seeds per cell (dB)", font(F_MONO_R, 17), fade(MUTED, ramp(t, 0.15, 0.4)))
    base_y, top_y = 560, 250
    scale = (base_y - top_y) / 10.0  # 15..25 dB
    if ramp(t, 0.25, 0.4) > 0:
        for tv in (16, 18, 20, 22):
            ty = base_y - (tv - 15.0) * ((base_y - top_y) / 10.0)
            d.line([(96, ty), (104, ty)], fill=(70, 80, 98), width=1)
            text(d, (88, ty), str(tv), font(F_MONO_R, 13), fade((140, 150, 168), ramp(t, 0.25, 0.4)), "rm")
    groups = [(3, 17.66, 18.14, "+0.48"), (6, 20.03, 21.38, "+1.35"), (9, 20.39, 22.89, "+2.50")]
    gx = [230, 640, 1050]
    d.line([(100, base_y), (W - 100, base_y)], fill=(58, 66, 82), width=2)
    for i, ((views, a, b, delta), cx) in enumerate(zip(groups, gx)):
        for j, (val, col, label) in enumerate([(a, BLUE_DARK, "B150"), (b, BLUE, "B650")]):
            p = ramp(t, 0.35 + i * 0.35 + j * 0.12, 0.65)
            if p <= 0:
                continue
            h = (val - 15.0) * scale * p
            x0 = cx - 78 + j * 82
            d.rectangle([x0, base_y - h, x0 + 70, base_y], fill=col)
            if j == 0:
                d.rectangle([x0, base_y - h, x0 + 70, base_y - h + 3], fill=(92, 126, 196))
            else:
                d.rectangle([x0, base_y - h, x0 + 70, base_y - h + 3], fill=(150, 190, 255))
            if p > 0.85:
                text(d, (x0 + 35, base_y - h - 12), f"{val:.2f}", font(F_MONO_SB, 19), INK, "mb")
                if i == 0:
                    text(d, (x0 + 35, base_y + 18), label, font(F_MONO_R, 14), MUTED, "ma")
        pd = ramp(t, 1.1 + i * 0.35, 0.45)
        if pd > 0:
            text(d, (cx, 182), delta, font(F_MONO_XB, 32), fade(TEAL, pd), "ma")
            text(d, (cx, 214), "dB", font(F_MONO_R, 15), fade(MUTED, pd), "ma")
        text(d, (cx, base_y + 46), f"{views} views", font(F_MONO_B, 20), fade(INK, ramp(t, 0.2 + i * 0.1, 0.35)), "ma")


def beat3(img, d, t):
    topbar(d, "03", "THE EXCEPTION")
    text(d, (56, 92), "fortress goes the other way", font(F_MONO_B, 28), fade(INK, ramp(t, 0.05, 0.4)))
    text(d, (56, 132), "Δ PSNR, B650 − B150 (dB), scene means over 3 seeds", font(F_MONO_R, 17), fade(MUTED, ramp(t, 0.15, 0.4)))
    axis_x, y0 = 640, 250
    d.line([(axis_x, 210), (axis_x, 610)], fill=(58, 66, 82), width=2)
    px_per_db = 92
    rows = [(3, -2.42, "−2.42 dB"), (6, -1.35, "−1.35 dB"), (9, 0.65, "+0.65 dB")]
    for i, (views, val, label) in enumerate(rows):
        y = y0 + 60 + i * 110
        text(d, (56, y), f"{views} views", font(F_MONO_B, 20), fade(INK, ramp(t, 0.2 + i * 0.12, 0.35)), "lm")
        p = ramp(t, 0.5 + i * 0.4, 0.7)
        if p <= 0:
            continue
        w = abs(val) * px_per_db * p
        col = RED if val < 0 else TEAL
        if val < 0:
            d.rectangle([axis_x - w, y - 18, axis_x, y + 18], fill=RED_DARK if val > -2 else (128, 32, 44))
            d.rectangle([axis_x - w, y - 18, axis_x - w + 3, y + 18], fill=col)
            text(d, (axis_x - w - 14, y), label, font(F_MONO_SB, 24), fade(INK, p), "rm")
        else:
            d.rectangle([axis_x, y - 18, axis_x + w, y + 18], fill=(34, 96, 82))
            d.rectangle([axis_x + w - 3, y - 18, axis_x + w, y + 18], fill=col)
            text(d, (axis_x + w + 20, y), label, font(F_MONO_SB, 24), fade(INK, p), "lm")
    text(d, (56, 604), "The 7-scene mean hides it: 3-view mean is +0.48 dB.", font(F_MONO_R, 18), fade((176, 186, 204), ramp(t, 1.6, 0.5)))


def beat4(img, d, t):
    topbar(d, "04", "CONTROLS")
    text(d, (56, 92), "Two controls change the reading", font(F_MONO_B, 28), fade(INK, ramp(t, 0.05, 0.4)))
    slot(d, 56, 170, 556, 400, t, 0.15)
    slot(d, 668, 170, 556, 400, t, 0.35)
    text(d, (84, 196), "STRICT CAP  ·  3 VIEWS", font(F_MONO_SB, 17), fade(BLUE, ramp(t, 0.25, 0.4)))
    text(d, (84, 236), "−0.16 dB", font(F_MONO_XB, 46), fade(INK, ramp(t, 0.45, 0.5)))
    text(d, (360, 254), "B150", font(F_MONO_SB, 20), fade(MUTED, ramp(t, 0.55, 0.4)))
    text(d, (84, 300), "−0.01 dB", font(F_MONO_XB, 46), fade(INK, ramp(t, 0.6, 0.5)))
    text(d, (360, 318), "B650", font(F_MONO_SB, 20), fade(MUTED, ramp(t, 0.7, 0.4)))
    text(d, (84, 384), "Trimming every cell to the threshold", font(F_MONO_R, 18), fade(MUTED, ramp(t, 0.8, 0.4)))
    text(d, (84, 410), "barely moves PSNR (24 cells each).", font(F_MONO_R, 18), fade(MUTED, ramp(t, 0.85, 0.4)))
    text(d, (84, 496), "a densification gate,", font(F_MONO_SB, 19), fade(TEAL, ramp(t, 1.0, 0.4)))
    text(d, (84, 524), "not a 650k-primitive capacity cap.", font(F_MONO_SB, 19), fade(TEAL, ramp(t, 1.05, 0.4)))

    text(d, (696, 196), "EXPOSURE-CORRECTED 3DGS", font(F_MONO_SB, 17), fade(BLUE, ramp(t, 0.45, 0.4)))
    for k, (views, val) in enumerate([(3, "+1.14 dB"), (6, "+2.01 dB"), (9, "+1.54 dB")]):
        p = ramp(t, 0.65 + k * 0.12, 0.5)
        if p > 0:
            text(d, (696, 246 + k * 52), f"{views} views", font(F_MONO_SB, 20), fade(MUTED, p), "lm")
            text(d, (820, 246 + k * 52), val, font(F_MONO_XB, 36), fade(INK, p), "lm")
    text(d, (696, 414), "Exposure correction alone lifts plain", font(F_MONO_R, 18), fade(MUTED, ramp(t, 1.05, 0.4)))
    text(d, (696, 440), "3DGS at every view count.", font(F_MONO_R, 18), fade(MUTED, ramp(t, 1.1, 0.4)))
    text(d, (696, 496), "much of the apparent lead", font(F_MONO_SB, 19), fade(TEAL, ramp(t, 1.2, 0.4)))
    text(d, (696, 524), "over plain 3DGS was exposure.", font(F_MONO_SB, 19), fade(TEAL, ramp(t, 1.25, 0.4)))


def beat5(img, d, t):
    topbar(d, "05", "CHECK IT")
    text(d, (56, 92), "Every headline number is checked in CI", font(F_MONO_B, 28), fade(INK, ramp(t, 0.05, 0.4)))
    slot(d, 56, 160, W - 112, 330, t, 0.15, fill=(12, 15, 21))
    text(d, (84, 186), "terminal", font(F_MONO_R, 14), fade(MUTED, ramp(t, 0.3, 0.3)))
    cmd = "$ python3 scripts/check_results.py"
    text(d, (84, 226), typed(cmd, t, 0.45, 44), font(F_MONO_SB, 21), INK)
    line2 = "ok: 144 cells, 3/6/9-view means, fortress, strict cap,"
    line3 = "    ledgers, paper, README all agree"
    if t > 1.35:
        text(d, (84, 276), typed(line2, t, 1.35, 70), font(F_MONO_R, 19), TEAL)
    if t > 1.9:
        text(d, (84, 306), typed(line3, t, 1.9, 70), font(F_MONO_R, 19), TEAL)
    check_p(d, 1000, 400, 34, (t - 2.1) / 0.6, width=6)
    text(d, (84, 432), "no GPU, no dataset, no venv needed", font(F_MONO_R, 16), fade(MUTED, ramp(t, 1.3, 0.4)))
    text(d, (56, 530), "Checks results.json, cells.csv, six ledgers,", font(F_MONO_R, 19), fade(MUTED, ramp(t, 1.6, 0.4)))
    text(d, (56, 558), "paper/ and README.md against the paper's numbers.", font(F_MONO_R, 19), fade(MUTED, ramp(t, 1.7, 0.4)))


def beat6(img, d, t):
    topbar(d, "06", "CLOSE")
    p1 = ramp(t, 0.1, 0.6)
    if p1 > 0:
        off = int((1 - p1) * 20)
        text(d, (56, 190 + off), "No new method.", font(F_MONO_XB, 64), fade(INK, p1))
    p2 = ramp(t, 0.45, 0.6)
    if p2 > 0:
        off = int((1 - p2) * 20)
        text(d, (56, 280 + off), "No state-of-the-art claim.", font(F_MONO_XB, 64), fade(INK, p2))
    p3 = ramp(t, 0.9, 0.6)
    if p3 > 0:
        text(d, (60, 396), "One knob, measured honestly.", font(F_MONO_B, 32), fade(BLUE, p3))
    p4 = ramp(t, 1.3, 0.5)
    if p4 > 0:
        text(d, (60, 452), "Paper revision 5 · 21 December 2026", font(F_MONO_R, 20), fade(MUTED, p4))
    p5 = ramp(t, 1.6, 0.5)
    if p5 > 0:
        text(d, (60, 500), "paper/paper.pdf  ·  docs/REPRODUCING.md", font(F_MONO_R, 19), fade(MUTED, p5))
    q = ease_in_out(min(1, max(0, (t - 1.2) / 1.6)))
    d.rectangle([56, 574, 56 + int(520 * q), 577], fill=BLUE)


BEATS = [(0.0, 3.2, beat1), (3.2, 6.7, beat2), (6.7, 10.2, beat3), (10.2, 13.7, beat4), (13.7, 17.2, beat5), (17.2, 20.0, beat6)]


def frame(tt):
    for start, end, fn in BEATS:
        if start <= tt < end:
            img, d = backdrop()
            bottom_url(d)
            fn(img, d, tt - start)
            return img
    return backdrop()[0]


def main():
    global EMBLEM
    EMBLEM = render_emblem(280)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n = int(FPS * DURATION)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(MP4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    still_at = {int(1.6 * FPS): "t1", int(5.4 * FPS): "t2", int(8.9 * FPS): "t3",
                int(12.4 * FPS): "t4", int(15.6 * FPS): "t5", int(18.8 * FPS): "t6"}
    for i in range(n):
        f = frame(i / FPS)
        if i in still_at:
            f.save(OUT_DIR / f"film-still-{still_at[i]}.png")
            if still_at[i] == "t1":
                f.save(STILL)
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()
    print("wrote", MP4, MP4.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
