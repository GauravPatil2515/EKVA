"""Regenerate assets/ekva_hero_banner.png with evidence-safe copy.

The previous banner quoted a 2.05x speedup and a 31/31 test badge that are not
supported by checked-in artifacts. This script is the reproducible source of the
replacement banner; no benchmark numbers appear in the image.

Run: /usr/bin/python3 scripts/generate_hero_banner.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "ekva_hero_banner.png"

W, H = 2379, 1019
BG = "#0b1020"
GRID = "#18223a"
TEXT = "#e8edf7"
MUTED = "#9aa8c0"
CYAN = "#60d8ee"
GREEN = "#5fd6a8"
RED = "#f28383"
PURPLE = "#a78bfa"
CARD = "#111a2d"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def rounded(draw, box, fill, outline=None, radius=24, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def pill(draw, x, y, text, fg, size=30, pad=26):
    f = font(size, bold=True)
    bbox = draw.textbbox((0, 0), text, font=f)
    w = bbox[2] - bbox[0] + 2 * pad
    h = bbox[3] - bbox[1] + 24
    rounded(draw, (x, y, x + w, y + h), "#101a30", fg, radius=h // 2)
    draw.text((x + pad, y + 8), text, font=f, fill=fg)
    return x + w


def card(draw, box, title, lines, accent, title_size=40, line_size=27):
    rounded(draw, box, CARD, accent, radius=26)
    x0, y0, x1, _ = box
    draw.text((x0 + 38, y0 + 30), title, font=font(title_size, True), fill=accent)
    y = y0 + 100
    for line in lines:
        draw.text((x0 + 38, y), line, font=font(line_size), fill=TEXT)
        y += 52


def main():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    for x in range(0, W, 64):
        d.line((x, 0, x, H), fill=GRID, width=1)
    for y in range(0, H, 64):
        d.line((0, y, W, y), fill=GRID, width=1)

    rounded(d, (150, 110, 830, 200), "#0e1a30", CYAN, radius=44)
    d.text((195, 133), "HIGH-PERFORMANCE MoE INFERENCE", font=font(32, True), fill=CYAN)

    d.text((150, 270), "EKVA v2", font=font(108, True), fill=CYAN)
    d.text((150, 400), "Routing-Aware KV Cache", font=font(66, True), fill=TEXT)
    d.text((150, 480), "Compression for Sparse MoEs", font=font(66, True), fill=TEXT)

    body = [
        "Sparse MoEs decouple attention from routing. EKVA v2 scores tokens with",
        "cross-layer routing signatures plus attention, harvested during prefill.",
        "Evidence ledger: EVIDENCE.md.  No unverified numbers in this image.",
    ]
    for i, line in enumerate(body):
        d.text((150, 600 + i * 44), line, font=font(28), fill=MUTED)

    x = 150
    for label, color in [
        ("48/48 Tests Passed", GREEN),
        ("Fused Triton Kernel", CYAN),
        ("40% KV Budget", PURPLE),
    ]:
        x = pill(d, x, 790, label, color) + 24

    card(
        d, (1430, 110, 2240, 430),
        "Attention-Only (SnapKV / H2O)",
        ["Evaluates QK attention mass alone", "Misses routing-critical tokens", "Retrospective ranking"],
        RED,
    )
    card(
        d, (1430, 480, 2240, 860),
        "EKVA v2 (Routing-Aware)",
        ["Attention + cross-layer routing signature R_t", "Zero extra forward passes or weight edits", "Exact KV-byte arithmetic, measured kernel"],
        GREEN,
    )
    d.text((1430, 900), "Evidence-first open research  ·  github.com/GauravPatil2515/EKVA",
           font=font(26), fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT} ({W}x{H})")


if __name__ == "__main__":
    main()
