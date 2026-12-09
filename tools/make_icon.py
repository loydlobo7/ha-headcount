"""Draw the HeadCount brand icon.

    python tools/make_icon.py

Writes `brand/icon.png` (256 px) and `brand/icon@2x.png` (512 px) into the
integration. Drawn at 2048 px and downscaled, so edges stay smooth. Needs
numpy and Pillow (see requirements_dev.txt).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

SS = 2048  # working size; final sizes are 512 and 256
OUT = Path(__file__).resolve().parents[1] / "custom_components" / "headcount" / "brand"

TOP_LEFT = np.array([79, 70, 229], np.float32)  # indigo
BOTTOM_RIGHT = np.array([6, 182, 212], np.float32)  # cyan


def rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius, fill=255)
    return mask


def gradient(size: int) -> Image.Image:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = ((x + y) / (2 * (size - 1)))[..., None]
    rgb = TOP_LEFT * (1 - t) + BOTTOM_RIGHT * t
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


BASE_Y = 1400  # flat bottom of every body, inside the detection box


def person(
    draw: ImageDraw.ImageDraw, cx: float, top: float, scale: float, fill
) -> None:
    """Head and shoulders silhouette, `top` is the top of the head."""
    head_r = 150 * scale
    head_cy = top + head_r
    draw.ellipse(
        (cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r), fill=fill
    )
    body_top = head_cy + head_r + 50 * scale
    body_w = 275 * scale
    # Rounded shoulders on top, flat base: the classic person symbol.
    draw.rounded_rectangle(
        (cx - body_w, body_top, cx + body_w, BASE_Y),
        radius=int(body_w * 0.92),
        fill=fill,
        corners=(True, True, False, False),
    )


def bracket_layer(size: int) -> Image.Image:
    """Corner brackets of a detection box."""
    layer = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(layer)
    m = 330  # inset from the edge
    arm = 260  # bracket arm length
    w = 96  # stroke width
    r = w // 2
    for sx, sy in ((m, m), (size - m, m), (m, size - m), (size - m, size - m)):
        dx = arm if sx < size / 2 else -arm
        dy = arm if sy < size / 2 else -arm
        d.line((sx, sy, sx + dx, sy), fill=255, width=w)
        d.line((sx, sy, sx, sy + dy), fill=255, width=w)
        for px, py in ((sx, sy), (sx + dx, sy), (sx, sy + dy)):
            d.ellipse((px - r, py - r, px + r, py + r), fill=255)
    return layer


def people_layers(size: int) -> tuple[Image.Image, Image.Image]:
    """Back people (dimmer) and the front person, as masks."""
    back = Image.new("L", (size, size), 0)
    front = Image.new("L", (size, size), 0)
    bd = ImageDraw.Draw(back)
    fd = ImageDraw.Draw(front)
    cx = size / 2
    person(bd, cx - 350, 735, 0.8, 255)
    person(bd, cx + 350, 735, 0.8, 255)
    person(fd, cx, 640, 1.0, 255)
    # A gap around the front person separates it from the people behind.
    halo = front.filter(ImageFilter.MaxFilter(61))
    back = ImageChops.subtract(back, halo)
    return back, front


def build() -> Image.Image:
    size = SS
    base = gradient(size).convert("RGBA")
    white = Image.new("RGBA", (size, size), (255, 255, 255, 255))

    back, front = people_layers(size)
    brackets = bracket_layer(size)

    canvas = base.copy()
    canvas = Image.composite(white, canvas, back.point(lambda v: v * 0.62))
    canvas = Image.composite(white, canvas, front)
    canvas = Image.composite(white, canvas, brackets)

    # Full-bleed rounded square on a transparent background (brand rules:
    # square, trimmed, transparent outside the shape).
    canvas.putalpha(rounded_mask(size, int(size * 0.225)))
    return canvas


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    icon = build()
    for name, px in (("icon@2x.png", 512), ("icon.png", 256)):
        icon.resize((px, px), Image.Resampling.LANCZOS).save(OUT / name, optimize=True)
    print("Written to", OUT)
