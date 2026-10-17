"""Render synthetic odometer-style counter strips (bộ đếm công tơ cơ).

A strip has `n_int` integer wheels (dark cells) followed by `n_dec` decimal
wheels (red cells), e.g. 01245.7. Wheels can be caught mid-roll: the last wheel
is offset by `roll_t` in [0, 1) and the carry propagates to higher wheels while
all lower wheels show 9, as on a real register.

The output is the already-rectified strip a detector + homography would give,
so the restorer/recognizer operate on aligned crops.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_NAMES = [
    "arial.ttf", "arialbd.ttf", "bahnschrift.ttf", "calibri.ttf", "calibrib.ttf",
    "consola.ttf", "consolab.ttf", "cour.ttf", "courbd.ttf", "lucon.ttf",
    "seguisb.ttf", "tahoma.ttf", "verdana.ttf",
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf",
]
FONT_DIRS = [
    os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
    "/usr/share/fonts/truetype/dejavu",
    "/Library/Fonts",
]


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str, ...]:
    found = []
    for d in FONT_DIRS:
        for name in FONT_NAMES:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                found.append(p)
    return tuple(found)


@lru_cache(maxsize=256)
def _font(path: str | None, size: int):
    if path is None:
        return ImageFont.load_default()
    return ImageFont.truetype(path, size)


@dataclass
class StripStyle:
    font: str | None
    cell_h: int
    cell_w: int
    gap: int
    margin: int
    int_bg: tuple[int, int, int]
    int_fg: tuple[int, int, int]
    dec_bg: tuple[int, int, int]
    dec_fg: tuple[int, int, int]
    frame: tuple[int, int, int]
    font_scale: float
    digit_dy: int
    shading: float

    @staticmethod
    def sample(rng: np.random.Generator) -> "StripStyle":
        fonts = available_fonts()
        font = fonts[rng.integers(len(fonts))] if fonts else None
        cell_h = int(rng.integers(56, 80))
        cell_w = int(cell_h * rng.uniform(0.6, 0.8))
        dark = int(rng.integers(10, 55))
        light = int(rng.integers(195, 250))
        if rng.random() < 0.15:  # white wheels, black digits
            int_bg, int_fg = (light,) * 3, (dark,) * 3
        else:
            int_bg, int_fg = (dark,) * 3, (light,) * 3
        red = (int(rng.integers(140, 210)), int(rng.integers(10, 50)), int(rng.integers(10, 50)))
        frame_v = int(rng.integers(120, 235))
        frame = tuple(int(np.clip(frame_v + rng.integers(-15, 16), 0, 255)) for _ in range(3))
        return StripStyle(
            font=font, cell_h=cell_h, cell_w=cell_w,
            gap=int(rng.integers(2, max(3, cell_w // 5))),
            margin=int(rng.integers(3, cell_h // 4)),
            int_bg=int_bg, int_fg=int_fg, dec_bg=red, dec_fg=(light,) * 3,
            frame=frame, font_scale=float(rng.uniform(0.7, 0.92)),
            digit_dy=int(rng.integers(-3, 4)), shading=float(rng.uniform(0.2, 0.6)),
        )


@dataclass
class Strip:
    image: np.ndarray  # HxWx3 uint8, RGB
    digits: list[int]  # label per wheel, left to right
    roll_t: float
    style: StripStyle = field(repr=False)

    @property
    def text(self) -> str:
        return "".join(map(str, self.digits))


def _wheel_column(d: int, style: StripStyle, bg, fg) -> np.ndarray:
    """Column with digit d above d+1 (height 2*cell_h)."""
    h, w = style.cell_h, style.cell_w
    col = Image.new("RGB", (w, 2 * h), bg)
    draw = ImageDraw.Draw(col)
    font = _font(style.font, max(8, int(h * style.font_scale)))
    for k, dd in enumerate((d, (d + 1) % 10)):
        s = str(dd)
        l, t, r, b = draw.textbbox((0, 0), s, font=font)
        x = (w - (r - l)) / 2 - l
        y = k * h + (h - (b - t)) / 2 - t + style.digit_dy
        draw.text((x, y), s, font=font, fill=fg)
    return np.asarray(col)


def _cylinder_shading(h: int, w: int, strength: float) -> np.ndarray:
    y = np.linspace(-1, 1, h)[:, None]
    shade = 1.0 - strength * (y ** 2)
    return np.repeat(shade, w, axis=1)[..., None].astype(np.float32)


def wheel_offsets(digits: list[int], roll_t: float) -> list[float]:
    """Per-wheel roll offset: the last wheel rolls, carry propagates through 9s."""
    offs = [0.0] * len(digits)
    for i in range(len(digits) - 1, -1, -1):
        offs[i] = roll_t
        if digits[i] != 9:
            break
    return offs


def render_strip(
    digits: list[int],
    n_dec: int = 1,
    roll_t: float = 0.0,
    out_hw: tuple[int, int] | None = (64, 256),
    style: StripStyle | None = None,
    rng: np.random.Generator | None = None,
) -> Strip:
    rng = rng if rng is not None else np.random.default_rng()
    style = style or StripStyle.sample(rng)
    n = len(digits)
    offs = wheel_offsets(digits, roll_t)
    h, w, g, m = style.cell_h, style.cell_w, style.gap, style.margin
    H = h + 2 * m
    W = n * w + (n - 1) * g + 2 * m
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = np.array(style.frame, np.float32)
    shade = _cylinder_shading(h, w, style.shading)
    for i, d in enumerate(digits):
        is_dec = i >= n - n_dec
        bg, fg = (style.dec_bg, style.dec_fg) if is_dec else (style.int_bg, style.int_fg)
        col = _wheel_column(d, style, bg, fg)
        y0 = int(round(offs[i] * h))
        cell = col[y0:y0 + h].astype(np.float32) * shade
        x0 = m + i * (w + g)
        canvas[m:m + h, x0:x0 + w] = cell
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    if out_hw is not None:
        img = cv2.resize(img, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)
    return Strip(image=img, digits=list(digits), roll_t=roll_t, style=style)


def value_to_digits(value_tenths: int, n_int: int = 5, n_dec: int = 1) -> list[int]:
    """Reading expressed in units of the last wheel (e.g. 12457 -> 01245.7)."""
    n = n_int + n_dec
    s = str(int(value_tenths) % (10 ** n)).zfill(n)
    return [int(c) for c in s]


def digits_to_int_part(digits: list[int], n_dec: int = 1) -> int:
    ints = digits[: len(digits) - n_dec] if n_dec else digits
    return int("".join(map(str, ints))) if ints else 0


def random_strip(
    rng: np.random.Generator,
    n_int: int = 5,
    n_dec: int = 1,
    out_hw: tuple[int, int] = (64, 256),
    p_roll: float = 0.3,
    value_tenths: int | None = None,
    roll_t: float | None = None,
) -> Strip:
    if value_tenths is None:
        value_tenths = int(rng.integers(0, 10 ** (n_int + n_dec)))
    if roll_t is None:
        roll_t = float(rng.uniform(0.0, 0.5)) if rng.random() < p_roll else 0.0
    digits = value_to_digits(value_tenths, n_int, n_dec)
    return render_strip(digits, n_dec=n_dec, roll_t=roll_t, out_hw=out_hw, rng=rng)
