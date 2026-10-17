"""Parametric degradations simulating phone capture conditions (mục 5 trong doc).

Every op takes a float32 RGB image in [0, 1], an integer level 1..5 and a numpy
Generator, and returns a new image of the same size. Parameters grow
monotonically with the level so that "mức nhiễu" is meaningful.
Sizes are expressed relative to the image height so the ops behave the same at
any strip resolution.
"""
from __future__ import annotations

import cv2
import numpy as np


def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


# ---------------------------------------------------------------- geometry
def perspective_homography(h: int, w: int, level: int, rng) -> np.ndarray:
    """Camera view of the strip: shrink in frame, tilt (looking up), rotate."""
    scale = 1.0 - 0.1 * level * _u(rng, 0.8, 1.0)  # 0.9 .. 0.5
    tilt = 0.06 * level * _u(rng, 0.5, 1.0)          # keystone, fraction of h
    rot = np.deg2rad(_u(rng, -2.0, 2.0) * level)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    cx, cy = w / 2, h / 2
    hw, hh = w * scale / 2, h * scale / 2
    k = tilt * h * scale * (1 if rng.random() < 0.5 else -1)
    dst = np.float32([
        [cx - hw + k, cy - hh], [cx + hw - k, cy - hh],
        [cx + hw, cy + hh], [cx - hw, cy + hh],
    ])
    c, s = np.cos(rot), np.sin(rot)
    dst = (dst - [cx, cy]) @ np.float32([[c, -s], [s, c]]).T + [cx, cy]
    dst += rng.normal(0, 0.01 * level * h, size=dst.shape)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def warp(img: np.ndarray, H: np.ndarray, border_value=None) -> np.ndarray:
    h, w = img.shape[:2]
    if border_value is None:
        border_value = tuple(float(v) for v in img.reshape(-1, 3).mean(0))
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def imperfect_rectify(img: np.ndarray, H: np.ndarray, level: int, rng) -> np.ndarray:
    """Undo the camera warp with a slightly wrong homography (detector error)."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    proj = cv2.perspectiveTransform(src[None], H)[0]
    proj += rng.normal(0, 0.008 * level * h, size=proj.shape)
    Hinv = cv2.getPerspectiveTransform(proj.astype(np.float32), src)
    return cv2.warpPerspective(img, Hinv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- scene
def glare(img, level, rng):
    """Saturated Gaussian hot-spots + faint blurred reflection layer."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    layer = np.zeros((h, w), np.float32)
    n_spots = int(rng.integers(1, 1 + max(1, (level + 1) // 2) + 1))
    for _ in range(n_spots):
        cx, cy = _u(rng, 0, w), _u(rng, 0, h)
        sx = h * (0.15 + 0.12 * level) * _u(rng, 0.7, 1.6)
        sy = sx * _u(rng, 0.4, 1.0)
        amp = 0.35 + 0.15 * level * _u(rng, 0.8, 1.0)
        layer += amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    refl = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), h * 0.3)
    refl = (refl - refl.min()) / (np.ptp(refl) + 1e-6)
    layer += 0.06 * level * refl
    tint = np.array([1.0, _u(rng, 0.95, 1.0), _u(rng, 0.85, 1.0)], np.float32)
    g = np.clip(layer, 0, 1.5)[..., None] * tint
    out = 1.0 - (1.0 - img) * np.clip(1.0 - g, 0, 1)  # screen blend
    return np.clip(out + np.clip(g - 1.0, 0, None), 0, 1)


def dirt(img, level, rng):
    """Dust specks, water droplets (local refraction), dark wires across."""
    h, w = img.shape[:2]
    out = img.copy()
    # dust
    n_dust = int(level * 0.02 * h * w / 64)
    if n_dust:
        ys, xs = rng.integers(0, h, n_dust), rng.integers(0, w, n_dust)
        dust = np.zeros((h, w), np.float32)
        dust[ys, xs] = rng.uniform(-0.6, 0.4, n_dust)
        dust = cv2.GaussianBlur(dust, (0, 0), 0.6) * 2.0
        haze = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), h * 0.2)
        out = np.clip(out + dust[..., None] + 0.04 * level * (haze[..., None] - 0.5), 0, 1)
    # droplets
    for _ in range(int(rng.integers(0, level + 1))):
        r = int(h * _u(rng, 0.06, 0.08 + 0.04 * level))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        y0, y1, x0, x1 = max(0, cy - r), min(h, cy + r), max(0, cx - r), min(w, cx + r)
        if y1 - y0 < 3 or x1 - x0 < 3:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dy, dx = (yy - cy) / r, (xx - cx) / r
        rr = np.sqrt(dx ** 2 + dy ** 2)
        inside = rr < 1
        mag = 0.5 * r * (1 - rr ** 2) * inside
        mapx = (xx - dx * mag).astype(np.float32)
        mapy = (yy - dy * mag).astype(np.float32)
        patch = cv2.remap(out, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        patch = cv2.GaussianBlur(patch, (0, 0), 1.0)
        m = inside[..., None]
        out[y0:y1, x0:x1] = np.where(m, patch, out[y0:y1, x0:x1])
    # wires
    for _ in range(int(rng.integers(0, (level + 1) // 2 + 1))):
        pts = np.stack([np.linspace(-0.1 * w, 1.1 * w, 50),
                        np.zeros(50)], 1)
        a, b, c = _u(rng, 0, h), _u(rng, -0.6, 0.6) * h, _u(rng, -1, 1) * h
        t = np.linspace(0, 1, 50)
        pts[:, 1] = a + b * t + c * t * (1 - t)
        if rng.random() < 0.5:  # mostly vertical wire: swap axes, rescale to the frame
            pts = pts[:, ::-1] * [w / h, h / w]
        thick = max(1, int(round(h * 0.02 * (1 + level // 2))))
        mask = np.zeros((h, w), np.uint8)
        cv2.polylines(mask, [pts.astype(np.int32)], False, 255, thick, cv2.LINE_AA)
        m = (mask.astype(np.float32) / 255)[..., None]
        out = out * (1 - m) + m * _u(rng, 0.0, 0.15)
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------- optics
def motion_blur(img, level, rng):
    h = img.shape[0]
    L = max(2, int(round(h / 64 * (2 + 3 * level) * _u(rng, 0.7, 1.0))))
    ang = _u(rng, 0, np.pi)
    k = np.zeros((L * 2 + 1, L * 2 + 1), np.float32)
    c = L
    dx, dy = np.cos(ang) * L / 2, np.sin(ang) * L / 2
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def disk_kernel(radius: float) -> np.ndarray:
    r = max(radius, 0.5)
    R = int(np.ceil(r))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    k = np.clip(r + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1).astype(np.float32)
    return k / k.sum()


def defocus(img, level, rng):
    h = img.shape[0]
    r = h / 64 * 0.9 * level * _u(rng, 0.7, 1.0)
    return cv2.filter2D(img, -1, disk_kernel(r), borderType=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- sensor
def low_light(img, level, rng):
    """Darker scene, Poisson-Gaussian sensor noise, then phone auto-gain."""
    gamma = 1.0 + 0.35 * level * _u(rng, 0.7, 1.0)
    expo = 1.0 - 0.15 * level * _u(rng, 0.7, 1.0)
    x = np.clip(img, 0, 1) ** gamma * expo
    peak = 400.0 / (level ** 2)  # photons at white
    x = rng.poisson(x * peak).astype(np.float32) / peak
    x += rng.normal(0, 0.006 * level, x.shape).astype(np.float32)
    gain = min(4.0, 0.4 / max(float(x.mean()), 1e-3))
    return np.clip(x * gain, 0, 1)


# ---------------------------------------------------------------- ISP / cheap phone
def cheap_phone(img, level, rng):
    h, w = img.shape[:2]
    out = img * (1 + rng.uniform(-0.05, 0.05, 3).astype(np.float32) * level)  # white balance
    f = 1.0 + 0.6 * level * _u(rng, 0.7, 1.0)
    sh, sw = max(4, int(h / f)), max(8, int(w / f))
    out = cv2.resize(np.clip(out, 0, 1), (sw, sh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    amt = 0.3 * level * _u(rng, 0.5, 1.0)  # oversharpen
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = np.clip(out + amt * (out - blur), 0, 1)
    q = int(np.clip(90 - 15 * level + rng.integers(-5, 6), 8, 95))
    ok, buf = cv2.imencode(".jpg", (out[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    return out


OPS = {
    "glare": glare,
    "dirt": dirt,
    "motion_blur": motion_blur,
    "defocus": defocus,
    "low_light": low_light,
    "cheap_phone": cheap_phone,
}
# perspective and rolling-wheel are handled by the pipeline / renderer
