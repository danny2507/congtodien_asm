"""Classical localization of the digit-wheel strip in a full meter photograph.

Pipeline (no learning, no ground-truth reading):

1. Grayscale + CLAHE contrast normalization.
2. MSER character proposals of both polarities (dark digits on light wheels and
   light digits on dark wheels).
3. Geometric filtering of proposals by height, aspect ratio and fill.
4. Grouping proposals into text rows: similar height, aligned centres and a
   bounded gap. Rows are scored by glyph height, spacing regularity and how
   well the row length matches the known wheel count.
5. Least-squares lines through glyph tops and bottoms give a quadrilateral
   with converging edges; the wheel pitch places ``n_digits`` slots along it.
6. A homography maps that quadrilateral to an axis-aligned strip.

The wheel count is meter metadata (5 or 6 here), exactly as for the
recognizer; the reading itself is never used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Glyph:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


@dataclass
class Localization:
    quad: np.ndarray            # (4, 2) float32: TL, TR, BR, BL in image pixels
    n_digits: int
    score: float
    glyphs: list = field(default_factory=list)   # glyphs of the selected row
    found: bool = True

    def bbox(self):
        x0, y0 = self.quad.min(0)
        x1, y1 = self.quad.max(0)
        return np.array([x0, y0, x1, y1], dtype=np.float32)


@dataclass
class LocalizerConfig:
    clahe_clip: float = 2.0
    mser_delta: int = 4
    min_height: float = 0.07      # glyph height as a fraction of image height
    max_height: float = 0.45
    min_aspect: float = 0.25      # glyph width / height
    max_aspect: float = 0.95
    height_ratio: float = 1.4     # max height ratio of neighbouring glyphs
    max_dy: float = 0.35          # centre offset / glyph height
    max_gap: float = 1.9          # centre distance / glyph height
    pad_x: float = 0.5            # horizontal margin in pitches (half a wheel)
    pad_top: float = 0.22         # vertical margins in glyph heights
    pad_bottom: float = 0.22


def proposals(gray: np.ndarray, cfg: LocalizerConfig) -> list[Glyph]:
    """Character-like MSER regions of both polarities, de-duplicated."""
    h_img = gray.shape[0]
    mser = cv2.MSER_create(delta=cfg.mser_delta, min_area=20, max_area=int(gray.size * 0.08))
    boxes = []
    for image in (gray, 255 - gray):
        regions, rects = mser.detectRegions(image)
        for points, (x, y, w, h) in zip(regions, rects):
            if not (cfg.min_height * h_img <= h <= cfg.max_height * h_img):
                continue
            if not (cfg.min_aspect <= w / h <= cfg.max_aspect):
                continue
            fill = len(points) / float(w * h)
            if not (0.15 <= fill <= 0.9):
                continue
            boxes.append((x, y, w, h))
    return [Glyph(*map(float, b)) for b in _dedupe(boxes)]


def _iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def _dedupe(boxes, threshold=0.6):
    """Greedy suppression: MSER returns nested near-identical regions."""
    keep = []
    for box in sorted(set(boxes), key=lambda b: -b[2] * b[3]):
        if all(_iou(box, other) < threshold for other in keep):
            keep.append(box)
    return keep


def group_rows(glyphs: list[Glyph], cfg: LocalizerConfig) -> list[list[Glyph]]:
    """Connected components of the 'same text row' relation."""
    n = len(glyphs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = glyphs[i], glyphs[j]
            h = (a.h + b.h) / 2
            if max(a.h, b.h) / min(a.h, b.h) > cfg.height_ratio:
                continue
            if abs(a.cy - b.cy) > cfg.max_dy * h:
                continue
            if abs(a.cx - b.cx) > cfg.max_gap * h or abs(a.cx - b.cx) < 0.3 * h:
                continue
            parent[find(i)] = find(j)
    rows = {}
    for i in range(n):
        rows.setdefault(find(i), []).append(glyphs[i])
    return [sorted(r, key=lambda g: g.cx) for r in rows.values() if len(r) >= 2]


def _pitch(row: list[Glyph]) -> float:
    """Wheel pitch robust to missing glyphs: gaps are integer multiples of it."""
    gaps = np.diff([g.cx for g in row])
    base = float(np.min(gaps)) if len(gaps) else row[0].h * 0.8
    base = max(base, 0.45 * np.median([g.h for g in row]))
    multiples = np.maximum(1, np.round(gaps / base))
    # Overlapping glyphs give zero gaps; never let the pitch collapse below base.
    return max(float(np.median(gaps / multiples)), base) if len(gaps) else base


def score_row(row: list[Glyph], n_digits: int, img_h: int) -> float:
    heights = np.array([g.h for g in row])
    pitch = _pitch(row)
    slots = np.round((np.array([g.cx for g in row]) - row[0].cx) / pitch)
    span = int(slots.max()) + 1
    residual = np.abs((np.array([g.cx for g in row]) - row[0].cx) / pitch - slots).mean()
    count_term = -0.6 * max(0, span - n_digits) - 0.25 * max(0, n_digits - len(row))
    return (2.0 * np.median(heights) / img_h          # wheels are the largest text
            + count_term
            - 1.5 * residual                         # regular spacing
            - 0.8 * np.std(heights) / np.mean(heights)
            + (0.0 if 0.55 <= pitch / np.median(heights) <= 1.6 else -1.0))


def _fit_line(xs, ys):
    """y = a x + b by least squares; horizontal fallback for one point."""
    if len(xs) < 2 or np.ptp(xs) < 1e-6:
        return 0.0, float(np.mean(ys))
    a, b = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def _slot_evidence(gray, centre_line, pitch, h, x_positions):
    """Edge energy inside candidate wheel slots, used to place missing slots."""
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    a, b = centre_line
    out = []
    for x in x_positions:
        y = a * x + b
        x0, x1 = int(round(x - pitch * 0.4)), int(round(x + pitch * 0.4))
        y0, y1 = int(round(y - h * 0.5)), int(round(y + h * 0.5))
        if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0] or x1 <= x0 or y1 <= y0:
            out.append(-1.0)
            continue
        out.append(float(gx[y0:y1, x0:x1].mean()))
    return np.array(out)


def localize(image_rgb: np.ndarray, n_digits: int, cfg: LocalizerConfig | None = None) -> Localization:
    cfg = cfg or LocalizerConfig()
    if n_digits < 1:
        raise ValueError('n_digits must be positive')
    gray = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8)).apply(gray)
    img_h, img_w = gray.shape
    rows = group_rows(proposals(gray, cfg), cfg)
    if not rows:
        return _fallback(img_w, img_h, n_digits)
    scores = [score_row(r, n_digits, img_h) for r in rows]
    best = int(np.argmax(scores))
    row = rows[best]
    # Keep at most n_digits glyphs: drop outliers from the ends of overlong rows.
    pitch = _pitch(row)
    while len(row) > n_digits:
        slots = np.round((np.array([g.cx for g in row]) - row[0].cx) / pitch)
        if slots.max() + 1 <= n_digits:
            break
        edge = [row[0], row[-1]]
        med_h = np.median([g.h for g in row])
        drop = max(edge, key=lambda g: abs(g.h - med_h))
        row = [g for g in row if g is not drop]

    h = float(np.median([g.h for g in row]))
    xs = np.array([g.cx for g in row])
    top = _fit_line(xs, np.array([g.y for g in row]))
    bottom = _fit_line(xs, np.array([g.y + g.h for g in row]))
    centre = ((top[0] + bottom[0]) / 2, (top[1] + bottom[1]) / 2)
    slots = np.round((xs - xs[0]) / pitch).astype(int)
    span = int(slots.max()) + 1
    first = xs[0]
    # Fewer glyphs than wheels (rolling/blurred wheels): choose the placement of
    # the remaining slots with the strongest stroke evidence.
    missing = max(0, n_digits - span)
    offsets = list(range(missing + 1))
    if missing:
        evidence = []
        for o in offsets:
            positions = first + (np.arange(n_digits) - o) * pitch
            evidence.append(_slot_evidence(gray, centre, pitch, h, positions).sum())
        o = offsets[int(np.argmax(evidence))]
    else:
        o = 0
    x_left = first - (o + cfg.pad_x) * pitch
    x_right = first + (n_digits - 1 - o + cfg.pad_x) * pitch

    def point(line, x, dy):
        return [x, line[0] * x + line[1] + dy]

    quad = np.array([point(top, x_left, -cfg.pad_top * h), point(top, x_right, -cfg.pad_top * h),
                     point(bottom, x_right, cfg.pad_bottom * h), point(bottom, x_left, cfg.pad_bottom * h)],
                    dtype=np.float32)
    return Localization(quad=quad, n_digits=n_digits, score=float(scores[best]), glyphs=row)


def _fallback(w, h, n_digits):
    """Centre band; used only when no text row is found."""
    quad = np.array([[0.1 * w, 0.35 * h], [0.9 * w, 0.35 * h], [0.9 * w, 0.65 * h], [0.1 * w, 0.65 * h]],
                    dtype=np.float32)
    return Localization(quad=quad, n_digits=n_digits, score=-np.inf, found=False)


def rectify(image_rgb: np.ndarray, quad: np.ndarray, height: int | None = None) -> np.ndarray:
    """Homography from the quadrilateral to an axis-aligned strip."""
    quad = np.asarray(quad, dtype=np.float32)
    if height is None:
        height = int(round((np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2))
    width = int(round((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2))
    height, width = max(2, height), max(2, width)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(np.asarray(image_rgb), matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def axis_crop(image_rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Axis-aligned bounding box of the quadrilateral (no rotation/perspective)."""
    h, w = image_rgb.shape[:2]
    x0, y0 = np.floor(np.asarray(quad).min(0)).astype(int)
    x1, y1 = np.ceil(np.asarray(quad).max(0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.asarray(image_rgb).copy()
    return np.asarray(image_rgb)[y0:y1, x0:x1].copy()
