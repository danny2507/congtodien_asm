"""Hand-designed wheel-digit recognition (no deep learning).

Per rectified strip:
  1. homography warp of the strip quad to n slots of fixed size (grayscale)
  2. CLAHE contrast normalization
  3. polarity normalization so that digits are bright on dark
  4. per slot: Gaussian blur, Otsu threshold, morphological opening,
     connected components; the digit is the largest plausible component plus
     components overlapping it horizontally (broken strokes, rolling halves);
     thin full-height components (wheel separators) and specks are rejected
  5. the digit box is cropped from the gray slot, aspect-preserving resize to
     32x20, then HOG features
Classifiers on top: nearest-template (normalized cross-correlation), k-NN and
linear SVM on HOG.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

SLOT_H, SLOT_W = 50, 40
DIGIT_H, DIGIT_W = 32, 20


def warp_strip(image_rgb, quad, n_digits, slot_h=SLOT_H, slot_w=SLOT_W):
    """Rectified grayscale strip of n_digits slots."""
    w, h = n_digits * slot_w, slot_h
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    strip = cv2.warpPerspective(np.asarray(image_rgb), matrix, (w, h), flags=cv2.INTER_AREA,
                                borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)


def enhance(gray):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 4)).apply(gray)


def normalize_polarity(gray, n_slots=1):
    """Make digits bright on dark.

    Only the centre of each wheel slot is inspected, so the dark window frame
    and wheel separators do not vote. There the wheel face is the majority:
    if its median lies above the Otsu threshold, the face is bright and the
    image is inverted.
    """
    h, w = gray.shape
    sw = w // n_slots
    centre = np.concatenate([gray[h // 5: h - h // 5, k * sw + sw // 5: (k + 1) * sw - sw // 5].ravel()
                             for k in range(n_slots)])
    t, _ = cv2.threshold(centre.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - gray if np.median(centre) > t else gray


def split_slots(strip, n_digits):
    w = strip.shape[1] // n_digits
    return [strip[:, k * w:(k + 1) * w] for k in range(n_digits)]


def segment_digit(slot, debug=False):
    """Return (32x20 uint8 digit crop with bright digit, found flag).

    With debug=True also return the cleaned binary image and the digit box."""
    h, w = slot.shape
    blur = cv2.GaussianBlur(slot, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # After polarity normalization the window frame is bright too; clearing a
    # thin border cuts its connection to the digit strokes.
    my, mx = max(1, round(0.08 * h)), max(1, round(0.12 * w))
    binary[:my], binary[-my:], binary[:, :mx], binary[:, -mx:] = 0, 0, 0, 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 0.02 * h * w or bh < 0.25 * h:
            continue                                   # speck
        if bw < 0.12 * w and bh > 0.85 * h:
            continue                                   # wheel separator / frame edge
        if not (0.1 * w <= x + bw / 2 <= 0.9 * w):
            continue                                   # far from slot centre
        candidates.append((area, x, y, bw, bh))
    if not candidates:
        return (_fit(slot), False, binary, None) if debug else (_fit(slot), False)
    _, x, y, bw, bh = max(candidates)
    x0, y0, x1, y1 = x, y, x + bw, y + bh
    for _, cx, cy, cw, ch in candidates:               # merge horizontally overlapping parts
        overlap = min(x1, cx + cw) - max(x0, cx)
        if overlap > 0.5 * min(cw, x1 - x0):
            x0, y0, x1, y1 = min(x0, cx), min(y0, cy), max(x1, cx + cw), max(y1, cy + ch)
    pad = 2
    box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    crop = slot[box[1]:box[3], box[0]:box[2]]
    return (_fit(crop), True, binary, box) if debug else (_fit(crop), True)


def _fit(crop):
    """Aspect-preserving resize into DIGIT_H x DIGIT_W, zero (background) padding."""
    h, w = crop.shape
    scale = min(DIGIT_H / h, DIGIT_W / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((DIGIT_H, DIGIT_W), np.uint8)
    y, x = (DIGIT_H - nh) // 2, (DIGIT_W - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def hog_features(digit):
    return hog(digit, orientations=9, pixels_per_cell=(8, 5), cells_per_block=(2, 2),
               block_norm='L2-Hys', feature_vector=True).astype(np.float32)


def _digit_like(slot):
    """1 if segmentation finds a component shaped like a wheel digit."""
    _, found, _, box = segment_digit(slot, debug=True)
    if not found:
        return 0
    h, w = slot.shape
    bw, bh = box[2] - box[0], box[3] - box[1]
    return int(0.4 * h <= bh <= 0.95 * h and 0.25 <= bw / bh <= 0.95)


def choose_polarity(strip, n_digits):
    """Hypothesis test: keep the polarity under which more slots contain a
    digit-shaped component; the centre-median rule breaks ties."""
    default = normalize_polarity(strip, n_digits)
    other = 255 - default
    score = [sum(_digit_like(s) for s in split_slots(c, n_digits)) for c in (default, other)]
    return other if score[1] > score[0] else default


def strip_digits(image_rgb, quad, n_digits, segment=True, polarity='median'):
    """Digit crops for every wheel of one strip.

    polarity: 'median' (normalize_polarity, selected on val) or 'hypothesis' (choose_polarity)."""
    strip = enhance(warp_strip(image_rgb, quad, n_digits))
    strip = choose_polarity(strip, n_digits) if polarity == 'hypothesis' else normalize_polarity(strip, n_digits)
    slots = split_slots(strip, n_digits)
    return [segment_digit(s)[0] if segment else _fit(s) for s in slots]


def glyph_digit(glyph_gray, segment=True):
    """A single captured wheel glyph treated as one slot."""
    slot = cv2.resize(glyph_gray, (SLOT_W, SLOT_H), interpolation=cv2.INTER_AREA)
    slot = normalize_polarity(enhance(slot))
    return segment_digit(slot)[0] if segment else _fit(slot)


class TemplateClassifier:
    """Nearest class-mean template under normalized cross-correlation."""

    def fit(self, digits, labels):
        x = self._norm(np.asarray(digits, np.float32).reshape(len(digits), -1))
        labels = np.asarray(labels)
        self.templates = self._norm(np.stack([x[labels == c].mean(0) for c in range(10)]))
        return self

    @staticmethod
    def _norm(x):
        x = x - x.mean(1, keepdims=True)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

    def predict(self, digits):
        x = self._norm(np.asarray(digits, np.float32).reshape(len(digits), -1))
        return (x @ self.templates.T).argmax(1)
