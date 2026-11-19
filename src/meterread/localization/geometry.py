"""Oriented strip boxes and batched differentiable cropping.

A strip box is (cx, cy, h, pitch, angle) in source pixels/radians. Its width is
``n_digits * pitch``. Crops are produced with ``affine_grid``/``grid_sample`` so
that thousands of candidate boxes can be scored by the recognizer on the GPU.
The crop occupies the first ``n_digits`` of the recognizer's ``n_slots`` slots;
remaining slots are filled with the crop's median colour, matching
``meterread.preprocessing.images.prepare_counter_crop``.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

LR_HW = (24, 96)
HR_HW = (48, 192)


def box_corners(box, n_digits):
    """(4, 2) corners TL, TR, BR, BL of a strip box."""
    cx, cy, h, pitch, angle = map(float, box)
    w = n_digits * pitch
    c, s = math.cos(angle), math.sin(angle)
    local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rot = np.array([[c, -s], [s, c]])
    return (local @ rot.T + [cx, cy]).astype(np.float32)


def box_iou_axis(box, n_digits, xyxy):
    """IoU between the axis-aligned hull of a strip box and an xyxy box."""
    q = box_corners(box, n_digits)
    a = [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
    ix = max(0.0, min(a[2], xyxy[2]) - max(a[0], xyxy[0]))
    iy = max(0.0, min(a[3], xyxy[3]) - max(a[1], xyxy[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]) - inter
    return inter / area if area > 0 else 0.0


def crop_quad(image, quad, n_digits, n_slots=6, lr_hw=LR_HW):
    """Homography crop of a quadrilateral into the first n_digits slots of a
    24x96 recognizer input; remaining slots get the strip's median colour."""
    lh, lw = lr_hw
    width = round(lw * n_digits / n_slots)
    src = np.asarray(quad, np.float32)
    # Supersample then area-resize to avoid aliasing from large source strips.
    sh, sw = lh * 4, width * 4
    dst = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], np.float32)
    big = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (sw, sh),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strip = cv2.resize(big, (width, lh), interpolation=cv2.INTER_AREA)
    canvas = np.empty((lh, lw, 3), np.uint8)
    canvas[:] = np.median(strip.reshape(-1, 3), axis=0).astype(np.uint8)
    canvas[:, :width] = strip
    return canvas


def _theta(boxes, n_digits, img_hw):
    """Affine matrices mapping the normalized output grid into the source image."""
    H, W = img_hw
    cx, cy, h, pitch, angle = boxes.unbind(-1)
    w = n_digits * pitch
    c, s = torch.cos(angle), torch.sin(angle)
    # output (u, v) in [-1, 1] -> source pixel (x, y) -> source normalized
    sx, sy = 2.0 / W, 2.0 / H
    theta = torch.stack([
        torch.stack([c * w / 2 * sx, -s * h / 2 * sx, (cx * 2 / W - 1)], -1),
        torch.stack([s * w / 2 * sy, c * h / 2 * sy, (cy * 2 / H - 1)], -1),
    ], -2)
    return theta


def crop_strips(image, boxes, n_digits, n_slots=6, lr_hw=LR_HW):
    """image: (3, H, W) float [0, 1]; boxes: (B, 5). Returns (B, 3, lr_h, lr_w)."""
    B = boxes.shape[0]
    lh, lw = lr_hw
    width = round(lw * n_digits / n_slots)
    theta = _theta(boxes, n_digits, image.shape[-2:])
    grid = F.affine_grid(theta, (B, 3, lh, width), align_corners=False)
    crops = F.grid_sample(image.unsqueeze(0).expand(B, -1, -1, -1), grid, mode='bilinear',
                          padding_mode='border', align_corners=False)
    if width == lw:
        return crops
    fill = crops.flatten(2).median(-1).values[:, :, None, None]
    return torch.cat([crops, fill.expand(-1, -1, lh, lw - width)], -1)


def prepare_image(image_rgb, device, blur_sigma=0.8):
    """uint8 HWC -> float CHW on device with a light anti-alias blur."""
    t = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(device).permute(2, 0, 1).float() / 255
    if blur_sigma > 0:
        r = max(1, int(round(blur_sigma * 3)))
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-x ** 2 / (2 * blur_sigma ** 2))
        k = k / k.sum()
        t = F.conv2d(t[:, None], k.view(1, 1, 1, -1), padding=(0, r))
        t = F.conv2d(t, k.view(1, 1, -1, 1), padding=(r, 0))[:, 0]
    return t


def recognize_strips(recognizer, crops, hr_hw=HR_HW):
    """Bicubic x2 then recognizer; returns log-probabilities (B, slots, 10)."""
    hr = F.interpolate(crops, size=hr_hw, mode='bicubic', align_corners=False).clamp(0, 1)
    return recognizer(hr).float().log_softmax(-1)
