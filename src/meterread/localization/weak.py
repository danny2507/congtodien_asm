"""Weakly supervised strip localization from reading labels.

Training images carry a reading label but no box. For each training image we
search strip boxes and keep the one under which the frozen recognizer assigns
the highest likelihood to the known reading:

    box* = argmax_b  sum_k log P(label_k | crop(image, b), slot k)

These pseudo-boxes supervise a localization network that needs no label at
test time. The label is used only here, on the training split.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from .geometry import crop_strips, prepare_image, recognize_strips


@dataclass
class SearchConfig:
    heights: tuple = (36, 44, 52, 60, 70, 82)
    pitch_ratios: tuple = (0.55, 0.65, 0.78)     # wheel pitch / strip height
    stride: int = 10
    refine_top: int = 6
    refine_steps: int = 2
    batch: int = 4096


def _label_logp(logp, label):
    idx = torch.tensor([int(c) for c in label], device=logp.device)
    n = len(label)
    return logp[:, torch.arange(n, device=logp.device), idx].sum(-1)


@torch.inference_mode()
def score_boxes(recognizer, image_t, boxes, label, n_slots=6, batch=4096):
    out = []
    for i in range(0, len(boxes), batch):
        crops = crop_strips(image_t, boxes[i:i + batch], len(label), n_slots)
        out.append(_label_logp(recognize_strips(recognizer, crops), label))
    return torch.cat(out)


def coarse_grid(img_hw, n_digits, cfg: SearchConfig, device):
    H, W = img_hw
    boxes = []
    for h, r in itertools.product(cfg.heights, cfg.pitch_ratios):
        w = n_digits * r * h
        if w > W * 1.05 or h > H:
            continue
        xs = np.arange(w / 2 - 0.05 * W, W - w / 2 + 0.05 * W + 1, cfg.stride)
        ys = np.arange(h / 2, H - h / 2 + 1, cfg.stride * 0.6)
        for x, y in itertools.product(xs, ys):
            boxes.append((x, y, h, r * h, 0.0))
    return torch.tensor(boxes, dtype=torch.float32, device=device)


def _neighbours(box, scale, device):
    cx, cy, h, pitch, angle = box.tolist()
    out = []
    for dx, dy, dh, dp, da in itertools.product((-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1)):
        out.append((cx + dx * 4 * scale, cy + dy * 3 * scale, h * (1 + dh * 0.08 * scale),
                    pitch * (1 + dp * 0.06 * scale), angle + da * 0.04 * scale))
    return torch.tensor(out, dtype=torch.float32, device=device)


def search(recognizer, image_rgb, label, cfg: SearchConfig | None = None, device='cuda'):
    """Return (best_box (5,), mean per-digit log-prob, per-digit probabilities)."""
    cfg = cfg or SearchConfig()
    image_t = prepare_image(image_rgb, device)
    boxes = coarse_grid(image_t.shape[-2:], len(label), cfg, device)
    scores = score_boxes(recognizer, image_t, boxes, label, batch=cfg.batch)
    top = boxes[scores.topk(min(cfg.refine_top, len(scores))).indices]
    best_box, best = boxes[scores.argmax()], scores.max()
    for step in range(cfg.refine_steps):
        scale = 1.0 / (2 ** step)
        candidates = torch.cat([_neighbours(b, scale, device) for b in top])
        s = score_boxes(recognizer, image_t, candidates, label, batch=cfg.batch)
        if s.max() > best:
            best, best_box = s.max(), candidates[s.argmax()]
        top = candidates[s.topk(min(cfg.refine_top, len(s))).indices]
    return best_box.cpu().numpy(), float(best) / len(label)
