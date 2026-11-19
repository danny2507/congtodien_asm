"""Read a meter from full-frame photographs: localize -> rectify -> OCR -> fusion.

Each frame is localized independently by the StripLocalizer, rectified by a
homography into the recognizer's 24x96 input, and the aligned crops go through
the existing MeterReader (multi-frame logit fusion, temperature, history).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from meterread.localization.detector import decode, load_localizer
from meterread.localization.geometry import box_corners, crop_quad
from meterread.paths import PROJECT_ROOT
from .history import HistoryFusion
from .reader import MeterReader


@dataclass
class FrameLocalization:
    quad: list            # 4 corners TL, TR, BR, BL in source pixels
    box: list             # cx, cy, h, pitch, angle
    confidence: float     # heatmap peak


class FullFrameReader:
    def __init__(self, localizer, reader: MeterReader):
        self.localizer = localizer.to(reader.device).eval()
        self.reader = reader

    @staticmethod
    def _rgb(frame):
        if isinstance(frame, (str, Path)):
            from meterread.datasets.quanhui_full import read_image
            return read_image(frame)
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('Frames must be RGB uint8 H,W,3 images or paths')
        return frame

    @torch.no_grad()
    def localize(self, image, n_digits):
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div(255)[None]
        box, conf = decode(self.localizer(x.to(self.reader.device)))
        box = box[0].cpu().numpy()
        return FrameLocalization(box_corners(box, n_digits).astype(float).round(2).tolist(),
                                 [round(float(v), 3) for v in box], float(conf[0]))

    def predict(self, frames, *, n_digits=5, history=None):
        """frames: one or several photographs of the same meter at one visit."""
        if isinstance(frames, (str, Path)) or isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        images = [self._rgb(f) for f in frames]
        if not images:
            raise ValueError('At least one frame is required')
        locs = [self.localize(im, n_digits) for im in images]
        crops = [crop_quad(im, np.asarray(loc.quad, np.float32), n_digits) for im, loc in zip(images, locs)]
        fused = self.reader.predict(crops, n_digits=n_digits, history=history, aligned=True)
        result = fused.to_dict()
        result['frames'] = [asdict(loc) for loc in locs]
        return result, crops


def create_full_frame_reader(*, localizer='runs/localization_r2/localizer.pt',
                             recognizer='runs/real_recognizer_r2/recognizer.pt', calibration=None,
                             policy='image_only', rule=None, gate_run=None, device='auto',
                             confidence_threshold=.95, rejection_threshold=.01):
    """Policies: image_only, always_history, rule_soft (default rule unless given),
    learned_soft (needs a frozen gate run, e.g. runs/history_gate_confirmed)."""
    from meterread.models.recognizer import load_recognizer
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    rec_path = PROJECT_ROOT / recognizer
    calibration = Path(calibration) if calibration else rec_path.parent / 'calibration.json'
    temperature = 1.0
    if calibration.exists():
        temperature = {int(k): v for k, v in json.loads(calibration.read_text(encoding='utf-8'))['temperature'].items()}
    fusion = HistoryFusion(policy, gate_run=PROJECT_ROOT / gate_run if gate_run else None, rule=rule,
                           rejection_threshold=rejection_threshold, confidence_threshold=confidence_threshold)
    reader = MeterReader(load_recognizer(rec_path, device)[0], device=device, temperature=temperature,
                         fusion=fusion, name='full_frame', audit={'recognizer': str(rec_path),
                                                                  'localizer': str(PROJECT_ROOT / localizer),
                                                                  'calibration': str(calibration)})
    return FullFrameReader(load_localizer(PROJECT_ROOT / localizer, device), reader)
