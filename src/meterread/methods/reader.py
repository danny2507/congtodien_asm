"""Import-and-run SR/OCR and history-aware meter reading pipeline."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from meterread.preprocessing.images import prepare_counter_crop, to_tensor
from .history import HistoryFusion


class MeterReader:
    """Recognize aligned digit crops, aggregate frame logits, and apply history.

    Inputs are RGB uint8 arrays or image paths. Crops must contain only the digit
    strip. n_digits is wheel count, not the true reading. aligned=True means the
    caller already made 24x96 model inputs (including a neutral sixth slot).
    """

    def __init__(self, recognizer, super_resolution=None, *, device='cpu',
                 temperature=1., fusion=None, input_hw=(24, 96), output_hw=(48, 192),
                 name='custom', enhance=None, audit=None):
        if str(device) == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.recognizer = recognizer.to(self.device).eval()
        self.super_resolution = super_resolution.to(self.device).eval() if super_resolution is not None else None
        self.temperature = temperature
        temperatures = temperature.values() if isinstance(temperature, dict) else [temperature]
        if any(not np.isfinite(t) or t <= 0 for t in temperatures):
            raise ValueError('OCR temperature must be finite and positive')
        self.fusion = fusion if fusion is not None else HistoryFusion()
        self.input_hw, self.output_hw = tuple(input_hw), tuple(output_hw)
        self.name, self.enhance, self.audit = name, enhance, dict(audit or {})

    def _frames(self, frames, n_digits, aligned):
        if n_digits not in (5, 6) or n_digits > self.recognizer.n_digits:
            raise ValueError('n_digits must be 5 or 6 and fit the recognizer')
        if isinstance(frames, (str, Path)) or isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        images = []
        for frame in frames:
            if isinstance(frame, (str, Path)):
                with Image.open(frame) as image:
                    frame = np.asarray(image.convert('RGB')).copy()
            frame = np.asarray(frame)
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
                raise ValueError('Frames must be nonempty RGB uint8 H,W,3 images')
            if aligned:
                if frame.shape[:2] != self.input_hw:
                    raise ValueError(f'Aligned frames must have shape {self.input_hw}')
                images.append(frame)
            else:
                images.append(prepare_counter_crop(frame, n_digits, self.input_hw, self.recognizer.n_digits))
        if not images:
            raise ValueError('At least one frame is required')
        return self.enhance(images) if self.enhance is not None else images

    @torch.inference_mode()
    def predict_probabilities(self, frames, *, n_digits=5, aligned=False):
        images = self._frames(frames, n_digits, aligned)
        temperature = self.temperature.get(len(images)) if isinstance(self.temperature, dict) else self.temperature
        if temperature is None:
            raise ValueError(f'No calibration for {len(images)} frames; supply a temperature explicitly')
        lr = to_tensor(images, self.device)
        if self.super_resolution is None:
            hr = F.interpolate(lr, size=self.output_hw, mode='bicubic', align_corners=False).clamp(0, 1)
        else:
            hr = self.super_resolution(lr)
        logits = self.recognizer(hr)[:, :n_digits].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError('Recognizer returned nonfinite logits')
        return ((logits.sum(0) / temperature).softmax(-1).numpy(),
                (logits / temperature).softmax(-1).numpy())

    def predict(self, frames, *, n_digits=5, history=None, aligned=False):
        probabilities, frame_probabilities = self.predict_probabilities(frames, n_digits=n_digits, aligned=aligned)
        return self.fusion.predict(probabilities, history, frame_probabilities)

    def predict_batch(self, batch, *, histories=None):
        """Consume collate_tracks output; padding frames are excluded from OCR."""
        n = len(batch['frames'])
        if histories is not None and len(histories) != n:
            raise ValueError('One history per sample is required')
        result = []
        for i in range(n):
            frames = batch['frames'][i, batch['frame_mask'][i]].detach().cpu()
            images = (frames.permute(0, 2, 3, 1).numpy().clip(0, 1) * 255).round().astype(np.uint8)
            result.append(self.predict(images, n_digits=int(batch['n_digits'][i]),
                                       history=histories[i] if histories is not None else None, aligned=True))
        return result
