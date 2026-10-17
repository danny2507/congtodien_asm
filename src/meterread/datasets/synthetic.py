"""Deterministic paired synthetic data, split by independently rendered meter ID.

The test set uses different values/styles/seeds from training; no burst frame
or degraded variant of a training meter is copied into another split.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from meterread.degrade.pipeline import ORDER, apply_plan, sample_plan
from meterread.synth.render import random_strip

SPLIT_OFFSETS = {"train": 0, "val": 1_000_000_007, "test": 2_000_000_011}


class SyntheticMeterDataset(Dataset):
    """Finite, reproducible strips with fixed clean/degraded pairs.

    ``sample`` exposes uint8 RGB arrays for evaluation and burst generation;
    ``__getitem__`` exposes tensors for the training DataLoader.
    """

    def __init__(self, size: int, seed: int = 42, split: str = "train",
                 image_hw=(64, 256), n_int: int = 5, n_dec: int = 1,
                 levels=(0, 1, 2, 3, 4, 5), p_roll: float = 0.3,
                 cache: bool = True, only: list[str] | None = None):
        if split not in SPLIT_OFFSETS:
            raise ValueError(f"Unknown split {split!r}")
        if size < 1 or n_int < 1 or n_dec < 0:
            raise ValueError("size/n_int must be positive and n_dec nonnegative")
        if not levels or any(lv not in range(6) for lv in levels):
            raise ValueError("levels must be a nonempty sequence in 0..5")
        if len(image_hw) != 2 or any(int(side) < 1 for side in image_hw):
            raise ValueError("image_hw must contain two positive sizes")
        if not 0 <= p_roll <= 1:
            raise ValueError("p_roll must be in [0, 1]")
        if only is not None and (not only or any(op not in ORDER for op in only)):
            raise ValueError(f"only must contain at least one known degradation: {ORDER}")
        self.size, self.seed, self.split = int(size), int(seed), split
        self.image_hw = tuple(map(int, image_hw))
        self.n_int, self.n_dec = n_int, n_dec
        self.levels, self.p_roll, self.only = tuple(levels), p_roll, only
        self._cache = {} if cache else None

    def __len__(self):
        return self.size

    def _seed(self, index):
        return self.seed + SPLIT_OFFSETS[self.split] + int(index) * 104729

    def sample(self, index: int, level: int | None = None, n_frames: int = 1) -> dict[str, Any]:
        if not 0 <= index < self.size:
            raise IndexError(index)
        if level is not None and level not in range(6):
            raise ValueError("level must be 0..5")
        if n_frames < 1:
            raise ValueError("n_frames must be positive")
        key = (index, level, n_frames)
        if self._cache is not None and key in self._cache:
            return self._cache[key]
        rng = np.random.default_rng(self._seed(index))
        strip = random_strip(rng, n_int=self.n_int, n_dec=self.n_dec,
                             out_hw=self.image_hw, p_roll=self.p_roll)
        lv = int(rng.choice(self.levels)) if level is None else int(level)
        plan = sample_plan(lv, rng, only=self.only)
        result = {"clean": strip.image, "frames": [apply_plan(strip.image, plan, f) for f in range(n_frames)],
                  "digits": np.asarray(strip.digits, dtype=np.int64), "text": strip.text,
                  "value": int(strip.text), "roll_t": strip.roll_t,
                  "sample_id": f"{self.split}:{self.seed}:{index:08d}",
                  "level": lv, "plan": plan.to_dict(), "style": asdict(strip.style)}
        if self._cache is not None:
            self._cache[key] = result
        return result

    def __getitem__(self, index):
        sample = self.sample(index)
        tensor = lambda x: torch.from_numpy(x.transpose(2, 0, 1).copy()).float().div_(255)
        return {"clean": tensor(sample["clean"]), "degraded": tensor(sample["frames"][0]),
                "digits": torch.from_numpy(sample["digits"].copy()),
                "sample_id": sample["sample_id"], "level": sample["level"]}


def make_datasets(config: dict) -> tuple[SyntheticMeterDataset, SyntheticMeterDataset, SyntheticMeterDataset]:
    """Accept the complete experiment JSON or its data subsection."""
    data = dict(config.get("data", config))
    seed = int(config.get("seed", data.pop("seed", 42)))
    sizes = {split: int(data.pop(f"{split}_size", default))
             for split, default in (("train", 2048), ("val", 256), ("test", 256))}
    return tuple(SyntheticMeterDataset(size=sizes[split], seed=seed, split=split, **data)
                 for split in ("train", "val", "test"))
