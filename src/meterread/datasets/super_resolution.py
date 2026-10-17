"""Synthetic/manifest SR datasets with correlated frame tracks and split checks."""
from pathlib import Path
import csv
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from .synthetic import SPLIT_OFFSETS, SyntheticMeterDataset
from meterread.degrade.pipeline import apply_plan, sample_plan

def image_tensor(image):
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255)


def read_manifest(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        return result["samples"] if isinstance(result, dict) else result
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class SRDataset(Dataset):
    """Synthetic meter tracks or labeled manifest crops with simulated LR.

    A single real photo is never claimed to be a real multiframe track or a
    genuine paired SR capture. Such generated frames carry an explicit source
    tag. All frames in a synthetic track share clean content and static noise.
    Manifest image paths are workspace-relative (or absolute).
    """
    def __init__(self, size, seed=42, split="train", image_hw=(48, 192),
                 n_int=5, n_dec=1, levels=(0, 1, 2, 3), p_roll=.3,
                 cache=True, only=None, upscale=2, n_frames=5,
                 manifest=None, root_dir=None):
        if upscale not in (2, 4) or n_frames < 1:
            raise ValueError("upscale must be 2 or 4 and n_frames positive")
        if any(side % upscale for side in image_hw):
            raise ValueError("HR image_hw must be divisible by upscale")
        self.seed, self.split, self.image_hw = int(seed), split, tuple(image_hw)
        self.n_int, self.n_dec, self.n_frames, self.upscale = n_int, n_dec, int(n_frames), upscale
        self.levels, self.only = tuple(levels), only
        if not self.levels or any(level not in range(6) for level in self.levels):
            raise ValueError("levels must be a nonempty sequence in 0..5")
        self.epoch = 0
        self.root_dir = Path(root_dir) if root_dir else Path.cwd()
        self.manifest = Path(manifest) if manifest else None
        self.rows = None
        self._cache = {} if cache else None
        if self.manifest:
            rows = read_manifest(self.manifest)
            # Unsplit manifests are accepted only when each split has its own file.
            rows = [row for row in rows if not row.get("split") or row["split"] == split]
            self.rows = rows[:int(size)] if size is not None else rows
            if not self.rows:
                raise ValueError(f"No {split} rows in {manifest}")
            for row in self.rows:
                text = str(row.get("text") or row.get("label") or "")
                if len(text) != n_int + n_dec or not text.isascii() or not text.isdigit():
                    raise ValueError(f"Expected {n_int+n_dec} ASCII digits, got {text!r}")
                if not row.get("image"):
                    raise ValueError("Manifest rows require image paths")
            self.size = len(self.rows)
            self.synthetic = None
        else:
            self.synthetic = SyntheticMeterDataset(size=int(size), seed=seed, split=split,
                image_hw=image_hw, n_int=n_int, n_dec=n_dec, levels=levels, p_roll=p_roll,
                cache=False, only=only)
            self.size = len(self.synthetic)

    def __len__(self):
        return self.size

    @property
    def group_ids(self):
        if self.rows is None:
            return {f"{self.split}:{i}" for i in range(self.size)}
        return {str(row.get("group_id") or row["image"]) for row in self.rows}

    def _path(self, text):
        path = Path(text)
        if path.is_absolute():
            return path
        candidate = self.root_dir / path
        return candidate if candidate.exists() else self.manifest.parent / path

    def sample(self, index, level=None, n_frames=None):
        if not 0 <= index < self.size:
            raise IndexError(index)
        frames_count = self.n_frames if n_frames is None else int(n_frames)
        if level is not None and level not in range(6):
            raise ValueError("level must be in 0..5")
        if frames_count < 1:
            raise ValueError("n_frames must be positive")
        key = (index, level, frames_count)
        if self._cache is not None and key in self._cache:
            return self._cache[key]
        if self.synthetic is not None:
            sample = self.synthetic.sample(index, level=level, n_frames=frames_count)
            hr, frames = sample["clean"], sample["frames"]
            digits, sample_id, lv = sample["digits"], sample["sample_id"], sample["level"]
            source, domain = "synthetic", "rendered_meter"
            source_id = "synthetic_renderer"
            plan = sample["plan"]
        else:
            row = self.rows[index]
            path = self._path(row["image"])
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            hr = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if row.get("crop_box"):
                box = row["crop_box"]
                x0, y0, x1, y1 = map(int, json.loads(box) if isinstance(box, str) else box)
                hr = hr[y0:y1, x0:x1]
            hr = cv2.resize(hr, self.image_hw[::-1], interpolation=cv2.INTER_AREA)
            rng = np.random.default_rng(self.seed + SPLIT_OFFSETS[self.split] + index * 104729)
            lv = int(rng.choice(self.levels)) if level is None else int(level)
            sampled_plan = sample_plan(lv, rng, only=self.only)
            frames = [apply_plan(hr, sampled_plan, f) for f in range(frames_count)]
            digits = np.array([int(char) for char in str(row.get("text") or row["label"])], np.int64)
            # A capture group may cover many rows; meter/sample identity must
            # still be unique within that group.
            sample_id = str(row.get("sample_id") or row["image"])
            source, domain = "real_synthetic_lr", row.get("domain", "real_crop")
            source_id = row.get("source_id") or row.get("source_family") or domain
            plan = sampled_plan.to_dict()
        lr_hw = (self.image_hw[1] // self.upscale, self.image_hw[0] // self.upscale)
        result = {"hr": hr, "lr_frames": [cv2.resize(frame, lr_hw, interpolation=cv2.INTER_AREA) for frame in frames],
                  "digits": digits, "sample_id": sample_id, "level": lv, "source": source,
                  "domain": domain, "paired_real": False, "captured_frames": 1 if self.rows is not None else 0,
                  "plan": plan, "label_text": "".join(map(str, digits)), "source_id": source_id}
        if self._cache is not None:
            self._cache[key] = result
        return result

    def __getitem__(self, index):
        sample = self.sample(index)
        # Cycle all five correlated degradations without treating them as independent meters.
        frame = self.epoch % len(sample["lr_frames"])
        return {"hr": image_tensor(sample["hr"]), "lr": image_tensor(sample["lr_frames"][frame]),
                "digits": torch.from_numpy(sample["digits"].copy()),
                "sample_id": sample["sample_id"], "level": sample["level"]}


class SRMixedDataset(Dataset):
    """Combine synthetic and manifest meters while preserving track boundaries."""
    def __init__(self, datasets):
        self.datasets = datasets
        first = datasets[0]
        for name in ("seed", "split", "image_hw", "n_int", "n_dec", "n_frames", "upscale"):
            setattr(self, name, getattr(first, name))
        self.offsets = np.cumsum([0] + [len(dataset) for dataset in datasets])
        self._epoch = 0

    def __len__(self):
        return int(self.offsets[-1])

    @property
    def epoch(self):
        return self._epoch

    @epoch.setter
    def epoch(self, value):
        self._epoch = value
        for dataset in self.datasets:
            dataset.epoch = value

    @property
    def group_ids(self):
        return set().union(*(dataset.group_ids for dataset in self.datasets))

    def _locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return self.datasets[part], int(index - self.offsets[part])

    def sample(self, index, level=None, n_frames=None):
        dataset, inner_index = self._locate(index)
        return dataset.sample(inner_index, level=level, n_frames=n_frames)

    def __getitem__(self, index):
        dataset, inner_index = self._locate(index)
        return dataset[inner_index]


def make_sr_datasets(config):
    data = dict(config["data"])
    manifests = data.pop("manifests", {})
    common_manifest = data.pop("manifest", None)
    synthetic_sizes = data.pop("synthetic_sizes", {})
    data.setdefault("upscale", config.get("sr", {}).get("model_args", {}).get("upscale", 2))
    result = []
    sizes = {split: data.pop(f"{split}_size", default) for split, default in
             (("train", 2048), ("val", 256), ("test", 256))}
    for split in ("train", "val", "test"):
        manifest = manifests.get(split, common_manifest)
        dataset = SRDataset(size=sizes[split], seed=config.get("data_seed", config.get("seed", 42)), split=split,
                            manifest=manifest, **data)
        if manifest and int(synthetic_sizes.get(split, 0)):
            synthetic = SRDataset(size=int(synthetic_sizes[split]), seed=config.get("data_seed", config.get("seed", 42)),
                                  split=split, **data)
            dataset = SRMixedDataset([dataset, synthetic])
        result.append(dataset)
    for i, a in enumerate(result):
        for b in result[i + 1:]:
            if a.group_ids & b.group_ids:
                raise ValueError(f"Manifest group_id overlap between {a.split} and {b.split}")
    return tuple(result)
