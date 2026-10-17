"""Recognition-guided true SR with shared warmup and matched GAN ablation.

Inspired by ICPR2026 LRLPR winner's reconstruction/OCR/perceptual/KL recipe:
https://arxiv.org/html/2604.22506v1#S3.SS1
Our small RRDB, frozen HR OCR teacher (optional EMA OCR teacher), synthetic LR,
and adversarial ablation differ from the winning system. No GAN is attributed
to that winner. The evaluator OCR is fixed across all image methods.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import SPLIT_OFFSETS, SyntheticMeterDataset
from .degrade.pipeline import apply_plan, sample_plan
from .models.recognizer import WheelRecognizer, load_recognizer
from .models.restorer import PatchDiscriminator
from .models.superres import SmallRRDBSR
from .train import Logger, _loss, _save, check_finite, choose_device, seed_everything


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


@torch.no_grad()
def evaluate_sr_validation(g, recognizer, loader, device, n_dec):
    g.eval()
    recognizer.eval()
    total, correct_digits, correct_exact, correct_int = 0, 0, 0, 0
    ce_sum, l1_sum, mse_sum = 0., 0., 0.
    for batch in loader:
        lr, hr, labels = (batch[key].to(device) for key in ("lr", "hr", "digits"))
        output = g(lr)
        logits = recognizer(output)
        same = logits.argmax(-1) == labels
        b = len(labels)
        total += b
        correct_digits += same.sum().item()
        correct_exact += same.all(1).sum().item()
        correct_int += same[:, :labels.shape[1] - n_dec].all(1).sum().item()
        ce_sum += _loss(logits, labels).item() * b
        l1_sum += F.l1_loss(output, hr).item() * b
        mse_sum += F.mse_loss(output, hr).item() * b
    return {"digit_accuracy": correct_digits / (total * labels.shape[1]),
            "exact_accuracy": correct_exact / total, "integer_accuracy": correct_int / total,
            "ce": ce_sum / total, "l1": l1_sum / total,
            "psnr": float(-10 * np.log10(max(mse_sum / total, 1e-12)))}


def freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@torch.no_grad()
def ema_update(teacher, student, decay):
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.lerp_(source.detach(), 1 - decay)
    for target, source in zip(teacher.buffers(), student.buffers()):
        if target.is_floating_point():
            target.lerp_(source.detach(), 1 - decay)
        else:
            target.copy_(source)


def guidance_losses(output, hr, labels, student, teacher, perceptual_model, temperature=2.):
    if temperature <= 0:
        raise ValueError("KL temperature must be positive")
    # Native LSTM supports backpropagation to input while an OCR model is frozen/eval.
    with torch.backends.cudnn.flags(enabled=False):
        student_logits = student(output)
    recognition = _loss(student_logits, labels)
    with torch.no_grad():
        target_logits = teacher(hr)
        target_features = perceptual_model.backbone((hr - .5) / .5)
    features = perceptual_model.backbone((output - .5) / .5)
    perceptual = F.l1_loss(features, target_features)
    # Mean over samples AND wheel positions; no accidental n_digits multiplier.
    kl = F.kl_div(F.log_softmax(student_logits.float() / temperature, -1),
                  F.softmax(target_logits.float() / temperature, -1), reduction="none").sum(-1).mean() * temperature**2
    return recognition, perceptual, kl


def train_sr(config, output, device_override=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    device = choose_device(device_override or config.get("device", "auto"))
    amp = bool(config.get("amp", True)) and device.type == "cuda"
    hr_scaler = torch.amp.GradScaler("cuda", enabled=amp)
    autocast = lambda: torch.autocast(device_type=device.type, enabled=amp)
    cfg = config["training"]
    for key in ("warmup_epochs", "branch_epochs"):
        if int(cfg.get(key, 0)) < 1:
            raise ValueError(f"training.{key} must be positive")
    train_data, val_data, test_data = make_sr_datasets(config)
    if config.get("num_workers", 0) != 0:
        raise ValueError("Use num_workers=0: deterministic epoch frame cycling occurs in parent process")
    loader_args = dict(batch_size=int(config.get("batch_size", 16)), num_workers=0,
                       pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    logger = Logger(output)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest_paths = set(config["data"].get("manifests", {}).values())
    if config["data"].get("manifest"):
        manifest_paths.add(config["data"]["manifest"])
    provenance = {"data_seed": int(config.get("data_seed", seed)),
                  "manifests_sha256": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                       for path in sorted(manifest_paths)},
                  "sizes": {"train": len(train_data), "val": len(val_data), "test": len(test_data)}}
    (output / "data_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    logger.log({"event": "start", "device": str(device), "amp": amp, "seed": seed,
                "data_seed": int(config.get("data_seed", seed)),
                "torch": str(torch.__version__), "train": len(train_data), "val": len(val_data),
                "test": len(test_data), "hr_hw": train_data.image_hw,
                "lr_hw": [side // train_data.upscale for side in train_data.image_hw],
                "joint_ocr": bool(cfg.get("joint_ocr", False)),
                "paper": "https://arxiv.org/html/2604.22506v1#S3.SS1",
                "adaptation": "small RRDB; HR OCR teacher; GAN is a separate ablation",
                "recognizer_initialization": config.get("recognizer_checkpoint"),
                "hr_ocr_pretraining_epochs": int(cfg.get("pretrain_hr_epochs", 0))})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n_digits = train_data.n_int + train_data.n_dec
    recognizer_checkpoint = config.get("recognizer_checkpoint")
    if recognizer_checkpoint:
        evaluator, rec_ck = load_recognizer(recognizer_checkpoint, device)
        rec_args = rec_ck["model_args"]
    else:
        rec_args = config.get("recognizer_args", {"n_digits": n_digits, "width": 16, "hidden": 64})
        evaluator = WheelRecognizer(**rec_args).to(device)
        if int(cfg.get("pretrain_hr_epochs", 0)) < 1:
            raise ValueError("New OCR requires training.pretrain_hr_epochs >= 1")
    if evaluator.n_digits != n_digits:
        raise ValueError(f"Recognizer has {evaluator.n_digits} wheels; dataset has {n_digits}")
    # Optional HR-only teacher preparation is shared across all methods and never sees test images.
    opt_rec = torch.optim.AdamW(evaluator.parameters(), lr=cfg.get("ocr_lr", .001), weight_decay=1e-4)
    for epoch in range(int(cfg.get("pretrain_hr_epochs", 0))):
        evaluator.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
        losses = []
        for batch in loader:
            hr, labels = batch["hr"].to(device), batch["digits"].to(device)
            opt_rec.zero_grad(set_to_none=True)
            with autocast():
                loss = _loss(evaluator(hr), labels)
            check_finite(loss, "hr_ocr")
            hr_scaler.scale(loss).backward()
            hr_scaler.unscale_(opt_rec)
            torch.nn.utils.clip_grad_norm_(evaluator.parameters(), 5.)
            hr_scaler.step(opt_rec)
            hr_scaler.update()
            losses.append(loss.item())
        logger.log({"stage": "hr_ocr", "epoch": epoch + 1, "loss": float(np.mean(losses))})
    freeze(evaluator)
    _save({"model_args": rec_args, "state_dict": evaluator.state_dict(), "config": config,
           "stage": "fixed_evaluator_hr_teacher", "seed": seed}, output / "recognizer.pt")
    del opt_rec
    model_args = config["sr"]["model_args"]
    if int(model_args.get("upscale", 2)) != train_data.upscale:
        raise ValueError("SR model upscale and dataset upscale differ")
    warmup = SmallRRDBSR(**model_args).to(device)
    branches = ["warmup", "nongan", "gan"]
    warmup_state = None
    warmup_sha = None
    for stage in branches:
        # Both branches begin from the exact same reconstruction checkpoint and
        # receive the same epoch/frame schedule. GAN receives no extra epochs.
        seed_everything(seed + 1000)
        g = warmup if stage == "warmup" else SmallRRDBSR(**model_args).to(device)
        if stage != "warmup":
            g.load_state_dict(warmup_state)
        joint = bool(cfg.get("joint_ocr", False)) and stage != "warmup"
        student = copy.deepcopy(evaluator).to(device)
        if joint:
            for parameter in student.parameters():
                parameter.requires_grad_(True)
        teacher = freeze(copy.deepcopy(evaluator).to(device))
        d_args = config["sr"].get("discriminator_args", {"base": 16, "n_layers": 2})
        discriminator = PatchDiscriminator(**d_args).to(device) if stage == "gan" else None
        params = list(g.parameters()) + (list(student.parameters()) if joint else [])
        optimizer = torch.optim.Adam(params, lr=cfg.get("lr", .0002), betas=(.5, .999))
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg.get("lr", .0002), betas=(.5, .999)) if discriminator else None
        # Fresh, identical G AMP state in BOTH ablation branches. Discriminator
        # overflow/growth must not alter the generator's AMP update schedule.
        g_scaler = torch.amp.GradScaler("cuda", enabled=amp)
        d_scaler = torch.amp.GradScaler("cuda", enabled=amp) if discriminator else None
        logger.log({"event": "stage_start", "stage": stage,
                    "g_amp_init_scale": g_scaler.get_scale(),
                    "d_amp_init_scale": d_scaler.get_scale() if d_scaler else None})
        stage_g_steps, stage_g_skipped, stage_d_steps, stage_d_skipped = 0, 0, 0, 0
        best = float("inf")
        epochs = int(cfg["warmup_epochs"] if stage == "warmup" else cfg["branch_epochs"])
        for epoch in range(epochs):
            start = time.perf_counter()
            g.train()
            student.train(joint)
            if discriminator:
                discriminator.train()
            seed_everything(seed + 1000 + epoch)
            train_data.epoch = epoch
            loader = DataLoader(train_data, shuffle=True,
                generator=torch.Generator().manual_seed(seed + 1000 + epoch), **loader_args)
            sums = {key: 0. for key in ("loss", "l1", "ocr", "perceptual", "kl", "adversarial", "discriminator")}
            count = 0
            g_steps, g_skipped, d_steps, d_skipped = 0, 0, 0, 0
            for batch in loader:
                lr, hr, labels = (batch[key].to(device) for key in ("lr", "hr", "digits"))
                condition = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
                d_loss = lr.new_zeros(())
                if discriminator:
                    for p in discriminator.parameters():
                        p.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    with torch.no_grad(), autocast():
                        detached = g(lr)
                    with autocast():
                        d_loss = .5 * (F.relu(1 - discriminator(condition, hr)).mean()
                                          + F.relu(1 + discriminator(condition, detached)).mean())
                    check_finite(d_loss, "sr_discriminator")
                    d_scaler.scale(d_loss).backward()
                    d_old_scale = d_scaler.get_scale()
                    d_scaler.step(opt_d)
                    d_scaler.update()
                    if d_scaler.get_scale() < d_old_scale:
                        d_skipped += 1
                    else:
                        d_steps += 1
                    for p in discriminator.parameters():
                        p.requires_grad_(False)
                optimizer.zero_grad(set_to_none=True)
                with autocast():
                    restored = g(lr)
                    l1 = F.l1_loss(restored, hr)
                    ocr, perceptual, kl = [lr.new_zeros(()) for _ in range(3)]
                    if stage != "warmup":
                        ocr, perceptual, kl = guidance_losses(restored, hr, labels, student, teacher,
                                        evaluator, temperature=float(cfg.get("kl_temperature", 2.)))
                    adv = -discriminator(condition, restored).mean() if discriminator else lr.new_zeros(())
                    loss = (cfg.get("lambda_l1", 10.) * l1 + cfg.get("lambda_ocr", 1.) * ocr
                            + cfg.get("lambda_perceptual", .1) * perceptual + cfg.get("lambda_kl", .2) * kl
                            + cfg.get("lambda_adv", .01) * adv)
                check_finite(loss, f"sr_{stage}")
                g_scaler.scale(loss).backward()
                g_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 5.)
                old_scale = g_scaler.get_scale()
                g_scaler.step(optimizer)
                g_scaler.update()
                g_succeeded = g_scaler.get_scale() >= old_scale
                if g_succeeded:
                    g_steps += 1
                else:
                    g_skipped += 1
                if joint and g_succeeded:
                    ema_update(teacher, student, float(cfg.get("ema_decay", .995)))
                b = len(labels)
                count += b
                for key, value in zip(sums, (loss, l1, ocr, perceptual, kl, adv, d_loss)):
                    sums[key] += value.item() * b
            stage_g_steps += g_steps
            stage_g_skipped += g_skipped
            stage_d_steps += d_steps
            stage_d_skipped += d_skipped
            metrics = evaluate_sr_validation(g, evaluator, val_loader, device, train_data.n_dec)
            joint_metrics = evaluate_sr_validation(g, student, val_loader, device, train_data.n_dec) if joint else None
            ema_distance = None
            if joint:
                with torch.no_grad():
                    squared = sum((target.float() - source.float()).square().sum()
                                  for target, source in zip(teacher.parameters(), student.parameters()))
                    dimensions = sum(parameter.numel() for parameter in student.parameters())
                    ema_distance = float(torch.sqrt(squared / dimensions).item())
            # Same frozen evaluator and objective choose BOTH branches.
            score = metrics["l1"] if stage == "warmup" else cfg.get("lambda_l1", 10.) * metrics["l1"] + cfg.get("lambda_ocr", 1.) * metrics["ce"]
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite SR validation score")
            logger.log({"stage": stage, "epoch": epoch + 1,
                        "train": {key: value / count for key, value in sums.items()},
                        "val": metrics, "val_joint_student": joint_metrics,
                        "ema_teacher_student_parameter_rmse": ema_distance,
                        "optimizer_steps": {"g": g_steps, "g_skipped": g_skipped,
                                            "d": d_steps, "d_skipped": d_skipped},
                        "amp_scale": {"g": g_scaler.get_scale(),
                                      "d": d_scaler.get_scale() if d_scaler else None},
                        "selection_score": score, "seconds": time.perf_counter() - start})
            if score < best:
                best = score
                ck = {"G": g.state_dict(), "model_args": model_args, "config": config,
                      "stage": stage, "seed": seed, "epoch": epoch + 1, "validation": metrics,
                      "selection_score": score, "recognizer_args": rec_args, "true_super_resolution": True,
                      "warmstart": stage != "warmup", "deterministic": True,
                      "teacher_mode": "ema_ocr" if joint else "frozen_hr_ocr",
                      "data_provenance": provenance, "warmstart_sha256": warmup_sha,
                      "optimizer_steps": {"g": stage_g_steps, "g_skipped": stage_g_skipped,
                                          "d": stage_d_steps, "d_skipped": stage_d_skipped},
                      "g_amp_scaler": g_scaler.state_dict()}
                if discriminator:
                    ck.update(D=discriminator.state_dict(), discriminator_args=d_args,
                              d_amp_scaler=d_scaler.state_dict())
                if joint:
                    ck.update(teacher_state_dict=teacher.state_dict(), student_validation=joint_metrics,
                              ema_decay=float(cfg.get("ema_decay", .995)),
                              ema_teacher_student_parameter_rmse=ema_distance)
                _save(ck, output / f"sr_{stage}.pt")
                if joint:
                    _save({"state_dict": student.state_dict(), "model_args": rec_args, "stage": stage,
                           "epoch": epoch + 1, "config": config}, output / f"recognizer_{stage}.pt")
        if stage == "warmup":
            best_ck = torch.load(output / "sr_warmup.pt", map_location="cpu", weights_only=False)
            warmup_state = best_ck["G"]
            warmup_sha = hashlib.sha256((output / "sr_warmup.pt").read_bytes()).hexdigest()
        del g, student, teacher, discriminator, optimizer, opt_d
        if stage == "warmup":
            del warmup
        if device.type == "cuda":
            torch.cuda.empty_cache()
    logger.log({"event": "complete", "output": str(output.resolve()),
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train_sr(config, args.output, args.device)


if __name__ == "__main__":
    main()
