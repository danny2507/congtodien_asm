"""Train a small recognizer, reconstruction baseline, and conditional GAN.

Example: python -m meterread.training.pilot --config configs/smoke.json --output runs/smoke
All checkpoints retain the arguments needed by the model loading functions.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from meterread.datasets.loaders import make_dataloader as DataLoader

from meterread.datasets.synthetic import make_datasets
from meterread.models.recognizer import WheelRecognizer, load_recognizer
from meterread.models.restorer import PatchDiscriminator, StochasticUNet
from meterread.synth.render import available_fonts


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    return torch.device(requested)


def _save(checkpoint, path):
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def _loss(logits, digits):
    return F.cross_entropy(logits.flatten(0, 1), digits.flatten())


def frozen_ocr_loss(recognizer, fake, labels):
    # cuDNN LSTMs disallow backward through an eval-mode forward, even when
    # only the input needs gradients. Native LSTM supports this correctly.
    with torch.backends.cudnn.flags(enabled=False):
        return _loss(recognizer(fake), labels)


def check_finite(loss, stage):
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"Nonfinite {stage} loss; inspect inputs and try amp=false")


@torch.no_grad()
def validate(recognizer, loader, device, restorer=None, n_dec=1):
    recognizer.eval()
    if restorer is not None:
        restorer.eval()
    counts = dict(samples=0, digits=0, digit_correct=0, exact_correct=0,
                  integer_correct=0, l1_sum=0., mse_sum=0., ce_sum=0.)
    for batch in loader:
        x, clean, labels = (batch[k].to(device) for k in ("degraded", "clean", "digits"))
        if restorer is not None:
            x = restorer(x, torch.zeros(x.shape[0], restorer.z_dim, device=device))
        logits = recognizer(x)
        pred = logits.argmax(-1)
        same = pred == labels
        b = x.shape[0]
        counts["samples"] += b
        counts["digits"] += labels.numel()
        counts["digit_correct"] += same.sum().item()
        counts["exact_correct"] += same.all(1).sum().item()
        end = labels.shape[1] - n_dec
        counts["integer_correct"] += same[:, :end].all(1).sum().item()
        counts["l1_sum"] += F.l1_loss(x, clean).item() * b
        counts["mse_sum"] += F.mse_loss(x, clean).item() * b
        counts["ce_sum"] += _loss(logits, labels).item() * b
    n = counts["samples"]
    metrics = {"digit_accuracy": counts["digit_correct"] / counts["digits"],
            "exact_accuracy": counts["exact_correct"] / n,
            "integer_accuracy": counts["integer_correct"] / n,
            "l1": counts["l1_sum"] / n,
            "psnr": -10 * np.log10(max(counts["mse_sum"] / n, 1e-12)),
            "ce": counts["ce_sum"] / n}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Nonfinite validation metrics; checkpoint was not saved")
    return metrics


class Logger:
    def __init__(self, output):
        self.jsonl = output / "training.jsonl"
        # Training starts a fresh run; optimizer resume is not implemented.
        self.jsonl.write_text("", encoding="utf-8")

    def log(self, event):
        with self.jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)


def train(config, output: Path, stages, device_override=None, recognizer_path=None):
    for stage in stages:
        section = config.get("recognizer" if stage == "recognizer" else "restorer", {})
        if int(section.get("epochs", 5 if stage != "recognizer" else 0)) < 1:
            raise ValueError(f"{stage} epochs must be positive")
    if int(config.get("batch_size", 16)) < 1 or int(config.get("cpu_threads", 4)) < 1:
        raise ValueError("batch_size and cpu_threads must be positive")
    if float(config.get("recognizer", {}).get("degraded_weight", .25)) < 0:
        raise ValueError("degraded_weight must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(config)
    device = choose_device(device_override or config.get("device", "auto"))
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    amp = bool(config.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    autocast = lambda: torch.autocast(device_type=device.type, enabled=amp)
    with (output / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger = Logger(output)
    logger.log({"event": "start", "device": str(device), "amp": amp, "seed": seed,
                "torch": str(torch.__version__), "numpy": np.__version__,
                "python": platform.python_version(), "stages": stages,
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "fonts": list(available_fonts())})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_data, val_data, test_data = make_datasets(config)
    if train_data.image_hw[0] < 16 or train_data.image_hw[1] < 4:
        raise ValueError("Recognizer training requires image height >= 16 and width >= 4")
    # Dataset cache is deliberately in the parent process on Windows.
    logger.log({"event": "dataset", "train": len(train_data), "val": len(val_data),
                "test": len(test_data), "split_ids": [train_data.sample(0)["sample_id"],
                val_data.sample(0)["sample_id"], test_data.sample(0)["sample_id"]]})
    generator = torch.Generator().manual_seed(seed)
    loader_args = dict(batch_size=int(config.get("batch_size", 16)),
                       num_workers=int(config.get("num_workers", 0)),
                       pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    rec_config = config["recognizer"]
    rec_args = dict(rec_config.get("model_args", {}))
    rec_args.setdefault("n_digits", train_data.n_int + train_data.n_dec)
    if rec_args["n_digits"] != train_data.n_int + train_data.n_dec:
        raise ValueError("Recognizer n_digits must match the dataset")
    rec = WheelRecognizer(**rec_args).to(device)
    if "recognizer" in stages:
        optimizer = torch.optim.AdamW(rec.parameters(), lr=rec_config.get("lr", .001), weight_decay=1e-4)
        best = float("inf")
        for epoch in range(int(rec_config["epochs"])):
            start = time.perf_counter()
            rec.train()
            loss_sum, examples = 0., 0
            for batch in train_loader:
                clean, x, labels = (batch[k].to(device) for k in ("clean", "degraded", "digits"))
                optimizer.zero_grad(set_to_none=True)
                with autocast():
                    weight = float(rec_config.get("degraded_weight", .25))
                    inputs = torch.cat([clean, x]) if weight else clean
                    logits = rec(inputs)
                    loss = _loss(logits[:clean.shape[0]], labels)
                    if weight:
                        loss = (loss + weight * _loss(logits[clean.shape[0]:], labels)) / (1 + weight)
                check_finite(loss, "recognizer")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(rec.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item() * len(labels)
                examples += len(labels)
            metrics = validate(rec, val_loader, device, n_dec=train_data.n_dec)
            event = {"stage": "recognizer", "epoch": epoch + 1, "train_loss": loss_sum / examples,
                     "seconds": time.perf_counter() - start, "val": metrics}
            logger.log(event)
            if metrics["ce"] < best:
                best = metrics["ce"]
                _save({"model_args": rec_args, "state_dict": rec.state_dict(), "epoch": epoch + 1,
                       "validation": metrics, "config": config, "seed": seed}, output / "recognizer.pt")
        rec, _ = load_recognizer(output / "recognizer.pt", device)
    elif any(stage in stages for stage in ("nongan", "gan")):
        path = Path(recognizer_path) if recognizer_path else output / "recognizer.pt"
        rec, ck = load_recognizer(path, device)
        rec_args = ck["model_args"]
    for param in rec.parameters():
        param.requires_grad_(False)
    rec.eval()
    rest_config = config.get("restorer", {})
    for stage in ("nongan", "gan"):
        if stage not in stages:
            continue
        args = rest_config.get("model_args", {"base": 16, "depth": 2, "z_dim": 8})
        g = StochasticUNet(**args).to(device)
        d_args = rest_config.get("discriminator_args", {"base": 16, "n_layers": 2})
        d = PatchDiscriminator(**d_args).to(device) if stage == "gan" else None
        opt_g = torch.optim.Adam(g.parameters(), lr=rest_config.get("lr", .0002), betas=(.5, .999))
        opt_d = torch.optim.Adam(d.parameters(), lr=rest_config.get("lr", .0002), betas=(.5, .999)) if d else None
        best = float("inf")
        for epoch in range(int(rest_config.get("epochs", 5))):
            start = time.perf_counter()
            g.train()
            if d is not None:
                d.train()
            sums = {key: 0. for key in ("loss", "l1", "ocr", "adversarial", "discriminator", "diversity", "perceptual")}
            examples = 0
            for batch in train_loader:
                x, clean, labels = (batch[k].to(device) for k in ("degraded", "clean", "digits"))
                z = torch.randn(x.shape[0], g.z_dim, device=device) if d is not None else torch.zeros(x.shape[0], g.z_dim, device=device)
                if d is not None:
                    for param in d.parameters():
                        param.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    with torch.no_grad(), autocast():
                        fake = g(x, z)
                    with autocast():
                        loss_d = .5 * (F.relu(1 - d(x, clean)).mean() + F.relu(1 + d(x, fake.detach())).mean())
                    check_finite(loss_d, "discriminator")
                    scaler.scale(loss_d).backward()
                    scaler.step(opt_d)
                    scaler.update()
                    for param in d.parameters():
                        param.requires_grad_(False)
                else:
                    loss_d = torch.zeros((), device=device)
                opt_g.zero_grad(set_to_none=True)
                with autocast():
                    fake = g(x, z)
                    l1, ocr = F.l1_loss(fake, clean), frozen_ocr_loss(rec, fake, labels)
                    perceptual_weight = float(rest_config.get("lambda_perceptual", .1))
                    perceptual = fake.new_zeros(())
                    if perceptual_weight:
                        # Domain features, frozen after recognizer training. This
                        # avoids downloading unrelated ImageNet weights.
                        with torch.no_grad():
                            clean_features = rec.backbone((clean - .5) / .5)
                        fake_features = rec.backbone((fake - .5) / .5)
                        perceptual = F.l1_loss(fake_features, clean_features)
                    adversarial = -d(x, fake).mean() if d is not None else fake.new_zeros(())
                    diversity = fake.new_zeros(())
                    div_weight = float(rest_config.get("lambda_diversity", .01))
                    if d is not None and div_weight:
                        z2 = torch.randn_like(z)
                        fake2 = g(x, z2)
                        diversity = (fake - fake2).abs().mean() / ((z - z2).abs().mean() + 1e-6)
                    loss = (rest_config.get("lambda_l1", 10.) * l1 + rest_config.get("lambda_ocr", 1.) * ocr
                            + perceptual_weight * perceptual
                            + rest_config.get("lambda_adv", .05) * adversarial - div_weight * diversity)
                check_finite(loss, stage)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_g)
                nn.utils.clip_grad_norm_(g.parameters(), 5.)
                scaler.step(opt_g)
                scaler.update()
                b = len(labels)
                for key, value in zip(sums, (loss, l1, ocr, adversarial, loss_d, diversity, perceptual)):
                    sums[key] += value.item() * b
                examples += b
            metrics = validate(rec, val_loader, device, g, n_dec=train_data.n_dec)
            logger.log({"stage": stage, "epoch": epoch + 1,
                        "train": {key: value / examples for key, value in sums.items()},
                        "seconds": time.perf_counter() - start, "val": metrics})
            # Select on the same supervised objective for both restoration baselines.
            score = rest_config.get("lambda_l1", 10.) * metrics["l1"] + rest_config.get("lambda_ocr", 1.) * metrics["ce"]
            if score < best:
                best = score
                checkpoint = {"G": g.state_dict(), "model_args": args, "epoch": epoch + 1,
                              "validation": metrics, "config": config, "seed": seed,
                              "stage": stage, "selection_score": score,
                              "deterministic": stage == "nongan", "recognizer_args": rec_args}
                if d is not None:
                    checkpoint.update(D=d.state_dict(), discriminator_args=d_args)
                _save(checkpoint, output / f"restorer_{stage}.pt")
        del g, d, opt_g, opt_d
        if device.type == "cuda":
            torch.cuda.empty_cache()
    logger.log({"event": "complete", "output": str(output.resolve()),
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--stages", default="recognizer,nongan,gan")
    parser.add_argument("--recognizer", default=None, help="Checkpoint when skipping recognizer training")
    args = parser.parse_args(argv)
    stages = args.stages.split(",")
    if not stages or any(stage not in ("recognizer", "nongan", "gan") for stage in stages):
        parser.error("--stages must contain recognizer,nongan,gan")
    with Path(args.config).open(encoding="utf-8") as f:
        config = json.load(f)
    train(config, Path(args.output), stages, args.device, args.recognizer)


if __name__ == "__main__":
    main()
