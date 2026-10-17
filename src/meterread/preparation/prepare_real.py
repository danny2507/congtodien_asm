"""Prepare visually audited five-digit counter crops for external-domain testing."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

ROOT = PROJECT_ROOT


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/quanhui_water/images")
    parser.add_argument("--audit", type=Path, default=ROOT / "data/metadata/quanhui_audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/real_water")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    rows = []
    for record in audit["samples"]:
        label = record["label"]
        if len(label) != 5 or not label.isascii() or not label.isdigit():
            raise ValueError(f"Not an explicit five-digit label: {label!r}")
        source = args.raw / record["file"]
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            x1, y1, x2, y2 = record["bbox_xyxy"]
            if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                raise ValueError(f"Invalid manually reviewed counter box: {source}")
            target = args.output / (source.stem.replace(" ", "_").replace("(", "").replace(")", "") + ".png")
            image.crop((x1, y1, x2, y2)).save(target)
        try:
            target_path = target.resolve().relative_to(ROOT).as_posix()
            source_path = source.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            target_path, source_path = target.resolve().as_posix(), source.resolve().as_posix()
        rows.append({
            "image": target_path, "label": label, "split": "test", "group_id": "quanhui_real_all",
            "domain": "real_water", "source_image": source_path,
            "bbox_xyxy": json.dumps(record["bbox_xyxy"]), "bbox_source": "manual_visual_review",
            "label_source": "filename_and_visual_review", "digit_length": 5,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    if not rows:
        raise ValueError("Empty reviewed dataset")
    manifest = args.output / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps({
        "images": len(rows), "splits": {"train": 0, "val": 0, "test": len(rows)},
        "digit_length": 5, "group_policy": "All real samples held out; device identity unavailable",
        "source": "https://github.com/QuanhuiZhao/water-datasets", "license": "Non-commercial use only",
        "limits": "Small visually selected water-meter sample; not an electric-meter benchmark or official split.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} audited real crops: {manifest}")


if __name__ == "__main__":
    main()
