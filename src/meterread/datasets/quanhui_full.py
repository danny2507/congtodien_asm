"""Full-frame Quanhui water-meter photographs with filename readings.

The upstream archive holds 1,070 320x240 photographs named by their reading
(``00025 (2).jpg``). Labels are taken from filenames and are not audited,
except for the 22 visually reviewed samples in ``data/metadata/quanhui_audit.json``.

Split policy: images are grouped by reading string, so repeated photographs
of one reading never cross splits. Each group is assigned by a SHA-256 hash
(train 50% / val 10% / test 40%). Groups containing an audited sample are
forced into test so the manual boxes remain an untouched test reference.
Meter identity is unknown, so one physical meter may still appear in several
splits with different readings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

from meterread.paths import PROJECT_ROOT

RAW = PROJECT_ROOT / 'data/raw/quanhui_water/images'
AUDIT = PROJECT_ROOT / 'data/metadata/quanhui_audit.json'


def read_image(path) -> np.ndarray:
    """RGB uint8; a few upstream JPEGs miss their final bytes, so allow truncation."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB')).copy()


def label_from_name(name: str) -> str:
    return Path(name).stem.split(' ')[0]


def _bucket(label: str) -> str:
    value = int(hashlib.sha256(('quanhui-full/' + label).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'train' if value < 0.5 else 'val' if value < 0.6 else 'test'


def load_records(raw: Path = RAW, audit: Path = AUDIT, lengths=(5, 6)):
    """List of dicts: path, label, split, audited bbox (xyxy or None)."""
    audit_data = json.loads(Path(audit).read_text(encoding='utf-8'))
    boxes = {s['file']: s['bbox_xyxy'] for s in audit_data['samples']}
    excluded = {e['file'] for e in audit_data.get('excluded', [])}
    forced = {label_from_name(f) for f in list(boxes) + list(excluded)}
    records = []
    for path in sorted(Path(raw).glob('*.jpg')):
        label = label_from_name(path.name)
        if len(label) not in lengths or not label.isdigit() or path.name in excluded:
            continue
        records.append({'path': path, 'name': path.name, 'label': label,
                        'split': 'test' if label in forced else _bucket(label),
                        'bbox_xyxy': boxes.get(path.name)})
    if not records:
        raise FileNotFoundError(f'No Quanhui images found in {raw}; run meterread.preparation.download_datasets')
    return records
