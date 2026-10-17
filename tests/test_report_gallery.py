import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest

from meterread.reporting import gallery


def test_word_gallery_has_separate_editable_pictures_and_labels(tmp_path, monkeypatch):
    docx = pytest.importorskip('docx')
    monkeypatch.setattr(gallery, 'PROJECT_ROOT', tmp_path)
    images = []
    for i, value in enumerate((50, 150)):
        path = tmp_path / f'image_{i}.png'
        Image.fromarray(np.full((24,96,3), value, np.uint8)).save(path)
        images.append(path)
    spec = {'caption': 'Figure caption', 'blocks': [{'title': 'Independent images', 'rows': [[
        {'image': 'image_0.png', 'label': 'Clean', 'text': 'Original label'},
        {'image': 'image_1.png', 'label': 'Blur', 'text': 'Editable prediction'}]]}]}
    path = tmp_path / 'layout.json'
    path.write_text(json.dumps(spec))
    doc = docx.Document()
    gallery.add_word_gallery(doc, path)
    output = tmp_path / 'report.docx'
    doc.save(output)
    loaded = docx.Document(output)
    assert len(loaded.inline_shapes) == 2
    assert len(loaded.tables) == 1
    assert 'Clean' in loaded.tables[0].cell(0,0).text
    assert 'Editable prediction' in loaded.tables[0].cell(0,1).text
    assert 'Figure caption' in [p.text for p in loaded.paragraphs]
    with zipfile.ZipFile(output) as archive:
        embedded = [archive.read(p) for p in archive.namelist() if p.startswith('word/media/')]
    assert set(embedded) == {p.read_bytes() for p in images}


def test_illustrations_cover_glare_and_non_glare_without_changing_sampling(tmp_path, monkeypatch):
    from meterread.reporting import build_report_layouts as builder
    from meterread.degrade.pipeline import DEFAULT_PROBS
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'OUT', tmp_path / 'layouts')
    (tmp_path / 'layouts/assets').mkdir(parents=True)
    writer = builder.LayoutBuilder.__new__(builder.LayoutBuilder)
    writer.assets, writer.layouts = {}, {}
    source = np.full((48,192,3), 160, np.uint8)
    writer.levels_and_burst(source)
    for i, (_, ops) in enumerate(builder.PROFILES):
        actual = [r['plan'] for p,r in writer.assets.items() if f'profile_{i}_L' in p and not p.endswith('L0.png')]
        assert len(actual) == 5
        assert all({s['op'] for s in p['steps']} == set(ops) for p in actual)
    assert sum('glare' not in ops for _,ops in builder.PROFILES) == 3
    burst = [r for p,r in writer.assets.items() if Path(p).stem.startswith('burst_')]
    assert len(burst) == 5
    assert all('glare' not in {s['op'] for s in r['plan']['steps']} for r in burst)
    assert len({r['pixel_sha256'] for r in burst}) > 1
    assert DEFAULT_PROBS['glare'] == .4
