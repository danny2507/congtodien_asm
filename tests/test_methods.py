import importlib
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from meterread.history.gate import fusion_map, make_evidence
from meterread.history.sim import ObservedHistory
from meterread.methods import HistoryFusion, MeterReader, create_method
from meterread.models.gates import NeuralGate
from meterread.preprocessing.images import prepare_counter_crop, to_tensor


class TinyOCR(torch.nn.Module):
    n_digits = 6

    def forward(self, image):
        # Different distributions per frame ensure logit summation is exercised.
        value = image.mean((1, 2, 3))
        return value[:, None, None] * torch.arange(10, device=image.device)[None, None, :].expand(len(image), 6, 10)


def test_predict_matches_existing_resize_and_logit_sum_without_truth():
    frames = [np.full((24, 96, 3), i, np.uint8) for i in (20, 190)]
    reader = MeterReader(TinyOCR(), temperature=2.)
    p, fp = reader.predict_probabilities(frames, n_digits=5, aligned=True)
    hr = F.interpolate(to_tensor(frames, 'cpu'), (48, 192), mode='bicubic', align_corners=False).clamp(0, 1)
    logits = TinyOCR()(hr)[:, :5]
    np.testing.assert_allclose(p, (logits.sum(0) / 2.).softmax(-1).numpy())
    np.testing.assert_allclose(fp, (logits / 2.).softmax(-1).numpy())
    assert reader.predict(frames, aligned=True).prediction == '99999'


def test_batch_excludes_padded_frames():
    from meterread.datasets import collate_tracks
    samples = [{'frames': torch.full((n, 3, 24, 96), .2), 'digits': torch.tensor([0, 0, 1, 2, 3]),
                'sample_id': str(n)} for n in (1, 3)]
    batch = collate_tracks(samples)
    reader = MeterReader(TinyOCR())
    result = reader.predict_batch(batch)
    assert result[0] == reader.predict(np.full((24, 96, 3), 51, np.uint8), aligned=True)
    assert result[1] == reader.predict([np.full((24, 96, 3), 51, np.uint8)] * 3, aligned=True)


def test_fusion_preserves_zeros_and_history_free_fallback():
    p = np.full((5, 10), .01)
    p[np.arange(5), [0, 0, 1, 2, 3]] = .91
    result = HistoryFusion('always_history').predict(p)
    assert result.prediction == '00123'
    assert not result.history_available and not result.history_abstained
    assert result.gate == result.effective_history_weight == 0


def test_rule_matches_existing_fusion_and_threshold_uses_effective_weight():
    from meterread.history.gate import rule_soft
    p = np.full((6, 10), .1)
    history = ObservedHistory([10000, 10100, 10200, 10300])
    e = make_evidence(p, history)
    g = rule_soft(e)
    reading, confidence = fusion_map(e, g)
    result = HistoryFusion('rule_soft', rejection_threshold=None).predict(p, history)
    assert result.soft_prediction == str(reading).zfill(6)
    assert result.confidence == pytest.approx(confidence)
    assert result.gate == pytest.approx(g)
    rejected = HistoryFusion('always_history', rejection_threshold=1.).predict(p, history)
    assert rejected.history_abstained
    assert rejected.prediction == rejected.image_prediction


def test_frozen_neural_gate_loads_without_training_dependency(tmp_path):
    from meterread.history.gate_v2 import V2_FEATURE_NAMES
    from meterread.preprocessing.images import sha256
    model = NeuralGate(16).eval()
    ck = {'hidden': 16, 'state_dict': model.state_dict(), 'mean': [0.] * len(V2_FEATURE_NAMES),
          'std': [1.] * len(V2_FEATURE_NAMES)}
    torch.save(ck, tmp_path / 'tiny.pt')
    spec = {'name': 'tiny', 'meta': {'kind': 'neural'},
            'transform': {'temperature': 1., 'bias': 0., 'ceiling': 1.}}
    selection = {'feature_names': V2_FEATURE_NAMES, 'selected': spec, 'candidates': [spec],
                 'model_sha256': {'tiny.pt': sha256(tmp_path / 'tiny.pt')}}
    (tmp_path / 'selection.json').write_text(json.dumps(selection))
    fusion = HistoryFusion('learned_soft', gate_run=tmp_path)
    p = np.full((5, 10), .1)
    history = ObservedHistory([1000, 1100, 1200, 1300])
    first, second = fusion.predict(p, history), fusion.predict(p, history)
    assert first == second and 0 < first.gate < 1
    (tmp_path / 'tiny.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checkpoint changed'):
        HistoryFusion('learned_soft', gate_run=tmp_path)


def test_crop_preparation_needs_only_wheel_count_and_strict_inputs():
    image = np.random.default_rng(1).integers(0, 256, (25, 100, 3), dtype=np.uint8)
    prepared = prepare_counter_crop(image, 5)
    assert prepared.shape == (24, 96, 3)
    assert np.unique(prepared[:, 80:].reshape(-1, 3), axis=0).shape[0] == 1
    reader = MeterReader(TinyOCR(), temperature={1: 1.})
    with pytest.raises(ValueError, match='calibration'):
        reader.predict([image] * 2)
    with pytest.raises(ValueError, match='uint8'):
        reader.predict(image.astype(float))
    with pytest.raises(ValueError, match='Unknown method'):
        create_method('typo')


def test_legacy_modules_alias_canonical_implementations():
    for old, canonical in [('train', 'training.pilot'), ('train_sr', 'training.super_resolution'),
                           ('evaluate_sr', 'evaluation.super_resolution'),
                           ('finetune_realesrgan', 'training.realesrgan')]:
        assert importlib.import_module('meterread.' + old) is importlib.import_module('meterread.' + canonical)
