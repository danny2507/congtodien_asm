import math

import cv2
import numpy as np
import torch

from meterread.localization.geometry import box_corners, box_iou_axis, crop_strips
from meterread.localization.classical import rectify


def test_axis_aligned_crop_matches_opencv_resize():
    rng = np.random.default_rng(0)
    image = cv2.resize(rng.integers(0, 256, (24, 32, 3), dtype=np.uint8), (320, 240), interpolation=cv2.INTER_CUBIC)
    # 5-digit strip: x 60..260, y 80..140 -> 200 x 60
    box = torch.tensor([[160.0, 110.0, 60.0, 40.0, 0.0]])
    crop = crop_strips(torch.from_numpy(image).permute(2, 0, 1).float() / 255, box, 5)
    assert crop.shape == (1, 3, 24, 96)
    expected = cv2.resize(image[80:140, 60:260], (80, 24), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    got = crop[0, :, :, :80].permute(1, 2, 0).numpy()
    assert np.abs(got - expected).mean() < 0.03
    # neutral sixth slot is a constant fill
    assert crop[0, :, :, 80:].flatten(1).std(-1).max() < 1e-6


def test_rotated_box_corners_and_iou():
    q = box_corners((100, 50, 20, 10, math.pi / 2), 4)   # width 40 rotated to vertical
    np.testing.assert_allclose(q[:, 0].ptp(), 20, atol=1e-4)
    np.testing.assert_allclose(q[:, 1].ptp(), 40, atol=1e-4)
    assert abs(box_iou_axis((100, 50, 20, 10, 0), 4, [80, 40, 120, 60]) - 1) < 1e-6
    assert box_iou_axis((100, 50, 20, 10, 0), 4, [200, 200, 220, 220]) == 0


def test_homography_rectifies_a_skewed_strip():
    image = np.zeros((100, 200, 3), np.uint8)
    quad = np.array([[40, 30], [160, 20], [160, 60], [40, 70]], np.float32)
    cv2.fillPoly(image, [quad.astype(np.int32)], (255, 255, 255))
    strip = rectify(image, quad)
    assert strip.shape[0] in (39, 40, 41) and strip.mean() > 240


def test_augmentation_moves_box_with_the_image():
    from meterread.training.localizer import geometric
    image = np.zeros((240, 320, 3), np.float32)
    box = np.array([160, 120, 40, 30, 0.0], np.float32)
    cv2.fillPoly(image, [box_corners(box, 5).astype(np.int32)], (1, 1, 1))
    for seed in range(5):
        out, moved = geometric(image, box, np.random.default_rng(seed), max_rot=15)
        mask = np.zeros((240, 320), np.uint8)
        cv2.fillPoly(mask, [box_corners(moved, 5).astype(np.int32)], 1)
        inside = out[..., 0][mask > 0].mean()
        outside = out[..., 0][mask == 0].mean()
        assert inside > 0.9 and outside < 0.05


def test_full_frame_reader_fuses_frames_and_accepts_history():
    from meterread.history.sim import ObservedHistory
    from meterread.localization.detector import StripLocalizer
    from meterread.methods import FullFrameReader, HistoryFusion, MeterReader
    from meterread.models.recognizer import WheelRecognizer
    torch.manual_seed(0)
    reader = MeterReader(WheelRecognizer(n_digits=6, width=8, hidden=16), device='cpu',
                         temperature={1: 1.5, 3: 4.5}, fusion=HistoryFusion('always_history'))
    full = FullFrameReader(StripLocalizer(pretrained=False), reader)
    frames = [np.random.default_rng(i).integers(0, 256, (240, 320, 3), dtype=np.uint8) for i in range(3)]
    result, crops = full.predict(frames, n_digits=5, history=ObservedHistory([100, 120, 140]))
    assert len(result['frames']) == 3 and len(crops) == 3 and crops[0].shape == (24, 96, 3)
    assert len(result['prediction']) == 5 and result['history_available']
    assert np.asarray(result['frames'][0]['quad']).shape == (4, 2)


def test_quanhui_split_is_grouped_by_reading(tmp_path):
    from meterread.datasets.quanhui_full import load_records
    raw = tmp_path / 'images'
    raw.mkdir()
    for name in ['00012.jpg', '00012 (2).jpg', '12345.jpg', '1234.jpg', '000001.jpg']:
        (raw / name).write_bytes(b'')
    audit = tmp_path / 'audit.json'
    audit.write_text('{"samples":[{"file":"00012.jpg","label":"00012","bbox_xyxy":[0,0,1,1]}],"excluded":[]}')
    records = load_records(raw, audit)
    assert {r['name'] for r in records} == {'00012.jpg', '00012 (2).jpg', '12345.jpg', '000001.jpg'}
    assert {r['split'] for r in records if r['label'] == '00012'} == {'test'}


def _synthetic_strip(text, dark_digits=True):
    """White wheel faces with dark digits separated by dark bars (or inverted)."""
    n = len(text)
    strip = np.full((60, 44 * n, 3), 220, np.uint8)
    for k, ch in enumerate(text):
        strip[:, k * 44:k * 44 + 3] = 30                       # separator
        cv2.putText(strip, ch, (k * 44 + 10, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
    return strip if dark_digits else 255 - strip


def test_classical_segmentation_finds_bright_digits_of_either_polarity():
    from meterread.classical.digits import strip_digits, DIGIT_H, DIGIT_W
    for dark in (True, False):
        strip = _synthetic_strip('20517', dark)
        quad = np.array([[0, 0], [strip.shape[1] - 1, 0], [strip.shape[1] - 1, 59], [0, 59]], np.float32)
        digits = strip_digits(strip, quad, 5)
        assert len(digits) == 5 and digits[0].shape == (DIGIT_H, DIGIT_W)
        for d in digits:   # digit strokes bright, padding dark
            assert d[DIGIT_H // 2].max() > 150 and d[:, 0].mean() < 100


def test_template_classifier_reads_clean_synthetic_digits():
    from meterread.classical.digits import TemplateClassifier, strip_digits
    train, labels = [], []
    for text in ('01234', '56789', '13579', '02468'):
        strip = _synthetic_strip(text)
        quad = np.array([[0, 0], [strip.shape[1] - 1, 0], [strip.shape[1] - 1, 59], [0, 59]], np.float32)
        train += strip_digits(strip, quad, 5)
        labels += [int(c) for c in text]
    model = TemplateClassifier().fit(train, labels)
    strip = _synthetic_strip('97531')
    quad = np.array([[0, 0], [strip.shape[1] - 1, 0], [strip.shape[1] - 1, 59], [0, 59]], np.float32)
    assert ''.join(map(str, model.predict(strip_digits(strip, quad, 5)))) == '97531'
