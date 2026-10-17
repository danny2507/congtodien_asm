"""Five-frame SR/OCR with the validation-selected learned history gate."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from meterread.preprocessing.images import sha256, to_tensor
from meterread.history.gate import effective_history_weight, fusion_map, load_gate, make_evidence, predict_gate
from meterread.history.sim import ObservedHistory
from meterread.models.recognizer import load_recognizer
from meterread.models.superres import load_superres


def apply_selected_gate(evidence, model, ck):
    raw = float(predict_gate([evidence], model, ck)[0])
    method = ck['selected_method']
    if method.endswith('_soft_reject'):
        threshold = ck['selection']['soft']['threshold']; g = raw if raw >= threshold else 0.
    elif method.endswith('_hard'):
        threshold = ck['selection']['hard']['threshold']; g = float(raw >= threshold)
    elif method.endswith('_soft'):
        threshold = 0.; g = raw
    else: raise ValueError('Unsupported selected method')
    if not evidence.has_history: g = 0.
    reading, confidence = fusion_map(evidence, g)
    return {'reading_kwh_integer': reading, 'confidence': confidence, 'raw_gate': raw,
            'applied_gate': g, 'history_rejection_threshold': threshold,
            'effective_history_weight': effective_history_weight(evidence, g),
            'history_gate_enabled': g > 0, 'image_only_reading': evidence.image_value,
            'method': method,
            'status': 'candidate' if confidence >= .95 else 'review_or_recapture',
            'confidence_scope': 'Synthetic-validation model score; not a calibrated field billing guarantee.'}


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--frames', nargs='+', required=True, help='Exactly five cropped/aligned counter frames')
    p.add_argument('--history', help='JSON of observed readings/water; absent history falls back to image-only')
    p.add_argument('--gate', default='runs/learned_history_gate/gate.pt')
    p.add_argument('--sr-run', default='runs/sr_joint_mixed')
    p.add_argument('--output', default='prediction_gate.json')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv); torch.set_num_threads(4)
    gate, ck = load_gate(args.gate)
    if len(args.frames) != ck['frames']: p.error(f'This checkpoint requires {ck["frames"]} frames')
    run = Path(args.sr_run)
    for name, digest in ck['checkpoints'].items():
        if sha256(run/name) != digest: p.error('Gate/OCR/SR checkpoint mismatch; retrain or use the original models')
    frames = []
    for path in args.frames:
        image = cv2.imread(path)
        if image is None: p.error(f'Cannot read {path}')
        frames.append(cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (96, 24), interpolation=cv2.INTER_AREA))
    rec, _ = load_recognizer(run/'recognizer_nongan.pt', args.device)
    sr, _ = load_superres(run/'sr_nongan.pt', args.device)
    logits = rec(sr(to_tensor(frames, args.device)))[:, :5].cpu()
    temperature = ck['ocr_temperature']
    probs = (logits.sum(0)/temperature).softmax(-1).numpy()
    frame_probs = (logits/temperature).softmax(-1).numpy()
    hist = ObservedHistory(**json.loads(Path(args.history).read_text())) if args.history else ObservedHistory([])
    result = apply_selected_gate(make_evidence(probs, hist, frame_probs), gate, ck)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
