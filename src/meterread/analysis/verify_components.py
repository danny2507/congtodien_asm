"""Compare the modular Python API with saved real-image/history predictions."""
import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from meterread.methods import create_method
from meterread.paths import PROJECT_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/component_refactor_verification.json')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)
    root = PROJECT_ROOT
    torch.set_num_threads(4)
    data = root / 'data/processed/real_attacks'
    selected = {}
    for line in (data / 'manifest.jsonl').read_text(encoding='utf-8').splitlines():
        case = json.loads(line)
        if case['source_index'] == 0 and (case['attack'], case['level']) in (('baseline', 0), ('combined', 3)):
            selected[case['case_id']] = case
    if len(selected) != 4:
        raise ValueError('Expected yamaton/Quanhui at baseline and combined L3')
    references = {}
    with (root / 'runs/real_attacks/details.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['case_id'] in selected:
                references[row['case_id'], row['method']] = row
    finetuned = {}
    with (root / 'runs/realesrgan_finetune/evaluation/details.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['case_id'] in selected:
                finetuned[row['case_id'], row['method'], int(row['frames'])] = row
    histories = {r['history_id']: r for r in map(json.loads,
                (root / 'runs/real_history/histories.jsonl').read_text(encoding='utf-8').splitlines())
                if r['source_id'] in {c['source_id'] for c in selected.values()}}
    history_refs = {}
    with (root / 'runs/real_history/details.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if (row['case_id'] in selected and row['policy'] == 'learned_soft' and row['frames'] == '5'
                    and row['scenario'] in ('clean', 'none', 'replaced', 'unrelated_history') and row['replicate'] == '0'):
                history_refs[row['case_id'], row['branch'], row['history_id']] = row
    checks, history_checks, max_confidence_error, max_gate_error = [], [], 0., 0.
    names = {'bicubic': 'Bicubic', 'clahe': 'CLAHE', 'unsharp': 'Unsharp',
             'sr_nongan': 'SR_nonGAN', 'sr_gan': 'SR_GAN', 'joint_gan': 'Joint_GAN',
             'ours': 'Joint_nonGAN', 'realesrgan': 'RealESRGAN_x2plus',
             'finetuned_pixel': 'pixel', 'finetuned_ocr': 'ocr_guided'}
    for name, label in names.items():
        reader = create_method(name, device=args.device,
                               policy='learned_soft' if name in ('ours', 'realesrgan') else 'image_only',
                               rejection_threshold=None)
        for cid, case in selected.items():
            frames = [np.asarray(Image.open(data / p).convert('RGB')).copy() for p in case['lr_frames']]
            for count in (1, 5):
                p, fp = reader.predict_probabilities(frames[:count], n_digits=len(case['truth']), aligned=True)
                actual = reader.fusion.predict(p, None, fp)
                reference = (finetuned[cid, label, count] if name.startswith('finetuned_')
                             else references[cid, f'{label}_{count}frame'])
                if actual.prediction != reference['prediction']:
                    raise AssertionError((name, cid, count, actual.prediction, reference['prediction']))
                error = abs(actual.confidence - float(reference['confidence']))
                # Saved one-frame results used the first item of a five-frame
                # CUDA batch. Single-frame inference can differ numerically.
                if error > 1e-3:
                    raise AssertionError(f'Confidence changed: {name}/{cid}/{count}: {error}')
                max_confidence_error = max(max_confidence_error, error)
                checks.append({'method': name, 'case_id': cid, 'frames': count, 'prediction': actual.prediction})
                if count == 5 and name in ('ours', 'realesrgan'):
                    for (ref_cid, branch, hid), row in history_refs.items():
                        if ref_cid != cid or branch != label:
                            continue
                        fused = reader.fusion.predict(p, histories[hid]['history'], fp)
                        if fused.prediction != row['prediction']:
                            raise AssertionError((name, cid, hid, fused.prediction, row['prediction']))
                        gate_error = abs(fused.gate - float(row['gate']))
                        if gate_error > 1e-5:
                            raise AssertionError(f'Gate changed: {gate_error}')
                        max_gate_error = max(max_gate_error, gate_error)
                        history_checks.append({'method': name, 'case_id': cid, 'history_id': hid,
                                               'prediction': fused.prediction})
        print(f'{name}: matched saved predictions', flush=True)
        del reader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {'before_commit': 'cd648f2', 'image_prediction_matches': len(checks),
              'history_prediction_matches': len(history_checks),
              'datasets': ['yamaton', 'quanhui'], 'levels': [0, 3], 'frame_counts': [1, 5],
              'max_image_confidence_difference': max_confidence_error, 'max_gate_difference': max_gate_error,
              'image_checks': checks, 'history_checks': history_checks,
              'device': args.device, 'torch': str(torch.__version__)}
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('_checks')}, indent=2))


if __name__ == '__main__':
    main()
