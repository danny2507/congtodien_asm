"""Load one requested image method and an optional history policy."""
from functools import partial
import json
from pathlib import Path

from meterread.paths import PROJECT_ROOT
from meterread.preprocessing.images import sha256
from .history import HistoryFusion
from .reader import MeterReader

METHODS = ('bicubic', 'clahe', 'unsharp', 'sr_nongan', 'sr_gan', 'joint_nongan',
           'joint_gan', 'realesrgan', 'finetuned_pixel', 'finetuned_ocr', 'ours')


def create_method(name='ours', *, root_dir=None, run=None, device='auto',
                  policy=None, gate_run='runs/history_gate_confirmed',
                  calibration=None, temperature=None, rejection_threshold=.01,
                  confidence_threshold=.95):
    """Load checkpoints lazily. No model, dataset, or GPU is touched by import.

    ours = joint SR/OCR + frozen learned soft gate + history rejection threshold.
    Other image methods default to image_only; pass policy to compare fusion.
    Calibration defaults to the saved real-attack experiment for 1/5 frames.
    """
    if name not in METHODS:
        raise ValueError(f'Unknown method {name!r}; choose from {METHODS}')
    original = name
    policy = policy or ('learned_soft' if name == 'ours' else 'image_only')
    name = 'joint_nongan' if name == 'ours' else name
    root = Path(root_dir).resolve() if root_dir is not None else PROJECT_ROOT

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else root / path

    from meterread.models.recognizer import load_recognizer
    from meterread.models.superres import load_superres
    from meterread.models.pretrained_sr import load_official_x2
    import torch
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    joint = name.startswith('joint_')
    run = resolve(run or ('runs/sr_joint_mixed' if joint else 'runs/sr_mixed'))
    branch = 'gan' if name.endswith('_gan') else 'nongan'
    rec_path = run / (f'recognizer_{branch}.pt' if joint else 'recognizer.pt')
    recognizer, ck = load_recognizer(rec_path, device)
    sr, sr_path = None, None
    audit = {'recognizer': str(rec_path), 'recognizer_sha256': sha256(rec_path)}
    label = {'bicubic': 'Bicubic', 'clahe': 'CLAHE', 'unsharp': 'Unsharp',
             'sr_nongan': 'SR_nonGAN', 'sr_gan': 'SR_GAN', 'joint_nongan': 'Joint_nonGAN',
             'joint_gan': 'Joint_GAN', 'realesrgan': 'RealESRGAN_x2plus',
             'finetuned_pixel': 'pixel', 'finetuned_ocr': 'ocr_guided'}[name]
    if name.startswith(('sr_', 'joint_')):
        sr_path = run / f'sr_{branch}.pt'
        sr, _ = load_superres(sr_path, device)
    elif name == 'realesrgan':
        sr_path = root / 'data/pretrained/RealESRGAN_x2plus.pth'
        sr = load_official_x2(sr_path, device)
    elif name.startswith('finetuned_'):
        from meterread.models.adapted_sr import HEAD_LAYERS
        sr_path = root / f'runs/realesrgan_finetune/{label}.pt'
        head = torch.load(sr_path, map_location='cpu', weights_only=False)
        base_path = resolve(head['base_checkpoint'])
        if sha256(base_path) != head['base_sha256']:
            raise ValueError('Fine-tuned SR base checkpoint changed')
        sr = load_official_x2(base_path, device)
        for layer in HEAD_LAYERS:
            prefix = layer + '.'
            getattr(sr, layer).load_state_dict({k[len(prefix):]: v for k, v in head['head_state'].items()
                                               if k.startswith(prefix)})
        sr.eval()
    if sr_path is not None:
        audit.update(sr=str(sr_path), sr_sha256=sha256(sr_path))
    fusion = HistoryFusion(policy, gate_run=resolve(gate_run) if policy in ('learned_soft', 'rule_soft') else None,
                           rejection_threshold=rejection_threshold, confidence_threshold=confidence_threshold)
    if fusion.selection is not None:
        expected = fusion.selection['checkpoints']
        audit['gate_image_checkpoint_match'] = all(
            (run / filename).exists() and sha256(run / filename) == digest for filename, digest in expected.items())
        if original == 'ours' and not audit['gate_image_checkpoint_match']:
            raise ValueError('SR/OCR checkpoint differs from frozen gate calibration')
        audit['gate_selection_sha256'] = sha256(resolve(gate_run) / 'selection.json')
    if temperature is None:
        cal_path = resolve(calibration or ('runs/realesrgan_finetune/evaluation/calibration.json'
                                           if name.startswith('finetuned_') else 'runs/real_attacks/calibration.json'))
        if not cal_path.exists():
            raise FileNotFoundError(f'Calibration missing: {cal_path}; supply temperature explicitly')
        cal = json.loads(cal_path.read_text(encoding='utf-8'))['temperatures']
        temperature = {n: cal[f'{label}_{n}frame'] for n in (1, 5)}
        audit['calibration_sha256'] = sha256(cal_path)
    enhancer = None
    if name in ('clahe', 'unsharp'):
        from meterread.preprocessing.enhancement import enhance
        enhancer = partial(enhance, kind=label)
    data = ck.get('config', {}).get('data', {})
    return MeterReader(recognizer, sr, device=device, temperature=temperature,
                       fusion=fusion, name=original, enhance=enhancer, audit=audit,
                       output_hw=tuple(data.get('image_hw', (48, 192))))
