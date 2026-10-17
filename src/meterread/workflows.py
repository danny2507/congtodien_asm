"""Named entry points, usable from Python without modifying sys.argv."""
from importlib import import_module
import json
from pathlib import Path

WORKFLOWS = {
    'train-pilot': 'training.pilot', 'train-sr': 'training.super_resolution',
    'train-ocr': 'training.recognizer', 'finetune-sr': 'training.realesrgan',
    'train-gate': 'training.history_gate', 'train-gate-v2': 'training.history_gate_v2',
    'evaluate-pilot': 'evaluation.pilot', 'evaluate-sr': 'evaluation.super_resolution',
    'evaluate-baselines': 'evaluation.baselines', 'evaluate-sr-history': 'evaluation.sr_history',
    'evaluate-real-attacks': 'evaluation.real_attacks', 'evaluate-real-history': 'evaluation.real_history',
    'evaluate-finetuned-sr': 'evaluation.finetuned_sr',
    'evaluate-finetuned-history': 'evaluation.finetuned_history',
    'evaluate-gate-v2': 'evaluation.history_gate_v2', 'ablate-alignment': 'evaluation.alignment',
    'generate-history': 'datasets.history', 'download-datasets': 'preparation.download_datasets',
    'download-extra': 'preparation.download_extra_datasets',
    'download-realesrgan': 'preparation.download_realesrgan',
    'prepare-real': 'preparation.prepare_real', 'prepare-extra': 'preparation.prepare_extra',
}


def run_workflow(name, argv=None):
    """Example: run_workflow('evaluate-sr', ['--run', 'runs/new_sr'])."""
    if name not in WORKFLOWS:
        raise ValueError(f'Unknown workflow {name!r}; choose from {tuple(WORKFLOWS)}')
    return import_module('meterread.' + WORKFLOWS[name]).main(list(argv or []))


def train(config, output, *, task='sr', device=None, **kwargs):
    """Train from an experiment dictionary or JSON path, using a fresh output."""
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding='utf-8-sig'))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Training output is not empty; choose a new output directory')
    if task == 'sr':
        from .training.super_resolution import train_sr
        return train_sr(config, output, device_override=device, **kwargs)
    if task == 'pilot':
        from .training.pilot import train as train_pilot
        stages = kwargs.pop('stages', ['recognizer', 'nongan', 'gan'])
        return train_pilot(config, output, stages=stages, device_override=device, **kwargs)
    if task == 'realesrgan':
        from .training.realesrgan import train as finetune
        from .training.pilot import choose_device
        requested = device or config.get('device', 'auto')
        return finetune(config, output, str(choose_device(requested)), **kwargs)
    raise ValueError('task must be sr, pilot, or realesrgan')
